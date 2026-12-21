#!/usr/bin/env python3
"""Compiler-backed role-scoped public interface and wire-schema generator for `veriengine` and `veriengine-testing`.

Generates and verifies 8 deterministic, role-scoped Agent references directly from `rustdoc`
JSON output (stripping all implementation bodies and private details):
  1. `veriengine/sdk/api/INDEX.md`    — Role routing table with surface unit & line-count budgets
  2. `veriengine/sdk/api/model.rs`    — Model Package Author surface (root errors + `step`, `weights`, `model`)
  3. `veriengine/sdk/api/policy.rs`   — Scheduling & Cache Policy Author surface (`policy`)
  4. `veriengine/sdk/api/edge.rs`     — Edge CLI & HTTP/SSE Serving surface (`app`, `serve`)
  5. `veriengine/sdk/api/schemas.md`  — JSON/TOML wire schemas (`OpCandidate`, `OptRecipe`, `ProfileManifest`)
  6. `veriengine/testing/api/sim.rs`  — Pure-CPU policy replay/property simulation harness (`sim`)
  7. `veriengine/testing/api/cpu.rs`  — Pure-CPU pool, opt, verify & bench test harnesses (`pool`, `opt`, `verify`, `bench`)
  8. `veriengine/testing/api/gpu.rs`  — Opt-in GPU integration, whitebox CUDA & serve harnesses (`gpu`, `whitebox`, `serve`)

Enforces four hard fail-closed CI redlines across BOTH `veriengine` and `veriengine-testing`:
  1. `max_module_depth <= 1`: zero nested `pub mod` (or `pub use` of a module) inside any top-level module.
  2. `max_items_per_module <= 38`: every top-level module (and crate root) exports at most 38 items.
  3. `strict_closure`, `check_doc_hygiene`, and `undocumented_items == 0`:
     - Zero unnameable internal leaks (`veriengine_*`, non-public `vericache_*`, or accidental third-party types).
     - Zero `vericache*` or `veriengine_cuda` leakage in `veriengine` SDK signatures.
     - Zero ambiguous short-name collisions within a module and zero `Result<_, String>` returns.
     - Every exported error type implements `Debug`, `Display`, `Error`, `Send`, and `Sync`.
     - Zero undocumented `veriengine*`-defined exported items or public inherent/trait methods.
     - Zero `crate::`, `super::`, `veriengine_*`, obsolete `Parquet`/`Arrow`, or dangling `[`Type`]` doc links.
  4. Template reachability gate: every facade export must be reachable via BFS over the `rustdoc`
     JSON type-reference graph from identifiers used in `templates/**/*.rs` unioned with an explicit,
     minimal, fail-closed `ALLOWLISTED_FRONTIER_ROOTS` set.
"""

from __future__ import annotations

from collections import deque
import difflib
import json
import os
import pathlib
import re
import subprocess
import sys

from audit_core import FORBIDDEN_LEGACY_API_FILES, compute_rs_surface_units


SDK_CRATE_NAME = "veriengine"
TESTING_CRATE_NAME = "veriengine_testing"

API_INDEX_REL = pathlib.Path("veriengine/sdk/api/INDEX.md")
SDK_MODEL_REL = pathlib.Path("veriengine/sdk/api/model.rs")
SDK_POLICY_REL = pathlib.Path("veriengine/sdk/api/policy.rs")
SDK_EDGE_REL = pathlib.Path("veriengine/sdk/api/edge.rs")
SCHEMAS_DOC_REL = pathlib.Path("veriengine/sdk/api/schemas.md")
TESTING_SIM_REL = pathlib.Path("veriengine/testing/api/sim.rs")
TESTING_CPU_REL = pathlib.Path("veriengine/testing/api/cpu.rs")
TESTING_GPU_REL = pathlib.Path("veriengine/testing/api/gpu.rs")

MAX_MODULE_DEPTH = 1
MAX_ITEMS_PER_MODULE = 38

# `(cargo_package, lib_crate_name)` pairs needed for compiler rustdoc JSON generation.
# Internal Verus crates (`vericache-{tokens,kernel,drivers}`) are intentionally omitted;
# `vericache` alone defines its exact public re-export boundary.
DOC_PACKAGE_CRATES: tuple[tuple[str, str], ...] = (
    ("veriengine", "veriengine"),
    ("veriengine-testing", "veriengine_testing"),
    ("veriengine-step", "veriengine_step"),
    ("veriengine-weights", "veriengine_weights"),
    ("veriengine-opt", "veriengine_opt"),
    ("veriengine-pool", "veriengine_pool"),
    ("veriengine-contract", "veriengine_contract"),
    ("veriengine-cuda", "veriengine_cuda"),
    ("veriengine-runtime", "veriengine_runtime"),
    ("veriengine-verify", "veriengine_verify"),
    ("veriengine-bench", "veriengine_bench"),
    ("veriengine-sim", "veriengine_sim"),
    ("veriengine-cli", "veriengine_cli"),
    ("veriengine-serve", "veriengine_serve"),
    ("vericache", "vericache"),
)

SDK_MODULE_ORDER: tuple[tuple[str, str | None], ...] = (
    ("step", None),
    ("weights", None),
    ("model", None),
    ("policy", None),
    ("app", "cli"),
    ("serve", "serve"),
)

TESTING_MODULE_ORDER: tuple[tuple[str, str | None], ...] = (
    ("sim", None),
    ("pool", None),
    ("opt", None),
    ("verify", None),
    ("bench", None),
    ("gpu", "gpu"),
    ("whitebox", "gpu"),
    ("serve", "serve"),
)

# Role-scoped output file partition: `(rel_path, include_root, module_names, banner_lines)`.
SDK_ROLE_FILES: tuple[tuple[pathlib.Path, bool, tuple[str, ...], list[str]], ...] = (
    (
        SDK_MODEL_REL,
        True,
        ("step", "weights", "model"),
        [
            "// AUTO-GENERATED ROLE-SCOPED PUBLIC API HEADER for `veriengine` (`veriengine/sdk`) — DO NOT EDIT MANUALLY.",
            "// Role: Model Package Author (crate-root errors + `veriengine::{step, weights, model}`).",
            "// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.",
            "//",
            "// Default pure-CPU features (`veriengine` in `[dependencies]`, zero CUDA).",
            "// See `veriengine/sdk/api/INDEX.md` for all role headers and `veriengine/sdk/api/schemas.md` for wire schemas.",
            "",
        ],
    ),
    (
        SDK_POLICY_REL,
        False,
        ("policy",),
        [
            "// AUTO-GENERATED ROLE-SCOPED PUBLIC API HEADER for `veriengine` (`veriengine/sdk`) — DO NOT EDIT MANUALLY.",
            "// Role: Scheduling & Persistent-Cache Policy Author (`veriengine::policy`).",
            "// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.",
            "//",
            "// Default pure-CPU features (`veriengine` in `[dependencies]`, zero CUDA, zero wall-clock time).",
            "// See `veriengine/sdk/api/INDEX.md` for all role headers and `veriengine/testing/api/sim.rs` for replay/property testing.",
            "",
        ],
    ),
    (
        SDK_EDGE_REL,
        False,
        ("app", "serve"),
        [
            "// AUTO-GENERATED ROLE-SCOPED PUBLIC API HEADER for `veriengine` (`veriengine/sdk`) — DO NOT EDIT MANUALLY.",
            "// Role: Edge CLI & OpenAI HTTP/SSE Serving Integrator (`veriengine::{app, serve}`).",
            "// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.",
            "//",
            "// Optional opt-in features: `feature = \"cli\"` (`app`) and `feature = \"serve\"` (`serve`).",
            "// See `veriengine/sdk/api/INDEX.md` for all role headers.",
            "",
        ],
    ),
)

TESTING_ROLE_FILES: tuple[tuple[pathlib.Path, bool, tuple[str, ...], list[str]], ...] = (
    (
        TESTING_SIM_REL,
        False,
        ("sim",),
        [
            "// AUTO-GENERATED ROLE-SCOPED TESTING API HEADER for `veriengine-testing` (`veriengine/testing`) — DO NOT EDIT MANUALLY.",
            "// Role: Policy Simulation, Replay & Weight-Plan Tester (`veriengine_testing::sim`).",
            "// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.",
            "//",
            "// Dev-only pure-CPU facade (`[dev-dependencies]` only). Complements `veriengine/sdk/api/policy.rs`.",
            "// See `veriengine/sdk/api/INDEX.md` for all role headers.",
            "",
        ],
    ),
    (
        TESTING_CPU_REL,
        False,
        ("pool", "opt", "verify", "bench"),
        [
            "// AUTO-GENERATED ROLE-SCOPED TESTING API HEADER for `veriengine-testing` (`veriengine/testing`) — DO NOT EDIT MANUALLY.",
            "// Role: CPU Verification, Pool, Opt & Benchmarking Tester (`veriengine_testing::{pool, opt, verify, bench}`).",
            "// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.",
            "//",
            "// Dev-only pure-CPU facade (`[dev-dependencies]` only). Complements `veriengine/sdk/api/model.rs`.",
            "// See `veriengine/sdk/api/INDEX.md` for all role headers.",
            "",
        ],
    ),
    (
        TESTING_GPU_REL,
        False,
        ("gpu", "whitebox", "serve"),
        [
            "// AUTO-GENERATED ROLE-SCOPED TESTING API HEADER for `veriengine-testing` (`veriengine/testing`) — DO NOT EDIT MANUALLY.",
            "// Role: GPU Integration, Whitebox CUDA & HTTP/SSE Serve Tester (`veriengine_testing::{gpu, whitebox, serve}`).",
            "// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.",
            "//",
            "// Dev-only opt-in facade (`[dev-dependencies]` only; `feature = \"gpu\"` and `feature = \"serve\"`).",
            "// See `veriengine/sdk/api/INDEX.md` for all role headers.",
            "",
        ],
    ),
)

TIER_DIVIDERS: tuple[str, str, str] = (
    "// --- Contracts & Entrypoints ---",
    "// --- Core Types & Descriptors ---",
    "// --- Typed IDs, Constants & Errors ---",
)

TIER0_PRIMARY_HANDLES = frozenset(
    {
        "StepGraph",
        "VerifiedStepGraph",
        "WeightBindings",
        "RankAssignment",
        "ServingBindings",
        "RequestLedger",
        "BaselineScheduler",
        "BaselineSchedulerFactory",
        "ModelRuntimeBundle",
        "TextFrontend",
        "Pool",
        "GpuModelRunner",
        "Engine",
        "CacheSession",
        "RunningServer",
        "ServeConfig",
    }
)

TIER0_ENTRYPOINT_FNS = frozenset(
    {
        "verify",
        "verify_swap_graph_compatible",
        "open_cpu_test_cache",
        "register_cpu_test_stream",
        "close_cpu_test_cache",
        "evict_and_reclaim_cpu_dram",
        "apply_patch",
        "compile_recipe",
        "resolve_profile",
        "record_baseline",
        "load_builtin_corpus",
        "read_logits_baseline",
        "write_logits_baseline",
        "synthesize_workload",
        "start_server_on_addr",
        "dump_prompt_call_tensors",
        "evict_all_cold_pages_and_wipe_vmm",
        "graph_state_kinds",
        "program_call_schedule",
        "mutate_op_launches",
    }
)

TIER0_ENTRYPOINT_FN_PREFIXES: tuple[str, ...] = (
    "run_",
    "try_parse_",
    "evaluate_",
    "spawn_gpu_scheduler",
)

TIER2_ERROR_TYPES = frozenset(
    {
        "ErrorCategory",
        "Denied",
        "Diagnostic",
        "VerifyErrors",
        "RejectReason",
        "FinishReason",
        "TerminalState",
    }
)

# Minimal, explicit allowlist of `(facade_crate, mod_name, export_name)` roots reserved for
# opt-in `cli`/`serve`/`gpu` entrypoints not yet exercised by the default 1-GPU Toy template.
# Fail-closed: every entry must exist in the facade.
ALLOWLISTED_FRONTIER_ROOTS: frozenset[tuple[str, str, str]] = frozenset(
    {
        # Opt-in `feature = "cli"` pre-wired runtime bundle entrypoint (multi-GPU / custom harnesses).
        ("veriengine", "app", "run_cli_with_bundle"),
        # Opt-in `feature = "serve"` OpenAI-compatible HTTP/SSE serving CLI entrypoints
        # (BFS reaches ServeCliArgs, ServeCliDefaults, TextFrontend, ChatTemplateConfig,
        # DefaultSampling, IncrementalDetokenizer, RenderedChat, and ServeError).
        ("veriengine", "serve", "run_serve_cli"),
        ("veriengine", "serve", "run_serve_cli_with_scheduler"),
        ("veriengine", "serve", "try_parse_serve_cli_from"),
        # Opt-in `feature = "gpu"` concrete `ExecutionBackend` type for custom `Scheduler<GpuBackend>` GPU tests.
        ("veriengine_testing", "gpu", "GpuBackend"),
        # Opt-in `feature = "serve"` HTTP/SSE test server harness (BFS reaches ServeConfig and RunningServer).
        ("veriengine_testing", "serve", "start_server_on_addr"),
    }
)

SCHEMA_SECTIONS: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = (
    (
        "1. OpCandidate & OpPatch JSON Schema",
        "Single-op kernel candidate payload consumed by `veriengine sandbox --candidate`, "
        "`veriengine bench --candidate`, `veriengine verify --candidate`, and `OptRecipe` patch passes.",
        (
            ("veriengine_opt", "OpCandidate"),
            ("veriengine_opt", "OpPatch"),
            ("veriengine_opt", "PatchProvenance"),
        ),
    ),
    (
        "2. OptRecipe & GraphPass TOML/JSON Schema",
        "Declarative graph-level optimization recipe (`recipes/*.toml` or `.json`) compiled by "
        "`veriengine verify --recipe` and referenced from `ProfileManifest`.",
        (
            ("veriengine_opt", "OptRecipe"),
            ("veriengine_opt", "GraphPass"),
            ("veriengine_opt", "PatchSource"),
            ("veriengine_opt", "WhenTile"),
            ("veriengine_opt", "CallSelector"),
            ("veriengine_opt", "LaneRule"),
            ("veriengine_opt", "FusePatternSpec"),
            ("veriengine_opt", "PatternArgBinding"),
        ),
    ),
    (
        "3. ProfileManifest (`profiles/*.toml`) Schema",
        "Declarative deployment and verification profile manifest resolved by `veriengine verify --profile`, "
        "`veriengine logits --profile`, `veriengine bench --profile`, and `veriengine serve --profile`.",
        (
            ("veriengine_opt", "ProfileManifest"),
            ("veriengine_opt", "ProfileHeader"),
            ("veriengine_opt", "ProfileKind"),
            ("veriengine_opt", "BaselineSpec"),
            ("veriengine_opt", "BaselineTier"),
            ("veriengine_opt", "ProfileGates"),
        ),
    ),
    (
        "4. Embedded StepGraph IR Wire Types (Referenced by `OpPatch`)",
        "Core `veriengine::step` types serialized directly inside `OpPatch` (`modules`, `locals`, `launches`).",
        (
            ("veriengine_step", "ModuleDecl"),
            ("veriengine_step", "ModuleKind"),
            ("veriengine_step", "LocalTempDecl"),
            ("veriengine_step", "LaunchSpec"),
            ("veriengine_step", "LaunchAction"),
            ("veriengine_step", "WhenRange"),
            ("veriengine_step", "DimExpr"),
            ("veriengine_step", "KernelArg"),
            ("veriengine_step", "ScalarConst"),
            ("veriengine_step", "OpResource"),
            ("veriengine_step", "ResourceSlice"),
            ("veriengine_step", "TensorMapDecl"),
            ("veriengine_step", "SwizzleMode"),
            ("veriengine_step", "PackStruct"),
            ("veriengine_step", "PackField"),
            ("veriengine_step", "CollectiveOp"),
            ("veriengine_step", "DType"),
            ("veriengine_step", "ModuleId"),
            ("veriengine_step", "ParamIdx"),
            ("veriengine_step", "LocalIdx"),
            ("veriengine_step", "VarId"),
            ("veriengine_step", "GroupId"),
        ),
    ),
)

FORBIDDEN_CLOSURE_CRATES = frozenset(
    {
        "vericache",
        "vericache_tokens",
        "vericache_kernel",
        "vericache_drivers",
        "vericache_core",
        "vericache_transfer",
        "vericache_transfer_core",
        "vericache_foundation",
        "foundation",
        "transfer",
        "transfer_core",
        "veriengine_cuda",
    }
)
VERICACHE_FAMILY_CRATES = frozenset(
    {
        "vericache",
        "vericache_tokens",
        "vericache_kernel",
        "vericache_drivers",
        "vericache_core",
        "vericache_transfer",
        "vericache_transfer_core",
        "vericache_foundation",
        "foundation",
        "transfer",
        "transfer_core",
    }
)
ALLOWED_EXTERNAL_CLOSURE_CRATES = frozenset({"std", "core", "alloc"})
ALLOWED_STD_FROM_NAMES = frozenset({"String", "str", "PathBuf", "Path"})
ALLOWED_STD_DOC_NAMES = frozenset(
    {
        "Arc",
        "AsRef",
        "BTreeMap",
        "BTreeSet",
        "Box",
        "Clone",
        "Copy",
        "Debug",
        "Default",
        "Display",
        "Eq",
        "Err",
        "Error",
        "FnMut",
        "FnOnce",
        "From",
        "Hash",
        "Into",
        "IntoIterator",
        "Iterator",
        "NonZeroUsize",
        "None",
        "Ok",
        "Option",
        "Ord",
        "Ordering",
        "PartialEq",
        "PartialOrd",
        "Path",
        "PathBuf",
        "Result",
        "Self",
        "Send",
        "SocketAddr",
        "Some",
        "String",
        "Sync",
        "Vec",
    }
)
FORBIDDEN_INTERNAL_DOC_LINKS = frozenset(
    {
        "spawn_gpu_scheduler",
        "spawn_gpu_scheduler_with",
        "recommended_frame_size",
        "recommended_per_seq_frame_size",
        "state_specs_from_graph",
        "plan_workspace_reuse",
        "apply_patch",
        "compile_recipe",
        "resolve_profile",
    }
)
BASE_FORBIDDEN_DOC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("`crate::` internal path", re.compile(r"\bcrate::")),
    ("`super::` relative internal path", re.compile(r"\bsuper::")),
    ("`veriengine_*` internal crate name", re.compile(r"\bveriengine_[a-z0-9_]+\b")),
    ("obsolete `Parquet` reference", re.compile(r"\b[Pp]arquet\b")),
    ("obsolete `Arrow` reference", re.compile(r"\bArrow\b")),
)
ENGINE_FORBIDDEN_DOC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("internal `Engine::` reference", re.compile(r"\bEngine::")),
    ("internal `spawn_gpu_scheduler` reference", re.compile(r"\bspawn_gpu_scheduler\b")),
)
INTRA_DOC_LINK_RE = re.compile(r"\[`([^`]+)`\]")
IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
STRING_LIT_RE = re.compile(r'"(?:\\.|[^"\\])*"')

REQUIRED_ERROR_TRAITS = ("Debug", "Display", "Error", "Send", "Sync")
SUMMARY_TRAITS = (
    "Clone",
    "Copy",
    "Debug",
    "Default",
    "Display",
    "Error",
    "Eq",
    "PartialEq",
    "Ord",
    "PartialOrd",
    "Hash",
    "Serialize",
    "Deserialize",
    "Send",
    "Sync",
)
ITEM_KIND_RANK = {
    "trait": 0,
    "struct": 1,
    "reexport": 1,
    "enum": 2,
    "type_alias": 3,
    "constant": 4,
    "function": 5,
}


def run_rustdoc_json(repo_root: pathlib.Path) -> pathlib.Path:
    """Invoke `cargo doc --no-deps` with rustdoc JSON output for all facade and defining crates."""
    env = os.environ.copy()
    env["RUSTC_BOOTSTRAP"] = "1"
    env["RUSTDOCFLAGS"] = "-Z unstable-options --output-format json"
    raw_target = env.get("CARGO_TARGET_DIR")
    if raw_target:
        base_target = pathlib.Path(raw_target)
        if not base_target.is_absolute():
            base_target = (repo_root / base_target).resolve()
    else:
        base_target = repo_root / "target"
    # Isolate RUSTC_BOOTSTRAP=1 rustdoc artifacts so `cargo doc` never invalidates
    # normal `cargo check`/`clippy`/`test` fingerprints in `<base_target>/debug`.
    target_dir = base_target / "rustdoc-json"
    env["CARGO_TARGET_DIR"] = str(target_dir)
    cmd = [
        "cargo",
        "doc",
        "--no-deps",
        "--locked",
        "--manifest-path",
        str(repo_root / "Cargo.toml"),
        "--features",
        "veriengine/serve,veriengine-testing/gpu,veriengine-testing/serve",
    ]
    for pkg, _ in DOC_PACKAGE_CRATES:
        cmd.extend(["-p", pkg])
    proc = subprocess.run(cmd, cwd=repo_root, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(
            "PUBLIC API GENERATION FAILED: `cargo doc` (rustdoc JSON) failed:\n"
            f"{proc.stderr.strip()}",
            file=sys.stderr,
        )
        sys.exit(1)
    return target_dir / "doc"


class CrateDoc:
    """Indexed wrapper around a single crate's rustdoc JSON document."""

    def __init__(self, crate_name: str, data: dict):
        self.crate_name = crate_name
        self.data = data
        self.index: dict[str, dict] = data["index"]
        self.paths: dict[str, dict] = data["paths"]
        self.external_crates: dict[str, dict] = data.get("external_crates", {})
        self.by_path_kind: dict[tuple[tuple[str, ...], str], str] = {}
        self.by_path: dict[tuple[str, ...], list[tuple[str, str]]] = {}
        self.by_short_name: dict[str, list[tuple[str, str]]] = {}
        for item_id, pinfo in self.paths.items():
            if pinfo.get("crate_id") == 0 and item_id in self.index:
                path_t = tuple(pinfo["path"])
                kind = pinfo["kind"]
                self.by_path_kind[(path_t, kind)] = item_id
                self.by_path.setdefault(path_t, []).append((kind, item_id))
                if path_t:
                    self.by_short_name.setdefault(path_t[-1], []).append((kind, item_id))

    def item(self, item_id: int | str) -> dict | None:
        return self.index.get(str(item_id))

    def resolve_path_info(self, item_id: int | str) -> tuple[str, tuple[str, ...], str] | None:
        pinfo = self.paths.get(str(item_id))
        if pinfo is None:
            return None
        cid = pinfo["crate_id"]
        if cid == 0:
            cname = self.crate_name
        else:
            ext = self.external_crates.get(str(cid))
            cname = ext["name"] if ext else f"crate_{cid}"
        return cname, tuple(pinfo["path"]), pinfo["kind"]


def collect_vericache_public_exports(
    vericache_doc: CrateDoc,
) -> tuple[dict[tuple[str, tuple[str, ...]], str], set[str]]:
    """Collect every public item and re-export of `vericache`.

    Returns `(key_to_public_name, public_short_names)` keyed by `(def_crate, def_path)`.
    """
    key_to_name: dict[tuple[str, tuple[str, ...]], str] = {}
    short_names: set[str] = set()
    root_item = vericache_doc.item(vericache_doc.data["root"])
    if root_item is None:
        return key_to_name, short_names

    def walk(mod_item: dict, is_root: bool) -> None:
        for child_id in mod_item["inner"]["module"]["items"]:
            child = vericache_doc.item(child_id)
            if child is None or child.get("visibility") != "public":
                continue
            inner = child["inner"]
            if "module" in inner:
                walk(child, False)
            elif "use" in inner:
                use_info = inner["use"]
                target_id = use_info.get("id")
                if target_id is None:
                    continue
                pinfo = vericache_doc.resolve_path_info(target_id)
                if pinfo is None or pinfo[2] == "module":
                    continue
                key = (pinfo[0], pinfo[1])
                uname = use_info["name"]
                if is_root or key not in key_to_name:
                    key_to_name[key] = uname
                short_names.add(uname)
            else:
                pinfo = vericache_doc.resolve_path_info(child_id)
                if pinfo is None:
                    continue
                key = (pinfo[0], pinfo[1])
                cname = child.get("name") or pinfo[1][-1]
                if is_root or key not in key_to_name:
                    key_to_name[key] = cname
                short_names.add(cname)

    walk(root_item, True)
    return key_to_name, short_names


def first_doc_paragraph(docs: str | None) -> list[str]:
    """Extract the concise first paragraph of a rustdoc string."""
    if not docs:
        return []
    lines: list[str] = []
    for raw in docs.splitlines():
        stripped = raw.strip()
        if not stripped:
            if lines:
                break
            continue
        if stripped.startswith("```") or stripped.startswith("# "):
            break
        lines.append(stripped)
    return lines


def extract_serde_attrs(
    repo_root: pathlib.Path, file_cache: dict[pathlib.Path, list[str]], item: dict
) -> list[str]:
    """Extract immediately preceding `#[serde(...)]` lines from the item's source span."""
    span = item.get("span")
    if not span:
        return []
    filename = span.get("filename")
    begin = span.get("begin")
    if not filename or not begin:
        return []
    path = pathlib.Path(filename)
    if not path.is_absolute():
        path = repo_root / path
    if not path.is_file():
        return []
    lines = file_cache.get(path)
    if lines is None:
        lines = path.read_text(encoding="utf-8").splitlines()
        file_cache[path] = lines

    idx = begin[0] - 1
    if idx < 0 or idx >= len(lines):
        return []

    found: list[str] = []
    cur_line = lines[idx].strip()
    if cur_line.startswith("#[serde(") and cur_line.endswith("]"):
        found.append(cur_line)

    pos = idx - 1
    in_multiline_attr = False
    while pos >= 0:
        s = lines[pos].strip()
        if in_multiline_attr:
            if s.startswith("#["):
                in_multiline_attr = False
                if s.startswith("#[serde("):
                    found.append(s)
            pos -= 1
            continue
        if not s:
            break
        if s.startswith("#[serde(") and s.endswith("]"):
            found.append(s)
            pos -= 1
            continue
        if s.startswith("#[") and s.endswith("]"):
            pos -= 1
            continue
        if s.startswith("///") or s.startswith("//"):
            pos -= 1
            continue
        if s.endswith(")]"):
            in_multiline_attr = True
            pos -= 1
            continue
        break

    found.reverse()
    return found


def classify_semantic_tier(export_name: str, kind: str) -> int:
    """Classify an exported item into topological tier 0, 1, or 2."""
    if kind == "trait":
        return 0
    if kind == "struct" and (
        export_name.endswith("Builder") or export_name in TIER0_PRIMARY_HANDLES
    ):
        return 0
    if kind == "function" and (
        export_name in TIER0_ENTRYPOINT_FNS
        or export_name.startswith(TIER0_ENTRYPOINT_FN_PREFIXES)
    ):
        return 0

    if kind == "constant":
        return 2
    if (
        export_name.endswith(("Id", "Idx", "Error"))
        or export_name in TIER2_ERROR_TYPES
    ):
        return 2

    return 1


def topological_sort_key(entry: tuple[str, str, CrateDoc | None, dict, tuple[str, tuple[str, ...]]]) -> tuple[int, int, str]:
    export_name, kind, _crate, _item, _key = entry
    tier = classify_semantic_tier(export_name, kind)
    if tier == 2:
        if export_name.endswith(("Id", "Idx")):
            sub_rank = 0
        elif kind == "constant":
            sub_rank = 1
        else:
            sub_rank = 2
        return (tier, sub_rank, export_name)
    return (tier, ITEM_KIND_RANK.get(kind, 99), export_name)


def _is_veriengine_crate(crate_name: str) -> bool:
    return crate_name == "veriengine" or crate_name.startswith("veriengine_")


class HeaderRenderer:
    """Renders role-scoped facade headers and enforces structural, closure, and doc redlines."""

    def __init__(
        self,
        docs: dict[str, CrateDoc],
        *,
        facade_crate: str,
        module_order: tuple[tuple[str, str | None], ...],
        strict_closure: bool,
        check_doc_hygiene: bool,
        check_undocumented: bool,
        forbid_engine_doc: bool,
        forbidden_crates: frozenset[str],
        cross_facade_keys: set[tuple[str, tuple[str, ...]]] | None = None,
        extra_doc_short_names: set[str] | None = None,
        vericache_public_map: dict[tuple[str, tuple[str, ...]], str] | None = None,
    ):
        self.docs = docs
        self.facade_crate = facade_crate
        self.sdk = docs[facade_crate]
        self.module_order = module_order
        self.strict_closure = strict_closure
        self.check_doc_hygiene = check_doc_hygiene
        self.check_undocumented = check_undocumented
        self.forbid_engine_doc = forbid_engine_doc
        self.forbidden_crates = forbidden_crates
        self.cross_facade_keys: set[tuple[str, tuple[str, ...]]] = (
            set(cross_facade_keys) if cross_facade_keys else set()
        )
        self.extra_doc_short_names: set[str] = (
            set(extra_doc_short_names) if extra_doc_short_names else set()
        )
        self.vericache_public_map: dict[tuple[str, tuple[str, ...]], str] = (
            dict(vericache_public_map) if vericache_public_map else {}
        )

        # Exported canonical keys `(defining_crate, canonical_path_tuple)`.
        self.exported_keys: set[tuple[str, tuple[str, ...]]] = set()
        self.exported_names: dict[tuple[str, tuple[str, ...]], str] = {}
        self.exported_short_names: set[str] = set()
        # Every exported item in `(facade_crate, mod_name, export_name)` -> canonical key.
        self.export_entries: list[tuple[str, str, tuple[str, tuple[str, ...]]]] = []
        # Directed type-reference graph: `src_key -> set[target_key]`.
        self.type_deps: dict[tuple[str, tuple[str, ...]], set[tuple[str, tuple[str, ...]]]] = {}
        # Collected per-module export tuples after `collect()`.
        self.root_exports: list[tuple[str, str, CrateDoc | None, dict, tuple[str, tuple[str, ...]]]] = []
        self.module_exports: dict[
            str,
            tuple[str | None, dict, list[tuple[str, str, CrateDoc | None, dict, tuple[str, tuple[str, ...]]]]],
        ] = {}
        self.closure_errors: list[str] = []

        self._current_mod: str = ""
        self._current_item_key: tuple[str, tuple[str, ...]] | None = None
        self._module_short_names: dict[str, set[tuple[str, tuple[str, ...]]]] = {}
        self._collected = False

    def _ctx_label(self, mod_name: str, item_name: str = "") -> str:
        if mod_name:
            return f"{self.facade_crate}::{mod_name}::{item_name}" if item_name else f"{self.facade_crate}::{mod_name}"
        return f"{self.facade_crate}::{item_name}" if item_name else self.facade_crate

    def _emit_doc_lines(
        self,
        docs: str | None,
        indent: str,
        context: str,
        out: list[str],
        *,
        require_doc: bool = False,
        check_hygiene: bool = True,
    ) -> None:
        para = first_doc_paragraph(docs)
        if require_doc and self.check_undocumented and not para:
            self.closure_errors.append(
                f"{context}: missing required public doc comment (`undocumented_items == 0`)"
            )
        for line in para:
            if check_hygiene and self.check_doc_hygiene:
                self._check_doc_line(line, context)
            out.append(f"{indent}/// {line}")

    def _check_doc_line(self, line: str, context: str) -> None:
        patterns = list(BASE_FORBIDDEN_DOC_PATTERNS)
        if self.forbid_engine_doc:
            patterns.extend(ENGINE_FORBIDDEN_DOC_PATTERNS)
        for label, pat in patterns:
            if pat.search(line):
                self.closure_errors.append(
                    f"{context}: public doc contains forbidden {label}: `{line}`"
                )

        allowed_short = self.exported_short_names | self.extra_doc_short_names | ALLOWED_STD_DOC_NAMES
        for match in INTRA_DOC_LINK_RE.finditer(line):
            target = match.group(1).strip()
            if not target:
                continue
            if target.startswith("veriengine::"):
                continue
            if target.startswith("vericache::"):
                if "vericache" in self.forbidden_crates:
                    self.closure_errors.append(
                        f"{context}: public doc intra-doc link `[`{target}`]` references "
                        "forbidden `vericache` crate"
                    )
                continue
            cleaned = target.split("<", 1)[0].split("(", 1)[0].strip()
            head = cleaned.split("::", 1)[0].strip()
            if not head or head == "Self":
                continue
            if head[0].isupper():
                if head not in allowed_short:
                    self.closure_errors.append(
                        f"{context}: public doc intra-doc link `[`{target}`]` references "
                        f"unexported type/trait `{head}`"
                    )
            elif head in FORBIDDEN_INTERNAL_DOC_LINKS and head not in allowed_short:
                self.closure_errors.append(
                    f"{context}: public doc intra-doc link `[`{target}`]` references "
                    f"internal/testing symbol `{head}`"
                )

    def _collect_exports_from_module(
        self,
        mod_item: dict,
        mod_name: str,
        *,
        is_root: bool,
    ) -> list[tuple[str, str, CrateDoc | None, dict, tuple[str, tuple[str, ...]]]]:
        """Return sorted `(export_name, kind, def_crate, def_item, canonical_key)` for `mod_item`."""
        resolved: list[tuple[str, str, CrateDoc | None, dict, tuple[str, tuple[str, ...]]]] = []
        seen: set[tuple[str, str]] = set()
        for child_id in mod_item["inner"]["module"]["items"]:
            child = self.sdk.item(child_id)
            if child is None or child.get("visibility") != "public":
                continue
            inner = child["inner"]
            if "module" in inner:
                if not is_root:
                    self.closure_errors.append(
                        f"{self._ctx_label(mod_name, child.get('name') or '<mod>')}: "
                        f"nested `pub mod` violates `max_module_depth <= {MAX_MODULE_DEPTH}`"
                    )
                continue
            if "use" not in inner:
                kind = next(iter(inner.keys()))
                name = child.get("name") or ""
                key = (name, kind)
                if key not in seen:
                    seen.add(key)
                    pinfo = self.sdk.resolve_path_info(child_id)
                    canon_key = (pinfo[0], pinfo[1]) if pinfo is not None else (self.facade_crate, (self.facade_crate, name))
                    self.exported_keys.add(canon_key)
                    self.exported_names[canon_key] = name
                    self.exported_short_names.add(name)
                    self.export_entries.append((mod_name, name, canon_key))
                    resolved.append((name, kind, self.sdk, child, canon_key))
                continue

            use_info = inner["use"]
            target_id = use_info.get("id")
            if target_id is None:
                continue
            pinfo = self.sdk.resolve_path_info(target_id)
            if pinfo is None:
                continue
            def_crate_name, def_path, kind = pinfo
            if kind == "module":
                self.closure_errors.append(
                    f"{self._ctx_label(mod_name, use_info['name'])}: "
                    f"re-exported module violates `max_module_depth <= {MAX_MODULE_DEPTH}`"
                )
                continue

            canon_key = (def_crate_name, def_path)
            export_name = use_info["name"]

            def_crate = self.docs.get(def_crate_name)
            if def_crate is None:
                if (
                    canon_key in self.vericache_public_map
                    and def_crate_name not in self.forbidden_crates
                ):
                    dedup_key = (export_name, "reexport")
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    self.exported_keys.add(canon_key)
                    self.exported_names[canon_key] = export_name
                    self.exported_short_names.add(export_name)
                    self.export_entries.append((mod_name, export_name, canon_key))
                    vc_name = self.vericache_public_map[canon_key]
                    resolved.append(
                        (
                            export_name,
                            "reexport",
                            None,
                            {"vericache_target": vc_name, "orig_kind": kind},
                            canon_key,
                        )
                    )
                    continue
                self.closure_errors.append(
                    f"{self._ctx_label(mod_name, export_name)}: re-export points to undocumented "
                    f"crate `{def_crate_name}` (`{'::'.join(def_path)}`)"
                )
                continue

            def_id = def_crate.by_path_kind.get((def_path, kind))
            if def_id is None:
                matches = def_crate.by_path.get(def_path, [])
                def_id = next((iid for _, iid in matches), None)
            if def_id is None:
                self.closure_errors.append(
                    f"{self._ctx_label(mod_name, export_name)}: could not locate "
                    f"`{def_crate_name}::{'::'.join(def_path)}` ({kind}) in `{def_crate_name}.json`"
                )
                continue
            def_item = def_crate.item(def_id)
            assert def_item is not None
            actual_kind = next(iter(def_item["inner"].keys()))
            dedup_key = (export_name, actual_kind)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            self.exported_keys.add(canon_key)
            self.exported_names[canon_key] = export_name
            self.exported_short_names.add(export_name)
            self.export_entries.append((mod_name, export_name, canon_key))
            resolved.append((export_name, actual_kind, def_crate, def_item, canon_key))

        if len(resolved) > MAX_ITEMS_PER_MODULE:
            scope = self._ctx_label(mod_name)
            self.closure_errors.append(
                f"{scope}: exports {len(resolved)} items, exceeding "
                f"`max_items_per_module <= {MAX_ITEMS_PER_MODULE}`"
            )

        resolved.sort(key=topological_sort_key)
        return resolved

    def collect(self) -> None:
        """Pass 1: discover crate-root and top-level module exports and enforce module redlines."""
        if self._collected:
            return
        self._collected = True

        root_item = self.sdk.item(self.sdk.data["root"])
        assert root_item is not None

        self.root_exports = self._collect_exports_from_module(root_item, "", is_root=True)

        top_mods: dict[str, dict] = {}
        for cid in root_item["inner"]["module"]["items"]:
            citem = self.sdk.item(cid)
            if citem is not None and citem.get("visibility") == "public" and "module" in citem["inner"]:
                top_mods[citem["name"]] = citem

        for mod_name, feat in self.module_order:
            mod_item = top_mods.get(mod_name)
            if mod_item is None:
                self.closure_errors.append(
                    f"expected top-level module `{self.facade_crate}::{mod_name}` not found"
                )
                continue
            exports = self._collect_exports_from_module(mod_item, mod_name, is_root=False)
            self.module_exports[mod_name] = (feat, mod_item, exports)

        known_mods = {m for m, _ in self.module_order}
        for extra in sorted(set(top_mods) - known_mods):
            self.closure_errors.append(
                f"unregistered top-level module `{self.facade_crate}::{extra}`: add it to "
                "`gen_public_api.py`"
            )

    def _check_path_ref(
        self, crate: CrateDoc, item_id: int | str, context: str
    ) -> tuple[str, tuple[str, ...], str] | None:
        pinfo = crate.resolve_path_info(item_id)
        if pinfo is None:
            return None
        target_crate, target_path, kind = pinfo
        if kind in ("primitive", "assoc_type", "assoc_const", "variant", "macro", "module"):
            return pinfo

        target_key = (target_crate, target_path)
        if self._current_item_key is not None and target_key != self._current_item_key:
            self.type_deps.setdefault(self._current_item_key, set()).add(target_key)

        if self.strict_closure:
            if target_crate in self.forbidden_crates:
                self.closure_errors.append(
                    f"{context}: forbidden internal type `{'::'.join(target_path)}` "
                    f"leaked into `{self.facade_crate}` public API"
                )
                return pinfo

            in_facade = target_key in self.exported_keys or target_key in self.cross_facade_keys
            if not in_facade and target_crate not in ALLOWED_EXTERNAL_CLOSURE_CRATES:
                if _is_veriengine_crate(target_crate):
                    self.closure_errors.append(
                        f"{context}: unexported internal type `{'::'.join(target_path)}` "
                        f"referenced in `{self.facade_crate}` public signature"
                    )
                elif target_crate in VERICACHE_FAMILY_CRATES:
                    self.closure_errors.append(
                        f"{context}: non-public internal `vericache` type `{'::'.join(target_path)}` "
                        f"(from `{target_crate}`) leaked into `{self.facade_crate}` public API"
                    )
                else:
                    self.closure_errors.append(
                        f"{context}: third-party type `{'::'.join(target_path)}` from crate "
                        f"`{target_crate}` leaked into `{self.facade_crate}` public API"
                    )

            if kind in ("struct", "enum", "trait", "type_alias"):
                short = target_path[-1]
                canon_crate = "std" if target_crate in ("std", "core", "alloc") else target_crate
                self._module_short_names.setdefault(short, set()).add((canon_crate, target_path[1:]))
        return pinfo

    def _short_path(self, path_str: str) -> str:
        return path_str.rsplit("::", 1)[-1]

    def render_generic_args(
        self, crate: CrateDoc, args: dict | None, context: str
    ) -> str:
        if not args:
            return ""
        if "angle_bracketed" in args:
            ab = args["angle_bracketed"]
            parts: list[str] = []
            for a in ab.get("args", []):
                if "lifetime" in a:
                    parts.append(a["lifetime"])
                elif "type" in a:
                    parts.append(self.render_type(crate, a["type"], context))
                elif "const" in a:
                    c = a["const"]
                    parts.append(c.get("value") or c.get("expr") or "_")
                elif "infer" in a:
                    parts.append("_")
            for c in ab.get("constraints", []):
                cname = c["name"]
                cargs = self.render_generic_args(crate, c.get("args"), context)
                binding = c["binding"]
                if "equality" in binding:
                    eq = binding["equality"]
                    if "type" in eq:
                        rhs = self.render_type(crate, eq["type"], context)
                    else:
                        rhs = str(eq)
                    parts.append(f"{cname}{cargs} = {rhs}")
                elif "constraint" in binding:
                    bstr = self.render_bounds(crate, binding["constraint"], context)
                    parts.append(f"{cname}{cargs}: {bstr}")
            return f"<{', '.join(parts)}>" if parts else ""
        if "parenthesized" in args:
            pa = args["parenthesized"]
            ins = ", ".join(self.render_type(crate, t, context) for t in pa.get("inputs", []))
            out = pa.get("output")
            if out is not None:
                return f"({ins}) -> {self.render_type(crate, out, context)}"
            return f"({ins})"
        return ""

    def _is_std_string_type(self, crate: CrateDoc, ty: dict) -> bool:
        rp = ty.get("resolved_path")
        if not rp or rp.get("id") is None:
            return False
        pinfo = crate.resolve_path_info(rp["id"])
        if pinfo is None:
            return False
        target_crate, target_path, _ = pinfo
        return target_crate in ("alloc", "std") and target_path[-1] == "String"

    def _check_result_not_string(
        self,
        crate: CrateDoc,
        pinfo: tuple[str, tuple[str, ...], str] | None,
        args: dict | None,
        context: str,
    ) -> None:
        if not self.strict_closure:
            return
        if pinfo is None or not args or "angle_bracketed" not in args:
            return
        target_crate, target_path, _ = pinfo
        if target_crate not in ("core", "std") or target_path[-1] != "Result":
            return
        type_args = [a["type"] for a in args["angle_bracketed"].get("args", []) if "type" in a]
        if len(type_args) >= 2 and self._is_std_string_type(crate, type_args[1]):
            self.closure_errors.append(
                f"{context}: public API signature must not expose `Result<_, String>`; "
                "use a structured error type"
            )

    def render_path(self, crate: CrateDoc, p: dict, context: str) -> str:
        pinfo = None
        if "id" in p and p["id"] is not None:
            pinfo = self._check_path_ref(crate, p["id"], context)
        self._check_result_not_string(crate, pinfo, p.get("args"), context)
        name = self._short_path(p["path"])
        args = self.render_generic_args(crate, p.get("args"), context)
        return f"{name}{args}"

    def render_bound(self, crate: CrateDoc, b: dict, context: str) -> str:
        if "trait_bound" in b:
            tb = b["trait_bound"]
            mod = tb.get("modifier", "none")
            prefix = "?" if mod == "maybe" else ("~const " if mod == "maybe_const" else "")
            gp = tb.get("generic_params") or []
            for_lt = ""
            if gp:
                names = [p["name"] for p in gp]
                for_lt = f"for<{', '.join(names)}> "
            return f"{for_lt}{prefix}{self.render_path(crate, tb['trait'], context)}"
        if "outlives" in b:
            return b["outlives"]
        if "use" in b:
            return f"use<{', '.join(b['use'])}>"
        return "_"

    def render_bounds(self, crate: CrateDoc, bounds: list[dict], context: str) -> str:
        return " + ".join(self.render_bound(crate, b, context) for b in bounds)

    def render_type(self, crate: CrateDoc, ty: dict, context: str) -> str:
        if "resolved_path" in ty:
            return self.render_path(crate, ty["resolved_path"], context)
        if "dyn_trait" in ty:
            dt = ty["dyn_trait"]
            parts: list[str] = []
            for poly in dt.get("traits", []):
                gp = poly.get("generic_params") or []
                for_lt = f"for<{', '.join(p['name'] for p in gp)}> " if gp else ""
                parts.append(f"{for_lt}{self.render_path(crate, poly['trait'], context)}")
            if dt.get("lifetime"):
                parts.append(dt["lifetime"])
            return f"dyn {' + '.join(parts)}"
        if "generic" in ty:
            return ty["generic"]
        if "primitive" in ty:
            return ty["primitive"]
        if "function_pointer" in ty:
            fp = ty["function_pointer"]
            sig = fp["sig"]
            ins = ", ".join(self.render_type(crate, t, context) for _, t in sig["inputs"])
            out = sig.get("output")
            ret = f" -> {self.render_type(crate, out, context)}" if out is not None else ""
            return f"fn({ins}){ret}"
        if "tuple" in ty:
            elems = [self.render_type(crate, t, context) for t in ty["tuple"]]
            if len(elems) == 1:
                return f"({elems[0]},)"
            return f"({', '.join(elems)})"
        if "slice" in ty:
            return f"[{self.render_type(crate, ty['slice'], context)}]"
        if "array" in ty:
            arr = ty["array"]
            return f"[{self.render_type(crate, arr['type'], context)}; {arr['len']}]"
        if "pat" in ty:
            return self.render_type(crate, ty["pat"]["type"], context)
        if "impl_trait" in ty:
            return f"impl {self.render_bounds(crate, ty['impl_trait'], context)}"
        if "infer" in ty:
            return "_"
        if "raw_pointer" in ty:
            rp = ty["raw_pointer"]
            mut = "mut" if rp["is_mutable"] else "const"
            return f"*{mut} {self.render_type(crate, rp['type'], context)}"
        if "borrowed_ref" in ty:
            br = ty["borrowed_ref"]
            lt = f"{br['lifetime']} " if br.get("lifetime") else ""
            mut = "mut " if br["is_mutable"] else ""
            return f"&{lt}{mut}{self.render_type(crate, br['type'], context)}"
        if "qualified_path" in ty:
            qp = ty["qualified_path"]
            self_ty = self.render_type(crate, qp["self_type"], context)
            tr = qp.get("trait")
            args = self.render_generic_args(crate, qp.get("args"), context)
            if tr and tr.get("path"):
                tr_str = self.render_path(crate, tr, context)
                return f"<{self_ty} as {tr_str}>::{qp['name']}{args}"
            return f"{self_ty}::{qp['name']}{args}"
        return "_"

    def render_generics(
        self, crate: CrateDoc, generics: dict, context: str
    ) -> tuple[str, str]:
        params: list[str] = []
        for p in generics.get("params", []):
            kind = p["kind"]
            if "lifetime" in kind:
                outlives = kind["lifetime"].get("outlives") or []
                suffix = f": {' + '.join(outlives)}" if outlives else ""
                params.append(f"{p['name']}{suffix}")
            elif "type" in kind:
                tk = kind["type"]
                if tk.get("is_synthetic"):
                    continue
                bounds = tk.get("bounds") or []
                bstr = f": {self.render_bounds(crate, bounds, context)}" if bounds else ""
                dstr = (
                    f" = {self.render_type(crate, tk['default'], context)}"
                    if tk.get("default") is not None
                    else ""
                )
                params.append(f"{p['name']}{bstr}{dstr}")
            elif "const" in kind:
                ck = kind["const"]
                tstr = self.render_type(crate, ck["type"], context)
                dstr = f" = {ck['default']}" if ck.get("default") is not None else ""
                params.append(f"const {p['name']}: {tstr}{dstr}")
        g_str = f"<{', '.join(params)}>" if params else ""

        preds: list[str] = []
        for wp in generics.get("where_predicates", []):
            if "bound_predicate" in wp:
                bp = wp["bound_predicate"]
                tstr = self.render_type(crate, bp["type"], context)
                bstr = self.render_bounds(crate, bp["bounds"], context)
                if bstr:
                    preds.append(f"{tstr}: {bstr}")
            elif "lifetime_predicate" in wp:
                lp = wp["lifetime_predicate"]
                if lp.get("outlives"):
                    preds.append(f"{lp['lifetime']}: {' + '.join(lp['outlives'])}")
            elif "eq_predicate" in wp:
                ep = wp["eq_predicate"]
                lhs = self.render_type(crate, ep["lhs"], context)
                rhs_d = ep["rhs"]
                rhs = (
                    self.render_type(crate, rhs_d["type"], context)
                    if "type" in rhs_d
                    else str(rhs_d)
                )
                preds.append(f"{lhs} = {rhs}")
        w_str = f" where {', '.join(preds)}" if preds else ""
        return g_str, w_str

    def render_fn_sig(
        self,
        crate: CrateDoc,
        name: str,
        fn_item: dict,
        context: str,
        *,
        is_pub: bool,
    ) -> str:
        fn = fn_item["inner"]["function"]
        hdr = fn["header"]
        quals: list[str] = []
        if is_pub:
            quals.append("pub")
        if hdr.get("is_const"):
            quals.append("const")
        if hdr.get("is_async"):
            quals.append("async")
        if hdr.get("is_unsafe"):
            quals.append("unsafe")
        g_str, w_str = self.render_generics(crate, fn["generics"], context)
        inputs: list[str] = []
        for idx, (pname, pty) in enumerate(fn["sig"]["inputs"]):
            if idx == 0 and pname == "self":
                if pty == {"generic": "Self"}:
                    inputs.append("self")
                    continue
                if "borrowed_ref" in pty and pty["borrowed_ref"]["type"] == {"generic": "Self"}:
                    br = pty["borrowed_ref"]
                    lt = f"{br['lifetime']} " if br.get("lifetime") else ""
                    mut = "mut " if br["is_mutable"] else ""
                    inputs.append(f"&{lt}{mut}self")
                    continue
            inputs.append(f"{pname}: {self.render_type(crate, pty, context)}")
        out_ty = fn["sig"].get("output")
        ret = f" -> {self.render_type(crate, out_ty, context)}" if out_ty is not None else ""
        prefix = f"{' '.join(quals)} " if quals else ""
        return f"{prefix}fn {name}{g_str}({', '.join(inputs)}){ret}{w_str};"

    def collect_trait_summary(self, crate: CrateDoc, impl_ids: list[int]) -> list[str]:
        found: set[str] = set()
        for iid in impl_ids:
            imp_item = crate.item(iid)
            if imp_item is None or "impl" not in imp_item["inner"]:
                continue
            imp = imp_item["inner"]["impl"]
            if imp.get("is_negative"):
                continue
            tr = imp.get("trait")
            if tr is None:
                continue
            tname = self._short_path(tr["path"])
            if tname in SUMMARY_TRAITS:
                found.add(tname)
        return [t for t in SUMMARY_TRAITS if t in found]

    def _type_is_visible_for_from_or_op(self, crate: CrateDoc, ty: dict) -> bool:
        """Return True when `ty` only references primitives, visible facade types, or string/path std types."""
        if "primitive" in ty or "generic" in ty:
            return True
        if "borrowed_ref" in ty:
            return self._type_is_visible_for_from_or_op(crate, ty["borrowed_ref"]["type"])
        if "slice" in ty:
            return self._type_is_visible_for_from_or_op(crate, ty["slice"])
        if "array" in ty:
            return self._type_is_visible_for_from_or_op(crate, ty["array"]["type"])
        if "tuple" in ty:
            return all(self._type_is_visible_for_from_or_op(crate, t) for t in ty["tuple"])
        if "resolved_path" in ty:
            rp = ty["resolved_path"]
            if rp.get("id") is None:
                return False
            pinfo = crate.resolve_path_info(rp["id"])
            if pinfo is None:
                return False
            tcrate, tpath, _ = pinfo
            if tcrate in self.forbidden_crates:
                return False
            key = (tcrate, tpath)
            ok_root = (
                key in self.exported_keys
                or key in self.cross_facade_keys
                or (tcrate in ALLOWED_EXTERNAL_CLOSURE_CRATES and tpath[-1] in ALLOWED_STD_FROM_NAMES)
            )
            if not ok_root:
                return False
            args = rp.get("args")
            if args and "angle_bracketed" in args:
                for a in args["angle_bracketed"].get("args", []):
                    if "type" in a and not self._type_is_visible_for_from_or_op(crate, a["type"]):
                        return False
            return True
        return False

    def render_key_trait_impls(
        self,
        crate: CrateDoc,
        item: dict,
        type_name: str,
        impl_ids: list[int],
        indent: str,
        out: list[str],
    ) -> None:
        """Render key trait impls (exported facade traits, visible `From<T>`, `Add`/`Mul`)."""
        self_pinfo = crate.resolve_path_info(item["id"])
        self_key = (self_pinfo[0], self_pinfo[1]) if self_pinfo is not None else None
        rendered: list[tuple[int, str]] = []
        seen_lines: set[str] = set()
        for iid in impl_ids:
            imp_item = crate.item(iid)
            if imp_item is None or "impl" not in imp_item["inner"]:
                continue
            imp = imp_item["inner"]["impl"]
            if imp.get("is_negative") or imp.get("is_synthetic") or imp.get("blanket_impl") is not None:
                continue
            for_ty = imp.get("for")
            if self_key is not None and isinstance(for_ty, dict) and "resolved_path" in for_ty:
                fp_id = for_ty["resolved_path"].get("id")
                fp_info = crate.resolve_path_info(fp_id) if fp_id is not None else None
                if fp_info is not None and (fp_info[0], fp_info[1]) != self_key:
                    continue
            tr = imp.get("trait")
            if tr is None or tr.get("id") is None:
                continue
            tr_pinfo = crate.resolve_path_info(tr["id"])
            if tr_pinfo is None:
                continue
            tr_crate, tr_path, _ = tr_pinfo
            tr_short = tr_path[-1]
            tr_key = (tr_crate, tr_path)

            rank: int | None = None
            if tr_key in self.exported_keys or (
                tr_key in self.cross_facade_keys and _is_veriengine_crate(tr_crate)
            ):
                rank = 0
            elif tr_crate in ALLOWED_EXTERNAL_CLOSURE_CRATES and tr_short == "From":
                ab = (tr.get("args") or {}).get("angle_bracketed") or {}
                targs = [a["type"] for a in ab.get("args", []) if "type" in a]
                if len(targs) == 1 and self._type_is_visible_for_from_or_op(crate, targs[0]):
                    rank = 1
            elif tr_crate in ALLOWED_EXTERNAL_CLOSURE_CRATES and tr_short in ("Add", "Mul"):
                ab = (tr.get("args") or {}).get("angle_bracketed") or {}
                targs = [a["type"] for a in ab.get("args", []) if "type" in a]
                if all(self._type_is_visible_for_from_or_op(crate, t) for t in targs):
                    rank = 2 if tr_short == "Add" else 3

            if rank is None:
                continue

            ctx = f"{type_name} as {tr_short}"
            g_str, w_str = self.render_generics(crate, imp.get("generics", {}), ctx)
            tr_str = self.render_path(crate, tr, ctx)
            target_str = (
                self.render_type(crate, for_ty, ctx) if for_ty is not None else type_name
            )

            assoc_types: list[str] = []
            for mid in imp.get("items", []):
                mitem = crate.item(mid)
                if mitem is None or "assoc_type" not in mitem["inner"]:
                    continue
                at = mitem["inner"]["assoc_type"]
                if at.get("type") is None:
                    continue
                at_name = mitem.get("name") or ""
                ag_str, aw_str = self.render_generics(crate, at.get("generics", {}), ctx)
                rhs = self.render_type(crate, at["type"], ctx)
                assoc_types.append(f"type {at_name}{ag_str}{aw_str} = {rhs};")

            if assoc_types:
                body = " ".join(assoc_types)
                line = f"impl{g_str} {tr_str} for {target_str}{w_str} {{ {body} }}"
            else:
                line = f"impl{g_str} {tr_str} for {target_str}{w_str} {{}}"

            if line not in seen_lines:
                seen_lines.add(line)
                rendered.append((rank, line))

        rendered.sort(key=lambda pair: (pair[0], pair[1]))
        for _, line in rendered:
            out.append(f"{indent}{line}")

    def render_inherent_impls(
        self,
        crate: CrateDoc,
        type_name: str,
        impl_ids: list[int],
        indent: str,
        out: list[str],
    ) -> None:
        is_veriengine_def = _is_veriengine_crate(crate.crate_name)
        groups: dict[str, list[tuple[str, str, str | None, str]]] = {}
        group_order: list[str] = []
        for iid in impl_ids:
            imp_item = crate.item(iid)
            if imp_item is None or "impl" not in imp_item["inner"]:
                continue
            imp = imp_item["inner"]["impl"]
            if imp.get("trait") is not None:
                continue
            g_str, w_str = self.render_generics(crate, imp.get("generics", {}), type_name)
            for_ty = imp.get("for")
            target_str = (
                self.render_type(crate, for_ty, type_name) if for_ty is not None else type_name
            )
            header = f"impl{g_str} {target_str}{w_str}"
            for mid in imp.get("items", []):
                mitem = crate.item(mid)
                if mitem is None or mitem.get("visibility") != "public":
                    continue
                minner = mitem["inner"]
                mname = mitem.get("name") or ""
                ctx = f"{self._ctx_label(self._current_mod, type_name)}::{mname}"
                if "function" in minner:
                    sig = self.render_fn_sig(crate, mname, mitem, ctx, is_pub=True)
                    entry = ("function", mname, mitem.get("docs"), sig)
                elif "assoc_const" in minner:
                    ac = minner["assoc_const"]
                    tstr = self.render_type(crate, ac["type"], ctx)
                    val = f" = {ac['value']}" if ac.get("value") else ""
                    entry = ("assoc_const", mname, mitem.get("docs"), f"pub const {mname}: {tstr}{val};")
                else:
                    continue
                if header not in groups:
                    groups[header] = []
                    group_order.append(header)
                groups[header].append(entry)
        for header in group_order:
            out.append(f"{indent}{header} {{")
            for mkind, mname, mdocs, sig in groups[header]:
                ctx = f"{self._ctx_label(self._current_mod, type_name)}::{mname}"
                self._emit_doc_lines(
                    mdocs,
                    f"{indent}    ",
                    ctx,
                    out,
                    require_doc=is_veriengine_def and mkind == "function",
                    check_hygiene=is_veriengine_def,
                )
                out.append(f"{indent}    {sig}")
            out.append(f"{indent}}}")

    def _check_error_traits(self, export_name: str, traits: list[str]) -> None:
        if not self.strict_closure:
            return
        if not (export_name.endswith("Error") or "Error" in traits):
            return
        missing = [t for t in REQUIRED_ERROR_TRAITS if t not in traits]
        if missing:
            self.closure_errors.append(
                f"{self._ctx_label(self._current_mod, export_name)}: public error type is "
                f"missing required trait impl(s): {', '.join(missing)}"
            )

    def render_item(
        self,
        export_name: str,
        kind: str,
        crate: CrateDoc | None,
        item: dict,
        canon_key: tuple[str, tuple[str, ...]],
        indent: str,
        out: list[str],
    ) -> None:
        self._current_item_key = canon_key
        ctx_prefix = self._ctx_label(self._current_mod, export_name)

        if kind == "reexport":
            vc_target = item["vericache_target"]
            out.append(f"{indent}/// Re-exported from `vericache::{vc_target}`.")
            if vc_target == export_name:
                out.append(f"{indent}pub use vericache::{vc_target};")
            else:
                out.append(f"{indent}pub use vericache::{vc_target} as {export_name};")
            self._current_item_key = None
            return

        assert crate is not None
        is_veriengine_def = _is_veriengine_crate(crate.crate_name)
        inner = item["inner"]
        self._emit_doc_lines(
            item.get("docs"),
            indent,
            ctx_prefix,
            out,
            require_doc=is_veriengine_def,
            check_hygiene=is_veriengine_def,
        )

        if kind == "struct":
            st = inner["struct"]
            impl_ids = st.get("impls", [])
            traits = self.collect_trait_summary(crate, impl_ids)
            self._check_error_traits(export_name, traits)
            if traits:
                out.append(f"{indent}// traits: {', '.join(traits)}")
            if "non_exhaustive" in item.get("attrs", []):
                out.append(f"{indent}#[non_exhaustive]")
            g_str, w_str = self.render_generics(crate, st["generics"], ctx_prefix)
            sk = st["kind"]
            if sk == "unit":
                out.append(f"{indent}pub struct {export_name}{g_str}{w_str};")
            elif "tuple" in sk:
                elems: list[str] = []
                for fid in sk["tuple"]:
                    if fid is None:
                        elems.append("/* private */")
                    else:
                        fitem = crate.item(fid)
                        assert fitem is not None
                        fty = self.render_type(
                            crate, fitem["inner"]["struct_field"], ctx_prefix
                        )
                        elems.append(f"pub {fty}")
                out.append(f"{indent}pub struct {export_name}{g_str}({', '.join(elems)}){w_str};")
            elif "plain" in sk:
                plain = sk["plain"]
                fields = plain["fields"]
                stripped = plain.get("has_stripped_fields", False)
                if not fields and stripped:
                    out.append(f"{indent}pub struct {export_name}{g_str}{w_str} {{ /* opaque */ }}")
                elif not fields:
                    out.append(f"{indent}pub struct {export_name}{g_str}{w_str} {{}}")
                else:
                    out.append(f"{indent}pub struct {export_name}{g_str}{w_str} {{")
                    for fid in fields:
                        fitem = crate.item(fid)
                        if fitem is None:
                            continue
                        fname = fitem["name"]
                        fty = self.render_type(
                            crate, fitem["inner"]["struct_field"], f"{ctx_prefix}.{fname}"
                        )
                        out.append(f"{indent}    pub {fname}: {fty},")
                    if stripped:
                        out.append(f"{indent}    // ... private fields")
                    out.append(f"{indent}}}")
            self.render_inherent_impls(crate, export_name, impl_ids, indent, out)
            self.render_key_trait_impls(crate, item, export_name, impl_ids, indent, out)

        elif kind == "enum":
            en = inner["enum"]
            impl_ids = en.get("impls", [])
            traits = self.collect_trait_summary(crate, impl_ids)
            self._check_error_traits(export_name, traits)
            if traits:
                out.append(f"{indent}// traits: {', '.join(traits)}")
            if "non_exhaustive" in item.get("attrs", []):
                out.append(f"{indent}#[non_exhaustive]")
            g_str, w_str = self.render_generics(crate, en["generics"], ctx_prefix)
            out.append(f"{indent}pub enum {export_name}{g_str}{w_str} {{")
            for vid in en["variants"]:
                vitem = crate.item(vid)
                if vitem is None:
                    continue
                vname = vitem["name"]
                vk = vitem["inner"]["variant"]["kind"]
                if vk == "plain":
                    out.append(f"{indent}    {vname},")
                elif "tuple" in vk:
                    elems = []
                    for fid in vk["tuple"]:
                        if fid is None:
                            elems.append("/* private */")
                        else:
                            fitem = crate.item(fid)
                            assert fitem is not None
                            elems.append(
                                self.render_type(
                                    crate,
                                    fitem["inner"]["struct_field"],
                                    f"{ctx_prefix}::{vname}",
                                )
                            )
                    out.append(f"{indent}    {vname}({', '.join(elems)}),")
                elif "struct" in vk:
                    sf = vk["struct"]
                    out.append(f"{indent}    {vname} {{")
                    for fid in sf["fields"]:
                        fitem = crate.item(fid)
                        if fitem is None:
                            continue
                        fname = fitem["name"]
                        fty = self.render_type(
                            crate,
                            fitem["inner"]["struct_field"],
                            f"{ctx_prefix}::{vname}.{fname}",
                        )
                        out.append(f"{indent}        {fname}: {fty},")
                    out.append(f"{indent}    }},")
            out.append(f"{indent}}}")
            self.render_inherent_impls(crate, export_name, impl_ids, indent, out)
            self.render_key_trait_impls(crate, item, export_name, impl_ids, indent, out)

        elif kind == "trait":
            tr = inner["trait"]
            g_str, w_str = self.render_generics(crate, tr["generics"], ctx_prefix)
            bounds = tr.get("bounds") or []
            super_str = f": {self.render_bounds(crate, bounds, ctx_prefix)}" if bounds else ""
            unsafe_kw = "unsafe " if tr.get("is_unsafe") else ""
            out.append(f"{indent}pub {unsafe_kw}trait {export_name}{g_str}{super_str}{w_str} {{")
            for tid in tr.get("items", []):
                titem = crate.item(tid)
                if titem is None:
                    continue
                tinner = titem["inner"]
                tname = titem.get("name") or ""
                ctx = f"{ctx_prefix}::{tname}"
                if "assoc_type" in tinner:
                    at = tinner["assoc_type"]
                    ag_str, aw_str = self.render_generics(crate, at.get("generics", {}), ctx)
                    ab = at.get("bounds") or []
                    bstr = f": {self.render_bounds(crate, ab, ctx)}" if ab else ""
                    out.append(f"{indent}    type {tname}{ag_str}{bstr}{aw_str};")
                elif "function" in tinner:
                    self._emit_doc_lines(
                        titem.get("docs"),
                        f"{indent}    ",
                        ctx,
                        out,
                        require_doc=is_veriengine_def,
                        check_hygiene=is_veriengine_def,
                    )
                    sig = self.render_fn_sig(crate, tname, titem, ctx, is_pub=False)
                    out.append(f"{indent}    {sig}")
            out.append(f"{indent}}}")

        elif kind == "type_alias":
            ta = inner["type_alias"]
            g_str, w_str = self.render_generics(crate, ta["generics"], ctx_prefix)
            rhs = self.render_type(crate, ta["type"], ctx_prefix)
            out.append(f"{indent}pub type {export_name}{g_str}{w_str} = {rhs};")

        elif kind == "constant":
            co = inner["constant"]
            tstr = self.render_type(crate, co["type"], ctx_prefix)
            val = co["const"].get("value") or co["const"].get("expr")
            if val:
                out.append(f"{indent}pub const {export_name}: {tstr} = {val};")
            else:
                out.append(f"{indent}pub const {export_name}: {tstr};")

        elif kind == "function":
            sig = self.render_fn_sig(crate, export_name, item, ctx_prefix, is_pub=True)
            out.append(f"{indent}{sig}")

        self._current_item_key = None

    def _check_module_short_name_collisions(self, scope: str) -> None:
        if not self.strict_closure:
            return
        for short, targets in sorted(self._module_short_names.items()):
            if len(targets) > 1:
                rendered = ", ".join(f"{c}::{'::'.join(p)}" for c, p in sorted(targets))
                self.closure_errors.append(
                    f"{scope}: ambiguous short name `{short}` refers to multiple distinct types ({rendered})"
                )

    def _render_tiered_items(
        self,
        exports: list[tuple[str, str, CrateDoc | None, dict, tuple[str, tuple[str, ...]]]],
        indent: str,
        out: list[str],
    ) -> None:
        prev_tier: int | None = None
        for idx, (export_name, kind, def_crate, def_item, canon_key) in enumerate(exports):
            tier = classify_semantic_tier(export_name, kind)
            if tier != prev_tier:
                if idx > 0:
                    out.append("")
                out.append(f"{indent}{TIER_DIVIDERS[tier]}")
                out.append("")
                prev_tier = tier
            elif idx > 0:
                out.append("")
            self.render_item(export_name, kind, def_crate, def_item, canon_key, indent, out)

    def render_role_file(
        self,
        *,
        include_root: bool,
        module_names: tuple[str, ...],
        banner_lines: list[str],
    ) -> str:
        """Render a single role-scoped `.rs` file for a subset of this facade."""
        self.collect()
        out: list[str] = list(banner_lines)

        if include_root and self.root_exports:
            self._current_mod = ""
            self._module_short_names = {}
            self._render_tiered_items(self.root_exports, "", out)
            out.append("")
            self._check_module_short_name_collisions(self.facade_crate)

        for mod_name in module_names:
            entry = self.module_exports.get(mod_name)
            if entry is None:
                continue
            feat, mod_item, exports = entry
            self._current_mod = mod_name
            self._module_short_names = {}
            self._emit_doc_lines(
                mod_item.get("docs"),
                "",
                self._ctx_label(mod_name),
                out,
                require_doc=True,
                check_hygiene=True,
            )
            if feat is not None:
                out.append(f'#[cfg(feature = "{feat}")]')
            out.append(f"pub mod {mod_name} {{")
            self._render_tiered_items(exports, "    ", out)
            out.append("}")
            out.append("")
            self._check_module_short_name_collisions(self._ctx_label(mod_name))

        self._current_mod = ""
        return "\n".join(out).rstrip("\n") + "\n"


def scan_template_identifiers(repo_root: pathlib.Path) -> set[str]:
    """Extract all Rust code identifiers referenced across `templates/**/*.rs`."""
    templates_dir = repo_root / "templates"
    idents: set[str] = set()
    if not templates_dir.is_dir():
        return idents
    for rs_file in sorted(templates_dir.rglob("*.rs")):
        if any(part in ("target", ".git") for part in rs_file.parts):
            continue
        text = rs_file.read_text(encoding="utf-8")
        no_block = BLOCK_COMMENT_RE.sub(" ", text)
        code_lines: list[str] = []
        for line in no_block.splitlines():
            no_str = STRING_LIT_RE.sub('""', line)
            code_lines.append(no_str.split("//", 1)[0])
        idents.update(IDENT_RE.findall("\n".join(code_lines)))
    return idents


def check_template_reachability(
    repo_root: pathlib.Path,
    sdk_renderer: HeaderRenderer,
    testing_renderer: HeaderRenderer,
    errors: list[str],
) -> None:
    """Enforce fail-closed BFS reachability from `templates/**/*.rs` ∪ `ALLOWLISTED_FRONTIER_ROOTS`."""
    template_idents = scan_template_identifiers(repo_root)

    all_exports: list[tuple[str, str, str, tuple[str, tuple[str, ...]]]] = []
    export_lookup: dict[tuple[str, str, str], tuple[str, tuple[str, ...]]] = {}
    for facade_name, renderer in (
        (SDK_CRATE_NAME, sdk_renderer),
        (TESTING_CRATE_NAME, testing_renderer),
    ):
        for mod_name, export_name, canon_key in renderer.export_entries:
            triple = (facade_name, mod_name, export_name)
            all_exports.append((facade_name, mod_name, export_name, canon_key))
            export_lookup[triple] = canon_key

    # Fail closed if any allowlisted frontier root does not exist in the facade.
    for entry in sorted(ALLOWLISTED_FRONTIER_ROOTS):
        if entry not in export_lookup:
            fc, mn, en = entry
            loc = f"{fc}::{mn}::{en}" if mn else f"{fc}::{en}"
            errors.append(
                f"stale `ALLOWLISTED_FRONTIER_ROOTS` entry `{loc}` does not exist in facade"
            )

    # Combine directed type-reference edges across both facades.
    combined_deps: dict[tuple[str, tuple[str, ...]], set[tuple[str, tuple[str, ...]]]] = {}
    for renderer in (sdk_renderer, testing_renderer):
        for src_key, targets in renderer.type_deps.items():
            combined_deps.setdefault(src_key, set()).update(targets)

    # Seed BFS from identifiers appearing in `templates/**/*.rs` and explicit frontier roots.
    seeds: set[tuple[str, tuple[str, ...]]] = set()
    for facade_name, mod_name, export_name, canon_key in all_exports:
        if export_name in template_idents or (facade_name, mod_name, export_name) in ALLOWLISTED_FRONTIER_ROOTS:
            seeds.add(canon_key)

    visited: set[tuple[str, tuple[str, ...]]] = set(seeds)
    queue: deque[tuple[str, tuple[str, ...]]] = deque(sorted(seeds))
    while queue:
        cur = queue.popleft()
        for nxt in sorted(combined_deps.get(cur, ())):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    for facade_name, mod_name, export_name, canon_key in all_exports:
        if canon_key not in visited:
            loc = f"{facade_name}::{mod_name}::{export_name}" if mod_name else f"{facade_name}::{export_name}"
            errors.append(
                f"template reachability gate: unreachable facade export `{loc}` "
                "(not referenced in `templates/**/*.rs`, not reachable via type graph, "
                "and not in `ALLOWLISTED_FRONTIER_ROOTS`)"
            )


def render_schemas_md(
    repo_root: pathlib.Path, docs: dict[str, CrateDoc]
) -> tuple[str, list[str]]:
    """Render `veriengine/sdk/api/schemas.md` with exact serde wire attributes from compiler rustdoc JSON."""
    errors: list[str] = []
    file_cache: dict[pathlib.Path, list[str]] = {}
    helper = HeaderRenderer(
        docs,
        facade_crate=SDK_CRATE_NAME,
        module_order=SDK_MODULE_ORDER,
        strict_closure=False,
        check_doc_hygiene=False,
        check_undocumented=False,
        forbid_engine_doc=False,
        forbidden_crates=frozenset(),
    )

    out: list[str] = [
        "<!-- AUTO-GENERATED WIRE SCHEMA REFERENCE — DO NOT EDIT MANUALLY. -->",
        "<!-- Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON. -->",
        "",
        "# VeriEngine Wire Schemas (Kernel & Step-Graph Agent Reference)",
        "",
        "Authoritative compiler-verified JSON/TOML schemas for `OpCandidate`, `OpPatch`,",
        "`OptRecipe`, `GraphPass`, and `ProfileManifest`, together with the exact",
        "`#[serde(...)]` wire attributes extracted from `veriengine-opt` and `veriengine-step`.",
        "",
        "See [INDEX.md](INDEX.md) for all role-scoped API headers and [model.rs](model.rs)",
        "for the Rust `veriengine::step` builder surface.",
        "",
    ]

    for title, summary, type_list in SCHEMA_SECTIONS:
        out.append(f"## {title}")
        out.append("")
        out.append(summary)
        out.append("")
        out.append("```rust")
        for idx, (crate_name, type_name) in enumerate(type_list):
            if idx > 0:
                out.append("")
            crate = docs.get(crate_name)
            if crate is None:
                errors.append(f"veriengine/sdk/api/schemas.md: missing rustdoc JSON for crate `{crate_name}`")
                continue
            matches = [
                (k, iid)
                for k, iid in crate.by_short_name.get(type_name, [])
                if k in ("struct", "enum")
            ]
            if not matches:
                errors.append(
                    f"veriengine/sdk/api/schemas.md: type `{crate_name}::{type_name}` not found in `{crate_name}.json`"
                )
                continue
            kind, item_id = matches[0]
            item = crate.item(item_id)
            assert item is not None
            for dline in first_doc_paragraph(item.get("docs")):
                out.append(f"/// {dline}")
            for sattr in extract_serde_attrs(repo_root, file_cache, item):
                out.append(sattr)

            if kind == "struct":
                st = item["inner"]["struct"]
                g_str, w_str = helper.render_generics(crate, st["generics"], type_name)
                sk = st["kind"]
                if sk == "unit":
                    out.append(f"pub struct {type_name}{g_str}{w_str};")
                elif "tuple" in sk:
                    elems = []
                    for fid in sk["tuple"]:
                        if fid is None:
                            elems.append("/* private */")
                        else:
                            fitem = crate.item(fid)
                            assert fitem is not None
                            elems.append(
                                f"pub {helper.render_type(crate, fitem['inner']['struct_field'], type_name)}"
                            )
                    out.append(f"pub struct {type_name}{g_str}({', '.join(elems)}){w_str};")
                elif "plain" in sk:
                    out.append(f"pub struct {type_name}{g_str}{w_str} {{")
                    for fid in sk["plain"]["fields"]:
                        fitem = crate.item(fid)
                        if fitem is None:
                            continue
                        for dline in first_doc_paragraph(fitem.get("docs")):
                            out.append(f"    /// {dline}")
                        for sattr in extract_serde_attrs(repo_root, file_cache, fitem):
                            out.append(f"    {sattr}")
                        fname = fitem["name"]
                        fty = helper.render_type(
                            crate, fitem["inner"]["struct_field"], f"{type_name}.{fname}"
                        )
                        out.append(f"    pub {fname}: {fty},")
                    out.append("}")
            elif kind == "enum":
                en = item["inner"]["enum"]
                g_str, w_str = helper.render_generics(crate, en["generics"], type_name)
                out.append(f"pub enum {type_name}{g_str}{w_str} {{")
                for vid in en["variants"]:
                    vitem = crate.item(vid)
                    if vitem is None:
                        continue
                    for dline in first_doc_paragraph(vitem.get("docs")):
                        out.append(f"    /// {dline}")
                    for sattr in extract_serde_attrs(repo_root, file_cache, vitem):
                        out.append(f"    {sattr}")
                    vname = vitem["name"]
                    vk = vitem["inner"]["variant"]["kind"]
                    if vk == "plain":
                        out.append(f"    {vname},")
                    elif "tuple" in vk:
                        elems = []
                        for fid in vk["tuple"]:
                            if fid is None:
                                elems.append("/* private */")
                            else:
                                fitem = crate.item(fid)
                                assert fitem is not None
                                elems.append(
                                    helper.render_type(
                                        crate,
                                        fitem["inner"]["struct_field"],
                                        f"{type_name}::{vname}",
                                    )
                                )
                        out.append(f"    {vname}({', '.join(elems)}),")
                    elif "struct" in vk:
                        out.append(f"    {vname} {{")
                        for fid in vk["struct"]["fields"]:
                            fitem = crate.item(fid)
                            if fitem is None:
                                continue
                            for dline in first_doc_paragraph(fitem.get("docs")):
                                out.append(f"        /// {dline}")
                            for sattr in extract_serde_attrs(repo_root, file_cache, fitem):
                                out.append(f"        {sattr}")
                            fname = fitem["name"]
                            fty = helper.render_type(
                                crate,
                                fitem["inner"]["struct_field"],
                                f"{type_name}::{vname}.{fname}",
                            )
                            out.append(f"        {fname}: {fty},")
                        out.append("    },")
                out.append("}")
        out.append("```")
        out.append("")

    return "\n".join(out).rstrip("\n") + "\n", errors


def render_index_md(
    sdk_renderer: HeaderRenderer,
    testing_renderer: HeaderRenderer,
    outputs: dict[pathlib.Path, str],
) -> str:
    """Render `veriengine/sdk/api/INDEX.md` role routing table with exact counts and surface budgets."""

    def mod_counts(renderer: HeaderRenderer, include_root: bool, mods: tuple[str, ...]) -> str:
        parts: list[str] = []
        if include_root and renderer.root_exports:
            parts.append(f"root ({len(renderer.root_exports)})")
        for m in mods:
            entry = renderer.module_exports.get(m)
            cnt = len(entry[2]) if entry is not None else 0
            parts.append(f"`{m}` ({cnt})")
        return ", ".join(parts)

    def file_stats(rel: pathlib.Path, is_rs: bool) -> tuple[int, str, int]:
        text = outputs[rel]
        lines = len(text.splitlines())
        if not is_rs:
            return lines, "—", 0
        units = compute_rs_surface_units(text)["surface_units"]
        return lines, str(units), units

    model_lines, model_units_s, model_units = file_stats(SDK_MODEL_REL, True)
    policy_lines, policy_units_s, policy_units = file_stats(SDK_POLICY_REL, True)
    edge_lines, edge_units_s, edge_units = file_stats(SDK_EDGE_REL, True)
    schemas_lines, schemas_units_s, _ = file_stats(SCHEMAS_DOC_REL, False)
    sim_lines, sim_units_s, sim_units = file_stats(TESTING_SIM_REL, True)
    cpu_lines, cpu_units_s, cpu_units = file_stats(TESTING_CPU_REL, True)
    gpu_lines, gpu_units_s, gpu_units = file_stats(TESTING_GPU_REL, True)

    sdk_total_units = model_units + policy_units + edge_units
    testing_total_units = sim_units + cpu_units + gpu_units
    schema_type_count = sum(len(types) for _, _, types in SCHEMA_SECTIONS)

    rows = [
        (
            "Model Package Author",
            "[model.rs](model.rs)",
            "`veriengine` (default pure-CPU)",
            "`StepBuilder`, `verify`, `WeightBindings`, `ModelPackage`, `ServingBindings`",
            mod_counts(sdk_renderer, True, ("step", "weights", "model")),
            str(model_lines),
            model_units_s,
        ),
        (
            "Scheduling & Cache Policy Author",
            "[policy.rs](policy.rs)",
            "`veriengine` (default pure-CPU)",
            "`Scheduler`, `ExecutionBackend`, `RequestLedger`, `BaselineScheduler`",
            mod_counts(sdk_renderer, False, ("policy",)),
            str(policy_lines),
            policy_units_s,
        ),
        (
            "Edge CLI & Serving Integrator",
            "[edge.rs](edge.rs)",
            '`veriengine` (`features = ["cli", "serve"]`)',
            "`run_cli_with_bundle`, `ModelRuntimeBundle`, `run_serve_cli`, `TextFrontend`",
            mod_counts(sdk_renderer, False, ("app", "serve")),
            str(edge_lines),
            edge_units_s,
        ),
        (
            "Kernel & Step-Graph Optimization Author",
            "[schemas.md](schemas.md)",
            "JSON/TOML wire schemas",
            "`OpCandidate`, `OpPatch`, `OptRecipe`, `GraphPass`, `ProfileManifest`",
            f"{len(SCHEMA_SECTIONS)} sections ({schema_type_count} types)",
            str(schemas_lines),
            schemas_units_s,
        ),
        (
            "Kernel Hopper/Blackwell Typed PTX Author",
            "[verikernel/dsl/PUBLIC_API.rs](../../../verikernel/dsl/PUBLIC_API.rs)",
            "`verikernel` (typed PTX authoring crate)",
            "`build`, `Kernel`, `SharedArena`, `MbarrierRing`, `TensorMap`, `WgmmaAcc`",
            "flat root (see file)",
            "—",
            "—",
        ),
        (
            "Policy Simulation & Replay Tester",
            "[sim.rs](../../testing/api/sim.rs)",
            "`veriengine-testing` (default pure-CPU, `[dev-dependencies]`)",
            "`run_trace_replay`, `run_scheduler_property_suite`, `SimScheduler`, `SafetensorsDir`",
            mod_counts(testing_renderer, False, ("sim",)),
            str(sim_lines),
            sim_units_s,
        ),
        (
            "CPU Verification, Pool, Opt & Bench Tester",
            "[cpu.rs](../../testing/api/cpu.rs)",
            "`veriengine-testing` (default pure-CPU, `[dev-dependencies]`)",
            "`Pool`, `apply_patch`, `compile_recipe`, `evaluate_logits`, `run_span_diff`, `run_bench_suite`",
            mod_counts(testing_renderer, False, ("pool", "opt", "verify", "bench")),
            str(cpu_lines),
            cpu_units_s,
        ),
        (
            "GPU Integration, Whitebox & Serve Tester",
            "[gpu.rs](../../testing/api/gpu.rs)",
            '`veriengine-testing` (`features = ["gpu", "serve"]`, `[dev-dependencies]`)',
            "`GpuModelRunner`, `spawn_gpu_scheduler`, `Engine`, `CacheSession`, `start_server_on_addr`",
            mod_counts(testing_renderer, False, ("gpu", "whitebox", "serve")),
            str(gpu_lines),
            gpu_units_s,
        ),
    ]

    out: list[str] = [
        "<!-- AUTO-GENERATED ROLE-SCOPED API INDEX — DO NOT EDIT MANUALLY. -->",
        "<!-- Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON. -->",
        "",
        "# VeriEngine Public API Index (Role-Scoped Agent Reference)",
        "",
        "Read only the compiler-verified interface file(s) for your role instead of browsing",
        "internal crate sources. Every header strips implementation bodies, enforces strict",
        "type-closure and doc-hygiene invariants, and is verified byte-for-byte in CI via",
        "`just audit api`.",
        "",
        "| Agent Role | Reference File | Crate / Features | Root Entrypoints | Modules (Items) | Lines | Surface Units |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for role, link, crate_feat, roots, mods, lines_s, units_s in rows:
        out.append(f"| {role} | {link} | {crate_feat} | {roots} | {mods} | {lines_s} | {units_s} |")

    out.extend(
        [
            "",
            f"- **Production SDK surface (`veriengine`)**: `{sdk_total_units}` surface units across "
            f"`model.rs` ({model_lines} lines), `policy.rs` ({policy_lines} lines), and "
            f"`edge.rs` ({edge_lines} lines).",
            f"- **Dev-only Testing surface (`veriengine-testing`)**: `{testing_total_units}` surface units across "
            f"`sim.rs` ({sim_lines} lines), `cpu.rs` ({cpu_lines} lines), and "
            f"`gpu.rs` ({gpu_lines} lines).",
            "- **Surface unit definition**: `top_level_items + pub_methods_and_trait_fns + pub_struct_fields + enum_variants` "
            "(monotonically locked in `veriengine/scripts/metrics_baseline.json`).",
            "",
        ]
    )
    return "\n".join(out)


def generate_all(
    repo_root: pathlib.Path,
) -> tuple[dict[pathlib.Path, str], list[str]]:
    doc_dir = run_rustdoc_json(repo_root)
    docs: dict[str, CrateDoc] = {}
    for _, cname in DOC_PACKAGE_CRATES:
        jpath = doc_dir / f"{cname}.json"
        if not jpath.is_file():
            print(
                f"PUBLIC API GENERATION FAILED: missing rustdoc JSON `{jpath}`",
                file=sys.stderr,
            )
            sys.exit(1)
        docs[cname] = CrateDoc(cname, json.loads(jpath.read_text(encoding="utf-8")))

    vericache_public_map, vericache_public_short_names = collect_vericache_public_exports(
        docs["vericache"]
    )
    vericache_public_keys = set(vericache_public_map.keys())

    all_errors: list[str] = []
    outputs: dict[pathlib.Path, str] = {}

    # 1. Production SDK facade (`veriengine`).
    sdk_renderer = HeaderRenderer(
        docs,
        facade_crate=SDK_CRATE_NAME,
        module_order=SDK_MODULE_ORDER,
        strict_closure=True,
        check_doc_hygiene=True,
        check_undocumented=True,
        forbid_engine_doc=True,
        forbidden_crates=FORBIDDEN_CLOSURE_CRATES,
    )
    sdk_renderer.collect()
    for rel, include_root, mod_names, banner in SDK_ROLE_FILES:
        outputs[rel] = sdk_renderer.render_role_file(
            include_root=include_root,
            module_names=mod_names,
            banner_lines=banner,
        )
    all_errors.extend(sdk_renderer.closure_errors)

    # 2. Wire schemas (`veriengine/sdk/api/schemas.md`).
    schemas_content, schema_errors = render_schemas_md(repo_root, docs)
    outputs[SCHEMAS_DOC_REL] = schemas_content
    all_errors.extend(schema_errors)

    # 3. Dev-only testing facade (`veriengine-testing`).
    testing_renderer = HeaderRenderer(
        docs,
        facade_crate=TESTING_CRATE_NAME,
        module_order=TESTING_MODULE_ORDER,
        strict_closure=True,
        check_doc_hygiene=True,
        check_undocumented=True,
        forbid_engine_doc=False,
        forbidden_crates=frozenset(),
        cross_facade_keys=sdk_renderer.exported_keys | vericache_public_keys,
        extra_doc_short_names=sdk_renderer.exported_short_names | vericache_public_short_names,
        vericache_public_map=vericache_public_map,
    )
    testing_renderer.collect()
    for rel, include_root, mod_names, banner in TESTING_ROLE_FILES:
        outputs[rel] = testing_renderer.render_role_file(
            include_root=include_root,
            module_names=mod_names,
            banner_lines=banner,
        )
    all_errors.extend(testing_renderer.closure_errors)

    # 4. Template reachability BFS gate across both facades.
    check_template_reachability(repo_root, sdk_renderer, testing_renderer, all_errors)

    # 5. Role routing index (`veriengine/sdk/api/INDEX.md`).
    outputs[API_INDEX_REL] = render_index_md(sdk_renderer, testing_renderer, outputs)

    return outputs, all_errors


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] not in ("write", "check"):
        print(
            "Usage:\n"
            "  gen_public_api.py write <veriengine-repo-root>\n"
            "  gen_public_api.py check <veriengine-repo-root>",
            file=sys.stderr,
        )
        return 2

    mode = argv[1]
    repo_root = pathlib.Path(argv[2]).resolve()
    outputs, errors = generate_all(repo_root)

    veriengine_root = repo_root / "veriengine"
    for legacy in FORBIDDEN_LEGACY_API_FILES:
        if (veriengine_root / legacy).exists():
            errors.append(
                f"obsolete monolithic API file `veriengine/{legacy.as_posix()}` must be deleted "
                "(replaced by role-scoped `veriengine/sdk/api/*` and `veriengine/testing/api/*`)"
            )

    if errors:
        print("VERIENGINE PUBLIC API CLOSURE & HYGIENE CHECK FAILED:", file=sys.stderr)
        for err in sorted(set(errors)):
            print(f"  - {err}", file=sys.stderr)
        return 1

    ordered_rels = (
        API_INDEX_REL,
        SDK_MODEL_REL,
        SDK_POLICY_REL,
        SDK_EDGE_REL,
        SCHEMAS_DOC_REL,
        TESTING_SIM_REL,
        TESTING_CPU_REL,
        TESTING_GPU_REL,
    )

    if mode == "write":
        for rel in ordered_rels:
            content = outputs[rel]
            path = repo_root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            prev = path.read_text(encoding="utf-8") if path.exists() else None
            if prev != content:
                path.write_text(content, encoding="utf-8")
                print(f"updated {rel} ({len(content.splitlines())} lines)")
            else:
                print(f"{rel} already up to date ({len(content.splitlines())} lines)")
        return 0

    failed = False
    for rel in ordered_rels:
        content = outputs[rel]
        path = repo_root / rel
        if not path.is_file():
            print(
                f"PUBLIC API CHECK FAILED: missing `{rel}` (run `just audit sync-api`)",
                file=sys.stderr,
            )
            failed = True
            continue
        existing = path.read_text(encoding="utf-8")
        if existing != content:
            diff = "".join(
                difflib.unified_diff(
                    existing.splitlines(keepends=True),
                    content.splitlines(keepends=True),
                    fromfile=str(rel),
                    tofile=f"{rel} (generated)",
                )
            )
            print(
                f"PUBLIC API CHECK FAILED: `{rel}` is out of sync with implementation "
                "(run `just audit sync-api`):\n"
                f"{diff}",
                file=sys.stderr,
            )
            failed = True

    if failed:
        return 1

    summary = ", ".join(
        f"`{rel}` ({len(outputs[rel].splitlines())} lines)" for rel in ordered_rels
    )
    print(
        f"public API & schema headers OK: {summary} — "
        "zero internal leaks, doc hygiene errors, undocumented items, or unreachable exports"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
