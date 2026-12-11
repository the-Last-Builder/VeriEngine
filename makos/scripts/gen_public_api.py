#!/usr/bin/env python3
"""Compiler-backed public interface and wire-schema generator for `makos` and `makos-testing`.

Generates and verifies three deterministic, single-file Agent references directly from `rustdoc`
JSON output (stripping all implementation bodies and private details):
  1. `makos/sdk/PUBLIC_API.rs`     — curated production SDK header (`makos`)
  2. `makos/sdk/SCHEMAS.md`        — JSON/TOML wire schema reference for Kernel & Step-Graph Agents
  3. `makos/testing/TESTING_API.rs`— dev-only testing/verification/simulation/GPU facade header

Enforces six strict SDK boundary invariants on `makos/sdk/PUBLIC_API.rs`:
  1. Zero unnameable internal leaks: every `makos_*` type referenced in any public field,
     variant, trait item, or function/method signature of `makos` must itself be exported by
     `makos`.
  2. Zero forbidden runtime/cache leaks: neither `vericache*` nor `makos_cuda` types may appear
     anywhere in the public signature closure of `makos`.
  3. Fail-closed third-party boundary: only `std`/`core`/`alloc` and exported `makos` types may
     appear in the public signature closure (no accidental third-party crate leakage).
  4. Zero ambiguous short-name collisions within a module, and zero `Result<_, String>` return
     types in public SDK signatures.
  5. Every exported error type (`*Error` or `impl Error`) implements `Debug`, `Display`, `Error`,
     `Send`, and `Sync`.
  6. Doc-comment hygiene: public SDK doc paragraphs must not mention `crate::`, `makos_*`,
     `Parquet`, `Arrow`, `Engine::`, or intra-doc links to unexported internal types/functions.
"""

from __future__ import annotations

import difflib
import json
import os
import pathlib
import re
import subprocess
import sys


SDK_CRATE_NAME = "makos"
TESTING_CRATE_NAME = "makos_testing"
SDK_HEADER_REL = pathlib.Path("makos/sdk/PUBLIC_API.rs")
SCHEMAS_DOC_REL = pathlib.Path("makos/sdk/SCHEMAS.md")
TESTING_HEADER_REL = pathlib.Path("makos/testing/TESTING_API.rs")

# `(cargo_package, lib_crate_name)` pairs needed across PUBLIC_API.rs, SCHEMAS.md, and TESTING_API.rs.
DOC_PACKAGE_CRATES = (
    ("makos", "makos"),
    ("makos-testing", "makos_testing"),
    ("makos-step", "makos_step"),
    ("makos-weights", "makos_weights"),
    ("makos-opt", "makos_opt"),
    ("makos-pool", "makos_pool"),
    ("makos-contract", "makos_contract"),
    ("makos-cuda", "makos_cuda"),
    ("makos-runtime", "makos_runtime"),
    ("makos-verify", "makos_verify"),
    ("makos-bench", "makos_bench"),
    ("makos-sim", "makos_sim"),
    ("makos-cli", "makos_cli"),
    ("makos-serve", "makos_serve"),
    ("vericache", "vericache"),
    ("vericache-core", "vericache_core"),
    ("vericache-kernel", "vericache_kernel"),
    ("vericache-foundation", "foundation"),
    ("vericache-transfer-core", "transfer_core"),
    ("vericache-transfer", "transfer"),
)

SDK_MODULE_ORDER = (
    ("step", None),
    ("weights", None),
    ("model", None),
    ("policy", None),
    ("app", "cli"),
    ("serve", "serve"),
)

TESTING_MODULE_ORDER = (
    ("pool", None),
    ("opt", None),
    ("verify", None),
    ("bench", None),
    ("sim", None),
    ("gpu", "gpu"),
    ("whitebox", "gpu"),
    ("serve", "serve"),
)

SCHEMA_SECTIONS: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = (
    (
        "1. OpCandidate & OpPatch JSON Schema",
        "Authored or mined single-op kernel candidate payload consumed by `makos sandbox --candidate`, "
        "`makos bench --candidate`, `makos verify --candidate`, and `OptRecipe` patch passes.",
        (
            ("makos_opt", "OpCandidate"),
            ("makos_opt", "OpPatch"),
            ("makos_opt", "PatchProvenance"),
            ("makos_opt", "ProvenanceKind"),
        ),
    ),
    (
        "2. OptRecipe & GraphPass TOML/JSON Schema",
        "Declarative graph-level optimization recipe (`recipes/*.toml` or `.json`) compiled by "
        "`makos verify --recipe` and referenced from `ProfileManifest`.",
        (
            ("makos_opt", "OptRecipe"),
            ("makos_opt", "GraphPass"),
            ("makos_opt", "PatchSource"),
            ("makos_opt", "WhenTile"),
            ("makos_opt", "CallSelector"),
            ("makos_opt", "LaneRule"),
            ("makos_opt", "FusePatternSpec"),
            ("makos_opt", "PatternArgBinding"),
        ),
    ),
    (
        "3. ProfileManifest (`profiles/*.toml`) Schema",
        "Declarative deployment and verification profile manifest resolved by `makos verify --profile`, "
        "`makos logits --profile`, `makos bench --profile`, and `makos serve --profile`.",
        (
            ("makos_opt", "ProfileManifest"),
            ("makos_opt", "ProfileHeader"),
            ("makos_opt", "ProfileKind"),
            ("makos_opt", "BaselineSpec"),
            ("makos_opt", "BaselineTier"),
            ("makos_opt", "ProfileGates"),
        ),
    ),
    (
        "4. KernelIndexManifest (`kernel_index/*.toml`) Schema",
        "Indexed catalog of mined or authored kernel blobs and shape-selection rules validated by "
        "`makos verify --kernel-index`.",
        (
            ("makos_opt", "KernelIndexManifest"),
            ("makos_opt", "KernelIndexFamily"),
            ("makos_opt", "KernelVariantEntry"),
            ("makos_opt", "KernelPickEntry"),
        ),
    ),
    (
        "5. Embedded StepGraph IR Wire Types (Referenced by `OpPatch`)",
        "Core `makos::step` types serialized directly inside `OpPatch` (`modules`, `locals`, `launches`).",
        (
            ("makos_step", "ModuleDecl"),
            ("makos_step", "ModuleKind"),
            ("makos_step", "LocalTempDecl"),
            ("makos_step", "LaunchSpec"),
            ("makos_step", "LaunchAction"),
            ("makos_step", "WhenRange"),
            ("makos_step", "DimExpr"),
            ("makos_step", "KernelArg"),
            ("makos_step", "ScalarConst"),
            ("makos_step", "OpResource"),
            ("makos_step", "ResourceSlice"),
            ("makos_step", "TensorMapDecl"),
            ("makos_step", "SwizzleMode"),
            ("makos_step", "PackStruct"),
            ("makos_step", "PackField"),
            ("makos_step", "CollectiveOp"),
            ("makos_step", "DType"),
            ("makos_step", "ModuleId"),
            ("makos_step", "ParamIdx"),
            ("makos_step", "LocalIdx"),
            ("makos_step", "VarId"),
            ("makos_step", "GroupId"),
        ),
    ),
)

FORBIDDEN_CLOSURE_CRATES = frozenset(
    {
        "vericache",
        "vericache_core",
        "vericache_transfer",
        "vericache_transfer_core",
        "vericache_kernel",
        "vericache_foundation",
        "foundation",
        "transfer",
        "transfer_core",
        "makos_cuda",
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
        "Error",
        "FnMut",
        "FnOnce",
        "From",
        "Hash",
        "Into",
        "IntoIterator",
        "Iterator",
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
FORBIDDEN_DOC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("`crate::` internal path", re.compile(r"\bcrate::")),
    ("`makos_*` internal crate name", re.compile(r"\bmakos_[a-z0-9_]+\b")),
    ("obsolete `Parquet` reference", re.compile(r"\b[Pp]arquet\b")),
    ("obsolete `Arrow` reference", re.compile(r"\bArrow\b")),
    ("internal `Engine::` reference", re.compile(r"\bEngine::")),
    ("internal `spawn_gpu_scheduler` reference", re.compile(r"\bspawn_gpu_scheduler\b")),
)
INTRA_DOC_LINK_RE = re.compile(r"\[`([^`]+)`\]")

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
    cmd = [
        "cargo",
        "doc",
        "--no-deps",
        "--locked",
        "--manifest-path",
        str(repo_root / "Cargo.toml"),
        "--features",
        "makos/serve,makos-testing/gpu,makos-testing/serve",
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
    target_dir = pathlib.Path(env.get("CARGO_TARGET_DIR", repo_root / "target"))
    return target_dir / "doc"


class CrateDoc:
    """Indexed wrapper around a single crate's rustdoc JSON document."""

    def __init__(self, crate_name: str, data: dict):
        self.crate_name = crate_name
        self.data = data
        self.index: dict[str, dict] = data["index"]
        self.paths: dict[str, dict] = data["paths"]
        self.external_crates: dict[str, dict] = data.get("external_crates", {})
        # Map `(tuple(path), kind)` -> item_id for local items defined in this crate.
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

    # `begin[0]` is 1-based; scan upward across attributes and comments directly attached to this item.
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


class HeaderRenderer:
    """Renders a facade header (`PUBLIC_API.rs` or `TESTING_API.rs`) and checks invariants."""

    def __init__(
        self,
        docs: dict[str, CrateDoc],
        *,
        facade_crate: str,
        module_order: tuple[tuple[str, str | None], ...],
        strict_closure: bool,
        check_doc_hygiene: bool,
        banner_lines: list[str],
    ):
        self.docs = docs
        self.facade_crate = facade_crate
        self.sdk = docs[facade_crate]
        self.module_order = module_order
        self.strict_closure = strict_closure
        self.check_doc_hygiene = check_doc_hygiene
        self.banner_lines = banner_lines
        # Set of `(defining_crate, canonical_path_tuple)` exported by this facade.
        self.exported_keys: set[tuple[str, tuple[str, ...]]] = set()
        # Map `(defining_crate, canonical_path_tuple)` -> exported alias name.
        self.exported_names: dict[tuple[str, tuple[str, ...]], str] = {}
        # Short names exported across the entire facade (used for doc-comment intra-doc link checks).
        self.exported_short_names: set[str] = set()
        self.closure_errors: list[str] = []
        self._current_mod: str = ""
        # Map rendered short type name -> set of `(canonical_crate, canonical_path)` in current module.
        self._module_short_names: dict[str, set[tuple[str, tuple[str, ...]]]] = {}

    def _emit_doc_lines(self, docs: str | None, indent: str, context: str, out: list[str]) -> None:
        for line in first_doc_paragraph(docs):
            if self.check_doc_hygiene:
                self._check_doc_line(line, context)
            out.append(f"{indent}/// {line}")

    def _check_doc_line(self, line: str, context: str) -> None:
        for label, pat in FORBIDDEN_DOC_PATTERNS:
            if pat.search(line):
                self.closure_errors.append(
                    f"{context}: public doc contains forbidden {label}: `{line}`"
                )
        for match in INTRA_DOC_LINK_RE.finditer(line):
            target = match.group(1).strip()
            if not target:
                continue
            if target.startswith("makos::"):
                continue
            # Ignore generic args or function parens, e.g., `Scheduler<B>` or `verify()`.
            cleaned = target.split("<", 1)[0].split("(", 1)[0].strip()
            head = cleaned.split("::", 1)[0].strip()
            if not head or head == "Self":
                continue
            if head[0].isupper():
                if head not in self.exported_short_names and head not in ALLOWED_STD_DOC_NAMES:
                    self.closure_errors.append(
                        f"{context}: public doc intra-doc link `[`{target}`]` references "
                        f"unexported type/trait `{head}`"
                    )
            elif head in FORBIDDEN_INTERNAL_DOC_LINKS:
                self.closure_errors.append(
                    f"{context}: public doc intra-doc link `[`{target}`]` references "
                    f"internal/testing symbol `{head}`"
                )

    def _collect_module_exports(
        self, mod_item: dict
    ) -> list[tuple[str, str, CrateDoc, dict]]:
        """Return `(export_name, kind, def_crate, def_item)` for every public export in `mod_item`."""
        resolved: list[tuple[str, str, CrateDoc, dict]] = []
        seen: set[tuple[str, str]] = set()
        for child_id in mod_item["inner"]["module"]["items"]:
            child = self.sdk.item(child_id)
            if child is None or child.get("visibility") != "public":
                continue
            inner = child["inner"]
            if "use" not in inner:
                kind = next(iter(inner.keys()))
                name = child.get("name") or ""
                key = (name, kind)
                if key not in seen:
                    seen.add(key)
                    pinfo = self.sdk.resolve_path_info(child_id)
                    if pinfo is not None:
                        self.exported_keys.add((pinfo[0], pinfo[1]))
                        self.exported_names[(pinfo[0], pinfo[1])] = name
                    self.exported_short_names.add(name)
                    resolved.append((name, kind, self.sdk, child))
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
                continue
            def_crate = self.docs.get(def_crate_name)
            if def_crate is None:
                self.closure_errors.append(
                    f"{self.facade_crate}: re-export `{use_info['name']}` points to undocumented "
                    f"crate `{def_crate_name}`"
                )
                continue
            def_id = def_crate.by_path_kind.get((def_path, kind))
            if def_id is None:
                matches = def_crate.by_path.get(def_path, [])
                def_id = next((iid for _, iid in matches), None)
            if def_id is None:
                self.closure_errors.append(
                    f"{self.facade_crate}: could not locate `{def_crate_name}::{'::'.join(def_path)}` "
                    f"({kind}) in `{def_crate_name}.json`"
                )
                continue
            def_item = def_crate.item(def_id)
            assert def_item is not None
            actual_kind = next(iter(def_item["inner"].keys()))
            export_name = use_info["name"]
            dedup_key = (export_name, actual_kind)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            self.exported_keys.add((def_crate_name, def_path))
            self.exported_names[(def_crate_name, def_path)] = export_name
            self.exported_short_names.add(export_name)
            resolved.append((export_name, actual_kind, def_crate, def_item))

        resolved.sort(key=lambda r: (ITEM_KIND_RANK.get(r[1], 99), r[0]))
        return resolved

    def _check_path_ref(
        self, crate: CrateDoc, item_id: int | str, context: str
    ) -> tuple[str, tuple[str, ...], str] | None:
        pinfo = crate.resolve_path_info(item_id)
        if pinfo is None:
            return None
        target_crate, target_path, kind = pinfo
        if kind in ("primitive", "assoc_type", "assoc_const", "variant", "macro", "module"):
            return pinfo
        if self.strict_closure:
            if target_crate in FORBIDDEN_CLOSURE_CRATES:
                self.closure_errors.append(
                    f"{context}: forbidden internal type `{'::'.join(target_path)}` "
                    f"leaked into `{self.facade_crate}` public API"
                )
                return pinfo
            if target_crate.startswith("makos_") or target_crate == "makos":
                if (target_crate, target_path) not in self.exported_keys:
                    self.closure_errors.append(
                        f"{context}: unexported internal type `{'::'.join(target_path)}` "
                        f"referenced in `{self.facade_crate}` public signature"
                    )
            elif target_crate not in ALLOWED_EXTERNAL_CLOSURE_CRATES:
                self.closure_errors.append(
                    f"{context}: third-party type `{'::'.join(target_path)}` from crate "
                    f"`{target_crate}` leaked into `{self.facade_crate}` public API"
                )
            if self._current_mod and kind in ("struct", "enum", "trait", "type_alias"):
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
        """Return True when `ty` only references primitives, exported facade types, or string/path std types."""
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
            ok_root = (
                (tcrate, tpath) in self.exported_keys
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
            # Only attach impl blocks whose `for` target is this type itself (avoid duplicating
            # `impl From<A> for B` onto both `A` and `B`).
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

            rank: int | None = None
            if (tr_crate, tr_path) in self.exported_keys:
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
            for_ty = imp.get("for")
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
        groups: dict[str, list[tuple[str, str | None, str]]] = {}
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
                ctx = f"{type_name}::{mname}"
                if "function" in minner:
                    sig = self.render_fn_sig(crate, mname, mitem, ctx, is_pub=True)
                    entry = (mname, mitem.get("docs"), sig)
                elif "assoc_const" in minner:
                    ac = minner["assoc_const"]
                    tstr = self.render_type(crate, ac["type"], ctx)
                    val = f" = {ac['value']}" if ac.get("value") else ""
                    entry = (mname, mitem.get("docs"), f"pub const {mname}: {tstr}{val};")
                else:
                    continue
                if header not in groups:
                    groups[header] = []
                    group_order.append(header)
                groups[header].append(entry)
        for header in group_order:
            out.append(f"{indent}{header} {{")
            for mname, mdocs, sig in groups[header]:
                self._emit_doc_lines(mdocs, f"{indent}    ", f"{type_name}::{mname}", out)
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
                f"{self.facade_crate}::{self._current_mod}::{export_name}: public error type is "
                f"missing required trait impl(s): {', '.join(missing)}"
            )

    def render_item(
        self,
        export_name: str,
        kind: str,
        crate: CrateDoc,
        item: dict,
        indent: str,
        out: list[str],
    ) -> None:
        inner = item["inner"]
        ctx_prefix = f"{self.facade_crate}::{self._current_mod}::{export_name}"
        self._emit_doc_lines(item.get("docs"), indent, ctx_prefix, out)

        if kind == "struct":
            st = inner["struct"]
            impl_ids = st.get("impls", [])
            traits = self.collect_trait_summary(crate, impl_ids)
            self._check_error_traits(export_name, traits)
            if traits:
                out.append(f"{indent}// traits: {', '.join(traits)}")
            if "non_exhaustive" in item.get("attrs", []):
                out.append(f"{indent}#[non_exhaustive]")
            g_str, w_str = self.render_generics(crate, st["generics"], export_name)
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
                            crate, fitem["inner"]["struct_field"], export_name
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
                            crate, fitem["inner"]["struct_field"], f"{export_name}.{fname}"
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
            g_str, w_str = self.render_generics(crate, en["generics"], export_name)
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
                                    f"{export_name}::{vname}",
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
                            f"{export_name}::{vname}.{fname}",
                        )
                        out.append(f"{indent}        {fname}: {fty},")
                    out.append(f"{indent}    }},")
            out.append(f"{indent}}}")
            self.render_inherent_impls(crate, export_name, impl_ids, indent, out)
            self.render_key_trait_impls(crate, item, export_name, impl_ids, indent, out)

        elif kind == "trait":
            tr = inner["trait"]
            g_str, w_str = self.render_generics(crate, tr["generics"], export_name)
            bounds = tr.get("bounds") or []
            super_str = f": {self.render_bounds(crate, bounds, export_name)}" if bounds else ""
            unsafe_kw = "unsafe " if tr.get("is_unsafe") else ""
            out.append(f"{indent}pub {unsafe_kw}trait {export_name}{g_str}{super_str}{w_str} {{")
            for tid in tr.get("items", []):
                titem = crate.item(tid)
                if titem is None:
                    continue
                tinner = titem["inner"]
                tname = titem.get("name") or ""
                ctx = f"{export_name}::{tname}"
                if "assoc_type" in tinner:
                    at = tinner["assoc_type"]
                    ag_str, aw_str = self.render_generics(crate, at.get("generics", {}), ctx)
                    ab = at.get("bounds") or []
                    bstr = f": {self.render_bounds(crate, ab, ctx)}" if ab else ""
                    out.append(f"{indent}    type {tname}{ag_str}{bstr}{aw_str};")
                elif "function" in tinner:
                    self._emit_doc_lines(titem.get("docs"), f"{indent}    ", ctx, out)
                    sig = self.render_fn_sig(crate, tname, titem, ctx, is_pub=False)
                    out.append(f"{indent}    {sig}")
            out.append(f"{indent}}}")

        elif kind == "type_alias":
            ta = inner["type_alias"]
            g_str, w_str = self.render_generics(crate, ta["generics"], export_name)
            rhs = self.render_type(crate, ta["type"], export_name)
            out.append(f"{indent}pub type {export_name}{g_str}{w_str} = {rhs};")

        elif kind == "constant":
            co = inner["constant"]
            tstr = self.render_type(crate, co["type"], export_name)
            val = co["const"].get("value") or co["const"].get("expr")
            if val:
                out.append(f"{indent}pub const {export_name}: {tstr} = {val};")
            else:
                out.append(f"{indent}pub const {export_name}: {tstr};")

        elif kind == "function":
            sig = self.render_fn_sig(crate, export_name, item, export_name, is_pub=True)
            out.append(f"{indent}{sig}")

    def render(self) -> str:
        root_item = self.sdk.item(self.sdk.data["root"])
        assert root_item is not None
        top_mods: dict[str, dict] = {}
        for cid in root_item["inner"]["module"]["items"]:
            citem = self.sdk.item(cid)
            if citem is not None and "module" in citem["inner"]:
                top_mods[citem["name"]] = citem

        # Pass 1: collect all exported items across all modules first so cross-module references
        # are known before Pass 2 closure & doc-hygiene checks.
        mod_exports: list[tuple[str, str | None, dict, list[tuple[str, str, CrateDoc, dict]]]] = []
        for mod_name, feat in self.module_order:
            mod_item = top_mods.get(mod_name)
            if mod_item is None:
                self.closure_errors.append(
                    f"expected top-level module `{self.facade_crate}::{mod_name}` not found"
                )
                continue
            exports = self._collect_module_exports(mod_item)
            mod_exports.append((mod_name, feat, mod_item, exports))

        known_mods = {m for m, _ in self.module_order}
        for extra in sorted(set(top_mods) - known_mods):
            self.closure_errors.append(
                f"unregistered top-level module `{self.facade_crate}::{extra}`: add it to "
                "`gen_public_api.py`"
            )

        out: list[str] = list(self.banner_lines)

        # Pass 2: render each module and verify invariants.
        for mod_name, feat, mod_item, exports in mod_exports:
            self._current_mod = mod_name
            self._module_short_names = {}
            self._emit_doc_lines(
                mod_item.get("docs"), "", f"{self.facade_crate}::{mod_name}", out
            )
            if feat is not None:
                out.append(f'#[cfg(feature = "{feat}")]')
            out.append(f"pub mod {mod_name} {{")
            for idx, (export_name, kind, def_crate, def_item) in enumerate(exports):
                if idx > 0:
                    out.append("")
                self.render_item(export_name, kind, def_crate, def_item, "    ", out)
            out.append("}")
            out.append("")
            if self.strict_closure:
                for short, targets in sorted(self._module_short_names.items()):
                    if len(targets) > 1:
                        rendered = ", ".join(
                            f"{c}::{'::'.join(p)}" for c, p in sorted(targets)
                        )
                        self.closure_errors.append(
                            f"{self.facade_crate}::{mod_name}: ambiguous short name `{short}` "
                            f"refers to multiple distinct types ({rendered})"
                        )
        self._current_mod = ""

        return "\n".join(out)


def render_schemas_md(
    repo_root: pathlib.Path, docs: dict[str, CrateDoc]
) -> tuple[str, list[str]]:
    """Render `makos/sdk/SCHEMAS.md` with exact serde wire attributes from compiler rustdoc JSON."""
    errors: list[str] = []
    file_cache: dict[pathlib.Path, list[str]] = {}
    helper = HeaderRenderer(
        docs,
        facade_crate=SDK_CRATE_NAME,
        module_order=SDK_MODULE_ORDER,
        strict_closure=False,
        check_doc_hygiene=False,
        banner_lines=[],
    )

    out: list[str] = [
        "<!-- AUTO-GENERATED WIRE SCHEMA REFERENCE — DO NOT EDIT MANUALLY. -->",
        "<!-- Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON. -->",
        "",
        "# Makos Wire Schemas (Kernel & Step-Graph Agent Reference)",
        "",
        "Authoritative compiler-verified JSON/TOML schemas for `OpCandidate`, `OpPatch`,",
        "`OptRecipe`, `GraphPass`, `ProfileManifest`, and `KernelIndexManifest`, together with",
        "the exact `#[serde(...)]` wire attributes extracted from `makos-opt` and `makos-step`.",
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
                errors.append(f"SCHEMAS.md: missing rustdoc JSON for crate `{crate_name}`")
                continue
            matches = [
                (k, iid)
                for k, iid in crate.by_short_name.get(type_name, [])
                if k in ("struct", "enum")
            ]
            if not matches:
                errors.append(
                    f"SCHEMAS.md: type `{crate_name}::{type_name}` not found in `{crate_name}.json`"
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

    return "\n".join(out), errors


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

    all_errors: list[str] = []

    sdk_renderer = HeaderRenderer(
        docs,
        facade_crate=SDK_CRATE_NAME,
        module_order=SDK_MODULE_ORDER,
        strict_closure=True,
        check_doc_hygiene=True,
        banner_lines=[
            "// AUTO-GENERATED PUBLIC INTERFACE HEADER for `makos` (`makos/sdk`) — DO NOT EDIT MANUALLY.",
            "// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.",
            "//",
            "// This file is a single-file interface reference (analogous to a C/C++ public header)",
            "// listing every public module, struct field, enum variant, trait, key trait impl,",
            "// constant, and function exposed by `makos`, with all implementation bodies stripped.",
            "//",
            "// Default features are 100% pure-CPU (`step`, `weights`, `model`, `policy`).",
            "// Optional features: `cli` (`app`), `serve` (`serve`).",
            "// For JSON/TOML wire schemas (`OpCandidate`, `OptRecipe`, `ProfileManifest`, `KernelIndex`),",
            "// see `makos/sdk/SCHEMAS.md`. For dev-only test harnesses, see `makos/testing/TESTING_API.rs`.",
            "",
        ],
    )
    sdk_content = sdk_renderer.render()
    all_errors.extend(sdk_renderer.closure_errors)

    schemas_content, schema_errors = render_schemas_md(repo_root, docs)
    all_errors.extend(schema_errors)

    testing_renderer = HeaderRenderer(
        docs,
        facade_crate=TESTING_CRATE_NAME,
        module_order=TESTING_MODULE_ORDER,
        strict_closure=False,
        check_doc_hygiene=False,
        banner_lines=[
            "// AUTO-GENERATED TESTING INTERFACE HEADER for `makos-testing` (`makos/testing`) — DO NOT EDIT MANUALLY.",
            "// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.",
            "//",
            "// Dev-only testing, verification, benchmarking, pure-CPU simulation, and whitebox GPU",
            "// harness facade (`[dev-dependencies]` only). Complements `makos/sdk/PUBLIC_API.rs`.",
            "//",
            "// Default features are 100% pure-CPU (`pool`, `opt`, `verify`, `bench`, `sim`).",
            "// Optional features: `gpu` (`gpu`, `whitebox`), `serve` (`serve`).",
            "",
        ],
    )
    testing_content = testing_renderer.render()
    all_errors.extend(testing_renderer.closure_errors)

    return (
        {
            SDK_HEADER_REL: sdk_content,
            SCHEMAS_DOC_REL: schemas_content,
            TESTING_HEADER_REL: testing_content,
        },
        all_errors,
    )


def main(argv: list[str]) -> int:
    if len(argv) != 3 or argv[1] not in ("write", "check"):
        print(
            "Usage:\n"
            "  gen_public_api.py write <makos-repo-root>\n"
            "  gen_public_api.py check <makos-repo-root>",
            file=sys.stderr,
        )
        return 2

    mode = argv[1]
    repo_root = pathlib.Path(argv[2]).resolve()
    outputs, errors = generate_all(repo_root)

    if errors:
        print("MAKOS PUBLIC API CLOSURE & HYGIENE CHECK FAILED:", file=sys.stderr)
        for err in sorted(set(errors)):
            print(f"  - {err}", file=sys.stderr)
        return 1

    if mode == "write":
        for rel, content in outputs.items():
            path = repo_root / rel
            prev = path.read_text(encoding="utf-8") if path.exists() else None
            if prev != content:
                path.write_text(content, encoding="utf-8")
                print(f"updated {rel} ({len(content.splitlines())} lines)")
            else:
                print(f"{rel} already up to date ({len(content.splitlines())} lines)")
        return 0

    failed = False
    for rel, content in outputs.items():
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
        f"`{rel}` ({len(content.splitlines())} lines)" for rel, content in outputs.items()
    )
    print(f"public API & schema headers OK: {summary} — zero internal leaks or doc hygiene errors")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
