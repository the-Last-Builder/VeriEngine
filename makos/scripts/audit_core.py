#!/usr/bin/env python3
"""Declarative architectural redline auditor for makos workspace crates and standalone model packages.

Enforcement is partitioned across three orthogonal layers with zero duplicate checks:
  1. rustc + Cargo DAG (`audit_core.py`): crate allowlists/denylists, feature isolation
     (`vericache/cuda`, `vericache/internals`, `fastrand/std`), build-time CUDA link bans,
     and active crate-root `#![forbid(unsafe_code)]` / `#![deny(clippy::disallowed_*)]`.
  2. clippy (`clippy.toml`, structurally parsed with `tomllib`): type-aware, alias-proof,
     crate-wide bans on `HashMap`/`HashSet`/`RandomState`, wall-clock reads, direct VeriCache
     construction/ops, and synchronous Engine/VMM debug APIs.
  3. ast-grep (`makos/rules/*.yml`): anti-suppression (`no-allow-disallowed-lint`), lexical/
     string-literal rules, runtime `dlopen`/`dlsym` CUDA symbol checks, sub-crate whitelisted
     scopes (`src/resident.rs`, `src/sys.rs`, `src/memory.rs`, `src/{span_driver,debug_driver}.rs`,
     `model-package` `src/` vs `tests/`), and `// SAFETY:` AST site extraction (`unsafe-sites.yml`)
     on `makos/cuda/src/`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tomllib


CUDA_SYS_CRATES = frozenset(
    {
        "cudarc",
        "cuda-sys",
        "cublas-sys",
        "nccl-sys",
        "cupti-sys",
    }
)

VERICACHE_INTERNAL_CRATES = frozenset(
    {
        "vericache-core",
        "vericache-transfer",
        "vericache-transfer-core",
        "vericache-kernel",
        "vericache-foundation",
        "transfer",
        "foundation",
        "io-uring",
        "io_uring",
    }
)

UNSEEDED_RNG_CRATES = frozenset(
    {
        "rand",
        "getrandom",
    }
)

HTTP_FRONTEND_CRATES = frozenset(
    {
        "axum",
        "hyper",
        "tower",
        "vllm-server",
    }
)

CLIPPY_HASH_TYPES = (
    "std::collections::HashMap",
    "std::collections::HashSet",
    "std::collections::hash_map::RandomState",
    "std::hash::RandomState",
)

CLIPPY_CLOCK_TYPES = (
    "std::time::SystemTime",
    "std::time::Instant",
)

CLIPPY_CLOCK_METHODS = (
    "std::time::SystemTime::now",
    "std::time::SystemTime::elapsed",
    "std::time::Instant::now",
)

CLIPPY_VERICACHE_DIRECT_TYPES = (
    "vericache::NodeRuntime",
    "vericache::CacheConfig",
    "vericache::ArenaConfig",
    "vericache::GpuTierConfig",
    "vericache::DramTierConfig",
    "vericache::NvmeTierConfig",
    "vericache::GpuDeviceConfig",
    "vericache::NvmeHubConfig",
    "vericache::RdmaHubConfig",
    "vericache::ExternalDeviceSlab",
    "vericache::ExternalHostSlab",
    "vericache::GpuBacking",
    "vericache::HostBacking",
    "vericache::NvmeBacking",
    "vericache::HostPinning",
)

CLIPPY_VERICACHE_DIRECT_METHODS = (
    "vericache::VeriCache::open",
    "vericache::VeriCache::shutdown",
    "vericache::VeriCache::add_arena",
    "vericache::VeriCache::add_peer",
    "vericache::VeriCache::remove_peer",
    "vericache::VeriCache::register_stream",
    "vericache::VeriCache::record_sync",
    "vericache::VeriCache::record_fence",
    "vericache::VeriCache::is_sync_retired",
    "vericache::VeriCache::record_read",
    "vericache::VeriCache::record_mut_access",
    "vericache::VeriCache::record_in_flight_access",
    "vericache::VeriCache::alloc_mut",
    "vericache::VeriCache::free_mut",
    "vericache::VeriCache::free_in_flight",
    "vericache::VeriCache::write_mut_host",
    "vericache::VeriCache::read_mut_host",
    "vericache::VeriCache::freeze_async",
    "vericache::VeriCache::freeze_sync",
    "vericache::VeriCache::put_host",
    "vericache::VeriCache::pin",
    "vericache::VeriCache::pin_hottest",
    "vericache::VeriCache::read_host",
    "vericache::VeriCache::copy_to_tier_async",
    "vericache::VeriCache::fetch_into_async",
    "vericache::VeriCache::finish_mut",
    "vericache::VeriCache::pull_from_peer_async",
    "vericache::VeriCache::pull_batch_from_peer_async",
    "vericache::VeriCache::poll_pull",
    "vericache::VeriCache::flush_staged",
    "vericache::VeriCache::grant_inbound_fetch",
    "vericache::VeriCache::grant_inbound_fetch_batch",
    "vericache::VeriCache::reject_inbound_fetch",
    "vericache::VeriCache::evict",
    "vericache::VeriCache::reclaim",
    "vericache::ArenaView::alloc_mut",
    "vericache::ArenaView::put_host",
    "vericache::ArenaView::pin",
    "vericache::ArenaView::pin_hottest",
    "vericache::ArenaView::copy_to_tier_async",
    "vericache::ArenaView::pull_from_peer_async",
    "vericache::ArenaView::evict",
    "vericache::ArenaView::reclaim",
    "vericache::ManagedCache::with_defaults",
    "vericache::ManagedCache::new",
    "vericache::ManagedCache::alloc_mut",
    "vericache::ManagedCache::put_host",
    "vericache::ManagedCache::pin_or_promote_async",
    "vericache::ManagedCache::shutdown",
    "vericache::EventFence::raw_handle",
)

CLIPPY_DEBUG_ENGINE_METHODS = (
    "makos_cuda::Engine::run_call_range_eager",
    "makos_cuda::Engine::read_buffer_debug",
    "makos_cuda::Engine::write_buffer_debug",
    "makos_cuda::Engine::zero_workspaces",
    "makos_cuda::VmmStatePool::read_plane_page_to_host",
    "makos_cuda::VmmStatePool::write_plane_page_slice_from_host",
    "makos_cuda::VmmStatePool::read_plane_slot_to_host",
    "makos_cuda::VmmStatePool::write_plane_slot_slice_from_host",
    "makos_cuda::VmmStatePool::read_page_to_host",
    "makos_cuda::VmmStatePool::read_slot_to_host",
    "makos_cuda::VmmStatePool::write_page_slice_from_host",
    "makos_cuda::VmmStatePool::write_slot_slice_from_host",
    "makos_cuda::VmmStatePool::read_fixed_to_host",
    "makos_cuda::VmmStatePool::write_fixed_slice_from_host",
)

CLIPPY_HASH_AND_CLOCK_TYPES = CLIPPY_HASH_TYPES + CLIPPY_CLOCK_TYPES

FORBIDDEN_LINK_RE = re.compile(
    r'#\[(?:cfg_attr\s*\([^)]*,\s*)?link\s*\([^)]*(?:cuda|cudart|cublas|nccl|cupti)[^)]*\)',
    re.I,
)
FORBIDDEN_CARGO_LINK_RE = re.compile(
    r'cargo:rustc-link-(?:lib|arg)\s*=\s*[^\n"]*(?:cuda|cudart|cublas|nccl|cupti)',
    re.I,
)
CRATE_FORBID_ATTR_RE = re.compile(r"(?m)^\s*#!\[forbid\(([^)]+)\)\]\s*$")
CRATE_DENY_OR_FORBID_ATTR_RE = re.compile(r"(?m)^\s*#!\[(?:deny|forbid)\(([^)]+)\)\]\s*$")
VERICACHE_CUDA_TREE_RE = re.compile(r"vericache(-core|-transfer)?\s+v[^[]+\[[^]]*\bcuda\b")
VERICACHE_INTERNALS_TREE_RE = re.compile(r"vericache\s+v[^[]+\[[^]]*\binternals\b")
FASTRAND_UNSEEDED_TREE_RE = re.compile(r"fastrand\s+v[^[]+\[[^]]*\b(?:std|js)\b")


@dataclass(frozen=True)
class AstGrepScope:
    """Scoped ast-grep rule invocation with fail-closed non-empty and exclusion checks."""

    include_dirs: tuple[str, ...]
    rules: tuple[str, ...]
    exclude_paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class TierPolicy:
    """Architectural invariants enforced on a registered crate tier."""

    name: str
    allowed_core_deps: frozenset[str]
    allowed_core_dev_deps: frozenset[str]
    allow_vericache_cuda_feature: bool
    forbidden_direct_deps: frozenset[str]
    forbidden_transitive_deps: frozenset[str]
    forbid_vericache_cuda_per_pkg: bool
    forbid_unseeded_rng_per_pkg: bool
    forbid_unsafe_targets: str  # "all" or "non-lib"
    require_safety_comments: bool
    forbid_build_time_cuda_link: bool
    required_clippy_disallowed_types: tuple[str, ...]
    required_clippy_disallowed_methods: tuple[str, ...]
    ast_grep_scopes: tuple[AstGrepScope, ...]


PURE_CPU_AST_GREP_RULES = (
    "no-allow-disallowed-lint",
    "no-cuda-dep",
    "no-model-or-buffer-literals",
)

TIER_POLICIES: dict[str, TierPolicy] = {
    "pure-cpu-ir": TierPolicy(
        name="pure-cpu-ir",
        allowed_core_deps=frozenset(),
        allowed_core_dev_deps=frozenset(),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | UNSEEDED_RNG_CRATES
        | {"makos-cuda"},
        forbidden_transitive_deps=CUDA_SYS_CRATES | {"makos-cuda"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS,
        ast_grep_scopes=(AstGrepScope((".",), PURE_CPU_AST_GREP_RULES),),
    ),
    "pure-cpu-pool": TierPolicy(
        name="pure-cpu-pool",
        allowed_core_deps=frozenset({"vericache"}),
        allowed_core_dev_deps=frozenset({"vericache"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | UNSEEDED_RNG_CRATES
        | {"makos-cuda"},
        forbidden_transitive_deps=CUDA_SYS_CRATES | {"makos-cuda"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS,
        ast_grep_scopes=(AstGrepScope((".",), PURE_CPU_AST_GREP_RULES),),
    ),
    "pure-cpu-contract": TierPolicy(
        name="pure-cpu-contract",
        allowed_core_deps=frozenset({"makos-step", "makos-pool"}),
        allowed_core_dev_deps=frozenset({"makos-step", "makos-pool"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | UNSEEDED_RNG_CRATES
        | {"makos-cuda"},
        forbidden_transitive_deps=CUDA_SYS_CRATES | {"makos-cuda"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES
        + CLIPPY_VERICACHE_DIRECT_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS + CLIPPY_VERICACHE_DIRECT_METHODS,
        ast_grep_scopes=(AstGrepScope((".",), PURE_CPU_AST_GREP_RULES),),
    ),
    "pure-cpu-verify": TierPolicy(
        name="pure-cpu-verify",
        allowed_core_deps=frozenset({"makos-step", "makos-contract"}),
        allowed_core_dev_deps=frozenset({"makos-step", "makos-contract"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | UNSEEDED_RNG_CRATES
        | {"makos-cuda"},
        forbidden_transitive_deps=CUDA_SYS_CRATES | {"makos-cuda"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES
        + CLIPPY_VERICACHE_DIRECT_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS + CLIPPY_VERICACHE_DIRECT_METHODS,
        ast_grep_scopes=(AstGrepScope((".",), PURE_CPU_AST_GREP_RULES),),
    ),
    "cuda-runtime": TierPolicy(
        name="cuda-runtime",
        allowed_core_deps=frozenset({"makos-step", "makos-pool", "vericache"}),
        allowed_core_dev_deps=frozenset({"makos-step", "makos-pool", "vericache"}),
        allow_vericache_cuda_feature=True,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES | CUDA_SYS_CRATES,
        forbidden_transitive_deps=CUDA_SYS_CRATES,
        forbid_vericache_cuda_per_pkg=False,
        forbid_unseeded_rng_per_pkg=False,
        forbid_unsafe_targets="non-lib",
        require_safety_comments=True,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_TYPES,
        required_clippy_disallowed_methods=(),
        ast_grep_scopes=(
            AstGrepScope(
                (".",),
                (
                    "no-allow-disallowed-lint",
                    "no-model-or-buffer-literals",
                    "no-dynamic-cuda-alloc",
                ),
            ),
            AstGrepScope(
                (".",),
                ("no-raw-cuda-alloc",),
                exclude_paths=("src/sys.rs", "src/memory.rs"),
            ),
            AstGrepScope(
                ("src",),
                ("no-direct-vericache-ops",),
                exclude_paths=("src/resident.rs",),
            ),
        ),
    ),
    "runtime-core": TierPolicy(
        name="runtime-core",
        allowed_core_deps=frozenset(
            {"makos-step", "makos-pool", "makos-contract", "makos-cuda"}
        ),
        allowed_core_dev_deps=frozenset(
            {"makos-step", "makos-pool", "makos-contract", "makos-cuda"}
        ),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | HTTP_FRONTEND_CRATES
        | {
            "makos-verify",
            "makos-cli",
            "makos-serve",
            "clap",
            "tokio",
            "arrow-array",
            "arrow-schema",
            "parquet",
        },
        forbidden_transitive_deps=CUDA_SYS_CRATES
        | HTTP_FRONTEND_CRATES
        | {
            "makos-verify",
            "makos-cli",
            "makos-serve",
            "clap",
            "tokio",
            "arrow-array",
            "arrow-schema",
            "parquet",
        },
        forbid_vericache_cuda_per_pkg=False,
        forbid_unseeded_rng_per_pkg=False,
        forbid_unsafe_targets="all",
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_TYPES + CLIPPY_VERICACHE_DIRECT_TYPES,
        required_clippy_disallowed_methods=CLIPPY_VERICACHE_DIRECT_METHODS
        + CLIPPY_DEBUG_ENGINE_METHODS,
        ast_grep_scopes=(
            AstGrepScope(
                (".",),
                (
                    "no-allow-disallowed-lint",
                    "no-model-or-buffer-literals",
                    "no-dynamic-cuda-alloc",
                    "no-raw-cuda-alloc",
                ),
            ),
        ),
    ),
    "cli-driver": TierPolicy(
        name="cli-driver",
        allowed_core_deps=frozenset(
            {
                "makos-step",
                "makos-pool",
                "makos-contract",
                "makos-verify",
                "makos-runtime",
                "makos-cuda",
            }
        ),
        allowed_core_dev_deps=frozenset(
            {
                "makos-step",
                "makos-pool",
                "makos-contract",
                "makos-verify",
                "makos-runtime",
                "makos-cuda",
            }
        ),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES | CUDA_SYS_CRATES | HTTP_FRONTEND_CRATES,
        forbidden_transitive_deps=CUDA_SYS_CRATES | HTTP_FRONTEND_CRATES,
        forbid_vericache_cuda_per_pkg=False,
        forbid_unseeded_rng_per_pkg=False,
        forbid_unsafe_targets="all",
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_TYPES + CLIPPY_VERICACHE_DIRECT_TYPES,
        required_clippy_disallowed_methods=CLIPPY_VERICACHE_DIRECT_METHODS,
        ast_grep_scopes=(
            AstGrepScope(
                (".",),
                (
                    "no-allow-disallowed-lint",
                    "no-model-or-buffer-literals",
                    "no-dynamic-cuda-alloc",
                    "no-raw-cuda-alloc",
                ),
            ),
            AstGrepScope(
                ("src",),
                ("no-debug-engine-api",),
                exclude_paths=("src/span_driver.rs", "src/debug_driver.rs"),
            ),
        ),
    ),
    "edge-serve": TierPolicy(
        name="edge-serve",
        allowed_core_deps=frozenset({"makos-contract", "makos-runtime"}),
        allowed_core_dev_deps=frozenset({"makos-contract", "makos-runtime"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | {
            "makos-cuda",
            "makos-cli",
            "makos-verify",
            "arrow-array",
            "arrow-schema",
            "parquet",
        },
        forbidden_transitive_deps=CUDA_SYS_CRATES
        | {
            "makos-cli",
            "makos-verify",
            "arrow-array",
            "arrow-schema",
            "parquet",
        },
        forbid_vericache_cuda_per_pkg=False,
        forbid_unseeded_rng_per_pkg=False,
        forbid_unsafe_targets="all",
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_TYPES + CLIPPY_VERICACHE_DIRECT_TYPES,
        required_clippy_disallowed_methods=CLIPPY_VERICACHE_DIRECT_METHODS
        + CLIPPY_DEBUG_ENGINE_METHODS,
        ast_grep_scopes=(
            AstGrepScope(
                (".",),
                (
                    "no-allow-disallowed-lint",
                    "no-model-or-buffer-literals",
                    "no-dynamic-cuda-alloc",
                    "no-raw-cuda-alloc",
                ),
            ),
        ),
    ),
    "model-package": TierPolicy(
        name="model-package",
        allowed_core_deps=frozenset(
            {
                "makos-step",
                "makos-pool",
                "makos-contract",
                "makos-verify",
                "makos-runtime",
                "makos-cli",
                "makos-serve",
            }
        ),
        allowed_core_dev_deps=frozenset(
            {
                "makos-step",
                "makos-pool",
                "makos-contract",
                "makos-verify",
                "makos-runtime",
                "makos-cli",
                "makos-serve",
                "makos-cuda",
                "vericache",
            }
        ),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES | CUDA_SYS_CRATES,
        forbidden_transitive_deps=CUDA_SYS_CRATES,
        forbid_vericache_cuda_per_pkg=False,
        forbid_unseeded_rng_per_pkg=False,
        forbid_unsafe_targets="all",
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_TYPES,
        required_clippy_disallowed_methods=(),
        ast_grep_scopes=(
            AstGrepScope(
                ("src",),
                (
                    "no-allow-disallowed-lint",
                    "no-cuda-dep",
                    "no-dynamic-cuda-alloc",
                    "no-raw-cuda-alloc",
                    "no-direct-vericache-ops",
                    "no-debug-engine-api",
                ),
            ),
            AstGrepScope(
                ("tests",),
                (
                    "no-allow-disallowed-lint",
                    "no-dynamic-cuda-alloc",
                    "no-raw-cuda-alloc",
                ),
            ),
        ),
    ),
    "policy-template": TierPolicy(
        name="policy-template",
        allowed_core_deps=frozenset({"makos-contract", "makos-pool", "makos-step"}),
        allowed_core_dev_deps=frozenset({"makos-contract", "makos-pool", "makos-step"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | UNSEEDED_RNG_CRATES
        | {"makos-cuda", "makos-runtime", "makos-cli"},
        forbidden_transitive_deps=CUDA_SYS_CRATES | {"makos-cuda"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES
        + CLIPPY_VERICACHE_DIRECT_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS + CLIPPY_VERICACHE_DIRECT_METHODS,
        ast_grep_scopes=(AstGrepScope((".",), ("no-allow-disallowed-lint", "no-cuda-dep")),),
    ),
}

# Explicit fail-closed registration of every workspace crate under makos/* and templates/*.
CRATE_TIER_MAP: dict[str, str] = {
    "makos-step": "pure-cpu-ir",
    "makos-pool": "pure-cpu-pool",
    "makos-contract": "pure-cpu-contract",
    "makos-verify": "pure-cpu-verify",
    "makos-cuda": "cuda-runtime",
    "makos-runtime": "runtime-core",
    "makos-cli": "cli-driver",
    "makos-serve": "edge-serve",
    "makos-model-package-template": "model-package",
}


def is_core_dep(dep_name: str) -> bool:
    return (
        dep_name.startswith("makos-")
        or dep_name.startswith("vericache")
        or dep_name in {"transfer", "foundation"}
    )


def require_tool(name: str) -> None:
    if shutil.which(name) is None:
        print(
            f"REDLINE AUDIT FAILED: required tool `{name}` not found on PATH "
            "(run inside the pinned `script/dev` container)",
            file=sys.stderr,
        )
        sys.exit(1)


def load_cargo_metadata(manifest_path: pathlib.Path) -> dict:
    proc = subprocess.run(
        [
            "cargo",
            "metadata",
            "--manifest-path",
            str(manifest_path),
            "--format-version",
            "1",
            "--locked",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(
            f"REDLINE AUDIT FAILED: `cargo metadata --locked` failed for {manifest_path} "
            "(run inside the pinned `script/dev` container where `/opt/makos/verus` is mounted).\n"
            f"{proc.stderr.strip()}",
            file=sys.stderr,
        )
        sys.exit(1)
    return json.loads(proc.stdout)


def format_path(path: pathlib.Path, base: pathlib.Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def extract_active_crate_forbids(src_text: str) -> set[str]:
    """Return all lint names declared inside unconditional crate-root `#![forbid(...)]` attributes."""
    forbids: set[str] = set()
    for match in CRATE_FORBID_ATTR_RE.finditer(src_text):
        for token in match.group(1).split(","):
            lint = token.strip()
            if lint:
                forbids.add(lint)
    return forbids


def extract_active_crate_denies_or_forbids(src_text: str) -> set[str]:
    """Return all lint names declared inside unconditional `#![deny(...)]` or `#![forbid(...)]` attributes."""
    lints: set[str] = set()
    for match in CRATE_DENY_OR_FORBID_ATTR_RE.finditer(src_text):
        for token in match.group(1).split(","):
            lint = token.strip()
            if lint:
                lints.add(lint)
    return lints


def parse_clippy_disallowed_list(
    doc: dict,
    key: str,
    clippy_label: str,
    failures: list[str],
) -> set[str]:
    """Structurally extract disallowed paths from a parsed `clippy.toml` list."""
    raw = doc.get(key)
    if raw is None:
        return set()
    if not isinstance(raw, list):
        failures.append(f"{clippy_label}: `{key}` must be a TOML array")
        return set()
    paths: set[str] = set()
    for idx, entry in enumerate(raw):
        if isinstance(entry, str):
            paths.add(entry)
        elif isinstance(entry, dict) and isinstance(entry.get("path"), str):
            paths.add(entry["path"])
        else:
            failures.append(
                f"{clippy_label}: `{key}[{idx}]` must be a string path or table with string `path`"
            )
    return paths


def collect_rs_files(
    crate_dir: pathlib.Path,
    include_dirs: tuple[str, ...],
    exclude_paths: tuple[str, ...],
    failures: list[str],
    context_label: str,
) -> list[pathlib.Path]:
    resolved_excludes: set[pathlib.Path] = set()
    for rel_excl in exclude_paths:
        excl_path = (crate_dir / rel_excl).resolve()
        if not excl_path.exists():
            failures.append(
                f"{context_label}: whitelisted exclusion `{rel_excl}` does not exist under {crate_dir}"
            )
            continue
        resolved_excludes.add(excl_path)

    files: set[pathlib.Path] = set()
    for inc in include_dirs:
        inc_dir = (crate_dir / inc).resolve()
        if not inc_dir.exists():
            failures.append(
                f"{context_label}: required scan directory `{inc}` does not exist under {crate_dir}"
            )
            continue
        for rs_file in sorted(inc_dir.rglob("*.rs")):
            if any(part in ("target", ".git") for part in rs_file.parts):
                continue
            resolved = rs_file.resolve()
            if resolved in resolved_excludes:
                continue
            files.add(resolved)

    sorted_files = sorted(files)
    if not sorted_files:
        failures.append(
            f"{context_label}: zero Rust files discovered for scopes {include_dirs} "
            f"(exclusions={exclude_paths})"
        )
    return sorted_files


def audit_ast_grep_scopes(
    makos_root: pathlib.Path,
    crate_dir: pathlib.Path,
    pkg_name: str,
    tier: TierPolicy,
    failures: list[str],
) -> None:
    sgconfig = makos_root / "sgconfig.yml"
    for scope in tier.ast_grep_scopes:
        ctx = f"{pkg_name} [{tier.name}]"
        rs_files = collect_rs_files(
            crate_dir, scope.include_dirs, scope.exclude_paths, failures, ctx
        )
        if not rs_files:
            continue
        file_args = [str(p) for p in rs_files]
        for rule in scope.rules:
            rule_path = makos_root / "rules" / f"{rule}.yml"
            if not rule_path.is_file():
                failures.append(f"{ctx}: missing ast-grep rule file `{rule_path}`")
                continue
            proc = subprocess.run(
                [
                    "ast-grep",
                    "scan",
                    "-c",
                    str(sgconfig),
                    "-r",
                    str(rule_path),
                    *file_args,
                ],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                detail = (proc.stdout + "\n" + proc.stderr).strip()
                failures.append(
                    f"{ctx}: ast-grep rule `{rule}` failed on {scope.include_dirs}:\n{detail}"
                )


def audit_safety_comments(
    makos_root: pathlib.Path,
    crate_dir: pathlib.Path,
    pkg_name: str,
    display_base: pathlib.Path,
    failures: list[str],
) -> None:
    src_dir = (crate_dir / "src").resolve()
    if not src_dir.is_dir():
        failures.append(f"{pkg_name}: missing `src/` directory for `// SAFETY:` audit")
        return
    sgconfig = makos_root / "sgconfig.yml"
    unsafe_sites_rule = makos_root / "rules" / "unsafe-sites.yml"
    proc = subprocess.run(
        [
            "ast-grep",
            "scan",
            "-c",
            str(sgconfig),
            "-r",
            str(unsafe_sites_rule),
            "--json=compact",
            str(src_dir),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode not in (0, 1):
        failures.append(
            f"{pkg_name}: `ast-grep` failed while extracting unsafe AST sites: {proc.stderr.strip()}"
        )
        return
    try:
        matches = json.loads(proc.stdout) if proc.stdout.strip() else []
    except json.JSONDecodeError as err:
        failures.append(
            f"{pkg_name}: invalid JSON from `ast-grep` during `// SAFETY:` audit: {err}"
        )
        return

    if not matches:
        failures.append(
            f"{pkg_name}: expected at least one `unsafe` AST site under `{src_dir}` "
            "(fail-closed sanity check)"
        )
        return

    lines_cache: dict[pathlib.Path, list[str]] = {}
    checked_sites: set[tuple[pathlib.Path, int]] = set()
    for match in matches:
        fpath = pathlib.Path(match["file"]).resolve()
        line_idx = int(match["range"]["start"]["line"])
        site = (fpath, line_idx)
        if site in checked_sites:
            continue
        checked_sites.add(site)
        if fpath not in lines_cache:
            lines_cache[fpath] = fpath.read_text(encoding="utf-8").splitlines()
        lines = lines_cache[fpath]
        has_safety = False
        j = line_idx - 1
        if j >= 0 and lines[j].strip().startswith("let ") and lines[j].strip().endswith("="):
            j -= 1
        while j >= 0:
            prev = lines[j].strip()
            if prev.startswith("// SAFETY:"):
                has_safety = True
                break
            if prev.startswith("//") or prev.startswith("#["):
                j -= 1
                continue
            break
        if not has_safety:
            failures.append(
                f"{format_path(fpath, display_base)}:{line_idx + 1}: "
                "missing immediately preceding `// SAFETY:` comment"
            )


def audit_package(
    pkg: dict,
    tier: TierPolicy,
    metadata: dict,
    makos_root: pathlib.Path,
    display_base: pathlib.Path,
    tree_manifest: pathlib.Path,
    failures: list[str],
) -> None:
    pkg_name = pkg["name"]
    crate_dir = pathlib.Path(pkg["manifest_path"]).resolve().parent

    # 1. Direct dependencies: strict core DAG allowlist, forbidden crates, and feature isolation.
    for dep in pkg["dependencies"]:
        dname = dep["name"]
        kind = dep.get("kind")  # None (normal), "dev", or "build"

        if dname in tier.forbidden_direct_deps:
            failures.append(
                f"{pkg_name} [{tier.name}]: forbidden direct dependency `{dname}` (kind={kind or 'normal'})"
            )

        if kind == "build":
            if is_core_dep(dname) or dname in CUDA_SYS_CRATES:
                failures.append(
                    f"{pkg_name} [{tier.name}]: forbidden build dependency `{dname}`"
                )
        elif kind is None:
            if is_core_dep(dname) and dname not in tier.allowed_core_deps:
                failures.append(
                    f"{pkg_name} [{tier.name}]: direct `[dependencies]` entry `{dname}` "
                    f"violates DAG allowlist {sorted(tier.allowed_core_deps)}"
                )
        elif kind == "dev":
            if is_core_dep(dname) and dname not in tier.allowed_core_dev_deps:
                failures.append(
                    f"{pkg_name} [{tier.name}]: direct `[dev-dependencies]` entry `{dname}` "
                    f"violates dev allowlist {sorted(tier.allowed_core_dev_deps)}"
                )

        if dname == "vericache":
            if dep.get("uses_default_features", True):
                failures.append(
                    f"{pkg_name} [{tier.name}]: `vericache` dependency must set `default-features = false`"
                )
            dep_features = dep.get("features", [])
            if "internals" in dep_features:
                failures.append(
                    f"{pkg_name} [{tier.name}]: must not enable `vericache/internals` feature"
                )
            if "cuda" in dep_features and not tier.allow_vericache_cuda_feature:
                failures.append(
                    f"{pkg_name} [{tier.name}]: must not enable `vericache/cuda` feature"
                )

        if dname == "fastrand" and tier.forbid_unseeded_rng_per_pkg:
            if dep.get("uses_default_features", True):
                failures.append(
                    f"{pkg_name} [{tier.name}]: `fastrand` dependency must set `default-features = false`"
                )
            for bad_feat in ("std", "js"):
                if bad_feat in dep.get("features", []):
                    failures.append(
                        f"{pkg_name} [{tier.name}]: must not enable unseeded `fastrand/{bad_feat}` feature"
                    )

    # 1b. Package `[features]` table must never forward forbidden dependency features.
    for feat_name, targets in pkg.get("features", {}).items():
        for target_feat in targets:
            if target_feat in ("vericache/internals", "vericache?/internals"):
                failures.append(
                    f"{pkg_name} [{tier.name}]: feature `{feat_name}` must not forward `{target_feat}`"
                )
            if not tier.allow_vericache_cuda_feature and target_feat in (
                "vericache/cuda",
                "vericache?/cuda",
            ):
                failures.append(
                    f"{pkg_name} [{tier.name}]: feature `{feat_name}` must not forward `{target_feat}`"
                )
            if tier.forbid_unseeded_rng_per_pkg and target_feat in (
                "fastrand/std",
                "fastrand?/std",
                "fastrand/js",
                "fastrand?/js",
                "fastrand/default",
                "fastrand?/default",
            ):
                failures.append(
                    f"{pkg_name} [{tier.name}]: feature `{feat_name}` must not forward `{target_feat}`"
                )

    # 2. Build scripts & target-level `#![forbid(unsafe_code)]` + `#![forbid(clippy::disallowed_*)]`.
    if (crate_dir / "build.rs").exists():
        failures.append(
            f"{format_path(crate_dir / 'build.rs', display_base)}: build scripts are forbidden"
        )

    for target in pkg["targets"]:
        kinds = set(target.get("kind", []))
        src_path = pathlib.Path(target["src_path"]).resolve()
        if "custom-build" in kinds:
            failures.append(
                f"{pkg_name} [{tier.name}]: custom build script `{format_path(src_path, display_base)}` is forbidden"
            )
            continue
        if src_path.suffix == ".rs" and src_path.exists():
            src_text = src_path.read_text(encoding="utf-8")
            active_forbids = extract_active_crate_forbids(src_text)
            active_denies = extract_active_crate_denies_or_forbids(src_text)
            must_forbid_unsafe = tier.forbid_unsafe_targets == "all" or (
                tier.forbid_unsafe_targets == "non-lib" and "lib" not in kinds
            )
            if must_forbid_unsafe and "unsafe_code" not in active_forbids:
                failures.append(
                    f"{format_path(src_path, display_base)}: missing active `#![forbid(unsafe_code)]` crate attribute"
                )
            for required_lint in ("clippy::disallowed_types", "clippy::disallowed_methods"):
                if required_lint not in active_denies:
                    failures.append(
                        f"{format_path(src_path, display_base)}: missing active `#![deny({required_lint})]` crate attribute"
                    )

    # 3. Resolved transitive closure: forbidden crates & build-time CUDA linkage scan across local closure.
    packages_by_id = {p["id"]: p for p in metadata["packages"]}
    resolve_nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
    workspace_members = set(metadata["workspace_members"])

    visited: set[str] = set()
    stack = [pkg["id"]]
    local_closure_dirs: set[tuple[str, pathlib.Path]] = set()
    while stack:
        nid = stack.pop()
        if nid in visited:
            continue
        visited.add(nid)
        cur_pkg = packages_by_id.get(nid)
        if cur_pkg is not None:
            cname = cur_pkg["name"]
            if cname in tier.forbidden_transitive_deps:
                failures.append(
                    f"{pkg_name} [{tier.name}]: forbidden transitive dependency `{cname}`"
                )
            # Include both workspace members and local path dependencies (source is None) so
            # external model packages also audit path-linked makos-cuda and vericache-transfer.
            if nid in workspace_members or cur_pkg.get("source") is None:
                local_closure_dirs.add(
                    (cname, pathlib.Path(cur_pkg["manifest_path"]).resolve().parent)
                )
        node = resolve_nodes.get(nid)
        if node is not None:
            for dep_edge in node.get("deps", []):
                stack.append(dep_edge["pkg"])

    if tier.forbid_build_time_cuda_link:
        for wname, wdir in sorted(local_closure_dirs):
            for rs_file in sorted(wdir.rglob("*.rs")):
                if any(part in ("target", ".git") for part in rs_file.parts):
                    continue
                text = rs_file.read_text(encoding="utf-8")
                if FORBIDDEN_LINK_RE.search(text):
                    failures.append(
                        f"{format_path(rs_file, display_base)} ({wname}): "
                        "forbidden build-time CUDA `#[link(...)]` attribute (runtime dlopen only)"
                    )
                if FORBIDDEN_CARGO_LINK_RE.search(text):
                    failures.append(
                        f"{format_path(rs_file, display_base)} ({wname}): "
                        "forbidden build-time CUDA `cargo:rustc-link-lib/arg` directive (runtime dlopen only)"
                    )

    # 4. Single-package feature tree check (zero `vericache/internals` everywhere;
    #    zero `vericache/cuda` and zero unseeded `fastrand/{std,js}` on pure-CPU tiers).
    proc = subprocess.run(
        [
            "cargo",
            "tree",
            "--manifest-path",
            str(tree_manifest),
            "-p",
            pkg_name,
            "--edges",
            "normal,dev,build",
            "--format",
            "{p} [{f}]",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        failures.append(
            f"{pkg_name} [{tier.name}]: `cargo tree` failed: {proc.stderr.strip()}"
        )
    else:
        if VERICACHE_INTERNALS_TREE_RE.search(proc.stdout):
            failures.append(
                f"{pkg_name} [{tier.name}]: dependency tree resolves `vericache` with forbidden feature `internals`"
            )
        if tier.forbid_vericache_cuda_per_pkg and VERICACHE_CUDA_TREE_RE.search(proc.stdout):
            failures.append(
                f"{pkg_name} [{tier.name}]: single-package dependency tree resolves a `vericache` crate with feature `cuda`"
            )
        if tier.forbid_unseeded_rng_per_pkg and FASTRAND_UNSEEDED_TREE_RE.search(proc.stdout):
            failures.append(
                f"{pkg_name} [{tier.name}]: single-package dependency tree resolves `fastrand` with unseeded `std`/`js` feature"
            )

    # 5. Crate-local `clippy.toml` invariants (parsed structurally via `tomllib`).
    clippy_toml = crate_dir / "clippy.toml"
    clippy_label = format_path(clippy_toml, display_base)
    if not clippy_toml.exists():
        failures.append(f"{clippy_label}: missing crate-local `clippy.toml`")
    else:
        try:
            doc = tomllib.loads(clippy_toml.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as err:
            failures.append(f"{clippy_label}: invalid TOML syntax: {err}")
        else:
            actual_types = parse_clippy_disallowed_list(
                doc, "disallowed-types", clippy_label, failures
            )
            actual_methods = parse_clippy_disallowed_list(
                doc, "disallowed-methods", clippy_label, failures
            )
            for banned in tier.required_clippy_disallowed_types:
                if banned not in actual_types:
                    failures.append(
                        f"{clippy_label}: missing active `disallowed-types` entry for `{banned}`"
                    )
            for banned in tier.required_clippy_disallowed_methods:
                if banned not in actual_methods:
                    failures.append(
                        f"{clippy_label}: missing active `disallowed-methods` entry for `{banned}`"
                    )

    # 6. AST-based `// SAFETY:` verification (sole CUDA unsafe boundary).
    if tier.require_safety_comments:
        audit_safety_comments(makos_root, crate_dir, pkg_name, display_base, failures)

    # 7. Scoped `ast-grep` redline rules (lexical, string-literal, and sub-crate exemptions only).
    audit_ast_grep_scopes(makos_root, crate_dir, pkg_name, tier, failures)


def run_workspace_audit(repo_root: pathlib.Path) -> int:
    makos_root = (repo_root / "makos").resolve()
    templates_root = (repo_root / "templates").resolve()
    root_manifest = (repo_root / "Cargo.toml").resolve()
    metadata = load_cargo_metadata(root_manifest)

    failures: list[str] = []

    # Verify root workspace declares `vericache` and `fastrand` with `default-features = false`.
    try:
        root_doc = tomllib.loads(root_manifest.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as err:
        failures.append(f"root Cargo.toml has invalid TOML syntax: {err}")
        root_doc = {}
    ws_deps = root_doc.get("workspace", {}).get("dependencies", {})
    for dep_name in ("vericache", "fastrand"):
        dep_spec = ws_deps.get(dep_name)
        if not isinstance(dep_spec, dict) or dep_spec.get("default-features") is not False:
            failures.append(
                f"root Cargo.toml `[workspace.dependencies]` must declare `{dep_name}` with `default-features = false`"
            )

    workspace_members = set(metadata["workspace_members"])
    discovered: list[tuple[dict, TierPolicy]] = []
    for pkg in sorted(metadata["packages"], key=lambda p: p["name"]):
        if pkg["id"] not in workspace_members:
            continue
        manifest_dir = pathlib.Path(pkg["manifest_path"]).resolve().parent
        under_makos = manifest_dir.is_relative_to(makos_root)
        under_templates = manifest_dir.is_relative_to(templates_root)
        if not (under_makos or under_templates):
            continue

        tier_name = CRATE_TIER_MAP.get(pkg["name"])
        if tier_name is None:
            failures.append(
                f"unregistered workspace crate `{pkg['name']}` at "
                f"`{format_path(manifest_dir, repo_root)}`: add it to `CRATE_TIER_MAP` in `makos/scripts/audit_core.py`"
            )
            continue
        discovered.append((pkg, TIER_POLICIES[tier_name]))

    if not discovered:
        failures.append("fail-closed: zero workspace crates discovered under `makos/` or `templates/`")

    for pkg, tier in discovered:
        audit_package(pkg, tier, metadata, makos_root, repo_root, root_manifest, failures)

    if failures:
        print("MAKOS REDLINE AUDIT FAILED:", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1

    summary = ", ".join(f"{pkg['name']}[{tier.name}]" for pkg, tier in discovered)
    print(f"makos redline audit OK: {len(discovered)} crates verified ({summary})")
    return 0


def run_package_audit(repo_root: pathlib.Path, target_dir: pathlib.Path) -> int:
    makos_root = (repo_root / "makos").resolve()
    pkg_dir = target_dir.resolve()
    manifest_path = (pkg_dir / "Cargo.toml").resolve()
    if not manifest_path.is_file():
        print(
            f"PACKAGE REDLINE AUDIT FAILED: missing `{manifest_path}`",
            file=sys.stderr,
        )
        return 1

    metadata = load_cargo_metadata(manifest_path)
    pkg = next(
        (
            p
            for p in metadata["packages"]
            if pathlib.Path(p["manifest_path"]).resolve() == manifest_path
        ),
        None,
    )
    if pkg is None:
        print(
            f"PACKAGE REDLINE AUDIT FAILED: `cargo metadata` did not contain package for `{manifest_path}`",
            file=sys.stderr,
        )
        return 1

    failures: list[str] = []
    tier = TIER_POLICIES["model-package"]
    audit_package(pkg, tier, metadata, makos_root, pkg_dir, manifest_path, failures)

    if failures:
        print(f"PACKAGE REDLINE AUDIT FAILED ({pkg['name']}):", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1

    print(
        f"package redline audit OK: `{pkg['name']}` passed `{tier.name}` tier gate "
        "(DAG allowlist, zero unsafe, zero build-time CUDA link, clippy.toml, ast-grep)"
    )
    return 0


def main(argv: list[str]) -> int:
    require_tool("cargo")
    require_tool("ast-grep")

    if len(argv) == 3 and argv[1] == "workspace":
        return run_workspace_audit(pathlib.Path(argv[2]).resolve())
    if len(argv) == 4 and argv[1] == "package":
        return run_package_audit(
            pathlib.Path(argv[2]).resolve(),
            pathlib.Path(argv[3]).resolve(),
        )

    print(
        "Usage:\n"
        "  audit_core.py workspace <makos-repo-root>\n"
        "  audit_core.py package <makos-repo-root> <target-model-package-dir>",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
