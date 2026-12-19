#!/usr/bin/env python3
"""Declarative architectural redline auditor and single-source `clippy.toml` generator for VeriEngine.

Enforcement is partitioned across three orthogonal layers with zero duplicate checks:
  1. rustc + Cargo DAG (`audit_core.py`): crate allowlists/denylists, feature isolation
     (`vericache/cuda`, `fastrand/std`), build-time CUDA link bans,
     and active crate-root lint attributes (`#![forbid(unsafe_code)]`,
     `#![deny(clippy::disallowed_*)]`, `#![cfg_attr(not(test), deny(...))]`).
  2. clippy (`clippy.toml`, generated from this file and structurally parsed with `tomllib`):
     type-aware, alias-proof, crate-wide bans on `HashMap`/`HashSet`/`RandomState`, wall-clock
     reads, direct VeriCache construction/ops, and synchronous Engine/VMM debug APIs.
  3. ast-grep (`veriengine/rules/*.yml`): anti-suppression (`no-allow-disallowed-lint`), lexical/
     string-literal rules, runtime `dlopen`/`dlsym` CUDA symbol checks, sub-crate whitelisted
     scopes (`src/cache.rs`, `src/sys/*.rs`, `src/{span_driver,debug_driver}.rs`,
     `model-package` `src/` vs `tests/`), and `// SAFETY:` AST site extraction (`unsafe-sites.yml`)
     on `veriengine/cuda/src/`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib


@dataclass(frozen=True)
class ClippyRule:
    """Single canonical `clippy.toml` disallowed type or method entry."""

    path: str
    reason: str


CUDA_SYS_CRATES = frozenset(
    {
        "cudarc",
        "cuda-sys",
        "cublas-sys",
        "nccl-sys",
        "cupti-sys",
    }
)

# These were path dependencies of VeriCache before the crates.io cutover.
# Their linkage policy follows the resolved package, not its source location.
VERUS_SUPPORT_CRATES = frozenset(
    {
        "vstd",
        "verus_builtin",
        "verus_builtin_macros",
        "verus_prettyplease",
        "verus_state_machines_macros",
        "verus_syn",
    }
)

VERICACHE_INTERNAL_CRATES = frozenset(
    {
        "vericache-tokens",
        "vericache-kernel",
        "vericache-drivers",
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

_REASON_VERICACHE_CFG = (
    "Direct VeriCache configuration is confined to veriengine-pool and veriengine/cuda/src/cache.rs."
)
_REASON_VERICACHE_OP = (
    "Direct VeriCache ops are confined to veriengine-pool and veriengine/cuda/src/cache.rs."
)
_REASON_DEBUG_ENGINE = (
    "Synchronous Engine debug and benchmark helpers are confined to veriengine-cuda, offline CLI "
    "debug/span/bench drivers, and integration tests."
)
_REASON_DEBUG_VMM = (
    "Synchronous VMM host I/O helpers are confined to veriengine-cuda, offline CLI debug/span drivers, "
    "and integration tests."
)

CLIPPY_HASH_TYPES: tuple[ClippyRule, ...] = (
    ClippyRule(
        "std::collections::HashMap",
        "Use BTreeMap for deterministic iteration order across processes.",
    ),
    ClippyRule(
        "std::collections::HashSet",
        "Use BTreeSet for deterministic iteration order across processes.",
    ),
    ClippyRule(
        "std::collections::hash_map::RandomState",
        "Avoid non-deterministic hash seeds.",
    ),
    ClippyRule(
        "std::hash::RandomState",
        "Avoid non-deterministic hash seeds.",
    ),
)

CLIPPY_CLOCK_TYPES: tuple[ClippyRule, ...] = (
    ClippyRule(
        "std::time::SystemTime",
        "Pure host state machines must consume logical steps, not wall-clock time.",
    ),
    ClippyRule(
        "std::time::Instant",
        "Pure host state machines must consume logical steps, not wall-clock time.",
    ),
)

CLIPPY_CLOCK_METHODS: tuple[ClippyRule, ...] = (
    ClippyRule(
        "std::time::SystemTime::now",
        "Pure host state machines must not read wall-clock time.",
    ),
    ClippyRule(
        "std::time::SystemTime::elapsed",
        "Pure host state machines must not read wall-clock time.",
    ),
    ClippyRule(
        "std::time::Instant::now",
        "Pure host state machines must not read wall-clock time.",
    ),
)

CLIPPY_VERICACHE_DIRECT_TYPES: tuple[ClippyRule, ...] = tuple(
    ClippyRule(path, _REASON_VERICACHE_CFG)
    for path in (
        "vericache::CacheConfig",
        "vericache::ArenaConfig",
        "vericache::GpuTierConfig",
        "vericache::DramTierConfig",
        "vericache::NvmeTierConfig",
        "vericache::GpuDeviceConfig",
        "vericache::RdmaHubConfig",
        "vericache::PolicyConfig",
        "vericache::TenantQuota",
        "vericache::RoSlabConfig",
        "vericache::RoSlabBacking",
        "vericache::StageHandle",
        "vericache::PullHandle",
        "vericache::ExternalDeviceSlab",
        "vericache::ExternalHostSlab",
        "vericache::ExternalStream",
        "vericache::GpuBacking",
        "vericache::HostBacking",
        "vericache::NvmeBacking",
        "vericache::PeerEndpoint",
        "vericache::CapWireFrame",
        "vericache::GrantCapFrame",
        "vericache::ReleaseCapFrame",
        "vericache::RevokeFenceFrame",
        "vericache::QpEndpointFrame",
        "vericache::TcpChannel",
    )
)

CLIPPY_VERICACHE_DIRECT_METHODS: tuple[ClippyRule, ...] = (
    ClippyRule("vericache::VeriCache::open", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::shutdown", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::set_policy", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::set_tenant_quota", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::ensure_capacity", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::evict_cold", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::evict_tenant", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::add_peer", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::connect_peer", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::register_stream", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::record_sync", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::record_fence", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::stream_wait_fences", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::is_sync_retired", _REASON_VERICACHE_OP),
    ClippyRule(
        "vericache::VeriCache::record_read",
        "Use Lease::record_read or Checkpoint::record_read instead of direct VeriCache::record_read.",
    ),
    ClippyRule("vericache::VeriCache::record_reads", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::record_mut_access", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::alloc_mut", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::alloc_mut_for_tenant", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::alloc_mut_ordered_handoff", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::free_mut", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::write_mut_host", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::read_mut_host", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::freeze_async", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::freeze_sync", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::pin", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::pin_for_tenant", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::read_host", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::copy_to_tier_async", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::copy_to_tier_for_tenant_async", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::copy_mut_to_mut_async", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::stage_to_tier_async", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::stage_to_tier_for_tenant_async", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::poll_stage", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::cancel_stage", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::register_ro_slab", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::gather_ro_rows_to_host", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::poll_ro_gather", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::ro_slab_host_addr", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::grant_remote_read", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::revoke_remote_grant", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::send_rdma_control", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::take_inbound_grants", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::take_inbound_revokes", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::take_completed_rdma_binds", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::take_completed_rdma_revokes", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::pull_slice_from_peer_async", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::poll_pull", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::evict", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::evict_for_tenant", _REASON_VERICACHE_OP),
    ClippyRule("vericache::VeriCache::reclaim", _REASON_VERICACHE_OP),
)

CLIPPY_DEBUG_ENGINE_TYPES: tuple[ClippyRule, ...] = (
    ClippyRule("veriengine_cuda::debug::EngineDebug", _REASON_DEBUG_ENGINE),
    ClippyRule("veriengine_cuda::debug::StatePoolDebug", _REASON_DEBUG_VMM),
    ClippyRule("veriengine_cuda::debug::L2CacheFlusher", _REASON_DEBUG_ENGINE),
)

_REASON_SIM_CACHE = (
    "CPU simulation VeriCache helpers are confined to veriengine-sim; policy crates "
    "implement Scheduler<B: ExecutionBackend> without constructing caches directly."
)

CLIPPY_SIM_CACHE_TYPES: tuple[ClippyRule, ...] = (
    ClippyRule("veriengine_pool::sim_cache::CpuSimCacheConfig", _REASON_SIM_CACHE),
)

CLIPPY_SIM_CACHE_METHODS: tuple[ClippyRule, ...] = (
    ClippyRule("veriengine_pool::sim_cache::open_cpu_sim_cache", _REASON_SIM_CACHE),
    ClippyRule("veriengine_pool::sim_cache::evict_cold_cpu_dram", _REASON_SIM_CACHE),
    ClippyRule("veriengine_pool::sim_cache::close_cpu_sim_cache", _REASON_SIM_CACHE),
)

CLIPPY_HASH_AND_CLOCK_TYPES = CLIPPY_HASH_TYPES + CLIPPY_CLOCK_TYPES

REQUIRED_PROD_RESTRICTION_LINTS = (
    "clippy::unwrap_used",
    "clippy::expect_used",
    "clippy::panic",
    "clippy::todo",
    "clippy::unimplemented",
    "clippy::dbg_macro",
    "clippy::unreachable",
    "clippy::fn_params_excessive_bools",
)

REQUIRED_CUDA_UNSAFE_LINTS = (
    "clippy::undocumented_unsafe_blocks",
    "clippy::multiple_unsafe_ops_per_block",
)

REQUIRED_CUDA_CAST_LINTS = (
    "clippy::cast_possible_truncation",
    "clippy::cast_sign_loss",
    "clippy::cast_possible_wrap",
)

METRICS_BASELINE_REL = pathlib.Path("veriengine/scripts/metrics_baseline.json")

# Role-scoped API header files relative to `veriengine/`.
SDK_API_ROLE_FILES: tuple[tuple[str, pathlib.Path], ...] = (
    ("api_lines_model", pathlib.Path("sdk/api/model.rs")),
    ("api_lines_policy", pathlib.Path("sdk/api/policy.rs")),
    ("api_lines_edge", pathlib.Path("sdk/api/edge.rs")),
)
TESTING_API_ROLE_FILES: tuple[tuple[str, pathlib.Path], ...] = (
    ("api_lines_sim", pathlib.Path("testing/api/sim.rs")),
    ("api_lines_testing_cpu", pathlib.Path("testing/api/cpu.rs")),
    ("api_lines_testing_gpu", pathlib.Path("testing/api/gpu.rs")),
)
REQUIRED_API_DOC_FILES: tuple[pathlib.Path, ...] = (
    pathlib.Path("sdk/api/INDEX.md"),
    pathlib.Path("sdk/api/schemas.md"),
)
FORBIDDEN_LEGACY_API_FILES: tuple[pathlib.Path, ...] = (
    pathlib.Path("sdk/PUBLIC_API.rs"),
    pathlib.Path("sdk/SCHEMAS.md"),
    pathlib.Path("testing/TESTING_API.rs"),
)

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
CRATE_NOT_TEST_DENY_RE = re.compile(
    r"(?m)^\s*#!\[cfg_attr\(\s*not\(\s*test\s*\)\s*,\s*(?:deny|forbid)\(([^)]+)\)\s*,?\s*\)\]\s*$"
)
VERICACHE_CUDA_TREE_RE = re.compile(
    r"vericache(?:-(?:tokens|kernel|drivers))?\s+v[^[]+\[[^]]*\bcuda\b"
)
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
    forbid_stdout_in_lib: bool
    require_safety_comments: bool
    forbid_build_time_cuda_link: bool
    required_clippy_disallowed_types: tuple[ClippyRule, ...]
    required_clippy_disallowed_methods: tuple[ClippyRule, ...]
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
        | {"veriengine-cuda"},
        forbidden_transitive_deps=CUDA_SYS_CRATES | {"veriengine-cuda"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS,
        ast_grep_scopes=(
            AstGrepScope((".",), PURE_CPU_AST_GREP_RULES),
            AstGrepScope(("src",), ("no-pub-result-string",)),
        ),
    ),
    "pure-cpu-weights": TierPolicy(
        name="pure-cpu-weights",
        allowed_core_deps=frozenset({"veriengine-step"}),
        allowed_core_dev_deps=frozenset({"veriengine-step"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | UNSEEDED_RNG_CRATES
        | {"veriengine-cuda"},
        forbidden_transitive_deps=CUDA_SYS_CRATES | {"veriengine-cuda"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS,
        ast_grep_scopes=(
            AstGrepScope((".",), PURE_CPU_AST_GREP_RULES),
            AstGrepScope(("src",), ("no-pub-result-string",)),
        ),
    ),
    "pure-cpu-opt": TierPolicy(
        name="pure-cpu-opt",
        allowed_core_deps=frozenset({"veriengine-step"}),
        allowed_core_dev_deps=frozenset({"veriengine-step"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | UNSEEDED_RNG_CRATES
        | {"veriengine-cuda"},
        forbidden_transitive_deps=CUDA_SYS_CRATES | {"veriengine-cuda"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS,
        ast_grep_scopes=(
            AstGrepScope((".",), PURE_CPU_AST_GREP_RULES),
            AstGrepScope(("src",), ("no-pub-result-string",)),
        ),
    ),
    "pure-cpu-pool": TierPolicy(
        name="pure-cpu-pool",
        allowed_core_deps=frozenset({"vericache"}),
        allowed_core_dev_deps=frozenset({"vericache"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | UNSEEDED_RNG_CRATES
        | {"veriengine-cuda"},
        forbidden_transitive_deps=CUDA_SYS_CRATES | {"veriengine-cuda"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS,
        ast_grep_scopes=(
            AstGrepScope((".",), PURE_CPU_AST_GREP_RULES),
            AstGrepScope(("src",), ("no-pub-result-string",)),
        ),
    ),
    "pure-cpu-contract": TierPolicy(
        name="pure-cpu-contract",
        allowed_core_deps=frozenset({"veriengine-step", "veriengine-weights", "veriengine-pool"}),
        allowed_core_dev_deps=frozenset({"veriengine-step", "veriengine-weights", "veriengine-pool"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | UNSEEDED_RNG_CRATES
        | {"veriengine-cuda"},
        forbidden_transitive_deps=CUDA_SYS_CRATES | {"veriengine-cuda"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES
        + CLIPPY_VERICACHE_DIRECT_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS + CLIPPY_VERICACHE_DIRECT_METHODS,
        ast_grep_scopes=(
            AstGrepScope((".",), PURE_CPU_AST_GREP_RULES),
            AstGrepScope(("src",), ("no-pub-result-string",)),
        ),
    ),
    "pure-cpu-verify": TierPolicy(
        name="pure-cpu-verify",
        allowed_core_deps=frozenset({"veriengine-step", "veriengine-opt", "veriengine-contract"}),
        allowed_core_dev_deps=frozenset({"veriengine-step", "veriengine-opt", "veriengine-contract"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | UNSEEDED_RNG_CRATES
        | {
            "veriengine-cuda",
            "veriengine-pool",
            "vericache",
            "arrow-array",
            "arrow-schema",
            "parquet",
        },
        forbidden_transitive_deps=CUDA_SYS_CRATES
        | {"veriengine-cuda", "arrow-array", "arrow-schema", "parquet"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES
        + CLIPPY_VERICACHE_DIRECT_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS + CLIPPY_VERICACHE_DIRECT_METHODS,
        ast_grep_scopes=(
            AstGrepScope((".",), PURE_CPU_AST_GREP_RULES),
            AstGrepScope(("src",), ("no-pub-result-string",)),
        ),
    ),
    "pure-cpu-bench": TierPolicy(
        name="pure-cpu-bench",
        allowed_core_deps=frozenset({"veriengine-step", "veriengine-opt", "veriengine-contract"}),
        allowed_core_dev_deps=frozenset({"veriengine-step", "veriengine-opt", "veriengine-contract"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | UNSEEDED_RNG_CRATES
        | {
            "veriengine-cuda",
            "veriengine-pool",
            "vericache",
            "arrow-array",
            "arrow-schema",
            "parquet",
        },
        forbidden_transitive_deps=CUDA_SYS_CRATES
        | {"veriengine-cuda", "arrow-array", "arrow-schema", "parquet"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES
        + CLIPPY_VERICACHE_DIRECT_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS + CLIPPY_VERICACHE_DIRECT_METHODS,
        ast_grep_scopes=(
            AstGrepScope((".",), PURE_CPU_AST_GREP_RULES),
            AstGrepScope(("src",), ("no-pub-result-string",)),
        ),
    ),
    "pure-cpu-sim": TierPolicy(
        name="pure-cpu-sim",
        allowed_core_deps=frozenset({"veriengine-step", "veriengine-contract", "veriengine-pool"}),
        allowed_core_dev_deps=frozenset({"veriengine-step", "veriengine-contract", "veriengine-pool"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | UNSEEDED_RNG_CRATES
        | {
            "veriengine-cuda",
            "veriengine-opt",
            "veriengine-verify",
            "veriengine-bench",
            "arrow-array",
            "arrow-schema",
            "parquet",
        },
        forbidden_transitive_deps=CUDA_SYS_CRATES
        | {"veriengine-cuda", "arrow-array", "arrow-schema", "parquet"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES
        + CLIPPY_VERICACHE_DIRECT_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS + CLIPPY_VERICACHE_DIRECT_METHODS,
        ast_grep_scopes=(
            AstGrepScope((".",), PURE_CPU_AST_GREP_RULES),
            AstGrepScope(("src",), ("no-pub-result-string",)),
        ),
    ),
    "cuda-runtime": TierPolicy(
        name="cuda-runtime",
        allowed_core_deps=frozenset({"veriengine-step", "veriengine-weights", "veriengine-pool", "vericache"}),
        allowed_core_dev_deps=frozenset({"veriengine-step", "veriengine-weights", "veriengine-pool", "vericache"}),
        allow_vericache_cuda_feature=True,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES | CUDA_SYS_CRATES,
        forbidden_transitive_deps=CUDA_SYS_CRATES,
        forbid_vericache_cuda_per_pkg=False,
        forbid_unseeded_rng_per_pkg=False,
        forbid_unsafe_targets="non-lib",
        forbid_stdout_in_lib=True,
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
                exclude_paths=("src/sys/dlopen.rs", "src/sys/memory.rs"),
            ),
            AstGrepScope(
                ("src",),
                ("no-direct-vericache-ops",),
                exclude_paths=("src/cache.rs",),
            ),
            AstGrepScope(
                ("src",),
                ("unsafe-sites",),
                exclude_paths=(
                    "src/sys/dlopen.rs",
                    "src/sys/context.rs",
                    "src/sys/memory.rs",
                    "src/sys/stream.rs",
                    "src/sys/module.rs",
                    "src/sys/graph.rs",
                    "src/sys/cublaslt.rs",
                    "src/sys/cupti.rs",
                    "src/sys/ipc.rs",
                    "src/sys/nccl.rs",
                    "src/cache.rs",
                ),
            ),
            AstGrepScope(
                ("src",),
                (
                    "no-pub-result-string",
                    "no-raw-c-void-handle-alias",
                    "no-i8-c-char-buf",
                    "extern-c-must-catch-unwind",
                ),
            ),
            AstGrepScope(
                ("src",),
                ("no-transmute",),
                exclude_paths=("src/sys/dlopen.rs",),
            ),
        ),
    ),
    "runtime-core": TierPolicy(
        name="runtime-core",
        allowed_core_deps=frozenset(
            {
                "veriengine-step",
                "veriengine-weights",
                "veriengine-opt",
                "veriengine-pool",
                "veriengine-contract",
                "veriengine-cuda",
            }
        ),
        allowed_core_dev_deps=frozenset(
            {
                "veriengine-step",
                "veriengine-weights",
                "veriengine-opt",
                "veriengine-pool",
                "veriengine-contract",
                "veriengine-cuda",
            }
        ),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | HTTP_FRONTEND_CRATES
        | {
            "veriengine-verify",
            "veriengine-bench",
            "veriengine-sim",
            "veriengine-cli",
            "veriengine-serve",
            "clap",
            "tokio",
            "arrow-array",
            "arrow-schema",
            "parquet",
        },
        forbidden_transitive_deps=CUDA_SYS_CRATES
        | HTTP_FRONTEND_CRATES
        | {
            "veriengine-verify",
            "veriengine-bench",
            "veriengine-sim",
            "veriengine-cli",
            "veriengine-serve",
            "clap",
            "tokio",
            "arrow-array",
            "arrow-schema",
            "parquet",
        },
        forbid_vericache_cuda_per_pkg=False,
        forbid_unseeded_rng_per_pkg=False,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_TYPES
        + CLIPPY_VERICACHE_DIRECT_TYPES
        + CLIPPY_DEBUG_ENGINE_TYPES,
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
            AstGrepScope(("src",), ("no-pub-result-string",)),
        ),
    ),
    "cli-driver": TierPolicy(
        name="cli-driver",
        allowed_core_deps=frozenset(
            {
                "veriengine-step",
                "veriengine-weights",
                "veriengine-opt",
                "veriengine-pool",
                "veriengine-contract",
                "veriengine-verify",
                "veriengine-bench",
                "veriengine-runtime",
                "veriengine-cuda",
            }
        ),
        allowed_core_dev_deps=frozenset(
            {
                "veriengine-step",
                "veriengine-weights",
                "veriengine-opt",
                "veriengine-pool",
                "veriengine-contract",
                "veriengine-verify",
                "veriengine-bench",
                "veriengine-runtime",
                "veriengine-cuda",
            }
        ),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES | CUDA_SYS_CRATES | HTTP_FRONTEND_CRATES,
        forbidden_transitive_deps=CUDA_SYS_CRATES | HTTP_FRONTEND_CRATES,
        forbid_vericache_cuda_per_pkg=False,
        forbid_unseeded_rng_per_pkg=False,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=False,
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
            AstGrepScope(("src",), ("no-pub-result-string",)),
        ),
    ),
    "edge-serve": TierPolicy(
        name="edge-serve",
        allowed_core_deps=frozenset({"veriengine-contract", "veriengine-runtime"}),
        allowed_core_dev_deps=frozenset({"veriengine-contract", "veriengine-runtime"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | {
            "veriengine-cuda",
            "veriengine-cli",
            "veriengine-verify",
            "veriengine-bench",
            "veriengine-sim",
            "arrow-array",
            "arrow-schema",
            "parquet",
        },
        forbidden_transitive_deps=CUDA_SYS_CRATES
        | {
            "veriengine-cli",
            "veriengine-verify",
            "veriengine-bench",
            "veriengine-sim",
            "arrow-array",
            "arrow-schema",
            "parquet",
        },
        forbid_vericache_cuda_per_pkg=False,
        forbid_unseeded_rng_per_pkg=False,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_TYPES
        + CLIPPY_VERICACHE_DIRECT_TYPES
        + CLIPPY_DEBUG_ENGINE_TYPES,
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
                ("no-pub-result-string", "no-blocking-join-in-drop", "no-thread-sleep"),
            ),
        ),
    ),
    "sdk-facade": TierPolicy(
        name="sdk-facade",
        allowed_core_deps=frozenset(
            {
                "veriengine-step",
                "veriengine-weights",
                "veriengine-pool",
                "veriengine-contract",
                "veriengine-runtime",
                "veriengine-cli",
                "veriengine-serve",
            }
        ),
        allowed_core_dev_deps=frozenset(
            {
                "veriengine-step",
                "veriengine-weights",
                "veriengine-pool",
                "veriengine-contract",
                "veriengine-runtime",
                "veriengine-cli",
                "veriengine-serve",
            }
        ),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | {"veriengine-cuda", "vericache", "veriengine-opt", "veriengine-bench", "veriengine-sim"},
        forbidden_transitive_deps=CUDA_SYS_CRATES,
        forbid_vericache_cuda_per_pkg=False,
        forbid_unseeded_rng_per_pkg=False,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_TYPES
        + CLIPPY_VERICACHE_DIRECT_TYPES
        + CLIPPY_DEBUG_ENGINE_TYPES,
        required_clippy_disallowed_methods=CLIPPY_VERICACHE_DIRECT_METHODS,
        ast_grep_scopes=(
            AstGrepScope(
                ("src",),
                (
                    "no-allow-disallowed-lint",
                    "no-model-or-buffer-literals",
                    "no-dynamic-cuda-alloc",
                    "no-raw-cuda-alloc",
                    "no-pub-result-string",
                ),
            ),
        ),
    ),
    "testing-facade": TierPolicy(
        name="testing-facade",
        allowed_core_deps=frozenset(
            {
                "veriengine-step",
                "veriengine-weights",
                "veriengine-opt",
                "veriengine-pool",
                "veriengine-contract",
                "veriengine-verify",
                "veriengine-bench",
                "veriengine-sim",
                "veriengine-runtime",
                "veriengine-cli",
                "veriengine-serve",
                "veriengine-cuda",
                "vericache",
            }
        ),
        allowed_core_dev_deps=frozenset(
            {
                "veriengine-step",
                "veriengine-weights",
                "veriengine-opt",
                "veriengine-pool",
                "veriengine-contract",
                "veriengine-verify",
                "veriengine-bench",
                "veriengine-sim",
                "veriengine-runtime",
                "veriengine-cli",
                "veriengine-serve",
                "veriengine-cuda",
                "vericache",
            }
        ),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES | CUDA_SYS_CRATES,
        forbidden_transitive_deps=CUDA_SYS_CRATES,
        forbid_vericache_cuda_per_pkg=False,
        forbid_unseeded_rng_per_pkg=False,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
        require_safety_comments=False,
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
                    "no-raw-cuda-alloc",
                ),
            ),
            AstGrepScope(("src",), ("no-pub-result-string",)),
        ),
    ),
    "model-package": TierPolicy(
        name="model-package",
        allowed_core_deps=frozenset({"veriengine"}),
        allowed_core_dev_deps=frozenset({"veriengine", "veriengine-testing"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | {"veriengine-cuda", "vericache"},
        forbidden_transitive_deps=CUDA_SYS_CRATES,
        forbid_vericache_cuda_per_pkg=False,
        forbid_unseeded_rng_per_pkg=False,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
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
                    "no-pub-result-string",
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
        allowed_core_deps=frozenset({"veriengine"}),
        allowed_core_dev_deps=frozenset({"veriengine", "veriengine-testing"}),
        allow_vericache_cuda_feature=False,
        forbidden_direct_deps=VERICACHE_INTERNAL_CRATES
        | CUDA_SYS_CRATES
        | UNSEEDED_RNG_CRATES
        | {"veriengine-cuda", "veriengine-runtime", "veriengine-cli", "vericache"},
        forbidden_transitive_deps=CUDA_SYS_CRATES | {"veriengine-cuda"},
        forbid_vericache_cuda_per_pkg=True,
        forbid_unseeded_rng_per_pkg=True,
        forbid_unsafe_targets="all",
        forbid_stdout_in_lib=True,
        require_safety_comments=False,
        forbid_build_time_cuda_link=True,
        required_clippy_disallowed_types=CLIPPY_HASH_AND_CLOCK_TYPES
        + CLIPPY_VERICACHE_DIRECT_TYPES
        + CLIPPY_SIM_CACHE_TYPES,
        required_clippy_disallowed_methods=CLIPPY_CLOCK_METHODS
        + CLIPPY_VERICACHE_DIRECT_METHODS
        + CLIPPY_SIM_CACHE_METHODS,
        ast_grep_scopes=(
            AstGrepScope((".",), ("no-allow-disallowed-lint", "no-cuda-dep")),
            AstGrepScope(("src",), ("no-pub-result-string",)),
        ),
    ),
}

# Explicit fail-closed registration of every workspace crate under veriengine/* and templates/*.
CRATE_TIER_MAP: dict[str, str] = {
    "veriengine-step": "pure-cpu-ir",
    "veriengine-weights": "pure-cpu-weights",
    "veriengine-opt": "pure-cpu-opt",
    "veriengine-pool": "pure-cpu-pool",
    "veriengine-contract": "pure-cpu-contract",
    "veriengine-verify": "pure-cpu-verify",
    "veriengine-bench": "pure-cpu-bench",
    "veriengine-sim": "pure-cpu-sim",
    "veriengine-cuda": "cuda-runtime",
    "veriengine-runtime": "runtime-core",
    "veriengine-cli": "cli-driver",
    "veriengine-serve": "edge-serve",
    "veriengine": "sdk-facade",
    "veriengine-testing": "testing-facade",
    "veriengine-model-package-template": "model-package",
    "veriengine-policy-template": "policy-template",
    "veriengine-topology-template": "model-package",
}


def is_core_dep(dep_name: str) -> bool:
    return (
        dep_name == "veriengine"
        or dep_name.startswith("veriengine-")
        or dep_name.startswith("vericache")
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
            "(run inside the pinned `script/dev` container where `/opt/veriengine/verus` is mounted).\n"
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


def _toml_str(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def render_clippy_toml(tier: TierPolicy) -> str:
    """Render the canonical single-source `clippy.toml` for a given `TierPolicy`."""
    lines: list[str] = [
        f"# Generated by `just audit sync-clippy` (`veriengine/scripts/audit_core.py`) for tier `{tier.name}`.",
        "# Edit `TIER_POLICIES` in `veriengine/scripts/audit_core.py` and re-run `just audit sync-clippy`.",
        "",
        "disallowed-types = [",
    ]
    for rule in tier.required_clippy_disallowed_types:
        lines.append(
            f"    {{ path = {_toml_str(rule.path)}, reason = {_toml_str(rule.reason)} }},"
        )
    lines.append("]")
    if tier.required_clippy_disallowed_methods:
        lines.append("")
        lines.append("disallowed-methods = [")
        for rule in tier.required_clippy_disallowed_methods:
            lines.append(
                f"    {{ path = {_toml_str(rule.path)}, reason = {_toml_str(rule.reason)} }},"
            )
        lines.append("]")
    return "\n".join(lines) + "\n"


def _parse_lint_list(body: str) -> set[str]:
    lints: set[str] = set()
    cleaned_lines = [line.split("//", 1)[0] for line in body.splitlines()]
    for token in "\n".join(cleaned_lines).split(","):
        lint = token.strip()
        if lint:
            lints.add(lint)
    return lints


def extract_active_crate_forbids(src_text: str) -> set[str]:
    """Return all lint names declared inside unconditional crate-root `#![forbid(...)]` attributes."""
    forbids: set[str] = set()
    for match in CRATE_FORBID_ATTR_RE.finditer(src_text):
        forbids.update(_parse_lint_list(match.group(1)))
    return forbids


def extract_active_crate_denies_or_forbids(src_text: str) -> set[str]:
    """Return all lint names declared inside unconditional `#![deny(...)]` or `#![forbid(...)]` attributes."""
    lints: set[str] = set()
    for match in CRATE_DENY_OR_FORBID_ATTR_RE.finditer(src_text):
        lints.update(_parse_lint_list(match.group(1)))
    return lints


def extract_not_test_crate_denies(src_text: str) -> set[str]:
    """Return all lint names denied unconditionally or under `#![cfg_attr(not(test), deny(...))]`."""
    lints = extract_active_crate_denies_or_forbids(src_text)
    for match in CRATE_NOT_TEST_DENY_RE.finditer(src_text):
        lints.update(_parse_lint_list(match.group(1)))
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
            if any(part in ("target", ".git") for part in rs_file.relative_to(inc_dir).parts):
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


def _isolated_cargo_env(base_dir: pathlib.Path, slot: str) -> dict[str, str] | None:
    """Create a per-worker CARGO_HOME symlinking read-only cache entries to avoid lock contention."""
    cargo_home = pathlib.Path(os.environ.get("CARGO_HOME") or pathlib.Path.home() / ".cargo")
    if not (cargo_home / "registry").exists():
        return None
    isolated = base_dir / f"cargo_{slot}"
    isolated.mkdir()
    for entry in ("bin", "env", "git", "registry"):
        src = cargo_home / entry
        if src.exists():
            (isolated / entry).symlink_to(src)
    env = os.environ.copy()
    env["CARGO_HOME"] = str(isolated)
    return env


def audit_ast_grep_scopes(
    veriengine_root: pathlib.Path,
    crate_dir: pathlib.Path,
    pkg_name: str,
    tier: TierPolicy,
    failures: list[str],
    prefetched_scans: dict[tuple[str, int, str], subprocess.CompletedProcess[str]] | None = None,
) -> None:
    sgconfig = veriengine_root / "sgconfig.yml"
    for scope_idx, scope in enumerate(tier.ast_grep_scopes):
        ctx = f"{pkg_name} [{tier.name}]"
        rs_files = collect_rs_files(
            crate_dir, scope.include_dirs, scope.exclude_paths, failures, ctx
        )
        if not rs_files:
            continue
        file_args = [str(p) for p in rs_files]
        for rule in scope.rules:
            rule_path = veriengine_root / "rules" / f"{rule}.yml"
            if not rule_path.is_file():
                failures.append(f"{ctx}: missing ast-grep rule file `{rule_path}`")
                continue
            key = (pkg_name, scope_idx, rule)
            if prefetched_scans is not None and key in prefetched_scans:
                proc = prefetched_scans[key]
            else:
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
    veriengine_root: pathlib.Path,
    crate_dir: pathlib.Path,
    pkg_name: str,
    display_base: pathlib.Path,
    failures: list[str],
    prefetched_unsafe_sites: subprocess.CompletedProcess[str] | None = None,
) -> None:
    src_dir = (crate_dir / "src").resolve()
    if not src_dir.is_dir():
        failures.append(f"{pkg_name}: missing `src/` directory for `// SAFETY:` audit")
        return
    if prefetched_unsafe_sites is not None:
        proc = prefetched_unsafe_sites
    else:
        sgconfig = veriengine_root / "sgconfig.yml"
        unsafe_sites_rule = veriengine_root / "rules" / "unsafe-sites.yml"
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


def audit_cuda_links(
    metadata: dict,
    root_id: str,
    display_base: pathlib.Path,
    failures: list[str],
    visited: set[str],
) -> None:
    """Scan reachable local and Verus sources once per Cargo resolution."""
    packages = {p["id"]: p for p in metadata["packages"]}
    nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
    members = set(metadata["workspace_members"])
    stack = [root_id]
    sources: set[tuple[str, pathlib.Path]] = set()
    while stack:
        nid = stack.pop()
        if nid in visited:
            continue
        visited.add(nid)
        stack.extend(edge["pkg"] for edge in nodes[nid]["deps"])
        pkg = packages[nid]
        name = pkg["name"]
        if nid in members or pkg.get("source") is None or name in VERUS_SUPPORT_CRATES:
            sources.add((name, pathlib.Path(pkg["manifest_path"]).resolve().parent))

    for name, crate_dir in sorted(sources):
        for rs_file in sorted(crate_dir.rglob("*.rs")):
            # The entire checkout or registry cache may itself live under target/.
            if any(part in ("target", ".git") for part in rs_file.relative_to(crate_dir).parts):
                continue
            text = rs_file.read_text(encoding="utf-8")
            if FORBIDDEN_LINK_RE.search(text):
                failures.append(
                    f"{format_path(rs_file, display_base)} ({name}): "
                    "forbidden build-time CUDA `#[link(...)]` attribute (runtime dlopen only)"
                )
            if FORBIDDEN_CARGO_LINK_RE.search(text):
                failures.append(
                    f"{format_path(rs_file, display_base)} ({name}): "
                    "forbidden build-time CUDA `cargo:rustc-link-lib/arg` directive (runtime dlopen only)"
                )


def audit_package(
    pkg: dict,
    tier: TierPolicy,
    metadata: dict,
    veriengine_root: pathlib.Path,
    display_base: pathlib.Path,
    tree_manifest: pathlib.Path,
    failures: list[str],
    *,
    strict_clippy_exact: bool,
    link_visited: set[str] | None = None,
    prefetched_tree: subprocess.CompletedProcess[str] | None = None,
    prefetched_scans: dict[tuple[str, int, str], subprocess.CompletedProcess[str]] | None = None,
    prefetched_unsafe_sites: subprocess.CompletedProcess[str] | None = None,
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

    # 2. Build scripts & target-level `#![forbid(unsafe_code)]`, `#![deny(clippy::disallowed_*)]`,
    #    and production restriction lints (`unwrap_used`, `expect_used`, `panic`, `todo`,
    #    `unimplemented`, `dbg_macro`, `print_stdout`, `undocumented_unsafe_blocks`,
    #    `multiple_unsafe_ops_per_block`).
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
            not_test_denies = extract_not_test_crate_denies(src_text)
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
            if tier.require_safety_comments and "lib" in kinds:
                for unsafe_lint in REQUIRED_CUDA_UNSAFE_LINTS:
                    if unsafe_lint not in active_denies:
                        failures.append(
                            f"{format_path(src_path, display_base)}: missing active `#![deny({unsafe_lint})]` crate attribute"
                        )
                for cast_lint in REQUIRED_CUDA_CAST_LINTS:
                    if cast_lint not in not_test_denies:
                        failures.append(
                            f"{format_path(src_path, display_base)}: missing `#![cfg_attr(not(test), deny({cast_lint}))]` crate attribute"
                        )
            if "lib" in kinds or "bin" in kinds:
                for prod_lint in REQUIRED_PROD_RESTRICTION_LINTS:
                    if prod_lint not in not_test_denies:
                        failures.append(
                            f"{format_path(src_path, display_base)}: missing `#![cfg_attr(not(test), deny({prod_lint}))]` crate attribute"
                        )
            if "lib" in kinds and tier.forbid_stdout_in_lib:
                if "clippy::print_stdout" not in not_test_denies:
                    failures.append(
                        f"{format_path(src_path, display_base)}: missing `#![cfg_attr(not(test), deny(clippy::print_stdout))]` crate attribute"
                    )

    # 3. All reachable local dependencies and Verus support crates, including
    # registry copies in both the repository and external model package graphs.
    if tier.forbid_build_time_cuda_link:
        audit_cuda_links(
            metadata, pkg["id"], display_base, failures,
            link_visited if link_visited is not None else set(),
        )

    # 4. Single-package feature tree check (zero `vericache/cuda` and zero unseeded
    #    `fastrand/{std,js}` on pure-CPU tiers).
    if prefetched_tree is not None:
        proc = prefetched_tree
    else:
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
        tree_crates: set[str] = set()
        for line in proc.stdout.splitlines():
            m = re.search(r"([A-Za-z0-9_-]+)\s+v\d", line)
            if m:
                tree_crates.add(m.group(1))
        for banned in sorted(tree_crates & tier.forbidden_transitive_deps):
            failures.append(
                f"{pkg_name} [{tier.name}]: forbidden transitive dependency `{banned}`"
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
            required_types = {r.path for r in tier.required_clippy_disallowed_types}
            required_methods = {r.path for r in tier.required_clippy_disallowed_methods}
            for banned in sorted(required_types - actual_types):
                failures.append(
                    f"{clippy_label}: missing active `disallowed-types` entry for `{banned}` "
                    "(run `just audit sync-clippy`)"
                )
            for banned in sorted(required_methods - actual_methods):
                failures.append(
                    f"{clippy_label}: missing active `disallowed-methods` entry for `{banned}` "
                    "(run `just audit sync-clippy`)"
                )
            if strict_clippy_exact:
                for extra in sorted(actual_types - required_types):
                    failures.append(
                        f"{clippy_label}: unexpected `disallowed-types` entry `{extra}` "
                        "not registered in `TIER_POLICIES` (run `just audit sync-clippy`)"
                    )
                for extra in sorted(actual_methods - required_methods):
                    failures.append(
                        f"{clippy_label}: unexpected `disallowed-methods` entry `{extra}` "
                        "not registered in `TIER_POLICIES` (run `just audit sync-clippy`)"
                    )

    # 6. AST-based `// SAFETY:` verification (sole CUDA unsafe boundary).
    if tier.require_safety_comments:
        audit_safety_comments(
            veriengine_root,
            crate_dir,
            pkg_name,
            display_base,
            failures,
            prefetched_unsafe_sites=prefetched_unsafe_sites,
        )

    # 7. Scoped `ast-grep` redline rules (anti-suppression, lexical, string-literal, and sub-crate exemptions).
    audit_ast_grep_scopes(
        veriengine_root,
        crate_dir,
        pkg_name,
        tier,
        failures,
        prefetched_scans=prefetched_scans,
    )


def discover_workspace_crates(
    repo_root: pathlib.Path,
    metadata: dict,
    failures: list[str],
) -> list[tuple[dict, TierPolicy]]:
    veriengine_root = (repo_root / "veriengine").resolve()
    templates_root = (repo_root / "templates").resolve()
    workspace_members = set(metadata["workspace_members"])
    discovered: list[tuple[dict, TierPolicy]] = []
    for pkg in sorted(metadata["packages"], key=lambda p: p["name"]):
        if pkg["id"] not in workspace_members:
            continue
        manifest_dir = pathlib.Path(pkg["manifest_path"]).resolve().parent
        under_veriengine = manifest_dir.is_relative_to(veriengine_root)
        under_templates = manifest_dir.is_relative_to(templates_root)
        if not (under_veriengine or under_templates):
            continue

        tier_name = CRATE_TIER_MAP.get(pkg["name"])
        if tier_name is None:
            failures.append(
                f"unregistered workspace crate `{pkg['name']}` at "
                f"`{format_path(manifest_dir, repo_root)}`: add it to `CRATE_TIER_MAP` in `veriengine/scripts/audit_core.py`"
            )
            continue
        discovered.append((pkg, TIER_POLICIES[tier_name]))
    return discovered


ALLOW_ATTR_RE = re.compile(r"^\s*#!?\[allow\(")
INT_AS_CAST_RE = re.compile(
    r"\bas\s+(?:u8|u16|u32|u64|usize|i8|i16|i32|i64|isize)\b"
)
FN_DEF_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+\"[^\"]*\"\s+)?fn\s+([a-zA-Z_][a-zA-Z0-9_]*)\b"
)
STRING_LIT_RE = re.compile(r'"(?:\\.|[^"\\])*"')
CHAR_LIT_RE = re.compile(r"'(?:\\.|[^'\\])'")


def _strip_comments_and_strings(line: str) -> str:
    """Remove `//` comments and quoted string/char literals from a single Rust source line."""
    no_str = STRING_LIT_RE.sub('""', line)
    no_chr = CHAR_LIT_RE.sub("''", no_str)
    return no_chr.split("//", 1)[0]


def _is_test_only_src_file(src_dir: pathlib.Path, rs_file: pathlib.Path) -> bool:
    rel_parts = rs_file.relative_to(src_dir).parts
    if "tests" in rel_parts:
        return True
    name = rs_file.name
    return name == "tests.rs" or name.endswith("_tests.rs")


def _strip_cfg_test_lines(lines: list[str]) -> list[str]:
    """Blank out items annotated with `#[cfg(test)]` while preserving 1-based line alignment."""
    out: list[str] = []
    skip_mode: str | None = None  # "await_body" or "in_block"
    brace_depth = 0
    for line in lines:
        stripped = line.strip()
        if skip_mode is None:
            if stripped == "#[cfg(test)]" or stripped.startswith("#[cfg(test)] "):
                skip_mode = "await_body"
                brace_depth = 0
                out.append("")
                continue
            out.append(line)
            continue

        out.append("")
        code = _strip_comments_and_strings(line)
        opens = code.count("{")
        closes = code.count("}")
        if skip_mode == "await_body":
            if opens > 0:
                brace_depth += opens - closes
                if brace_depth <= 0:
                    skip_mode = None
                else:
                    skip_mode = "in_block"
            elif ";" in code:
                skip_mode = None
        else:
            brace_depth += opens - closes
            if brace_depth <= 0:
                skip_mode = None
    return out


def _count_tuple_pub_fields(line: str) -> int:
    """Count `pub ` fields inside a rendered single-line tuple struct declaration."""
    idx = line.find("struct ")
    if idx < 0:
        return 0
    pos = idx + len("struct ")
    angle_depth = 0
    open_paren = -1
    while pos < len(line):
        ch = line[pos]
        if ch == "<":
            angle_depth += 1
        elif ch == ">" and angle_depth > 0:
            angle_depth -= 1
        elif ch == "(" and angle_depth == 0:
            open_paren = pos
            break
        pos += 1
    if open_paren < 0:
        return 0

    depth = 0
    close_paren = -1
    for i in range(open_paren, len(line)):
        ch = line[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_paren = i
                break
    if close_paren <= open_paren + 1:
        return 0

    inner = line[open_paren + 1 : close_paren]
    fields: list[str] = []
    cur: list[str] = []
    nest = 0
    for ch in inner:
        if ch in "(<[":
            nest += 1
            cur.append(ch)
        elif ch in ")>]":
            nest = max(0, nest - 1)
            cur.append(ch)
        elif ch == "," and nest == 0:
            fields.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        fields.append(tail)
    return sum(1 for f in fields if f.startswith("pub "))


def compute_rs_surface_units(rs_text: str) -> dict[str, int]:
    """Deterministically parse a generated `.rs` role header and compute ADX surface units.

    `surface_units = top_level_items + pub_methods_and_trait_fns + pub_struct_fields + enum_variants`.
    Free `pub fn` items count once as `top_level_items` and are never double-counted as methods.
    """
    top_level_items = 0
    pub_methods_and_trait_fns = 0
    pub_struct_fields = 0
    enum_variants = 0

    in_mod = False
    block_kind: str | None = None  # "struct", "enum", "enum_variant_struct", "trait", "impl"

    for raw in rs_text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("#["):
            continue
        lead = len(raw) - len(raw.lstrip(" "))
        item_indent = 4 if in_mod else 0
        body_indent = item_indent + 4

        if block_kind is None:
            if not in_mod and stripped.startswith("pub mod ") and stripped.endswith("{"):
                in_mod = True
                continue
            if in_mod and lead == 0 and stripped == "}":
                in_mod = False
                continue
            if lead != item_indent:
                continue
            if re.match(r"^pub\s+struct\b", stripped):
                top_level_items += 1
                if stripped.endswith("{"):
                    block_kind = "struct"
                elif "(" in stripped and ")" in stripped:
                    pub_struct_fields += _count_tuple_pub_fields(stripped)
            elif re.match(r"^pub\s+enum\b", stripped):
                top_level_items += 1
                if stripped.endswith("{"):
                    block_kind = "enum"
            elif re.match(r"^pub\s+(?:unsafe\s+)?trait\b", stripped):
                top_level_items += 1
                if stripped.endswith("{"):
                    block_kind = "trait"
            elif re.match(r"^pub\s+(?:type|const|use)\b", stripped):
                top_level_items += 1
            elif re.match(r"^pub\s+(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?fn\b", stripped):
                top_level_items += 1
            elif stripped.startswith("impl") and stripped.endswith("{"):
                block_kind = "impl"
            continue

        if block_kind == "enum_variant_struct":
            if lead == body_indent and stripped in ("}", "},"):
                block_kind = "enum"
            continue

        if lead == item_indent and stripped == "}":
            block_kind = None
            continue

        if lead == body_indent:
            if block_kind == "struct":
                if stripped.startswith("pub "):
                    pub_struct_fields += 1
            elif block_kind == "enum":
                if stripped.endswith("{"):
                    enum_variants += 1
                    block_kind = "enum_variant_struct"
                elif stripped.endswith(","):
                    enum_variants += 1
            elif block_kind == "trait":
                if re.match(r"^(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?fn\b", stripped):
                    pub_methods_and_trait_fns += 1
            elif block_kind == "impl":
                if re.match(r"^pub\s+(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?fn\b", stripped):
                    pub_methods_and_trait_fns += 1

    total = top_level_items + pub_methods_and_trait_fns + pub_struct_fields + enum_variants
    return {
        "top_level_items": top_level_items,
        "pub_methods_and_trait_fns": pub_methods_and_trait_fns,
        "pub_struct_fields": pub_struct_fields,
        "enum_variants": enum_variants,
        "surface_units": total,
    }


def compute_api_surface_metrics(
    veriengine_root: pathlib.Path,
    failures: list[str],
) -> dict[str, int]:
    """Verify role-scoped API files and compute monotonic ADX surface-unit and line metrics."""
    for legacy_rel in FORBIDDEN_LEGACY_API_FILES:
        legacy_path = veriengine_root / legacy_rel
        if legacy_path.exists():
            failures.append(
                f"API surface audit: obsolete monolithic file `veriengine/{legacy_rel.as_posix()}` "
                "must be deleted (replaced by role-scoped `veriengine/{sdk,testing}/api/*`)"
            )

    for doc_rel in REQUIRED_API_DOC_FILES:
        doc_path = veriengine_root / doc_rel
        if not doc_path.is_file():
            failures.append(
                f"API surface audit: missing required generated doc `veriengine/{doc_rel.as_posix()}` "
                "(run `just audit sync-api`)"
            )

    metrics: dict[str, int] = {}
    sdk_surface_units = 0
    for metric_key, role_rel in SDK_API_ROLE_FILES:
        role_path = veriengine_root / role_rel
        if not role_path.is_file():
            failures.append(
                f"API surface audit: missing required role header `veriengine/{role_rel.as_posix()}` "
                "(run `just audit sync-api`)"
            )
            metrics[metric_key] = 0
            continue
        text = role_path.read_text(encoding="utf-8")
        metrics[metric_key] = len(text.splitlines())
        sdk_surface_units += compute_rs_surface_units(text)["surface_units"]

    testing_surface_units = 0
    for metric_key, role_rel in TESTING_API_ROLE_FILES:
        role_path = veriengine_root / role_rel
        if not role_path.is_file():
            failures.append(
                f"API surface audit: missing required role header `veriengine/{role_rel.as_posix()}` "
                "(run `just audit sync-api`)"
            )
            metrics[metric_key] = 0
            continue
        text = role_path.read_text(encoding="utf-8")
        metrics[metric_key] = len(text.splitlines())
        testing_surface_units += compute_rs_surface_units(text)["surface_units"]

    metrics["sdk_surface_units"] = sdk_surface_units
    metrics["testing_surface_units"] = testing_surface_units
    return metrics


def compute_workspace_metrics(
    veriengine_root: pathlib.Path,
    discovered: list[tuple[dict, TierPolicy]],
    failures: list[str],
    prefetched_unsafe_sites: subprocess.CompletedProcess[str] | None = None,
) -> dict[str, int]:
    """Compute deterministic static code-health metrics across production `src/` files."""
    allow_attrs = 0
    non_cuda_int_as_casts = 0
    long_fns_over_200 = 0
    max_fn_lines = 0

    for pkg, _tier in discovered:
        pkg_name = pkg["name"]
        crate_dir = pathlib.Path(pkg["manifest_path"]).resolve().parent
        src_dir = (crate_dir / "src").resolve()
        if not src_dir.is_dir():
            continue
        is_cuda = pkg_name == "veriengine-cuda"
        for rs_file in sorted(src_dir.rglob("*.rs")):
            if _is_test_only_src_file(src_dir, rs_file):
                continue
            raw_lines = rs_file.read_text(encoding="utf-8").splitlines()
            prod_lines = _strip_cfg_test_lines(raw_lines)

            # Track production function line spans via brace depth.
            in_fn = False
            fn_await_brace = False
            fn_start = 0
            fn_depth = 0

            for idx, line in enumerate(prod_lines):
                if not line:
                    continue
                if ALLOW_ATTR_RE.match(line):
                    allow_attrs += 1
                code = _strip_comments_and_strings(line)
                if not is_cuda and INT_AS_CAST_RE.search(code):
                    non_cuda_int_as_casts += len(INT_AS_CAST_RE.findall(code))

                opens = code.count("{")
                closes = code.count("}")

                if not in_fn:
                    if FN_DEF_RE.match(code):
                        fn_start = idx
                        if opens > 0:
                            fn_depth = opens - closes
                            if fn_depth <= 0:
                                span = 1
                                max_fn_lines = max(max_fn_lines, span)
                                if span > 200:
                                    long_fns_over_200 += 1
                            else:
                                in_fn = True
                                fn_await_brace = False
                        elif ";" not in code:
                            in_fn = True
                            fn_await_brace = True
                            fn_depth = 0
                else:
                    if fn_await_brace:
                        if opens > 0:
                            fn_depth = opens - closes
                            fn_await_brace = False
                            if fn_depth <= 0:
                                span = idx - fn_start + 1
                                max_fn_lines = max(max_fn_lines, span)
                                if span > 200:
                                    long_fns_over_200 += 1
                                in_fn = False
                        elif ";" in code:
                            in_fn = False
                            fn_await_brace = False
                    else:
                        fn_depth += opens - closes
                        if fn_depth <= 0:
                            span = idx - fn_start + 1
                            max_fn_lines = max(max_fn_lines, span)
                            if span > 200:
                                long_fns_over_200 += 1
                            in_fn = False

    # Count unique AST `unsafe` sites in `veriengine/cuda/src` via `unsafe-sites.yml`.
    unsafe_sites = 0
    if prefetched_unsafe_sites is not None:
        proc = prefetched_unsafe_sites
    else:
        cuda_src_dir = (veriengine_root / "cuda" / "src").resolve()
        sgconfig = veriengine_root / "sgconfig.yml"
        unsafe_sites_rule = veriengine_root / "rules" / "unsafe-sites.yml"
        proc = subprocess.run(
            [
                "ast-grep",
                "scan",
                "-c",
                str(sgconfig),
                "-r",
                str(unsafe_sites_rule),
                "--json=compact",
                str(cuda_src_dir),
            ],
            capture_output=True,
            text=True,
        )
    if proc.returncode not in (0, 1):
        failures.append(
            f"static metrics ratchet: `ast-grep` failed counting unsafe sites: {proc.stderr.strip()}"
        )
    else:
        try:
            matches = json.loads(proc.stdout) if proc.stdout.strip() else []
        except json.JSONDecodeError as err:
            failures.append(f"static metrics ratchet: invalid ast-grep JSON: {err}")
        else:
            unique_sites = {
                (pathlib.Path(m["file"]).resolve(), int(m["range"]["start"]["line"]))
                for m in matches
            }
            unsafe_sites = len(unique_sites)

    api_metrics = compute_api_surface_metrics(veriengine_root, failures)

    return {
        "allow_attrs": allow_attrs,
        "unsafe_sites": unsafe_sites,
        "non_cuda_int_as_casts": non_cuda_int_as_casts,
        "long_fns_over_200": long_fns_over_200,
        "max_fn_lines": max_fn_lines,
        **api_metrics,
    }


def audit_metrics_ratchet(
    repo_root: pathlib.Path,
    veriengine_root: pathlib.Path,
    discovered: list[tuple[dict, TierPolicy]],
    failures: list[str],
    prefetched_unsafe_sites: subprocess.CompletedProcess[str] | None = None,
) -> dict[str, int]:
    """Fail-closed debt ratchet: production debt metrics may decrease but never exceed baseline."""
    current = compute_workspace_metrics(
        veriengine_root,
        discovered,
        failures,
        prefetched_unsafe_sites=prefetched_unsafe_sites,
    )
    baseline_path = (repo_root / METRICS_BASELINE_REL).resolve()
    if not baseline_path.is_file():
        failures.append(
            f"missing static debt ratchet baseline `{METRICS_BASELINE_REL}` "
            "(run `just audit sync-metrics`)"
        )
        return current
    try:
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        failures.append(f"invalid JSON in `{METRICS_BASELINE_REL}`: {err}")
        return current

    for key, actual in current.items():
        if key not in baseline or not isinstance(baseline[key], int):
            failures.append(
                f"`{METRICS_BASELINE_REL}` missing integer baseline for `{key}` "
                "(run `just audit sync-metrics`)"
            )
            continue
        limit = baseline[key]
        if actual > limit:
            failures.append(
                f"static debt ratchet regression: `{key}` increased from {limit} to {actual} "
                f"(reduce debt before merging; baseline in `{METRICS_BASELINE_REL}`)"
            )
    return current


def run_sync_metrics(repo_root: pathlib.Path) -> int:
    veriengine_root = (repo_root / "veriengine").resolve()
    root_manifest = (repo_root / "Cargo.toml").resolve()
    metadata = load_cargo_metadata(root_manifest)
    failures: list[str] = []
    discovered = discover_workspace_crates(repo_root, metadata, failures)
    current = compute_workspace_metrics(veriengine_root, discovered, failures)
    if failures:
        print("SYNC METRICS FAILED:", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1
    baseline_path = (repo_root / METRICS_BASELINE_REL).resolve()
    rendered = json.dumps(current, indent=2, sort_keys=True) + "\n"
    baseline_path.write_text(rendered, encoding="utf-8")
    print(f"updated {METRICS_BASELINE_REL}: {json.dumps(current, sort_keys=True)}")
    return 0


def audit_vericache_rule_parity(veriengine_root: pathlib.Path, failures: list[str]) -> None:
    """Verify exact lockstep parity between `CLIPPY_VERICACHE_DIRECT_{TYPES,METHODS}` and
    `veriengine/rules/no-direct-vericache-ops.yml` so ast-grep and clippy rules never drift."""
    rule_path = veriengine_root / "rules" / "no-direct-vericache-ops.yml"
    if not rule_path.is_file():
        failures.append(f"{rule_path}: missing ast-grep rule for VeriCache parity check")
        return

    text = rule_path.read_text(encoding="utf-8")
    regexes = re.findall(r"regex:\s*'([^']+)'", text)
    if len(regexes) != 7:
        failures.append(
            f"{rule_path}: expected 7 regex clauses (3 method, 1 VeriCache UFCS, 3 type), found {len(regexes)}"
        )
        return

    def parse_alt(pat: str, prefix: str, suffix: str) -> set[str] | None:
        if not (pat.startswith(prefix) and pat.endswith(suffix)):
            return None
        inner = pat[len(prefix) : len(pat) - len(suffix)]
        return set(inner.split("|")) if inner else set()

    field_m0 = parse_alt(regexes[0], "^(", ")$")
    field_m1 = parse_alt(regexes[1], "^(", ")$")
    scoped_m = parse_alt(regexes[2], "^(", ")$")
    ufcs_m = parse_alt(regexes[3], "(^|::)VeriCache::(", ")$")
    use_t = parse_alt(regexes[4], r"\b(", r")\b")
    type_t = parse_alt(regexes[5], "^(", ")$")
    ident_t = parse_alt(regexes[6], "^(", ")$")

    if None in (field_m0, field_m1, scoped_m, ufcs_m, use_t, type_t, ident_t):
        failures.append(f"{rule_path}: unexpected regex structure in VeriCache parity check")
        return

    if not (field_m0 == field_m1 == scoped_m):
        failures.append(f"{rule_path}: method regex clauses 1-3 diverged")
    if not (use_t == type_t == ident_t):
        failures.append(f"{rule_path}: type regex clauses 5-7 diverged")

    clippy_methods = {
        r.path.removeprefix("vericache::VeriCache::") for r in CLIPPY_VERICACHE_DIRECT_METHODS
    }
    yaml_methods = (field_m0 or set()) | (ufcs_m or set())
    if yaml_methods != clippy_methods:
        missing = sorted(clippy_methods - yaml_methods)
        extra = sorted(yaml_methods - clippy_methods)
        failures.append(
            f"{rule_path}: direct method parity mismatch vs CLIPPY_VERICACHE_DIRECT_METHODS "
            f"(missing={missing}, extra={extra})"
        )

    clippy_types = {r.path.removeprefix("vericache::") for r in CLIPPY_VERICACHE_DIRECT_TYPES}
    yaml_types = type_t or set()
    if yaml_types != clippy_types:
        missing = sorted(clippy_types - yaml_types)
        extra = sorted(yaml_types - clippy_types)
        failures.append(
            f"{rule_path}: direct type parity mismatch vs CLIPPY_VERICACHE_DIRECT_TYPES "
            f"(missing={missing}, extra={extra})"
        )


def run_workspace_audit(repo_root: pathlib.Path) -> int:
    veriengine_root = (repo_root / "veriengine").resolve()
    root_manifest = (repo_root / "Cargo.toml").resolve()
    metadata = load_cargo_metadata(root_manifest)

    failures: list[str] = []
    audit_vericache_rule_parity(veriengine_root, failures)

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

    discovered = discover_workspace_crates(repo_root, metadata, failures)
    if not discovered:
        failures.append("fail-closed: zero workspace crates discovered under `veriengine/` or `templates/`")

    # Pre-fetch independent read-only `cargo tree` and `ast-grep` scans concurrently
    # across all discovered crates while keeping failure ordering deterministic.
    sgconfig = veriengine_root / "sgconfig.yml"
    cuda_src_dir = (veriengine_root / "cuda" / "src").resolve()
    unsafe_sites_rule = veriengine_root / "rules" / "unsafe-sites.yml"

    scan_jobs: list[tuple[tuple[str, int, str], list[str]]] = []
    for pkg, tier in discovered:
        pkg_name = pkg["name"]
        crate_dir = pathlib.Path(pkg["manifest_path"]).resolve().parent
        scratch_failures: list[str] = []
        for scope_idx, scope in enumerate(tier.ast_grep_scopes):
            rs_files = collect_rs_files(
                crate_dir, scope.include_dirs, scope.exclude_paths, scratch_failures, pkg_name
            )
            if not rs_files:
                continue
            file_args = [str(p) for p in rs_files]
            for rule in scope.rules:
                rule_path = veriengine_root / "rules" / f"{rule}.yml"
                if rule_path.is_file():
                    scan_jobs.append(
                        (
                            (pkg_name, scope_idx, rule),
                            [
                                "ast-grep",
                                "scan",
                                "-c",
                                str(sgconfig),
                                "-r",
                                str(rule_path),
                                *file_args,
                            ],
                        )
                    )

    max_workers = min(max(len(discovered) + len(scan_jobs) + 1, 1), min(os.cpu_count() or 8, 32))
    prefetched_trees: dict[str, subprocess.CompletedProcess[str]] = {}
    prefetched_scans: dict[tuple[str, int, str], subprocess.CompletedProcess[str]] = {}
    prefetched_unsafe_sites: subprocess.CompletedProcess[str] | None = None

    with tempfile.TemporaryDirectory() as cargo_tmp, ThreadPoolExecutor(max_workers=max_workers) as pool:
        cargo_tmp_path = pathlib.Path(cargo_tmp)
        tree_futs = {
            pkg["name"]: pool.submit(
                subprocess.run,
                [
                    "cargo",
                    "tree",
                    "--manifest-path",
                    str(root_manifest),
                    "-p",
                    pkg["name"],
                    "--edges",
                    "normal,dev,build",
                    "--format",
                    "{p} [{f}]",
                ],
                env=_isolated_cargo_env(cargo_tmp_path, str(idx)),
                capture_output=True,
                text=True,
            )
            for idx, (pkg, _tier) in enumerate(discovered)
        }
        scan_futs = {
            key: pool.submit(subprocess.run, cmd, capture_output=True, text=True)
            for key, cmd in scan_jobs
        }
        unsafe_fut = pool.submit(
            subprocess.run,
            [
                "ast-grep",
                "scan",
                "-c",
                str(sgconfig),
                "-r",
                str(unsafe_sites_rule),
                "--json=compact",
                str(cuda_src_dir),
            ],
            capture_output=True,
            text=True,
        )
        for pkg_name, fut in tree_futs.items():
            prefetched_trees[pkg_name] = fut.result()
        for key, fut in scan_futs.items():
            prefetched_scans[key] = fut.result()
        prefetched_unsafe_sites = unsafe_fut.result()

    link_visited: set[str] = set()
    for pkg, tier in discovered:
        audit_package(
            pkg,
            tier,
            metadata,
            veriengine_root,
            repo_root,
            root_manifest,
            failures,
            strict_clippy_exact=True,
            link_visited=link_visited,
            prefetched_tree=prefetched_trees.get(pkg["name"]),
            prefetched_scans=prefetched_scans,
            prefetched_unsafe_sites=prefetched_unsafe_sites if tier.require_safety_comments else None,
        )

    metrics = audit_metrics_ratchet(
        repo_root,
        veriengine_root,
        discovered,
        failures,
        prefetched_unsafe_sites=prefetched_unsafe_sites,
    )

    if failures:
        print("VERIENGINE REDLINE AUDIT FAILED:", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1

    summary = ", ".join(f"{pkg['name']}[{tier.name}]" for pkg, tier in discovered)
    metrics_str = ", ".join(f"{k}={v}" for k, v in sorted(metrics.items()))
    print(f"veriengine redline audit OK: {len(discovered)} crates verified ({summary}); metrics({metrics_str})")
    return 0


def run_sync_clippy(repo_root: pathlib.Path) -> int:
    root_manifest = (repo_root / "Cargo.toml").resolve()
    metadata = load_cargo_metadata(root_manifest)
    failures: list[str] = []
    discovered = discover_workspace_crates(repo_root, metadata, failures)
    if failures:
        print("SYNC CLIPPY FAILED:", file=sys.stderr)
        for item in failures:
            print(f"  - {item}", file=sys.stderr)
        return 1

    updated = 0
    for pkg, tier in discovered:
        crate_dir = pathlib.Path(pkg["manifest_path"]).resolve().parent
        clippy_toml = crate_dir / "clippy.toml"
        rendered = render_clippy_toml(tier)
        prev = clippy_toml.read_text(encoding="utf-8") if clippy_toml.exists() else None
        if prev != rendered:
            clippy_toml.write_text(rendered, encoding="utf-8")
            updated += 1
            print(f"updated {format_path(clippy_toml, repo_root)} [{tier.name}]")

    print(
        f"clippy.toml sync OK: {len(discovered)} workspace crates checked, {updated} updated"
    )
    return 0


def run_sync_package_clippy(target_dir: pathlib.Path) -> int:
    pkg_dir = target_dir.resolve()
    manifest_path = (pkg_dir / "Cargo.toml").resolve()
    if not manifest_path.is_file():
        print(f"SYNC PACKAGE CLIPPY FAILED: missing `{manifest_path}`", file=sys.stderr)
        return 1
    tier = TIER_POLICIES["model-package"]
    clippy_toml = pkg_dir / "clippy.toml"
    rendered = render_clippy_toml(tier)
    prev = clippy_toml.read_text(encoding="utf-8") if clippy_toml.exists() else None
    if prev != rendered:
        clippy_toml.write_text(rendered, encoding="utf-8")
        print(f"updated {clippy_toml} [{tier.name}]")
    else:
        print(f"clippy.toml already up to date: {clippy_toml} [{tier.name}]")
    return 0


def run_package_audit(repo_root: pathlib.Path, target_dir: pathlib.Path) -> int:
    veriengine_root = (repo_root / "veriengine").resolve()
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
    audit_package(
        pkg,
        tier,
        metadata,
        veriengine_root,
        pkg_dir,
        manifest_path,
        failures,
        strict_clippy_exact=False,
    )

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

    if len(argv) == 3 and argv[1] == "workspace":
        require_tool("ast-grep")
        return run_workspace_audit(pathlib.Path(argv[2]).resolve())
    if len(argv) == 4 and argv[1] == "package":
        require_tool("ast-grep")
        return run_package_audit(
            pathlib.Path(argv[2]).resolve(),
            pathlib.Path(argv[3]).resolve(),
        )
    if len(argv) == 3 and argv[1] == "sync-clippy":
        return run_sync_clippy(pathlib.Path(argv[2]).resolve())
    if len(argv) == 3 and argv[1] == "sync-package-clippy":
        return run_sync_package_clippy(pathlib.Path(argv[2]).resolve())
    if len(argv) == 3 and argv[1] == "sync-metrics":
        require_tool("ast-grep")
        return run_sync_metrics(pathlib.Path(argv[2]).resolve())

    print(
        "Usage:\n"
        "  audit_core.py workspace <veriengine-repo-root>\n"
        "  audit_core.py package <veriengine-repo-root> <target-model-package-dir>\n"
        "  audit_core.py sync-clippy <veriengine-repo-root>\n"
        "  audit_core.py sync-package-clippy <target-model-package-dir>\n"
        "  audit_core.py sync-metrics <veriengine-repo-root>",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
