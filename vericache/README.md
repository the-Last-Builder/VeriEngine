# VeriCache

Verus-verified, location-transparent 4-tier storage subsystem spanning GPU VRAM, pinned Host DRAM, local NVMe (`io_uring` `O_DIRECT`), and RDMA / GPUDirect RDMA pools. All formal proofs are verified under **Verus + Z3 4.16.0** (`--no-cheating` on `vericache-tokens` and `vericache-kernel`), backed by 9 `tree-sitter-verus` `ast-grep` rules and a pure-Rust runtime-`dlopen` FFI boundary with zero C code and zero `build.rs` scripts.

## Workspace Crates

| Crate | Path | Role | TCB Status |
|---|---|---|---|
| `vericache-tokens` | `vericache/tokens/` | Abstract asynchronous access `History`, race-freedom & read-last-write theorems, `HistoryTokens` VerusSync PCM, `WriteOnceTokens`, and slot-level `TransferDomain` (`SlotLoc`/`SlotRef`) | **Zero TCB** (`#![forbid(unsafe_code)]`, `--no-cheating`) |
| `vericache-kernel` | `vericache/kernel/` | Hardware-independent `SlotMonitor` state machine, `ValueCertificate` provenance, `SlidingBitmap` timeline, `Catalog`, `ReadOnlySlab`, and Type-2B RDMA capability protocol | **Zero TCB** (`#![forbid(unsafe_code)]`, `--no-cheating`) |
| `vericache-drivers` | `vericache/drivers/` | Verified `DriverGate` wrappers (`cuda_gate`, `data_gate`, `nvme_gate`, `rdma_gate`) and 5 pure-Rust runtime-`dlopen`/syscall FFI modules under `src/sys/*_ffi.rs` | Confined strictly to 5 `src/sys/*_ffi.rs` files (0 C, 0 `build.rs`) |
| `vericache` | `vericache/api/` | Safe, deterministic multi-arena Sans-IO facade (`VeriCache`, move-only RAII handles, `TenantQuota`, `StageHandle`/`PullHandle`, `EventFence`, zero-CUDA-in-`Drop`) | `#![forbid(unsafe_code)]`, zero build-time driver linkage |

## Quickstart

Formal verification, TCB audits, and `verusfmt` checks run inside `localhost/veriengine-verify:13.0.2` (`script/verify`), while erased compilation and tests run in `localhost/veriengine-dev:13.0.2` (`script/dev`):

```bash
# Full formal gate (Z3 verify + --no-cheating + AST/TCB audit + verusfmt)
just check vericache

# Audit TCB whitelist and tree-sitter-verus ast-grep rules only
./script/verify exec just --justfile vericache/Justfile audit

# Fast inner-loop verification of a single module
./script/verify exec just --justfile vericache/Justfile focus vericache-kernel monitor

# Erased Rust compilation across all VeriCache crates
./script/dev exec just --justfile vericache/Justfile cargo-check
```

## Documentation

The Verus source files and their `requires`/`ensures` contracts are the canonical specification. Subsystem documentation lives under `docs/`:

- [Architecture & Layer Model](docs/architecture.md) — 4-crate dependency DAG, `TransferDomain` slot ownership, `SlotMonitor` invariants, RDMA Type-2B MW isolation, and the Sans-IO `VeriCache` facade.
- [TCB & Audit Gates](docs/tcb-and-audit.md) — Z3 + `--no-cheating`, all 9 `tree-sitter-verus` `ast-grep` rules, and the 5-file pure-Rust FFI whitelist (`scripts/audit-tcb.sh`).
- [Development & Hardware Testing](docs/development.md) — pinned container toolchain, `just` recipes, formatting discipline, and GPU/NVMe/RDMA hardware testing.
