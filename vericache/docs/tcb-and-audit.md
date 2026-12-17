# Trusted Computing Base & Verification Audit Gates

VeriCache enforces verification integrity through three mechanical layers executed by `just check vericache` (`vericache/Justfile`).

## 1. Verus + Z3 Verification & `--no-cheating`

- **Z3 Gate (`just verify`)**: Every proof item across `vericache-tokens`, `vericache-kernel`, and `vericache-drivers` (both default CPU build and `--features cuda,nvme,rdma`) must verify under **Z3 4.16.0** (`-V spinoff-all`) with **zero `--rlimit` overrides**.
- **Compiler `--no-cheating`**: Enabled on `vericache-tokens` and `vericache-kernel`, causing Verus itself to reject any `assume`, `admit`, `external_body`, `assume_specification`, or verification-weakening attribute.
- **Unsafe isolation**: `vericache-tokens`, `vericache-kernel`, and `vericache` (`api/`) all enforce `#![forbid(unsafe_code)]` on their crate roots.

## 2. `tree-sitter-verus` `ast-grep` Rules (`rules/`)

All 9 AST rules are regression-tested (`rule-tests/*-test.yml`, run via `ast-grep test --custom-languages allow`) against the pinned `tree-sitter-verus` parser (`sgconfig.yml`):

| Rule ID | Scope | Enforced Constraint |
|---|---|---|
| `no-assume-admit-truncate` | `tokens/src`, `kernel/src`, `drivers/src` | Forbids `assume`, `admit`, `assume_specification`, `axiom`, and check-weakening verifier attributes |
| `no-external-escape` | `tokens/src`, `kernel/src`, `drivers/src` | Forbids `verifier::{external, external_*_specification, external_trait_extension, allow_in_spec}` |
| `no-external-body` | `tokens/src`, `kernel/src`, non-FFI `drivers/src` | Confines `#[verifier::external_body]` strictly to the 5 `drivers/src/sys/*_ffi.rs` files |
| `no-unsafe` | `tokens/src`, `kernel/src`, non-FFI `drivers/src`, `api/src` | Confines `unsafe` blocks/fn/trait/impl and `extern "C"` strictly to the 5 `drivers/src/sys/*_ffi.rs` files |
| `no-unverified-code` | `tokens/src`, `kernel/src`, non-FFI `drivers/src` | Forbids unverified functions/impls outside `verus!{}` (except `#[cfg(test)]`) |
| `no-panicking-stubs` | `tokens/src`, `kernel/src`, `drivers/src` | Forbids `todo!`, `unimplemented!`, `panic!`, and `.expect(...)` outside `#[cfg(test)]` |
| `no-hardware-import-in-core` | `tokens/src`, `kernel/src` | Prevents hardware-independent crates from importing OS/hardware driver modules |
| `no-link-attr` | `tokens/src`, `kernel/src`, `drivers/src`, `api/src` | Forbids build-time `#[link(...)]` driver linkage (runtime `dlopen` / direct syscalls only) |
| `no-spin-loop` | `tokens/src`, `kernel/src`, `drivers/src`, `api/src` | Forbids CPU spin-loops (`std::hint::spin_loop`) |

## 3. Exact FFI Whitelist (`scripts/audit-tcb.sh`)

`scripts/audit-tcb.sh` fails closed if any of the following invariants drift:

1. **Exact FFI file set**: Only these 5 files may match `*ffi*.rs` across `tokens/`, `kernel/`, `drivers/`, and `api/`:
   - `drivers/src/sys/bootstrap_ffi.rs` — process/node unique initialization and mirror handles
   - `drivers/src/sys/host_ffi.rs` — page-aligned pinned host DRAM slabs
   - `drivers/src/sys/cuda_ffi.rs` — runtime-`dlopen` CUDA Driver contexts, streams, events, and GDR ordering
   - `drivers/src/sys/nvme_ffi.rs` — `O_DIRECT` file descriptors and Linux `io_uring` syscalls
   - `drivers/src/sys/rdma_ffi.rs` — runtime-`dlopen` `libibverbs` PD/CQ/QP/MR/Type-2B MW and TCP control channel
2. **Zero native C/C++/CUDA/assembly files** anywhere under `tokens/`, `kernel/`, `drivers/`, or `api/`.
3. **Zero `build.rs` scripts** and zero custom `build = ...` keys in any `Cargo.toml`.
4. **Zero `--rlimit` overrides** in `vericache/Justfile`.
5. **Mandatory `#![forbid(unsafe_code)]`** in `tokens/src/lib.rs`, `kernel/src/lib.rs`, and `api/src/lib.rs`.
6. **Exact per-crate `ast-grep` scan commands** in `{tokens,kernel,drivers}/Justfile`, preventing exclusion globs from widening beyond `'!src/sys/*_ffi.rs'`.
