# Trusted Computing Base & Verification Audit Gates

VeriCache enforces verification integrity through three independent layers executed by `just check vericache` / `just check vericache-dual` (`vericache/Justfile`).

---

## 1. Layer 1: Dual-SMT AND Gate & `--no-cheating`

- **Dual-SMT (`just verify-dual`)**: Every proof item across `vericache-tokens`, `vericache-kernel`, and `vericache-drivers` (both default CPU build and `--features cuda,nvme,rdma`) must verify with **both** `Z3 4.16.0` (`-V spinoff-all`) and `CVC5 1.3.4` (`target/cvc5`, `-V cvc5 -V spinoff-all`) with **zero `rlimit` overrides**.
- **Compiler `--no-cheating`**: Enabled on both `vericache-tokens` and `vericache-kernel` in both Z3 and CVC5 verification runs, so Verus itself rejects `assume`, `admit`, `external_body`, `assume_specification`, and check-weakening flags.
- **`vericache-drivers`**: Isolates all hardware/OS FFI premises strictly inside the 5 whitelisted `drivers/src/sys/*_ffi.rs` files and is audited by Layers 2 and 3.
- **`vericache` (`vericache/api`)**: Pure safe Rust (`#![forbid(unsafe_code)]`) audited for zero `#[link]`, zero spin-loops, and zero `unsafe`.

---

## 2. Layer 2: `tree-sitter-verus` `ast-grep` Rules (`rules/`)

All rules are regression-tested (`rule-tests/*-test.yml`, run via `ast-grep test --custom-languages allow`) using the pinned `tree-sitter-verus` parser (`sgconfig.yml`).

| Rule ID | Scope | Enforced Constraint |
|---|---|---|
| `no-assume-admit-truncate` | `tokens/src`, `kernel/src`, `drivers/src` | Forbids `assume`, `admit`, `assume_specification`, and check-weakening verifier attributes |
| `no-external-escape` | `tokens/src`, `kernel/src`, `drivers/src` | Forbids `verifier::{external, external_fn_specification, external_type_specification, external_trait_specification, allow_in_spec}` |
| `no-external-body` | `tokens/src`, `kernel/src`, non-FFI `drivers/src` | Confines `#[verifier::external_body]` strictly to the 5 `drivers/src/sys/*_ffi.rs` files |
| `no-unsafe` | `tokens/src`, `kernel/src`, non-FFI `drivers/src`, `api/src` | Confines `unsafe` blocks/fn/trait/impl and `extern "C"` blocks strictly to the 5 `drivers/src/sys/*_ffi.rs` files |
| `no-unverified-code` | `tokens/src`, `kernel/src`, non-FFI `drivers/src` | Forbids unverified functions/impls outside `verus!{}` (except `#[cfg(test)]`) |
| `no-panicking-stubs` | `tokens/src`, `kernel/src`, `drivers/src` | Forbids `todo!`, `unimplemented!`, `panic!`, and `.expect(...)` outside `#[cfg(test)]` |
| `no-link-attr` | `tokens/src`, `kernel/src`, `drivers/src`, `api/src` | Forbids build-time `#[link(...)]` driver linkage (runtime `dlopen` / direct syscalls only) |
| `no-spin-loop` | `tokens/src`, `kernel/src`, `drivers/src`, `api/src` | Forbids CPU spin-loops (`std::hint::spin_loop`) |
| `no-rlimit` | `tokens/src`, `kernel/src`, `drivers/src` | Enforces 0 `#[verifier::rlimit(...)]` overrides across all verified crates |

---

## 3. Layer 3: Exact 5-File Pure-Rust TCB Whitelist (`scripts/audit-tcb.sh`)

`just audit` executes `scripts/audit-tcb.sh` to prevent silent TCB expansion. The entire trusted FFI boundary consists of **5 pure-Rust files** (0 C files, 0 headers, 0 `build.rs`, 0 build-time driver `DT_NEEDED`):

| File | Assumed Hardware / Platform Premise |
|---|---|
| `vericache/drivers/src/sys/bootstrap_ffi.rs` | Process-unique node identity and `DmaKeepAlive` owner retention |
| `vericache/drivers/src/sys/host_ffi.rs` | 4 KiB-aligned `posix_memalign` / `free`, external host slab adoption, and host byte/row copies |
| `vericache/drivers/src/sys/cuda_ffi.rs` | Runtime `dlopen("libcuda.so.1")` Driver API bindings for device slabs, host pinning, async copies, and `CUevent` fences |
| `vericache/drivers/src/sys/nvme_ffi.rs` | `O_DIRECT` file/device open and raw Linux `io_uring_setup` / `io_uring_enter` syscall ring semantics |
| `vericache/drivers/src/sys/rdma_ffi.rs` | Runtime `dlopen("libibverbs.so.1")` PD/CQ/QP/MR/Type-2B MW operations, RC QP handshake, and CRC32-framed `TcpChannel` |

`scripts/audit-tcb.sh` fails closed if any other `*ffi*.rs`, `.c`/`.h`/`.cu`/`.cpp`/`.s`/`.S`, or `build.rs` appears under `vericache/`.
