# Development & Hardware Testing Guide

## 1. Container Toolchain

VeriCache compiles erased Rust inside `localhost/makos-dev:13.0.2` (`image/Containerfile.dev`) and runs formal Verus verification, `verusfmt`, and `tree-sitter-verus` audits inside `localhost/makos-verify:13.0.2` (`image/Containerfile.verify`, pinned versions in `image/artifacts.env`):

- **Base**: `nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04` (CUDA toolkit, `ibverbs-providers`)
- **Rust / Verus**: Rust `1.99.1`, Verus `0.2026.11.02.8bf68ee`
- **SMT Solvers (`makos-verify`)**: Z3 `4.16.0` (`VERUS_Z3_PATH`), CVC5 `1.3.4` (`VERUS_CVC5_PATH`)
- **Tooling**: `ast-grep` `0.51.3`, `just` `1.59.0` (`makos-dev`); `verusfmt` `v0.7.4` + `tree-sitter-verus` (`makos-verify`)

Use `script/verify` (formal proofs, audits, `verusfmt`) and `script/dev` (erased builds, CPU/GPU tests) from the repository root:

```bash
./script/verify exec <cmd...>  # Run Verus / audit / verusfmt inside makos-verify
./script/dev exec <cmd...>     # Run erased CPU build/test inside makos-dev
```

---

## 2. Common `just` Recipes

From the repository root, run `just check vericache` (fast Z3 gate) or `just check vericache-dual` (full `Z3 ∧ CVC5` gate). Inside `vericache/Justfile`:

| Recipe | Purpose |
|---|---|
| `verify` | Verify `vericache-tokens` (`--no-cheating`), `vericache-kernel` (`--no-cheating`), and `vericache-drivers` (default & `cuda,nvme,rdma`) under Z3 (0 rlimit) |
| `verify-cvc5` | Verify the same crates under CVC5 in `target/cvc5` (`--no-cheating` on `tokens` & `kernel`, 0 rlimit) |
| `verify-dual` | Run both `verify` and `verify-cvc5` (`Z3 ∧ CVC5`) |
| `audit-rules` | Run `ast-grep test` on all `rule-tests/*-test.yml` |
| `audit` | Run `audit-rules`, `./scripts/audit-tcb.sh`, and per-crate `ast-grep` scans (including `api/src`) |
| `fmt` / `fmt-check` | Format or check Verus sources (`tokens/src`, `kernel/src`, `drivers/src`) via `verusfmt` |
| `check` | Fast daily gate: `verify audit fmt-check` |
| `check-dual` | Release gate: `verify-dual audit fmt-check` |
| `cargo-check` | Run erased compilation across `vericache-{tokens,kernel,drivers}` and `vericache` |

Never run workspace-wide `cargo fmt` on Verus crates (`vericache-{tokens,kernel,drivers}`); always format Verus files with `verusfmt` and format `vericache` (`vericache/api`) with `cargo fmt -p vericache`.

---

## 3. Real-Hardware E2E Tests (GPU + ConnectX-7 RDMA + NVMe)

`script/dev hw <gpu0,gpu1> <uverbs_dev_list> <rdma_dev> <cmd...>` mounts the selected NVIDIA GPUs and `/dev/infiniband/<uverbs_dev>`, sets `--ulimit memlock=-1`, and exports `VERICACHE_REQUIRE_HW=1`:

```bash
# Example on dual-HCA 8xH20 host (always acquire/release GPUs via `scheduler` CLI):
./script/dev hw "0,2" "uverbs1,uverbs2" "mlx5_1" \
  env VERI_HCA_A=mlx5_1 VERI_HCA_B=mlx5_2 \
  cargo test -p vericache --features cuda,nvme,rdma --test hw_multitier_rdma -- --ignored --nocapture --test-threads=1
```
