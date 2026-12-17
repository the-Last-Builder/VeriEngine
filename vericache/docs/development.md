# VeriCache Development & Hardware Testing Guide

## 1. Container Toolchain

Erased Rust builds and CPU/GPU tests run inside `localhost/veriengine-dev:13.0.2` (`image/Containerfile.dev`). Formal Verus verification, `verusfmt`, and `tree-sitter-verus` audits run inside `localhost/veriengine-verify:13.0.2` (`image/Containerfile.verify`, pinned versions in `image/artifacts.env`):

- **Base**: `nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04` (CUDA toolkit, `ibverbs-providers`)
- **Rust / Verus**: Rust `1.99.1`, Verus `0.2026.11.02.8bf68ee`
- **SMT Solver (`veriengine-verify`)**: Z3 `4.16.0` (`VERUS_Z3_PATH`)
- **Audit & Formatting**: `ast-grep` `0.51.3`, `just` `1.59.0`, `verusfmt` `v0.7.4`, `libtree-sitter-verus.so`

From the repository root:

```bash
./script/verify exec <cmd...>  # Run Verus / audit / verusfmt inside veriengine-verify
./script/dev exec <cmd...>     # Run erased CPU build/test inside veriengine-dev
```

## 2. Common `just` Recipes

From the repository root, run `just check vericache` for the full verification gate. Inside `vericache/Justfile`:

| Recipe | Purpose |
|---|---|
| `verify` | Verify `vericache-tokens` (`--no-cheating`), `vericache-kernel` (`--no-cheating`), and `vericache-drivers` (default & `cuda,nvme,rdma`) under Z3 (zero `--rlimit`) |
| `focus crate mod *args` | Fast inner-loop Z3 verification of one module (`--verify-module`) |
| `audit-rules` | Run `ast-grep test` on all `rule-tests/*-test.yml` |
| `audit` | Run `audit-rules`, `./scripts/audit-tcb.sh`, and per-crate `ast-grep` scans (including `api/src`) |
| `fmt` / `fmt-check` | Format or check Verus sources (`tokens/src`, `kernel/src`, `drivers/src`) with `verusfmt` |
| `check` | Full formal gate: `verify audit fmt-check` |
| `cargo-check` | Erased Rust compilation across `vericache-{tokens,kernel,drivers}` and `vericache` |

## 3. Formatting Discipline

- Never run workspace-wide `cargo fmt` on Verus crates (`vericache-tokens`, `vericache-kernel`, `vericache-drivers`); always format Verus files with `verusfmt` (`just --justfile vericache/Justfile fmt`).
- Format the safe facade (`vericache/api`) with `cargo fmt -p vericache`.

## 4. Real-Hardware E2E Testing (GPU + RDMA + NVMe)

Always allocate shared lab GPUs via the GPU scheduler before launching hardware tests, and release them immediately afterward. `script/dev hw <gpus> <uverbs_devs> <rdma_dev> <cmd...>` exposes the allocated NVIDIA GPUs and `/dev/infiniband/<uverbs_dev>`, sets `--ulimit memlock=-1`, and exports `VERICACHE_REQUIRE_HW=1`:

```bash
./script/dev hw "0,2" "uverbs1,uverbs2" "mlx5_1" \
  env VERI_HCA_A=mlx5_1 VERI_HCA_B=mlx5_2 \
  cargo test -p vericache --features cuda,nvme,rdma --test hw_multitier_rdma -- --ignored --nocapture --test-threads=1
```
