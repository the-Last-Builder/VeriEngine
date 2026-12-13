# verikernel

Formal verification and isolated authoring system for NVIDIA Blackwell (`sm_120` / `sm_120a`) PTX kernels.

Given a declarative operator specification (`OpSpec`), an optimizer-owned launch binding (`LaunchBinding`), and raw untrusted `.ptx` source, `verikernel` proves or refutes (with concrete SMT counterexample witnesses) whether the PTX satisfies five orthogonal domains — `contract`, `memory`, `sync`, `functional`, and `numerics` — before permitting `.cubin` compilation and `makos` `OpCandidate` emission.

**PTX is the sole verified ground truth.** The authoring eDSL (`verikernel-dsl`) is physically isolated with zero dependencies and carries zero trust during verification.

## Workspace Crates

| Crate | Path | Role | Trust & Isolation |
|---|---|---|---|
| `verikernel-core` | `verikernel/core/` | Unified N-D Canonical-PTX IR, Verus-verified VC generator, swizzle/MMA/collective/softmax/loop proofs, and live-called `linear`/`numerics`/`algebra` proof engines | **Zero TCB** (966 verified, 0 errors), dual-SMT (`Z3 ∧ CVC5`) with `--no-cheating`, direct dep `vstd` only |
| `verikernel` | `verikernel/verifier/` | Pure-CPU PTX parser, single-source ABI resolver, 14-primitive `OpSpec` evaluator, silicon-calibrated simulator, dual-SMT (`Z3 ∧ CVC5`) discharge engine, and 5-domain verifier | Zero `unsafe`, zero FFI, zero `makos-*`/`cuda`/`toml`/unseeded-RNG deps |
| `verikernel-dsl` | `verikernel/dsl/` | ThunderKittens-inspired Blackwell `sm_120a` PTX authoring eDSL (`KernelBuilder`, `ExternSmemArena`, `SmemSlice`, `TensorMapHandle`, `SwizzledTile`, `Mbarrier`, `MmaAcc`, `MmaLaneCoords`) | **Zero dependencies** (pure `std`, enforced in TOML and `cargo tree --edges all`), zero trust |
| `verikernel-cli` | `verikernel/cli/` | Thin 2-subcommand CLI (`verify`, `compile`) and sole `makos` `OpCandidate` adapter with unified structured text/`--json` protocol | Zero `unsafe`, unconditional full dual-SMT + atomic zero-spill `ptxas` gate on `compile` |

## Quickstart

All formal verification, AST/TCB audits, formatting checks, and CPU test suites run inside the pinned verification container (`./script/verify` or root `just`):

```bash
# Daily fast gate (Z3 verify + --no-cheating + AST/TCB & DAG audit + verusfmt/rustfmt + HW harness compile + clippy + CPU tests)
just check verikernel

# High-assurance dual-SMT gate (Z3 AND CVC5 + full audit + formatting + HW harness compile + clippy + CPU tests)
just check verikernel-dual

# AST/TCB & 4-crate Cargo DAG isolation audit only
just audit verikernel
```

### CLI Usage

```bash
# Verify raw sm_120a PTX against OpSpec and LaunchBinding (exit 0=PASS, 1=FAIL, 2=INCONCLUSIVE)
verikernel verify \
  --ptx verikernel/corpus/flagship/decode_gemv_bf16_pdl/kernel.ptx \
  --spec verikernel/corpus/flagship/decode_gemv_bf16_pdl/spec.json \
  --launch verikernel/corpus/flagship/decode_gemv_bf16_pdl/launch.json

# Enforce full 5-domain dual-SMT verification, compile zero-spill .cubin for launch.target_sm,
# and atomically emit a makos OpCandidate JSON (module name defaults to `<entry>_<sha8>`)
verikernel compile \
  --ptx verikernel/corpus/flagship/cluster_decode_gemv_dsmem/kernel.ptx \
  --spec verikernel/corpus/flagship/cluster_decode_gemv_dsmem/spec.json \
  --launch verikernel/corpus/flagship/cluster_decode_gemv_dsmem/launch.json \
  --out-cubin /tmp/cluster_gemv.cubin \
  --out-candidate /tmp/cluster_gemv.candidate.json \
  --op cluster_gemv
```

## Real `sm_120` Hardware Validation

All hardware calibration and validation artifacts are recorded on **`NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`** (CC `12.0`, CUDA Driver API `13020`, `ptxas` 13.0) and cryptographically SHA-256-pinned into offline CPU CI (`just check verikernel-dual`):

1. **Micro-kernel, HPEC Tensor Core & SFU Calibration (`tests/silicon_calibration.rs`, `tests/data/sm120_silicon_vectors.json`)**: `23/23` standalone `sm_120a` micro-kernels and `512/512` HPEC BFMA stress cases (`BF16`, `F16 -> F32`, `F16 -> F16`, `MXFP8`, `NVFP4`) match `simulate_grid` bit-for-bit (`0`-ULP, `0` bit diffs), and all `11/11` SFU accuracy sweeps stay strictly inside `hw_numerics::sfu_envelope`.
2. **Quantitative `ErrorTolerance` Silicon Validation (`tests/silicon_error_bounds.rs`, `corpus/hw_calibration/sm120_error_bounds_calibration.json`)**: `19` statically certified kernels (`20` certified outputs spanning all 4 MMA kinds, `D=32`/`D=256` RMSNorm, wide-domain SwiGLU, GeLU-tanh, RoPE, Causal Conv1D + SiLU / PDL, Split-K atomic `red.global.add.f32`, Online Softmax SWA BF16, 2-warp MMA FlashAttention-2 `out` + `lse`, and all 4 adversarial corpus blue tolerance kernels) × `256` adversarial + stratified random trials = **`4,864` silicon launches / `2,056,192` output elements** with **`0` tolerance violations** and **`0`-ULP bit-exact** simulator parity across all 7 pure MMA/FMA kernels and both `state_inout` buffers.
3. **Flagship Parity (`tests/flagship_silicon_report.rs`, `tests/data/sm120_flagship_hw_report.json`)**: All 8 flagship kernels (`verikernel/corpus/flagship/`) pass 5-domain dual-SMT verification (`Z3 ∧ CVC5`), zero-spill `ptxas -O3 -arch=sm_120a` compilation, and full-buffer silicon parity against `eval_op_spec` and `simulate_grid` (`0`-ULP bit-exact on all `F32` flagship outputs, `<= 1` BF16 ULP on SFU-heavy BF16 kernels):

| Flagship Kernel | Features | Regs / SMEM / Spills | Baseline Class | Interleaved Parity vs `nvcc -O3 -arch=sm_120a` |
|---|---|---|---|---|
| `residual_rmsnorm_bf16` | BF16 residual + ITS warp reduction + `rsqrt` | 15 / 0 B / 0 B | `same_isa_nvcc` (`sustained`) | `1.01×` (`2.69 µs` vs `2.71 µs`) |
| `causal_conv1d_pdl` | Stateful `in_out`, null-slot & OOB suppression, PDL | 20 / 0 B / 0 B | `same_isa_nvcc` (`sustained`) | `1.00×` (`2.71 µs` vs `2.71 µs`) |
| `decode_gemv_bf16_pdl` | BF16 GEMV + ITS warp butterfly + PDL | 16 / 0 B / 0 B | `same_isa_nvcc` (`sustained`) | `0.99×` (`2.62 µs` vs `2.60 µs`) |
| `cluster_decode_gemv_dsmem` | 2-CTA cluster, `mapa`, `st.async.weak.shared::cluster`, `mbarrier` | 18 / 32 B / 0 B | `same_isa_nvcc` (`sustained`) | `1.00×` (`3.10 µs` vs `3.10 µs`) |
| `online_softmax_swa_attn_bf16` | Online softmax + sliding-window causal attention | 21 / 0 B / 0 B | `same_isa_nvcc` (`sustained`) | `0.75×` (`3.54 µs` vs `2.65 µs`) |
| `tiled_gemm_bf16` | Double-buffered `cp.async`, `Xor128B` SMEM, `ldmatrix.x4`, `mma.m16n8k16` | 24 / 8192 B / 0 B | `scalar_cuda_ref` (`micro_tile_latency`) | n/a (correctness ref; `2.65 µs`) |
| `block_scaled_gemm_nvfp4` | Blackwell `kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (`e2m1`+`ue4m3`) | 22 / 0 B / 0 B | `scalar_cuda_ref` (`micro_tile_latency`) | n/a (correctness ref; `2.54 µs`) |
| `block_scaled_gemm_mxfp8` | Blackwell `kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32` (`e4m3`+`ue8m0`) | 19 / 0 B / 0 B | `scalar_cuda_ref` (`micro_tile_latency`) | n/a (correctness ref; `2.61 µs`) |

## Documentation

- [Architecture](docs/architecture.md) — 4-crate DAG, PTX-as-ground-truth pipeline, single-source ABI resolution, and atomic `makos` integration boundary.
- [TCB & Audit Gates](docs/tcb-and-audit.md) — `verikernel-core` Zero-TCB dual-SMT proofs (`ir.rs`, `checker.rs`, `swizzle.rs`, `lifting.rs`, `linear.rs`, `numerics/`, `algebra/`), all 7 `tree-sitter-verus` `ast-grep` rules, `audit-tcb.sh`, 3-layer translation validation, and honest end-to-end trust assumptions.
- [Specification & Verification Semantics](docs/spec-and-semantics.md) — `OpSpec`, `LaunchBinding`, canonical `sm_120a` PTX subset, 5 verification domains, and silicon calibration.
- [Authoring Primitives Guide](docs/primitives-guide.md) — Zero-dependency `verikernel-dsl` API (`KernelBuilder`, `ExternSmemArena`, `SmemSlice`, `TensorMapHandle`, `SwizzledTile`, `Mbarrier`, `MmaAcc`, `MmaLaneCoords`) and flagship authoring patterns.
- [Coding Agent Skill](.agents/skills/verikernel/SKILL.md) — Workflow for authoring, verifying, diagnosing witnesses, and compiling `sm_120a` PTX into `makos` `OpCandidate`s.
