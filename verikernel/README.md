# verikernel

Formal verification and isolated authoring system for NVIDIA Hopper (`sm_90` / `sm_90a`) and Blackwell (`sm_120` / `sm_120a`) PTX kernels.

Given a declarative operator specification (`OpSpec`), an optimizer-owned launch binding (`LaunchBinding`), and raw untrusted `.ptx` source, `verikernel` proves or refutes (with concrete SMT counterexample witnesses) whether the PTX satisfies five orthogonal domains — `contract`, `memory`, `sync`, `functional`, and `numerics` — before permitting `.cubin` compilation and `makos` `OpCandidate` emission.

**PTX is the sole verified ground truth.** The authoring eDSL (`verikernel-dsl`) is physically isolated with zero dependencies and carries zero trust during verification.

## Workspace Crates

| Crate | Path | Role | Trust & Isolation |
|---|---|---|---|
| `verikernel-core` | `verikernel/core/` | Unified N-D Canonical-PTX IR, Verus-verified VC generator, swizzle/MMA/collective/softmax/loop proofs, and live-called `linear`/`numerics`/`algebra` proof engines | **Zero TCB** (1128 verified, 0 errors), dual-SMT (`Z3 ∧ CVC5`) with `--no-cheating`, direct dep `vstd` only |
| `verikernel` | `verikernel/verifier/` | Pure-CPU PTX parser, single-source ABI resolver, 14-primitive `OpSpec` evaluator, silicon-calibrated simulator, dual-SMT (`Z3 ∧ CVC5`) discharge engine, and 5-domain verifier | Zero `unsafe`, zero FFI, zero `makos-*`/`cuda`/`toml`/unseeded-RNG deps |
| `verikernel-dsl` | `verikernel/dsl/` | ThunderKittens-inspired Hopper (`sm_90`/`sm_90a`) & Blackwell (`sm_120a`) PTX authoring eDSL (`KernelBuilder`, `ExternSmemArena`, `SmemSlice`, `TensorMapHandle`, `SwizzledTile`, `Mbarrier`, `MmaAcc`, `MmaLaneCoords`) | **Zero dependencies** (pure `std`, enforced in TOML and `cargo tree --edges all`), zero trust |
| `verikernel-cli` | `verikernel/cli/` | Thin 3-subcommand CLI (`verify`, `compile`, `fuse-spec`) and sole `makos` `OpCandidate` / `FusePatternSpec` adapter with unified structured text/`--json` protocol | Zero `unsafe`, unconditional full dual-SMT + atomic zero-spill `ptxas` gate on `compile` |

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

# Derive a fused mathematical OpSpec + tamper-evident FusionPlan from a verified makos StepGraph
verikernel fuse-spec \
  --graph path/to/step_graph.json \
  --program forward \
  --ops residual_add,rmsnorm \
  --specs path/to/specs_dir \
  --fused-op residual_rmsnorm_bf16 \
  --out-spec /tmp/fused_spec.json \
  --out-plan /tmp/fusion_plan.json

# Verify fused PTX against the machine-derived OpSpec & FusionPlan, compile zero-spill .cubin,
# and emit an ABI-aligned makos FusePatternSpec / OptRecipe JSON
verikernel compile \
  --ptx path/to/fused_kernel.ptx \
  --spec /tmp/fused_spec.json \
  --launch path/to/fused_launch.json \
  --fusion-plan /tmp/fusion_plan.json \
  --out-cubin /tmp/residual_rmsnorm.cubin \
  --out-fuse-pattern /tmp/residual_rmsnorm.fuse_pattern.json \
  --out-recipe /tmp/residual_rmsnorm.recipe.json
```

### VeriGraph partitioning

Pick a value in the ordered `OpSpec.math` DAG and supply two PTX implementations with their launch bindings.
VeriGraph derives both stage specifications, every intermediate buffer and the launch arguments for one
Makos `OpCandidate`. In this example the first kernel adds the residual and the second applies RMSNorm.

```bash
./script/verify exec cargo run --offline --locked -p verikernel-cli -- compile \
  --spec verikernel/corpus/flagship/residual_rmsnorm_bf16/spec.json \
  --partition templates/kernel/partition/request.json \
  --out-dir target/residual_rmsnorm_split --json
```

Choose a fresh output directory for each build. The [FP32 request](../templates/kernel/partition/request.json)
stores `h = x + r` in FP32. The [BF16 request](../templates/kernel/partition/request_bf16.json) changes
the physical store and load while keeping the same formula. The [later cut](../templates/kernel/partition/request_inv_rms.json)
also moves the row reduction into the producer and materializes both `h` and `inv_rms`.
All three use the original external ABI.
Add a `graph` path to the request to check every call site and emit a patched `graph.json`.
See [partition semantics](docs/spec-and-semantics.md#verigraph-partitioning) for the checks and numerical limits.

### Verify a final StepGraph

Use `verify --graph` to check an implementation against an independently authored model.
The input is the final Makos graph, including its actual call arguments and deployed cubins.
The checker needs the PTX, spec and launch binding for each reachable module. The optimizer's
rewrite history is optional.

The following CPU integration test builds six sets of replayable examples. Choose a fresh directory
for `VERIGRAPH_EXAMPLES`. The second command verifies a branched residual and RMSNorm model
with a cut after the row reduction and an absolute error budget on both outputs.

```bash
./script/verify exec env VERIGRAPH_EXAMPLES=/workspace/target/verigraph-review \
  cargo test --locked --offline -p verikernel-cli --test graph_partition model::
./script/verify exec target/debug/verikernel verify \
  --spec target/verigraph-review/branch/bounded.json \
  --graph target/verigraph-review/branch/recut.json --json
```

Keep the same `--spec` and try `independent.json`, `fused.json` or `bf16.json` in the same
directory. The last graph preserves the mathematical function and leaves one output budget
unproved. To inspect a specific numerical discrepancy, replay a concrete input as well.
This example returns exit 1 because the rounded sum feeding attention exceeds the sample budget.

```bash
./script/verify exec target/debug/verikernel verify \
  --spec target/verigraph-review/attention/value_sum.spec.json \
  --graph target/verigraph-review/attention/value_sum.json \
  --sample target/verigraph-review/attention/sample.json --json
```

To check repeated calls, use the [state induction example](docs/model-verification.md#repeated-calls).
The following graph keeps the squared state and a separate readout within their respective
budgets on every call under the reported input and state assumptions.

```bash
./script/verify exec target/debug/verikernel verify \
  --spec target/verigraph-review/recurrence/smaller.json \
  --graph target/verigraph-review/recurrence/step.json --inductive --json
```

See [model verification](docs/model-verification.md) for the evidence format,
per-output diagnostics, state transitions, sample semantics and proof boundaries.

## Real Hopper (`sm_90a`) & Blackwell (`sm_120`) Hardware Validation

Hardware calibration and SOTA parity artifacts are recorded on **`NVIDIA H20`** (Hopper, CC `9.0`, driver `13000`, `ptxas` 13.0) and **`NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition`** (Blackwell, CC `12.0`, driver `13020`, `ptxas` 13.0), and cryptographically SHA-256-pinned into offline CPU CI (`just check verikernel-dual`):

1. **Production-Scale SOTA Flagship Kernels (`tests/sota_flagship_kernels.rs`, `corpus/sota_{sm90a,sm120a}/`, `tests/data/{sm90a,sm120}_sota_hw_report.json`)**: All **10/10** production-scale warp-specialized TMA + Tensor Core kernels (`5/5` Hopper `sm_90a` + `5/5` Blackwell `sm_120a`) pass 5-domain Dual-SMT verification (`Z3 ∧ CVC5`), full CPU simulator parity, `0`-spill `ptxas -O3` compilation within hardware register/SMEM launch limits, and live silicon interleaved A-B/B-A parity at **`0.983x–1.096x` SOTA** (`>= 0.95x` gate):

| Target | Kernel | Workload | Regs / Spills | SOTA Baseline | Verified Speedup (`sota / vk`) | Max Abs Err |
|---|---|---|---|---|---|---|
| `sm_90a` (H20) | `tiled_gemm_bf16_wgmma` | BF16 `4096^3` | `58` / `0 B` | Autotuned `cuBLASLt` BF16 | **`1.0016x`** | `0.0` |
| `sm_90a` (H20) | `tiled_gemm_fp8_wgmma` | FP8 E4M3 `4096^3` | `75` / `0 B` | Autotuned `cuBLASLt` FP8 | **`1.0070x`** | `0.0` |
| `sm_90a` (H20) | `flash_attention_gqa_wgmma` | Causal GQA `B=4, Hq=32, Hkv=8, S=4096, D=128` | `126` / `0 B` | `PyTorch SDPA` | **`0.9831x`** | `4.88e-4` |
| `sm_90a` (H20) | `gated_delta_rule_step` | Slot-indexed `B=256, H=32, Dk=64, Dv=128` | `32` / `0 B` | `nvcc -O3` CUDA C++ | **`1.0267x`** | `1.49e-7` |
| `sm_90a` (H20) | `grouped_moe_gemm_bf16_wgmma` | Grouped MoE `E=8, M=4096, N=4096, K=4096` | `90` / `0 B` | Autotuned `cuBLASLt` | **`1.0042x`** | `0.0` |
| `sm_120a` (RTX PRO 6000) | `tiled_gemm_bf16_mma` | BF16 `4096^3` | `165` / `0 B` | Autotuned `cuBLASLt` BF16 | **`0.9873x`** | `0.0` |
| `sm_120a` (RTX PRO 6000) | `tiled_gemm_nvfp4_mma` | NVFP4 `4096^3` (`e2m1`+`ue4m3`) | `168` / `0 B` | Autotuned `cuBLASLt` NVFP4 | **`1.0003x`** | `0.0` |
| `sm_120a` (RTX PRO 6000) | `flash_attention_gqa_mma` | Causal GQA `B=4, Hq=32, Hkv=8, S=4096, D=128` | `168` / `0 B` | `PyTorch SDPA` | **`0.9974x`** | `9.77e-4` |
| `sm_120a` (RTX PRO 6000) | `gated_delta_rule_step` | Slot-indexed `B=256, H=32, Dk=64, Dv=128` | `36` / `0 B` | `nvcc -O3` CUDA C++ | **`1.0109x`** | `1.49e-7` |
| `sm_120a` (RTX PRO 6000) | `grouped_moe_gemm_bf16_mma` | Grouped MoE `E=8, M=4096, N=4096, K=4096` | `124` / `0 B` | Autotuned `cuBLASLt` | **`1.0957x`** | `0.0` |

2. **Certified Multi-GPU `8×H20` (`NV18` NVSwitch) Device-Side Collectives (`tests/sota_multigpu_kernels.rs`, `tests/multigpu_pipeline.rs`, `corpus/sota_multigpu_sm90a/`, `tests/data/sm90a_multigpu_sota_hw_report.json`)**: All **4/4** production-scale `sm_90a` multi-GPU collectives pass 5-domain Dual-SMT verification (`Z3 ∧ CVC5`), lockstep multi-rank CPU simulator parity, `0`-spill `ptxas -O3` compilation (`21–40` regs), and live `8×H20` (`NV18` NVSwitch) interleaved A-B/B-A parity at **`1.1894x–1.4051x` `NCCL 2.28.3`** (`0.0` max abs error, 1,000-step host-free `cudaGraphLaunch` replay, and `0xFFFFFFF8u` `u32` rollover):

| Target | Collective Kernel | Workload | Regs / Spills | Baseline (`NCCL 2.28.3`) | Verified Speedup (`nccl / vk`) | Max Abs Err |
|---|---|---|---|---|---|---|
| `sm_90a` (`8×H20 NV18`) | `nvls_allreduce_bf16_multimem` | BF16 AllReduce `N = 16,777,216` (`32 MiB`) | `26` / `0 B` | `ncclAllReduce` (`197.48 µs`) | **`1.2471x`** (`158.35 µs`) | `0.0` |
| `sm_90a` (`8×H20 NV18`) | `p2p_allreduce_bf16_oneshot` | BF16 AllReduce `N = 32,768` (`64 KiB`, `0` multicast SASS) | `40` / `0 B` | `ncclAllReduce` (`19.06 µs`) | **`1.4051x`** (`13.56 µs`) | `0.0` |
| `sm_90a` (`8×H20 NV18`) | `moe_nvlink_dispatch_bf16` | MoE Dispatch `T=128, K=2, H=2048` (`-1` null-slot safe) | `21` / `0 B` | `ncclSend/Recv` (`15.40 µs`) | **`1.1894x`** (`12.95 µs`) | `0.0` |
| `sm_90a` (`8×H20 NV18`) | `moe_nvlink_combine_bf16` | MoE Combine `T=128, K=2, H=2048` | `30` / `0 B` | `ncclSend/Recv + combine` (`17.70 µs`) | **`1.3288x`** (`13.32 µs`) | `0.0` |

3. **Micro-kernel, HPEC Tensor Core & SFU Calibration (`tests/sm90a_silicon_calibration.rs`, `tests/silicon_calibration.rs`, `tests/data/{sm90a,sm120}_silicon_vectors.json`)**: `40` Hopper `sm_90a` modules (`8,116/8,116` Tensor Core outputs bit-exact across 7 families, `640` `e5m2` conversions, `10` E2E TMA/`wgmma` kernels), `23/23` standalone `sm_120a` micro-kernels, and `512/512` HPEC BFMA stress cases (`BF16`, `F16 -> F32`, `F16 -> F16`, `MXFP8`, `NVFP4`) match `simulate_grid` bit-for-bit (`0`-ULP, `0` bit diffs), and all `11/11` Hopper and Blackwell SFU accuracy sweeps stay strictly inside `hw_numerics::sfu_envelope`.
4. **Quantitative `ErrorTolerance` Silicon Validation (`tests/silicon_error_bounds.rs`, `corpus/hw_calibration/sm120_error_bounds_calibration.json`)**: `19` statically certified kernels (`20` certified outputs spanning all 4 MMA kinds, `D=32`/`D=256` RMSNorm, wide-domain SwiGLU, GeLU-tanh, RoPE, Causal Conv1D + SiLU / PDL, Split-K atomic `red.global.add.f32`, Online Softmax SWA BF16, 2-warp MMA FlashAttention `out` + `lse`, and all 4 adversarial corpus blue tolerance kernels) × `256` adversarial + stratified random trials = **`4,864` silicon launches / `2,056,192` output elements** with **`0` tolerance violations** and **`0`-ULP bit-exact** simulator parity across all 7 pure MMA/FMA kernels and both `state_inout` buffers.
5. **Reference Micro-Flagship Parity (`tests/flagship_silicon_report.rs`, `tests/data/sm120_flagship_hw_report.json`)**: All 8 reference micro-flagship kernels (`verikernel/corpus/flagship/`) pass 5-domain dual-SMT verification (`Z3 ∧ CVC5`), zero-spill `ptxas -O3 -arch=sm_120a` compilation, and full-buffer silicon parity against `eval_op_spec` and `simulate_grid` (`0`-ULP bit-exact on all `F32` outputs, `<= 1` BF16 ULP on SFU-heavy BF16 kernels):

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
- [Specification & Verification Semantics](docs/spec-and-semantics.md) — `OpSpec`, `LaunchBinding`, canonical Hopper (`sm_90a`) & Blackwell (`sm_120a`) PTX subset, 5 verification domains, and silicon calibration.
- [Authoring Primitives Guide](docs/primitives-guide.md) — Zero-dependency `verikernel-dsl` API (`KernelBuilder`, `ExternSmemArena`, `SmemSlice`, `TensorMapHandle`, `SwizzledTile`, `Mbarrier`, `MmaAcc`, `MmaLaneCoords`) and flagship authoring patterns.
- [Coding Agent Skill](.agents/skills/verikernel/SKILL.md) — Workflow for authoring, verifying, diagnosing witnesses, and compiling Hopper (`sm_90a`) and Blackwell (`sm_120a`) PTX into `makos` `OpCandidate`s.
