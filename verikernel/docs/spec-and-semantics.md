# Specification & Verification Semantics

## Declarative Operator Specification (`OpSpec`)

An `OpSpec` JSON document (`verikernel/verifier/src/spec/mod.rs`) defines the mathematical contract of an operator independently of any PTX implementation:

- `op_name`: Operator identifier.
- `dims`: Symbolic dimension bounds (`eq`, `min`, optional `max` with `None` for unbounded symbolic dynamic dimensions, `multiple_of`). Buffer shapes and launch grids accept symbolic `ShapeDimExpr` arithmetic expressions (`Const`, `Sym`, `Add`, `Mul`, `DivConst`, `CeilDiv`), validated for satisfiability and single-source shape inference via `OpSpec::infer_shapes` / `OpSpec::validate`.
- `params`: Ordered formal operator parameters:
  - `buffer`: `name`, `dtype` (`f32`, `f16`, `bf16`, `e4m3`, `e2m1x2`, `ue4m3`, `ue8m0`, `u8`, `u16`, `u32`, `i32`, `u64`), `shape` (integer constants, symbolic `dims`, or `ShapeDimExpr` expressions), `access` (`in`, `out`, `in_out`), `null_slot_protected` (when `true`, `null_slot_id` and any out-of-range slot `>= n_slots` must never be read for history taps or mutated), optional `elem_invariant` (`{"kind": "unique"}` or `{"kind": "unique_except", "value": 0}` on immutable integer `in` index buffers; single-step decode `causal_conv1d.slot_ids` defaults to `unique_except(null_slot_id)`, checked dynamically in `eval_op_spec` and discharged as 2-instance `QF_LIA` congruence/injectivity axioms for indirect global DRF), optional `value_range` (`{"min": f64, "max": f64}` input-domain precondition on `in`/`in_out` buffers, validated statically against dtype finite limits and checked dynamically in `eval_op_spec`), and optional per-output `tolerance` (`ErrorTolerance` override on `out`/`in_out` buffers).
  - `scalar`: `name`, `dtype` (non-`e2m1x2`), optional `binds_dim` (links scalar parameter to a symbolic `dims` entry), `positive`, and optional `value_range` (`{"min": f64, "max": f64}` precondition validated against dtype limits, `positive`, and `binds_dim`).
- `numerics`:
  - `mode`: `exact_bitwise` or `exact_algebraic`.
  - `min_acc_dtype`: Minimum floating-point accumulator precision (`f16` or `f32`).
  - `require_finite`: Certifies `NaN`/`Inf`-free outputs across all legal inputs.
  - `tolerance`: Optional operator-wide `ErrorTolerance` (`abs_tol`, `rel_tol`, and `scale`: `exact` or `magnitude`, with per-output override via `OpSpec::effective_tolerance`).
- `math`: Closed 14-primitive compositional pure-tensor DAG (`TensorNode`) validated via single-source `OpSpec::infer_shapes`, evaluated in FP64 by `eval_op_spec` (with lockstep cancellation-free term magnitudes via `eval_op_spec_with_magnitude` -> `EvalOutputWithMagnitude`, where epilogue `CastBf16`/`CastF16`/`CastF32` preserves `mag_x.max(v.abs())`, and to exact packed output bytes by `eval_op_spec_encoded`), and verified symbolically by `verify::functional`:
  - `pointwise`: `func` (`add`, `sub`, `mul`, `div`, `floor_div`, `mod`, `neg`, `abs`, `sqrt`, `rsqrt`, `exp`, `log`, `sin`, `cos`, `tanh`, `sigmoid`, `silu`, `gelu`, `max`, `min`, `where`, `cmp_eq`, `cmp_lt`, `cmp_le`, `cast_bf16`, `cast_f16`, `cast_f32`, `softcap`, `scale`), `inputs`, optional `const_f64`.
  - `reduce`: `kind` (`sum`, `max`, `min`, `abs_max`, `mean_sq`), `input`, optional `axis` / `keepdims`, optional `eps`.
  - `contract`: N-D/batched or indirect-indexed matrix product `out = lhs @ rhs` (or `lhs @ rhs^T` when `transpose_rhs: true`, with optional `lhs_index` / `rhs_index`).
  - `dequant`: N-D block-scaled dequantization (`format`: `nvfp4_ue4m3_b16` or `mxfp8_ue8m0_b32`, `codes`, `scales`, optional `tensor_scale`), composable into `contract` or pointwise graphs.
  - `quantize`: Multi-output block-scaled quantization (`out_codes`, `out_scales`, optional `out_tensor_scale`, `input`, `format`) with exact IEEE-754 bit-math `ue8m0` / `ue4m3` scale rounding and packed-byte evaluation.
  - `reshape`: Volume-preserving N-D view reshaping (`out`, `input`, `shape`).
  - `transpose`: N-D axis permutation (`out`, `input`, `perm`).
  - `slice`: N-D contiguous axis slice (`out`, `input`, `axis`, `start`, `end`).
  - `concat`: N-D concatenation along `axis` (`out`, `inputs`, `axis`).
  - `gather`: N-D indexed lookup (`out`, `table`, `indices`, optional `axis`, `batch_dims`).
  - `scatter`: N-D indexed update (`out`, `base`, `indices`, `values`, `mode`: `write` or `add`, optional `axis`, `batch_dims`, `null_index`).
  - `topk`: Multi-output top-k selection (`out_values`, `out_indices`, `input`, `k`, `axis`, `largest`).
  - `attention`: 2D/3D/4D scaled dot-product / GQA / paged attention (`out`, optional `out_lse`, `q`, `k`, `v`, `scale`, `causal`, optional `swa_window`, `score_softcap`, `page_table`, `kv_lens`, `score_bias`, `sinks`, `varlen_cu_seqlens`).
  - `causal_conv1d`: Stateful 1D causal convolution (`out`, `state_inout`, `input`, `weight`, `slot_ids`, `positions`, `window`, `scale`, `null_slot_id`).

## Optimizer-Owned Launch Binding (`LaunchBinding`)

A `LaunchBinding` JSON document binds a `.ptx` implementation to an `OpSpec`:

- `entry`: `.visible .entry` symbol name in `.ptx`.
- `target_sm`: `"sm_120a"` or `"sm_120"`.
- `cuda_minor_version`: Target CUDA minor version (e.g., for CUDA version-gated cache hints).
- `block`: 3D CTA thread dimensions (`[bx, by, bz]`).
- `grid`: 3D grid expressions (`[gx, gy, gz]`, positive integers or symbolic `dims`).
- `static_smem_bytes`, `dynamic_smem_bytes`, `max_smem_limit`: Declared shared-memory budgets verified against `.shared` declarations and `ptxas -v` output.
- `cluster_ctas`, `non_portable_cluster_optin`: Multi-CTA DSMEM cluster geometry (`2` for 2-CTA clusters).
- `pdl`, `pdl_dependent`: Programmatic Dependent Launch enablement and the list of global input parameters that must be dominated by `griddepcontrol.wait`.
- `arg_map`: Optional positional mapping from PTX `.entry` parameters to `OpSpec.params` names, `tensor_maps` keys, or `"zero"`. When empty, PTX parameter names bind directly to `OpSpec.params` or `tensor_maps` names via `verikernel::ptx::resolve_entry_params`.
- `tensor_maps`: Optional `BTreeMap<String, TensorMapBinding>` binding 128-byte `.param .align 64 .b8 <name>[128]` `CUtensorMap` descriptors to an `OpSpec` buffer parameter. Each `TensorMapBinding` declares `buffer`, innermost-first `box_dims` (1D–5D), optional `elem_strides`, `swizzle` (`none`, `b32`, `b64`, `b128`), `interleave` (`none` required; interleaved layouts fail closed during validation), and `oob_fill` (`zero`, `nan_request_zero_fma`). Translated by `verikernel-cli` into `makos_step::KernelArg::TensorMap(TensorMapDecl)`.

## Canonical `sm_120a` PTX Subset

`verikernel` targets the performance-critical Blackwell `sm_120a` PTX 8.7 subset (including compiler-emitted `nvcc -O3 -arch=sm_120a` constructs):

- **Module Structure & Control Flow**:
  - `.func` helper DAGs (inlined during normalization; recursion and indirect calls fail closed), nested `{ ... }` lexical scopes, `.extern .shared` dynamic arenas, initialized `.const`/`.global` LUTs, `.maxntid`/`.reqntid`/`.minnctapersm`/`.maxnreg`, and both pre-tested (`while`) and bottom-tested (`do-while`) counted loops.
- **Tensor Core MMA**:
  - `mma.sync.aligned.m16n8k16.row.col.f32.{bf16,f16}.{bf16,f16}.f32`
  - `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
  - `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`
- **Blackwell TMA, Shared-Memory Matrix & Async Staging**:
  - `cp.async.bulk.tensor.{1..5}d.shared::cta.global.tile.mbarrier::complete_tx::bytes` (G2S) and `cp.async.bulk.tensor.{1..5}d.global.shared::cta.tile.bulk_group` (S2G) with `Swizzle<B,4,3>` (`none`, `b32`, `b64`, `b128`); `sm_100a`-only `.cta_group::*` and `.multicast::cluster` modifiers are explicitly rejected.
  - `fence.proxy.async.shared::cta`, `cp.async.bulk.commit_group`, `cp.async.bulk.wait_group`, `cp.async.bulk.wait_group.read`
  - `ldmatrix.sync.aligned.m8n8.{x1,x2,x4}[.trans].shared.b16` (supporting `Linear`, `Pad16B`, `Xor32B`, `Xor64B`, and `Xor128B` shared-memory layouts)
  - `cp.async.{ca,cg}.shared.global` (3- and 4-operand `src-size` zero-fill forms across `2..=4`-stage ring buffers), `cp.async.commit_group`, `cp.async.wait_group`
- **Commutative Atomics & Reductions**:
  - `atom[.<sem>.<scope>].{global,shared}.{add,min,max,and,or,xor}.<dtype>` and `red[.<sem>.<scope>].global.{add,min,max,and,or,xor}.<dtype>` (same-scope commutative updates permitted; mixed atomic/non-atomic, cross-scope, and low-precision floating-point atomics rejected).
- **Cluster DSMEM & Barriers**:
  - `bar.sync`, `barrier.cluster.arrive`, `barrier.cluster.wait`, `fence.mbarrier_init.release.cluster`
  - `mbarrier.init.shared::cta.b64`, `mbarrier.arrive.expect_tx.shared::cta.b64`, `mbarrier.try_wait.parity.shared::cta.b64`
  - `mapa.shared::cluster.u32`, `st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32`
- **Blackwell ITS Warp & PDL Primitives**:
  - `shfl.sync.{bfly,down,idx}.b32` with exact active lane mask (`0xffffffff` or verified sub-warp mask), `bar.warp.sync`, `vote.sync`, `discard.global.L2`
  - `elect.sync` (verified single-lane uniqueness)
  - `griddepcontrol.wait`, `griddepcontrol.launch_dependents`

## Five Verification Domains

| Domain | Guarantees Checked | Failure Output |
|---|---|---|
| `contract` | Target SM (`sm_120`/`sm_120a`, rejecting `sm_100a`-only TMA), `.entry` ABI resolution, bit-widths, `TensorMapBinding` descriptors (`interleave == none`), unique buffer IDs (`DuplicateBufferId`) & Verus-checked writable parameter non-aliasing (`WritableBufferAlias`), grid/block/cluster validity, static & dynamic SMEM limits, PDL configuration | Line-attributed contract error |
| `memory` | Unified N-D global & shared bounds (`GlobalInBounds`, `SharedInBounds`), alignment, 64-bit address taint freedom & 32-bit step/offset non-wraparound (`Int32AddressOverflow`, N-D Horner `U32OffsetNoOverflow`), TMA 16B shared alignment (`TmaAligned`), unified N-D grid-wide global WAW/RAW/WAR DRF (`GlobalAccessDisjoint` with commutative atomic scope checks & fail-closed `IncompatibleGlobalView`), null-slot & OOB-slot suppression, footprint-driven pairwise shared access disjointness (`SharedAccessDisjoint` across static and sliced `extern .shared` arenas with physical XOR swizzle), byte-accurate shared must-initialization (`SharedReadInitialized` via constructive Euclidean `QF_LIA` witnesses / Presburger `LIA` fallback, plus `SharedMemoryUninitializedRead`), cluster rank bounds (`ClusterRankInBounds`: `0 <= dest_rank < cluster_ctas`) | Concrete `(ctaid, tid, dim, read_byte)` SMT witness |
| `sync` | Uniform barriers, `2..=4`-stage `cp.async` and `cp.async.bulk` (`bulk_group` / `bulk_group.read`) stage protection, mandatory `fence.proxy.async.shared::cta` visibility before TMA S2G reads, `mbarrier` single-lane init + TX-byte parity, cross-CTA `dest_rank == mbar_dest_rank`, `While` & `DoWhile` loop termination and integer non-wraparound (`LoopTerminates` / `LoopTerminationUnproved`), ITS exact-mask shuffles, PDL wait dominance | Concrete `(trip, thread, phase)` violation witness |
| `functional` | Tag-free N-D `TensorExpr` (`TensorExpr::Reduce`) equivalence across all 14 `OpSpec.math` primitives (`ExactBitwise` structural + `QF_LIA`; `ExactAlgebraic` Tier-1 `canon`/`RatPoly` with `<= 2` `f32`-ULP `SpecBasis` literal enclosures + Tier-2 purified `QF_LIA -> QF_UFNRA` dual-SMT with concrete `f64` witness validation), multi-warp cooperative `cp.async` / `ldmatrix` / `mma` lifting, unit-stride lane-basis & 2-level CTA reductions, `ClusterSlotMap` cross-CTA routing, slice-aware shared-memory & TMA G2S/S2G lifting, `TopK`, quantization, commutative `InOut` `AtomicAdd`, constructive pure-`QF_LIA` N-D output coverage, row-isolated multi-pair MMA FlashAttention-2 `QF_UFNRA` recurrence proofs, and syntactic cancellation-free magnitude non-inflation (`M(actual) <= M(expected)`) + `root_cast_dtype` / `discontinuous_spec` inspection (`VerifiedOutputEquiv`) | Pinpointed mismatch or uncovered output coordinate |
| `numerics` | Flow-sensitive RPO CFG outward-rounded dyadic interval, finiteness, and quantitative `ErrorEnvelope` analysis (`RegVal::{Scalar, Packed, Unknown}`, two-tier `intrinsic` vs `overflow` `FloatInterval`, input `.ftz` flushing `apply_input_ftz`, sticky `inexact_control` & `inexact_preds` branch-flip guarding, `BlockState::smem` gated on Verus `verified_smem_regions`, wraparound-sound `IntRange`, `SqLowerBound`/`RsqrtSqBound` RMSNorm clamping, exact small-trip loop unrolling & must-execute closed-form recurrences, coupled online-softmax / FlashAttention-2 Stage I + Stage II quotient bounds in `softmax.rs`), positive denominators (`rsqrt`/`sqrt`/`rcp`/`div`/`lg2`/`sin`/`cos`), minimum accumulator width, `cvt` type & integer-rounding fidelity, `max.NaN` and low-precision float atomic rejection, `NonFiniteOutputStore` certification, and exact 3-point concave piecewise-linear `ErrorTolerance` certification (`ToleranceScale::Exact` / `Magnitude` with `against_rounded_spec` root-cast composition and fail-closed `ToleranceRequiresFunctionalDomain` / `ToleranceUnverifiedDueToFunctional` / `ToleranceUnsupportedDiscontinuousSpec` / `ErrorToleranceExceeded` diagnostics) | Line-attributed numerical hazard or quantitative tolerance bound diagnostic |

## Silicon Calibration & Flagship Parity

- **Micro-kernel & HPEC Tensor Core calibration (`tests/silicon_calibration.rs`, `tests/data/sm120_silicon_vectors.json`)**: 23 standalone `sm_120a` micro-kernels — covering asymmetric MMA layouts, `ldmatrix`, sub-warp shuffles, `cp.async`, and 512 High-Precision Error Characterization (HPEC) BFMA probes across `BF16` (`neab = 2`, 26-bit aligned accumulator, RZ), `F16 -> F32` (`neab = 2`, RZ), `F16 -> F16` (`neab = 2`, RNE), `MXFP8` (`neab = 2`, RZ, `ue8m0` global bias), and `NVFP4` (`neab = 12`, 35-bit aligned accumulator, RZ, per-element `ue4m3` scaling) plus NaN/Inf/subnormal/signed-zero edge cases — match the pure-integer CPU simulator (`sim/mma.rs`, `sim/alu.rs`) bit-for-bit (0-ULP, 0 bit differences across all 512/512 HPEC cases and all 23/23 kernels). All 11 RTX PRO 6000 SFU accuracy sweeps (`ex2`, `lg2`, `rsqrt`, `rcp`, `sqrt`, `tanh` across normal, subnormal, and FTZ regimes) are strictly contained within `hw_numerics::sfu_envelope`.
- **Flagship silicon validation (`tests/flagship_silicon_report.rs`, `tests/data/sm120_flagship_hw_report.json`)**: All 8 flagship kernels (including 2-CTA DSMEM cluster `mapa`/`st.async`/`mbarrier`, double-buffered XOR-swizzled `cp.async` + `ldmatrix`, PDL, and stateful `in_out` null/OOB-slot suppression) execute on real RTX PRO 6000 Blackwell (`sm_120`) hardware via a uniform CUDA Driver API (`cuLaunchKernelEx`) runner against `nvcc -O3 -arch=sm_120a` baselines with alternating A-B/B-A timing. 100% of every `Out` and `InOut` buffer is verified against both `eval_op_spec` and `simulate_grid`, achieving **0-ULP bit-exact simulator-to-silicon parity** across all `F32` flagship outputs (including signed Tensor Core GEMMs `tiled_gemm_bf16`, `block_scaled_gemm_mxfp8`, `block_scaled_gemm_nvfp4`, and `causal_conv1d_pdl`) and `bf16_ulp_dist <= 1` on SFU-heavy BF16 kernels (`residual_rmsnorm_bf16`, `online_softmax_swa_attn_bf16`).
- **Quantitative `ErrorTolerance` silicon validation (`tests/silicon_error_bounds.rs`, `corpus/hw_calibration/sm120_error_bounds_calibration.json`, `scripts/sm120_error_bounds_hw.py`)**: All 19 certified `ErrorTolerance` kernels (20 certified outputs covering BF16 cancellation MMA, F16 deep-subnormal `Exact` & `Magnitude` MMA, MXFP8 block-scaled MMA, NVFP4 `ue4m3`+`tensor_scale` MMA, `D=32`/`D=256` RMSNorm, wide-domain `[-1000, 1000]` SwiGLU, GeLU-tanh, RoPE `.ftz`, `window=4` Causal Conv1D + SiLU, PDL Causal Conv1D, 8-CTA Split-K `red.global.add.f32`, Online Softmax SWA BF16, 2-warp MMA FlashAttention-2 `out` + `lse`, and all 4 adversarial corpus blue tolerance kernels) compile with `0` spills under `ptxas -O3 -arch=sm_120a` and execute **256 adversarial + stratified random trials per kernel (`4,864` launches / `2,056,192` output elements)** on RTX PRO 6000 Blackwell (`sm_120`, driver `13020`) with **`0` tolerance violations**, `0`-ULP bit-exact simulator-to-silicon parity across all 7 pure MMA/FMA kernels and both `state_inout` buffers (`1,073,152` elements), and SHA-256-pinned offline CPU replay gated in `just check verikernel-dual`.
