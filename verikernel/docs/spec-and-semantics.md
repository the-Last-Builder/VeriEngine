# Specification & Verification Semantics

## Declarative Operator Specification (`OpSpec`)

An `OpSpec` JSON document (`verikernel/verifier/src/spec/mod.rs`) defines the mathematical contract of an operator independently of any PTX implementation:

- `op_name`: Operator identifier.
- `dims`: Symbolic dimension bounds (`eq`, `min`, `max`, `multiple_of`). Every dimension referenced in shapes or launch bindings must be finitely bounded and satisfiable (`OpSpec::validate`).
- `params`: Ordered formal operator parameters:
  - `buffer`: `name`, `dtype` (`f32`, `f16`, `bf16`, `e4m3`, `e2m1x2`, `ue4m3`, `ue8m0`, `u8`, `u16`, `u32`, `i32`, `u64`), `shape` (integer constants or symbolic `dims`), `access` (`in`, `out`, `in_out`), `null_slot_protected` (when `true`, `null_slot_id` and any out-of-range slot `>= n_slots` must never be read for history taps or mutated), and optional `elem_invariant` (`{"kind": "unique"}` or `{"kind": "unique_except", "value": 0}` on immutable integer `in` index buffers; single-step decode `causal_conv1d.slot_ids` defaults to `unique_except(null_slot_id)`, checked dynamically in `eval_op_spec` and discharged as 2-instance `QF_LIA` congruence/injectivity axioms for indirect global DRF).
  - `scalar`: `name`, `dtype` (non-`e2m1x2`), optional `binds_dim` (links scalar parameter to a symbolic `dims` entry), and `positive`.
- `numerics`:
  - `mode`: `exact_bitwise` or `exact_algebraic`.
  - `min_acc_dtype`: Minimum floating-point accumulator precision (`f16` or `f32`).
  - `require_finite`: Forbids NaN/Inf outputs across all legal inputs.
- `math`: Closed 7-primitive compositional pure-tensor DAG (`TensorNode`) evaluated in FP64 by `eval_op_spec` and verified symbolically by `verify::functional`:
  - `pointwise`: `func` (`add`, `sub`, `mul`, `div`, `rsqrt`, `exp`, `tanh`, `silu`, `max`, `min`, `cast_bf16`, `softcap`, `scale`), `inputs`, optional `const_f64`.
  - `reduce`: `kind` (`sum`, `max`, `mean_sq`), `input`, optional `eps`.
  - `contract`: Matrix product `out = lhs @ rhs` (or `lhs @ rhs^T` when `transpose_rhs: true`).
  - `dequant`: Block-scaled dequantization (`format`: `nvfp4_ue4m3_b16` or `mxfp8_ue8m0_b32`, `codes`, `scales`, optional `tensor_scale`), composed directly into `contract`.
  - `attention`: Scaled dot-product attention (`q`, `k`, `v`, `scale`, `causal`, optional `swa_window`, optional `varlen_cu_seqlens`).
  - `causal_conv1d`: Stateful 1D causal convolution (`out`, `state_inout`, `input`, `weight`, `slot_ids`, `positions`, `window`, `scale`, `null_slot_id`).
  - `gather`: Table lookup (`out`, `table`, `indices`).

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
- `arg_map`: Optional positional mapping from PTX `.entry` parameters to `OpSpec.params` names or `"zero"`. When empty, PTX parameter names bind directly to `OpSpec.params` names via `verikernel::ptx::resolve_entry_params`.

## Canonical `sm_120a` PTX Subset

`verikernel` targets the performance-critical Blackwell `sm_120a` PTX 8.7 subset:

- **Tensor Core MMA**:
  - `mma.sync.aligned.m16n8k16.row.col.f32.{bf16,f16}.{bf16,f16}.f32`
  - `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
  - `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`
- **Shared-Memory Matrix & Async Staging**:
  - `ldmatrix.sync.aligned.m8n8.x4.shared.b16` (with `Xor128B` bank-conflict-free shared tiles)
  - `cp.async.{ca,cg}.shared.global`, `cp.async.commit_group`, `cp.async.wait_group`
- **Cluster DSMEM & Barriers**:
  - `bar.sync`, `barrier.cluster.arrive`, `barrier.cluster.wait`, `fence.mbarrier_init.release.cluster`
  - `mbarrier.init.shared::cta.b64`, `mbarrier.arrive.expect_tx.shared::cta.b64`, `mbarrier.try_wait.parity.shared::cta.b64`
  - `mapa.shared::cluster.u32`, `st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32`
- **Blackwell ITS Warp & PDL Primitives**:
  - `shfl.sync.{bfly,down,idx}.b32` with exact active lane mask (`0xffffffff` or verified sub-warp mask)
  - `elect.sync` (verified single-lane uniqueness)
  - `griddepcontrol.wait`, `griddepcontrol.launch_dependents`

## Five Verification Domains

| Domain | Guarantees Checked | Failure Output |
|---|---|---|
| `contract` | Target SM, `.entry` ABI resolution, bit-widths & non-aliasing writable bindings, grid/block/cluster validity, SMEM limits, PDL configuration | Line-attributed contract error |
| `memory` | Global & shared bounds, alignment, 64-bit address taint freedom, grid-wide global WAW/RAW/WAR DRF (`GlobalAccessDisjoint`), null-slot & OOB-slot suppression, pairwise same-phase shared write disjointness (physical XOR swizzle), byte-accurate shared must-initialization (`SharedReadInitialized` / `SharedMemoryUninitializedRead`), `mapa` cluster rank bounds (`0 <= dest_rank < cluster_ctas`) | Concrete `(ctaid, tid, dim, read_byte)` SMT witness |
| `sync` | Uniform barriers, `cp.async` stage protection, `mbarrier` single-lane init + TX-byte parity, cross-CTA `dest_rank == mbar_dest_rank`, loop termination & integer non-wraparound (`LoopTerminates` / `LoopTerminationUnproved`), ITS exact-mask shuffles, PDL wait dominance | Concrete `(trip, thread, phase)` violation witness |
| `functional` | Coordinate-exact equivalence to `OpSpec.math`, unit-stride lane-basis reductions, `ClusterSlotMap` cross-CTA routing, coordinate-exact `ldmatrix`/`mma` fragments, `QF_LIA` constructive output coverage, `QF_UFNRA` online-softmax recurrence | Pinpointed mismatch or uncovered output coordinate |
| `numerics` | CFG fixed-point finiteness, positive denominators (`div`/`rsqrt`), minimum accumulator width, `cvt` type fidelity, `max.NaN` hazard rejection, zero unverified `ld.shared` finite laundering | Line-attributed numerical hazard |

## Silicon Calibration & Flagship Parity

- **Micro-kernel calibration (`tests/silicon_calibration.rs`, `tests/data/sm120_silicon_vectors.json`)**: 7 standalone 1-CTA, 32-lane `sm_120a` micro-kernels (`mma_bf16_asym`, `mma_mxfp8_sel_0_0`, `mma_mxfp8_sel_1_2_ue8m0_zero`, `mma_nvfp4_asym_0_0`, `mma_nvfp4_sel_0_2`, `ldmatrix_x4_both`, and `shfl_subwarp_and_cp_async`) match CPU `simulate_grid` bit-for-bit across all 960/960 output `u32` words.
- **Flagship silicon validation (`tests/flagship_silicon_report.rs`, `tests/data/sm120_flagship_hw_report.json`)**: All 8 flagship kernels (including 2-CTA DSMEM cluster `mapa`/`st.async`/`mbarrier`, double-buffered XOR-swizzled `cp.async` + `ldmatrix`, PDL, and stateful `in_out` null/OOB-slot suppression) execute on real `sm_120` hardware via a uniform CUDA Driver API (`cuLaunchKernelEx`) runner against `nvcc -O3 -arch=sm_120a` baselines with alternating A-B/B-A timing. 100% of every `Out` and `InOut` buffer is verified against both `eval_op_spec` and `simulate_grid` (bit-exact on `causal_conv1d_pdl`, `block_scaled_gemm_nvfp4`, and `block_scaled_gemm_mxfp8`; `bf16_ulp_dist <= 1` with zero escape hatch on BF16 outputs; `ulp <= 4 || abs_diff <= 5e-7` on signed F32 dot products accounting for Blackwell's 26-bit Tensor Core accumulator truncation under signed cancellation).
