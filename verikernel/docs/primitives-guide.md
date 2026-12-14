# Authoring Primitives Guide (`verikernel-dsl`)

`verikernel-dsl` is a **zero-dependency pure-`std`** Rust eDSL inspired by ThunderKittens that makes authoring Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120a`) PTX concise and type-safe — while remaining **completely untrusted** by the verifier.

## Isolation Guarantee

`verikernel-dsl` has **zero Cargo dependencies** (`[dependencies]`, `[dev-dependencies]`, and `[build-dependencies]` are empty, mechanically verified via `cargo tree --offline --locked -p verikernel-dsl --edges all` in `scripts/audit-tcb.sh`). Its modules live in `verikernel/dsl/src/{lib.rs, builder.rs, primitives.rs}` and emit standard `.version 8.7` `.target sm_90a` (`KernelBuilder::new_sm90a`) or `.target sm_120a` (`KernelBuilder::new`) PTX text strings. The complete compiler-verified public surface is mirrored in `verikernel/dsl/PUBLIC_API.rs`.

## Core Abstractions

### `KernelBuilder` (`verikernel/dsl/src/builder.rs`)
Typed virtual-register PTX emitter with compile-time power-of-2 shared-memory alignment (`SmemAlign::{B4, B8, B16, B32, B64, B128, B256, B512, B1024}`), encapsulated `SmemRegion` (`name()`, `align()`, `size_bytes()`), `ExternSmemArena`, `SmemSlice`, `TensorMapHandle` (materializing a 64-bit generic pointer register via `cvta.param.u64 %rd, <name>` as required by real Hopper/Blackwell silicon), `AtomicScope::{Cta, Cluster, Gpu, Sys}`, and typed registers (`Pred`, `Reg32`, `Reg64`, `RegF32`):

- **Parameters & Special Registers**: `new` (`sm_120a`), `new_sm90` (`sm_90`), `new_sm90a` (`sm_90a`), `maxnreg` (entry `.maxnreg <regs>`, asserting PTX `(24..=255) && % 8 == 0`), `param_ptr`, `param_u32`, `param_tensor_map`, `tid_x`, `laneid`, `warpid` (logical 1D CTA warp index `%tid.x >> 5`, never volatile physical `%warpid`), `warpgroup_id` (`%tid.x >> 7`), `elect_sync`, `and_pred`, `ctaid_x`, `ctaid_y`, `ctaid_z`, `nctaid_x`, `nctaid_y`, `nctaid_z`, `cluster_ctarank`, `smem_base`, `declare_shared`, `static_smem_bytes`, `finish`.
- **Dynamic Shared-Memory Arena (`ExternSmemArena` & `SmemSlice`)**: `ExternSmemArena::declare` (declares `.extern .shared .align 128 .b8 <name>[]` and automatically promotes the emitted `.extern .shared .align` to the strictest `alloc` alignment when `SmemSlice::addr` or `base_addr` is emitted), `ExternSmemArena::declare_aligned` (explicit fixed `.extern .shared .align <align>`), `name`, `alloc(bytes, SmemAlign) -> SmemSlice`, `total_bytes`, `base_addr`; `SmemSlice::{offset, size_bytes, addr}`.
- **Integer & Address Arithmetic**: `const_u32`, `add_u32`, `add_u32_imm`, `sub_u32`, `sub_s32_imm`, `max_s32_zero`, `mul_lo_u32_imm`, `mad_lo_u32_imm`, `shr_u32_imm`, `shl_b32_imm`, `and_b32_imm`, `xor_b32`, `mul_wide_u32`, `mul_wide_u32_imm`, `mul_wide_s32_imm`, `mad_wide_u32`, `mad_wide_u32_imm`, `selp_u32`, `selp_u32_imm`, `add_u64`, `add_u64_imm`, `byte_offset_2d`, `global_addr_1d`, `global_addr_2d`.
- **Memory & Floating Point**: `ld_global_f32`, `ld_global_bf16_as_f32`, `ld_global_u32`, `ld_global_u64`, `ld_global_s32`, `ld_global_u8_u32`, `ld_global_v4_b32`, `ld_global_v4_f32`, `ld_shared_f32`, `st_shared_f32`, `st_global_f32`, `st_global_b32`, `st_global_u32`, `st_global_v4_b32`, `st_global_v4_f32`, `cvt_rn_bf16x2_f32`, `cvt_bf16x2_to_f32_lo`, `cvt_bf16x2_to_f32_hi`, `st_global_f32_as_bf16`, `st_global_f32x2_as_e5m2x2`, `ld_global_e5m2x2_as_f16x2`, `ldmatrix_x2_b16`, `ldmatrix_x2_trans_b16`, `ldmatrix_x4_b16`, `ldmatrix_x4_trans_b16`, `stmatrix_x1_b16`, `stmatrix_x2_b16`, `stmatrix_x4_b16`, `cp_async_16b_zfill`, `const_f32`, `assign_f32`, `add_f32`, `add_f32_imm`, `sub_f32`, `mul_f32`, `mul_f32_imm`, `fma_f32`, `fma_f32_into`, `max_f32`, `div_rn_f32`, `rsqrt_approx_f32`, `ex2_approx_f32`.
- **Multi-GPU NVLink / NVSwitch Collectives (`sm_90a`, preserving `16/16` top-level types)**: `st_release_global_u32` (`.release.<scope>`), `spin_acquire_u32_at_least` (modular wraparound-safe `(val - target) < 0` `.acquire.<scope>` spin wait), `fence_acq_rel` (`fence.acq_rel.<scope>`), `fence_proxy_alias` (`fence.proxy.alias`), `multimem_ld_reduce_add_v4_f32`, `multimem_ld_reduce_add_v4_bf16x2_acc_f32`, `multimem_st_v4_f32`, `multimem_st_v4_bf16x2`, and `multimem_red_release_sys_add_u32`.
- **Hopper Warpgroup Specialization & `wgmma` (`sm_90a`)**: `setmaxnreg_inc`, `setmaxnreg_dec` (asserting PTX `(24..=255) && % 8 == 0`), `bar_arrive_named`, `bar_sync_named`, `gmma_smem_desc(smem_addr, swizzle)`, `gmma_desc_add_byte_offset`, `wgmma_fence`, `wgmma_commit_group`, `wgmma_wait_group`, `wgmma_ss_bf16_f32`, `wgmma_ss_bf16_f32_trans`, `wgmma_rs_bf16_f32`, `wgmma_rs_bf16_f32_trans_b`, `wgmma_ss_f16_f32`, `wgmma_ss_f16_f32_trans`, `wgmma_rs_f16_f32`, `wgmma_rs_f16_f32_trans_b`, `wgmma_ss_fp8_f32`, `wgmma_rs_fp8_f32` (all deriving `N = d.len() * 2` from the accumulator slice).
- **Commutative Atomics & Reductions**: `atom_add_global_f32`, `atom_add_global_u32`, `red_add_global_f32`, `red_add_global_u32` (parameterized by `AtomicScope::{Cta, Cluster, Gpu, Sys}`), `atom_add_shared_f32`, `atom_add_shared_u32`.
- **Warp, Staging, TMA Bulk Groups, Cluster & PDL**: `warp_reduce_sum_f32` (5-step `shfl.sync.bfly.b32` with `0xffffffff`), `cp_async_commit_group`, `cp_async_wait_group`, `fence_proxy_async_shared_cta`, `cp_async_bulk_commit_group`, `cp_async_bulk_wait_group`, `cp_async_bulk_wait_group_read`, `pdl_wait`, `pdl_launch_dependents`, `bar_sync`, `cluster_sync`.
- **Structured Predicates & Control Flow**: `setp_ge_u32`, `setp_lt_u32`, `setp_lt_u32_imm`, `setp_eq_u32_imm`, `setp_ne_u32_imm`, `return_if`, `if_then`, `if_else`, `while_le_s32`.

### Invariant-Carrying Hardware Handles (`verikernel/dsl/src/primitives.rs`)

- **`SwizzledTile` & `SwizzleLayout::{Xor32B, Xor64B, Xor128B}`**:
  - `SwizzledTile::declare(kb, name, rows, SwizzleLayout::Xor128B)`: Declares an align-128 shared tile (`rows * 128` bytes).
  - `swizzled_addr(kb, row)`: Computes `(base + row * 128) ^ ((row & 7) << 4)`.
  - `cp_async_16b(kb, dst_swiz_addr, src_global)`: Emits `cp.async.cg.shared.global [dst], [src], 16`.
  - `ldmatrix_x4_b16(kb, swiz_addr)`: Emits `ldmatrix.sync.aligned.m8n8.x4.shared.b16 {r0..r3}, [addr]`.
- **`Mbarrier`** (unified handle over static `.shared` or dynamic `ExternSmemArena` address registers):
  - `Mbarrier::declare(kb, name)`: Declares an align-16 (`SmemAlign::B16`) `.shared .align 16 .b64` barrier.
  - `Mbarrier::from_addr(addr)`: Wraps a CTA shared-memory address register (e.g., from `SmemSlice::addr`) as an `Mbarrier`.
  - `init_cta(kb, expected_arrivals)`: Emits `mbarrier.init.shared::cta.b64` + `fence.mbarrier_init.release.cluster`.
  - `init_and_cluster_sync(kb, is_t0, expected_arrivals)`: Emits single-thread `init_cta` + `barrier.cluster.{arrive,wait}`.
  - `expect_tx_cta(kb, bytes)` / `arrive_cta(kb)`: Emits `mbarrier.arrive.expect_tx.shared::cta.b64` or arrival-only `mbarrier.arrive.shared::cta.b64`.
  - `st_async_f32_to_rank(kb, local_dst_addr, val, peer_rank)`: Remaps both destination and barrier via `mapa.shared::cluster.u32` and issues `st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32`.
  - `wait_parity(kb, parity)` / `wait_parity_reg(kb, parity_reg)`: Emits spin-wait loop around `mbarrier.try_wait.parity.shared::cta.b64` with either constant or dynamic register parity (for N-stage warp-specialized rings).
- **`TensorMapHandle` TMA Transfers**:
  - `load_g2s(kb, dst_smem, coords, &mbar) -> Result<(), &'static str>`: Emits rank-generic (`1..=5` innermost-first `Reg32` coordinates; fails closed outside `1..=5`) `cp.async.bulk.tensor.{rank}d.shared::cta.global.tile.mbarrier::complete_tx::bytes` into `dst_smem`, completing transaction bytes on `mbar`.
  - `load_g2s_multicast(kb, dst_smem, coords, &mbar, cta_mask) -> Result<(), &'static str>`: Emits Hopper `.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster` with non-zero `cta_mask` (`u16`).
  - `store_s2g(kb, coords, src_smem) -> Result<(), &'static str>`: Emits rank-generic (`1..=5` innermost-first `Reg32` coordinates; fails closed outside `1..=5`) `cp.async.bulk.tensor.{rank}d.global.shared::cta.tile.bulk_group` from `src_smem` (paired with `kb.fence_proxy_async_shared_cta()` and `kb.cp_async_bulk_{commit_group,wait_group,wait_group_read}`).
- **`MmaLaneCoords` & `MmaAcc`**:
  - `MmaLaneCoords::from_lane(kb, lane)`: Computes `gid = lane >> 2` and `tid4 = lane & 3`.
  - `MmaAcc::zero(kb)` / `MmaAcc::load_bf16_b_frag(...)` / `MmaAcc::scale_f32(kb, factor)`.
  - `mma_bf16(kb, a, b)`: Emits `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
  - `mma_fp8(kb, a, b, a_is_e5m2, b_is_e5m2)`: Emits `mma.sync.aligned.m16n8k32.row.col.f32.{e4m3,e5m2}.{e4m3,e5m2}.f32`.
  - `mma_nvfp4(kb, a, b, sfa, sfb)`: Emits `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`.
  - `mma_mxfp8(kb, a, b, sfa, sfb)`: Emits `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`.
  - `store_tile_f32(kb, c_ptr, m_base, n_base, c_row_bytes, coords)`: Stores the 4 `f32` accumulators to `(m_base + gid, n_base + 2*tid4..+1)` and `(m_base + gid + 8, n_base + 2*tid4..+1)`.

## Production SOTA & Reference Flagship Suites

- **Production SOTA Flagship Kernels (`verikernel/verifier/tests/sota_dsl/{mod,sm90a,sm120a}.rs`, `verikernel/corpus/sota_{sm90a,sm120a}/`)**: 10 full-scale warp-specialized TMA + Tensor Core kernels (`5` Hopper `sm_90a`: BF16 GEMM, FP8 GEMM, causal GQA FlashAttention, slot-indexed Gated Delta Rule, grouped MoE BF16 GEMM; `5` Blackwell `sm_120a`: BF16 GEMM, NVFP4 block-scaled GEMM, causal GQA FlashAttention with reversed-Z LPT grid, slot-indexed Gated Delta Rule, grouped MoE BF16 GEMM), all Dual-SMT verified, `0`-spill compiled, and SHA-256-pinned against live H20 and RTX PRO 6000 silicon at `0.983x–1.096x` SOTA.
- **Production SOTA Multi-GPU NVLink / NVSwitch Collectives (`verikernel/verifier/tests/sota_multigpu_kernels.rs`, `verikernel/corpus/sota_multigpu_sm90a/`)**: 4 full-scale `8×H20` (`NV18` NVSwitch) device-side communication kernels authored with `verikernel-dsl` (`nvls_allreduce_bf16_multimem`, `p2p_allreduce_bf16_oneshot`, `moe_nvlink_dispatch_bf16`, `moe_nvlink_combine_bf16`), all Dual-SMT verified across 5 domains, `0`-spill compiled (`21–40` regs), and SHA-256-pinned against `NCCL 2.28.3` at `1.1894x–1.4051x` with 1,000-step host-free `cudaGraphLaunch` replay and `0xFFFFFFF8u` `u32` rollover.
- **Micro-Flagship Reference Implementations (`verikernel/verifier/tests/flagship_dsl/mod.rs`)**: All 8 micro-flagship kernels in `verikernel/corpus/flagship/` are generated directly by `flagship_dsl::all_flagship_kernels()` (kept outside `verikernel-dsl` so the authoring crate exports only reusable PTX primitives):

1. `residual_rmsnorm_bf16` — Fused BF16 residual add + warp butterfly variance + `rsqrt` + weight scale.
2. `causal_conv1d_pdl` — Stateful `in_out` conv1d with null-slot (`slot != 0`) and OOB-slot (`slot < n_slots`) suppression and PDL weight prefetch.
3. `decode_gemv_bf16_pdl` — BF16 decode GEMV with PDL overlap (`pdl_wait` after weight load, `pdl_launch_dependents` after store).
4. `cluster_decode_gemv_dsmem` — 2-CTA split-K cluster GEMV using `setp_eq_u32_imm(tid, 0)`, `Mbarrier`, `mapa.shared::cluster.u32`, `st.async.weak.shared::cluster`, and `cluster_sync`.
5. `tiled_gemm_bf16` — 2-stage ping-pong `cp.async.cg`, `SwizzleLayout::Xor128B` SMEM, `ldmatrix_x4_b16`, and `mma_bf16`.
6. `block_scaled_gemm_nvfp4` — Blackwell NVFP4 (`e2m1` + `ue4m3` + `tensor_scale`) `mma_nvfp4`.
7. `block_scaled_gemm_mxfp8` — Blackwell MXFP8 (`e4m3` + `ue8m0`) `mma_mxfp8`.
8. `online_softmax_swa_attn_bf16` — Causal sliding-window (`W=8`) online softmax attention (`while_le_s32` + `max_f32`/`ex2_approx_f32`/`fma_f32_into`/`div_rn_f32`).
