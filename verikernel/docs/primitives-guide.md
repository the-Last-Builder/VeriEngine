# Authoring Primitives Guide (`verikernel-dsl`)

`verikernel-dsl` is a **zero-dependency pure-`std`** Rust eDSL inspired by ThunderKittens that makes authoring Blackwell `sm_120a` PTX concise and type-safe — while remaining **completely untrusted** by the verifier.

## Isolation Guarantee

`verikernel-dsl` has **zero Cargo dependencies** (`[dependencies]`, `[dev-dependencies]`, and `[build-dependencies]` are empty, mechanically verified via `cargo tree --offline --locked -p verikernel-dsl --edges all` in `scripts/audit-tcb.sh`). Its modules live in `verikernel/dsl/src/{lib.rs, builder.rs, primitives.rs, flagship.rs}` and emit standard `.version 8.7` `.target sm_120a` PTX text strings.

## Core Abstractions

### `KernelBuilder` (`verikernel/dsl/src/builder.rs`)
Typed virtual-register PTX emitter with compile-time power-of-2 shared-memory alignment (`SmemAlign::{B4, B8, B16, B32, B64, B128}`), `SmemRegion`, `ParamType::{U64, U32}`, and typed registers (`Pred`, `Reg16`, `Reg32`, `Reg64`, `RegF32`):

- **Parameters & Special Registers**: `param_ptr`, `param_u32`, `tid_x`, `laneid`, `ctaid_x`, `ctaid_y`, `cluster_ctarank`, `smem_base`, `declare_shared`, `static_smem_bytes`, `finish`.
- **Integer & Address Arithmetic**: `const_u32`, `add_u32`, `add_u32_imm`, `sub_u32`, `sub_s32_imm`, `max_s32_zero`, `mul_lo_u32_imm`, `mad_lo_u32_imm`, `shr_u32_imm`, `shl_b32_imm`, `and_b32_imm`, `xor_b32`, `mul_wide_u32_imm`, `mul_wide_s32_imm`, `mad_wide_u32_imm`, `add_u64`, `add_u64_imm`, `byte_offset_2d`, `global_addr_1d`, `global_addr_2d`.
- **Memory & Floating Point**: `ld_global_f32`, `ld_global_bf16_as_f32`, `ld_global_u32`, `ld_global_u8_u32`, `ld_shared_f32`, `st_global_f32`, `st_global_f32_as_bf16`, `const_f32`, `assign_f32`, `add_f32`, `add_f32_imm`, `sub_f32`, `mul_f32`, `mul_f32_imm`, `fma_f32`, `fma_f32_into`, `max_f32`, `div_rn_f32`, `rsqrt_approx_f32`, `ex2_approx_f32`.
- **Warp, Staging, Cluster & PDL**: `warp_reduce_sum_f32` (5-step `shfl.sync.bfly.b32` with `0xffffffff`), `cp_async_commit_group`, `cp_async_wait_group`, `pdl_wait`, `pdl_launch_dependents`, `bar_sync`, `cluster_sync`.
- **Structured Predicates & Control Flow**: `setp_ge_u32`, `setp_lt_u32`, `setp_lt_u32_imm`, `setp_eq_u32_imm`, `setp_ne_u32_imm`, `return_if`, `if_then`, `if_else`, `while_le_s32`.

### Invariant-Carrying Hardware Handles (`verikernel/dsl/src/primitives.rs`)

- **`SwizzledTile` & `SwizzleLayout::Xor128B`**:
  - `SwizzledTile::declare(kb, name, rows, SwizzleLayout::Xor128B)`: Declares an align-128 shared tile (`rows * 128` bytes).
  - `swizzled_addr(kb, row)`: Computes `(base + row * 128) ^ ((row & 7) << 4)`.
  - `cp_async_16b(kb, dst_swiz_addr, src_global)`: Emits `cp.async.cg.shared.global [dst], [src], 16`.
  - `ldmatrix_x4_b16(kb, swiz_addr)`: Emits `ldmatrix.sync.aligned.m8n8.x4.shared.b16 {r0..r3}, [addr]`.
- **`Mbarrier`**:
  - `Mbarrier::declare(kb, name)`: Declares an align-16 (`SmemAlign::B16`) `.shared .align 16 .b64` barrier.
  - `init_and_cluster_sync(kb, is_t0, expected_arrivals)`: Emits single-thread `mbarrier.init.shared::cta.b64` + `fence.mbarrier_init.release.cluster` + `barrier.cluster.{arrive,wait}`.
  - `expect_tx_cta(kb, bytes)`: Emits `mbarrier.arrive.expect_tx.shared::cta.b64`.
  - `st_async_f32_to_rank(kb, local_dst_addr, val, peer_rank)`: Remaps both destination and barrier via `mapa.shared::cluster.u32` and issues `st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32`.
  - `wait_parity(kb, parity)`: Emits spin-wait loop around `mbarrier.try_wait.parity.shared::cta.b64`.
- **`MmaLaneCoords` & `MmaAcc`**:
  - `MmaLaneCoords::from_lane(kb, lane)`: Computes `gid = lane >> 2` and `tid4 = lane & 3`.
  - `MmaAcc::zero(kb)` / `MmaAcc::load_bf16_b_frag(...)` / `MmaAcc::scale_f32(kb, factor)`.
  - `mma_bf16(kb, a, b)`: Emits `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
  - `mma_nvfp4(kb, a, b, sfa, sfb)`: Emits `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`.
  - `mma_mxfp8(kb, a, b, sfa, sfb)`: Emits `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`.
  - `store_tile_f32(kb, c_ptr, m_base, n_base, c_row_bytes, coords)`: Stores the 4 `f32` accumulators to `(m_base + gid, n_base + 2*tid4..+1)` and `(m_base + gid + 8, n_base + 2*tid4..+1)`.

## Flagship Reference Implementations (`verikernel/dsl/src/flagship.rs`)

All 8 flagship kernels in `verikernel/corpus/flagship/` are generated directly by `verikernel_dsl::flagship::all_flagship_kernels()`:

1. `residual_rmsnorm_bf16` — Fused BF16 residual add + warp butterfly variance + `rsqrt` + weight scale.
2. `causal_conv1d_pdl` — Stateful `in_out` conv1d with null-slot (`slot != 0`) and OOB-slot (`slot < n_slots`) suppression and PDL weight prefetch.
3. `decode_gemv_bf16_pdl` — BF16 decode GEMV with PDL overlap (`pdl_wait` after weight load, `pdl_launch_dependents` after store).
4. `cluster_decode_gemv_dsmem` — 2-CTA split-K cluster GEMV using `setp_eq_u32_imm(tid, 0)`, `Mbarrier`, `mapa.shared::cluster.u32`, `st.async.weak.shared::cluster`, and `cluster_sync`.
5. `tiled_gemm_bf16` — 2-stage ping-pong `cp.async.cg`, `SwizzleLayout::Xor128B` SMEM, `ldmatrix_x4_b16`, and `mma_bf16`.
6. `block_scaled_gemm_nvfp4` — Blackwell NVFP4 (`e2m1` + `ue4m3` + `tensor_scale`) `mma_nvfp4`.
7. `block_scaled_gemm_mxfp8` — Blackwell MXFP8 (`e4m3` + `ue8m0`) `mma_mxfp8`.
8. `online_softmax_swa_attn_bf16` — Causal sliding-window (`W=8`) online softmax attention (`while_le_s32` + `max_f32`/`ex2_approx_f32`/`fma_f32_into`/`div_rn_f32`).
