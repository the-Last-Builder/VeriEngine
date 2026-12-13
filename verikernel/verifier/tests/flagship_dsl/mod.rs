//! Eight flagship NVIDIA Blackwell (`sm_120a`) kernels authored strictly with `verikernel-dsl`
//! primitives (`KernelBuilder`, `SwizzledTile`, `Mbarrier`, `MmaAcc`, `MmaLaneCoords`).

#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use verikernel_dsl::{
    KernelBuilder, Mbarrier, MmaAcc, MmaLaneCoords, Reg32, Reg64, SmemAlign, SwizzleLayout,
    SwizzledTile,
};

/// Emitted untrusted canonical `sm_120a` PTX kernel artifact and declared static SMEM footprint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmittedKernel {
    pub name: &'static str,
    pub ptx: String,
    pub static_smem_bytes: u32,
}

/// Emits all 8 flagship `sm_120a` kernels in deterministic order.
pub fn all_flagship_kernels() -> Vec<EmittedKernel> {
    vec![
        emit_residual_rmsnorm_bf16(),
        emit_causal_conv1d_pdl(),
        emit_decode_gemv_bf16_pdl(),
        emit_cluster_decode_gemv_dsmem(),
        emit_tiled_gemm_bf16(),
        emit_block_scaled_gemm_nvfp4(),
        emit_block_scaled_gemm_mxfp8(),
        emit_online_softmax_swa_attn_bf16(),
    ]
}

fn finish_kernel(name: &'static str, kb: KernelBuilder) -> EmittedKernel {
    let (ptx, static_smem_bytes) = kb.finish();
    EmittedKernel {
        name,
        ptx,
        static_smem_bytes,
    }
}

/// Shared 32-bit-packed A/B fragment loader for `m16n8k64` (NVFP4) and `m16n8k32` (MXFP8)
/// block-scaled GEMMs (32 bytes/row for both `A_codes[32, 32]` and `B_codes[16, 32]`).
fn load_block_scaled_ab_frags(
    kb: &mut KernelBuilder,
    a_codes: Reg64,
    b_codes: Reg64,
    a_row0: Reg32,
    b_row0: Reg32,
    coords: MmaLaneCoords,
) -> ([Reg32; 4], [Reg32; 2]) {
    let a_addr0 = kb.global_addr_2d(a_codes, a_row0, 32, coords.tid4, 4);
    let a0 = kb.ld_global_u32(a_addr0);
    let a_addr1 = kb.add_u64_imm(a_addr0, 256);
    let a1 = kb.ld_global_u32(a_addr1);
    let a_addr2 = kb.add_u64_imm(a_addr0, 16);
    let a2 = kb.ld_global_u32(a_addr2);
    let a_addr3 = kb.add_u64_imm(a_addr0, 272);
    let a3 = kb.ld_global_u32(a_addr3);

    let b_addr0 = kb.global_addr_2d(b_codes, b_row0, 32, coords.tid4, 4);
    let b0 = kb.ld_global_u32(b_addr0);
    let b_addr1 = kb.add_u64_imm(b_addr0, 16);
    let b1 = kb.ld_global_u32(b_addr1);
    ([a0, a1, a2, a3], [b0, b1])
}

/// 1. Fused Residual Add + RMSNorm (`bf16` I/O, `f32` accumulation, full-warp butterfly reduction).
fn emit_residual_rmsnorm_bf16() -> EmittedKernel {
    let eps = 1e-6_f32;
    let inv_d = 1.0_f32 / 32.0_f32;

    let mut kb = KernelBuilder::new("residual_rmsnorm_bf16");
    let x_ptr = kb.param_ptr("x");
    let r_ptr = kb.param_ptr("r");
    let w_ptr = kb.param_ptr("w");
    let y_ptr = kb.param_ptr("y");
    let n_rows = kb.param_u32("n_rows");

    let row = kb.ctaid_x();
    let p_oob = kb.setp_ge_u32(row, n_rows);
    kb.return_if(p_oob);

    let tid = kb.tid_x();
    let row_col_off = kb.byte_offset_2d(row, 64, tid, 2);
    let x_addr = kb.add_u64(x_ptr, row_col_off);
    let r_addr = kb.add_u64(r_ptr, row_col_off);
    let y_addr = kb.add_u64(y_ptr, row_col_off);
    let w_addr = kb.global_addr_1d(w_ptr, tid, 2);

    let x_v = kb.ld_global_bf16_as_f32(x_addr);
    let r_v = kb.ld_global_bf16_as_f32(r_addr);
    let w_v = kb.ld_global_bf16_as_f32(w_addr);

    let h = kb.add_f32(x_v, r_v);
    let h_sq = kb.mul_f32(h, h);
    let sum_sq = kb.warp_reduce_sum_f32(h_sq);
    let mean_sq = kb.mul_f32_imm(sum_sq, inv_d);
    let var = kb.add_f32_imm(mean_sq, eps);
    let inv_rms = kb.rsqrt_approx_f32(var);
    let norm = kb.mul_f32(h, inv_rms);
    let scaled = kb.mul_f32(norm, w_v);
    kb.st_global_f32_as_bf16(y_addr, scaled);

    finish_kernel("residual_rmsnorm_bf16", kb)
}

/// 2. Causal Conv1D with null-slot state protection and Programmatic Dependent Launch (PDL).
fn emit_causal_conv1d_pdl() -> EmittedKernel {
    let mut kb = KernelBuilder::new("causal_conv1d_pdl");
    let state_ptr = kb.param_ptr("state_inout");
    let x_ptr = kb.param_ptr("x");
    let w_ptr = kb.param_ptr("w");
    let slots_ptr = kb.param_ptr("slot_ids");
    let pos_ptr = kb.param_ptr("positions");
    let y_ptr = kb.param_ptr("y");
    let n_tok = kb.param_u32("n_tok");
    let n_slots = kb.param_u32("n_slots");

    let tok = kb.ctaid_x();
    let p_oob = kb.setp_ge_u32(tok, n_tok);
    kb.return_if(p_oob);

    let tid = kb.tid_x();
    let tok_u32_off = kb.mul_wide_u32_imm(tok, 4);
    let slot_addr = kb.add_u64(slots_ptr, tok_u32_off);
    let pos_addr = kb.add_u64(pos_ptr, tok_u32_off);
    let slot = kb.ld_global_u32(slot_addr);
    let pos = kb.ld_global_u32(pos_addr);

    let w_addr0 = kb.global_addr_1d(w_ptr, tid, 8);
    let w0 = kb.ld_global_f32(w_addr0);
    let w_addr1 = kb.add_u64_imm(w_addr0, 4);
    let w1 = kb.ld_global_f32(w_addr1);

    let tok_ch_off = kb.byte_offset_2d(tok, 128, tid, 4);
    let x_addr = kb.add_u64(x_ptr, tok_ch_off);
    let y_addr = kb.add_u64(y_ptr, tok_ch_off);

    // PDL wait dominates reading producer-written `x`.
    kb.pdl_wait();
    let cur_x = kb.ld_global_f32(x_addr);

    let tap = kb.const_f32(0.0);
    let p_not_null = kb.setp_ne_u32_imm(slot, 0);
    kb.if_then(p_not_null, |kb| {
        let p_in_slots = kb.setp_lt_u32(slot, n_slots);
        kb.if_then(p_in_slots, |kb| {
            let st_addr = kb.global_addr_2d(state_ptr, slot, 128, tid, 4);
            let p_has_hist = kb.setp_ne_u32_imm(pos, 0);
            kb.if_then(p_has_hist, |kb| {
                let loaded = kb.ld_global_f32(st_addr);
                kb.assign_f32(tap, loaded);
            });
            kb.st_global_f32(st_addr, cur_x);
        });
    });

    let acc = kb.mul_f32(w1, cur_x);
    let out_v = kb.fma_f32(w0, tap, acc);
    kb.st_global_f32(y_addr, out_v);
    kb.pdl_launch_dependents();

    finish_kernel("causal_conv1d_pdl", kb)
}

/// 3. BF16 Decode GEMV (`M = 1, K = 32`) with PDL wait/launch overlap and warp butterfly sum.
fn emit_decode_gemv_bf16_pdl() -> EmittedKernel {
    let mut kb = KernelBuilder::new("decode_gemv_bf16_pdl");
    let x_ptr = kb.param_ptr("x");
    let w_ptr = kb.param_ptr("w");
    let y_ptr = kb.param_ptr("y");
    let n_out = kb.param_u32("n_out");

    let n = kb.ctaid_x();
    let p_oob = kb.setp_ge_u32(n, n_out);
    kb.return_if(p_oob);

    let tid = kb.tid_x();
    let w_addr = kb.global_addr_2d(w_ptr, n, 64, tid, 2);
    let w_v = kb.ld_global_bf16_as_f32(w_addr);

    kb.pdl_wait();
    let x_addr = kb.global_addr_1d(x_ptr, tid, 2);
    let x_v = kb.ld_global_bf16_as_f32(x_addr);

    let prod = kb.mul_f32(x_v, w_v);
    let dot = kb.warp_reduce_sum_f32(prod);

    let is_t0 = kb.setp_eq_u32_imm(tid, 0);
    kb.if_then(is_t0, |kb| {
        let y_addr = kb.global_addr_1d(y_ptr, n, 4);
        kb.st_global_f32(y_addr, dot);
    });
    kb.pdl_launch_dependents();

    finish_kernel("decode_gemv_bf16_pdl", kb)
}

/// 4. 2-CTA Split-K Cluster DSMEM Decode GEMV (`M = 1, K = 64`) using `mapa.shared::cluster`,
///    `mbarrier`, `st.async.weak.shared::cluster.mbarrier::complete_tx::bytes`, and unconditional
///    `barrier.cluster` synchronization (deadlock-free under any grid padding).
fn emit_cluster_decode_gemv_dsmem() -> EmittedKernel {
    let mut kb = KernelBuilder::new("cluster_decode_gemv_dsmem");
    let mbar = Mbarrier::declare(&mut kb, "mbar");
    let peer_buf = kb.declare_shared("peer_buf", SmemAlign::B16, "b32", 4, 4);

    let x_ptr = kb.param_ptr("x");
    let w_ptr = kb.param_ptr("w");
    let y_ptr = kb.param_ptr("y");
    let n_out = kb.param_u32("n_out");

    let n = kb.ctaid_y();
    let p_valid = kb.setp_lt_u32(n, n_out);

    let tid = kb.tid_x();
    let rank = kb.cluster_ctarank();
    let is_t0 = kb.setp_eq_u32_imm(tid, 0);

    // Unconditional cluster mbarrier initialization & synchronization.
    mbar.init_and_cluster_sync(&mut kb, is_t0, 1);

    // Split K=64 across 2 CTAs in the cluster: k_col = 32 * cluster_ctarank + tid.x.
    let x_v = kb.const_f32(0.0);
    let w_v = kb.const_f32(0.0);
    kb.if_then(p_valid, |kb| {
        let k_col = kb.mad_lo_u32_imm(rank, 32, tid);
        let x_addr = kb.global_addr_1d(x_ptr, k_col, 4);
        let w_addr = kb.global_addr_2d(w_ptr, n, 256, k_col, 4);
        let x_ld = kb.ld_global_f32(x_addr);
        let w_ld = kb.ld_global_f32(w_addr);
        kb.assign_f32(x_v, x_ld);
        kb.assign_f32(w_v, w_ld);
    });
    let prod = kb.mul_f32(x_v, w_v);
    let local_sum = kb.warp_reduce_sum_f32(prod);

    // Symmetric cross-CTA DSMEM exchange: each CTA's thread 0 arms local `mbar` (4B) and
    // sends its partial sum to peer CTA `1 - rank` at disjoint slot `peer_buf[rank * 4]`.
    let buf_base = kb.smem_base(&peer_buf);
    kb.if_then(is_t0, |kb| {
        mbar.expect_tx_cta(kb, 4);
        let one = kb.const_u32(1);
        let peer_rank = kb.sub_u32(one, rank);
        let slot_off = kb.mul_lo_u32_imm(rank, 4);
        let local_slot = kb.add_u32(buf_base, slot_off);
        mbar.st_async_f32_to_rank(kb, local_slot, local_sum, peer_rank);
    });

    mbar.wait_parity(&mut kb, 0);
    kb.bar_sync();

    let is_rank0 = kb.setp_eq_u32_imm(rank, 0);
    kb.if_then(is_rank0, |kb| {
        kb.if_then(is_t0, |kb| {
            kb.if_then(p_valid, |kb| {
                let peer_slot = kb.add_u32_imm(buf_base, 4);
                let peer_sum = kb.ld_shared_f32(peer_slot);
                let total = kb.add_f32(local_sum, peer_sum);
                let y_addr = kb.global_addr_1d(y_ptr, n, 4);
                kb.st_global_f32(y_addr, total);
            });
        });
    });

    kb.cluster_sync();

    finish_kernel("cluster_decode_gemv_dsmem", kb)
}

/// 5. Double-Buffered Pipelined BF16 GEMM (`M = 32, N = 16, K = 32`, 2x2 CTA grid) using
///    ping-pong `cp.async.cg`, `Xor128B` swizzled `ldmatrix.m8n8.x4`, and `mma.m16n8k16`.
fn emit_tiled_gemm_bf16() -> EmittedKernel {
    let mut kb = KernelBuilder::new("tiled_gemm_bf16");
    let stage0 = SwizzledTile::declare(&mut kb, "stage0", 32, SwizzleLayout::Xor128B);
    let stage1 = SwizzledTile::declare(&mut kb, "stage1", 32, SwizzleLayout::Xor128B);

    let a_ptr = kb.param_ptr("a");
    let b_ptr = kb.param_ptr("b");
    let c_ptr = kb.param_ptr("c");

    let cta_x = kb.ctaid_x();
    let cta_y = kb.ctaid_y();
    let m_base = kb.mul_lo_u32_imm(cta_y, 16);
    let n_base = kb.mul_lo_u32_imm(cta_x, 8);

    let lane = kb.laneid();
    let coords = MmaLaneCoords::from_lane(&mut kb, lane);

    let s0_addr = stage0.swizzled_addr(&mut kb, lane);
    let s1_addr = stage1.swizzled_addr(&mut kb, lane);

    // Precompute deduplicated row base pointers for lanes 0..15 (lo) and 16..31 (hi).
    let a_row_lo = kb.add_u32(m_base, lane);
    let lo_row_off = kb.mul_wide_u32_imm(a_row_lo, 64);
    let a_lo_base = kb.add_u64(a_ptr, lo_row_off);

    let l_sub = kb.sub_s32_imm(lane, 16);
    let l_off = kb.mul_wide_s32_imm(l_sub, 64);
    let m_off = kb.mul_wide_u32_imm(m_base, 64);
    let hi_row_off = kb.add_u64(m_off, l_off);
    let a_hi_base = kb.add_u64(a_ptr, hi_row_off);

    // Double-buffered ping-pong `cp.async` schedule: prefetch stage0 and stage1 in flight.
    let p_lo = kb.setp_lt_u32_imm(lane, 16);
    kb.if_else(
        p_lo,
        |kb| {
            stage0.cp_async_16b(kb, s0_addr, a_lo_base);
        },
        |kb| {
            let addr0 = kb.add_u64_imm(a_hi_base, 16);
            stage0.cp_async_16b(kb, s0_addr, addr0);
        },
    );
    kb.cp_async_commit_group();

    kb.if_else(
        p_lo,
        |kb| {
            let addr1 = kb.add_u64_imm(a_lo_base, 32);
            stage1.cp_async_16b(kb, s1_addr, addr1);
        },
        |kb| {
            let addr1 = kb.add_u64_imm(a_hi_base, 48);
            stage1.cp_async_16b(kb, s1_addr, addr1);
        },
    );
    kb.cp_async_commit_group();

    let mut acc = MmaAcc::zero(&mut kb);

    // Stage 0 ready while stage 1 remains in flight (`wait_group 1`).
    kb.cp_async_wait_group(1);
    kb.bar_sync();
    let a_frag0 = stage0.ldmatrix_x4_b16(&mut kb, s0_addr);
    let b_frag0 = MmaAcc::load_bf16_b_frag(&mut kb, b_ptr, n_base, 0, 64, coords);
    acc.mma_bf16(&mut kb, a_frag0, b_frag0);

    // Drain stage 1 (`wait_group 0`) and accumulate second K-tile.
    kb.cp_async_wait_group(0);
    kb.bar_sync();
    let a_frag1 = stage1.ldmatrix_x4_b16(&mut kb, s1_addr);
    let b_frag1 = MmaAcc::load_bf16_b_frag(&mut kb, b_ptr, n_base, 32, 64, coords);
    acc.mma_bf16(&mut kb, a_frag1, b_frag1);

    acc.store_tile_f32(&mut kb, c_ptr, m_base, n_base, 64, coords);

    finish_kernel("tiled_gemm_bf16", kb)
}

/// 6. Blackwell `sm_120a` NVFP4 (`e2m1` + `ue4m3` block scales + global `tensor_scale`) GEMM.
fn emit_block_scaled_gemm_nvfp4() -> EmittedKernel {
    let mut kb = KernelBuilder::new("block_scaled_gemm_nvfp4");
    let a_codes = kb.param_ptr("a_codes");
    let a_scales = kb.param_ptr("a_scales");
    let b_codes = kb.param_ptr("b_codes");
    let b_scales = kb.param_ptr("b_scales");
    let t_scale_ptr = kb.param_ptr("tensor_scale");
    let c_ptr = kb.param_ptr("c");

    let cta_x = kb.ctaid_x();
    let cta_y = kb.ctaid_y();
    let m_base = kb.mul_lo_u32_imm(cta_y, 16);
    let n_base = kb.mul_lo_u32_imm(cta_x, 8);

    let lane = kb.laneid();
    let coords = MmaLaneCoords::from_lane(&mut kb, lane);
    let b0 = kb.and_b32_imm(lane, 1);

    let a_row0 = kb.add_u32(m_base, coords.gid);
    let b_row0 = kb.add_u32(n_base, coords.gid);
    let (a_frag, b_frag) =
        load_block_scaled_ab_frags(&mut kb, a_codes, b_codes, a_row0, b_row0, coords);

    // Load UE4M3 block scales: A_scales[32, 4] (4 B/row) and B_scales[16, 4] (4 B/row).
    let sfa_row = kb.mad_lo_u32_imm(b0, 8, a_row0);
    let sfa_addr = kb.global_addr_1d(a_scales, sfa_row, 4);
    let sfa = kb.ld_global_u32(sfa_addr);

    let sfb_addr = kb.global_addr_1d(b_scales, b_row0, 4);
    let sfb = kb.ld_global_u32(sfb_addr);

    let mut acc = MmaAcc::zero(&mut kb);
    acc.mma_nvfp4(&mut kb, a_frag, b_frag, sfa, sfb);

    let ts = kb.ld_global_f32(t_scale_ptr);
    let scaled = acc.scale_f32(&mut kb, ts);
    scaled.store_tile_f32(&mut kb, c_ptr, m_base, n_base, 64, coords);

    finish_kernel("block_scaled_gemm_nvfp4", kb)
}

/// 7. Blackwell `sm_120a` MXFP8 (`e4m3` + `ue8m0` block scales) GEMM.
fn emit_block_scaled_gemm_mxfp8() -> EmittedKernel {
    let mut kb = KernelBuilder::new("block_scaled_gemm_mxfp8");
    let a_codes = kb.param_ptr("a_codes");
    let a_scales = kb.param_ptr("a_scales");
    let b_codes = kb.param_ptr("b_codes");
    let b_scales = kb.param_ptr("b_scales");
    let c_ptr = kb.param_ptr("c");

    let cta_x = kb.ctaid_x();
    let cta_y = kb.ctaid_y();
    let m_base = kb.mul_lo_u32_imm(cta_y, 16);
    let n_base = kb.mul_lo_u32_imm(cta_x, 8);

    let lane = kb.laneid();
    let coords = MmaLaneCoords::from_lane(&mut kb, lane);
    let b0 = kb.and_b32_imm(lane, 1);

    let a_row0 = kb.add_u32(m_base, coords.gid);
    let b_row0 = kb.add_u32(n_base, coords.gid);
    let (a_frag, b_frag) =
        load_block_scaled_ab_frags(&mut kb, a_codes, b_codes, a_row0, b_row0, coords);

    // Load UE8M0 block scales: A_scales[32, 1] (1 B/row) and B_scales[16, 1] (1 B/row).
    let sfa_row = kb.mad_lo_u32_imm(b0, 8, a_row0);
    let sfa_addr = kb.global_addr_1d(a_scales, sfa_row, 1);
    let sfa = kb.ld_global_u8_u32(sfa_addr);

    let sfb_addr = kb.global_addr_1d(b_scales, b_row0, 1);
    let sfb = kb.ld_global_u8_u32(sfb_addr);

    let mut acc = MmaAcc::zero(&mut kb);
    acc.mma_mxfp8(&mut kb, a_frag, b_frag, sfa, sfb);
    acc.store_tile_f32(&mut kb, c_ptr, m_base, n_base, 64, coords);

    finish_kernel("block_scaled_gemm_mxfp8", kb)
}

/// 8. Causal Sliding-Window Online Softmax Attention (`bf16` I/O, `f32` accumulators,
///    `D = 32`, `swa_window = 8`, `scale = 1/sqrt(32)` pre-scaled by `log2(e)`).
fn emit_online_softmax_swa_attn_bf16() -> EmittedKernel {
    let scale = 1.0_f64 / (32.0_f64).sqrt();
    let scale_log2e = (scale as f32) * std::f32::consts::LOG2_E;
    let swa_window = 8u32;

    let mut kb = KernelBuilder::new("online_softmax_swa_attn_bf16");
    let q_ptr = kb.param_ptr("q");
    let k_ptr = kb.param_ptr("k");
    let v_ptr = kb.param_ptr("v");
    let out_ptr = kb.param_ptr("out");
    let n_tok = kb.param_u32("n_tok");

    let q_pos = kb.ctaid_x();
    let p_oob = kb.setp_ge_u32(q_pos, n_tok);
    kb.return_if(p_oob);

    let tid = kb.tid_x();
    let q_off = kb.byte_offset_2d(q_pos, 64, tid, 2);
    let q_addr = kb.add_u64(q_ptr, q_off);
    let out_addr = kb.add_u64(out_ptr, q_off);
    let q_v = kb.ld_global_bf16_as_f32(q_addr);

    // Online softmax state: m = -2^98, l = 0.0, o = 0.0.
    let m_reg = kb.const_f32(f32::from_bits(0xf080_0000));
    let l_reg = kb.const_f32(0.0);
    let o_reg = kb.const_f32(0.0);

    // Live SWA lower bound: kv = max(q_pos - (swa_window - 1), 0).
    let kv_raw = kb.sub_s32_imm(q_pos, (swa_window - 1) as i32);
    let kv = kb.max_s32_zero(kv_raw);

    kb.while_le_s32(kv, q_pos, |kb, kv_idx| {
        let kv_off = kb.byte_offset_2d(kv_idx, 64, tid, 2);
        let k_addr = kb.add_u64(k_ptr, kv_off);
        let v_addr = kb.add_u64(v_ptr, kv_off);
        let k_v = kb.ld_global_bf16_as_f32(k_addr);
        let v_v = kb.ld_global_bf16_as_f32(v_addr);

        let qk = kb.mul_f32(q_v, k_v);
        let dot = kb.warp_reduce_sum_f32(qk);
        let score = kb.mul_f32_imm(dot, scale_log2e);

        let m_new = kb.max_f32(m_reg, score);
        let dm = kb.sub_f32(m_reg, m_new);
        let alpha = kb.ex2_approx_f32(dm);
        let ds = kb.sub_f32(score, m_new);
        let p_w = kb.ex2_approx_f32(ds);

        kb.fma_f32_into(l_reg, l_reg, alpha, p_w);
        let pv = kb.mul_f32(p_w, v_v);
        kb.fma_f32_into(o_reg, o_reg, alpha, pv);
        kb.assign_f32(m_reg, m_new);
    });

    let norm = kb.div_rn_f32(o_reg, l_reg);
    kb.st_global_f32_as_bf16(out_addr, norm);

    finish_kernel("online_softmax_swa_attn_bf16", kb)
}
