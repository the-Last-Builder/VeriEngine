#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Independent PTX schedule generator for comparison with structured DSL export.

use crate::sota_dsl::{advance_ring_slot, init_ring_mbarriers};
use verikernel_dsl::{
    ExternSmemArena, KernelBuilder, Mbarrier, Reg32, RegF32, SmemAlign, SmemRegion, SwizzleLayout,
};

/// Emits a 4-warp (`64x64` BF16 `Xor128B`) `cvt.rn.bf16x2.f32` + `stmatrix.sync.aligned.m8n8.x4`
/// epilogue storing 32 `f32` accumulator registers into `dst_region` (8192 B, aligned 128 B).
pub fn emit_stmatrix_epilogue_64x64(
    kb: &mut KernelBuilder,
    d_regs: &[RegF32],
    dst_region: &SmemRegion,
    wg_warp: Reg32,
    lane: Reg32,
) {
    assert_eq!(d_regs.len(), 32, "64x64 epilogue expects 32 f32 acc regs");
    let dst_base = kb.smem_base(dst_region);
    let lr8 = kb.and_b32_imm(lane, 7);
    let lm = kb.shr_u32_imm(lane, 3);
    let lmr = kb.and_b32_imm(lm, 1);
    let lmc = kb.shr_u32_imm(lm, 1);
    let riw = kb.mad_lo_u32_imm(lmr, 8, lr8);
    let wrow = kb.mad_lo_u32_imm(wg_warp, 16, riw);
    let rbyte = kb.mul_lo_u32_imm(wrow, 128);
    let cbyte = kb.mul_lo_u32_imm(lmc, 16);
    let off = kb.add_u32(rbyte, cbyte);
    let stbase = kb.add_u32(dst_base, off);
    let swzb = kb.and_b32_imm(wrow, 7);
    let swz = kb.shl_b32_imm(swzb, 4);

    for strip in 0..4usize {
        let mut pk = [lr8; 4];
        for (p, dst_pk) in pk.iter_mut().enumerate() {
            let lo = strip * 8 + p * 2;
            let hi = lo + 1;
            *dst_pk = kb.cvt_rn_bf16x2_f32(d_regs[hi], d_regs[lo]);
        }
        let unswz = if strip == 0 {
            stbase
        } else {
            kb.add_u32_imm(stbase, (strip * 32) as u32)
        };
        let addr = kb.xor_b32(unswz, swz);
        kb.stmatrix_x4_b16(addr, pk, false);
    }
}

/// Emits a 3-warpgroup (`384`-thread) Hopper `sm_90a` causal GQA FlashAttention-3 kernel
/// (`B_r = 128, B_c = 64, D = 128`, 4D `[B, H_q, S, 128]` / `[B, H_q / 4, S, 128]` BF16):
/// - `WG0` (`setmaxnreg.dec 40`): 4D TMA producer for `Q_top/Q_bot` (once) and 2-slot `(K, V)` ring
/// - `WG1` & `WG2` (`setmaxnreg.inc 168`): SS `m64n64k16` `wgmma` `QK^T`, causal `-1e20` masking,
///   online softmax (`max` / `ex2.approx.ftz` / `shfl.sync.bfly`), RS `m64n64k16` `trans_b=1` `wgmma`
///   `P @ V`, and `stmatrix` + 4D `TmaStore` BF16 epilogue.
pub fn attention_schedule(reverse_rescale: bool) -> String {
    let columns = std::array::from_fn::<_, 8, _>(|i| if reverse_rescale { 7 - i } else { i });
    const SLOTS: u32 = 2;
    const TILE_64X64_B: u32 = 8_192; // 64 x 64 bf16 = 8192 B (Xor128B)
    const Q_WG_BYTES: u32 = 2 * TILE_64X64_B; // 64 x 128 bf16 = 16384 B
    const KV_SLOT_BYTES: u32 = 4 * TILE_64X64_B; // K_lo + K_hi + V_lo + V_hi = 32768 B
    const SCALE_F32: f32 = 0.088_388_35_f32; // 1 / sqrt(128)
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const NEG_INIT: f32 = -1.0e30_f32;
    const CAUSAL_MASK_NEG: f32 = -1.0e20_f32;

    let mut kb = KernelBuilder::new_sm90a("k_flash_attention_gqa_wgmma");
    let mut dyn_arena = ExternSmemArena::declare(&mut kb, "smem_qkv");
    let slice_q = dyn_arena.alloc(2 * Q_WG_BYTES, SmemAlign::B128); // 32 KB (WG1 + WG2)
    let slice_kv = dyn_arena.alloc(SLOTS * KV_SLOT_BYTES, SmemAlign::B128); // 64 KB (2 slots)

    let tmap_q = kb.param_tensor_map("tmap_q");
    let tmap_k = kb.param_tensor_map("tmap_k");
    let tmap_v = kb.param_tensor_map("tmap_v");
    let tmap_o = kb.param_tensor_map("tmap_o");
    let seq_len = kb.param_u32("seq_len");

    // Static SMEM: 4 x 8192B output quadrants + q_mb + 2 full_mb + 2 empty_mb (32,816 B <= 48 KB).
    let s_o0 = kb.declare_shared("s_o0", SmemAlign::B128, "b8", 1, 8192);
    let s_o1 = kb.declare_shared("s_o1", SmemAlign::B128, "b8", 1, 8192);
    let s_o2 = kb.declare_shared("s_o2", SmemAlign::B128, "b8", 1, 8192);
    let s_o3 = kb.declare_shared("s_o3", SmemAlign::B128, "b8", 1, 8192);
    let q_mb = Mbarrier::declare(&mut kb, "q_mb");
    let full_mb_reg = kb.declare_shared("full_mb", SmemAlign::B16, "b64", 8, SLOTS);
    let empty_mb_reg = kb.declare_shared("empty_mb", SmemAlign::B16, "b64", 8, SLOTS);

    let tid = kb.tid_x();
    let lane = kb.laneid();
    let wid = kb.shr_u32_imm(tid, 5);
    let wg = kb.shr_u32_imm(tid, 7);
    let wgw = kb.and_b32_imm(wid, 3);
    let gid = kb.shr_u32_imm(lane, 2);
    let tid4 = kb.and_b32_imm(lane, 3);
    let col_pair = kb.shl_b32_imm(tid4, 1);

    let q_tile_idx = kb.ctaid_x();
    let h_q = kb.ctaid_y();
    let batch = kb.ctaid_z();
    let h_kv = kb.shr_u32_imm(h_q, 2); // GQA ratio = 4 (H_q = 4 * H_kv)

    let q_cta = kb.shl_b32_imm(q_tile_idx, 7); // ctaid.x * 128
    let q_cta64 = kb.add_u32_imm(q_cta, 64);
    let q_cta128 = kb.add_u32_imm(q_cta, 128);
    let kv_limit = kb.min_u32(seq_len, q_cta128);
    let c0 = kb.const_u32(0);
    let c64 = kb.const_u32(64);

    let fmb_base = kb.smem_base(&full_mb_reg);
    let emb_base = kb.smem_base(&empty_mb_reg);
    let sq_base = slice_q.addr(&mut kb);
    let skv_base = slice_kv.addr(&mut kb);
    let p_t0 = kb.setp_eq_u32_imm(tid, 0);

    // Initialize q_mb + 2-slot KV ring mbarriers on thread 0.
    kb.if_then(p_t0, |kb| {
        q_mb.init_cta_nofence(kb, 1);
        init_ring_mbarriers(kb, fmb_base, emb_base, SLOTS);
        kb.fence_mbarrier_init_release_cluster();
    });
    kb.bar_sync();

    // Load Q tiles once via 4D TMA before splitting into producer/consumer warpgroups.
    kb.if_then(p_t0, |kb| {
        q_mb.expect_tx_cta(kb, 2 * Q_WG_BYTES);
        let sq_top_lo = sq_base;
        let sq_top_hi = kb.add_u32_imm(sq_base, TILE_64X64_B);
        let sq_bot_lo = kb.add_u32_imm(sq_base, Q_WG_BYTES);
        let sq_bot_hi = kb.add_u32_imm(sq_base, Q_WG_BYTES + TILE_64X64_B);
        tmap_q
            .load_g2s(kb, sq_top_lo, &[c0, q_cta, h_q, batch], &q_mb)
            .expect("4D TMA Q_top_lo");
        tmap_q
            .load_g2s(kb, sq_top_hi, &[c64, q_cta, h_q, batch], &q_mb)
            .expect("4D TMA Q_top_hi");
        tmap_q
            .load_g2s(kb, sq_bot_lo, &[c0, q_cta64, h_q, batch], &q_mb)
            .expect("4D TMA Q_bot_lo");
        tmap_q
            .load_g2s(kb, sq_bot_hi, &[c64, q_cta64, h_q, batch], &q_mb)
            .expect("4D TMA Q_bot_hi");
    });
    q_mb.wait_parity(&mut kb, 0);

    let p_wg0 = kb.setp_eq_u32_imm(wg, 0);
    kb.if_else(
        p_wg0,
        |kb| {
            // --- WG0: 4D TMA Producer for 2-slot K/V ring ---
            kb.setmaxnreg_dec(40);

            let kv = kb.const_u32(0);
            let st = kb.const_u32(0);
            let par = kb.const_u32(1);
            kb.while_lt_u32_step(kv, kv_limit, 64, |kb, kv_cur| {
                let mboff = kb.shl_b32_imm(st, 3);
                let fmb_cur = Mbarrier::from_addr(kb.add_u32(fmb_base, mboff));
                let emb_cur = Mbarrier::from_addr(kb.add_u32(emb_base, mboff));
                emb_cur.wait_parity_reg(kb, par);
                kb.if_then(p_t0, |kb| {
                    let st_off = kb.shl_b32_imm(st, 15); // slot * 32768
                    let sk_lo = kb.add_u32(skv_base, st_off);
                    let sk_hi = kb.add_u32_imm(sk_lo, TILE_64X64_B);
                    let sv_lo = kb.add_u32_imm(sk_lo, 2 * TILE_64X64_B);
                    let sv_hi = kb.add_u32_imm(sk_lo, 3 * TILE_64X64_B);
                    fmb_cur.expect_tx_cta(kb, KV_SLOT_BYTES);
                    tmap_k
                        .load_g2s(kb, sk_lo, &[c0, kv_cur, h_kv, batch], &fmb_cur)
                        .expect("4D TMA K_lo");
                    tmap_k
                        .load_g2s(kb, sk_hi, &[c64, kv_cur, h_kv, batch], &fmb_cur)
                        .expect("4D TMA K_hi");
                    tmap_v
                        .load_g2s(kb, sv_lo, &[c0, kv_cur, h_kv, batch], &fmb_cur)
                        .expect("4D TMA V_lo");
                    tmap_v
                        .load_g2s(kb, sv_hi, &[c64, kv_cur, h_kv, batch], &fmb_cur)
                        .expect("4D TMA V_hi");
                });
                advance_ring_slot(kb, st, par, SLOTS);
            });
        },
        |kb| {
            // --- WG1 & WG2: WGMMA Online-Softmax Consumers ---
            let p_wg1 = kb.setp_eq_u32_imm(wg, 1);
            let emit_fa_consumer = |kb: &mut KernelBuilder,
                                    is_bot: bool,
                                    o_left: &SmemRegion,
                                    o_right: &SmemRegion| {
                kb.setmaxnreg_inc(168);

                let sq_lo = if is_bot {
                    kb.add_u32_imm(sq_base, Q_WG_BYTES)
                } else {
                    sq_base
                };
                let sq_hi = kb.add_u32_imm(sq_lo, TILE_64X64_B);
                let dq_lo0 = kb.gmma_smem_desc(sq_lo, SwizzleLayout::Xor128B);
                let dq_hi0 = kb.gmma_smem_desc(sq_hi, SwizzleLayout::Xor128B);

                let q_base_wg = if is_bot { q_cta64 } else { q_cta };
                let q_g = kb.add_u32(q_base_wg, gid);
                let q_row0 = kb.mad_lo_u32_imm(wgw, 16, q_g);
                let q_row1 = kb.add_u32_imm(q_row0, 8);

                // Online-softmax state for 2 thread rows (`r0`, `r1`).
                let max_lo = kb.const_f32(NEG_INIT);
                let l0 = kb.const_f32(0.0);
                let max_hi = kb.const_f32(NEG_INIT);
                let l1 = kb.const_f32(0.0);

                // Output accumulators `O_lo[32]` (cols 0..64) and `O_hi[32]` (cols 64..128).
                let mut o_lo: Vec<RegF32> = (0..32).map(|_| kb.const_f32(0.0)).collect();
                let mut o_hi: Vec<RegF32> = (0..32).map(|_| kb.const_f32(0.0)).collect();

                let kv = kb.const_u32(0);
                let st = kb.const_u32(0);
                let par = kb.const_u32(0);
                kb.while_lt_u32_step(kv, kv_limit, 64, |kb, kv_cur| {
                    let mboff = kb.shl_b32_imm(st, 3);
                    let fmb_cur = Mbarrier::from_addr(kb.add_u32(fmb_base, mboff));
                    let emb_cur = Mbarrier::from_addr(kb.add_u32(emb_base, mboff));
                    fmb_cur.wait_parity_reg(kb, par);

                    let st_off = kb.shl_b32_imm(st, 15);
                    let sk_lo = kb.add_u32(skv_base, st_off);
                    let sk_hi = kb.add_u32_imm(sk_lo, TILE_64X64_B);
                    let sv_lo = kb.add_u32_imm(sk_lo, 2 * TILE_64X64_B);
                    let sv_hi = kb.add_u32_imm(sk_lo, 3 * TILE_64X64_B);

                    // 1. QK^T via SS `wgmma.m64n64k16` (`D = 128` -> 4 steps on lo + 4 steps on hi).
                    let dk_lo0 = kb.gmma_smem_desc(sk_lo, SwizzleLayout::Xor128B);
                    let dk_hi0 = kb.gmma_smem_desc(sk_hi, SwizzleLayout::Xor128B);
                    let mut s_regs: Vec<RegF32> = (0..32).map(|_| kb.const_f32(0.0)).collect();
                    kb.wgmma_fence();
                    for sub in 0..4u32 {
                        let (dq, dk) = if sub == 0 {
                            (dq_lo0, dk_lo0)
                        } else {
                            (
                                kb.gmma_desc_add_byte_offset(dq_lo0, sub * 32),
                                kb.gmma_desc_add_byte_offset(dk_lo0, sub * 32),
                            )
                        };
                        kb.wgmma_ss_bf16_f32(&s_regs, dq, dk, sub > 0)
                            .expect("QK^T lo wgmma");
                    }
                    for sub in 0..4u32 {
                        let (dq, dk) = if sub == 0 {
                            (dq_hi0, dk_hi0)
                        } else {
                            (
                                kb.gmma_desc_add_byte_offset(dq_hi0, sub * 32),
                                kb.gmma_desc_add_byte_offset(dk_hi0, sub * 32),
                            )
                        };
                        kb.wgmma_ss_bf16_f32(&s_regs, dq, dk, true)
                            .expect("QK^T hi wgmma");
                    }
                    kb.wgmma_commit_group();
                    kb.wgmma_wait_group(0);

                    // 2. Scale by 1/sqrt(128) and apply causal `-1e20` mask (`k_col > q_row`).
                    for s in &mut s_regs {
                        *s = kb.mul_f32_imm(*s, SCALE_F32);
                    }
                    let k_base_lane = kb.add_u32(kv_cur, col_pair);
                    for nb in 0..8usize {
                        let kc0 = if nb == 0 {
                            k_base_lane
                        } else {
                            kb.add_u32_imm(k_base_lane, (nb as u32) * 8)
                        };
                        let kc1 = kb.add_u32_imm(kc0, 1);
                        let p_r0_0 = kb.setp_gt_u32(kc0, q_row0);
                        let p_r0_1 = kb.setp_gt_u32(kc1, q_row0);
                        let p_r1_0 = kb.setp_gt_u32(kc0, q_row1);
                        let p_r1_1 = kb.setp_gt_u32(kc1, q_row1);
                        s_regs[nb * 4] = kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4], p_r0_0);
                        s_regs[nb * 4 + 1] =
                            kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4 + 1], p_r0_1);
                        s_regs[nb * 4 + 2] =
                            kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4 + 2], p_r1_0);
                        s_regs[nb * 4 + 3] =
                            kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4 + 3], p_r1_1);
                    }

                    // 3. Row r0 online softmax update (`nb*4`, `nb*4+1` for `nb = 0..8`).
                    let mut tmax0 = kb.max_f32(s_regs[0], s_regs[1]);
                    for nb in 1..8usize {
                        let pm = kb.max_f32(s_regs[nb * 4], s_regs[nb * 4 + 1]);
                        tmax0 = kb.max_f32(tmax0, pm);
                    }
                    let peer = kb.shfl_bfly_f32(tmax0, 2);
                    tmax0 = kb.max_f32(tmax0, peer);
                    let peer = kb.shfl_bfly_f32(tmax0, 1);
                    tmax0 = kb.max_f32(tmax0, peer);
                    let max_lo_new = kb.max_f32(max_lo, tmax0);
                    let d_max_lo = kb.sub_f32(max_lo, max_lo_new);
                    let d_max_lo_l2 = kb.mul_f32_imm(d_max_lo, LOG2_E);
                    let alpha0 = kb.ex2_approx_ftz_f32(d_max_lo_l2);

                    let mut weights_lo = Vec::with_capacity(16);
                    for nb in 0..8usize {
                        for off in 0..2usize {
                            let diff = kb.sub_f32(s_regs[nb * 4 + off], max_lo_new);
                            let scaled = kb.mul_f32_imm(diff, LOG2_E);
                            weights_lo.push(kb.ex2_approx_ftz_f32(scaled));
                        }
                    }
                    let mut sum_lo = kb.add_f32(weights_lo[0], weights_lo[1]);
                    for i in (2..16).step_by(2) {
                        let ps = kb.add_f32(weights_lo[i], weights_lo[i + 1]);
                        sum_lo = kb.add_f32(sum_lo, ps);
                    }
                    let peer = kb.shfl_bfly_f32(sum_lo, 2);
                    sum_lo = kb.add_f32(sum_lo, peer);
                    let peer = kb.shfl_bfly_f32(sum_lo, 1);
                    sum_lo = kb.add_f32(sum_lo, peer);
                    kb.fma_f32_into(l0, l0, alpha0, sum_lo);
                    for nb in columns {
                        kb.mul_f32_into(o_lo[nb * 4], o_lo[nb * 4], alpha0);
                        kb.mul_f32_into(o_lo[nb * 4 + 1], o_lo[nb * 4 + 1], alpha0);
                        kb.mul_f32_into(o_hi[nb * 4], o_hi[nb * 4], alpha0);
                        kb.mul_f32_into(o_hi[nb * 4 + 1], o_hi[nb * 4 + 1], alpha0);
                    }

                    // 4. Row r1 online softmax update (`nb*4+2`, `nb*4+3` for `nb = 0..8`).
                    let mut tmax1 = kb.max_f32(s_regs[2], s_regs[3]);
                    for nb in 1..8usize {
                        let pm = kb.max_f32(s_regs[nb * 4 + 2], s_regs[nb * 4 + 3]);
                        tmax1 = kb.max_f32(tmax1, pm);
                    }
                    let peer = kb.shfl_bfly_f32(tmax1, 2);
                    tmax1 = kb.max_f32(tmax1, peer);
                    let peer = kb.shfl_bfly_f32(tmax1, 1);
                    tmax1 = kb.max_f32(tmax1, peer);
                    let max_hi_new = kb.max_f32(max_hi, tmax1);
                    let d_max_hi = kb.sub_f32(max_hi, max_hi_new);
                    let d_max_hi_l2 = kb.mul_f32_imm(d_max_hi, LOG2_E);
                    let alpha1 = kb.ex2_approx_ftz_f32(d_max_hi_l2);

                    let mut weights_hi = Vec::with_capacity(16);
                    for nb in 0..8usize {
                        for off in 2..4usize {
                            let diff = kb.sub_f32(s_regs[nb * 4 + off], max_hi_new);
                            let scaled = kb.mul_f32_imm(diff, LOG2_E);
                            weights_hi.push(kb.ex2_approx_ftz_f32(scaled));
                        }
                    }
                    let mut sum_hi = kb.add_f32(weights_hi[0], weights_hi[1]);
                    for i in (2..16).step_by(2) {
                        let ps = kb.add_f32(weights_hi[i], weights_hi[i + 1]);
                        sum_hi = kb.add_f32(sum_hi, ps);
                    }
                    let peer = kb.shfl_bfly_f32(sum_hi, 2);
                    sum_hi = kb.add_f32(sum_hi, peer);
                    let peer = kb.shfl_bfly_f32(sum_hi, 1);
                    sum_hi = kb.add_f32(sum_hi, peer);
                    kb.fma_f32_into(l1, l1, alpha1, sum_hi);
                    for nb in columns {
                        kb.mul_f32_into(o_lo[nb * 4 + 2], o_lo[nb * 4 + 2], alpha1);
                        kb.mul_f32_into(o_lo[nb * 4 + 3], o_lo[nb * 4 + 3], alpha1);
                        kb.mul_f32_into(o_hi[nb * 4 + 2], o_hi[nb * 4 + 2], alpha1);
                        kb.mul_f32_into(o_hi[nb * 4 + 3], o_hi[nb * 4 + 3], alpha1);
                    }

                    // 5. Pack P into 4 RS-wgmma A-quads (`k_sub = 0, 16, 32, 48`) and issue PV `wgmma`.
                    let dv_lo0 = kb.gmma_smem_desc(sv_lo, SwizzleLayout::Xor128B);
                    let dv_hi0 = kb.gmma_smem_desc(sv_hi, SwizzleLayout::Xor128B);
                    let mut p_quads: [[Reg32; 4]; 4] = [[c0; 4]; 4];
                    for (sub, quad) in p_quads.iter_mut().enumerate() {
                        let base = sub * 4;
                        let a0 = kb.cvt_rn_bf16x2_f32(weights_lo[base + 1], weights_lo[base]);
                        let a1 = kb.cvt_rn_bf16x2_f32(weights_hi[base + 1], weights_hi[base]);
                        let a2 = kb.cvt_rn_bf16x2_f32(weights_lo[base + 3], weights_lo[base + 2]);
                        let a3 = kb.cvt_rn_bf16x2_f32(weights_hi[base + 3], weights_hi[base + 2]);
                        *quad = [a0, a1, a2, a3];
                    }
                    kb.wgmma_fence();
                    for (sub, &quad) in p_quads.iter().enumerate() {
                        let row_bytes_off = (sub as u32) * 16 * 128; // +2048 B per 16 rows
                        let (dv_lo, dv_hi) = if sub == 0 {
                            (dv_lo0, dv_hi0)
                        } else {
                            (
                                kb.gmma_desc_add_byte_offset(dv_lo0, row_bytes_off),
                                kb.gmma_desc_add_byte_offset(dv_hi0, row_bytes_off),
                            )
                        };
                        kb.wgmma_rs_bf16_f32_trans_b(&o_lo, quad, dv_lo, true)
                            .expect("PV lo RS wgmma");
                        kb.wgmma_rs_bf16_f32_trans_b(&o_hi, quad, dv_hi, true)
                            .expect("PV hi RS wgmma");
                    }
                    kb.wgmma_commit_group();
                    kb.wgmma_wait_group(0);
                    emb_cur.arrive_cta(kb);

                    // Commit running maxes and advance ring slot/parity.
                    kb.assign_f32(max_lo, max_lo_new);
                    kb.assign_f32(max_hi, max_hi_new);
                    advance_ring_slot(kb, st, par, SLOTS);
                });

                // Post-loop normalization: O_norm = O * rcp(l), written via stmatrix -> TMA S2G.
                let inv_l0 = kb.rcp_approx_ftz_f32(l0);
                let inv_l1 = kb.rcp_approx_ftz_f32(l1);
                for nb in 0..8usize {
                    o_lo[nb * 4] = kb.mul_f32(o_lo[nb * 4], inv_l0);
                    o_lo[nb * 4 + 1] = kb.mul_f32(o_lo[nb * 4 + 1], inv_l0);
                    o_lo[nb * 4 + 2] = kb.mul_f32(o_lo[nb * 4 + 2], inv_l1);
                    o_lo[nb * 4 + 3] = kb.mul_f32(o_lo[nb * 4 + 3], inv_l1);
                    o_hi[nb * 4] = kb.mul_f32(o_hi[nb * 4], inv_l0);
                    o_hi[nb * 4 + 1] = kb.mul_f32(o_hi[nb * 4 + 1], inv_l0);
                    o_hi[nb * 4 + 2] = kb.mul_f32(o_hi[nb * 4 + 2], inv_l1);
                    o_hi[nb * 4 + 3] = kb.mul_f32(o_hi[nb * 4 + 3], inv_l1);
                }
                emit_stmatrix_epilogue_64x64(kb, &o_lo, o_left, wgw, lane);
                emit_stmatrix_epilogue_64x64(kb, &o_hi, o_right, wgw, lane);
            };
            kb.if_else(
                p_wg1,
                |kb| emit_fa_consumer(kb, false, &s_o0, &s_o1),
                |kb| emit_fa_consumer(kb, true, &s_o2, &s_o3),
            );
        },
    );

    // Epilogue 4D TMA S2G stores for O[b, h_q, q_cta..+128, 0..128].
    kb.bar_sync();
    kb.fence_proxy_async_shared_cta();
    kb.if_then(p_t0, |kb| {
        let so0 = kb.smem_base(&s_o0);
        let so1 = kb.smem_base(&s_o1);
        let so2 = kb.smem_base(&s_o2);
        let so3 = kb.smem_base(&s_o3);
        tmap_o
            .store_s2g(kb, &[c0, q_cta, h_q, batch], so0)
            .expect("4D TMA S2G O0");
        tmap_o
            .store_s2g(kb, &[c64, q_cta, h_q, batch], so1)
            .expect("4D TMA S2G O1");
        tmap_o
            .store_s2g(kb, &[c0, q_cta64, h_q, batch], so2)
            .expect("4D TMA S2G O2");
        tmap_o
            .store_s2g(kb, &[c64, q_cta64, h_q, batch], so3)
            .expect("4D TMA S2G O3");
        kb.cp_async_bulk_commit_group();
        kb.cp_async_bulk_wait_group(0);
    });

    kb.finish().0
}
