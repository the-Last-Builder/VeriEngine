#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Independent PTX schedule generator for comparison with structured DSL export.

use crate::sota_dsl::{advance_ring_slot, init_ring_mbarriers};
use verikernel_dsl::{ExternSmemArena, KernelBuilder, Mbarrier, MmaAcc, Reg32, RegF32, SmemAlign};

/// Choose when to issue K loads and independent value accumulations.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AttentionSchedule {
    Baseline,
    PrefetchKeys,
    StripeKeys,
    InterleaveValues,
    StripeKeysAndValues,
}

/// Emits a 3-warpgroup (`384`-thread) Blackwell `sm_120a` causal GQA FlashAttention kernel
/// (`B_r = 128, B_c = 64, D = 128`, 4D `[B, H_q, S, 128]` / `[B, H_q / 4, S, 128]` BF16):
/// - `WG0`: 4D TMA producer for `Q[128, 128]` (once) and 2-slot `(K, V)` ring (`98,304` B `.align 1024`)
/// - `WG1 & WG2`: 8-warp `ldmatrix.x4` + `mma.m16n8k16` `QK^T`, finite causal mask (`-1e20`),
///   online softmax (`max` / `ex2.approx.ftz` / `shfl.sync.bfly`), `ldmatrix.x4.trans` + `mma`
///   `P @ V`, reusing the `32 KB` `slice_q` slab for `4 x 64x64` `stmatrix` + 4D `TmaStore` epilogue.
pub(crate) fn attention_schedule(schedule: AttentionSchedule) -> String {
    const SLOTS: u32 = 2;
    const TILE_64X64_B: u32 = 8_192; // 64 x 64 bf16 = 8,192 B (Xor128B)
    const Q_CTA_BYTES: u32 = 4 * TILE_64X64_B; // 128 x 128 bf16 = 32,768 B
    const KV_SLOT_BYTES: u32 = 4 * TILE_64X64_B; // K_lo + K_hi + V_lo + V_hi = 32,768 B
    const SCALE_LOG2E: f32 = 0.127_517_43_f32; // (1 / sqrt(128)) * log2(e)
    const NEG_INIT: f32 = -1.0e30_f32;
    const CAUSAL_MASK_NEG: f32 = -1.0e20_f32;

    let mut kb = KernelBuilder::new("k_flash_attention_gqa_mma");
    kb.maxnreg(168);
    let mut dyn_arena = ExternSmemArena::declare_aligned(&mut kb, "smem_qkv", SmemAlign::B1024);
    let slice_q = dyn_arena.alloc(Q_CTA_BYTES, SmemAlign::B1024); // 32 KB (reused for 4x64x64 O)
    let slice_kv = dyn_arena.alloc(SLOTS * KV_SLOT_BYTES, SmemAlign::B1024); // 64 KB (2 slots)

    let tmap_q = kb.param_tensor_map("tmap_q");
    let tmap_k = kb.param_tensor_map("tmap_k");
    let tmap_v = kb.param_tensor_map("tmap_v");
    let tmap_o = kb.param_tensor_map("tmap_o");
    let seq_len = kb.param_u32("seq_len");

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

    let lane_low16 = kb.and_b32_imm(lane, 15);
    let lane_low8 = kb.and_b32_imm(lane, 7);
    let b4 = kb.shr_u32_imm(lane, 4);
    let lane_shr3 = kb.shr_u32_imm(lane, 3);
    let b3 = kb.and_b32_imm(lane_shr3, 1);
    let col_b4_16 = kb.shl_b32_imm(b4, 4);
    let col_b3_16 = kb.shl_b32_imm(b3, 4);
    let lane_r2 = kb.mad_lo_u32_imm(b4, 8, lane_low8);

    let h_q = kb.ctaid_x();
    let batch = kb.ctaid_y();
    let cta_z = kb.ctaid_z();
    let ncta_z = kb.nctaid_z();
    let c1 = kb.const_u32(1);
    let last_q_tile = kb.sub_u32(ncta_z, c1);
    let q_tile_idx = kb.sub_u32(last_q_tile, cta_z); // Global LPT: heavy tail Q-tiles launch first
    let h_kv = kb.shr_u32_imm(h_q, 2); // 4 adjacent CTAs share K/V in L2 (GQA ratio = 4)

    let q_cta = kb.shl_b32_imm(q_tile_idx, 7); // q_tile_idx * 128
    let q_cta128 = kb.add_u32_imm(q_cta, 128);
    let kv_limit = kb.min_u32(seq_len, q_cta128);
    let c0 = kb.const_u32(0);
    let c64 = kb.const_u32(64);

    let fmb_base = kb.smem_base(&full_mb_reg);
    let emb_base = kb.smem_base(&empty_mb_reg);
    let sq_base = slice_q.addr(&mut kb);
    let skv_base = slice_kv.addr(&mut kb);
    let p_t0 = kb.setp_eq_u32_imm(tid, 0);

    // Initialize q_mb + 2-slot KV ring mbarriers (256 consumer threads across WG1 & WG2).
    kb.if_then(p_t0, |kb| {
        q_mb.init_cta_nofence(kb, 1);
        init_ring_mbarriers(kb, fmb_base, emb_base, SLOTS);
        kb.fence_mbarrier_init_release_cluster();
    });
    kb.bar_sync();

    // Load Q[128, 128] once: Q_lo[0..128, 0..64] at [0..16384), Q_hi[0..128, 64..128] at [16384..32768).
    kb.if_then(p_t0, |kb| {
        let q_cta64 = kb.add_u32_imm(q_cta, 64);
        let sq_lo_bot = kb.add_u32_imm(sq_base, TILE_64X64_B);
        let sq_hi_top = kb.add_u32_imm(sq_base, 2 * TILE_64X64_B);
        let sq_hi_bot = kb.add_u32_imm(sq_base, 3 * TILE_64X64_B);
        q_mb.expect_tx_cta(kb, Q_CTA_BYTES);
        tmap_q
            .load_g2s(kb, sq_base, &[c0, q_cta, h_q, batch], &q_mb)
            .expect("4D TMA Q_lo_top");
        tmap_q
            .load_g2s(kb, sq_lo_bot, &[c0, q_cta64, h_q, batch], &q_mb)
            .expect("4D TMA Q_lo_bot");
        tmap_q
            .load_g2s(kb, sq_hi_top, &[c64, q_cta, h_q, batch], &q_mb)
            .expect("4D TMA Q_hi_top");
        tmap_q
            .load_g2s(kb, sq_hi_bot, &[c64, q_cta64, h_q, batch], &q_mb)
            .expect("4D TMA Q_hi_bot");
    });
    q_mb.wait_parity(&mut kb, 0);

    // Pre-allocate 32 packed bf16x2 epilogue registers before `if_else(p_wg0)` (initialized from
    // `0.0` so both arms carry `pack2` metadata), while keeping online-softmax `(m, l, o)` and
    // `rcp(l)` normalization strictly inside the consumer arm so `l > 0` is provable for Numerics.
    let wg_idx = kb.shr_u32_imm(wg, 1);
    let z0 = kb.const_f32(0.0);
    let o_pk_lo: Vec<Reg32> = (0..16).map(|_| kb.cvt_rn_bf16x2_f32(z0, z0)).collect();
    let o_pk_hi: Vec<Reg32> = (0..16).map(|_| kb.cvt_rn_bf16x2_f32(z0, z0)).collect();

    let p_wg0 = kb.setp_eq_u32_imm(wg, 0);
    kb.if_else(
        p_wg0,
        |kb| {
            // --- WG0: 4D TMA Producer for 2-slot K/V ring ---
            let kv = kb.const_u32(0);
            let st = kb.const_u32(0);
            let par = kb.const_u32(1);
            kb.while_lt_u32_step(kv, kv_limit, 64, |kb, kv_cur| {
                let mboff = kb.shl_b32_imm(st, 3);
                let fmb_cur = Mbarrier::from_addr(kb.add_u32(fmb_base, mboff));
                let emb_cur = Mbarrier::from_addr(kb.add_u32(emb_base, mboff));
                emb_cur.wait_parity_reg(kb, par);
                kb.if_then(p_t0, |kb| {
                    let st_off = kb.shl_b32_imm(st, 15); // slot * 32,768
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
            // --- WG1 & WG2: 8-Warp Tensor-Core MMA Online-Softmax Consumers ---
            let sq_lo = sq_base;
            let sq_hi = kb.add_u32_imm(sq_base, 2 * TILE_64X64_B);

            // Q SMEM row/swizzle offset across unified 128-row Q_lo / Q_hi slabs (Xor128B, stride = 128 B).
            let q_wg_row0 = kb.shl_b32_imm(wg_idx, 6); // (wg >> 1) * 64 -> 0 (WG1) or 64 (WG2)
            let q_warp_row0 = kb.mad_lo_u32_imm(wgw, 16, q_wg_row0);
            let q_row_in_box = kb.add_u32(q_warp_row0, lane_low16);
            let q_row_off = kb.mul_lo_u32_imm(q_row_in_box, 128);
            let q_lane_off = kb.add_u32(q_row_off, col_b4_16);
            let q_swz_bits = kb.and_b32_imm(lane_low16, 7);
            let q_swz = kb.shl_b32_imm(q_swz_bits, 4);
            let sq_lo_lane = kb.add_u32(sq_lo, q_lane_off);
            let sq_hi_lane = kb.add_u32(sq_hi, q_lane_off);

            let k_row_off0 = kb.mul_lo_u32_imm(lane_r2, 128);
            let k_lane_off = kb.add_u32(k_row_off0, col_b3_16);
            let k_swz_bits = kb.and_b32_imm(lane_low8, 7);
            let k_swz = kb.shl_b32_imm(k_swz_bits, 4);

            let v_row_off0 = kb.mul_lo_u32_imm(lane_low16, 128);
            let v_lane_off0 = kb.add_u32(v_row_off0, col_b4_16);
            let v_swz = q_swz; // (lane_low16 + sub * 16) & 7 == lane_low16 & 7

            let q_cta_warp = kb.add_u32(q_cta, q_warp_row0);
            let q_row0 = kb.add_u32(q_cta_warp, gid);
            let q_row1 = kb.add_u32_imm(q_row0, 8);

            let max_lo = kb.const_f32(NEG_INIT);
            let l0 = kb.const_f32(0.0);
            let max_hi = kb.const_f32(NEG_INIT);
            let l1 = kb.const_f32(0.0);
            let mut o_lo_acc: Vec<MmaAcc> = (0..8).map(|_| MmaAcc::zero(kb)).collect();
            let mut o_hi_acc: Vec<MmaAcc> = (0..8).map(|_| MmaAcc::zero(kb)).collect();

            // Preload all 8 Q `ldmatrix.x4` fragments (`32` regs) once before the KV loop.
            let mut q_frags = [[c0; 4]; 8];
            for (half, sq_half_lane) in [sq_lo_lane, sq_hi_lane].into_iter().enumerate() {
                for sub in 0..4u32 {
                    let q_unswz = if sub == 0 {
                        sq_half_lane
                    } else {
                        kb.add_u32_imm(sq_half_lane, sub * 32)
                    };
                    let q_addr = kb.xor_b32(q_unswz, q_swz);
                    q_frags[half * 4 + (sub as usize)] = kb.ldmatrix_x4_b16(q_addr);
                }
            }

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

                // 1. QK^T via register-resident Q + hoisted K `ldmatrix.x4` + `mma.m16n8k16`.
                let mut s_acc: Vec<MmaAcc> = (0..8).map(|_| MmaAcc::zero(kb)).collect();
                // Visit independent K column pairs in groups of one or two loads.
                let stripe_kv = schedule == AttentionSchedule::StripeKeysAndValues;
                let group = if stripe_kv || schedule == AttentionSchedule::PrefetchKeys {
                    2
                } else {
                    1
                };
                let columns = if stripe_kv || schedule == AttentionSchedule::StripeKeys {
                    [0, 2, 1, 3]
                } else {
                    [0, 1, 2, 3]
                };
                for (half, sk_half) in [sk_lo, sk_hi].into_iter().enumerate() {
                    let sk_half_lane = kb.add_u32(sk_half, k_lane_off);
                    for sub in 0..4u32 {
                        let qf = q_frags[half * 4 + (sub as usize)];
                        for pairs in columns.chunks(group) {
                            let mut keys = [[c0; 4]; 2];
                            for (&pair, kf) in pairs.iter().zip(&mut keys) {
                                let delta = (pair as u32) * 2048 + sub * 32;
                                let k_unswz = if delta == 0 {
                                    sk_half_lane
                                } else {
                                    kb.add_u32_imm(sk_half_lane, delta)
                                };
                                let k_addr = kb.xor_b32(k_unswz, k_swz);
                                *kf = kb.ldmatrix_x4_b16(k_addr);
                            }
                            for (&pair, kf) in pairs.iter().zip(keys) {
                                let col = pair * 2;
                                s_acc[col].mma_bf16(kb, qf, [kf[0], kf[1]]);
                                s_acc[col + 1].mma_bf16(kb, qf, [kf[2], kf[3]]);
                            }
                        }
                    }
                }

                // 2. Scale by `(1/sqrt(128)) * log2(e)` and skip causal mask on strictly interior KV tiles.
                let mut s_regs: Vec<RegF32> = Vec::with_capacity(32);
                for tile in &s_acc {
                    for r in tile.regs() {
                        s_regs.push(kb.mul_f32_imm(r, SCALE_LOG2E));
                    }
                }
                let p_need_mask = kb.setp_ge_u32(kv_cur, q_cta);
                kb.if_then(p_need_mask, |kb| {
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
                        let masked_00 = kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4], p_r0_0);
                        let masked_01 =
                            kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4 + 1], p_r0_1);
                        let masked_10 =
                            kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4 + 2], p_r1_0);
                        let masked_11 =
                            kb.selp_f32_imm(CAUSAL_MASK_NEG, s_regs[nb * 4 + 3], p_r1_1);
                        kb.assign_f32(s_regs[nb * 4], masked_00);
                        kb.assign_f32(s_regs[nb * 4 + 1], masked_01);
                        kb.assign_f32(s_regs[nb * 4 + 2], masked_10);
                        kb.assign_f32(s_regs[nb * 4 + 3], masked_11);
                    }
                });

                // 3. Row r0 online softmax update (already in base-2 domain).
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
                let alpha0 = kb.ex2_approx_ftz_f32(d_max_lo);

                let mut weights_lo = Vec::with_capacity(16);
                for nb in 0..8usize {
                    for off in 0..2usize {
                        let diff = kb.sub_f32(s_regs[nb * 4 + off], max_lo_new);
                        weights_lo.push(kb.ex2_approx_ftz_f32(diff));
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

                // 4. Row r1 online softmax update (already in base-2 domain).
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
                let alpha1 = kb.ex2_approx_ftz_f32(d_max_hi);

                let mut weights_hi = Vec::with_capacity(16);
                for nb in 0..8usize {
                    for off in 2..4usize {
                        let diff = kb.sub_f32(s_regs[nb * 4 + off], max_hi_new);
                        weights_hi.push(kb.ex2_approx_ftz_f32(diff));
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

                // Interleaved PV rescales each accumulator immediately before its first use.
                let interleave = stripe_kv || schedule == AttentionSchedule::InterleaveValues;
                let order = if interleave {
                    [(0, 0), (1, 0), (0, 1), (1, 1)]
                } else {
                    for tile in o_lo_acc.iter_mut().chain(&mut o_hi_acc) {
                        tile.scale_in_place_f32(kb, alpha0, alpha1);
                    }
                    [(0, 0), (0, 1), (1, 0), (1, 1)]
                };

                // 5. Pack P into 4 `m16n8k16` A-quads and issue hoisted `ldmatrix.x4.trans` + `mma` PV.
                let mut p_quads: [[Reg32; 4]; 4] = [[c0; 4]; 4];
                for (sub, quad) in p_quads.iter_mut().enumerate() {
                    let base = sub * 4;
                    let a0 = kb.cvt_rn_bf16x2_f32(weights_lo[base + 1], weights_lo[base]);
                    let a1 = kb.cvt_rn_bf16x2_f32(weights_hi[base + 1], weights_hi[base]);
                    let a2 = kb.cvt_rn_bf16x2_f32(weights_lo[base + 3], weights_lo[base + 2]);
                    let a3 = kb.cvt_rn_bf16x2_f32(weights_hi[base + 3], weights_hi[base + 2]);
                    *quad = [a0, a1, a2, a3];
                }
                let sv_lo_lane0 = kb.add_u32(sv_lo, v_lane_off0);
                let sv_hi_lane0 = kb.add_u32(sv_hi, v_lane_off0);
                let value_columns = if stripe_kv { columns } else { [0, 1, 2, 3] };
                for (sub, &quad) in p_quads.iter().enumerate() {
                    for dpair in value_columns {
                        let delta = (sub as u32) * 2048 + (dpair as u32) * 32;
                        let vlo_unswz = if delta == 0 {
                            sv_lo_lane0
                        } else {
                            kb.add_u32_imm(sv_lo_lane0, delta)
                        };
                        let vhi_unswz = if delta == 0 {
                            sv_hi_lane0
                        } else {
                            kb.add_u32_imm(sv_hi_lane0, delta)
                        };
                        let vlo_addr = kb.xor_b32(vlo_unswz, v_swz);
                        let vlf = kb.ldmatrix_x4_trans_b16(vlo_addr);
                        let vhi_addr = kb.xor_b32(vhi_unswz, v_swz);
                        let vhf = kb.ldmatrix_x4_trans_b16(vhi_addr);
                        let acc = [&mut o_lo_acc, &mut o_hi_acc];
                        let values = [vlf, vhf];
                        for (half, col) in order {
                            let tile = &mut acc[half][dpair * 2 + col];
                            if interleave && sub == 0 {
                                tile.scale_in_place_f32(kb, alpha0, alpha1);
                            }
                            let v = values[half];
                            tile.mma_bf16(kb, quad, [v[col * 2], v[col * 2 + 1]]);
                        }
                    }
                }
                emb_cur.arrive_cta(kb);

                kb.assign_f32(max_lo, max_lo_new);
                kb.assign_f32(max_hi, max_hi_new);
                advance_ring_slot(kb, st, par, SLOTS);
            });

            // Normalize O = O * rcp(l) and pack to bf16x2 strictly inside consumer (`l > 0`).
            let inv_l0 = kb.rcp_approx_ftz_f32(l0);
            let inv_l1 = kb.rcp_approx_ftz_f32(l1);
            for (idx, tile) in o_lo_acc.iter().enumerate() {
                let r = tile.regs();
                let n0 = kb.mul_f32(r[0], inv_l0);
                let n1 = kb.mul_f32(r[1], inv_l0);
                let n2 = kb.mul_f32(r[2], inv_l1);
                let n3 = kb.mul_f32(r[3], inv_l1);
                let pk0 = kb.cvt_rn_bf16x2_f32(n1, n0);
                let pk1 = kb.cvt_rn_bf16x2_f32(n3, n2);
                kb.assign_u32(o_pk_lo[idx * 2], pk0);
                kb.assign_u32(o_pk_lo[idx * 2 + 1], pk1);
            }
            for (idx, tile) in o_hi_acc.iter().enumerate() {
                let r = tile.regs();
                let n0 = kb.mul_f32(r[0], inv_l0);
                let n1 = kb.mul_f32(r[1], inv_l0);
                let n2 = kb.mul_f32(r[2], inv_l1);
                let n3 = kb.mul_f32(r[3], inv_l1);
                let pk0 = kb.cvt_rn_bf16x2_f32(n1, n0);
                let pk1 = kb.cvt_rn_bf16x2_f32(n3, n2);
                kb.assign_u32(o_pk_hi[idx * 2], pk0);
                kb.assign_u32(o_pk_hi[idx * 2 + 1], pk1);
            }
        },
    );

    // CTA barrier clears Q/KV loop SMEM writes before reusing `slice_q` (32 KB) for 4 x 64x64 O.
    kb.bar_sync();

    let p_not_wg0 = kb.setp_ne_u32_imm(wg, 0);
    kb.if_then(p_not_wg0, |kb| {
        let lr8 = kb.and_b32_imm(lane, 7);
        let lm = kb.shr_u32_imm(lane, 3);
        let lmr = kb.and_b32_imm(lm, 1);
        let lmc = kb.shr_u32_imm(lm, 1);
        let riw = kb.mad_lo_u32_imm(lmr, 8, lr8);
        let cbyte = kb.mul_lo_u32_imm(lmc, 16);
        let wg_row0 = kb.shl_b32_imm(wg_idx, 7); // wg_idx * 128 rows
        let warp_row0 = kb.mad_lo_u32_imm(wgw, 16, wg_row0);
        let flat_row_lo = kb.add_u32(warp_row0, riw); // [0..63] (WG1) or [128..191] (WG2)
        let flat_row_hi = kb.add_u32_imm(flat_row_lo, 64); // [64..127] (WG1) or [192..255] (WG2)

        for (flat_row, pks) in [(flat_row_lo, &o_pk_lo), (flat_row_hi, &o_pk_hi)] {
            let rbyte = kb.mul_lo_u32_imm(flat_row, 128);
            let lane_off = kb.add_u32(rbyte, cbyte);
            let st_base = kb.add_u32(sq_base, lane_off);
            let swzb = kb.and_b32_imm(flat_row, 7);
            let swz = kb.shl_b32_imm(swzb, 4);
            for strip in 0..4usize {
                let pk = [
                    pks[strip * 4],
                    pks[strip * 4 + 1],
                    pks[strip * 4 + 2],
                    pks[strip * 4 + 3],
                ];
                let unswz = if strip == 0 {
                    st_base
                } else {
                    kb.add_u32_imm(st_base, (strip as u32) * 32)
                };
                let addr = kb.xor_b32(unswz, swz);
                kb.stmatrix_x4_b16(addr, pk, false);
            }
        }
    });

    kb.bar_sync();
    kb.fence_proxy_async_shared_cta();
    kb.if_then(p_t0, |kb| {
        let q_cta64 = kb.add_u32_imm(q_cta, 64);
        let so1 = kb.add_u32_imm(sq_base, TILE_64X64_B);
        let so2 = kb.add_u32_imm(sq_base, 2 * TILE_64X64_B);
        let so3 = kb.add_u32_imm(sq_base, 3 * TILE_64X64_B);
        tmap_o
            .store_s2g(kb, &[c0, q_cta, h_q, batch], sq_base)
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
