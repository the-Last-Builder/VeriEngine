//! Blackwell (`TcBackend::MmaSync`) opaque phase-local invariant sub-predicates
//! for global lockstep, Stage-1 fragments/accumulators, and Stage-2 fragments/tiles.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_pc::*;
use super::cta_pat_sound::*;
use super::error_s1::*;
use super::plan_types::*;
use verikernel_model::fragments::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Global Blackwell tracking: Q ready during loop, Readable KV slot empty-barrier
/// `observed`, and warp effective-iteration sync.
#[verifier::opaque]
pub open spec fn mma_global_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    let geo = ctx.geo();
    let pcs = ctx.plan.pcs;
    &&& ((exists|t: int|
        0 <= t < 128 && pcs.loop_hdr_pc as nat <= (#[trigger] st.threads[t]).pc && st.threads[t].pc
            <= pcs.epi_bar0_pc as nat) ==> g.q_phase is Ready)
    &&& (forall|si: nat|
        si < geo.stages && (#[trigger] g.slots[si as int]) is Readable ==> {
            let em = ctx.empty_bar_addr(si);
            st.barriers.dom().contains(em) && st.barriers[em].observed
        })
    &&& (forall|k: (int, nat)| #[trigger]
        st.barrier_phase_vclock.dom().contains(k) ==> st.barrier_phase_vclock[k].len() == 128)
    &&& ((exists|t: int| 0 <= t < 128 && (#[trigger] st.threads[t]).pc > pcs.bar0_pc as nat)
        ==> st.threads[0].pc > (pcs.bar0_pc - 2) as nat)
    &&& (forall|gw: int, lane: int|
        0 <= gw < 4 && 0 <= lane < 32 ==> mma_effective_iter(
            pcs,
            g.th[32 * gw + lane].iter,
            (#[trigger] st.threads[32 * gw + lane]).pc,
        ) == mma_effective_iter(pcs, g.th[32 * gw].iter, st.threads[32 * gw].pc))
}

/// Per-cell Stage-1 loaded Q A-fragment (`a4 = lsc[0..4]`) exact BF16 + Cut match.
pub open spec fn mma_s1_afrag_cell(
    ctx: TcCtaCtx,
    st: CtaState,
    t: int,
    dh: int,
    ks: int,
    ia: int,
    ha: int,
) -> bool {
    let th = st.threads[t];
    let lsc = ctx.plan.lp.lsc@;
    let gw = ctx.t_gwarp(t);
    let lane = ctx.t_lane(t);
    let (r_loc, k_loc) = a_coord(lane, ia, ha);
    let qh = ctx.q_half(ctx.q_cta_row0() + 16 * gw + r_loc, 64 * dh + 16 * ks + k_loc);
    &&& spec_current_r(th, lsc[ia]) matches Ok(w) && 0 <= w <= u32::MAX && bf16_half(w as u32, ha)
        == qh
    &&& st.packed_regs[t].get((lsc[ia].id, ha)) == Some(Cut::point(Storage::Bf16.decode(qh as int)))
}

/// Per-thread Stage-1 loaded Q A-fragment (`a4 = lsc[0..4]`) exact BF16 + Cut match.
#[verifier::opaque]
pub open spec fn mma_s1_afrag_ok(ctx: TcCtaCtx, st: CtaState, t: int, dh: int, ks: int) -> bool {
    forall|ia: int, ha: int|
        0 <= ia < 4 && 0 <= ha < 2 ==> #[trigger] mma_s1_afrag_cell(ctx, st, t, dh, ks, ia, ha)
}

/// Per-thread Stage-1 loaded K B-fragment (`b4 = lsc[4..8]`) for `half_k in {0, 1}`.
pub open spec fn mma_s1_bfrag_cell(
    ctx: TcCtaCtx,
    st: CtaState,
    iter: nat,
    t: int,
    dh: int,
    ks: int,
    half_k: int,
    ib: int,
    bh: int,
    hb: int,
) -> bool {
    let th = st.threads[t];
    let lsc = ctx.plan.lp.lsc@;
    let (k_loc, c_loc) = b_coord(ctx.t_lane(t), ib, hb);
    let reg_idx = 4 + 2 * ib + bh;
    let kh = ctx.k_half(
        (iter as int) * 32 + 16 * half_k + 8 * bh + c_loc,
        64 * dh + 16 * ks + k_loc,
    );
    &&& spec_current_r(th, lsc[reg_idx]) matches Ok(w) && 0 <= w <= u32::MAX && bf16_half(
        w as u32,
        hb,
    ) == kh
    &&& st.packed_regs[t].get((lsc[reg_idx].id, hb)) == Some(
        Cut::point(Storage::Bf16.decode(kh as int)),
    )
}

#[verifier::opaque]
pub open spec fn mma_s1_bfrag_ok(
    ctx: TcCtaCtx,
    st: CtaState,
    iter: nat,
    t: int,
    dh: int,
    ks: int,
    half_k: int,
) -> bool {
    forall|ib: int, bh: int, hb: int|
        0 <= ib < 2 && 0 <= bh < 2 && 0 <= hb < 2 ==> #[trigger] mma_s1_bfrag_cell(
            ctx,
            st,
            iter,
            t,
            dh,
            ks,
            half_k,
            ib,
            bh,
            hb,
        )
}

/// Per-thread Stage-1 intermediate local invariant (`stage1_pc <= pc <= after_s1_pc`).
#[verifier::opaque]
pub open spec fn mma_th_s1_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    let lsc = lp.lsc@;
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let dh_n = geo.d_halves as int;
    let pc = th.pc as int;
    let gw = ctx.t_gwarp(t);
    let lane = ctx.t_lane(t);
    let cs = tc_c_slot(geo.stages as nat, gt.iter);
    let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
    &&& (pc < s1_pc + 16 ==> forall|si: int|
        0 <= si < pc - s1_pc ==> {
            let sr = #[trigger] lp.s_regs@[si];
            spec_current_f(th, sr) == Ok(0) && ideal_reg(th, iv, sr) == Some(Cut::point(0real))
        })
    &&& (pc >= s1_pc + 16 ==> forall|si: int|
        0 <= si < 16 ==> {
            let sr = #[trigger] lp.s_regs@[si];
            let nd = mma_s1_si_done(s1_pc, dh_n, pc, si);
            let row = tc_o_row(ctx, t, si);
            let j = (gt.iter as int) * 32 + tc_s_col(ctx, t, si);
            let ch = gt.s1_dots[si];
            &&& s1_chain_valid(ctx.l.target_arch, geo.feat_dim, ch, nd)
            &&& (forall|d: int|
                0 <= d < (16 * nd) as int ==> ch.q[d] == ctx.q_half(row, d) && ch.k[d]
                    == ctx.k_half(j, d))
            &&& spec_current_f(th, sr) == Ok(ch.words[nd as int] as int)
            &&& ideal_reg(th, iv, sr) == Some(quantity::sum_cuts(16 * nd, s1_prod_cut(ch.q, ch.k)))
        })
    &&& (dh_n == 2 && pc > s1_pc + 123 ==> spec_current_r(th, lsc[8]) == Ok(ctx.q_tile_addr(0, 1)))
    &&& (dh_n == 2 && pc > s1_pc + 124 ==> spec_current_r(th, lsc[9]) == Ok(ctx.k_slot_addr(cs, 1)))
    &&& (pc >= s1_pc + 16 && pc < ctx.plan.pcs.after_s1_pc as int && !(dh_n == 2 && (pc == s1_pc
        + 123 || pc == s1_pc + 124)) ==> {
        let dh = if pc < s1_pc + 123 {
            0
        } else {
            1
        };
        let ks = mma_s1_ks_of(mma_s1_ks_base(s1_pc, dh), pc);
        let q_swz = mma_s1_q_swz_pc(s1_pc, dh, ks);
        let bp0 = mma_s1_bp0_pc(s1_pc, dh, ks);
        let bp1 = mma_s1_bp1_pc(s1_pc, dh, ks);
        let col_v = 32 * ks + (lane / 16) * 16;
        let q_h_v = ctx.q_tile_addr(0, dh);
        let k_h_v = ctx.k_slot_addr(cs, dh);
        &&& (ks > 0 && pc >= q_swz ==> spec_current_r(th, lsc[11]) == Ok(col_v))
        &&& (q_swz <= pc <= q_swz + 6 ==> swz_step_ok(
            th,
            lsc[12],
            lsc[4],
            lsc[5],
            q_h_v,
            16 * gw + (lane % 16),
            col_v,
            pc - q_swz,
        ))
        &&& (pc > q_swz + 6 ==> mma_s1_afrag_ok(ctx, st, t, dh, ks))
        &&& (bp0 <= pc <= bp0 + 6 ==> swz_step_ok(
            th,
            lsc[12],
            lsc[4],
            lsc[5],
            k_h_v,
            lane % 16,
            col_v,
            pc - bp0,
        ))
        &&& (bp0 + 7 <= pc <= bp0 + 8 ==> mma_s1_bfrag_ok(ctx, st, gt.iter, t, dh, ks, 0))
        &&& (pc > bp1 ==> spec_current_r(th, lsc[10]) == Ok((lane % 16) + 16))
        &&& (bp1 + 1 <= pc <= bp1 + 7 ==> swz_step_ok(
            th,
            lsc[12],
            lsc[4],
            lsc[5],
            k_h_v,
            (lane % 16) + 16,
            col_v,
            pc - (bp1 + 1),
        ))
        &&& (bp1 + 8 <= pc <= bp1 + 9 ==> mma_s1_bfrag_ok(ctx, st, gt.iter, t, dh, ks, 1))
    })
}

/// Per-thread Stage-2 loaded V B-fragment (`vb4 = lsc[8..12]`, `trans: true`).
pub open spec fn mma_s2_vfrag_cell(
    ctx: TcCtaCtx,
    st: CtaState,
    iter: nat,
    t: int,
    dh: int,
    k_blk: int,
    dp: int,
    ib: int,
    panel: int,
    hb: int,
) -> bool {
    let th = st.threads[t];
    let lsc = ctx.plan.lp.lsc@;
    let (k_loc, c_loc) = b_coord(ctx.t_lane(t), ib, hb);
    let reg_idx = 8 + 2 * panel + ib;
    let vh = ctx.v_half(
        (iter as int) * 32 + 16 * k_blk + k_loc,
        64 * dh + 16 * dp + 8 * panel + c_loc,
    );
    &&& spec_current_r(th, lsc[reg_idx]) matches Ok(w) && 0 <= w <= u32::MAX && bf16_half(
        w as u32,
        hb,
    ) == vh
    &&& st.packed_regs[t].get((lsc[reg_idx].id, hb)) == Some(
        Cut::point(Storage::Bf16.decode(vh as int)),
    )
}

#[verifier::opaque]
pub open spec fn mma_s2_vfrag_ok(
    ctx: TcCtaCtx,
    st: CtaState,
    iter: nat,
    t: int,
    dh: int,
    k_blk: int,
    dp: int,
) -> bool {
    forall|ib: int, panel: int, hb: int|
        0 <= ib < 2 && 0 <= panel < 2 && 0 <= hb < 2 ==> #[trigger] mma_s2_vfrag_cell(
            ctx,
            st,
            iter,
            t,
            dh,
            k_blk,
            dp,
            ib,
            panel,
            hb,
        )
}

/// Stage-2 entry and running accumulator/weight consistency for thread `t`.
#[verifier::opaque]
pub open spec fn mma_s2_entry_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let pcs = ctx.plan.pcs;
    let s2_pc = pcs.stage2_pc as int;
    let o_len = geo.o_reg_count() as int;
    let cs = tc_c_slot(geo.stages as nat, gt.iter);
    let iv = IdealValues { regs: st.ideal_regs[t], words: st.global_ideal };
    &&& match g.slots[cs as int] {
        TcSlotPhase::Readable { iter: sit, arrived, .. } => sit == gt.iter && !arrived[t],
        _ => false,
    }
    &&& (forall|oi: int|
        0 <= oi < o_len ==> {
            let r0: int = if (oi % 4) < 2 {
                0
            } else {
                2
            };
            let nd = mma_s2_oi_done(s2_pc, th.pc as int, oi);
            let row = tc_o_row(ctx, t, oi);
            let col = tc_o_col(ctx, t, oi);
            let rv = ctx.row_vecs(row, col, g.row_scores[row - ctx.q_cta_row0()]);
            let tile = #[trigger] gt.o_tile[oi];
            &&& tile.m_new == gt.o_tile[r0].m_new
            &&& tile.m_new_ideal == gt.o_tile[r0].m_new_ideal
            &&& tile.mass_next == gt.o_tile[r0].mass_next
            &&& tile.p_bf16 == gt.o_tile[r0].p_bf16
            &&& spec_current_f(th, regs.o_regs@[oi]) == Ok(tile.num_words[nd as int] as int)
            &&& ideal_reg(th, iv, regs.o_regs@[oi]) == Some(
                rv.samples().fold(0, tile.lo + 16 * (nd as int), tile.m_new_ideal).numerator,
            )
            &&& (row < ((gt.iter + 1) * 32) as int ==> (gt.o_acc[oi].mass_ge_one
                && Storage::F32.decode(gt.o_acc[oi].m_word) == Storage::F32.decode(tile.m_new))
                || exists|j: int|
                tile.lo <= j < tile.hi && #[trigger] rv.base.active[j] && Storage::F32.decode(
                    rv.base.scores[j],
                ) == Storage::F32.decode(tile.m_new))
        })
    &&& (forall|si: int|
        0 <= si < 16 ==> {
            let r0: int = if (si % 4) < 2 {
                0
            } else {
                2
            };
            #[trigger] gt.p_bf16[si] == gt.o_tile[r0].p_bf16[tc_s_col(ctx, t, si)]
        })
    &&& (forall|k: int|
        0 <= k < 4 ==> {
            (pcs.stage2_pc as nat <= (#[trigger] st.threads[4 * (t / 4) + k]).pc && st.threads[4 * (
            t / 4) + k].pc <= pcs.arrive_ce_pc as nat && g.th[4 * (t / 4) + k].iter == gt.iter)
                ==> g.th[4 * (t / 4) + k].o_tile[0].p_bf16 == gt.o_tile[0].p_bf16 && g.th[4 * (t
                / 4) + k].o_tile[2].p_bf16 == gt.o_tile[2].p_bf16 && g.th[4 * (t / 4)
                + k].o_tile[0].m_new_ideal == gt.o_tile[0].m_new_ideal && g.th[4 * (t / 4)
                + k].o_tile[2].m_new_ideal == gt.o_tile[2].m_new_ideal
        })
}

/// Per-thread Stage-2 intermediate local invariant (`stage2_pc <= pc <= arrive_ce_pc`).
#[verifier::opaque]
pub open spec fn mma_th_s2_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    let th = st.threads[t];
    let gt = g.th[t];
    let geo = ctx.geo();
    let lsc = ctx.plan.lp.lsc@;
    let s2_pc = ctx.plan.pcs.stage2_pc as int;
    let dh_n = geo.d_halves as int;
    let pc = th.pc as int;
    let lane = ctx.t_lane(t);
    let cs = tc_c_slot(geo.stages as nat, gt.iter);
    &&& mma_s2_entry_ok(ctx, st, g, t)
    &&& (dh_n == 2 && pc > s2_pc + 79 ==> spec_current_r(th, lsc[12]) == Ok(ctx.v_slot_addr(cs, 1)))
    &&& (pc < ctx.plan.pcs.arrive_ce_pc as int && !(dh_n == 2 && pc == s2_pc + 79) ==> {
        let dh = if pc < s2_pc + 79 {
            0
        } else {
            1
        };
        let h_base = if dh == 0 {
            s2_pc
        } else {
            s2_pc + 80
        };
        let k_blk = if pc < h_base + 39 {
            0
        } else {
            1
        };
        let kblk_pc = mma_s2_kblk_pc(s2_pc, dh, k_blk);
        let dp_base = mma_s2_dp_base(s2_pc, dh, k_blk);
        &&& (k_blk == 1 && pc > kblk_pc ==> spec_current_r(th, lsc[13]) == Ok((lane % 16) + 16))
        &&& (pc >= dp_base ==> {
            let dp = mma_s2_dp_of(dp_base, pc);
            let swz_pc = mma_s2_swz_pc(s2_pc, dh, k_blk, dp);
            let col_v = 32 * dp + (lane / 16) * 16;
            let row_v = 16 * k_blk + (lane % 16);
            let v_h_v = ctx.v_slot_addr(cs, dh);
            &&& (dp > 0 && swz_pc <= pc < swz_pc + 7 ==> spec_current_r(th, lsc[11]) == Ok(col_v))
            &&& (swz_pc <= pc <= swz_pc + 6 ==> swz_step_ok(
                th,
                lsc[8],
                lsc[9],
                lsc[10],
                v_h_v,
                row_v,
                col_v,
                pc - swz_pc,
            ))
            &&& (swz_pc + 7 <= pc <= swz_pc + 8 ==> mma_s2_vfrag_ok(
                ctx,
                st,
                gt.iter,
                t,
                dh,
                k_blk,
                dp,
            ))
        })
    })
}

} // verus!
