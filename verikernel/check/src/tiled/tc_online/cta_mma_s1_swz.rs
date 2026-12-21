//! Blackwell (`TcBackend::MmaSync`) Stage-1 `SwzQ` and `SwzK` single-thread
//! address-swizzle steps (isolated from `ZeroS` / `Add*` for fast Z3 solving).
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_frame::*;
use super::cta_mma_inv::*;
use super::cta_mma_pc::*;
use super::cta_mma_plan::*;
use super::cta_mma_plan_s1::*;
use super::cta_pat_sound::*;
use super::cta_sym_aux::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Isolated `mma_th_s1_inv(ctx, post, g, t)` update after one `SwzQ`/`SwzK` step.
proof fn lemma_s1_swz_local_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
    swz_info: (int, int, int),  // (swz_pc, base_v, row_v)
)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_inv_shapes(ctx, pre, g),
        0 <= t < 128 && pre.threads.len() == 128 && pre.ideal_regs.len() == 128
            && pre.packed_regs.len() == 128 && g.th.len() == 128,
        mma_in_s1(ctx.plan.pcs, pre.threads[t].pc),
        mma_th_s1_inv(ctx, pre, g, t),
        post.threads.len() == 128 && post.ideal_regs.len() == 128 && post.packed_regs.len() == 128,
        post.threads[t].pc == pre.threads[t].pc + 1,
        spec_same_register_shape(pre.threads[t], post.threads[t]),
        post.threads[t].f == pre.threads[t].f && post.ideal_regs[t] == pre.ideal_regs[t]
            && post.global_ideal == pre.global_ideal,
        ({
            let lsc = ctx.plan.lp.lsc@;
            let pc = pre.threads[t].pc as int;
            let s1_pc = ctx.plan.pcs.stage1_pc as int;
            let dh_n = ctx.geo().d_halves as int;
            let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
            let gw = ctx.t_gwarp(t);
            let lane = ctx.t_lane(t);
            let k = mma_classify_s1(s1_pc, dh_n, pc);
            &&& (k is SwzQ || k is SwzK)
            &&& match k {
                MmaS1Kind::SwzQ { dh, ks, .. } => swz_info == (
                    mma_s1_q_swz_pc(s1_pc, dh, ks),
                    ctx.q_tile_addr(0, dh),
                    16 * gw + (lane % 16),
                ),
                MmaS1Kind::SwzK { dh, ks, half_k, .. } => swz_info == (
                    if half_k == 0 {
                        mma_s1_bp0_pc(s1_pc, dh, ks)
                    } else {
                        mma_s1_bp1_pc(s1_pc, dh, ks) + 1
                    },
                    ctx.k_slot_addr(cs, dh),
                    16 * half_k + (lane % 16),
                ),
                _ => false,
            }
            &&& {
                let dh = if pc < s1_pc + 123 {
                    0
                } else {
                    1
                };
                let ks = mma_s1_ks_of(mma_s1_ks_base(s1_pc, dh), pc);
                swz_step_ok(
                    post.threads[t],
                    lsc[12],
                    lsc[4],
                    lsc[5],
                    swz_info.1,
                    swz_info.2,
                    32 * ks + (lane / 16) * 16,
                    pc + 1 - swz_info.0,
                )
            }
            &&& (forall|id: int|
                0 <= id < pre.threads[t].r.len() && id != lsc[12].id && id != lsc[4].id && id
                    != lsc[5].id ==> post.threads[t].r[id] == pre.threads[t].r[id])
            &&& (forall|p: (u32, int)|
                p.0 != lsc[12].id && p.0 != lsc[4].id && p.0 != lsc[5].id
                    ==> #[trigger] post.packed_regs[t].get(p) == pre.packed_regs[t].get(p))
        }),
    ensures
        mma_th_s1_inv(ctx, post, g, t),
{
    lemma_mma_ctx_facts(ctx);
    lemma_mma_lsc_distinct(ctx);
    reveal(tc_inv_shapes);
    reveal(mma_th_s1_inv);
    assert(pre.threads[t].pc < ctx.lines().len());
    let pc = pre.threads[t].pc as int;
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let dh_n = ctx.geo().d_halves as int;
    let lsc = ctx.plan.lp.lsc@;
    assert(lsc[8].id != lsc[12].id && lsc[8].id != lsc[4].id && lsc[8].id != lsc[5].id && lsc[9].id
        != lsc[12].id && lsc[9].id != lsc[4].id && lsc[9].id != lsc[5].id && lsc[10].id
        != lsc[12].id && lsc[10].id != lsc[4].id && lsc[10].id != lsc[5].id && lsc[11].id
        != lsc[12].id && lsc[11].id != lsc[4].id && lsc[11].id != lsc[5].id);
    assert forall|si: int| 0 <= si < 16 implies mma_s1_si_done(s1_pc, dh_n, pc + 1, si)
        == mma_s1_si_done(s1_pc, dh_n, pc, si) by {
        lemma_mma_s1_done_step(s1_pc, dh_n, pc, si);
    }
    let dh = if pc < s1_pc + 123 {
        0
    } else {
        1
    };
    let ks = mma_s1_ks_of(mma_s1_ks_base(s1_pc, dh), pc);
    if pc > mma_s1_q_swz_pc(s1_pc, dh, ks) + 6 {
        assert(mma_s1_afrag_ok(ctx, post, t, dh, ks)) by {
            reveal(mma_s1_afrag_ok);
            assert forall|ia: int, ha: int|
                0 <= ia < 4 && 0 <= ha < 2 implies #[trigger] mma_s1_afrag_cell(
                ctx,
                post,
                t,
                dh,
                ks,
                ia,
                ha,
            ) by {
                assert(mma_s1_afrag_cell(ctx, pre, t, dh, ks, ia, ha));
                assert(post.threads[t].r[lsc[ia].id as int] == pre.threads[t].r[lsc[ia].id as int]);
                assert(post.packed_regs[t].get((lsc[ia].id, ha)) == pre.packed_regs[t].get(
                    (lsc[ia].id, ha),
                ));
            }
        }
    }
}

/// Step one `SwzQ` instruction in Stage 1.
pub proof fn lemma_mma_s1_swzq_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    dh: int,
    ks: int,
) -> (post: CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128 && (dh == 0 || (ctx.geo().d_halves == 2 && dh == 1)) && 0 <= ks < 4,
        mma_s1_q_swz_pc(ctx.plan.pcs.stage1_pc as int, dh, ks) <= (pre.threads[t].pc as int) && (
        pre.threads[t].pc as int) < mma_s1_q_swz_pc(ctx.plan.pcs.stage1_pc as int, dh, ks) + 6,
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        post.threads[t].pc == pre.threads[t].pc + 1,
        forall|u: int|
            0 <= u < 128 && u != t ==> (#[trigger] post.threads[u]).pc == pre.threads[u].pc,
        tc_cta_inv(ctx, post, g),
        tc_mma_local_inv(ctx, post, g),
{
    lemma_mma_ctx_facts(ctx);
    lemma_mma_lsc_distinct(ctx);
    assert(cta_state_shapes(pre, 128) && pre.pending_wgmmas.len() == 0 && g.th.len() == 128
        && spec_state_well_formed(pre.threads[t]) && pre.threads[t].r.len()
        == ctx.p.reg_r_count as nat && pre.threads[t].f.len() == ctx.p.reg_f_count as nat) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_pending);
    }
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let pc = pre.threads[t].pc as int;
    lemma_mma_s1_inst(ctx, pc);
    lemma_mma_slot_disjoint(ctx, 0, 0);
    let regs = &ctx.plan.regs;
    let lsc = ctx.plan.lp.lsc@;
    let gw = ctx.t_gwarp(t);
    let lane = ctx.t_lane(t);
    let q_h = if dh == 0 {
        regs.arena_base
    } else {
        lsc[8]
    };
    let col_k = if ks == 0 {
        regs.col_lane
    } else {
        lsc[11]
    };
    let swz_pc = mma_s1_q_swz_pc(s1_pc, dh, ks);
    let vals = (ctx.q_tile_addr(0, dh), 16 * gw + (lane % 16), 32 * ks + (lane / 16) * 16, 64);
    assert(spec_current_r(pre.threads[t], q_h) == Ok(vals.0) && spec_current_r(
        pre.threads[t],
        regs.warp_row->Some_0,
    ) == Ok(vals.1) && spec_current_r(pre.threads[t], col_k) == Ok(vals.2)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc == pc as nat);
        lemma_mma_local_at(ctx, pre, g, t);
        reveal(mma_th_s1_inv);
    }
    lemma_mma_local_at(ctx, pre, g, t);
    assert(swz_step_ok(
        pre.threads[t],
        lsc[12],
        lsc[4],
        lsc[5],
        vals.0,
        vals.1,
        vals.2,
        pc - swz_pc,
    )) by {
        reveal(mma_th_s1_inv);
    }
    assert(lsc[12].id != q_h.id && lsc[4].id != q_h.id && lsc[5].id != q_h.id && lsc[12].id
        != regs.warp_row->Some_0.id && lsc[4].id != regs.warp_row->Some_0.id && lsc[5].id
        != regs.warp_row->Some_0.id && lsc[12].id != col_k.id && lsc[4].id != col_k.id && lsc[5].id
        != col_k.id) by {
        lemma_mma_r_persist_disjoint(ctx);
    }
    let post = lemma_mma_swz_step(
        tc_step_env(ctx),
        pre,
        t,
        swz_pc,
        [lsc[12], lsc[4], lsc[5], q_h, regs.warp_row->Some_0, col_k],
        vals,
    );
    assert(mma_pure_step_ok(ctx, pre, post, t)) by {
        lemma_mma_r_persist_disjoint(ctx);
    }
    lemma_mma_pure_preserves_cta_inv(ctx, pre, post, g, t);
    lemma_s1_swz_local_ok(ctx, pre, post, g, t, (swz_pc, vals.0, vals.1));
    lemma_mma_pure_close_local(ctx, pre, post, g, g, t);
    post
}

/// Step one `SwzK` instruction in Stage 1 (`half_k in {0, 1}`).
#[verifier::rlimit(30)]
pub proof fn lemma_mma_s1_swzk_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    info: (int, int, int),
) -> (post: CtaState)
    requires
        ctx.wf(),
        ctx.geo().backend == TcBackend::MmaSync,
        tc_cta_inv(ctx, pre, g),
        tc_mma_local_inv(ctx, pre, g),
        0 <= t < 128 && (info.0 == 0 || (ctx.geo().d_halves == 2 && info.0 == 1)) && 0 <= info.1 < 4
            && (info.2 == 0 || info.2 == 1),
        ({
            let swz_pc = if info.2 == 0 {
                mma_s1_bp0_pc(ctx.plan.pcs.stage1_pc as int, info.0, info.1)
            } else {
                mma_s1_bp1_pc(ctx.plan.pcs.stage1_pc as int, info.0, info.1) + 1
            };
            swz_pc <= (pre.threads[t].pc as int) && (pre.threads[t].pc as int) < swz_pc + 6
        }),
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        forall|p2: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p2, t) ==> p2 == post,
        post.threads[t].pc == pre.threads[t].pc + 1,
        forall|u: int|
            0 <= u < 128 && u != t ==> (#[trigger] post.threads[u]).pc == pre.threads[u].pc,
        tc_cta_inv(ctx, post, g),
        tc_mma_local_inv(ctx, post, g),
{
    let (dh, ks, half_k) = info;
    lemma_mma_ctx_facts(ctx);
    lemma_mma_lsc_distinct(ctx);
    assert(cta_state_shapes(pre, 128) && pre.pending_wgmmas.len() == 0 && g.th.len() == 128
        && spec_state_well_formed(pre.threads[t]) && pre.threads[t].r.len()
        == ctx.p.reg_r_count as nat && pre.threads[t].f.len() == ctx.p.reg_f_count as nat) by {
        reveal(tc_inv_shapes);
        reveal(tc_inv_pending);
    }
    let s1_pc = ctx.plan.pcs.stage1_pc as int;
    let pc = pre.threads[t].pc as int;
    lemma_mma_s1_inst(ctx, pc);
    let cs = tc_c_slot(ctx.geo().stages as nat, g.th[t].iter);
    lemma_mma_slot_disjoint(ctx, cs, cs);
    let regs = &ctx.plan.regs;
    let lsc = ctx.plan.lp.lsc@;
    let lane = ctx.t_lane(t);
    let k_h = if dh == 0 {
        lsc[13]
    } else {
        lsc[9]
    };
    let col_k = if ks == 0 {
        regs.col_lane
    } else {
        lsc[11]
    };
    let row_r = if half_k == 0 {
        regs.lane_lo16
    } else {
        lsc[10]
    };
    let swz_pc = if half_k == 0 {
        mma_s1_bp0_pc(s1_pc, dh, ks)
    } else {
        mma_s1_bp1_pc(s1_pc, dh, ks) + 1
    };
    let vals = (ctx.k_slot_addr(cs, dh), 16 * half_k + (lane % 16), 32 * ks + (lane / 16) * 16, 32);
    assert(spec_current_r(pre.threads[t], k_h) == Ok(vals.0) && spec_current_r(
        pre.threads[t],
        row_r,
    ) == Ok(vals.1) && spec_current_r(pre.threads[t], col_k) == Ok(vals.2)) by {
        reveal(tc_inv_threads);
        assert(pre.threads[t].pc == pc as nat);
        lemma_mma_local_at(ctx, pre, g, t);
        reveal(mma_th_s1_inv);
    }
    lemma_mma_local_at(ctx, pre, g, t);
    assert(swz_step_ok(
        pre.threads[t],
        lsc[12],
        lsc[4],
        lsc[5],
        vals.0,
        vals.1,
        vals.2,
        pc - swz_pc,
    )) by {
        reveal(mma_th_s1_inv);
    }
    assert(lsc[12].id != k_h.id && lsc[4].id != k_h.id && lsc[5].id != k_h.id && lsc[12].id
        != row_r.id && lsc[4].id != row_r.id && lsc[5].id != row_r.id && lsc[12].id != col_k.id
        && lsc[4].id != col_k.id && lsc[5].id != col_k.id) by {
        lemma_mma_r_persist_disjoint(ctx);
    }
    let post = lemma_mma_swz_step(
        tc_step_env(ctx),
        pre,
        t,
        swz_pc,
        [lsc[12], lsc[4], lsc[5], k_h, row_r, col_k],
        vals,
    );
    assert(mma_pure_step_ok(ctx, pre, post, t)) by {
        lemma_mma_r_persist_disjoint(ctx);
    }
    lemma_mma_pure_preserves_cta_inv(ctx, pre, post, g, t);
    lemma_s1_swz_local_ok(ctx, pre, post, g, t, (swz_pc, vals.0, vals.1));
    lemma_mma_pure_close_local(ctx, pre, post, g, g, t);
    post
}

} // verus!
