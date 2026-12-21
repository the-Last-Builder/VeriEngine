//! Deterministic instruction dispatch for the scalar portion of the rescaling interval.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_combine::*;
use super::cta_rescaling_dispatch::*;
use super::cta_rescaling_early::*;
use super::cta_rescaling_effects::*;
use super::cta_rescaling_ex2_exec::*;
use super::cta_rescaling_factor_end::*;
use super::cta_rescaling_finish::*;
use super::cta_rescaling_history::*;
use super::cta_rescaling_local_max::*;
use super::cta_rescaling_pack_frame::*;
use super::cta_rescaling_record::*;
use super::cta_rescaling_s1_frame::*;
use super::cta_rescaling_score_cursor::*;
use super::cta_rescaling_score_exec::*;
use super::cta_rescaling_scores::*;
use super::cta_rescaling_weight_frame::*;
use super::cta_rescaling_weight_mask::*;
use super::cta_rescaling_weight_step::*;
use super::cta_rescaling_weights::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::cta_wgmma_spec::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

pub open spec fn scalar_in_range(ctx: TcCtaCtx, pre: CtaState, t: int) -> bool {
    &&& 0 <= t < ctx.n_threads()
    &&& rescaling_in_range(ctx.plan.pcs, pre.threads[t].pc)
    &&& !rescaling_pc_is_warp(ctx.plan.pcs, pre.threads[t].pc)
}

/// A scalar step preserves other lanes and the current warp phase. The last pack establishes the backend entry contract.
pub open spec fn scalar_progress(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
) -> bool {
    let p = ctx.plan.pcs;
    let pc = pre.threads[t].pc;
    let next = post.threads[t].pc;
    &&& scalar_next(ctx, pre, post, t)
    &&& pc < next <= p.stage2_pc
    &&& tc_warp_phase(p, g.th[t].iter, pc) == tc_warp_phase(p, g2.th[t].iter, next)
    &&& (forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> #[trigger] g2.th[u] == g.th[u])
    &&& scalar_ghost_frame(ctx, g, g2, t)
    &&& g2.th[t].iter == g.th[t].iter && g2.th[t].o_acc == g.th[t].o_acc
    &&& g2.slots == g.slots && g2.q_phase == g.q_phase && g2.epi == g.epi && g2.vt == g.vt
    &&& (g2.row_scores == g.row_scores || (pc < p.max_shfl0_pc && next <= p.max_shfl0_pc && exists|
        i: int,
    | #[trigger]
        score_update(ctx, g, g2, t, i)))
    &&& (pc < local_max_start(ctx) ==> next <= local_max_start(ctx) && tc_rescaling_s1_ok(
        ctx,
        post,
        g2,
        t,
    ) && g2.th[t].o_tile == g.th[t].o_tile)
    &&& (local_max_start(ctx) <= pc < p.ex2_pc ==> next == pc + 1 && g2.row_scores == g.row_scores
        && g2.th[t].s_scaled == g.th[t].s_scaled)
    &&& (local_max_start(ctx) <= pc < p.max_shfl0_pc ==> g2 == g && tc_rescaling_s1_ok(
        ctx,
        post,
        g2,
        t,
    ) && tc_rescaling_max_ok(ctx, post, g2, t))
    &&& (p.max_shfl0_pc <= pc < p.ex2_pc ==> g2 == record_rescaling(ctx, pre, post, g, t))
    &&& (p.max_shfl0_pc <= pc < p.ex2_pc ==> tc_rescaling_max_ok(ctx, post, g2, t))
    &&& (p.rescale_pc + 2 <= pc < p.pack_pc ==> tc_rescaling_ex2_ok(ctx, post, g2, t))
    &&& (p.ex2_pc <= pc <= p.sum_shfl0_pc ==> next <= p.sum_shfl0_pc && g2.th[t].o_tile
        == g.th[t].o_tile)
    &&& (p.sum_shfl0_pc < pc < p.pack_pc ==> retained_weights(g.th[t], g2.th[t]))
    &&& (p.ex2_pc <= pc < p.pack_pc ==> next <= p.pack_pc)
    &&& (pc >= p.pack_pc ==> g2 == g && tc_cta_inv(ctx, post, g2) && tc_rescaling_local_inv(
        ctx,
        post,
        g2,
    ))
    &&& (next == p.stage2_pc ==> {
        &&& tc_th_loop_s2_ok(ctx, post, g2, t)
        &&& (ctx.geo().backend == TcBackend::MmaSync ==> mma_s2_entry_ok(ctx, post, g2, t))
        &&& (ctx.geo().backend == TcBackend::Wgmma ==> tc_hopper_s2_entry_ok(ctx, post, g2, t))
    })
}

proof fn lemma_first_band(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        rescaling_context(ctx, pre, g),
        scalar_in_range(ctx, pre, t),
        rescaling_no_pending(pre, t),
        pre.threads[t].pc < ctx.plan.pcs.ex2_pc,
    ensures
        scalar_progress(ctx, pre, out.0, g, out.1, t),
{
    hide(score_update);
    reveal(tc_inv_shapes);
    lemma_rescaling_plan(ctx);
    let pc = pre.threads[t].pc;
    let p = ctx.plan.pcs;
    reveal(tc_rescaling_local_inv);
    assert(tc_rescaling_s1_ok(ctx, pre, g, t));
    if pc < local_max_start(ctx) {
        let out = lemma_score_dispatch(ctx, pre, g, t);
        lemma_score_lane(ctx, rescaling_lane(pre, g, t), rescaling_lane(out.0, out.1, t), t);
        out
    } else if pc < p.max_shfl0_pc {
        (lemma_local_max_advance(ctx, pre, g, t), g)
    } else {
        let post = if pc <= p.rescale_pc + 1 {
            lemma_maximum_advance(ctx, pre, g, t)
        } else {
            lemma_factor_advance(ctx, pre, g, t)
        };
        lemma_record_rescaling(ctx, pre, post, g, t);
        (post, record_rescaling(ctx, pre, post, g, t))
    }
}

proof fn lemma_last_band(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        rescaling_context(ctx, pre, g),
        scalar_in_range(ctx, pre, t),
        rescaling_no_pending(pre, t),
        ctx.plan.pcs.ex2_pc <= pre.threads[t].pc,
    ensures
        scalar_progress(ctx, pre, out.0, g, out.1, t),
{
    lemma_rescaling_plan(ctx);
    let pc = pre.threads[t].pc;
    let p = ctx.plan.pcs;
    assert(tc_rescaling_ex2_ok(ctx, pre, g, t)) by {
        reveal(tc_rescaling_local_inv);
        assert(tc_rescaling_s1_ok(ctx, pre, g, t));
    }
    reveal(tc_inv_shapes);
    touch(pre.threads[t]);
    if pc < p.sum_shfl0_pc {
        let out = lemma_weight_dispatch(ctx, pre, g, t);
        lemma_weight_lane(ctx, rescaling_lane(pre, g, t), rescaling_lane(out.0, out.1, t), t);
        if out.1 != g {
            let i = choose|i: int|
                0 <= i < ctx.geo().s_reg_count() && pc == weight_start(ctx, i) + 2 && out.1
                    == #[trigger] stored_weight(
                    ctx,
                    g,
                    t,
                    i,
                    spec_current_f(out.0.threads[t], ctx.plan.lp.s_regs@[i])->Ok_0,
                );
        }
        out
    } else if pc + 1 == p.pack_pc {
        lemma_last_mass(ctx, pre, g, t)
    } else if pc < p.pack_pc {
        lemma_prologue_geo_facts(ctx);
        let out = lemma_sum_dispatch(ctx, pre, g, t);
        touch((out.1.th[t].o_tile[0], out.1.th[t].o_tile[2]));
        out
    } else {
        (lemma_rescaling_pack_preserves(ctx, pre, g, t), g)
    }
}

/// Construct the unique physical successor and a compatible score or output tile update.
pub proof fn lemma_rescaling_canonical_step_single(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (out: (CtaState, TcCtaGhost))
    requires
        rescaling_context(ctx, pre, g),
        scalar_in_range(ctx, pre, t),
    ensures
        scalar_progress(ctx, pre, out.0, g, out.1, t),
        active_scores_unchanged(ctx, out.0, g, out.1),
        tc_cta_inv(ctx, out.0, out.1),
        tc_rescaling_local_inv(ctx, out.0, out.1),
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            out.0,
        ),
        forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> #[trigger] out.0.threads[u] == pre.threads[u],
{
    lemma_rescaling_pending(ctx, pre, g, t);
    lemma_prologue_geo_facts(ctx);
    let out = if pre.threads[t].pc < ctx.plan.pcs.ex2_pc {
        lemma_first_band(ctx, pre, g, t)
    } else {
        lemma_last_band(ctx, pre, g, t)
    };
    lemma_rescaling_plan(ctx);
    if pre.threads[t].pc < ctx.plan.pcs.pack_pc {
        lemma_scalar_effects(ctx, pre, out.0, g, out.1, t);
        if pre.threads[t].pc >= ctx.plan.pcs.ex2_pc {
            lemma_exponent_cta(ctx, pre, out.0, g, out.1, t);
        } else {
            lemma_early_cta(ctx, pre, out.0, g, out.1, t);
        }
        lemma_scalar_local(ctx, pre, out.0, g, out.1, t);
    }
    reveal(tc_inv_shapes);
    reveal(cta_step);
    assert(tc_step_env(ctx).step_single(pre, out.0, t));
    out
}

/// Apply the canonical ghost update to a given scalar successor.
pub proof fn lemma_rescaling_single_preserves(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        rescaling_context(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        rescaling_in_range(ctx.plan.pcs, pre.threads[t].pc),
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        scalar_progress(ctx, pre, post, g, g2, t),
        active_scores_unchanged(ctx, post, g, g2),
        tc_cta_inv(ctx, post, g2),
        tc_rescaling_local_inv(ctx, post, g2),
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            post,
        ),
{
    let pc = pre.threads[t].pc;
    lemma_rescaling_line_scope(ctx, pc);
    assert(!rescaling_pc_is_warp(ctx.plan.pcs, pc)) by {
        reveal(cta_step_single_thread);
    }
    let (next, g2) = lemma_rescaling_canonical_step_single(ctx, pre, g, t);
    assert(next == post);
    g2
}

} // verus!
