//! Non-rescaling steps leave the eight warp rendezvous in the same phase.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_rescaling_history::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Outside the interval, live rescaling registers stay fixed. Loop backedges increment the iteration and loop exits retain it.
pub open spec fn rescaling_frame_ok(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
) -> bool {
    let p = ctx.plan.pcs;
    &&& history_frame(ctx, pre, post, g, g2)
    &&& g.row_scores == g2.row_scores
    &&& forall|t: int|
        0 <= t < ctx.n_threads() ==> {
            let a = (#[trigger] pre.threads[t]).pc;
            let b = post.threads[t].pc;
            let i = g.th[t].iter;
            let j = g2.th[t].iter;
            if rescaling_in_range(p, a) {
                &&& post.threads[t] == pre.threads[t]
                &&& post.ideal_regs[t] == pre.ideal_regs[t]
                &&& post.packed_regs[t] == pre.packed_regs[t]
                &&& g2.th[t] == g.th[t]
            } else {
                ||| a < p.scale_pc && b <= p.scale_pc && i == j
                ||| p.stage2_pc <= a < p.loop_exit_pc && p.stage2_pc <= b < p.loop_exit_pc && i == j
                ||| a == p.loop_latch_pc + 1 && b == p.loop_hdr_pc && j == i + 1
                ||| a == p.loop_hdr_pc + 2 && b == p.loop_exit_pc && j == i
                ||| p.loop_exit_pc <= a && p.loop_exit_pc <= b && i == j
            }
        }
}

/// The Stage-1 dot chain supplies both score registers at the first scaling instruction.
proof fn lemma_rescaling_enter(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        tc_inv_threads(ctx, st, g),
        st.threads[t].pc == ctx.plan.pcs.scale_pc,
    ensures
        tc_rescaling_s1_ok(ctx, st, g, t),
{
    lemma_rescaling_plan(ctx);
    reveal(tc_inv_threads);
    assert(tc_th_loop_s1_ok(ctx, st, g, t));
    reveal(lane_s1_ok);
    let geo = ctx.geo();
    let lp = &ctx.plan.lp;
    assert forall|i: int| #![trigger lp.s_regs@[i]] 0 <= i < geo.s_reg_count() implies {
        let j = (g.th[t].iter * (geo.bc as nat)) as int + tc_s_col(ctx, t, i);
        let x = rescaling_lane(st, g, t);
        &&& verikernel_model::operational::spec_current_f(x.th, lp.s_regs@[i]) == Ok(
            g.th[t].s1_dots[i].words[(geo.feat_dim / 16) as int] as int,
        )
        &&& verikernel_model::ideal::ideal_reg(x.th, x.iv, lp.s_regs@[i]) == Some(
            verimath_model::analysis::Cut::point(ctx.row_dot(tc_o_row(ctx, t, i), j)),
        )
    } by {
        assert(g.th[t].s1_dots[i] == rescaling_lane(st, g, t).gt.s1_dots[i]);
    }
    if geo.backend == TcBackend::Wgmma {
    } else {
    }
}

proof fn lemma_rescaling_frame_lane(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        tc_inv_threads(ctx, post, g2),
        tc_rescaling_local_inv(ctx, pre, g),
        rescaling_frame_ok(ctx, pre, post, g, g2),
        0 <= t < ctx.n_threads(),
    ensures
        tc_warp_phase(ctx.plan.pcs, g2.th[t].iter, post.threads[t].pc) == tc_warp_phase(
            ctx.plan.pcs,
            g.th[t].iter,
            pre.threads[t].pc,
        ),
        tc_rescaling_s1_ok(ctx, post, g2, t),
        tc_rescaling_max_ok(ctx, post, g2, t),
        tc_rescaling_ex2_ok(ctx, post, g2, t),
{
    let p = ctx.plan.pcs;
    let a = pre.threads[t].pc;
    let b = post.threads[t].pc;
    lemma_rescaling_plan(ctx);
    if rescaling_in_range(p, a) {
        assert(rescaling_lane(pre, g, t) == rescaling_lane(post, g2, t));
        reveal(tc_rescaling_local_inv);
        assert(tc_rescaling_s1_ok(ctx, pre, g, t));
    } else {
        assert(a < p.loop_hdr_pc ==> g.th[t].iter == 0) by {
            reveal(tc_inv_threads);
        }
        assert(b < p.loop_hdr_pc ==> g2.th[t].iter == 0) by {
            reveal(tc_inv_threads);
        }
        assert(tc_warp_phase(p, g2.th[t].iter, b) == tc_warp_phase(p, g.th[t].iter, a));
        if b == p.scale_pc {
            lemma_rescaling_enter(ctx, post, g2, t);
        } else {
            reveal(lane_s1_ok);
        }
        reveal(lane_max_ok);
        reveal(lane_ex2_ok);
    }
}

/// Preserve live lanes and initialize a newly arrived lane from its Stage-1 dot chain.
pub proof fn lemma_rescaling_local_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_inv_threads(ctx, pre, g),
        tc_inv_threads(ctx, post, g2),
        tc_rescaling_local_inv(ctx, pre, g),
        rescaling_frame_ok(ctx, pre, post, g, g2),
    ensures
        tc_rescaling_local_inv(ctx, post, g2),
{
    let p = ctx.plan.pcs;
    assert forall|t: int|
        #![trigger post.threads[t]]
        #![trigger tc_rescaling_s1_ok(ctx,post,g2,t)]
        0 <= t < ctx.n_threads() implies {
        &&& tc_warp_phase(p, g2.th[t].iter, post.threads[t].pc) == tc_warp_phase(
            p,
            g.th[t].iter,
            pre.threads[t].pc,
        )
        &&& tc_rescaling_s1_ok(ctx, post, g2, t)
        &&& tc_rescaling_max_ok(ctx, post, g2, t)
        &&& tc_rescaling_ex2_ok(ctx, post, g2, t)
    } by {
        lemma_rescaling_frame_lane(ctx, pre, post, g, g2, t);
    }
    reveal(tc_rescaling_local_inv);
    lemma_history_frame(ctx, pre, post, g, g2);
    assert forall|w: int, l: int|
        0 <= w < ctx.n_threads() / 32 && 0 <= l < 32 implies tc_warp_phase(
        p,
        g2.th[32 * w + l].iter,
        (#[trigger] post.threads[32 * w + l]).pc,
    ) == tc_warp_phase(p, g2.th[32 * w].iter, post.threads[32 * w].pc) by {
        assert(tc_warp_phase(p, g.th[32 * w + l].iter, pre.threads[32 * w + l].pc) == tc_warp_phase(
            p,
            g.th[32 * w].iter,
            pre.threads[32 * w].pc,
        ));
    }
}

} // verus!
