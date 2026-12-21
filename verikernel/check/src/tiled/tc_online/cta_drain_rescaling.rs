//! Progress at scalar instructions and warp shuffles between the two matrix stages.
use super::cta_ctx::*;
use super::cta_drain_inv::*;
use super::cta_drain_phase::*;
use super::cta_drain_rank::*;
use super::cta_drain_rows::*;
use super::cta_epi_inv::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_single::*;
use super::cta_ring_plan::*;
use super::cta_wgmma::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// No later instruction of this iteration has the phase of a pending shuffle.
proof fn lemma_shuffle_position(ctx: TcCtaCtx, k: nat, pc: nat, j: nat, other: nat)
    requires
        ctx.wf(),
        rescaling_pc_is_warp(ctx.plan.pcs, pc),
        k < ctx.num_iters(),
        k < j || (k == j && pc <= other),
        ctx.plan.pcs.loop_exit_pc <= other ==> j == ctx.num_iters(),
        other < ctx.plan.pcs.loop_hdr_pc ==> j == 0,
        tc_warp_phase(ctx.plan.pcs, k, pc) == tc_warp_phase(ctx.plan.pcs, j, other),
    ensures
        pc == other,
{
    lemma_rescaling_plan(ctx);
    let p = ctx.plan.pcs;
    assert(p.loop_hdr_pc < pc < p.stage2_pc);
    assert(p.loop_hdr_pc <= other);
    assert(8 * k <= tc_warp_phase(p, k, pc) < 8 * (k + 1));
    assert(8 * j <= tc_warp_phase(p, j, other));
    assert(k == j);
    assert(other < p.loop_exit_pc);
}

proof fn lemma_shuffle_min(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_full_cta_inv(ctx, st, g),
        tc_is_min_thread(ctx, st, g, t),
        rescaling_pc_is_warp(ctx.plan.pcs, st.threads[t].pc),
    ensures
        0 <= t / 32 < ctx.n_threads() / 32,
        forall|l: int|
            0 <= l < 32 ==> (#[trigger] st.threads[32 * (t / 32) + l]).pc == st.threads[t].pc,
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    reveal(tc_inv_threads);
    reveal(tc_rescaling_local_inv);
    lemma_rescaling_plan(ctx);
    let w = t / 32;
    let b = 32 * w;
    let p = ctx.plan.pcs;
    assert(p.loop_hdr_pc + 2 < st.threads[t].pc < p.loop_exit_pc);
    assert(tc_th_loop_ok(ctx, st, g, t));
    assert(0 <= w < ctx.n_threads() / 32);
    assert(0 <= t - b < 32);
    assert(tc_warp_phase(p, g.th[b + (t - b)].iter, st.threads[b + (t - b)].pc) == tc_warp_phase(
        p,
        g.th[b].iter,
        st.threads[b].pc,
    ));
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] st.threads[b + l]).pc
        == st.threads[t].pc by {
        let u = b + l;
        if st.threads[u].pc >= p.loop_exit_pc {
            assert(tc_th_epi_ok(ctx, st, g, u));
        }
        if st.threads[u].pc < p.loop_hdr_pc {
            assert(tc_th_prologue_ok(ctx, st, g, u));
        }
        assert(tc_warp_phase(p, g.th[b + l].iter, st.threads[b + l].pc) == tc_warp_phase(
            p,
            g.th[b].iter,
            st.threads[b].pc,
        ));
        lemma_shuffle_position(ctx, g.th[t].iter, st.threads[t].pc, g.th[u].iter, st.threads[u].pc);
    }
}

proof fn lemma_rescaling_next(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        tc_full_cta_inv(ctx, st, g),
        tc_is_min_thread(ctx, st, g, t),
        rescaling_in_range(ctx.plan.pcs, st.threads[t].pc),
    ensures
        tc_step(ctx, st, out.0),
        tc_cta_inv(ctx, out.0, out.1),
        tc_epi_local_inv(ctx, out.0, out.1),
        tc_rescaling_local_inv(ctx, out.0, out.1),
        st.threads[t].pc < out.0.threads[t].pc,
        forall|u: int|
            #![trigger out.1.th[u]]
            #![trigger out.0.threads[u]]
            0 <= u < ctx.n_threads() ==> out.1.th[u].iter == g.th[u].iter && ((out.0.threads[u])
                == st.threads[u] || (st.threads[u].pc == st.threads[t].pc && st.threads[u].pc
                < out.0.threads[u].pc)),
{
    if rescaling_pc_is_warp(ctx.plan.pcs, st.threads[t].pc) {
        lemma_shuffle_min(ctx, st, g, t);
        let w = t / 32;
        let b = 32 * w;
        assert(st.threads[b + 0].pc == st.threads[t].pc);
        let (post, h) = lemma_rescaling_canonical_step_warp(ctx, st, g, w);
        lemma_tc_shuffle_epi_frame(ctx, st, post, g, h, w);
        assert forall|u: int| 0 <= u < ctx.n_threads() implies h.th[u].iter == g.th[u].iter && ((
        #[trigger] post.threads[u]) == st.threads[u] || (st.threads[u].pc == st.threads[t].pc
            && st.threads[u].pc < post.threads[u].pc)) by {
            if b <= u < b + 32 {
                assert(st.threads[b + (u - b)].pc == st.threads[t].pc);
                assert(post.threads[b + (u - b)].pc == st.threads[t].pc + 1);
            }
        }
        assert(post.threads[b + (t - b)].pc == st.threads[t].pc + 1);
        (post, h)
    } else {
        let (post, h) = lemma_rescaling_canonical_step_single(ctx, st, g, t);
        lemma_tc_scalar_epi_frame(ctx, st, post, g, h, t);
        (post, h)
    }
}

pub proof fn lemma_tc_rescaling_progress(
    ctx: TcCtaCtx,
    st: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (out: (CtaState, TcCtaGhost))
    requires
        tc_full_cta_inv(ctx, st, g),
        tc_is_min_thread(ctx, st, g, t),
        rescaling_in_range(ctx.plan.pcs, st.threads[t].pc),
    ensures
        tc_step(ctx, st, out.0),
        tc_cta_inv(ctx, out.0, out.1),
        tc_epi_local_inv(ctx, out.0, out.1),
        tc_rescaling_local_inv(ctx, out.0, out.1),
        tc_forward_step(ctx, st, out.0, g, out.1),
{
    let (post, h) = lemma_rescaling_next(ctx, st, g, t);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    assert(ctx.plan.pcs.stage1_pc == ctx.plan.pcs.wait_full_pc + 9) by {
        lemma_ring_program(ctx);
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies g.th[u].iter == h.th[u].iter && (
    tc_lane_progress(ctx, st.threads[u], #[trigger] post.threads[u]) || (st.threads[u].pc
        == post.threads[u].pc && tc_retry(ctx, st.threads[u]) == tc_retry(
        ctx,
        post.threads[u],
    ))) by {
        assert(post.threads[u] == st.threads[u] || st.threads[u].pc < post.threads[u].pc);
        assert(g.th[u].iter == h.th[u].iter);
        if post.threads[u] != st.threads[u] {
            assert(post.threads[u].pc > st.threads[t].pc);
            assert(!tc_retry(ctx, post.threads[u]));
        }
    }
    assert(st.threads[t].pc != post.threads[t].pc);
    assert(tc_some_advance(st, post, g, h, ctx.n_threads()));
    (post, h)
}

} // verus!
