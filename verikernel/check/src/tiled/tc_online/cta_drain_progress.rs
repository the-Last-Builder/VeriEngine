//! Lifting a progress witness to the ghost chosen for invariant preservation.
use super::cta_ctx::*;
use super::cta_drain_inv::*;
use super::cta_drain_phase::*;
use super::cta_drain_rank::*;
use super::cta_drain_step::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_wgmma::*;
use super::cta_wgmma_dispatch_bar::*;
use super::cta_wgmma_model::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_vt_rows::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Progress depends only on the instruction pointers, predicates and iterations.
pub proof fn lemma_tc_forward_transfer(
    ctx: TcCtaCtx,
    st: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    a: TcCtaGhost,
    b: TcCtaGhost,
)
    requires
        ctx.wf(),
        tc_forward_step(ctx, st, post, g, a),
        tc_cta_inv(ctx, post, a),
        tc_cta_inv(ctx, post, b),
    ensures
        tc_forward_step(ctx, st, post, g, b),
{
    let n = ctx.n_threads();
    assert forall|u: int| 0 <= u < n implies a.th[u].iter == (#[trigger] b.th[u]).iter by {
        lemma_tc_iter_unique(ctx, post, post, a, b, u);
    }
    assert forall|i: int| 0 <= i < n implies g.th[i].iter < b.th[i].iter || (g.th[i].iter
        == b.th[i].iter && (tc_lane_progress(ctx, st.threads[i], #[trigger] post.threads[i]) || (
    st.threads[i].pc == post.threads[i].pc && tc_retry(ctx, st.threads[i]) == tc_retry(
        ctx,
        post.threads[i],
    )))) by {
        assert(a.th[i].iter == b.th[i].iter);
        assert(g.th[i].iter < a.th[i].iter || (g.th[i].iter == a.th[i].iter && (tc_lane_progress(
            ctx,
            st.threads[i],
            post.threads[i],
        ) || (st.threads[i].pc == post.threads[i].pc && tc_retry(ctx, st.threads[i]) == tc_retry(
            ctx,
            post.threads[i],
        )))));
    }
    let u = choose|u: int|
        #![trigger g.th[u]]
        #![trigger post.threads[u]]
        0 <= u < n && (g.th[u].iter < a.th[u].iter || st.threads[u].pc != post.threads[u].pc);
    assert(g.th[u].iter < b.th[u].iter || st.threads[u].pc != post.threads[u].pc);
    assert(tc_some_advance(st, post, g, b, n));
}

proof fn lemma_hopper_peers(ctx: TcCtaCtx, st: CtaState, post: CtaState)
    requires
        ctx.wf(),
        hopper_cta_step(ctx, st, post),
    ensures
        forall|u: int|
            0 <= u < ctx.n_threads() ==> hopper_pc(ctx, st.threads[u].pc) || (
            #[trigger] post.threads[u]) == st.threads[u],
{
    lemma_prologue_geo_facts(ctx);
    let n = ctx.n_threads();
    if exists|t: int|
        0 <= t < n && hopper_pc(ctx, st.threads[t].pc) && #[trigger] hopper_step_env(
            ctx,
        ).step_single(st, post, t) {
        let t = choose|t: int|
            0 <= t < n && hopper_pc(ctx, st.threads[t].pc) && #[trigger] hopper_step_env(
                ctx,
            ).step_single(st, post, t);
        super::cta_drain_clocks::lemma_scalar_effect(hopper_step_env(ctx), st, post, t);
    } else if exists|w: int, pc: nat|
        0 <= w && 32 * w + 32 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_vt_env(ctx).step_warp(
            st,
            post,
            w,
            pc,
        ) {
        let (w, pc) = choose|w: int, pc: nat|
            0 <= w && 32 * w + 32 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_vt_env(
                ctx,
            ).step_warp(st, post, w, pc);
        lemma_tc_warp_scope(ctx, st, post, w, pc);
        super::cta_drain_peers::lemma_warp_peers(ctx, st, post, w, pc);
        assert forall|u: int| 0 <= u < n implies hopper_pc(ctx, st.threads[u].pc) || (
        #[trigger] post.threads[u]) == st.threads[u] by {
            if 32 * w <= u < 32 * w + 32 {
                assert(st.threads[32 * w + (u - 32 * w)].pc == pc);
            }
        }
    } else if exists|w: int, pc: nat|
        0 <= w && 128 * w + 128 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_wg_env(ctx).step_wg(
            st,
            post,
            w,
            pc,
        ) {
        let (w, pc) = choose|w: int, pc: nat|
            0 <= w && 128 * w + 128 <= n && hopper_pc(ctx, pc) && #[trigger] hopper_wg_env(
                ctx,
            ).step_wg(st, post, w, pc);
        lemma_wg_step_pc_frame(hopper_wg_env(ctx), st, post, w, pc);
        assert forall|u: int| 0 <= u < n implies hopper_pc(ctx, st.threads[u].pc) || (
        #[trigger] post.threads[u]) == st.threads[u] by {
            if 128 * w <= u < 128 * w + 128 {
                assert(st.threads[128 * w + (u - 128 * w)].pc == pc);
            }
        }
    } else {
        let pc = choose|pc: nat| #[trigger] hopper_bar_step(ctx, st, post, pc);
    }
}

pub proof fn lemma_tc_hopper_progress(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        tc_full_cta_inv(ctx, st, g),
        ctx.geo().backend == TcBackend::Wgmma,
        tc_is_min_thread(ctx, st, g, t),
        hopper_pc(ctx, st.threads[t].pc),
    ensures
        tc_step(ctx, st, out.0),
        tc_cta_inv(ctx, out.0, out.1),
        tc_forward_step(ctx, st, out.0, g, out.1),
{
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    lemma_hopper_pcs_order(ctx);
    let (post, h) = lemma_hopper_canonical_step(ctx, st, g);
    lemma_hopper_peers(ctx, st, post);
    let n = ctx.n_threads();
    assert forall|u: int|
        #![trigger post.threads[u]]
        #![trigger h.th[u]]
        0 <= u < n implies g.th[u].iter == h.th[u].iter && (tc_lane_progress(
        ctx,
        st.threads[u],
        post.threads[u],
    ) || (st.threads[u].pc == post.threads[u].pc && tc_retry(ctx, st.threads[u]) == tc_retry(
        ctx,
        post.threads[u],
    ))) by {
        assert(post.threads[u].pc >= st.threads[u].pc);
        assert(h.th[u].iter == g.th[u].iter);
        if hopper_pc(ctx, st.threads[u].pc) {
            assert(post.threads[u].pc >= st.threads[u].pc >= ctx.plan.pcs.stage1_pc);
        }
    }
    let u = choose|u: int| 0 <= u < n && (#[trigger] post.threads[u]).pc > st.threads[u].pc;
    assert(st.threads[u].pc != post.threads[u].pc);
    assert(tc_some_advance(st, post, g, h, n));
    (post, h)
}

} // verus!
