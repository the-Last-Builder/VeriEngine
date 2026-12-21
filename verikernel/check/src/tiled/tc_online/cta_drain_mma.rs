//! Progress of the scalar and converged warp instructions in the two synchronous stages.
use super::cta_ctx::*;
use super::cta_drain_inv::*;
use super::cta_drain_phase::*;
use super::cta_drain_rank::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma::*;
use super::cta_mma_plan::*;
use super::cta_mma_s1_ld::*;
use super::cta_mma_s1_pure::*;
use super::cta_mma_s1_step::*;
use super::cta_mma_s2_arr::*;
use super::cta_mma_s2_ld::*;
use super::cta_mma_s2_pure::*;
use super::cta_mma_s2_step::*;
use super::cta_prologue_layout::*;
use super::cta_ring_arrive::*;
use super::cta_ring_inv::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_vt_rows::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_mma_ready(ctx: TcCtaCtx, st: CtaState, t: int) -> bool {
    mma_pc_is_warp(ctx, st.threads[t].pc) ==> forall|l: int|
        0 <= l < 32 ==> (#[trigger] st.threads[32 * (t / 32) + l]).pc == st.threads[t].pc
}

pub open spec fn tc_mma_advance(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int) -> bool {
    &&& post.threads[t].pc == pre.threads[t].pc + 1
    &&& (forall|u: int|
        0 <= u < ctx.n_threads() ==> (#[trigger] post.threads[u]) == pre.threads[u] || (
        pre.threads[u].pc == pre.threads[t].pc && post.threads[u].pc == pre.threads[u].pc + 1))
    &&& (forall|u: int, a: int|
        0 <= u < ctx.n_threads() && #[trigger] pre.consumer_cursor[u].dom().contains(a)
            ==> post.consumer_cursor[u].dom().contains(a) && post.consumer_cursor[u][a]
            >= pre.consumer_cursor[u][a])
}

proof fn lemma_mma_scalar(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> (post: CtaState)
    requires
        tc_full_cta_inv(ctx, st, g),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= t < ctx.n_threads(),
        mma_in_range(ctx.plan.pcs, st.threads[t].pc),
        !mma_pc_is_warp(ctx, st.threads[t].pc),
    ensures
        tc_step(ctx, st, post),
        tc_mma_advance(ctx, st, post, t),
{
    lemma_mma_ctx_facts(ctx);
    let pc = st.threads[t].pc;
    let (post, h) = if mma_in_s1(ctx.plan.pcs, pc) {
        lemma_mma_s1_pure_step(ctx, st, g, t)
    } else if pc == ctx.plan.pcs.arrive_ce_pc {
        lemma_mma_s2_arrive_step(ctx, st, g, t)
    } else {
        (lemma_mma_s2_pure_step(ctx, st, g, t), g)
    };
    reveal(tc_inv_shapes);
    assert(tc_step_env(ctx).step_single(st, post, t));
    assert(tc_step(ctx, st, post)) by {
        reveal(cta_step);
    }
    assert forall|u: int, a: int|
        0 <= u < ctx.n_threads() && #[trigger] st.consumer_cursor[u].dom().contains(
            a,
        ) implies post.consumer_cursor[u].dom().contains(a) && post.consumer_cursor[u][a]
        >= st.consumer_cursor[u][a] by {
        reveal(cta_step_single_thread);
    }
    assert forall|u: int| 0 <= u < 128 && u != t implies (#[trigger] post.threads[u])
        == st.threads[u] by {
        reveal(cta_step_single_thread);
    }
    post
}

pub proof fn lemma_tc_mma_next(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        tc_full_cta_inv(ctx, st, g),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= t < ctx.n_threads(),
        mma_in_range(ctx.plan.pcs, st.threads[t].pc),
        tc_mma_ready(ctx, st, t),
    ensures
        tc_step(ctx, st, post),
        tc_mma_advance(ctx, st, post, t),
{
    if !mma_pc_is_warp(ctx, st.threads[t].pc) {
        return lemma_mma_scalar(ctx, st, g, t);
    }
    lemma_mma_ctx_facts(ctx);
    let w = t / 32;
    let b = 32 * w;
    let pc = st.threads[b].pc;
    let p = ctx.plan.pcs;
    let dh = ctx.geo().d_halves as int;
    assert(st.threads[b + 0].pc == st.threads[t].pc);
    let (post, h) = if mma_in_s1(p, pc) {
        if mma_classify_s1(p.stage1_pc as int, dh, pc as int) is MmaS1 {
            lemma_mma_s1_mma_step(ctx, st, g, w)
        } else {
            (lemma_mma_s1_ld_step(ctx, st, g, w), g)
        }
    } else if mma_classify_s2(p.stage2_pc as int, dh, pc as int) is MmaS2 {
        lemma_mma_s2_mma_step(ctx, st, g, w)
    } else {
        (lemma_mma_s2_ld_step(ctx, st, g, w), g)
    };
    reveal(tc_inv_shapes);
    assert(hopper_vt_env(ctx).step_warp(st, post, w, pc));
    assert(tc_step(ctx, st, post)) by {
        reveal(cta_step);
    }
    assert(post.consumer_cursor == st.consumer_cursor) by {
        reveal(cta_step_warp);
    }
    assert forall|u: int| 0 <= u < 128 implies (#[trigger] post.threads[u]) == st.threads[u] || (
    st.threads[u].pc == pc && post.threads[u].pc == pc + 1) by {
        if b <= u < b + 32 {
            assert(st.threads[b + (u - b)].pc == pc);
            assert(post.threads[b + (u - b)].pc == pc + 1);
        } else {
            reveal(cta_step_warp);
        }
    }
    assert(post.threads[b + (t - b)].pc == pc + 1);
    post
}

/// The cursor for slot k modulo n distinguishes iteration k from any earlier iteration.
proof fn lemma_visit_bound(n: nat, k: nat, j: nat)
    requires
        2 <= n,
        j < k,
    ensures
        tc_laps(n, j + 1, tc_c_slot(n, k)) <= k / n,
{
    let s = tc_c_slot(n, k);
    lemma_laps_next(n, k, s);
    if j + 1 > s {
        lemma_div_is_ordered(j - s, k - 1 - s, n as int);
    }
}

proof fn lemma_mma_iteration(
    ctx: TcCtaCtx,
    st: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    t: int,
)
    requires
        tc_full_cta_inv(ctx, st, g),
        tc_cluster_inv(ctx, post, h),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= t < ctx.n_threads(),
        mma_in_range(ctx.plan.pcs, st.threads[t].pc),
        post.threads[t].pc == st.threads[t].pc + 1,
        forall|a: int| #[trigger]
            st.consumer_cursor[t].dom().contains(a) ==> post.consumer_cursor[t].dom().contains(a)
                && post.consumer_cursor[t][a] >= st.consumer_cursor[t][a],
    ensures
        g.th[t].iter <= h.th[t].iter,
{
    lemma_mma_ctx_facts(ctx);
    let n = ctx.geo().stages as nat;
    let k = g.th[t].iter;
    let j = h.th[t].iter;
    if j < k {
        let s = tc_c_slot(n, k);
        let a = ctx.full_bar_addr(s);
        reveal(tc_inv_threads);
        reveal(tc_inv_barriers);
        reveal(tc_ring_local_inv);
        assert(tc_th_loop_ok(ctx, st, g, t));
        assert(tc_bar_thread_ok(ctx, st, g, t));
        assert(tc_bar_thread_ok(ctx, post, h, t));
        assert(g.th[t].slot_laps[s as int] == k / n + 1);
        assert(st.consumer_cursor[t].get(a) == Some(k / n + 1));
        assert(st.consumer_cursor[t].dom().contains(a));
        assert(post.consumer_cursor[t][a] >= k / n + 1);
        assert(h.th[t].slot_laps[s as int] >= k / n + 1);
        assert(tc_consumer_slot(ctx, post, h, t, s));
        lemma_laps_next(n, j, s);
        lemma_visit_bound(n, k, j);
        assert(h.th[t].slot_laps[s as int] == tc_laps(n, j + 1, s));
    }
}

pub proof fn lemma_tc_mma_progress(
    ctx: TcCtaCtx,
    st: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    t: int,
)
    requires
        tc_full_cta_inv(ctx, st, g),
        tc_cluster_inv(ctx, post, h),
        ctx.geo().backend == TcBackend::MmaSync,
        0 <= t < ctx.n_threads(),
        mma_in_range(ctx.plan.pcs, st.threads[t].pc),
        tc_mma_advance(ctx, st, post, t),
    ensures
        tc_forward_step(ctx, st, post, g, h),
{
    lemma_mma_ctx_facts(ctx);
    lemma_prologue_pc_order(ctx);
    assert forall|u: int|
        #![trigger post.threads[u]]
        #![trigger h.th[u]]
        0 <= u < ctx.n_threads() implies g.th[u].iter < h.th[u].iter || (g.th[u].iter
        == h.th[u].iter && (tc_lane_progress(ctx, st.threads[u], post.threads[u]) || (
    st.threads[u].pc == post.threads[u].pc && tc_retry(ctx, st.threads[u]) == tc_retry(
        ctx,
        post.threads[u],
    )))) by {
        if st.threads[u] == post.threads[u] {
            lemma_tc_iter_unique(ctx, st, post, g, h, u);
        } else {
            lemma_mma_iteration(ctx, st, post, g, h, u);
        }
    }
    assert(st.threads[t].pc != post.threads[t].pc);
    assert(tc_some_advance(st, post, g, h, ctx.n_threads()));
}

} // verus!
