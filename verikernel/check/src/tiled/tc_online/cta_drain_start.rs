//! Progress up to the first loop header.
use super::cta_ctx::*;
use super::cta_drain_inv::*;
use super::cta_drain_phase::*;
use super::cta_drain_prologue::*;
use super::cta_drain_rank::*;
use super::cta_drain_safe::*;
use super::cta_drain_scope::*;
use super::cta_epi_bar::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_bar0::*;
use super::cta_prologue_inv::*;
use super::cta_prologue_layout::*;
use super::cta_prologue_wait::*;
use super::cta_ring_frame::*;
use super::cta_sym_aux::*;
use super::cta_wgmma::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// The leader has reached the byte credit instruction before the minimum
/// thread can poll. Draining the transfers therefore completes this phase.
proof fn lemma_initial_ready(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int)
    requires
        tc_full_cta_inv(ctx, st, g),
        st.pending_loads.len() == 0,
        tc_is_min_thread(ctx, st, g, t),
        st.threads[t].pc == ctx.pm.q_wait_pc + 1,
    ensures
        st.barriers[ctx.q_bar_addr()].generation == 1,
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_inv_barriers);
    let a = ctx.q_bar_addr();
    if st.threads[0].pc < ctx.pm.loop_hdr_pc {
        assert(tc_th_prologue_ok(ctx, st, g, 0));
        assert(st.threads[0].pc >= ctx.pm.q_load_end_pc);
        reveal(tc_prologue_scratch_inv);
        assert(tc_pending_rem(st.pending_loads, a) == 0);
    } else {
        assert(tc_th_persist_ok(ctx, st, g, 0));
        assert(tc_bar_thread_ok(ctx, st, g, 0));
        assert(st.consumer_cursor[0].dom().contains(a));
        assert(st.barriers[a].generation >= 1);
    }
}

proof fn lemma_start_barrier(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> (post: CtaState)
    requires
        tc_full_cta_inv(ctx, st, g),
        tc_is_min_thread(ctx, st, g, t),
        st.threads[t].pc == ctx.pm.bar0_pc,
    ensures
        tc_step(ctx, st, post),
        tc_cta_inv(ctx, post, g),
        forall|u: int|
            0 <= u < ctx.n_threads() ==> st.threads[u].pc == ctx.pm.bar0_pc && (
            #[trigger] post.threads[u]).pc == ctx.pm.bar0_pc + 1,
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    let n = ctx.n_threads();
    let pc = st.threads[t].pc;
    assert(st.bar_epoch[t] == 0);
    assert forall|u: int| 0 <= u < n implies (#[trigger] st.threads[u]).pc == pc by {
        assert(st.bar_epoch[u] == 0);
        assert(st.threads[u].pc <= pc);
        assert(tc_th_prologue_ok(ctx, st, g, u));
    }
    let vc = vclock_join_range(st.vclock, 0, n as int, n);
    let ac = tma_acq_join_range(st.tma_acquired, 0, n as int);
    let post = CtaState {
        threads: Seq::new(n, |u: int| spec_with_pc(st.threads[u], pc + 1)),
        vclock: Seq::new(n, |u: int| vclock_tick(vc, u)),
        tma_acquired: Seq::new(n, |_: int| ac),
        bar_epoch: Seq::new(n, |u: int| st.bar_epoch[u] + 1),
        ..st
    };
    lemma_tc_prologue_scope(ctx, pc);
    lemma_tc_bar_agree(ctx, st, g, pc);
    assert(cta_step_block(ctx, st, post, pc));
    reveal(tc_prologue_scratch_inv);
    assert(st.threads[0].pc == pc);
    assert(tc_th_prologue_ok(ctx, st, g, 0));
    assert(g.th[0].iter == 0);
    assert(barrier_visible_to(st, 0, ctx.q_bar_addr()));
    assert forall|s: nat| s < ctx.geo().stages implies barrier_visible_to(
        st,
        0,
        #[trigger] ctx.full_bar_addr(s),
    ) && barrier_visible_to(st, 0, ctx.empty_bar_addr(s)) by {}
    assert(tc_ring_bars_visible(ctx, st, 0));
    lemma_prologue_bar0_step(ctx, st, post, g);
    assert(tc_step(ctx, st, post)) by {
        reveal(cta_step);
        assert(cta_state_shapes(post, n));
    }
    post
}

proof fn lemma_start_single(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> (post: CtaState)
    requires
        tc_full_cta_inv(ctx, st, g),
        st.pending_loads.len() == 0,
        tc_is_min_thread(ctx, st, g, t),
        st.threads[t].pc < ctx.pm.loop_hdr_pc,
        st.threads[t].pc != ctx.pm.bar0_pc,
    ensures
        tc_step_env(ctx).step_single(st, post, t),
        tc_lane_progress(ctx, st.threads[t], post.threads[t]),
{
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    reveal(tc_inv_threads);
    assert(tc_th_prologue_ok(ctx, st, g, t));
    let pc = st.threads[t].pc;
    let pm = ctx.pm;
    if tc_leader_pc(ctx, pc) {
        assert(t == 0);
        lemma_tc_leader_next(ctx, st, g)
    } else if pc == pm.init_if_pc || pc == pm.bar0_pc - 1 || pc == pm.load_if_pc || pc
        == pm.q_wait_pc - 1 {
        lemma_setup_control(ctx, st, g, t)
    } else if pm.q_wait_pc <= pc <= pm.q_wait_pc + 2 {
        if pc == pm.q_wait_pc + 1 {
            lemma_initial_ready(ctx, st, g, t);
        }
        lemma_tc_initial_wait(ctx, st, g, t)
    } else {
        lemma_setup_register(ctx, st, g, t)
    }
}

pub proof fn lemma_tc_start_step(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        tc_full_cta_inv(ctx, st, g),
        st.pending_loads.len() == 0,
        tc_is_min_thread(ctx, st, g, t),
        st.threads[t].pc < ctx.plan.pcs.loop_hdr_pc,
    ensures
        tc_step(ctx, st, out.0),
        tc_cta_inv(ctx, out.0, out.1),
        tc_forward_step(ctx, st, out.0, g, out.1),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_prologue_loop_pcs(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    let n = ctx.n_threads();
    if st.threads[t].pc == ctx.pm.bar0_pc {
        let post = lemma_start_barrier(ctx, st, g, t);
        assert(post.threads[t].pc != st.threads[t].pc);
        assert(tc_some_advance(st, post, g, g, n));
        assert forall|u: int| 0 <= u < n implies tc_lane_progress(
            ctx,
            st.threads[u],
            #[trigger] post.threads[u],
        ) by {}
        assert(tc_forward_step(ctx, st, post, g, g));
        (post, g)
    } else {
        let post = lemma_start_single(ctx, st, g, t);
        lemma_ring_filling_laps(ctx, st, g);
        let h = lemma_prologue_step_preserves(ctx, st, post, g, t);
        assert(tc_step(ctx, st, post)) by {
            reveal(cta_step);
            assert(cta_state_shapes(post, n));
        }
        assert forall|u: int|
            #![trigger post.threads[u]]
            #![trigger h.th[u]]
            0 <= u < n implies g.th[u].iter < h.th[u].iter || (g.th[u].iter == h.th[u].iter && (
        tc_lane_progress(ctx, st.threads[u], post.threads[u]) || (st.threads[u].pc
            == post.threads[u].pc && tc_retry(ctx, st.threads[u]) == tc_retry(
            ctx,
            post.threads[u],
        )))) by {
            if t == u {
                assert(tc_th_prologue_ok(ctx, st, g, t));
            } else {
                reveal(cta_step_single_thread);
                assert(st.threads[u] == post.threads[u]);
                lemma_tc_iter_unique(ctx, st, post, g, h, u);
            }
        }
        assert(st.threads[t].pc != post.threads[t].pc);
        assert(tc_some_advance(st, post, g, h, n));
        assert(tc_forward_step(ctx, st, post, g, h));
        (post, h)
    }
}

} // verus!
