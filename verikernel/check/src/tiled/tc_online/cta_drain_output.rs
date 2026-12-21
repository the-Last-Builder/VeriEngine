//! Preservation for arbitrary interleavings after loop exit.
use super::cta_ctx::*;
use super::cta_drain_epi::*;
use super::cta_drain_phase::*;
use super::cta_drain_step::*;
use super::cta_epi::*;
use super::cta_epi_bar::*;
use super::cta_epi_events::*;
use super::cta_epi_inv::*;
use super::cta_epi_norm::*;
use super::cta_epi_plan::*;
use super::cta_epi_read::*;
use super::cta_epi_retire::*;
use super::cta_epi_st::*;
use super::cta_epi_store::*;
use super::cta_epi_warp::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_vt_rows::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_output_single(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (g2: TcCtaGhost)
    requires
        tc_output_inv(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_output_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_live(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_shapes);
    let pc = pre.threads[t].pc;
    let p = ctx.plan.pcs;
    lemma_epi_line_scope(ctx, pc);
    assert(!epi_pc_is_block(ctx, pc) && pc < p.ret_pc) by {
        reveal(cta_step_single_thread);
    }
    if pc < p.epi_st_pc {
        let (next, h) = lemma_epi_norm_next(ctx, pre, g, t);
        assert(post == next);
        assert(epi_active(ctx, post));
        h
    } else {
        let h = if pc <= p.epi_fence_pc {
            lemma_epi_st_single_step(ctx, pre, post, g, t)
        } else {
            lemma_epi_store_single_step(ctx, pre, post, g, t)
        };
        assert(post.pending_wgmmas == pre.pending_wgmmas && (forall|u: int|
            0 <= u < ctx.n_threads() && u != t ==> #[trigger] post.threads[u] == pre.threads[u]))
            by {
            reveal(cta_step_single_thread);
        }
        reveal(tc_inv_threads);
        assert(tc_th_epi_ok(ctx, post, h, t));
        h
    }
}

proof fn lemma_output_block(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    pc: nat,
) -> (g2: TcCtaGhost)
    requires
        tc_output_inv(ctx, pre, g),
        cta_step_block(ctx, pre, post, pc),
    ensures
        tc_output_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_epi_local_inv);
    assert(pre.threads[0].pc == pc);
    lemma_epi_line_scope(ctx, pc);
    let next = lemma_epi_block_next(ctx, pre, g, pc);
    assert(post == next);
    assert(post.threads[0].pc == pc + 1);
    assert forall|t: int| 0 <= t < ctx.n_threads() implies (#[trigger] post.threads[t]).pc == pc
        + 1 by {}
    epi_bar_ghost(ctx, g, pc)
}

proof fn lemma_output_warp(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
    pc: nat,
) -> (g2: TcCtaGhost)
    requires
        tc_output_inv(ctx, pre, g),
        cta_state_shapes(post, ctx.n_threads()),
        hopper_vt_env(ctx).step_warp(pre, post, w, pc),
    ensures
        tc_output_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_shapes);
    lemma_tc_warp_scope(ctx, pre, post, w, pc);
    assert(pre.threads[32 * w + 0].pc == pc);
    lemma_epi_line_scope(ctx, pc);
    let h = lemma_epi_st_warp_step(ctx, pre, post, g, w, pc);
    reveal(tc_inv_threads);
    assert(tc_th_epi_ok(ctx, pre, g, 32 * w));
    h
}

proof fn lemma_output_store(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    j: int,
) -> (g2: TcCtaGhost)
    requires
        tc_output_inv(ctx, pre, g),
        epi_read_step(ctx, pre, post, j) || epi_retire_step(ctx, pre, post, j),
    ensures
        tc_output_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_epi_local_inv);
    if !(g.q_phase is ReusedForO) {
        lemma_epi_before_store(ctx, pre, g);
        reveal(cta_step_tma_store_read);
        reveal(cta_step_tma_retire);
        assert(false);
    }
    let h = if epi_read_step(ctx, pre, post, j) {
        lemma_tma_store_read_preserves(ctx, pre, post, g, j)
    } else {
        lemma_tma_retire_preserves(ctx, pre, post, g, j)
    };
    assert(post.threads[0].pc == pre.threads[0].pc);
    h
}

pub proof fn lemma_tc_output_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
) -> (g2: TcCtaGhost)
    requires
        tc_output_inv(ctx, pre, g),
        tc_step(ctx, pre, post),
    ensures
        tc_output_inv(ctx, post, g2),
{
    lemma_prologue_geo_facts(ctx);
    lemma_epi_layout(ctx);
    reveal(tc_inv_shapes);
    lemma_tc_step_cases(ctx, pre, post);
    let n = ctx.members().len();
    if exists|t: int| 0 <= t < n && #[trigger] tc_step_env(ctx).step_single(pre, post, t) {
        let t = choose|t: int| 0 <= t < n && #[trigger] tc_step_env(ctx).step_single(pre, post, t);
        lemma_output_single(ctx, pre, post, g, t)
    } else if exists|pc: nat| #[trigger] cta_step_block(ctx, pre, post, pc) {
        let pc = choose|pc: nat| #[trigger] cta_step_block(ctx, pre, post, pc);
        lemma_output_block(ctx, pre, post, g, pc)
    } else if exists|w: int, pc: nat| #[trigger] hopper_vt_env(ctx).step_warp(pre, post, w, pc) {
        let (w, pc) = choose|w: int, pc: nat| #[trigger]
            hopper_vt_env(ctx).step_warp(pre, post, w, pc);
        lemma_output_warp(ctx, pre, post, g, w, pc)
    } else if exists|j: int| #[trigger] epi_read_step(ctx, pre, post, j) {
        let j = choose|j: int| #[trigger] epi_read_step(ctx, pre, post, j);
        lemma_output_store(ctx, pre, post, g, j)
    } else if exists|j: int| #[trigger] epi_retire_step(ctx, pre, post, j) {
        let j = choose|j: int| #[trigger] epi_retire_step(ctx, pre, post, j);
        lemma_output_store(ctx, pre, post, g, j)
    } else {
        if exists|w: int, pc: nat| #[trigger] tc_group_step(ctx, pre, post, w, pc) {
            let (w, pc) = choose|w: int, pc: nat| #[trigger] tc_group_step(ctx, pre, post, w, pc);
            lemma_tc_group_scope(ctx, pre, post, w, pc);
            assert(pre.threads[128 * w + 0].pc == pc);
            lemma_epi_line_scope(ctx, pc);
        }
        reveal(tc_epi_local_inv);
        assert(pre.pending_loads.len() == 0);
        reveal(cta_step_tma_service);
        assert(false);
        g
    }
}

} // verus!
