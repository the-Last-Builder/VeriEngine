//! Compose the six local invariants for every step before output becomes active.
use super::cta_ctx::*;
use super::cta_drain_collective::*;
use super::cta_drain_entry::*;
use super::cta_drain_inv::*;
use super::cta_drain_matrix::*;
use super::cta_drain_matrix_effect::*;
use super::cta_drain_peers::*;
use super::cta_drain_phase::*;
use super::cta_drain_safe::*;
use super::cta_drain_scope::*;
use super::cta_drain_single::*;
use super::cta_drain_step::*;
use super::cta_epi::*;
use super::cta_epi_bar::*;
use super::cta_epi_inv::*;
use super::cta_epi_plan::*;
use super::cta_epi_read::*;
use super::cta_epi_retire::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma::*;
use super::cta_mma_plan::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_plan::*;
use super::cta_ring_plan::*;
use super::cta_sym_aux::*;
use super::cta_wgmma::*;
use super::cta_wgmma_dispatch::*;
use super::cta_wgmma_s1_desc::*;
use super::cta_wgmma_vt_rows::*;
use super::cta_wgmma_wg_util::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_single_preserve(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (h: TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, pre, g),
        !epi_active(ctx, pre),
        !(g.q_phase is ReusedForO),
        tc_step(ctx, pre, post),
        0 <= t < ctx.n_threads(),
        tc_step_env(ctx).step_single(pre, post, t),
    ensures
        tc_cluster_inv(ctx, post, h),
{
    let pc = pre.threads[t].pc;
    if !tc_matrix_pc(ctx, pc) {
        return lemma_scalar_preserve(ctx, pre, post, g, t);
    }
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    reveal(tc_inv_shapes);
    lemma_tc_collective_scope(ctx, pc);
    lemma_hopper_single_scope(ctx, pre, post, t);
    let h = if ctx.geo().backend == TcBackend::Wgmma {
        let (q, h) = lemma_dispatch_single(ctx, pre, g, t);
        assert(q == post);
        h
    } else {
        lemma_mma_ctx_facts(ctx);
        lemma_mma_single_preserves(ctx, pre, post, g, t)
    };
    assert(tc_matrix_effect(ctx, g, h, (t, 1), pc));
    assert(post.threads[t].pc == pc + 1);
    assert(tc_compute_frame(ctx, pre, post, g, h, (t, 1)));
    lemma_matrix_frame(ctx, pre, post, g, h, (t, 1));
    h
}

proof fn lemma_warp_preserve(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
    pc: nat,
) -> (h: TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, pre, g),
        !epi_active(ctx, pre),
        !(g.q_phase is ReusedForO),
        tc_step(ctx, pre, post),
        cta_state_shapes(post, ctx.n_threads()),
        hopper_vt_env(ctx).step_warp(pre, post, w, pc),
    ensures
        tc_cluster_inv(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    reveal(tc_inv_shapes);
    lemma_tc_warp_scope(ctx, pre, post, w, pc);
    lemma_tc_collective_scope(ctx, pc);
    let b = 32 * w;
    assert(pre.threads[b + 0].pc == pc);
    assert(pre.threads[b].pc == pc);
    if rescaling_in_range(ctx.plan.pcs, pc) {
        return lemma_shuffle_preserve(ctx, pre, post, g, w, pc);
    }
    lemma_mixed_pc(ctx, pre, g, b);
    lemma_epi_layout(ctx);
    assert(tc_matrix_pc(ctx, pc));
    lemma_warp_peers(ctx, pre, post, w, pc);
    let h = if ctx.geo().backend == TcBackend::Wgmma {
        lemma_dispatch_warp_preserves(ctx, pre, post, g, w, pc)
    } else {
        lemma_mma_ctx_facts(ctx);
        lemma_mma_warp_preserves(ctx, pre, post, g, w, pc)
    };
    assert(tc_compute_frame(ctx, pre, post, g, h, (b, 32)));
    lemma_matrix_frame(ctx, pre, post, g, h, (b, 32));
    h
}

proof fn lemma_group_preserve(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    w: int,
    pc: nat,
) -> (h: TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, pre, g),
        !(g.q_phase is ReusedForO),
        tc_group_step(ctx, pre, post, w, pc),
    ensures
        tc_cluster_inv(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    reveal(tc_inv_shapes);
    lemma_tc_group_scope(ctx, pre, post, w, pc);
    lemma_tc_collective_scope(ctx, pc);
    lemma_group_peers(ctx, pre, post, w, pc);
    let b = 128 * w;
    assert(pre.threads[b + 0].pc == pc);
    assert(pre.threads[b].pc == pc);
    let h = lemma_dispatch_wg_preserves(ctx, pre, post, g, w, pc);
    assert(tc_compute_frame(ctx, pre, post, g, h, (b, 128)));
    lemma_matrix_frame(ctx, pre, post, g, h, (b, 128));
    h
}

proof fn lemma_block_preserve(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    pc: nat,
) -> (h: TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, pre, g),
        !epi_active(ctx, pre),
        !(g.q_phase is ReusedForO),
        tc_step(ctx, pre, post),
        cta_step_block(ctx, pre, post, pc),
    ensures
        tc_cluster_inv(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_classify_barsync_pc(ctx, pc);
    if pc == ctx.pm.bar0_pc {
        lemma_initial_bar_preserve(ctx, pre, post, g);
        return g;
    }
    if pc >= ctx.plan.pcs.loop_exit_pc {
        lemma_tc_epi_active(ctx, pre, g);
        assert(false);
    }
    lemma_tc_collective_scope(ctx, pc);
    let n = ctx.n_threads() as int;
    assert(pre.threads[0].pc == pc);
    let (q, h) = lemma_dispatch_bar(ctx, pre, g, pc);
    assert(hopper_bar_step(ctx, pre, post, pc));
    assert(q == post);
    assert(tc_compute_frame(ctx, pre, post, g, h, (0, n)));
    lemma_matrix_frame(ctx, pre, post, g, h, (0, n));
    h
}

pub proof fn lemma_tc_preserve(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost) -> (h:
    TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, pre, g),
        !epi_active(ctx, pre),
        tc_step(ctx, pre, post),
    ensures
        tc_cluster_inv(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    lemma_epi_layout(ctx);
    assert(!(g.q_phase is ReusedForO)) by {
        reveal(tc_epi_local_inv);
    }
    assert(pre.pending_stores.len() == 0) by {
        reveal(tc_inv_pending);
        if pre.pending_stores.len() > 0 {
            assert(tc_pending_store_ok(ctx, g, pre.pending_stores[0]));
        }
    }
    lemma_tc_step_cases(ctx, pre, post);
    let n = ctx.members().len();
    if exists|t: int| 0 <= t < n && #[trigger] tc_step_env(ctx).step_single(pre, post, t) {
        let t = choose|t: int| 0 <= t < n && #[trigger] tc_step_env(ctx).step_single(pre, post, t);
        lemma_single_preserve(ctx, pre, post, g, t)
    } else if exists|pc: nat| #[trigger] cta_step_block(ctx, pre, post, pc) {
        let pc = choose|pc: nat| #[trigger] cta_step_block(ctx, pre, post, pc);
        lemma_block_preserve(ctx, pre, post, g, pc)
    } else if exists|i: int| #[trigger] tc_service_step(ctx, pre, post, i) {
        let i = choose|i: int| #[trigger] tc_service_step(ctx, pre, post, i);
        lemma_service_preserve(ctx, pre, post, g, i)
    } else if exists|w: int, pc: nat| #[trigger] hopper_vt_env(ctx).step_warp(pre, post, w, pc) {
        let (w, pc) = choose|w: int, pc: nat| #[trigger]
            hopper_vt_env(ctx).step_warp(pre, post, w, pc);
        lemma_warp_preserve(ctx, pre, post, g, w, pc)
    } else {
        assert forall|i: int| !(#[trigger] epi_read_step(ctx, pre, post, i)) by {
            reveal(cta_step_tma_store_read);
        }
        assert forall|i: int| !(#[trigger] epi_retire_step(ctx, pre, post, i)) by {
            reveal(cta_step_tma_retire);
        }
        let (w, pc) = choose|w: int, pc: nat| #[trigger] tc_group_step(ctx, pre, post, w, pc);
        lemma_group_preserve(ctx, pre, post, g, w, pc)
    }
}

} // verus!
