//! The initialization barrier, load service and rescaling shuffles.
use super::cta_ctx::*;
use super::cta_drain_clocks::*;
use super::cta_drain_epoch::*;
use super::cta_drain_frames::*;
use super::cta_drain_inv::*;
use super::cta_drain_matrix::*;
use super::cta_drain_outer::*;
use super::cta_drain_peers::*;
use super::cta_drain_phase::*;
use super::cta_drain_rows::*;
use super::cta_drain_step::*;
use super::cta_epi_bar::*;
use super::cta_epi_inv::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma::*;
use super::cta_mma_plan::*;
use super::cta_prologue_bar0::*;
use super::cta_prologue_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_clocks::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_publish::*;
use super::cta_rescaling_scope::*;
use super::cta_ring_frame::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_tma::*;
use super::cta_wgmma::*;
use super::cta_wgmma_vt_rows::*;
use super::plan_types::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_service_preserve(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    i: int,
) -> (h: TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, pre, g),
        !(g.q_phase is ReusedForO),
        tc_step(ctx, pre, post),
        tc_service_step(ctx, pre, post, i),
    ensures
        tc_cluster_inv(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    let (chunk, reads) = choose|chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(&ctx.s, &ctx.l, &ctx.inp, ctx.members(), pre, post, i, chunk, reads);
    let h = lemma_tma_service_preserves(ctx, pre, post, g, (i, chunk), reads);
    assert(pre.threads == post.threads && pre.ideal_regs == post.ideal_regs && pre.packed_regs
        == post.packed_regs) by {
        reveal(cta_step_tma_service);
    }
    assert forall|s: nat|
        s < ctx.geo().stages && (#[trigger] h.slots[s as int]) is Filling implies h.slots[s as int]
        == g.slots[s as int] by {
        assert(tc_slot_frame(g.slots[s as int], h.slots[s as int], false));
    }
    assert(tc_open_issue(ctx, post, h)) by {
        reveal(tc_open_issue);
    }
    lemma_epoch_step(ctx, pre, post, g, h, -1);
    lemma_epi_local_frame(ctx, pre, post, g, h);
    lemma_control_rescaling(ctx, pre, post, g, h);
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_service_clocks(ctx, pre, post, g, i);
        lemma_outer_wgmma(ctx, pre, post, g, h);
    } else {
        lemma_outer_mma(ctx, pre, post, g, h);
    }
    h
}

pub proof fn lemma_initial_bar_preserve(ctx: TcCtaCtx, pre: CtaState, post: CtaState, g: TcCtaGhost)
    requires
        tc_full_cta_inv(ctx, pre, g),
        tc_step(ctx, pre, post),
        cta_step_block(ctx, pre, post, ctx.pm.bar0_pc as nat),
    ensures
        tc_cluster_inv(ctx, post, g),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_layout(ctx);
    let n = ctx.n_threads();
    let pc = ctx.pm.bar0_pc;
    reveal(tc_inv_shapes);
    reveal(tc_inv_threads);
    reveal(tc_prologue_scratch_inv);
    assert(pre.threads[0].pc == pc);
    assert(tc_th_prologue_ok(ctx, pre, g, 0));
    assert(g.th[0].iter == 0);
    assert forall|s: nat| s < ctx.geo().stages implies barrier_visible_to(
        pre,
        0,
        #[trigger] ctx.full_bar_addr(s),
    ) && barrier_visible_to(pre, 0, ctx.empty_bar_addr(s)) by {}
    assert(barrier_visible_to(pre, 0, ctx.q_bar_addr()));
    assert(tc_ring_bars_visible(ctx, pre, 0));
    lemma_prologue_bar0_step(ctx, pre, post, g);
    assert(post.threads[0].pc == pc + 1);
    assert(tc_prologue_scratch_inv(ctx, post, g));
    assert(tc_open_issue(ctx, post, g)) by {
        reveal(tc_open_issue);
    }
    assert forall|u: int| 0 <= u < n implies {
        &&& (#[trigger] pre.threads[u]).pc == pc && post.threads[u].pc == pc + 1
        &&& g.th[u].iter == 0
    } by {
        assert(tc_th_prologue_ok(ctx, pre, g, u));
    }
    lemma_epoch_step(ctx, pre, post, g, g, -1);
    lemma_ring_local_frame(ctx, pre, post, g, g);
    lemma_epi_local_frame(ctx, pre, post, g, g);
    lemma_control_rescaling(ctx, pre, post, g, g);
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_bar_clocks(ctx, pre, post, g);
        lemma_outer_wgmma(ctx, pre, post, g, g);
    } else {
        lemma_outer_mma(ctx, pre, post, g, g);
    }
}

pub proof fn lemma_shuffle_preserve(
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
        tc_step(ctx, pre, post),
        hopper_vt_env(ctx).step_warp(pre, post, w, pc),
        rescaling_in_range(ctx.plan.pcs, pc),
    ensures
        tc_cluster_inv(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    lemma_ring_layout(ctx);
    lemma_rescaling_plan(ctx);
    lemma_rescaling_line_scope(ctx, pc);
    reveal(tc_inv_shapes);
    lemma_tc_warp_scope(ctx, pre, post, w, pc);
    lemma_warp_peers(ctx, pre, post, w, pc);
    if ctx.geo().backend == TcBackend::MmaSync {
        lemma_mma_ctx_facts(ctx);
    } else {
        lemma_hopper_pcs_order(ctx);
    }
    let b = 32 * w;
    lemma_tc_step_cases(ctx, pre, post);
    assert(pre.threads[b + 0].pc == pc);
    assert(pre.threads[b].pc == pc);
    let h = lemma_rescaling_warp_preserves(ctx, pre, post, g, w, pc);
    let r = (b, 32int);
    assert(tc_compute_frame(ctx, pre, post, g, h, r));
    lemma_compute_frame(ctx, pre, post, g, h, r);
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] tc_outer_lane(
        ctx,
        pre,
        post,
        g,
        h,
        u,
    ) by {
        let _ = pre.threads[u];
    }
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_reduction_clocks(ctx, pre, post, g, w);
        lemma_outer_wgmma(ctx, pre, post, g, h);
    } else {
        lemma_outer_mma(ctx, pre, post, g, h);
    }
    h
}

} // verus!
