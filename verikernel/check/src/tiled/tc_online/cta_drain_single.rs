//! Composition of the non-matrix single-thread steps.
use super::cta_ctx::*;
use super::cta_drain_clocks::*;
use super::cta_drain_entry::*;
use super::cta_drain_epoch::*;
use super::cta_drain_frames::*;
use super::cta_drain_inv::*;
use super::cta_drain_outer::*;
use super::cta_drain_peers::*;
use super::cta_drain_phase::*;
use super::cta_drain_ring::*;
use super::cta_drain_rows::*;
use super::cta_drain_safe::*;
use super::cta_drain_scope::*;
use super::cta_epi::*;
use super::cta_epi_inv::*;
use super::cta_epi_norm::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma::*;
use super::cta_mma_plan::*;
use super::cta_prologue_inv::*;
use super::cta_prologue_layout::*;
use super::cta_prologue_wait::*;
use super::cta_rescaling::*;
use super::cta_rescaling_aux::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_scope::*;
use super::cta_rescaling_single::*;
use super::cta_ring_frame::*;
use super::cta_ring_inv::*;
use super::cta_ring_plan::*;
use super::cta_ring_step::*;
use super::cta_sym_aux::*;
use super::cta_wgmma::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_scalar_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> bool {
    &&& tc_full_cta_inv(ctx, pre, g) && !epi_active(ctx, pre) && !(g.q_phase is ReusedForO)
    &&& tc_step(ctx, pre, post) && 0 <= t < ctx.n_threads() && tc_step_env(ctx).step_single(
        pre,
        post,
        t,
    )
    &&& !tc_matrix_pc(ctx, pre.threads[t].pc)
}

proof fn lemma_scalar_ring(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    h: TcCtaGhost,
    t: int,
)
    requires
        tc_scalar_step(ctx, pre, post, g, t),
        tc_cta_inv(ctx, post, h),
        !tc_ring_pc(ctx.plan.pcs, pre.threads[t].pc),
        !(h.q_phase is ReusedForO),
        h.vt == g.vt,
        h.q_phase != g.q_phase && h.q_phase is Filling ==> h.q_phase->Filling_issued <= 4,
        forall|u: int| 0 <= u < ctx.n_threads() && u != t ==> (#[trigger] h.th[u]) == g.th[u],
        h.th[t].iter == g.th[t].iter && h.th[t].slot_laps == g.th[t].slot_laps && h.th[t].empty_laps
            == g.th[t].empty_laps,
        g.slots != h.slots ==> t == 0 && post.threads[t].pc < ctx.plan.pcs.loop_hdr_pc,
        forall|s: nat|
            s < ctx.geo().stages ==> tc_slot_frame(
                #[trigger] g.slots[s as int],
                h.slots[s as int],
                true,
            ),
        tc_ring_thread_frame(ctx, pre, post, t),
    ensures
        tc_ring_local_inv(ctx, post, h),
        tc_open_issue(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_layout(ctx);
    reveal(tc_inv_shapes);
    lemma_scalar_effect(tc_step_env(ctx), pre, post, t);
    let p = ctx.plan.pcs;
    if p.loop_body_pc < pre.threads[0].pc < ctx.plan.lp.pref_if_end {
        lemma_empty_peers(ctx, pre, post, g, h, t);
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies {
        &&& #[trigger] tc_ring_thread_frame(ctx, pre, post, u)
        &&& h.th[u].iter == g.th[u].iter && h.th[u].slot_laps == g.th[u].slot_laps
    } by {
        if u != t {
            assert(post.threads[u] == pre.threads[u]);
        }
    }
    lemma_ring_local_frame(ctx, pre, post, g, h);
    if pre.threads[0].pc < p.loop_hdr_pc {
        lemma_issue_entry(ctx, pre, post, g, h);
    } else {
        reveal(tc_open_issue);
    }
}

#[verifier::rlimit(30)]
proof fn lemma_scalar_control(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (h: TcCtaGhost)
    requires
        tc_scalar_step(ctx, pre, post, g, t),
        !rescaling_in_range(ctx.plan.pcs, pre.threads[t].pc),
    ensures
        tc_cta_inv(ctx, post, h),
        tc_ring_local_inv(ctx, post, h),
        tc_open_issue(ctx, post, h),
        tc_prologue_scratch_inv(ctx, post, h),
        tc_epi_local_inv(ctx, post, h),
        tc_rescaling_local_inv(ctx, post, h),
        active_scores_unchanged(ctx, post, g, h),
        !(h.q_phase is ReusedForO),
        h.vt == g.vt,
        forall|s: nat|
            s < ctx.geo().stages && (#[trigger] g.slots[s as int]) is Readable ==> h.slots[s as int]
                == g.slots[s as int],
        forall|u: int|
            0 <= u < ctx.n_threads() ==> #[trigger] tc_outer_lane(ctx, pre, post, g, h, u),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_layout(ctx);
    lemma_rescaling_plan(ctx);
    reveal(tc_inv_shapes);
    lemma_scalar_effect(tc_step_env(ctx), pre, post, t);
    let p = ctx.plan.pcs;
    let pc = pre.threads[t].pc;
    lemma_tc_collective_scope(ctx, pc);
    let h = if pc < p.loop_hdr_pc {
        lemma_tc_prologue_scope(ctx, pc);
        lemma_ring_filling_laps(ctx, pre, g);
        let h = lemma_prologue_step_preserves(ctx, pre, post, g, t);
        lemma_scalar_ring(ctx, pre, post, g, h, t);
        assert(g.th[t].iter == 0) by {
            reveal(tc_inv_threads);
        }
        h
    } else if pc >= p.loop_exit_pc {
        lemma_mixed_pc(ctx, pre, g, t);
        lemma_epi_live(ctx);
        lemma_epi_line_scope(ctx, pc);
        lemma_tc_idle_group(ctx, pre, g, t);
        let (q, h) = lemma_epi_norm_next(ctx, pre, g, t);
        assert(q == post);
        lemma_scalar_ring(ctx, pre, post, g, h, t);
        h
    } else {
        let (q, h) = lemma_tc_ring_next(ctx, pre, g, t, Some(post));
        assert(q == post);
        h
    };
    if pc >= p.loop_hdr_pc {
        lemma_early_leader(ctx, pre, g, t);
        lemma_scratch_others(ctx, pre, post, g, h);
    }
    if pc < p.loop_exit_pc {
        lemma_epi_local_frame(ctx, pre, post, g, h);
    }
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] tc_control_lane(
        ctx,
        pre,
        post,
        g,
        h,
        u,
    ) by {
        if u != t {
            assert(post.threads[u] == pre.threads[u]);
            assert(h.th[u] == g.th[u]);
        }
    }
    lemma_control_rescaling(ctx, pre, post, g, h);
    h
}

pub proof fn lemma_scalar_preserve(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    t: int,
) -> (h: TcCtaGhost)
    requires
        tc_scalar_step(ctx, pre, post, g, t),
    ensures
        tc_cluster_inv(ctx, post, h),
{
    lemma_prologue_geo_facts(ctx);
    lemma_prologue_pc_order(ctx);
    lemma_ring_layout(ctx);
    lemma_rescaling_plan(ctx);
    reveal(tc_inv_shapes);
    lemma_scalar_effect(tc_step_env(ctx), pre, post, t);
    let pc = pre.threads[t].pc;
    let p = ctx.plan.pcs;
    lemma_tc_collective_scope(ctx, pc);
    let h = if rescaling_in_range(p, pc) {
        if ctx.geo().backend == TcBackend::MmaSync {
            lemma_mma_ctx_facts(ctx);
        } else {
            lemma_hopper_pcs_order(ctx);
        }
        let h = lemma_rescaling_single_preserves(ctx, pre, post, g, t);
        lemma_scalar_ring(ctx, pre, post, g, h, t);
        lemma_early_leader(ctx, pre, g, t);
        lemma_scratch_others(ctx, pre, post, g, h);
        lemma_rescaling_line_scope(ctx, pc);
        lemma_tc_scalar_epi_frame(ctx, pre, post, g, h, t);
        assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] tc_outer_lane(
            ctx,
            pre,
            post,
            g,
            h,
            u,
        ) by {
            if u != t {
                assert(tc_unchanged(pre, post, g, h, u));
            }
        }
        h
    } else {
        lemma_scalar_control(ctx, pre, post, g, t)
    };
    assert forall|u: int| 0 <= u < ctx.n_threads() implies tc_epoch_move(
        ctx,
        g.th[u].iter,
        pre.threads[u].pc,
        h.th[u].iter,
        (#[trigger] post.threads[u]).pc,
        u / 32 == -1,
    ) by {
        assert(tc_outer_lane(ctx, pre, post, g, h, u));
        if u != t {
            assert(post.threads[u] == pre.threads[u]);
        }
    }
    lemma_epoch_step(ctx, pre, post, g, h, -1);
    if ctx.geo().backend == TcBackend::Wgmma {
        lemma_single_clocks(ctx, pre, post, g, t);
        lemma_outer_wgmma(ctx, pre, post, g, h);
    } else {
        lemma_outer_mma(ctx, pre, post, g, h);
    }
    h
}

} // verus!
