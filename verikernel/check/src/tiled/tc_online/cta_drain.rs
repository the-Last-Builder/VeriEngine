//! Prefix induction and finite extension from local preservation and progress.
use super::cta_ctx::*;
use super::cta_drain_entry::*;
use super::cta_drain_epi::*;
use super::cta_drain_inv::*;
use super::cta_drain_mma::*;
use super::cta_drain_output::*;
use super::cta_drain_phase::*;
use super::cta_drain_progress::*;
use super::cta_drain_rank::*;
use super::cta_drain_rescaling::*;
use super::cta_drain_safe::*;
use super::cta_drain_start::*;
use super::cta_drain_unpub::*;
use super::cta_epi::*;
use super::cta_epi_plan::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_mma::*;
use super::cta_mma_plan::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_plan::*;
use super::cta_ring_step::*;
use super::cta_ring_tma_progress::*;
use super::cta_sym_aux::*;
use super::cta_tma_exec::*;
use super::cta_wgmma::*;
use super::plan_types::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Once every thread has exited, only the output invariant is necessary.
pub open spec fn tc_run_inv(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> bool {
    if epi_active(ctx, st) {
        tc_output_inv(ctx, st, g)
    } else {
        tc_full_cta_inv(ctx, st, g)
    }
}

pub open spec fn tc_prefix(ctx: TcCtaCtx, run: Seq<CtaState>) -> bool {
    cta_prefix(&ctx.s, &ctx.p, &ctx.l, &ctx.inp, ctx.svc, ctx.c, ctx.members(), ctx.mem, run)
}

/// Local preservation and progress obligations before the CTA has switched to output.
pub open spec fn tc_loop_rules(ctx: TcCtaCtx) -> bool {
    forall|pre: CtaState, g: TcCtaGhost| #[trigger]
        tc_full_cta_inv(ctx, pre, g) && !epi_active(ctx, pre) ==> {
            &&& (forall|post: CtaState| #[trigger]
                tc_step(ctx, pre, post) ==> exists|h: TcCtaGhost| #[trigger]
                    tc_cluster_inv(ctx, post, h))
            &&& (forall|t: int|
                pre.pending_loads.len() == 0 && #[trigger] tc_is_min_thread(ctx, pre, g, t)
                    && ctx.geo().backend == TcBackend::MmaSync && mma_in_range(
                    ctx.plan.pcs,
                    pre.threads[t].pc,
                ) ==> tc_mma_ready(ctx, pre, t))
            &&& (forall|t: int|
                pre.pending_loads.len() == 0 && #[trigger] tc_is_min_thread(ctx, pre, g, t)
                    && tc_ring_pc(ctx.plan.pcs, pre.threads[t].pc) ==> exists|
                    post: CtaState,
                    h: TcCtaGhost,
                |
                    #![trigger tc_forward_step(ctx, pre, post, g, h)]
                    tc_step(ctx, pre, post) && tc_cta_inv(ctx, post, h) && tc_forward_step(
                        ctx,
                        pre,
                        post,
                        g,
                        h,
                    ))
        }
}

pub proof fn lemma_tc_prefix_inv(ctx: TcCtaCtx, run: Seq<CtaState>) -> (g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_loop_rules(ctx),
        tc_prefix(ctx, run),
    ensures
        run.len() >= 1,
        tc_run_inv(ctx, run.last(), g),
        tc_cta_inv(ctx, run.last(), g),
    decreases run.len(),
{
    reveal(cta_prefix);
    lemma_prologue_geo_facts(ctx);
    let post = run.last();
    let h = if run.len() == 1 {
        assert(post == cta_initial(&ctx.p, ctx.mem, ctx.n_threads()));
        lemma_tc_full_init(ctx)
    } else {
        let head = run.drop_last();
        assert forall|i: int| 0 <= i && i + 1 < head.len() implies tc_step(
            ctx,
            #[trigger] head[i],
            head[i + 1],
        ) by {
            assert(head[i] == run[i]);
            assert(head[i + 1] == run[i + 1]);
        }
        let pre = head.last();
        let g = lemma_tc_prefix_inv(ctx, head);
        assert(pre == run[run.len() - 2]);
        assert(tc_step(ctx, pre, post));
        if epi_active(ctx, pre) {
            return lemma_tc_output_step(ctx, pre, post, g);
        }
        let h = choose|h: TcCtaGhost| #[trigger] tc_cluster_inv(ctx, post, h);
        lemma_tc_full_step(ctx, pre, post, g, h);
        h
    };
    if epi_active(ctx, post) {
        lemma_tc_output_intro(ctx, post, h);
    }
    h
}

/// Finish one transfer in a single service step before polling a barrier.
proof fn lemma_tc_finish_load(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost) -> (out: (
    CtaState,
    TcCtaGhost,
))
    requires
        tc_loop_rules(ctx),
        tc_full_cta_inv(ctx, pre, g),
        !epi_active(ctx, pre),
        pre.pending_loads.len() > 0,
    ensures
        ({
            let (post, h) = out;
            &&& tc_step(ctx, pre, post)
            &&& tc_full_cta_inv(ctx, post, h)
            &&& post.pending_loads.len() < pre.pending_loads.len()
            &&& post.threads == pre.threads
        }),
{
    let (post, chunk, reads) = lemma_tma_service_exists(ctx, pre, g);
    lemma_exec_tma_service_raw(tc_step_env(ctx), pre, post, 0, chunk, reads);
    assert(post.pending_loads == pre.pending_loads.remove(0));
    assert(post.threads == pre.threads);
    assert(tc_step(ctx, pre, post)) by {
        reveal(cta_step);
        reveal(tc_inv_shapes);
        lemma_prologue_geo_facts(ctx);
        assert(cta_state_shapes(post, ctx.n_threads()));
    }
    let h = choose|h: TcCtaGhost| #[trigger] tc_cluster_inv(ctx, post, h);
    lemma_tc_full_step(ctx, pre, post, g, h);
    (post, h)
}

pub proof fn lemma_tc_canonical_drain(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost) -> (ext: Seq<
    CtaState,
>)
    requires
        tc_loop_rules(ctx),
        tc_run_inv(ctx, st, g),
    ensures
        tc_extension(ctx, st, ext),
    decreases
            tc_loop_remaining(ctx, st, g, ctx.n_threads()).0,
            tc_loop_remaining(ctx, st, g, ctx.n_threads()).1,
            st.pending_loads.len(),
{
    if epi_active(ctx, st) {
        return lemma_tc_output_drain(ctx, st, g);
    }
    let (post, h) = if st.pending_loads.len() > 0 {
        let (post, h) = lemma_tc_finish_load(ctx, st, g);
        lemma_tc_service_rank(ctx, st, post, g, h, ctx.n_threads());
        (post, h)
    } else {
        let t = lemma_tc_min_thread(ctx, st, g);
        let (post, a) = if st.threads[t].pc < ctx.plan.pcs.loop_hdr_pc {
            lemma_tc_start_step(ctx, st, g, t)
        } else if rescaling_in_range(ctx.plan.pcs, st.threads[t].pc) {
            lemma_tc_rescaling_progress(ctx, st, g, t)
        } else if ctx.geo().backend == TcBackend::Wgmma && hopper_pc(ctx, st.threads[t].pc) {
            lemma_tc_hopper_progress(ctx, st, g, t)
        } else if ctx.geo().backend == TcBackend::MmaSync && mma_in_range(
            ctx.plan.pcs,
            st.threads[t].pc,
        ) {
            let post = lemma_tc_mma_next(ctx, st, g, t);
            let h = choose|h: TcCtaGhost| #[trigger] tc_cluster_inv(ctx, post, h);
            lemma_tc_mma_progress(ctx, st, post, g, h, t);
            (post, h)
        } else {
            assert(tc_ring_pc(ctx.plan.pcs, st.threads[t].pc)) by {
                if ctx.geo().backend == TcBackend::Wgmma {
                    lemma_hopper_pcs_order(ctx);
                } else {
                    lemma_mma_ctx_facts(ctx);
                }
            }
            choose|post: CtaState, h: TcCtaGhost|
                #![trigger tc_forward_step(ctx, st, post, g, h)]
                tc_step(ctx, st, post) && tc_cta_inv(ctx, post, h) && tc_forward_step(
                    ctx,
                    st,
                    post,
                    g,
                    h,
                )
        };
        let h = choose|h: TcCtaGhost| #[trigger] tc_cluster_inv(ctx, post, h);
        lemma_tc_forward_transfer(ctx, st, post, g, a, h);
        lemma_tc_full_step(ctx, st, post, g, h);
        lemma_tc_forward_rank(ctx, st, post, g, h);
        (post, h)
    };
    if epi_active(ctx, post) {
        lemma_tc_output_intro(ctx, post, h);
    }
    let tail = lemma_tc_canonical_drain(ctx, post, h);
    lemma_tc_prepend(ctx, st, post, tail);
    seq![st] + tail
}

pub proof fn lemma_tc_prefix_safe(ctx: TcCtaCtx, run: Seq<CtaState>) -> (g: TcCtaGhost)
    requires
        ctx.wf(),
        tc_loop_rules(ctx),
        tc_prefix(ctx, run),
    ensures
        run.len() >= 1,
        tc_cta_inv(ctx, run.last(), g),
        tc_safe(ctx, run.last()),
        exists|ext: Seq<CtaState>| #[trigger] tc_extension(ctx, run.last(), ext),
{
    let g = lemma_tc_prefix_inv(ctx, run);
    let st = run.last();
    if epi_active(ctx, st) {
        lemma_epi_live(ctx);
        lemma_epi_state_safe(ctx, st, g);
    } else {
        lemma_tc_state_safe(ctx, st, g);
    }
    let ext = lemma_tc_canonical_drain(ctx, st, g);
    assert(tc_extension(ctx, run.last(), ext));
    g
}

} // verus!
