//! Completing a pending asynchronous transfer advances the schedule even at fixed PCs.
use super::super::consumer_frame::cons_helpers::*;
use super::super::consumer_frame::cons_wgmma_sync::*;
use super::super::consumer_frame::dispatch::*;
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::producer_frame::*;
use super::super::slot_ownership::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use super::credit::*;
use super::rank::*;
use super::selection::*;
use verimath_model::analysis::Cut;
verus! {

proof fn lemma_queue_frame(ctx: WgCtx, pre: CtaState, post: CtaState, t: int)
    requires
        0 <= t < ctx.n_threads(),
        cta_state_shapes(pre, ctx.n_threads()),
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            t,
        ),
    ensures
        post.pending_loads.len() >= pre.pending_loads.len(),
        store_rank(post) >= store_rank(pre),
{
    reveal(cta_step_single_thread);
    reveal(spec_bulk_commit_stores);
    if let FlatPtxLine::Inst { inst } = ctx.lines()[pre.threads[t].pc as int] {
        match inst {
            KernelInst::BulkCommitGroup => {},
            KernelInst::TmaStoreS2G { .. } => {},
            _ => {},
        }
    }
}

#[verifier::rlimit(40)]
proof fn lemma_service_frame(ctx: WgCtx, pre: CtaState, post: CtaState)
    requires
        step(ctx, pre, post),
        ctx.members.len() == ctx.n_threads(),
        post.pending_loads.len() < pre.pending_loads.len() || store_rank(post) < store_rank(pre),
    ensures
        (forall|i: int|
            0 <= i < ctx.n_threads() ==> (#[trigger] post.threads[i]).pc == pre.threads[i].pc
                && post.threads[i].p == pre.threads[i].p),
        nonincreasing(pre, post),
        post.pending_loads.len() <= pre.pending_loads.len(),
{
    let lines = ctx.lines();
    let place = ctx.place();
    let n = ctx.n_threads();
    reveal(cta_step);
    if exists|t: int|
        0 <= t < n && #[trigger] cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            place,
            lines,
            ctx.members,
            pre,
            post,
            t,
        ) {
        let t = choose|t: int|
            0 <= t < n && #[trigger] cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                place,
                lines,
                ctx.members,
                pre,
                post,
                t,
            );
        lemma_queue_frame(ctx, pre, post, t);
    } else if exists|idx: int, chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, chunk, reads) {
        let (idx, chunk, reads) = choose|idx: int, chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
            cta_step_tma_service(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.members,
                pre,
                post,
                idx,
                chunk,
                reads,
            );
        reveal(cta_step_tma_service);
        assert(post.threads == pre.threads);
    } else if exists|idx: int, sb: Seq<Seq<int>>, si: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, sb, si) {
        let (idx, sb, si) = choose|idx: int, sb: Seq<Seq<int>>, si: Seq<Cut>| #[trigger]
            cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, sb, si);
        reveal(cta_step_tma_store_read);
        assert(post.threads == pre.threads);
    } else if exists|idx: int, written: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, written) {
        let (idx, written) = choose|idx: int, written: Seq<MemoryEvent>| #[trigger]
            cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, written);
        reveal(cta_step_tma_retire);
        assert(forall|i: int|
            0 <= i < ctx.n_threads() ==> (#[trigger] post.threads[i]).pc == pre.threads[i].pc
                && post.threads[i].p == pre.threads[i].p);
    } else if exists|w: int, pc: nat| #[trigger]
        cta_step_warp(&ctx.l, ctx.svc, ctx.c, place, lines, ctx.members, pre, post, w, pc) {
        let (w, pc) = choose|w: int, pc: nat| #[trigger]
            cta_step_warp(&ctx.l, ctx.svc, ctx.c, place, lines, ctx.members, pre, post, w, pc);
        reveal(cta_step_warp);
        assert(false);
    } else if exists|wg: int, pc: nat| #[trigger]
        cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, place, lines, pre, post, wg, pc) {
        let (wg, pc) = choose|wg: int, pc: nat| #[trigger]
            cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, place, lines, pre, post, wg, pc);
        reveal(cta_step_warpgroup);
        assert(false);
    } else {
        assert(false);
    }
}

pub open spec fn serviceable(pre: CtaState) -> bool {
    pre.pending_loads.len() > 0 || (pre.pending_stores.len() > 0 && (
    !pre.pending_stores[0].smem_read_done || pre.pending_stores[0].group_id is Some))
}

pub proof fn lemma_service_step(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost) -> (res: (
    CtaState,
    WgGhost,
))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        serviceable(pre),
    ensures
        advances(ctx, plan, pre, g, res.0, res.1),
{
    lemma_cons_wg_pc_order(ctx, plan);
    assert(pre.pending_stores.len() <= 1) by {
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        reveal(wg_prologue_inv);
    }
    let (post, g2) = if pre.pending_loads.len() > 0 {
        lemma_pending_load_can_service(ctx, plan, pre, g, 0)
    } else if !pre.pending_stores[0].smem_read_done {
        lemma_pending_store_can_read(ctx, plan, pre, g, 0)
    } else {
        lemma_pending_store_can_retire(ctx, plan, pre, g, 0)
    };
    lemma_service_frame(ctx, pre, post);
    lemma_thread(ctx, plan, pre, g, 0);
    lemma_thread(ctx, plan, post, g2, 0);
    lemma_same_pc(ctx, plan, pre, post);
    if g.bar_done {
        lemma_credit(ctx, plan, pre, g, post);
    }
    (post, g2)
}

} // verus!
