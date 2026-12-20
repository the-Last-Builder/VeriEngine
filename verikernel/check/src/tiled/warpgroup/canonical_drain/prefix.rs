//! Transition inversion and prefix induction for a single CTA.
use super::super::consumer_frame::dispatch::*;
use super::super::consumer_frame::*;
use super::super::plan_valid::*;
use super::super::producer_frame::*;
use super::super::slot_ownership::*;
use super::super::{WgCtx, WgPlan};
use verikernel_model::ir::{FlatPtxLine, KernelInst};
use verikernel_model::operational::MemoryEvent;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use vstd::prelude::*;

verus! {

proof fn lemma_step(ctx: WgCtx, plan: WgPlan, pre: CtaState, post: CtaState, g: WgGhost) -> (g2:
    WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
        ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    lemma_producer_or_prologue_safe(ctx, plan, pre, g);
    cons_helpers::lemma_wg_layout_dims(ctx, plan);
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
        if is_prologue_or_producer_thread(plan, g, t) {
            lemma_producer_or_prologue_single_step(ctx, plan, pre, post, g, t)
        } else {
            lemma_consumer_single_step(ctx, plan, pre, post, g, t)
        }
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
        lemma_slot_tma_service(ctx, plan, pre, post, g, idx)
    } else if exists|idx: int, sb: Seq<Seq<int>>, si: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, sb, si) {
        let (idx, sb, si) = choose|idx: int, sb: Seq<Seq<int>>, si: Seq<Cut>| #[trigger]
            cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, sb, si);
        lemma_epi_tma_read(ctx, plan, pre, post, g, idx)
    } else if exists|idx: int, written: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, written) {
        let (idx, written) = choose|idx: int, written: Seq<MemoryEvent>| #[trigger]
            cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, written);
        lemma_epi_tma_retire(ctx, plan, pre, post, g, idx)
    } else if exists|w: int, pc: nat| #[trigger]
        cta_step_warp(&ctx.l, ctx.svc, ctx.c, place, lines, ctx.members, pre, post, w, pc) {
        let (w, pc) = choose|w: int, pc: nat| #[trigger]
            cta_step_warp(&ctx.l, ctx.svc, ctx.c, place, lines, ctx.members, pre, post, w, pc);
        lemma_warp_scope(ctx, pre, post, w, pc);
        lemma_consumer_warp_frame(ctx, plan, pre, post, g, w)
    } else if exists|wg: int, pc: nat| #[trigger]
        cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, place, lines, pre, post, wg, pc) {
        let (wg, pc) = choose|wg: int, pc: nat| #[trigger]
            cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, place, lines, pre, post, wg, pc);
        lemma_wg_scope(ctx, pre, post, wg, pc);
        if wg == 0 {
            lemma_producer_wg_step(ctx, plan, pre, post, g, pc)
        } else {
            lemma_consumer_wg_step(ctx, plan, pre, post, g, wg)
        }
    } else {
        let pc = choose|pc: nat|
            pc < lines.len() && (#[trigger] lines[pc as int]) == (FlatPtxLine::Inst {
                inst: KernelInst::BarSync,
            }) && (forall|t: int|
                0 <= t < n ==> (#[trigger] pre.threads[t]).pc == pc && pre.bar_epoch[t]
                    == pre.bar_epoch[0] && pre.block_branch_history[t]
                    == pre.block_branch_history[0]);
        lemma_prologue_bar_sync_step(ctx, plan, pre, post, g, pc)
    }
}

pub proof fn lemma_prefix(ctx: WgCtx, plan: WgPlan, run: Seq<CtaState>) -> (g: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        cta_prefix(&ctx.s, &ctx.p, &ctx.l, &ctx.inp, ctx.svc, ctx.c, ctx.members, ctx.mem, run),
    ensures
        wg_cta_inv(ctx, plan, run.last(), g),
    decreases run.len(),
{
    reveal(cta_prefix);
    if run.len() == 1 {
        lemma_wg_init_inv(ctx, plan)
    } else {
        let prefix = run.drop_last();
        assert forall|i: int| 0 <= i && i + 1 < prefix.len() implies cta_step(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            #[trigger] prefix[i],
            prefix[i + 1],
        ) by {
            assert(prefix[i] == run[i] && prefix[i + 1] == run[i + 1]);
        }
        let g = lemma_prefix(ctx, plan, prefix);
        assert(prefix.last() == run[run.len() - 2]);
        lemma_step(ctx, plan, prefix.last(), run.last(), g)
    }
}

} // verus!
