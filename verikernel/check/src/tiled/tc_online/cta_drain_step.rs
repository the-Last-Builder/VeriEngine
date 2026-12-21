//! Model steps classified by their participants.
use super::cta_ctx::*;
use super::cta_drain_phase::*;
use super::cta_epi_bar::*;
use super::cta_epi_read::*;
use super::cta_epi_retire::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_vt_rows::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub open spec fn tc_service_step(ctx: TcCtaCtx, pre: CtaState, post: CtaState, idx: int) -> bool {
    exists|chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(&ctx.s, &ctx.l, &ctx.inp, ctx.members(), pre, post, idx, chunk, reads)
}

pub open spec fn tc_group_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    wg: int,
    pc: nat,
) -> bool {
    cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, wg, pc)
}

pub proof fn lemma_tc_step_cases(ctx: TcCtaCtx, pre: CtaState, post: CtaState)
    requires
        tc_step(ctx, pre, post),
        ctx.members().len() > 0,
    ensures
        cta_state_shapes(pre, ctx.members().len()),
        cta_state_shapes(post, ctx.members().len()),
        (exists|t: int|
            0 <= t < ctx.members().len() && #[trigger] tc_step_env(ctx).step_single(pre, post, t))
            || (exists|pc: nat| #[trigger] cta_step_block(ctx, pre, post, pc)) || (exists|i: int|
         #[trigger]
            tc_service_step(ctx, pre, post, i)) || (exists|i: int| #[trigger]
            epi_read_step(ctx, pre, post, i)) || (exists|i: int| #[trigger]
            epi_retire_step(ctx, pre, post, i)) || (exists|w: int, pc: nat| #[trigger]
            hopper_vt_env(ctx).step_warp(pre, post, w, pc)) || (exists|w: int, pc: nat| #[trigger]
            tc_group_step(ctx, pre, post, w, pc)),
{
    reveal(cta_step);
    assert forall|t: int|
        0 <= t < ctx.members().len() && #[trigger] cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            post,
            t,
        ) implies tc_step_env(ctx).step_single(pre, post, t) by {}
    assert forall|i: int, chunk: u32, reads: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_service(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members(),
            pre,
            post,
            i,
            chunk,
            reads,
        ) implies tc_service_step(ctx, pre, post, i) by {}
    assert forall|i: int, b: Seq<Seq<int>>, v: Seq<Cut>| #[trigger]
        cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, i, b, v) implies epi_read_step(
        ctx,
        pre,
        post,
        i,
    ) by {}
    assert forall|i: int, ev: Seq<MemoryEvent>| #[trigger]
        cta_step_tma_retire(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.members(),
            pre,
            post,
            i,
            ev,
        ) implies epi_retire_step(ctx, pre, post, i) by {}
    assert forall|w: int, pc: nat| #[trigger]
        cta_step_warp(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members(),
            pre,
            post,
            w,
            pc,
        ) implies hopper_vt_env(ctx).step_warp(pre, post, w, pc) by {}
    assert forall|w: int, pc: nat| #[trigger]
        cta_step_warpgroup(
            &ctx.l,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            pre,
            post,
            w,
            pc,
        ) implies tc_group_step(ctx, pre, post, w, pc) by {}
    if ctx.members().len() > 0 {
        let pc = pre.threads[0].pc;
        if cta_step_block(ctx, pre, post, pc) {
        }
    }
}

pub proof fn lemma_tc_warp_scope(ctx: TcCtaCtx, pre: CtaState, post: CtaState, w: int, pc: nat)
    requires
        cta_state_shapes(pre, ctx.members().len()),
        hopper_vt_env(ctx).step_warp(pre, post, w, pc),
    ensures
        0 <= w && 32 * w + 32 <= ctx.members().len(),
        pc < ctx.lines().len(),
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warp),
        forall|l: int| 0 <= l < 32 ==> (#[trigger] pre.threads[32 * w + l]).pc == pc,
{
    reveal(cta_step_warp);
    let lanes = pre.threads.subrange(32 * w, 32 * w + 32);
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] pre.threads[32 * w + l]).pc == pc by {
        assert(lanes[l] == pre.threads[32 * w + l]);
    }
}

pub proof fn lemma_tc_group_scope(ctx: TcCtaCtx, pre: CtaState, post: CtaState, w: int, pc: nat)
    requires
        tc_group_step(ctx, pre, post, w, pc),
    ensures
        0 <= w && 128 * w + 128 <= pre.threads.len(),
        pc < ctx.lines().len(),
        line_in_scope(ctx.lines()[pc as int], CollectiveScope::Warpgroup),
        forall|l: int| 0 <= l < 128 ==> (#[trigger] pre.threads[128 * w + l]).pc == pc,
{
    reveal(cta_step_warpgroup);
    let lanes = pre.threads.subrange(128 * w, 128 * w + 128);
    assert forall|l: int| 0 <= l < 128 implies (#[trigger] pre.threads[128 * w + l]).pc == pc by {
        assert(lanes[l] == pre.threads[128 * w + l]);
    }
}

} // verus!
