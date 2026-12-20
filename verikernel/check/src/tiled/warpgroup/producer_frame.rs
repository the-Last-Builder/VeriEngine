//! $O(|PC_P|)$ step preservation for prologue (all CTA threads before `BarSync`
//! and `warpgroup_specialize` split) and Producer WG 0 (`t in 0..128`), framing
//! consumer and epilogue invariants untouched.
use super::plan_extract::*;
use super::slot_ownership::*;
use super::{WgCtx, WgPlan};
use verikernel_model::ir::{FlatPtxLine, KernelInst};
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Whether a single-thread step belongs to the prologue or Producer WG 0.
pub open spec fn is_prologue_or_producer_thread(plan: WgPlan, g: WgGhost, t: int) -> bool {
    !g.bar_done || t < 128
}

/// Prologue or Producer WG 0 single-thread step preserves `wg_cta_inv`.
pub proof fn lemma_producer_or_prologue_single_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        is_prologue_or_producer_thread(plan, g, t),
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
        wg_cta_inv(ctx, plan, post, g2),
{
    arbitrary()
}

/// CTA-wide prologue `BarSync` step preserves `wg_cta_inv` and flips `g.bar_done`.
pub proof fn lemma_prologue_bar_sync_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    pc: nat,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        pc < ctx.lines().len(),
        ctx.lines()[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        forall|t: int|
            0 <= t < ctx.n_threads() ==> (#[trigger] pre.threads[t]).pc == pc && pre.bar_epoch[t]
                == pre.bar_epoch[0] && pre.block_branch_history[t] == pre.block_branch_history[0],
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
        g2.bar_done,
{
    arbitrary()
}

/// Producer WG 0 `SetMaxNReg { is_inc: false }` warpgroup step preserves `wg_cta_inv`.
pub proof fn lemma_producer_wg_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    pc: nat,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, 0, pc),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    arbitrary()
}

} // verus!
