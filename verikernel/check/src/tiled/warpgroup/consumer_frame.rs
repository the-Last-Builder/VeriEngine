//! $O(|PC_C|)$ step preservation for Consumer WG `1..W` (owned by Worker B `@wg-consumer`).
use super::plan_extract::*;
use super::slot_ownership::*;
use super::{WgCtx, WgPlan};
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Consumer single-thread step (`t >= 128` after prologue `BarSync`) preserves `wg_cta_inv`.
pub proof fn lemma_consumer_single_step(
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
        g.bar_done,
        128 <= t < ctx.n_threads(),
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

/// Consumer warp collective step (`StMatrixX4B16`, `w >= 4`) preserves `wg_cta_inv`.
pub proof fn lemma_consumer_warp_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    w: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        4 <= w && 32 * w + 32 <= ctx.n_threads(),
        exists|pc: nat|
            cta_step_warp(
                &ctx.l,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                post,
                w,
                pc,
            ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    arbitrary()
}

/// Consumer warpgroup collective step (`SetMaxNReg(inc)`, `Wgmma*`, `wg >= 1`) preserves `wg_cta_inv`.
pub proof fn lemma_consumer_wg_step(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    wg: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        exists|pc: nat|
            cta_step_warpgroup(&ctx.l, ctx.svc, ctx.c, ctx.place(), ctx.lines(), pre, post, wg, pc),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    arbitrary()
}

} // verus!
