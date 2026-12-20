//! Universal prefix induction, canonical finite drain schedule (`exists|ext| cta_extension`),
//! and terminal family satisfaction (`kernel_satisfies_spec`) (owned by Worker B `@wg-consumer`).
pub mod tile_owner;

use super::plan_valid::*;
use super::slot_ownership::*;
use super::{WgCtx, WgPlan};
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Universal invariant & safety over every reachable CTA execution prefix.
pub proof fn lemma_wg_prefix_inv(ctx: WgCtx, plan: WgPlan, run: Seq<CtaState>) -> (g: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        cta_prefix(&ctx.s, &ctx.p, &ctx.l, &ctx.inp, ctx.svc, ctx.c, ctx.members, ctx.mem, run),
    ensures
        wg_cta_inv(ctx, plan, run.last(), g),
        cta_state_safe(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.svc,
            ctx.c,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            run.last(),
        ),
{
    arbitrary()
}

/// Canonical finite drain schedule from any invariant CTA state to `cta_terminal`.
pub proof fn lemma_wg_canonical_drain(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
    ensures
        exists|ext: Seq<CtaState>| #[trigger]
            cta_extension(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.svc,
                ctx.c,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                st,
                ext,
            ),
{
    arbitrary()
}

/// Top-level satisfaction theorem connecting a valid `WgPlan` to `kernel_satisfies_spec`.
pub proof fn lemma_wg_plan_satisfies_spec(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: WgPlan,
)
    requires
        wg_plan_valid(s, p, l, plan),
    ensures
        verikernel_model::satisfaction::kernel_satisfies_spec(s, p, l),
{
    arbitrary()
}

} // verus!
