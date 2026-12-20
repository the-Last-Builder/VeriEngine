//! Initial-state establishment and async TMA G2S / S2G preservation & step-existence
//! lemmas for the 6-clause opaque CTA invariant (`wg_cta_inv`).
pub mod frame_cons;
pub mod frame_helpers;
pub mod init;
pub mod tma_g2s;
pub mod tma_g2s_facts;
pub mod tma_g2s_pack;
pub mod tma_g2s_rem0;
pub mod tma_g2s_slot_self;
pub mod tma_g2s_slots;
pub mod tma_g2s_witness;
pub mod tma_helpers;
pub mod tma_s2g_read;
pub mod tma_s2g_retire;

pub use super::slot_inv_base::*;
pub use super::slot_inv_cons::*;
pub use super::slot_inv_ring::*;
use super::plan_valid::*;
use super::{WgCtx, WgPlan};
use verikernel_model::operational::MemoryEvent;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use vstd::prelude::*;

verus! {

/// Initial CTA state satisfies `wg_cta_inv`.
pub proof fn lemma_wg_init_inv(ctx: WgCtx, plan: WgPlan) -> (g0: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        wg_cta_inv(ctx, plan, cta_initial(&ctx.p, ctx.mem, ctx.n_threads()), g0),
{
    init::lemma_wg_init_inv_impl(ctx, plan)
}

/// Async TMA G2S load service preserves `wg_cta_inv` (purely local transition on one slot).
pub proof fn lemma_slot_tma_service(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    idx: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        exists|chunk: u32, reads: Seq<MemoryEvent>|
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
            ),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    tma_g2s::lemma_slot_tma_service_impl(ctx, plan, pre, post, g, idx)
}

/// Step-existence helper for `canonical_drain`: any pending TMA G2S load can be fully serviced.
pub proof fn lemma_pending_load_can_service(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    idx: int,
) -> (res: (CtaState, WgGhost))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_loads.len(),
    ensures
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
            res.0,
        ),
        wg_cta_inv(ctx, plan, res.0, res.1),
        res.0.pending_loads.len() < pre.pending_loads.len(),
{
    tma_g2s::lemma_pending_load_can_service_impl(ctx, plan, pre, g, idx)
}

/// Async TMA S2G Phase-1 shared-memory read snapshot preserves `wg_cta_inv`.
pub proof fn lemma_epi_tma_read(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    idx: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        exists|sb: Seq<Seq<int>>, si: Seq<Cut>|
            cta_step_tma_store_read(&ctx.s, &ctx.l, pre, post, idx, sb, si),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    tma_s2g_read::lemma_epi_tma_read_impl(ctx, plan, pre, post, g, idx)
}

/// Step-existence helper for `canonical_drain`: any unread pending TMA S2G store can complete Phase 1.
pub proof fn lemma_pending_store_can_read(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    idx: int,
) -> (res: (CtaState, WgGhost))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_stores.len(),
        !pre.pending_stores[idx].smem_read_done,
    ensures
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
            res.0,
        ),
        wg_cta_inv(ctx, plan, res.0, res.1),
        res.0.pending_stores[idx].smem_read_done,
{
    tma_s2g_read::lemma_pending_store_can_read_impl(ctx, plan, pre, g, idx)
}

/// Async TMA S2G Phase-2 global-memory retirement preserves `wg_cta_inv`.
pub proof fn lemma_epi_tma_retire(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    idx: int,
) -> (g2: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        exists|written: Seq<MemoryEvent>|
            cta_step_tma_retire(&ctx.s, &ctx.l, &ctx.inp, ctx.members, pre, post, idx, written),
    ensures
        wg_cta_inv(ctx, plan, post, g2),
{
    tma_s2g_retire::lemma_epi_tma_retire_impl(ctx, plan, pre, post, g, idx)
}

/// Step-existence helper for `canonical_drain`: any committed read-done TMA S2G store can retire.
pub proof fn lemma_pending_store_can_retire(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    g: WgGhost,
    idx: int,
) -> (res: (CtaState, WgGhost))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= idx < pre.pending_stores.len(),
        pre.pending_stores[idx].smem_read_done,
        pre.pending_stores[idx].group_id is Some,
    ensures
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
            res.0,
        ),
        wg_cta_inv(ctx, plan, res.0, res.1),
        res.0.pending_stores.len() < pre.pending_stores.len(),
{
    tma_s2g_retire::lemma_pending_store_can_retire_impl(ctx, plan, pre, g, idx)
}

} // verus!
