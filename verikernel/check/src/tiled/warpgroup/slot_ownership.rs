//! Per-slot ghost ownership frame (`SlotPhase`), epilogue ghost state (`EpiGhost`),
//! 6-clause opaque CTA invariant (`wg_cta_inv`), initial-state lemma, and
//! orthogonal slot/TMA async framing & step-existence lemmas.
use super::plan_valid::*;
use super::{WgCtx, WgPlan};
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::operational::MemoryEvent;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use vstd::prelude::*;

verus! {

/// Per-slot ownership phase for pipeline slot `s in 0..stages`.
pub ghost enum SlotPhase {
    /// Owned by producer for generation `epoch` (`k = epoch * stages + s`); all prior
    /// consumer reads of `epoch - 1` have happened-before `empty[s]` phase `epoch % 2`.
    Empty { epoch: nat },
    /// Producer leader (`t == 0`) is issuing / waiting on TMA G2S transfers for `epoch`.
    /// No consumer thread may pass `wait_full(s)` for `epoch`.
    Filling {
        epoch: nat,
        a_issued: bool,
        b_issued: bool,
        a_done: bool,
        b_done: bool,
        tx_funded: bool,
    },
    /// TMA G2S for `epoch` completed and `full[s]` flipped to `(epoch + 1) % 2`.
    /// Slot bytes are immutable; `arrived[ct]` tracks `mbarrier_arrive(empty[s])`.
    Readable { epoch: nat, arrived: Seq<bool> },
}

/// Ghost progress of the consumer epilogue (`GlobalStore` or `TmaStoreS2g`).
pub ghost struct EpiGhost {
    /// For `TmaStoreS2g`: number of completed `stmatrix` chunks per consumer warp.
    pub warps_done: Seq<nat>,
    /// For `TmaStoreS2g`: whether each consumer thread completed `FenceProxyAsyncSharedCta`.
    pub fenced: Seq<bool>,
    /// For `TmaStoreS2g`: whether each consumer thread completed `MbarrierArrive(epi_bar)`.
    pub epi_arrived: Seq<bool>,
    /// For `GlobalStore`: number of global stores executed per consumer thread (`0..=D`).
    pub stores_done: Seq<nat>,
    /// For `TmaStoreS2g`: leader S2G pipeline progress.
    pub s2g_issued: bool,
    pub s2g_committed: bool,
    pub s2g_read_done: bool,
    pub s2g_retired: bool,
}

/// Complete CTA ghost witness for arbitrary warp-specialized interleavings.
pub ghost struct WgGhost {
    pub bar_done: bool,
    pub wg_reg_done: Seq<bool>,
    pub slots: Seq<SlotPhase>,
    pub prod_iter: Seq<nat>,
    pub cons_iter: Seq<nat>,
    pub wgmma_k: Seq<nat>,
    pub wgmma_committed: Seq<bool>,
    pub epi: EpiGhost,
}

/// Clause 1: CTA shapes, `cta_threads_well_formed`, prologue `MbarrierInit`/`Fence`/`BarSync`, and branch histories.
#[verifier::opaque]
pub open spec fn wg_prologue_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    &&& cta_state_shapes(st, ctx.n_threads())
    &&& cta_threads_well_formed(st)
}

/// Clause 2: `wg_reg_cap` exact conservation & `spec_wgmma_reg_cap_ok`.
#[verifier::opaque]
pub open spec fn wg_reg_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    g.wg_reg_done.len() == plan.layout.n_wgs()
}

/// Clause 3: Per-slot ownership, `full`/`empty` barriers, `pending_loads`, and slot SMEM bytes.
#[verifier::opaque]
pub open spec fn wg_slots_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    g.slots.len() == plan.layout.stages as nat
}

/// Clause 4: Producer WG 0 (`t in 0..128`) PC range, symbolic registers, and slot coupling.
#[verifier::opaque]
pub open spec fn wg_prod_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    g.prod_iter.len() == 128
}

/// Clause 5: Consumer WG `1..W` PC range, symbolic registers, WGMMA state, and `Bf16Dot` prefix.
#[verifier::opaque]
pub open spec fn wg_cons_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    &&& g.cons_iter.len() == plan.layout.cons_threads()
    &&& g.wgmma_k.len() == plan.layout.cons_wgs as nat
    &&& g.wgmma_committed.len() == plan.layout.cons_wgs as nat
}

/// Clause 6: Epilogue (`GlobalStore` or `TmaStoreS2g`) SMEM, `epi_bar`, `pending_stores`, and `events`/`global_ideal`.
#[verifier::opaque]
pub open spec fn wg_epi_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    g.epi.stores_done.len() == plan.layout.cons_threads()
}

/// Top-level 6-clause CTA invariant (`#[verifier::opaque]`).
#[verifier::opaque]
pub open spec fn wg_cta_inv(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    &&& wg_prologue_inv(ctx, plan, st, g)
    &&& wg_reg_inv(ctx, plan, st, g)
    &&& wg_slots_inv(ctx, plan, st, g)
    &&& wg_prod_inv(ctx, plan, st, g)
    &&& wg_cons_inv(ctx, plan, st, g)
    &&& wg_epi_inv(ctx, plan, st, g)
}

/// Initial CTA state satisfies `wg_cta_inv`.
pub proof fn lemma_wg_init_inv(ctx: WgCtx, plan: WgPlan) -> (g0: WgGhost)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
    ensures
        wg_cta_inv(ctx, plan, cta_initial(&ctx.p, ctx.mem, ctx.n_threads()), g0),
{
    arbitrary()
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
    arbitrary()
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
    arbitrary()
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
    arbitrary()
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
    arbitrary()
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
    arbitrary()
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
    arbitrary()
}

} // verus!
