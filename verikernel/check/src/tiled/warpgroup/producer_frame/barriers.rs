//! Binding and separation of all ring barriers and the optional epilogue barrier.
use super::super::plan_geo::*;
use super::super::WgEpiloguePlan;
use super::*;
use crate::tiled::pipeline::sym_val::region_base_addr;
use verikernel_model::launch::placement;

verus! {

pub open spec fn barrier_addr(ctx: WgCtx, plan: WgPlan, addr: int) -> bool {
    let lay = plan.layout;
    (exists|si: nat|
        #![trigger lay.full_bar_addr(&ctx.l,ctx.place(),si)]
        #![trigger lay.empty_bar_addr(&ctx.l,ctx.place(),si)]
        si < lay.stages as nat && (addr == lay.full_bar_addr(&ctx.l, ctx.place(), si) || addr
            == lay.empty_bar_addr(&ctx.l, ctx.place(), si))) || match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, .. } => addr == region_base_addr(
            &ctx.l,
            ctx.place(),
            epi_bar_region,
        )->Some_0,
        _ => false,
    }
}

proof fn lemma_bar_region(ctx: WgCtx, plan: WgPlan, id: u32, si: nat)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        ((id == plan.layout.full_region || id == plan.layout.empty_region) && si
            < plan.layout.stages as nat) || (plan.epilogue is TmaStoreS2g && id
            == plan.epilogue->TmaStoreS2g_epi_bar_region && si == 0),
    ensures
        placement::general_binding(&ctx.l, ctx.place(), id) is Some,
        ({
            let a = region_base_addr(&ctx.l, ctx.place(), id)->Some_0 + 8 * si;
            let arena = placement::general_binding(
                &ctx.l,
                ctx.place(),
                plan.layout.arena_region,
            )->Some_0;
            &&& 8 * si + 8 <= placement::general_binding(&ctx.l, ctx.place(), id)->Some_0.bytes
            &&& a % 8 == 0
            &&& smem_span_bound(&ctx.l, ctx.place(), a, 8)
            &&& !spans_overlap(a, 8, arena.base as int, arena.bytes)
        }),
{
    reveal(wg_plan_valid);
    reveal(wg_layout_valid);
    reveal(WgCtx::wf);
    let lay = plan.layout;
    assert(placement::general_admissible(&ctx.l, ctx.place()));
    let bytes = if id == lay.full_region || id == lay.empty_region {
        8 * (lay.stages as nat)
    } else {
        8nat
    };
    lemma_wg_shared_binding(&ctx.l, ctx.place(), id, 8, bytes, 1048576);
    lemma_wg_slot_spans_disjoint(&ctx.s, &ctx.p, &ctx.l, ctx.place(), plan);
    lemma_wg_distinct_regions_disjoint(&ctx.l, ctx.place(), id, lay.arena_region);
}

pub proof fn lemma_bar_addr(ctx: WgCtx, plan: WgPlan, addr: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        barrier_addr(ctx, plan, addr),
    ensures
        addr % 8 == 0,
        smem_span_bound(&ctx.l, ctx.place(), addr, 8),
        ({
            let arena = placement::general_binding(
                &ctx.l,
                ctx.place(),
                plan.layout.arena_region,
            )->Some_0;
            !spans_overlap(addr, 8, arena.base as int, arena.bytes)
        }),
{
    let lay = plan.layout;
    if plan.epilogue is TmaStoreS2g && addr == region_base_addr(
        &ctx.l,
        ctx.place(),
        plan.epilogue->TmaStoreS2g_epi_bar_region,
    )->Some_0 {
        lemma_bar_region(ctx, plan, plan.epilogue->TmaStoreS2g_epi_bar_region, 0);
    } else {
        let si = choose|si: nat|
            #![trigger lay.full_bar_addr(&ctx.l,ctx.place(),si)]
            #![trigger lay.empty_bar_addr(&ctx.l,ctx.place(),si)]
            si < lay.stages as nat && (addr == lay.full_bar_addr(&ctx.l, ctx.place(), si) || addr
                == lay.empty_bar_addr(&ctx.l, ctx.place(), si));
        lemma_bar_region(ctx, plan, lay.full_region, si);
        lemma_bar_region(ctx, plan, lay.empty_region, si);
    }
}

pub proof fn lemma_epi_bar(ctx: WgCtx, plan: WgPlan, id: u32)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        plan.epilogue is TmaStoreS2g,
        id == plan.epilogue->TmaStoreS2g_epi_bar_region,
    ensures
        placement::general_binding(&ctx.l, ctx.place(), id) is Some,
        placement::general_binding(&ctx.l, ctx.place(), id)->Some_0.bytes >= 8,
{
    lemma_bar_region(ctx, plan, id, 0);
}

pub proof fn lemma_ring_bar(ctx: WgCtx, plan: WgPlan, si: nat)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        si < plan.layout.stages as nat,
    ensures
        ({
            let fm = plan.layout.full_bar_addr(&ctx.l, ctx.place(), si);
            let em = plan.layout.empty_bar_addr(&ctx.l, ctx.place(), si);
            &&& barrier_addr(ctx, plan, fm) && barrier_addr(ctx, plan, em)
            &&& smem_span_bound(&ctx.l, ctx.place(), fm, 8) && fm % 8 == 0
            &&& smem_span_bound(&ctx.l, ctx.place(), em, 8) && em % 8 == 0
        }),
{
    lemma_bar_region(ctx, plan, plan.layout.full_region, si);
    lemma_bar_region(ctx, plan, plan.layout.empty_region, si);
}

} // verus!
