//! Barrier generations bound the number of loop iterations that a CTA can complete.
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

use super::rank::*;
use super::selection::*;
verus! {

pub open spec fn nonincreasing(pre: CtaState, post: CtaState) -> bool {
    forall|a: int|
        pre.barriers.dom().contains(a) ==> {
            let b = pre.barriers[a];
            let next = #[trigger] post.barriers[a];
            (next.generation == b.generation && next.pending <= b.pending) || (next.generation
                == b.generation + 1 && next.pending == b.expected)
        }
}

pub open spec fn arrived(pre: CtaState, post: CtaState) -> bool {
    exists|a: int|
        pre.barriers.dom().contains(a) && {
            let b = pre.barriers[a];
            let next = #[trigger] post.barriers[a];
            next.generation > b.generation || next.pending < b.pending
        }
}

pub proof fn lemma_lap_bound(k: nat, s: nat, si: nat)
    requires
        s >= 2,
        si < s,
    ensures
        slot_laps_done(k, s, si) <= k,
    decreases k,
{
    if k > 0 {
        lemma_lap_bound((k - 1) as nat, s, si);
        lemma_slot_laps_step((k - 1) as nat, s, si);
    }
}

proof fn lemma_ring_bounds(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost, si: nat)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, st, g),
        g.bar_done,
        si < plan.layout.stages,
    ensures
        ({
            let l = plan.layout;
            let f = l.full_bar_addr(&ctx.l, ctx.place(), si);
            let e = l.empty_bar_addr(&ctx.l, ctx.place(), si);
            &&& st.barriers[f].generation <= l.trips() && st.barriers[e].generation <= l.trips()
            &&& st.barriers[f].expected <= 2048 && st.barriers[e].expected <= 2048
            &&& st.barriers.dom().contains(f) && st.barriers.dom().contains(e)
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    lemma_thread(ctx, plan, st, g, 0);
    let l = plan.layout;
    let p = plan.pcs;
    let f = l.full_bar_addr(&ctx.l, ctx.place(), si);
    let n = wg_prod_issued_k(p, g, st, 0);
    assert(n <= l.trips());
    lemma_lap_bound(n, l.stages as nat, si);
    reveal(wg_cta_inv);
    reveal(wg_prologue_inv);
    reveal(wg_slots_inv);
    assert(st.barriers[f].expected == 1);
    assert(st.barriers[f].generation <= slot_laps_done(n, l.stages as nat, si));
}

pub proof fn lemma_credit(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, post: CtaState)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        nonincreasing(pre, post),
    ensures
        credit(ctx, plan, post) <= credit(ctx, plan, pre),
        arrived(pre, post) ==> credit(ctx, plan, post) < credit(ctx, plan, pre),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let l = plan.layout;
    let s = l.stages as nat;
    let eb = region_base_addr(
        &ctx.l,
        ctx.place(),
        plan.epilogue->TmaStoreS2g_epi_bar_region,
    )->Some_0;
    assert forall|mb: int|
        ring_address(ctx, plan, mb, s) || (plan.epilogue is TmaStoreS2g && mb == eb) implies {
        let b = pre.barriers[mb];
        let next = #[trigger] post.barriers[mb];
        &&& cell_rank(plan, next) <= cell_rank(plan, b)
        &&& (next.generation > b.generation || next.pending < b.pending ==> cell_rank(plan, next)
            < cell_rank(plan, b))
    } by {
        if ring_address(ctx, plan, mb, s) {
            let si = choose|si: nat|
                si < s && (mb == l.full_bar_addr(&ctx.l, ctx.place(), si) || mb == l.empty_bar_addr(
                    &ctx.l,
                    ctx.place(),
                    si,
                ));
            lemma_ring_bounds(ctx, plan, pre, g, si);
        } else {
            reveal(wg_cta_inv);
            reveal(wg_prologue_inv);
            reveal(wg_epi_inv);
            assert(pre.barriers[eb].generation <= 1 && pre.barriers[eb].expected
                == l.cons_threads());
        }
        assert(pre.barriers.dom().contains(mb) && pre.barriers[mb].generation <= l.trips()
            && pre.barriers[mb].expected <= 2048);
    }
    if arrived(pre, post) {
        let mb = choose|a: int|
            pre.barriers.dom().contains(a) && {
                let b = pre.barriers[a];
                let next = #[trigger] post.barriers[a];
                next.generation > b.generation || next.pending < b.pending
            };
        assert(ring_address(ctx, plan, mb, s) || (plan.epilogue is TmaStoreS2g && mb == eb)) by {
            reveal(wg_cta_inv);
            reveal(wg_prologue_inv);
        }
        assert(cell_rank(plan, post.barriers[mb]) < cell_rank(plan, pre.barriers[mb]));
        lemma_bar_sum(ctx, plan, pre, post, s, mb);
    } else {
        lemma_bar_sum(ctx, plan, pre, post, s, 0);
    }
}

proof fn lemma_arrive(pre: CtaState, post: CtaState, mb: int, bytes: u32)
    requires
        pre.barriers.dom().contains(mb),
        phase::change(pre.barriers[mb], phase::Change::Arrive(bytes)) == Some(post.barriers[mb]),
    ensures
        arrived(pre, post),
{
    assert(post.barriers[mb].generation > pre.barriers[mb].generation || post.barriers[mb].pending
        < pre.barriers[mb].pending);
}

pub proof fn lemma_single_credit(ctx: WgCtx, pre: CtaState, post: CtaState, t: int)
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
        nonincreasing(pre, post),
        (ctx.lines()[pre.threads[t].pc as int] is Inst && (
        ctx.lines()[pre.threads[t].pc as int]->Inst_inst is MbarrierArrive
            || ctx.lines()[pre.threads[t].pc as int]->Inst_inst is MbarrierArriveExpectTx))
            ==> arrived(pre, post),
{
    let th = pre.threads[t];
    reveal(cta_step_single_thread);
    match ctx.lines()[th.pc as int] {
        FlatPtxLine::Inst { inst } => match inst {
            KernelInst::MbarrierArrive { target } => {
                let mb = resolve_mbar_target(&ctx.l, ctx.place(), th, target)->Some_0;
                lemma_arrive(pre, post, mb, 0);
            },
            KernelInst::MbarrierArriveExpectTx { target, tx_bytes } => {
                let mb = resolve_mbar_target(&ctx.l, ctx.place(), th, target)->Some_0;
                lemma_arrive(pre, post, mb, tx_bytes);
            },
            KernelInst::MbarrierInit { target, .. } => {
                let mb = resolve_mbar_target(&ctx.l, ctx.place(), th, target)->Some_0;
                assert(!pre.barriers.dom().contains(mb));
            },
            KernelInst::MbarrierWaitParity { .. } => {},
            _ => {},
        },
        _ => {},
    }
}

} // verus!
