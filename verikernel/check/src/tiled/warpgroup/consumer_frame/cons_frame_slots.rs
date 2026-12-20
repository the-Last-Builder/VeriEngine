//! Preservation of ring slots across consumer steps.
use super::super::plan_geo::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgPlan};
pub use super::cons_filling::*;
use super::cons_helpers::*;
use super::cons_slot_intro::*;
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Proves `wg_slot_one_ok(ctx, plan, post, g2, si)` for one untouched slot `si`
/// (allowing `barriers[fm].observed` monotonicity and `vclock[r][r]` monotonicity).
pub proof fn lemma_cons_slot_one_preserved(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
    si: nat,
)
    requires
        wg_slots_inv(ctx, plan, pre, g),
        plan.layout.stages >= 2 && si < plan.layout.stages as nat,
        g.bar_done && g2.bar_done && g2.slots.len() == plan.layout.stages as nat,
        g2.slots[si as int] == g.slots[si as int] && g2.prod_iter == g.prod_iter,
        pre.threads.len() > 0 && post.threads.len() > 0 && post.threads[0] == pre.threads[0],
        post.pending_loads == pre.pending_loads,
        forall|ct: int|
            0 <= ct < plan.layout.cons_threads() ==> slot_laps_done(
                wg_cons_done_k(plan.pcs, g2, post, ct),
                plan.layout.stages as nat,
                si,
            ) == slot_laps_done(
                wg_cons_done_k(plan.pcs, g, pre, ct),
                plan.layout.stages as nat,
                si,
            ),
        forall|r: int|
            128 <= r < ctx.n_threads() ==> (#[trigger] post.vclock[r])[r] >= pre.vclock[r][r],
        ({
            let lay = plan.layout;
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
            let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
            let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
            &&& post.barriers[fm].address == pre.barriers[fm].address
            &&& post.barriers[fm].expected == pre.barriers[fm].expected
            &&& post.barriers[fm].generation == pre.barriers[fm].generation
            &&& post.barriers[fm].pending == pre.barriers[fm].pending
            &&& post.barriers[fm].debt == pre.barriers[fm].debt
            &&& (pre.barriers[fm].observed ==> post.barriers[fm].observed)
            &&& post.barriers[em] == pre.barriers[em]
            &&& (forall|ep: nat| #[trigger]
                post.barrier_phase_vclock.get((em, ep)) == pre.barrier_phase_vclock.get((em, ep))
                    && post.barrier_phase_tma.get((em, ep)) == pre.barrier_phase_tma.get((em, ep)))
            &&& (forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int)) ==> {
                    &&& (#[trigger] post.smem.get(a)) == pre.smem.get(a)
                    &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
                    &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                    &&& post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                    &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                    &&& post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a)
                })
        }),
    ensures
        wg_slot_one_ok(ctx, plan, post, g2, si),
{
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    let ep0 = match g.slots[si as int] {
        SlotPhase::Empty { epoch } => epoch,
        SlotPhase::Filling { epoch, .. } => epoch,
        SlotPhase::Readable { epoch, .. } => epoch,
    };
    let k = ep0 * stgs + si;
    lemma_fundamental_div_mod_converse(k as int, stgs as int, ep0 as int, si as int);
    assert forall|a: int|
        (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int)) implies {
        &&& (#[trigger] post.smem_last_reads.get(a)) == pre.smem_last_reads.get(a)
        &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
    } by {
        assert(post.smem.get(a) == pre.smem.get(a));
    }
    lemma_wg_tiles_preserved(ctx, plan, k, pre, post);
    lemma_cons_filling_slot_preserved(ctx, plan, pre, post, g, si);
    reveal(wg_slots_inv);
    assert(pre.barriers[fm].address == fm);
    assert forall|a: int|
        (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (
        lay.b_bytes as int)) implies !#[trigger] post.smem_last_write.dom().contains(a) by {
        assert(post.smem.get(a) == pre.smem.get(a));
        assert(!pre.smem_last_write.dom().contains(a));
    }
    assert forall|a: int|
        (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (
        lay.b_bytes as int)) implies !#[trigger] post.smem_unpublished_generic.dom().contains(
        a,
    ) by {
        assert(post.smem.get(a) == pre.smem.get(a));
        assert(!pre.smem_last_write.dom().contains(a));
    }
    assert forall|a: int|
        (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int)) implies (
    #[trigger] post.smem_tma_sync.dom().contains(a)) == pre.smem_tma_sync.dom().contains(a) && (
    pre.smem_tma_sync.dom().contains(a) ==> post.smem_tma_sync[a] == pre.smem_tma_sync[a]) by {
        assert(post.smem.get(a) == pre.smem.get(a));
    }
    assert forall|a: int|
        (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int)) implies (
    #[trigger] post.smem_last_reads.dom().contains(a)) == pre.smem_last_reads.dom().contains(a) && (
    pre.smem_last_reads.dom().contains(a) ==> post.smem_last_reads[a]
        == pre.smem_last_reads[a]) by {
        assert(post.smem.get(a) == pre.smem.get(a));
    }
    assert forall|ep: nat|
        #![trigger post.barrier_phase_vclock.dom().contains((em, ep))]
        #![trigger post.barrier_phase_vclock[(em, ep)]]
        ep < post.barriers[em].generation implies post.barrier_phase_vclock.dom().contains((em, ep))
        && post.barrier_phase_vclock[(em, ep)] == pre.barrier_phase_vclock[(em, ep)]
        && post.barrier_phase_vclock[(em, ep)].len() == ctx.n_threads() by {
        assert(pre.barrier_phase_vclock.dom().contains((em, ep)));
        assert(post.barrier_phase_vclock.get((em, ep)) == pre.barrier_phase_vclock.get((em, ep)));
    }
    assert forall|ep: nat|
        #![trigger post.barrier_phase_tma.dom().contains((em, ep))]
        #![trigger post.barrier_phase_tma[(em, ep)]]
        ep < post.barriers[em].generation implies post.barrier_phase_tma.dom().contains((em, ep))
        && post.barrier_phase_tma[(em, ep)] == pre.barrier_phase_tma[(em, ep)] && tma_has_acquired(
        post.barrier_phase_tma[(em, ep)],
        fm,
        ep,
    ) by {
        assert(pre.barrier_phase_tma.dom().contains((em, ep)));
        assert(post.barrier_phase_vclock.get((em, ep)) == pre.barrier_phase_vclock.get((em, ep)));
        assert(post.barrier_phase_tma.get((em, ep)) == pre.barrier_phase_tma.get((em, ep)));
    }
    match g.slots[si as int] {
        SlotPhase::Empty { epoch } => {
            assert forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
                    && #[trigger] post.smem_last_reads.dom().contains(a) implies epoch > 0
                && forall|r: nat| #[trigger]
                post.smem_last_reads[a].dom().contains(r) ==> (r as int) < ctx.n_threads()
                    && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(
                    em,
                    (epoch - 1) as nat,
                )][r as int] by {
                assert(wg_keep_bool(pre.smem_tma_sync.dom().contains(a))) by {
                    reveal(wg_keep_bool);
                }
                assert(pre.smem_last_reads.dom().contains(a));
                if epoch > 0 {
                    assert(post.barrier_phase_vclock.get((em, (epoch - 1) as nat))
                        == pre.barrier_phase_vclock.get((em, (epoch - 1) as nat)));
                }
            }
        },
        SlotPhase::Readable { epoch, arrived } => {
            assert forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
                    && #[trigger] post.smem_last_reads.dom().contains(a) implies forall|r: nat|
             #[trigger]
                post.smem_last_reads[a].dom().contains(r) ==> 128 <= (r as int) < ctx.n_threads()
                    && if arrived[(r as int) - 128] {
                    post.barrier_phase_vclock.dom().contains((em, epoch))
                        && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(
                        em,
                        epoch,
                    )][r as int]
                } else {
                    post.smem_last_reads[a][r] <= post.vclock[r as int][r as int]
                } by {
                assert(pre.smem_last_reads.dom().contains(a));
                assert forall|r: nat| #[trigger]
                    post.smem_last_reads[a].dom().contains(r) implies 128 <= (r as int)
                    < ctx.n_threads() && if arrived[(r as int) - 128] {
                    post.barrier_phase_vclock.dom().contains((em, epoch))
                        && post.smem_last_reads[a][r] <= post.barrier_phase_vclock[(
                        em,
                        epoch,
                    )][r as int]
                } else {
                    post.smem_last_reads[a][r] <= post.vclock[r as int][r as int]
                } by {
                    assert(pre.smem_last_reads[a].dom().contains(r));
                    if arrived[(r as int) - 128] {
                        assert(post.barrier_phase_vclock.get((em, epoch))
                            == pre.barrier_phase_vclock.get((em, epoch)));
                    } else {
                        assert(post.vclock[r as int][r as int] >= pre.vclock[r as int][r as int]);
                    }
                }
            }
        },
        SlotPhase::Filling { .. } => {},
    }
}

/// `pending_loads`, `g.slots`, `g.prod_iter`, `threads[0]`, and every consumer's `wg_cons_done_k`
/// unchanged (only advancing `vclock` monotonically) preserves `wg_slots_inv`.
pub proof fn lemma_cons_frame_slots_untouched(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        wg_slots_inv(ctx, plan, pre, g),
        plan.layout.stages >= 2,
        g.bar_done && g2.bar_done,
        g2.slots == g.slots && g2.prod_iter == g.prod_iter,
        pre.threads.len() > 0 && post.threads.len() > 0 && post.threads[0] == pre.threads[0],
        post.pending_loads == pre.pending_loads,
        forall|ct: int|
            0 <= ct < plan.layout.cons_threads() ==> #[trigger] wg_cons_done_k(
                plan.pcs,
                g2,
                post,
                ct,
            ) == wg_cons_done_k(plan.pcs, g, pre, ct),
        forall|si: nat|
            si < plan.layout.stages as nat ==> {
                let fm = #[trigger] plan.layout.full_bar_addr(&ctx.l, ctx.place(), si);
                let em = plan.layout.empty_bar_addr(&ctx.l, ctx.place(), si);
                let sa = plan.layout.slot_a_addr(&ctx.l, ctx.place(), si);
                let sb = plan.layout.slot_b_addr(&ctx.l, ctx.place(), si);
                &&& post.barriers[fm] == pre.barriers[fm]
                &&& post.barriers[em] == pre.barriers[em]
                &&& (forall|ep: nat| #[trigger]
                    post.barrier_phase_vclock.get((em, ep)) == pre.barrier_phase_vclock.get(
                        (em, ep),
                    ) && post.barrier_phase_tma.get((em, ep)) == pre.barrier_phase_tma.get(
                        (em, ep),
                    ))
                &&& (forall|a: int|
                    (sa <= a < sa + (plan.layout.a_bytes as int) || sb <= a < sb + (
                    plan.layout.b_bytes as int)) ==> {
                        &&& (#[trigger] post.smem.get(a)) == pre.smem.get(a)
                        &&& post.smem_ideal.get(a) == pre.smem_ideal.get(a)
                        &&& post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                        &&& post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                        &&& post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                        &&& post.smem_unpublished_generic.get(a)
                            == pre.smem_unpublished_generic.get(a)
                    })
            },
        forall|r: int|
            128 <= r < ctx.n_threads() ==> (#[trigger] post.vclock[r])[r] >= pre.vclock[r][r],
    ensures
        wg_slots_inv(ctx, plan, post, g2),
{
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    assert(g.slots.len() == stgs) by {
        reveal(wg_slots_inv);
    }
    assert forall|si: nat|
        #![trigger lay.full_bar_addr(&ctx.l, ctx.place(), si)]
        si < stgs implies wg_slot_one_ok(ctx, plan, post, g2, si) by {
        assert(post.barriers[lay.full_bar_addr(&ctx.l, ctx.place(), si)]
            == pre.barriers[lay.full_bar_addr(&ctx.l, ctx.place(), si)]);
        lemma_cons_slot_one_preserved(ctx, plan, pre, post, g, g2, si);
    }
    lemma_cons_pending_loads_preserved(ctx, plan, pre, post, g, g2);
    lemma_wg_slots_inv_intro(ctx, plan, post, g2);
}

/// Isolated `wg_slots_inv` preservation for `MbarrierWaitParity(full[si])`.
pub proof fn lemma_cons_wait_slots_inv(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
    si: nat,
)
    requires
        wg_slots_inv(ctx, plan, pre, g),
        plan.layout.stages >= 2,
        g.bar_done && 128 <= t < ctx.n_threads() && pre.threads.len() == ctx.n_threads()
            && post.threads.len() == ctx.n_threads(),
        si < plan.layout.stages as nat,
        ({
            let lay = plan.layout;
            let pcs = plan.pcs;
            let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
            &&& post.pending_loads == pre.pending_loads
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_last_write == pre.smem_last_write && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma
            &&& post.threads[0] == pre.threads[0]
            &&& (forall|ct2: int|
                0 <= ct2 < lay.cons_threads() ==> #[trigger] wg_cons_done_k(pcs, g, post, ct2)
                    == wg_cons_done_k(pcs, g, pre, ct2))
            &&& (forall|r: int|
                128 <= r < ctx.n_threads() ==> (#[trigger] post.vclock[r])[r] >= pre.vclock[r][r])
            &&& post.barriers[fm].address == pre.barriers[fm].address
            &&& post.barriers[fm].expected == pre.barriers[fm].expected
            &&& post.barriers[fm].generation == pre.barriers[fm].generation
            &&& post.barriers[fm].pending == pre.barriers[fm].pending
            &&& post.barriers[fm].debt == pre.barriers[fm].debt
            &&& (pre.barriers[fm].observed ==> post.barriers[fm].observed)
            &&& (forall|s2: nat|
                s2 < lay.stages as nat ==> {
                    let f2 = #[trigger] lay.full_bar_addr(&ctx.l, ctx.place(), s2);
                    let e2 = lay.empty_bar_addr(&ctx.l, ctx.place(), s2);
                    post.barriers[e2] == pre.barriers[e2] && (s2 != si ==> post.barriers[f2]
                        == pre.barriers[f2])
                })
        }),
    ensures
        wg_slots_inv(ctx, plan, post, g),
{
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    assert(g.slots.len() == stgs) by {
        reveal(wg_slots_inv);
    }
    assert forall|s2: nat|
        #![trigger lay.full_bar_addr(&ctx.l, ctx.place(), s2)]
        s2 < stgs implies wg_slot_one_ok(ctx, plan, post, g, s2) by {
        let _ = lay.full_bar_addr(&ctx.l, ctx.place(), s2);
        assert(post.barriers[lay.empty_bar_addr(&ctx.l, ctx.place(), s2)]
            == pre.barriers[lay.empty_bar_addr(&ctx.l, ctx.place(), s2)]);
        lemma_cons_slot_one_preserved(ctx, plan, pre, post, g, g, s2);
    }
    lemma_cons_pending_loads_preserved(ctx, plan, pre, post, g, g);
    lemma_wg_slots_inv_intro(ctx, plan, post, g);
}

} // verus!
