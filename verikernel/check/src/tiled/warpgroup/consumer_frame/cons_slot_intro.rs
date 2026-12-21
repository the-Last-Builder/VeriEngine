//! Modular introduction helpers for `wg_slots_inv` (`ZERO` `pre` state in scope),
//! with per-map relevancy-safe triggers eliminating Z3 incomplete-quantifier stalls.
use super::super::plan_geo::*;
use super::super::slot_inv_base::*;
use super::super::slot_inv_ring::*;
use super::super::{WgCtx, WgLayout, WgPlan};
use crate::tiled::pipeline::ring_layout::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Opaque anchor keeping `pre.pending_loads[i]` in the SMT E-graph when
/// `post.pending_loads == pre.pending_loads` would otherwise simplify `x == x`.
#[verifier::opaque]
pub open spec fn wg_keep_load(ld: PendingTmaLoad) -> bool {
    true
}

/// Opaque anchor preventing tautology simplification from dropping a boolean trigger term.
#[verifier::opaque]
pub open spec fn wg_keep_bool(b: bool) -> bool {
    true
}

/// Opaque pending-loads slice of `wg_slots_inv` (`g.bar_done == true`), avoiding repeated
/// nested-existential re-matching across callers.
#[verifier::opaque]
pub open spec fn wg_pending_loads_ok(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost) -> bool {
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    &&& (forall|i: int, j: int|
        0 <= i < j < st.pending_loads.len() ==> st.pending_loads[i].smem_addr
            != st.pending_loads[j].smem_addr)
    &&& (forall|i: int|
        0 <= i < st.pending_loads.len() ==> {
            let ld = #[trigger] st.pending_loads[i];
            exists|si: nat|
                #![trigger g.slots[si as int]]
                si < stgs && match g.slots[si as int] {
                    SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                        let k = epoch * stgs + si;
                        &&& ld.issuer == 0 && ld.mbar_addr == lay.full_bar_addr(
                            &ctx.l,
                            ctx.place(),
                            si,
                        )
                        &&& ld.generation == epoch && 0 < ld.remaining_bytes <= ld.total_bytes
                        &&& ((a_issued && !a_done && ld.map_id == lay.a_map_id && ld.smem_addr
                            == lay.slot_a_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                            == lay.a_bytes as nat && ld.coords == seq![
                            (k as int) * (lay.tile_k as int),
                            (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
                        ]) || (b_issued && !b_done && ld.map_id == lay.b_map_id && ld.smem_addr
                            == lay.slot_b_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                            == lay.b_bytes as nat && ld.coords == seq![
                            (k as int) * (lay.tile_k as int),
                            (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
                        ]))
                    },
                    _ => false,
                }
        })
}

/// Per-slot body of `wg_slots_inv` (`g.bar_done == true`) for slot `si`.
pub open spec fn wg_slot_one_ok(
    ctx: WgCtx,
    plan: WgPlan,
    st: CtaState,
    g: WgGhost,
    si: nat,
) -> bool {
    let lay = plan.layout;
    let pcs = plan.pcs;
    let stgs = lay.stages as nat;
    let cth = lay.cons_threads();
    let n = ctx.n_threads();
    let fm = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    let em = lay.empty_bar_addr(&ctx.l, ctx.place(), si);
    let sa = lay.slot_a_addr(&ctx.l, ctx.place(), si);
    let sb = lay.slot_b_addr(&ctx.l, ctx.place(), si);
    let fb = st.barriers[fm];
    let eb = st.barriers[em];
    &&& fb.address == fm && fb.expected == 1
    &&& eb.address == em && eb.expected == cth && eb.debt == 0
    &&& (forall|ep: nat|
        #![trigger st.barrier_phase_vclock.dom().contains((lay.empty_bar_addr(&ctx.l, ctx.place(), si), ep))]
        #![trigger st.barrier_phase_tma.dom().contains((lay.empty_bar_addr(&ctx.l, ctx.place(), si), ep))]
        #![trigger st.barrier_phase_vclock[(lay.empty_bar_addr(&ctx.l, ctx.place(), si), ep)]]
        #![trigger st.barrier_phase_tma[(lay.empty_bar_addr(&ctx.l, ctx.place(), si), ep)]]
        ep < eb.generation ==> {
            let key = (em, ep);
            &&& st.barrier_phase_vclock.dom().contains(key)
            &&& st.barrier_phase_vclock[key].len() == n
            &&& st.barrier_phase_tma.dom().contains(key)
            &&& tma_has_acquired(st.barrier_phase_tma[key], fm, ep)
        })
    &&& (forall|a: int|
        (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
            ==> !#[trigger] st.smem_last_write.dom().contains(a))
    &&& (forall|a: int|
        (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
            ==> !#[trigger] st.smem_unpublished_generic.dom().contains(a))
    &&& match g.slots[si as int] {
        SlotPhase::Empty { epoch } => {
            &&& fb.generation == epoch && fb.pending == 1 && fb.debt == 0 && fb.observed
            &&& eb.generation == epoch && eb.pending == cth && (epoch == 0 ==> eb.observed)
            &&& slot_laps_done(wg_prod_issued_k(pcs, g, st, 0), stgs, si) == epoch
            &&& (forall|ct: int|
                0 <= ct < cth ==> slot_laps_done(wg_cons_done_k(pcs, g, st, ct), stgs, si) == epoch)
            &&& (forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
                    && #[trigger] st.smem_tma_sync.dom().contains(a) ==> epoch > 0
                    && st.smem_tma_sync[a].0 == fm && st.smem_tma_sync[a].1 < epoch)
            &&& (forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
                    && #[trigger] st.smem_last_reads.dom().contains(a) ==> epoch > 0 && forall|
                    r: nat,
                | #[trigger]
                    st.smem_last_reads[a].dom().contains(r) ==> (r as int) < n
                        && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                        em,
                        (epoch - 1) as nat,
                    )][r as int])
        },
        SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, tx_funded } => {
            let k = epoch * stgs + si;
            &&& a_issued && (a_done ==> a_issued) && (b_done ==> b_issued) && (tx_funded
                ==> b_issued)
            &&& !(a_done && b_done && tx_funded)
            &&& fb.generation == epoch && eb.generation == epoch && eb.pending == cth && eb.observed
            &&& slot_laps_done(wg_prod_issued_k(pcs, g, st, 0), stgs, si) == if tx_funded {
                epoch + 1
            } else {
                epoch
            }
            &&& (!tx_funded ==> g.prod_iter[0] < lay.trips() && si == g.prod_iter[0] % stgs && ((
            st.threads[0].pc == pcs.prod_tma_b_pc && !b_issued) || (st.threads[0].pc
                == pcs.prod_tx_pc && b_issued)))
            &&& (forall|ct: int|
                0 <= ct < cth ==> slot_laps_done(wg_cons_done_k(pcs, g, st, ct), stgs, si) == epoch)
            &&& (a_done ==> wg_tile_a_loaded(ctx, plan, k, st))
            &&& (b_done ==> wg_tile_b_loaded(ctx, plan, k, st))
            &&& (a_issued && !a_done ==> exists|ia: int|
                0 <= ia < st.pending_loads.len() && (#[trigger] st.pending_loads[ia]).smem_addr
                    == sa)
            &&& (b_issued && !b_done ==> exists|ib: int|
                0 <= ib < st.pending_loads.len() && (#[trigger] st.pending_loads[ib]).smem_addr
                    == sb)
            &&& (!tx_funded ==> fb.observed && fb.pending == 1)
            &&& (tx_funded ==> fb.pending == 0 && fb.debt > 0)
            &&& (!(a_issued && !a_done) && !(b_issued && !b_done) ==> {
                let rem_a: nat = if !a_issued {
                    lay.a_bytes as nat
                } else {
                    0nat
                };
                let rem_b: nat = if !b_issued {
                    lay.b_bytes as nat
                } else {
                    0nat
                };
                if !tx_funded {
                    fb.debt == -(((lay.a_bytes as int) - (rem_a as int)) + ((lay.b_bytes as int) - (
                    rem_b as int)))
                } else {
                    fb.debt == (rem_a as int) + (rem_b as int)
                }
            })
            &&& ((a_issued && !a_done) && !(b_issued && !b_done) ==> forall|ia: int|
                0 <= ia < st.pending_loads.len() && (#[trigger] st.pending_loads[ia]).smem_addr
                    == sa ==> {
                    let rem_a = st.pending_loads[ia].remaining_bytes;
                    let rem_b: nat = if !b_issued {
                        lay.b_bytes as nat
                    } else {
                        0nat
                    };
                    if !tx_funded {
                        fb.debt == -(((lay.a_bytes as int) - (rem_a as int)) + ((lay.b_bytes as int)
                            - (rem_b as int)))
                    } else {
                        fb.debt == (rem_a as int) + (rem_b as int)
                    }
                })
            &&& (!(a_issued && !a_done) && (b_issued && !b_done) ==> forall|ib: int|
                0 <= ib < st.pending_loads.len() && (#[trigger] st.pending_loads[ib]).smem_addr
                    == sb ==> {
                    let rem_a: nat = if !a_issued {
                        lay.a_bytes as nat
                    } else {
                        0nat
                    };
                    let rem_b = st.pending_loads[ib].remaining_bytes;
                    if !tx_funded {
                        fb.debt == -(((lay.a_bytes as int) - (rem_a as int)) + ((lay.b_bytes as int)
                            - (rem_b as int)))
                    } else {
                        fb.debt == (rem_a as int) + (rem_b as int)
                    }
                })
            &&& ((a_issued && !a_done) && (b_issued && !b_done) ==> forall|ia: int, ib: int|
                0 <= ia < st.pending_loads.len() && (#[trigger] st.pending_loads[ia]).smem_addr
                    == sa && 0 <= ib < st.pending_loads.len() && (
                #[trigger] st.pending_loads[ib]).smem_addr == sb ==> {
                    let rem_a = st.pending_loads[ia].remaining_bytes;
                    let rem_b = st.pending_loads[ib].remaining_bytes;
                    if !tx_funded {
                        fb.debt == -(((lay.a_bytes as int) - (rem_a as int)) + ((lay.b_bytes as int)
                            - (rem_b as int)))
                    } else {
                        fb.debt == (rem_a as int) + (rem_b as int)
                    }
                })
            &&& (forall|a: int|
                sa <= a < sa + (lay.a_bytes as int) && !a_done
                    && #[trigger] st.smem_tma_sync.dom().contains(a) ==> epoch > 0
                    && st.smem_tma_sync[a].0 == fm && st.smem_tma_sync[a].1 < epoch)
            &&& (forall|a: int|
                sa <= a < sa + (lay.a_bytes as int) && #[trigger] st.smem_last_reads.dom().contains(
                    a,
                ) ==> !a_done && epoch > 0 && forall|r: nat| #[trigger]
                    st.smem_last_reads[a].dom().contains(r) ==> (r as int) < n
                        && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                        em,
                        (epoch - 1) as nat,
                    )][r as int])
            &&& (forall|a: int|
                sb <= a < sb + (lay.b_bytes as int) && !b_done
                    && #[trigger] st.smem_tma_sync.dom().contains(a) ==> epoch > 0
                    && st.smem_tma_sync[a].0 == fm && st.smem_tma_sync[a].1 < epoch)
            &&& (forall|a: int|
                sb <= a < sb + (lay.b_bytes as int) && #[trigger] st.smem_last_reads.dom().contains(
                    a,
                ) ==> !b_done && epoch > 0 && forall|r: nat| #[trigger]
                    st.smem_last_reads[a].dom().contains(r) ==> (r as int) < n
                        && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                        em,
                        (epoch - 1) as nat,
                    )][r as int])
        },
        SlotPhase::Readable { epoch, arrived } => {
            let k = epoch * stgs + si;
            let rem = wg_count_false(arrived);
            &&& arrived.len() == cth && rem > 0
            &&& fb.generation == epoch + 1 && fb.pending == 1 && fb.debt == 0
            &&& eb.generation == epoch && eb.pending == rem && eb.observed
            &&& wg_tile_a_loaded(ctx, plan, k, st) && wg_tile_b_loaded(ctx, plan, k, st)
            &&& slot_laps_done(wg_prod_issued_k(pcs, g, st, 0), stgs, si) == epoch + 1
            &&& (forall|ct: int|
                0 <= ct < cth ==> slot_laps_done(wg_cons_done_k(pcs, g, st, ct), stgs, si)
                    == if arrived[ct] {
                    epoch + 1
                } else {
                    epoch
                })
            &&& (rem < cth ==> st.barrier_phase_vclock.dom().contains((em, epoch))
                && st.barrier_phase_tma.dom().contains((em, epoch)) && tma_has_acquired(
                st.barrier_phase_tma[(em, epoch)],
                fm,
                epoch,
            ))
            &&& (forall|a: int|
                (sa <= a < sa + (lay.a_bytes as int) || sb <= a < sb + (lay.b_bytes as int))
                    && #[trigger] st.smem_last_reads.dom().contains(a) ==> forall|r: nat|
                 #[trigger]
                    st.smem_last_reads[a].dom().contains(r) ==> 128 <= (r as int) < n
                        && if arrived[(r as int) - 128] {
                        st.barrier_phase_vclock.dom().contains((em, epoch))
                            && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                            em,
                            epoch,
                        )][r as int]
                    } else {
                        st.smem_last_reads[a][r] <= st.vclock[r as int][r as int]
                    })
        },
    }
}

/// Shared preservation of `wg_pending_loads_ok` when `post.pending_loads == pre.pending_loads`
/// and every `Filling` slot is unchanged in `g2`.
pub proof fn lemma_cons_pending_loads_preserved(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    g2: WgGhost,
)
    requires
        wg_slots_inv(ctx, plan, pre, g),
        g.bar_done && g2.bar_done && plan.layout.stages >= 2,
        g2.slots.len() == plan.layout.stages as nat,
        post.pending_loads == pre.pending_loads,
        forall|si: nat|
            si < plan.layout.stages as nat && (#[trigger] g.slots[si as int] is Filling)
                ==> g2.slots[si as int] == g.slots[si as int],
    ensures
        wg_pending_loads_ok(ctx, plan, post, g2),
{
    reveal(wg_slots_inv);
    reveal(wg_pending_loads_ok);
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    assert forall|i: int, j: int|
        0 <= i < j < post.pending_loads.len() implies post.pending_loads[i].smem_addr
        != post.pending_loads[j].smem_addr by {
        assert(wg_keep_load(pre.pending_loads[i]) && wg_keep_load(pre.pending_loads[j])) by {
            reveal(wg_keep_load);
        }
    }
    assert forall|i: int| 0 <= i < post.pending_loads.len() implies ({
        let ld = #[trigger] post.pending_loads[i];
        exists|si: nat|
            #![trigger g2.slots[si as int]]
            si < stgs && match g2.slots[si as int] {
                SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                    let k = epoch * stgs + si;
                    &&& ld.issuer == 0 && ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
                    &&& ld.generation == epoch && 0 < ld.remaining_bytes <= ld.total_bytes
                    &&& ((a_issued && !a_done && ld.map_id == lay.a_map_id && ld.smem_addr
                        == lay.slot_a_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                        == lay.a_bytes as nat && ld.coords == seq![
                        (k as int) * (lay.tile_k as int),
                        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
                    ]) || (b_issued && !b_done && ld.map_id == lay.b_map_id && ld.smem_addr
                        == lay.slot_b_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                        == lay.b_bytes as nat && ld.coords == seq![
                        (k as int) * (lay.tile_k as int),
                        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
                    ]))
                },
                _ => false,
            }
    }) by {
        assert(wg_keep_load(pre.pending_loads[i])) by {
            reveal(wg_keep_load);
        }
        let si = choose|si: nat|
            #![trigger g.slots[si as int]]
            si < stgs && match g.slots[si as int] {
                SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                    let k = epoch * stgs + si;
                    let ld = pre.pending_loads[i];
                    &&& ld.issuer == 0 && ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
                    &&& ld.generation == epoch && 0 < ld.remaining_bytes <= ld.total_bytes
                    &&& ((a_issued && !a_done && ld.map_id == lay.a_map_id && ld.smem_addr
                        == lay.slot_a_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                        == lay.a_bytes as nat && ld.coords == seq![
                        (k as int) * (lay.tile_k as int),
                        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
                    ]) || (b_issued && !b_done && ld.map_id == lay.b_map_id && ld.smem_addr
                        == lay.slot_b_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                        == lay.b_bytes as nat && ld.coords == seq![
                        (k as int) * (lay.tile_k as int),
                        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
                    ]))
                },
                _ => false,
            };
        assert(g2.slots[si as int] == g.slots[si as int]);
    }
}

/// Pure introduction of `wg_slots_inv` (`g.bar_done == true`) from its per-slot & pending_loads pieces.
pub proof fn lemma_wg_slots_inv_intro(ctx: WgCtx, plan: WgPlan, st: CtaState, g: WgGhost)
    requires
        g.bar_done,
        g.slots.len() == plan.layout.stages as nat,
        wg_pending_loads_ok(ctx, plan, st, g),
        forall|si: nat|
            #![trigger plan.layout.full_bar_addr(&ctx.l, ctx.place(), si)]
            si < plan.layout.stages as nat ==> wg_slot_one_ok(ctx, plan, st, g, si),
    ensures
        wg_slots_inv(ctx, plan, st, g),
{
    hide(slot_laps_done);
    hide(wg_prod_issued_k);
    hide(wg_cons_done_k);
    hide(wg_count_false);
    hide(tma_has_acquired);
    hide(WgLayout::full_bar_addr);
    hide(WgLayout::empty_bar_addr);
    hide(WgLayout::slot_a_addr);
    hide(WgLayout::slot_b_addr);
    hide(WgLayout::trips);
    hide(WgLayout::cons_threads);
    hide(WgCtx::n_threads);
    hide(WgCtx::place);
    hide(WgCtx::ctx0);
    let lay = plan.layout;
    let stgs = lay.stages as nat;
    assert forall|i: int, j: int|
        0 <= i < j < st.pending_loads.len() implies st.pending_loads[i].smem_addr
        != st.pending_loads[j].smem_addr by {
        reveal(wg_pending_loads_ok);
        assert(wg_keep_load(st.pending_loads[i]) && wg_keep_load(st.pending_loads[j])) by {
            reveal(wg_keep_load);
        }
    }
    assert forall|i: int| 0 <= i < st.pending_loads.len() implies ({
        let ld = #[trigger] st.pending_loads[i];
        exists|si: nat|
            #![trigger g.slots[si as int]]
            si < stgs && match g.slots[si as int] {
                SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                    let k = epoch * stgs + si;
                    &&& ld.issuer == 0 && ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
                    &&& ld.generation == epoch && 0 < ld.remaining_bytes <= ld.total_bytes
                    &&& ((a_issued && !a_done && ld.map_id == lay.a_map_id && ld.smem_addr
                        == lay.slot_a_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                        == lay.a_bytes as nat && ld.coords == seq![
                        (k as int) * (lay.tile_k as int),
                        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
                    ]) || (b_issued && !b_done && ld.map_id == lay.b_map_id && ld.smem_addr
                        == lay.slot_b_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                        == lay.b_bytes as nat && ld.coords == seq![
                        (k as int) * (lay.tile_k as int),
                        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
                    ]))
                },
                _ => false,
            }
    }) by {
        reveal(wg_pending_loads_ok);
        assert(wg_keep_load(st.pending_loads[i])) by {
            reveal(wg_keep_load);
        }
        let si = choose|si: nat|
            #![trigger g.slots[si as int]]
            si < stgs && match g.slots[si as int] {
                SlotPhase::Filling { epoch, a_issued, b_issued, a_done, b_done, .. } => {
                    let k = epoch * stgs + si;
                    let ld = st.pending_loads[i];
                    &&& ld.issuer == 0 && ld.mbar_addr == lay.full_bar_addr(&ctx.l, ctx.place(), si)
                    &&& ld.generation == epoch && 0 < ld.remaining_bytes <= ld.total_bytes
                    &&& ((a_issued && !a_done && ld.map_id == lay.a_map_id && ld.smem_addr
                        == lay.slot_a_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                        == lay.a_bytes as nat && ld.coords == seq![
                        (k as int) * (lay.tile_k as int),
                        (ctx.ctx0().coords.cta_y as int) * (lay.tile_m as int),
                    ]) || (b_issued && !b_done && ld.map_id == lay.b_map_id && ld.smem_addr
                        == lay.slot_b_addr(&ctx.l, ctx.place(), si) && ld.total_bytes
                        == lay.b_bytes as nat && ld.coords == seq![
                        (k as int) * (lay.tile_k as int),
                        (ctx.ctx0().coords.cta_x as int) * (lay.tile_n as int),
                    ]))
                },
                _ => false,
            };
        assert(g.slots[si as int] == g.slots[si as int]);
    }
    assert forall|si: nat|
        #![trigger lay.full_bar_addr(&ctx.l, ctx.place(), si)]
        #![trigger lay.empty_bar_addr(&ctx.l, ctx.place(), si)]
        #![trigger lay.slot_a_addr(&ctx.l, ctx.place(), si)]
        #![trigger lay.slot_b_addr(&ctx.l, ctx.place(), si)]
        si < stgs implies wg_slot_one_ok(ctx, plan, st, g, si) by {
        let _ = lay.full_bar_addr(&ctx.l, ctx.place(), si);
    }
    reveal(wg_slots_inv);
}

} // verus!
