//! Ghost state and invariants for the prefetched ring.
use super::prefetch_layout::*;
pub use super::prefetch_ring_pending::*;
use super::prefetch_tiles::*;
use crate::tiled::contraction_eval::ContractionSpec;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Static context shared by the prefetched ring proofs.
pub ghost struct PfRingCtx {
    pub s: OpSpec,
    pub l: CoreLaunch,
    pub cs: ContractionSpec,
    pub inp: InputState,
    pub place: Placement,
    pub ctx0: ThreadContext,
    pub mem: Map<int, int>,
    pub lay: PrefetchLayout,
}

/// Per-slot producer state in the `stages`-slot prefetched ring.
pub ghost struct PfSlot {
    pub lap: nat,
    pub active: bool,
    pub waited_empty: bool,
    pub a_st: nat,
    pub b_st: nat,
    pub expect_done: bool,
}

/// Canonical zero vector-clock of length `n` (single named closure across all ring lemmas).
pub open spec fn pf_zero_vclock(n: nat) -> Seq<nat> {
    Seq::new(n, |_: int| 0nat)
}

/// Global ghost state for the prefetched multi-stage ring + optional `epi_bar`.
pub ghost struct PfRingState {
    pub slots: Seq<PfSlot>,
    pub cons_k: nat,
    pub cur_waited_full: bool,
    pub cur_reading: bool,
    pub cur_read_vc: nat,
    pub rem_arrive: nat,
    pub prev_end_vc: Seq<nat>,
    pub epi_arrived: nat,
}

/// Whether `sl` has completed generation `sl.lap` (`a_st == 2 && b_st == 2 && expect_done`).
pub open spec fn pf_slot_done(sl: PfSlot) -> bool {
    sl.active && sl.a_st == 2 && sl.b_st == 2 && sl.expect_done
}

/// Number of completed consumer laps on slot `si` BEFORE `cons_k` (excluding in-flight `rem_arrive`).
pub open spec fn pf_cons_laps_done(cons_k: nat, stages: nat, si: nat) -> nat
    recommends
        stages > 0 && si < stages,
{
    cons_k / stages + (if si < cons_k % stages {
        1nat
    } else {
        0nat
    })
}

/// Sum of `remaining_bytes` across `loads` targeting exact `smem_addr == addr`.
pub open spec fn pf_pending_rem_at(loads: Seq<PendingTmaLoad>, addr: int) -> nat
    decreases loads.len(),
{
    if loads.len() == 0 {
        0nat
    } else {
        let tail = pf_pending_rem_at(loads.drop_last(), addr);
        if loads.last().smem_addr == addr {
            tail + loads.last().remaining_bytes
        } else {
            tail
        }
    }
}

/// Count of entries in `loads` targeting exact `smem_addr == addr`.
pub open spec fn pf_pending_cnt_at(loads: Seq<PendingTmaLoad>, addr: int) -> nat
    decreases loads.len(),
{
    if loads.len() == 0 {
        0nat
    } else {
        let tail = pf_pending_cnt_at(loads.drop_last(), addr);
        if loads.last().smem_addr == addr {
            tail + 1nat
        } else {
            tail
        }
    }
}

/// Total expected `pending_loads` count from `slots`.
pub open spec fn pf_slots_pending_total(slots: Seq<PfSlot>) -> nat
    decreases slots.len(),
{
    if slots.len() == 0 {
        0nat
    } else {
        let sl = slots.last();
        pf_slots_pending_total(slots.drop_last()) + (if sl.active && sl.a_st == 1 {
            1nat
        } else {
            0nat
        }) + (if sl.active && sl.b_st == 1 {
            1nat
        } else {
            0nat
        })
    }
}

/// Initial ring ghost state right after `BarSync` (before prologue).
pub open spec fn pf_ring_init_state(lay: PrefetchLayout) -> PfRingState {
    let stgs = lay.stages as nat;
    PfRingState {
        slots: Seq::new(
            stgs,
            |si: int|
                PfSlot {
                    lap: 0nat,
                    active: false,
                    waited_empty: si + 1 < stgs,
                    a_st: 0nat,
                    b_st: 0nat,
                    expect_done: false,
                },
        ),
        cons_k: 0nat,
        cur_waited_full: false,
        cur_reading: false,
        cur_read_vc: 0nat,
        rem_arrive: 0nat,
        prev_end_vc: Seq::new(lay.num_threads as nat, |_t: int| 0nat),
        epi_arrived: 0nat,
    }
}

/// Basic context validity for `PfRingCtx`.
pub open spec fn pf_ring_ctx_ok(rc: PfRingCtx) -> bool {
    &&& rc.lay.valid(&rc.s, &rc.l, &rc.cs)
    &&& placement::general_admissible(&rc.l, rc.place)
    &&& rc.ctx0.coords.cta_x < rc.lay.n_val / rc.lay.tile_n
    &&& rc.ctx0.coords.cta_y < rc.lay.m_val / rc.lay.tile_m
    &&& rc.ctx0.coords.cta_z == 0
    &&& binding(&rc.s, &rc.l, &rc.inp, rc.ctx0, rc.mem)
}

/// (1) Barrier domain, per-thread visibility, `epi_bar`, and `barrier_phase_vclock` lengths.
#[verifier::opaque]
pub open spec fn pf_ring_bar_vis(rc: PfRingCtx, rs: PfRingState, st: CtaState) -> bool {
    let stgs = rc.lay.stages as nat;
    let n = rc.lay.num_threads as nat;
    &&& rs.slots.len() == stgs
    &&& rs.prev_end_vc.len() == n
    &&& (forall|k: (int, nat)| #[trigger]
        st.barrier_phase_vclock.dom().contains(k) ==> st.barrier_phase_vclock[k].len() == n)
    &&& (forall|addr: int| #[trigger]
        st.barriers.dom().contains(addr) <==> (exists|si: nat|
            si < stgs && (addr == pf_full_bar(&rc.l, rc.place, rc.lay, si) || addr == pf_empty_bar(
                &rc.l,
                rc.place,
                rc.lay,
                si,
            ))) || (rc.lay.is_tma_epi() && addr == pf_epi_bar(&rc.l, rc.place, rc.lay)))
    &&& (forall|t: int, si: nat|
        #![trigger barrier_visible_to(st, t, pf_full_bar(&rc.l, rc.place, rc.lay, si))]
        #![trigger barrier_visible_to(st, t, pf_empty_bar(&rc.l, rc.place, rc.lay, si))]
        0 <= t < n && si < stgs ==> barrier_visible_to(
            st,
            t,
            pf_full_bar(&rc.l, rc.place, rc.lay, si),
        ) && barrier_visible_to(st, t, pf_empty_bar(&rc.l, rc.place, rc.lay, si)))
    &&& (rc.lay.is_tma_epi() ==> {
        let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
        let b = st.barriers[eb];
        &&& (forall|t: int| 0 <= t < n ==> #[trigger] barrier_visible_to(st, t, eb))
        &&& b.address == eb && b.expected == n && b.debt == 0
        &&& rs.epi_arrived <= n
        &&& if rs.epi_arrived < n {
            b.generation == 0 && b.pending == (n - rs.epi_arrived) as nat && b.observed
        } else {
            b.generation == 1 && b.pending == n && st.barrier_phase_vclock.dom().contains(
                (eb, 0nat),
            )
        }
    })
}

/// (2) `full[0..stages]` barrier counter, phase, and `observed` invariant.
#[verifier::opaque]
pub open spec fn pf_ring_full_bars(rc: PfRingCtx, rs: PfRingState, st: CtaState) -> bool {
    let stgs = rc.lay.stages as nat;
    let num_iters = pf_num_iters(rc.lay);
    &&& rs.slots.len() == stgs
    &&& forall|si: nat|
        #![trigger pf_full_bar(&rc.l, rc.place, rc.lay, si)]
        #![trigger rs.slots[si as int]]
        si < stgs ==> {
            let mb = pf_full_bar(&rc.l, rc.place, rc.lay, si);
            let sl = rs.slots[si as int];
            let b = st.barriers[mb];
            let done_c = pf_cons_laps_done(rs.cons_k, stgs, si);
            &&& b.address == mb && b.expected == 1
            &&& sl.lap <= done_c && done_c <= b.generation
            &&& ((rs.cons_k < num_iters && si == rs.cons_k % stgs && rs.cur_waited_full) ==> done_c
                < b.generation)
            &&& if !sl.active {
                &&& b.generation == sl.lap && b.pending == 1 && b.debt == 0 && b.observed
                &&& sl.a_st == 0 && sl.b_st == 0 && !sl.expect_done
            } else if pf_slot_done(sl) {
                &&& b.generation == sl.lap + 1 && b.pending == 1 && b.debt == 0
                &&& ((done_c > sl.lap || (rs.cons_k < num_iters && si == rs.cons_k % stgs
                    && rs.cur_waited_full)) ==> b.observed)
            } else {
                let rem_a: nat = if sl.a_st == 0 {
                    rc.lay.a_bytes as nat
                } else if sl.a_st == 2 {
                    0nat
                } else {
                    pf_pending_rem_at(st.pending_loads, pf_slot_a(&rc.l, rc.place, rc.lay, si))
                };
                let rem_b: nat = if sl.b_st == 0 {
                    rc.lay.b_bytes as nat
                } else if sl.b_st == 2 {
                    0nat
                } else {
                    pf_pending_rem_at(st.pending_loads, pf_slot_b(&rc.l, rc.place, rc.lay, si))
                };
                &&& b.generation == sl.lap
                &&& if !sl.expect_done {
                    b.observed && b.pending == 1 && b.debt == rem_a + rem_b - ((
                    rc.lay.a_bytes as int) + (rc.lay.b_bytes as int))
                } else {
                    b.pending == 0 && b.debt == (rem_a as int) + (rem_b as int) && b.debt > 0
                }
            }
        }
}

/// (3) `empty[0..stages]` barrier counter, phase, and completed-phase acquire invariant.
#[verifier::opaque]
pub open spec fn pf_ring_empty_bars(rc: PfRingCtx, rs: PfRingState, st: CtaState) -> bool {
    let stgs = rc.lay.stages as nat;
    let n = rc.lay.num_threads as nat;
    &&& rs.slots.len() == stgs
    &&& (rs.cons_k > 0 && rs.rem_arrive > 0 ==> rs.rem_arrive <= n)
    &&& forall|si: nat|
        #![trigger pf_empty_bar(&rc.l, rc.place, rc.lay, si)]
        #![trigger rs.slots[si as int]]
        #![trigger pf_cons_laps_done(rs.cons_k, stgs, si)]
        si < stgs ==> {
            let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            let done_c = pf_cons_laps_done(rs.cons_k, stgs, si);
            let sl = rs.slots[si as int];
            let b = st.barriers[mb];
            &&& b.address == mb && b.expected == n && b.debt == 0
            &&& if rs.cons_k > 0 && si == ((rs.cons_k - 1) as nat) % stgs && rs.rem_arrive > 0 {
                &&& done_c > 0
                &&& sl.lap < done_c
                &&& b.generation == (done_c - 1) as nat
                &&& b.pending == rs.rem_arrive
                &&& b.observed
            } else {
                &&& b.generation == done_c
                &&& b.pending == n
                &&& ((done_c == 0 || (!sl.active && sl.waited_empty && sl.lap == done_c) || (
                sl.active && sl.lap == done_c)) ==> b.observed)
            }
            &&& (forall|g: nat|
                #![trigger st.barrier_phase_vclock.dom().contains((pf_empty_bar(&rc.l, rc.place, rc.lay, si), g))]
                #![trigger st.barrier_phase_tma.dom().contains((pf_empty_bar(&rc.l, rc.place, rc.lay, si), g))]
                g < b.generation ==> {
                    let key = (mb, g);
                    &&& st.barrier_phase_vclock.dom().contains(key)
                    &&& st.barrier_phase_vclock[key].len() == n
                    &&& st.barrier_phase_tma.dom().contains(key)
                    &&& tma_has_acquired(
                        st.barrier_phase_tma[key],
                        pf_full_bar(&rc.l, rc.place, rc.lay, si),
                        g,
                    )
                })
        }
}

/// (4) Per-slot loaded tiles, producer writability, and `pending_loads` exact correspondence.
#[verifier::opaque]
pub open spec fn pf_ring_slots_tiles(rc: PfRingCtx, rs: PfRingState, st: CtaState) -> bool {
    let stgs = rc.lay.stages as nat;
    let num_iters = pf_num_iters(rc.lay);
    &&& rs.slots.len() == stgs
    &&& st.pending_loads.len() == pf_slots_pending_total(rs.slots)
    &&& (forall|si: nat|
        #![trigger pf_slot_a(&rc.l, rc.place, rc.lay, si)]
        #![trigger pf_slot_b(&rc.l, rc.place, rc.lay, si)]
        #![trigger rs.slots[si as int]]
        si < stgs ==> {
            let sl = rs.slots[si as int];
            let k_tile = sl.lap * stgs + si;
            let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
            let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
            &&& sl.a_st <= 2 && sl.b_st <= 2
            &&& (sl.active ==> sl.waited_empty && k_tile < num_iters)
            &&& (sl.active && sl.a_st == 2 ==> pf_tile_a_loaded(
                &rc.s,
                &rc.l,
                &rc.inp,
                rc.place,
                rc.ctx0,
                rc.lay,
                k_tile,
                st,
            ))
            &&& (sl.active && sl.b_st == 2 ==> pf_tile_b_loaded(
                &rc.s,
                &rc.l,
                &rc.inp,
                rc.place,
                rc.ctx0,
                rc.lay,
                k_tile,
                st,
            ))
            &&& pf_pending_cnt_at(st.pending_loads, sa) == (if sl.active && sl.a_st == 1 {
                1nat
            } else {
                0nat
            })
            &&& pf_pending_cnt_at(st.pending_loads, sb) == (if sl.active && sl.b_st == 1 {
                1nat
            } else {
                0nat
            })
            &&& (sl.waited_empty && (!sl.active || sl.a_st == 0) ==> forall|a: int|
                sa <= a < sa + (rc.lay.a_bytes as int) ==> #[trigger] smem_byte_writable(
                    st.vclock[0],
                    st.tma_acquired[0],
                    st,
                    a,
                    true,
                ))
            &&& (sl.waited_empty && (!sl.active || sl.b_st == 0) ==> forall|a: int|
                sb <= a < sb + (rc.lay.b_bytes as int) ==> #[trigger] smem_byte_writable(
                    st.vclock[0],
                    st.tma_acquired[0],
                    st,
                    a,
                    true,
                ))
        })
    &&& (forall|i: int|
        0 <= i < st.pending_loads.len() ==> {
            let ld = #[trigger] st.pending_loads[i];
            &&& ld.issuer == 0
            &&& 0 < ld.remaining_bytes <= ld.total_bytes
            &&& exists|si: nat|
                si < stgs && rs.slots[si as int].active && ld.mbar_addr == pf_full_bar(
                    &rc.l,
                    rc.place,
                    rc.lay,
                    si,
                ) && ld.generation == rs.slots[si as int].lap && {
                    let k_tile = rs.slots[si as int].lap * stgs + si;
                    (rs.slots[si as int].a_st == 1 && ld.map_id == rc.lay.a_map_id && ld.smem_addr
                        == pf_slot_a(&rc.l, rc.place, rc.lay, si) && ld.total_bytes
                        == rc.lay.a_bytes as nat && ld.coords == seq![
                        (k_tile as int) * 64,
                        (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int),
                    ]) || (rs.slots[si as int].b_st == 1 && ld.map_id == rc.lay.b_map_id
                        && ld.smem_addr == pf_slot_b(&rc.l, rc.place, rc.lay, si) && ld.total_bytes
                        == rc.lay.b_bytes as nat && ld.coords == seq![
                        (k_tile as int) * 64,
                        (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int),
                    ])
                }
        })
}

/// (5) Shared-memory TMA sync & read-clock tracking across all `stages` ring slots.
#[verifier::opaque]
pub open spec fn pf_ring_slot_tracking(rc: PfRingCtx, rs: PfRingState, st: CtaState) -> bool {
    let stgs = rc.lay.stages as nat;
    let n = rc.lay.num_threads as nat;
    &&& rs.slots.len() == stgs
    &&& forall|si: nat, a: int|
        #![trigger st.smem_tma_sync.dom().contains(a), pf_slot_a(&rc.l, rc.place, rc.lay, si)]
        #![trigger st.smem_last_reads.dom().contains(a), pf_slot_a(&rc.l, rc.place, rc.lay, si)]
        #![trigger st.smem_last_write.dom().contains(a), pf_slot_a(&rc.l, rc.place, rc.lay, si)]
        #![trigger st.smem_unpublished_generic.dom().contains(a), pf_slot_a(&rc.l, rc.place, rc.lay, si)]
        si < stgs && (pf_slot_a(&rc.l, rc.place, rc.lay, si) <= a < pf_slot_a(
            &rc.l,
            rc.place,
            rc.lay,
            si,
        ) + (rc.lay.a_bytes as int) || pf_slot_b(&rc.l, rc.place, rc.lay, si) <= a < pf_slot_b(
            &rc.l,
            rc.place,
            rc.lay,
            si,
        ) + (rc.lay.b_bytes as int)) ==> {
            let sl = rs.slots[si as int];
            let done_c = pf_cons_laps_done(rs.cons_k, stgs, si);
            let in_a = pf_slot_a(&rc.l, rc.place, rc.lay, si) <= a < pf_slot_a(
                &rc.l,
                rc.place,
                rc.lay,
                si,
            ) + (rc.lay.a_bytes as int);
            let cur_loaded = sl.active && ((in_a && sl.a_st == 2) || (!in_a && sl.b_st == 2));
            &&& !st.smem_last_write.dom().contains(a)
            &&& !st.smem_unpublished_generic.dom().contains(a)
            &&& (st.smem_tma_sync.dom().contains(a) ==> {
                let (mb, ep) = st.smem_tma_sync[a];
                mb == pf_full_bar(&rc.l, rc.place, rc.lay, si) && (ep < sl.lap || (cur_loaded && ep
                    == sl.lap))
            })
            &&& (sl.lap == 0 && !cur_loaded ==> !st.smem_tma_sync.dom().contains(a)
                && !st.smem_last_reads.dom().contains(a))
            &&& (cur_loaded && sl.lap == done_c && !(rs.cur_reading && si == rs.cons_k % stgs)
                ==> !st.smem_last_reads.dom().contains(a))
            &&& (st.smem_last_reads.dom().contains(a) ==> forall|r: nat| #[trigger]
                st.smem_last_reads[a].dom().contains(r) ==> (r as int) < n && if rs.cons_k > 0 && si
                    == ((rs.cons_k - 1) as nat) % stgs && rs.rem_arrive > 0 {
                    st.smem_last_reads[a][r] <= rs.prev_end_vc[r as int]
                } else if rs.cur_reading && si == rs.cons_k % stgs && sl.lap == done_c
                    && cur_loaded {
                    r == 0nat && st.smem_last_reads[a][r] <= rs.cur_read_vc
                } else {
                    done_c > 0 && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                        pf_empty_bar(&rc.l, rc.place, rc.lay, si),
                        (done_c - 1) as nat,
                    )][r as int]
                })
        }
}

/// Complete post-`BarSync` prefetched ring invariant (conjunction of 5 opaque parts).
pub open spec fn pf_ring_inv(rc: PfRingCtx, rs: PfRingState, st: CtaState) -> bool {
    &&& pf_ring_bar_vis(rc, rs, st)
    &&& pf_ring_full_bars(rc, rs, st)
    &&& pf_ring_empty_bars(rc, rs, st)
    &&& pf_ring_slots_tiles(rc, rs, st)
    &&& pf_ring_slot_tracking(rc, rs, st)
}

} // verus!
