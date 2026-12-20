//! Decomposed multi-stage ring invariants (`ring_bar_vis`, `ring_full_bars`,
//! `ring_empty_bars`, `ring_active_tiles`, `ring_slot_tracking`), frame lemmas,
//! and `MbarrierInit` / `BarSync` establishment proofs.
pub use super::ring_layout::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// (1) Ring barrier domain, per-thread visibility, and `barrier_phase_vclock` vector lengths.
#[verifier::opaque]
pub open spec fn ring_bar_vis(
    l: &CoreLaunch,
    place: Placement,
    rl: RingLayout,
    st: CtaState,
) -> bool {
    let stgs = rl.stages as nat;
    let n = rl.num_threads as nat;
    &&& (forall|k: (int, nat)| #[trigger]
        st.barrier_phase_vclock.dom().contains(k) ==> st.barrier_phase_vclock[k].len() == n)
    &&& (forall|addr: int| #[trigger]
        st.barriers.dom().contains(addr) <==> exists|si: nat|
            si < stgs && (addr == full_bar_addr(l, place, rl, si) || addr == empty_bar_addr(
                l,
                place,
                rl,
                si,
            )))
    &&& (forall|t: int, si: nat|
        #![trigger barrier_visible_to(st, t, full_bar_addr(l, place, rl, si))]
        #![trigger barrier_visible_to(st, t, empty_bar_addr(l, place, rl, si))]
        0 <= t < n && si < stgs ==> barrier_visible_to(st, t, full_bar_addr(l, place, rl, si))
            && barrier_visible_to(st, t, empty_bar_addr(l, place, rl, si)))
}

/// (2) `full[0..stages]` barrier counter & phase invariant.
#[verifier::opaque]
pub open spec fn ring_full_bars(
    l: &CoreLaunch,
    place: Placement,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    st: CtaState,
) -> bool {
    let stgs = rl.stages as nat;
    let s_cur = k_col % stgs;
    forall|si: nat|
        si < stgs ==> {
            let mb = #[trigger] full_bar_addr(l, place, rl, si);
            let done = slot_laps_done(k_col, stgs, si);
            let b = st.barriers[mb];
            &&& b.address == mb && b.expected == 1
            &&& if k_col < num_iters && si == s_cur {
                if tma_active_done(ta) {
                    b.generation == done + 1 && b.pending == 1 && b.debt == 0
                } else {
                    let rem_a: nat = if ta.a_state == 0 {
                        rl.a_bytes as nat
                    } else if ta.a_state == 2 {
                        0nat
                    } else if st.pending_loads.len() >= 1 && st.pending_loads[0].smem_addr
                        == slot_a_addr(l, place, rl, s_cur) {
                        st.pending_loads[0].remaining_bytes
                    } else {
                        st.pending_loads[1].remaining_bytes
                    };
                    let rem_b: nat = if ta.b_state == 0 {
                        rl.b_bytes as nat
                    } else if ta.b_state == 2 {
                        0nat
                    } else if st.pending_loads.len() >= 1 && st.pending_loads[0].smem_addr
                        == slot_b_addr(l, place, rl, s_cur) {
                        st.pending_loads[0].remaining_bytes
                    } else {
                        st.pending_loads[1].remaining_bytes
                    };
                    &&& b.generation == done
                    &&& if !ta.expect_done {
                        b.observed && b.pending == 1 && b.debt == -(((rl.a_bytes as int) - (
                        rem_a as int)) + ((rl.b_bytes as int) - (rem_b as int)))
                    } else {
                        b.pending == 0 && b.debt == (rem_a as int) + (rem_b as int) && b.debt > 0
                    }
                }
            } else {
                b.generation == done && b.pending == 1 && b.debt == 0 && b.observed
            }
        }
}

/// (3) `empty[0..stages]` barrier counter, phase, and completed-phase acquire invariant.
#[verifier::opaque]
pub open spec fn ring_empty_bars(
    l: &CoreLaunch,
    place: Placement,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    rem_arrive: nat,
    st: CtaState,
) -> bool {
    let stgs = rl.stages as nat;
    let n = rl.num_threads as nat;
    let s_cur = k_col % stgs;
    forall|si: nat|
        si < stgs ==> {
            let mb = #[trigger] empty_bar_addr(l, place, rl, si);
            let done = slot_laps_done(k_col, stgs, si);
            let b = st.barriers[mb];
            &&& b.address == mb && b.expected == n && b.debt == 0
            &&& if k_col > 0 && si == ((k_col - 1) as nat) % stgs && rem_arrive > 0 {
                &&& rem_arrive <= n
                &&& b.generation == (done - 1) as nat
                &&& b.pending == rem_arrive
                &&& b.observed
            } else {
                &&& b.generation == done
                &&& b.pending == n
                &&& (done == 0 || (k_col < num_iters && si == s_cur && ta.waited_empty))
                    ==> b.observed
            }
            &&& (forall|g: nat|
                #![trigger st.barrier_phase_vclock.dom().contains((empty_bar_addr(l, place, rl, si), g))]
                #![trigger st.barrier_phase_tma.dom().contains((empty_bar_addr(l, place, rl, si), g))]
                g < b.generation ==> {
                    let key = (mb, g);
                    &&& st.barrier_phase_vclock.dom().contains(key)
                    &&& st.barrier_phase_vclock[key].len() == n
                    &&& st.barrier_phase_tma.dom().contains(key)
                    &&& tma_has_acquired(
                        st.barrier_phase_tma[key],
                        full_bar_addr(l, place, rl, si),
                        g,
                    )
                })
        }
}

/// (4) Active slot TMA state, loaded tiles, writability for producer, and `pending_loads` shape.
#[verifier::opaque]
pub open spec fn ring_active_tiles(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    st: CtaState,
) -> bool {
    let stgs = rl.stages as nat;
    let s_cur = k_col % stgs;
    let lap_cur = k_col / stgs;
    &&& (k_col < num_iters ==> {
        &&& (ta.a_state <= 2 && ta.b_state <= 2)
        &&& (!ta.waited_empty ==> ta.a_state == 0 && ta.b_state == 0 && !ta.expect_done)
        &&& (ta.a_state == 2 ==> tile_a_loaded(s, l, inp, place, ctx0, mem, rl, k_col, st))
        &&& (ta.b_state == 2 ==> tile_b_loaded(s, l, inp, place, ctx0, mem, rl, k_col, st))
        &&& (ta.waited_empty ==> {
            &&& (forall|a: int|
                slot_a_addr(l, place, rl, s_cur) <= a < slot_a_addr(l, place, rl, s_cur) + (
                rl.a_bytes as int) && ta.a_state == 0 ==> #[trigger] smem_byte_writable(
                    st.vclock[0],
                    st.tma_acquired[0],
                    st,
                    a,
                    true,
                ))
            &&& (forall|a: int|
                slot_b_addr(l, place, rl, s_cur) <= a < slot_b_addr(l, place, rl, s_cur) + (
                rl.b_bytes as int) && ta.b_state == 0 ==> #[trigger] smem_byte_writable(
                    st.vclock[0],
                    st.tma_acquired[0],
                    st,
                    a,
                    true,
                ))
        })
    })
    &&& (k_col == num_iters ==> !ta.waited_empty && ta.a_state == 0 && ta.b_state == 0
        && !ta.expect_done)
    &&& (st.pending_loads.len() == (if ta.a_state == 1 {
        1nat
    } else {
        0nat
    }) + (if ta.b_state == 1 {
        1nat
    } else {
        0nat
    }))
    &&& (forall|i: int|
        0 <= i < st.pending_loads.len() ==> {
            let ld = #[trigger] st.pending_loads[i];
            &&& ld.issuer == 0
            &&& ld.mbar_addr == full_bar_addr(l, place, rl, s_cur)
            &&& ld.generation == lap_cur
            &&& 0 < ld.remaining_bytes <= ld.total_bytes
            &&& ((ta.a_state == 1 && ld.map_id == rl.a_map_id && ld.smem_addr == slot_a_addr(
                l,
                place,
                rl,
                s_cur,
            ) && ld.total_bytes == rl.a_bytes as nat && ld.coords == match rl.batch_dim {
                None => seq![
                    (k_col as int) * (rl.tile_k as int),
                    rl.m_axis.eval(ctx0) * (rl.tile_m as int),
                ],
                Some((ba, _)) => seq![
                    (k_col as int) * (rl.tile_k as int),
                    rl.m_axis.eval(ctx0) * (rl.tile_m as int),
                    ba.eval(ctx0),
                ],
            }) || (ta.b_state == 1 && ld.map_id == rl.b_map_id && ld.smem_addr == slot_b_addr(
                l,
                place,
                rl,
                s_cur,
            ) && ld.total_bytes == rl.b_bytes as nat && ld.coords == match rl.batch_dim {
                None => seq![
                    (k_col as int) * (rl.tile_k as int),
                    rl.n_axis.eval(ctx0) * (rl.tile_n as int),
                ],
                Some((ba, _)) => seq![
                    (k_col as int) * (rl.tile_k as int),
                    rl.n_axis.eval(ctx0) * (rl.tile_n as int),
                    ba.eval(ctx0),
                ],
            }))
        })
    &&& (st.pending_loads.len() == 2 ==> st.pending_loads[0].smem_addr
        != st.pending_loads[1].smem_addr)
}

/// (5) Shared-memory TMA sync & read-clock tracking across all ring slots.
#[verifier::opaque]
pub open spec fn ring_slot_tracking(
    l: &CoreLaunch,
    place: Placement,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    rem_arrive: nat,
    col_end_vc: Seq<nat>,
    st: CtaState,
) -> bool {
    let stgs = rl.stages as nat;
    let n = rl.num_threads as nat;
    let s_cur = k_col % stgs;
    forall|si: nat, a: int|
        #![trigger st.smem_tma_sync.dom().contains(a), slot_a_addr(l, place, rl, si)]
        #![trigger st.smem_last_reads.dom().contains(a), slot_a_addr(l, place, rl, si)]
        si < stgs && (slot_a_addr(l, place, rl, si) <= a < slot_a_addr(l, place, rl, si) + (
        rl.a_bytes as int) || slot_b_addr(l, place, rl, si) <= a < slot_b_addr(l, place, rl, si) + (
        rl.b_bytes as int)) ==> {
            let done = slot_laps_done(k_col, stgs, si);
            let in_a = slot_a_addr(l, place, rl, si) <= a < slot_a_addr(l, place, rl, si) + (
            rl.a_bytes as int);
            let in_b = slot_b_addr(l, place, rl, si) <= a < slot_b_addr(l, place, rl, si) + (
            rl.b_bytes as int);
            let cur_loaded = k_col < num_iters && si == s_cur && ((in_a && ta.a_state == 2) || (in_b
                && ta.b_state == 2));
            &&& (st.smem_tma_sync.dom().contains(a) ==> {
                let (mb, ep) = st.smem_tma_sync[a];
                mb == full_bar_addr(l, place, rl, si) && (ep < done || (cur_loaded && ep == done))
            })
            &&& (done == 0 && !cur_loaded ==> !st.smem_tma_sync.dom().contains(a)
                && !st.smem_last_reads.dom().contains(a))
            &&& (cur_loaded ==> !st.smem_last_reads.dom().contains(a))
            &&& (st.smem_last_reads.dom().contains(a) ==> forall|r: nat| #[trigger]
                st.smem_last_reads[a].dom().contains(r) ==> (r as int) < n && if k_col > 0 && si
                    == ((k_col - 1) as nat) % stgs && rem_arrive > 0 {
                    st.smem_last_reads[a][r] <= col_end_vc[r as int]
                } else {
                    done > 0 && st.smem_last_reads[a][r] <= st.barrier_phase_vclock[(
                        empty_bar_addr(l, place, rl, si),
                        (done - 1) as nat,
                    )][r as int]
                })
        }
}

/// Core multi-stage ring invariant after `BarSync` (transparent conjunction of 5 opaque parts).
pub open spec fn ring_post_barsync_inv(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    rem_arrive: nat,
    col_end_vc: Seq<nat>,
    st: CtaState,
) -> bool {
    &&& k_col <= num_iters
    &&& cta_state_shapes(st, rl.num_threads as nat)
    &&& st.pending_stores.len() == 0
    &&& st.smem_last_write == Map::<int, (nat, nat)>::empty()
    &&& st.smem_unpublished_generic == Map::<int, nat>::empty()
    &&& col_end_vc.len() == rl.num_threads as nat
    &&& ring_bar_vis(l, place, rl, st)
    &&& ring_full_bars(l, place, rl, num_iters, k_col, ta, st)
    &&& ring_empty_bars(l, place, rl, num_iters, k_col, ta, rem_arrive, st)
    &&& ring_active_tiles(s, l, inp, place, ctx0, mem, rl, num_iters, k_col, ta, st)
    &&& ring_slot_tracking(l, place, rl, num_iters, k_col, ta, rem_arrive, col_end_vc, st)
}

// ============================================================================
// Modular Opaque Sub-Invariant Frame & Monotonicity Lemmas
// ============================================================================
pub proof fn lemma_ring_bar_vis_preserve(
    l: &CoreLaunch,
    place: Placement,
    rl: RingLayout,
    pre: CtaState,
    post: CtaState,
)
    requires
        ring_bar_vis(l, place, rl, pre),
        cta_state_shapes(pre, rl.num_threads as nat),
        cta_state_shapes(post, rl.num_threads as nat),
        post.barriers.dom() =~= pre.barriers.dom(),
        post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released,
        post.barrier_release_clock == pre.barrier_release_clock,
        forall|u: int, r: int|
            0 <= u < rl.num_threads as int && 0 <= r < rl.num_threads as int ==> post.vclock[u][r]
                >= pre.vclock[u][r],
        forall|k: (int, nat)| #[trigger]
            post.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock[k].len()
                == rl.num_threads as nat,
    ensures
        ring_bar_vis(l, place, rl, post),
{
    reveal(ring_bar_vis);
    let n = rl.num_threads as nat;
    let stgs = rl.stages as nat;
    assert forall|t: int, si: nat| 0 <= t < n && si < stgs implies barrier_visible_to(
        post,
        t,
        full_bar_addr(l, place, rl, si),
    ) && barrier_visible_to(post, t, empty_bar_addr(l, place, rl, si)) by {
        assert(barrier_visible_to(pre, t, full_bar_addr(l, place, rl, si)));
        assert(barrier_visible_to(pre, t, empty_bar_addr(l, place, rl, si)));
    }
}

pub proof fn lemma_ring_full_bars_frame(
    l: &CoreLaunch,
    place: Placement,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    pre: CtaState,
    post: CtaState,
)
    requires
        ring_full_bars(l, place, rl, num_iters, k_col, ta, pre),
        post.pending_loads == pre.pending_loads,
        forall|si: nat|
            si < rl.stages as nat ==> post.barriers[#[trigger] full_bar_addr(l, place, rl, si)]
                == pre.barriers[full_bar_addr(l, place, rl, si)],
    ensures
        ring_full_bars(l, place, rl, num_iters, k_col, ta, post),
{
    reveal(ring_full_bars);
}

pub proof fn lemma_ring_empty_bars_frame(
    l: &CoreLaunch,
    place: Placement,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    rem_arrive: nat,
    pre: CtaState,
    post: CtaState,
)
    requires
        ring_empty_bars(l, place, rl, num_iters, k_col, ta, rem_arrive, pre),
        forall|si: nat|
            si < rl.stages as nat ==> post.barriers[#[trigger] empty_bar_addr(l, place, rl, si)]
                == pre.barriers[empty_bar_addr(l, place, rl, si)],
        forall|si: nat, g: nat|
            #![trigger post.barrier_phase_vclock.get((empty_bar_addr(l, place, rl, si), g))]
            #![trigger post.barrier_phase_tma.get((empty_bar_addr(l, place, rl, si), g))]
            si < rl.stages as nat ==> post.barrier_phase_vclock.get(
                (empty_bar_addr(l, place, rl, si), g),
            ) == pre.barrier_phase_vclock.get((empty_bar_addr(l, place, rl, si), g))
                && post.barrier_phase_tma.get((empty_bar_addr(l, place, rl, si), g))
                == pre.barrier_phase_tma.get((empty_bar_addr(l, place, rl, si), g)),
    ensures
        ring_empty_bars(l, place, rl, num_iters, k_col, ta, rem_arrive, post),
{
    reveal(ring_empty_bars);
    assert forall|si: nat, g: nat|
        #![trigger post.barrier_phase_vclock.dom().contains((empty_bar_addr(l, place, rl, si), g))]
        #![trigger post.barrier_phase_tma.dom().contains((empty_bar_addr(l, place, rl, si), g))]
        si < rl.stages as nat && g < post.barriers[empty_bar_addr(
            l,
            place,
            rl,
            si,
        )].generation implies {
        let mb = empty_bar_addr(l, place, rl, si);
        let key = (mb, g);
        &&& post.barrier_phase_vclock.dom().contains(key)
        &&& post.barrier_phase_vclock[key].len() == rl.num_threads as nat
        &&& post.barrier_phase_tma.dom().contains(key)
        &&& tma_has_acquired(post.barrier_phase_tma[key], full_bar_addr(l, place, rl, si), g)
    } by {
        let mb = empty_bar_addr(l, place, rl, si);
        let key = (mb, g);
        assert(post.barriers[mb] == pre.barriers[mb]);
        let _ = pre.barrier_phase_vclock.dom().contains((empty_bar_addr(l, place, rl, si), g));
        let _ = pre.barrier_phase_tma.dom().contains((empty_bar_addr(l, place, rl, si), g));
        let _ = post.barrier_phase_vclock.get((empty_bar_addr(l, place, rl, si), g));
        let _ = post.barrier_phase_tma.get((empty_bar_addr(l, place, rl, si), g));
        assert(pre.barrier_phase_vclock.dom().contains(key));
        assert(pre.barrier_phase_tma.dom().contains(key));
    }
}

pub proof fn lemma_ring_active_tiles_mono(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    pre: CtaState,
    post: CtaState,
)
    requires
        rl.num_threads > 0 && rl.stages >= 2,
        cta_state_shapes(pre, rl.num_threads as nat),
        cta_state_shapes(post, rl.num_threads as nat),
        ring_active_tiles(s, l, inp, place, ctx0, mem, rl, num_iters, k_col, ta, pre),
        post.pending_loads == pre.pending_loads,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.barriers.dom() =~= pre.barriers.dom(),
        forall|u: int| 0 <= u < rl.num_threads as int ==> post.vclock[0][u] >= pre.vclock[0][u],
        forall|mb: int, ep: nat|
            tma_has_acquired(pre.tma_acquired[0], mb, ep) ==> tma_has_acquired(
                post.tma_acquired[0],
                mb,
                ep,
            ),
    ensures
        ring_active_tiles(s, l, inp, place, ctx0, mem, rl, num_iters, k_col, ta, post),
{
    reveal(ring_active_tiles);
    if k_col < num_iters {
        let s_cur = k_col % (rl.stages as nat);
        lemma_tile_loaded_frame(s, l, inp, place, ctx0, mem, rl, k_col, pre, post);
        if ta.waited_empty {
            assert forall|a: int|
                slot_a_addr(l, place, rl, s_cur) <= a < slot_a_addr(l, place, rl, s_cur) + (
                rl.a_bytes as int) && ta.a_state == 0 implies smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ) by {
                assert(smem_byte_writable(pre.vclock[0], pre.tma_acquired[0], pre, a, true));
            }
            assert forall|a: int|
                slot_b_addr(l, place, rl, s_cur) <= a < slot_b_addr(l, place, rl, s_cur) + (
                rl.b_bytes as int) && ta.b_state == 0 implies smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ) by {
                assert(smem_byte_writable(pre.vclock[0], pre.tma_acquired[0], pre, a, true));
            }
        }
    }
}

pub proof fn lemma_ring_slot_tracking_frame(
    l: &CoreLaunch,
    place: Placement,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    rem_arrive: nat,
    col_end_vc: Seq<nat>,
    pre: CtaState,
    post: CtaState,
)
    requires
        ring_empty_bars(l, place, rl, num_iters, k_col, ta, rem_arrive, pre),
        ring_slot_tracking(l, place, rl, num_iters, k_col, ta, rem_arrive, col_end_vc, pre),
        post.smem_tma_sync == pre.smem_tma_sync,
        post.smem_last_reads == pre.smem_last_reads,
        forall|si: nat, g: nat|
            si < rl.stages as nat ==> #[trigger] post.barrier_phase_vclock.get(
                (empty_bar_addr(l, place, rl, si), g),
            ) == pre.barrier_phase_vclock.get((empty_bar_addr(l, place, rl, si), g)),
    ensures
        ring_slot_tracking(l, place, rl, num_iters, k_col, ta, rem_arrive, col_end_vc, post),
{
    reveal(ring_empty_bars);
    reveal(ring_slot_tracking);
    let stgs = rl.stages as nat;
    assert forall|si: nat|
        si < stgs && !(k_col > 0 && si == ((k_col - 1) as nat) % stgs && rem_arrive > 0)
            && slot_laps_done(k_col, stgs, si) > 0 implies {
        let key = (empty_bar_addr(l, place, rl, si), (slot_laps_done(k_col, stgs, si) - 1) as nat);
        post.barrier_phase_vclock[key] == pre.barrier_phase_vclock[key]
    } by {
        let done = slot_laps_done(k_col, stgs, si);
        let g = (done - 1) as nat;
        let mb = empty_bar_addr(l, place, rl, si);
        let _ = pre.barrier_phase_vclock.dom().contains((empty_bar_addr(l, place, rl, si), g));
        let _ = post.barrier_phase_vclock.get((empty_bar_addr(l, place, rl, si), g));
        assert(pre.barrier_phase_vclock.dom().contains((mb, g)));
    }
}

/// Pure frame preservation of `ring_post_barsync_inv` whenever ring/smem/barrier fields are unchanged.
pub proof fn lemma_ring_inv_frame(
    s: &OpSpec,
    l: &CoreLaunch,
    inp: &InputState,
    place: Placement,
    ctx0: ThreadContext,
    mem: Map<int, int>,
    rl: RingLayout,
    num_iters: nat,
    k_col: nat,
    ta: TmaActive,
    rem_arrive: nat,
    col_end_vc: Seq<nat>,
    pre: CtaState,
    post: CtaState,
)
    requires
        rl.num_threads > 0 && rl.stages >= 2,
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            ctx0,
            mem,
            rl,
            num_iters,
            k_col,
            ta,
            rem_arrive,
            col_end_vc,
            pre,
        ),
        cta_state_shapes(post, rl.num_threads as nat),
        post.pending_loads == pre.pending_loads,
        post.pending_stores == pre.pending_stores,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_last_write == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
        post.barriers == pre.barriers,
        post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released,
        post.barrier_release_clock == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.barrier_phase_tma == pre.barrier_phase_tma,
        post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired,
    ensures
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            ctx0,
            mem,
            rl,
            num_iters,
            k_col,
            ta,
            rem_arrive,
            col_end_vc,
            post,
        ),
{
    assert(forall|k: (int, nat)| #[trigger]
        post.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock[k].len()
            == rl.num_threads as nat) by {
        reveal(ring_bar_vis);
    }
    lemma_ring_bar_vis_preserve(l, place, rl, pre, post);
    lemma_ring_full_bars_frame(l, place, rl, num_iters, k_col, ta, pre, post);
    lemma_ring_empty_bars_frame(l, place, rl, num_iters, k_col, ta, rem_arrive, pre, post);
    lemma_ring_active_tiles_mono(s, l, inp, place, ctx0, mem, rl, num_iters, k_col, ta, pre, post);
    lemma_ring_slot_tracking_frame(
        l,
        place,
        rl,
        num_iters,
        k_col,
        ta,
        rem_arrive,
        col_end_vc,
        pre,
        post,
    );
}

/// One `MbarrierInit` step by thread 0 on either `full[si]` or `empty[si]`.
pub proof fn lemma_ring_init_mbar_step(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: CtaState,
    rl: RingLayout,
    addr: int,
    expected: u32,
    target: MbarTarget,
) -> (post: CtaState)
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
        cta_state_shapes(pre, contexts.len()),
        contexts.len() == rl.num_threads as nat,
        pre.threads[0].pc < lines.len(),
        lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit { target, expected_arrivals: expected },
        }),
        0 < expected <= 1048575,
        resolve_mbar_target(l, place, pre.threads[0], target) == Some(addr),
        exists|si: nat|
            si < rl.stages as nat && (addr == full_bar_addr(l, place, rl, si) || addr
                == empty_bar_addr(l, place, rl, si)),
        !pre.barriers.dom().contains(addr),
        forall|mb: int| #[trigger]
            pre.barriers.dom().contains(mb) ==> exists|si: nat|
                si < rl.stages as nat && (mb == full_bar_addr(l, place, rl, si) || mb
                    == empty_bar_addr(l, place, rl, si)),
        pre.smem == Map::<int, int>::empty(),
        pre.pending_loads.len() == 0 && pre.pending_stores.len() == 0 && pre.pending_wgmmas.len()
            == 0,
    ensures
        cta_step_single_thread(s, l, inp, place, lines, contexts, pre, post, 0),
        cta_state_shapes(post, contexts.len()),
        post.threads[0] == spec_with_pc(pre.threads[0], pre.threads[0].pc + 1),
        post.barriers == pre.barriers.insert(addr, phase::start(addr, expected as nat)),
        post.barrier_init_owner == pre.barrier_init_owner.insert(addr, 0nat),
        post.barrier_released == pre.barrier_released.insert(addr, false),
        post.smem == pre.smem && post.events == pre.events && post.vclock == pre.vclock,
        post.pending_loads.len() == 0 && post.pending_stores.len() == 0 && post.pending_wgmmas.len()
            == 0,
        forall|u: int| 1 <= u < contexts.len() ==> post.threads[u] == pre.threads[u],
{
    reveal(cta_step_single_thread);
    lemma_ring_regions_disjoint(s, l, cs, place, rl);
    assert forall|mb: int| #[trigger] pre.barriers.dom().contains(mb) implies !spans_overlap(
        mb,
        8,
        addr,
        8,
    ) by {
        assert(mb != addr);
    }
    let th = pre.threads[0];
    let inst = KernelInst::MbarrierInit { target, expected_arrivals: expected };
    CtaState {
        threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
        barriers: pre.barriers.insert(addr, phase::start(addr, expected as nat)),
        barrier_init_owner: pre.barrier_init_owner.insert(addr, 0nat),
        barrier_released: pre.barrier_released.insert(addr, false),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, 0, inst),
        ..pre
    }
}

/// Prove `BarSync` after `FenceMbarrierInitReleaseCluster` establishes `ring_post_barsync_inv`.
pub proof fn lemma_barsync_establishes_ring_inv(
    s: &OpSpec,
    l: &CoreLaunch,
    cs: &ContractionSpec,
    inp: &InputState,
    svc: AsyncService,
    c: int,
    place: Placement,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    pre: CtaState,
    rl: RingLayout,
    num_iters: nat,
    pc: nat,
) -> (post: CtaState)
    requires
        rl.valid(s, l, cs),
        placement::general_admissible(l, place),
        cta_state_shapes(pre, contexts.len()),
        contexts.len() == rl.num_threads as nat,
        pc < lines.len(),
        lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        forall|t: int|
            0 <= t < contexts.len() ==> (#[trigger] pre.threads[t]).pc == pc && pre.bar_epoch[t]
                == pre.bar_epoch[0] && pre.block_branch_history[t] == pre.block_branch_history[0],
        pre.smem == Map::<int, int>::empty(),
        pre.smem_last_write == Map::<int, (nat, nat)>::empty(),
        pre.smem_last_reads == Map::<int, Map<nat, nat>>::empty(),
        pre.smem_tma_sync == Map::<int, (int, nat)>::empty(),
        pre.smem_unpublished_generic == Map::<int, nat>::empty(),
        pre.barrier_phase_vclock == Map::<(int, nat), Seq<nat>>::empty(),
        pre.pending_loads.len() == 0 && pre.pending_stores.len() == 0 && pre.pending_wgmmas.len()
            == 0,
        forall|addr: int| #[trigger]
            pre.barriers.dom().contains(addr) <==> exists|si: nat|
                si < rl.stages as nat && (addr == full_bar_addr(l, place, rl, si) || addr
                    == empty_bar_addr(l, place, rl, si)),
        forall|si: nat|
            si < rl.stages as nat ==> {
                let mf = #[trigger] full_bar_addr(l, place, rl, si);
                let me = empty_bar_addr(l, place, rl, si);
                &&& pre.barriers[mf] == phase::start(mf, 1)
                &&& pre.barriers[me] == phase::start(me, rl.num_threads as nat)
                &&& pre.barrier_init_owner.dom().contains(mf) && pre.barrier_init_owner[mf] == 0
                &&& pre.barrier_init_owner.dom().contains(me) && pre.barrier_init_owner[me] == 0
                &&& pre.barrier_released.dom().contains(mf) && pre.barrier_released[mf]
                &&& pre.barrier_released.dom().contains(me) && pre.barrier_released[me]
                &&& pre.barrier_release_clock.dom().contains(mf) && pre.barrier_release_clock[mf]
                    <= pre.vclock[0][0]
                &&& pre.barrier_release_clock.dom().contains(me) && pre.barrier_release_clock[me]
                    <= pre.vclock[0][0]
            },
    ensures
        cta_step(s, l, inp, svc, c, place, lines, contexts, pre, post),
        ring_post_barsync_inv(
            s,
            l,
            inp,
            place,
            contexts[0],
            mem,
            rl,
            num_iters,
            0,
            tma_active_idle(),
            0,
            post.vclock[0],
            post,
        ),
        forall|t: int|
            0 <= t < contexts.len() ==> post.threads[t] == spec_with_pc(pre.threads[t], pc + 1),
        post.events == pre.events && post.ideal_regs == pre.ideal_regs && post.global_ideal
            == pre.global_ideal,
{
    reveal(cta_step);
    let n = contexts.len();
    let merged_vc = vclock_join_range(pre.vclock, 0, n as int, n);
    let merged_acq = tma_acq_join_range(pre.tma_acquired, 0, n as int);
    let post = CtaState {
        threads: Seq::new(n, |t: int| spec_with_pc(pre.threads[t], pc + 1)),
        vclock: Seq::new(n, |t: int| vclock_tick(merged_vc, t)),
        tma_acquired: Seq::new(n, |_: int| merged_acq),
        bar_epoch: Seq::new(n, |t: int| pre.bar_epoch[t] + 1),
        ..pre
    };
    lemma_ring_regions_disjoint(s, l, cs, place, rl);
    lemma_vclock_join_ge(pre.vclock, 0, n as int, n, 0, 0);
    assert(ring_bar_vis(l, place, rl, post)) by {
        reveal(ring_bar_vis);
        assert forall|t: int, si: nat|
            0 <= t < n && si < rl.stages as nat implies barrier_visible_to(
            post,
            t,
            full_bar_addr(l, place, rl, si),
        ) && barrier_visible_to(post, t, empty_bar_addr(l, place, rl, si)) by {
            assert(post.vclock[t][0] >= merged_vc[0] && merged_vc[0] >= pre.vclock[0][0]);
            let mf = full_bar_addr(l, place, rl, si);
            let me = empty_bar_addr(l, place, rl, si);
            assert(post.barriers.dom().contains(mf) && post.barriers.dom().contains(me));
        }
    }
    assert(ring_full_bars(l, place, rl, num_iters, 0, tma_active_idle(), post)) by {
        reveal(ring_full_bars);
        assert(0nat % (rl.stages as nat) == 0nat);
    }
    assert(ring_empty_bars(l, place, rl, num_iters, 0, tma_active_idle(), 0, post)) by {
        reveal(ring_empty_bars);
        assert forall|si: nat| si < rl.stages as nat implies {
            let me = #[trigger] empty_bar_addr(l, place, rl, si);
            post.barriers[me] == phase::start(me, n) && slot_laps_done(0, rl.stages as nat, si) == 0
        } by {
            let _ = full_bar_addr(l, place, rl, si);
        }
    }
    assert(ring_active_tiles(
        s,
        l,
        inp,
        place,
        contexts[0],
        mem,
        rl,
        num_iters,
        0,
        tma_active_idle(),
        post,
    )) by {
        reveal(ring_active_tiles);
    }
    assert(ring_slot_tracking(
        l,
        place,
        rl,
        num_iters,
        0,
        tma_active_idle(),
        0,
        post.vclock[0],
        post,
    )) by {
        reveal(ring_slot_tracking);
    }
    post
}

} // verus!
