//! Auxiliary `MbarrierArriveExpectTx` ring-invariant preservation helpers.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_tma::*;
use super::prefetch_tiles::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Helper: single pending load at `addr` with `0 < remaining <= bytes` has bounded `pf_pending_rem_at`.
proof fn lemma_pf_pending_rem_le_bytes(loads: Seq<PendingTmaLoad>, addr: int, bytes: nat)
    requires
        pf_pending_cnt_at(loads, addr) <= 1,
        forall|i: int|
            0 <= i < loads.len() && (#[trigger] loads[i]).smem_addr == addr ==> 0
                < loads[i].remaining_bytes <= bytes,
    ensures
        pf_pending_rem_at(loads, addr) <= bytes,
        pf_pending_cnt_at(loads, addr) == 1 ==> pf_pending_rem_at(loads, addr) > 0,
    decreases loads.len(),
{
    if loads.len() > 0 {
        let prev = loads.drop_last();
        let last = loads.last();
        assert(last == loads[loads.len() - 1]);
        assert forall|i: int|
            0 <= i < prev.len() && (#[trigger] prev[i]).smem_addr == addr implies 0
            < prev[i].remaining_bytes <= bytes by {
            assert(prev[i] == loads[i]);
        }
        if last.smem_addr == addr {
            assert(pf_pending_cnt_at(prev, addr) == 0);
            lemma_pf_pending_cnt_zero_rem(prev, addr);
        } else {
            lemma_pf_pending_rem_le_bytes(prev, addr, bytes);
        }
    }
}

/// Bound `pf_pending_rem_at` for slot `si`'s A and B spans from `pf_ring_slots_tiles`.
pub(super) proof fn lemma_pf_slot_rem_bounds(rc: PfRingCtx, rs: PfRingState, st: CtaState, si: nat)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_slots_tiles(rc, rs, st),
        si < rc.lay.stages as nat,
        rs.slots[si as int].active,
    ensures
        ({
            let sl = rs.slots[si as int];
            let rem_a = pf_pending_rem_at(st.pending_loads, pf_slot_a(&rc.l, rc.place, rc.lay, si));
            let rem_b = pf_pending_rem_at(st.pending_loads, pf_slot_b(&rc.l, rc.place, rc.lay, si));
            &&& rem_a <= rc.lay.a_bytes as nat && rem_b <= rc.lay.b_bytes as nat
            &&& (sl.a_st == 1 ==> rem_a > 0)
            &&& (sl.b_st == 1 ==> rem_b > 0)
        }),
{
    reveal(pf_ring_slots_tiles);
    let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
    let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
    assert forall|i: int|
        0 <= i < st.pending_loads.len() && (#[trigger] st.pending_loads[i]).smem_addr
            == sa implies 0 < st.pending_loads[i].remaining_bytes <= rc.lay.a_bytes as nat by {
        let ldi = st.pending_loads[i];
        let sj = choose|sj: nat|
            sj < rc.lay.stages as nat && rs.slots[sj as int].active && ((rs.slots[sj as int].a_st
                == 1 && ldi.smem_addr == pf_slot_a(&rc.l, rc.place, rc.lay, sj) && ldi.total_bytes
                == rc.lay.a_bytes as nat) || (rs.slots[sj as int].b_st == 1 && ldi.smem_addr
                == pf_slot_b(&rc.l, rc.place, rc.lay, sj) && ldi.total_bytes
                == rc.lay.b_bytes as nat));
        if ldi.smem_addr == pf_slot_b(&rc.l, rc.place, rc.lay, sj) {
            lemma_pf_slot_spans_disjoint(rc, si, false, sj, true);
        }
    }
    assert forall|i: int|
        0 <= i < st.pending_loads.len() && (#[trigger] st.pending_loads[i]).smem_addr
            == sb implies 0 < st.pending_loads[i].remaining_bytes <= rc.lay.b_bytes as nat by {
        let ldi = st.pending_loads[i];
        let sj = choose|sj: nat|
            sj < rc.lay.stages as nat && rs.slots[sj as int].active && ((rs.slots[sj as int].a_st
                == 1 && ldi.smem_addr == pf_slot_a(&rc.l, rc.place, rc.lay, sj) && ldi.total_bytes
                == rc.lay.a_bytes as nat) || (rs.slots[sj as int].b_st == 1 && ldi.smem_addr
                == pf_slot_b(&rc.l, rc.place, rc.lay, sj) && ldi.total_bytes
                == rc.lay.b_bytes as nat));
        if ldi.smem_addr == pf_slot_a(&rc.l, rc.place, rc.lay, sj) {
            lemma_pf_slot_spans_disjoint(rc, si, true, sj, false);
        }
    }
    lemma_pf_pending_rem_le_bytes(st.pending_loads, sa, rc.lay.a_bytes as nat);
    lemma_pf_pending_rem_le_bytes(st.pending_loads, sb, rc.lay.b_bytes as nat);
}

/// Shared post-state relation for `MbarrierArriveExpectTx(full[si])`.
pub(super) open spec fn pf_expect_tx_rel(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    si: nat,
) -> bool {
    let n = rc.lay.num_threads as nat;
    let sl = rs.slots[si as int];
    let mb = pf_full_bar(&rc.l, rc.place, rc.lay, si);
    let epoch = pre.barriers[mb].generation;
    let key = (mb, epoch);
    let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
        pre.barrier_phase_vclock[key]
    } else {
        pf_zero_vclock(n)
    };
    let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
        pre.barrier_phase_tma[key]
    } else {
        Map::empty()
    };
    let next_b = phase::change(pre.barriers[mb], phase::Change::Arrive(rc.lay.tx_bytes))->Some_0;
    &&& sl.active && sl.a_st >= 1 && sl.b_st >= 1 && !sl.expect_done
    &&& post.barriers == pre.barriers.insert(mb, next_b)
    &&& post.global_ideal == pre.global_ideal
    &&& post.barrier_init_owner == pre.barrier_init_owner
    &&& post.barrier_released == pre.barrier_released
    &&& post.barrier_release_clock == pre.barrier_release_clock
    &&& post.barrier_phase_vclock == pre.barrier_phase_vclock.insert(
        key,
        vclock_max_two(prev_pvc, pre.vclock[0]),
    )
    &&& post.barrier_phase_tma == pre.barrier_phase_tma.insert(
        key,
        map_max_nat(prev_pacq, pre.tma_acquired[0]),
    )
    &&& post.vclock == pre.vclock.update(0, vclock_tick(pre.vclock[0], 0))
    &&& post.tma_acquired == pre.tma_acquired
    &&& post.pending_loads == pre.pending_loads
    &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
    &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads == pre.smem_last_reads
    &&& post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
        == pre.smem_unpublished_generic
}

/// Isolated `pf_ring_bar_vis` preservation for `MbarrierArriveExpectTx`.
pub(super) proof fn lemma_pf_bar_vis_expect_tx(
    rc: PfRingCtx,
    rs: PfRingState,
    rs2: PfRingState,
    pre: CtaState,
    post: CtaState,
    si: nat,
)
    requires
        pf_ring_ctx_ok(rc),
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_bar_vis(rc, rs, pre),
        si < rc.lay.stages as nat,
        rs2.slots.len() == rs.slots.len() && rs2.prev_end_vc == rs.prev_end_vc && rs2.epi_arrived
            == rs.epi_arrived,
        pf_expect_tx_rel(rc, rs, pre, post, si),
    ensures
        pf_ring_bar_vis(rc, rs2, post),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let n = rc.lay.num_threads as nat;
    assert(n == 128 || n == 32) by {
        reveal(PrefetchLayout::valid);
    }
    reveal(pf_ring_bar_vis);
    let mb = pf_full_bar(&rc.l, rc.place, rc.lay, si);
    assert(pre.barriers.dom().contains(mb) && post.barriers.dom() == pre.barriers.dom());
    assert forall|u: int, sj: nat|
        0 <= u < n && sj < rc.lay.stages as nat implies barrier_visible_to(
        post,
        u,
        pf_full_bar(&rc.l, rc.place, rc.lay, sj),
    ) && barrier_visible_to(post, u, pf_empty_bar(&rc.l, rc.place, rc.lay, sj)) by {
        let mf = pf_full_bar(&rc.l, rc.place, rc.lay, sj);
        let me = pf_empty_bar(&rc.l, rc.place, rc.lay, sj);
        assert(barrier_visible_to(pre, u, mf) && barrier_visible_to(pre, u, me));
        let of = pre.barrier_init_owner[mf] as int;
        let oe = pre.barrier_init_owner[me] as int;
        assert(post.vclock[u][of] >= pre.vclock[u][of] && post.vclock[u][oe] >= pre.vclock[u][oe]);
    }
    if rc.lay.is_tma_epi() {
        let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
        assert forall|u: int| 0 <= u < n implies #[trigger] barrier_visible_to(post, u, eb) by {
            assert(barrier_visible_to(pre, u, eb));
            let oe = pre.barrier_init_owner[eb] as int;
            assert(post.vclock[u][oe] >= pre.vclock[u][oe]);
        }
    }
}

/// Isolated `pf_ring_full_bars` update for `MbarrierArriveExpectTx`.
pub(super) proof fn lemma_pf_full_bars_expect_tx(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    si: nat,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_full_bars(rc, rs, pre),
        pf_ring_slots_tiles(rc, rs, pre),
        si < rc.lay.stages as nat,
        pf_expect_tx_rel(rc, rs, pre, post, si),
    ensures
        ({
            let sl2 = PfSlot { expect_done: true, ..rs.slots[si as int] };
            pf_ring_full_bars(
                rc,
                PfRingState { slots: rs.slots.update(si as int, sl2), ..rs },
                post,
            )
        }),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    lemma_pf_slot_rem_bounds(rc, rs, pre, si);
    assert(rs.slots[si as int].a_st <= 2 && rs.slots[si as int].b_st <= 2) by {
        reveal(pf_ring_slots_tiles);
    }
    assert(rc.lay.tx_bytes == rc.lay.a_bytes + rc.lay.b_bytes && rc.lay.tx_bytes <= 1048575) by {
        reveal(PrefetchLayout::valid);
    }
    reveal(pf_ring_full_bars);
}

/// Isolated `pf_ring_slots_tiles` preservation for `MbarrierArriveExpectTx`.
pub(super) proof fn lemma_pf_slots_tiles_expect_tx(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    si: nat,
)
    requires
        pf_ring_ctx_ok(rc),
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_slots_tiles(rc, rs, pre),
        si < rc.lay.stages as nat,
        post.barriers.dom() == pre.barriers.dom(),
        pf_expect_tx_rel(rc, rs, pre, post, si),
    ensures
        ({
            let sl2 = PfSlot { expect_done: true, ..rs.slots[si as int] };
            pf_ring_slots_tiles(
                rc,
                PfRingState { slots: rs.slots.update(si as int, sl2), ..rs },
                post,
            )
        }),
{
    assert(rc.lay.num_threads == 128 || rc.lay.num_threads == 32) by {
        reveal(PrefetchLayout::valid);
    }
    reveal(pf_ring_slots_tiles);
    let tc = PfTileCtx {
        s: rc.s,
        l: rc.l,
        inp: rc.inp,
        place: rc.place,
        ctx0: rc.ctx0,
        lay: rc.lay,
    };
    let sl2 = PfSlot { expect_done: true, ..rs.slots[si as int] };
    let rs2 = PfRingState { slots: rs.slots.update(si as int, sl2), ..rs };
    lemma_pf_slots_pending_update(rs.slots, si as int, sl2);
    assert(post.vclock[0].len() == pre.vclock[0].len());
    assert forall|sj: nat|
        #![trigger pf_slot_a(&rc.l, rc.place, rc.lay, sj)]
        #![trigger pf_slot_b(&rc.l, rc.place, rc.lay, sj)]
        #![trigger rs2.slots[sj as int]]
        sj < rc.lay.stages as nat implies {
        let slj = rs2.slots[sj as int];
        let kj = slj.lap * (rc.lay.stages as nat) + sj;
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
        &&& (slj.active && slj.a_st == 2 ==> pf_tile_a_loaded(
            &rc.s,
            &rc.l,
            &rc.inp,
            rc.place,
            rc.ctx0,
            rc.lay,
            kj,
            post,
        ))
        &&& (slj.active && slj.b_st == 2 ==> pf_tile_b_loaded(
            &rc.s,
            &rc.l,
            &rc.inp,
            rc.place,
            rc.ctx0,
            rc.lay,
            kj,
            post,
        ))
        &&& (slj.waited_empty && (!slj.active || slj.a_st == 0) ==> forall|a: int|
            sa <= a < sa + (rc.lay.a_bytes as int) ==> #[trigger] smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ))
        &&& (slj.waited_empty && (!slj.active || slj.b_st == 0) ==> forall|a: int|
            sb <= a < sb + (rc.lay.b_bytes as int) ==> #[trigger] smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ))
    } by {
        let slj = rs.slots[sj as int];
        lemma_pf_tiles_eq_smem(tc, slj.lap * (rc.lay.stages as nat) + sj, pre, post);
        if sj != si {
            let slj = rs.slots[sj as int];
            let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
            let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
            if slj.waited_empty && (!slj.active || slj.a_st == 0) {
                assert forall|a: int|
                    sa <= a < sa + (rc.lay.a_bytes as int) implies #[trigger] smem_byte_writable(
                    post.vclock[0],
                    post.tma_acquired[0],
                    post,
                    a,
                    true,
                ) by {
                    assert(smem_byte_writable(pre.vclock[0], pre.tma_acquired[0], pre, a, true));
                    if post.smem_last_write.dom().contains(a) {
                        let (w, _) = post.smem_last_write[a];
                        assert(post.vclock[0][w as int] >= pre.vclock[0][w as int]);
                    }
                    if post.smem_tma_sync.dom().contains(a) {
                        let (m, ep) = post.smem_tma_sync[a];
                        assert(tma_has_acquired(post.tma_acquired[0], m, ep));
                    }
                    assert forall|r: nat|
                        post.smem_last_reads.dom().contains(a)
                            && #[trigger] post.smem_last_reads[a].dom().contains(r) && (r as int)
                            < post.vclock[0].len() implies post.vclock[0][r as int]
                        >= pre.vclock[0][r as int] by {}
                }
            }
            if slj.waited_empty && (!slj.active || slj.b_st == 0) {
                assert forall|a: int|
                    sb <= a < sb + (rc.lay.b_bytes as int) implies #[trigger] smem_byte_writable(
                    post.vclock[0],
                    post.tma_acquired[0],
                    post,
                    a,
                    true,
                ) by {
                    assert(smem_byte_writable(pre.vclock[0], pre.tma_acquired[0], pre, a, true));
                    if post.smem_last_write.dom().contains(a) {
                        let (w, _) = post.smem_last_write[a];
                        assert(post.vclock[0][w as int] >= pre.vclock[0][w as int]);
                    }
                    if post.smem_tma_sync.dom().contains(a) {
                        let (m, ep) = post.smem_tma_sync[a];
                        assert(tma_has_acquired(post.tma_acquired[0], m, ep));
                    }
                    assert forall|r: nat|
                        post.smem_last_reads.dom().contains(a)
                            && #[trigger] post.smem_last_reads[a].dom().contains(r) && (r as int)
                            < post.vclock[0].len() implies post.vclock[0][r as int]
                        >= pre.vclock[0][r as int] by {}
                }
            }
        }
    }
}

} // verus!
