//! Tile contents and slot writability across ring barrier waits.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_tiles::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Helper: prove `smem_byte_writable` on slot `si` after `wait_empty` passes (no `pf_ring_slots_tiles` reveal).
proof fn lemma_pf_wait_empty_slot_writable(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    si: nat,
)
    requires
        pf_ring_ctx_ok(rc),
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_bar_vis(rc, rs, pre),
        pf_ring_empty_bars(rc, rs, pre),
        pf_ring_slot_tracking(rc, rs, pre),
        si < rc.lay.stages as nat,
        ({
            let sl = rs.slots[si as int];
            let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            let target_lap: nat = if !sl.active {
                sl.lap
            } else {
                sl.lap + 1
            };
            &&& (target_lap == 0 ==> !sl.active && !sl.waited_empty)
            &&& (target_lap > 0 ==> pf_slot_done(sl) && pre.barriers[mb].generation == sl.lap + 1
                && !(rs.cons_k > 0 && si == ((rs.cons_k - 1) as nat) % (rc.lay.stages as nat)
                && rs.rem_arrive > 0) && (forall|j: int|
                0 <= j < pre.vclock.len() ==> post.vclock[0][j] >= pre.barrier_phase_vclock[(
                    mb,
                    sl.lap,
                )][j]) && tma_has_acquired(
                post.tma_acquired[0],
                pf_full_bar(&rc.l, rc.place, rc.lay, si),
                sl.lap,
            ))
            &&& post.barriers.dom() == pre.barriers.dom()
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
            &&& post.vclock.len() == pre.vclock.len() && post.tma_acquired.len()
                == pre.tma_acquired.len()
            &&& post.vclock[0].len() == pre.vclock[0].len()
        }),
    ensures
        forall|a: int|
            (pf_slot_a(&rc.l, rc.place, rc.lay, si) <= a < pf_slot_a(&rc.l, rc.place, rc.lay, si)
                + (rc.lay.a_bytes as int) || pf_slot_b(&rc.l, rc.place, rc.lay, si) <= a
                < pf_slot_b(&rc.l, rc.place, rc.lay, si) + (rc.lay.b_bytes as int))
                ==> #[trigger] smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ),
{
    assert(rc.lay.num_threads == 128 || rc.lay.num_threads == 32) by {
        reveal(PrefetchLayout::valid);
    }
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let sl = rs.slots[si as int];
    let target_lap: nat = if !sl.active {
        sl.lap
    } else {
        sl.lap + 1
    };
    let sa = pf_slot_a(&rc.l, rc.place, rc.lay, si);
    let sb = pf_slot_b(&rc.l, rc.place, rc.lay, si);
    assert(pre.vclock[0].len() == pre.vclock.len());
    assert forall|a: int|
        (sa <= a < sa + (rc.lay.a_bytes as int) || sb <= a < sb + (
        rc.lay.b_bytes as int)) implies #[trigger] smem_byte_writable(
        post.vclock[0],
        post.tma_acquired[0],
        post,
        a,
        true,
    ) by {
        reveal(pf_ring_slot_tracking);
        reveal(pf_ring_bar_vis);
        assert(!post.smem_last_write.dom().contains(a)
            && !post.smem_unpublished_generic.dom().contains(a));
        assert forall|mb: int| #[trigger] post.barriers.dom().contains(mb) implies !(mb <= a < mb
            + 8) by {
            assert(pre.barriers.dom().contains(mb));
        }
        if target_lap == 0 {
            assert(!post.smem_tma_sync.dom().contains(a) && !post.smem_last_reads.dom().contains(
                a,
            ));
        } else {
            reveal(pf_ring_empty_bars);
            let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            let done_c = pf_cons_laps_done(rs.cons_k, rc.lay.stages as nat, si);
            assert(pre.barriers[mb].generation == done_c && done_c == sl.lap + 1);
            if post.smem_tma_sync.dom().contains(a) {
                let (m2, ep) = post.smem_tma_sync[a];
                assert(m2 == pf_full_bar(&rc.l, rc.place, rc.lay, si) && ep <= sl.lap);
            }
            assert forall|r: nat|
                post.smem_last_reads.dom().contains(a)
                    && #[trigger] post.smem_last_reads[a].dom().contains(r) implies (r as int)
                < post.vclock[0].len() && post.vclock[0][r as int]
                >= post.smem_last_reads[a][r] by {
                assert(post.smem_last_reads[a][r] <= pre.barrier_phase_vclock[(
                    mb,
                    sl.lap,
                )][r as int]);
            }
        }
    }
}

/// Isolated `pf_ring_slots_tiles` preservation for `wait_empty` when `passed == true`.
pub proof fn lemma_pf_slots_tiles_wait_empty(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    si: nat,
)
    requires
        pf_ring_ctx_ok(rc),
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_inv(rc, rs, pre),
        si < rc.lay.stages as nat,
        ({
            let sl = rs.slots[si as int];
            let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            let target_lap: nat = if !sl.active {
                sl.lap
            } else {
                sl.lap + 1
            };
            &&& (target_lap == 0 ==> !sl.active && !sl.waited_empty)
            &&& (target_lap > 0 ==> pf_slot_done(sl) && pre.barriers[mb].generation == sl.lap + 1
                && !(rs.cons_k > 0 && si == ((rs.cons_k - 1) as nat) % (rc.lay.stages as nat)
                && rs.rem_arrive > 0) && (forall|j: int|
                0 <= j < pre.vclock.len() ==> post.vclock[0][j] >= pre.barrier_phase_vclock[(
                    mb,
                    sl.lap,
                )][j]) && tma_has_acquired(
                post.tma_acquired[0],
                pf_full_bar(&rc.l, rc.place, rc.lay, si),
                sl.lap,
            ))
            &&& post.barriers.dom() == pre.barriers.dom()
            &&& post.global_ideal == pre.global_ideal
            &&& post.pending_loads == pre.pending_loads
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
            &&& post.vclock.len() == pre.vclock.len() && post.tma_acquired.len()
                == pre.tma_acquired.len()
            &&& post.vclock[0].len() == pre.vclock[0].len()
            &&& (forall|j: int| 0 <= j < pre.vclock.len() ==> post.vclock[0][j] >= pre.vclock[0][j])
            &&& (forall|m: int, g: nat|
                tma_has_acquired(pre.tma_acquired[0], m, g) ==> tma_has_acquired(
                    post.tma_acquired[0],
                    m,
                    g,
                ))
        }),
    ensures
        ({
            let sl = rs.slots[si as int];
            let target_lap: nat = if !sl.active {
                sl.lap
            } else {
                sl.lap + 1
            };
            let sl2 = PfSlot {
                lap: target_lap,
                active: false,
                waited_empty: true,
                a_st: 0,
                b_st: 0,
                expect_done: false,
            };
            pf_ring_slots_tiles(
                rc,
                PfRingState { slots: rs.slots.update(si as int, sl2), ..rs },
                post,
            )
        }),
{
    lemma_pf_wait_empty_slot_writable(rc, rs, pre, post, si);
    reveal(pf_ring_slots_tiles);
    let tc = PfTileCtx {
        s: rc.s,
        l: rc.l,
        inp: rc.inp,
        place: rc.place,
        ctx0: rc.ctx0,
        lay: rc.lay,
    };
    assert(rc.lay.num_threads == 128 || rc.lay.num_threads == 32) by {
        reveal(PrefetchLayout::valid);
    }
    assert(pre.vclock[0].len() == pre.vclock.len());
    let sl = rs.slots[si as int];
    let target_lap: nat = if !sl.active {
        sl.lap
    } else {
        sl.lap + 1
    };
    let sl2 = PfSlot {
        lap: target_lap,
        active: false,
        waited_empty: true,
        a_st: 0,
        b_st: 0,
        expect_done: false,
    };
    let rs2 = PfRingState { slots: rs.slots.update(si as int, sl2), ..rs };
    lemma_pf_slots_pending_update(rs.slots, si as int, sl2);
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
        if sj != si {
            let slj = rs.slots[sj as int];
            let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
            let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
            lemma_pf_tiles_eq_smem(tc, slj.lap * (rc.lay.stages as nat) + sj, pre, post);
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

/// Isolated `pf_ring_slots_tiles` frame when slots/SMEM/loads are unchanged and vclock/tma only grow.
pub proof fn lemma_pf_wait_slots_tiles_frame(
    rc: PfRingCtx,
    rs: PfRingState,
    rs2: PfRingState,
    pre: CtaState,
    post: CtaState,
)
    requires
        pf_ring_slots_tiles(rc, rs, pre),
        rs2.slots == rs.slots,
        pre.vclock.len() == rc.lay.num_threads as nat && pre.vclock.len() > 0,
        pre.tma_acquired.len() == rc.lay.num_threads as nat,
        post.vclock.len() == pre.vclock.len() && post.tma_acquired.len() == pre.tma_acquired.len(),
        post.vclock[0].len() == pre.vclock[0].len(),
        forall|j: int| 0 <= j < pre.vclock[0].len() ==> post.vclock[0][j] >= pre.vclock[0][j],
        forall|m: int, g: nat|
            tma_has_acquired(pre.tma_acquired[0], m, g) ==> tma_has_acquired(
                post.tma_acquired[0],
                m,
                g,
            ),
        post.barriers.dom() == pre.barriers.dom() && post.global_ideal == pre.global_ideal,
        post.pending_loads == pre.pending_loads && post.global_ideal == pre.global_ideal,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads == pre.smem_last_reads,
        post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
    ensures
        pf_ring_slots_tiles(rc, rs2, post),
{
    reveal(pf_ring_slots_tiles);
    let tc = PfTileCtx {
        s: rc.s,
        l: rc.l,
        inp: rc.inp,
        place: rc.place,
        ctx0: rc.ctx0,
        lay: rc.lay,
    };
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
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
        lemma_pf_tiles_eq_smem(tc, slj.lap * (rc.lay.stages as nat) + sj, pre, post);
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

} // verus!
