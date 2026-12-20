//! Ring preservation when a producer appends a pending TMA load.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_ring_sync::*;
use super::prefetch_ring_tma::*;
use super::prefetch_tiles::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

/// Isolated `pf_ring_full_bars` preservation for `TmaLoadG2S` push.
proof fn lemma_pf_full_bars_tma_push(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    site: PfTmaIssueSite,
    ld: PendingTmaLoad,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_full_bars(rc, rs, pre),
        pf_ring_slots_tiles(rc, rs, pre),
        site.si < rc.lay.stages as nat,
        ({
            let sl = rs.slots[site.si as int];
            let smem_addr = if site.is_b {
                pf_slot_b(&rc.l, rc.place, rc.lay, site.si)
            } else {
                pf_slot_a(&rc.l, rc.place, rc.lay, site.si)
            };
            let bytes: nat = if site.is_b {
                rc.lay.b_bytes as nat
            } else {
                rc.lay.a_bytes as nat
            };
            &&& (!site.is_b ==> !sl.active && sl.a_st == 0 && sl.b_st == 0 && !sl.expect_done)
            &&& (site.is_b ==> sl.active && sl.a_st >= 1 && sl.b_st == 0 && !sl.expect_done)
            &&& ld.smem_addr == smem_addr && ld.remaining_bytes == bytes
            &&& post.pending_loads == pre.pending_loads.push(ld)
            &&& post.barriers == pre.barriers
        }),
    ensures
        ({
            let sl = rs.slots[site.si as int];
            let sl2 = if !site.is_b {
                PfSlot { active: true, a_st: 1nat, ..sl }
            } else {
                PfSlot { b_st: 1nat, ..sl }
            };
            pf_ring_full_bars(
                rc,
                PfRingState { slots: rs.slots.update(site.si as int, sl2), ..rs },
                post,
            )
        }),
{
    reveal(pf_ring_full_bars);
    reveal(pf_ring_slots_tiles);
    let bytes: nat = if site.is_b {
        rc.lay.b_bytes as nat
    } else {
        rc.lay.a_bytes as nat
    };
    let sa0 = pf_slot_a(&rc.l, rc.place, rc.lay, site.si);
    let sb0 = pf_slot_b(&rc.l, rc.place, rc.lay, site.si);
    if !site.is_b {
        lemma_pf_pending_cnt_zero_rem(pre.pending_loads, sa0);
    } else {
        lemma_pf_pending_cnt_zero_rem(pre.pending_loads, sb0);
    }
    assert forall|sj: nat|
        #![trigger pf_slot_a(&rc.l, rc.place, rc.lay, sj)]
        sj < rc.lay.stages as nat implies {
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
        pf_pending_rem_at(post.pending_loads, sa) == pf_pending_rem_at(pre.pending_loads, sa) + (
        if sj == site.si && !site.is_b {
            bytes
        } else {
            0nat
        }) && pf_pending_rem_at(post.pending_loads, sb) == pf_pending_rem_at(pre.pending_loads, sb)
            + (if sj == site.si && site.is_b {
            bytes
        } else {
            0nat
        })
    } by {
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
        lemma_pf_pending_push(pre.pending_loads, ld, sa);
        lemma_pf_pending_push(pre.pending_loads, ld, sb);
        if sj != site.si || site.is_b {
            lemma_pf_slot_spans_disjoint(rc, sj, false, site.si, site.is_b);
        }
        if sj != site.si || !site.is_b {
            lemma_pf_slot_spans_disjoint(rc, sj, true, site.si, site.is_b);
        }
    }
}

/// Isolated `pf_ring_slots_tiles` preservation for `TmaLoadG2S` push.
proof fn lemma_pf_slots_tiles_tma_push(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    site: PfTmaIssueSite,
    ld: PendingTmaLoad,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_slots_tiles(rc, rs, pre),
        site.si < rc.lay.stages as nat,
        ({
            let sl = rs.slots[site.si as int];
            let k_tile = sl.lap * (rc.lay.stages as nat) + site.si;
            let smem_addr = if site.is_b {
                pf_slot_b(&rc.l, rc.place, rc.lay, site.si)
            } else {
                pf_slot_a(&rc.l, rc.place, rc.lay, site.si)
            };
            let bytes: nat = if site.is_b {
                rc.lay.b_bytes as nat
            } else {
                rc.lay.a_bytes as nat
            };
            let mb = pf_full_bar(&rc.l, rc.place, rc.lay, site.si);
            let c1v = if site.is_b {
                (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int)
            } else {
                (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int)
            };
            &&& sl.waited_empty && k_tile < pf_num_iters(rc.lay)
            &&& (!site.is_b ==> !sl.active && sl.a_st == 0 && sl.b_st == 0 && !sl.expect_done
                && site.map_id == rc.lay.a_map_id)
            &&& (site.is_b ==> sl.active && sl.a_st >= 1 && sl.b_st == 0 && !sl.expect_done
                && site.map_id == rc.lay.b_map_id)
            &&& ld == (PendingTmaLoad {
                issuer: 0,
                issue_pc: pre.threads[0].pc,
                map_id: site.map_id,
                smem_addr,
                total_bytes: bytes,
                remaining_bytes: bytes,
                mbar_addr: mb,
                generation: sl.lap,
                coords: seq![(k_tile as int) * 64, c1v],
            })
            &&& post.pending_loads == pre.pending_loads.push(ld)
            &&& post.barriers.dom() == pre.barriers.dom() && post.global_ideal == pre.global_ideal
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
            &&& post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired
        }),
    ensures
        ({
            let sl = rs.slots[site.si as int];
            let sl2 = if !site.is_b {
                PfSlot { active: true, a_st: 1nat, ..sl }
            } else {
                PfSlot { b_st: 1nat, ..sl }
            };
            pf_ring_slots_tiles(
                rc,
                PfRingState { slots: rs.slots.update(site.si as int, sl2), ..rs },
                post,
            )
        }),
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
    assert(rc.lay.a_bytes > 0 && rc.lay.b_bytes > 0) by {
        reveal(PrefetchLayout::valid);
    }
    let sl = rs.slots[site.si as int];
    let sl2 = if !site.is_b {
        PfSlot { active: true, a_st: 1nat, ..sl }
    } else {
        PfSlot { b_st: 1nat, ..sl }
    };
    let rs2 = PfRingState { slots: rs.slots.update(site.si as int, sl2), ..rs };
    lemma_pf_slots_pending_update(rs.slots, site.si as int, sl2);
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
        let slj2 = rs2.slots[sj as int];
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
        lemma_pf_tiles_eq_smem(tc, slj.lap * (rc.lay.stages as nat) + sj, pre, post);
        if slj2.waited_empty && (!slj2.active || slj2.a_st == 0) {
            assert(slj.waited_empty && (!slj.active || slj.a_st == 0));
            assert forall|a: int|
                sa <= a < sa + (rc.lay.a_bytes as int) implies #[trigger] smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ) by {
                assert(smem_byte_writable(pre.vclock[0], pre.tma_acquired[0], pre, a, true));
            }
        }
        if slj2.waited_empty && (!slj2.active || slj2.b_st == 0) {
            assert(slj.waited_empty && (!slj.active || slj.b_st == 0));
            assert forall|a: int|
                sb <= a < sb + (rc.lay.b_bytes as int) implies #[trigger] smem_byte_writable(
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
    assert forall|sj: nat|
        #![trigger pf_slot_a(&rc.l, rc.place, rc.lay, sj)]
        #![trigger pf_slot_b(&rc.l, rc.place, rc.lay, sj)]
        #![trigger rs2.slots[sj as int]]
        sj < rc.lay.stages as nat implies {
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
        pf_pending_cnt_at(post.pending_loads, sa) == pf_pending_cnt_at(pre.pending_loads, sa) + (
        if sj == site.si && !site.is_b {
            1nat
        } else {
            0nat
        }) && pf_pending_cnt_at(post.pending_loads, sb) == pf_pending_cnt_at(pre.pending_loads, sb)
            + (if sj == site.si && site.is_b {
            1nat
        } else {
            0nat
        })
    } by {
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
        lemma_pf_pending_push(pre.pending_loads, ld, sa);
        lemma_pf_pending_push(pre.pending_loads, ld, sb);
        if sj != site.si || site.is_b {
            lemma_pf_slot_spans_disjoint(rc, sj, false, site.si, site.is_b);
        }
        if sj != site.si || !site.is_b {
            lemma_pf_slot_spans_disjoint(rc, sj, true, site.si, site.is_b);
        }
    }
    assert forall|i: int|
        #![trigger post.pending_loads[i]]
        0 <= i < post.pending_loads.len() implies {
        let ldi = post.pending_loads[i];
        exists|sj: nat|
            #![trigger pf_full_bar(&rc.l, rc.place, rc.lay, sj)]
            {
                let slj = rs2.slots[sj as int];
                let kj = slj.lap * (rc.lay.stages as nat) + sj;
                &&& sj < rc.lay.stages as nat && slj.active
                &&& ldi.issuer == 0 && 0 < ldi.remaining_bytes <= ldi.total_bytes
                &&& ldi.mbar_addr == pf_full_bar(&rc.l, rc.place, rc.lay, sj)
                &&& ldi.generation == slj.lap
                &&& ((slj.a_st == 1 && ldi.map_id == rc.lay.a_map_id && ldi.smem_addr == pf_slot_a(
                    &rc.l,
                    rc.place,
                    rc.lay,
                    sj,
                ) && ldi.total_bytes == rc.lay.a_bytes as nat && ldi.coords == seq![
                    (kj as int) * 64,
                    (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int),
                ]) || (slj.b_st == 1 && ldi.map_id == rc.lay.b_map_id && ldi.smem_addr == pf_slot_b(
                    &rc.l,
                    rc.place,
                    rc.lay,
                    sj,
                ) && ldi.total_bytes == rc.lay.b_bytes as nat && ldi.coords == seq![
                    (kj as int) * 64,
                    (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int),
                ]))
            }
    } by {
        if i == pre.pending_loads.len() as int {
            let sj = site.si;
            assert(rs2.slots[sj as int] == sl2 && post.pending_loads[i] == ld);
        } else {
            let ldi = pre.pending_loads[i];
            assert(post.pending_loads[i] == ldi);
            let sj = choose|sj: nat|
                {
                    let slj = #[trigger] rs.slots[sj as int];
                    let kj = slj.lap * (rc.lay.stages as nat) + sj;
                    &&& sj < rc.lay.stages as nat && slj.active
                    &&& ldi.issuer == 0 && 0 < ldi.remaining_bytes <= ldi.total_bytes
                    &&& ldi.mbar_addr == pf_full_bar(&rc.l, rc.place, rc.lay, sj)
                    &&& ldi.generation == slj.lap
                    &&& ((slj.a_st == 1 && ldi.map_id == rc.lay.a_map_id && ldi.smem_addr
                        == pf_slot_a(&rc.l, rc.place, rc.lay, sj) && ldi.total_bytes
                        == rc.lay.a_bytes as nat && ldi.coords == seq![
                        (kj as int) * 64,
                        (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int),
                    ]) || (slj.b_st == 1 && ldi.map_id == rc.lay.b_map_id && ldi.smem_addr
                        == pf_slot_b(&rc.l, rc.place, rc.lay, sj) && ldi.total_bytes
                        == rc.lay.b_bytes as nat && ldi.coords == seq![
                        (kj as int) * 64,
                        (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int),
                    ]))
                };
            assert(rs2.slots[sj as int].active && rs2.slots[sj as int].lap
                == rs.slots[sj as int].lap);
            if sj == site.si {
                assert(site.is_b && rs2.slots[sj as int].a_st == rs.slots[sj as int].a_st
                    && rs.slots[sj as int].b_st == 0);
            } else {
                assert(rs2.slots[sj as int] == rs.slots[sj as int]);
            }
        }
    }
}

/// Isolated `pf_ring_inv` preservation for `TmaLoadG2S` push onto `pending_loads`.
pub proof fn lemma_pf_ring_inv_tma_push(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    site: PfTmaIssueSite,
    ld: PendingTmaLoad,
)
    requires
        pf_ring_ctx_ok(rc),
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_inv(rc, rs, pre),
        site.si < rc.lay.stages as nat,
        ({
            let sl = rs.slots[site.si as int];
            let k_tile = sl.lap * (rc.lay.stages as nat) + site.si;
            let smem_addr = if site.is_b {
                pf_slot_b(&rc.l, rc.place, rc.lay, site.si)
            } else {
                pf_slot_a(&rc.l, rc.place, rc.lay, site.si)
            };
            let bytes: nat = if site.is_b {
                rc.lay.b_bytes as nat
            } else {
                rc.lay.a_bytes as nat
            };
            let mb = pf_full_bar(&rc.l, rc.place, rc.lay, site.si);
            let c1v = if site.is_b {
                (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int)
            } else {
                (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int)
            };
            &&& sl.waited_empty && k_tile < pf_num_iters(rc.lay)
            &&& (!site.is_b ==> !sl.active && sl.a_st == 0 && sl.b_st == 0 && !sl.expect_done
                && site.map_id == rc.lay.a_map_id)
            &&& (site.is_b ==> sl.active && sl.a_st >= 1 && sl.b_st == 0 && !sl.expect_done
                && site.map_id == rc.lay.b_map_id)
            &&& ld == (PendingTmaLoad {
                issuer: 0,
                issue_pc: pre.threads[0].pc,
                map_id: site.map_id,
                smem_addr,
                total_bytes: bytes,
                remaining_bytes: bytes,
                mbar_addr: mb,
                generation: sl.lap,
                coords: seq![(k_tile as int) * 64, c1v],
            })
            &&& post.pending_loads == pre.pending_loads.push(ld)
            &&& post.barriers == pre.barriers && post.global_ideal == pre.global_ideal
                && post.barrier_init_owner == pre.barrier_init_owner
            &&& post.barrier_released == pre.barrier_released && post.barrier_release_clock
                == pre.barrier_release_clock
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma
            &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
            &&& post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired
        }),
    ensures
        ({
            let sl = rs.slots[site.si as int];
            let sl2 = if !site.is_b {
                PfSlot { active: true, a_st: 1nat, ..sl }
            } else {
                PfSlot { b_st: 1nat, ..sl }
            };
            pf_ring_inv(rc, PfRingState { slots: rs.slots.update(site.si as int, sl2), ..rs }, post)
        }),
{
    let sl = rs.slots[site.si as int];
    let sl2 = if !site.is_b {
        PfSlot { active: true, a_st: 1nat, ..sl }
    } else {
        PfSlot { b_st: 1nat, ..sl }
    };
    let rs2 = PfRingState { slots: rs.slots.update(site.si as int, sl2), ..rs };
    let mb = pf_full_bar(&rc.l, rc.place, rc.lay, site.si);
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    lemma_pf_bar_vis_mono(rc, rs, rs2, pre, post, mb);
    assert(pf_ring_empty_bars(rc, rs2, post)) by {
        reveal(pf_ring_empty_bars);
    }
    assert(pf_ring_slot_tracking(rc, rs2, post)) by {
        reveal(pf_ring_slot_tracking);
    }
    lemma_pf_full_bars_tma_push(rc, rs, pre, post, site, ld);
    lemma_pf_slots_tiles_tma_push(rc, rs, pre, post, site, ld);
}

} // verus!
