//! Tile contents and slot writability after TMA service.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_ring_service::*;
use super::prefetch_ring_tma::*;
use super::prefetch_tiles::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Isolated `smem_byte_writable` preservation for one span disjoint from `ld` (zero `pf_ring_*`).
proof fn lemma_pf_tma_service_span_writable(
    pre: CtaState,
    post: CtaState,
    sv: PfSvcStep,
    base: int,
    bytes: int,
)
    requires
        0 <= sv.idx < pre.pending_loads.len(),
        pre.vclock.len() > 0 && pre.tma_acquired.len() > 0 && bytes >= 0,
        pf_svc_bar_load_ok(pre, post, sv.idx, sv.chunk),
        pf_svc_smem_frame_ok(pre, post, sv.idx, sv.chunk),
        !spans_overlap(
            base,
            bytes as nat,
            pre.pending_loads[sv.idx].smem_addr,
            pre.pending_loads[sv.idx].total_bytes,
        ),
        forall|a: int|
            base <= a < base + bytes ==> #[trigger] smem_byte_writable(
                pre.vclock[0],
                pre.tma_acquired[0],
                pre,
                a,
                true,
            ),
    ensures
        forall|a: int|
            base <= a < base + bytes ==> #[trigger] smem_byte_writable(
                post.vclock[0],
                post.tma_acquired[0],
                post,
                a,
                true,
            ),
{
    reveal(pf_svc_smem_frame_ok);
    assert(post.barriers.dom() =~= pre.barriers.dom());
    assert forall|a: int| base <= a < base + bytes implies #[trigger] smem_byte_writable(
        post.vclock[0],
        post.tma_acquired[0],
        post,
        a,
        true,
    ) by {
        assert(smem_byte_writable(pre.vclock[0], pre.tma_acquired[0], pre, a, true));
        assert(post.smem_last_write.get(a) == pre.smem_last_write.get(a));
        assert(post.smem_last_reads.get(a) == pre.smem_last_reads.get(a));
        assert(post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a));
        assert(post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a));
    }
}

/// Isolated loaded-tiles part of `pf_ring_slots_tiles` under `cta_step_tma_service`.
proof fn lemma_pf_tma_service_tiles_part(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    sv: PfSvcStep,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_slots_tiles(rc, rs, pre),
        pre.global_ideal == Map::<int, Cut>::empty(),
        0 <= sv.idx < pre.pending_loads.len() && sv.si < rc.lay.stages as nat,
        pre.pending_loads[sv.idx].mbar_addr == pf_full_bar(&rc.l, rc.place, rc.lay, sv.si),
        pre.pending_loads[sv.idx].smem_addr == (if sv.is_b {
            pf_slot_b(&rc.l, rc.place, rc.lay, sv.si)
        } else {
            pf_slot_a(&rc.l, rc.place, rc.lay, sv.si)
        }),
        pf_svc_bar_load_ok(pre, post, sv.idx, sv.chunk),
        pf_svc_smem_frame_ok(pre, post, sv.idx, sv.chunk),
        pre.pending_loads[sv.idx].remaining_bytes == sv.chunk as nat ==> pf_svc_elems_ok(
            rc,
            pre,
            post,
            sv.idx,
        ),
    ensures
        ({
            let stgs = rc.lay.stages as nat;
            let rs2 = pf_svc_next_rs(rs, pre, sv);
            forall|sj: nat|
                #![trigger rs2.slots[sj as int]]
                sj < stgs ==> {
                    let slj = rs2.slots[sj as int];
                    let kj = slj.lap * stgs + sj;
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
                }
        }),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    assert(rc.lay.tile_k == 64 && rc.lay.stages >= 2 && rc.lay.a_bytes == 128 * rc.lay.tile_m
        && rc.lay.b_bytes == 128 * rc.lay.tile_n) by {
        reveal(PrefetchLayout::valid);
    }
    let (si0, is_b0) = lemma_pf_pending_owner(rc, rs, pre, sv.idx);
    assert(si0 == sv.si && is_b0 == sv.is_b) by {
        if si0 != sv.si || is_b0 != sv.is_b {
            lemma_pf_slot_spans_disjoint(rc, si0, is_b0, sv.si, sv.is_b);
        }
    }
    let stgs = rc.lay.stages as nat;
    let rem = (pre.pending_loads[sv.idx].remaining_bytes - sv.chunk as nat) as nat;
    let rs2 = pf_svc_next_rs(rs, pre, sv);
    if rem == 0 {
        lemma_pf_tma_service_tile_loaded(rc, rs, pre, post, sv);
    }
    let tc = PfTileCtx {
        s: rc.s,
        l: rc.l,
        inp: rc.inp,
        place: rc.place,
        ctx0: rc.ctx0,
        lay: rc.lay,
    };
    reveal(pf_ring_slots_tiles);
    reveal(pf_svc_smem_frame_ok);
    assert forall|sj: nat| #![trigger rs2.slots[sj as int]] sj < stgs implies {
        let slj = rs2.slots[sj as int];
        let kj = slj.lap * stgs + sj;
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
    } by {
        let slj = rs2.slots[sj as int];
        let kj = slj.lap * stgs + sj;
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
        lemma_fundamental_div_mod_converse(kj as int, stgs as int, slj.lap as int, sj as int);
        if sj != sv.si || sv.is_b {
            lemma_pf_slot_spans_disjoint(rc, sj, false, sv.si, sv.is_b);
        }
        if sj != sv.si || !sv.is_b {
            lemma_pf_slot_spans_disjoint(rc, sj, true, sv.si, sv.is_b);
        }
        if rem > 0 {
            lemma_pf_tiles_eq_smem(tc, kj, pre, post);
        } else {
            if (sj != sv.si || sv.is_b) && slj.active && slj.a_st == 2 {
                assert forall|x: int| sa <= x < sa + (rc.lay.a_bytes as int) implies post.smem.get(
                    x,
                ) == pre.smem.get(x) && post.smem_ideal.get(x) == pre.smem_ideal.get(x) by {}
                lemma_pf_tile_a_frame(tc, kj, pre, post);
            }
            if (sj != sv.si || !sv.is_b) && slj.active && slj.b_st == 2 {
                assert forall|x: int| sb <= x < sb + (rc.lay.b_bytes as int) implies post.smem.get(
                    x,
                ) == pre.smem.get(x) && post.smem_ideal.get(x) == pre.smem_ideal.get(x) by {}
                lemma_pf_tile_b_frame(tc, kj, pre, post);
            }
        }
    }
}

/// Isolated `smem_byte_writable` part of `pf_ring_slots_tiles` under `cta_step_tma_service`.
proof fn lemma_pf_tma_service_writable_part(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    sv: PfSvcStep,
)
    requires
        pf_ring_ctx_ok(rc),
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_slots_tiles(rc, rs, pre),
        0 <= sv.idx < pre.pending_loads.len() && sv.si < rc.lay.stages as nat,
        pre.pending_loads[sv.idx].mbar_addr == pf_full_bar(&rc.l, rc.place, rc.lay, sv.si),
        pre.pending_loads[sv.idx].smem_addr == (if sv.is_b {
            pf_slot_b(&rc.l, rc.place, rc.lay, sv.si)
        } else {
            pf_slot_a(&rc.l, rc.place, rc.lay, sv.si)
        }),
        pf_svc_bar_load_ok(pre, post, sv.idx, sv.chunk),
        pf_svc_smem_frame_ok(pre, post, sv.idx, sv.chunk),
    ensures
        ({
            let stgs = rc.lay.stages as nat;
            let rs2 = pf_svc_next_rs(rs, pre, sv);
            forall|sj: nat|
                #![trigger pf_slot_a(&rc.l, rc.place, rc.lay, sj)]
                #![trigger pf_slot_b(&rc.l, rc.place, rc.lay, sj)]
                #![trigger rs2.slots[sj as int]]
                sj < stgs ==> {
                    let slj = rs2.slots[sj as int];
                    let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
                    let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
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
                }
        }),
{
    assert(rc.lay.num_threads > 0 && rc.lay.a_bytes > 0 && rc.lay.b_bytes > 0) by {
        reveal(PrefetchLayout::valid);
    }
    let (si0, is_b0) = lemma_pf_pending_owner(rc, rs, pre, sv.idx);
    assert(si0 == sv.si && is_b0 == sv.is_b) by {
        if si0 != sv.si || is_b0 != sv.is_b {
            lemma_pf_slot_spans_disjoint(rc, si0, is_b0, sv.si, sv.is_b);
        }
    }
    let stgs = rc.lay.stages as nat;
    let rs2 = pf_svc_next_rs(rs, pre, sv);
    reveal(pf_ring_slots_tiles);
    assert forall|sj: nat|
        #![trigger pf_slot_a(&rc.l, rc.place, rc.lay, sj)]
        #![trigger pf_slot_b(&rc.l, rc.place, rc.lay, sj)]
        #![trigger rs2.slots[sj as int]]
        sj < stgs implies {
        let slj = rs2.slots[sj as int];
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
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
        let slj = rs2.slots[sj as int];
        let sa = pf_slot_a(&rc.l, rc.place, rc.lay, sj);
        let sb = pf_slot_b(&rc.l, rc.place, rc.lay, sj);
        if sj != sv.si || sv.is_b {
            lemma_pf_slot_spans_disjoint(rc, sj, false, sv.si, sv.is_b);
        }
        if sj != sv.si || !sv.is_b {
            lemma_pf_slot_spans_disjoint(rc, sj, true, sv.si, sv.is_b);
        }
        if slj.waited_empty && (!slj.active || slj.a_st == 0) {
            lemma_pf_tma_service_span_writable(pre, post, sv, sa, rc.lay.a_bytes as int);
        }
        if slj.waited_empty && (!slj.active || slj.b_st == 0) {
            lemma_pf_tma_service_span_writable(pre, post, sv, sb, rc.lay.b_bytes as int);
        }
    }
}

/// Isolated `pf_ring_slots_tiles` preservation under `cta_step_tma_service`.
pub(super) proof fn lemma_pf_tma_service_slots(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    sv: PfSvcStep,
)
    requires
        pf_ring_ctx_ok(rc),
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_slots_tiles(rc, rs, pre),
        pre.global_ideal == Map::<int, Cut>::empty(),
        0 <= sv.idx < pre.pending_loads.len() && sv.si < rc.lay.stages as nat,
        pre.pending_loads[sv.idx].mbar_addr == pf_full_bar(&rc.l, rc.place, rc.lay, sv.si),
        pre.pending_loads[sv.idx].smem_addr == (if sv.is_b {
            pf_slot_b(&rc.l, rc.place, rc.lay, sv.si)
        } else {
            pf_slot_a(&rc.l, rc.place, rc.lay, sv.si)
        }),
        pf_svc_bar_load_ok(pre, post, sv.idx, sv.chunk),
        pf_svc_smem_frame_ok(pre, post, sv.idx, sv.chunk),
        pre.pending_loads[sv.idx].remaining_bytes == sv.chunk as nat ==> pf_svc_elems_ok(
            rc,
            pre,
            post,
            sv.idx,
        ),
    ensures
        pf_ring_slots_tiles(rc, pf_svc_next_rs(rs, pre, sv), post),
{
    let rem = (pre.pending_loads[sv.idx].remaining_bytes - sv.chunk as nat) as nat;
    let rs2 = pf_svc_next_rs(rs, pre, sv);
    lemma_pf_tma_service_tiles_part(rc, rs, pre, post, sv);
    lemma_pf_tma_service_writable_part(rc, rs, pre, post, sv);
    lemma_pf_tma_service_pending_list(rc, rs, pre, post, sv);
    lemma_pf_tma_service_counts_rem(rc, pre, post, sv);
    let (si0, is_b0) = lemma_pf_pending_owner(rc, rs, pre, sv.idx);
    assert(si0 == sv.si && is_b0 == sv.is_b) by {
        if si0 != sv.si || is_b0 != sv.is_b {
            lemma_pf_slot_spans_disjoint(rc, si0, is_b0, sv.si, sv.is_b);
        }
    }
    reveal(pf_ring_slots_tiles);
    if rem == 0 {
        lemma_pf_slots_pending_update(rs.slots, sv.si as int, rs2.slots[sv.si as int]);
    }
}

} // verus!
