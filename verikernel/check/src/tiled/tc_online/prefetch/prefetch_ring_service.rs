//! Ring preservation during asynchronous TMA load service.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_ring_expect::*;
use super::prefetch_ring_init::*;
pub use super::prefetch_ring_service_pending::*;
pub use super::prefetch_ring_service_slots::*;
pub use super::prefetch_ring_service_tile::*;
use super::prefetch_ring_tma::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

/// Barrier, pending-load, and non-SMEM frame fields of `cta_step_tma_service` (zero SMEM quantifiers).
pub open spec fn pf_svc_bar_load_ok(pre: CtaState, post: CtaState, idx: int, chunk: u32) -> bool {
    let ld = pre.pending_loads[idx];
    let rem = (ld.remaining_bytes - chunk as nat) as nat;
    &&& 0 < chunk <= ld.remaining_bytes
    &&& pre.barriers.dom().contains(ld.mbar_addr)
    &&& pre.barriers[ld.mbar_addr].generation == ld.generation
    &&& phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk)) is Some
    &&& post.barriers == pre.barriers.insert(
        ld.mbar_addr,
        phase::change(pre.barriers[ld.mbar_addr], phase::Change::Complete(chunk))->Some_0,
    )
    &&& post.pending_loads == if rem == 0 {
        pre.pending_loads.remove(idx)
    } else {
        pre.pending_loads.update(idx, PendingTmaLoad { remaining_bytes: rem, ..ld })
    }
    &&& post.threads == pre.threads && post.vclock == pre.vclock && post.tma_acquired
        == pre.tma_acquired
    &&& post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs
    &&& post.global_ideal == pre.global_ideal && post.pending_stores == pre.pending_stores
    &&& post.pending_wgmmas == pre.pending_wgmmas
    &&& post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
        == pre.barrier_released
    &&& post.barrier_release_clock == pre.barrier_release_clock
    &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
        == pre.barrier_phase_tma
}

/// Opaque SMEM frame facts of `cta_step_tma_service` (only revealed by `slots` and `tracking`).
#[verifier::opaque]
pub open spec fn pf_svc_smem_frame_ok(pre: CtaState, post: CtaState, idx: int, chunk: u32) -> bool {
    let ld = pre.pending_loads[idx];
    let rem = (ld.remaining_bytes - chunk as nat) as nat;
    &&& (rem > 0 ==> post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
        && post.smem_last_write == pre.smem_last_write && post.smem_last_reads
        == pre.smem_last_reads && post.smem_tma_sync == pre.smem_tma_sync
        && post.smem_unpublished_generic == pre.smem_unpublished_generic)
    &&& (rem == 0 ==> {
        &&& (forall|a: int|
            #![trigger post.smem.get(a)]
            #![trigger post.smem_ideal.get(a)]
            #![trigger post.smem_last_write.dom().contains(a)]
            #![trigger post.smem_last_reads.dom().contains(a)]
            #![trigger post.smem_tma_sync.dom().contains(a)]
            #![trigger post.smem_unpublished_generic.dom().contains(a)]
            !(ld.smem_addr <= a < ld.smem_addr + ld.total_bytes) ==> post.smem.get(a)
                == pre.smem.get(a) && post.smem_ideal.get(a) == pre.smem_ideal.get(a)
                && post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                && post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                && post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                && post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a))
        &&& (forall|a: int|
            #![trigger post.smem_last_write.dom().contains(a)]
            #![trigger post.smem_last_reads.dom().contains(a)]
            #![trigger post.smem_unpublished_generic.dom().contains(a)]
            #![trigger post.smem_tma_sync.dom().contains(a)]
            #![trigger post.smem_tma_sync.get(a)]
            ld.smem_addr <= a < ld.smem_addr + ld.total_bytes
                ==> !post.smem_last_write.dom().contains(a) && !post.smem_last_reads.dom().contains(
                a,
            ) && !post.smem_unpublished_generic.dom().contains(a) && post.smem_tma_sync.get(a)
                == Some((ld.mbar_addr, ld.generation)))
    })
}

/// Isolated `cta_step_tma_service` raw-field unpack (never reveals `pf_ring_*`).
proof fn lemma_pf_tma_service_unpack(
    se: PfStepEnv,
    pre: CtaState,
    post: CtaState,
    idx: int,
    chunk: u32,
)
    requires
        pf_step_env_ok(se),
        cta_state_shapes(pre, se.contexts.len()),
        pre.threads.len() > 0 && pre.threads[0].mem == se.rc.mem,
        0 <= idx < pre.pending_loads.len() && pre.pending_loads[idx].issuer == 0,
        exists|reads: Seq<MemoryEvent>|
            cta_step_tma_service(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.contexts,
                pre,
                post,
                idx,
                chunk,
                reads,
            ),
    ensures
        pf_svc_bar_load_ok(pre, post, idx, chunk),
        pf_svc_smem_frame_ok(pre, post, idx, chunk),
        pre.pending_loads[idx].remaining_bytes == chunk as nat ==> pf_svc_elems_ok(
            se.rc,
            pre,
            post,
            idx,
        ),
{
    reveal(cta_step_tma_service);
    reveal(pf_svc_smem_frame_ok);
    reveal(pf_svc_elems_ok);
}

/// Isolated `pf_ring_full_bars` preservation under `cta_step_tma_service` (zero SMEM quantifiers).
proof fn lemma_pf_tma_service_full_bars(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    sv: PfSvcStep,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_full_bars(rc, rs, pre),
        pf_ring_slots_tiles(rc, rs, pre),
        0 <= sv.idx < pre.pending_loads.len() && sv.si < rc.lay.stages as nat,
        pre.pending_loads[sv.idx].mbar_addr == pf_full_bar(&rc.l, rc.place, rc.lay, sv.si),
        pre.pending_loads[sv.idx].smem_addr == (if sv.is_b {
            pf_slot_b(&rc.l, rc.place, rc.lay, sv.si)
        } else {
            pf_slot_a(&rc.l, rc.place, rc.lay, sv.si)
        }),
        pf_svc_bar_load_ok(pre, post, sv.idx, sv.chunk),
    ensures
        pf_ring_full_bars(rc, pf_svc_next_rs(rs, pre, sv), post),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    assert(rc.lay.a_bytes > 0 && rc.lay.b_bytes > 0) by {
        reveal(PrefetchLayout::valid);
    }
    let (si0, is_b0) = lemma_pf_pending_owner(rc, rs, pre, sv.idx);
    assert(si0 == sv.si && is_b0 == sv.is_b) by {
        if si0 != sv.si || is_b0 != sv.is_b {
            lemma_pf_slot_spans_disjoint(rc, si0, is_b0, sv.si, sv.is_b);
        }
    }
    lemma_pf_tma_service_counts_rem(rc, pre, post, sv);
    lemma_pf_slot_rem_bounds(rc, rs, pre, sv.si);
    lemma_pf_pending_elem_count_rem(pre.pending_loads, sv.idx);
    assert(rs.slots[sv.si as int].a_st <= 2 && rs.slots[sv.si as int].b_st <= 2
        && pf_pending_cnt_at(pre.pending_loads, pre.pending_loads[sv.idx].smem_addr) == 1) by {
        reveal(pf_ring_slots_tiles);
    }
    reveal(pf_ring_full_bars);
    let stgs = rc.lay.stages as nat;
    let rs2 = pf_svc_next_rs(rs, pre, sv);
    let mb = pf_full_bar(&rc.l, rc.place, rc.lay, sv.si);
    let sl = rs.slots[sv.si as int];
    let sl2 = rs2.slots[sv.si as int];
    let pre_b = pre.barriers[mb];
    let post_b = post.barriers[mb];
    assert(!pf_slot_done(sl));
    let done_c = pf_cons_laps_done(rs.cons_k, stgs, sv.si);
    assert(done_c == sl.lap);
    assert(post_b == phase::change(pre_b, phase::Change::Complete(sv.chunk))->Some_0);
    assert forall|sj: nat|
        #![trigger pf_full_bar(&rc.l, rc.place, rc.lay, sj)]
        #![trigger rs2.slots[sj as int]]
        sj < stgs && sj != sv.si implies pf_full_bar(&rc.l, rc.place, rc.lay, sj) != mb by {}
}

/// Isolated `pf_ring_bar_vis` preservation under `cta_step_tma_service`.
proof fn lemma_pf_tma_service_bar_vis(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    sv: PfSvcStep,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_bar_vis(rc, rs, pre),
        0 <= sv.idx < pre.pending_loads.len() && sv.si < rc.lay.stages as nat,
        pre.pending_loads[sv.idx].mbar_addr == pf_full_bar(&rc.l, rc.place, rc.lay, sv.si),
        pf_svc_bar_load_ok(pre, post, sv.idx, sv.chunk),
    ensures
        pf_ring_bar_vis(rc, pf_svc_next_rs(rs, pre, sv), post),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    assert(rc.lay.stages >= 2) by {
        reveal(PrefetchLayout::valid);
    }
    let rs2 = pf_svc_next_rs(rs, pre, sv);
    assert(post.barriers.dom() =~= pre.barriers.dom());
    if rc.lay.is_tma_epi() {
        assert(pf_full_bar(&rc.l, rc.place, rc.lay, sv.si) != pf_epi_bar(&rc.l, rc.place, rc.lay));
    }
    reveal(pf_ring_bar_vis);
    let stgs = rc.lay.stages as nat;
    assert forall|addr: int| #[trigger]
        post.barriers.dom().contains(addr) <==> (exists|si: nat|
            si < stgs && (addr == pf_full_bar(&rc.l, rc.place, rc.lay, si) || addr == pf_empty_bar(
                &rc.l,
                rc.place,
                rc.lay,
                si,
            ))) || (rc.lay.is_tma_epi() && addr == pf_epi_bar(&rc.l, rc.place, rc.lay)) by {
        assert(post.barriers.dom().contains(addr) == pre.barriers.dom().contains(addr));
    }
    assert forall|t: int, sj: nat|
        #![trigger barrier_visible_to(post, t, pf_full_bar(&rc.l, rc.place, rc.lay, sj))]
        #![trigger barrier_visible_to(post, t, pf_empty_bar(&rc.l, rc.place, rc.lay, sj))]
        0 <= t < rc.lay.num_threads && sj < stgs implies barrier_visible_to(
        post,
        t,
        pf_full_bar(&rc.l, rc.place, rc.lay, sj),
    ) && barrier_visible_to(post, t, pf_empty_bar(&rc.l, rc.place, rc.lay, sj)) by {
        assert(barrier_visible_to(pre, t, pf_full_bar(&rc.l, rc.place, rc.lay, sj)));
        assert(barrier_visible_to(pre, t, pf_empty_bar(&rc.l, rc.place, rc.lay, sj)));
    }
    if rc.lay.is_tma_epi() {
        let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
        assert(post.barriers[eb] == pre.barriers[eb]);
        assert forall|t: int| 0 <= t < rc.lay.num_threads implies #[trigger] barrier_visible_to(
            post,
            t,
            eb,
        ) by {
            assert(barrier_visible_to(pre, t, eb));
        }
    }
}

/// Isolated `pf_ring_empty_bars` preservation under `cta_step_tma_service`.
proof fn lemma_pf_tma_service_empty_bars(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    sv: PfSvcStep,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_empty_bars(rc, rs, pre),
        0 <= sv.idx < pre.pending_loads.len() && sv.si < rc.lay.stages as nat,
        pre.pending_loads[sv.idx].mbar_addr == pf_full_bar(&rc.l, rc.place, rc.lay, sv.si),
        pf_svc_bar_load_ok(pre, post, sv.idx, sv.chunk),
    ensures
        pf_ring_empty_bars(rc, pf_svc_next_rs(rs, pre, sv), post),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    assert(rc.lay.stages >= 2) by {
        reveal(PrefetchLayout::valid);
    }
    let rs2 = pf_svc_next_rs(rs, pre, sv);
    let stgs = rc.lay.stages as nat;
    reveal(pf_ring_empty_bars);
    assert(rs2.slots.len() == stgs && rs2.cons_k == rs.cons_k && rs2.rem_arrive == rs.rem_arrive);
    assert forall|sj: nat|
        #![trigger pf_empty_bar(&rc.l, rc.place, rc.lay, sj)]
        #![trigger rs2.slots[sj as int]]
        #![trigger pf_cons_laps_done(rs2.cons_k, stgs, sj)]
        sj < stgs implies {
        let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, sj);
        post.barriers[mb] == pre.barriers[mb] && rs2.slots[sj as int].lap == rs.slots[sj as int].lap
            && rs2.slots[sj as int].active == rs.slots[sj as int].active
            && rs2.slots[sj as int].waited_empty == rs.slots[sj as int].waited_empty
    } by {
        assert(pf_empty_bar(&rc.l, rc.place, rc.lay, sj) != pf_full_bar(
            &rc.l,
            rc.place,
            rc.lay,
            sv.si,
        ));
    }
}

/// Isolated `pf_ring_slot_tracking` preservation under `cta_step_tma_service`.
proof fn lemma_pf_tma_service_tracking(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    sv: PfSvcStep,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_slot_tracking(rc, rs, pre),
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
        pf_ring_slot_tracking(rc, pf_svc_next_rs(rs, pre, sv), post),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let (si0, is_b0) = lemma_pf_pending_owner(rc, rs, pre, sv.idx);
    assert(si0 == sv.si && is_b0 == sv.is_b) by {
        if si0 != sv.si || is_b0 != sv.is_b {
            lemma_pf_slot_spans_disjoint(rc, si0, is_b0, sv.si, sv.is_b);
        }
    }
    let stgs = rc.lay.stages as nat;
    let ld = pre.pending_loads[sv.idx];
    let rem = (ld.remaining_bytes - sv.chunk as nat) as nat;
    let rs2 = pf_svc_next_rs(rs, pre, sv);
    reveal(pf_ring_slot_tracking);
    reveal(pf_svc_smem_frame_ok);
    if rem == 0 {
        assert forall|sj: nat, a: int|
            #![trigger post.smem_tma_sync.dom().contains(a), pf_slot_a(&rc.l, rc.place, rc.lay, sj)]
            #![trigger post.smem_last_reads.dom().contains(a), pf_slot_a(&rc.l, rc.place, rc.lay, sj)]
            #![trigger post.smem_last_write.dom().contains(a), pf_slot_a(&rc.l, rc.place, rc.lay, sj)]
            #![trigger post.smem_unpublished_generic.dom().contains(a), pf_slot_a(&rc.l, rc.place, rc.lay, sj)]
            sj < stgs && (pf_slot_a(&rc.l, rc.place, rc.lay, sj) <= a < pf_slot_a(
                &rc.l,
                rc.place,
                rc.lay,
                sj,
            ) + (rc.lay.a_bytes as int) || pf_slot_b(&rc.l, rc.place, rc.lay, sj) <= a < pf_slot_b(
                &rc.l,
                rc.place,
                rc.lay,
                sj,
            ) + (rc.lay.b_bytes as int)) implies {
            let sl = rs2.slots[sj as int];
            let in_a = pf_slot_a(&rc.l, rc.place, rc.lay, sj) <= a < pf_slot_a(
                &rc.l,
                rc.place,
                rc.lay,
                sj,
            ) + (rc.lay.a_bytes as int);
            let cur_loaded = sl.active && ((in_a && sl.a_st == 2) || (!in_a && sl.b_st == 2));
            &&& !post.smem_last_write.dom().contains(a)
            &&& !post.smem_unpublished_generic.dom().contains(a)
            &&& (post.smem_tma_sync.dom().contains(a) ==> {
                let (mb, ep) = post.smem_tma_sync[a];
                mb == pf_full_bar(&rc.l, rc.place, rc.lay, sj) && (ep < sl.lap || (cur_loaded && ep
                    == sl.lap))
            })
            &&& (sl.lap == 0 && !cur_loaded ==> !post.smem_tma_sync.dom().contains(a)
                && !post.smem_last_reads.dom().contains(a))
            &&& (cur_loaded && sl.lap == pf_cons_laps_done(rs2.cons_k, stgs, sj) && !(
            rs2.cur_reading && sj == rs2.cons_k % stgs) ==> !post.smem_last_reads.dom().contains(a))
            &&& (post.smem_last_reads.dom().contains(a) ==> pre.smem_last_reads.dom().contains(a)
                && post.smem_last_reads[a] == pre.smem_last_reads[a])
        } by {
            if ld.smem_addr <= a < ld.smem_addr + ld.total_bytes {
                if sj != sv.si {
                    lemma_pf_slot_spans_disjoint(rc, sj, false, sv.si, sv.is_b);
                    lemma_pf_slot_spans_disjoint(rc, sj, true, sv.si, sv.is_b);
                } else {
                    lemma_pf_slot_spans_disjoint(rc, sv.si, !sv.is_b, sv.si, sv.is_b);
                }
            } else {
                assert(post.smem_tma_sync.get(a) == pre.smem_tma_sync.get(a)
                    && post.smem_last_reads.get(a) == pre.smem_last_reads.get(a)
                    && post.smem_last_write.get(a) == pre.smem_last_write.get(a)
                    && post.smem_unpublished_generic.get(a) == pre.smem_unpublished_generic.get(a));
            }
        }
    }
}

/// Preservation of `pf_ring_inv` under ANY `cta_step_tma_service` on `pre.pending_loads[idx]`.
pub proof fn lemma_pf_tma_service_preserve(
    se: PfStepEnv,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    idx: int,
    chunk: u32,
) -> (rs2: PfRingState)
    requires
        pf_step_env_ok(se),
        cta_state_shapes(pre, se.contexts.len()),
        pf_ring_inv(se.rc, rs, pre),
        pre.global_ideal == Map::<int, Cut>::empty(),
        pre.threads.len() > 0 && pre.threads[0].mem == se.rc.mem,
        exists|reads: Seq<MemoryEvent>|
            cta_step_tma_service(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.contexts,
                pre,
                post,
                idx,
                chunk,
                reads,
            ),
    ensures
        pf_ring_inv(se.rc, rs2, post),
        rs2.cons_k == rs.cons_k && rs2.cur_waited_full == rs.cur_waited_full && rs2.rem_arrive
            == rs.rem_arrive && rs2.prev_end_vc == rs.prev_end_vc && rs2.epi_arrived
            == rs.epi_arrived && rs2.slots.len() == rs.slots.len(),
        ({
            let ld = pre.pending_loads[idx];
            let rem = (ld.remaining_bytes - chunk as nat) as nat;
            &&& (rem > 0 ==> rs2 == rs)
            &&& (rem == 0 ==> post.pending_loads.len() + 1 == pre.pending_loads.len())
            &&& (forall|sj: nat|
                sj < se.rc.lay.stages as nat && sj < rs.slots.len() ==> {
                    let sl1 = rs.slots[sj as int];
                    let sl2 = #[trigger] rs2.slots[sj as int];
                    &&& sl2.lap == sl1.lap && sl2.active == sl1.active
                    &&& sl2.waited_empty == sl1.waited_empty && sl2.expect_done == sl1.expect_done
                    &&& (sl2.a_st >= 1 <==> sl1.a_st >= 1) && (sl2.b_st >= 1 <==> sl1.b_st >= 1)
                    &&& (sl2.a_st == 0 <==> sl1.a_st == 0) && (sl2.b_st == 0 <==> sl1.b_st == 0)
                })
        }),
        post.threads == pre.threads && post.vclock == pre.vclock && post.tma_acquired
            == pre.tma_acquired,
        post.ideal_regs == pre.ideal_regs && post.packed_regs == pre.packed_regs,
        post.global_ideal == pre.global_ideal && post.pending_stores == pre.pending_stores,
        post.pending_wgmmas == pre.pending_wgmmas,
{
    assert(0 <= idx < pre.pending_loads.len()) by {
        reveal(cta_step_tma_service);
    }
    assert(rs.slots.len() == se.rc.lay.stages as nat) by {
        reveal(pf_ring_full_bars);
    }
    let (si, is_b) = lemma_pf_pending_owner(se.rc, rs, pre, idx);
    let sv = PfSvcStep { idx, chunk, si, is_b };
    lemma_pf_tma_service_unpack(se, pre, post, idx, chunk);
    lemma_pf_tma_service_full_bars(se.rc, rs, pre, post, sv);
    lemma_pf_tma_service_bar_vis(se.rc, rs, pre, post, sv);
    lemma_pf_tma_service_empty_bars(se.rc, rs, pre, post, sv);
    lemma_pf_tma_service_tracking(se.rc, rs, pre, post, sv);
    lemma_pf_tma_service_slots(se.rc, rs, pre, post, sv);
    pf_svc_next_rs(rs, pre, sv)
}

} // verus!
