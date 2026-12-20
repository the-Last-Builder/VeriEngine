//! Multi-stage prefetched ring `MbarrierArriveExpectTx` proofs (`lemma_pf_step_expect_tx`),
//! split from `prefetch_ring_tma.rs` for fast SMT and `<= 500` LOC hygiene.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
pub use super::prefetch_ring_expect_aux::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_tma::*;
use super::prefetch_tiles::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Isolated `pf_ring_empty_bars` + `pf_ring_slot_tracking` preservation for `MbarrierArriveExpectTx`.
proof fn lemma_pf_empty_track_expect_tx(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    si: nat,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_empty_bars(rc, rs, pre),
        pf_ring_slot_tracking(rc, rs, pre),
        si < rc.lay.stages as nat,
        pf_expect_tx_rel(rc, rs, pre, post, si),
    ensures
        ({
            let sl2 = PfSlot { expect_done: true, ..rs.slots[si as int] };
            let rs2 = PfRingState { slots: rs.slots.update(si as int, sl2), ..rs };
            pf_ring_empty_bars(rc, rs2, post) && pf_ring_slot_tracking(rc, rs2, post)
        }),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let sl2 = PfSlot { expect_done: true, ..rs.slots[si as int] };
    let rs2 = PfRingState { slots: rs.slots.update(si as int, sl2), ..rs };
    assert(pf_ring_empty_bars(rc, rs2, post)) by {
        reveal(pf_ring_empty_bars);
    }
    assert(pf_ring_slot_tracking(rc, rs2, post)) by {
        reveal(pf_ring_slot_tracking);
    }
}

/// Thread-0 `MbarrierArriveExpectTx` on `full[si]` (prologue & loop producer).
pub proof fn lemma_pf_step_expect_tx(
    se: PfStepEnv,
    rs: PfRingState,
    pre: CtaState,
    target: MbarTarget,
    si: nat,
) -> (res: (CtaState, PfRingState))
    requires
        pf_step_env_ok(se),
        cta_state_shapes(pre, se.contexts.len()),
        pf_ring_inv(se.rc, rs, pre),
        pre.pending_stores.len() == 0 && pre.pending_wgmmas.len() == 0,
        si < se.rc.lay.stages as nat,
        ({
            let sl = rs.slots[si as int];
            let th = pre.threads[0];
            &&& sl.active && sl.a_st >= 1 && sl.b_st >= 1 && !sl.expect_done
            &&& th.pc < se.lines.len()
            &&& se.lines[th.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArriveExpectTx { target, tx_bytes: se.rc.lay.tx_bytes },
            })
            &&& resolve_mbar_target(&se.rc.l, se.rc.place, th, target) == Some(
                pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, si),
            )
        }),
    ensures
        ({
            let (post, rs2) = res;
            let sl2 = PfSlot { expect_done: true, ..rs.slots[si as int] };
            &&& rs2 == (PfRingState { slots: rs.slots.update(si as int, sl2), ..rs })
            &&& cta_step_single_thread(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.rc.place,
                se.lines,
                se.contexts,
                pre,
                post,
                0,
            )
            &&& cta_step(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.svc,
                se.c,
                se.rc.place,
                se.lines,
                se.contexts,
                pre,
                post,
            )
            &&& (forall|p2: CtaState| #[trigger]
                cta_step_single_thread(
                    &se.rc.s,
                    &se.rc.l,
                    &se.rc.inp,
                    se.rc.place,
                    se.lines,
                    se.contexts,
                    pre,
                    p2,
                    0,
                ) ==> p2 == post)
            &&& pf_ring_inv(se.rc, rs2, post)
            &&& post.threads[0] == spec_with_pc(pre.threads[0], pre.threads[0].pc + 1)
            &&& (forall|u: int| 1 <= u < se.contexts.len() ==> post.threads[u] == pre.threads[u])
            &&& post.events == pre.events && post.ideal_regs == pre.ideal_regs
            &&& post.global_ideal == pre.global_ideal
        }),
{
    let rc = se.rc;
    let n = se.contexts.len();
    assert(rc.lay.a_bytes > 0 && rc.lay.b_bytes > 0 && rc.lay.tx_bytes <= 1048575 && rc.lay.tx_bytes
        == rc.lay.a_bytes + rc.lay.b_bytes && (n == 128 || n == 32)) by {
        reveal(PrefetchLayout::valid);
    }
    let th = pre.threads[0];
    let mb = pf_full_bar(&rc.l, rc.place, rc.lay, si);
    let sl = rs.slots[si as int];
    let sl2 = PfSlot { expect_done: true, ..sl };
    let rs2 = PfRingState { slots: rs.slots.update(si as int, sl2), ..rs };
    assert(pre.barriers.dom().contains(mb) && barrier_visible_to(pre, 0, mb)) by {
        reveal(pf_ring_bar_vis);
        assert(si < rc.lay.stages as nat && mb == pf_full_bar(&rc.l, rc.place, rc.lay, si));
    }
    lemma_pf_slot_rem_bounds(rc, rs, pre, si);
    assert(phase::change(pre.barriers[mb], phase::Change::Arrive(rc.lay.tx_bytes)) is Some) by {
        reveal(pf_ring_full_bars);
        let b = pre.barriers[mb];
        assert(b.expected == 1 && b.pending == 1 && b.observed && b.debt <= 0 && b.debt + (
        rc.lay.tx_bytes as int) >= 0);
    }
    let next_b = phase::change(pre.barriers[mb], phase::Change::Arrive(rc.lay.tx_bytes))->Some_0;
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
    let inst = KernelInst::MbarrierArriveExpectTx { target, tx_bytes: rc.lay.tx_bytes };
    let post = CtaState {
        threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
        barriers: pre.barriers.insert(mb, next_b),
        barrier_phase_vclock: pre.barrier_phase_vclock.insert(
            key,
            vclock_max_two(prev_pvc, pre.vclock[0]),
        ),
        barrier_phase_tma: pre.barrier_phase_tma.insert(
            key,
            map_max_nat(prev_pacq, pre.tma_acquired[0]),
        ),
        vclock: pre.vclock.update(0, vclock_tick(pre.vclock[0], 0)),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, 0, inst),
        ..pre
    };
    assert(cta_state_shapes(post, n) && post.barriers.dom() == pre.barriers.dom()) by {
        reveal(pf_ring_bar_vis);
    }
    assert(pf_expect_tx_rel(rc, rs, pre, post, si));
    lemma_pf_bar_vis_expect_tx(rc, rs, rs2, pre, post, si);
    lemma_pf_full_bars_expect_tx(rc, rs, pre, post, si);
    lemma_pf_empty_track_expect_tx(rc, rs, pre, post, si);
    lemma_pf_slots_tiles_expect_tx(rc, rs, pre, post, si);
    assert(cta_step_single_thread(
        &rc.s,
        &rc.l,
        &rc.inp,
        rc.place,
        se.lines,
        se.contexts,
        pre,
        post,
        0,
    ) && forall|p2: CtaState| #[trigger]
        cta_step_single_thread(&rc.s, &rc.l, &rc.inp, rc.place, se.lines, se.contexts, pre, p2, 0)
            ==> p2 == post) by {
        reveal(cta_step_single_thread);
        assert(!(spec_step(se.lines, se.contexts[0], th) is Next));
        assert(wgmma_reg_hazard_free(pre.pending_wgmmas, 0, inst));
    }
    assert(cta_step(
        &rc.s,
        &rc.l,
        &rc.inp,
        se.svc,
        se.c,
        rc.place,
        se.lines,
        se.contexts,
        pre,
        post,
    )) by {
        reveal(cta_step);
    }
    (post, rs2)
}

} // verus!
