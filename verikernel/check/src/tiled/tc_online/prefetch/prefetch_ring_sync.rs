//! Ring preservation across producer and consumer barrier waits.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
pub use super::prefetch_ring_arrive::*;
pub use super::prefetch_ring_sync_barrier::*;
pub use super::prefetch_ring_sync_slots::*;
use super::prefetch_tiles::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Operands for a single `MbarrierWaitParity` instruction.
pub ghost struct PfWaitSite {
    pub t: int,
    pub target: MbarTarget,
    pub parity: ParityOperand,
    pub pred: Pred,
    pub addr: int,
    pub bit: int,
}

/// Isolated `pf_ring_full_bars` update for `wait_empty`.
proof fn lemma_pf_wait_empty_full_bars(
    rc: PfRingCtx,
    rs: PfRingState,
    rs2: PfRingState,
    pre: CtaState,
    post: CtaState,
    si: nat,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_full_bars(rc, rs, pre),
        si < rc.lay.stages as nat,
        ({
            let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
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
            &&& (rs2 == rs || (rs2 == (PfRingState { slots: rs.slots.update(si as int, sl2), ..rs })
                && pf_cons_laps_done(rs.cons_k, rc.lay.stages as nat, si) == target_lap && (
            target_lap == 0 ==> !sl.active && !sl.waited_empty) && (target_lap > 0 ==> pf_slot_done(
                sl,
            ))))
            &&& (forall|k: int|
                k != mb && pre.barriers.dom().contains(k) ==> post.barriers[k] == pre.barriers[k])
            &&& post.pending_loads == pre.pending_loads
        }),
        forall|sj: nat|
            sj < rc.lay.stages as nat ==> pre.barriers.dom().contains(
                #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, sj),
            ),
    ensures
        pf_ring_full_bars(rc, rs2, post),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    reveal(pf_ring_full_bars);
}

/// Isolated `pf_ring_empty_bars` update for `wait_empty`.
proof fn lemma_pf_wait_empty_empty_bars(
    rc: PfRingCtx,
    rs: PfRingState,
    rs2: PfRingState,
    pre: CtaState,
    post: CtaState,
    si: nat,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_empty_bars(rc, rs, pre),
        si < rc.lay.stages as nat,
        ({
            let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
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
            &&& (rs2 == rs || (rs2 == (PfRingState { slots: rs.slots.update(si as int, sl2), ..rs })
                && pf_cons_laps_done(rs.cons_k, rc.lay.stages as nat, si) == target_lap && (
            target_lap == 0 ==> !sl.active && !sl.waited_empty && pre.barriers[mb].generation == 0)
                && (target_lap > 0 ==> pf_slot_done(sl) && pre.barriers[mb].generation == sl.lap + 1
                && !(rs.cons_k > 0 && si == ((rs.cons_k - 1) as nat) % (rc.lay.stages as nat)
                && rs.rem_arrive > 0) && post.barriers[mb] == (phase::Phase {
                observed: true,
                ..pre.barriers[mb]
            }))))
            &&& (forall|k: int|
                k != mb && pre.barriers.dom().contains(k) ==> post.barriers[k] == pre.barriers[k])
            &&& (post.barriers[mb] == pre.barriers[mb] || post.barriers[mb] == (phase::Phase {
                observed: true,
                ..pre.barriers[mb]
            }))
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma
        }),
        forall|sj: nat|
            sj < rc.lay.stages as nat ==> pre.barriers.dom().contains(
                #[trigger] pf_empty_bar(&rc.l, rc.place, rc.lay, sj),
            ),
    ensures
        pf_ring_empty_bars(rc, rs2, post),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    reveal(pf_ring_empty_bars);
    let stgs = rc.lay.stages as nat;
    let n = rc.lay.num_threads as nat;
    let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
    assert forall|sj: nat|
        #![trigger pf_empty_bar(&rc.l, rc.place, rc.lay, sj)]
        #![trigger rs2.slots[sj as int]]
        #![trigger pf_cons_laps_done(rs2.cons_k, stgs, sj)]
        sj < stgs implies {
        let mbj = pf_empty_bar(&rc.l, rc.place, rc.lay, sj);
        let done_c = pf_cons_laps_done(rs2.cons_k, stgs, sj);
        let slj = rs2.slots[sj as int];
        let b = post.barriers[mbj];
        &&& b.address == mbj && b.expected == n && b.debt == 0
        &&& if rs2.cons_k > 0 && sj == ((rs2.cons_k - 1) as nat) % stgs && rs2.rem_arrive > 0 {
            done_c > 0 && slj.lap < done_c && b.generation == (done_c - 1) as nat && b.pending
                == rs2.rem_arrive && b.observed
        } else {
            b.generation == done_c && b.pending == n && ((done_c == 0 || (!slj.active
                && slj.waited_empty && slj.lap == done_c) || (slj.active && slj.lap == done_c))
                ==> b.observed)
        }
        &&& (forall|g: nat|
            #![trigger post.barrier_phase_vclock.dom().contains((mbj, g))]
            #![trigger post.barrier_phase_tma.dom().contains((mbj, g))]
            g < b.generation ==> {
                let key = (mbj, g);
                &&& post.barrier_phase_vclock.dom().contains(key)
                &&& post.barrier_phase_vclock[key].len() == n
                &&& post.barrier_phase_tma.dom().contains(key)
                &&& tma_has_acquired(
                    post.barrier_phase_tma[key],
                    pf_full_bar(&rc.l, rc.place, rc.lay, sj),
                    g,
                )
            })
    } by {
        let mbj = pf_empty_bar(&rc.l, rc.place, rc.lay, sj);
        if sj != si {
            assert(mbj != mb && post.barriers[mbj] == pre.barriers[mbj] && rs2.slots[sj as int]
                == rs.slots[sj as int]);
        } else {
            assert(post.barriers[mb].generation == pre.barriers[mb].generation
                && post.barriers[mb].pending == pre.barriers[mb].pending && post.barriers[mb].debt
                == pre.barriers[mb].debt && post.barriers[mb].expected == pre.barriers[mb].expected
                && post.barriers[mb].address == pre.barriers[mb].address && (
            pre.barriers[mb].observed ==> post.barriers[mb].observed));
        }
        assert(post.barriers[mbj].generation == pre.barriers[mbj].generation);
    }
}

/// Isolated `pf_ring_slot_tracking` update for `wait_empty`.
proof fn lemma_pf_wait_empty_slot_track(
    rc: PfRingCtx,
    rs: PfRingState,
    rs2: PfRingState,
    pre: CtaState,
    post: CtaState,
    si: nat,
)
    requires
        pf_ring_slot_tracking(rc, rs, pre),
        si < rc.lay.stages as nat,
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
            &&& (rs2 == rs || (rs2 == (PfRingState { slots: rs.slots.update(si as int, sl2), ..rs })
                && pf_cons_laps_done(rs.cons_k, rc.lay.stages as nat, si) == target_lap && (
            target_lap == 0 ==> !sl.active && !sl.waited_empty) && (target_lap > 0 ==> pf_slot_done(
                sl,
            ))))
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
        }),
    ensures
        pf_ring_slot_tracking(rc, rs2, post),
{
    reveal(pf_ring_slot_tracking);
}

/// Producer thread-0 `MbarrierWaitParity(empty[si], p_par)` (handles BOTH `lap == 0` `init_empty_poll` AND `lap >= 1`).
pub proof fn lemma_pf_wait_empty_preserve(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    w: PfWaitSite,
    si: nat,
) -> (rs2: PfRingState)
    requires
        pf_ring_ctx_ok(rc),
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_inv(rc, rs, pre),
        w.t == 0 && si < rc.lay.stages as nat && w.pred.id < pre.threads[0].p.len(),
        w.addr == pf_empty_bar(&rc.l, rc.place, rc.lay, si),
        ({
            let sl = rs.slots[si as int];
            let b = pre.barriers[w.addr];
            let cur = if pre.consumer_cursor[0].dom().contains(w.addr) {
                pre.consumer_cursor[0][w.addr]
            } else {
                0nat
            };
            let target_lap: nat = if !sl.active {
                sl.lap
            } else {
                sl.lap + 1
            };
            let init_poll = target_lap == 0;
            let passed = spec_current_p(post.threads[0], w.pred) == Ok(true);
            &&& if init_poll {
                !sl.active && !sl.waited_empty && cur == 0 && b.generation == 0
            } else {
                pf_slot_done(sl) && cur == sl.lap && (passed ==> b.generation == sl.lap + 1) && (!(
                rs.cons_k > 0 && si == ((rs.cons_k - 1) as nat) % (rc.lay.stages as nat)
                    && rs.rem_arrive > 0) || !passed)
            }
            &&& post == mbar_wait_post(
                pre,
                0,
                pre.threads[0],
                w.pred,
                w.addr,
                b,
                cur,
                init_poll,
                KernelInst::MbarrierWaitParity { target: w.target, parity: w.parity, pred: w.pred },
                passed,
            )
        }),
    ensures
        ({
            let passed = spec_current_p(post.threads[0], w.pred) == Ok(true);
            let sl = rs.slots[si as int];
            let target_lap: nat = if !sl.active {
                sl.lap
            } else {
                sl.lap + 1
            };
            &&& pf_ring_inv(rc, rs2, post)
            &&& (!passed ==> rs2 == rs)
            &&& (passed ==> rs2 == (PfRingState {
                slots: rs.slots.update(
                    si as int,
                    PfSlot {
                        lap: target_lap,
                        active: false,
                        waited_empty: true,
                        a_st: 0,
                        b_st: 0,
                        expect_done: false,
                    },
                ),
                ..rs
            }))
        }),
{
    assert(rc.lay.stages >= 2 && (rc.lay.num_threads == 128 || rc.lay.num_threads == 32)) by {
        reveal(PrefetchLayout::valid);
    }
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let sl = rs.slots[si as int];
    let target_lap: nat = if !sl.active {
        sl.lap
    } else {
        sl.lap + 1
    };
    let init_poll = target_lap == 0;
    let passed = spec_current_p(post.threads[0], w.pred) == Ok(true);
    let cur = if pre.consumer_cursor[0].dom().contains(w.addr) {
        pre.consumer_cursor[0][w.addr]
    } else {
        0nat
    };
    let sl2 = PfSlot {
        lap: target_lap,
        active: false,
        waited_empty: true,
        a_st: 0,
        b_st: 0,
        expect_done: false,
    };
    let rs2 = if !passed {
        rs
    } else {
        PfRingState { slots: rs.slots.update(si as int, sl2), ..rs }
    };
    assert(pre.barriers.dom().contains(w.addr) && (pre.barrier_phase_vclock.dom().contains(
        (w.addr, cur),
    ) ==> pre.barrier_phase_vclock[(w.addr, cur)].len() == pre.vclock.len())) by {
        reveal(pf_ring_bar_vis);
    }
    lemma_pf_mbar_wait_mono(pre, post, w, cur, init_poll, passed);
    lemma_pf_bar_vis_mono(rc, rs, rs2, pre, post, w.addr);
    assert(forall|sj: nat|
        sj < rc.lay.stages as nat ==> pre.barriers.dom().contains(
            #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, sj),
        ) && pre.barriers.dom().contains(#[trigger] pf_empty_bar(&rc.l, rc.place, rc.lay, sj))) by {
        reveal(pf_ring_bar_vis);
    }
    if passed {
        assert(pf_cons_laps_done(rs.cons_k, rc.lay.stages as nat, si) == target_lap) by {
            reveal(pf_ring_full_bars);
            reveal(pf_ring_empty_bars);
        }
    }
    lemma_pf_wait_empty_full_bars(rc, rs, rs2, pre, post, si);
    lemma_pf_wait_empty_empty_bars(rc, rs, rs2, pre, post, si);
    lemma_pf_wait_empty_slot_track(rc, rs, rs2, pre, post, si);
    if passed {
        if target_lap > 0 {
            assert(pre.barrier_phase_vclock.dom().contains((w.addr, sl.lap))
                && pre.barrier_phase_tma.dom().contains((w.addr, sl.lap)) && tma_has_acquired(
                pre.barrier_phase_tma[(w.addr, sl.lap)],
                pf_full_bar(&rc.l, rc.place, rc.lay, si),
                sl.lap,
            )) by {
                reveal(pf_ring_empty_bars);
            }
        }
        lemma_pf_slots_tiles_wait_empty(rc, rs, pre, post, si);
    } else {
        lemma_pf_wait_slots_tiles_frame(rc, rs, rs2, pre, post);
    }
    rs2
}

/// Consumer thread `t` `MbarrierWaitParity(full[c_slot], c_par)` preservation + loaded-tile witness.
pub proof fn lemma_pf_wait_full_preserve(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    w: PfWaitSite,
) -> (rs2: PfRingState)
    requires
        pf_ring_ctx_ok(rc),
        0 <= w.t < rc.lay.num_threads as nat && w.pred.id < pre.threads[w.t].p.len(),
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_inv(rc, rs, pre),
        rs.cons_k < pf_num_iters(rc.lay),
        ({
            let stgs = rc.lay.stages as nat;
            let si = rs.cons_k % stgs;
            let lap = rs.cons_k / stgs;
            let b = pre.barriers[w.addr];
            let cur = if pre.consumer_cursor[w.t].dom().contains(w.addr) {
                pre.consumer_cursor[w.t][w.addr]
            } else {
                0nat
            };
            let passed = spec_current_p(post.threads[w.t], w.pred) == Ok(true);
            &&& w.addr == pf_full_bar(&rc.l, rc.place, rc.lay, si)
            &&& rs.slots[si as int].lap == lap
            &&& cur == lap
            &&& (passed ==> b.generation == lap + 1)
            &&& post == mbar_wait_post(
                pre,
                w.t,
                pre.threads[w.t],
                w.pred,
                w.addr,
                b,
                cur,
                false,
                KernelInst::MbarrierWaitParity { target: w.target, parity: w.parity, pred: w.pred },
                passed,
            )
        }),
    ensures
        ({
            let passed = spec_current_p(post.threads[w.t], w.pred) == Ok(true);
            let stgs = rc.lay.stages as nat;
            let si = rs.cons_k % stgs;
            let lap = rs.cons_k / stgs;
            &&& pf_ring_inv(rc, rs2, post)
            &&& rs2 == if passed {
                PfRingState { cur_waited_full: true, ..rs }
            } else {
                rs
            }
            &&& (passed ==> {
                &&& pf_slot_done(rs.slots[si as int])
                &&& pf_tile_a_loaded(
                    &rc.s,
                    &rc.l,
                    &rc.inp,
                    rc.place,
                    rc.ctx0,
                    rc.lay,
                    rs.cons_k,
                    post,
                )
                &&& pf_tile_b_loaded(
                    &rc.s,
                    &rc.l,
                    &rc.inp,
                    rc.place,
                    rc.ctx0,
                    rc.lay,
                    rs.cons_k,
                    post,
                )
                &&& tma_has_acquired(post.tma_acquired[w.t], w.addr, lap)
            })
        }),
{
    assert(rc.lay.stages >= 2 && (rc.lay.num_threads == 128 || rc.lay.num_threads == 32)) by {
        reveal(PrefetchLayout::valid);
    }
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let stgs = rc.lay.stages as nat;
    let si = rs.cons_k % stgs;
    let lap = rs.cons_k / stgs;
    let passed = spec_current_p(post.threads[w.t], w.pred) == Ok(true);
    lemma_fundamental_div_mod(rs.cons_k as int, stgs as int);
    let rs2 = if passed {
        PfRingState { cur_waited_full: true, ..rs }
    } else {
        rs
    };
    assert(pre.barriers.dom().contains(w.addr) && (pre.barrier_phase_vclock.dom().contains(
        (w.addr, lap),
    ) ==> pre.barrier_phase_vclock[(w.addr, lap)].len() == pre.vclock.len())) by {
        reveal(pf_ring_bar_vis);
    }
    assert forall|sj: nat| sj < stgs implies pre.barriers.dom().contains(
        #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, sj),
    ) && pre.barriers.dom().contains(#[trigger] pf_empty_bar(&rc.l, rc.place, rc.lay, sj)) by {
        reveal(pf_ring_bar_vis);
    }
    lemma_pf_mbar_wait_mono(pre, post, w, lap, false, passed);
    lemma_pf_bar_vis_mono(rc, rs, rs2, pre, post, w.addr);
    lemma_pf_wait_full_bars_track(rc, rs, rs2, pre, post, passed);
    lemma_pf_wait_slots_tiles_frame(rc, rs, rs2, pre, post);
    if passed {
        assert(pf_tile_a_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, rs.cons_k, post)
            && pf_tile_b_loaded(&rc.s, &rc.l, &rc.inp, rc.place, rc.ctx0, rc.lay, rs.cons_k, post))
            by {
            reveal(pf_ring_slots_tiles);
        }
    }
    rs2
}

} // verus!
