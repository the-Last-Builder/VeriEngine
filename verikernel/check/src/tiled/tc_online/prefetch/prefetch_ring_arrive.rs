//! Barrier arrivals that release the previous consumer slot.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
pub use super::prefetch_ring_arrive_epi::*;
pub use super::prefetch_ring_arrive_frame::*;
use super::prefetch_ring_init::*;
use crate::tiled::pipeline::ring_steps::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Helper: `pf_cons_laps_done(cons_k, stgs, (cons_k - 1) % stgs) == (cons_k - 1) / stgs + 1`.
pub(super) proof fn lemma_pf_done_c_prev(cons_k: nat, stgs: nat)
    requires
        cons_k > 0 && stgs >= 2,
    ensures
        pf_cons_laps_done(cons_k, stgs, ((cons_k - 1) as nat) % stgs) == ((cons_k - 1) as nat)
            / stgs + 1,
        ((cons_k - 1) as nat) % stgs != cons_k % stgs,
{
    let s_prev = ((cons_k - 1) as nat) % stgs;
    let lap_prev = ((cons_k - 1) as nat) / stgs;
    lemma_fundamental_div_mod((cons_k - 1) as int, stgs as int);
    lemma_mod_bound((cons_k - 1) as int, stgs as int);
    if s_prev + 1 < stgs {
        assert(cons_k as int == (lap_prev as int) * (stgs as int) + (s_prev as int + 1))
            by (nonlinear_arith)
            requires
                (cons_k - 1) as int == (stgs as int) * (lap_prev as int) + (s_prev as int),
        ;
        lemma_fundamental_div_mod_converse(
            cons_k as int,
            stgs as int,
            lap_prev as int,
            s_prev as int + 1,
        );
    } else {
        assert(cons_k as int == ((lap_prev + 1) as int) * (stgs as int) + 0) by (nonlinear_arith)
            requires
                (cons_k - 1) as int == (stgs as int) * (lap_prev as int) + (s_prev as int),
                s_prev + 1 == stgs,
        ;
        lemma_fundamental_div_mod_converse(cons_k as int, stgs as int, (lap_prev + 1) as int, 0);
    }
}

/// Shared step relation for `MbarrierArrive(empty[s_prev])`.
spec fn pf_arrive_empty_rel(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    t: int,
) -> bool {
    let n = rc.lay.num_threads as nat;
    let stgs = rc.lay.stages as nat;
    let s_prev = ((rs.cons_k - 1) as nat) % stgs;
    let lap_prev = ((rs.cons_k - 1) as nat) / stgs;
    let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, s_prev);
    let mb_f = pf_full_bar(&rc.l, rc.place, rc.lay, s_prev);
    let key = (mb, lap_prev);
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
    let next_b = phase::change(pre.barriers[mb], phase::Change::Arrive(0))->Some_0;
    &&& tma_has_acquired(pre.tma_acquired[t], mb_f, lap_prev)
    &&& pre.vclock[t][t] >= rs.prev_end_vc[t]
    &&& (rs.rem_arrive == 1 ==> pre.barrier_phase_vclock.dom().contains(key) && forall|u: int|
        0 <= u < n && u != t ==> pre.barrier_phase_vclock[key][u] >= #[trigger] rs.prev_end_vc[u])
    &&& post.barriers == pre.barriers.insert(mb, next_b)
    &&& post.barrier_init_owner == pre.barrier_init_owner
    &&& post.barrier_released == pre.barrier_released
    &&& post.barrier_release_clock == pre.barrier_release_clock
    &&& post.barrier_phase_vclock == pre.barrier_phase_vclock.insert(
        key,
        vclock_max_two(prev_pvc, pre.vclock[t]),
    )
    &&& post.barrier_phase_tma == pre.barrier_phase_tma.insert(
        key,
        map_max_nat(prev_pacq, pre.tma_acquired[t]),
    )
    &&& post.vclock == pre.vclock.update(t, vclock_tick(pre.vclock[t], t))
    &&& post.tma_acquired == pre.tma_acquired
    &&& post.pending_loads == pre.pending_loads && post.global_ideal == pre.global_ideal
    &&& post.smem == pre.smem && post.smem_ideal == pre.smem_ideal
    &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads == pre.smem_last_reads
    &&& post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
        == pre.smem_unpublished_generic
}

/// Update the empty barrier counter and the acquire history of completed phases.
proof fn lemma_pf_empty_bars_arrive(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    t: int,
)
    requires
        rc.lay.stages >= 2,
        rc.lay.num_threads == 128 || rc.lay.num_threads == 32,
        pf_ring_empty_bars(rc, rs, pre),
        rs.cons_k > 0 && rs.rem_arrive > 0,
        pf_arrive_empty_rel(rc, rs, pre, post, t),
        ({
            let stgs = rc.lay.stages as nat;
            let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, ((rs.cons_k - 1) as nat) % stgs);
            let key = (mb, ((rs.cons_k - 1) as nat) / stgs);
            post.barrier_phase_vclock[key].len() == rc.lay.num_threads as nat
        }),
    ensures
        pf_ring_empty_bars(rc, PfRingState { rem_arrive: (rs.rem_arrive - 1) as nat, ..rs }, post),
{
    let n = rc.lay.num_threads as nat;
    let stgs = rc.lay.stages as nat;
    let s_prev = ((rs.cons_k - 1) as nat) % stgs;
    let lap_prev = ((rs.cons_k - 1) as nat) / stgs;
    let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, s_prev);
    let mb_f = pf_full_bar(&rc.l, rc.place, rc.lay, s_prev);
    let key = (mb, lap_prev);
    let prev_pacq = if pre.barrier_phase_tma.dom().contains(key) {
        pre.barrier_phase_tma[key]
    } else {
        Map::empty()
    };
    let rs2 = PfRingState { rem_arrive: (rs.rem_arrive - 1) as nat, ..rs };
    lemma_pf_done_c_prev(rs.cons_k, stgs);
    assert(pf_ring_empty_bars(rc, rs2, post)) by {
        reveal(pf_ring_empty_bars);
        lemma_tma_acq_mono(prev_pacq, pre.tma_acquired[t], mb_f, lap_prev);
        assert(pre.barriers[mb].generation == lap_prev && pre.barriers[mb].pending == rs.rem_arrive
            && rs.slots[s_prev as int].lap < lap_prev + 1);
        assert(phase::change(pre.barriers[mb], phase::Change::Arrive(0)) is Some);
        assert forall|si: nat, g: nat|
            #![trigger post.barrier_phase_vclock.dom().contains((pf_empty_bar(&rc.l, rc.place, rc.lay, si), g))]
            #![trigger post.barrier_phase_tma.dom().contains((pf_empty_bar(&rc.l, rc.place, rc.lay, si), g))]
            si < stgs && g < post.barriers[pf_empty_bar(
                &rc.l,
                rc.place,
                rc.lay,
                si,
            )].generation implies {
            let mbi = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            let k = (mbi, g);
            &&& post.barrier_phase_vclock.dom().contains(k)
            &&& post.barrier_phase_vclock[k].len() == n
            &&& post.barrier_phase_tma.dom().contains(k)
            &&& tma_has_acquired(
                post.barrier_phase_tma[k],
                pf_full_bar(&rc.l, rc.place, rc.lay, si),
                g,
            )
        } by {
            let mbi = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            if si == s_prev && g == lap_prev {
                assert((mbi, g) == key);
            } else {
                assert(g < pre.barriers[mbi].generation);
                assert(pre.barrier_phase_vclock.dom().contains((mbi, g))
                    && pre.barrier_phase_tma.dom().contains((mbi, g)));
                assert((mbi, g) != key);
            }
        }
        assert forall|si: nat|
            #![trigger pf_empty_bar(&rc.l, rc.place, rc.lay, si)]
            #![trigger rs2.slots[si as int]]
            #![trigger pf_cons_laps_done(rs2.cons_k, stgs, si)]
            si < stgs implies {
            let mbi = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            let done_c = pf_cons_laps_done(rs2.cons_k, stgs, si);
            let sl = rs2.slots[si as int];
            let b = post.barriers[mbi];
            &&& b.address == mbi && b.expected == n && b.debt == 0
            &&& if rs2.cons_k > 0 && si == ((rs2.cons_k - 1) as nat) % stgs && rs2.rem_arrive > 0 {
                done_c > 0 && sl.lap < done_c && b.generation == (done_c - 1) as nat && b.pending
                    == rs2.rem_arrive && b.observed
            } else {
                b.generation == done_c && b.pending == n && ((done_c == 0 || (!sl.active
                    && sl.waited_empty && sl.lap == done_c) || (sl.active && sl.lap == done_c))
                    ==> b.observed)
            }
            &&& (forall|g: nat|
                #![trigger post.barrier_phase_vclock.dom().contains((mbi, g))]
                #![trigger post.barrier_phase_tma.dom().contains((mbi, g))]
                g < b.generation ==> {
                    let key = (mbi, g);
                    &&& post.barrier_phase_vclock.dom().contains(key)
                    &&& post.barrier_phase_vclock[key].len() == n
                    &&& post.barrier_phase_tma.dom().contains(key)
                    &&& tma_has_acquired(
                        post.barrier_phase_tma[key],
                        pf_full_bar(&rc.l, rc.place, rc.lay, si),
                        g,
                    )
                })
        } by {
            let mbi = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            if si != s_prev {
                assert(mbi != mb && post.barriers[mbi] == pre.barriers[mbi]);
            }
        }
    }
}

/// Isolated `pf_ring_empty_bars` + `pf_ring_slot_tracking` update for `MbarrierArrive(empty[s_prev])`.
proof fn lemma_pf_empty_and_track_arrive(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    t: int,
)
    requires
        pf_ring_ctx_ok(rc),
        0 <= t < rc.lay.num_threads as nat,
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_bar_vis(rc, rs, pre),
        pf_ring_empty_bars(rc, rs, pre),
        pf_ring_slot_tracking(rc, rs, pre),
        rs.cons_k > 0 && rs.rem_arrive > 0,
        pf_arrive_empty_rel(rc, rs, pre, post, t),
    ensures
        pf_ring_empty_bars(rc, PfRingState { rem_arrive: (rs.rem_arrive - 1) as nat, ..rs }, post),
        pf_ring_slot_tracking(
            rc,
            PfRingState { rem_arrive: (rs.rem_arrive - 1) as nat, ..rs },
            post,
        ),
{
    let n = rc.lay.num_threads as nat;
    let stgs = rc.lay.stages as nat;
    assert(stgs >= 2 && (n == 128 || n == 32)) by {
        reveal(PrefetchLayout::valid);
    }
    let s_prev = ((rs.cons_k - 1) as nat) % stgs;
    let lap_prev = ((rs.cons_k - 1) as nat) / stgs;
    let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, s_prev);
    let key = (mb, lap_prev);
    let prev_pvc = if pre.barrier_phase_vclock.dom().contains(key) {
        pre.barrier_phase_vclock[key]
    } else {
        pf_zero_vclock(n)
    };
    let rs2 = PfRingState { rem_arrive: (rs.rem_arrive - 1) as nat, ..rs };
    lemma_pf_done_c_prev(rs.cons_k, stgs);
    assert(prev_pvc.len() == n) by {
        reveal(pf_ring_bar_vis);
    }
    lemma_pf_empty_bars_arrive(rc, rs, pre, post, t);
    assert(pf_ring_slot_tracking(rc, rs2, post)) by {
        reveal(pf_ring_slot_tracking);
        assert(s_prev != rs.cons_k % stgs);
        assert(rs.slots[s_prev as int].lap < pf_cons_laps_done(rs.cons_k, stgs, s_prev)) by {
            reveal(pf_ring_empty_bars);
        }
        if rs.rem_arrive == 1 {
            assert forall|u: int| 0 <= u < n implies post.barrier_phase_vclock[key][u]
                >= rs.prev_end_vc[u] by {
                lemma_vclock_mono(prev_pvc, pre.vclock[t], u);
            }
        }
    }
}

/// Isolated `pf_ring_inv` preservation for `MbarrierArrive(empty[s_prev])`.
proof fn lemma_pf_ring_inv_arrive_empty(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    t: int,
)
    requires
        pf_ring_ctx_ok(rc),
        0 <= t < rc.lay.num_threads as nat,
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_inv(rc, rs, pre),
        rs.cons_k > 0 && rs.rem_arrive > 0,
        pf_arrive_empty_rel(rc, rs, pre, post, t),
    ensures
        pf_ring_inv(rc, PfRingState { rem_arrive: (rs.rem_arrive - 1) as nat, ..rs }, post),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let n = rc.lay.num_threads as nat;
    let stgs = rc.lay.stages as nat;
    assert(stgs >= 2 && (n == 128 || n == 32)) by {
        reveal(PrefetchLayout::valid);
    }
    let s_prev = ((rs.cons_k - 1) as nat) % stgs;
    let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, s_prev);
    let rs2 = PfRingState { rem_arrive: (rs.rem_arrive - 1) as nat, ..rs };
    assert(post.barriers.dom() == pre.barriers.dom() && forall|k: (int, nat)| #[trigger]
        post.barrier_phase_vclock.dom().contains(k) ==> post.barrier_phase_vclock[k].len() == n)
        by {
        reveal(pf_ring_bar_vis);
        assert(pre.barriers.dom().contains(mb));
    }
    lemma_pf_bar_vis_tick(rc, rs, rs2, pre, post, mb);
    assert(pf_ring_full_bars(rc, rs2, post)) by {
        reveal(pf_ring_full_bars);
    }
    lemma_pf_empty_and_track_arrive(rc, rs, pre, post, t);
    lemma_pf_slots_tiles_vclock_mono(rc, rs, rs2, pre, post);
}

/// Thread `t` `MbarrierArrive(empty[s_prev])` releasing slot `s_prev = (cons_k - 1) % stages`.
pub proof fn lemma_pf_step_arrive_empty(
    se: PfStepEnv,
    rs: PfRingState,
    pre: CtaState,
    t: int,
    target: MbarTarget,
) -> (res: (CtaState, PfRingState))
    requires
        pf_step_env_ok(se),
        0 <= t < se.contexts.len(),
        cta_state_shapes(pre, se.contexts.len()),
        pf_ring_inv(se.rc, rs, pre),
        rs.cons_k > 0 && rs.rem_arrive > 0,
        ({
            let stgs = se.rc.lay.stages as nat;
            let s_prev = ((rs.cons_k - 1) as nat) % stgs;
            let lap_prev = ((rs.cons_k - 1) as nat) / stgs;
            let mb_e = pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, s_prev);
            let mb_f = pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, s_prev);
            let th = pre.threads[t];
            &&& th.pc < se.lines.len()
            &&& se.lines[th.pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::MbarrierArrive { target },
            })
            &&& resolve_mbar_target(&se.rc.l, se.rc.place, th, target) == Some(mb_e)
            &&& wgmma_reg_hazard_free(pre.pending_wgmmas, t, KernelInst::MbarrierArrive { target })
            &&& tma_has_acquired(pre.tma_acquired[t], mb_f, lap_prev)
            &&& pre.vclock[t][t] >= rs.prev_end_vc[t]
            &&& (rs.rem_arrive == 1 ==> {
                let key = (mb_e, lap_prev);
                pre.barrier_phase_vclock.dom().contains(key) && forall|u: int|
                    0 <= u < se.contexts.len() && u != t ==> pre.barrier_phase_vclock[key][u]
                        >= #[trigger] rs.prev_end_vc[u]
            })
        }),
    ensures
        ({
            let (post, rs2) = res;
            &&& rs2 == (PfRingState { rem_arrive: (rs.rem_arrive - 1) as nat, ..rs })
            &&& cta_step_single_thread(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.rc.place,
                se.lines,
                se.contexts,
                pre,
                post,
                t,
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
                    t,
                ) ==> p2 == post)
            &&& pf_ring_inv(se.rc, rs2, post)
            &&& post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)
            &&& (forall|u: int|
                0 <= u < se.contexts.len() && u != t ==> post.threads[u] == pre.threads[u])
            &&& post.events == pre.events && post.ideal_regs == pre.ideal_regs
            &&& post.global_ideal == pre.global_ideal
        }),
{
    let rc = se.rc;
    let n = rc.lay.num_threads as nat;
    let stgs = rc.lay.stages as nat;
    assert(stgs >= 2 && (n == 128 || n == 32) && n == se.contexts.len()) by {
        reveal(PrefetchLayout::valid);
    }
    let s_prev = ((rs.cons_k - 1) as nat) % stgs;
    let lap_prev = ((rs.cons_k - 1) as nat) / stgs;
    let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, s_prev);
    let mb_f = pf_full_bar(&rc.l, rc.place, rc.lay, s_prev);
    let th = pre.threads[t];
    lemma_pf_done_c_prev(rs.cons_k, stgs);
    assert(pre.barriers.dom().contains(mb) && barrier_visible_to(pre, t, mb) && rs.prev_end_vc.len()
        == n) by {
        reveal(pf_ring_bar_vis);
    }
    assert(pre.barriers[mb].generation == lap_prev && phase::change(
        pre.barriers[mb],
        phase::Change::Arrive(0),
    ) is Some) by {
        reveal(pf_ring_empty_bars);
        assert(pre.barriers[mb].expected == n);
    }
    let next_b = phase::change(pre.barriers[mb], phase::Change::Arrive(0))->Some_0;
    let key = (mb, lap_prev);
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
    let inst = KernelInst::MbarrierArrive { target };
    let post = CtaState {
        threads: pre.threads.update(t, spec_with_pc(th, th.pc + 1)),
        barriers: pre.barriers.insert(mb, next_b),
        barrier_phase_vclock: pre.barrier_phase_vclock.insert(
            key,
            vclock_max_two(prev_pvc, pre.vclock[t]),
        ),
        barrier_phase_tma: pre.barrier_phase_tma.insert(
            key,
            map_max_nat(prev_pacq, pre.tma_acquired[t]),
        ),
        vclock: pre.vclock.update(t, vclock_tick(pre.vclock[t], t)),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, t, inst),
        ..pre
    };
    let rs2 = PfRingState { rem_arrive: (rs.rem_arrive - 1) as nat, ..rs };
    assert(cta_state_shapes(post, n)) by {
        reveal(pf_ring_bar_vis);
    }
    assert(pf_arrive_empty_rel(rc, rs, pre, post, t)) by {
        assert(tma_has_acquired(pre.tma_acquired[t], mb_f, lap_prev));
        assert(pre.vclock[t][t] >= rs.prev_end_vc[t]);
        if rs.rem_arrive == 1 {
            assert(pre.barrier_phase_vclock.dom().contains(key));
        }
    }
    lemma_pf_ring_inv_arrive_empty(rc, rs, pre, post, t);
    assert(cta_step_single_thread(
        &rc.s,
        &rc.l,
        &rc.inp,
        rc.place,
        se.lines,
        se.contexts,
        pre,
        post,
        t,
    ) && forall|p2: CtaState| #[trigger]
        cta_step_single_thread(&rc.s, &rc.l, &rc.inp, rc.place, se.lines, se.contexts, pre, p2, t)
            ==> p2 == post) by {
        reveal(cta_step_single_thread);
        assert(!(spec_step(se.lines, se.contexts[t], th) is Next));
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
