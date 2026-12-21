//! Ring preservation when a thread arrives at the epilogue barrier.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_ring_arrive_frame::*;
use super::prefetch_ring_init::*;
use crate::tiled::pipeline::ring_steps::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Isolated `pf_ring_inv` preservation for `MbarrierArrive(epi_bar)`.
#[verifier::rlimit(30)]
proof fn lemma_pf_ring_inv_arrive_epi(
    rc: PfRingCtx,
    rs: PfRingState,
    pre: CtaState,
    post: CtaState,
    t: int,
)
    requires
        pf_ring_ctx_ok(rc),
        rc.lay.is_tma_epi(),
        0 <= t < rc.lay.num_threads as nat,
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_inv(rc, rs, pre),
        rs.epi_arrived < rc.lay.num_threads as nat,
        ({
            let n = rc.lay.num_threads as nat;
            let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
            let key = (eb, 0nat);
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
            let next_b = phase::change(pre.barriers[eb], phase::Change::Arrive(0))->Some_0;
            &&& post.barriers == pre.barriers.insert(eb, next_b)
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
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
        }),
    ensures
        pf_ring_inv(rc, PfRingState { epi_arrived: rs.epi_arrived + 1, ..rs }, post),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    let n = rc.lay.num_threads as nat;
    assert(n == 128 || n == 32) by {
        reveal(PrefetchLayout::valid);
    }
    let stgs = rc.lay.stages as nat;
    let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
    let rs2 = PfRingState { epi_arrived: rs.epi_arrived + 1, ..rs };
    assert(pf_ring_bar_vis(rc, rs2, post)) by {
        reveal(pf_ring_bar_vis);
        assert forall|u: int, sj: nat| 0 <= u < n && sj < stgs implies barrier_visible_to(
            post,
            u,
            pf_full_bar(&rc.l, rc.place, rc.lay, sj),
        ) && barrier_visible_to(post, u, pf_empty_bar(&rc.l, rc.place, rc.lay, sj)) by {
            let mf = pf_full_bar(&rc.l, rc.place, rc.lay, sj);
            let me = pf_empty_bar(&rc.l, rc.place, rc.lay, sj);
            assert(barrier_visible_to(pre, u, mf) && barrier_visible_to(pre, u, me));
            let of = pre.barrier_init_owner[mf] as int;
            let oe = pre.barrier_init_owner[me] as int;
            assert(post.vclock[u][of] >= pre.vclock[u][of] && post.vclock[u][oe]
                >= pre.vclock[u][oe]);
        }
        assert forall|u: int| 0 <= u < n implies #[trigger] barrier_visible_to(post, u, eb) by {
            assert(barrier_visible_to(pre, u, eb));
            let oe = pre.barrier_init_owner[eb] as int;
            assert(post.vclock[u][oe] >= pre.vclock[u][oe]);
        }
    }
    assert(pf_ring_full_bars(rc, rs2, post)) by {
        reveal(pf_ring_full_bars);
    }
    assert(pf_ring_empty_bars(rc, rs2, post)) by {
        reveal(pf_ring_empty_bars);
        assert forall|si: nat| si < stgs implies {
            let mb = #[trigger] pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            post.barriers[mb] == pre.barriers[mb]
        } by {
            assert(pf_empty_bar(&rc.l, rc.place, rc.lay, si) != eb);
        }
        assert forall|si: nat, g: nat|
            #![trigger post.barrier_phase_vclock.dom().contains((pf_empty_bar(&rc.l, rc.place, rc.lay, si), g))]
            #![trigger post.barrier_phase_tma.dom().contains((pf_empty_bar(&rc.l, rc.place, rc.lay, si), g))]
            si < stgs && g < post.barriers[pf_empty_bar(
                &rc.l,
                rc.place,
                rc.lay,
                si,
            )].generation implies {
            let key = (pf_empty_bar(&rc.l, rc.place, rc.lay, si), g);
            &&& post.barrier_phase_vclock.dom().contains(key)
            &&& post.barrier_phase_vclock[key].len() == n
            &&& post.barrier_phase_tma.dom().contains(key)
            &&& tma_has_acquired(
                post.barrier_phase_tma[key],
                pf_full_bar(&rc.l, rc.place, rc.lay, si),
                g,
            )
        } by {
            let mb = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            assert(mb != eb && post.barriers[mb] == pre.barriers[mb]);
            assert(pre.barrier_phase_vclock.dom().contains((mb, g))
                && pre.barrier_phase_tma.dom().contains((mb, g)));
        }
    }
    assert(post.barriers.dom() == pre.barriers.dom()) by {
        reveal(pf_ring_bar_vis);
        assert(pre.barriers.dom().contains(eb));
    }
    lemma_pf_slots_tiles_vclock_mono(rc, rs, rs2, pre, post);
    assert(pf_ring_slot_tracking(rc, rs2, post)) by {
        reveal(pf_ring_slot_tracking);
    }
}

/// Thread `t` `MbarrierArrive(epi_bar)` in the Hopper TMA epilogue.
pub proof fn lemma_pf_step_arrive_epi(
    se: PfStepEnv,
    rs: PfRingState,
    pre: CtaState,
    t: int,
    target: MbarTarget,
) -> (res: (CtaState, PfRingState))
    requires
        pf_step_env_ok(se),
        se.rc.lay.is_tma_epi(),
        0 <= t < se.contexts.len(),
        cta_state_shapes(pre, se.contexts.len()),
        pf_ring_inv(se.rc, rs, pre),
        rs.epi_arrived < se.contexts.len(),
        pre.threads[t].pc < se.lines.len(),
        se.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierArrive { target },
        }),
        resolve_mbar_target(&se.rc.l, se.rc.place, pre.threads[t], target) == Some(
            pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay),
        ),
        wgmma_reg_hazard_free(pre.pending_wgmmas, t, KernelInst::MbarrierArrive { target }),
    ensures
        ({
            let (post, rs2) = res;
            let eb = pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay);
            &&& rs2 == (PfRingState { epi_arrived: rs.epi_arrived + 1, ..rs })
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
            &&& post.barrier_phase_vclock.dom().contains((eb, 0nat))
            &&& (forall|u: int|
                0 <= u < se.contexts.len() ==> post.barrier_phase_vclock[(eb, 0nat)][u]
                    >= pre.vclock[t][u])
            &&& (pre.barrier_phase_vclock.dom().contains((eb, 0nat)) ==> forall|u: int|
                0 <= u < se.contexts.len() ==> post.barrier_phase_vclock[(eb, 0nat)][u]
                    >= pre.barrier_phase_vclock[(eb, 0nat)][u])
            &&& post.threads[t] == spec_with_pc(pre.threads[t], pre.threads[t].pc + 1)
            &&& (forall|u: int|
                0 <= u < se.contexts.len() && u != t ==> post.threads[u] == pre.threads[u])
            &&& post.events == pre.events && post.ideal_regs == pre.ideal_regs
            &&& post.global_ideal == pre.global_ideal && post.smem == pre.smem
            &&& post.smem_ideal == pre.smem_ideal && post.smem_last_write == pre.smem_last_write
            &&& post.smem_unpublished_generic == pre.smem_unpublished_generic
        }),
{
    let rc = se.rc;
    let n = se.contexts.len();
    assert(n == 128 || n == 32) by {
        reveal(PrefetchLayout::valid);
    }
    let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
    let th = pre.threads[t];
    assert(pre.barriers.dom().contains(eb) && barrier_visible_to(pre, t, eb)
        && pre.barriers[eb].generation == 0 && phase::change(
        pre.barriers[eb],
        phase::Change::Arrive(0),
    ) is Some && (pre.barrier_phase_vclock.dom().contains((eb, 0nat)) ==> pre.barrier_phase_vclock[(
        eb,
        0nat,
    )].len() == n)) by {
        reveal(pf_ring_bar_vis);
        assert(pre.barriers[eb].expected == n && pre.barriers[eb].pending == (n
            - rs.epi_arrived) as nat);
    }
    let next_b = phase::change(pre.barriers[eb], phase::Change::Arrive(0))->Some_0;
    let key = (eb, 0nat);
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
        barriers: pre.barriers.insert(eb, next_b),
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
    let rs2 = PfRingState { epi_arrived: rs.epi_arrived + 1, ..rs };
    assert(cta_state_shapes(post, n));
    assert forall|u: int| 0 <= u < n implies post.barrier_phase_vclock[key][u] >= pre.vclock[t][u]
        && (pre.barrier_phase_vclock.dom().contains(key) ==> post.barrier_phase_vclock[key][u]
        >= pre.barrier_phase_vclock[key][u]) by {
        lemma_vclock_mono(prev_pvc, pre.vclock[t], u);
    }
    lemma_pf_ring_inv_arrive_epi(rc, rs, pre, post, t);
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
