//! Barrier wait outcomes, clock monotonicity, and full barrier tracking.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_sync::*;
use crate::tiled::pipeline::ring_steps::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::{self, phase};
use vstd::prelude::*;

verus! {

/// Core single-thread `MbarrierWaitParity` extraction + existence lemma.
pub proof fn lemma_pf_mbar_wait_core(
    se: PfStepEnv,
    pre: CtaState,
    w: PfWaitSite,
    cur: nat,
    init_empty_poll: bool,
    ready_allowed: bool,
)
    requires
        pf_step_env_ok(se),
        0 <= w.t < se.contexts.len(),
        cta_state_shapes(pre, se.contexts.len()),
        pre.threads[w.t].pc < se.lines.len(),
        se.lines[pre.threads[w.t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierWaitParity {
                target: w.target,
                parity: w.parity,
                pred: w.pred,
            },
        }),
        w.pred.id < pre.threads[w.t].p.len(),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            w.t,
            KernelInst::MbarrierWaitParity { target: w.target, parity: w.parity, pred: w.pred },
        ),
        resolve_mbar_target(&se.rc.l, se.rc.place, pre.threads[w.t], w.target) == Some(w.addr),
        transaction::resolve_parity(pre.threads[w.t], w.parity) == Some(w.bit),
        barrier_visible_to(pre, w.t, w.addr),
        cur == (if pre.consumer_cursor[w.t].dom().contains(w.addr) {
            pre.consumer_cursor[w.t][w.addr]
        } else {
            0nat
        }),
        init_empty_poll == (cur == 0 && pre.barriers[w.addr].generation == 0 && w.bit == 1),
        init_empty_poll || phase::waiting_for(pre.barriers[w.addr], cur, w.bit),
        phase::parity_passes(pre.barriers[w.addr], w.bit) == ready_allowed,
    ensures
        ({
            let inst = KernelInst::MbarrierWaitParity {
                target: w.target,
                parity: w.parity,
                pred: w.pred,
            };
            let th = pre.threads[w.t];
            let b = pre.barriers[w.addr];
            let p_spin = mbar_wait_post(
                pre,
                w.t,
                th,
                w.pred,
                w.addr,
                b,
                cur,
                init_empty_poll,
                inst,
                false,
            );
            let p_ready = mbar_wait_post(
                pre,
                w.t,
                th,
                w.pred,
                w.addr,
                b,
                cur,
                init_empty_poll,
                inst,
                true,
            );
            &&& cta_step_single_thread(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.rc.place,
                se.lines,
                se.contexts,
                pre,
                p_spin,
                w.t,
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
                p_spin,
            )
            &&& (ready_allowed ==> cta_step_single_thread(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.rc.place,
                se.lines,
                se.contexts,
                pre,
                p_ready,
                w.t,
            ) && cta_step(
                &se.rc.s,
                &se.rc.l,
                &se.rc.inp,
                se.svc,
                se.c,
                se.rc.place,
                se.lines,
                se.contexts,
                pre,
                p_ready,
            ))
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
                    w.t,
                ) ==> p2 == p_spin || (ready_allowed && p2 == p_ready))
        }),
{
    reveal(PrefetchLayout::valid);
    let inst = KernelInst::MbarrierWaitParity { target: w.target, parity: w.parity, pred: w.pred };
    let th = pre.threads[w.t];
    let b = pre.barriers[w.addr];
    let n = se.contexts.len();
    let p_spin = mbar_wait_post(pre, w.t, th, w.pred, w.addr, b, cur, init_empty_poll, inst, false);
    let p_ready = mbar_wait_post(pre, w.t, th, w.pred, w.addr, b, cur, init_empty_poll, inst, true);
    assert(cta_state_shapes(p_spin, n) && cta_state_shapes(p_ready, n));
    assert(cta_step_single_thread(
        &se.rc.s,
        &se.rc.l,
        &se.rc.inp,
        se.rc.place,
        se.lines,
        se.contexts,
        pre,
        p_spin,
        w.t,
    ) && (ready_allowed ==> cta_step_single_thread(
        &se.rc.s,
        &se.rc.l,
        &se.rc.inp,
        se.rc.place,
        se.lines,
        se.contexts,
        pre,
        p_ready,
        w.t,
    )) && forall|p2: CtaState| #[trigger]
        cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            pre,
            p2,
            w.t,
        ) ==> p2 == p_spin || (ready_allowed && p2 == p_ready)) by {
        reveal(cta_step_single_thread);
        assert(!(spec_step(se.lines, se.contexts[w.t], th) is Next));
    }
    assert(cta_step(
        &se.rc.s,
        &se.rc.l,
        &se.rc.inp,
        se.svc,
        se.c,
        se.rc.place,
        se.lines,
        se.contexts,
        pre,
        p_spin,
    ) && (ready_allowed ==> cta_step(
        &se.rc.s,
        &se.rc.l,
        &se.rc.inp,
        se.svc,
        se.c,
        se.rc.place,
        se.lines,
        se.contexts,
        pre,
        p_ready,
    ))) by {
        reveal(cta_step);
    }
}

/// Monotonicity and frame properties of `mbar_wait_post`.
pub proof fn lemma_pf_mbar_wait_mono(
    pre: CtaState,
    post: CtaState,
    w: PfWaitSite,
    cur: nat,
    init_poll: bool,
    passed: bool,
)
    requires
        0 <= w.t < pre.vclock.len(),
        cta_state_shapes(pre, pre.vclock.len()),
        pre.barriers.dom().contains(w.addr),
        w.pred.id < pre.threads[w.t].p.len(),
        pre.barrier_phase_vclock.dom().contains((w.addr, cur)) ==> pre.barrier_phase_vclock[(
            w.addr,
            cur,
        )].len() == pre.vclock.len(),
        post == mbar_wait_post(
            pre,
            w.t,
            pre.threads[w.t],
            w.pred,
            w.addr,
            pre.barriers[w.addr],
            cur,
            init_poll,
            KernelInst::MbarrierWaitParity { target: w.target, parity: w.parity, pred: w.pred },
            passed,
        ),
    ensures
        post.vclock.len() == pre.vclock.len() && post.tma_acquired.len() == pre.tma_acquired.len(),
        forall|u: int|
            0 <= u < pre.vclock.len() ==> (#[trigger] post.vclock[u]).len() == pre.vclock[u].len(),
        forall|u: int, j: int|
            0 <= u < pre.vclock.len() && 0 <= j < pre.vclock.len() ==> (
            #[trigger] post.vclock[u][j]) >= pre.vclock[u][j],
        forall|u: int, mb: int, g: nat|
            0 <= u < pre.tma_acquired.len() && tma_has_acquired(pre.tma_acquired[u], mb, g)
                ==> tma_has_acquired(post.tma_acquired[u], mb, g),
        post.barriers.dom() == pre.barriers.dom(),
        forall|k: int|
            k != w.addr && pre.barriers.dom().contains(k) ==> post.barriers[k] == pre.barriers[k],
        post.barriers[w.addr] == if passed && !init_poll {
            phase::Phase { observed: true, ..pre.barriers[w.addr] }
        } else {
            pre.barriers[w.addr]
        },
        passed && !init_poll ==> tma_has_acquired(post.tma_acquired[w.t], w.addr, cur),
        passed && !init_poll && pre.barrier_phase_vclock.dom().contains((w.addr, cur)) ==> forall|
            j: int,
        |
            0 <= j < pre.vclock.len() ==> post.vclock[w.t][j] >= pre.barrier_phase_vclock[(
                w.addr,
                cur,
            )][j],
        passed && !init_poll && pre.barrier_phase_tma.dom().contains((w.addr, cur)) ==> forall|
            mb: int,
            g: nat,
        |
            tma_has_acquired(pre.barrier_phase_tma[(w.addr, cur)], mb, g) ==> tma_has_acquired(
                post.tma_acquired[w.t],
                mb,
                g,
            ),
        post.barrier_init_owner == pre.barrier_init_owner,
        post.barrier_released == pre.barrier_released,
        post.barrier_release_clock == pre.barrier_release_clock,
        post.barrier_phase_vclock == pre.barrier_phase_vclock,
        post.barrier_phase_tma == pre.barrier_phase_tma,
        post.pending_loads == pre.pending_loads && post.global_ideal == pre.global_ideal,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal,
        post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads == pre.smem_last_reads,
        post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
            == pre.smem_unpublished_generic,
{
    let n = pre.vclock.len();
    let key = (w.addr, cur);
    assert forall|u: int, j: int| 0 <= u < n && 0 <= j < n implies (#[trigger] post.vclock[u][j])
        >= pre.vclock[u][j] by {
        if u == w.t && passed && !init_poll && pre.barrier_phase_vclock.dom().contains(key) {
            lemma_vclock_mono(pre.vclock[w.t], pre.barrier_phase_vclock[key], j);
        }
    }
    if passed && !init_poll && pre.barrier_phase_vclock.dom().contains(key) {
        assert forall|j: int| 0 <= j < n implies post.vclock[w.t][j]
            >= pre.barrier_phase_vclock[key][j] by {
            lemma_vclock_mono(pre.vclock[w.t], pre.barrier_phase_vclock[key], j);
        }
    }
    assert forall|u: int, mb: int, g: nat|
        0 <= u < n && tma_has_acquired(pre.tma_acquired[u], mb, g) implies tma_has_acquired(
        post.tma_acquired[u],
        mb,
        g,
    ) by {
        if u == w.t && passed && !init_poll && pre.barrier_phase_tma.dom().contains(key) {
            lemma_tma_acq_mono(pre.tma_acquired[w.t], pre.barrier_phase_tma[key], mb, g);
        }
    }
    if passed && !init_poll && pre.barrier_phase_tma.dom().contains(key) {
        assert forall|mb: int, g: nat|
            tma_has_acquired(pre.barrier_phase_tma[key], mb, g) implies tma_has_acquired(
            post.tma_acquired[w.t],
            mb,
            g,
        ) by {
            lemma_tma_acq_mono(pre.tma_acquired[w.t], pre.barrier_phase_tma[key], mb, g);
        }
    }
}

/// Isolated `pf_ring_bar_vis` preservation when barriers only change at `mb != epi_bar` and vclocks only grow.
pub proof fn lemma_pf_bar_vis_mono(
    rc: PfRingCtx,
    rs: PfRingState,
    rs2: PfRingState,
    pre: CtaState,
    post: CtaState,
    mb: int,
)
    requires
        pf_ring_ctx_ok(rc),
        cta_state_shapes(pre, rc.lay.num_threads as nat),
        pf_ring_bar_vis(rc, rs, pre),
        rs.slots.len() == rc.lay.stages as nat ==> rs2.slots.len() == rs.slots.len(),
        rs2.prev_end_vc == rs.prev_end_vc && rs2.epi_arrived == rs.epi_arrived,
        rc.lay.is_tma_epi() ==> mb != pf_epi_bar(&rc.l, rc.place, rc.lay),
        post.barriers.dom() == pre.barriers.dom(),
        forall|k: int|
            k != mb && pre.barriers.dom().contains(k) ==> post.barriers[k] == pre.barriers[k],
        post.barrier_init_owner == pre.barrier_init_owner && post.barrier_released
            == pre.barrier_released,
        post.barrier_release_clock == pre.barrier_release_clock && post.barrier_phase_vclock
            == pre.barrier_phase_vclock,
        post.vclock.len() == pre.vclock.len(),
        forall|u: int|
            0 <= u < pre.vclock.len() ==> (#[trigger] post.vclock[u]).len() == pre.vclock[u].len(),
        forall|u: int, j: int|
            0 <= u < pre.vclock.len() && 0 <= j < pre.vclock.len() ==> (
            #[trigger] post.vclock[u][j]) >= pre.vclock[u][j],
    ensures
        pf_ring_bar_vis(rc, rs2, post),
{
    reveal(pf_ring_bar_vis);
    let n = rc.lay.num_threads as nat;
    let stgs = rc.lay.stages as nat;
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

/// Isolated `pf_ring_full_bars` + `pf_ring_empty_bars` + `pf_ring_slot_tracking` for `wait_full`.
pub proof fn lemma_pf_wait_full_bars_track(
    rc: PfRingCtx,
    rs: PfRingState,
    rs2: PfRingState,
    pre: CtaState,
    post: CtaState,
    passed: bool,
)
    requires
        pf_ring_ctx_ok(rc),
        pf_ring_full_bars(rc, rs, pre),
        pf_ring_empty_bars(rc, rs, pre),
        pf_ring_slot_tracking(rc, rs, pre),
        rs.cons_k < pf_num_iters(rc.lay),
        ({
            let stgs = rc.lay.stages as nat;
            let si = rs.cons_k % stgs;
            let lap = rs.cons_k / stgs;
            let mb = pf_full_bar(&rc.l, rc.place, rc.lay, si);
            &&& stgs >= 2
            &&& rs.slots[si as int].lap == lap
            &&& rs2 == (if passed {
                PfRingState { cur_waited_full: true, ..rs }
            } else {
                rs
            })
            &&& (passed ==> pre.barriers[mb].generation == lap + 1 && post.barriers[mb] == (
            phase::Phase { observed: true, ..pre.barriers[mb] }))
            &&& (!passed ==> post.barriers[mb] == pre.barriers[mb])
            &&& (forall|k: int|
                k != mb && pre.barriers.dom().contains(k) ==> post.barriers[k] == pre.barriers[k])
            &&& post.pending_loads == pre.pending_loads
            &&& post.barrier_phase_vclock == pre.barrier_phase_vclock && post.barrier_phase_tma
                == pre.barrier_phase_tma
            &&& post.smem_tma_sync == pre.smem_tma_sync && post.smem_last_reads
                == pre.smem_last_reads
            &&& post.smem_last_write == pre.smem_last_write && post.smem_unpublished_generic
                == pre.smem_unpublished_generic
        }),
        forall|sj: nat|
            sj < rc.lay.stages as nat ==> pre.barriers.dom().contains(
                #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, sj),
            ) && pre.barriers.dom().contains(#[trigger] pf_empty_bar(&rc.l, rc.place, rc.lay, sj)),
    ensures
        pf_ring_full_bars(rc, rs2, post),
        pf_ring_empty_bars(rc, rs2, post),
        pf_ring_slot_tracking(rc, rs2, post),
        passed ==> pf_slot_done(rs.slots[(rs.cons_k % (rc.lay.stages as nat)) as int]),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    assert(pf_ring_full_bars(rc, rs2, post) && (passed ==> pf_slot_done(
        rs.slots[(rs.cons_k % (rc.lay.stages as nat)) as int],
    ))) by {
        reveal(pf_ring_full_bars);
    }
    assert(pf_ring_empty_bars(rc, rs2, post)) by {
        reveal(pf_ring_empty_bars);
    }
    assert(pf_ring_slot_tracking(rc, rs2, post)) by {
        reveal(pf_ring_slot_tracking);
    }
}

} // verus!
