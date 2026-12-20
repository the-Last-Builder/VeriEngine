//! Pre-`BarSync` initialization invariant (`pf_init_bar_inv`), `MbarrierInit`,
//! `FenceMbarrierInitReleaseCluster`, and `BarSync` establishment of `pf_ring_inv`.
use super::prefetch_layout::*;
use super::prefetch_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::placement;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Bundled static CTA execution environment (keeps every `proof fn` `<= 6` args).
pub ghost struct PfStepEnv {
    pub rc: PfRingCtx,
    pub svc: AsyncService,
    pub c: int,
    pub lines: Seq<FlatPtxLine>,
    pub contexts: Seq<ThreadContext>,
}

/// Static well-formedness of `PfStepEnv`.
pub open spec fn pf_step_env_ok(se: PfStepEnv) -> bool {
    &&& pf_ring_ctx_ok(se.rc)
    &&& se.contexts.len() == se.rc.lay.num_threads as nat
    &&& se.contexts[0] == se.rc.ctx0
    &&& (forall|t: int|
        0 <= t < se.contexts.len() ==> {
            let ct = #[trigger] se.contexts[t];
            &&& ct.coords.cta_x == se.rc.ctx0.coords.cta_x
            &&& ct.coords.cta_y == se.rc.ctx0.coords.cta_y
            &&& ct.coords.cta_z == 0
            &&& ct.coords.tid_x == t as nat
            &&& ct.coords.tid_y == 0 && ct.coords.tid_z == 0
            &&& ct.coords.lane_id == (t % 32) as nat
            &&& ct.params_u32 == se.rc.ctx0.params_u32
            &&& ct.params_u64 == se.rc.ctx0.params_u64
            &&& ct.target_arch == se.rc.l.target_arch
        })
}

/// Helper: prove `pf_slots_pending_total` of initial `pf_ring_init_state` is `0`.
proof fn lemma_pf_init_slots_zero(slots: Seq<PfSlot>)
    requires
        forall|i: int| 0 <= i < slots.len() ==> !slots[i].active,
    ensures
        pf_slots_pending_total(slots) == 0,
    decreases slots.len(),
{
    if slots.len() > 0 {
        lemma_pf_init_slots_zero(slots.drop_last());
    }
}

/// Helper: pairwise non-overlap of any two distinct ring/epi barrier addresses.
pub proof fn lemma_pf_bar_addrs_disjoint(rc: PfRingCtx, a1: int, a2: int)
    requires
        pf_ring_ctx_ok(rc),
        (exists|si: nat|
            si < rc.lay.stages as nat && (a1 == pf_full_bar(&rc.l, rc.place, rc.lay, si) || a1
                == pf_empty_bar(&rc.l, rc.place, rc.lay, si))) || (rc.lay.is_tma_epi() && a1
            == pf_epi_bar(&rc.l, rc.place, rc.lay)),
        (exists|si: nat|
            si < rc.lay.stages as nat && (a2 == pf_full_bar(&rc.l, rc.place, rc.lay, si) || a2
                == pf_empty_bar(&rc.l, rc.place, rc.lay, si))) || (rc.lay.is_tma_epi() && a2
            == pf_epi_bar(&rc.l, rc.place, rc.lay)),
        a1 != a2,
    ensures
        !spans_overlap(a1, 8, a2, 8),
{
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
}

/// Leader thread-0 `MbarrierInit` step (both existence & exact post-state).
pub proof fn lemma_pf_step_mbar_init(
    se: PfStepEnv,
    pre: CtaState,
    target: MbarTarget,
    addr: int,
    expected: u32,
) -> (post: CtaState)
    requires
        pf_step_env_ok(se),
        cta_state_shapes(pre, se.contexts.len()),
        pre.threads[0].pc < se.lines.len(),
        se.lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit { target, expected_arrivals: expected },
        }),
        0 < expected <= 1048575,
        resolve_mbar_target(&se.rc.l, se.rc.place, pre.threads[0], target) == Some(addr),
        (exists|si: nat|
            si < se.rc.lay.stages as nat && (addr == pf_full_bar(
                &se.rc.l,
                se.rc.place,
                se.rc.lay,
                si,
            ) || addr == pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, si))) || (
        se.rc.lay.is_tma_epi() && addr == pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay)),
        !pre.barriers.dom().contains(addr),
        forall|mb: int| #[trigger]
            pre.barriers.dom().contains(mb) ==> (exists|si: nat|
                si < se.rc.lay.stages as nat && (mb == pf_full_bar(
                    &se.rc.l,
                    se.rc.place,
                    se.rc.lay,
                    si,
                ) || mb == pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, si))) || (
            se.rc.lay.is_tma_epi() && mb == pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay)),
        pre.smem == Map::<int, int>::empty(),
        pre.pending_loads.len() == 0 && pre.pending_stores.len() == 0 && pre.pending_wgmmas.len()
            == 0,
    ensures
        cta_state_shapes(post, se.contexts.len()),
        cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
            0,
        ),
        cta_step(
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
        ),
        forall|p2: CtaState| #[trigger]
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
            ) ==> p2 == post,
        post.threads[0] == spec_with_pc(pre.threads[0], pre.threads[0].pc + 1),
        post.barriers == pre.barriers.insert(addr, phase::start(addr, expected as nat)),
        post.barrier_init_owner == pre.barrier_init_owner.insert(addr, 0nat),
        post.barrier_released == pre.barrier_released.insert(addr, false),
        post.barrier_release_clock == pre.barrier_release_clock,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.barrier_phase_vclock == pre.barrier_phase_vclock
            && post.barrier_phase_tma == pre.barrier_phase_tma && post.events == pre.events
            && post.vclock == pre.vclock && post.tma_acquired == pre.tma_acquired && post.ideal_regs
            == pre.ideal_regs && post.packed_regs == pre.packed_regs && post.global_ideal
            == pre.global_ideal && post.bar_epoch == pre.bar_epoch && post.consumer_cursor
            == pre.consumer_cursor && post.block_branch_history == pre.block_branch_history
            && post.warp_branch_history == pre.warp_branch_history && post.wg_branch_history
            == pre.wg_branch_history && post.next_bulk_group == pre.next_bulk_group
            && post.pending_loads == pre.pending_loads && post.pending_stores == pre.pending_stores
            && post.pending_wgmmas == pre.pending_wgmmas,
        forall|u: int| 1 <= u < se.contexts.len() ==> post.threads[u] == pre.threads[u],
{
    reveal(PrefetchLayout::valid);
    reveal(cta_step_single_thread);
    reveal(cta_step);
    assert(0 < se.contexts.len());
    assert forall|mb: int| #[trigger] pre.barriers.dom().contains(mb) implies !spans_overlap(
        mb,
        8,
        addr,
        8,
    ) by {
        lemma_pf_bar_addrs_disjoint(se.rc, mb, addr);
    }
    let th = pre.threads[0];
    let inst = KernelInst::MbarrierInit { target, expected_arrivals: expected };
    assert(wgmma_reg_hazard_free(pre.pending_wgmmas, 0, inst));
    assert(!(spec_step(se.lines, se.contexts[0], th) is Next));
    let post = CtaState {
        threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
        barriers: pre.barriers.insert(addr, phase::start(addr, expected as nat)),
        barrier_init_owner: pre.barrier_init_owner.insert(addr, 0nat),
        barrier_released: pre.barrier_released.insert(addr, false),
        wgmma_unfenced_r: mark_unfenced_r(pre.wgmma_unfenced_r, 0, inst),
        ..pre
    };
    assert(cta_state_shapes(post, se.contexts.len()));
    assert(pre.events.update(0, pre.events[0]) =~= pre.events);
    post
}

/// Leader thread-0 `FenceMbarrierInitReleaseCluster` step (existence + determinism).
pub proof fn lemma_pf_step_init_fence(se: PfStepEnv, pre: CtaState) -> (post: CtaState)
    requires
        pf_step_env_ok(se),
        cta_state_shapes(pre, se.contexts.len()),
        pre.threads[0].pc < se.lines.len(),
        se.lines[pre.threads[0].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::FenceMbarrierInitReleaseCluster,
        }),
        pre.pending_loads.len() == 0 && pre.pending_stores.len() == 0 && pre.pending_wgmmas.len()
            == 0,
    ensures
        cta_state_shapes(post, se.contexts.len()),
        cta_step_single_thread(
            &se.rc.s,
            &se.rc.l,
            &se.rc.inp,
            se.rc.place,
            se.lines,
            se.contexts,
            pre,
            post,
            0,
        ),
        cta_step(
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
        ),
        forall|p2: CtaState| #[trigger]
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
            ) ==> p2 == post,
        post.threads[0] == spec_with_pc(pre.threads[0], pre.threads[0].pc + 1),
        post.vclock[0][0] == pre.vclock[0][0] + 1,
        forall|mb: int| #[trigger]
            pre.barriers.dom().contains(mb) && pre.barrier_init_owner.dom().contains(mb)
                && pre.barrier_init_owner[mb] == 0 && (!pre.barrier_released.dom().contains(mb)
                || !pre.barrier_released[mb]) ==> post.barrier_released.dom().contains(mb)
                && post.barrier_released[mb] && post.barrier_release_clock.dom().contains(mb)
                && post.barrier_release_clock[mb] <= post.vclock[0][0],
        post.barriers == pre.barriers && post.barrier_init_owner == pre.barrier_init_owner,
        post.smem == pre.smem && post.smem_ideal == pre.smem_ideal && post.smem_last_write
            == pre.smem_last_write && post.smem_last_reads == pre.smem_last_reads
            && post.smem_tma_sync == pre.smem_tma_sync && post.smem_unpublished_generic
            == pre.smem_unpublished_generic && post.barrier_phase_vclock == pre.barrier_phase_vclock
            && post.barrier_phase_tma == pre.barrier_phase_tma && post.events == pre.events
            && post.tma_acquired == pre.tma_acquired && post.ideal_regs == pre.ideal_regs
            && post.packed_regs == pre.packed_regs && post.global_ideal == pre.global_ideal
            && post.bar_epoch == pre.bar_epoch && post.consumer_cursor == pre.consumer_cursor
            && post.block_branch_history == pre.block_branch_history && post.warp_branch_history
            == pre.warp_branch_history && post.wg_branch_history == pre.wg_branch_history
            && post.next_bulk_group == pre.next_bulk_group && post.pending_loads
            == pre.pending_loads && post.pending_stores == pre.pending_stores && post.pending_wgmmas
            == pre.pending_wgmmas,
        forall|u: int| 1 <= u < se.contexts.len() ==> post.threads[u] == pre.threads[u],
{
    reveal(PrefetchLayout::valid);
    reveal(cta_step_single_thread);
    reveal(cta_step);
    assert(0 < se.contexts.len());
    let th = pre.threads[0];
    assert(wgmma_reg_hazard_free(
        pre.pending_wgmmas,
        0,
        KernelInst::FenceMbarrierInitReleaseCluster,
    ));
    assert(!(spec_step(se.lines, se.contexts[0], th) is Next));
    let clk = pre.vclock[0][0] + 1;
    let post = CtaState {
        threads: pre.threads.update(0, spec_with_pc(th, th.pc + 1)),
        barrier_released: next_barrier_released(pre, 0),
        barrier_release_clock: next_barrier_release_clock(pre, 0, clk),
        vclock: pre.vclock.update(0, vclock_tick(pre.vclock[0], 0)),
        ..pre
    };
    assert(cta_state_shapes(post, se.contexts.len()));
    assert(pre.events.update(0, pre.events[0]) =~= pre.events);
    post
}

/// `BarSync` after `FenceMbarrierInitReleaseCluster` establishes `pf_ring_inv(rc, pf_ring_init_state(lay), post)`.
pub proof fn lemma_pf_barsync_establishes_ring(se: PfStepEnv, pre: CtaState, pc: nat) -> (post:
    CtaState)
    requires
        pf_step_env_ok(se),
        cta_state_shapes(pre, se.contexts.len()),
        pc < se.lines.len(),
        se.lines[pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync }),
        forall|t: int|
            0 <= t < se.contexts.len() ==> (#[trigger] pre.threads[t]).pc == pc && pre.bar_epoch[t]
                == pre.bar_epoch[0] && pre.block_branch_history[t] == pre.block_branch_history[0],
        pre.smem == Map::<int, int>::empty(),
        pre.smem_last_write == Map::<int, (nat, nat)>::empty(),
        pre.smem_last_reads == Map::<int, Map<nat, nat>>::empty(),
        pre.smem_tma_sync == Map::<int, (int, nat)>::empty(),
        pre.smem_unpublished_generic == Map::<int, nat>::empty(),
        pre.barrier_phase_vclock == Map::<(int, nat), Seq<nat>>::empty(),
        pre.pending_loads.len() == 0 && pre.pending_stores.len() == 0 && pre.pending_wgmmas.len()
            == 0,
        forall|addr: int| #[trigger]
            pre.barriers.dom().contains(addr) <==> (exists|si: nat|
                si < se.rc.lay.stages as nat && (addr == pf_full_bar(
                    &se.rc.l,
                    se.rc.place,
                    se.rc.lay,
                    si,
                ) || addr == pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, si))) || (
            se.rc.lay.is_tma_epi() && addr == pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay)),
        forall|si: nat|
            si < se.rc.lay.stages as nat ==> {
                let mf = #[trigger] pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, si);
                let me = pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, si);
                &&& pre.barriers[mf] == phase::start(mf, 1)
                &&& pre.barriers[me] == phase::start(me, se.rc.lay.num_threads as nat)
                &&& pre.barrier_init_owner.dom().contains(mf) && pre.barrier_init_owner[mf] == 0
                &&& pre.barrier_init_owner.dom().contains(me) && pre.barrier_init_owner[me] == 0
                &&& pre.barrier_released.dom().contains(mf) && pre.barrier_released[mf]
                &&& pre.barrier_released.dom().contains(me) && pre.barrier_released[me]
                &&& pre.barrier_release_clock.dom().contains(mf)
                &&& pre.barrier_release_clock[mf] <= pre.vclock[0][0]
                &&& pre.barrier_release_clock.dom().contains(me)
                &&& pre.barrier_release_clock[me] <= pre.vclock[0][0]
            },
        se.rc.lay.is_tma_epi() ==> {
            let eb = pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay);
            &&& pre.barriers[eb] == phase::start(eb, se.rc.lay.num_threads as nat)
            &&& pre.barrier_init_owner.dom().contains(eb) && pre.barrier_init_owner[eb] == 0
            &&& pre.barrier_released.dom().contains(eb) && pre.barrier_released[eb]
            &&& pre.barrier_release_clock.dom().contains(eb)
            &&& pre.barrier_release_clock[eb] <= pre.vclock[0][0]
        },
    ensures
        cta_step(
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
        ),
        pf_ring_inv(se.rc, pf_ring_init_state(se.rc.lay), post),
        forall|t: int|
            0 <= t < se.contexts.len() ==> post.threads[t] == spec_with_pc(pre.threads[t], pc + 1),
        post == (CtaState {
            threads: Seq::new(se.contexts.len(), |t: int| spec_with_pc(pre.threads[t], pc + 1)),
            vclock: Seq::new(
                se.contexts.len(),
                |t: int|
                    vclock_tick(
                        vclock_join_range(
                            pre.vclock,
                            0,
                            se.contexts.len() as int,
                            se.contexts.len(),
                        ),
                        t,
                    ),
            ),
            tma_acquired: Seq::new(
                se.contexts.len(),
                |_: int| tma_acq_join_range(pre.tma_acquired, 0, se.contexts.len() as int),
            ),
            bar_epoch: Seq::new(se.contexts.len(), |t: int| pre.bar_epoch[t] + 1),
            ..pre
        }),
        post.events == pre.events && post.ideal_regs == pre.ideal_regs && post.global_ideal
            == pre.global_ideal,
{
    reveal(PrefetchLayout::valid);
    reveal(cta_step);
    let rc = se.rc;
    let n = se.contexts.len();
    let rs = pf_ring_init_state(rc.lay);
    let merged_vc = vclock_join_range(pre.vclock, 0, n as int, n);
    let merged_acq = tma_acq_join_range(pre.tma_acquired, 0, n as int);
    crate::tiled::pipeline::cta_wf::lemma_vclock_join_ge_wf(pre.vclock, 0, n as int, n, 0, 0);
    let post = CtaState {
        threads: Seq::new(n, |t: int| spec_with_pc(pre.threads[t], pc + 1)),
        vclock: Seq::new(n, |t: int| vclock_tick(merged_vc, t)),
        tma_acquired: Seq::new(n, |_: int| merged_acq),
        bar_epoch: Seq::new(n, |t: int| pre.bar_epoch[t] + 1),
        ..pre
    };
    assert(cta_state_shapes(post, n));
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    assert(pf_ring_bar_vis(rc, rs, post)) by {
        reveal(pf_ring_bar_vis);
        assert forall|t: int, si: nat|
            0 <= t < n && si < rc.lay.stages as nat implies barrier_visible_to(
            post,
            t,
            pf_full_bar(&rc.l, rc.place, rc.lay, si),
        ) && barrier_visible_to(post, t, pf_empty_bar(&rc.l, rc.place, rc.lay, si)) by {
            assert(post.vclock[t][0] >= merged_vc[0] && merged_vc[0] >= pre.vclock[0][0]);
            let mf = pf_full_bar(&rc.l, rc.place, rc.lay, si);
            let me = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
            assert(post.barriers.dom().contains(mf) && post.barriers.dom().contains(me));
        }
        if rc.lay.is_tma_epi() {
            let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
            assert forall|t: int| 0 <= t < n implies #[trigger] barrier_visible_to(post, t, eb) by {
                assert(post.vclock[t][0] >= merged_vc[0] && merged_vc[0] >= pre.vclock[0][0]);
            }
        }
    }
    assert(pf_ring_full_bars(rc, rs, post)) by {
        reveal(pf_ring_full_bars);
    }
    assert(pf_ring_empty_bars(rc, rs, post)) by {
        reveal(pf_ring_empty_bars);
    }
    assert(pf_ring_slots_tiles(rc, rs, post)) by {
        reveal(pf_ring_slots_tiles);
        lemma_pf_init_slots_zero(rs.slots);
    }
    assert(pf_ring_slot_tracking(rc, rs, post)) by {
        reveal(pf_ring_slot_tracking);
    }
    post
}

} // verus!
