//! Phase 0 -> Phase 1 `BarSync` transition (`lemma_pf_phase0_barsync`)
//! establishing `pf_ring_inv` and preserving all 5 `pf_cta_inv` parts.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
pub use super::prefetch_step_barsync_aux::*;
use super::prefetch_step_frame::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::prelude::*;

verus! {

/// Helper: `pf_pro_done_before(slots, pc0) == 0` when all prologue slots have `expect_pc >= pc0`.
pub proof fn lemma_pf_pro_done_zero(slots: Seq<PfProSlot>, pc0: nat)
    requires
        forall|k: int| 0 <= k < slots.len() ==> (#[trigger] slots[k]).expect_pc >= pc0,
    ensures
        pf_pro_done_before(slots, pc0) == 0nat,
    decreases slots.len(),
{
    if slots.len() > 0 {
        let prev = slots.drop_last();
        assert forall|k: int| 0 <= k < prev.len() implies (#[trigger] prev[k]).expect_pc >= pc0 by {
            assert(prev[k] == slots[k]);
        }
        lemma_pf_pro_done_zero(prev, pc0);
        assert(slots.last() == slots[slots.len() - 1]);
    }
}

/// Project the site bounds and coverage before choosing individual barriers.
proof fn lemma_pf_barsync_init_sites_all(se: PfStepEnv, plan: &PrefetchPlan)
    requires
        pf_init_valid(plan, &se.rc.l, se.lines),
        se.rc.lay == plan.lay,
    ensures
        plan.init_fence_pc < plan.barsync_pc,
        forall|i: int|
            0 <= i < plan.init_sites@.len() ==> {
                let it = #[trigger] plan.init_sites@[i];
                &&& it.pc < plan.init_fence_pc
                &&& (it.is_epi ==> se.rc.lay.is_tma_epi())
                &&& (!it.is_epi ==> it.slot < se.rc.lay.stages)
            },
        forall|si: u32|
            si < se.rc.lay.stages ==> #[trigger] pf_init_slot_present(plan.init_sites@, true, si)
                && pf_init_slot_present(plan.init_sites@, false, si),
        se.rc.lay.is_tma_epi() ==> exists|i: int|
            0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).is_epi,
{
    reveal(pf_init_valid);
}

/// Isolated barrier-readiness projection for `lemma_pf_phase0_barsync` (only reveals `pf_ctrl_inv`).
proof fn lemma_pf_barsync_barriers_ready(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
)
    requires
        pf_init_valid(plan, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_ctrl_inv(se, plan, g, pre),
        g.phase == 0 && pre.threads.len() == se.contexts.len() && se.contexts.len() > 0,
        pre.threads[0].pc == plan.barsync_pc,
    ensures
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
{
    hide(pf_full_bar);
    hide(pf_empty_bar);
    lemma_pf_barsync_init_sites_all(se, plan);
    let rc = se.rc;
    let stgs = rc.lay.stages as nat;
    reveal(pf_ctrl_inv);
    assert forall|si: nat| si < stgs implies {
        let mf = #[trigger] pf_full_bar(&rc.l, rc.place, rc.lay, si);
        let me = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
        &&& pre.barriers.dom().contains(mf) && pre.barriers.dom().contains(me)
        &&& pre.barriers[mf] == phase::start(mf, 1)
        &&& pre.barriers[me] == phase::start(me, rc.lay.num_threads as nat)
        &&& pre.barrier_init_owner.dom().contains(mf) && pre.barrier_init_owner[mf] == 0
        &&& pre.barrier_init_owner.dom().contains(me) && pre.barrier_init_owner[me] == 0
        &&& pre.barrier_released.dom().contains(mf) && pre.barrier_released[mf]
        &&& pre.barrier_released.dom().contains(me) && pre.barrier_released[me]
        &&& pre.barrier_release_clock.dom().contains(mf) && pre.barrier_release_clock[mf]
            <= pre.vclock[0][0]
        &&& pre.barrier_release_clock.dom().contains(me) && pre.barrier_release_clock[me]
            <= pre.vclock[0][0]
    } by {
        let mf = pf_full_bar(&rc.l, rc.place, rc.lay, si);
        let me = pf_empty_bar(&rc.l, rc.place, rc.lay, si);
        assert(si as u32 == si);
        assert(pf_init_slot_present(plan.init_sites@, true, si as u32));
        assert(pf_init_slot_present(plan.init_sites@, false, si as u32));
        let i_f = choose|i: int|
            0 <= i < plan.init_sites@.len() && !(#[trigger] plan.init_sites@[i]).is_epi
                && plan.init_sites@[i].is_full && plan.init_sites@[i].slot == si as u32;
        let i_e = choose|i: int|
            0 <= i < plan.init_sites@.len() && !(#[trigger] plan.init_sites@[i]).is_epi
                && !plan.init_sites@[i].is_full && plan.init_sites@[i].slot == si as u32;
        assert(plan.init_sites@[i_f].pc < pre.threads[0].pc && pf_init_site_addr(
            rc,
            plan.init_sites@[i_f],
        ) == mf);
        assert(plan.init_sites@[i_e].pc < pre.threads[0].pc && pf_init_site_addr(
            rc,
            plan.init_sites@[i_e],
        ) == me);
    }
    if rc.lay.is_tma_epi() {
        let eb = pf_epi_bar(&rc.l, rc.place, rc.lay);
        let i = choose|i: int|
            0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).is_epi;
        assert(plan.init_sites@[i].pc < pre.threads[0].pc && pf_init_site_addr(
            rc,
            plan.init_sites@[i],
        ) == eb);
        assert(pre.barriers.dom().contains(eb));
    }
    assert forall|addr: int| #[trigger]
        pre.barriers.dom().contains(addr) <==> (exists|si: nat|
            si < stgs && (addr == pf_full_bar(&rc.l, rc.place, rc.lay, si) || addr == pf_empty_bar(
                &rc.l,
                rc.place,
                rc.lay,
                si,
            ))) || (rc.lay.is_tma_epi() && addr == pf_epi_bar(&rc.l, rc.place, rc.lay)) by {
        if pre.barriers.dom().contains(addr) {
            let i = choose|i: int|
                0 <= i < plan.init_sites@.len() && (#[trigger] plan.init_sites@[i]).pc
                    < pre.threads[0].pc && addr == pf_init_site_addr(rc, plan.init_sites@[i]);
            let it = plan.init_sites@[i];
            if !it.is_epi {
                assert(it.slot < stgs);
                assert(addr == pf_full_bar(&rc.l, rc.place, rc.lay, it.slot as nat) || addr
                    == pf_empty_bar(&rc.l, rc.place, rc.lay, it.slot as nat));
            }
        } else if exists|si: nat|
            si < stgs && (addr == pf_full_bar(&rc.l, rc.place, rc.lay, si) || addr == pf_empty_bar(
                &rc.l,
                rc.place,
                rc.lay,
                si,
            )) {
            let si = choose|si: nat|
                si < stgs && (addr == pf_full_bar(&rc.l, rc.place, rc.lay, si) || addr
                    == pf_empty_bar(&rc.l, rc.place, rc.lay, si));
            assert(pre.barriers.dom().contains(pf_full_bar(&rc.l, rc.place, rc.lay, si)));
        }
    }
}

/// Phase 0 `BarSync` transition into Phase 1 (`g2.phase == 1`, `pf_ring_inv` established).
pub proof fn lemma_pf_phase0_barsync(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
) -> (res: (PrefetchGhost, CtaState))
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 0 && pre.threads.len() == se.contexts.len(),
        forall|t: int|
            0 <= t < se.contexts.len() ==> (#[trigger] pre.threads[t]).pc == plan.barsync_pc,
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
            res.1,
        ),
        res.1 == (CtaState {
            threads: Seq::new(
                se.contexts.len(),
                |t: int| spec_with_pc(pre.threads[t], (plan.barsync_pc + 1) as nat),
            ),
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
        pf_cta_inv(se, plan, res.0, res.1),
        res.0.phase == 1,
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let rc = se.rc;
    assert(rc.lay.num_threads > 0 && rc.lay.stages >= 2 && (rc.lay.is_tma_epi()
        ==> rc.lay.num_threads == 128 && 1 <= rc.lay.n_blks <= 4) && (!rc.lay.is_tma_epi()
        ==> rc.lay.num_threads == 32)) by {
        reveal(PrefetchLayout::valid);
    }
    assert((plan.flavor is WgmmaTmaEpi) == rc.lay.is_tma_epi()) by {
        reveal(PrefetchPlan::geo_valid);
    }
    assert(cta_state_shapes(pre, se.contexts.len()) && cta_threads_well_formed(pre) && g.ring.cons_k
        == 0 && pre.smem == Map::<int, int>::empty() && pre.smem_last_write == Map::<
        int,
        (nat, nat),
    >::empty() && pre.smem_last_reads == Map::<int, Map<nat, nat>>::empty() && pre.smem_tma_sync
        == Map::<int, (int, nat)>::empty() && pre.smem_unpublished_generic == Map::<
        int,
        nat,
    >::empty() && pre.barrier_phase_vclock == Map::<(int, nat), Seq<nat>>::empty()
        && pre.pending_loads.len() == 0 && pre.pending_stores.len() == 0 && pre.pending_wgmmas.len()
        == 0) by {
        reveal(pf_ctrl_inv);
    }
    assert forall|t: int| 0 <= t < se.contexts.len() implies pre.bar_epoch[t] == 0
        && pre.consumer_cursor[t] == Map::<int, nat>::empty() && pre.block_branch_history[t]
        == Seq::<(nat, bool)>::empty() by {
        reveal(pf_ctrl_inv);
        assert(pre.threads[t].pc == plan.barsync_pc);
    }
    assert(se.lines[plan.barsync_pc as int] == (FlatPtxLine::Inst { inst: KernelInst::BarSync })
        && pf_sym_subsumes(
        plan.sym_at@[plan.barsync_pc as int],
        plan.sym_at@[plan.barsync_pc as int + 1],
    )) by {
        reveal(pf_init_valid);
    }
    lemma_pf_barsync_barriers_ready(se, plan, g, pre);
    let post = lemma_pf_barsync_establishes_ring(se, pre, plan.barsync_pc as nat);
    assert(cta_state_shapes(post, se.contexts.len())) by {
        let n = se.contexts.len();
        lemma_vclock_join_ge_wf(pre.vclock, 0, n as int, n, 0, 0);
        assert(vclock_join_range(pre.vclock, 0, n as int, n).len() == n);
    }
    lemma_cta_step_preserves_well_formed(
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
    );
    let g2 = PrefetchGhost { phase: 1nat, ring: pf_ring_init_state(rc.lay), ..g };
    let gp = PfGhostPair { g, g2 };
    let sp = PfStepPair { pre, post };
    assert(pf_pro_done_before(plan.pro_slots@, (plan.barsync_pc + 1) as nat) == 0nat
        && plan.pro_slots@.len() == (rc.lay.stages - 1) as nat && (forall|k: int|
        0 <= k < plan.pro_slots@.len() ==> plan.barsync_pc + 1 < (
        #[trigger] plan.pro_slots@[k]).a_pc && plan.pro_slots@[k].a_pc < plan.pro_slots@[k].b_pc
            && plan.pro_slots@[k].b_pc < plan.pro_slots@[k].expect_pc)) by {
        assert(plan.pro_slots@.len() == (rc.lay.stages - 1) as nat && plan.barsync_pc
            < plan.pro_br_pc && (forall|k: int|
            0 <= k < plan.pro_slots@.len() ==> plan.pro_br_pc < (#[trigger] plan.pro_slots@[k]).a_pc
                && plan.pro_slots@[k].a_pc < plan.pro_slots@[k].b_pc && plan.pro_slots@[k].b_pc
                < plan.pro_slots@[k].expect_pc)) by {
            reveal(pf_pro_valid);
        }
        lemma_pf_pro_done_zero(plan.pro_slots@, (plan.barsync_pc + 1) as nat);
    }
    assert(pf_comp_bounds(plan).0 >= plan.wait_full_pc + 2) by {
        reveal(pf_compute_valid);
        if let PrefetchFlavor::MmaScalarEpi { ld_sites, .. } = plan.flavor {
            assert(ld_sites@[0].pc >= plan.wait_full_pc + 2);
        }
    }
    assert(pf_ctrl_inv(se, plan, g2, post)) by {
        reveal(pf_ctrl_inv);
        let n = rc.lay.num_threads as nat;
        assert(pf_loop_hist(plan.loop_br_pc as nat, 0, false, false) =~= Seq::<
            (nat, bool),
        >::empty());
        assert forall|t: int| 0 <= t < n implies {
            let th = #[trigger] post.threads[t];
            &&& g2.th_iter[t] == 0 && th.pc == plan.barsync_pc + 1
            &&& post.block_branch_history[t] == Seq::<(nat, bool)>::empty()
            &&& post.warp_branch_history[t] == Seq::<(nat, bool)>::empty()
            &&& post.wg_branch_history[t] == Seq::<(nat, bool)>::empty()
            &&& !g2.th_wf_passed[t] && !g2.th_ew_passed[t]
            &&& post.consumer_cursor[t] == Map::<int, nat>::empty()
        } by {
            assert(pre.threads[t].pc == plan.barsync_pc);
        }
        assert forall|t: int, a: int|
            0 <= t < n && (forall|r: int, c: int|
                0 <= r < rc.lay.tile_m && 0 <= c < rc.lay.tile_n ==> {
                    let ga = #[trigger] pf_out_cell_addr(
                        rc,
                        (rc.ctx0.coords.cta_y as int) * (rc.lay.tile_m as int) + r,
                        (rc.ctx0.coords.cta_x as int) * (rc.lay.tile_n as int) + c,
                    );
                    a != ga && a != ga + 1
                }) implies (#[trigger] post.threads[t].mem.get(a)) == rc.mem.get(a) by {
            assert(post.threads[t].mem == pre.threads[t].mem);
        }
        assert(pf_prod_k_next(plan, g2, post) == 0nat);
        let stgs = rc.lay.stages as nat;
        assert(0nat / stgs == 0nat && 0nat % stgs == 0nat);
        assert forall|si: nat| si < stgs implies #[trigger] pf_cons_laps_done(0, stgs, si) == 0
            && g2.ring.slots[si as int].lap == 0 by {}
        assert(pf_slots_match_pc0(plan, g2, post));
    }
    lemma_pf_sym_frame_subsumes(se, plan, gp, sp);
    lemma_pf_barsync_acc_epi_ok(se, plan, gp, sp);
    lemma_pf_events_frame(se, plan, gp, sp);
    (g2, post)
}

} // verus!
