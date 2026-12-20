//! Ring instruction dispatch and postconditions for the prologue and loop producers.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_ring::*;
use super::prefetch_ring_expect::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_tma::*;
use super::prefetch_step_ctrl_aux::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_phase0::*;
use super::prefetch_step_ring_aux::*;
use super::prefetch_step_ring_control::*;
use super::prefetch_step_ring_frame::*;
use super::prefetch_step_ring_issue::*;
use super::prefetch_step_ring_wait::*;
use crate::tiled::pipeline::cta_wf::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// The plan checks the symbolic tags. At a load we also need the register
/// indices in range and the unused scalar epilogue counters at their initial value.
pub open spec fn pf_load_input(
    se: PfStepEnv,
    p: &KernelProgram,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
) -> bool {
    let line = se.lines[pre.threads[t].pc as int];
    &&& pf_load_regs_ok(p, line)
    &&& ((line matches FlatPtxLine::Inst { inst: KernelInst::TmaLoadG2S { .. } })
        && se.rc.lay.is_tma_epi() && pre.pending_loads.len() == 0 ==> forall|u: int|
        0 <= u < se.contexts.len() ==> #[trigger] g.scalar_stored[u] == 0)
}

/// Frame a load or arrival directly from the single-thread semantics.
pub(super) proof fn lemma_pf_issue_frame(
    se: PfStepEnv,
    gp: PfGhostPair,
    sp: PfStepPair,
    t: int,
    mb: int,
)
    requires
        pf_step_env_ok(se),
        pf_single_step(se, sp.pre, sp.post, t),
        cta_state_shapes(sp.pre, se.contexts.len()),
        cta_threads_well_formed(sp.pre),
        0 <= t < se.contexts.len(),
        sp.pre.threads[t].pc < se.lines.len(),
        gp.g2 == (PrefetchGhost { ring: gp.g2.ring, ..gp.g }),
        gp.g2.ring.cons_k == gp.g.ring.cons_k && gp.g2.ring.epi_arrived == gp.g.ring.epi_arrived,
        se.rc.lay.is_tma_epi() ==> mb != pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay),
        ({
            let th = sp.pre.threads[t];
            let key = pf_prev_key(se.rc, gp.g.ring);
            match se.lines[th.pc as int] {
                FlatPtxLine::Inst { inst: KernelInst::TmaLoadG2S { .. } } => true,
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierArriveExpectTx { target, .. },
                } => resolve_mbar_target(&se.rc.l, se.rc.place, th, target) == Some(mb) && mb
                    != key.0,
                FlatPtxLine::Inst {
                    inst: KernelInst::MbarrierArrive { target },
                } => resolve_mbar_target(&se.rc.l, se.rc.place, th, target) == Some(mb) && (
                    mb,
                    sp.pre.barriers[mb].generation,
                ) == key,
                _ => false,
            }
        }),
        pf_ring_bar_vis(se.rc, gp.g.ring, sp.pre),
    ensures
        pf_ring_data_frame(se, gp, sp, t),
        pf_ring_history(sp),
        cta_threads_well_formed(sp.post),
        sp.post.consumer_cursor == sp.pre.consumer_cursor,
        sp.post.threads[t] == spec_with_pc(sp.pre.threads[t], sp.pre.threads[t].pc + 1),
        ({
            let key = pf_prev_key(se.rc, gp.g.ring);
            let inst = se.lines[sp.pre.threads[t].pc as int]->Inst_inst;
            &&& (!(inst is TmaLoadG2S) ==> sp.post.pending_loads == sp.pre.pending_loads)
            &&& if inst is MbarrierArrive {
                pf_arrival_clock(se.rc, gp.g.ring, sp, t)
            } else {
                sp.post.barrier_phase_vclock.get(key) == sp.pre.barrier_phase_vclock.get(key)
            }
        }),
{
    let key = pf_prev_key(se.rc, gp.g.ring);
    assert(sp.pre.barrier_phase_vclock.dom().contains(key)
        ==> sp.pre.barrier_phase_vclock[key].len() == se.contexts.len()) by {
        reveal(pf_ring_bar_vis);
    }
    assert(se.contexts.len() == 32 || se.contexts.len() == 128) by {
        reveal(PrefetchLayout::valid);
    }
    reveal(cta_step_single_thread);
    assert(!(spec_step(se.lines, se.contexts[t], sp.pre.threads[t]) is Next));
    assert forall|u: int| 0 <= u < sp.post.threads.len() implies #[trigger] spec_state_well_formed(
        sp.post.threads[u],
    ) by {
        assert(spec_state_well_formed(sp.pre.threads[u]));
    }
}

/// Before the producer issues a tile, no thread can have exited the loop.
proof fn lemma_pf_before_issue(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
)
    requires
        pf_ring_input(se, p, plan, g, pre, 0),
        pre.threads[0].pc < plan.wait_full_lbl_pc,
    ensures
        pre.pending_stores.len() == 0,
        forall|blk: int| 0 <= blk < se.rc.lay.n_blks ==> !g.epi_store_retired[blk],
        !se.rc.lay.is_tma_epi() ==> forall|u: int|
            0 <= u < se.contexts.len() ==> g.scalar_stored[u] == 0,
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_ring_entry(se, p, plan, g, pre, 0);
    assert((plan.flavor is WgmmaTmaEpi) == se.rc.lay.is_tma_epi() && (!se.rc.lay.is_tma_epi()
        ==> se.rc.lay.n_blks == 0 && se.contexts.len() == 32)) by {
        reveal(PrefetchPlan::geo_valid);
        reveal(PrefetchLayout::valid);
    }
    let exit = plan.loop_exit_pc as nat;
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi { epi_store_sites, .. } => {
            assert(forall|i: int|
                0 <= i < epi_store_sites@.len() ==> (#[trigger] epi_store_sites@[i]).pc > exit) by {
                reveal(pf_epi_valid);
            }
            lemma_pf_tma_before_zero_le(epi_store_sites@, pre.threads[0].pc, exit);
            reveal(pf_epi_tma_stores_inv);
            if pre.pending_stores.len() > 0 {
                assert(pre.pending_stores[0].issuer == 0);
            }
        },
        PrefetchFlavor::MmaScalarEpi { store_sites, .. } => {
            assert(forall|i: int|
                0 <= i < store_sites@.len() ==> (#[trigger] store_sites@[i]).pc > exit) by {
                reveal(pf_epi_valid);
            }
            reveal(pf_epi_scalar_inv);
            assert forall|u: int| 0 <= u < se.contexts.len() implies #[trigger] g.scalar_stored[u]
                == 0 by {
                assert(pre.threads[u].pc < exit) by {
                    reveal(pf_ctrl_inv);
                }
                lemma_pf_scalar_before_zero_le(store_sites@, pre.threads[u].pc, exit);
            }
        },
    }
}

/// One of the two loads starts, or the producer publishes the transaction size.
spec fn pf_issued_slot(sl: PfSlot, ps: PfProSlot, pc: nat) -> PfSlot {
    if pc == ps.expect_pc {
        PfSlot { expect_done: true, ..sl }
    } else if pc == ps.b_pc {
        PfSlot { b_st: 1, ..sl }
    } else {
        PfSlot { active: true, a_st: 1, ..sl }
    }
}

proof fn lemma_pf_issued_slots(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    gp: PfGhostPair,
    sp: PfStepPair,
    slot: Option<int>,
)
    requires
        pf_ring_input(se, p, plan, gp.g, sp.pre, 0),
        pf_issue_pc(plan, sp.pre.threads[0].pc, slot),
        sp.post.threads[0].pc == sp.pre.threads[0].pc + 1,
        gp.g2.th_iter == gp.g.th_iter,
        ({
            let pc = sp.pre.threads[0].pc;
            let k = pf_prod_k_next(plan, gp.g, sp.pre);
            let si = k % (se.rc.lay.stages as nat);
            let ps = pf_issue_slot(plan, slot, si);
            let slots = gp.g.ring.slots;
            gp.g2.ring.slots == slots.update(si as int, pf_issued_slot(slots[si as int], ps, pc))
        }),
    ensures
        pf_slots_match_pc0(plan, gp.g2, sp.post),
        forall|i: nat|
            i < se.rc.lay.stages ==> (#[trigger] gp.g2.ring.slots[i as int]).lap
                == gp.g.ring.slots[i as int].lap,
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_ring_entry(se, p, plan, gp.g, sp.pre, 0);
    lemma_pf_issue_index(se, p, plan, gp.g, sp.pre, slot);
    let pc = sp.pre.threads[0].pc;
    let stgs = se.rc.lay.stages as nat;
    let k = pf_prod_k_next(plan, gp.g, sp.pre);
    let si = k % stgs;
    let ps = pf_issue_slot(plan, slot, si);
    let next = pf_prod_k_next(plan, gp.g2, sp.post);
    if pc == ps.expect_pc {
        assert(next == k + 1);
        assert forall|j: nat| j < stgs implies #[trigger] pf_cons_laps_done(next, stgs, j)
            == pf_cons_laps_done(k, stgs, j) + if j == si {
            1nat
        } else {
            0nat
        } by {
            lemma_pf_cons_laps_done_step(k, stgs, j);
        }
        if slot is Some && next < stgs - 1 {
            assert(plan.pro_slots@[next as int].a_pc > pc);
        }
    } else {
        assert(next == k);
    }
    if slot is Some {
        assert forall|j: nat| j < stgs implies #[trigger] pf_cons_laps_done(k, stgs, j) == if j
            < k {
            1nat
        } else {
            0nat
        } by {}
    }
}

proof fn lemma_pf_issue(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    slot: Option<int>,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_ring_input(se, p, plan, g, pre, 0),
        pf_issue_pc(plan, pre.threads[0].pc, slot),
        pf_load_input(se, p, g, pre, 0),
    ensures
        pf_single_step(se, pre, res.0, 0),
        pf_cta_inv(se, plan, res.1, res.0),
{
    let rc = se.rc;
    let stages = rc.lay.stages as nat;
    let pc = pre.threads[0].pc;
    let k = pf_prod_k_next(plan, g, pre);
    let si = k % stages;
    let ps = pf_issue_slot(plan, slot, si);
    let sl = g.ring.slots[si as int];
    let mb = pf_full_bar(&rc.l, rc.place, rc.lay, si);
    lemma_pf_plan_pc_order(plan, &rc.s, p, &rc.l, se.lines);
    lemma_pf_ring_entry(se, p, plan, g, pre, 0);
    lemma_pf_issue_index(se, p, plan, g, pre, slot);
    lemma_pf_issue_operands(se, p, plan, g, pre, slot);
    lemma_pf_before_issue(se, p, plan, g, pre);
    assert(sl.lap == k / stages && sl.waited_empty && !sl.expect_done);
    let (post, ring) = if pc == ps.expect_pc {
        lemma_pf_step_expect_tx(se, g.ring, pre, ps.mbar, si)
    } else {
        let site = pf_load_site(rc.lay, ps, si, pc == ps.b_pc);
        lemma_fundamental_div_mod(k as int, stages as int);
        assert(sl.lap * stages + si == k) by (nonlinear_arith)
            requires
                k == stages * sl.lap + si,
        ;
        lemma_pf_step_tma_load(se, g.ring, pre, site)
    };
    let g2 = PrefetchGhost { ring, ..g };
    let gp = PfGhostPair { g, g2 };
    let sp = PfStepPair { pre, post };
    lemma_pf_regions_disjoint(&rc.s, &rc.l, &rc.cs, rc.place, rc.lay);
    lemma_pf_issue_frame(se, gp, sp, 0, mb);
    lemma_pf_issued_slots(se, p, plan, gp, sp, slot);
    assert(pf_ring_progress(se, plan, gp, sp, 0)) by {
        reveal(pf_ctrl_inv);
    }
    lemma_pf_ring_control(se, p, plan, gp, sp, 0);
    lemma_pf_sym_frame_subsumes(se, plan, gp, sp);
    assert(post.pending_loads.len() > 0 ==> forall|u: int|
        0 <= u < se.contexts.len() ==> g.scalar_stored[u] == 0) by {
        if pre.pending_loads.len() > 0 {
            reveal(pf_events_inv);
        }
    }
    lemma_pf_ring_frame_acc_epi_ev(se, p, plan, gp, sp, 0);
    (post, g2)
}

/// Every possible outcome of this instruction has an invariant witness.
pub open spec fn pf_ring_successor(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    pre: CtaState,
    t: int,
    post: CtaState,
    g2: PrefetchGhost,
) -> bool {
    let rc = se.rc;
    &&& cta_step_single_thread(&rc.s, &rc.l, &rc.inp, rc.place, se.lines, se.contexts, pre, post, t)
    &&& cta_step(&rc.s, &rc.l, &rc.inp, se.svc, se.c, rc.place, se.lines, se.contexts, pre, post)
    &&& pf_cta_inv(se, plan, g2, post)
    &&& (forall|p2: CtaState| #[trigger]
        cta_step_single_thread(&rc.s, &rc.l, &rc.inp, rc.place, se.lines, se.contexts, pre, p2, t)
            ==> exists|other: PrefetchGhost| pf_cta_inv(se, plan, other, p2))
}

/// Poll the empty barrier for the producer on thread zero.
pub proof fn lemma_pf_step_prod_wait_empty(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
) -> (res: (CtaState, PrefetchGhost, bool))
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 1 && pre.threads[0].pc == plan.prod.wait_empty_pc,
    ensures
        ({
            let (post, g2, ready) = res;
            let k_next = pf_prod_k_next(plan, g, pre);
            let stgs = se.rc.lay.stages as nat;
            let si = k_next % stgs;
            let plap = k_next / stgs;
            let mb = pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, si);
            &&& ready == (plap == 0 || pre.barriers[mb].generation == plap)
            &&& pf_ring_successor(se, plan, pre, 0, post, g2)
            &&& (spec_current_p(post.threads[0], plan.prod.wait_empty_pred) == Ok(ready))
        }),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    assert(se.contexts.len() > 0 && se.rc.lay.stages >= 2) by {
        reveal(PrefetchLayout::valid);
    }
    lemma_pf_poll(se, p, plan, g, pre, pf_wait_at(se, plan, g, pre, 0))
}

/// Poll the full barrier for the consuming thread.
pub proof fn lemma_pf_step_wait_full(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
) -> (res: (CtaState, PrefetchGhost, bool))
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 1 && 0 <= t < se.contexts.len() && pre.threads[t].pc == plan.wait_full_pc,
    ensures
        ({
            let (post, g2, ready) = res;
            let stgs = se.rc.lay.stages as nat;
            let si = g.ring.cons_k % stgs;
            let lap = g.ring.cons_k / stgs;
            let mb = pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, si);
            &&& ready == (pre.barriers[mb].generation == lap + 1)
            &&& pf_ring_successor(se, plan, pre, t, post, g2)
            &&& g2.th_wf_passed[t] == ready
        }),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    assert(se.contexts.len() > 0 && se.rc.lay.stages >= 2) by {
        reveal(PrefetchLayout::valid);
    }
    lemma_pf_poll(se, p, plan, g, pre, pf_wait_at(se, plan, g, pre, t))
}

/// Unified dispatcher for all Phase-1 ring operations (`pro_slots`, `prod.*`, `wait_full`, `arrive_empty`).
pub proof fn lemma_pf_phase1_ring_step(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    pre: CtaState,
    t: int,
) -> (res: (CtaState, PrefetchGhost))
    requires
        pf_step_env_ok(se),
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        se.rc.lay == plan.lay && se.rc.cs == plan.cs,
        pf_cta_inv(se, plan, g, pre),
        g.phase == 1 && 0 <= t < se.contexts.len(),
        pf_is_phase1_ring_pc(plan, pre.threads[t].pc),
        pf_load_input(se, p, g, pre, t),
    ensures
        pf_ring_successor(se, plan, pre, t, res.0, res.1),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_ring_entry(se, p, plan, g, pre, t);
    let pc = pre.threads[t].pc;
    let pr = plan.prod;
    if pc == plan.wait_full_pc {
        let (post, g2, _) = lemma_pf_step_wait_full(se, p, plan, g, pre, t);
        (post, g2)
    } else if pc == plan.arrive_empty_pc {
        lemma_pf_step_arrive_empty_cta(se, p, plan, g, pre, t)
    } else if pc == pr.wait_empty_pc {
        let (post, g2, _) = lemma_pf_step_prod_wait_empty(se, p, plan, g, pre);
        (post, g2)
    } else if pc == pr.a_pc || pc == pr.b_pc || pc == pr.expect_pc {
        lemma_pf_issue(se, p, plan, g, pre, None)
    } else {
        let i = choose|i: int|
            0 <= i < plan.pro_slots@.len() && ((#[trigger] plan.pro_slots@[i]).a_pc == pc
                || plan.pro_slots@[i].b_pc == pc || plan.pro_slots@[i].expect_pc == pc);
        lemma_pf_issue(se, p, plan, g, pre, Some(i))
    }
}

} // verus!
