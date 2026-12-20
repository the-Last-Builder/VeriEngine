//! Barrier quiescence and queue exhaustion at the return instruction.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_progress_order::*;
use super::prefetch_progress_state::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_stores::*;
use crate::tiled::pipeline::cta_common::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_no_arrivals(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
)
    requires
        pf_ctrl_inv(se, plan, g, a),
        g.phase == 1,
        forall|u: int|
            0 <= u < se.rc.lay.num_threads ==> (#[trigger] g.th_iter[u]) == g.ring.cons_k,
    ensures
        g.ring.rem_arrive == 0,
{
    let n = se.rc.lay.num_threads as nat;
    let v = Seq::new(n, |u: int| !pf_th_needs_arrive(plan, g, a, u));
    lemma_count_unarrived_all_true(v, n);
    reveal(pf_ctrl_inv);
}

proof fn lemma_quiet_slot(se: PfStepEnv, plan: &PrefetchPlan, g: PrefetchGhost, a: CtaState, i: nat)
    requires
        pf_ring_inv(se.rc, g.ring, a),
        pf_slots_match_pc0(plan, g, a),
        plan.lay == se.rc.lay,
        plan.loop_hdr_pc < plan.loop_exit_pc <= a.threads[0].pc,
        g.ring.cons_k == pf_num_iters(plan.lay),
        g.ring.rem_arrive == 0,
        i < plan.lay.stages,
    ensures
        ({
            let f = a.barriers[pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, i)];
            let e = a.barriers[pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, i)];
            &&& f.debt == 0 && f.pending == f.expected
            &&& e.debt == 0 && e.pending == e.expected
        }),
{
    reveal(pf_ring_empty_bars);
    reveal(pf_ring_full_bars);
    let sl = g.ring.slots[i as int];
    assert(pf_prod_k_next(plan, g, a) == g.ring.cons_k);
    if sl.active {
        assert(sl.lap < pf_cons_laps_done(g.ring.cons_k, plan.lay.stages as nat, i));
        assert(pf_slot_done(sl));
    }
}

proof fn lemma_quiet_bars(se: PfStepEnv, plan: &PrefetchPlan, g: PrefetchGhost, a: CtaState)
    requires
        pf_ring_inv(se.rc, g.ring, a),
        pf_slots_match_pc0(plan, g, a),
        plan.lay == se.rc.lay,
        plan.loop_hdr_pc < plan.loop_exit_pc <= a.threads[0].pc,
        g.ring.cons_k == pf_num_iters(plan.lay),
        g.ring.rem_arrive == 0,
        se.rc.lay.is_tma_epi() ==> g.ring.epi_arrived == se.rc.lay.num_threads,
    ensures
        forall|x: int| #[trigger]
            a.barriers.dom().contains(x) ==> a.barriers[x].debt == 0 && a.barriers[x].pending
                == a.barriers[x].expected,
{
    let rc = se.rc;
    reveal(pf_ring_bar_vis);
    assert forall|x: int| #[trigger] a.barriers.dom().contains(x) implies a.barriers[x].debt == 0
        && a.barriers[x].pending == a.barriers[x].expected by {
        if !(rc.lay.is_tma_epi() && x == pf_epi_bar(&rc.l, rc.place, rc.lay)) {
            let i = choose|i: nat|
                i < rc.lay.stages && (x == pf_full_bar(&rc.l, rc.place, rc.lay, i) || x
                    == pf_empty_bar(&rc.l, rc.place, rc.lay, i));
            lemma_quiet_slot(se, plan, g, a, i);
        }
    }
}

pub(super) proof fn lemma_return(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
)
    requires
        pf_reached(se, p, plan, g, a),
        pf_first(g, a, t, se.contexts.len()),
        a.threads[t].pc == plan.ret_pc,
    ensures
        cta_terminal(se.lines, a),
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_min_pc(se, p, plan, g, a, t);
    assert(a.threads[0].pc == plan.ret_pc);
    lemma_pf_epi_entry(se, p, plan, g, a, 0);
    lemma_no_arrivals(se, plan, g, a);
    if plan.flavor is WgmmaTmaEpi {
        lemma_pf_stage_order(se, plan);
        lemma_pf_stores(se, plan, g, a);
        let ap = plan.flavor->WgmmaTmaEpi_epi_arrive_pc;
        let ar = Seq::new(128, |u: int| a.threads[u].pc > ap);
        assert forall|u: int| 0 <= u < 128 implies #[trigger] ar[u] by {
            assert(a.threads[u].pc == plan.ret_pc);
        }
        lemma_count_unarrived_all_true(ar, 128);
        assert(g.ring.epi_arrived == 128) by {
            reveal(pf_epi_tma_smem_inv);
        }
    } else {
        assert(a.pending_stores.len() == 0) by {
            reveal(pf_epi_scalar_inv);
        }
    }
    assert(pf_slots_match_pc0(plan, g, a)) by {
        reveal(pf_ctrl_inv);
    }
    lemma_quiet_bars(se, plan, g, a);
    assert forall|u: int| 0 <= u < a.threads.len() implies {
        let pc = (#[trigger] a.threads[u]).pc;
        pc < se.lines.len() && se.lines[pc as int] is Ret
    } by {
        assert(a.threads[u].pc == plan.ret_pc);
    }
}

} // verus!
