//! Choose successful barrier observations for the earliest thread.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_progress_edges::*;
use super::prefetch_progress_order::*;
use super::prefetch_progress_single::*;
use super::prefetch_progress_state::*;
use super::prefetch_progress_stores::*;
use super::prefetch_progress_wait::*;
use super::prefetch_ring::*;
use super::prefetch_ring_init::*;
use super::prefetch_ring_sync::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_single::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_sync::*;
use super::prefetch_step_frame::*;
use super::prefetch_sym_file::*;
use crate::tiled::pipeline::cta_common::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::*;
use vstd::prelude::*;

verus! {

spec fn epi_wait(se: PfStepEnv, plan: &PrefetchPlan, t: int) -> PfWaitSite {
    PfWaitSite {
        t,
        addr: pf_epi_bar(&se.rc.l, se.rc.place, se.rc.lay),
        bit: 0,
        target: plan.flavor->WgmmaTmaEpi_epi_wait_target,
        parity: ParityOperand::Imm { val: 0 },
        pred: plan.flavor->WgmmaTmaEpi_epi_wait_pred,
    }
}

proof fn lemma_epi_wait_site(se: PfStepEnv, plan: &PrefetchPlan, t: int)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        plan.flavor is WgmmaTmaEpi,
    ensures
        ({
            let w = epi_wait(se, plan, t);
            let pc = plan.flavor->WgmmaTmaEpi_epi_wait_pc as int;
            &&& pf_wait_triple_ok(plan, se.lines, pc - 1, w.target, w.parity, w.pred)
            &&& pf_mbar_matches(
                plan.sym_at@[pc],
                w.target,
                plan.lay.epi_bar_region->Some_0,
                0,
                0,
                0,
            )
        }),
{
    reveal(pf_epi_valid);
}

proof fn lemma_epi_ready(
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
        plan.flavor is WgmmaTmaEpi,
        a.threads[t].pc == plan.flavor->WgmmaTmaEpi_epi_wait_pc,
    ensures
        ({
            let w = epi_wait(se, plan, t);
            &&& barrier_visible_to(a, t, w.addr)
            &&& a.barriers[w.addr].generation == 1
            &&& (a.consumer_cursor[t].dom().contains(w.addr) ==> a.consumer_cursor[t][w.addr] == 0)
        }),
{
    lemma_pf_stage_order(se, plan);
    lemma_min_pc(se, p, plan, g, a, t);
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    let ap = plan.flavor->WgmmaTmaEpi_epi_arrive_pc;
    let ar = pf_arrived(a, ap);
    assert forall|u: int| 0 <= u < 128 implies #[trigger] ar[u] by {
        assert(a.threads[u].pc > ap);
    }
    lemma_count_unarrived_all_true(ar, 128);
    lemma_pf_arrived_count(se, plan, g, a, t);
    assert(g.ring.epi_arrived == 128);
    reveal(pf_ring_bar_vis);
    reveal(pf_epi_tma_smem_inv);
}

proof fn lemma_epi_poll(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
) -> (b: CtaState)
    requires
        pf_reached(se, p, plan, g, a),
        pf_first(g, a, t, se.contexts.len()),
        plan.flavor is WgmmaTmaEpi,
        a.threads[t].pc == plan.flavor->WgmmaTmaEpi_epi_wait_pc,
    ensures
        pf_step(se, a, b),
        pf_thread(se, a, b, t),
        spec_current_p(b.threads[t], plan.flavor->WgmmaTmaEpi_epi_wait_pred) == Ok(true),
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_stage_order(se, plan);
    lemma_pf_epi_entry(se, p, plan, g, a, t);
    lemma_epi_ready(se, p, plan, g, a, t);
    lemma_epi_wait_site(se, plan, t);
    let w = epi_wait(se, plan, t);
    let th = a.threads[t];
    let inst = KernelInst::MbarrierWaitParity { target: w.target, parity: w.parity, pred: w.pred };
    lemma_pf_epi_target(se, plan, g, a, t, w.target);
    lemma_pf_sym_extract(se, plan, g, a, t);
    assert(w.pred.id < th.p.len()) by {
        reveal(PfSymFile::agrees);
    }
    lemma_pf_mbar_wait_core(se, a, w, 0, false, true);
    let b = mbar_wait_post(a, t, th, w.pred, w.addr, a.barriers[w.addr], 0, false, inst, true);
    assert(b.threads[t].p[w.pred.id as int] == Some(true));
    b
}

pub(super) proof fn lemma_next_thread(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
) -> (b: CtaState)
    requires
        pf_reached(se, p, plan, g, a),
        pf_first(g, a, t, se.contexts.len()),
        pf_local(plan, a.threads[t].pc),
        a.pending_loads.len() == 0,
        pf_at_bulk(plan, a.threads[t].pc) ==> a.pending_stores.len() == 0,
    ensures
        pf_step(se, a, b),
        pf_thread(se, a, b, t),
        !pf_retry(plan, b.threads[t]),
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    if plan.flavor is WgmmaTmaEpi {
        lemma_pf_stage_order(se, plan);
    }
    let pc = a.threads[t].pc;
    let b = if pc == plan.prod.wait_empty_pc || pc == plan.wait_full_pc {
        lemma_ring_poll(se, p, plan, g, a, t)
    } else if plan.flavor is WgmmaTmaEpi && pc == plan.flavor->WgmmaTmaEpi_epi_wait_pc {
        lemma_epi_poll(se, p, plan, g, a, t)
    } else {
        lemma_single(se, p, plan, g, a, t).0
    };
    lemma_thread_edge(se, p, plan, PfStepPair { pre: a, post: b }, t);
    b
}

} // verus!
