//! A decreasing CTA step chosen by queue state, iteration and program counter.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_progress_group::*;
use super::prefetch_progress_history::*;
use super::prefetch_progress_order::*;
use super::prefetch_progress_poll::*;
use super::prefetch_progress_queues::*;
use super::prefetch_progress_rank::*;
use super::prefetch_progress_safe::*;
use super::prefetch_progress_single::*;
use super::prefetch_progress_state::*;
use super::prefetch_progress_stores::*;
use super::prefetch_progress_terminal::*;
use super::prefetch_progress_warp::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_barsync::*;
use super::prefetch_step_epi_st::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_mma::*;
use super::prefetch_step_pure::*;
use super::prefetch_step_wgmma::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_bar_move(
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
        a.threads[t].pc == plan.barsync_pc,
    ensures
        pf_step(se, a, b),
        pf_drop(plan, PfStepPair { pre: a, post: b }, se.contexts.len()),
{
    let n = se.contexts.len();
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_compute_bounds(se, plan);
    if plan.flavor is WgmmaTmaEpi {
        lemma_pf_stage_order(se, plan);
    }
    lemma_min_pc(se, p, plan, g, a, t);
    assert forall|u: int| 0 <= u < n implies (#[trigger] a.threads[u]).pc == plan.barsync_pc by {
        assert(a.threads[u].pc <= plan.barsync_pc);
    }
    let (h, b) = lemma_pf_phase0_barsync(se, p, plan, g, a);
    let sp = PfStepPair { pre: a, post: b };
    assert(pf_moves(sp, 0, n as int)) by {
        assert forall|u: int| 0 <= u < n implies (#[trigger] b.threads[u]).pc == a.threads[u].pc
            + 1 by {
            assert(a.threads[u].pc == plan.barsync_pc);
        }
    }
    lemma_move_drop(se, p, plan, sp, 0, n as int);
    b
}

proof fn lemma_compute_move(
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
        pf_is_mma_pc(plan, a.threads[t].pc) || pf_is_wgmma_pc(plan, a.threads[t].pc),
    ensures
        pf_step(se, a, b),
        pf_drop(plan, PfStepPair { pre: a, post: b }, se.contexts.len()),
{
    let pc = a.threads[t].pc;
    let n = se.contexts.len();
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_compute_site(se, plan, pc);
    lemma_compute_converges(se, p, plan, g, a, t);
    assert(a.threads[0].pc == pc);
    let b = lemma_compute_step(se, p, plan, g, a);
    let sp = PfStepPair { pre: a, post: b };
    if plan.flavor is WgmmaTmaEpi {
        lemma_pf_stage_order(se, plan);
        lemma_group_move(se, sp, pc);
    } else {
        assert(cta_state_shapes(b, n)) by {
            reveal(cta_step);
        }
        lemma_mma_frame(se, sp, pc);
    }
    lemma_move_drop(se, p, plan, sp, 0, n as int);
    b
}

proof fn lemma_matrix_move(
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
        pf_is_epi_st_pc(plan, a.threads[t].pc),
    ensures
        pf_step(se, a, b),
        pf_drop(plan, PfStepPair { pre: a, post: b }, se.contexts.len()),
{
    let w = t / 32;
    let pc = a.threads[t].pc;
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_stage_order(se, plan);
    let sites = pf_st_sites(plan);
    let i = choose|i: int| 0 <= i < sites.len() && (#[trigger] sites[i]).pc == pc;
    assert(plan.loop_exit_pc < sites[i].pc < plan.flavor->WgmmaTmaEpi_epi_fence_pc);
    lemma_matrix_converges(se, p, plan, g, a, t);
    let b = lemma_matrix_step(se, p, plan, g, a, w);
    let sp = PfStepPair { pre: a, post: b };
    assert(cta_state_shapes(b, se.contexts.len())) by {
        reveal(cta_step);
    }
    lemma_matrix_frame(se, p, plan, g, sp, w);
    assert forall|u: int| 32 * w <= u < 32 * w + 32 implies (#[trigger] a.threads[u]).pc == pc by {
        assert(a.threads[32 * w + (u - 32 * w)].pc == pc);
    }
    lemma_move_drop(se, p, plan, sp, 32 * w, 32 * w + 32);
    b
}

/// Finish outstanding input transfers first. At the bulk wait, snapshot and
/// retire stores in queue order. All other choices advance at least one thread.
pub(super) proof fn lemma_schedule(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
) -> (b: CtaState)
    requires
        pf_reached(se, p, plan, g, a),
        !cta_terminal(se.lines, a),
    ensures
        pf_step(se, a, b),
        pf_drop(plan, PfStepPair { pre: a, post: b }, se.contexts.len()) || (pf_sum(
            plan,
            b,
            se.contexts.len(),
        ) == pf_sum(plan, a, se.contexts.len()) && (b.pending_loads.len() < a.pending_loads.len()
            || (b.pending_loads.len() == a.pending_loads.len() && pf_store_work(b) < pf_store_work(
            a,
        )))),
{
    if a.pending_loads.len() > 0 {
        lemma_finish_load(se, p, plan, g, a)
    } else {
        lemma_pc_bounds(se, p, plan, g, a);
        let n = se.contexts.len();
        assert(n <= g.th_iter.len()) by {
            reveal(pf_ctrl_inv);
        }
        let t = lemma_first(g, a, n);
        let pc = a.threads[t].pc;
        if pc == plan.ret_pc {
            lemma_return(se, p, plan, g, a, t);
            a
        } else if pc == plan.barsync_pc {
            lemma_bar_move(se, p, plan, g, a, t)
        } else if pf_is_mma_pc(plan, pc) || pf_is_wgmma_pc(plan, pc) {
            lemma_compute_move(se, p, plan, g, a, t)
        } else if pf_is_epi_st_pc(plan, pc) {
            lemma_matrix_move(se, p, plan, g, a, t)
        } else if pf_at_bulk(plan, pc) && a.pending_stores.len() > 0 {
            lemma_bulk_site(se, p, plan, g, a, t);
            lemma_finish_store(se, p, plan, g, a)
        } else {
            let b = lemma_next_thread(se, p, plan, g, a, t);
            lemma_thread_drop(se, p, plan, g, PfStepPair { pre: a, post: b }, t);
            b
        }
    }
}

} // verus!
