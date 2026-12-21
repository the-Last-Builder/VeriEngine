//! Loop branch histories bound progress without comparing ghost choices across prefixes.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_progress_edges::*;
use super::prefetch_progress_rank::*;
use super::prefetch_progress_single::*;
use super::prefetch_progress_state::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_mma::*;
use super::prefetch_step_pure::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::guards::*;
use vstd::prelude::*;

verus! {

spec fn scope(plan: &PrefetchPlan) -> CollectiveScope {
    if plan.flavor is WgmmaTmaEpi {
        CollectiveScope::Warpgroup
    } else {
        CollectiveScope::Warp
    }
}

proof fn lemma_loop_scope(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan)
    requires
        pf_program(se, p, plan),
    ensures
        branch_controls_scope(se.lines, plan.loop_br_pc as int, scope(plan)),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_compute_bounds(se, plan);
    let pc = pf_comp_bounds(plan).0 as nat;
    if let PrefetchFlavor::MmaScalarEpi { ld_sites, .. } = plan.flavor {
        assert(ld_sites@[0].pc == pc);
        assert(pf_is_mma_pc(plan, pc));
    }
    lemma_compute_site(se, plan, pc);
    let br = plan.loop_br_pc as int;
    assert(se.lines[br] is BranchIf && spec_find_label(
        se.lines,
        se.lines[br]->BranchIf_target_label,
    ) == Some(plan.loop_exit_pc as nat)) by {
        reveal(pf_loop_ctrl_valid);
    }
    assert(join(se.lines, br) >= plan.loop_exit_pc);
    assert(line_in_scope(se.lines[pc as int], scope(plan)));
}

proof fn lemma_visit_count(se: PfStepEnv, plan: &PrefetchPlan, sp: PfStepPair, t: int)
    requires
        cta_state_shapes(sp.pre, se.contexts.len()),
        0 <= t < se.contexts.len(),
        pf_thread(se, sp.pre, sp.post, t),
        branch_controls_scope(se.lines, plan.loop_br_pc as int, scope(plan)),
    ensures
        pf_visits(plan, sp.pre, t) <= pf_visits(plan, sp.post, t),
        sp.pre.threads[t].pc == plan.loop_br_pc ==> pf_visits(plan, sp.pre, t) < pf_visits(
            plan,
            sp.post,
            t,
        ),
        forall|u: int|
            0 <= u < se.contexts.len() && u != t ==> #[trigger] pf_visits(plan, sp.post, u)
                == pf_visits(plan, sp.pre, u),
{
    reveal(cta_step_single_thread);
    let pc = sp.pre.threads[t].pc;
    if se.lines[pc as int] is BranchIf {
        if branch_controls_scope(se.lines, pc as int, scope(plan)) {
            assert(pf_visits(plan, sp.post, t) == pf_visits(plan, sp.pre, t) + 1);
        }
    }
}

proof fn lemma_visits_left(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    a: CtaState,
    t: int,
)
    requires
        pf_ctrl_inv(se, plan, g, a),
        0 <= t < se.rc.lay.num_threads,
        se.rc.lay == plan.lay,
        a.threads[t].pc == plan.loop_br_pc,
        plan.loop_br_pc < plan.loop_exit_pc,
    ensures
        pf_visits(plan, a, t) <= pf_num_iters(plan.lay),
{
    reveal(pf_ctrl_inv);
    assert(g.th_iter[t] <= pf_num_iters(plan.lay));
}

pub(super) proof fn lemma_thread_drop(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    g: PrefetchGhost,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_reached(se, p, plan, g, sp.pre),
        pf_thread(se, sp.pre, sp.post, t),
        0 <= t < se.contexts.len(),
        pf_local(plan, sp.pre.threads[t].pc),
        !pf_retry(plan, sp.post.threads[t]),
    ensures
        pf_drop(plan, sp, se.contexts.len()),
{
    let a = sp.pre;
    let b = sp.post;
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_loop_scope(se, p, plan);
    lemma_visit_count(se, plan, sp, t);
    lemma_thread_edge(se, p, plan, sp, t);
    if a.threads[t].pc == plan.loop_br_pc {
        lemma_visits_left(se, plan, g, a, t);
    } else {
        lemma_edge_cost(se, p, plan, a.threads[t], b.threads[t]);
    }
    assert(pf_lower(pf_cost(plan, b, t), pf_cost(plan, a, t)));
    assert forall|u: int| 0 <= u < se.contexts.len() implies {
        let x = #[trigger] pf_cost(plan, b, u);
        let y = pf_cost(plan, a, u);
        pf_lower(x, y) || (u != t && x == y)
    } by {
        if t != u {
            assert(b.threads[u] == a.threads[u]);
            assert(pf_visits(plan, b, u) == pf_visits(plan, a, u));
        }
    }
    lemma_sum(plan, sp, se.contexts.len(), t);
}

pub(super) proof fn lemma_static_sum(plan: &PrefetchPlan, sp: PfStepPair, n: nat)
    requires
        sp.post.wg_branch_history == sp.pre.wg_branch_history,
        sp.post.warp_branch_history == sp.pre.warp_branch_history,
        forall|t: int|
            0 <= t < n ==> (#[trigger] sp.post.threads[t]).pc == sp.pre.threads[t].pc
                && sp.post.threads[t].p == sp.pre.threads[t].p,
    ensures
        pf_sum(plan, sp.pre, n) == pf_sum(plan, sp.post, n),
    decreases n,
{
    if n > 0 {
        lemma_static_sum(plan, sp, (n - 1) as nat);
        assert(sp.post.threads[n - 1].p == sp.pre.threads[n - 1].p);
        assert(pf_retry(plan, sp.post.threads[n - 1]) == pf_retry(plan, sp.pre.threads[n - 1]));
    }
}

} // verus!
