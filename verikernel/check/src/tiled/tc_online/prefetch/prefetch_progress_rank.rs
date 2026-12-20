//! A lexicographic bound on remaining loop tests and instruction steps.
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_progress_edges::*;
use super::prefetch_progress_state::*;
use super::prefetch_progress_warp::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_frame::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_visits(plan: &PrefetchPlan, a: CtaState, t: int) -> nat {
    if plan.flavor is WgmmaTmaEpi {
        a.wg_branch_history[t].len()
    } else {
        a.warp_branch_history[t].len()
    }
}

/// Order each interval starting just after the loop test and ending at the next test.
/// A previously failed poll still owes a branch to the retry label.
pub(super) open spec fn remaining(plan: &PrefetchPlan, th: ThreadState) -> nat {
    if pf_retry(plan, th) {
        2 * (plan.ret_pc as nat) + 2
    } else if th.pc <= plan.loop_br_pc {
        (plan.loop_br_pc - th.pc) as nat
    } else {
        (plan.ret_pc + 1 + plan.loop_br_pc - th.pc) as nat
    }
}

pub(super) open spec fn pf_cost(plan: &PrefetchPlan, a: CtaState, t: int) -> (nat, nat) {
    let n = pf_num_iters(plan.lay) + 1;
    let v = pf_visits(plan, a, t);
    (
        if v < n {
            (n - v) as nat
        } else {
            0nat
        },
        remaining(plan, a.threads[t]),
    )
}

pub(super) open spec fn pf_lower(x: (nat, nat), y: (nat, nat)) -> bool {
    x.0 < y.0 || (x.0 == y.0 && x.1 < y.1)
}

pub(super) open spec fn pf_sum(plan: &PrefetchPlan, a: CtaState, k: nat) -> (nat, nat)
    decreases k,
{
    if k == 0 {
        (0nat, 0nat)
    } else {
        let r = pf_sum(plan, a, (k - 1) as nat);
        let c = pf_cost(plan, a, k - 1);
        (r.0 + c.0, r.1 + c.1)
    }
}

pub(super) open spec fn pf_drop(plan: &PrefetchPlan, sp: PfStepPair, n: nat) -> bool {
    pf_lower(pf_sum(plan, sp.post, n), pf_sum(plan, sp.pre, n))
}

pub(super) proof fn lemma_sum(plan: &PrefetchPlan, sp: PfStepPair, k: nat, t: int)
    requires
        0 <= t,
        forall|u: int|
            0 <= u < k ==> {
                let x = #[trigger] pf_cost(plan, sp.post, u);
                let y = pf_cost(plan, sp.pre, u);
                pf_lower(x, y) || (u != t && x == y)
            },
    ensures
        pf_drop(plan, sp, k) || (k <= t && pf_sum(plan, sp.post, k) == pf_sum(plan, sp.pre, k)),
    decreases k,
{
    if k > 0 {
        lemma_sum(plan, sp, (k - 1) as nat, t);
        let x = pf_cost(plan, sp.post, k - 1);
        let y = pf_cost(plan, sp.pre, k - 1);
        assert(pf_lower(x, y) || (k - 1 != t && x == y));
    }
}

pub(super) proof fn lemma_move_drop(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    sp: PfStepPair,
    lo: int,
    hi: int,
)
    requires
        pf_program(se, p, plan),
        0 <= lo < hi <= se.contexts.len(),
        sp.pre.threads.len() == se.contexts.len(),
        pf_moves(sp, lo, hi),
        forall|t: int|
            lo <= t < hi ==> {
                let pc = (#[trigger] sp.pre.threads[t]).pc;
                &&& pc < plan.ret_pc && pc != plan.loop_br_pc
                &&& pc != plan.wait_full_pc && pc != plan.prod.wait_empty_pc
                &&& (plan.flavor is WgmmaTmaEpi ==> pc != plan.flavor->WgmmaTmaEpi_epi_wait_pc)
            },
    ensures
        pf_drop(plan, sp, se.contexts.len()),
{
    let a = sp.pre;
    let b = sp.post;
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    assert forall|t: int| 0 <= t < se.contexts.len() implies {
        let x = #[trigger] pf_cost(plan, b, t);
        let y = pf_cost(plan, a, t);
        pf_lower(x, y) || (t != lo && x == y)
    } by {
        if lo <= t < hi {
            assert(b.threads[t].pc == a.threads[t].pc + 1);
            assert(!pf_retry(plan, b.threads[t]));
        } else {
            assert(b.threads[t] == a.threads[t]);
        }
    }
    lemma_sum(plan, sp, se.contexts.len(), lo);
}

pub(super) proof fn lemma_edge_cost(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    th: ThreadState,
    next: ThreadState,
)
    requires
        pf_program(se, p, plan),
        th.pc < plan.ret_pc,
        th.pc != plan.loop_br_pc,
        pf_edge(plan, th, next.pc),
        !pf_retry(plan, next),
    ensures
        remaining(plan, next) < remaining(plan, th),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    if plan.flavor is WgmmaTmaEpi {
        lemma_pf_stage_order(se, plan);
    }
}

} // verus!
