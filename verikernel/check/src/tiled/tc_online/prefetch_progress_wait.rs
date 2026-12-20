//! Readiness of the next producer and consumer polls after load completion.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_progress_order::*;
use super::prefetch_progress_state::*;
use super::prefetch_progress_terminal::*;
use super::prefetch_ring::*;
use super::prefetch_ring_arrive::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_pure::*;
use super::prefetch_step_ring_aux::*;
use super::prefetch_step_ring_wait::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_reuse(k: nat, s: nat)
    requires
        k > 0,
        s >= 2,
    ensures
        pf_cons_laps_done(k, s, (k + s - 1) as nat % s) == (k + s - 1) as nat / s,
{
    let prev = (k - 1) as nat;
    lemma_pf_done_c_prev(k, s);
    lemma_fundamental_div_mod(prev as int, s as int);
    assert(k + s - 1 == (prev / s + 1) * s + prev % s) by (nonlinear_arith)
        requires
            prev == k - 1,
            prev == s * (prev / s) + prev % s,
    ;
    lemma_fundamental_div_mod_converse(
        k + s - 1,
        s as int,
        (prev / s + 1) as int,
        (prev % s) as int,
    );
}

proof fn lemma_empty_ready(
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
        a.threads[t].pc == plan.prod.wait_empty_pc,
    ensures
        t == 0,
        pf_wait_at(se, plan, g, a, t).ready(a),
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_compute_bounds(se, plan);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_min_pc(se, p, plan, g, a, t);
    lemma_no_arrivals(se, plan, g, a);
    let k = g.ring.cons_k;
    let s = plan.lay.stages as nat;
    let next = pf_prod_k_next(plan, g, a);
    assert(t == 0 && next == k + s - 1) by {
        reveal(pf_ctrl_inv);
        assert(plan.prod.outer_br_pc < a.threads[t].pc < plan.prod.outer_join_pc);
        assert(g.th_iter[0] == k);
    }
    let i = next % s;
    lemma_mod_bound(next as int, s as int);
    if k == 0 {
        lemma_fundamental_div_mod_converse(next as int, s as int, 0, next as int);
    } else {
        lemma_reuse(k, s);
        reveal(pf_ring_empty_bars);
        assert(a.barriers[pf_empty_bar(&se.rc.l, se.rc.place, se.rc.lay, i)].generation == next
            / s);
    }
}

proof fn lemma_laps_positive(k: nat, next: nat, s: nat)
    requires
        s >= 2,
        k < next,
    ensures
        pf_cons_laps_done(next, s, k % s) > 0,
{
    lemma_mod_bound(k as int, s as int);
    lemma_fundamental_div_mod(next as int, s as int);
    if next / s == 0 {
        assert(next == next % s);
        lemma_fundamental_div_mod_converse(k as int, s as int, 0, k as int);
    }
}

proof fn lemma_full_ready(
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
        a.threads[t].pc == plan.wait_full_pc,
        a.pending_loads.len() == 0,
    ensures
        pf_wait_at(se, plan, g, a, t).ready(a),
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_compute_bounds(se, plan);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_min_pc(se, p, plan, g, a, t);
    lemma_pf_wait_full_slot_lap(se, p, plan, g, a, t);
    let k = g.ring.cons_k;
    let s = plan.lay.stages as nat;
    let i = k % s;
    let next = pf_prod_k_next(plan, g, a);
    let sl = g.ring.slots[i as int];
    lemma_mod_bound(k as int, s as int);
    assert(a.threads[0].pc >= plan.wait_full_pc && g.th_iter[0] == k);
    assert(k < next);
    lemma_laps_positive(k, next, s);
    assert(sl.active && sl.a_st >= 1 && sl.b_st >= 1 && sl.expect_done) by {
        reveal(pf_ctrl_inv);
    }
    reveal(pf_ring_full_bars);
    let mb = pf_full_bar(&se.rc.l, se.rc.place, se.rc.lay, i);
    assert(a.barriers[mb].generation == k / s + 1);
}

pub(super) proof fn lemma_ring_poll(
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
        a.pending_loads.len() == 0,
        a.threads[t].pc == plan.wait_full_pc || a.threads[t].pc == plan.prod.wait_empty_pc,
    ensures
        pf_thread(se, a, b, t),
        pf_step(se, a, b),
        a.threads[t].pc == plan.wait_full_pc ==> spec_current_p(b.threads[t], plan.wait_full_pred)
            == Ok(true),
        a.threads[t].pc == plan.prod.wait_empty_pc ==> spec_current_p(
            b.threads[t],
            plan.prod.wait_empty_pred,
        ) == Ok(true),
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    if a.threads[t].pc == plan.wait_full_pc {
        lemma_full_ready(se, p, plan, g, a, t);
    } else {
        lemma_empty_ready(se, p, plan, g, a, t);
    }
    let q = pf_wait_at(se, plan, g, a, t);
    lemma_pf_poll(se, p, plan, g, a, q).0
}

} // verus!
