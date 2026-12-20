//! The earliest dynamic instruction determines the next canonical step.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_progress_state::*;
use super::prefetch_progress_warp::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_st::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_mma::*;
use super::prefetch_step_mma_sites::*;
use super::prefetch_step_pure::*;
use super::prefetch_step_wgmma::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn before(g: PrefetchGhost, a: CtaState, t: int, u: int) -> bool {
    g.th_iter[t] < g.th_iter[u] || (g.th_iter[t] == g.th_iter[u] && a.threads[t].pc
        <= a.threads[u].pc)
}

pub(super) open spec fn pf_first(g: PrefetchGhost, a: CtaState, t: int, n: nat) -> bool {
    &&& 0 <= t < n
    &&& forall|u: int| 0 <= u < n ==> #[trigger] before(g, a, t, u)
}

pub(super) proof fn lemma_first(g: PrefetchGhost, a: CtaState, n: nat) -> (t: int)
    requires
        0 < n <= a.threads.len(),
        n <= g.th_iter.len(),
    ensures
        pf_first(g, a, t, n),
    decreases n,
{
    let i = n - 1;
    if n == 1 {
        0int
    } else {
        let j = lemma_first(g, a, i as nat);
        if before(g, a, j, i) {
            j
        } else {
            assert forall|u: int| 0 <= u < n implies #[trigger] before(g, a, i, u) by {
                if u < i {
                    assert(before(g, a, j, u));
                }
            }
            i
        }
    }
}

pub(super) proof fn lemma_min_pc(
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
        a.threads[t].pc <= pf_comp_bounds(plan).1 || a.threads[t].pc >= plan.loop_exit_pc,
    ensures
        forall|u: int|
            0 <= u < se.contexts.len() ==> (#[trigger] a.threads[u]).pc >= a.threads[t].pc,
        plan.loop_hdr_pc <= a.threads[t].pc ==> forall|u: int|
            0 <= u < se.contexts.len() ==> (#[trigger] g.th_iter[u]) == g.ring.cons_k,
{
    let pc = a.threads[t].pc;
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    lemma_pf_compute_bounds(se, plan);
    reveal(pf_ctrl_inv);
    assert forall|u: int| 0 <= u < se.contexts.len() implies (#[trigger] a.threads[u]).pc >= pc by {
        assert(before(g, a, t, u));
        assert(a.threads[u].pc <= plan.ret_pc);
    }
    if plan.loop_hdr_pc <= pc {
        assert forall|u: int| 0 <= u < se.contexts.len() implies (#[trigger] g.th_iter[u])
            == g.ring.cons_k by {
            assert(a.threads[u].pc >= pc);
            assert(before(g, a, t, u));
        }
    }
}

proof fn lemma_segment_at(plan: &PrefetchPlan, pc: nat, x: nat, y: nat)
    requires
        pf_is_mma_pc(plan, pc) || pf_is_wgmma_pc(plan, pc),
        pf_same_comp_segment(plan, pc, y),
        pf_same_comp_segment(plan, x, y),
    ensures
        x <= pc,
{
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi { issue_pcs, .. } => {
            if exists|i: int| 0 <= i < 4 && (#[trigger] issue_pcs@[i]) == pc {
                let i = choose|i: int| 0 <= i < 4 && (#[trigger] issue_pcs@[i]) == pc;
                assert((x > issue_pcs@[i]) == (y > issue_pcs@[i]));
            }
        },
        PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, .. } => {
            if exists|i: int| 0 <= i < 16 && (#[trigger] ld_sites@[i]).pc == pc {
                let i = choose|i: int| 0 <= i < 16 && (#[trigger] ld_sites@[i]).pc == pc;
                assert((x > ld_sites@[i].pc) == (y > ld_sites@[i].pc));
            } else {
                let i = choose|i: int| 0 <= i < 32 && (#[trigger] mma_sites@[i]).pc == pc;
                assert((x > mma_sites@[i].pc) == (y > mma_sites@[i].pc));
            }
        },
    }
}

proof fn lemma_compute_range(se: PfStepEnv, plan: &PrefetchPlan, pc: nat)
    requires
        pf_compute_valid(plan, &se.rc.l, se.lines),
        pf_is_wgmma_pc(plan, pc) || pf_is_mma_pc(plan, pc),
    ensures
        pf_comp_bounds(plan).0 <= pc <= pf_comp_bounds(plan).1,
{
    if let PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, .. } = plan.flavor {
        lemma_site_order(se, plan);
        if exists|i: int| 0 <= i < 16 && (#[trigger] ld_sites@[i]).pc == pc {
            let i = choose|i: int| 0 <= i < 16 && (#[trigger] ld_sites@[i]).pc == pc;
            assert(ld_sites@[0].pc <= ld_sites@[i].pc < mma_sites@[31].pc);
        } else {
            let i = choose|i: int| 0 <= i < 32 && (#[trigger] mma_sites@[i]).pc == pc;
            assert(ld_sites@[0].pc < mma_sites@[i].pc <= mma_sites@[31].pc);
        }
    } else {
        reveal(pf_compute_valid);
    }
}

pub(super) proof fn lemma_compute_converges(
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
        pf_is_mma_pc(plan, a.threads[t].pc) || pf_is_wgmma_pc(plan, a.threads[t].pc),
    ensures
        forall|u: int|
            0 <= u < se.contexts.len() ==> (#[trigger] a.threads[u]).pc == a.threads[t].pc,
{
    let pc = a.threads[t].pc;
    lemma_compute_range(se, plan, pc);
    lemma_min_pc(se, p, plan, g, a, t);
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_compute_bounds(se, plan);
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    reveal(pf_ctrl_inv);
    let (lo, hi) = pf_comp_bounds(plan);
    assert forall|u: int| 0 <= u < se.contexts.len() implies (#[trigger] a.threads[u]).pc == pc by {
        let x = a.threads[u].pc;
        assert(g.th_iter[u] == g.ring.cons_k);
        if pc == lo {
            if lo < x <= hi {
                assert(lo < a.threads[t].pc);
            }
        } else {
            assert(pf_same_comp_segment(plan, pc, a.threads[0].pc));
            lemma_segment_at(plan, pc, x, a.threads[0].pc);
        }
    }
}

pub(super) proof fn lemma_matrix_converges(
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
        pf_is_epi_st_pc(plan, a.threads[t].pc),
    ensures
        0 <= t / 32 < 4,
        pf_converged(a, t / 32, a.threads[t].pc),
        a.threads[32 * (t / 32)].pc == a.threads[t].pc,
{
    lemma_pc_bounds(se, p, plan, g, a);
    lemma_pf_stage_order(se, plan);
    let sites = pf_st_sites(plan);
    let i = choose|i: int| 0 <= i < sites.len() && (#[trigger] sites[i]).pc == a.threads[t].pc;
    assert(plan.loop_exit_pc < sites[i].pc);
    lemma_min_pc(se, p, plan, g, a, t);
    let w = t / 32;
    reveal(pf_epi_tma_smem_inv);
    assert((a.threads[32 * w + t % 32].pc > sites[i].pc) == (i < g.epi_st_done[w]));
    assert forall|l: int| 0 <= l < 32 implies (#[trigger] a.threads[32 * w + l]).pc
        == a.threads[t].pc by {
        assert((a.threads[32 * w + l].pc > sites[i].pc) == (i < g.epi_st_done[w]));
    }
    assert(a.threads[32 * w + 0].pc == a.threads[t].pc);
}

} // verus!
