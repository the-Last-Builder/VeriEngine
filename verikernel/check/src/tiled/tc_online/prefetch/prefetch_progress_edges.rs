//! Control flow for the loop backedge, forward guards and retry branches.
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_progress_single::*;
use super::prefetch_progress_state::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_ctrl::*;
use super::prefetch_step_epi_cvt::*;
use super::prefetch_step_epi_scalar::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_tma::*;
use super::prefetch_step_frame::*;
use super::prefetch_step_pure_aux::*;
use super::prefetch_step_ring_aux::*;
use super::prefetch_sym_step::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn pf_retry(plan: &PrefetchPlan, th: ThreadState) -> bool {
    let pc = th.pc;
    ||| pc == plan.prod.wait_empty_pc + 1 && spec_current_p(th, plan.prod.wait_empty_pred) == Ok(
        false,
    )
    ||| pc == plan.wait_full_pc + 1 && spec_current_p(th, plan.wait_full_pred) == Ok(false)
    ||| plan.flavor is WgmmaTmaEpi && pc == plan.flavor->WgmmaTmaEpi_epi_wait_pc + 1
        && spec_current_p(th, plan.flavor->WgmmaTmaEpi_epi_wait_pred) == Ok(false)
}

pub(super) open spec fn pf_edge(plan: &PrefetchPlan, th: ThreadState, next: nat) -> bool {
    let pc = th.pc;
    let pr = plan.prod;
    ||| next == pc + 1
    ||| pc == plan.init_br_pc && next == plan.init_join_pc
    ||| pc == plan.pro_br_pc && next == plan.pro_join_pc
    ||| pc == plan.loop_br_pc && next == plan.loop_exit_pc
    ||| pc == plan.loop_back_pc && next == plan.loop_hdr_pc
    ||| pc == pr.outer_br_pc && next == pr.outer_join_pc
    ||| pc == pr.inner_br_pc && next == pr.inner_join_pc
    ||| plan.flavor is WgmmaTmaEpi && pc == plan.flavor->WgmmaTmaEpi_epi_br_pc && next
        == plan.flavor->WgmmaTmaEpi_epi_join_pc
    ||| pf_retry(plan, th) && next + 2 == pc
}

spec fn branch(line: FlatPtxLine) -> bool {
    line is Branch || line is BranchIf
}

proof fn lemma_init_branch(se: PfStepEnv, plan: &PrefetchPlan, pc: nat)
    requires
        pf_init_valid(plan, &se.rc.l, se.lines),
        pc < plan.barsync_pc,
        branch(se.lines[pc as int]),
    ensures
        pc == plan.init_br_pc,
{
    reveal(pf_init_valid);
    reveal(pf_pure_line_ok);
    assert forall|i: int| 0 <= i < plan.init_sites@.len() implies (
    #[trigger] plan.init_sites@[i]).pc != pc by {}
}

proof fn lemma_ring_line(se: PfStepEnv, plan: &PrefetchPlan, pc: nat)
    requires
        pf_loop_ctrl_valid(plan, &se.rc.l, se.lines),
        pf_pro_valid(plan, &se.rc.l, se.lines),
        pf_is_phase1_ring_pc(plan, pc),
    ensures
        se.lines[pc as int] is Inst,
{
    if exists|s: int|
        0 <= s < plan.pro_slots@.len() && ((#[trigger] plan.pro_slots@[s]).a_pc == pc
            || plan.pro_slots@[s].b_pc == pc || plan.pro_slots@[s].expect_pc == pc) {
        reveal(pf_pro_valid);
        let i = choose|s: int|
            0 <= s < plan.pro_slots@.len() && ((#[trigger] plan.pro_slots@[s]).a_pc == pc
                || plan.pro_slots@[s].b_pc == pc || plan.pro_slots@[s].expect_pc == pc);
        assert(plan.pro_slots@[i].a_pc < plan.pro_slots@[i].b_pc);
    } else {
        reveal(pf_loop_ctrl_valid);
    }
}

proof fn lemma_issue_inst(se: PfStepEnv, plan: &PrefetchPlan, i: int)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        plan.flavor is WgmmaTmaEpi,
        0 <= i < plan.lay.n_blks,
    ensures
        se.lines[plan.flavor->WgmmaTmaEpi_epi_store_sites@[i].pc as int] is Inst,
{
    reveal(pf_epi_valid);
}

proof fn lemma_epi_line(se: PfStepEnv, plan: &PrefetchPlan, pc: nat)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        pf_is_epi_tma_single_pc(plan, pc) || pf_is_epi_scalar_pc(plan, pc),
    ensures
        se.lines[pc as int] is Inst,
{
    if let PrefetchFlavor::MmaScalarEpi { store_sites, .. } = plan.flavor {
        reveal(pf_epi_valid);
        let k = choose|k: int| 0 <= k < store_sites@.len() && (#[trigger] store_sites@[k]).pc == pc;
        assert(store_sites@[k].pc == pc);
    } else {
        lemma_pf_stage_order(se, plan);
        let sites = plan.flavor->WgmmaTmaEpi_epi_store_sites@;
        let cv = pf_cv_sites(plan);
        if exists|k: int| 0 <= k < cv.len() && (#[trigger] cv[k]).pc == pc {
            let k = choose|k: int| 0 <= k < cv.len() && (#[trigger] cv[k]).pc == pc;
            lemma_pf_cv_site(se, plan, k / 4, k % 4);
            assert(cv[4 * (k / 4) + k % 4].pc == pc);
        } else {
            if exists|k: int| 0 <= k < sites.len() && (#[trigger] sites[k]).pc == pc {
                let k = choose|k: int| 0 <= k < sites.len() && (#[trigger] sites[k]).pc == pc;
                lemma_issue_inst(se, plan, k);
            } else {
                assert(pc == plan.flavor->WgmmaTmaEpi_epi_fence_pc || pc
                    == plan.flavor->WgmmaTmaEpi_epi_arrive_pc || pc
                    == plan.flavor->WgmmaTmaEpi_epi_wait_pc || pc
                    == plan.flavor->WgmmaTmaEpi_epi_commit_pc || pc
                    == plan.flavor->WgmmaTmaEpi_epi_bulk_wait_pc);
                reveal(pf_epi_valid);
            }
        }
    }
}

proof fn lemma_branch_site(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan, pc: nat)
    requires
        pf_program(se, p, plan),
        pf_local(plan, pc),
        branch(se.lines[pc as int]),
    ensures
        pc == plan.init_br_pc || pf_is_phase1_ctrl_pc(plan, pc),
{
    if pc < plan.barsync_pc {
        lemma_init_branch(se, plan, pc);
    } else {
        lemma_local_pc(se, plan, pc);
        if pf_is_phase1_pure_pc(plan, pc) {
            lemma_pf_phase1_pure_line_exists(plan, &se.rc.s, p, &se.rc.l, se.lines, pc);
            reveal(pf_pure_line_ok);
        } else if pf_is_phase1_ring_pc(plan, pc) {
            lemma_ring_line(se, plan, pc);
        } else if !pf_is_phase1_ctrl_pc(plan, pc) {
            lemma_epi_line(se, plan, pc);
        }
    }
}

proof fn lemma_branch_edge(
    se: PfStepEnv,
    plan: &PrefetchPlan,
    t: int,
    th: ThreadState,
    after: ThreadState,
)
    requires
        pf_init_valid(plan, &se.rc.l, se.lines),
        pf_pro_valid(plan, &se.rc.l, se.lines),
        pf_loop_ctrl_valid(plan, &se.rc.l, se.lines),
        pf_epi_valid(plan, &se.rc.l, se.lines),
        th.pc == plan.init_br_pc || pf_is_phase1_ctrl_pc(plan, th.pc),
        spec_step(se.lines, se.contexts[t], th) == StepOutcome::Next(after),
    ensures
        pf_edge(plan, th, after.pc),
{
    let pc = th.pc;
    if pc == plan.init_br_pc {
        reveal(pf_init_valid);
    } else if pc == plan.pro_br_pc {
        reveal(pf_pro_valid);
    } else if plan.flavor is WgmmaTmaEpi && (pc == plan.flavor->WgmmaTmaEpi_epi_br_pc || pc
        == plan.flavor->WgmmaTmaEpi_epi_wait_pc + 1) {
        reveal(pf_epi_valid);
    } else {
        reveal(pf_loop_ctrl_valid);
    }
}

pub(super) proof fn lemma_thread_edge(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    sp: PfStepPair,
    t: int,
)
    requires
        pf_program(se, p, plan),
        pf_thread(se, sp.pre, sp.post, t),
        0 <= t < sp.pre.threads.len(),
        pf_local(plan, sp.pre.threads[t].pc),
    ensures
        pf_edge(plan, sp.pre.threads[t], sp.post.threads[t].pc),
        forall|u: int|
            0 <= u < sp.pre.threads.len() && u != t ==> (#[trigger] sp.post.threads[u])
                == sp.pre.threads[u],
{
    let th = sp.pre.threads[t];
    let next = sp.post.threads[t];
    if next.pc != th.pc + 1 {
        assert(branch(se.lines[th.pc as int]) && spec_step(se.lines, se.contexts[t], th)
            == StepOutcome::Next(next)) by {
            reveal(cta_step_single_thread);
        }
        lemma_branch_site(se, p, plan, th.pc);
        lemma_branch_edge(se, plan, t, th, next);
    }
    reveal(cta_step_single_thread);
}

} // verus!
