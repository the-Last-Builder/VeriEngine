//! Classify warpgroup lines across initialization, the ring loop and the epilogue.
use super::prefetch_inv_parts::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_wgmma::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use verikernel_model::ir::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

proof fn lemma_not_pure(se: PfStepEnv, plan: &PrefetchPlan, pc: nat)
    requires
        line_in_scope(se.lines[pc as int], CollectiveScope::Warpgroup),
    ensures
        forall|next: PfSymFile|
            !#[trigger] pf_pure_line_ok(
                &se.rc.l,
                plan.env,
                se.lines[pc as int],
                plan.sym_at@[pc as int],
                next,
            ),
{
    assert forall|next: PfSymFile| #[trigger]
        pf_pure_line_ok(
            &se.rc.l,
            plan.env,
            se.lines[pc as int],
            plan.sym_at@[pc as int],
            next,
        ) implies false by {
        lemma_pf_pure_not_collective(
            &se.rc.l,
            plan.env,
            se.lines[pc as int],
            plan.sym_at@[pc as int],
            next,
        );
    }
}

proof fn lemma_init_sites(se: PfStepEnv, plan: &PrefetchPlan, pc: nat)
    requires
        pf_init_valid(plan, &se.rc.l, se.lines),
        pc <= plan.barsync_pc,
    ensures
        !line_in_scope(se.lines[pc as int], CollectiveScope::Warpgroup),
{
    if line_in_scope(se.lines[pc as int], CollectiveScope::Warpgroup) {
        lemma_not_pure(se, plan, pc);
        reveal(pf_init_valid);
        assert forall|i: int| 0 <= i < plan.init_sites@.len() implies (
        #[trigger] plan.init_sites@[i]).pc != pc by {}
    }
}

proof fn lemma_pro_sites(se: PfStepEnv, plan: &PrefetchPlan, pc: nat)
    requires
        pf_pro_valid(plan, &se.rc.l, se.lines),
        plan.barsync_pc < pc < plan.loop_hdr_pc,
    ensures
        !line_in_scope(se.lines[pc as int], CollectiveScope::Warpgroup),
{
    if line_in_scope(se.lines[pc as int], CollectiveScope::Warpgroup) {
        lemma_not_pure(se, plan, pc);
        reveal(pf_pro_valid);
        assert forall|s: int| 0 <= s < plan.pro_slots@.len() implies {
            let ps = #[trigger] plan.pro_slots@[s];
            ps.a_pc != pc && ps.b_pc != pc && ps.expect_pc != pc
        } by {}
    }
}

proof fn lemma_loop_sites(se: PfStepEnv, plan: &PrefetchPlan, pc: nat)
    requires
        pf_loop_ctrl_valid(plan, &se.rc.l, se.lines),
        plan.loop_hdr_pc <= pc < plan.loop_exit_pc,
        line_in_scope(se.lines[pc as int], CollectiveScope::Warpgroup),
    ensures
        plan.wait_full_pc + 1 < pc < plan.arrive_empty_pc,
{
    lemma_not_pure(se, plan, pc);
    reveal(pf_loop_ctrl_valid);
}

proof fn lemma_epi_sites(se: PfStepEnv, plan: &PrefetchPlan, pc: nat)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        plan.flavor is WgmmaTmaEpi,
        plan.loop_exit_pc <= pc < plan.ret_pc,
    ensures
        !line_in_scope(se.lines[pc as int], CollectiveScope::Warpgroup),
{
    if line_in_scope(se.lines[pc as int], CollectiveScope::Warpgroup) {
        lemma_not_pure(se, plan, pc);
        reveal(pf_epi_valid);
        if let PrefetchFlavor::WgmmaTmaEpi { epi_cvt_sites, epi_st_sites, epi_store_sites, .. } =
            plan.flavor {
            assert forall|sc: int| 0 <= sc < epi_st_sites@.len() implies (
            #[trigger] epi_st_sites@[sc]).pc != pc by {}
            assert forall|i: int| 0 <= i < epi_cvt_sites@.len() implies (
            #[trigger] epi_cvt_sites@[i]).pc != pc by {
                let sc = i / 4;
                let ri = i % 4;
                assert(epi_st_sites@[sc].pc > plan.loop_exit_pc);
                assert(epi_cvt_sites@[4 * sc + ri] == epi_cvt_sites@[i]);
            }
            assert forall|b: int| 0 <= b < epi_store_sites@.len() implies (
            #[trigger] epi_store_sites@[b]).pc != pc by {}
        }
    }
}

pub(super) proof fn lemma_pf_collective_site(
    se: PfStepEnv,
    p: &KernelProgram,
    plan: &PrefetchPlan,
    pc: nat,
)
    requires
        pf_plan_valid(plan, &se.rc.s, p, &se.rc.l, se.lines),
        plan.flavor is WgmmaTmaEpi,
        pc <= plan.ret_pc,
        line_in_scope(se.lines[pc as int], CollectiveScope::Warpgroup),
    ensures
        pc > plan.barsync_pc,
        pf_is_wgmma_pc(plan, pc),
{
    lemma_pf_plan_pc_order(plan, &se.rc.s, p, &se.rc.l, se.lines);
    if pc <= plan.barsync_pc {
        lemma_init_sites(se, plan, pc);
    } else if pc < plan.loop_hdr_pc {
        lemma_pro_sites(se, plan, pc);
    } else if pc < plan.loop_exit_pc {
        lemma_loop_sites(se, plan, pc);
        lemma_not_pure(se, plan, pc);
        reveal(pf_compute_valid);
    } else if pc < plan.ret_pc {
        lemma_epi_sites(se, plan, pc);
    } else {
        reveal(PrefetchPlan::geo_valid);
    }
}

} // verus!
