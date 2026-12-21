//! Single-thread epilogue dispatch for both accumulator layouts.
use super::prefetch_inv::*;
use super::prefetch_inv_parts::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_valid::*;
use super::prefetch_ring_init::*;
use super::prefetch_step_epi_bulk::*;
use super::prefetch_step_epi_cvt::*;
use super::prefetch_step_epi_fence::*;
use super::prefetch_step_epi_frame::*;
use super::prefetch_step_epi_issue::*;
use super::prefetch_step_epi_operands::*;
use super::prefetch_step_epi_scalar::*;
use super::prefetch_step_epi_staging::*;
use super::prefetch_step_epi_wait::*;
use super::prefetch_step_ring::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn pf_is_epi_tma_single_pc(plan: &PrefetchPlan, pc: nat) -> bool {
    match plan.flavor {
        PrefetchFlavor::WgmmaTmaEpi {
            epi_cvt_sites,
            epi_fence_pc,
            epi_arrive_pc,
            epi_wait_pc,
            epi_store_sites,
            epi_commit_pc,
            epi_bulk_wait_pc,
            ..
        } => (exists|i: int|
            0 <= i < epi_cvt_sites@.len() && (#[trigger] epi_cvt_sites@[i]).pc == pc) || pc
            == epi_fence_pc || pc == epi_arrive_pc || pc == epi_wait_pc || (exists|k: int|
            0 <= k < epi_store_sites@.len() && (#[trigger] epi_store_sites@[k]).pc == pc) || pc
            == epi_commit_pc || pc == epi_bulk_wait_pc,
        _ => false,
    }
}

proof fn lemma_pf_tma_pc(se: PfStepEnv, plan: &PrefetchPlan, pc: nat)
    requires
        pf_epi_valid(plan, &se.rc.l, se.lines),
        pf_is_epi_tma_single_pc(plan, pc),
    ensures
        plan.flavor is WgmmaTmaEpi,
        plan.loop_exit_pc < pc < plan.ret_pc,
{
    lemma_pf_stage_order(se, plan);
    if exists|i: int|
        0 <= i < pf_cv_sites(plan).len() && (#[trigger] pf_cv_sites(plan)[i]).pc == pc {
        let i = choose|i: int|
            0 <= i < pf_cv_sites(plan).len() && (#[trigger] pf_cv_sites(plan)[i]).pc == pc;
        lemma_pf_cv_site(se, plan, i / 4, i % 4);
        assert(i == 4 * (i / 4) + i % 4);
    } else if exists|k: int|
        0 <= k < plan.flavor->WgmmaTmaEpi_epi_store_sites@.len() && (
        #[trigger] plan.flavor->WgmmaTmaEpi_epi_store_sites@[k]).pc == pc {
        let sites = plan.flavor->WgmmaTmaEpi_epi_store_sites@;
        let k = choose|k: int| 0 <= k < sites.len() && (#[trigger] sites[k]).pc == pc;
        assert(plan.loop_exit_pc < sites[k].pc < plan.ret_pc);
    }
}

proof fn lemma_pf_store_regs(se: PfStepEnv, p: &KernelProgram, plan: &PrefetchPlan, k: int)
    requires
        plan.flavor is WgmmaTmaEpi,
        pf_epi_valid(plan, &se.rc.l, se.lines),
        0 <= k < plan.lay.n_blks,
        ({
            let ts = pf_store_site(plan, k);
            ts.desc_rd.id < p.reg_rd_count && ts.src_smem.id < p.reg_r_count && ts.n_coord.id
                < p.reg_r_count && ts.m_coord.id < p.reg_r_count
        }),
    ensures
        pf_store_regs_ok(p, se.lines[pf_store_site(plan, k).pc as int]),
{
    let ts = pf_store_site(plan, k);
    let regs = seq![ts.n_coord, ts.m_coord];
    assert forall|i: int| 0 <= i < regs.len() implies (#[trigger] regs[i]).id < p.reg_r_count by {
        if i != 0 {
            assert(i == 1);
        }
    }
    reveal(pf_epi_valid);
}

/// Dispatch a single instruction. The caller supplies register bounds absent from the symbolic
/// tags and the staging progress used by the asynchronous engine. A zero-pending wait runs
/// only after every committed store has retired.
pub proof fn lemma_pf_epi_single_step(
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
        g.phase == 1,
        0 <= t < se.contexts.len(),
        pf_is_epi_tma_single_pc(plan, pre.threads[t].pc) || pf_is_epi_scalar_pc(
            plan,
            pre.threads[t].pc,
        ),
        ({
            let pc = pre.threads[t].pc;
            match plan.flavor {
                PrefetchFlavor::MmaScalarEpi {
                    ..
                } => se.lines[pc as int] matches FlatPtxLine::Inst {
                    inst: KernelInst::StGlobalF32AsBf16 { tmp_h, .. },
                } && tmp_h.id < pre.threads[t].h.len(),
                PrefetchFlavor::WgmmaTmaEpi { epi_store_sites, epi_bulk_wait_pc, .. } => {
                    &&& (pc == epi_bulk_wait_pc ==> pre.pending_stores.len() == 0)
                    &&& (forall|k: int|
                        0 <= k < epi_store_sites@.len() && (#[trigger] epi_store_sites@[k]).pc == pc
                            ==> {
                            let ts = epi_store_sites@[k];
                            &&& ts.desc_rd.id < p.reg_rd_count && ts.src_smem.id < p.reg_r_count
                            &&& ts.n_coord.id < p.reg_r_count && ts.m_coord.id < p.reg_r_count
                            &&& forall|w: int|
                                0 <= w < 4 ==> (#[trigger] g.epi_st_done[w]) >= 4 * k + 4
                        })
                },
            }
        }),
    ensures
        pf_ring_successor(se, plan, pre, t, res.0, res.1),
{
    let pc = pre.threads[t].pc;
    if pf_is_epi_scalar_pc(plan, pc) {
        return lemma_pf_scalar_step_at(se, p, plan, g, pre, t);
    }
    lemma_pf_tma_pc(se, plan, pc);
    lemma_pf_stage_order(se, plan);
    let f = plan.flavor;
    if pc == f->WgmmaTmaEpi_epi_fence_pc {
        lemma_pf_fence_step(se, p, plan, g, pre, t)
    } else if pc == f->WgmmaTmaEpi_epi_arrive_pc {
        lemma_pf_arrive_step(se, p, plan, g, pre, t)
    } else if pc == f->WgmmaTmaEpi_epi_wait_pc {
        lemma_pf_poll_step(se, p, plan, g, pre, t)
    } else if pc == f->WgmmaTmaEpi_epi_commit_pc || pc == f->WgmmaTmaEpi_epi_bulk_wait_pc {
        lemma_pf_group_step(se, p, plan, g, pre, t)
    } else if exists|i: int|
        0 <= i < pf_cv_sites(plan).len() && (#[trigger] pf_cv_sites(plan)[i]).pc == pc {
        let b = lemma_pf_cvt_step(se, p, plan, g, pre, t);
        (b, g)
    } else {
        let sites = f->WgmmaTmaEpi_epi_store_sites@;
        let k = choose|k: int| 0 <= k < sites.len() && (#[trigger] sites[k]).pc == pc;
        lemma_pf_epi_entry(se, p, plan, g, pre, t);
        lemma_pf_leader(plan, se, g, pre, t);
        lemma_pf_store_regs(se, p, plan, k);
        lemma_pf_store_step(se, p, plan, g, pre, k)
    }
}

} // verus!
