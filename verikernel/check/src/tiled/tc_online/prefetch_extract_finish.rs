//! Transfer the loop and epilogue witnesses to the final symbolic table and layout.
use super::prefetch_extract_epi_cvt_step::*;
use super::prefetch_extract_epi_scalar::*;
use super::prefetch_extract_epi_tma::*;
use super::prefetch_extract_epi_tma_store::*;
use super::prefetch_extract_loop::*;
use super::prefetch_extract_loop_prod::*;
use super::prefetch_extract_mma_step::*;
use super::prefetch_layout::*;
use super::prefetch_plan::*;
use super::prefetch_plan_body::*;
use super::prefetch_plan_ctrl::*;
use super::prefetch_plan_valid::*;
use super::prefetch_sym::*;
use super::prefetch_sym_file::*;
use super::prefetch_sym_step::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::{OpSpec, Storage};
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_pf_finish_loop_ctrl(
    plan: &PrefetchPlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    sa_loop: Seq<PfSymFile>,
    loop_out: PfLoopOut,
)
    requires
        sa_loop.len() == plan.loop_exit_pc && plan.sym_at@.len() > plan.loop_exit_pc,
        plan.ret_pc < lines.len(),
        forall|k: int| 0 <= k < plan.loop_exit_pc ==> plan.sym_at@[k] == sa_loop[k],
        plan.sym_at@[plan.loop_exit_pc as int] == loop_out.cur_at_exit,
        plan.loop_hdr_pc < plan.loop_br_pc && plan.loop_br_pc < plan.prod.outer_br_pc
            && plan.prod.inner_br_pc == plan.prod.outer_br_pc + 1 && plan.prod.outer_join_pc
            < plan.wait_full_lbl_pc && plan.wait_full_pc == plan.wait_full_lbl_pc + 1
            && plan.wait_full_pc + 1 < plan.arrive_empty_pc < plan.loop_back_pc && plan.loop_exit_pc
            == plan.loop_back_pc + 1 && plan.loop_exit_pc < plan.ret_pc,
        plan.loop_br_pc == plan.loop_hdr_pc + 2,
        pf_sym_loop_back_ok(
            plan.acc_regs(),
            plan.sym_at@[plan.loop_back_pc as int],
            plan.sym_at@[plan.loop_hdr_pc as int],
        ),
        pf_loop_out_ok(l, plan.lay, plan.env, lines, sa_loop, plan.loop_hdr_pc, loop_out),
        plan.loop_br_pc == loop_out.loop_br_pc && plan.loop_br_pred == loop_out.loop_br_pred,
        plan.prod == loop_out.prod && plan.wait_full_lbl_pc == loop_out.wait_full_lbl_pc,
        plan.wait_full_pc == loop_out.wait_full_pc && plan.wait_full_target
            == loop_out.wait_full_target,
        plan.wait_full_par == loop_out.wait_full_par && plan.wait_full_pred
            == loop_out.wait_full_pred,
        plan.arrive_empty_pc == loop_out.arrive_empty_pc && plan.arrive_empty_target
            == loop_out.arrive_empty_target,
        plan.loop_back_pc == loop_out.loop_back_pc && plan.loop_exit_pc == loop_out.loop_exit_pc,
        plan.acc_regs() == loop_out.acc_regs@,
    ensures
        pf_loop_ctrl_valid(plan, l, lines),
{
    reveal(pf_loop_ctrl_out_ok);
    reveal(pf_loop_prod_ok);
    reveal(pf_loop_ctrl_valid);
    assert forall|k: int| plan.loop_hdr_pc <= k < plan.loop_exit_pc implies (
    #[trigger] plan.sym_at@[k]) == sa_loop[k] by {}
    assert(plan.sym_at@[plan.loop_exit_pc as int] == loop_out.cur_at_exit);
    assert forall|pc: int| plan.prod.expect_pc < pc < plan.wait_full_lbl_pc implies pf_pure_line_ok(
        l,
        plan.env,
        #[trigger] lines[pc],
        plan.sym_at@[pc],
        plan.sym_at@[pc + 1],
    ) by {
        assert(plan.sym_at@[pc] == sa_loop[pc] && plan.sym_at@[pc + 1] == sa_loop[pc + 1]);
    }
}

pub(super) proof fn lemma_pf_finish_compute_wgmma(
    plan: &PrefetchPlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    sa_loop: Seq<PfSymFile>,
    loop_out: PfLoopOut,
)
    requires
        sa_loop.len() == plan.loop_exit_pc && plan.sym_at@.len() > plan.loop_exit_pc,
        forall|k: int| 0 <= k < plan.loop_exit_pc ==> plan.sym_at@[k] == sa_loop[k],
        plan.wait_full_pc + 1 < plan.arrive_empty_pc < plan.loop_exit_pc,
        pf_loop_out_ok(l, plan.lay, plan.env, lines, sa_loop, plan.loop_hdr_pc, loop_out),
        plan.wait_full_pc == loop_out.wait_full_pc && plan.arrive_empty_pc
            == loop_out.arrive_empty_pc,
        plan.acc_regs() == loop_out.acc_regs@,
        match (&plan.flavor, &loop_out.body) {
            (
                PrefetchFlavor::WgmmaTmaEpi {
                    wgmma_fence_pc,
                    issue_pcs,
                    desc_a_regs,
                    desc_b_regs,
                    wgmma_commit_pc,
                    wgmma_wait_pc,
                    ..
                },
                PfBodyKind::Wgmma(w),
            ) => *wgmma_fence_pc == w.wgmma_fence_pc && issue_pcs@ == w.issue_pcs@ && desc_a_regs@
                == w.desc_a_regs@ && desc_b_regs@ == w.desc_b_regs@ && *wgmma_commit_pc
                == w.wgmma_commit_pc && *wgmma_wait_pc == w.wgmma_wait_pc,
            _ => false,
        },
    ensures
        pf_compute_valid(plan, l, lines),
{
    reveal(pf_loop_body_out_ok);
    reveal(pf_compute_valid);
}

pub(super) proof fn lemma_pf_finish_compute_mma(
    plan: &PrefetchPlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    sa_loop: Seq<PfSymFile>,
    loop_out: PfLoopOut,
)
    requires
        sa_loop.len() == plan.loop_exit_pc && plan.sym_at@.len() > plan.loop_exit_pc,
        forall|k: int| 0 <= k < plan.loop_exit_pc ==> plan.sym_at@[k] == sa_loop[k],
        plan.wait_full_pc + 1 < plan.arrive_empty_pc < plan.loop_exit_pc,
        pf_loop_out_ok(l, plan.lay, plan.env, lines, sa_loop, plan.loop_hdr_pc, loop_out),
        plan.wait_full_pc == loop_out.wait_full_pc && plan.arrive_empty_pc
            == loop_out.arrive_empty_pc,
        plan.acc_regs() == loop_out.acc_regs@,
        match (&plan.flavor, &loop_out.body) {
            (
                PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, .. },
                PfBodyKind::Mma(m),
            ) => ld_sites@ == m.ld_sites@ && mma_sites@ == m.mma_sites@,
            _ => false,
        },
    ensures
        pf_compute_valid(plan, l, lines),
{
    reveal(pf_loop_body_out_ok);
    reveal(pf_ld_site_ok);
    reveal(pf_mma_site_ok);
    reveal(pf_mma_k0);
    reveal(pf_mma_a_idx);
    reveal(pf_mma_b_idx);
    reveal(pf_compute_valid);
    match &plan.flavor {
        PrefetchFlavor::MmaScalarEpi { ld_sites, mma_sites, .. } => {
            assert forall|i: int| 0 <= i < 16 implies plan.sym_at@[ld_sites@[i].pc as int]
                == sa_loop[ld_sites@[i].pc as int] && plan.sym_at@[ld_sites@[i].pc as int + 1]
                == sa_loop[ld_sites@[i].pc as int + 1] by {}
            assert forall|i: int| 0 <= i < 32 implies plan.sym_at@[mma_sites@[i].pc as int]
                == sa_loop[mma_sites@[i].pc as int] && plan.sym_at@[mma_sites@[i].pc as int + 1]
                == sa_loop[mma_sites@[i].pc as int + 1] by {}
        },
        _ => {},
    }
}

pub(super) proof fn lemma_pf_finish_epi_scalar(
    plan: &PrefetchPlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
)
    requires
        plan.sym_at@.len() == plan.ret_pc + 1 && plan.ret_pc < lines.len(),
        plan.loop_exit_pc < plan.ret_pc && plan.lay.epi_bar_region is None,
        match &plan.flavor {
            PrefetchFlavor::MmaScalarEpi { acc_regs, store_sites, .. } => {
                &&& store_sites@.len() == 32
                &&& (forall|k: int|
                    0 <= k < 32 ==> {
                        let st = #[trigger] store_sites@[k];
                        &&& (k > 0 ==> store_sites@[k - 1].pc < st.pc)
                        &&& pf_scalar_store_ok(
                            plan.lay,
                            lines,
                            plan.sym_at@,
                            acc_regs@,
                            st,
                            k,
                            plan.loop_exit_pc,
                            plan.ret_pc,
                            plan.sym_at@[st.pc as int + 1],
                        )
                    })
                &&& (forall|pc: int|
                    plan.loop_exit_pc <= pc < plan.ret_pc && !(exists|k: int|
                        0 <= k < 32 && #[trigger] store_sites@[k].pc == pc) ==> pf_pure_line_ok(
                        l,
                        plan.env,
                        lines[pc],
                        plan.sym_at@[pc],
                        plan.sym_at@[pc + 1],
                    ))
            },
            _ => false,
        },
    ensures
        pf_epi_valid(plan, l, lines),
{
    reveal(pf_scalar_store_ok);
    reveal(pf_epi_valid);
}

pub(super) proof fn lemma_pf_finish_epi_tma(
    plan: &PrefetchPlan,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
    o: PfEpiTmaOut,
)
    requires
        plan.sym_at@.len() == plan.ret_pc + 1 && plan.ret_pc < lines.len(),
        plan.loop_exit_pc < plan.ret_pc && plan.lay.epi_bar_region is Some,
        pf_epi_tma_ok(
            l,
            plan.lay,
            plan.env,
            lines,
            plan.sym_at@,
            plan.acc_regs(),
            plan.loop_exit_pc,
            o,
        ),
        plan.ret_pc == o.ret_pc,
        match &plan.flavor {
            PrefetchFlavor::WgmmaTmaEpi {
                epi_cvt_sites,
                epi_st_sites,
                epi_fence_pc,
                epi_arrive_pc,
                epi_arrive_target,
                epi_wait_lbl_pc,
                epi_wait_pc,
                epi_wait_target,
                epi_wait_pred,
                epi_br_pc,
                epi_br_pred,
                epi_store_sites,
                epi_commit_pc,
                epi_bulk_wait_pc,
                epi_join_pc,
                ..
            } => epi_cvt_sites@ == o.cvt_sites@ && epi_st_sites@ == o.st_sites@ && *epi_fence_pc
                == o.epi_fence_pc && *epi_arrive_pc == o.epi_arrive_pc && *epi_arrive_target
                == o.epi_arrive_target && *epi_wait_lbl_pc == o.epi_wait_lbl_pc && *epi_wait_pc
                == o.epi_wait_pc && *epi_wait_target == o.epi_wait_target && *epi_wait_pred
                == o.epi_wait_pred && *epi_br_pc == o.epi_br_pc && *epi_br_pred == o.epi_br_pred
                && epi_store_sites@ == o.epi_store_sites@ && *epi_commit_pc == o.epi_commit_pc
                && *epi_bulk_wait_pc == o.epi_bulk_wait_pc && *epi_join_pc == o.epi_join_pc,
            _ => false,
        },
    ensures
        pf_epi_valid(plan, l, lines),
{
    reveal(pf_epi_tma_ok);
    reveal(pf_cvt_site_ok);
    reveal(pf_st_site_ok);
    reveal(pf_tma_store_site_ok);
    reveal(pf_epi_valid);
}

pub(super) proof fn lemma_pf_finish_geo(
    plan: &PrefetchPlan,
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    lines: Seq<FlatPtxLine>,
)
    requires
        plan.cs.valid(s),
        plan.lay.valid(s, l, &plan.cs),
        pf_env_matches_lay(plan.env, plan.lay),
        plan.err.sound(
            l.target_arch,
            plan.cs.bound_lhs,
            plan.cs.bound_rhs,
            Storage::Bf16,
            plan.lay.k_val as u64,
            plan.cs.abs_tol,
            false,
            CoreDy { m: 1, e: 0 },
        ),
        plan.ret_pc < lines.len(),
        lines[plan.ret_pc as int] == FlatPtxLine::Ret,
        plan.sym_at@.len() == plan.ret_pc + 1,
        forall|k: int| 0 <= k <= plan.ret_pc ==> pf_sym_dims_ok(#[trigger] plan.sym_at@[k], p),
        forall|i: int| 0 <= i < p.reg_r_count ==> plan.sym_at@[0].r@[i] == PfSymU32::Unknown,
        forall|i: int| 0 <= i < p.reg_rd_count ==> plan.sym_at@[0].rd@[i] == PfSymU64::Unknown,
        forall|i: int| 0 <= i < p.reg_p_count ==> plan.sym_at@[0].p@[i] == PfSymPred::Unknown,
        forall|i: int| 0 <= i < p.reg_f_count ==> plan.sym_at@[0].f@[i] == PfSymF32::Unknown,
        forall|k: int| 0 <= k < plan.ret_pc ==> !(#[trigger] lines[k] is Ret),
        forall|k: int|
            plan.loop_hdr_pc <= k < plan.ret_pc ==> match #[trigger] lines[k] {
                FlatPtxLine::Inst { inst: KernelInst::MovF32 { .. } } => false,
                _ => true,
            },
        plan.acc_regs().len() == plan.lay.num_acc(),
        forall|i: int|
            0 <= i < plan.acc_regs().len() ==> (plan.acc_regs()[i].id as int) < p.reg_f_count,
        forall|i: int, j: int|
            0 <= i < plan.acc_regs().len() && 0 <= j < plan.acc_regs().len() && i != j
                ==> plan.acc_regs()[i].id != plan.acc_regs()[j].id,
        plan.lay.epi_bar_region is Some ==> (plan.flavor is WgmmaTmaEpi && l.target_arch is Sm90a
            && !has_setmaxnreg(lines)),
        plan.lay.epi_bar_region is None ==> plan.flavor is MmaScalarEpi,
    ensures
        plan.geo_valid(s, p, l, lines),
{
    reveal(PrefetchPlan::geo_valid);
    reveal(PrefetchLayout::valid);
}

/// Chain symbolic table prefixes across init -> prologue -> loop -> epilogue.
pub(super) proof fn lemma_pf_chain_sym_prefixes(
    plan: &PrefetchPlan,
    p: &KernelProgram,
    sa_init: Seq<PfSymFile>,
    sa_pro: Seq<PfSymFile>,
    sa_loop: Seq<PfSymFile>,
)
    requires
        plan.barsync_pc < plan.loop_hdr_pc < plan.loop_exit_pc < plan.ret_pc,
        sa_init.len() == plan.barsync_pc + 1,
        sa_pro.len() == plan.loop_hdr_pc,
        sa_loop.len() == plan.loop_exit_pc,
        plan.sym_at@.len() == plan.ret_pc + 1,
        forall|k: int| 0 <= k <= plan.barsync_pc ==> pf_sym_dims_ok(#[trigger] sa_init[k], p),
        forall|k: int| 0 <= k <= plan.barsync_pc ==> sa_pro[k] == sa_init[k],
        forall|k: int|
            plan.barsync_pc < k < plan.loop_hdr_pc ==> pf_sym_dims_ok(#[trigger] sa_pro[k], p),
        forall|k: int| 0 <= k < plan.loop_hdr_pc ==> sa_loop[k] == sa_pro[k],
        forall|k: int|
            plan.loop_hdr_pc <= k < plan.loop_exit_pc ==> pf_sym_dims_ok(#[trigger] sa_loop[k], p),
        forall|k: int| 0 <= k < plan.loop_exit_pc ==> plan.sym_at@[k] == sa_loop[k],
        forall|k: int|
            plan.loop_exit_pc <= k <= plan.ret_pc ==> pf_sym_dims_ok(#[trigger] plan.sym_at@[k], p),
    ensures
        forall|k: int| 0 <= k < plan.loop_hdr_pc ==> plan.sym_at@[k] == sa_pro[k],
        forall|k: int| 0 <= k <= plan.barsync_pc ==> plan.sym_at@[k] == sa_init[k],
        forall|k: int| 0 <= k <= plan.ret_pc ==> pf_sym_dims_ok(#[trigger] plan.sym_at@[k], p),
        plan.sym_at@[0] == sa_init[0],
{
    assert forall|k: int| 0 <= k < plan.loop_hdr_pc implies plan.sym_at@[k] == sa_pro[k] by {
        assert(plan.sym_at@[k] == sa_loop[k]);
    }
    assert forall|k: int| 0 <= k <= plan.barsync_pc implies plan.sym_at@[k] == sa_init[k] by {
        assert(plan.sym_at@[k] == sa_pro[k]);
    }
    assert forall|k: int| 0 <= k <= plan.ret_pc implies pf_sym_dims_ok(
        #[trigger] plan.sym_at@[k],
        p,
    ) by {
        if k <= plan.barsync_pc {
            assert(plan.sym_at@[k] == sa_init[k]);
        } else if k < plan.loop_hdr_pc {
            assert(plan.sym_at@[k] == sa_pro[k]);
        } else if k < plan.loop_exit_pc {
            assert(plan.sym_at@[k] == sa_loop[k]);
        }
    }
}

} // verus!
