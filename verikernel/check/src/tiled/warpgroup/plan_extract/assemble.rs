//! Proof lemmas assembling `wg_pcs_valid` and `wg_cons_epi_valid` from
//! the 4 verified per-phase scan postconditions (all lifted onto `plan.sym_at@`).
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::sym::*;
use super::super::sym_step::*;
use super::super::{WgEpiloguePlan, WgPcs, WgPlan};
use super::helpers::*;
use super::prescan::*;
use super::scan_cons::*;
use super::scan_epi::*;
use super::scan_prod::*;
use super::scan_prologue::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Bundle PC field equality between `RawWgSkeleton` and `WgPcs`.
pub(super) open spec fn pcs_match_raw(pcs: WgPcs, raw: RawWgSkeleton) -> bool {
    &&& pcs.init_bra_pc == raw.init_bra_pc && pcs.init_fence_pc == raw.init_fence_pc
    &&& pcs.init_join_pc == raw.init_join_pc && pcs.bar_sync_pc == raw.bar_sync_pc
    &&& pcs.split_bra_pc == raw.split_bra_pc && pcs.prod_dec_pc == raw.prod_dec_pc
    &&& pcs.prod_hdr_pc == raw.prod_hdr_pc && pcs.prod_cond_bra_pc == raw.prod_cond_bra_pc
    &&& pcs.prod_wait_label_pc == raw.prod_wait_label_pc && pcs.prod_wait_pc == raw.prod_wait_pc
    &&& pcs.prod_wait_bra_pc == raw.prod_wait_bra_pc && pcs.prod_leader_bra_pc
        == raw.prod_leader_bra_pc
    &&& pcs.prod_tma_a_pc == raw.prod_tma_a_pc && pcs.prod_tma_b_pc == raw.prod_tma_b_pc
    &&& pcs.prod_tx_pc == raw.prod_tx_pc && pcs.prod_skip_label_pc == raw.prod_skip_label_pc
    &&& pcs.prod_back_bra_pc == raw.prod_back_bra_pc && pcs.prod_exit_label_pc
        == raw.prod_exit_label_pc
    &&& pcs.prod_done_bra_pc == raw.prod_done_bra_pc && pcs.cons_label_pc == raw.cons_label_pc
    &&& pcs.cons_inc_pc == raw.cons_inc_pc && pcs.cons_hdr_pc == raw.cons_hdr_pc
    &&& pcs.cons_cond_bra_pc == raw.cons_cond_bra_pc && pcs.cons_wait_label_pc
        == raw.cons_wait_label_pc
    &&& pcs.cons_wait_pc == raw.cons_wait_pc && pcs.cons_wait_bra_pc == raw.cons_wait_bra_pc
    &&& pcs.cons_wgmma_fence_pc == raw.cons_wgmma_fence_pc && pcs.cons_commit_pc
        == raw.cons_commit_pc
    &&& pcs.cons_wgmma_wait_pc == raw.cons_wgmma_wait_pc && pcs.cons_arr_empty_pc
        == raw.cons_arr_empty_pc
    &&& pcs.cons_back_bra_pc == raw.cons_back_bra_pc && pcs.cons_exit_label_pc
        == raw.cons_exit_label_pc
    &&& pcs.done_label_pc == raw.done_label_pc && pcs.ret_pc == raw.ret_pc
}

/// Prove well-formedness across every PC `0..lines.len()` from the 4 lifted phase summaries.
pub(super) proof fn lemma_all_syms_wf(
    ctx: ScanCtx,
    p: &KernelProgram,
    raw: RawWgSkeleton,
    plan: WgPlan,
)
    requires
        ctx.lay == plan.layout && ctx.epi_off == wg_plan_epi_off(plan) && ctx.c_pid
            == wg_plan_c_param_id(plan),
        raw.layout == plan.layout && pcs_match_raw(plan.pcs, raw),
        prologue_scan_ok(ctx, p, kernel_lines(p), raw, plan.pcs.init_sites@, plan.sym_at@),
        prod_scan_ok(ctx, p, kernel_lines(p), raw, plan.sym_at@),
        cons_main_ok(
            ctx,
            p,
            kernel_lines(p),
            raw,
            plan.sym_at@,
            (plan.pcs.cons_acc_regs@, plan.pcs.cons_wgmma_pcs@),
        ),
        cons_epi_ok(
            ctx,
            p,
            kernel_lines(p),
            raw,
            plan.sym_at@,
            (plan.pcs.cons_acc_regs@, plan.epilogue),
        ),
    ensures
        plan.sym_at@.len() == kernel_lines(p).len(),
        forall|pc: int|
            0 <= pc < kernel_lines(p).len() ==> {
                &&& (#[trigger] plan.sym_at@[pc]).r.len() == p.reg_r_count as nat
                &&& plan.sym_at@[pc].rd.len() == p.reg_rd_count as nat
                &&& plan.sym_at@[pc].p.len() == p.reg_p_count as nat
                &&& wg_sym_file_wf(ctx.lay, ctx.epi_off, plan.sym_at@[pc])
            },
{
    let lines = kernel_lines(p);
    let sym = plan.sym_at@;
    assert(sym.len() == lines.len() && raw_pcs_ordered(raw, lines.len())) by {
        reveal(cons_epi_ok);
    };
    assert forall|pc: int| 0 <= pc < lines.len() implies {
        &&& (#[trigger] sym[pc]).r.len() == p.reg_r_count as nat
        &&& sym[pc].rd.len() == p.reg_rd_count as nat
        &&& sym[pc].p.len() == p.reg_p_count as nat
        &&& wg_sym_file_wf(ctx.lay, ctx.epi_off, sym[pc])
    } by {
        if pc <= raw.split_bra_pc as int {
            reveal(prologue_scan_ok);
        } else if pc < raw.cons_label_pc as int {
            reveal(prod_scan_ok);
        } else if pc <= raw.cons_exit_label_pc as int {
            reveal(cons_main_ok);
        } else {
            reveal(cons_epi_ok);
        }
    };
}

/// Extract the `TmaStoreS2g` `epi_bar_init_pc` clause from `prologue_scan_ok`.
pub(super) open spec fn epi_bar_init_clause(ctx: ScanCtx, p: &KernelProgram, plan: WgPlan) -> bool {
    let lay = ctx.lay;
    let pcs = plan.pcs;
    let lines = kernel_lines(p);
    let sym = plan.sym_at@;
    match plan.epilogue {
        WgEpiloguePlan::GlobalStore { .. } => true,
        WgEpiloguePlan::TmaStoreS2g { epi_bar_region, epi_bar_init_pc, .. } => (
        pcs.init_bra_pc as int) < (epi_bar_init_pc as int) < (pcs.init_fence_pc as int) && (forall|
            k: int,
        |
            0 <= k < pcs.init_sites@.len() ==> (#[trigger] pcs.init_sites@[k]).pc
                != epi_bar_init_pc) && lines[epi_bar_init_pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MbarrierInit {
                target: MbarTarget::StaticRegion { region_id: epi_bar_region },
                expected_arrivals: lay.cons_threads() as u32,
            },
        }) && sym[epi_bar_init_pc as int + 1] == sym[epi_bar_init_pc as int],
    }
}

pub(super) proof fn lemma_epi_bar_init_from_prologue(
    ctx: ScanCtx,
    p: &KernelProgram,
    raw: RawWgSkeleton,
    plan: WgPlan,
)
    requires
        ctx.lay == plan.layout && ctx.epi_off == wg_plan_epi_off(plan) && ctx.c_pid
            == wg_plan_c_param_id(plan),
        raw.layout == plan.layout && pcs_match_raw(plan.pcs, raw),
        epi_matches_raw(raw.epi_tma, plan.epilogue),
        prologue_scan_ok(ctx, p, kernel_lines(p), raw, plan.pcs.init_sites@, plan.sym_at@),
    ensures
        epi_bar_init_clause(ctx, p, plan),
{
    reveal(prologue_scan_ok);
}

/// Assemble `wg_pcs_valid` purely on `plan.sym_at@` (zero duplicate sequence rewriting).
pub(super) proof fn lemma_assemble_wg_pcs(
    ctx: ScanCtx,
    spl: (&OpSpec, &KernelProgram, &CoreLaunch),
    raw: RawWgSkeleton,
    plan: WgPlan,
)
    requires
        ctx.lay == plan.layout && ctx.epi_off == wg_plan_epi_off(plan) && ctx.c_pid
            == wg_plan_c_param_id(plan),
        raw.layout == plan.layout && pcs_match_raw(plan.pcs, raw),
        epi_matches_raw(raw.epi_tma, plan.epilogue),
        plan.sym_at@[raw.cons_label_pc as int] == plan.sym_at@[raw.split_bra_pc as int],
        plan.sym_at@.len() == kernel_lines(spl.1).len(),
        forall|pc: int|
            0 <= pc < kernel_lines(spl.1).len() ==> {
                &&& (#[trigger] plan.sym_at@[pc]).r.len() == spl.1.reg_r_count as nat
                &&& plan.sym_at@[pc].rd.len() == spl.1.reg_rd_count as nat
                &&& plan.sym_at@[pc].p.len() == spl.1.reg_p_count as nat
                &&& wg_sym_file_wf(ctx.lay, ctx.epi_off, plan.sym_at@[pc])
            },
        prologue_scan_ok(ctx, spl.1, kernel_lines(spl.1), raw, plan.pcs.init_sites@, plan.sym_at@),
        prod_scan_ok(ctx, spl.1, kernel_lines(spl.1), raw, plan.sym_at@),
    ensures
        wg_pcs_valid(spl.0, spl.1, spl.2, plan),
{
    reveal(prologue_scan_ok);
    reveal(prod_scan_ok);
    reveal(wg_pcs_valid);
}

proof fn lemma_assemble_wg_epi_global(
    ctx: ScanCtx,
    spl: (&OpSpec, &KernelProgram, &CoreLaunch),
    raw: RawWgSkeleton,
    plan: WgPlan,
)
    requires
        ctx.lay == plan.layout && ctx.epi_off == wg_plan_epi_off(plan) && ctx.c_pid
            == wg_plan_c_param_id(plan),
        raw.layout == plan.layout && pcs_match_raw(plan.pcs, raw),
        plan.epilogue is GlobalStore && raw.epi_tma is None,
        cons_main_ok(
            ctx,
            spl.1,
            kernel_lines(spl.1),
            raw,
            plan.sym_at@,
            (plan.pcs.cons_acc_regs@, plan.pcs.cons_wgmma_pcs@),
        ),
        cons_epi_ok(
            ctx,
            spl.1,
            kernel_lines(spl.1),
            raw,
            plan.sym_at@,
            (plan.pcs.cons_acc_regs@, plan.epilogue),
        ),
    ensures
        wg_cons_epi_valid(spl.0, spl.1, spl.2, plan),
{
    reveal(cons_main_ok);
    reveal(cons_epi_ok);
    reveal(wg_cons_epi_valid);
}

proof fn lemma_assemble_wg_epi_tma(
    ctx: ScanCtx,
    spl: (&OpSpec, &KernelProgram, &CoreLaunch),
    raw: RawWgSkeleton,
    plan: WgPlan,
)
    requires
        ctx.lay == plan.layout && ctx.epi_off == wg_plan_epi_off(plan) && ctx.c_pid
            == wg_plan_c_param_id(plan),
        raw.layout == plan.layout && pcs_match_raw(plan.pcs, raw),
        plan.epilogue is TmaStoreS2g && epi_matches_raw(raw.epi_tma, plan.epilogue),
        epi_bar_init_clause(ctx, spl.1, plan),
        cons_main_ok(
            ctx,
            spl.1,
            kernel_lines(spl.1),
            raw,
            plan.sym_at@,
            (plan.pcs.cons_acc_regs@, plan.pcs.cons_wgmma_pcs@),
        ),
        cons_epi_ok(
            ctx,
            spl.1,
            kernel_lines(spl.1),
            raw,
            plan.sym_at@,
            (plan.pcs.cons_acc_regs@, plan.epilogue),
        ),
    ensures
        wg_cons_epi_valid(spl.0, spl.1, spl.2, plan),
{
    reveal(cons_main_ok);
    reveal(cons_epi_ok);
    reveal(wg_cons_epi_valid);
}

/// Assemble `wg_cons_epi_valid` purely on `plan.sym_at@` (zero duplicate sequence rewriting).
pub(super) proof fn lemma_assemble_wg_epi(
    ctx: ScanCtx,
    spl: (&OpSpec, &KernelProgram, &CoreLaunch),
    raw: RawWgSkeleton,
    plan: WgPlan,
)
    requires
        ctx.lay == plan.layout && ctx.epi_off == wg_plan_epi_off(plan) && ctx.c_pid
            == wg_plan_c_param_id(plan),
        raw.layout == plan.layout && pcs_match_raw(plan.pcs, raw),
        epi_matches_raw(raw.epi_tma, plan.epilogue),
        epi_bar_init_clause(ctx, spl.1, plan),
        plan.sym_at@[raw.cons_label_pc as int] == plan.sym_at@[raw.split_bra_pc as int],
        cons_main_ok(
            ctx,
            spl.1,
            kernel_lines(spl.1),
            raw,
            plan.sym_at@,
            (plan.pcs.cons_acc_regs@, plan.pcs.cons_wgmma_pcs@),
        ),
        cons_epi_ok(
            ctx,
            spl.1,
            kernel_lines(spl.1),
            raw,
            plan.sym_at@,
            (plan.pcs.cons_acc_regs@, plan.epilogue),
        ),
    ensures
        wg_cons_epi_valid(spl.0, spl.1, spl.2, plan),
{
    if plan.epilogue is GlobalStore {
        lemma_assemble_wg_epi_global(ctx, spl, raw, plan);
    } else {
        lemma_assemble_wg_epi_tma(ctx, spl, raw, plan);
    }
}

} // verus!
