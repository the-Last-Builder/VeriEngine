//! Static plan extraction for warp-specialized WGMMA contraction kernels.
//! Zero kernel-name matching; hint-guided via `advice::Plan` with deterministic
//! structural fallback when `!guided_only` (Concurrency Hint Ablation v2).
mod assemble;
mod check_layout;
mod helpers;
mod prescan;
mod scan_cons;
mod scan_cons_head;
mod scan_epi;
mod scan_epi_tma;
mod scan_epi_tma_st;
mod scan_prod;
mod scan_prod_head;
mod scan_prologue;
mod scan_prologue_init;
mod sym_walk;

use self::assemble::*;
use self::check_layout::*;
use self::helpers::*;
use self::prescan::*;
use self::scan_cons::*;
use self::scan_epi::*;
use self::scan_prod::*;
use self::scan_prologue::*;
use super::plan_valid::*;
use super::sym::*;
use super::{WgExtractStats, WgPcs, WgPlan};
use crate::advice;
use crate::tiled::contraction::match_contraction_spec;
use verikernel_format::hint::{HintScope, TargetSlice};
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Inspect advisory `advice::Plan` with direct `O(1)` `p.body` lookup on the hinted
/// warpgroup `KernelStmt::If` split, counting strictly executed loop iterations.
fn inspect_hints(p: &KernelProgram, advice_plan: &advice::Plan) -> (WgExtractStats, Option<u32>) {
    let mut st = WgExtractStats::empty();
    if advice_plan.issue.is_some() {
        return (st, None);
    }
    let mut split_stmt: Option<u32> = None;
    let mut i: usize = 0;
    while i < advice_plan.reads_from.len()
        invariant
            0 <= i <= advice_plan.reads_from@.len(),
        decreases advice_plan.reads_from@.len() - i,
    {
        st.stmt_scans = st.stmt_scans.saturating_add(1);
        let rf = advice_plan.reads_from[i];
        if rf.generation_stride == 1 && rf.generation_offset == 0 && rf.producer_statement
            == rf.consumer_statement && (rf.producer_statement as usize) < p.body.len() {
            match &p.body[rf.producer_statement as usize] {
                KernelStmt::If { then_body, else_body, .. } if !then_body.is_empty()
                    && !else_body.is_empty() => {
                    st.used_hint_reads_from = true;
                    st.used_hint_split = true;
                    split_stmt = Some(rf.producer_statement);
                },
                _ => {},
            }
        }
        i += 1;
    }
    let mut cons_iv_hint: Option<u32> = None;
    let mut j: usize = 0;
    while j < advice_plan.scoped.len()
        invariant
            0 <= j <= advice_plan.scoped@.len(),
        decreases advice_plan.scoped@.len() - j,
    {
        st.stmt_scans = st.stmt_scans.saturating_add(1);
        let sc = advice_plan.scoped[j];
        if Some(sc.statement) == split_stmt && matches!(sc.scope, HintScope::TopLevel) {
            if let TargetSlice::RecurrencePrefix { iv } = sc.slice {
                st.used_hint_scoped = true;
                cons_iv_hint = Some(iv.id);
            }
        }
        j += 1;
    }
    let mut k: usize = 0;
    while k < advice_plan.tracks.len()
        invariant
            0 <= k <= advice_plan.tracks@.len(),
        decreases advice_plan.tracks@.len() - k,
    {
        st.stmt_scans = st.stmt_scans.saturating_add(1);
        if Some(advice_plan.tracks[k].loop_statement) == split_stmt {
            st.used_hint_track = true;
        }
        k += 1;
    }
    let complete = st.used_hint_split && st.used_hint_reads_from && st.used_hint_scoped
        && st.used_hint_track;
    (
        st,
        if complete {
            cons_iv_hint
        } else {
            None
        },
    )
}

/// Unguided linear scan over `p.body` locating the two-arm warpgroup `KernelStmt::If`
/// split when advisory hints are absent or rejected, counting each iteration executed.
fn find_unhinted_split_stmt(p: &KernelProgram, scans: &mut u64) -> Option<usize> {
    let mut idx: usize = 0;
    while idx < p.body.len()
        invariant
            0 <= idx <= p.body@.len(),
        decreases p.body@.len() - idx,
    {
        *scans = scans.saturating_add(1);
        match &p.body[idx] {
            KernelStmt::If { then_body, else_body, .. } if !then_body.is_empty()
                && !else_body.is_empty() => {
                return Some(idx);
            },
            _ => {},
        }
        idx += 1;
    }
    None
}

/// Core extraction and symbolic verification pipeline parameterized by optional
/// consumer IV register hint `cons_iv_hint`.
fn extract_with_iv_hint(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ast: &VerifiedPtxModule,
    cons_iv_hint: Option<u32>,
    scans: &mut u64,
) -> (out: Option<WgPlan>)
    requires
        verikernel_model::spec_ast_refines_program(*l, *p, *ast),
        ast.lines@ == kernel_lines(p),
    ensures
        out is Some ==> wg_plan_valid(s, p, l, out->Some_0),
{
    let cs = match match_contraction_spec(s) {
        Some(v) => v,
        None => return None,
    };
    let skel = match prescan_skeleton(p, l, &cs, &ast.lines, cons_iv_hint, scans) {
        Some(v) => v,
        None => return None,
    };
    let err = match check_prelude_and_err(s, p, l, ast, &cs, &skel.layout) {
        Some(v) => v,
        None => return None,
    };
    if !check_layout_valid(l, &skel) {
        return None;
    }
    let (epi_off, c_pid) = match skel.epi_tma {
        Some(et) => (et.epi_off, Some(et.c_param_id)),
        None => (0u32, None),
    };
    let sctx = ScanCtx { lay: skel.layout, epi_off, c_pid };
    let (init_sites, mut syms, at_split) = match verify_prologue(sctx, p, &ast.lines, &skel) {
        Some(v) => v,
        None => return None,
    };
    let ghost s_prol = sym_vec_view(syms@);
    if !verify_producer_loop(sctx, p, &ast.lines, &skel, &mut syms, &at_split) {
        return None;
    }
    let ghost s_prod = sym_vec_view(syms@);
    let cmain = match verify_consumer_mainloop(sctx, p, &ast.lines, &skel, &mut syms, at_split) {
        Some(v) => v,
        None => return None,
    };
    let ghost s_cons = sym_vec_view(syms@);
    let epilogue = match verify_consumer_epilogue(
        sctx,
        p,
        &ast.lines,
        &skel,
        &mut syms,
        &cmain.acc_regs,
    ) {
        Some(v) => v,
        None => return None,
    };
    let pcs = WgPcs {
        init_bra_pc: skel.init_bra_pc,
        init_sites,
        init_fence_pc: skel.init_fence_pc,
        init_join_pc: skel.init_join_pc,
        bar_sync_pc: skel.bar_sync_pc,
        split_bra_pc: skel.split_bra_pc,
        prod_dec_pc: skel.prod_dec_pc,
        prod_hdr_pc: skel.prod_hdr_pc,
        prod_cond_bra_pc: skel.prod_cond_bra_pc,
        prod_wait_label_pc: skel.prod_wait_label_pc,
        prod_wait_pc: skel.prod_wait_pc,
        prod_wait_bra_pc: skel.prod_wait_bra_pc,
        prod_leader_bra_pc: skel.prod_leader_bra_pc,
        prod_tma_a_pc: skel.prod_tma_a_pc,
        prod_tma_b_pc: skel.prod_tma_b_pc,
        prod_tx_pc: skel.prod_tx_pc,
        prod_skip_label_pc: skel.prod_skip_label_pc,
        prod_back_bra_pc: skel.prod_back_bra_pc,
        prod_exit_label_pc: skel.prod_exit_label_pc,
        prod_done_bra_pc: skel.prod_done_bra_pc,
        cons_label_pc: skel.cons_label_pc,
        cons_inc_pc: skel.cons_inc_pc,
        cons_acc_regs: cmain.acc_regs,
        cons_hdr_pc: skel.cons_hdr_pc,
        cons_cond_bra_pc: skel.cons_cond_bra_pc,
        cons_wait_label_pc: skel.cons_wait_label_pc,
        cons_wait_pc: skel.cons_wait_pc,
        cons_wait_bra_pc: skel.cons_wait_bra_pc,
        cons_wgmma_fence_pc: skel.cons_wgmma_fence_pc,
        cons_wgmma_pcs: cmain.wgmma_pcs,
        cons_commit_pc: skel.cons_commit_pc,
        cons_wgmma_wait_pc: skel.cons_wgmma_wait_pc,
        cons_arr_empty_pc: skel.cons_arr_empty_pc,
        cons_back_bra_pc: skel.cons_back_bra_pc,
        cons_exit_label_pc: skel.cons_exit_label_pc,
        done_label_pc: skel.done_label_pc,
        ret_pc: skel.ret_pc,
    };
    let ghost sym_seq: Seq<WgSymFile> = sym_vec_view(syms@);
    let plan = WgPlan { cs, err, layout: skel.layout, pcs, epilogue, sym_at: Ghost(sym_seq) };
    proof {
        assert(forall|k: int|
            0 <= k <= skel.split_bra_pc as int ==> #[trigger] sym_seq[k] == s_prol[k]);
        assert(forall|k: int|
            0 <= k < skel.cons_label_pc as int ==> #[trigger] sym_seq[k] == s_prod[k]);
        assert(forall|k: int|
            0 <= k <= skel.cons_exit_label_pc as int ==> #[trigger] sym_seq[k] == s_cons[k]);
        assert(sym_seq[skel.cons_label_pc as int] == sym_seq[skel.split_bra_pc as int]);
        lemma_lift_prologue_ok(sctx, p, ast.lines@, skel, plan.pcs.init_sites@, (s_prol, sym_seq));
        lemma_lift_prod_ok(sctx, p, ast.lines@, skel, (s_prod, sym_seq));
        lemma_lift_cons_ok(
            sctx,
            p,
            ast.lines@,
            skel,
            (plan.pcs.cons_acc_regs@, plan.pcs.cons_wgmma_pcs@),
            (s_cons, sym_seq),
        );
        assert(wg_prelude_valid(s, p, l, plan)) by {
            reveal(wg_prelude_valid);
        };
        assert(wg_layout_valid(s, p, l, plan)) by {
            reveal(wg_layout_valid);
        };
        lemma_all_syms_wf(sctx, p, skel, plan);
        lemma_epi_bar_init_from_prologue(sctx, p, skel, plan);
        lemma_assemble_wg_pcs(sctx, (s, p, l), skel, plan);
        lemma_assemble_wg_epi(sctx, (s, p, l), skel, plan);
        reveal(wg_plan_valid);
    }
    Some(plan)
}

/// Extract and validate a `WgPlan` from `(s, p, l, ast, advice_plan)`.
/// Returns deterministic extraction work counters for Concurrency Hint Ablation v2,
/// falling back cleanly to unhinted extraction on `!guided_only` whenever any
/// advisory hint is absent, rejected, or fails to validate (Strong Hint Erasure).
pub(crate) fn extract_warpgroup_plan(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ast: &VerifiedPtxModule,
    advice_plan: &advice::Plan,
    guided_only: bool,
) -> (res: (Option<WgPlan>, WgExtractStats))
    requires
        verikernel_model::spec_ast_refines_program(*l, *p, *ast),
        ast.lines@ == kernel_lines(p),
    ensures
        res.0 is Some ==> wg_plan_valid(s, p, l, res.0->Some_0),
{
    let (mut stats, cons_iv_hint) = inspect_hints(p, advice_plan);
    let hints_complete = stats.used_hint_split && stats.used_hint_reads_from
        && stats.used_hint_scoped && stats.used_hint_track;
    if hints_complete {
        if let Some(plan) = extract_with_iv_hint(
            s,
            p,
            l,
            ast,
            cons_iv_hint,
            &mut stats.stmt_scans,
        ) {
            return (Some(plan), stats);
        }
        if guided_only {
            return (None, stats);
        }
        stats.fallback_scans = 1;
        if find_unhinted_split_stmt(p, &mut stats.stmt_scans).is_none() {
            return (None, stats);
        }
        return (extract_with_iv_hint(s, p, l, ast, None, &mut stats.stmt_scans), stats);
    }
    if guided_only {
        return (None, stats);
    }
    stats.fallback_scans = 1;
    if find_unhinted_split_stmt(p, &mut stats.stmt_scans).is_none() {
        return (None, stats);
    }
    (extract_with_iv_hint(s, p, l, ast, None, &mut stats.stmt_scans), stats)
}

} // verus!
