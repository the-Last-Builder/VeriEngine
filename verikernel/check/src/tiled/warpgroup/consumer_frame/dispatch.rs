//! Instruction classification for consumer transitions.
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::slot_ownership::*;
use super::super::sym::*;
use super::super::sym_step::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use super::cons_wgmma_sync::*;
use super::pure_step_uniq::*;
pub use super::scope::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn issue_pc(plan: WgPlan, pc: nat) -> bool {
    exists|k: int|
        0 <= k < plan.pcs.cons_wgmma_pcs@.len() && (#[trigger] plan.pcs.cons_wgmma_pcs@[k]) == pc
}

pub open spec fn matrix_pc(plan: WgPlan, pc: nat) -> bool {
    match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g { stmatrix_sites, .. } => exists|i: int|
            0 <= i < stmatrix_sites@.len() && (#[trigger] stmatrix_sites@[i]).pc == pc,
        _ => false,
    }
}

pub proof fn lemma_pure_scope(ctx: WgCtx, plan: WgPlan, pc: int)
    requires
        ctx.lines()[pc] is Inst,
        exists|next: WgSymFile| #[trigger]
            wg_step_sym_inst(
                plan.layout,
                wg_plan_epi_off(plan),
                wg_plan_c_param_id(plan),
                plan.sym_at@[pc],
                ctx.lines()[pc]->Inst_inst,
                next,
            ),
    ensures
        !(ctx.lines()[pc]->Inst_inst is BulkWaitGroup),
        !line_in_scope(ctx.lines()[pc], CollectiveScope::Block),
        !line_in_scope(ctx.lines()[pc], CollectiveScope::Warp),
        !line_in_scope(ctx.lines()[pc], CollectiveScope::Warpgroup),
{
    let next = choose|next: WgSymFile| #[trigger]
        wg_step_sym_inst(
            plan.layout,
            wg_plan_epi_off(plan),
            wg_plan_c_param_id(plan),
            plan.sym_at@[pc],
            ctx.lines()[pc]->Inst_inst,
            next,
        );
    lemma_wg_pure_sym_props(
        plan.layout,
        wg_plan_epi_off(plan),
        wg_plan_c_param_id(plan),
        plan.sym_at@[pc],
        ctx.lines()[pc]->Inst_inst,
        next,
    );
}

/// All conditional backedges retry a barrier. All other loop backedges return to the header.
pub open spec fn branch_targets(ctx: WgCtx, plan: WgPlan, pc: nat) -> bool {
    let p = plan.pcs;
    let lines = ctx.lines();
    match lines[pc as int] {
        FlatPtxLine::Branch { target_label } => {
            let dst = spec_find_label(lines, target_label);
            (pc == p.prod_back_bra_pc && dst == Some(p.prod_hdr_pc as nat)) || (pc
                == p.prod_done_bra_pc && dst == Some(p.done_label_pc as nat)) || (pc
                == p.cons_back_bra_pc && dst == Some(p.cons_hdr_pc as nat))
        },
        FlatPtxLine::BranchIf { pred, negated, target_label } => {
            let dst = spec_find_label(lines, target_label);
            (pc == p.init_bra_pc && dst == Some(p.init_join_pc as nat)) || (pc == p.split_bra_pc
                && dst == Some(p.cons_label_pc as nat)) || (pc == p.prod_leader_bra_pc && dst
                == Some(p.prod_skip_label_pc as nat)) || (pc == p.prod_cond_bra_pc && dst == Some(
                p.prod_exit_label_pc as nat,
            )) || (pc == p.cons_cond_bra_pc && dst == Some(p.cons_exit_label_pc as nat)) || (pc
                == p.prod_wait_bra_pc && negated && pred == wg_wait_pred(lines, p.prod_wait_pc)
                && dst == Some(p.prod_wait_label_pc as nat)) || (pc == p.cons_wait_bra_pc && negated
                && pred == wg_wait_pred(lines, p.cons_wait_pc) && dst == Some(
                p.cons_wait_label_pc as nat,
            )) || match plan.epilogue {
                WgEpiloguePlan::TmaStoreS2g {
                    wait_bra_pc,
                    wait_pc,
                    wait_label_pc,
                    leader_bra_pc,
                    skip_label_pc,
                    ..
                } => (pc == wait_bra_pc && negated && pred == wg_wait_pred(lines, wait_pc) && dst
                    == Some(wait_label_pc as nat)) || (pc == leader_bra_pc && dst == Some(
                    skip_label_pc as nat,
                )),
                _ => false,
            }
        },
        FlatPtxLine::Inst {
            inst: KernelInst::BulkWaitGroup { .. },
        } => plan.epilogue matches WgEpiloguePlan::TmaStoreS2g { bulk_wait_pc, .. } && pc
            == bulk_wait_pc,
        _ => true,
    }
}

#[verifier::rlimit(40)]
pub proof fn lemma_consumer_pc(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
    ensures
        ({
            let pcs = plan.pcs;
            let pc = pre.threads[t].pc;
            let line = ctx.lines()[pc as int];
            &&& pre.threads.len() == ctx.n_threads()
            &&& (pcs.bar_sync_pc < pc <= pcs.split_bra_pc || pcs.cons_label_pc <= pc <= pcs.ret_pc)
            &&& pcs.cons_label_pc + 1 == pcs.cons_inc_pc
            &&& pcs.cons_wait_label_pc + 1 == pcs.cons_wait_pc && pcs.cons_wait_pc + 1
                == pcs.cons_wait_bra_pc
            &&& pcs.cons_back_bra_pc + 1 == pcs.cons_exit_label_pc && pcs.done_label_pc + 1
                == pcs.ret_pc
            &&& (line is Ret <==> pc == pcs.ret_pc)
            &&& branch_targets(ctx, plan, pc)
            &&& (line matches FlatPtxLine::Inst {
                inst: KernelInst::BulkWaitGroup { max_pending, .. },
            } ==> max_pending <= 7)
            &&& !line_in_scope(line, CollectiveScope::Block)
            &&& (line_in_scope(line, CollectiveScope::Warp) <==> matrix_pc(plan, pc))
            &&& (line_in_scope(line, CollectiveScope::Warpgroup) <==> pc == pcs.cons_inc_pc || pc
                == pcs.cons_wgmma_fence_pc || pc == pcs.cons_commit_pc || pc
                == pcs.cons_wgmma_wait_pc || issue_pc(plan, pc))
        }),
{
    hide(wg_step_sym_inst);
    lemma_cons_wg_pc_order(ctx, plan);
    let pcs = plan.pcs;
    let pc = pre.threads[t].pc;
    assert(pre.threads.len() == ctx.n_threads() && (pcs.bar_sync_pc < pc <= pcs.split_bra_pc
        || pcs.cons_label_pc <= pc <= pcs.ret_pc)) by {
        reveal(wg_cta_inv);
        reveal(wg_cons_inv);
        reveal(wg_prologue_inv);
        assert(pre.threads[128 + (t - 128)] == pre.threads[t]);
    }
    assert(pcs.cons_label_pc + 1 == pcs.cons_inc_pc && pcs.cons_wait_label_pc + 1
        == pcs.cons_wait_pc && pcs.cons_wait_pc + 1 == pcs.cons_wait_bra_pc && pcs.cons_back_bra_pc
        + 1 == pcs.cons_exit_label_pc && pcs.done_label_pc + 1 == pcs.ret_pc) by {
        reveal(wg_plan_valid);
        reveal(wg_pcs_valid);
    }
    super::cons_helpers::lemma_epi_pcs_after_exit(ctx, plan);
    if matrix_pc(plan, pc) {
        let sites = plan.epilogue->TmaStoreS2g_stmatrix_sites@;
        let i = choose|i: int| 0 <= i < sites.len() && (#[trigger] sites[i]).pc == pc;
        assert(pcs.cons_exit_label_pc < sites[i].pc < pcs.done_label_pc);
    }
    if issue_pc(plan, pc) {
        let k = choose|k: int|
            0 <= k < pcs.cons_wgmma_pcs@.len() && (#[trigger] pcs.cons_wgmma_pcs@[k]) == pc;
        assert(pcs.cons_wgmma_fence_pc < pcs.cons_wgmma_pcs@[k] < pcs.cons_commit_pc);
    }
    let p = pc as int;
    if (pcs.bar_sync_pc < pc < pcs.split_bra_pc) || (pcs.cons_inc_pc < pc < pcs.cons_hdr_pc) || (
    pcs.cons_hdr_pc < pc < pcs.cons_cond_bra_pc) || (pcs.cons_cond_bra_pc < pc
        < pcs.cons_wait_label_pc) || (pcs.cons_wait_bra_pc < pc < pcs.cons_wgmma_fence_pc) || (
    pcs.cons_wgmma_fence_pc < pc < pcs.cons_commit_pc && !issue_pc(plan, pc)) || (
    pcs.cons_arr_empty_pc < pc < pcs.cons_back_bra_pc) {
        super::cons_loop_pure::lemma_cons_pure_pc_info(ctx, plan, p);
        let next = choose|next: WgSymFile| #[trigger]
            wg_step_sym_inst(
                plan.layout,
                wg_plan_epi_off(plan),
                wg_plan_c_param_id(plan),
                plan.sym_at@[p],
                ctx.lines()[p]->Inst_inst,
                next,
            ) && if p + 1 == pcs.cons_hdr_pc {
                wg_loop_entry_ok(next, plan.sym_at@[p + 1], false)
            } else {
                next == plan.sym_at@[p + 1]
            };
        lemma_pure_scope(ctx, plan, p);
    } else if pcs.cons_exit_label_pc < pc < pcs.done_label_pc {
        lemma_epi_scope(ctx, plan, pc);
    } else if pc == pcs.split_bra_pc || pc == pcs.cons_label_pc || pc == pcs.cons_hdr_pc || pc
        == pcs.cons_cond_bra_pc || pc == pcs.cons_wait_label_pc || pc == pcs.cons_wait_bra_pc || pc
        == pcs.cons_back_bra_pc || pc == pcs.cons_exit_label_pc || pc == pcs.done_label_pc {
        super::cons_loop_ctrl::lemma_cons_ctrl_pc_info(ctx, plan, p);
    } else if pc == pcs.ret_pc {
        reveal(wg_plan_valid);
        reveal(wg_pcs_valid);
    } else {
        lemma_collective_pc(ctx, plan, pc);
    }
}

proof fn lemma_collective_pc(ctx: WgCtx, plan: WgPlan, pc: nat)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        ({
            let pcs = plan.pcs;
            pc == pcs.cons_inc_pc || pc == pcs.cons_wait_pc || pc == pcs.cons_wgmma_fence_pc || pc
                == pcs.cons_commit_pc || pc == pcs.cons_wgmma_wait_pc || pc == pcs.cons_arr_empty_pc
                || issue_pc(plan, pc)
        }),
    ensures
        ({
            let pcs = plan.pcs;
            let line = ctx.lines()[pc as int];
            &&& line is Inst && !(line->Inst_inst is BulkWaitGroup)
            &&& !line_in_scope(line, CollectiveScope::Block)
            &&& !line_in_scope(line, CollectiveScope::Warp)
            &&& (line_in_scope(line, CollectiveScope::Warpgroup) <==> pc != pcs.cons_wait_pc && pc
                != pcs.cons_arr_empty_pc)
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    let pcs = plan.pcs;
    reveal(wg_plan_valid);
    reveal(wg_cons_epi_valid);
    if issue_pc(plan, pc) {
        let k = choose|k: int|
            0 <= k < pcs.cons_wgmma_pcs@.len() && (#[trigger] pcs.cons_wgmma_pcs@[k]) == pc;
        assert(line_in_scope(
            ctx.lines()[pcs.cons_wgmma_pcs@[k] as int],
            CollectiveScope::Warpgroup,
        ));
    }
}

#[verifier::rlimit(40)]
proof fn lemma_epi_scope(ctx: WgCtx, plan: WgPlan, pc: nat)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        plan.pcs.cons_exit_label_pc < pc < plan.pcs.done_label_pc,
    ensures
        ({
            let line = ctx.lines()[pc as int];
            &&& !(line is Ret)
            &&& !line_in_scope(line, CollectiveScope::Block)
            &&& !line_in_scope(line, CollectiveScope::Warpgroup)
            &&& (line_in_scope(line, CollectiveScope::Warp) <==> matrix_pc(plan, pc))
            &&& branch_targets(ctx, plan, pc)
            &&& (line matches FlatPtxLine::Inst {
                inst: KernelInst::BulkWaitGroup { max_pending, .. },
            } ==> max_pending <= 7)
        }),
{
    hide(wg_step_sym_inst);
    lemma_cons_wg_pc_order(ctx, plan);
    let pcs = plan.pcs;
    super::cons_helpers::lemma_epi_pcs_after_exit(ctx, plan);
    let p = pc as int;
    reveal(wg_plan_valid);
    reveal(wg_cons_epi_valid);
    match plan.epilogue {
        WgEpiloguePlan::TmaStoreS2g {
            stmatrix_sites,
            fence_pc,
            wait_bra_pc,
            leader_bra_pc,
            ..
        } => {
            if matrix_pc(plan, pc) {
                let ch = choose|ch: int|
                    0 <= ch < stmatrix_sites@.len() && (#[trigger] stmatrix_sites@[ch]).pc == pc;
                assert(line_in_scope(
                    ctx.lines()[stmatrix_sites@[ch].pc as int],
                    CollectiveScope::Warp,
                ));
            } else if pc < fence_pc || wait_bra_pc < pc < leader_bra_pc {
                assert forall|ch: int| 0 <= ch < stmatrix_sites@.len() implies (
                #[trigger] stmatrix_sites@[ch]).pc as int != p by {}
                assert(ctx.lines()[p] is Inst);
                if ctx.lines()[p]->Inst_inst is CvtRnBf16x2F32 {
                    return;
                }
                assert(wg_step_sym_inst(
                    plan.layout,
                    wg_plan_epi_off(plan),
                    wg_plan_c_param_id(plan),
                    plan.sym_at@[p],
                    ctx.lines()[p]->Inst_inst,
                    plan.sym_at@[p + 1],
                ));
                lemma_pure_scope(ctx, plan, p);
            }
        },
        WgEpiloguePlan::GlobalStore { stores } => {
            if exists|i: int| 0 <= i < stores@.len() && (#[trigger] stores@[i]).pc == pc {
                let i = choose|i: int| 0 <= i < stores@.len() && (#[trigger] stores@[i]).pc == pc;
                assert(!line_in_scope(ctx.lines()[stores@[i].pc as int], CollectiveScope::Warp));
            } else if pcs.cons_exit_label_pc < pc < pcs.done_label_pc {
                assert forall|i: int| 0 <= i < stores@.len() implies (
                #[trigger] stores@[i]).pc as int != p by {}
                assert(ctx.lines()[p] is Inst);
                assert(wg_step_sym_inst(
                    plan.layout,
                    wg_plan_epi_off(plan),
                    wg_plan_c_param_id(plan),
                    plan.sym_at@[p],
                    ctx.lines()[p]->Inst_inst,
                    plan.sym_at@[p + 1],
                ));
                lemma_pure_scope(ctx, plan, p);
            }
        },
    }
}

pub proof fn lemma_issue_strict(plan: WgPlan, i: int, j: int)
    requires
        0 <= i < j < plan.pcs.cons_wgmma_pcs@.len(),
        forall|k: int|
            0 < k < plan.pcs.cons_wgmma_pcs@.len() ==> plan.pcs.cons_wgmma_pcs@[k - 1]
                < #[trigger] plan.pcs.cons_wgmma_pcs@[k],
    ensures
        plan.pcs.cons_wgmma_pcs@[i] < plan.pcs.cons_wgmma_pcs@[j],
    decreases j - i,
{
    if i + 1 < j {
        lemma_issue_strict(plan, i, j - 1);
    }
}

pub proof fn lemma_issue_index(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, wg: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        1 <= wg < plan.layout.n_wgs(),
        issue_pc(plan, pre.threads[128 * wg].pc),
    ensures
        g.wgmma_k[wg - 1] < plan.layout.k_steps,
        plan.pcs.cons_wgmma_pcs@[g.wgmma_k[wg - 1] as int] == pre.threads[128 * wg].pc,
{
    lemma_cons_wg_pc_order(ctx, plan);
    let pcs = plan.pcs;
    let pc = pre.threads[128 * wg].pc;
    let i = choose|i: int|
        0 <= i < pcs.cons_wgmma_pcs@.len() && (#[trigger] pcs.cons_wgmma_pcs@[i]) == pc;
    let k = g.wgmma_k[wg - 1] as int;
    assert(forall|j: int|
        0 < j < pcs.cons_wgmma_pcs@.len() ==> pcs.cons_wgmma_pcs@[j - 1]
            < #[trigger] pcs.cons_wgmma_pcs@[j]) by {
        reveal(wg_plan_valid);
        reveal(wg_cons_epi_valid);
    }
    reveal(wg_cta_inv);
    reveal(wg_cons_inv);
    assert(pre.threads[128 * (1 + (wg - 1)) + 0].pc == pc);
    if i < k - 1 {
        lemma_issue_strict(plan, i, k - 1);
    }
    if k < i {
        lemma_issue_strict(plan, k, i);
    }
}

pub proof fn lemma_single_pc(
    ctx: WgCtx,
    plan: WgPlan,
    pre: CtaState,
    post: CtaState,
    g: WgGhost,
    t: int,
)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        g.bar_done,
        128 <= t < ctx.n_threads(),
        cta_step_single_thread(
            &ctx.s,
            &ctx.l,
            &ctx.inp,
            ctx.place(),
            ctx.lines(),
            ctx.members,
            pre,
            post,
            t,
        ),
    ensures
        ({
            let pc = pre.threads[t].pc;
            let line = ctx.lines()[pc as int];
            &&& !(line is Ret) && !line_in_scope(line, CollectiveScope::Warp) && !line_in_scope(
                line,
                CollectiveScope::Warpgroup,
            )
            &&& match plan.epilogue {
                WgEpiloguePlan::TmaStoreS2g { s2g_pc, bulk_wait_pc, .. } => {
                    &&& (s2g_pc <= pc <= bulk_wait_pc ==> t == 128)
                    &&& (pc == bulk_wait_pc ==> g.epi.s2g_retired)
                },
                _ => true,
            }
        }),
{
    lemma_single_scope(ctx, pre, post, t);
    if let WgEpiloguePlan::TmaStoreS2g { s2g_pc, bulk_wait_pc, .. } = plan.epilogue {
        lemma_cons_wg_pc_order(ctx, plan);
        super::cons_helpers::lemma_epi_pcs_after_exit(ctx, plan);
        reveal(wg_cta_inv);
        reveal(wg_epi_inv);
        assert(pre.threads[128 + (t - 128)] == pre.threads[t]);
        if pre.threads[t].pc == bulk_wait_pc && !g.epi.s2g_retired {
            assert(ctx.lines()[bulk_wait_pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::BulkWaitGroup { max_pending: 0, read_only: false },
            })) by {
                reveal(wg_plan_valid);
                reveal(wg_cons_epi_valid);
            }
            assert(bulk_group_retired(pre.pending_stores, 128, 0));
            assert(pre.pending_stores[0].group_id == Some(0nat));
        }
    }
}

} // verus!
