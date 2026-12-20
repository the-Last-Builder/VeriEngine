//! Classify the elected thread's instruction before applying the operational frame.
use super::super::consumer_frame::cons_helpers::*;
use super::super::consumer_frame::cons_wgmma_sync::*;
use super::super::consumer_frame::dispatch::*;
use super::super::plan_cons_valid::*;
use super::super::plan_valid::*;
use super::super::producer_frame::*;
use super::super::slot_ownership::*;
use super::super::{WgCtx, WgEpiloguePlan, WgPlan};
use crate::tiled::pipeline::cta_wf::*;
use crate::tiled::pipeline::ring_layout::*;
use crate::tiled::pipeline::sym_val::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use super::super::consumer_frame::cons_epi_frame::*;
use super::super::consumer_frame::matrix_inputs::*;
use super::super::consumer_frame::*;
use super::super::sym::*;
use super::super::sym_step::*;
use super::rank::*;
use super::selection::*;
verus! {

pub open spec fn scalar(ctx: WgCtx, pc: nat) -> bool {
    let line = ctx.lines()[pc as int];
    &&& !(line is Ret)
    &&& !line_in_scope(line, CollectiveScope::Block)
    &&& !line_in_scope(line, CollectiveScope::Warp)
    &&& !line_in_scope(line, CollectiveScope::Warpgroup)
}

#[verifier::rlimit(40)]
proof fn lemma_init(ctx: WgCtx, plan: WgPlan, pc: nat)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        pc < plan.pcs.bar_sync_pc,
    ensures
        scalar(ctx, pc),
        branch_targets(ctx, plan, pc),
        !(ctx.lines()[pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::BulkWaitGroup { .. },
        }),
{
    hide(wg_step_sym_inst);
    let p = plan.pcs;
    let i = pc as int;
    reveal(wg_plan_valid);
    reveal(wg_pcs_valid);
    reveal(wg_cons_epi_valid);
    if wg_is_ring_init_pc(plan, i) {
        let k = choose|k: int|
            0 <= k < p.init_sites@.len() && (#[trigger] p.init_sites@[k]).pc == pc;
        assert(ctx.lines()[p.init_sites@[k].pc as int]->Inst_inst is MbarrierInit);
    } else if plan.epilogue is TmaStoreS2g && pc == plan.epilogue->TmaStoreS2g_epi_bar_init_pc {
        assert(ctx.lines()[i]->Inst_inst is MbarrierInit);
    } else if pc < p.init_bra_pc || p.init_bra_pc < pc < p.init_fence_pc {
        assert(wg_step_sym_inst(
            plan.layout,
            wg_plan_epi_off(plan),
            wg_plan_c_param_id(plan),
            plan.sym_at@[i],
            ctx.lines()[i]->Inst_inst,
            plan.sym_at@[i + 1],
        ));
        lemma_pure_scope(ctx, plan, i);
    }
}

#[verifier::rlimit(40)]
pub proof fn lemma_producer_line(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        0 <= t < ctx.n_threads(),
        !g.bar_done || t < 128,
        pre.threads[t].pc != plan.pcs.bar_sync_pc,
        pre.threads[t].pc != plan.pcs.ret_pc,
    ensures
        ({
            let p = plan.pcs;
            let pc = pre.threads[t].pc;
            let line = ctx.lines()[pc as int];
            &&& (pc == p.prod_dec_pc ==> g.bar_done && t < 128 && line_in_scope(
                line,
                CollectiveScope::Warpgroup,
            ))
            &&& (pc != p.prod_dec_pc ==> scalar(ctx, pc))
            &&& branch_targets(ctx, plan, pc)
            &&& !(line matches FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { .. } })
            &&& (pc == p.prod_tx_pc ==> line is Inst && line->Inst_inst is MbarrierArriveExpectTx)
            &&& (pc == p.prod_wait_pc ==> t == 0)
            &&& pc != p.cons_wait_pc && pc != p.cons_arr_empty_pc
            &&& (pc < p.cons_label_pc || pc == p.done_label_pc)
        }),
{
    hide(wg_step_sym_inst);
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    lemma_thread(ctx, plan, pre, g, t);
    let p = plan.pcs;
    let pc = pre.threads[t].pc;
    let i = pc as int;
    if !g.bar_done {
        lemma_init(ctx, plan, pc);
        return;
    }
    assert(pc <= p.prod_done_bra_pc || pc == p.done_label_pc) by {
        reveal(wg_cta_inv);
        reveal(wg_prod_inv);
    }
    assert(pc == p.prod_wait_pc ==> t == 0) by {
        reveal(wg_cta_inv);
        reveal(wg_prod_inv);
    }
    reveal(wg_plan_valid);
    reveal(wg_pcs_valid);
    if pc + 1 == p.prod_hdr_pc {
        let next = choose|next: WgSymFile| #[trigger]
            wg_step_sym_inst(
                plan.layout,
                wg_plan_epi_off(plan),
                wg_plan_c_param_id(plan),
                plan.sym_at@[i],
                ctx.lines()[i]->Inst_inst,
                next,
            ) && wg_loop_entry_ok(next, plan.sym_at@[i + 1], true);
        lemma_pure_scope(ctx, plan, i);
    } else if pc < p.split_bra_pc || p.prod_dec_pc < pc < p.prod_leader_bra_pc
        || p.prod_leader_bra_pc < pc < p.prod_hdr_pc || p.prod_hdr_pc < pc < p.prod_cond_bra_pc
        || p.prod_cond_bra_pc < pc < p.prod_wait_label_pc || p.prod_wait_bra_pc < pc
        < p.prod_tma_a_pc || p.prod_tx_pc < pc < p.prod_back_bra_pc {
        assert(wg_step_sym_inst(
            plan.layout,
            wg_plan_epi_off(plan),
            wg_plan_c_param_id(plan),
            plan.sym_at@[i],
            ctx.lines()[i]->Inst_inst,
            plan.sym_at@[i + 1],
        ));
        lemma_pure_scope(ctx, plan, i);
    }
}

proof fn lemma_retry_branch(ctx: WgCtx, pre: CtaState, post: CtaState, t: int)
    requires
        0 <= t < ctx.n_threads(),
        cta_state_shapes(pre, ctx.n_threads()),
        pre.threads[t].pc < ctx.lines().len(),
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
        post.threads[t].pc != pre.threads[t].pc + 1,
    ensures
        ctx.lines()[pre.threads[t].pc as int] matches FlatPtxLine::BranchIf {
            negated: true,
            pred,
            ..
        } ==> pre.threads[t].p[pred.id as int] == Some(false),
{
    reveal(cta_step_single_thread);
    reveal(spec_step);
    if let FlatPtxLine::BranchIf { negated: true, pred, .. } =
        ctx.lines()[pre.threads[t].pc as int] {
        assert(spec_current_p(pre.threads[t], pred) == Ok(false));
    }
}

#[verifier::rlimit(40)]
pub proof fn lemma_single_rank(ctx: WgCtx, plan: WgPlan, pre: CtaState, post: CtaState, t: int)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        0 <= t < ctx.n_threads(),
        cta_state_shapes(pre, ctx.n_threads()),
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
        ({
            let pc = pre.threads[t].pc;
            let p = plan.pcs;
            &&& branch_targets(ctx, plan, pc) && pc < p.ret_pc && pc != p.prod_tx_pc && pc
                != p.cons_arr_empty_pc
            &&& (t < 128 ==> pc < p.cons_label_pc || pc == p.done_label_pc)
            &&& (t >= 128 ==> pc <= p.split_bra_pc || pc >= p.cons_label_pc)
            &&& ((pc == p.cons_wait_pc || pc == p.prod_wait_pc || (plan.epilogue is TmaStoreS2g
                && pc == plan.epilogue->TmaStoreS2g_wait_pc)) ==> super::wait::passed(
                ctx,
                pre,
                post,
                t,
            ))
        }),
    ensures
        pc_rank(ctx, plan, post, ctx.n_threads()) < pc_rank(ctx, plan, pre, ctx.n_threads()),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    lemma_single_thread_step_frame(
        &ctx.s,
        &ctx.l,
        &ctx.inp,
        ctx.place(),
        ctx.lines(),
        ctx.members,
        pre,
        post,
        t,
    );
    let th = pre.threads[t];
    let pc = th.pc;
    let dst = post.threads[t].pc;
    let p = plan.pcs;
    if dst != pc + 1 {
        lemma_retry_branch(ctx, pre, post, t);
        if let FlatPtxLine::BranchIf { pred, negated, target_label } = ctx.lines()[pc as int] {
            if dst < pc {
                assert(retry(ctx, plan, th) && dst + 2 == pc);
            }
        }
    }
    assert(!retry(ctx, plan, post.threads[t]));
    assert(thread_rank(ctx, plan, post, t) < thread_rank(ctx, plan, pre, t));
    assert forall|u: int| 0 <= u < ctx.n_threads() implies #[trigger] thread_rank(
        ctx,
        plan,
        post,
        u,
    ) <= thread_rank(ctx, plan, pre, u) by {
        if t != u {
            assert(post.threads[u] == pre.threads[u]);
        }
    }
    lemma_pc_sum(ctx, plan, pre, post, ctx.n_threads(), t);
}

} // verus!
