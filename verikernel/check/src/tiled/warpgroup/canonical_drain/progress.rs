//! Service transfers first, then advance the least iteration and PC.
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
use super::collective::*;
use super::control::*;
use super::credit::*;
use super::rank::*;
use super::selection::*;
use super::service::*;
use super::wait::*;
verus! {

proof fn lemma_scalar_choice(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int) -> (post:
    CtaState)
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        first(ctx, plan, pre, g, t),
        !serviceable(pre),
        scalar(ctx, pre.threads[t].pc),
        branch_targets(ctx, plan, pre.threads[t].pc),
        ({
            let pc = pre.threads[t].pc;
            &&& (pc == plan.pcs.prod_wait_pc ==> t == 0)
            &&& (t < 128 ==> pc < plan.pcs.cons_label_pc || pc == plan.pcs.done_label_pc)
        }),
    ensures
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
            (pc == plan.pcs.cons_wait_pc || pc == plan.pcs.prod_wait_pc || (
            plan.epilogue is TmaStoreS2g && pc == plan.epilogue->TmaStoreS2g_wait_pc)) ==> passed(
                ctx,
                pre,
                post,
                t,
            )
        }),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    lemma_epi_pcs_after_exit(ctx, plan);
    lemma_thread(ctx, plan, pre, g, t);
    let pc = pre.threads[t].pc;
    let p = plan.pcs;
    if ctx.lines()[pc as int] matches FlatPtxLine::Inst { inst: KernelInst::BulkWaitGroup { .. } } {
        assert(plan.epilogue is TmaStoreS2g && pc == plan.epilogue->TmaStoreS2g_bulk_wait_pc);
        assert(t == 128 && g.epi.s2g_retired) by {
            reveal(wg_cta_inv);
            reveal(wg_epi_inv);
            assert(pre.threads[128 + (t - 128)] == pre.threads[t]);
            if !g.epi.s2g_retired {
                assert(g.epi.s2g_committed && pre.pending_stores.len() == 1
                    && pre.pending_stores[0].group_id is Some);
            }
        }
        let (post, _) = cons_epi_tma_s2g::lemma_cons_epi_commit_or_wait_step(
            ctx,
            plan,
            pre,
            g,
            false,
        );
        post
    } else if pc == p.cons_wait_pc {
        lemma_full(ctx, plan, pre, g, t)
    } else if plan.epilogue is TmaStoreS2g && pc == plan.epilogue->TmaStoreS2g_wait_pc {
        lemma_epi(ctx, plan, pre, g, t)
    } else {
        super::safety::lemma_safe(ctx, plan, pre, g);
        reveal(cta_state_safe);
        let any = choose|x: CtaState| #[trigger]
            cta_step_single_thread(
                &ctx.s,
                &ctx.l,
                &ctx.inp,
                ctx.place(),
                ctx.lines(),
                ctx.members,
                pre,
                x,
                t,
            );
        if pc == p.prod_wait_pc {
            lemma_empty(ctx, plan, pre, g, any)
        } else {
            any
        }
    }
}

#[verifier::rlimit(40)]
proof fn lemma_scalar_step(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost, t: int) -> (r: (
    CtaState,
    WgGhost,
))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        first(ctx, plan, pre, g, t),
        !serviceable(pre),
        scalar(ctx, pre.threads[t].pc),
        pre.threads[t].pc != plan.pcs.bar_sync_pc,
        pre.threads[t].pc != plan.pcs.ret_pc,
    ensures
        advances(ctx, plan, pre, g, r.0, r.1),
{
    lemma_cons_wg_pc_order(ctx, plan);
    lemma_order(ctx, plan);
    lemma_thread(ctx, plan, pre, g, t);
    let pc = pre.threads[t].pc;
    let p = plan.pcs;
    if !g.bar_done || t < 128 {
        lemma_producer_line(ctx, plan, pre, g, t);
    } else {
        lemma_consumer_pc(ctx, plan, pre, g, t);
        cons_loop_wait::lemma_cons_mbar_pc_info(ctx, plan);
    }
    let post = lemma_scalar_choice(ctx, plan, pre, g, t);
    let g2 = if is_prologue_or_producer_thread(plan, g, t) {
        lemma_producer_or_prologue_single_step(ctx, plan, pre, post, g, t)
    } else {
        lemma_consumer_single_step(ctx, plan, pre, post, g, t)
    };
    assert(cta_state_shapes(pre, ctx.n_threads()) && cta_state_shapes(post, ctx.n_threads())) by {
        reveal(wg_cta_inv);
        reveal(wg_prologue_inv);
    }
    assert(step(ctx, pre, post)) by {
        reveal(cta_step);
    }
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
    let u = if t == 0 {
        1int
    } else {
        0int
    };
    lemma_thread(ctx, plan, pre, g, u);
    lemma_thread(ctx, plan, post, g2, u);
    assert(g2.bar_done == g.bar_done);
    if g.bar_done {
        lemma_single_credit(ctx, pre, post, t);
        lemma_credit(ctx, plan, pre, g, post);
    }
    if pc == p.prod_tx_pc || pc == p.cons_arr_empty_pc {
        assert(arrived(pre, post));
        assert(credit(ctx, plan, post) < credit(ctx, plan, pre));
    } else {
        lemma_single_rank(ctx, plan, pre, post, t);
    }
    (post, g2)
}

pub proof fn lemma_progress(ctx: WgCtx, plan: WgPlan, pre: CtaState, g: WgGhost) -> (r: (
    CtaState,
    WgGhost,
))
    requires
        ctx.wf(),
        wg_plan_valid(&ctx.s, &ctx.p, &ctx.l, plan),
        wg_cta_inv(ctx, plan, pre, g),
        !cta_terminal(ctx.lines(), pre),
    ensures
        advances(ctx, plan, pre, g, r.0, r.1),
{
    lemma_cons_wg_pc_order(ctx, plan);
    if serviceable(pre) {
        return lemma_service_step(ctx, plan, pre, g);
    }
    let t = lemma_least(plan, pre, g, ctx.n_threads());
    let p = plan.pcs;
    let pc = pre.threads[t].pc;
    let line = ctx.lines()[pc as int];
    if pc == p.ret_pc {
        lemma_at_ret(ctx, plan, pre, g, t);
        lemma_drained(ctx, plan, pre, g);
    }
    if pc == p.bar_sync_pc {
        return lemma_bar(ctx, plan, pre, g, t);
    }
    if !g.bar_done || t < 128 {
        lemma_producer_line(ctx, plan, pre, g, t);
    } else {
        lemma_consumer_pc(ctx, plan, pre, g, t);
    }
    if line_in_scope(line, CollectiveScope::Warpgroup) {
        lemma_group(ctx, plan, pre, g, t)
    } else if line_in_scope(line, CollectiveScope::Warp) {
        lemma_matrix(ctx, plan, pre, g, t)
    } else {
        lemma_scalar_step(ctx, plan, pre, g, t)
    }
}

} // verus!
