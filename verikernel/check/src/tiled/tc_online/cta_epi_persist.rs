//! Persistent register and accumulator facts shared by single-thread output steps.
use super::cta_ctx::*;
use super::cta_epi_inv::*;
use super::cta_epi_math::*;
use super::cta_epi_plan::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_aux::*;
use super::cta_sym_aux::*;
use super::plan_types::*;
use crate::model_proofs::operational_step::*;
use verikernel_model::hardware::scalar::packed as hw_packed;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

proof fn lemma_epi_scalar_next(env: CtaStepEnv, pre: CtaState, post: CtaState, t: int)
    requires
        env.step_single(pre, post, t),
        0 <= t < pre.threads.len(),
        pre.threads[t].pc < env.lines.len(),
        spec_state_well_formed(pre.threads[t]),
        ({
            let line = env.lines[pre.threads[t].pc as int];
            line is Inst && (line->Inst_inst is RcpApproxFtzF32 || line->Inst_inst is MulRnF32)
        }),
    ensures
        spec_state_well_formed(post.threads[t]),
        spec_same_register_shape(pre.threads[t], post.threads[t]),
{
    reveal(cta_step_single_thread);
    lemma_step_result_well_formed(env.lines, env.contexts[t], pre.threads[t]);
}

pub proof fn lemma_epi_norm_shape(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int)
    requires
        ctx.wf(),
        tc_step_env(ctx).step_single(pre, post, t),
        0 <= t < ctx.n_threads(),
        pre.threads.len() == ctx.n_threads(),
        spec_state_well_formed(pre.threads[t]),
        spec_state_reg_counts_match(pre.threads[t], &ctx.p),
        (ctx.plan.pcs.epi_rcp_pc as nat) < pre.threads[t].pc < ctx.plan.pcs.epi_bar0_pc as nat,
    ensures
        spec_state_well_formed(post.threads[t]),
        spec_state_reg_counts_match(post.threads[t], &ctx.p),
{
    lemma_epi_layout(ctx);
    lemma_epi_norm_plan(ctx);
    let s = ctx.plan.pcs.epi_rcp_pc as int + 3;
    if pre.threads[t].pc >= s {
        let oi = pre.threads[t].pc as int - s;
        assert(ctx.lines()[s + oi]->Inst_inst is MulRnF32);
    }
    lemma_epi_scalar_next(tc_step_env(ctx), pre, post, t);
}

/// Output instructions only write scratch registers and the normalized values.
#[verifier::rlimit(20)]
pub proof fn lemma_epi_persist(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_th_persist_ok(ctx, pre, g, t),
        pre.threads[t].pc >= ctx.plan.pcs.loop_exit_pc as nat,
        post.threads[t].pc > ctx.plan.pcs.loop_exit_pc as nat,
        post.threads[t].p == pre.threads[t].p,
        forall|r: Reg32|
            persist_r_ids(&ctx.plan.regs).contains(r.id) ==> #[trigger] spec_current_r(
                post.threads[t],
                r,
            ) == spec_current_r(pre.threads[t], r),
        forall|r: Reg64|
            persist_rd_ids(&ctx.plan.regs).contains(r.id) ==> #[trigger] spec_current_rd(
                post.threads[t],
                r,
            ) == spec_current_rd(pre.threads[t], r),
        g2.th[t].q_waited == g.th[t].q_waited,
        g2.th[t].iter == g.th[t].iter,
        g2.row_scores == g.row_scores,
        g2.th[t].o_acc == g.th[t].o_acc,
    ensures
        tc_th_persist_ok(ctx, post, g2, t),
{
    hide(TcCtaCtx::members);
    hide(TcCtaCtx::lines);
    lemma_epi_layout(ctx);
    assert(post.threads[t].pc >= ctx.plan.pcs.rescale_pc + 8);
}

/// The arithmetic steps leave all completed outputs available to staging.
pub proof fn lemma_epi_normalized(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        ctx.wf(),
        tc_th_epi_ok(ctx, pre, g, t),
        tc_epi_norm_ok(ctx, post, g2, t),
        0 <= t < ctx.n_threads(),
        ctx.plan.pcs.loop_exit_pc as nat <= pre.threads[t].pc,
        pre.threads[t].pc + 1 == post.threads[t].pc,
        post.threads[t].pc <= ctx.plan.pcs.epi_bar0_pc as nat,
        g2.th[t].iter == g.th[t].iter,
        post.threads[t].pc > ctx.plan.pcs.epi_rcp_pc as nat ==> spec_current_rd(
            post.threads[t],
            ctx.plan.epi.desc_o_r,
        ) == Ok(ctx.members()[t].params_u64[ctx.geo().o_param_id] as int),
    ensures
        tc_th_epi_ok(ctx, post, g2, t),
{
    hide(tc_out_ideal);
    hide(tc_out_bf16_ok);
    hide(cvt_rn_bf16_f32);
    hide(rcp_approx_ftz_f32);
    hide(hw_packed::castable);
    lemma_prologue_geo_facts(ctx);
    lemma_epi_layout(ctx);
    assert(epi_norm_cell(ctx, post, g2, t, 0));
    assert(epi_norm_cell(ctx, post, g2, t, 2));
    let geo = ctx.geo();
    let regs = ctx.plan.regs;
    if post.threads[t].pc == ctx.plan.pcs.epi_bar0_pc as nat {
        assert forall|oi: int| 0 <= oi < geo.o_reg_count() implies {
            let q = #[trigger] g2.th[t].o_norm_f32[oi];
            spec_current_f(post.threads[t], regs.o_regs@[oi]) == Ok(q) && epi_norm_cell(
                ctx,
                post,
                g2,
                t,
                oi,
            )
        } by {
            assert(epi_norm_cell(ctx, post, g2, t, oi));
        }
    }
}

} // verus!
