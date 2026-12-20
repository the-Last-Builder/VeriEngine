//! Predicate, conditional branch, and selection for both passes of the causal mask.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_exec_f32::*;
use super::cta_prologue_aux::*;
use super::cta_rescaling_plan::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::plan_loop_shared::*;
use super::plan_wgmma::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_mask_branch_scope(ctx: TcCtaCtx, start: int, bits: u32, scope: CollectiveScope)
    requires
        ctx.wf(),
        wgmma_mask_block_valid(ctx.lines(), &ctx.plan.regs, &ctx.plan.lp, start, start + 97, bits),
        scope == CollectiveScope::Warp || scope == CollectiveScope::Warpgroup || scope
            == CollectiveScope::Block,
    ensures
        !branch_controls_scope(ctx.lines(), start, scope),
{
    touch(wgmma_mask_elem_off(31));
    assert(!(ctx.lines()[start + 96] is Branch));
    assert forall|i: int| start < i < start + 97 implies !line_in_scope(
        #[trigger] ctx.lines()[i],
        scope,
    ) by {
        lemma_mask_scope(ctx, start, bits, i);
    }
    lemma_branch_non_controlling(ctx, start, start + 97, scope);
}

pub proof fn lemma_mask_branch(
    ctx: TcCtaCtx,
    pre: CtaState,
    t: int,
    bits: u32,
    diag: bool,
) -> (post: CtaState)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        cta_state_shapes(pre, ctx.n_threads()),
        wgmma_mask_block_valid(
            ctx.lines(),
            &ctx.plan.regs,
            &ctx.plan.lp,
            pre.threads[t].pc as int,
            pre.threads[t].pc as int + 97,
            bits,
        ),
        spec_current_p(pre.threads[t], ctx.plan.lp.is_diag_p->Some_0) == Ok(diag),
    ensures
        tc_step_env(ctx).step_single(pre, post, t),
        forall|p: CtaState| #[trigger] tc_step_env(ctx).step_single(pre, p, t) ==> p == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t] == spec_with_pc(
            pre.threads[t],
            pre.threads[t].pc + if diag {
                1nat
            } else {
                97nat
            },
        ),
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.packed_regs[t] == pre.packed_regs[t],
{
    lemma_prologue_geo_facts(ctx);
    let pc = pre.threads[t].pc;
    lemma_mask_branch_scope(ctx, pc as int, bits, CollectiveScope::Block);
    lemma_mask_branch_scope(ctx, pc as int, bits, CollectiveScope::Warp);
    lemma_mask_branch_scope(ctx, pc as int, bits, CollectiveScope::Warpgroup);
    lemma_exec_branch_if(tc_step_env(ctx), pre, t, pc + 97, diag)
}

pub proof fn lemma_mask_compare(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    regs: (Pred, Reg32, Reg32),
    j: int,
    row: int,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        regs.0.id < pre.threads[t].p.len(),
        env.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p: regs.0,
                op: CmpOp::Gt,
                lhs_r: regs.1,
                rhs_u32: U32Operand::Reg { reg: regs.2 },
            },
        }),
        spec_current_r(pre.threads[t], regs.1) == Ok(j),
        spec_current_r(pre.threads[t], regs.2) == Ok(row),
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
    ensures
        env.step_single(pre, post, t),
        forall|p: CtaState| #[trigger] env.step_single(pre, p, t) ==> p == post,
        cta_nonbranch_frame(pre, post, t),
        post.threads[t] == spec_with_pc(
            spec_set_p(pre.threads[t], regs.0.id, j > row),
            pre.threads[t].pc + 1,
        ),
        post.ideal_regs[t] == pre.ideal_regs[t],
        post.packed_regs[t] == pre.packed_regs[t],
{
    lemma_exec_setp_u32(env, pre, t, regs.0, j > row)
}

pub proof fn lemma_mask_select(
    env: CtaStepEnv,
    pre: CtaState,
    t: int,
    regs: (RegF32, Pred),
    bits: u32,
    masked: bool,
) -> (post: CtaState)
    requires
        cta_state_shapes(pre, env.contexts.len()),
        0 <= t < env.contexts.len(),
        pre.threads[t].pc < env.lines.len(),
        regs.0.id < pre.threads[t].f.len(),
        bits == TC_NEG_16 || bits == 0,
        env.lines[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::SelpF32 {
                dst_f: regs.0,
                a_f32: F32Operand::Bits { bits },
                b_f: regs.0,
                pred: regs.1,
            },
        }),
        spec_current_p(pre.threads[t], regs.1) == Ok(masked),
        spec_current_f(pre.threads[t], regs.0) is Ok,
        wgmma_reg_hazard_free(
            pre.pending_wgmmas,
            t,
            env.lines[pre.threads[t].pc as int]->Inst_inst,
        ),
    ensures
        env.step_single(pre, post, t),
        forall|p: CtaState| #[trigger] env.step_single(pre, p, t) ==> p == post,
        cta_nonbranch_frame(pre, post, t),
        post.packed_regs[t] == pre.packed_regs[t],
        ({
            let th = pre.threads[t];
            let dst = regs.0;
            let w = if masked {
                bits as int
            } else {
                spec_current_f(th, dst)->Ok_0
            };
            let iv = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
            let next = IdealValues { regs: post.ideal_regs[t], words: post.global_ideal };
            &&& post.threads[t] == spec_with_pc(spec_set_f(th, dst.id, w), th.pc + 1)
            &&& post.ideal_regs[t] == if masked {
                pre.ideal_regs[t].remove(dst.id)
            } else {
                pre.ideal_regs[t]
            }
            &&& ideal_reg(post.threads[t], next, dst) == if masked {
                Some(
                    Cut::point(
                        if bits == 0 {
                            0real
                        } else {
                            -16real
                        },
                    ),
                )
            } else {
                ideal_reg(th, iv, dst)
            }
        }),
{
    let post = lemma_exec_selp_f32(env, pre, t, regs.0, masked);
    if masked {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
        assert(Storage::F32.finite(TC_NEG_16 as int) && Storage::F32.decode(TC_NEG_16 as int)
            == -16real) by (compute);
    } else {
        assert(post.ideal_regs[t] =~= pre.ideal_regs[t]);
    }
    post
}

} // verus!
