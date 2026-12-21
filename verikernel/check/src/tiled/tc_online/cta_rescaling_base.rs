//! Scratch coordinates shared by the two causal mask headers.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_s1::*;
use super::cta_rescaling_sum_exec::*;
use super::cta_rescaling_weight_mask::*;
use super::cta_sym_aux::*;
use super::plan_types::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

verus! {

pub open spec fn mask_base_instruction(ctx: TcCtaCtx, k: int) -> KernelInst {
    let regs = &ctx.plan.regs;
    let dst_r = ctx.plan.lp.lsc@[k];
    if k == 0 {
        KernelInst::AddU32 { dst_r, lhs_r: regs.kv_j, rhs_u32: U32Operand::Reg { reg: regs.pair } }
    } else {
        KernelInst::AddU32 { dst_r, lhs_r: regs.row0_glob, rhs_u32: U32Operand::Imm { val: 8 } }
    }
}

pub open spec fn mask_base_value(ctx: TcCtaCtx, gt: TcThreadGhost, t: int, k: int) -> int {
    if k == 0 {
        (gt.iter * (ctx.geo().bc as nat)) as int + 2 * (t % 4)
    } else {
        ctx.t_row1(t)
    }
}

proof fn lemma_mask_base_inputs(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, k: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        tc_th_persist_ok(ctx, pre, g, t),
        g.th[t].iter < ctx.num_iters(),
        rescaling_in_range(ctx.plan.pcs, pre.threads[t].pc),
        k == 0 || k == 1,
    ensures
        ({
            let a = mask_base_instruction(ctx, k);
            let v = mask_base_value(ctx, g.th[t], t, k);
            &&& spec_eval_add_u32(pre.threads[t], a->AddU32_lhs_r, a->AddU32_rhs_u32) == Ok(v)
            &&& 0 <= v < 4294967296
        }),
{
    lemma_rescaling_plan(ctx);
    let th = pre.threads[t];
    let val = mask_base_value(ctx, g.th[t], t, k);
    lemma_score_bounds(ctx, t, 2 * k, g.th[t].iter);
    if k == 0 {
        assert(spec_current_r(th, ctx.plan.regs.pair) == Ok(2 * (t % 4)));
        assert(spec_current_r(th, ctx.plan.regs.kv_j) == Ok(
            (g.th[t].iter * (ctx.geo().bc as nat)) as int,
        ));
    } else {
        assert(spec_current_r(th, ctx.plan.regs.row0_glob) == Ok(ctx.t_row0(t)));
    }
    assert(0 <= val < 4294967296);
}

#[verifier::rlimit(20)]
pub proof fn lemma_mask_base(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, k: int) -> (post:
    CtaState)
    requires
        scalar_ready(ctx, pre, g, t),
        tc_th_persist_ok(ctx, pre, g, t),
        g.th[t].iter < ctx.num_iters(),
        rescaling_in_range(ctx.plan.pcs, pre.threads[t].pc),
        k == 0 || k == 1,
        ctx.lines()[pre.threads[t].pc as int] == (FlatPtxLine::Inst {
            inst: mask_base_instruction(ctx, k),
        }),
    ensures
        scalar_next(ctx, pre, post, t),
        post.threads[t] == spec_with_pc(
            spec_set_r(pre.threads[t], ctx.plan.lp.lsc@[k].id, mask_base_value(ctx, g.th[t], t, k)),
            pre.threads[t].pc + 1,
        ),
        spec_current_r(post.threads[t], ctx.plan.lp.lsc@[k]) == Ok(
            mask_base_value(ctx, g.th[t], t, k),
        ),
        post.ideal_regs[t] == pre.ideal_regs[t],
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_regs_disjoint);
    let th = pre.threads[t];
    let dst = ctx.plan.lp.lsc@[k];
    let val = mask_base_value(ctx, g.th[t], t, k);
    lemma_mask_base_inputs(ctx, pre, g, t, k);
    let a = mask_base_instruction(ctx, k);
    if k == 0 {
    } else {
    }
    assert(dst.id < th.r.len());
    lemma_exec_u32_alu(tc_step_env(ctx), pre, t, dst, val)
}

} // verus!
