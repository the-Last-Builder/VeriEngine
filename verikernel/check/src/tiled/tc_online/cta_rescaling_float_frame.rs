//! Floating registers that are live across the score and maximum instructions.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use crate::model_proofs::operational::core::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

pub open spec fn register_update(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int) -> bool {
    let a = pre.threads[t];
    let v = IdealValues { regs: pre.ideal_regs[t], words: pre.global_ideal };
    &&& spec_step(ctx.lines(), ctx.members()[t], a) == StepOutcome::Next(post.threads[t])
    &&& match ctx.lines()[a.pc as int] {
        FlatPtxLine::Inst { inst } => ideal_transfer(inst, a, v) matches Some(b) && b.regs
            == post.ideal_regs[t],
        _ => post.ideal_regs[t] == pre.ideal_regs[t],
    }
}

proof fn lemma_scalar_update(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int)
    requires
        0 <= t < pre.threads.len(),
        0 <= t < pre.ideal_regs.len(),
        tc_step_env(ctx).step_single(pre, post, t),
        rescaling_scalar(ctx, ctx.lines()[pre.threads[t].pc as int]),
    ensures
        register_update(ctx, pre, post, t),
{
    hide(ideal_transfer);
    hide(spec_step);
    reveal(cta_step_single_thread);
}

proof fn lemma_float_bank(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int, r: RegF32)
    requires
        register_update(ctx, pre, post, t),
        rescaling_scalar(ctx, ctx.lines()[pre.threads[t].pc as int]),
        float_destination(ctx.lines()[pre.threads[t].pc as int]) != Some(r),
    ensures
        spec_current_f(post.threads[t], r) == spec_current_f(pre.threads[t], r),
        post.ideal_regs[t].get(r.id) == pre.ideal_regs[t].get(r.id),
{
    hide(scalar::spec_scalar_word);
    let a = pre.threads[t];
    let line = ctx.lines()[a.pc as int];
    if line is Inst {
        let inst = line->Inst_inst;
        if inst is MovF32 {
        } else if inst is SelpF32 {
        } else if inst is SetpU32 {
        } else if inst is AddU32 {
        } else {
            assert(scalar::spec_scalar_dst(inst) == float_destination(line));
            if inst is Ex2ApproxF32 {
            } else if inst is MaxF32 {
            } else if inst is SubRnF32 {
            } else {
            }
        }
    }
}

pub open spec fn persistent_floats(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane) -> bool {
    let r = &ctx.plan.regs;
    &&& same_float(x, y, r.m0) && same_float(x, y, r.m1)
    &&& same_float(x, y, r.l0) && same_float(x, y, r.l1)
    &&& (forall|i: int|
        0 <= i < ctx.geo().o_reg_count() ==> #[trigger] same_float(x, y, r.o_regs@[i]))
}

pub proof fn lemma_float_effects(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    g: TcCtaGhost,
    g2: TcCtaGhost,
    t: int,
)
    requires
        rescaling_context(ctx, pre, g),
        scalar_in_range(ctx, pre, t),
        pre.threads[t].pc < ctx.plan.pcs.pack_pc,
        scalar_progress(ctx, pre, post, g, g2, t),
    ensures
        ({
            let x = rescaling_lane(pre, g, t);
            let y = rescaling_lane(post, g2, t);
            let p = ctx.plan.pcs;
            let lp = &ctx.plan.lp;
            let pc = x.th.pc;
            let dst = float_destination(ctx.lines()[pc as int]);
            &&& (forall|r: RegF32| dst != Some(r) ==> #[trigger] same_float(x, y, r))
            &&& (pc < p.rescale_pc + 8 ==> persistent_floats(ctx, x, y))
            &&& (p.max_shfl0_pc as int - lp.s_regs@.len() <= pc < p.rescale_pc + 8 ==> forall|
                i: int,
            |
                0 <= i < ctx.geo().s_reg_count() ==> #[trigger] same_float(x, y, lp.s_regs@[i]))
        }),
{
    hide(ideal_transfer);
    hide(spec_step);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let pc = pre.threads[t].pc;
    lemma_rescaling_line_scope(ctx, pc);
    assert(0 <= t < pre.threads.len() && 0 <= t < pre.ideal_regs.len()) by {
        reveal(tc_inv_shapes);
    }
    lemma_scalar_update(ctx, pre, post, t);
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(post, g2, t);
    let lp = &ctx.plan.lp;
    let regs = &ctx.plan.regs;
    let dst = float_destination(ctx.lines()[pc as int]);
    assert forall|r: RegF32| dst != Some(r) implies #[trigger] same_float(x, y, r) by {
        lemma_float_bank(ctx, pre, post, t, r);
    }
    reveal(tc_regs_disjoint);
    if pc < ctx.plan.pcs.rescale_pc + 8 {
        if pc < ctx.plan.pcs.max_shfl0_pc as int - lp.s_regs@.len() && dst is Some {
            let k = choose|k: int|
                0 <= k < lp.s_regs@.len() && dst == Some(#[trigger] lp.s_regs@[k]);
            touch(lp.s_regs@[k]);
        }
        assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies #[trigger] same_float(
            x,
            y,
            regs.o_regs@[i],
        ) by {
            assert(dst != Some(regs.o_regs@[i]));
        }
    }
}

pub open spec fn float_only(x: RescalingLane, y: RescalingLane, dst: RegF32) -> bool {
    &&& x.th.r == y.th.r && x.th.p == y.th.p
    &&& forall|r: RegF32| r.id != dst.id ==> #[trigger] same_float(x, y, r)
}

proof fn lemma_float_control(ctx: TcCtaCtx, pre: CtaState, post: CtaState, t: int)
    requires
        register_update(ctx, pre, post, t),
        rescaling_scalar(ctx, ctx.lines()[pre.threads[t].pc as int]),
        float_destination(ctx.lines()[pre.threads[t].pc as int]) is Some,
    ensures
        pre.threads[t].r == post.threads[t].r,
        pre.threads[t].p == post.threads[t].p,
{
    hide(scalar::spec_scalar_word);
    hide(ideal_transfer);
    let line = ctx.lines()[pre.threads[t].pc as int];
    let inst = line->Inst_inst;
    if inst is MovF32 {
    } else if inst is SelpF32 {
    } else {
        assert(scalar::spec_scalar_dst(inst) is Some);
    }
}

pub proof fn lemma_float_only(
    ctx: TcCtaCtx,
    pre: CtaState,
    post: CtaState,
    gg: (TcCtaGhost, TcCtaGhost),
    t: int,
    r: RegF32,
)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, gg.0),
        scalar_in_range(ctx, pre, t),
        pre.threads[t].pc < ctx.plan.pcs.pack_pc,
        tc_step_env(ctx).step_single(pre, post, t),
        float_destination(ctx.lines()[pre.threads[t].pc as int]) == Some(r),
    ensures
        float_only(rescaling_lane(pre, gg.0, t), rescaling_lane(post, gg.1, t), r),
{
    hide(ideal_transfer);
    hide(spec_step);
    lemma_rescaling_line_scope(ctx, pre.threads[t].pc);
    reveal(tc_inv_shapes);
    lemma_scalar_update(ctx, pre, post, t);
    lemma_float_control(ctx, pre, post, t);
    assert forall|a: RegF32| a.id != r.id implies #[trigger] same_float(
        rescaling_lane(pre, gg.0, t),
        rescaling_lane(post, gg.1, t),
        a,
    ) by {
        lemma_float_bank(ctx, pre, post, t, a);
    }
}

} // verus!
