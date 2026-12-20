//! Advance the two interleaved local maxima and enter the first shuffle.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_float_frame::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_max_exec::*;
use super::cta_rescaling_peers::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_score_cursor::*;
use super::cta_rescaling_score_exec::*;
use super::cta_rescaling_single::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_rescaling_weight_mask::*;
use super::plan_types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_check::model_proofs::analysis::cut::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn local_bit(k: int) -> int {
    if k == 1 {
        1
    } else if k == 2 {
        0
    } else {
        tc_s_row_bit(k)
    }
}

pub open spec fn local_best(ctx: TcCtaCtx, x: RescalingLane, t: int, rb: int, k: int) -> bool {
    let r = ctx.plan.lp.f_sc[rb];
    spec_current_f(x.th, r) is Ok && ideal_reg(x.th, x.iv, r) is Some && maximum_over(
        ctx,
        x,
        max_domain(t, 1, rb, k),
        maximum_reg(x, r),
    )
}

proof fn lemma_other_max(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, rb: int, k: int)
    requires
        0 <= k,
        k >= rb,
        0 <= rb <= 1,
        rb != local_bit(k),
        x.gt == y.gt,
        x.row_scores == y.row_scores,
        same_float(x, y, ctx.plan.lp.f_sc[rb]),
        lane_s1_ok(ctx, x, t),
        ctx.plan.pcs.scale_pc <= x.th.pc < ctx.plan.pcs.max_shfl0_pc,
        x.th.pc == local_max_start(ctx) + k,
    ensures
        local_best(ctx, y, t, rb, k + 1),
{
    hide(maximum_over);
    reveal(lane_s1_ok);
    let m = maximum_reg(x, ctx.plan.lp.f_sc[rb]);
    assert(k > rb);
    assert(max_domain(t, 1, rb, k) =~= max_domain(t, 1, rb, k + 1)) by {
        if k == 1 {
        } else if k == 2 {
        } else {
        }
    }
    if rb == 0 {
    } else {
    }
    lemma_maximum_frame(ctx, x, y, max_domain(t, 1, rb, k), m);
}

proof fn lemma_max_scores(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int)
    requires
        ctx.wf(),
        lane_s1_ok(ctx, x, t),
        local_max_start(ctx) <= x.th.pc < ctx.plan.pcs.max_shfl0_pc,
        y.th.pc == x.th.pc + 1,
        x.gt == y.gt,
        x.row_scores == y.row_scores,
        float_only(x, y, ctx.plan.lp.f_sc[local_bit(x.th.pc as int - local_max_start(ctx))]),
    ensures
        score_header(ctx, y, t),
        forall|i: int|
            #![trigger ctx.plan.lp.s_regs@[i]]
            #![trigger score_element(ctx,y,t,i)]
            0 <= i < ctx.geo().s_reg_count() ==> score_element(ctx, y, t, i) && ideal_reg(
                y.th,
                y.iv,
                ctx.plan.lp.s_regs@[i],
            ) == Some(tc_masked_score_ideal(ctx, y, t, i)),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_regs_disjoint);
    reveal(lane_s1_ok);
    assert forall|i: int|
        #![trigger ctx.plan.lp.s_regs@[i]]
        #![trigger score_element(ctx,y,t,i)]
        0 <= i < ctx.geo().s_reg_count() implies score_element(ctx, y, t, i) && ideal_reg(
        y.th,
        y.iv,
        ctx.plan.lp.s_regs@[i],
    ) == Some(tc_masked_score_ideal(ctx, y, t, i)) by {
        lemma_score_slot(ctx, x.th.pc as int, i);
        assert(same_float(x, y, ctx.plan.lp.s_regs@[i]));
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_local_max_advance(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        s1_ready(ctx, pre, g, t),
        local_max_start(ctx) <= pre.threads[t].pc,
    ensures
        scalar_next(ctx, pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        tc_rescaling_s1_ok(ctx, post, g, t),
        tc_rescaling_max_ok(ctx, post, g, t),
{
    hide(maximum_over);
    hide(score_element);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    let post = lemma_local_max_step(ctx, pre, g, t);
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(post, g, t);
    let k = x.th.pc as int - local_max_start(ctx);
    let rb = local_bit(k);
    let f = ctx.plan.lp.f_sc;
    lemma_local_max_line(ctx, k);
    assert(float_destination(ctx.lines()[x.th.pc as int]) == Some(f[rb])) by {
        if k == 1 {
        } else if k == 2 {
        } else {
        }
    }
    assert(scalar_in_range(ctx, pre, t));
    lemma_float_only(ctx, pre, post, (g, g), t, f[rb]);
    lemma_max_scores(ctx, x, y, t);
    lemma_maximum_frame(ctx, x, y, max_domain(t, 1, rb, k + 1), maximum_reg(y, f[rb]));
    assert(local_best(ctx, y, t, rb, k + 1));
    reveal(tc_regs_disjoint);
    if k >= 1 {
        if rb == 0 {
            lemma_other_max(ctx, x, y, t, 1, k);
        } else {
            lemma_other_max(ctx, x, y, t, 0, k);
        }
    }
    reveal(lane_s1_ok);
    reveal(lane_max_ok);
    assert(ctx.t_lane(t) % 4 == t % 4);
    if rb == 0 {
    } else {
    }
    post
}

} // verus!
