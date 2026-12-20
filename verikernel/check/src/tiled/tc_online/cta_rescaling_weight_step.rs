//! Execute the three instructions for a weight, recording the live masked value and its BF16 conversion.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_ex2::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_gather::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_pack::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_regs::*;
use super::cta_rescaling_s1::*;
use super::cta_rescaling_sum_exec::*;
use super::cta_rescaling_weights::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::plan_mma::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::hardware::scalar::packed::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn weight_regs(ctx: TcCtaCtx, i: int) -> (RegF32, RegF32, RegF32) {
    let f = ctx.plan.lp.s_regs@[i];
    (
        f,
        f,
        if tc_s_row_bit(i) == 0 {
            ctx.plan.regs.m0
        } else {
            ctx.plan.regs.m1
        },
    )
}

proof fn lemma_weight_line(ctx: TcCtaCtx, i: int, phase: int)
    requires
        ctx.wf(),
        0 <= i < ctx.geo().s_reg_count(),
        0 <= phase < 3,
    ensures
        ctx.lines()[weight_start(ctx, i) + phase] == (FlatPtxLine::Inst {
            inst: exp_instruction(weight_regs(ctx, i), phase),
        }),
        ctx.plan.pcs.ex2_pc <= weight_start(ctx, i),
        weight_start(ctx, i) + 3 < weight_select(ctx, i) < ctx.plan.pcs.sum_shfl0_pc,
{
    lemma_rescaling_plan(ctx);
    lemma_rescaling_ex2_plan(ctx);
    if ctx.geo().backend == TcBackend::MmaSync {
        touch(mma_ex2_off(i));
    } else {
        touch(ctx.lines()[ctx.plan.pcs.ex2_pc as int + 3 * i]);
    }
    if phase == 0 {
    } else if phase == 1 {
    } else {
    }
}

pub open spec fn stored_weight(ctx: TcCtaCtx, g: TcCtaGhost, t: int, i: int, w: int) -> TcCtaGhost {
    let a = g.th[t];
    let row = tc_o_row(ctx, t, i);
    let j = (a.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
    let pf = if j <= row {
        w
    } else {
        0int
    };
    let pb = tc_canon_bf16(ctx.l.target_arch, pf);
    let b = TcThreadGhost { p_f32: a.p_f32.update(i, pf), p_bf16: a.p_bf16.update(i, pb), ..a };
    TcCtaGhost { th: g.th.update(t, b), ..g }
}

proof fn lemma_stored_weight(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, i: int, w: int)
    requires
        scalar_ready(ctx, pre, g, t),
        g.th[t].iter < ctx.num_iters(),
        0 <= i < ctx.geo().s_reg_count(),
        weight_exp_input(ctx, rescaling_lane(pre, g, t), t, i).valid(),
        weight_exp_input(ctx, rescaling_lane(pre, g, t), t, i).accepts(ctx.l.target_arch, 3, w),
    ensures
        ({
            let gt = stored_weight(ctx, g, t, i, w).th[t];
            let j = (gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
            let pf = gt.p_f32[i];
            let pb = gt.p_bf16[i];
            &&& pf == (if j <= tc_o_row(ctx, t, i) {
                w
            } else {
                0int
            })
            &&& castable(pf) && cvt_rn_bf16_f32(ctx.l.target_arch, pf).allows(pb as int)
            &&& Storage::F32.finite(pf) && 0real <= Storage::F32.decode(pf) <= 2real
        }),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_score_bounds(ctx, t, i, g.th[t].iter);
    lemma_output_valid(ctx, pre, g, t, i);
    let x = rescaling_lane(pre, g, t);
    let j = (g.th[t].iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
    let row = tc_o_row(ctx, t, i);
    let rv = output_row(ctx, x, t, i);
    let e = weight_exp_input(ctx, x, t, i);
    let pf = if j <= row {
        w
    } else {
        0int
    };
    assert(j <= row ==> e.a == rv.base.scores[j]);
    lemma_canon_bf16_weight_pair(ctx, rv, row, j, e.b, pf);
    reveal(tc_inv_shapes);
    touch(pre.threads[t]);
    let b = stored_weight(ctx, g, t, i, w).th[t];
    assert(b.p_f32[i] == pf && b.p_bf16[i] == tc_canon_bf16(ctx.l.target_arch, pf));
    if j > row {
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
    }
}

proof fn lemma_weight_operands(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    i: int,
    phase: int,
)
    requires
        scalar_ready(ctx, pre, g, t),
        0 <= i < ctx.geo().s_reg_count(),
        0 <= phase < 3,
        pre.threads[t].pc == weight_start(ctx, i) + phase,
        tc_rescaling_ex2_ok(ctx, pre, g, t),
    ensures
        ({
            let x = rescaling_lane(pre, g, t);
            let e = weight_exp_input(ctx, x, t, i);
            let r = weight_regs(ctx, i);
            &&& e.valid()
            &&& r.0.id < x.th.f.len()
            &&& exp_operands(pre, t, ctx.l.target_arch, r, e, phase)
        }),
{
    lemma_rescaling_plan(ctx);
    lemma_weight_line(ctx, i, phase);
    let x = rescaling_lane(pre, g, t);
    reveal(lane_ex2_ok);
    assert(weight_band(ctx, x, t));
    assert(weight_element(ctx, x, t, i));
    if tc_s_row_bit(i) == 0 {
    } else {
    }
    assert(spec_current_f(x.th, weight_regs(ctx, i).0) is Ok);
}

#[verifier::rlimit(20)]
pub proof fn lemma_rescaling_weight_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    i: int,
    phase: int,
) -> (out: (CtaState, TcCtaGhost))
    requires
        scalar_ready(ctx, pre, g, t),
        g.th[t].iter < ctx.num_iters(),
        0 <= i < ctx.geo().s_reg_count(),
        0 <= phase < 3,
        pre.threads[t].pc == weight_start(ctx, i) + phase,
        tc_rescaling_ex2_ok(ctx, pre, g, t),
    ensures
        ({
            let (post, g2) = out;
            let e = weight_exp_input(ctx, rescaling_lane(pre, g, t), t, i);
            let f = ctx.plan.lp.s_regs@[i];
            let w = spec_current_f(post.threads[t], f)->Ok_0;
            &&& tc_step_env(ctx).step_single(pre, post, t)
            &&& (forall|p: CtaState| #[trigger]
                tc_step_env(ctx).step_single(pre, p, t) ==> p == post)
            &&& f32_write(pre, post, t, f, w, e.ideal(phase + 1))
            &&& e.accepts(ctx.l.target_arch, phase + 1, w)
            &&& g2 == (if phase == 2 {
                stored_weight(ctx, g, t, i, w)
            } else {
                g
            })
            &&& weight_element(ctx, rescaling_lane(post, g2, t), t, i)
        }),
{
    hide(mul_rn_f32);
    hide(sub_rn_f32);
    hide(ex2_approx_ftz_f32);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_weight_line(ctx, i, phase);
    lemma_rescaling_member(ctx, t);
    lemma_weight_operands(ctx, pre, g, t, i, phase);
    let r = weight_regs(ctx, i);
    let e = weight_exp_input(ctx, rescaling_lane(pre, g, t), t, i);
    reveal(tc_inv_shapes);
    let (post, w) = lemma_exp_step(tc_step_env(ctx), pre, t, r, e, phase);
    assert(spec_current_f(post.threads[t], r.0) == Ok(w));
    let g2 = if phase == 2 {
        lemma_stored_weight(ctx, pre, g, t, i, w);
        stored_weight(ctx, g, t, i, w)
    } else {
        g
    };
    let y = rescaling_lane(post, g2, t);
    assert(weight_exp_input(ctx, y, t, i) == e);
    // At the first two inline comparisons the column comes directly from the lane base.
    assert(y.th.pc != weight_select(ctx, i) - 1 || i == 0 || i == 2);
    assert(weight_element(ctx, y, t, i));
    (post, g2)
}

} // verus!
