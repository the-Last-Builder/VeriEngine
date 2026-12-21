//! Register and ghost effects of one factor or accumulator instruction.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_float_frame::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_joined::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_product::*;
use super::cta_rescaling_record::*;
use super::cta_rescaling_regs::*;
use super::cta_rescaling_running::*;
use super::cta_rescaling_tile::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_rescaling_weight_mask::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_check::model_proofs::analysis::addition::*;
use verimath_check::model_proofs::analysis::exponential::*;
use verimath_check::model_proofs::analysis::ring::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn factor_dst(ctx: TcCtaCtx, d: int) -> RegF32 {
    if d < 8 {
        alpha_regs(ctx, (d - 2) / 3).0
    } else if d < 10 {
        alpha_regs(ctx, d - 8).1
    } else if d < 12 {
        running_register(ctx, d - 10)
    } else {
        ctx.plan.regs.o_regs@[d - 12]
    }
}

proof fn lemma_product_finite(arch: TargetArch, a: int, b: int, w: int)
    requires
        mul_rn_f32(arch, a, b).allows(w),
    ensures
        Storage::F32.finite(w),
{
}

pub open spec fn product_written(
    ctx: TcCtaCtx,
    x: RescalingLane,
    y: RescalingLane,
    t: int,
    i: int,
    mass: bool,
) -> bool {
    let v = x.gt.o_tile[2 * tc_s_row_bit(i)];
    let a = x.gt.o_acc[i];
    let rv = output_row(ctx, x, t, i);
    let r = product_register(ctx, i, mass);
    let arg = if mass {
        a.mass_word
    } else {
        a.num_word
    };
    &&& (spec_current_f(y.th, r) matches Ok(w) && mul_rn_f32(
        ctx.l.target_arch,
        arg,
        v.alpha,
    ).allows(w))
    &&& ideal_reg(y.th, y.iv, r) == Some(product_ideal(rv, a, v.m_new_ideal, mass))
}

pub open spec fn factor_change(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int) -> bool {
    let d = x.th.pc as int - ctx.plan.pcs.rescale_pc;
    let r = factor_dst(ctx, d);
    &&& y.th.pc == x.th.pc + 1
    &&& y.gt == (TcThreadGhost { o_tile: y.gt.o_tile, ..x.gt })
    &&& y.row_scores == x.row_scores
    &&& float_only(x, y, r)
    &&& (forall|i: int|
        0 <= i < ctx.geo().o_reg_count() ==> #[trigger] y.gt.o_tile[i] == recorded_tile(
            ctx,
            x,
            y,
            i,
        ))
    &&& if d < 8 {
        let e = alpha_input(x, (d - 2) / 3);
        let phase = (d - 2) % 3 + 1;
        &&& (spec_current_f(y.th, r) matches Ok(w) && e.accepts(ctx.l.target_arch, phase, w))
        &&& ideal_reg(y.th, y.iv, r) == Some(e.ideal(phase))
    } else if d < 10 {
        let v = x.gt.o_tile[2 * (d - 8)];
        &&& spec_current_f(y.th, r) == Ok(v.m_new)
        &&& ideal_reg(y.th, y.iv, r) == Some(v.m_new_ideal)
    } else if d < 12 {
        product_written(ctx, x, y, t, 2 * (d - 10), true)
    } else {
        product_written(ctx, x, y, t, d - 12, false)
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_factor_dispatch(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        factor_ready(ctx, pre, g, t),
    ensures
        scalar_next(ctx, pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        factor_change(
            ctx,
            rescaling_lane(pre, g, t),
            rescaling_lane(post, record_rescaling(ctx, pre, post, g, t), t),
            t,
        ),
{
    hide(mul_rn_f32);
    hide(ExpInput::accepts);
    hide(product_ideal);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_rescaling_registers(ctx);
    reveal(tc_inv_shapes);
    reveal(tc_regs_disjoint);
    let x = rescaling_lane(pre, g, t);
    let d = x.th.pc as int - ctx.plan.pcs.rescale_pc;
    let r = factor_dst(ctx, d);
    touch(pre.threads[t]);
    assert(r.id < pre.threads[t].f.len()) by {
        if d < 5 {
        } else if d < 8 {
        } else if d < 12 {
        } else {
            touch(ctx.plan.regs.o_regs@[d - 12]);
        }
    }
    let post = if d < 8 {
        lemma_alpha_step(ctx, pre, g, t, (d - 2) / 3).0
    } else if d < 10 {
        lemma_move_max(ctx, pre, g, t, d - 8)
    } else if d < 12 {
        lemma_product_step(ctx, pre, g, t, 2 * (d - 10), true).0
    } else {
        lemma_product_step(ctx, pre, g, t, d - 12, false).0
    };
    lemma_record_rescaling(ctx, pre, post, g, t);
    let g2 = record_rescaling(ctx, pre, post, g, t);
    let y = rescaling_lane(post, g2, t);
    assert forall|a: RegF32| a.id != r.id implies #[trigger] same_float(x, y, a) by {
        if 8 <= d < 10 {
            assert(same_float(x, rescaling_lane(post, g, t), a));
        }
    }
    assert(float_only(x, y, r));
    if d < 8 {
        assert((d - 2) % 3 == d - 2 - 3 * ((d - 2) / 3));
        let e = alpha_input(x, (d - 2) / 3);
        let phase = (d - 2) % 3 + 1;
        assert(spec_current_f(y.th, r) matches Ok(w) && e.accepts(ctx.l.target_arch, phase, w));
        assert(ideal_reg(y.th, y.iv, r) == Some(e.ideal(phase)));
    } else if d < 10 {
        let v = x.gt.o_tile[2 * (d - 8)];
        assert(spec_current_f(y.th, r) == Ok(v.m_new));
        assert(ideal_reg(y.th, y.iv, r) == Some(v.m_new_ideal));
    } else if d < 12 {
        assert(tc_s_row_bit(2 * (d - 10)) == d - 10);
        let i = 2 * (d - 10);
        let w = spec_current_f(y.th, r)->Ok_0;
        lemma_product_finite(ctx.l.target_arch, x.gt.o_acc[i].mass_word, x.gt.o_tile[i].alpha, w);
        assert(product_written(ctx, x, y, t, i, true));
    } else {
        let i = d - 12;
        let w = spec_current_f(y.th, r)->Ok_0;
        lemma_product_finite(
            ctx.l.target_arch,
            x.gt.o_acc[i].num_word,
            x.gt.o_tile[2 * tc_s_row_bit(i)].alpha,
            w,
        );
        assert(product_written(ctx, x, y, t, i, false));
    }
    assert(factor_change(ctx, x, y, t));
    post
}

pub proof fn lemma_factor_row(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, rb: int)
    requires
        ctx.wf(),
        lane_max_ok(ctx, x, t),
        factor_change(ctx, x, y, t),
        ctx.plan.pcs.rescale_pc + 2 <= x.th.pc < ctx.plan.pcs.ex2_pc,
        rb == 0 || rb == 1,
        x.th.pc == ctx.plan.pcs.rescale_pc + 4 ==> spec_current_f(x.th, ctx.plan.regs.m1) == Ok(
            x.gt.o_acc[2].m_word,
        ) && ideal_reg(x.th, x.iv, ctx.plan.regs.m1) == Some(x.gt.o_acc[2].m_ideal),
    ensures
        factor_row(ctx, y, rb),
        joined_max(ctx, y, t, rb),
{
    hide(alpha_ok);
    hide(ExpInput::accepts);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    reveal(tc_regs_disjoint);
    reveal(lane_max_ok);
    let d = x.th.pc as int - ctx.plan.pcs.rescale_pc;
    let r = alpha_regs(ctx, rb);
    let e = alpha_input(x, rb);
    touch(y.gt.o_tile[2 * rb]);
    if rb == 0 {
    } else {
    }
    assert(factor_row(ctx, x, rb));
    lemma_joined_frame(ctx, x, y, t, rb);
    if d >= 12 {
        touch(ctx.plan.regs.o_regs@[d - 12]);
    }
    if d < 2 + 3 * rb {
        assert(same_float(x, y, r.2));
        assert(same_float(x, y, r.1));
    } else if d <= 4 + 3 * rb {
        assert((d - 2) / 3 == rb);
        assert(same_float(x, y, r.2));
        if d == 4 + 3 * rb {
            reveal(ExpInput::accepts);
        }
    } else {
        assert(same_float(x, y, r.0));
        if d < 8 + rb {
            assert(same_float(x, y, r.2));
        } else if d > 8 + rb {
            assert(same_float(x, y, r.1));
        }
    }
}

} // verus!
