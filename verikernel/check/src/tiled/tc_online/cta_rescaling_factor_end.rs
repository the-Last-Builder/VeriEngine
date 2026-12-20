//! Establish the exponentiation operands at the last output rescaling instruction.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_factor_exec::*;
use super::cta_rescaling_factor_frame::*;
use super::cta_rescaling_finish::*;
use super::cta_rescaling_gather::*;
use super::cta_rescaling_history::*;
use super::cta_rescaling_hit::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_joined::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_product::*;
use super::cta_rescaling_record::*;
use super::cta_rescaling_tile::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_rescaling_weight_frame::*;
use super::cta_rescaling_weight_mask::*;
use super::cta_rescaling_weights::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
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

proof fn lemma_zero_phase(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    y: RescalingLane,
    i: int,
)
    requires
        factor_ready(ctx, pre, g, t),
        factor_change(ctx, rescaling_lane(pre, g, t), y, t),
        factors_saved(ctx, y, t),
        y.th.pc == ctx.plan.pcs.ex2_pc,
        0 <= i < ctx.geo().s_reg_count(),
    ensures
        weight_element(ctx, y, t, i),
{
    lemma_rescaling_plan(ctx);
    assert(tc_th_loop_ok(ctx, pre, g, t)) by {
        reveal(tc_inv_threads);
    }
    lemma_masked_bound(ctx, pre, g, t, i);
    let rb = tc_s_row_bit(i);
    if rb == 0 {
    } else {
    }
    assert(factor_row(ctx, y, rb));
    lemma_joined_covers(ctx, y, t, i);
    assert(weight_exp_input(ctx, y, t, i).valid());
    touch(ctx.plan.lp.s_regs@[i]);
    lemma_weight_slot(ctx, y.th.pc as int, i);
    assert(y.th.pc <= weight_start(ctx, i)) by {
        if ctx.geo().backend == TcBackend::Wgmma {
        } else if i == 0 {
        } else if i == 1 {
        } else if i == 2 {
        } else {
        }
    }
    reveal(ExpInput::accepts);
}

proof fn lemma_ready_column(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    y: RescalingLane,
    i: int,
)
    requires
        factor_ready(ctx, pre, g, t),
        rescaling_history(ctx, pre, g),
        factor_change(ctx, rescaling_lane(pre, g, t), y, t),
        factors_saved(ctx, y, t),
        y.th.pc == ctx.plan.pcs.ex2_pc,
        0 <= i < ctx.geo().o_reg_count(),
    ensures
        before_gather(ctx, y, t, i),
        spec_current_f(y.th, ctx.plan.regs.o_regs@[i]) == Ok(y.gt.o_tile[i].num_rescaled),
        ideal_reg(y.th, y.iv, ctx.plan.regs.o_regs@[i]) == Some(
            output_row(ctx, y, t, i).samples().fold(
                0,
                y.gt.o_tile[i].lo,
                y.gt.o_tile[i].m_new_ideal,
            ).numerator,
        ),
{
    hide(alpha_ok);
    hide(mul_rn_f32);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_threads);
    assert(tc_th_loop_ok(ctx, pre, g, t) && tc_th_persist_ok(ctx, pre, g, t));
    lemma_output_valid(ctx, pre, g, t, i);
    lemma_max_hit(ctx, pre, g, t, i);
    let rb = tc_s_row_bit(i);
    touch((y.gt.o_tile[i], g.th[t].o_acc[i]));
    assert(product_cell(ctx, y, t, i));
    if rb == 0 {
    } else {
    }
    assert(factor_row(ctx, y, rb));
}

pub proof fn lemma_factor_advance(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int) -> (post:
    CtaState)
    requires
        factor_ready(ctx, pre, g, t),
        rescaling_history(ctx, pre, g),
    ensures
        scalar_next(ctx, pre, post, t),
        post.threads[t].pc == pre.threads[t].pc + 1,
        tc_rescaling_max_ok(ctx, post, record_rescaling(ctx, pre, post, g, t), t),
        tc_rescaling_ex2_ok(ctx, post, record_rescaling(ctx, pre, post, g, t), t),
{
    hide(product_cell);
    hide(before_gather);
    hide(weight_element);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let post = lemma_factor_dispatch(ctx, pre, g, t);
    let g2 = record_rescaling(ctx, pre, post, g, t);
    let y = rescaling_lane(post, g2, t);
    lemma_factor_frame(ctx, pre, g, t, y);
    reveal(lane_ex2_ok);
    if y.th.pc == ctx.plan.pcs.ex2_pc {
        let regs = &ctx.plan.regs;
        assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies {
            let tile = #[trigger] y.gt.o_tile[i];
            let rv = output_row(ctx, y, t, i);
            let f = regs.o_regs@[i];
            &&& before_gather(ctx, y, t, i)
            &&& spec_current_f(y.th, f) == Ok(tile.num_rescaled)
            &&& ideal_reg(y.th, y.iv, f) == Some(
                rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator,
            )
        } by {
            lemma_ready_column(ctx, pre, g, t, y, i);
        }
        assert forall|i: int| 0 <= i < ctx.geo().s_reg_count() implies #[trigger] weight_element(
            ctx,
            y,
            t,
            i,
        ) by {
            lemma_zero_phase(ctx, pre, g, t, y, i);
        }
        assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies #[trigger] before_gather(
            ctx,
            y,
            t,
            i,
        ) by {
            touch(y.gt.o_tile[i]);
        }
        assert(rescaled_registers(ctx, y, t));
        assert(weight_band(ctx, y, t));
        assert(lane_ex2_ok(ctx, y, t));
    }
    post
}

} // verus!
