//! Carry the saved factors, mass and output columns through their individual writes.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_factor_exec::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_joined::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_product::*;
use super::cta_rescaling_running::*;
use super::cta_rescaling_s1::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_wgmma_seq::*;
use super::plan_extract::*;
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

proof fn lemma_old_product(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, i: int)
    requires
        factor_ready(ctx, pre, g, t),
        pre.threads[t].pc == ctx.plan.pcs.rescale_pc + 7,
        0 <= i < ctx.geo().o_reg_count(),
    ensures
        ({
            let x = rescaling_lane(pre, g, t);
            let a = x.gt.o_acc[i];
            let rb = tc_s_row_bit(i);
            let base = x.gt.o_acc[2 * rb];
            let rv = output_row(ctx, x, t, i);
            let m = running_register(ctx, rb);
            let o = ctx.plan.regs.o_regs@[i];
            &&& 0 <= a.t < rv.base.t_max as int <= 128
            &&& a.m_word == base.m_word && a.m_ideal == base.m_ideal
            &&& a.mass_word == base.mass_word && a.k_done == x.gt.o_tile[i].lo
            &&& spec_current_f(x.th, m) == Ok(a.mass_word)
            &&& ideal_reg(x.th, x.iv, m) == Some(rv.samples().fold(0, a.k_done, a.m_ideal).mass)
            &&& spec_current_f(x.th, o) == Ok(a.num_word)
            &&& ideal_reg(x.th, x.iv, o) == Some(
                rv.samples().fold(0, a.k_done, a.m_ideal).numerator,
            )
        }),
{
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    reveal(tc_inv_threads);
    let x = rescaling_lane(pre, g, t);
    assert(tc_th_loop_ok(ctx, pre, g, t) && tc_th_persist_ok(ctx, pre, g, t));
    lemma_score_bounds(ctx, t, 0, x.gt.iter);
    touch((x.gt.o_acc[i], x.gt.o_acc[2 * tc_s_row_bit(i)]));
    assert(product_cell(ctx, x, t, i)) by {
        reveal(lane_max_ok);
    }
    lemma_cta_ctx_coords(ctx);
    assert(x.gt.iter < ctx.geo().max_kv_iters() <= 128) by {
        reveal(TcCtaCtx::wf);
        reveal(tc_plan_valid);
        reveal(TcGeo::valid);
    }
    if tc_s_row_bit(i) == 0 {
    } else {
    }
}

proof fn lemma_mass_written(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, i: int)
    requires
        ctx.wf(),
        lane_max_ok(ctx, x, t),
        factor_change(ctx, x, y, t),
        0 <= i < ctx.geo().o_reg_count(),
        x.th.pc == ctx.plan.pcs.rescale_pc + 10 + tc_s_row_bit(i),
        x.gt.iter < ctx.num_iters(),
        0 <= t < ctx.n_threads(),
    ensures
        product_written(ctx, x, y, t, i, true),
{
    hide(mul_rn_f32);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let rb = tc_s_row_bit(i);
    let j = 2 * rb;
    assert(tc_s_row_bit(j) == rb);
    assert(product_cell(ctx, x, t, i) && product_cell(ctx, x, t, j)) by {
        reveal(lane_max_ok);
    }
    assert(product_written(ctx, x, y, t, j, true));
    let a = output_row(ctx, x, t, i).samples();
    let b = output_row(ctx, x, t, j).samples();
    assert(tc_o_row(ctx, t, i) == tc_o_row(ctx, t, j));
    assert(a.scores == b.scores && a.active == b.active);
    lemma_score_bounds(ctx, t, 0, x.gt.iter);
    lemma_mass_column(a, b, x.gt.o_acc[i].k_done, x.gt.o_tile[j].m_new_ideal);
}

#[verifier::rlimit(20)]
pub proof fn lemma_product_cell(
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
        0 <= i < ctx.geo().o_reg_count(),
    ensures
        product_cell(ctx, y, t, i),
{
    hide(mul_rn_f32);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    reveal(tc_regs_disjoint);
    let x = rescaling_lane(pre, g, t);
    let d = x.th.pc as int - ctx.plan.pcs.rescale_pc;
    let rb = tc_s_row_bit(i);
    let j = 2 * rb;
    let o = ctx.plan.regs.o_regs@[i];
    let m = running_register(ctx, rb);
    touch((y.gt.o_tile[i], y.gt.o_tile[j], o));
    assert(product_cell(ctx, x, t, i)) by {
        reveal(lane_max_ok);
    }
    if d < 7 {
        return;
    }
    if d == 7 {
        lemma_old_product(ctx, pre, g, t, i);
    }
    if d >= 12 {
        touch(ctx.plan.regs.o_regs@[d - 12]);
    }
    if d == 10 + rb {
        assert(tc_th_loop_ok(ctx, pre, g, t)) by {
            reveal(tc_inv_threads);
        }
        lemma_mass_written(ctx, x, y, t, i);
    } else {
        assert(same_float(x, y, m));
    }
    if d == 12 + i {
        assert(product_written(ctx, x, y, t, i, false));
    } else {
        assert(same_float(x, y, o));
    }
}

pub proof fn lemma_factor_scores(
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
        0 <= i < ctx.geo().s_reg_count(),
    ensures
        ({
            let r = ctx.plan.lp.s_regs@[i];
            &&& ideal_reg(y.th, y.iv, r) == Some(tc_masked_score_ideal(ctx, y, t, i))
            &&& (y.th.pc >= ctx.plan.pcs.rescale_pc + 8 ==> spec_current_f(y.th, r) == Ok(
                tc_masked_score_word(ctx, y, t, i),
            ))
        }),
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let x = rescaling_lane(pre, g, t);
    let d = x.th.pc as int - ctx.plan.pcs.rescale_pc;
    let r = ctx.plan.lp.s_regs@[i];
    reveal(tc_regs_disjoint);
    if d >= 12 {
        touch(ctx.plan.regs.o_regs@[d - 12]);
    }
    assert(same_float(x, y, r));
    reveal(lane_max_ok);
    if d == 7 {
        reveal(tc_inv_threads);
        assert(tc_th_loop_scaled_ok(ctx, pre, g, t));
        touch(g.th[t].s_scaled[i]);
    }
}

pub open spec fn factors_saved(ctx: TcCtaCtx, y: RescalingLane, t: int) -> bool {
    let lp = &ctx.plan.lp;
    let pc = y.th.pc;
    &&& joined_max(ctx, y, t, 0) && joined_max(ctx, y, t, 1)
    &&& factor_row(ctx, y, 0) && factor_row(ctx, y, 1)
    &&& (forall|i: int| 0 <= i < ctx.geo().o_reg_count() ==> #[trigger] product_cell(ctx, y, t, i))
    &&& (forall|i: int|
        #![trigger lp.s_regs@[i]]
        0 <= i < ctx.geo().s_reg_count() ==> {
            let r = lp.s_regs@[i];
            &&& ideal_reg(y.th, y.iv, r) == Some(tc_masked_score_ideal(ctx, y, t, i))
            &&& (pc >= ctx.plan.pcs.rescale_pc + 8 ==> spec_current_f(y.th, r) == Ok(
                tc_masked_score_word(ctx, y, t, i),
            ))
        })
    &&& (ctx.geo().backend == TcBackend::Wgmma ==> spec_current_p(y.th, lp.is_diag_p->Some_0) == Ok(
        y.gt.iter * 64 >= ctx.q_cta_row0() + 64 * ctx.t_wg(t),
    ))
    &&& (ctx.geo().backend == TcBackend::MmaSync ==> spec_current_r(y.th, lp.lsc@[0]) == Ok(
        y.gt.iter * 32 + 2 * (ctx.t_lane(t) % 4),
    ))
}

pub proof fn lemma_factor_frame(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    y: RescalingLane,
)
    requires
        factor_ready(ctx, pre, g, t),
        factor_change(ctx, rescaling_lane(pre, g, t), y, t),
    ensures
        factors_saved(ctx, y, t),
        lane_max_ok(ctx, y, t),
{
    hide(product_cell);
    hide(factor_row);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let x = rescaling_lane(pre, g, t);
    if x.th.pc == ctx.plan.pcs.rescale_pc + 4 {
        assert(tc_th_persist_ok(ctx, pre, g, t)) by {
            reveal(tc_inv_threads);
        }
        touch(x.gt.o_acc[2]);
    }
    lemma_factor_row(ctx, x, y, t, 0);
    lemma_factor_row(ctx, x, y, t, 1);
    let lp = &ctx.plan.lp;
    assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies #[trigger] product_cell(
        ctx,
        y,
        t,
        i,
    ) by {
        lemma_product_cell(ctx, pre, g, t, y, i);
    }
    assert forall|i: int| #![trigger lp.s_regs@[i]] 0 <= i < ctx.geo().s_reg_count() implies {
        let r = lp.s_regs@[i];
        &&& ideal_reg(y.th, y.iv, r) == Some(tc_masked_score_ideal(ctx, y, t, i))
        &&& (y.th.pc >= ctx.plan.pcs.rescale_pc + 8 ==> spec_current_f(y.th, r) == Ok(
            tc_masked_score_word(ctx, y, t, i),
        ))
    } by {
        lemma_factor_scores(ctx, pre, g, t, y, i);
    }
    reveal(lane_max_ok);
    assert(factors_saved(ctx, y, t));
}

} // verus!
