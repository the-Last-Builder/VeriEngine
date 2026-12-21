//! Preservation through exponentiation, causal masking, and the local row sums.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_finish::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_joined::*;
use super::cta_rescaling_local_sums::*;
use super::cta_rescaling_pack::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_running::*;
use super::cta_rescaling_sum::*;
use super::cta_rescaling_tile::*;
use super::cta_rescaling_weight_cursor::*;
use super::cta_rescaling_weights::*;
use super::cta_wgmma_seq::*;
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

pub open spec fn before_gather(ctx: TcCtaCtx, x: RescalingLane, t: int, oi: int) -> bool {
    let rv = output_row(ctx, x, t, oi);
    let a = x.gt.o_acc[oi];
    let v = x.gt.o_tile[oi];
    let row = tc_o_row(ctx, t, oi);
    let rb = tc_s_row_bit(oi);
    let root = x.gt.o_tile[2 * rb];
    let l = running_register(ctx, rb);
    let bc = ctx.geo().bc as nat;
    let f = Storage::F32;
    &&& v.lo == a.k_done && v.lo == (x.gt.iter * bc) as int && v.hi == ((x.gt.iter + 1) * bc) as int
    &&& rv.valid() && tc_online_acc_inv(rv, a)
    &&& rescaled_cell(rv, a, v)
    &&& v.m_new == root.m_new && v.m_new_ideal == root.m_new_ideal && v.mass_rescaled
        == root.mass_rescaled
    &&& spec_current_f(x.th, l) == Ok(v.mass_rescaled)
    &&& ideal_reg(x.th, x.iv, l) == Some(rv.samples().fold(0, v.lo, v.m_new_ideal).mass)
    &&& ((a.mass_ge_one && f.decode(a.m_word) == f.decode(v.m_new)) || exists|j: int|
        v.lo <= j < v.hi && j <= row && f.decode(#[trigger] x.row_scores[row - ctx.q_cta_row0()][j])
            == f.decode(v.m_new))
}

proof fn lemma_weight_outputs(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int)
    requires
        ctx.wf(),
        ctx.plan.pcs.ex2_pc <= x.th.pc < ctx.plan.pcs.sum_shfl0_pc,
        weight_changes(ctx, x, y, t),
        rescaled_registers(ctx, x, t),
        forall|i: int| 0 <= i < ctx.geo().o_reg_count() ==> #[trigger] before_gather(ctx, x, t, i),
    ensures
        rescaled_registers(ctx, y, t),
        forall|i: int| 0 <= i < ctx.geo().o_reg_count() ==> #[trigger] before_gather(ctx, y, t, i),
{
    hide(rescaled_cell);
    hide(mass_reg);
    hide(weight_element);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    reveal(tc_regs_disjoint);
    let regs = &ctx.plan.regs;
    let k = weight_slot(ctx, x.th.pc as int);
    let lp = &ctx.plan.lp;
    if weight_header(ctx, x.th.pc as int) {
    } else if k >= 0 {
        touch(lp.s_regs@[k]);
    } else {
    }
    assert(same_float(x, y, regs.m0) && same_float(x, y, regs.m1));
    assert(same_float(x, y, regs.l0) && same_float(x, y, regs.l1));
    assert forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() implies #[trigger] before_gather(
        ctx,
        y,
        t,
        oi,
    ) by {
        assert(before_gather(ctx, x, t, oi));
        if tc_s_row_bit(oi) == 0 {
        } else {
        }
    }
    assert forall|oi: int| 0 <= oi < ctx.geo().o_reg_count() implies {
        let v = #[trigger] y.gt.o_tile[oi];
        let r = regs.o_regs@[oi];
        &&& spec_current_f(y.th, r) == Ok(v.num_rescaled)
        &&& ideal_reg(y.th, y.iv, r) == Some(
            output_row(ctx, y, t, oi).samples().fold(0, v.lo, v.m_new_ideal).numerator,
        )
    } by {
        assert(same_float(x, y, regs.o_regs@[oi]));
        touch(x.gt.o_tile[oi]);
    }
}

proof fn lemma_weight_registers_ready(ctx: TcCtaCtx, x: RescalingLane, t: int)
    requires
        ctx.wf(),
        x.th.pc == ctx.plan.pcs.sum_shfl0_pc,
        forall|i: int| 0 <= i < ctx.geo().s_reg_count() ==> #[trigger] weight_element(ctx, x, t, i),
    ensures
        rescaling_weight_registers(ctx, x, t),
{
    hide(ExpInput::accepts);
    assert forall|i: int|
        #![trigger ctx.plan.lp.s_regs@[i]]
        0 <= i < ctx.geo().s_reg_count() implies {
        let f = ctx.plan.lp.s_regs@[i];
        let e = weight_exp_input(ctx, x, t, i);
        let j = (x.gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
        &&& spec_current_f(x.th, f) == Ok(x.gt.p_f32[i])
        &&& ideal_reg(x.th, x.iv, f) == Some(tc_weight_ideal(ctx, tc_o_row(ctx, t, i), j, e.ib))
        &&& castable(x.gt.p_f32[i]) && cvt_rn_bf16_f32(ctx.l.target_arch, x.gt.p_f32[i]).allows(
            x.gt.p_bf16[i] as int,
        )
    } by {
        lemma_weight_slot(ctx, x.th.pc as int, i);
        assert(weight_element(ctx, x, t, i));
    }
}

pub proof fn lemma_weight_lane(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int)
    requires
        ctx.wf(),
        0 <= t < ctx.n_threads(),
        ctx.plan.pcs.ex2_pc <= x.th.pc < y.th.pc <= ctx.plan.pcs.sum_shfl0_pc,
        lane_ex2_ok(ctx, x, t),
        weight_changes(ctx, x, y, t),
    ensures
        lane_ex2_ok(ctx, y, t),
{
    hide(before_gather);
    hide(rescaled_registers);
    hide(rescaling_weight_registers);
    hide(weight_element);
    hide(mass_reg);
    hide(lane_sums);
    hide(Mass::accum);
    lemma_rescaling_plan(ctx);
    reveal(lane_ex2_ok);
    lemma_joined_frame(ctx, x, y, t, 0);
    lemma_joined_frame(ctx, x, y, t, 1);
    lemma_weight_outputs(ctx, x, y, t);
    lemma_lane_sums(ctx, x, y, t, 0);
    lemma_lane_sums(ctx, x, y, t, 1);
    assert forall|i: int| 0 <= i < ctx.geo().s_reg_count() implies #[trigger] weight_element(
        ctx,
        y,
        t,
        i,
    ) by {
        lemma_weight_cursor(ctx, x, y, t, i);
    }
    if y.th.pc == ctx.plan.pcs.sum_shfl0_pc {
        lemma_weight_registers_ready(ctx, y, t);
    }
    if ctx.geo().backend == TcBackend::Wgmma {
        let d = x.th.pc as int - ctx.plan.pcs.ex2_pc;
        if d == 96 {
        } else if d == 97 {
        } else if d == 98 {
        } else {
        }
    }
    assert(weight_band(ctx, y, t));
}

} // verus!
