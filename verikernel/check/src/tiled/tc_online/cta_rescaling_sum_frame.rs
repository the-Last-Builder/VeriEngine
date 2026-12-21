//! Preserve the row reduction across the five scalar additions before the final update.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_ex2_exec::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_finish::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_pack::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_running::*;
use super::cta_rescaling_sum::*;
use super::cta_rescaling_sum_exec::*;
use super::cta_rescaling_tile::*;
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
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn sum_dst(ctx: TcCtaCtx, pc: nat, rb: int) -> RegF32 {
    if pc == mass_start(ctx, rb) + 4 {
        running_register(ctx, rb)
    } else {
        ctx.plan.lp.f_sc[rb]
    }
}

pub open spec fn sum_effect(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    out: (CtaState, TcCtaGhost),
    rb: int,
) -> bool {
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(out.0, out.1, t);
    let dst = sum_dst(ctx, x.th.pc, rb);
    &&& (exists|w: int, z: Cut| #[trigger] f32_write(pre, out.0, t, dst, w, z))
    &&& if x.th.pc == mass_start(ctx, rb) + 4 {
        &&& out.1 == set_row_mass(ctx, g, t, rb, y.gt.o_tile[2 * rb].mass_next)
        &&& running_rows(ctx, y, t)
    } else {
        &&& out.1 == g
        &&& butterfly_sums(ctx, y, t, rb)
    }
}

proof fn lemma_sum_registers(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    out: (CtaState, TcCtaGhost),
    rb: int,
)
    requires
        exponent_ready(ctx, pre, g, t),
        rb == 0 || rb == 1,
        mass_start(ctx, rb) < pre.threads[t].pc <= mass_start(ctx, rb) + 4,
        sum_effect(ctx, pre, g, t, out, rb),
    ensures
        rescaled_registers(ctx, rescaling_lane(out.0, out.1, t), t),
        rescaling_weight_registers(ctx, rescaling_lane(out.0, out.1, t), t),
        running_rows(ctx, rescaling_lane(out.0, out.1, t), t),
{
    hide(tile_weights_ok);
    hide(rescaled_cell);
    hide(tile_mass_ok);
    hide(butterfly_sums);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    reveal(tc_regs_disjoint);
    reveal(tc_inv_shapes);
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(out.0, out.1, t);
    let regs = &ctx.plan.regs;
    let dst = sum_dst(ctx, x.th.pc, rb);
    let (w, z) = choose|w: int, z: Cut| #[trigger] f32_write(pre, out.0, t, dst, w, z);
    reveal(lane_ex2_ok);
    assert(rescaled_registers(ctx, x, t));
    assert(rescaling_weight_registers(ctx, x, t));
    touch((y.gt.o_tile[0], y.gt.o_tile[2]));
    if rb == 0 {
    } else {
    }
    if x.th.pc != mass_start(ctx, rb) + 4 {
        assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies #[trigger] running_cell(
            ctx,
            y,
            t,
            i,
        ) by {
            assert(running_cell(ctx, x, t, i));
            let r = tc_s_row_bit(i);
            assert((x.th.pc > mass_start(ctx, r) + 4) == (y.th.pc > mass_start(ctx, r) + 4));
            assert(dst.id != running_register(ctx, r).id);
        }
    }
    assert(running_rows(ctx, y, t));
    assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies {
        let tile = #[trigger] y.gt.o_tile[i];
        let rv = output_row(ctx, y, t, i);
        let r = regs.o_regs@[i];
        &&& spec_current_f(y.th, r) == Ok(tile.num_rescaled)
        &&& ideal_reg(y.th, y.iv, r) == Some(
            rv.samples().fold(0, tile.lo, tile.m_new_ideal).numerator,
        )
    } by {
        touch(x.gt.o_tile[i]);
        assert(regs.o_regs@[i].id != dst.id);
        assert(y.gt.o_tile[i].lo == x.gt.o_tile[i].lo);
    }
    assert(rescaling_weight_registers(ctx, y, t));
}

pub proof fn lemma_sum_lane(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    out: (CtaState, TcCtaGhost),
    rb: int,
)
    requires
        exponent_ready(ctx, pre, g, t),
        rb == 0 || rb == 1,
        mass_start(ctx, rb) < pre.threads[t].pc <= mass_start(ctx, rb) + 4,
        pre.threads[t].pc + 1 < ctx.plan.pcs.pack_pc,
        sum_effect(ctx, pre, g, t, out, rb),
    ensures
        tc_rescaling_ex2_ok(ctx, out.0, out.1, t),
{
    hide(running_cell);
    hide(rescaling_weight_registers);
    hide(rescaled_registers);
    hide(Mass::accum);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    lemma_sum_registers(ctx, pre, g, t, out, rb);
    reveal(tc_inv_shapes);
    reveal(tc_regs_disjoint);
    reveal(lane_ex2_ok);
    let x = rescaling_lane(pre, g, t);
    let y = rescaling_lane(out.0, out.1, t);
    let dst = sum_dst(ctx, x.th.pc, rb);
    let (w, z) = choose|w: int, z: Cut| #[trigger] f32_write(pre, out.0, t, dst, w, z);
    if rb == 0 {
        let f = ctx.plan.lp.f_sc[1];
        assert(dst.id != f.id);
        assert(y.gt.o_tile[2] == x.gt.o_tile[2]);
        assert(butterfly_sums(ctx, y, t, 1));
    } else {
    }
}

} // verus!
