//! Pair and quad additions use one butterfly step with two different operand widths.
use super::cta_ctx::*;
use super::cta_exec_ctrl::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_ex2::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_mass_step::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_reduce::*;
use super::cta_rescaling_sum::*;
use super::cta_rescaling_sum_exec::*;
use super::cta_rescaling_weights::*;
use super::cta_sym_aux::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_check::model_proofs::analysis::addition::*;
use verimath_check::model_proofs::analysis::cut::*;
use verimath_check::model_proofs::analysis::exponential::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn pair_inputs(ctx: TcCtaCtx, x: RescalingLane, t: int, rb: int) -> (
    Mass,
    Mass,
    nat,
    nat,
) {
    let f = ctx.plan.lp.f_sc;
    let tile = x.gt.o_tile[2 * rb];
    let rv = output_row(ctx, x, t, 2 * rb);
    let v = row_mass(rv.samples(), tile.lo, tile.m_new_ideal, tile.mass_w);
    let k = (ctx.geo().bc / 4) as nat;
    let p = 2 * ((t % 4) / 2);
    let q = 2 - p;
    let first = x.th.pc == mass_start(ctx, rb) + 1;
    let a = if first {
        stripe_mass(v, t % 4, k)
    } else {
        stripe_mass(v, p, k).plus(stripe_mass(v, p + 1, k))
    };
    let b = if first {
        stripe_mass(v, p + 1 - t % 2, k)
    } else {
        stripe_mass(v, q, k).plus(stripe_mass(v, q + 1, k))
    };
    let (d, n) = if first {
        (k, k)
    } else {
        (k + 1, 2 * k + 1)
    };

    (a, b, d, n)
}

proof fn lemma_pair_inputs(ctx: TcCtaCtx, x: RescalingLane, t: int, rb: int)
    requires
        ctx.wf(),
        rb == 0 || rb == 1,
        x.th.pc == mass_start(ctx, rb) + 1 || x.th.pc == mass_start(ctx, rb) + 3,
        butterfly_sums(ctx, x, t, rb),
    ensures
        ({
            let (a, b, d, n) = pair_inputs(ctx, x, t, rb);
            let f = ctx.plan.lp.f_sc;
            &&& mass_reg(x, f[rb], a, d, n)
            &&& mass_reg(x, f[2], b, d, n)
            &&& d <= 17 && n <= 33
        }),
{
    hide(mass_reg);
    hide(stripe_mass);
    hide(Mass::plus);
    lemma_rescaling_plan(ctx);
    if rb == 0 {
    } else {
    }
}

proof fn lemma_pair_output(ctx: TcCtaCtx, x: RescalingLane, y: RescalingLane, t: int, rb: int)
    requires
        ctx.wf(),
        rb == 0 || rb == 1,
        x.th.pc == mass_start(ctx, rb) + 1 || x.th.pc == mass_start(ctx, rb) + 3,
        x.gt.o_tile[2 * rb].hi - x.gt.o_tile[2 * rb].lo == ctx.geo().bc,
        x.gt == y.gt,
        x.row_scores == y.row_scores,
        y.th.pc == x.th.pc + 1,
        ({
            let (a, b, d, n) = pair_inputs(ctx, x, t, rb);
            &&& a.plus(b) == b.plus(a)
            &&& mass_reg(y, ctx.plan.lp.f_sc[rb], a.plus(b), d + 1, 2 * n + 1)
        }),
    ensures
        butterfly_sums(ctx, y, t, rb),
{
    hide(mass_reg);
    hide(stripe_mass);
    hide(Mass::plus);
    hide(row_mass);
    lemma_rescaling_plan(ctx);
    let f = ctx.plan.lp.f_sc;
    let tile = x.gt.o_tile[2 * rb];
    let rv = output_row(ctx, x, t, 2 * rb);
    let v = row_mass(rv.samples(), tile.lo, tile.m_new_ideal, tile.mass_w);
    let k = (ctx.geo().bc / 4) as nat;
    let p = 2 * ((t % 4) / 2);
    let q = 2 - p;
    let first = x.th.pc == mass_start(ctx, rb) + 1;
    let a = if first {
        stripe_mass(v, t % 4, k)
    } else {
        stripe_mass(v, p, k).plus(stripe_mass(v, p + 1, k))
    };
    let b = if first {
        stripe_mass(v, p + 1 - t % 2, k)
    } else {
        stripe_mass(v, q, k).plus(stripe_mass(v, q + 1, k))
    };
    let (d, n) = if first {
        (k, k)
    } else {
        (k + 1, 2 * k + 1)
    };

    let m = a.plus(b);
    if first {
        if t % 2 == 0 {
        } else {
        }
        assert(m == stripe_mass(v, p, k).plus(stripe_mass(v, p + 1, k)));
    } else {
        if p == 0 {
        } else {
        }
        assert(m == tile_row_mass(rv, tile));
    }
    assert(output_row(ctx, y, t, 2 * rb) == rv);
    if rb == 0 {
    } else {
    }
}

proof fn lemma_pair_line(ctx: TcCtaCtx, pc: nat, rb: int)
    requires
        ctx.wf(),
        rb == 0 || rb == 1,
        pc == mass_start(ctx, rb) + 1 || pc == mass_start(ctx, rb) + 3,
    ensures
        ({
            let f = ctx.plan.lp.f_sc;
            ctx.lines()[pc as int] == (FlatPtxLine::Inst {
                inst: KernelInst::AddRnF32 {
                    dst_f: f[rb],
                    lhs_f: f[rb],
                    rhs_f32: F32Operand::Reg { reg: f[2] },
                },
            })
        }),
{
    lemma_rescaling_ex2_plan(ctx);
    lemma_rescaling_plan(ctx);
    if rb == 0 {
    } else {
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_sum_pair_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    rb: int,
) -> (out: (CtaState, int))
    requires
        scalar_ready(ctx, pre, g, t),
        rb == 0 || rb == 1,
        pre.threads[t].pc == mass_start(ctx, rb) + 1 || pre.threads[t].pc == mass_start(ctx, rb)
            + 3,
        butterfly_sums(ctx, rescaling_lane(pre, g, t), t, rb),
        g.th[t].o_tile[2 * rb].hi - g.th[t].o_tile[2 * rb].lo == ctx.geo().bc,
    ensures
        ({
            let x = rescaling_lane(pre, g, t);
            let y = rescaling_lane(out.0, g, t);
            let f = ctx.plan.lp.f_sc[rb];
            &&& tc_step_env(ctx).step_single(pre, out.0, t)
            &&& (forall|s: CtaState| #[trigger]
                tc_step_env(ctx).step_single(pre, s, t) ==> s == out.0)
            &&& (exists|z: Cut| #[trigger] f32_write(pre, out.0, t, f, out.1, z))
            &&& butterfly_sums(ctx, y, t, rb)
        }),
{
    hide(Mass::accum);
    hide(Mass::plus);
    hide(butterfly_sums);
    hide(pair_inputs);
    lemma_prologue_geo_facts(ctx);
    lemma_pair_line(ctx, pre.threads[t].pc, rb);
    reveal(tc_inv_shapes);
    let x = rescaling_lane(pre, g, t);
    let f = ctx.plan.lp.f_sc;
    let (a, b, d, n) = pair_inputs(ctx, x, t, rb);
    lemma_pair_inputs(ctx, x, t, rb);
    let ua = spec_current_f(x.th, f[rb])->Ok_0;
    let ub = spec_current_f(x.th, f[2])->Ok_0;
    if rb == 0 {
    } else {
    }
    assert(mass_reg(x, f[rb], a, d, n) && mass_reg(x, f[2], b, d, n));
    let env = tc_step_env(ctx);
    assert(mass_operands(env, pre, t, (f[rb], f[2]), (ua, a.ideal), (ub, b.ideal)));
    let out = lemma_butterfly_mass_step(env, pre, t, (f[rb], f[2]), ((a, ua), (b, ub)), (d, n));
    let y = rescaling_lane(out.0, g, t);
    let m = a.plus(b);
    assert(f32_write(pre, out.0, t, f[rb], out.1, m.ideal));
    assert(mass_reg(y, f[rb], m, d + 1, 2 * n + 1));
    assert(y.th.pc == x.th.pc + 1);
    assert(m == b.plus(a));
    lemma_pair_output(ctx, x, y, t, rb);
    out
}

} // verus!
