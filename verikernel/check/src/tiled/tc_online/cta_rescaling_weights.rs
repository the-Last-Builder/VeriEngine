//! Live exponent, mask, and local sum registers for each backend's instruction order.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_lane::*;
use super::cta_rescaling_pack::*;
use super::cta_rescaling_reduce::*;
use super::cta_rescaling_sum::*;
use super::plan_mma::*;
use super::plan_types::*;
use super::plan_wgmma::*;
use super::types::*;
use verikernel_model::hardware::scalar::packed::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn weight_start(ctx: TcCtaCtx, i: int) -> int {
    let ep = ctx.plan.pcs.ex2_pc as int;
    if ctx.geo().backend == TcBackend::Wgmma {
        ep + 3 * i
    } else {
        ep + 2 + mma_ex2_off(i)
    }
}

pub open spec fn weight_select(ctx: TcCtaCtx, i: int) -> int {
    let ep = ctx.plan.pcs.ex2_pc as int;
    let skip = if i == 0 || i == 2 {
        0int
    } else {
        1int
    };
    if ctx.geo().backend == TcBackend::Wgmma {
        ep + 100 + wgmma_mask_elem_off(i) + skip
    } else {
        weight_start(ctx, i) + 4 + skip
    }
}

pub open spec fn weight_sum(ctx: TcCtaCtx, i: int) -> int {
    if ctx.geo().backend == TcBackend::Wgmma {
        ctx.plan.pcs.ex2_pc as int + 196 + i
    } else {
        weight_select(ctx, i) + 1
    }
}

pub open spec fn weight_exp_input(ctx: TcCtaCtx, x: RescalingLane, t: int, i: int) -> ExpInput {
    let tile = x.gt.o_tile[2 * tc_s_row_bit(i)];
    ExpInput {
        a: tc_masked_score_word(ctx, x, t, i),
        ia: tc_masked_score_ideal(ctx, x, t, i),
        b: tile.m_new,
        ib: tile.m_new_ideal,
    }
}

pub open spec fn weight_element(ctx: TcCtaCtx, x: RescalingLane, t: int, i: int) -> bool {
    let arch = ctx.l.target_arch;
    let pc = x.th.pc as int;
    let f = ctx.plan.lp.s_regs@[i];
    let row = tc_o_row(ctx, t, i);
    let j = (x.gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
    let e = weight_exp_input(ctx, x, t, i);
    let start = weight_start(ctx, i);
    let sel = weight_select(ctx, i);
    let pf = x.gt.p_f32[i];
    let pb = x.gt.p_bf16[i];
    &&& e.valid()
    &&& (pc < start + 3 ==> {
        let phase = if pc <= start {
            0int
        } else {
            pc - start
        };
        &&& (spec_current_f(x.th, f) matches Ok(w) && e.accepts(arch, phase, w))
        &&& ideal_reg(x.th, x.iv, f) == Some(e.ideal(phase))
    })
    &&& (start + 3 <= pc <= sel ==> {
        &&& (spec_current_f(x.th, f) matches Ok(w) && e.accepts(arch, 3, w) && (j <= row ==> pf
            == w))
        &&& ideal_reg(x.th, x.iv, f) == Some(e.ideal(3))
    })
    &&& (start + 3 <= pc ==> {
        &&& (j > row ==> pf == 0)
        &&& (j <= row ==> e.accepts(arch, 3, pf))
        &&& castable(pf) && cvt_rn_bf16_f32(arch, pf).allows(pb as int)
        &&& Storage::F32.finite(pf) && 0real <= Storage::F32.decode(pf) <= 2real
    })
    &&& (pc > sel ==> spec_current_f(x.th, f) == Ok(pf) && ideal_reg(x.th, x.iv, f) == Some(
        tc_weight_ideal(ctx, row, j, e.ib),
    ))
    &&& (pc == sel ==> spec_current_p(x.th, ctx.plan.lp.loop_p) == Ok(j > row))
    &&& (pc == sel - 1 && i != 0 && i != 2 ==> spec_current_r(
        x.th,
        ctx.plan.lp.lsc@[if ctx.geo().backend == TcBackend::Wgmma {
            2int
        } else {
            1int
        }],
    ) == Ok(j))
}

pub open spec fn mass_reg(x: RescalingLane, r: RegF32, m: Mass, d: nat, k: nat) -> bool {
    &&& ideal_reg(x.th, x.iv, r) == Some(m.ideal)
    &&& (spec_current_f(x.th, r) matches Ok(w) && m.accum(w, d, k))
    &&& m.exact <= 2real * k as real
}

pub open spec fn local_terms(ctx: TcCtaCtx, x: RescalingLane, t: int, rb: int) -> Seq<Mass> {
    let lo = (x.gt.iter * (ctx.geo().bc as nat)) as int;
    let row = tc_o_row(ctx, t, 2 * rb);
    let mi = x.gt.o_tile[2 * rb].m_new_ideal;
    Seq::new(
        ctx.geo().bc as nat,
        |c: int|
            {
                let w = x.gt.p_f32[4 * (c / 8) + 2 * rb + c % 2];
                Mass {
                    exact: Storage::F32.decode(w),
                    ideal: tc_weight_ideal(ctx, row, lo + c, mi),
                    hit: Storage::F32.decode(w) == 1real,
                }
            },
    )
}

pub open spec fn lane_sums(ctx: TcCtaCtx, x: RescalingLane, t: int, rb: int) -> bool {
    let f = ctx.plan.lp.f_sc;
    let p = ctx.plan.pcs;
    let zero = p.ex2_pc as int + rb + if ctx.geo().backend == TcBackend::Wgmma {
        194int
    } else {
        0int
    };
    let pc = x.th.pc as int;
    let n = ctx.geo().bc as int / 4;
    let m = local_terms(ctx, x, t, rb);
    zero < pc <= p.sum_shfl0_pc ==> forall|k: int|
        #![trigger stripe_mass(m,t%4,k as nat)]
        0 <= k <= n && (k == 0 || weight_sum(ctx, 4 * ((k - 1) / 2) + 2 * rb + (k - 1) % 2) < pc)
            && (k == n || pc <= weight_sum(ctx, 4 * (k / 2) + 2 * rb + k % 2)) ==> mass_reg(
            x,
            f[rb],
            stripe_mass(m, t % 4, k as nat),
            k as nat,
            k as nat,
        )
}

pub open spec fn butterfly_sums(ctx: TcCtaCtx, x: RescalingLane, t: int, rb: int) -> bool {
    let f = ctx.plan.lp.f_sc;
    let p = ctx.plan.pcs;
    let start = if rb == 0 {
        p.sum_shfl0_pc as int
    } else {
        p.sum_shfl1_pc as int
    };
    let pc = x.th.pc as int;
    let bc = ctx.geo().bc as nat;
    let k = (bc / 4) as nat;
    let tile = x.gt.o_tile[2 * rb];
    let rv = output_row(ctx, x, t, 2 * rb);
    let v = row_mass(rv.samples(), tile.lo, tile.m_new_ideal, tile.mass_w);
    let pair = 2 * ((t % 4) / 2);
    let other = 2 - pair;
    let a = stripe_mass(v, pair, k).plus(stripe_mass(v, pair + 1, k));
    let b = stripe_mass(v, other, k).plus(stripe_mass(v, other + 1, k));
    &&& (p.sum_shfl0_pc < pc <= start + 1 ==> mass_reg(x, f[rb], stripe_mass(v, t % 4, k), k, k))
    &&& (pc == start + 1 ==> mass_reg(x, f[2], stripe_mass(v, pair + 1 - t % 2, k), k, k))
    &&& (start + 2 <= pc <= start + 3 ==> mass_reg(x, f[rb], a, k + 1, 2 * k + 1))
    &&& (pc == start + 3 ==> mass_reg(x, f[2], b, k + 1, 2 * k + 1))
    &&& (pc == start + 4 ==> mass_reg(x, f[rb], tile_row_mass(rv, tile), k + 2, bc + 3))
}

pub open spec fn weight_band(ctx: TcCtaCtx, x: RescalingLane, t: int) -> bool {
    let p = ctx.plan.pcs;
    let pc = x.th.pc as int;
    let ep = p.ex2_pc as int;
    let lp = &ctx.plan.lp;
    &&& (forall|i: int|
        0 <= i < ctx.geo().s_reg_count() ==> #[trigger] weight_element(ctx, x, t, i))
    &&& (ctx.geo().backend == TcBackend::Wgmma ==> {
        &&& (ep + 96 < pc < ep + 193 ==> spec_current_p(x.th, lp.is_diag_p->Some_0) == Ok(true))
        &&& (ep + 98 <= pc < ep + 193 ==> spec_current_r(x.th, lp.lsc@[0]) == Ok(
            x.gt.iter * 64 + 2 * (t % 4),
        ))
        &&& (ep + 99 <= pc < ep + 193 ==> spec_current_r(x.th, lp.lsc@[1]) == Ok(ctx.t_row1(t)))
    })
    &&& lane_sums(ctx, x, t, 0) && lane_sums(ctx, x, t, 1)
    &&& butterfly_sums(ctx, x, t, 0) && butterfly_sums(ctx, x, t, 1)
    &&& (p.sum_shfl0_pc <= pc ==> rescaling_weight_registers(ctx, x, t))
}

} // verus!
