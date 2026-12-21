//! Live row, factor, weight and packing registers at each rescaling instruction.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_rescaling_entry::*;
use super::cta_rescaling_finish::*;
use super::cta_rescaling_joined::*;
pub use super::cta_rescaling_lane::*;
use super::cta_rescaling_pack::*;
use super::cta_rescaling_product::*;
use super::cta_rescaling_running::*;
use super::cta_rescaling_weight_frame::*;
use super::cta_rescaling_weights::*;
use super::plan_types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

/// Band 2: 4-lane max shuffle (`max_shfl0_pc .. rescale_pc`) + rescale (`rescale_pc .. ex2_pc`).
pub open spec fn tc_rescaling_max_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    lane_max_ok(ctx, rescaling_lane(st, g, t), t)
}

#[verifier::opaque]
pub open spec fn lane_max_ok(ctx: TcCtaCtx, g: RescalingLane, t: int) -> bool {
    let th = g.th;
    let gt = g.gt;
    let pc = th.pc as int;
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let f = lp.f_sc;
    let n_s = geo.s_reg_count() as int;
    let o_len = geo.o_reg_count() as int;
    let q_cta = ctx.q_cta_row0();
    let iv = g.iv;
    let m0p = pcs.max_shfl0_pc as int;
    let m1p = pcs.max_shfl1_pc as int;
    let rp = pcs.rescale_pc as int;
    m0p <= pc < pcs.ex2_pc as int ==> {
        &&& (pc > rp ==> joined_max(ctx, g, t, 0))
        &&& (pc > rp + 1 ==> joined_max(ctx, g, t, 1))
        &&& factor_row(ctx, g, 0) && factor_row(ctx, g, 1)
        &&& (forall|oi: int| 0 <= oi < o_len ==> #[trigger] product_cell(ctx, g, t, oi))
        &&& (geo.backend == TcBackend::Wgmma ==> spec_current_p(th, lp.is_diag_p->Some_0) == Ok(
            (gt.iter as int) * 64 >= q_cta + 64 * ctx.t_wg(t),
        ))
        &&& (geo.backend == TcBackend::MmaSync ==> spec_current_r(th, lp.lsc@[0]) == Ok(
            (gt.iter as int) * 32 + 2 * (ctx.t_lane(t) % 4),
        ))
        &&& (forall|i: int|
            #![trigger lp.s_regs@[i]]
            0 <= i < n_s ==> ideal_reg(th, iv, lp.s_regs@[i]) == Some(
                tc_masked_score_ideal(ctx, g, t, i),
            ))
        &&& (pc == m0p ==> (spec_current_f(th, f[0]) matches Ok(w0) && ideal_reg(
            th,
            iv,
            f[0],
        ) matches Some(i0) && tc_lane_max_ok(ctx, g, t, 0, n_s, w0, i0)))
        &&& (pc <= m1p ==> (spec_current_f(th, f[1]) matches Ok(w1) && ideal_reg(
            th,
            iv,
            f[1],
        ) matches Some(i1) && tc_lane_max_ok(ctx, g, t, 1, n_s, w1, i1)))
        &&& (pc == m0p + 1 ==> (spec_current_f(th, f[0]) matches Ok(w0) && ideal_reg(
            th,
            iv,
            f[0],
        ) matches Some(i0) && tc_lane_max_ok(ctx, g, t, 0, n_s, w0, i0) && (spec_current_f(
            th,
            f[2],
        ) matches Ok(wp) && ideal_reg(th, iv, f[2]) matches Some(ip) && tc_lane_max_ok(
            ctx,
            g,
            t - (t % 2) + (1 - (t % 2)),
            0,
            n_s,
            wp,
            ip,
        ))))
        &&& (pc == m0p + 2 ==> (spec_current_f(th, f[0]) matches Ok(w0) && ideal_reg(
            th,
            iv,
            f[0],
        ) matches Some(i0) && tc_pair_max_ok(ctx, g, t, 0, w0, i0)))
        &&& (pc == m0p + 3 ==> (spec_current_f(th, f[0]) matches Ok(w0) && ideal_reg(
            th,
            iv,
            f[0],
        ) matches Some(i0) && tc_pair_max_ok(ctx, g, t, 0, w0, i0) && (spec_current_f(
            th,
            f[2],
        ) matches Ok(wp) && ideal_reg(th, iv, f[2]) matches Some(ip) && tc_pair_max_ok(
            ctx,
            g,
            4 * (t / 4) + ((t % 4) + 2) % 4,
            0,
            wp,
            ip,
        ))))
        &&& (pc == m1p + 1 ==> (spec_current_f(th, f[1]) matches Ok(w1) && ideal_reg(
            th,
            iv,
            f[1],
        ) matches Some(i1) && tc_lane_max_ok(ctx, g, t, 1, n_s, w1, i1) && (spec_current_f(
            th,
            f[2],
        ) matches Ok(wp) && ideal_reg(th, iv, f[2]) matches Some(ip) && tc_lane_max_ok(
            ctx,
            g,
            t - (t % 2) + (1 - (t % 2)),
            1,
            n_s,
            wp,
            ip,
        ))))
        &&& (pc == m1p + 2 ==> (spec_current_f(th, f[1]) matches Ok(w1) && ideal_reg(
            th,
            iv,
            f[1],
        ) matches Some(i1) && tc_pair_max_ok(ctx, g, t, 1, w1, i1)))
        &&& (pc == m1p + 3 ==> (spec_current_f(th, f[1]) matches Ok(w1) && ideal_reg(
            th,
            iv,
            f[1],
        ) matches Some(i1) && tc_pair_max_ok(ctx, g, t, 1, w1, i1) && (spec_current_f(
            th,
            f[2],
        ) matches Ok(wp) && ideal_reg(th, iv, f[2]) matches Some(ip) && tc_pair_max_ok(
            ctx,
            g,
            4 * (t / 4) + ((t % 4) + 2) % 4,
            1,
            wp,
            ip,
        ))))
        &&& (m1p <= pc <= rp ==> (spec_current_f(th, f[0]) matches Ok(w0) && ideal_reg(
            th,
            iv,
            f[0],
        ) matches Some(i0) && tc_tile_max_ok(ctx, g, t, 0, w0, i0)))
        &&& (rp <= pc <= rp + 1 ==> (spec_current_f(th, f[1]) matches Ok(w1) && ideal_reg(
            th,
            iv,
            f[1],
        ) matches Some(i1) && tc_tile_max_ok(ctx, g, t, 1, w1, i1)))
        &&& (pc >= rp + 8 ==> forall|i: int|
            #![trigger lp.s_regs@[i]]
            0 <= i < n_s ==> spec_current_f(th, lp.s_regs@[i]) == Ok(
                tc_masked_score_word(ctx, g, t, i),
            ))
    }
}

/// Band 3: `ex2`, causal zeroing, local+warp sum, `l` update, and BF16x2 packing (`ex2_pc .. stage2_pc`).
pub open spec fn tc_rescaling_ex2_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    lane_ex2_ok(ctx, rescaling_lane(st, g, t), t)
}

#[verifier::opaque]
pub open spec fn lane_ex2_ok(ctx: TcCtaCtx, g: RescalingLane, t: int) -> bool {
    let th = g.th;
    let gt = g.gt;
    let pc = th.pc as int;
    let geo = ctx.geo();
    let regs = &ctx.plan.regs;
    let pcs = ctx.plan.pcs;
    let lp = &ctx.plan.lp;
    let n_s = geo.s_reg_count() as int;
    let o_len = geo.o_reg_count() as int;
    let q_cta = ctx.q_cta_row0();
    let iv = g.iv;
    let ep = pcs.ex2_pc as int;
    let s0p = pcs.sum_shfl0_pc as int;
    let s1p = pcs.sum_shfl1_pc as int;
    let pk = pcs.pack_pc as int;
    &&& (pk <= pc < pcs.stage2_pc as int ==> {
        &&& rescaling_outputs(ctx, g, t)
        &&& rescaling_weight_registers(ctx, g, t)
        &&& lane_weights_match(ctx, gt, t)
        &&& rescaling_packed_prefix(ctx, g, t, pc - pk)
    })
    &&& (s0p < pc < pk ==> {
        &&& running_rows(ctx, g, t)
        &&& rescaled_registers(ctx, g, t)
        &&& rescaling_weight_registers(ctx, g, t)
        &&& butterfly_sums(ctx, g, t, 0) && butterfly_sums(ctx, g, t, 1)
    })
    &&& (ep <= pc <= s0p ==> {
        &&& joined_max(ctx, g, t, 0) && joined_max(ctx, g, t, 1)
        &&& (geo.backend == TcBackend::Wgmma ==> spec_current_p(th, lp.is_diag_p->Some_0) == Ok(
            (gt.iter as int) * 64 >= q_cta + 64 * ctx.t_wg(t),
        ))
        &&& (geo.backend == TcBackend::MmaSync && pc < s0p ==> spec_current_r(th, lp.lsc@[0]) == Ok(
            (gt.iter as int) * 32 + 2 * (ctx.t_lane(t) % 4),
        ))
        &&& rescaled_registers(ctx, g, t)
        &&& (forall|i: int| 0 <= i < o_len ==> #[trigger] before_gather(ctx, g, t, i))
        &&& weight_band(ctx, g, t)
    })
}

} // verus!
