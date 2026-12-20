//! Per-lane score fragments, masked values, and witnesses for both maxima.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_base::*;
use super::cta_rescaling_s1::*;
use super::cta_rescaling_score_exec::*;
use super::plan_loop_shared::*;
use super::plan_types::*;
use super::types::*;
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

/// All local data used by a lane between the two matrix operations.
pub ghost struct RescalingLane {
    pub th: ThreadState,
    pub iv: IdealValues,
    pub packed: Map<(u32, int), Cut>,
    pub gt: TcThreadGhost,
    pub row_scores: Seq<Seq<int>>,
}

pub open spec fn rescaling_lane(st: CtaState, g: TcCtaGhost, t: int) -> RescalingLane {
    RescalingLane {
        th: st.threads[t],
        iv: IdealValues { regs: st.ideal_regs[t], words: Map::empty() },
        packed: st.packed_regs[t],
        gt: g.th[t],
        row_scores: g.row_scores,
    }
}

/// Whether element `i in 0..n_s` belongs to `row_bit` (`0` = row0, `1` = row1).
pub open spec fn tc_s_row_bit(i: int) -> int {
    if (i % 4) < 2 {
        0
    } else {
        1
    }
}

/// Whether element `i in 0..n_s` has already been folded into `f_sc[row_bit]`
/// after `k` steps of `tc_local_max_valid`.
pub open spec fn tc_local_max_seen(i: int, row_bit: int, k: int) -> bool {
    tc_s_row_bit(i) == row_bit && (if k <= 0 {
        false
    } else if k == 1 {
        i == 0
    } else if k == 2 {
        i == 0 || i == 2
    } else {
        i < k
    })
}

/// Masked Stage-1 score word for thread `t` element `i`.
pub open spec fn tc_masked_score_word(ctx: TcCtaCtx, g: RescalingLane, t: int, i: int) -> int {
    let row = tc_o_row(ctx, t, i);
    let j = (g.gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
    if j <= row {
        g.row_scores[row - ctx.q_cta_row0()][j]
    } else {
        TC_NEG_16 as int
    }
}

/// Masked Stage-1 ideal score Cut for thread `t` element `i`.
pub open spec fn tc_masked_score_ideal(ctx: TcCtaCtx, g: RescalingLane, t: int, i: int) -> Cut {
    let row = tc_o_row(ctx, t, i);
    let j = (g.gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
    if j <= row {
        scaled_score_ideal(ctx.geo().feat_dim, ctx.row_dot(row, j))
    } else {
        Cut::point(-16real)
    }
}

/// Physical and ideal maxima can have different witnesses.
pub ghost struct Maximum {
    pub word: int,
    pub ideal: Cut,
}

impl Maximum {
    pub open spec fn bounded(self) -> bool {
        &&& Storage::F32.finite(self.word)
        &&& -16real <= Storage::F32.decode(self.word) <= 16real
        &&& self.ideal.wf()
    }

    pub open spec fn covers(self, b: Maximum) -> bool {
        &&& Storage::F32.decode(b.word) <= Storage::F32.decode(self.word)
        &&& b.ideal.le(self.ideal)
    }
}

pub open spec fn score_at(ctx: TcCtaCtx, x: RescalingLane, k: (int, int)) -> Maximum {
    Maximum {
        word: tc_masked_score_word(ctx, x, k.0, k.1),
        ideal: tc_masked_score_ideal(ctx, x, k.0, k.1),
    }
}

pub open spec fn max_domain(base: int, width: int, rb: int, n: int) -> ISet<(int, int)> {
    ISet::new(
        |k: (int, int)| base <= k.0 < base + width && 0 <= k.1 && tc_local_max_seen(k.1, rb, n),
    )
}

pub open spec fn maximum_over(
    ctx: TcCtaCtx,
    x: RescalingLane,
    s: ISet<(int, int)>,
    m: Maximum,
) -> bool {
    let f = Storage::F32;
    &&& m.bounded()
    &&& (forall|k: (int, int)| #[trigger] s.contains(k) ==> m.covers(score_at(ctx, x, k)))
    &&& (exists|k: (int, int)| #[trigger]
        s.contains(k) && f.decode(score_at(ctx, x, k).word) == f.decode(m.word))
    &&& (exists|k: (int, int)| #[trigger] s.contains(k) && score_at(ctx, x, k).ideal == m.ideal)
}

pub open spec fn tc_lane_max_ok(
    ctx: TcCtaCtx,
    x: RescalingLane,
    t: int,
    rb: int,
    n: int,
    word: int,
    ideal: Cut,
) -> bool {
    maximum_over(ctx, x, max_domain(t, 1, rb, n), Maximum { word, ideal })
}

pub open spec fn tc_pair_max_ok(
    ctx: TcCtaCtx,
    x: RescalingLane,
    t: int,
    rb: int,
    word: int,
    ideal: Cut,
) -> bool {
    maximum_over(
        ctx,
        x,
        max_domain(2 * (t / 2), 2, rb, ctx.geo().s_reg_count() as int),
        Maximum { word, ideal },
    )
}

pub open spec fn tc_tile_max_ok(
    ctx: TcCtaCtx,
    x: RescalingLane,
    t: int,
    rb: int,
    word: int,
    ideal: Cut,
) -> bool {
    maximum_over(
        ctx,
        x,
        max_domain(4 * (t / 4), 4, rb, ctx.geo().s_reg_count() as int),
        Maximum { word, ideal },
    )
}

pub open spec fn score_element(ctx: TcCtaCtx, x: RescalingLane, t: int, i: int) -> bool {
    let lp = &ctx.plan.lp;
    let pc = x.th.pc as int;
    let mul = scale_instruction(ctx, i);
    let sel = score_select(ctx, i);
    let row = tc_o_row(ctx, t, i);
    let j = (x.gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, t, i);
    let sr = lp.s_regs@[i];
    let n = (ctx.geo().feat_dim / 16) as int;
    let tmp = if ctx.geo().backend == TcBackend::Wgmma {
        2int
    } else {
        1int
    };
    &&& (pc <= mul ==> spec_current_f(x.th, sr) == Ok(x.gt.s1_dots[i].words[n] as int) && ideal_reg(
        x.th,
        x.iv,
        sr,
    ) == Some(Cut::point(ctx.row_dot(row, j))))
    &&& (pc > mul ==> x.gt.s_scaled[i] == x.row_scores[row - ctx.q_cta_row0()][j])
    &&& (mul < pc <= sel ==> spec_current_f(x.th, sr) == Ok(x.gt.s_scaled[i]) && ideal_reg(
        x.th,
        x.iv,
        sr,
    ) == Some(scaled_score_ideal(ctx.geo().feat_dim, ctx.row_dot(row, j))))
    &&& (pc > sel ==> spec_current_f(x.th, sr) == Ok(tc_masked_score_word(ctx, x, t, i))
        && ideal_reg(x.th, x.iv, sr) == Some(tc_masked_score_ideal(ctx, x, t, i)))
    &&& (pc == sel - 1 && i != 0 && i != 2 ==> spec_current_r(x.th, lp.lsc@[tmp]) == Ok(j))
    &&& (pc == sel ==> spec_current_p(x.th, lp.loop_p) == Ok(j > row))
}

pub open spec fn score_header(ctx: TcCtaCtx, x: RescalingLane, t: int) -> bool {
    let d = x.th.pc as int - ctx.plan.pcs.scale_pc;
    let lp = &ctx.plan.lp;
    if ctx.geo().backend == TcBackend::Wgmma {
        let diag = x.gt.iter * 64 >= ctx.q_cta_row0() + 64 * ctx.t_wg(t);
        &&& (d >= 33 ==> spec_current_p(x.th, lp.is_diag_p->Some_0) == Ok(diag))
        &&& (33 < d < 130 ==> diag)
        &&& (35 <= d < 130 ==> spec_current_r(x.th, lp.lsc@[0]) == Ok(x.gt.iter * 64 + 2 * (t % 4)))
        &&& (36 <= d < 130 ==> spec_current_r(x.th, lp.lsc@[1]) == Ok(ctx.t_row1(t)))
    } else {
        d > 0 ==> spec_current_r(x.th, lp.lsc@[0]) == Ok(x.gt.iter * 32 + 2 * (t % 4))
    }
}

pub open spec fn tc_rescaling_s1_ok(ctx: TcCtaCtx, st: CtaState, g: TcCtaGhost, t: int) -> bool {
    lane_s1_ok(ctx, rescaling_lane(st, g, t), t)
}

#[verifier::opaque]
pub open spec fn lane_s1_ok(ctx: TcCtaCtx, g: RescalingLane, t: int) -> bool {
    let pcs = ctx.plan.pcs;
    let pc = g.th.pc as int;
    let lp = &ctx.plan.lp;
    let th = g.th;
    let iv = g.iv;
    let lmax_pc = local_max_start(ctx);
    pcs.scale_pc <= pc < pcs.max_shfl0_pc ==> {
        &&& score_header(ctx, g, t)
        &&& (forall|i: int|
            #![trigger lp.s_regs@[i]]
            #![trigger score_element(ctx,g,t,i)]
            0 <= i < ctx.geo().s_reg_count() ==> score_element(ctx, g, t, i))
        &&& (pc >= lmax_pc ==> {
            let k = pc - lmax_pc;
            &&& (k >= 1 ==> (spec_current_f(th, lp.f_sc[0]) matches Ok(mw) && ideal_reg(
                th,
                iv,
                lp.f_sc[0],
            ) matches Some(mi) && tc_lane_max_ok(ctx, g, t, 0, k, mw, mi)))
            &&& (k >= 2 ==> (spec_current_f(th, lp.f_sc[1]) matches Ok(mw) && ideal_reg(
                th,
                iv,
                lp.f_sc[1],
            ) matches Some(mi) && tc_lane_max_ok(ctx, g, t, 1, k, mw, mi)))
        })
    }
}

} // verus!
