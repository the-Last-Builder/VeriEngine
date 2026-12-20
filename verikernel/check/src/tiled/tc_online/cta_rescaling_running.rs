//! Complete the two row masses, then populate one feasible dot chain per output register.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_assembly::*;
use super::cta_rescaling_entry::*;
use super::cta_rescaling_ex2::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_mass_step::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_reduce::*;
use super::cta_rescaling_regs::*;
use super::cta_rescaling_sum::*;
use super::cta_rescaling_sum_exec::*;
use super::cta_rescaling_tile::*;
use super::cta_rescaling_weights::*;
use super::cta_sym_aux::*;
use super::cta_wgmma_seq::*;
use super::plan_types::*;
use super::types::*;
use verikernel_model::hardware::scalar::*;
use verikernel_model::ideal::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::analysis::exponential_weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub open spec fn running_register(ctx: TcCtaCtx, rb: int) -> RegF32 {
    if rb == 0 {
        ctx.plan.regs.l0
    } else {
        ctx.plan.regs.l1
    }
}

pub open spec fn running_cell(ctx: TcCtaCtx, x: RescalingLane, t: int, oi: int) -> bool {
    let regs = &ctx.plan.regs;
    let row = tc_o_row(ctx, t, oi);
    let rb = tc_s_row_bit(oi);
    let rv = output_row(ctx, x, t, oi);
    let a = x.gt.o_acc[oi];
    let v = x.gt.o_tile[oi];
    let root = x.gt.o_tile[2 * rb];
    let l = running_register(ctx, rb);
    let f = Storage::F32;
    let bc = ctx.geo().bc as nat;
    let done = x.th.pc > mass_start(ctx, rb) + 4;
    &&& v.lo == a.k_done && v.lo == (x.gt.iter * bc) as int && v.hi == ((x.gt.iter + 1) * bc) as int
    &&& rv.valid() && tc_online_acc_inv(rv, a)
    &&& rescaled_cell(rv, a, v) && tile_weights_ok(rv, v)
    &&& v.m_new == root.m_new && v.m_new_ideal == root.m_new_ideal
    &&& v.mass_rescaled == root.mass_rescaled && v.mass_w == root.mass_w && v.p_bf16 == root.p_bf16
    &&& (done ==> tile_mass_ok(rv, v) && v.mass_next == root.mass_next)
    &&& spec_current_f(x.th, l) == Ok(
        if done {
            v.mass_next
        } else {
            v.mass_rescaled
        },
    )
    &&& ideal_reg(x.th, x.iv, l) == Some(
        rv.samples().fold(
            0,
            if done {
                v.hi
            } else {
                v.lo
            },
            v.m_new_ideal,
        ).mass,
    )
    &&& ((a.mass_ge_one && f.decode(a.m_word) == f.decode(v.m_new)) || exists|j: int|
        v.lo <= j < v.hi && j <= row && f.decode(#[trigger] x.row_scores[row - ctx.q_cta_row0()][j])
            == f.decode(v.m_new))
}

pub open spec fn running_rows(ctx: TcCtaCtx, x: RescalingLane, t: int) -> bool {
    &&& lane_weights_match(ctx, x.gt, t)
    &&& (forall|oi: int|
        0 <= oi < ctx.geo().o_reg_count() ==> #[trigger] running_cell(ctx, x, t, oi))
}

pub open spec fn set_row_mass(ctx: TcCtaCtx, g: TcCtaGhost, t: int, rb: int, w: int) -> TcCtaGhost {
    let a = g.th[t];
    let v = Seq::new(
        ctx.geo().o_reg_count(),
        |oi: int|
            if tc_s_row_bit(oi) == rb {
                TcBf16TileStep { mass_next: w, ..a.o_tile[oi] }
            } else {
                a.o_tile[oi]
            },
    );
    TcCtaGhost { th: g.th.update(t, TcThreadGhost { o_tile: v, ..a }), ..g }
}

pub proof fn lemma_mass_column(a: Samples, b: Samples, k: int, m: Cut)
    requires
        a.active == b.active,
        a.scores == b.scores,
        0 <= k <= a.active.len(),
    ensures
        a.fold(0, k, m).mass == b.fold(0, k, m).mass,
    decreases k,
{
    if k > 0 {
        lemma_mass_column(a, b, k - 1, m);
    }
}

proof fn lemma_running_cell(
    ctx: TcCtaCtx,
    x: RescalingLane,
    y: RescalingLane,
    t: int,
    oi: int,
    rb: int,
)
    requires
        ctx.wf(),
        0 <= oi < ctx.geo().o_reg_count(),
        rb == 0 || rb == 1,
        running_rows(ctx, x, t),
        x.th.pc == mass_start(ctx, rb) + 4,
        y.th.pc == x.th.pc + 1,
        y.row_scores == x.row_scores,
        y.gt.iter == x.gt.iter,
        y.gt.o_acc == x.gt.o_acc,
        y.gt.o_tile[oi] == (if tc_s_row_bit(oi) == rb {
            TcBf16TileStep { mass_next: y.gt.o_tile[2 * rb].mass_next, ..x.gt.o_tile[oi] }
        } else {
            x.gt.o_tile[oi]
        }),
        y.gt.o_tile[2 * tc_s_row_bit(oi)] == (if tc_s_row_bit(oi) == rb {
            TcBf16TileStep { mass_next: y.gt.o_tile[2 * rb].mass_next, ..x.gt.o_tile[2 * rb] }
        } else {
            x.gt.o_tile[2 * tc_s_row_bit(oi)]
        }),
        tile_mass_ok(output_row(ctx, x, t, 2 * rb), y.gt.o_tile[2 * rb]),
        ({
            let v = y.gt.o_tile[2 * rb];
            let l = running_register(ctx, rb);
            let other = running_register(ctx, 1 - rb);
            &&& spec_current_f(y.th, l) == Ok(v.mass_next)
            &&& ideal_reg(y.th, y.iv, l) == Some(
                output_row(ctx, x, t, 2 * rb).samples().fold(0, v.hi, v.m_new_ideal).mass,
            )
            &&& spec_current_f(y.th, other) == spec_current_f(x.th, other)
            &&& ideal_reg(y.th, y.iv, other) == ideal_reg(x.th, x.iv, other)
        }),
    ensures
        running_cell(ctx, y, t, oi),
{
    hide(rescaled_cell);
    hide(tile_weights_ok);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    assert(running_cell(ctx, x, t, oi));
    assert(running_cell(ctx, x, t, 2 * rb));
    if tc_s_row_bit(oi) == rb {
        let a = output_row(ctx, x, t, oi);
        let b = output_row(ctx, x, t, 2 * rb);
        let v = y.gt.o_tile[oi];
        assert(v.hi == y.gt.o_tile[2 * rb].hi);
        assert(a.samples().scores == b.samples().scores);
        reveal(TcStage1RowVecs::valid);
        assert(0 <= v.hi <= a.samples().active.len()) by {
            reveal(tile_weights_ok);
        }
        lemma_mass_column(a.samples(), b.samples(), v.hi, v.m_new_ideal);
        assert(tile_mass_ok(a, v));
        assert(tile_weights_ok(a, v)) by {
            reveal(tile_weights_ok);
        }
        assert(rescaled_cell(a, x.gt.o_acc[oi], v)) by {
            reveal(rescaled_cell);
        }
    } else {
        assert(tc_s_row_bit(oi) == 1 - rb);
    }
}

#[verifier::rlimit(20)]
pub proof fn lemma_running_step(
    ctx: TcCtaCtx,
    pre: CtaState,
    g: TcCtaGhost,
    t: int,
    rb: int,
) -> (out: (CtaState, TcCtaGhost))
    requires
        scalar_ready(ctx, pre, g, t),
        rb == 0 || rb == 1,
        pre.threads[t].pc == mass_start(ctx, rb) + 4,
        running_rows(ctx, rescaling_lane(pre, g, t), t),
        butterfly_sums(ctx, rescaling_lane(pre, g, t), t, rb),
    ensures
        ({
            let (post, g2) = out;
            let y = rescaling_lane(post, g2, t);
            let l = running_register(ctx, rb);
            let v = y.gt.o_tile[2 * rb];
            &&& g2 == set_row_mass(ctx, g, t, rb, v.mass_next)
            &&& mass_result(
                tc_step_env(ctx),
                pre,
                t,
                l,
                (post, v.mass_next),
                output_row(ctx, y, t, 2 * rb).samples().fold(0, v.hi, v.m_new_ideal).mass,
            )
            &&& running_rows(ctx, y, t)
        }),
{
    hide(Mass::accum);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_ex2_plan(ctx);
    lemma_rescaling_member(ctx, t);
    reveal(tc_inv_shapes);
    reveal(tc_regs_disjoint);
    let x = rescaling_lane(pre, g, t);
    let v = x.gt.o_tile[2 * rb];
    let rv = output_row(ctx, x, t, 2 * rb);
    let l = running_register(ctx, rb);
    let f = ctx.plan.lp.f_sc[rb];
    let u = spec_current_f(x.th, f)->Ok_0;
    let bc = ctx.geo().bc as nat;
    assert(running_cell(ctx, x, t, 2 * rb));
    lemma_rescaled_bounds(rv, x.gt.o_acc[2 * rb], v);
    assert(v.hi - v.lo == bc) by {
        let it = x.gt.iter;
        assert((it + 1) * bc == it * bc + bc) by (nonlinear_arith);
    }
    assert(mass_reg(x, f, tile_row_mass(rv, v), bc / 4 + 2, bc + 3));
    if rb == 0 {
    } else {
    }
    let (post, w) = lemma_running_mass_step(tc_step_env(ctx), pre, t, (l, f), rv, (v, u));
    let g2 = set_row_mass(ctx, g, t, rb, w);
    let y = rescaling_lane(post, g2, t);
    let other = running_register(ctx, 1 - rb);
    assert(other.id != l.id);
    assert(y.gt.o_tile[2 * rb] == (TcBf16TileStep { mass_next: w, ..v }));
    assert forall|i: int| 0 <= i < ctx.geo().o_reg_count() implies #[trigger] running_cell(
        ctx,
        y,
        t,
        i,
    ) by {
        lemma_running_cell(ctx, x, y, t, i, rb);
    }
    assert forall|i: int| 0 <= i < ctx.geo().s_reg_count() implies #[trigger] y.gt.p_bf16[i]
        == y.gt.o_tile[2 * tc_s_row_bit(i)].p_bf16[tc_s_col(ctx, t, i)] by {
        touch(x.gt.p_bf16[i]);
    }
    (post, g2)
}

} // verus!
