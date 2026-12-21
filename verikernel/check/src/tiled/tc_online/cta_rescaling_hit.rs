//! An active score or the previous mass witnesses the running maximum.
use super::cta_ctx::*;
use super::cta_inv::*;
use super::cta_inv_th::*;
use super::cta_prologue_layout::*;
use super::cta_rescaling_factor::*;
use super::cta_rescaling_history::*;
use super::cta_rescaling_inv::*;
use super::cta_rescaling_joined::*;
use super::cta_rescaling_plan::*;
use super::cta_rescaling_product::*;
use super::cta_rescaling_s1::*;
use super::cta_rescaling_sum_source::*;
use super::cta_rescaling_weight_mask::*;
use super::plan_types::*;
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
use verimath_check::model_proofs::analysis::ring::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_masked_bound(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, i: int)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        0 <= i < ctx.geo().s_reg_count(),
        g.th[t].iter < ctx.num_iters(),
    ensures
        ({
            let v = score_at(ctx, rescaling_lane(pre, g, t), (t, i));
            &&& v.bounded()
            &&& (weight_position(ctx, g, t, i) <= tc_o_row(ctx, t, i) ==> -12real
                < Storage::F32.decode(v.word))
        }),
{
    lemma_score_bounds(ctx, t, i, g.th[t].iter);
    let row = tc_o_row(ctx, t, i);
    let j = weight_position(ctx, g, t, i);
    if j <= row {
        lemma_cta_ctx_coords(ctx);
        reveal(tc_inv_shapes);
        let k = row - ctx.q_cta_row0();
        assert(tc_scaled_score(
            ctx.geo().feat_dim,
            ctx.row_dot(ctx.q_cta_row0() + k, j),
            g.row_scores[k][j],
        ));
        reveal(tc_scaled_score);
    } else {
        lemma_point(-16real);
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.finite(0xc1800000) && Storage::F32.decode(0xc1800000) == -16real)
            by (compute);
    }
}

proof fn lemma_first_tile(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, rb: int, m: Maximum)
    requires
        ctx.wf(),
        tc_inv_shapes(ctx, pre, g),
        0 <= t < ctx.n_threads(),
        g.th[t].iter == 0,
        0 < ctx.num_iters(),
        rb == 0 || rb == 1,
        tc_tile_max_ok(ctx, rescaling_lane(pre, g, t), t, rb, m.word, m.ideal),
    ensures
        Storage::F32.decode(m.word) > -12real,
{
    lemma_prologue_geo_facts(ctx);
    lemma_rescaling_plan(ctx);
    let u = 4 * (t / 4);
    let i = 2 * rb;
    let row = tc_o_row(ctx, u, i);
    let x = rescaling_lane(pre, g, t);
    lemma_score_bounds(ctx, u, i, 0);
    assert(tc_s_col(ctx, u, i) == 0) by {
        assert(u % 32 % 4 == u % 4);
    }
    assert(max_domain(u, 4, rb, ctx.geo().s_reg_count() as int).contains((u, i)));
    assert(m.covers(score_at(ctx, x, (u, i))));
    let k = row - ctx.q_cta_row0();
    reveal(tc_inv_shapes);
    assert(tc_scaled_score(
        ctx.geo().feat_dim,
        ctx.row_dot(ctx.q_cta_row0() + k, 0),
        g.row_scores[k][0],
    ));
    reveal(tc_scaled_score);
    let b = ctx.geo().bc as nat;
    assert(x.gt.iter * b == 0) by (nonlinear_arith)
        requires
            x.gt.iter == 0,
    ;
    assert(score_at(ctx, x, (u, i)).word == g.row_scores[k][0]);
}

#[verifier::rlimit(20)]
pub proof fn lemma_max_hit(ctx: TcCtaCtx, pre: CtaState, g: TcCtaGhost, t: int, i: int)
    requires
        factor_ready(ctx, pre, g, t),
        rescaling_history(ctx, pre, g),
        0 <= i < ctx.geo().o_reg_count(),
        pre.threads[t].pc + 1 == ctx.plan.pcs.ex2_pc,
    ensures
        ({
            let x = rescaling_lane(pre, g, t);
            let a = x.gt.o_acc[i];
            let v = x.gt.o_tile[i];
            let row = tc_o_row(ctx, t, i);
            let f = Storage::F32;
            (a.mass_ge_one && f.decode(a.m_word) == f.decode(v.m_new)) || exists|j: int|
                v.lo <= j < v.hi && j <= row && f.decode(
                    #[trigger] x.row_scores[row - ctx.q_cta_row0()][j],
                ) == f.decode(v.m_new)
        }),
{
    hide(Storage::decode);
    hide(TcCtaCtx::row_vecs);
    hide(tc_th_persist_ok);
    hide(tc_th_loop_s2_ok);
    hide(ExpInput::accepts);
    lemma_rescaling_plan(ctx);
    lemma_prologue_geo_facts(ctx);
    let x = rescaling_lane(pre, g, t);
    let rb = tc_s_row_bit(i);
    let a = x.gt.o_acc[i];
    let v = x.gt.o_tile[i];
    let row = tc_o_row(ctx, t, i);
    let f = Storage::F32;
    reveal(tc_inv_threads);
    assert(tc_th_loop_ok(ctx, pre, g, t));
    assert(product_cell(ctx, x, t, i) && joined_max(ctx, x, t, rb)) by {
        reveal(lane_max_ok);
        if rb == 0 {
        } else {
        }
    }
    if a.mass_ge_one && f.decode(a.m_word) == f.decode(v.m_new) {
        return;
    }
    reveal(joined_max);
    let m = choose|m: Maximum| #[trigger] joined_value(ctx, x, t, rb, m);
    assert(mass_witness(ctx, pre, g, t, i)) by {
        reveal(rescaling_history);
    }
    assert(Storage::F32.decode(0xc1800000) == -16real) by {
        reveal(Storage::decode);
        reveal(vstd::arithmetic::power::pow);
        assert(Storage::F32.decode(0xc1800000) == -16real) by (compute);
    }
    if x.gt.iter == 0 {
        lemma_first_tile(ctx, pre, g, t, rb, m);
    }
    assert(f.decode(m.word) == f.decode(v.m_new) && f.decode(m.word) > -16real) by {
        assert(factor_row(ctx, x, rb)) by {
            reveal(lane_max_ok);
            if rb == 0 {
            } else {
            }
        }
    }
    let s = max_domain(4 * (t / 4), 4, rb, ctx.geo().s_reg_count() as int);
    let k = choose|k: (int, int)| #[trigger]
        s.contains(k) && f.decode(score_at(ctx, x, k).word) == f.decode(m.word);
    lemma_group_row(ctx, t, k.0, k.1);
    assert(row == tc_o_row(ctx, k.0, k.1));
    lemma_score_bounds(ctx, k.0, k.1, x.gt.iter);
    let j = (x.gt.iter * (ctx.geo().bc as nat)) as int + tc_s_col(ctx, k.0, k.1);
    assert(j <= row && v.lo <= j < v.hi);
    assert(f.decode(x.row_scores[row - ctx.q_cta_row0()][j]) == f.decode(v.m_new));
}

} // verus!
