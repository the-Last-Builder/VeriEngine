//! Causal inactive-tail fold equivalence and truncation lemmas over `TcCtaCtx`.
use super::cta_ctx::*;
use super::error_s1_const::*;
use super::plan_extract::*;
use super::plan_types::*;
use super::spec_nd_types::*;
use super::types::*;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_check::verigraph::lemmas::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Inactive suffix of a `Samples` stream contributes zero to `Samples::fold`.
pub proof fn lemma_fold_inactive_tail(xs: Samples, lo: int, hi: int, m: Cut)
    requires
        xs.wf(),
        m.wf(),
        0 <= lo <= hi <= xs.scores.len(),
        forall|j: int| lo <= j < hi ==> !xs.active[j],
    ensures
        xs.fold(0, hi, m) == xs.fold(0, lo, m),
    decreases hi - lo,
{
    if lo < hi {
        assert(!xs.active[hi - 1]);
        let prev = xs.fold(0, hi - 1, m);
        lemma_fold(xs, 0, hi - 1, m);
        addition::lemma_add_zero(prev.mass);
        addition::lemma_add_zero(prev.numerator);
        assert(prev.add(Totals::zero()) == prev);
        lemma_fold_inactive_tail(xs, lo, hi - 1, m);
    }
}

/// Prefix equivalence: two `Samples` streams matching on `[0..k)` produce identical `fold(0, k, m)`.
pub proof fn lemma_fold_prefix_eq(a: Samples, b: Samples, k: int, m: Cut)
    requires
        0 <= k <= a.scores.len() && k <= b.scores.len(),
        a.scores.len() == a.active.len() && a.scores.len() == a.values.len(),
        b.scores.len() == b.active.len() && b.scores.len() == b.values.len(),
        forall|j: int| 0 <= j < k ==> a.scores[j] == b.scores[j] && a.active[j] == b.active[j] && a.values[j] == b.values[j],
    ensures
        a.fold(0, k, m) == b.fold(0, k, m),
    decreases k,
{
    if k > 0 {
        lemma_fold_prefix_eq(a, b, k - 1, m);
    }
}

/// Causal truncation theorem: for any row `i < kv_limit <= seq_len`, the exact
/// `Samples::fold(0, kv_limit, 0)` of `ctx.row_vecs(i, d, scores)` equals the
/// full-sequence `tc_nd_row_samples(...).fold(0, seq_len, 0)` from `OpSpec`.
pub proof fn lemma_causal_truncation_eq(ctx: TcCtaCtx, i: int, d: int, scores: Seq<int>)
    requires
        ctx.wf(),
        0 <= i < ctx.kv_limit() <= ctx.sp().seq_len as int,
        0 <= d < ctx.sp().feat_dim as int,
        scores.len() == ctx.kv_limit(),
    ensures
        ({
            let full = tc_nd_row_samples(&ctx.s, &ctx.inp, &ctx.sp(), ctx.cta_batch(), ctx.cta_head(), i, d);
            let trunc = ctx.row_vecs(i, d, scores).samples();
            trunc.fold(0, ctx.kv_limit(), Cut::point(0real))
                == full.fold(0, ctx.sp().seq_len as int, Cut::point(0real))
        }),
{
    lemma_cta_ctx_coords(ctx);
    let full = tc_nd_row_samples(&ctx.s, &ctx.inp, &ctx.sp(), ctx.cta_batch(), ctx.cta_head(), i, d);
    let trunc = ctx.row_vecs(i, d, scores).samples();
    let lim = ctx.kv_limit();
    let sl = ctx.sp().seq_len as int;
    let zero = Cut::point(0real);
    let sp = ctx.sp();
    let dh = sp.feat_dim as int;
    reveal(TcCtaCtx::wf);
    reveal(tc_plan_valid);
    reveal(TcGeo::valid);
    reveal(TcOnlineSpec::valid);
    lemma_point(0real);
    lemma_inv_sqrt_word(sp.feat_dim);
    let inv_r = inv_sqrt_ideal(sp.feat_dim);
    assert(full.wf()) by {
        assert forall|j: int| 0 <= j < sl implies (#[trigger] full.scores[j]).wf() && full.values[j].wf() by {
            let dot = ctx.row_dot(i, j);
            lemma_point(dot);
            ring::lemma_mul(Cut::point(dot), inv_r);
            let sh = buffer_shape(&ctx.s, &ctx.inp, sp.v_buf as int);
            let k_row = (ctx.cta_batch() * (sp.kv_heads as int) + ctx.kv_head()) * sl + j;
            lemma_point(Storage::Bf16.decode(old_bits(&ctx.inp, sp.v_buf as int, coord(sh, k_row * dh + d))));
        }
    }
    assert forall|j: int| lim <= j < sl implies !full.active[j] by {
        assert(j >= lim > i);
    }
    lemma_fold_inactive_tail(full, lim, sl, zero);
    let v_sh = buffer_shape(&ctx.s, &ctx.inp, sp.v_buf as int);
    assert(v_sh == seq![sp.batch as int, sp.kv_heads as int, sl, dh]);
    assert(size(v_sh) as int == (sp.batch as int) * (sp.kv_heads as int) * sl * dh) by {
        reveal_with_fuel(size, 5);
        let s1 = v_sh.skip(1);
        let s2 = s1.skip(1);
        let s3 = s2.skip(1);
        let s4 = s3.skip(1);
        assert(s1 =~= seq![sp.kv_heads as int, sl, dh]);
        assert(s2 =~= seq![sl, dh] && s1.skip(1) =~= s2);
        assert(s3 =~= seq![dh] && s2.skip(1) =~= s3);
        assert(s4 =~= Seq::<int>::empty() && s3.skip(1) =~= s4);
        assert(size(s4) == 1 && size(s3) == (dh as nat) * size(s4));
        assert(size(s2) == (sl as nat) * size(s3));
        assert(size(s1) == (sp.kv_heads as nat) * size(s2));
        assert(size(v_sh) == (sp.batch as nat) * size(s1));
        assert((sp.batch as int) * ((sp.kv_heads as int) * (sl * (dh * 1))) == (sp.batch as int) * (sp.kv_heads as int) * sl * dh) by (nonlinear_arith);
    }
    assert forall|j: int| 0 <= j < lim implies trunc.scores[j] == full.scores[j]
        && trunc.active[j] == full.active[j] && trunc.values[j] == full.values[j] by {
        let k_row = (ctx.cta_batch() * (sp.kv_heads as int) + ctx.kv_head()) * sl + j;
        let idx = k_row * dh + d;
        assert(0 <= idx < size(v_sh) as int) by (nonlinear_arith)
            requires
                0 <= ctx.cta_batch() < sp.batch as int,
                0 <= ctx.kv_head() < sp.kv_heads as int,
                0 <= j < sl && 0 <= d < dh,
                k_row == (ctx.cta_batch() * (sp.kv_heads as int) + ctx.kv_head()) * sl + j,
                idx == k_row * dh + d,
                size(v_sh) as int == (sp.batch as int) * (sp.kv_heads as int) * sl * dh,
        ;
        let pos = coord(v_sh, idx);
        let bits = old_bits(&ctx.inp, sp.v_buf as int, pos);
        assert(0 <= bits < 65536) by {
            reveal(binding);
            lemma_coord_inside(v_sh, idx);
            let b = &ctx.s.domain.buffers@[sp.v_buf as int];
            assert(b.dtype == Storage::Bf16);
            assert(input_valid(&ctx.s, &ctx.inp));
            assert(Storage::Bf16.finite(bits));
            assert(Storage::Bf16.bits() == 16 && pow2(16) == 65536) by {
                lemma2_to64();
            }
        }
        assert((bits as u16) as int == bits);
        assert(trunc.scores[j] == scaled_score_ideal(sp.feat_dim, ctx.row_dot(i, j)));
    }
    lemma_fold_prefix_eq(trunc, full, lim, zero);
}

} // verus!
