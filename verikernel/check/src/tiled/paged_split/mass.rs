//! Uniform mass bound for two nonempty page ranges. Small Q and K
//! components bound the exact scaled score by 1/4, so even the smallest
//! shifted weight contributes at least 1/2 before hardware rounding.
use super::distance::*;
use super::domain::*;
use super::estimate::*;
use super::inputs::*;
use super::ratio::*;
use super::row::*;
use super::statistics::*;
use crate::tiled::tail_gemm::grid::*;
use verimath_check::model_proofs::analysis::{
    exponential::*, multiplication::*, positive::*, series::*,
};
use verimath_model::analysis::series::*;

verus! {

pub open spec fn bounded_scores(xs: Samples) -> bool {
    forall|j: int| 0 <= j < xs.active.len() ==> bounded(#[trigger] xs.scores[j], 1real / 4real)
}

proof fn dot(s: &OpSpec, k: Stage, r: Row, j: int, n: nat)
    requires
        r.valid(s, k),
        !(k is Direct),
        0 <= j < r.end(),
        n <= 128,
    ensures
        abs(r.factors(j).prefix(0, n as int).x) <= (n as real) / 64real,
    decreases n,
{
    if n > 0 {
        let i = n - 1;
        dot(s, k, r, j, i as nat);
        causal(s, k, r);
        coordinates(r, j, i);
        read(s, k, r.inp, 0, r.q(i));
        read(s, k, r.inp, 1, r.kv(j, i));
        let f = r.factors(j);
        let a = (f.left)(i);
        let b = (f.right)(i);
        assert(-1real / 64real <= a * b <= 1real / 64real) by (nonlinear_arith)
            requires
                -1real / 8real <= a <= 1real / 8real,
                -1real / 8real <= b <= 1real / 8real,
        ;
        assert(f.prefix(0, n as int).x == f.prefix(0, i).x + a * b);
    }
}

pub proof fn scores(s: &OpSpec, k: Stage, r: Row)
    requires
        r.valid(s, k),
        !(k is Direct),
    ensures
        bounded_scores(r.data()),
{
    causal(s, k, r);
    let a = pt(128real).sqrt().reciprocal();
    lemma_inverse_sqrt_cell();
    lemma_endpoints(a, 0real);
    lemma_endpoints(a, 1real / 8real);
    lemma_point(0real);
    lemma_abs(a);
    assert(bounded(a, 1real / 8real));
    let xs = r.data();
    assert forall|j: int| 0 <= j < xs.active.len() implies bounded(
        #[trigger] xs.scores[j],
        1real / 4real,
    ) by {
        dot(s, k, r, j, 128);
        let x = r.dot(j);
        native(x, x, 2real);
        product_bound(pt(x), a, 2real, 1real / 8real);
    }
}

proof fn floor(x: Cut, m: Cut)
    requires
        bounded(x, 1real / 4real),
        bounded(m, 1real / 4real),
    ensures
        pt(1real / 2real).le(x.sub(m).exp()),
{
    let d = x.sub(m);
    let h = 1real / 2real;
    signs(m);
    lemma_neg(m);
    lemma_abs(m.neg());
    assert(m.neg().abs() == m.abs());
    plus_bound(x, m.neg(), 1real / 4real, 1real / 4real);
    signs(d);
    lemma_neg(d);
    lemma_endpoints(d.abs(), h);
    lemma_exp(d.abs());
    lemma_series_upper(d.abs(), h, 0);
    lemma_linear_terms(h);
    assert(upper(h, 0) == 2real);
    lemma_exp_order(d.neg(), d.abs());
    let e = d.neg().exp();
    lemma_exp(d.neg());
    lemma_endpoints(e, 2real);
    assert(!e.above(2real));
    lemma_exp_neg(d.neg());
    lemma_inverse_order(e, 2real);
    lemma_exp(d);
    lemma_endpoints(d.exp(), h);
}

pub proof fn lower(xs: Samples, lo: int, end: int, m: Cut)
    requires
        good(xs),
        bounded_scores(xs),
        0 <= lo <= end <= xs.active.len(),
        bounded(m, 1real / 4real),
        covers(xs, lo, end, m),
    ensures
        pt((end - lo) as real / 2real).le(xs.fold(lo, end, m).mass),
    decreases end - lo,
{
    totals(xs, lo, end, m);
    if lo < end {
        let j = end - 1;
        lower(xs, lo, j, m);
        totals(xs, lo, j, m);
        term(xs, j, m);
        floor(xs.scores[j], m);
        let h = (j - lo) as real / 2real;
        let a = xs.fold(lo, j, m).mass;
        let b = xs.term(j, m).mass;
        lemma_add_points(h, 1real / 2real);
        lemma_point(h);
        lemma_point(1real / 2real);
        lemma_add_order(pt(h), a, pt(1real / 2real));
        lemma_add_order(pt(1real / 2real), b, a);
        lemma_add(a, pt(1real / 2real));
        lemma_add(a, b);
    }
}

pub proof fn peak_bound(xs: Samples, lo: int, end: int)
    requires
        good(xs),
        bounded_scores(xs),
        0 <= lo < end <= xs.active.len(),
    ensures
        bounded(peak(xs.scores, lo, end), 1real / 4real),
{
    maximum_at(xs, lo, end);
    let m = peak(xs.scores, lo, end);
    let i = choose|i: int| lo <= i < end && #[trigger] xs.scores[i] == m;
    assert(bounded(xs.scores[i], 1real / 4real));
}

} // verus!
