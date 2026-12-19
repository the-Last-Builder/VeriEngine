//! Proof laws for the completed real natural logarithm `Cut::log` and inverse-log cells.
use super::addition::*;
use super::exponential::*;
use super::multiplication::*;
use super::positive::*;
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::analysis::series as series_proofs;
use crate::model_proofs::opspec::exponential as exp_proofs;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::series::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::exponential::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_log_above(x: Cut, q: real)
    ensures
        x.log().above(q) == !x.le(Cut::point(q).exp()),
{
    reveal(Cut::log);
}

// If 0 < x < y, then x exp(d) < y for a sufficiently small positive
// native d. The degree-zero tail bound exp(d) <= 1 + 2d suffices.
proof fn small_step(x: Cut, y: Cut) -> (d: real)
    requires
        x.wf(),
        y.wf(),
        x.above(0real),
        !y.le(x),
    ensures
        0real < d,
        !y.le(x.product(Cut::point(d).exp())),
{
    let b = choose|q: real| y.above(q) && !x.above(q);
    cut_proofs::lemma_separate(x, 0real, b);
    let r = cut_proofs::lemma_raise(y, b);
    let h = (r - b) / (4real * b);
    let d = if h > 1real {
        1real
    } else {
        h
    };
    assert(h > 0real && 4real * b * h == r - b) by (nonlinear_arith)
        requires
            h == (r - b) / (4real * b),
            0real < b < r,
    ;
    let t = 1real + 2real * d;
    assert(b * t < r) by (nonlinear_arith)
        requires
            t == 1real + 2real * d,
            0real < b < r,
            4real * b * h == r - b,
            d <= h,
    ;
    let u = Cut::point(d);
    cut_proofs::lemma_point(d);
    cut_proofs::lemma_point(b);
    cut_proofs::lemma_point(t);
    lemma_exp(u);
    series_proofs::lemma_series_upper(u, d, 0);
    series_proofs::lemma_linear_terms(d);
    assert(upper(d, 0) == t);
    let e = u.exp();
    let p = Cut::point(b);
    let v = Cut::point(t);
    limits_proofs::lemma_endpoints(x, b);
    lemma_product(e, p);
    lemma_product(p, v);
    lemma_product_order(x, p, e);
    lemma_product_order(e, v, p);
    lemma_product_points(b, t);
    assert(!p.product(v).above(r));
    assert(!p.product(e).above(r));
    assert(!x.product(e).above(r));
    d
}

// The image of the exponential is cofinal at both ends of (0, infinity).
proof fn logarithm_bracket(x: Cut)
    requires
        x.wf(),
        x.above(0real),
    ensures
        (exists|p: real| x.log().above(p)),
        (exists|q: real| !x.log().above(q)),
{
    let b = cut_proofs::lemma_raise(x, 0real);
    let a = 1real / b;
    assert(0real < a && 1real / a == b) by (nonlinear_arith)
        requires
            a == 1real / b,
            b > 0real,
    ;
    let z = Cut::point(a);
    cut_proofs::lemma_point(a);
    lemma_exp(z);
    series_proofs::lemma_series_lower(z, a, 1);
    series_proofs::lemma_linear_terms(a);
    assert(z.exp().above(a));
    lemma_inverse_order(z.exp(), a);
    lemma_add_points(a, 0real);
    lemma_exp_neg(z);
    lemma_reciprocal(z.exp());
    limits_proofs::lemma_endpoints(z.neg().exp(), b);
    assert(!z.neg().exp().above(b));
    lemma_log_above(x, -a);
    assert(x.log().above(-a));

    let r = choose|q: real| !x.above(q);
    cut_proofs::lemma_separate(x, 0real, r);
    cut_proofs::lemma_point(r);
    lemma_exp(Cut::point(r));
    series_proofs::lemma_series_lower(Cut::point(r), r, 1);
    series_proofs::lemma_linear_terms(r);
    limits_proofs::lemma_endpoints(x, r);
    assert(x.le(Cut::point(r).exp()));
    lemma_log_above(x, r);
    assert(!x.log().above(r));
}

pub proof fn lemma_log_wf(x: Cut)
    requires
        x.wf(),
    ensures
        x.log().wf() == x.above(0real),
{
    let z = x.log();
    if !x.above(0real) {
        limits_proofs::lemma_endpoints(x, 0real);
        assert forall|p: real| !z.above(p) by {
            lemma_log_above(x, p);
            cut_proofs::lemma_point(p);
            lemma_exp(Cut::point(p));
            assert(x.le(Cut::point(p).exp()));
        }
        return;
    }
    logarithm_bracket(x);
    assert forall|p: real, q: real| p < q && #[trigger] z.above(q) implies #[trigger] z.above(
        p,
    ) by {
        lemma_log_above(x, p);
        lemma_log_above(x, q);
        cut_proofs::lemma_point(p);
        cut_proofs::lemma_point(q);
        limits_proofs::lemma_point_order(p, q);
        lemma_exp_order(Cut::point(p), Cut::point(q));
        if x.le(Cut::point(p).exp()) {
            assert(x.le(Cut::point(q).exp()));
        }
    }
    assert forall|p: real| z.above(p) implies #[trigger] z.extends(p) by {
        lemma_log_above(x, p);
        cut_proofs::lemma_point(p);
        lemma_exp(Cut::point(p));
        let d = small_step(Cut::point(p).exp(), x);
        cut_proofs::lemma_point(d);
        lemma_add_points(p, d);
        lemma_exp_add(Cut::point(p), Cut::point(d));
        lemma_log_above(x, p + d);
        cut_proofs::lemma_extend(z, p, p + d);
    }
}

/// The two possible gaps contradict the same short bracket straddling log(x).
pub proof fn lemma_exp_log(x: Cut)
    requires
        x.wf(),
        x.above(0real),
    ensures
        x.log().wf(),
        x.log().exp() == x,
{
    let z = x.log();
    lemma_log_wf(x);
    lemma_exp(z);
    let e = z.exp();
    if !x.le(e) {
        let d = small_step(e, x);
        let p = cut_proofs::lemma_bracket(z, d);
        lemma_log_above(x, p + d);
        cut_proofs::lemma_point(p);
        cut_proofs::lemma_point(d);
        lemma_add_points(p, d);
        limits_proofs::lemma_endpoints(z, p);
        lemma_add_order(Cut::point(p), z, Cut::point(d));
        lemma_add(z, Cut::point(d));
        cut_proofs::lemma_point(p + d);
        lemma_exp_order(Cut::point(p + d), z.add(Cut::point(d)));
        lemma_exp_add(z, Cut::point(d));
        assert(x.le(e.product(Cut::point(d).exp())));
    }
    if !e.le(x) {
        let d = small_step(x, e);
        let p = cut_proofs::lemma_bracket(z, d);
        limits_proofs::lemma_endpoints(z, p + d);
        lemma_log_above(x, p);
        let a = Cut::point(p);
        let b = Cut::point(d);
        cut_proofs::lemma_point(p);
        cut_proofs::lemma_point(d);
        cut_proofs::lemma_point(p + d);
        lemma_exp(a);
        lemma_exp(b);
        cut_proofs::lemma_order(x, a.exp());
        lemma_product_order(a.exp(), x, b.exp());
        lemma_add_points(p, d);
        lemma_exp_order(z, Cut::point(p + d));
        lemma_exp_add(a, b);
        assert(e.le(x.product(b.exp())));
    }
    cut_proofs::lemma_order(e, x);
}

pub proof fn lemma_log_exp(x: Cut)
    requires
        x.wf(),
    ensures
        x.exp().log() == x,
{
    lemma_exp(x);
    lemma_exp_log(x.exp());
    lemma_exp_order(x.exp().log(), x);
    lemma_exp_order(x, x.exp().log());
    cut_proofs::lemma_order(x, x.exp().log());
}

/// Transport strict rational exponential bounds to a reciprocal logarithm.
/// Use strict comparisons on both sides: a midpoint is not an interior point.
pub proof fn lemma_inverse_log_order(x: Cut, a: real, b: real)
    requires
        x.wf(),
        x.above(0real),
        0real < a,
        0real < b,
        !x.le(Cut::point(a).exp()),
        !Cut::point(b).exp().le(x),
    ensures
        x.log().wf(),
        x.log().above(0real),
        x.log().reciprocal().wf(),
        x.log().reciprocal().above(0real),
        x.log().reciprocal().above(1real / b),
        x.log().reciprocal().below(1real / a),
{
    lemma_exp_log(x);
    lemma_log_above(x, a);
    cut_proofs::lemma_point(b);
    lemma_exp_order(Cut::point(b), x.log());
    limits_proofs::lemma_endpoints(x.log(), b);
    lemma_reciprocal(x.log());
    lemma_inverse_order(x.log(), a);
    lemma_inverse_order(x.log(), b);
}

// Transport a finite bracket at either precision. The upper estimate
// includes the tail from degree n + 1, not just the retained polynomial.
proof fn inverse_log_bracket(a: real, b: real, n: nat)
    requires
        0real < a,
        0real < b,
        2real * a <= (n + 2) as real,
        upper(a, n) < 2real,
        2real < poly(b, n),
    ensures
        ({
            let y = Cut::point(2real).log().reciprocal();
            &&& y.wf()
            &&& y.above(1real / b)
            &&& y.below(1real / a)
        }),
{
    let x = Cut::point(2real);
    cut_proofs::lemma_point(2real);
    cut_proofs::lemma_point(a);
    cut_proofs::lemma_point(b);
    lemma_exp(Cut::point(a));
    lemma_exp(Cut::point(b));
    series_proofs::lemma_series_upper(Cut::point(a), a, n);
    series_proofs::lemma_series_lower(Cut::point(b), b, n);
    assert(!Cut::point(a).exp().above(upper(a, n)));
    assert(x.above(upper(a, n)));
    assert(Cut::point(b).exp().above(2real));
    lemma_inverse_log_order(x, a, b);
}

pub proof fn lemma_inverse_log_cell()
    ensures
        ({
            let y = Cut::point(2real).log().reciprocal();
            &&& y.wf()
            &&& y.above(24204405real / 16777216real)
            &&& y.below(24204407real / 16777216real)
        }),
{
    exp_proofs::log_two_bounds();
    inverse_log_bracket(16777216real / 24204407real, 16777216real / 24204405real, 9);
}

/// Strictly between adjacent multiples of 2^-95, independently of any
/// floating-point representation or target.
pub proof fn lemma_inverse_log_dyadics()
    ensures
        ({
            let y = Cut::point(2real).log().reciprocal();
            &&& y.wf()
            &&& y.above(57151038579037013201318837968real / 39614081257132168796771975168real)
            &&& y.below(57151038579037013201318837969real / 39614081257132168796771975168real)
        }),
{
    let a = 39614081257132168796771975168real / 57151038579037013201318837969real;
    let b = 39614081257132168796771975168real / 57151038579037013201318837968real;
    // Keep each argument constant throughout its recurrence: these are
    // linear equalities. Only the upper estimate needs the omitted term.
    assert(upper(a, 24) < 2real) by {
        exp_proofs::poly_step(a, 1);
        exp_proofs::poly_step(a, 2);
        exp_proofs::poly_step(a, 3);
        exp_proofs::poly_step(a, 4);
        exp_proofs::poly_step(a, 5);
        exp_proofs::poly_step(a, 6);
        exp_proofs::poly_step(a, 7);
        exp_proofs::poly_step(a, 8);
        exp_proofs::poly_step(a, 9);
        exp_proofs::poly_step(a, 10);
        exp_proofs::poly_step(a, 11);
        exp_proofs::poly_step(a, 12);
        exp_proofs::poly_step(a, 13);
        exp_proofs::poly_step(a, 14);
        exp_proofs::poly_step(a, 15);
        exp_proofs::poly_step(a, 16);
        exp_proofs::poly_step(a, 17);
        exp_proofs::poly_step(a, 18);
        exp_proofs::poly_step(a, 19);
        exp_proofs::poly_step(a, 20);
        exp_proofs::poly_step(a, 21);
        exp_proofs::poly_step(a, 22);
        exp_proofs::poly_step(a, 23);
        exp_proofs::poly_step(a, 24);
        exp_proofs::poly_step(a, 25);
    }
    assert(2real < poly(b, 24)) by {
        exp_proofs::poly_step(b, 1);
        exp_proofs::poly_step(b, 2);
        exp_proofs::poly_step(b, 3);
        exp_proofs::poly_step(b, 4);
        exp_proofs::poly_step(b, 5);
        exp_proofs::poly_step(b, 6);
        exp_proofs::poly_step(b, 7);
        exp_proofs::poly_step(b, 8);
        exp_proofs::poly_step(b, 9);
        exp_proofs::poly_step(b, 10);
        exp_proofs::poly_step(b, 11);
        exp_proofs::poly_step(b, 12);
        exp_proofs::poly_step(b, 13);
        exp_proofs::poly_step(b, 14);
        exp_proofs::poly_step(b, 15);
        exp_proofs::poly_step(b, 16);
        exp_proofs::poly_step(b, 17);
        exp_proofs::poly_step(b, 18);
        exp_proofs::poly_step(b, 19);
        exp_proofs::poly_step(b, 20);
        exp_proofs::poly_step(b, 21);
        exp_proofs::poly_step(b, 22);
        exp_proofs::poly_step(b, 23);
        exp_proofs::poly_step(b, 24);
    }
    inverse_log_bracket(a, b, 24);
}

} // verus!
