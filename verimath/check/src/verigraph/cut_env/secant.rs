//! Secant bounds from the model's Taylor sums, without differentiability axioms.
use super::order::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::exponential::*;
use crate::model_proofs::analysis::limits;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::analysis::series::*;
use crate::model_proofs::opspec::exponential::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::exponential::*;
use vstd::prelude::*;

verus! {

// Each term after the linear term has a factorial multiplier of at least two.
proof fn polynomial(a: real, n: nat)
    requires
        0real <= a,
        n > 0,
    ensures
        2real * (poly(a, n) - 1real) <= a * (1real + poly(a, (n - 1) as nat)),
    decreases n,
{
    let p = (n - 1) as nat;
    poly_step(a, n);
    if n == 1 {
        lemma_linear_terms(a);
    } else {
        let j = (p - 1) as nat;
        polynomial(a, p);
        poly_step(a, p);
        poly_monotone(a, a, p, n);
        assert(2real * (poly(a, n) - 1real) <= a * (1real + poly(a, p))) by (nonlinear_arith)
            requires
                2real * (poly(a, p) - 1real) <= a * (1real + poly(a, j)),
                poly(a, n) == poly(a, p) + term(a, n),
                poly(a, p) == poly(a, j) + term(a, p),
                0real <= term(a, n),
                n as real >= 2real,
                n as real * term(a, n) == a * term(a, p),
        ;
    }
}

proof fn upper_sample(d: Cut, a: real, n: nat)
    requires
        d.wf(),
        d.nonnegative(),
        0real <= a,
        !d.below(a),
    ensures
        ({
            let e = d.exp();
            Cut::point(2real * poly(a, n)).le(
                Cut::point(2real).add(d.mul(Cut::point(1real).add(e))),
            )
        }),
{
    let e = d.exp();
    let one = Cut::point(1real);
    let two = Cut::point(2real);
    let p = if n > 0 {
        (n - 1) as nat
    } else {
        0nat
    };
    let v = poly(a, p);
    lemma_exp(d);
    lemma_series_lower(d, a, p);
    poly_monotone(a, a, p, p);
    if n > 0 {
        polynomial(a, n);
    } else {
        lemma_linear_terms(a);
        assert(0real <= a * (1real + v)) by (nonlinear_arith)
            requires
                a >= 0real,
                v >= 1real,
        ;
    }
    cuts::lemma_point(1real);
    cuts::lemma_point(2real);
    cuts::lemma_point(a);
    cuts::lemma_point(v);
    limits::lemma_endpoints(d, a);
    lemma_add_order(Cut::point(v), e, one);
    lemma_add(one, e);
    lemma_add_points(v, 1real);
    cuts::lemma_point(1real + v);
    mul_le(Cut::point(a), d, Cut::point(1real + v), one.add(e));
    lemma_mul_points(a, 1real + v);
    lemma_mul(d, one.add(e));
    let w = a * (1real + v);
    cuts::lemma_point(w);
    lemma_add_order(Cut::point(w), d.mul(one.add(e)), two);
    lemma_add(two, d.mul(one.add(e)));
    lemma_add_points(w, 2real);
    limits::lemma_point_order(2real * poly(a, n), w + 2real);
}

proof fn increment(d: Cut)
    requires
        d.wf(),
        d.nonnegative(),
    ensures
        ({
            let e = d.exp();
            let one = Cut::point(1real);
            &&& d.le(e.sub(one))
            &&& e.sub(one).mul(Cut::point(2real)).le(d.mul(one.add(e)))
        }),
{
    let e = d.exp();
    let one = Cut::point(1real);
    cuts::lemma_point(1real);
    cuts::lemma_point(2real);
    lemma_exp(d);
    assert forall|q: real| d.add(one).above(q) implies #[trigger] e.above(q) by {
        let (a, b) = lemma_add_elim(d, one, q);
        let t = if a > 0real {
            a
        } else {
            0real
        };
        lemma_linear_terms(t);
        lemma_series_intro(d, t, 1, q);
    }
    lemma_sub(e, one);
    lemma_add_order(d, e.sub(one), one);
    let u = d.mul(one.add(e));
    lemma_add(one, e);
    lemma_mul(d, one.add(e));
    assert forall|q: real| e.add(e).above(q) implies #[trigger] Cut::point(2real).add(u).above(
        q,
    ) by {
        let (a, b) = lemma_add_elim(e, e, q);
        let r = if a > b {
            a
        } else {
            b
        };
        let (t, n) = lemma_series_elim(d, r);
        limits::lemma_endpoints(d, t);
        upper_sample(d, t, n);
        assert(Cut::point(2real * poly(t, n)).above(q));
    }
    let v = e.sub(one).mul(Cut::point(2real));
    twice(e);
    twice(one);
    lemma_mul_one(Cut::point(2real));
    mul_diff(e, one, Cut::point(2real));
    lemma_sub(e.add(e), Cut::point(2real));
    lemma_add(u, Cut::point(2real));
    lemma_add_order(v, u, Cut::point(2real));
}

/// The upper trapezoid bound is sharper than the endpoint bound and
/// yields the global quarter-Lipschitz constant for the logistic function.
pub(super) proof fn secant(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        y.le(x),
    ensures
        ({
            let d = x.sub(y);
            let delta = x.exp().sub(y.exp());
            &&& d.mul(y.exp()).le(delta)
            &&& delta.le(d.mul(x.exp()))
            &&& delta.mul(Cut::point(2real)).le(d.mul(y.exp().add(x.exp())))
        }),
{
    let a = x.exp();
    let b = y.exp();
    let d = x.sub(y);
    let e = d.exp();
    let one = Cut::point(1real);
    let two = Cut::point(2real);
    cuts::lemma_point(1real);
    cuts::lemma_point(2real);
    lemma_exp(x);
    lemma_exp(y);
    lemma_exp_order(y, x);
    difference(x, y);
    difference(a, b);
    lemma_exp_sub(x, y);
    lemma_exp(d);
    lemma_mul(e, b);
    increment(d);
    lemma_mul_one(b);
    lemma_mul(one, b);
    lemma_sub(e, one);
    mul_diff(e, one, b);
    lemma_mul_order(d, e.sub(one), b);
    lemma_mul(e.sub(one), two);
    lemma_add(one, e);
    lemma_mul(d, one.add(e));
    lemma_mul_order(e.sub(one).mul(two), d.mul(one.add(e)), b);
    lemma_mul_assoc(e.sub(one), two, b);
    lemma_mul_assoc(e.sub(one), b, two);
    lemma_mul(two, b);
    lemma_mul_assoc(d, one.add(e), b);
    mul_sum(one, e, b);
    assert(a.sub(b).mul(two).le(d.mul(b.add(a))));
    lemma_add_order(b, a, a);
    twice(a);
    lemma_add(b, a);
    lemma_mul_order(b.add(a), a.add(a), d);
    lemma_mul(d, b.add(a));
    lemma_mul(d, a.add(a));
    lemma_mul_assoc(d, a, two);
    lemma_mul(d, a);
    lemma_mul_order(a.sub(b), d.mul(a), two);
}

} // verus!
