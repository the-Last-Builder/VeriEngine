//! Proof laws for exponential relative variation across shifted exponents.
use super::addition::*;
use super::exponential::*;
use super::logarithm::*;
use super::multiplication::*;
use super::positive::*;
use super::quotient::*;
use super::ring::*;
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

proof fn reverse_difference(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.sub(y).neg() == y.sub(x),
        x.sub(y).abs() == y.sub(x).abs(),
{
    lemma_sub(x, y);
    lemma_neg(x);
    lemma_neg(y);
    lemma_neg_add(x, y.neg());
    lemma_add(x.neg(), y);
    lemma_abs(x.sub(y));
}

// The degree-zero Taylor tail gives exp(|d|) <= 1 + 2h for |d| <= h.
// Apply it in both directions, using 1/(1 + 2h) >= 1 - 2h.
proof fn small_factor(d: Cut)
    requires
        d.wf(),
        d.abs().le(Cut::point(1real / 2048real)),
    ensures
        Cut::point(1real - 1real / 1024real).le(d.exp()),
        d.exp().le(Cut::point(1real + 1real / 1024real)),
{
    let h = 1real / 2048real;
    let r = 1real / 1024real;
    let zero = Cut::point(0real);
    cut_proofs::lemma_point(0real);
    lemma_abs(d);
    lemma_neg(d);
    cut_proofs::lemma_order(d, zero);
    cut_proofs::lemma_order(d.neg(), zero);
    assert(d.le(d.abs()) && d.neg().le(d.abs()));
    limits_proofs::lemma_endpoints(d.abs(), h);
    lemma_exp(d.abs());
    series_proofs::lemma_series_upper(d.abs(), h, 0);
    series_proofs::lemma_linear_terms(h);
    assert(upper(h, 0) == 1real + r);
    lemma_exp_order(d, d.abs());
    lemma_exp_order(d.neg(), d.abs());
    let e = d.neg().exp();
    lemma_exp(d.neg());
    limits_proofs::lemma_endpoints(e, 1real + r);
    assert(!e.above(1real + r));
    lemma_exp_neg(d.neg());
    lemma_inverse_order(e, 1real + r);
    lemma_exp(d);
    limits_proofs::lemma_endpoints(d.exp(), 1real / (1real + r));
    limits_proofs::lemma_point_order(1real - r, 1real / (1real + r));
}

// Convert the two multiplicative bounds to an absolute error measured
// against the original scale, not the perturbed result.
proof fn relative_error(a: Cut, b: Cut)
    requires
        a.wf(),
        b.wf(),
        a.mul(Cut::point(1real - 1real / 1024real)).le(b),
        b.le(a.mul(Cut::point(1real + 1real / 1024real))),
    ensures
        a.sub(b).abs().le(a.mul(Cut::point(1real / 1024real))),
        b.sub(a).abs() == a.sub(b).abs(),
        a.mul(Cut::point(1real / 1024real)) == a.div(Cut::point(1024real)),
{
    let r = 1real / 1024real;
    let one = Cut::point(1real);
    let t = Cut::point(r);
    let c = a.mul(t);
    cut_proofs::lemma_point(1real);
    cut_proofs::lemma_point(r);
    lemma_neg(t);
    lemma_add_points(r, 0real);
    lemma_add_points(1real, r);
    lemma_add_points(1real, -r);
    lemma_mul_one(a);
    lemma_mul(a, t);
    lemma_mul_neg(a, t);
    lemma_distributive(a, one, t);
    lemma_distributive(a, one, t.neg());
    assert(a.sub(c).le(b) && b.le(a.add(c)));
    lemma_sub(a, c);
    lemma_add_order(a.sub(c), b, c);
    lemma_sub(a, b);
    lemma_add(c, b);
    lemma_add_order(a.sub(b), c, b);
    lemma_sub(b, a);
    lemma_add(c, a);
    lemma_add_order(b.sub(a), c, a);
    reverse_difference(a, b);
    assert(a.sub(b).abs().le(c));

    let n = Cut::point(1024real);
    cut_proofs::lemma_point(1024real);
    lemma_reciprocal(n);
    lemma_mul_one(n.reciprocal());
    lemma_div_points(1real, 1024real);
    reveal(Cut::div);
}

/// A closed gap of 2^-11 costs at most 2^-10 of exp(x), uniformly in x.
pub proof fn lemma_exp_variation(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        x.sub(y).abs().le(Cut::point(1real / 2048real)),
    ensures
        x.exp().wf() && x.exp().above(0real),
        y.exp().wf() && y.exp().above(0real),
        x.exp().mul(Cut::point(1real - 1real / 1024real)).le(y.exp()),
        y.exp().le(x.exp().mul(Cut::point(1real + 1real / 1024real))),
        x.exp().sub(y.exp()).abs().le(x.exp().div(Cut::point(1024real))),
        y.exp().sub(x.exp()).abs() == x.exp().sub(y.exp()).abs(),
        x.exp().mul(Cut::point(1real / 1024real)) == x.exp().div(Cut::point(1024real)),
{
    let d = y.sub(x);
    let a = x.exp();
    let lo = Cut::point(1real - 1real / 1024real);
    let hi = Cut::point(1real + 1real / 1024real);
    lemma_sub(y, x);
    reverse_difference(y, x);
    small_factor(d);
    lemma_exp(x);
    lemma_exp(y);
    lemma_exp(d);
    lemma_exp_sub(y, x);
    lemma_mul(d.exp(), a);
    cut_proofs::lemma_point(1real - 1real / 1024real);
    cut_proofs::lemma_point(1real + 1real / 1024real);
    lemma_mul(lo, a);
    lemma_mul(hi, a);
    lemma_mul_order(lo, d.exp(), a);
    lemma_mul_order(d.exp(), hi, a);
    relative_error(a, y.exp());
}

// Exercise both closed endpoints and equality at a completed logarithm.
proof fn log_shift_control(t: real)
    requires
        t == -1real / 2048real || t == 0real || t == 1real / 2048real,
    ensures
        ({
            let x = Cut::point(2real).log();
            let y = x.add(Cut::point(t));
            let error = y.exp().sub(Cut::point(2real)).abs();
            &&& error.le(Cut::point(1real / 512real))
            &&& error.above(0real) == (t != 0real)
        }),
{
    let two = Cut::point(2real);
    let x = two.log();
    let s = Cut::point(t);
    let y = x.add(s);
    cut_proofs::lemma_point(2real);
    lemma_exp_log(two);
    cut_proofs::lemma_point(t);
    lemma_add(x, s);
    lemma_neg(x);
    lemma_sub(s, x.neg());
    assert(y.sub(x) == s);
    reverse_difference(x, y);
    lemma_abs_point(t);
    lemma_exp_variation(x, y);
    lemma_mul_points(2real, 1real / 1024real);
    lemma_exp(y);
    lemma_sub(y.exp(), two);
    lemma_abs(y.exp().sub(two));
    lemma_exp_order(x, y);
    lemma_exp_order(y, x);
    cut_proofs::lemma_order(x, y);
    lemma_neg(x.exp());
    limits_proofs::lemma_point_order(t, 0real);
    lemma_add_zero(x);
    lemma_add_zero(two);
    cut_proofs::lemma_point(0real);
    lemma_add(Cut::point(0real), two);
}

// Doubling the allowed gap really can break the upper bound: the
// quadratic Taylor term is strictly positive, even at this small argument.
proof fn excessive_gap_control()
    ensures
        ({
            let x = Cut::point(0real);
            let y = Cut::point(1real / 1024real);
            &&& !x.sub(y).abs().le(Cut::point(1real / 2048real))
            &&& !y.exp().le(x.exp().mul(Cut::point(1real + 1real / 1024real)))
        }),
{
    let r = 1real / 1024real;
    let y = Cut::point(r);
    lemma_add_points(r, 0real);
    lemma_add_points(0real, -r);
    lemma_abs_point(-r);
    limits_proofs::lemma_point_order(r, 1real / 2048real);
    cut_proofs::lemma_point(r);
    lemma_exp(y);
    series_proofs::lemma_series_lower(y, r, 2);
    series_proofs::lemma_linear_terms(r);
    exp_proofs::poly_step(r, 2);
    assert(poly(r, 2) > 1real + r);
    assert(y.exp().above(1real + r));
    lemma_exp_zero();
    lemma_mul_points(1real, 1real + r);
}

} // verus!
