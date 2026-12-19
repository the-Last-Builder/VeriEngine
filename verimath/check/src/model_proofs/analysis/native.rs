//! Proof laws connecting `Cut` operations to native real functions at point cuts.
use super::{addition, exponential, logarithm, multiplication, positive, root, series};
use crate::model_proofs::analysis::cut as cut_proofs;
use crate::model_proofs::analysis::limits as limits_proofs;
use crate::model_proofs::opspec::exponential as exp_proofs;
use crate::model_proofs::opspec::value as value_proofs;
use verimath_model::analysis::limits::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value;
use verimath_model::opspec::value::exponential::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_native_point(r: real)
    ensures
        Cut::point(r).native() == Some(r),
{
    let x = Cut::point(r);
    assert(exists|a: real| x == Cut::point(a));
    let a = choose|a: real| x == Cut::point(a);
    limits_proofs::lemma_point_order(a, r);
}

pub proof fn lemma_native(x: Cut)
    ensures
        forall|r: real| (x.native() == Some(r)) == (x == #[trigger] Cut::point(r)),
{
    if x.native() is Some {
        let r = choose|r: real| x == Cut::point(r);
        assert(x == Cut::point(r));
    }
    assert forall|r: real| (x.native() == Some(r)) == (x == #[trigger] Cut::point(r)) by {
        lemma_native_point(r);
    }
}

// p approximates the positive exponential from below, and q*p is close
// to one. Since p >= 1, each error costs at most d on reciprocation.
proof fn reciprocal_window(x: Cut, p: real, q: real, d: real)
    requires
        x.wf(),
        x.above(0real),
        d > 0real,
        p >= 1real,
        !x.below(p),
        x.below(p + d),
        value::abs(q * p - 1real) < d,
    ensures
        x.reciprocal().above(q - 2real * d),
        x.reciprocal().below(q + 2real * d),
{
    positive::lemma_reciprocal(x);
    positive::lemma_inverse_order(x, p);
    positive::lemma_inverse_order(x, p + d);
    assert(1real / p - d < q < 1real / p + d) by (nonlinear_arith)
        requires
            p >= 1real,
            d > 0real,
            -d < q * p - 1real < d,
    ;
    assert(1real / p - d < 1real / (p + d)) by (nonlinear_arith)
        requires
            p >= 1real,
            d > 0real,
    ;
    assert(!x.reciprocal().above(1real / p));
    assert(x.reciprocal().above(1real / (p + d)));
}

proof fn negative_taylor_limit(a: real)
    requires
        a > 0real,
    ensures
        converges(|n: nat| poly(-a, n), Cut::point(-a).exp()),
{
    let x = Cut::point(a);
    let y = x.exp_nonnegative();
    let z = Cut::point(2real * a).exp_nonnegative();
    let f = |n: nat| poly(-a, n);
    cut_proofs::lemma_point(a);
    limits_proofs::lemma_point_order(0real, a);
    addition::lemma_add_points(a, -a);
    exponential::lemma_exp(x);
    exponential::lemma_exp_neg(x);
    positive::lemma_reciprocal(y);
    assert forall|eps: real| eps > 0real implies #[trigger] eventually_within(
        f,
        y.reciprocal(),
        eps,
    ) by {
        let d = eps / 2real;
        let i = series::lemma_series_limit(a, d);
        let j = series::lemma_series_limit(2real * a, d);
        assert forall|m: nat| m >= i + j implies y.reciprocal().above(#[trigger] f(m) - eps)
            && y.reciprocal().below(f(m) + eps) by {
            let p = poly(a, m);
            let lo = poly(2real * a, m);
            let hi = poly(2real * a, 2 * m);
            // Both endpoints use the same positive Taylor tail at 2a.
            assert(z.below(lo + d) && !z.below(hi));
            let b = choose|b: real| b < lo + d && !z.above(b);
            assert(hi <= b);
            exp_proofs::poly_inverse_error(a, m);
            exp_proofs::poly_monotone(a, a, m, m);
            assert(!y.below(p) && y.below(p + d));
            reciprocal_window(y, p, f(m), d);
        }
        assert(within(f, y.reciprocal(), eps, i + j));
    }
}

// The legacy cutoff counts terms; the cut sequence counts the largest
// included degree. The empty prefix has no corresponding polynomial.
proof fn native_taylor_limit(x: real, y: real)
    ensures
        (value::exp(x) == Some(y)) == converges(|n: nat| poly(x, n), Cut::point(y)),
{
    let t = |k: nat| term(x, k);
    let f = |n: nat| poly(x, n);
    let z = Cut::point(y);
    assert(t =~= (|k: nat| value::pow(x, k) / value::factorial(k)));
    value_proofs::series_is_limit(t, y);
    cut_proofs::lemma_point(y);
    if value::limit(t, y) {
        assert forall|eps: real| eps > 0real implies #[trigger] eventually_within(f, z, eps) by {
            assert(value::converges(t, y, eps));
            let i = choose|i: nat| value::within(t, y, eps, i);
            assert forall|m: nat| m >= i implies z.above(#[trigger] f(m) - eps) && z.below(
                f(m) + eps,
            ) by {
                assert(value::abs(value::partial(t, m + 1) - y) < eps);
            }
            assert(within(f, z, eps, i));
        }
    }
    if converges(f, z) {
        assert forall|eps: real| eps > 0real implies #[trigger] value::converges(t, y, eps) by {
            assert(eventually_within(f, z, eps));
            let i = choose|i: nat| within(f, z, eps, i);
            assert forall|m: nat| m >= i + 1 implies value::abs(#[trigger] value::partial(t, m) - y)
                < eps by {
                let n = (m - 1) as nat;
                assert(z.above(f(n) - eps) && z.below(f(n) + eps));
                assert(f(n) == value::partial(t, m));
            }
            assert(value::within(t, y, eps, i + 1));
        }
    }
}

pub proof fn lemma_exp_point(x: real, y: real)
    ensures
        (value::exp(x) == Some(y)) == (Cut::point(x).exp() == Cut::point(y)),
{
    native_taylor_limit(x, y);
    if x >= 0real {
        cut_proofs::lemma_point(x);
        limits_proofs::lemma_point_order(0real, x);
        exponential::lemma_exp(Cut::point(x));
        limits_proofs::lemma_taylor_limit(x);
    } else {
        negative_taylor_limit(-x);
    }
    let f = |n: nat| poly(x, n);
    if value::exp(x) == Some(y) {
        limits_proofs::lemma_limit_unique(f, Cut::point(x).exp(), Cut::point(y));
    }
}

pub proof fn lemma_log_point(x: real, y: real)
    requires
        x > 0real,
    ensures
        (value::log(x) == Some(y)) == (Cut::point(x).log() == Cut::point(y)),
{
    value_proofs::log_is_unique_inverse(x, y);
    lemma_exp_point(y, x);
    cut_proofs::lemma_point(x);
    cut_proofs::lemma_point(y);
    logarithm::lemma_exp_log(Cut::point(x));
    logarithm::lemma_log_exp(Cut::point(y));
    if Cut::point(x).log() == Cut::point(y) {
        assert forall|z: real| value::exp(z) == Some(x) implies z == y by {
            lemma_exp_point(z, x);
            cut_proofs::lemma_point(z);
            logarithm::lemma_log_exp(Cut::point(z));
            limits_proofs::lemma_point_order(z, y);
        }
    }
}

pub proof fn lemma_sqrt_point(x: real, y: real)
    requires
        x >= 0real,
    ensures
        (value::sqrt(x) == Some(y)) == (Cut::point(x).sqrt() == Cut::point(y)),
{
    value_proofs::sqrt_is_principal_root(x, y);
    cut_proofs::lemma_point(x);
    limits_proofs::lemma_point_order(0real, x);
    limits_proofs::lemma_point_order(0real, y);
    root::lemma_sqrt(Cut::point(x));
    if y >= 0real {
        cut_proofs::lemma_point(y);
        multiplication::lemma_product_points(y, y);
        limits_proofs::lemma_point_order(y * y, x);
    }
}

} // verus!
