//! Propagate completed-real bounds through products, maxima and exponentials.
use super::distance::*;
use verimath_check::model_proofs::analysis::{exponential::*, variation::*};
use vstd::prelude::*;

verus! {

pub proof fn product_abs(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.mul(y).wf(),
        x.mul(y).abs() == x.abs().mul(y.abs()),
{
    lemma_mul(x, y);
    lemma_mul_neg(x, y);
    lemma_abs(x);
    lemma_abs(y);
    lemma_mul(x.abs(), y.abs());
    lemma_abs(x.mul(y));
}

pub proof fn product_bound(x: Cut, y: Cut, a: real, b: real)
    requires
        bounded(x, a),
        bounded(y, b),
        a >= 0real,
    ensures
        bounded(x.mul(y), a * b),
{
    product_abs(x, y);
    lemma_abs(x);
    lemma_abs(y);
    lemma_point(a);
    lemma_point(b);
    lemma_mul_order(x.abs(), pt(a), y.abs());
    lemma_mul_order(y.abs(), pt(b), pt(a));
    lemma_mul(pt(a), y.abs());
    lemma_mul_points(b, a);
    assert(a * b == b * a) by (nonlinear_arith);
}

pub proof fn distribute(k: Cut, x: Cut, y: Cut)
    requires
        k.wf(),
        x.wf(),
        y.wf(),
    ensures
        k.mul(x.sub(y)) == k.mul(x).sub(k.mul(y)),
        x.sub(y).mul(k) == x.mul(k).sub(y.mul(k)),
{
    lemma_sub(x, y);
    lemma_neg(y);
    lemma_distributive(k, x, y.neg());
    lemma_mul_neg(k, y);
    lemma_mul(k, x.sub(y));
    lemma_mul(k, x);
    lemma_mul(k, y);
}

pub proof fn scale_error(x: Cut, y: Cut, e: real, k: Cut, b: real)
    requires
        near(x, y, e),
        bounded(k, b),
        e >= 0real,
    ensures
        near(x.mul(k), y.mul(k), e * b),
        near(k.mul(x), k.mul(y), e * b),
{
    distribute(k, x, y);
    lemma_mul(k, x);
    lemma_mul(k, y);
    lemma_sub(x, y);
    product_bound(x.sub(y), k, e, b);
}

pub open spec fn greater(x: Cut, y: Cut) -> Cut {
    if x.le(y) {
        y
    } else {
        x
    }
}

pub proof fn maximum(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        greater(x, y).wf(),
        x.le(greater(x, y)),
        y.le(greater(x, y)),
        greater(x, y) == greater(y, x),
        greater(x, y) == x || greater(x, y) == y,
{
    lemma_order(x, y);
}

pub proof fn max_error(x: Cut, y: Cut, a: Cut, b: Cut, e: real)
    requires
        near(x, a, e),
        near(y, b, e),
    ensures
        near(greater(x, y), greater(a, b), e),
{
    maximum(x, y);
    maximum(a, b);
    endpoints(x, a, e);
    endpoints(y, b, e);
    lemma_point(e);
    let m = greater(x, y);
    let n = greater(a, b);
    lemma_add_order(x, m, pt(e));
    lemma_add_order(y, m, pt(e));
    lemma_add_order(a, n, pt(e));
    lemma_add_order(b, n, pt(e));
    endpoints(m, n, e);
}

pub proof fn scaled_exp(x: Cut, m: Cut)
    requires
        x.wf(),
        m.wf(),
        x.le(m),
    ensures
        x.sub(m).wf(),
        bounded(x.sub(m).exp(), 1real),
        x.sub(m).exp().above(0real),
        x.sub(m).exp().nonnegative(),
        x.sub(m).exp().le(pt(1real)),
        x == m ==> x.sub(m).exp() == pt(1real),
{
    lemma_point(0real);
    lemma_sub(x, m);
    lemma_sub_order(x, m);
    lemma_exp(x.sub(m));
    lemma_exp_zero();
    lemma_exp_order(x.sub(m), pt(0real));
    exact_value(m);
}

pub proof fn exp_error(x: Cut, m: Cut, y: Cut, n: Cut)
    requires
        near(x, y, 1real / 4096real),
        near(m, n, 1real / 4096real),
        x.le(m),
    ensures
        near(x.sub(m).exp(), y.sub(n).exp(), 1real / 1024real),
{
    let u = x.sub(m);
    let v = y.sub(n);
    minus(x, y, m, n, 1real / 4096real, 1real / 4096real);
    scaled_exp(x, m);
    lemma_exp_variation(u, v);
    lemma_point(1real);
    lemma_point(1real / 1024real);
    lemma_mul_order(u.exp(), pt(1real), pt(1real / 1024real));
    lemma_mul_points(1real, 1real / 1024real);
}

pub proof fn interval(x: Cut, u: real, e: real)
    requires
        x.wf(),
    ensures
        near(pt(u), x, e) == (pt(u - e).le(x) && x.le(pt(u + e))),
{
    lemma_point(u);
    lemma_point(e);
    endpoints(pt(u), x, e);
    lemma_add_points(u, e);
    lemma_point(u - e);
    lemma_add_points(u - e, e);
    lemma_add_order(pt(u - e), x, pt(e));
}

pub proof fn enclosure(x: Cut, a: real)
    requires
        x.wf(),
    ensures
        bounded(x, a) == (pt(-a).le(x) && x.le(pt(a))),
{
    lemma_point(0real);
    zero(x, a);
    endpoints(x, pt(0real), a);
    interval(x, 0real, a);
}

pub proof fn positive(x: Cut, a: real)
    requires
        x.wf(),
        a > 0real,
        pt(a).le(x),
    ensures
        x.above(0real),
        x.nonnegative(),
        x != pt(0real),
{
    assert(pt(a).above(0real) && !pt(0real).above(0real));
}

} // verus!
