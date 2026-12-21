//! The inverse logistic denominator. Its divided difference is at most 1/4.
use super::order::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::exponential::*;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

pub(super) open spec fn denom(x: Cut) -> Cut {
    Cut::point(1real).add(x.exp())
}

pub(super) open spec fn inverse(x: Cut) -> Cut {
    Cut::point(1real).div(denom(x))
}

pub(super) proof fn inverse_bounds(x: Cut)
    requires
        x.wf(),
    ensures
        denom(x).wf(),
        denom(x).above(0real),
        denom(x).nonnegative(),
        Cut::point(1real).le(denom(x)),
        inverse(x).wf(),
        inverse(x).nonnegative(),
        inverse(x).le(Cut::point(1real)),
        inverse(x).mul(denom(x)) == Cut::point(1real),
{
    let z = Cut::point(0real);
    let o = Cut::point(1real);
    let d = denom(x);
    cuts::lemma_point(0real);
    cuts::lemma_point(1real);
    lemma_exp(x);
    lemma_add(o, x.exp());
    lemma_add_zero(o);
    lemma_add(o, z);
    lemma_add_order(z, x.exp(), o);
    assert(o.above(0real));
    positive(d);
    lemma_div(o, d);
    lemma_mul_one(d);
    lemma_mul_zero(d);
    lemma_mul_order(inverse(x), o, d);
    lemma_mul_order(z, inverse(x), d);
}

pub(super) proof fn scale_inverse(x: Cut, n: Cut)
    requires
        x.wf(),
        n.wf(),
    ensures
        n.div(denom(x)) == n.mul(inverse(x)),
        n.div(denom(x)).wf(),
{
    inverse_bounds(x);
    let d = denom(x);
    let h = inverse(x);
    positive(d);
    lemma_div(n, d);
    lemma_mul_assoc(n, h, d);
    lemma_mul(n, h);
    lemma_mul_one(n);
    lemma_mul_order(n.div(d), n.mul(h), d);
    lemma_mul_order(n.mul(h), n.div(d), d);
    cuts::lemma_order(n.div(d), n.mul(h));
}

/// Cancel the common term 2(1+b). On either half-line (a-1)(b-1) >= 0.
pub(super) proof fn same_side(a: Cut, b: Cut)
    requires
        a.wf(),
        b.wf(),
        (a.le(Cut::point(1real)) && b.le(Cut::point(1real))) || (Cut::point(1real).le(a)
            && Cut::point(1real).le(b)),
    ensures
        a.add(b).mul(Cut::point(2real)).le(Cut::point(1real).add(a).mul(Cut::point(1real).add(b))),
{
    let o = Cut::point(1real);
    let t = Cut::point(2real);
    let u = o.add(a);
    let v = o.add(b);
    let s = a.add(b);
    cuts::lemma_point(1real);
    cuts::lemma_point(2real);
    lemma_add_points(1real, 1real);
    lemma_add(o, a);
    lemma_add(o, b);
    lemma_add(a, b);
    lemma_add_order(b, o, o);
    lemma_add_order(o, b, o);
    lemma_mul(s, t);
    lemma_mul(u, v);
    lemma_mul(t, v);
    if o.le(a) && o.le(b) {
        difference(a, o);
        shift(a, o, o);
        shift(a, o, b);
        lemma_mul_order(t, v, a.sub(o));
        mul_diff(u, t, v);
        mul_diff(s, v, t);
        lemma_neg(t.mul(v));
        lemma_add_order(s.mul(t), u.mul(v), t.mul(v).neg());
    } else {
        difference(o, a);
        shift(o, a, o);
        shift(o, a, b);
        lemma_mul_order(v, t, o.sub(a));
        mul_diff(t, u, v);
        mul_diff(v, s, t);
        common_minus(t.mul(v), u.mul(v), s.mul(t));
    }
}

pub(super) proof fn clear_denominators(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        y.le(x),
    ensures
        ({
            let z = inverse(y).sub(inverse(x));
            let d = denom(x).mul(denom(y));
            &&& z.wf() && z.nonnegative() && d.wf()
            &&& z.mul(d) == x.exp().sub(y.exp())
        }),
{
    let a = denom(x);
    let b = denom(y);
    let d = a.mul(b);
    let z = inverse(y).sub(inverse(x));
    let o = Cut::point(1real);
    let zero = Cut::point(0real);
    cuts::lemma_point(0real);
    cuts::lemma_point(1real);
    inverse_bounds(x);
    inverse_bounds(y);
    lemma_exp(x);
    lemma_exp(y);
    lemma_exp_order(y, x);
    lemma_mul(a, b);
    mul_le(o, a, o, b);
    lemma_mul_one(o);
    assert(o.above(0real));
    assert(d.above(0real));
    lemma_mul_assoc(inverse(y), b, a);
    lemma_mul_assoc(inverse(x), a, b);
    lemma_mul_one(a);
    lemma_mul_one(b);
    mul_diff(inverse(y), inverse(x), d);
    shift(x.exp(), y.exp(), o);
    difference(x.exp(), y.exp());
    difference(inverse(y), inverse(x));
    lemma_mul_zero(d);
    lemma_mul_order(zero, z, d);
}

} // verus!
