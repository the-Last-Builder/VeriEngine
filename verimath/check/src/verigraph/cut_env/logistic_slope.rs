//! Convert the trapezoid bound for exp to a global bound for 1/(1+exp).
use super::logistic::*;
use super::order::*;
use super::secant::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::exponential::*;
use crate::model_proofs::analysis::ring::*;
use verimath_model::analysis::*;
use vstd::prelude::*;

verus! {

proof fn cancel_sum(z: Cut, d: Cut, s: Cut, p: Cut)
    requires
        z.wf(),
        z.nonnegative(),
        d.wf(),
        s.wf(),
        s.above(0real),
        p.wf(),
        s.mul(Cut::point(2real)).le(p),
        z.mul(p).mul(Cut::point(2real)).le(d.mul(s)),
    ensures
        z.mul(Cut::point(4real)).le(d),
{
    let two = Cut::point(2real);
    let four = Cut::point(4real);
    cuts::lemma_point(2real);
    cuts::lemma_point(4real);
    positive(s);
    lemma_mul_points(2real, 2real);
    lemma_mul(s, two);
    lemma_mul_order(s.mul(two), p, z);
    lemma_mul(s.mul(two), z);
    lemma_mul(z, p);
    lemma_mul_order(s.mul(two).mul(z), z.mul(p), two);
    lemma_mul_assoc(z, two, s);
    lemma_mul(z, two);
    lemma_mul_assoc(z.mul(two), s, two);
    lemma_mul_assoc(z.mul(two), two, s);
    lemma_mul_assoc(z, two, two);
    lemma_mul(z, four);
    lemma_mul_order(z.mul(four), d, s);
}

proof fn half_line(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        y.le(x),
        x.le(Cut::point(0real)) || y.nonnegative(),
    ensures
        inverse(y).sub(inverse(x)).mul(Cut::point(4real)).le(x.sub(y)),
{
    let a = x.exp();
    let b = y.exp();
    let z = Cut::point(0real);
    cuts::lemma_point(0real);
    lemma_exp_zero();
    lemma_exp(x);
    lemma_exp(y);
    lemma_exp_order(y, x);
    lemma_exp_order(x, z);
    lemma_exp_order(z, y);
    same_side(a, b);
    lemma_add(a, b);
    lemma_add_order(z, a, b);
    lemma_add_zero(b);
    lemma_add(z, b);
    assert(b.add(a).above(0real));
    difference(x, y);
    clear_denominators(x, y);
    secant(x, y);
    cancel_sum(inverse(y).sub(inverse(x)), x.sub(y), b.add(a), denom(x).mul(denom(y)));
}

proof fn ordered(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
        y.le(x),
    ensures
        inverse(y).sub(inverse(x)).nonnegative(),
        inverse(y).sub(inverse(x)).mul(Cut::point(4real)).le(x.sub(y)),
{
    let z = Cut::point(0real);
    let f = Cut::point(4real);
    cuts::lemma_point(0real);
    cuts::lemma_point(4real);
    clear_denominators(x, y);
    if x.le(z) || y.nonnegative() {
        half_line(x, y);
    } else {
        cuts::lemma_order(x, z);
        cuts::lemma_order(y, z);
        half_line(x, z);
        half_line(z, y);
        inverse_bounds(x);
        inverse_bounds(y);
        inverse_bounds(z);
        let a = inverse(y).sub(inverse(z));
        let b = inverse(z).sub(inverse(x));
        difference(inverse(y), inverse(z));
        difference(inverse(z), inverse(x));
        difference(x, z);
        difference(z, y);
        lemma_mul(a, f);
        lemma_mul(b, f);
        add_le(b.mul(f), x.sub(z), a.mul(f), z.sub(y));
        lemma_add(a.mul(f), b.mul(f));
        differences(x, z, y);
        differences(inverse(y), inverse(z), inverse(x));
        mul_sum(a, b, f);
    }
}

pub(super) proof fn inverse_slope(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        inverse(x).sub(inverse(y)).abs().mul(Cut::point(4real)).le(x.sub(y).abs()),
{
    inverse_bounds(x);
    inverse_bounds(y);
    difference(x, y);
    difference(y, x);
    difference(inverse(x), inverse(y));
    difference(inverse(y), inverse(x));
    cuts::lemma_order(x, y);
    if y.le(x) {
        ordered(x, y);
    } else {
        ordered(y, x);
    }
}

} // verus!
