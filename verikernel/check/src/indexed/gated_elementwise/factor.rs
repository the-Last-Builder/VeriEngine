//! The denominator is at least one. Compare the endpoints by multiplying
//! through by the exact positive denominator, without choosing a real for
//! a potentially irrational value.
use super::super::interval::*;
use super::activation::*;
use super::reciprocal::*;
use super::*;
use verimath_check::model_proofs::analysis::{
    addition::*, cut::*, exponential::*, limits::*, positive::*, quotient::*, ring::*,
};

verus! {

proof fn endpoints(y: real, q: real)
    requires
        accurate(y, q),
    ensures
        ({
            let a = 1real - q - 1real / 400real;
            let b = 1real - q + 1real / 400real;
            &&& a >= 0real && b >= 0real
            &&& (1real + y + 1real / 480real) * a <= 1real
            &&& 1real <= (1real + y - 1real / 480real) * b
        }),
{
    assert((1real + y + 1real / 480real) * (1real - q - 1real / 400real) <= 1real && 1real <= (1real
        + y - 1real / 480real) * (1real - q + 1real / 400real)) by (nonlinear_arith)
        requires
            -1real / 100real <= q <= 3real / 5real,
            0real <= y,
            -1real / 65536real <= q * (1real + y) - y <= 1real / 65536real,
    ;
}

pub proof fn bracket(e: Cut, y: real, q: real)
    requires
        e.nonnegative(),
        between(e, y - 1real / 480real, y + 1real / 480real),
        accurate(y, q),
    ensures
        between(ratio(e), q - 1real / 400real, q + 1real / 400real),
{
    hide(Cut::le);
    hide(Cut::wf);
    denominator(e);
    endpoints(y, q);
    let m = mass(e);
    let r = inverse(e);
    let a = 1real - q - 1real / 400real;
    let b = 1real - q + 1real / 400real;
    let one = Cut::point(1real);
    lemma_point(1real);
    lemma_point(0real);
    lemma_point(a);
    lemma_point(b);
    shift(e, y - 1real / 480real, y + 1real / 480real, 1real);
    let lo = 1real + y - 1real / 480real;
    let hi = 1real + y + 1real / 480real;
    interval::positive(m, lo, hi, a);
    interval::positive(m, lo, hi, b);
    lemma_point_order(hi * a, 1real);
    lemma_point_order(1real, lo * b);
    trans(m.mul(Cut::point(a)), Cut::point(hi * a), one);
    trans(one, Cut::point(lo * b), m.mul(Cut::point(b)));
    lemma_mul(m, Cut::point(a));
    lemma_mul(m, Cut::point(b));
    lemma_div(one, m);
    lemma_mul_order(Cut::point(a), r, m);
    lemma_mul_order(r, Cut::point(b), m);
    assert(between(r, a, b));
    neg(r, a, b);
    shift(r.neg(), -b, -a, 1real);
    lemma_neg(r);
    lemma_add(ratio(e), r);
    lemma_add_assoc(ratio(e), r, r.neg());
    lemma_add(one, r.neg());
    lemma_add_zero(ratio(e));
    assert(ratio(e) == r.neg().add(one));
}

pub proof fn scale(x: Cut, c: real, d: real, t: real)
    requires
        between(x, c - d, c + d),
        0real <= d,
        -1real <= t <= 1real,
    ensures
        between(x.mul(Cut::point(t)), c * t - d, c * t + d),
{
    hide(Cut::wf);
    hide(Cut::le);
    let a = c - d;
    let b = c + d;
    let u = abs(t);
    let v = Cut::point(u);
    let z = x.mul(v);
    interval::positive(x, a, b, u);
    assert(c * u - d <= a * u && b * u <= c * u + d) by (nonlinear_arith)
        requires
            0real <= d,
            0real <= u <= 1real,
            a == c - d,
            b == c + d,
    ;
    lemma_point_order(c * u - d, a * u);
    lemma_point_order(b * u, c * u + d);
    trans(Cut::point(c * u - d), Cut::point(a * u), z);
    trans(z, Cut::point(b * u), Cut::point(c * u + d));
    if t < 0real {
        neg(z, c * u - d, c * u + d);
        lemma_point(t);
        lemma_point(u);
        lemma_point_order(0real, t);
        lemma_abs_point(t);
        lemma_mul(x, Cut::point(t));
        lemma_mul_neg(x, Cut::point(t));
        lemma_neg(z);
        lemma_neg(x.mul(Cut::point(t)));
        assert(c * u == -(c * t)) by (nonlinear_arith)
            requires
                u == -t,
        ;
    }
}

pub proof fn apply(x: real, v: real, q: real)
    requires
        -1real <= x <= 1real,
        -1real <= v <= 1real,
        between(ratio(Cut::point(-abs(x)).exp()), q - 1real / 400real, q + 1real / 400real),
    ensures
        ({
            let c = ((-abs(x)) * q + max(x, 0real)) * v;
            between(silu(x).mul(Cut::point(v)), c - 1real / 400real, c + 1real / 400real)
        }),
{
    hide(Cut::wf);
    hide(Cut::le);
    let t = -abs(x);
    let p = max(x, 0real);
    let r = ratio(Cut::point(t).exp());
    scale(r, q, 1real / 400real, t);
    lemma_point(t);
    lemma_mul(r, Cut::point(t));
    identity(x);
    shift(Cut::point(t).mul(r), q * t - 1real / 400real, q * t + 1real / 400real, p);
    assert(t * q == q * t) by (nonlinear_arith);
    scale(silu(x), t * q + p, 1real / 400real, v);
}

} // verus!
