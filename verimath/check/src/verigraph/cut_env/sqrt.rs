//! Perturbation of positive square roots via the difference of squares.
use super::super::witness::*;
use super::directed::*;
use super::lemmas::*;
use super::order::*;
use super::sqrt_bounds::*;
use super::unary::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::limits;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::analysis::root::*;
use crate::model_proofs::opspec::quantity as quantities;
use crate::numerics::*;
use verimath_model::analysis::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn factor(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        x.sub(y).mul(x.add(y)) == x.mul(x).sub(y.mul(y)),
{
    difference(x, y);
    mul_sum(x, y, x.sub(y));
    mul_diff(x, y, x);
    mul_diff(x, y, y);
    lemma_mul(x, x);
    lemma_mul(x, y);
    lemma_mul(y, y);
    differences(x.mul(x), x.mul(y), y.mul(y));
}

proof fn root_error(x: Cut, y: Cut, b: real, m: real, e: real)
    requires
        x.wf(),
        y.wf(),
        x.nonnegative(),
        y.nonnegative(),
        b >= 0real,
        Cut::point(b * b).le(x),
        Cut::point(b * b).le(y),
        0real < m <= b + b,
        x.sub(y).abs().le(Cut::point(e)),
    ensures
        x.sqrt().sub(y.sqrt()).abs().le(Cut::point(e / m)),
{
    let p = x.sqrt();
    let q = y.sqrt();
    root_lower(x, b);
    root_lower(y, b);
    lemma_sqrt(x);
    lemma_sqrt(y);
    lemma_mul(p, p);
    lemma_mul(q, q);
    factor(p, q);
    difference(p, q);
    lemma_add(p, q);
    cuts::lemma_point(b);
    add_le(Cut::point(b), p, Cut::point(b), q);
    lemma_add_points(b, b);
    limits::lemma_point_order(m, b + b);
    let d = p.sub(q).abs();
    let s = p.add(q);
    assert(Cut::point(m).above(0real));
    positive(s);
    lemma_cut_abs_mul(p.sub(q), s);
    lemma_mul(s, d);
    divide_bound(d, s, m, e);
}

spec fn rooted(q: Quantity) -> Quantity {
    Quantity { x: q.x.sqrt(), mag: q.mag.sqrt() }
}

proof fn root_quantity(q: Quantity, b: real)
    requires
        q.valid(),
        q.x.above(0real),
        b >= 0real,
        q.mag.le(Cut::point(b * b)),
    ensures
        q.x.nonnegative(),
        q.mag.nonnegative(),
        rooted(q).valid(),
        rooted(q).mag.le(Cut::point(b)),
        Quantity::read(rooted(q).value()) == Some(rooted(q)),
{
    positive(q.x);
    assert(q.mag.above(0real));
    positive(q.mag);
    root_order(q.x, q.mag);
    root_upper(q.mag, b);
    quantities::lemma_value(rooted(q));
}

pub(crate) fn abs_real_sqrt(a: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) ==> abs_real_sound(
                out->Some_0,
                eval_unary(UnaryOp::Sqrt, vc),
                eval_unary(UnaryOp::Sqrt, vi),
            ),
{
    let e = a.env.max_abs_err;
    let l = a.env.ideal_lo;
    let h = a.env.ideal_hi;
    let min = sub_down(l, e)?;
    let z = core_dy_zero();
    if !dy_lt(z, min) {
        return None;
    }
    let base = root_at(min)?.lo;
    let den = sub_down(base, opposite(base)?)?;
    let err = div_up(e, den)?;
    let lo = root_at(l)?.lo;
    let hi = root_at(h)?.hi;
    let mag = root_at(a.env.mag_hi)?.hi;
    let cm = root_at(a.conc_mag_hi)?.hi;
    let r = AbsReal {
        env: make_flat_env(lo, hi, mag, err),
        conc_mag_hi: cm,
        exact_zero_err: a.exact_zero_err,
    };
    proof {
        let m = real_dy(min);
        let t = real_dy(e);
        let b = real_dy(base);
        let s = real_dy(mag);
        let u = real_dy(cm);
        let f = real_dy(lo);
        let g = real_dy(hi);
        lemma_dy_zero_real();
        lemma_dy_lt_real(z, min);
        limits::lemma_point_order(b * b, m);
        limits::lemma_point_order(f * f, real_dy(l));
        limits::lemma_point_order(real_dy(h), g * g);
        limits::lemma_point_order(real_dy(a.env.mag_hi), s * s);
        limits::lemma_point_order(real_dy(a.conc_mag_hi), u * u);
        limits::lemma_point_order(t / real_dy(den), real_dy(err));
        assert(Cut::point(m).above(0real));
        assert forall|vc: Value, vi: Value| abs_real_sound(a, vc, vi) implies abs_real_sound(
            r,
            eval_unary(UnaryOp::Sqrt, vc),
            eval_unary(UnaryOp::Sqrt, vi),
        ) by {
            let c = Quantity::read(vc)->Some_0;
            let i = Quantity::read(vi)->Some_0;
            arguments(a, c, i, m, real_dy(h) + t);
            limits::lemma_endpoints(i.mag, real_dy(a.env.mag_hi));
            root_quantity(c, u);
            root_quantity(i, s);
            root_error(c.x, i.x, b, real_dy(den), t);
            root_lower(i.x, f);
            root_upper(i.x, g);
            lemma_cut_in_range_iff(i.x.sqrt(), f, g);
            limits::lemma_endpoints(i.mag.sqrt(), s);
            lemma_flat_env_sound(r.env, c.x.sqrt(), i.x.sqrt(), i.mag.sqrt());
        }
    }
    Some(r)
}

} // verus!
