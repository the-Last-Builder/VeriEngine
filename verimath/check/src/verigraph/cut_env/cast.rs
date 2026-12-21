//! Explicit casts round both evaluations. Equal operands incur no new
//! discrepancy, though the ideal interval and its scale can still grow.
use super::super::rounding_err::*;
use super::super::witness::*;
use super::directed::*;
use super::lemmas::*;
use super::ops::*;
use super::selection::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::limits;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::opspec::agreement;
use crate::model_proofs::opspec::quantity as quantities;
use crate::numerics::*;
use verimath_model::analysis::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use verimath_model::rounding::interval::completed::codes;
use vstd::prelude::*;

verus! {

proof fn triangle(x: Cut, y: Cut, z: Cut, a: real, b: real)
    requires
        x.wf(),
        y.wf(),
        z.wf(),
        x.sub(y).abs().le(Cut::point(a)),
        y.sub(z).abs().le(Cut::point(b)),
    ensures
        x.sub(z).abs().le(Cut::point(a + b)),
{
    lemma_cut_dist_triangle(x, y, z);
    lemma_sub(x, y);
    lemma_sub(y, z);
    lemma_abs(x.sub(y));
    lemma_abs(y.sub(z));
    cuts::lemma_point(a);
    cuts::lemma_point(b);
    let d = x.sub(y).abs();
    let f = y.sub(z).abs();
    lemma_add_order(d, Cut::point(a), f);
    lemma_add(Cut::point(a), f);
    lemma_add_order(f, Cut::point(b), Cut::point(a));
    lemma_add_points(b, a);
}

proof fn round_value(t: Storage, v: Value, m: real, err: real)
    requires
        t.is_acc_float(),
        Quantity::read(v) is Some,
        Quantity::read(v)->Some_0.valid(),
        !Quantity::read(v)->Some_0.x.below(-m),
        !Quantity::read(v)->Some_0.x.above(m),
        0real <= m <= real_dy(acc_float_max_finite_dy(t)),
        real_dy(acc_float_rel_dy(t)) * m + real_dy(acc_float_abs_dy(t)) <= err,
    ensures
        ({
            let q = Quantity::read(v)->Some_0;
            let r = Quantity::read(value_cast(t, v));
            &&& value_cast(t, v) == q.cast(t)
            &&& r is Some && r->Some_0.valid()
            &&& r->Some_0.x.sub(q.x).abs().le(Cut::point(err))
            &&& r->Some_0.mag == q.mag || r->Some_0.mag == r->Some_0.x.abs()
            &&& r->Some_0.x.abs().le(Cut::point(m + err))
        }),
{
    let q = Quantity::read(v)->Some_0;
    let cap = real_dy(acc_float_max_finite_dy(t));
    let u = real_dy(acc_float_rel_dy(t));
    let eta = real_dy(acc_float_abs_dy(t));
    let p = Cut::point(u);
    cuts::lemma_point(m);
    cuts::lemma_point(u);
    cuts::lemma_point(eta);
    cuts::lemma_point(err);
    lemma_dy_nonneg_real(acc_float_rel_dy(t));
    lemma_dy_nonneg_real(acc_float_abs_dy(t));
    assert(err >= 0real) by (nonlinear_arith)
        requires
            0real <= m,
            0real <= u,
            0real <= eta,
            u * m + eta <= err,
    ;
    lemma_cut_in_range_iff(q.x, -m, m);
    lemma_cut_in_range_iff(q.x, -cap, cap);
    limits::lemma_point_order(-cap, -m);
    limits::lemma_point_order(m, cap);
    lemma_float_max_finite_castable(t, q.x);
    nearest_defined_for_float(t, q.x);
    lemma_float_nearest_error(t, q.x);
    let y = Cut::point(t.decode(codes::nearest(t, q.x)));
    cuts::lemma_point(t.decode(codes::nearest(t, q.x)));
    lemma_cut_abs_le_from_bounds(q.x, -m, m, m);
    lemma_abs(q.x);
    lemma_mul_order(q.x.abs(), Cut::point(m), p);
    lemma_mul(p, q.x.abs());
    lemma_mul(p, Cut::point(m));
    lemma_mul_points(u, m);
    lemma_add_order(p.mul(q.x.abs()), p.mul(Cut::point(m)), Cut::point(eta));
    lemma_add_points(u * m, eta);
    limits::lemma_point_order(u * m + eta, err);
    assert(y.sub(q.x).abs().le(Cut::point(err)));
    lemma_cut_range_from_abs_err(y, q.x, -m, m, err, -m - err, m + err);
    lemma_cut_abs_le_from_bounds(y, -m - err, m + err, m + err);
    lemma_abs(y);
    cuts::lemma_order(q.mag, y.abs());
    let mag = if q.mag.le(y.abs()) {
        y.abs()
    } else {
        q.mag
    };
    quantities::lemma_value(Quantity { x: y, mag });
    if let Value::Real(n) = v {
        lemma_abs_point(n.x);
        limits::lemma_point_order(abs(n.x), n.mag);
        agreement::lemma_encoding(t, n);
    }
}

pub(crate) fn abs_real_cast(t: Storage, a: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) ==> abs_real_sound(
                out->Some_0,
                value_cast(t, vc),
                value_cast(t, vi),
            ),
{
    let (u, eta, cap) = rounding_parameters(t)?;
    let base = dy_range_abs_max(a.env.ideal_lo, a.env.ideal_hi)?;
    let e = a.env.max_abs_err;
    if e.m < 0 {
        return None;
    }
    let limit = add_up(base, e)?;
    if !dy_le(limit, cap) {
        return None;
    }
    let delta = add_up(mul_up(u, limit)?, eta)?;
    let peak = add_up(limit, delta)?;
    let lo = sub_down(a.env.ideal_lo, delta)?;
    let hi = add_up(a.env.ideal_hi, delta)?;
    let err = if a.exact_zero_err || e.m == 0 {
        core_dy_zero()
    } else {
        add_up(add_up(e, delta)?, delta)?
    };
    let env = make_flat_env(lo, hi, maximum(a.env.mag_hi, peak), err);
    let r = AbsReal {
        env,
        conc_mag_hi: maximum(a.conc_mag_hi, peak),
        exact_zero_err: a.exact_zero_err,
    };
    proof {
        lemma_dy_zero_real();
        lemma_dy_nonneg_real(e);
        if e.m == 0 {
            crate::model_proofs::opspec::value::lemma_dy_scale(e);
            assert(real_dy(e) == 0real) by (nonlinear_arith)
                requires
                    real_dy(e) == 0real * two(e.e as int),
            ;
        }
        lemma_abs_max_ge_bounds(a.env.ideal_lo, a.env.ideal_hi, base);
        lemma_dy_le_real(limit, cap);
        let m = real_dy(limit);
        let d = real_dy(delta);
        let f = real_dy(e);
        assert forall|vc: Value, vi: Value| abs_real_sound(a, vc, vi) implies abs_real_sound(
            r,
            value_cast(t, vc),
            value_cast(t, vi),
        ) by {
            let c = Quantity::read(vc)->Some_0;
            let i = Quantity::read(vi)->Some_0;
            let l = real_dy(a.env.ideal_lo);
            let h = real_dy(a.env.ideal_hi);
            lemma_cut_range_from_abs_err(c.x, i.x, l, h, f, -m, m);
            lemma_cut_in_range_iff(i.x, l, h);
            lemma_cut_in_range_iff(i.x, -m, m);
            limits::lemma_point_order(-m, l);
            limits::lemma_point_order(h, m);
            round_value(t, vc, m, d);
            round_value(t, vi, m, d);
            let y = Quantity::read(value_cast(t, vc))->Some_0;
            let z = Quantity::read(value_cast(t, vi))->Some_0;
            lemma_cut_range_from_abs_err(z.x, i.x, l, h, d, real_dy(lo), real_dy(hi));
            limits::lemma_point_order(m + d, real_dy(env.mag_hi));
            limits::lemma_point_order(m + d, real_dy(r.conc_mag_hi));
            limits::lemma_point_order(real_dy(a.conc_mag_hi), real_dy(r.conc_mag_hi));
            limits::lemma_endpoints(i.mag, real_dy(a.env.mag_hi));
            limits::lemma_point_order(real_dy(a.env.mag_hi), real_dy(env.mag_hi));
            limits::lemma_endpoints(z.mag, real_dy(env.mag_hi));
            if a.exact_zero_err || e.m == 0 {
                cuts::lemma_point(f);
                distance(c.x, i.x, Cut::point(f));
                lemma_add_zero(c.x);
                lemma_add_zero(i.x);
                cuts::lemma_order(c.x, i.x);
                assert(c.x == i.x);
                assert(y.x == z.x);
                lemma_cut_self_sub_zero(y.x);
            } else {
                cuts::lemma_point(d);
                distance(z.x, i.x, Cut::point(d));
                triangle(y.x, c.x, i.x, d, f);
                triangle(y.x, i.x, z.x, d + f, d);
                limits::lemma_point_order(d + f + d, real_dy(err));
            }
            lemma_flat_env_sound(env, y.x, z.x, z.mag);
        }
    }
    Some(r)
}

} // verus!
