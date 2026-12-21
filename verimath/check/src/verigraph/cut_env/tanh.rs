//! Express tanh using the inverse logistic function at twice the argument.
use super::super::witness::*;
use super::directed::*;
use super::lemmas::*;
use super::logistic::*;
use super::logistic_slope::*;
use super::order::*;
use super::unary::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::exponential::*;
use crate::model_proofs::analysis::ring::*;
use crate::numerics::*;
use verimath_model::analysis::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

spec fn double(x: Cut) -> Cut {
    Cut::point(2real).mul(x)
}

spec fn hyperbolic(x: Cut) -> Cut {
    Cut::point(1real).sub(double(inverse(double(x))))
}

proof fn hyperbolic_bounds(x: Cut)
    requires
        x.wf(),
    ensures
        double(x).wf(),
        hyperbolic(x) == Cut::point(1real).sub(
            Cut::point(2real).div(double(x).exp().add(Cut::point(1real))),
        ),
        hyperbolic(x).wf(),
        Cut::point(-1real).le(hyperbolic(x)),
        hyperbolic(x).le(Cut::point(1real)),
        hyperbolic(x).abs().le(Cut::point(1real)),
{
    let z = Cut::point(0real);
    let o = Cut::point(1real);
    let t = Cut::point(2real);
    let h = inverse(double(x));
    cuts::lemma_point(0real);
    cuts::lemma_point(1real);
    cuts::lemma_point(2real);
    lemma_mul(t, x);
    lemma_exp(double(x));
    lemma_add(double(x).exp(), o);
    scale_inverse(double(x), t);
    inverse_bounds(double(x));
    lemma_mul(t, h);
    lemma_mul_zero(t);
    lemma_mul_one(t);
    lemma_mul_order(z, h, t);
    lemma_mul_order(h, o, t);
    lemma_sub(o, double(h));
    common_minus(o, t, double(h));
    common_minus(o, double(h), z);
    lemma_add_points(2real, 0real);
    lemma_add_points(1real, -2real);
    lemma_add_points(0real, 0real);
    lemma_add_zero(o);
    lemma_cut_in_range_iff(hyperbolic(x), -1real, 1real);
    lemma_cut_abs_le_from_bounds(hyperbolic(x), -1real, 1real, 1real);
}

proof fn double_error(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        double(x).wf(),
        double(y).wf(),
        double(x).sub(double(y)).abs() == x.sub(y).abs().mul(Cut::point(2real)),
{
    let t = Cut::point(2real);
    cuts::lemma_point(2real);
    lemma_mul(t, x);
    lemma_mul(t, y);
    difference(x, y);
    mul_diff(x, y, t);
    lemma_cut_abs_mul(x.sub(y), t);
}

proof fn hyperbolic_error(x: Cut, y: Cut)
    requires
        x.wf(),
        y.wf(),
    ensures
        hyperbolic(x).sub(hyperbolic(y)).abs().le(x.sub(y).abs()),
{
    let o = Cut::point(1real);
    let t = Cut::point(2real);
    let a = inverse(double(x));
    let b = inverse(double(y));
    cuts::lemma_point(1real);
    cuts::lemma_point(2real);
    double_error(x, y);
    inverse_bounds(double(x));
    inverse_bounds(double(y));
    inverse_slope(double(x), double(y));
    double_error(a, b);
    difference(double(a), double(b));
    common_minus(o, double(a), double(b));
    difference(a, b);
    difference(x, y);
    let d = a.sub(b).abs();
    lemma_mul_points(2real, 2real);
    lemma_mul(d, t);
    lemma_mul_assoc(d, t, t);
    lemma_mul_order(d.mul(t), x.sub(y).abs(), t);
}

pub(crate) fn abs_real_tanh(a: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) ==> abs_real_sound(
                out->Some_0,
                eval_unary(UnaryOp::Tanh, vc),
                eval_unary(UnaryOp::Tanh, vi),
            ),
{
    let o = core_dy_one();
    let lo = opposite(o)?;
    let r = AbsReal {
        env: make_flat_env(lo, o, o, a.env.max_abs_err),
        conc_mag_hi: o,
        exact_zero_err: a.exact_zero_err,
    };
    proof {
        lemma_dy_one_real();
        assert forall|vc: Value, vi: Value| abs_real_sound(a, vc, vi) implies abs_real_sound(
            r,
            eval_unary(UnaryOp::Tanh, vc),
            eval_unary(UnaryOp::Tanh, vi),
        ) by {
            let x = (Quantity::read(vc)->Some_0).x;
            let y = (Quantity::read(vi)->Some_0).x;
            hyperbolic_bounds(x);
            hyperbolic_bounds(y);
            hyperbolic_error(x, y);
            exact_result(r, hyperbolic(x), hyperbolic(y));
        }
    }
    Some(r)
}

} // verus!
