//! Sigmoid on the full real line with its global quarter-slope bound.
use super::directed::*;
use super::lemmas::*;
use super::logistic::*;
use super::logistic_slope::*;
use super::order::*;
use super::unary::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::limits;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::opspec::value as values;
use crate::numerics::*;
use verimath_model::analysis::*;
use verimath_model::number::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(super) fn quarter(e: CoreDy) -> (out: Option<CoreDy>)
    ensures
        out is Some ==> 0real <= real_dy(e) && real_dy(e) / 4real <= real_dy(out->Some_0),
{
    let four = CoreDy { m: 4, e: 0 };
    let r = div_up(e, four)?;
    proof {
        values::lemma_dy_scale(four);
        vstd::arithmetic::power2::lemma2_to64();
        assert(two(0) == 1real);
        assert(four.m as real == 4real);
        assert(real_dy(four) == four.m as real * two(0));
        assert(real_dy(four) == 4real) by (nonlinear_arith)
            requires
                real_dy(four) == 4real * two(0),
                two(0) == 1real,
        ;

    }
    Some(r)
}

pub(super) proof fn sigmoid_error(x: Cut, y: Cut, e: real)
    requires
        x.wf(),
        y.wf(),
        x.sub(y).abs().le(Cut::point(e)),
    ensures
        inverse(x.neg()).sub(inverse(y.neg())).abs().le(Cut::point(e / 4real)),
{
    let f = Cut::point(4real);
    cuts::lemma_point(4real);
    lemma_neg(x);
    lemma_neg(y);
    lemma_add(x.neg(), y);
    difference(x, y);
    inverse_slope(x.neg(), y.neg());
    inverse_bounds(x.neg());
    inverse_bounds(y.neg());
    let c = inverse(x.neg());
    let i = inverse(y.neg());
    difference(c, i);
    let d = c.sub(i).abs();
    lemma_mul(d, f);
    divide_bound(d, f, 4real, e);
}

pub(crate) fn abs_real_sigmoid(a: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) ==> abs_real_sound(
                out->Some_0,
                eval_unary(UnaryOp::Sigmoid, vc),
                eval_unary(UnaryOp::Sigmoid, vi),
            ),
{
    let e = a.env.max_abs_err;
    let err = quarter(e)?;
    let z = core_dy_zero();
    let o = core_dy_one();
    let r = AbsReal {
        env: make_flat_env(z, o, o, err),
        conc_mag_hi: o,
        exact_zero_err: a.exact_zero_err,
    };
    proof {
        lemma_dy_zero_real();
        lemma_dy_one_real();
        limits::lemma_point_order(real_dy(e) / 4real, real_dy(err));
        assert forall|vc: Value, vi: Value| abs_real_sound(a, vc, vi) implies abs_real_sound(
            r,
            eval_unary(UnaryOp::Sigmoid, vc),
            eval_unary(UnaryOp::Sigmoid, vi),
        ) by {
            let x = (Quantity::read(vc)->Some_0).x;
            let y = (Quantity::read(vi)->Some_0).x;
            lemma_neg(x);
            lemma_neg(y);
            inverse_bounds(x.neg());
            inverse_bounds(y.neg());
            sigmoid_error(x, y, real_dy(e));
            exact_result(r, inverse(x.neg()), inverse(y.neg()));
        }
    }
    Some(r)
}

} // verus!
