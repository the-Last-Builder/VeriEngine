//! SiLU is x times sigmoid(x). Its product error uses the ideal input magnitude.
use super::super::witness::*;
use super::directed::*;
use super::lemmas::*;
use super::logistic::*;
use super::ops::*;
use super::order::*;
use super::sigmoid::*;
use super::unary::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::limits;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::numerics::*;
use verimath_model::analysis::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

spec fn gate(x: Cut) -> Cut {
    x.mul(inverse(x.neg()))
}

proof fn gate_bounds(x: Cut)
    requires
        x.wf(),
    ensures
        gate(x) == x.div(denom(x.neg())),
        gate(x).wf(),
        gate(x).abs().le(x.abs()),
        inverse(x.neg()).abs().le(Cut::point(1real)),
        inverse(x.neg()).wf(),
        x.nonnegative() ==> gate(x).nonnegative() && gate(x).le(x),
        !x.nonnegative() ==> x.le(gate(x)) && gate(x).le(Cut::point(0real)),
{
    let z = Cut::point(0real);
    let o = Cut::point(1real);
    let h = inverse(x.neg());
    cuts::lemma_point(0real);
    cuts::lemma_point(1real);
    lemma_neg(x);
    inverse_bounds(x.neg());
    scale_inverse(x.neg(), x);
    lemma_abs(x);
    lemma_mul(x, h);
    lemma_cut_abs_mul(x, h);
    lemma_mul_order(h, o, x.abs());
    lemma_mul(h, x.abs());
    lemma_mul_one(x.abs());
    lemma_mul_zero(h);
    lemma_mul_order(x, z, h);
    cuts::lemma_order(x, z);
    if !x.nonnegative() {
        lemma_neg(gate(x));
        common_minus(z, gate(x), x);
        lemma_add(z, x.neg());
        lemma_add(z, gate(x).neg());
        lemma_add_zero(x.neg());
        lemma_add_zero(gate(x).neg());
        cuts::lemma_order(gate(x), z);
        if gate(x).nonnegative() {
            assert(gate(x) == z);
        }
    }
}

pub(crate) fn abs_real_silu(a: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|vc: Value, vi: Value|
            abs_real_sound(a, vc, vi) ==> abs_real_sound(
                out->Some_0,
                eval_unary(UnaryOp::Silu, vc),
                eval_unary(UnaryOp::Silu, vi),
            ),
{
    let e = a.env.max_abs_err;
    let h = quarter(e)?;
    let m = dy_range_abs_max(a.env.ideal_lo, a.env.ideal_hi)?;
    let err = add_up(e, mul_up(m, h)?)?;
    let lo = minimum(a.env.ideal_lo, core_dy_zero());
    let hi = maximum(a.env.ideal_hi, core_dy_zero());
    let r = AbsReal {
        env: make_flat_env(lo, hi, m, err),
        conc_mag_hi: a.conc_mag_hi,
        exact_zero_err: a.exact_zero_err,
    };
    proof {
        let l = real_dy(a.env.ideal_lo);
        let u = real_dy(a.env.ideal_hi);
        let b = real_dy(m);
        let t = real_dy(e);
        let q = real_dy(h);
        lemma_dy_zero_real();
        lemma_abs_max_ge_bounds(a.env.ideal_lo, a.env.ideal_hi, m);
        limits::lemma_point_order(t / 4real, q);
        assert(q >= 0real) by (nonlinear_arith)
            requires
                t >= 0real,
                t / 4real <= q,
        ;
        limits::lemma_point_order(real_dy(lo), 0real);
        limits::lemma_point_order(real_dy(lo), l);
        limits::lemma_point_order(u, real_dy(hi));
        limits::lemma_point_order(0real, real_dy(hi));
        assert forall|vc: Value, vi: Value| abs_real_sound(a, vc, vi) implies abs_real_sound(
            r,
            eval_unary(UnaryOp::Silu, vc),
            eval_unary(UnaryOp::Silu, vi),
        ) by {
            let x = (Quantity::read(vc)->Some_0).x;
            let y = (Quantity::read(vi)->Some_0).x;
            gate_bounds(x);
            gate_bounds(y);
            lemma_cut_in_range_iff(y, l, u);
            lemma_cut_abs_le_from_bounds(y, l, u, b);
            sigmoid_error(x, y, t);
            lemma_cut_mul_err(
                x,
                y,
                inverse(x.neg()),
                inverse(y.neg()),
                t,
                q,
                1real,
                b,
                real_dy(err),
            );
            exact_result(r, gate(x), gate(y));
        }
    }
    Some(r)
}

} // verus!
