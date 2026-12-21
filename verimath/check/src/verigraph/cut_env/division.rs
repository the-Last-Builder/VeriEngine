//! Reflect both operands so the positive-divisor proof handles either sign.
use super::lemmas::*;
use super::ops::*;
use crate::model_proofs::analysis::addition::*;
use crate::model_proofs::analysis::cut as cuts;
use crate::model_proofs::analysis::positive::*;
use crate::model_proofs::analysis::quotient::*;
use crate::model_proofs::analysis::ring::*;
use crate::model_proofs::opspec::agreement;
use verimath_model::analysis::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

proof fn reflect(a: Value, b: Value)
    requires
        Quantity::read(a) is Some,
        Quantity::read(a)->Some_0.valid(),
        Quantity::read(b) is Some,
        Quantity::read(b)->Some_0.valid(),
    ensures
        eval_binary(BinaryOp::Div, a, b) == eval_binary(
            BinaryOp::Div,
            eval_unary(UnaryOp::Neg, a),
            eval_unary(UnaryOp::Neg, b),
        ),
{
    lemma_eval_unary_neg_q(a);
    lemma_eval_unary_neg_q(b);
    agreement::lemma_binary(BinaryOp::Div, a, b);
    agreement::lemma_binary(
        BinaryOp::Div,
        eval_unary(UnaryOp::Neg, a),
        eval_unary(UnaryOp::Neg, b),
    );
    let x = Quantity::read(a)->Some_0.x;
    let y = Quantity::read(b)->Some_0.x;
    let z = Cut::point(0real);
    cuts::lemma_point(0real);
    lemma_add_points(0real, 0real);
    lemma_neg(y);
    lemma_abs(y);
    if y != z {
        cuts::lemma_order(z, y);
        lemma_add_zero(y.neg());
        lemma_add(z, y.neg());
        lemma_sub_order(z, y);
        assert(y.nonnegative() != y.neg().nonnegative());
        lemma_reciprocal(y.abs());
        lemma_mul_neg(x, y.abs().reciprocal());
        reveal(Cut::div);
    }
}

pub(crate) fn abs_real_div(a: AbsReal, b: AbsReal) -> (out: Option<AbsReal>)
    ensures
        out is Some ==> forall|xc: Value, xi: Value, yc: Value, yi: Value|
            abs_real_sound(a, xc, xi) && abs_real_sound(b, yc, yi) ==> abs_real_sound(
                out->Some_0,
                eval_binary(BinaryOp::Div, xc, yc),
                eval_binary(BinaryOp::Div, xi, yi),
            ),
{
    if b.env.ideal_hi.m >= 0 {
        return abs_real_div_pos(a, b);
    }
    let r = abs_real_div_pos(abs_real_neg(a)?, abs_real_neg(b)?)?;
    proof {
        assert forall|xc: Value, xi: Value, yc: Value, yi: Value|
            abs_real_sound(a, xc, xi) && abs_real_sound(b, yc, yi) implies abs_real_sound(
            r,
            eval_binary(BinaryOp::Div, xc, yc),
            eval_binary(BinaryOp::Div, xi, yi),
        ) by {
            reflect(xc, yc);
            reflect(xi, yi);
        }
    }
    Some(r)
}

} // verus!
