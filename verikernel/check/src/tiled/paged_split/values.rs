//! Arithmetic rules for mathematical DAG nodes. In addition to the real
//! result, preserve the evaluator's cancellation-free magnitude.
use super::distance::*;
use super::estimate::*;
use verimath_check::model_proofs::analysis::exponential::*;
use verimath_check::model_proofs::opspec::{agreement, quantity};
use verimath_model::opspec::expr::weighted::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::{quantity::Quantity, *};
use verimath_model::opspec::{BinaryOp, UnaryOp};
use vstd::prelude::*;

verus! {

/// Magnitude reported by the expression evaluator, including cancellation.
pub open spec fn magnitude(v: Value) -> Cut {
    Quantity::read(v)->Some_0.mag
}

pub proof fn real_value(x: real)
    ensures
        denotes(Value::Real(exact(x)), pt(x)),
{
    lemma_point(x);
    lemma_point(abs(x));
    lemma_abs_point(x);
}

pub proof fn exp(v: Value, x: Cut)
    requires
        denotes(v, x),
    ensures
        denotes(eval_unary(UnaryOp::Exp, v), x.exp()),
        magnitude(eval_unary(UnaryOp::Exp, v)) == x.exp(),
        x.exp().nonnegative(),
{
    lemma_exp(x);
    lemma_abs(x.exp());
    quantity::lemma_value(Quantity::exact(x.exp()));
}

pub proof fn max_value(l: Value, r: Value, x: Cut, y: Cut)
    requires
        denotes(l, x),
        denotes(r, y),
    ensures
        denotes(eval_binary(BinaryOp::Max, l, r), greater(x, y)),
{
    agreement::lemma_binary(BinaryOp::Max, l, r);
    maximum(x, y);
}

proof fn magnitudes(a: Quantity, b: Quantity)
    requires
        a.valid(),
        b.valid(),
    ensures
        (Quantity { x: a.x.add(b.x), mag: a.mag.add(b.mag) }).valid(),
{
    let x = a.x;
    let y = b.x;
    signs(x);
    signs(y);
    lemma_add(x, y);
    lemma_abs(x.add(y));
    lemma_neg_add(x, y);
    let u = if x.add(y).nonnegative() {
        x
    } else {
        x.neg()
    };
    let v = if x.add(y).nonnegative() {
        y
    } else {
        y.neg()
    };
    lemma_add_order(u, a.mag, v);
    lemma_add(a.mag, v);
    lemma_add_order(v, b.mag, a.mag);
    lemma_add(a.mag, b.mag);
}

pub proof fn sum(l: Value, r: Value, x: Cut, y: Cut)
    requires
        denotes(l, x),
        denotes(r, y),
    ensures
        denotes(eval_binary(BinaryOp::Add, l, r), x.add(y)),
        magnitude(eval_binary(BinaryOp::Add, l, r)) == magnitude(l).add(magnitude(r)),
{
    let a = Quantity::read(l)->Some_0;
    let b = Quantity::read(r)->Some_0;
    magnitudes(a, b);
    agreement::lemma_binary(BinaryOp::Add, l, r);
    quantity::lemma_value(Quantity { x: x.add(y), mag: a.mag.add(b.mag) });
}

pub proof fn difference(l: Value, r: Value, x: Cut, y: Cut)
    requires
        denotes(l, x),
        denotes(r, y),
    ensures
        denotes(eval_binary(BinaryOp::Sub, l, r), x.sub(y)),
{
    let a = Quantity::read(l)->Some_0;
    let b = Quantity::read(r)->Some_0;
    lemma_abs(y);
    lemma_neg(y);
    magnitudes(a, Quantity { x: y.neg(), mag: b.mag });
    agreement::lemma_binary(BinaryOp::Sub, l, r);
    quantity::lemma_value(Quantity { x: x.sub(y), mag: a.mag.add(b.mag) });
}

pub proof fn multiply(l: Value, r: Value, x: Cut, y: Cut)
    requires
        denotes(l, x),
        denotes(r, y),
    ensures
        denotes(eval_binary(BinaryOp::Mul, l, r), x.mul(y)),
        magnitude(eval_binary(BinaryOp::Mul, l, r)) == magnitude(l).mul(magnitude(r)),
{
    let a = Quantity::read(l)->Some_0.mag;
    let b = Quantity::read(r)->Some_0.mag;
    lemma_abs(x);
    lemma_abs(y);
    product_abs(x, y);
    assert(a.nonnegative());
    lemma_mul_order(x.abs(), a, y.abs());
    lemma_mul_order(y.abs(), b, a);
    lemma_mul(a, y.abs());
    lemma_mul(a, b);
    agreement::lemma_binary(BinaryOp::Mul, l, r);
    quantity::lemma_value(Quantity { x: x.mul(y), mag: a.mul(b) });
}

pub proof fn divide(l: Value, r: Value, x: Cut, y: Cut)
    requires
        denotes(l, x),
        denotes(r, y),
        y.above(0real),
    ensures
        denotes(eval_binary(BinaryOp::Div, l, r), x.div(y)),
        magnitude(l).le(y) ==> magnitude(eval_binary(BinaryOp::Div, l, r)).le(pt(1real)),
{
    let mag = Quantity::read(l)->Some_0.mag;
    assert(!pt(0real).above(0real));
    lemma_div(x, y);
    lemma_div_bound(x, y, mag);
    agreement::lemma_binary(BinaryOp::Div, l, r);
    quantity::lemma_value(Quantity { x: x.div(y), mag: mag.div(y.abs()) });
    lemma_abs(y);
    lemma_div(mag, y);
    lemma_point(1real);
    lemma_mul_one(y);
    lemma_mul_order(mag.div(y), pt(1real), y);
}

} // verus!
