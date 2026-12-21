//! Evaluate the original x / (exp(-x) + 1) reference. The exact
//! denominator or quotient can fall outside native arithmetic.
use super::activation::*;
use super::*;
use verimath_check::model_proofs::analysis::{
    addition::*, cut::*, exponential::*, limits::*, positive::*, quotient::*, ring::*,
};

use quantity::Quantity;
use verimath_check::model_proofs::opspec::quantity::*;

verus! {

pub open spec fn quotient(x: real) -> Quantity {
    let m = mass(Cut::point(-x).exp());
    Quantity { x: silu(x), mag: Cut::point(abs(x)).div(m) }
}

pub open spec fn gated(x: real, v: real) -> Quantity {
    completed::scaled(quotient(x), exact(v))
}

proof fn add_one(e: Cut)
    requires
        e.wf(),
        e.nonnegative(),
    ensures
        value_add(Quantity::exact(e).value(), Value::Real(exact(1real))) == Quantity::exact(
            mass(e),
        ).value(),
{
    hide(Cut::wf);
    hide(Cut::le);
    let one = Cut::point(1real);
    let q = Quantity::exact(e);
    denominator(e);
    lemma_value(q);
    if let Value::Real(n) = q.value() {
        assert(e == Cut::point(n.x) && e == Cut::point(n.mag));
        lemma_point_order(n.x, n.mag);
        lemma_add_points(n.x, 1real);
        lemma_points(n.x + 1real, n.x + 1real);
    }
}

proof fn divide(x: real)
    ensures
        quotient(x).valid(),
        eval_binary(
            BinaryOp::Div,
            Value::Real(exact(x)),
            Quantity::exact(mass(Cut::point(-x).exp())).value(),
        ) == quotient(x).value(),
{
    hide(Cut::wf);
    hide(Cut::le);
    let a = Cut::point(x);
    lemma_point(x);
    lemma_point(-x);
    lemma_exp(Cut::point(-x));
    let e = Cut::point(-x).exp();
    denominator(e);
    let m = mass(e);
    let q = Quantity::exact(m);
    lemma_abs_point(x);
    lemma_abs(a);
    lemma_order(a.abs(), a.abs());
    lemma_div(a, m);
    lemma_div_bound(a, m, a.abs());
    lemma_value(q);
    if let Value::Real(n) = q.value() {
        assert(m == Cut::point(n.x));
        assert(n.x > 0real);
        lemma_div_points(x, n.x);
        lemma_div_points(abs(x), n.x);
        lemma_points(x / n.x, abs(x) / n.x);
    }
}

proof fn valid(q: Quantity, t: real)
    requires
        q.valid(),
    ensures
        completed::scaled(q, exact(t)).valid(),
{
    hide(Cut::wf);
    hide(Cut::le);
    let x = q.x;
    let a = Cut::point(t);
    let b = Cut::point(abs(t));
    lemma_point(t);
    lemma_point(abs(t));
    lemma_point_order(0real, abs(t));
    lemma_mul(x, a);
    lemma_mul(q.mag, b);
    lemma_abs(x);
    lemma_mul_order(x.abs(), q.mag, b);
    if x.nonnegative() {
        interval::multiple(x, t);
    } else {
        interval::multiple(x.abs(), t);
        lemma_mul_neg(x, a);
        lemma_abs(x.mul(a));
    }
}

pub proof fn result(x: real, v: real)
    ensures
        gated(x, v).valid(),
        ({
            let left = Value::Real(exact(x));
            let e = eval_unary(UnaryOp::Exp, eval_unary(UnaryOp::Neg, left));
            let d = value_add(e, Value::Real(exact(1real)));
            let g = eval_binary(BinaryOp::Div, left, d);
            value_mul(g, Value::Real(exact(v))) == gated(x, v).value()
        }),
{
    hide(Cut::wf);
    hide(Cut::le);
    lemma_point(-x);
    lemma_exp(Cut::point(-x));
    add_one(Cut::point(-x).exp());
    divide(x);
    valid(quotient(x), v);
    completed::times(quotient(x), exact(v));
}

} // verus!
