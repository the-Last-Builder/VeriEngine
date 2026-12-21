//! Proof laws for `Quantity` binary/unary agreement, tolerance policies, and encodings.
use crate::model_proofs::analysis::cut as analysis;
use crate::model_proofs::analysis::{addition, exponential, limits, quotient, ring, root};
use crate::model_proofs::opspec::quantity as quantity_proofs;
use crate::model_proofs::rounding::codes;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::quantity::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_binary(op: BinaryOp, l: Value, r: Value)
    requires
        Quantity::read(l) is Some,
        Quantity::read(r) is Some,
    ensures
        eval_binary(op, l, r) == binary(op, l, r),
{
    if let (Value::Real(a), Value::Real(b)) = (l, r) {
        limits::lemma_point_order(a.x, b.x);
        limits::lemma_point_order(b.x, a.x);
        match op {
            BinaryOp::Add | BinaryOp::Sub => {
                addition::lemma_add_points(a.mag, b.mag);
                addition::lemma_add_points(a.x, b.x);
                addition::lemma_add_points(b.x, 0real);
                addition::lemma_add_points(a.x, -b.x);
                quantity_proofs::lemma_points(a.x + b.x, a.mag + b.mag);
                quantity_proofs::lemma_points(a.x - b.x, a.mag + b.mag);
            },
            BinaryOp::Mul => {
                ring::lemma_mul_points(a.x, b.x);
                ring::lemma_mul_points(a.mag, b.mag);
                quantity_proofs::lemma_points(a.x * b.x, a.mag * b.mag);
            },
            BinaryOp::Div => {
                limits::lemma_point_order(b.x, 0real);
                if b.x != 0real {
                    quotient::lemma_abs_point(b.x);
                    quotient::lemma_div_points(a.x, b.x);
                    quotient::lemma_div_points(a.mag, abs(b.x));
                    quantity_proofs::lemma_points(a.x / b.x, a.mag / abs(b.x));
                }
            },
            _ => {},
        }
    }
}

pub proof fn lemma_policy(p: &TolerancePolicy, n: Number, observed: real)
    ensures
        (Quantity { x: Cut::point(n.x), mag: Cut::point(n.mag) }).within(p, observed)
            == tolerance_holds(p, observed, n),
{
    if let TolerancePolicy::Bounded { abs_tol, rel_tol, scale } = p {
        let s = if *scale is Magnitude {
            n.mag
        } else {
            abs(n.x)
        };
        let a = real_dy(*abs_tol);
        let b = real_dy(*rel_tol);
        quotient::lemma_abs_point(n.x);
        addition::lemma_add_points(n.x, 0real);
        addition::lemma_add_points(observed, -n.x);
        quotient::lemma_abs_point(observed - n.x);
        ring::lemma_mul_points(b, s);
        addition::lemma_add_points(a, b * s);
        limits::lemma_point_order(abs(observed - n.x), a + b * s);
    }
}

pub proof fn lemma_encoding(t: Storage, n: Number)
    requires
        n.valid,
        abs(n.x) <= n.mag,
    ensures
        ({
            let v = Value::Completed(Quantity { x: Cut::point(n.x), mag: Cut::point(n.mag) });
            let point = Value::Real(n);
            &&& value_cast(t, v) == value_cast(t, point)
            &&& value_quantize(t, v) == value_quantize(t, point)
            &&& reference_bits_defined(t, v) == reference_bits_defined(t, point)
            &&& reference_bits(t, v) == reference_bits(t, point)
            &&& reference_finite_storable(t, v) == reference_finite_storable(t, point)
        }),
{
    codes::lemma_nearest_point(t, n.x);
    analysis::lemma_point(n.mag);
    quotient::lemma_abs_point(n.x);
    limits::lemma_point_order(abs(n.x), n.mag);
    if t.nearest_ok(n.x) {
        let y = t.decode(t.nearest(n.x));
        quotient::lemma_abs_point(y);
        limits::lemma_point_order(n.mag, abs(y));
        quantity_proofs::lemma_points(y, max(n.mag, abs(y)));
    }
}

/// The scale and score need not be points. In particular neither proof
/// gets existence of sqrt(128) or its exponential from formula_defined.
pub proof fn lemma_scaled_weight(score: real, width: real)
    requires
        width > 0real,
    ensures
        ({
            let d = eval_unary(UnaryOp::Sqrt, Value::Real(exact(width)));
            let scaled = eval_binary(BinaryOp::Div, Value::Real(exact(score)), d);
            let w = eval_unary(UnaryOp::Exp, scaled);
            let y = Cut::point(score).div(Cut::point(width).sqrt()).exp();
            &&& value_valid(d) && value_valid(scaled) && value_valid(w)
            &&& Quantity::read(w) == Some(Quantity::exact(y))
            &&& y.above(0real)
            &&& agrees(w, Some(y))
            &&& !agrees(w, Some(Cut::point(0real)))
            &&& !agrees(w, None)
        }),
{
    let x = Cut::point(score);
    let m = Cut::point(abs(score));
    let t = Cut::point(width);
    let r = t.sqrt();
    analysis::lemma_point(score);
    analysis::lemma_point(abs(score));
    analysis::lemma_point(width);
    analysis::lemma_point(0real);
    limits::lemma_point_order(0real, width);
    root::lemma_sqrt(t);
    root::lemma_square_order(r, 0real);
    assert(r.above(0real));
    assert(r != Cut::point(0real));
    let d = eval_unary(UnaryOp::Sqrt, Value::Real(exact(width)));
    quantity_proofs::lemma_value(Quantity { x: r, mag: r });
    assert(Quantity::read(d) == Some(Quantity { x: r, mag: r }));
    quotient::lemma_abs_point(score);
    quotient::lemma_div(x, r);
    quotient::lemma_div_bound(x, r, m);
    lemma_binary(BinaryOp::Div, Value::Real(exact(score)), d);
    let ratio = Quantity { x: x.div(r), mag: m.div(r.abs()) };
    quantity_proofs::lemma_value(ratio);
    assert(ratio.valid());
    let y = ratio.x.exp();
    exponential::lemma_exp(ratio.x);
    quotient::lemma_abs(y);
    quantity_proofs::lemma_value(Quantity::exact(y));
}

} // verus!
