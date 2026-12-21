//! Interval arithmetic and truth tables for guards shared by the two executions.
use super::super::lemmas::*;
use super::spec::AbsBool::*;
use super::spec::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) fn boolean(b: bool) -> (out: AbsBool)
    ensures
        out == if b {
            ExactTrue
        } else {
            ExactFalse
        },
{
    if b {
        ExactTrue
    } else {
        ExactFalse
    }
}

pub(super) fn negate(b: AbsBool) -> (out: AbsBool)
    ensures
        forall|v: Value| bool_contains(b, v) ==> bool_contains(out, eval_unary(UnaryOp::Not, v)),
{
    match b {
        ExactFalse => ExactTrue,
        ExactTrue => ExactFalse,
        ExactEither => ExactEither,
    }
}

fn logical(op: BinaryOp, a: AbsBool, b: AbsBool) -> (out: Option<AbsVal>)
    ensures
        out is Some && op is And && bool_contains(a, Value::Bool(false)) ==> bool_contains(
            out->Some_0->Bool_0,
            Value::Bool(false),
        ),
        out is Some && op is Or && bool_contains(a, Value::Bool(true)) ==> bool_contains(
            out->Some_0->Bool_0,
            Value::Bool(true),
        ),
        out is Some ==> out->Some_0 is Bool && forall|x: Value, y: Value|
            bool_contains(a, x) && bool_contains(b, y) ==> bool_contains(
                out->Some_0->Bool_0,
                eval_binary(op, x, y),
            ),
{
    let c = match op {
        BinaryOp::And => match (a, b) {
            (ExactFalse, _) | (_, ExactFalse) => ExactFalse,
            (ExactTrue, ExactTrue) => ExactTrue,
            _ => ExactEither,
        },
        BinaryOp::Or => match (a, b) {
            (ExactTrue, _) | (_, ExactTrue) => ExactTrue,
            (ExactFalse, ExactFalse) => ExactFalse,
            _ => ExactEither,
        },
        BinaryOp::Eq | BinaryOp::Ne => match (a, b) {
            (ExactEither, _) | (_, ExactEither) => ExactEither,
            (ExactTrue, ExactTrue) | (ExactFalse, ExactFalse) => boolean(
                matches!(op, BinaryOp::Eq),
            ),
            _ => boolean(matches!(op, BinaryOp::Ne)),
        },
        _ => return None,
    };
    Some(AbsVal::Bool(c))
}

fn compare(op: BinaryOp, a: AbsInt, b: AbsInt) -> (out: Option<AbsVal>)
    ensures
        out is Some ==> !(op is And || op is Or) && out->Some_0 is Bool && forall|x: int, y: int|
            a.lo <= x <= a.hi && b.lo <= y <= b.hi ==> bool_contains(
                out->Some_0->Bool_0,
                eval_binary(op, Value::Int(x), Value::Int(y)),
            ),
{
    let equal = a.lo == a.hi && a.lo == b.lo && b.lo == b.hi;
    let apart = a.hi < b.lo || b.hi < a.lo;
    let (yes, no) = match op {
        BinaryOp::Eq => (equal, apart),
        BinaryOp::Ne => (apart, equal),
        BinaryOp::Lt => (a.hi < b.lo, b.hi <= a.lo),
        BinaryOp::Le => (a.hi <= b.lo, b.hi < a.lo),
        BinaryOp::Gt => (b.hi < a.lo, a.hi <= b.lo),
        BinaryOp::Ge => (b.hi <= a.lo, a.hi < b.lo),
        _ => return None,
    };
    Some(
        AbsVal::Bool(
            if yes {
                ExactTrue
            } else if no {
                ExactFalse
            } else {
                ExactEither
            },
        ),
    )
}

fn lower(x: i128, y: i128) -> (v: i128)
    ensures
        v <= x,
        v <= y,
        v == x || v == y,
{
    if x < y {
        x
    } else {
        y
    }
}

fn upper(x: i128, y: i128) -> (v: i128)
    ensures
        v >= x,
        v >= y,
        v == x || v == y,
{
    if x > y {
        x
    } else {
        y
    }
}

pub(super) fn hull(a: AbsInt, b: AbsInt) -> (r: AbsInt)
    ensures
        r.lo <= a.lo,
        r.lo <= b.lo,
        r.hi >= a.hi,
        r.hi >= b.hi,
{
    AbsInt { lo: lower(a.lo, b.lo), hi: upper(a.hi, b.hi) }
}

// Interpolate first on one axis of the rectangle and then on the other.
proof fn interpolate(a: AbsInt, x: int, y: int, r: AbsInt)
    requires
        a.lo <= x <= a.hi,
        r.lo <= (a.lo as int) * y <= r.hi,
        r.lo <= (a.hi as int) * y <= r.hi,
    ensures
        r.lo <= x * y <= r.hi,
{
    assert(r.lo <= x * y <= r.hi) by (nonlinear_arith)
        requires
            a.lo <= x <= a.hi,
            r.lo <= (a.lo as int) * y <= r.hi,
            r.lo <= (a.hi as int) * y <= r.hi,
    ;
}

fn product(a: AbsInt, b: AbsInt) -> (out: Option<AbsInt>)
    ensures
        out is Some ==> forall|x: int, y: int|
            a.lo <= x <= a.hi && b.lo <= y <= b.hi ==> out->Some_0.lo <= #[trigger] (x * y)
                <= out->Some_0.hi,
{
    let p = a.lo.checked_mul(b.lo)?;
    let q = a.lo.checked_mul(b.hi)?;
    let s = a.hi.checked_mul(b.lo)?;
    let t = a.hi.checked_mul(b.hi)?;
    let r = AbsInt { lo: lower(lower(p, q), lower(s, t)), hi: upper(upper(p, q), upper(s, t)) };
    proof {
        assert forall|x: int, y: int| a.lo <= x <= a.hi && b.lo <= y <= b.hi implies r.lo
            <= #[trigger] (x * y) <= r.hi by {
            interpolate(b, y, a.lo as int, r);
            interpolate(b, y, a.hi as int, r);
            interpolate(a, x, y, r);
        }
    }
    Some(r)
}

fn integer(op: BinaryOp, a: AbsInt, b: AbsInt) -> (out: Option<AbsVal>)
    ensures
        out is Some ==> !(op is And || op is Or) && !(out->Some_0 is Real) && forall|
            x: Value,
            y: Value,
        |
            abs_val_ideal_sound(AbsVal::Int(a), x) && abs_val_ideal_sound(AbsVal::Int(b), y)
                ==> abs_val_ideal_sound(out->Some_0, eval_binary(op, x, y)),
{
    let (lo, hi) = match op {
        BinaryOp::Add => (a.lo.checked_add(b.lo)?, a.hi.checked_add(b.hi)?),
        BinaryOp::Sub => (a.lo.checked_sub(b.hi)?, a.hi.checked_sub(b.lo)?),
        BinaryOp::Mul => {
            let r = product(a, b)?;
            (r.lo, r.hi)
        },
        BinaryOp::Min => (lower(a.lo, b.lo), lower(a.hi, b.hi)),
        BinaryOp::Max => (upper(a.lo, b.lo), upper(a.hi, b.hi)),
        BinaryOp::Mod if a.lo >= 0 && b.lo > 0 && b.lo <= b.hi => {
            proof {
                assert forall|x: int, y: int| a.lo <= x <= a.hi && b.lo <= y <= b.hi implies 0 <= x
                    - y * #[trigger] int_floor_div(x, y) < b.hi by {
                    lemma_int_floor_div(x, y);
                    lemma_mod_bound(x, y);
                }
            }
            (0, b.hi - 1)
        },
        BinaryOp::FloorDiv if a.lo >= 0 && b.lo > 0 && b.lo <= b.hi => {
            proof {
                assert forall|x: int, y: int| a.lo <= x <= a.hi && b.lo <= y <= b.hi implies (
                a.lo as int) / (b.hi as int) <= #[trigger] int_floor_div(x, y) <= (a.hi as int) / (
                b.lo as int) by {
                    lemma_int_floor_div(x, y);
                    lemma_div_is_ordered(a.lo as int, x, y);
                    lemma_div_is_ordered_by_denominator(a.lo as int, y, b.hi as int);
                    lemma_div_is_ordered(x, a.hi as int, y);
                    lemma_div_is_ordered_by_denominator(a.hi as int, b.lo as int, y);
                }
            }
            (a.lo / b.hi, a.hi / b.lo)
        },
        _ => return compare(op, a, b),
    };
    Some(AbsVal::Int(AbsInt { lo, hi }))
}

pub(super) fn discrete_pair(op: BinaryOp, a: AbsVal, b: AbsVal) -> (out: Option<AbsVal>)
    ensures
        out is Some ==> forall|x: Value, y: Value|
            abs_val_ideal_sound(a, x) && abs_val_ideal_sound(b, y) ==> abs_val_ideal_sound(
                out->Some_0,
                eval_binary(op, x, y),
            ),
        out is Some ==> forall|xc: Value, xi: Value, yc: Value, yi: Value|
            abs_val_sound(a, xc, xi) && abs_val_sound(b, yc, yi) ==> abs_val_sound(
                out->Some_0,
                eval_binary(op, xc, yc),
                eval_binary(op, xi, yi),
            ),
        out is Some && op is And && abs_val_ideal_sound(a, Value::Bool(false)) ==> abs_val_sound(
            out->Some_0,
            Value::Bool(false),
            Value::Bool(false),
        ) && abs_val_ideal_sound(out->Some_0, Value::Bool(false)),
        out is Some && op is Or && abs_val_ideal_sound(a, Value::Bool(true)) ==> abs_val_sound(
            out->Some_0,
            Value::Bool(true),
            Value::Bool(true),
        ) && abs_val_ideal_sound(out->Some_0, Value::Bool(true)),
{
    let v = match (a, b) {
        (AbsVal::Int(l), AbsVal::Int(r)) => integer(op, l, r)?,
        (AbsVal::Bool(l), AbsVal::Bool(r)) => logical(op, l, r)?,
        _ => return None,
    };
    Some(v)
}

} // verus!
