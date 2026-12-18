//! References are pairs of ordinals, not recursively inlined formulas. No
//! sorting, scope checking, or validation of projections occurs on the wire.
use super::numbers::*;
use super::tags::*;
use crate::wire::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

#[verifier::opaque]
pub open spec fn value_id(v: ValueId, t: Seq<u8>) -> Seq<u8> {
    word(v.node, word(v.output, t))
}

pub(super) fn put_value_id(out: &mut Vec<u8>, v: ValueId, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, value_id(v, t), t, true, r.is_ok()),
{
    proof {
        reveal(value_id);
    }
    put_word(out, v.node, Ghost(word(v.output, t)))?;
    put_word(out, v.output, Ghost(t))
}

pub(super) fn get_value_id(s: &[u8]) -> (r: Result<(ValueId, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == value_id(r->Ok_0.0, r->Ok_0.1@),
        forall|v: ValueId, t: Seq<u8>| s@ == #[trigger] value_id(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(value_id);
    }
    let (node, s) = get_word(s)?;
    let (output, s) = get_word(s)?;
    Ok((ValueId { node, output }, s))
}

pub open spec fn output_def(v: OutputDef, t: Seq<u8>) -> Seq<u8> {
    word(v.target, value_id(v.body, t))
}

pub(super) fn put_output_def(out: &mut Vec<u8>, v: &OutputDef, Ghost(t): Ghost<Seq<u8>>) -> (r:
    Result<(), WireError>)
    ensures
        written(old(out)@, final(out)@, output_def(*v, t), t, true, r.is_ok()),
{
    put_word(out, v.target, Ghost(value_id(v.body, t)))?;
    put_value_id(out, v.body, Ghost(t))
}

pub(super) fn get_output_def(s: &[u8]) -> (r: Result<(OutputDef, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == output_def(r->Ok_0.0, r->Ok_0.1@),
        forall|v: OutputDef, t: Seq<u8>| s@ == #[trigger] output_def(v, t) ==> decoded(r, v, t),
{
    let (target, s) = get_word(s)?;
    let (body, s) = get_value_id(s)?;
    Ok((OutputDef { target, body }, s))
}

#[verifier::opaque]
pub open spec fn node(v: Expr, t: Seq<u8>) -> Seq<u8> {
    match v {
        Expr::BoolLit { bool_val } => tag(0, flag(bool_val, t)),
        Expr::IntLit { int_val } => tag(1, signed(int_val, t)),
        Expr::RealLit { real_val } => tag(2, dyadic(real_val, t)),
        Expr::Dim { id } => tag(3, word(id, t)),
        Expr::Scalar { id } => tag(4, word(id, t)),
        Expr::Coord { axis } => tag(5, word(axis, t)),
        Expr::Local { depth } => tag(6, word(depth, t)),
        Expr::Read { buf, index } => tag(7, word(buf, value_id(index, t))),
        Expr::Length { buf, axis } => tag(8, word(buf, word(axis, t))),
        Expr::If { cond, then_expr, else_expr } => tag(
            9,
            value_id(cond, value_id(then_expr, value_id(else_expr, t))),
        ),
        Expr::Unary { unary_op, arg } => tag(10, unary(unary_op, value_id(arg, t))),
        Expr::Binary { binary_op, lhs, rhs } => tag(
            11,
            binary(binary_op, value_id(lhs, value_id(rhs, t))),
        ),
        Expr::Cast { to, arg } => tag(12, storage(to, value_id(arg, t))),
        Expr::Quantize { to, arg } => tag(13, storage(to, value_id(arg, t))),
        Expr::Decode { from, bits } => tag(14, storage(from, value_id(bits, t))),
        Expr::Reduce { kind, lo, hi, body } => tag(
            15,
            reduction(kind, value_id(lo, value_id(hi, value_id(body, t)))),
        ),
        Expr::Fold { init, lo, hi, step } => tag(
            16,
            value_id(init, value_id(lo, value_id(hi, value_id(step, t)))),
        ),
        Expr::Let { value, body } => tag(17, value_id(value, value_id(body, t))),
        Expr::At { value, extent, index } => tag(
            18,
            value_id(value, wide(extent, value_id(index, t))),
        ),
    }
}

pub(super) fn put_node(out: &mut Vec<u8>, v: &Expr, Ghost(t): Ghost<Seq<u8>>) -> (r: Result<
    (),
    WireError,
>)
    ensures
        written(old(out)@, final(out)@, node(*v, t), t, true, r.is_ok()),
{
    proof {
        reveal(node);
    }
    match *v {
        Expr::BoolLit { bool_val } => {
            put_tag(out, 0, Ghost(flag(bool_val, t)))?;
            put_flag(out, bool_val, Ghost(t))
        },
        Expr::IntLit { int_val } => {
            put_tag(out, 1, Ghost(signed(int_val, t)))?;
            put_signed(out, int_val, Ghost(t))
        },
        Expr::RealLit { real_val } => {
            put_tag(out, 2, Ghost(dyadic(real_val, t)))?;
            put_dyadic(out, real_val, Ghost(t))
        },
        Expr::Dim { id } => {
            put_tag(out, 3, Ghost(word(id, t)))?;
            put_word(out, id, Ghost(t))
        },
        Expr::Scalar { id } => {
            put_tag(out, 4, Ghost(word(id, t)))?;
            put_word(out, id, Ghost(t))
        },
        Expr::Coord { axis } => {
            put_tag(out, 5, Ghost(word(axis, t)))?;
            put_word(out, axis, Ghost(t))
        },
        Expr::Local { depth } => {
            put_tag(out, 6, Ghost(word(depth, t)))?;
            put_word(out, depth, Ghost(t))
        },
        Expr::Read { buf, index } => {
            put_tag(out, 7, Ghost(word(buf, value_id(index, t))))?;
            put_word(out, buf, Ghost(value_id(index, t)))?;
            put_value_id(out, index, Ghost(t))
        },
        Expr::Length { buf, axis } => {
            put_tag(out, 8, Ghost(word(buf, word(axis, t))))?;
            put_word(out, buf, Ghost(word(axis, t)))?;
            put_word(out, axis, Ghost(t))
        },
        Expr::If { cond, then_expr, else_expr } => {
            let ghost branch = value_id(then_expr, value_id(else_expr, t));
            put_tag(out, 9, Ghost(value_id(cond, branch)))?;
            put_value_id(out, cond, Ghost(branch))?;
            put_value_id(out, then_expr, Ghost(value_id(else_expr, t)))?;
            put_value_id(out, else_expr, Ghost(t))
        },
        Expr::Unary { unary_op, arg } => {
            put_tag(out, 10, Ghost(unary(unary_op, value_id(arg, t))))?;
            put_unary(out, unary_op, Ghost(value_id(arg, t)))?;
            put_value_id(out, arg, Ghost(t))
        },
        Expr::Binary { binary_op, lhs, rhs } => {
            let ghost args = value_id(lhs, value_id(rhs, t));
            put_tag(out, 11, Ghost(binary(binary_op, args)))?;
            put_binary(out, binary_op, Ghost(args))?;
            put_value_id(out, lhs, Ghost(value_id(rhs, t)))?;
            put_value_id(out, rhs, Ghost(t))
        },
        Expr::Cast { to, arg } => {
            put_tag(out, 12, Ghost(storage(to, value_id(arg, t))))?;
            put_storage(out, to, Ghost(value_id(arg, t)))?;
            put_value_id(out, arg, Ghost(t))
        },
        Expr::Quantize { to, arg } => {
            put_tag(out, 13, Ghost(storage(to, value_id(arg, t))))?;
            put_storage(out, to, Ghost(value_id(arg, t)))?;
            put_value_id(out, arg, Ghost(t))
        },
        Expr::Decode { from, bits } => {
            put_tag(out, 14, Ghost(storage(from, value_id(bits, t))))?;
            put_storage(out, from, Ghost(value_id(bits, t)))?;
            put_value_id(out, bits, Ghost(t))
        },
        Expr::Reduce { kind, lo, hi, body } => {
            let ghost range = value_id(lo, value_id(hi, value_id(body, t)));
            put_tag(out, 15, Ghost(reduction(kind, range)))?;
            put_reduction(out, kind, Ghost(range))?;
            put_value_id(out, lo, Ghost(value_id(hi, value_id(body, t))))?;
            put_value_id(out, hi, Ghost(value_id(body, t)))?;
            put_value_id(out, body, Ghost(t))
        },
        Expr::Fold { init, lo, hi, step } => {
            let ghost range = value_id(lo, value_id(hi, value_id(step, t)));
            put_tag(out, 16, Ghost(value_id(init, range)))?;
            put_value_id(out, init, Ghost(range))?;
            put_value_id(out, lo, Ghost(value_id(hi, value_id(step, t))))?;
            put_value_id(out, hi, Ghost(value_id(step, t)))?;
            put_value_id(out, step, Ghost(t))
        },
        Expr::Let { value, body } => {
            put_tag(out, 17, Ghost(value_id(value, value_id(body, t))))?;
            put_value_id(out, value, Ghost(value_id(body, t)))?;
            put_value_id(out, body, Ghost(t))
        },
        Expr::At { value, extent, index } => {
            let ghost rest = wide(extent, value_id(index, t));
            put_tag(out, 18, Ghost(value_id(value, rest)))?;
            put_value_id(out, value, Ghost(rest))?;
            put_wide(out, extent, Ghost(value_id(index, t)))?;
            put_value_id(out, index, Ghost(t))
        },
    }
}

pub(super) fn get_node(s: &[u8]) -> (r: Result<(Expr, &[u8]), WireError>)
    ensures
        r is Ok ==> s@ == node(r->Ok_0.0, r->Ok_0.1@),
        forall|v: Expr, t: Seq<u8>| s@ == #[trigger] node(v, t) ==> decoded(r, v, t),
{
    proof {
        reveal(node);
    }
    let (b, s) = get_tag(s)?;
    match b {
        0 => {
            let (bool_val, s) = get_flag(s)?;
            Ok((Expr::BoolLit { bool_val }, s))
        },
        1 => {
            let (int_val, s) = get_signed(s)?;
            Ok((Expr::IntLit { int_val }, s))
        },
        2 => {
            let (real_val, s) = get_dyadic(s)?;
            Ok((Expr::RealLit { real_val }, s))
        },
        3 => {
            let (id, s) = get_word(s)?;
            Ok((Expr::Dim { id }, s))
        },
        4 => {
            let (id, s) = get_word(s)?;
            Ok((Expr::Scalar { id }, s))
        },
        5 => {
            let (axis, s) = get_word(s)?;
            Ok((Expr::Coord { axis }, s))
        },
        6 => {
            let (depth, s) = get_word(s)?;
            Ok((Expr::Local { depth }, s))
        },
        7 => {
            let (buf, s) = get_word(s)?;
            let (index, s) = get_value_id(s)?;
            Ok((Expr::Read { buf, index }, s))
        },
        8 => {
            let (buf, s) = get_word(s)?;
            let (axis, s) = get_word(s)?;
            Ok((Expr::Length { buf, axis }, s))
        },
        9 => {
            let (cond, s) = get_value_id(s)?;
            let (then_expr, s) = get_value_id(s)?;
            let (else_expr, s) = get_value_id(s)?;
            Ok((Expr::If { cond, then_expr, else_expr }, s))
        },
        10 => {
            let (unary_op, s) = get_unary(s)?;
            let (arg, s) = get_value_id(s)?;
            Ok((Expr::Unary { unary_op, arg }, s))
        },
        11 => {
            let (binary_op, s) = get_binary(s)?;
            let (lhs, s) = get_value_id(s)?;
            let (rhs, s) = get_value_id(s)?;
            Ok((Expr::Binary { binary_op, lhs, rhs }, s))
        },
        12 => {
            let (to, s) = get_storage(s)?;
            let (arg, s) = get_value_id(s)?;
            Ok((Expr::Cast { to, arg }, s))
        },
        13 => {
            let (to, s) = get_storage(s)?;
            let (arg, s) = get_value_id(s)?;
            Ok((Expr::Quantize { to, arg }, s))
        },
        14 => {
            let (from, s) = get_storage(s)?;
            let (bits, s) = get_value_id(s)?;
            Ok((Expr::Decode { from, bits }, s))
        },
        15 => {
            let (kind, s) = get_reduction(s)?;
            let (lo, s) = get_value_id(s)?;
            let (hi, s) = get_value_id(s)?;
            let (body, s) = get_value_id(s)?;
            Ok((Expr::Reduce { kind, lo, hi, body }, s))
        },
        16 => {
            let (init, s) = get_value_id(s)?;
            let (lo, s) = get_value_id(s)?;
            let (hi, s) = get_value_id(s)?;
            let (step, s) = get_value_id(s)?;
            Ok((Expr::Fold { init, lo, hi, step }, s))
        },
        17 => {
            let (value, s) = get_value_id(s)?;
            let (body, s) = get_value_id(s)?;
            Ok((Expr::Let { value, body }, s))
        },
        18 => {
            let (value, s) = get_value_id(s)?;
            let (extent, s) = get_wide(s)?;
            let (index, s) = get_value_id(s)?;
            Ok((Expr::At { value, extent, index }, s))
        },
        _ => Err(WireError::InvalidTag),
    }
}

} // verus!
