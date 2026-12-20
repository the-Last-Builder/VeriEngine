//! Expression typing and independent pure evaluation over exact integers, booleans and reals.
//! Tensor input reads consume storage bit patterns through the declared storage decoder.
//!
//! Compare matching arms of `expr_sort` and `eval_expr`. The former sees a rank
//! and local sorts; the latter sees a coordinate, local values and a fixed input.
//! An integer index passes the sort check even when its value is out of bounds.
//! Evaluation reports such failures as `Value::Invalid`; `formula_defined` asks
//! whether every required evaluation succeeds, not just whether the graph is well typed.
use super::semantics::InputState;
use super::tensor::*;
use super::value::quantity::Quantity;
use super::value::*;
use super::*;
use crate::analysis::{
    addition, limits, native,
    ring::{self, quotient},
    Cut,
};

pub use super::expr_inner_product as inner_product;
pub use super::expr_weighted as weighted;

verus! {

pub open spec fn scalar_sort(dtype: Storage) -> Sort {
    if dtype.integer() {
        Sort::Int
    } else {
        Sort::Real
    }
}

pub open spec fn access_at(s: &OpSpec, id: int) -> Option<Access> {
    if 0 <= id < s.effects.access@.len() {
        Some(s.effects.access@[id])
    } else {
        None
    }
}

pub open spec fn readable_buffer(s: &OpSpec, id: int) -> bool {
    match access_at(s, id) {
        Some(Access::In) | Some(Access::InOut) => true,
        _ => false,
    }
}

pub open spec fn out_or_inout_at(s: &OpSpec, id: int) -> bool {
    match access_at(s, id) {
        Some(Access::Out) | Some(Access::InOut) => true,
        _ => false,
    }
}

pub open spec fn buffer_dtype_at(s: &OpSpec, id: int) -> Storage {
    if 0 <= id < s.domain.buffers@.len() {
        s.domain.buffers@[id].dtype
    } else {
        Storage::U8
    }
}

/// Projection zero is the only result of the scalar primitives. A backward
/// edge rules out missing operands and cycles without a visited set.
pub open spec fn before(id: ValueId, end: int) -> bool {
    id.output == 0 && id.node < end
}

pub open spec fn operands_before(op: Expr, end: int) -> bool {
    match op {
        Expr::BoolLit { .. }
        | Expr::IntLit { .. }
        | Expr::RealLit { .. }
        | Expr::Dim { .. }
        | Expr::Scalar { .. }
        | Expr::Coord { .. }
        | Expr::Local { .. }
        | Expr::Length { .. } => true,
        Expr::Read { index, .. } => before(index, end),
        Expr::At { value, index, .. } => before(value, end) && before(index, end),
        Expr::If { cond, then_expr, else_expr } => before(cond, end) && before(then_expr, end)
            && before(else_expr, end),
        Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => before(
            arg,
            end,
        ),
        Expr::Binary { lhs, rhs, .. } => before(lhs, end) && before(rhs, end),
        Expr::Decode { bits, .. } => before(bits, end),
        Expr::Reduce { lo, hi, body, .. } => before(lo, end) && before(hi, end) && before(
            body,
            end,
        ),
        Expr::Fold { init, lo, hi, step } => before(init, end) && before(lo, end) && before(hi, end)
            && before(step, end),
        Expr::Let { value, body } => before(value, end) && before(body, end),
    }
}

/// Check every stored edge, including those outside a selected branch.
pub open spec fn graph_ordered(nodes: Seq<Expr>) -> bool {
    &&& nodes.len() <= 4294967296
    &&& forall|i: int| 0 <= i < nodes.len() ==> operands_before(#[trigger] nodes[i], i)
}

/// Both typing and evaluation use this partial lookup, even for malformed
/// tables. No result of an out-of-range sequence access is observable.
pub open spec fn node_at(nodes: Seq<Expr>, id: ValueId) -> Option<Expr> {
    if before(id, nodes.len() as int) && operands_before(nodes[id.node as int], id.node as int) {
        Some(nodes[id.node as int])
    } else {
        None
    }
}

// Constraint typing starts at rank zero, output typing at the target rank.
// Neither starts with locals. A Length needs only a declared axis, whereas
// a Read also needs permission to inspect the old tensor. Both branches of
// an If must type-check, regardless of the condition's value.
/// Static type of an expression, or `None` for an unbound/invalid reference or ill-typed node.
pub open spec fn expr_sort(s: &OpSpec, rank: int, locals: Seq<Sort>, e: &ValueId) -> Option<Sort>
    decreases e.node,
{
    match node_at(s.math.nodes@, *e) {
        None => None,
        Some(op) => match op {
            Expr::BoolLit { bool_val: _ } => Some(Sort::Bool),
            Expr::IntLit { int_val: _ } => Some(Sort::Int),
            Expr::RealLit { real_val: _ } => Some(Sort::Real),
            Expr::Dim { id } => if id < s.domain.dims@.len() {
                Some(Sort::Int)
            } else {
                None
            },
            Expr::Scalar { id } => if id < s.domain.scalars@.len() {
                Some(scalar_sort(s.domain.scalars@[id as int].dtype))
            } else {
                None
            },
            Expr::Coord { axis } => if axis < rank {
                Some(Sort::Int)
            } else {
                None
            },
            Expr::Local { depth } => if depth < locals.len() {
                Some(locals[depth as int])
            } else {
                None
            },
            Expr::At { value, index, .. } => if expr_sort(s, rank, locals, &index) == Some(
                Sort::Int,
            ) {
                expr_sort(s, 1, locals, &value)
            } else {
                None
            },
            Expr::Read { buf, index } => {
                if buf < s.domain.buffers@.len() && readable_buffer(s, buf as int) && expr_sort(
                    s,
                    rank,
                    locals,
                    &index,
                ) == Some(Sort::Int) {
                    Some(scalar_sort(buffer_dtype_at(s, buf as int)))
                } else {
                    None
                }
            },
            Expr::Length { buf, axis } => {
                if buf < s.domain.buffers@.len() && axis
                    < s.domain.buffers@[buf as int].shape@.len() {
                    Some(Sort::Int)
                } else {
                    None
                }
            },
            Expr::If { cond, then_expr, else_expr } => {
                match (expr_sort(s, rank, locals, &cond), expr_sort(s, rank, locals, &then_expr)) {
                    (Some(Sort::Bool), Some(t)) => match expr_sort(s, rank, locals, &else_expr) {
                        Some(u) if t == u => Some(t),
                        _ => None,
                    },
                    _ => None,
                }
            },
            Expr::Unary { unary_op, arg } => match (unary_op, expr_sort(s, rank, locals, &arg)) {
                (UnaryOp::Not, Some(Sort::Bool)) => Some(Sort::Bool),
                (UnaryOp::Neg | UnaryOp::Abs, Some(Sort::Int)) => Some(Sort::Int),
                (UnaryOp::Neg | UnaryOp::Abs, Some(Sort::Real)) => Some(Sort::Real),
                (UnaryOp::ToReal, Some(Sort::Int)) => Some(Sort::Real),
                (UnaryOp::ToInt | UnaryOp::Floor, Some(Sort::Real)) => Some(Sort::Int),
                (
                    UnaryOp::Sqrt
                    | UnaryOp::Exp
                    | UnaryOp::Tanh
                    | UnaryOp::Silu
                    | UnaryOp::Sigmoid
                    | UnaryOp::Gelu
                    | UnaryOp::Sin
                    | UnaryOp::Cos
                    | UnaryOp::Log
                    | UnaryOp::Rsqrt,
                    Some(Sort::Real),
                ) => Some(Sort::Real),
                _ => None,
            },
            Expr::Binary { binary_op, lhs, rhs } => {
                let l = expr_sort(s, rank, locals, &lhs);
                let r = expr_sort(s, rank, locals, &rhs);
                match (binary_op, l, r) {
                    (
                        BinaryOp::Add
                        | BinaryOp::Sub
                        | BinaryOp::Mul
                        | BinaryOp::Min
                        | BinaryOp::Max,
                        Some(Sort::Int),
                        Some(Sort::Int),
                    ) => Some(Sort::Int),
                    (
                        BinaryOp::Add
                        | BinaryOp::Sub
                        | BinaryOp::Mul
                        | BinaryOp::Min
                        | BinaryOp::Max,
                        Some(Sort::Real),
                        Some(Sort::Real),
                    ) => Some(Sort::Real),
                    (BinaryOp::Div, Some(Sort::Real), Some(Sort::Real)) => Some(Sort::Real),
                    (BinaryOp::FloorDiv | BinaryOp::Mod, Some(Sort::Int), Some(Sort::Int)) => {
                        Some(Sort::Int)
                    },
                    (BinaryOp::Eq | BinaryOp::Ne, Some(Sort::Bool), Some(Sort::Bool)) => {
                        Some(Sort::Bool)
                    },
                    (BinaryOp::Eq | BinaryOp::Ne, Some(Sort::Int), Some(Sort::Int)) => {
                        Some(Sort::Bool)
                    },
                    (BinaryOp::Eq | BinaryOp::Ne, Some(Sort::Real), Some(Sort::Real)) => {
                        Some(Sort::Bool)
                    },
                    (
                        BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge,
                        Some(Sort::Int),
                        Some(Sort::Int),
                    ) => Some(Sort::Bool),
                    (
                        BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge,
                        Some(Sort::Real),
                        Some(Sort::Real),
                    ) => Some(Sort::Bool),
                    (BinaryOp::And | BinaryOp::Or, Some(Sort::Bool), Some(Sort::Bool)) => {
                        Some(Sort::Bool)
                    },
                    _ => None,
                }
            },
            Expr::Cast { to: _, arg } => match expr_sort(s, rank, locals, &arg) {
                Some(Sort::Int) | Some(Sort::Real) => Some(Sort::Real),
                _ => None,
            },
            Expr::Quantize { to: _, arg } => match expr_sort(s, rank, locals, &arg) {
                Some(Sort::Int) | Some(Sort::Real) => Some(Sort::Int),
                _ => None,
            },
            Expr::Decode { from, bits } => {
                if expr_sort(s, rank, locals, &bits) == Some(Sort::Int) {
                    Some(scalar_sort(from))
                } else {
                    None
                }
            },
            Expr::Reduce { kind, lo, hi, body } => {
                if expr_sort(s, rank, locals, &lo) != Some(Sort::Int) || expr_sort(
                    s,
                    rank,
                    locals,
                    &hi,
                ) != Some(Sort::Int) {
                    None
                } else {
                    let inner = seq![Sort::Int] + locals;
                    match (kind, expr_sort(s, rank, inner, &body)) {
                        (
                            ReduceKind::Sum
                            | ReduceKind::Product
                            | ReduceKind::Min
                            | ReduceKind::Max,
                            Some(Sort::Int),
                        ) => Some(Sort::Int),
                        (
                            ReduceKind::Sum
                            | ReduceKind::Product
                            | ReduceKind::Min
                            | ReduceKind::Max,
                            Some(Sort::Real),
                        ) => Some(Sort::Real),
                        (ReduceKind::All | ReduceKind::Any, Some(Sort::Bool)) => Some(Sort::Bool),
                        _ => None,
                    }
                }
            },
            // Only the step sees the new bindings. Its result must be usable as
            // the next accumulator, so it cannot change the initializer's sort.
            Expr::Fold { init, lo, hi, step } => {
                if expr_sort(s, rank, locals, &lo) != Some(Sort::Int) || expr_sort(
                    s,
                    rank,
                    locals,
                    &hi,
                ) != Some(Sort::Int) {
                    None
                } else {
                    match expr_sort(s, rank, locals, &init) {
                        Some(init_sort) => {
                            let inner = seq![Sort::Int, init_sort] + locals;
                            if expr_sort(s, rank, inner, &step) == Some(init_sort) {
                                Some(init_sort)
                            } else {
                                None
                            }
                        },
                        None => None,
                    }
                }
            },
            Expr::Let { value, body } => match expr_sort(s, rank, locals, &value) {
                Some(t) => {
                    let inner = seq![t] + locals;
                    expr_sort(s, rank, inner, &body)
                },
                None => None,
            },
        },
    }
}

// ToInt requires an exact integer: -1.5 fails, while Floor returns -2.
// Sqrt transforms both the value and its magnitude. The other analytic
// results below start a new magnitude at |result| via `exact`; a missing
// limit, root or inverse becomes Invalid, not a distinguished real number.
pub open spec fn eval_unary(op: UnaryOp, v: Value) -> Value {
    match (op, v) {
        (UnaryOp::Neg, Value::Int(i)) => Value::Int(-i),
        (UnaryOp::Neg, Value::Real(n)) => Value::Real(n.neg()),
        (UnaryOp::Abs, Value::Int(i)) => Value::Int(
            if i < 0 {
                -i
            } else {
                i
            },
        ),
        (UnaryOp::Abs, Value::Real(n)) => Value::Real(
            Number { x: abs(n.x), mag: n.mag, valid: n.valid },
        ),
        (UnaryOp::Not, Value::Bool(b)) => Value::Bool(!b),
        (UnaryOp::ToReal, Value::Int(i)) => Value::Real(exact(i as real)),
        (UnaryOp::ToInt, Value::Real(n)) => if n.integral() {
            Value::Int(floor(n.x))
        } else {
            Value::Invalid
        },
        (_, Value::Real(n)) if !n.valid => Value::Invalid,
        (UnaryOp::Floor, Value::Real(n)) => Value::Int(floor(n.x)),
        _ => quantity::unary(op, v),
    }
}

// `eval_binary` guards both uses against zero. With (-5, 2) the quotient
// is -3 and the remainder is 1, not the truncating pair (-2, -1).
pub open spec fn int_floor_div(a: int, b: int) -> int {
    floor(a as real / b as real)
}

pub open spec fn eval_binary(op: BinaryOp, l: Value, r: Value) -> Value {
    match (op, l, r) {
        (BinaryOp::Add, _, _) => value_add(l, r),
        (BinaryOp::Sub, _, _) => value_sub(l, r),
        (BinaryOp::Mul, _, _) => value_mul(l, r),
        (BinaryOp::Min, _, _) => value_min(l, r),
        (BinaryOp::Max, _, _) => value_max(l, r),
        (BinaryOp::Div, Value::Real(a), Value::Real(b)) => if a.valid && b.valid && b.x != 0real {
            Value::Real(a.over(b))
        } else {
            Value::Invalid
        },
        (BinaryOp::FloorDiv, Value::Int(a), Value::Int(b)) => if b != 0 {
            Value::Int(int_floor_div(a, b))
        } else {
            Value::Invalid
        },
        (BinaryOp::Mod, Value::Int(a), Value::Int(b)) => if b != 0 {
            Value::Int(a - b * int_floor_div(a, b))
        } else {
            Value::Invalid
        },
        (BinaryOp::Eq, Value::Bool(a), Value::Bool(b)) => Value::Bool(a == b),
        (BinaryOp::Ne, Value::Bool(a), Value::Bool(b)) => Value::Bool(a != b),
        (BinaryOp::Eq, Value::Int(a), Value::Int(b)) => Value::Bool(a == b),
        (BinaryOp::Ne, Value::Int(a), Value::Int(b)) => Value::Bool(a != b),
        (BinaryOp::Lt, Value::Int(a), Value::Int(b)) => Value::Bool(a < b),
        (BinaryOp::Le, Value::Int(a), Value::Int(b)) => Value::Bool(a <= b),
        (BinaryOp::Gt, Value::Int(a), Value::Int(b)) => Value::Bool(a > b),
        (BinaryOp::Ge, Value::Int(a), Value::Int(b)) => Value::Bool(a >= b),
        (BinaryOp::Eq, Value::Real(a), Value::Real(b)) => if a.valid && b.valid {
            Value::Bool(a.x == b.x)
        } else {
            Value::Invalid
        },
        (BinaryOp::Ne, Value::Real(a), Value::Real(b)) => if a.valid && b.valid {
            Value::Bool(a.x != b.x)
        } else {
            Value::Invalid
        },
        (BinaryOp::Lt, Value::Real(a), Value::Real(b)) => if a.valid && b.valid {
            Value::Bool(a.x < b.x)
        } else {
            Value::Invalid
        },
        (BinaryOp::Le, Value::Real(a), Value::Real(b)) => if a.valid && b.valid {
            Value::Bool(a.x <= b.x)
        } else {
            Value::Invalid
        },
        (BinaryOp::Gt, Value::Real(a), Value::Real(b)) => if a.valid && b.valid {
            Value::Bool(a.x > b.x)
        } else {
            Value::Invalid
        },
        (BinaryOp::Ge, Value::Real(a), Value::Real(b)) => if a.valid && b.valid {
            Value::Bool(a.x >= b.x)
        } else {
            Value::Invalid
        },
        (BinaryOp::And, Value::Bool(a), Value::Bool(b)) => Value::Bool(a && b),
        (BinaryOp::Or, Value::Bool(a), Value::Bool(b)) => Value::Bool(a || b),
        _ => quantity::binary(op, l, r),
    }
}

pub open spec fn combine_reduce(kind: ReduceKind, acc: Value, v: Value) -> Value {
    match kind {
        ReduceKind::Sum => value_add(acc, v),
        ReduceKind::Product => value_mul(acc, v),
        ReduceKind::Min => value_min(acc, v),
        ReduceKind::Max => value_max(acc, v),
        ReduceKind::All => match (acc, v) {
            (Value::Bool(a), Value::Bool(b)) => Value::Bool(a && b),
            _ => Value::Invalid,
        },
        ReduceKind::Any => match (acc, v) {
            (Value::Bool(a), Value::Bool(b)) => Value::Bool(a || b),
            _ => Value::Invalid,
        },
    }
}

// The index and accumulator extend the same outer environment on each step.
// A seedless reduction instead binds only the index, then combines the term
// with the previous accumulator. Even All and Any evaluate every term.
// Calling a body keeps its node but drops the remaining step count to zero.
pub open spec fn eval_steps(
    s: &OpSpec,
    nodes: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    reduction: Option<ReduceKind>,
    step: ValueId,
    i: int,
    hi: int,
    acc: Value,
) -> Value
    decreases
            step.node,
            (1int + if hi > i {
                hi - i
            } else {
                0int
            }),
{
    if i >= hi {
        acc
    } else {
        let frame = match reduction {
            Some(_) => seq![Value::Int(i)] + locals,
            None => seq![Value::Int(i), acc] + locals,
        };
        let term = eval_node(s, nodes, inp, coords, frame, &step);
        if !value_valid(term) {
            Value::Invalid
        } else {
            let next = match reduction {
                Some(kind) => combine_reduce(kind, acc, term),
                None => term,
            };
            if !value_valid(next) {
                Value::Invalid
            } else {
                eval_steps(s, nodes, inp, coords, locals, reduction, step, i + 1, hi, next)
            }
        }
    }
}

/// A node is interpreted in its environment, not cached by ID alone. In
/// particular a shared Local can denote different values on successive trips.
pub open spec fn eval_node(
    s: &OpSpec,
    nodes: Seq<Expr>,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: &ValueId,
) -> Value
    decreases e.node, 0nat,
{
    match node_at(nodes, *e) {
        None => Value::Invalid,
        Some(op) => match op {
            Expr::BoolLit { bool_val } => Value::Bool(bool_val),
            Expr::IntLit { int_val } => Value::Int(int_val as int),
            Expr::RealLit { real_val } => Value::Real(exact(real_dy(real_val))),
            Expr::Dim { id } => if id < s.domain.dims@.len() {
                Value::Int((inp.dims)(id))
            } else {
                Value::Invalid
            },
            Expr::Scalar { id } => if id < s.domain.scalars@.len() {
                decode_bits_value(s.domain.scalars@[id as int].dtype, (inp.scalar_bits)(id))
            } else {
                Value::Invalid
            },
            Expr::Coord { axis } => if axis < coords.len() {
                Value::Int(coords[axis as int])
            } else {
                Value::Invalid
            },
            Expr::Local { depth } => if depth < locals.len() {
                locals[depth as int]
            } else {
                Value::Invalid
            },
            Expr::At { value, extent, index } => match eval_node(
                s,
                nodes,
                inp,
                coords,
                locals,
                &index,
            ) {
                Value::Int(i) if 0 <= i < extent => eval_node(
                    s,
                    nodes,
                    inp,
                    seq![i],
                    locals,
                    &value,
                ),
                _ => Value::Invalid,
            },
            // Read resolves a flat element index against the declared shape and
            // the old tensor. Check the index before `coord` uses remainders.
            // Decode instead interprets its integer operand as a code; it does
            // not itself look up a tensor or require a buffer ID.
            Expr::Read { buf, index } => {
                let iv = eval_node(s, nodes, inp, coords, locals, &index);
                match iv {
                    Value::Int(idx) => if buf < s.domain.buffers@.len() && readable_buffer(
                        s,
                        buf as int,
                    ) {
                        let b = s.domain.buffers@[buf as int];
                        let sh = shape(b.shape@, inp.dims);
                        let tensor = (inp.tensors)(buf);
                        if positive(sh) && 0 <= idx < size(sh) {
                            let p = coord(sh, idx);
                            if tensor.defined && tensor.dims == sh && inside(sh, p) {
                                decode_bits_value(b.dtype, tensor.get(p))
                            } else {
                                Value::Invalid
                            }
                        } else {
                            Value::Invalid
                        }
                    } else {
                        Value::Invalid
                    },
                    _ => Value::Invalid,
                }
            },
            Expr::Length { buf, axis } => if buf < s.domain.buffers@.len() {
                let b = s.domain.buffers@[buf as int];
                if axis < b.shape@.len() {
                    let sh = shape(b.shape@, inp.dims);
                    if axis < sh.len() {
                        Value::Int(sh[axis as int])
                    } else {
                        Value::Invalid
                    }
                } else {
                    Value::Invalid
                }
            } else {
                Value::Invalid
            },
            // Only the selected branch needs a value. Similarly, false And and
            // true Or below never demand the right operand. An invalid condition
            // cannot select a branch; it is not equivalent to false.
            Expr::If { cond, then_expr, else_expr } => match eval_node(
                s,
                nodes,
                inp,
                coords,
                locals,
                &cond,
            ) {
                Value::Bool(b) => if b {
                    eval_node(s, nodes, inp, coords, locals, &then_expr)
                } else {
                    eval_node(s, nodes, inp, coords, locals, &else_expr)
                },
                _ => Value::Invalid,
            },
            Expr::Unary { unary_op, arg } => eval_unary(
                unary_op,
                eval_node(s, nodes, inp, coords, locals, &arg),
            ),
            Expr::Binary { binary_op, lhs, rhs } => {
                let left = eval_node(s, nodes, inp, coords, locals, &lhs);
                match (binary_op, left) {
                    (BinaryOp::And, Value::Bool(false)) => Value::Bool(false),
                    (BinaryOp::Or, Value::Bool(true)) => Value::Bool(true),
                    _ => eval_binary(
                        binary_op,
                        left,
                        eval_node(s, nodes, inp, coords, locals, &rhs),
                    ),
                }
            },
            // Cast returns a decoded Real, even for an integer target. Quantize
            // returns a code as Int. For I32 and input -1 these give real -1 and
            // integer 4294967295 respectively; Decode of the latter gives Int -1.
            // Only Cast applies `castable` in addition to the nearest-code check.
            Expr::Cast { to, arg } => value_cast(
                to,
                eval_node(s, nodes, inp, coords, locals, &arg),
            ),
            Expr::Quantize { to, arg } => value_quantize(
                to,
                eval_node(s, nodes, inp, coords, locals, &arg),
            ),
            Expr::Decode { from, bits } => match eval_node(s, nodes, inp, coords, locals, &bits) {
                Value::Int(b) => decode_bits_value(from, b),
                _ => Value::Invalid,
            },
            // No implicit identity, even for Sum: [l, l) is invalid. Fold has
            // an explicit seed, so an empty range returns that seed if valid.
            // Both operations reject reversed bounds.
            Expr::Reduce { kind, lo, hi, body } => match (
                eval_node(s, nodes, inp, coords, locals, &lo),
                eval_node(s, nodes, inp, coords, locals, &hi),
            ) {
                (Value::Int(l), Value::Int(h)) => if l < h {
                    let first = eval_node(
                        s,
                        nodes,
                        inp,
                        coords,
                        seq![Value::Int(l)] + locals,
                        &body,
                    );
                    if !value_valid(first) {
                        Value::Invalid
                    } else if l + 1 >= h {
                        first
                    } else {
                        eval_steps(s, nodes, inp, coords, locals, Some(kind), body, l + 1, h, first)
                    }
                } else {
                    Value::Invalid
                },
                _ => Value::Invalid,
            },
            Expr::Fold { init, lo, hi, step } => {
                let initial = eval_node(s, nodes, inp, coords, locals, &init);
                match (
                    initial,
                    eval_node(s, nodes, inp, coords, locals, &lo),
                    eval_node(s, nodes, inp, coords, locals, &hi),
                ) {
                    (v, Value::Int(l), Value::Int(h)) => if !value_valid(v) {
                        Value::Invalid
                    } else if l > h {
                        Value::Invalid
                    } else if l == h {
                        v
                    } else {
                        eval_steps(s, nodes, inp, coords, locals, None, step, l, h, v)
                    },
                    _ => Value::Invalid,
                }
            },
            // Strict binding: an unused argument still has to be defined. Inlining
            // by substituting only at use sites could drop that obligation.
            Expr::Let { value, body } => {
                let v = eval_node(s, nodes, inp, coords, locals, &value);
                if !value_valid(v) {
                    Value::Invalid
                } else {
                    eval_node(s, nodes, inp, coords, seq![v] + locals, &body)
                }
            },
        },
    }
}

/// A contract can only refer to its own frozen table, never an advisory one.
pub open spec fn eval_expr(
    s: &OpSpec,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: &ValueId,
) -> Value {
    eval_node(s, s.math.nodes@, inp, coords, locals, e)
}

} // verus!
