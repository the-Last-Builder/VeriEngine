//! Expression typing and independent pure evaluation over exact integers, booleans and reals.
//! Tensor input reads consume storage bit patterns through the declared storage decoder.
use super::semantics::InputState;
use super::tensor::*;
use super::value::*;
use super::*;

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

/// Static type of an expression, or `None` for an unbound/invalid reference or ill-typed node.
pub open spec fn expr_sort(s: &OpSpec, rank: int, locals: Seq<Sort>, e: &Expr) -> Option<Sort>
    decreases *e,
{
    match *e {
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
        Expr::Read { buf, index } => {
            if buf < s.domain.buffers@.len() && readable_buffer(s, buf as int) && expr_sort(
                s,
                rank,
                locals,
                &*index,
            ) == Some(Sort::Int) {
                Some(scalar_sort(buffer_dtype_at(s, buf as int)))
            } else {
                None
            }
        },
        Expr::Length { buf, axis } => {
            if buf < s.domain.buffers@.len() && axis < s.domain.buffers@[buf as int].shape@.len() {
                Some(Sort::Int)
            } else {
                None
            }
        },
        Expr::If { cond, then_expr, else_expr } => {
            match (expr_sort(s, rank, locals, &*cond), expr_sort(s, rank, locals, &*then_expr)) {
                (Some(Sort::Bool), Some(t)) => match expr_sort(s, rank, locals, &*else_expr) {
                    Some(u) if t == u => Some(t),
                    _ => None,
                },
                _ => None,
            }
        },
        Expr::Unary { unary_op, arg } => match (unary_op, expr_sort(s, rank, locals, &*arg)) {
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
            let l = expr_sort(s, rank, locals, &*lhs);
            let r = expr_sort(s, rank, locals, &*rhs);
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
        Expr::Cast { to: _, arg } => match expr_sort(s, rank, locals, &*arg) {
            Some(Sort::Int) | Some(Sort::Real) => Some(Sort::Real),
            _ => None,
        },
        Expr::Quantize { to: _, arg } => match expr_sort(s, rank, locals, &*arg) {
            Some(Sort::Int) | Some(Sort::Real) => Some(Sort::Int),
            _ => None,
        },
        Expr::Decode { from, bits } => {
            if expr_sort(s, rank, locals, &*bits) == Some(Sort::Int) {
                Some(scalar_sort(from))
            } else {
                None
            }
        },
        Expr::Reduce { kind, lo, hi, body } => {
            if expr_sort(s, rank, locals, &*lo) != Some(Sort::Int) || expr_sort(
                s,
                rank,
                locals,
                &*hi,
            ) != Some(Sort::Int) {
                None
            } else {
                let inner = seq![Sort::Int] + locals;
                match (kind, expr_sort(s, rank, inner, &*body)) {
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
        Expr::Fold { init, lo, hi, step } => {
            if expr_sort(s, rank, locals, &*lo) != Some(Sort::Int) || expr_sort(
                s,
                rank,
                locals,
                &*hi,
            ) != Some(Sort::Int) {
                None
            } else {
                match expr_sort(s, rank, locals, &*init) {
                    Some(init_sort) => {
                        let inner = seq![Sort::Int, init_sort] + locals;
                        if expr_sort(s, rank, inner, &*step) == Some(init_sort) {
                            Some(init_sort)
                        } else {
                            None
                        }
                    },
                    None => None,
                }
            }
        },
        Expr::Let { value, body } => match expr_sort(s, rank, locals, &*value) {
            Some(t) => {
                let inner = seq![t] + locals;
                expr_sort(s, rank, inner, &*body)
            },
            None => None,
        },
    }
}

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
        (UnaryOp::Sqrt, Value::Real(n)) => match (sqrt(n.x), sqrt(n.mag)) {
            (Some(x), Some(mag)) => Value::Real(Number { x, mag, valid: true }),
            _ => Value::Invalid,
        },
        (_, Value::Real(n)) => {
            let result = match op {
                UnaryOp::Exp => exp(n.x),
                UnaryOp::Tanh => match exp(2real * n.x) {
                    Some(e) if e + 1real != 0real => Some(1real - 2real / (e + 1real)),
                    _ => None,
                },
                UnaryOp::Silu | UnaryOp::Sigmoid => match exp(-n.x) {
                    Some(e) if 1real + e != 0real => {
                        let numerator = if op is Silu {
                            n.x
                        } else {
                            1real
                        };
                        Some(numerator / (1real + e))
                    },
                    _ => None,
                },
                UnaryOp::Gelu => gelu(n.x),
                UnaryOp::Sin => trig(n.x, 1),
                UnaryOp::Cos => trig(n.x, 0),
                UnaryOp::Log => log(n.x),
                UnaryOp::Rsqrt => match sqrt(n.x) {
                    Some(r) if n.x > 0real && r != 0real => Some(1real / r),
                    _ => None,
                },
                _ => None,
            };
            match result {
                Some(x) => Value::Real(exact(x)),
                None => Value::Invalid,
            }
        },
        _ => Value::Invalid,
    }
}

pub open spec fn int_floor_div(a: int, b: int) -> int {
    floor(a as real / b as real)
}

pub open spec fn eval_binary(op: BinaryOp, l: Value, r: Value) -> Value {
    match (op, l, r) {
        (BinaryOp::Add, Value::Int(a), Value::Int(b)) => Value::Int(a + b),
        (BinaryOp::Sub, Value::Int(a), Value::Int(b)) => Value::Int(a - b),
        (BinaryOp::Mul, Value::Int(a), Value::Int(b)) => Value::Int(a * b),
        (BinaryOp::Min, Value::Int(a), Value::Int(b)) => Value::Int(
            if a <= b {
                a
            } else {
                b
            },
        ),
        (BinaryOp::Max, Value::Int(a), Value::Int(b)) => Value::Int(
            if a >= b {
                a
            } else {
                b
            },
        ),
        (BinaryOp::Add, Value::Real(a), Value::Real(b)) => Value::Real(a.plus(b)),
        (BinaryOp::Sub, Value::Real(a), Value::Real(b)) => Value::Real(a.plus(b.neg())),
        (BinaryOp::Mul, Value::Real(a), Value::Real(b)) => Value::Real(a.times(b)),
        (BinaryOp::Min, Value::Real(a), Value::Real(b)) => if a.x <= b.x {
            Value::Real(a)
        } else {
            Value::Real(b)
        },
        (BinaryOp::Max, Value::Real(a), Value::Real(b)) => if a.x >= b.x {
            Value::Real(a)
        } else {
            Value::Real(b)
        },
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
        _ => Value::Invalid,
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

pub open spec fn eval_reduce_steps(
    s: &OpSpec,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    kind: ReduceKind,
    body: Expr,
    i: int,
    hi: int,
    acc: Value,
) -> Value
    decreases
            body,
            (1int + if hi > i {
                hi - i
            } else {
                0int
            }),
{
    if i >= hi {
        acc
    } else {
        let v = eval_expr(s, inp, coords, seq![Value::Int(i)] + locals, &body);
        if !value_valid(v) {
            Value::Invalid
        } else {
            let next = combine_reduce(kind, acc, v);
            if !value_valid(next) {
                Value::Invalid
            } else {
                eval_reduce_steps(s, inp, coords, locals, kind, body, i + 1, hi, next)
            }
        }
    }
}

pub open spec fn eval_fold_steps(
    s: &OpSpec,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    step: Expr,
    i: int,
    hi: int,
    acc: Value,
) -> Value
    decreases
            step,
            (1int + if hi > i {
                hi - i
            } else {
                0int
            }),
{
    if i >= hi {
        acc
    } else {
        let v = eval_expr(s, inp, coords, seq![Value::Int(i), acc] + locals, &step);
        if !value_valid(v) {
            Value::Invalid
        } else {
            eval_fold_steps(s, inp, coords, locals, step, i + 1, hi, v)
        }
    }
}

pub open spec fn eval_expr(
    s: &OpSpec,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: &Expr,
) -> Value
    decreases *e, 0nat,
{
    match *e {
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
        Expr::Read { buf, index } => {
            let iv = eval_expr(s, inp, coords, locals, &*index);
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
        Expr::If { cond, then_expr, else_expr } => match eval_expr(s, inp, coords, locals, &*cond) {
            Value::Bool(b) => if b {
                eval_expr(s, inp, coords, locals, &*then_expr)
            } else {
                eval_expr(s, inp, coords, locals, &*else_expr)
            },
            _ => Value::Invalid,
        },
        Expr::Unary { unary_op, arg } => eval_unary(
            unary_op,
            eval_expr(s, inp, coords, locals, &*arg),
        ),
        Expr::Binary { binary_op, lhs, rhs } => {
            let left = eval_expr(s, inp, coords, locals, &*lhs);
            match (binary_op, left) {
                (BinaryOp::And, Value::Bool(false)) => Value::Bool(false),
                (BinaryOp::Or, Value::Bool(true)) => Value::Bool(true),
                _ => eval_binary(binary_op, left, eval_expr(s, inp, coords, locals, &*rhs)),
            }
        },
        Expr::Cast { to, arg } => {
            let n = value_to_number(eval_expr(s, inp, coords, locals, &*arg));
            if n.valid {
                let c = n.cast(to);
                if c.valid {
                    Value::Real(c)
                } else {
                    Value::Invalid
                }
            } else {
                Value::Invalid
            }
        },
        Expr::Quantize { to, arg } => {
            let n = value_to_number(eval_expr(s, inp, coords, locals, &*arg));
            if n.valid && to.nearest_ok(n.x) {
                Value::Int(to.nearest(n.x))
            } else {
                Value::Invalid
            }
        },
        Expr::Decode { from, bits } => match eval_expr(s, inp, coords, locals, &*bits) {
            Value::Int(b) => decode_bits_value(from, b),
            _ => Value::Invalid,
        },
        Expr::Reduce { kind, lo, hi, body } => match (
            eval_expr(s, inp, coords, locals, &*lo),
            eval_expr(s, inp, coords, locals, &*hi),
        ) {
            (Value::Int(l), Value::Int(h)) => if l < h {
                let first = eval_expr(s, inp, coords, seq![Value::Int(l)] + locals, &*body);
                if !value_valid(first) {
                    Value::Invalid
                } else if l + 1 >= h {
                    first
                } else {
                    eval_reduce_steps(s, inp, coords, locals, kind, *body, l + 1, h, first)
                }
            } else {
                Value::Invalid
            },
            _ => Value::Invalid,
        },
        Expr::Fold { init, lo, hi, step } => {
            let initial = eval_expr(s, inp, coords, locals, &*init);
            match (
                initial,
                eval_expr(s, inp, coords, locals, &*lo),
                eval_expr(s, inp, coords, locals, &*hi),
            ) {
                (v, Value::Int(l), Value::Int(h)) => if !value_valid(v) {
                    Value::Invalid
                } else if l > h {
                    Value::Invalid
                } else if l == h {
                    v
                } else {
                    eval_fold_steps(s, inp, coords, locals, *step, l, h, v)
                },
                _ => Value::Invalid,
            }
        },
        Expr::Let { value, body } => {
            let v = eval_expr(s, inp, coords, locals, &*value);
            if !value_valid(v) {
                Value::Invalid
            } else {
                eval_expr(s, inp, coords, seq![v] + locals, &*body)
            }
        },
    }
}

/// A defined exponential output denotes a Taylor limit at every legal input and coordinate.
proof fn exponential_output_is_limit(s: &OpSpec, inp: &InputState, oi: int, p: Shape, arg: Expr)
    requires
        semantics::formula_defined(s),
        semantics::input_valid(s, inp),
        0 <= oi < s.math.outputs@.len(),
        s.math.outputs@[oi].body == (Expr::Unary { unary_op: UnaryOp::Exp, arg: Box::new(arg) }),
        inside(semantics::buffer_shape(s, inp, s.math.outputs@[oi].target as int), p),
    ensures
        match (
            eval_expr(s, inp, p, Seq::empty(), &arg),
            eval_expr(s, inp, p, Seq::empty(), &s.math.outputs@[oi].body),
        ) {
            (Value::Real(a), Value::Real(y)) => a.valid && y == exact(y.x) && limit(
                |n: nat| pow(a.x, n) / factorial(n),
                y.x,
            ),
            _ => false,
        },
{
    assert(semantics::outputs_defined(s, inp));
    let o = s.math.outputs@[oi];
    let v = eval_expr(s, inp, p, Seq::empty(), &o.body);
    assert(reference_value_defined(s.domain.buffers@[o.target as int].dtype, v));
    let input = eval_expr(s, inp, p, Seq::empty(), &arg);
    assert(v == eval_unary(UnaryOp::Exp, input));
    if let (Value::Real(a), Value::Real(y)) = (input, v) {
        series_is_limit(|n: nat| pow(a.x, n) / factorial(n), y.x);
    }
}

proof fn analytic_closed_forms(s: &OpSpec, inp: &InputState) {
    series_at_zero();
    sqrt_is_principal_root(1real, 1real);
    let z = Value::Real(exact(0real));
    assert(eval_unary(UnaryOp::Tanh, z) == z);
    assert(eval_unary(UnaryOp::Silu, z) == z);
    assert(eval_unary(UnaryOp::Sigmoid, z) == Value::Real(exact(0.5real)));
    assert(eval_unary(UnaryOp::Sin, z) == z);
    assert(eval_unary(UnaryOp::Cos, z) == Value::Real(exact(1real)));
    sqrt_is_principal_root(0real, 0real);
    sqrt_is_principal_root(4real, 2real);
    let two = Value::Real(exact(2real));
    let cancelled = eval_binary(BinaryOp::Sub, two, two);
    assert(eval_unary(UnaryOp::Sqrt, cancelled) == Value::Real(
        Number { x: 0real, mag: 2real, valid: true },
    ));
    let zero = Expr::Unary {
        unary_op: UnaryOp::ToReal,
        arg: Box::new(Expr::IntLit { int_val: 0 }),
    };
    let e = Expr::Unary { unary_op: UnaryOp::Exp, arg: Box::new(zero) };
    let composed = Expr::Unary { unary_op: UnaryOp::Rsqrt, arg: Box::new(e) };
    assert(eval_expr(s, inp, seq![], seq![], &Expr::IntLit { int_val: 0 }) == Value::Int(0));
    assert(eval_expr(s, inp, seq![], seq![], &zero) == z);
    assert(eval_expr(s, inp, seq![], seq![], &e) == Value::Real(exact(1real)));
    assert(eval_expr(s, inp, seq![], seq![], &composed) == Value::Real(exact(1real)));
}

proof fn singular_operations_are_invalid(s: &OpSpec, inp: &InputState) {
    let z = Value::Real(exact(0real));
    assert(eval_unary(UnaryOp::Sqrt, Value::Real(exact(-1real))) == Value::Invalid);
    assert(eval_unary(UnaryOp::Rsqrt, z) == Value::Invalid);
    assert(eval_unary(UnaryOp::Log, z) == Value::Invalid);
    assert(eval_binary(BinaryOp::Div, z, z) == Value::Invalid);
    assert(eval_binary(BinaryOp::FloorDiv, Value::Int(1), Value::Int(0)) == Value::Invalid);
    assert(eval_binary(BinaryOp::Mod, Value::Int(1), Value::Int(0)) == Value::Invalid);
    let bad = Expr::Unary { unary_op: UnaryOp::Log, arg: Box::new(Expr::Local { depth: 0 }) };
    let composed = Expr::Unary { unary_op: UnaryOp::Exp, arg: Box::new(bad) };
    assert(eval_expr(s, inp, seq![], seq![z], &Expr::Local { depth: 0 }) == z);
    assert(eval_expr(s, inp, seq![], seq![z], &bad) == Value::Invalid);
    assert(eval_expr(s, inp, seq![], seq![z], &composed) == Value::Invalid);
    let cond = Expr::BoolLit { bool_val: false };
    let guarded = Expr::If {
        cond: Box::new(cond),
        then_expr: Box::new(composed),
        else_expr: Box::new(Expr::Local { depth: 0 }),
    };
    assert(eval_expr(s, inp, seq![], seq![z], &cond) == Value::Bool(false));
    assert(eval_expr(s, inp, seq![], seq![z], &guarded) == z);
}

} // verus!
