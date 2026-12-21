//! Restrict a coordinate to the selected side of a comparison against a
//! literal or fixed extent. This discharges guarded reads in padded tails.
use super::spec::*;
use verimath_model::graph::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

fn restrict(r: AbsInt, op: BinaryOp, k: i128, yes: bool, reversed: bool) -> (out: AbsInt)
    requires
        i64::MIN <= k <= u64::MAX,
    ensures
        forall|i: int|
            r.lo <= i <= r.hi && (if reversed {
                #[trigger] eval_binary(op, Value::Int(k as int), Value::Int(i))
            } else {
                #[trigger] eval_binary(op, Value::Int(i), Value::Int(k as int))
            }) == Value::Bool(yes) ==> out.lo <= i <= out.hi,
{
    let cmp = if reversed {
        match op {
            BinaryOp::Lt => BinaryOp::Gt,
            BinaryOp::Le => BinaryOp::Ge,
            BinaryOp::Gt => BinaryOp::Lt,
            BinaryOp::Ge => BinaryOp::Le,
            _ => op,
        }
    } else {
        op
    };
    let (lo, hi) = match (cmp, yes) {
        (BinaryOp::Eq, true) | (BinaryOp::Ne, false) => (k, k),
        (BinaryOp::Lt, true) | (BinaryOp::Ge, false) => (r.lo, k - 1),
        (BinaryOp::Le, true) | (BinaryOp::Gt, false) => (r.lo, k),
        (BinaryOp::Gt, true) | (BinaryOp::Le, false) => (k + 1, r.hi),
        (BinaryOp::Ge, true) | (BinaryOp::Lt, false) => (k, r.hi),
        (BinaryOp::Ne, true) | (BinaryOp::Eq, false) => {
            if r.lo == k {
                (k + 1, r.hi)
            } else if r.hi == k {
                (r.lo, k - 1)
            } else {
                return r;
            }
        },
        _ => return r,
    };
    AbsInt {
        lo: if lo > r.lo {
            lo
        } else {
            r.lo
        },
        hi: if hi < r.hi {
            hi
        } else {
            r.hi
        },
    }
}

fn fixed_limit(s: &OpSpec, arg: ValueId) -> (out: Option<i128>)
    requires
        before(arg, s.math.nodes@.len() as int),
    ensures
        out is Some ==> i64::MIN <= out->Some_0 <= u64::MAX,
        out is Some ==> forall|
            dims: spec_fn(u32) -> int,
            scalars: spec_fn(u32) -> int,
            bufs: spec_fn(u32) -> IdealTensor,
            p: Shape,
            locals: Seq<Value>,
        | #[trigger]
            eval_node_ideal(s, s.math.nodes@, dims, scalars, bufs, p, locals, &arg) == Value::Int(
                out->Some_0 as int,
            ),
{
    match s.math.nodes[arg.node as usize] {
        Expr::IntLit { int_val } => Some(int_val as i128),
        Expr::Length { buf, axis } if (buf as usize) < s.domain.buffers.len() => {
            let sh = &s.domain.buffers[buf as usize].shape;
            if axis as usize >= sh.len() {
                return None;
            }
            match sh[axis as usize] {
                Extent::Const { val } => Some(val as i128),
                _ => None,
            }
        },
        _ => None,
    }
}

fn replace(bounds: &Vec<AbsInt>, axis: usize, v: AbsInt) -> (out: Vec<AbsInt>)
    requires
        axis < bounds.len(),
    ensures
        forall|p: Shape|
            coord_bounds_sound(bounds@, p) && v.lo <= p[axis as int] <= v.hi
                ==> #[trigger] coord_bounds_sound(out@, p),
{
    let mut out = Vec::with_capacity(bounds.len());
    while out.len() < bounds.len()
        invariant
            out.len() <= bounds.len(),
            forall|a: int|
                0 <= a < out.len() ==> #[trigger] out@[a] == if a == axis {
                    v
                } else {
                    bounds@[a]
                },
        decreases bounds.len() - out.len(),
    {
        let a = out.len();
        out.push(
            if a == axis {
                v
            } else {
                bounds[a]
            },
        );
    }
    out
}

pub(super) fn guard_bounds(s: &OpSpec, cond: ValueId, yes: bool, bounds: &Vec<AbsInt>) -> (out:
    Option<Vec<AbsInt>>)
    requires
        before(cond, s.math.nodes@.len() as int),
    ensures
        out is Some ==> forall|
            dims: spec_fn(u32) -> int,
            scalars: spec_fn(u32) -> int,
            bufs: spec_fn(u32) -> IdealTensor,
            p: Shape,
            locals: Seq<Value>,
        |
            coord_bounds_sound(bounds@, p) && #[trigger] eval_node_ideal(
                s,
                s.math.nodes@,
                dims,
                scalars,
                bufs,
                p,
                locals,
                &cond,
            ) == Value::Bool(yes) ==> coord_bounds_sound(out->Some_0@, p),
{
    let nodes = &s.math.nodes;
    let Expr::Binary { binary_op, lhs, rhs } = nodes[cond.node as usize] else {
        return None;
    };
    if lhs.output != 0 || rhs.output != 0 || lhs.node >= cond.node || rhs.node >= cond.node {
        return None;
    }
    let (axis, arg, reversed) = match (nodes[lhs.node as usize], nodes[rhs.node as usize]) {
        (Expr::Coord { axis }, _) => (axis as usize, rhs, false),
        (_, Expr::Coord { axis }) => (axis as usize, lhs, true),
        _ => return None,
    };
    if axis >= bounds.len() {
        return None;
    }
    let k = fixed_limit(s, arg)?;
    let v = restrict(bounds[axis], binary_op, k, yes, reversed);
    let r = replace(bounds, axis, v);
    proof {
        assert forall|
            dims: spec_fn(u32) -> int,
            scalars: spec_fn(u32) -> int,
            bufs: spec_fn(u32) -> IdealTensor,
            p: Shape,
            locals: Seq<Value>,
        |
            coord_bounds_sound(bounds@, p) && #[trigger] eval_node_ideal(
                s,
                s.math.nodes@,
                dims,
                scalars,
                bufs,
                p,
                locals,
                &cond,
            ) == Value::Bool(yes) implies coord_bounds_sound(r@, p) by {
            let i = p[axis as int];
            assert(eval_node_ideal(s, nodes@, dims, scalars, bufs, p, locals, &arg) == Value::Int(
                k as int,
            ));
            let id = if reversed {
                rhs
            } else {
                lhs
            };
            assert(eval_node_ideal(s, nodes@, dims, scalars, bufs, p, locals, &id) == Value::Int(
                i,
            ));
            assert(bounds@[axis as int].lo <= i <= bounds@[axis as int].hi);
            assert(if reversed {
                eval_binary(binary_op, Value::Int(k as int), Value::Int(i))
            } else {
                eval_binary(binary_op, Value::Int(i), Value::Int(k as int))
            } == Value::Bool(yes));
            assert(v.lo <= i <= v.hi);
        }
    }
    Some(r)
}

} // verus!
