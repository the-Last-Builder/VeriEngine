//! Recognize the seedless sum of input columns, with its actual absolute
//! tolerance. A matching ABI alone cannot make another formula a partial sum.
use super::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{Expr, Extent, OpSpec, ReduceKind, TolerancePolicy, ValueId};
use vstd::prelude::*;

verus! {

pub open spec fn id(node: u32) -> ValueId {
    ValueId { node, output: 0 }
}

pub open spec fn sum(s: &OpSpec, r: &Reduction) -> bool {
    let nodes = s.math.nodes@;
    &&& s.domain.buffers@.len() == 2
    &&& s.domain.buffers@[0].dtype == Storage::F32
    &&& s.domain.buffers@[1].dtype == Storage::F32
    &&& s.domain.buffers@[0].shape@ == seq![Extent::Const { val: r.width }]
    &&& s.domain.buffers@[1].shape@ == seq![Extent::Const { val: 1 }]
    &&& s.effects.access@ == seq![Access::In].push(Access::Out)
    &&& s.math.outputs@.len() == 1
    &&& s.math.outputs@[0].target == 1
    &&& s.math.outputs@[0].body == id(6)
    &&& nodes.len() == 7
    &&& nodes[0] == (Expr::Coord { axis: 0 })
    &&& nodes[1] == (Expr::Read { buf: 0, index: id(0) })
    &&& nodes[2] == (Expr::IntLit { int_val: 0 })
    &&& nodes[3] == (Expr::IntLit { int_val: r.width as i64 })
    &&& nodes[4] == (Expr::Local { depth: 0 })
    &&& nodes[5] == (Expr::At { value: id(1), extent: r.width, index: id(4) })
    &&& nodes[6] == (Expr::Reduce { kind: ReduceKind::Sum, lo: id(2), hi: id(3), body: id(5) })
    &&& match resolved_policy(s, 1) {
        Some(TolerancePolicy::Bounded { abs_tol, rel_tol, .. }) => abs_tol.m == r.local_error
            && abs_tol.e == r.exponent && rel_tol.m == 0,
        _ => false,
    }
}

fn formula(nodes: &Vec<Expr>, width: u64) -> (ok: bool)
    ensures
        ok ==> {
            &&& nodes@.len() == 7
            &&& nodes@[0] == (Expr::Coord { axis: 0 })
            &&& nodes@[1] == (Expr::Read { buf: 0, index: id(0) })
            &&& nodes@[2] == (Expr::IntLit { int_val: 0 })
            &&& nodes@[3] == (Expr::IntLit { int_val: width as i64 })
            &&& nodes@[4] == (Expr::Local { depth: 0 })
            &&& nodes@[5] == (Expr::At { value: id(1), extent: width, index: id(4) })
            &&& nodes@[6] == (Expr::Reduce {
                kind: ReduceKind::Sum,
                lo: id(2),
                hi: id(3),
                body: id(5),
            })
        },
{
    nodes.len() == 7 && matches!(nodes[0], Expr::Coord { axis: 0 })
        && matches!(nodes[1], Expr::Read { buf: 0, index: ValueId { node: 0, output: 0 } })
        && matches!(nodes[2], Expr::IntLit { int_val: 0 })
        && matches!(nodes[3], Expr::IntLit { int_val } if int_val == width as i64)
        && matches!(nodes[4], Expr::Local { depth: 0 })
        && matches!(nodes[5], Expr::At { value: ValueId { node: 1, output: 0 },
        extent, index: ValueId { node: 4, output: 0 } } if extent == width)
        && matches!(nodes[6], Expr::Reduce {
        kind: ReduceKind::Sum,
        lo: ValueId { node: 2, output: 0 },
        hi: ValueId { node: 3, output: 0 },
        body: ValueId { node: 5, output: 0 }
    })
}

pub(super) fn check(s: &OpSpec, r: &Reduction) -> (ok: bool)
    ensures
        ok ==> sum(s, r),
{
    let v = &s.domain.buffers;
    if v.len() != 2 || !matches!(v[0].dtype, Storage::F32) || !matches!(v[1].dtype, Storage::F32)
        || v[0].shape.len() != 1 || v[1].shape.len() != 1
        || !matches!(v[0].shape[0], Extent::Const { val } if val == r.width)
        || !matches!(v[1].shape[0], Extent::Const { val: 1 }) {
        return false;
    }
    let a = &s.effects.access;
    if a.len() != 2 || !matches!(a[0], Access::In) || !matches!(a[1], Access::Out) {
        return false;
    }
    assert(v@[0].shape@ =~= seq![Extent::Const { val: r.width }]);
    assert(v@[1].shape@ =~= seq![Extent::Const { val: 1 }]);
    assert(a@ =~= seq![Access::In].push(Access::Out));
    let out = &s.math.outputs;
    if out.len() != 1 || out[0].target != 1
        || !matches!(out[0].body, ValueId { node: 6, output: 0 }) || !formula(
        &s.math.nodes,
        r.width,
    ) {
        return false;
    }
    if s.numerics.output_tolerance.len() <= 1 {
        return false;
    }
    let policy = match s.numerics.output_tolerance[1] {
        None => s.numerics.default_tolerance,
        p => p,
    };
    match policy {
        Some(TolerancePolicy::Bounded { abs_tol, rel_tol, .. }) => abs_tol.m
            == r.local_error as i128 && abs_tol.e == r.exponent && rel_tol.m == 0,
        _ => false,
    }
}

} // verus!
