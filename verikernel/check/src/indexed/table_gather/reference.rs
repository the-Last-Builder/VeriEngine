//! The index address and the selected table element in the mathematical graph.
use super::super::formula::{self as expr, Node::*, *};
use super::*;
use verimath_model::opspec::BinaryOp::{Add, Mul};

verus! {

pub open spec fn graph(s: &OpSpec) -> bool {
    &&& root(s, 2, 15)
    &&& has(s, 9, Axis(0))
    &&& has(s, 10, Read(1, 9))
    &&& has(s, 11, Axis(1))
    &&& has(s, 12, Integer(4096))
    &&& has(s, 13, Binary(Mul, 10, 12))
    &&& has(s, 14, Binary(Add, 13, 11))
    &&& has(s, 15, Read(0, 14))
}

fn check_graph(s: &OpSpec) -> (ok: bool)
    ensures
        ok ==> graph(s),
{
    output(s, 2, 15) && check(s, 9, Axis(0)) && check(s, 10, Read(1, 9)) && check(s, 11, Axis(1))
        && check(s, 12, Integer(4096)) && check(s, 13, Binary(Mul, 10, 12)) && check(
        s,
        14,
        Binary(Add, 13, 11),
    ) && check(s, 15, Read(0, 14))
}

pub open spec fn tensors(s: &OpSpec, n: u64) -> bool {
    let table = &s.domain.buffers@[0];
    let indices = &s.domain.buffers@[1];
    let dest = &s.domain.buffers@[2];
    &&& s.domain.buffers@.len() == 3
    &&& graph(s)
    &&& 1 <= n <= 1048576
    &&& table.dtype is Bf16 && matrix(table, n, 4096)
    &&& indices.dtype is U32 && indices.shape@ == seq![layout::axis(0)]
    &&& domain::bounded(indices, 0, n - 1)
    &&& dest.dtype is Bf16 && matrix(dest, 0, 4096)
    &&& access_at(s, 2) == Some(Access::Out)
    &&& budget::policy(s, 2, budget::ZERO, budget::ZERO)
}

pub fn recognize(s: &OpSpec) -> (res: Option<u64>)
    ensures
        res is Some ==> tensors(s, res->Some_0),
{
    if s.domain.buffers.len() != 3 || s.effects.access.len() != 3
        || !matches!(s.effects.access[2],Access::Out) || !check_graph(s) || !budget::check(
        s,
        2,
        budget::ZERO,
        budget::ZERO,
    ) {
        return None;
    }
    let table = &s.domain.buffers[0];
    let indices = &s.domain.buffers[1];
    let dest = &s.domain.buffers[2];
    if table.shape.len() != 2 {
        return None;
    }
    let Extent::Const { val: n } = table.shape[0] else {
        return None;
    };
    if n == 0 || n > 1048576 || !matches!(table.dtype,Storage::Bf16) || !check_matrix(
        table,
        n,
        4096,
    ) || !matches!(indices.dtype,Storage::U32) || !check_vector(indices, 0) || !domain::range(
        indices,
        0,
        n as i128 - 1,
    ) || !matches!(dest.dtype,Storage::Bf16) || !check_matrix(dest, 0, 4096) {
        return None;
    }
    Some(n)
}

pub open spec fn index(i: int) -> Location {
    Location { b: 1, p: seq![i] }
}

pub open spec fn source(h: Grid, p: Shape) -> Location {
    entry(0, h.old(index(p[0])), p[1])
}

pub proof fn lookup(h: Grid, n: u64, p: Shape)
    requires
        h.bound(),
        tensors(&h.s, n),
        h.output(p),
    ensures
        h.valid(index(p[0])),
        flat(h, index(p[0])) == p[0],
        0 <= h.old(index(p[0])) < n,
        h.valid(source(h, p)),
        flat(h, source(h, p)) == h.old(index(p[0])) * 4096 + p[1],
        flat(h, h.pos(p)) == p[0] * 4096 + p[1],
        Storage::Bf16.finite(h.old(source(h, p))),
{
    rows(h, 0, n, 4096);
    vector(h, 1, 0);
    rows(h, 2, 0, 4096);
    assert(h.out() == 2);
    assert(inside(shape_of(h, 2), p));
    assert(p =~= seq![p[0], p[1]]);
    cell(h, 2, p[0], p[1]);
    singleton(h, 1, p[0]);
    assert(access_at(&h.s, 1) == Some(Access::In));
    domain::read(h, index(p[0]), 0, n - 1);
    cell(h, 0, h.old(index(p[0])), p[1]);
    assert(access_at(&h.s, 0) == Some(Access::In));
    input(h, source(h, p));
}

pub proof fn result(h: Grid, n: u64, p: Shape, w: int)
    requires
        h.bound(),
        tensors(&h.s, n),
        h.output(p),
        Storage::Bf16.finite(w),
        Storage::Bf16.decode(w) == Storage::Bf16.decode(h.old(source(h, p))),
    ensures
        correct(&h.s, &h.inp, p, w, Some(Cut::point(Storage::Bf16.decode(w)))),
{
    hide(eval_node);
    hide(Storage::decode);
    lookup(h, n, p);
    rows(h, 2, 0, 4096);
    let e = evaluation(h, p);
    expr::axis(e, 9, 0);
    assert(access_at(&h.s, 1) == Some(Access::In));
    expr::read(e, 10, 9, index(p[0]));
    expr::axis(e, 11, 1);
    integer(e, 12, 4096);
    binary(e, 13, Mul, 10, 12);
    binary(e, 14, Add, 13, 11);
    assert(e.node(14) == Value::Int(flat(h, source(h, p))));
    assert(access_at(&h.s, 0) == Some(Access::In));
    expr::read(e, 15, 14, source(h, p));
    let x = Storage::Bf16.decode(w);
    assert(e.node(15) == Value::Real(exact(x)));
    budget::finite(Storage::Bf16, w);
    budget::zero();
    budget::point(h, p, w, Some(Cut::point(x)), exact(x));
}

} // verus!
