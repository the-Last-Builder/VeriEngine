//! The six-node expression emitted for a pointwise read of a matrix.
use super::formula::{Node::*, *};
use super::*;
use verimath_model::opspec::BinaryOp::{Add, Mul};

verus! {

pub open spec fn pointwise(s: &OpSpec, k: u32, b: u32) -> bool {
    &&& k <= u32::MAX - 5
    &&& has(s, k, Axis(0))
    &&& has(s, (k + 1) as u32, Length(b, 1))
    &&& has(s, (k + 2) as u32, Binary(Mul, k, (k + 1) as u32))
    &&& has(s, (k + 3) as u32, Axis(1))
    &&& has(s, (k + 4) as u32, Binary(Add, (k + 2) as u32, (k + 3) as u32))
    &&& has(s, (k + 5) as u32, Read(b, (k + 4) as u32))
}

pub fn matches(s: &OpSpec, k: u32, b: u32) -> (ok: bool)
    ensures
        ok ==> pointwise(s, k, b),
{
    k <= u32::MAX - 5 && check(s, k, Axis(0)) && check(s, k + 1, Length(b, 1)) && check(
        s,
        k + 2,
        Binary(Mul, k, k + 1),
    ) && check(s, k + 3, Axis(1)) && check(s, k + 4, Binary(Add, k + 2, k + 3)) && check(
        s,
        k + 5,
        Read(b, k + 4),
    )
}

pub proof fn evaluate(e: Evaluation, k: u32, b: u32)
    requires
        e.grid.bound(),
        pointwise(&e.grid.s, k, b),
        e.coords.len() == 2,
        e.grid.valid(Location { b, p: e.coords }),
        readable_buffer(&e.grid.s, b as int),
        element::supported(buffer_dtype_at(&e.grid.s, b as int)),
    ensures
        ({
            let w = e.grid.old(Location { b, p: e.coords });
            let d = buffer_dtype_at(&e.grid.s, b as int);
            e.node((k + 5) as u32) == Value::Real(exact(d.decode(w)))
        }),
{
    hide(eval_node);
    let h = e.grid;
    let p = e.coords;
    let x = Location { b, p };
    let sh = layout::shape_of(h, b);
    assert(inside(sh, p));
    assert(0 <= p[0] < sh[0] && 0 <= p[1] < sh[1]);
    layout::cell(h, b, p[0], p[1]);
    assert(p =~= seq![p[0], p[1]]);
    axis(e, k, 0);
    length(e, (k + 1) as u32, b, 1);
    binary(e, (k + 2) as u32, Mul, k, (k + 1) as u32);
    axis(e, (k + 3) as u32, 1);
    binary(e, (k + 4) as u32, Add, (k + 2) as u32, (k + 3) as u32);
    assert(e.node((k + 4) as u32) == Value::Int(layout::flat(h, x)));
    read(e, (k + 5) as u32, (k + 4) as u32, x);
}

} // verus!
