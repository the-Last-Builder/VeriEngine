//! The same sequence and position determine the physical destination for
//! all heads, even if different logical pages alias in the page table.
use super::super::formula as expr;
use super::tensors::*;
use super::*;
use verimath_check::verigraph::lemmas::*;
use verimath_model::opspec::BinaryOp::*;

verus! {

pub open spec fn scalar(b: u32) -> Location {
    Location { b, p: seq![0int] }
}

pub open spec fn pos(h: Grid) -> int {
    h.old(scalar(3))
}

pub open spec fn seqno(h: Grid) -> int {
    h.old(scalar(4))
}

pub open spec fn page(h: Grid) -> Location {
    entry(5, seqno(h), pos(h) / 16)
}

pub open spec fn selected(inp: &InputState) -> int {
    let i = old_bits(inp, 3, seq![0int]);
    let j = old_bits(inp, 4, seq![0int]);
    old_bits(inp, 5, seq![j, i / 16]) * 16 + i % 16
}

pub open spec fn target(h: Grid) -> int {
    selected(&h.inp)
}

pub proof fn lookup(h: Grid)
    requires
        h.bound(),
        tensors(&h.s),
    ensures
        h.valid(scalar(3)),
        h.valid(scalar(4)),
        h.valid(page(h)),
        flat(h, scalar(3)) == 0,
        flat(h, scalar(4)) == 0,
        h.addr(scalar(3)) == h.c().params_u64[3],
        h.addr(scalar(4)) == h.c().params_u64[4],
        0 <= pos(h) < 128,
        0 <= seqno(h) < 8,
        flat(h, page(h)) == seqno(h) * 8 + pos(h) / 16,
        1 <= h.old(page(h)) <= 16,
        target(h) == h.old(page(h)) * 16 + pos(h) % 16,
        16 <= target(h) < 272,
{
    vector(h, 3, 1);
    vector(h, 4, 1);
    singleton(h, 3, 0);
    singleton(h, 4, 0);
    assert(access_at(&h.s, 3) == Some(Access::In));
    assert(access_at(&h.s, 4) == Some(Access::In));
    assert(access_at(&h.s, 5) == Some(Access::In));
    domain::read(h, scalar(3), 0, 127);
    domain::read(h, scalar(4), 0, 7);
    rows(h, 5, 8, 8);
    cell(h, 5, seqno(h), pos(h) / 16);
    domain::read(h, page(h), 1, 16);
}

pub proof fn condition(h: Grid, p: Shape)
    requires
        h.bound(),
        tensors(&h.s),
        tensors::formula(&h.s),
        h.valid(h.pos(p)),
    ensures
        expr::evaluation(h, p).node(99) == Value::Bool(slot(p) == target(h)),
        expr::evaluation(h, p).node(44) == Value::Int(pos(h)),
{
    hide(eval_node);
    tensors::shape(h, p);
    lookup(h);
    let e = expr::evaluation(h, p);
    assert(access_at(&h.s, 3) == Some(Access::In));
    assert(access_at(&h.s, 4) == Some(Access::In));
    assert(access_at(&h.s, 5) == Some(Access::In));
    expr::integer(e, 43, 0);
    expr::read(e, 44, 43, scalar(3));
    expr::integer(e, 45, 0);
    expr::read(e, 46, 45, scalar(4));
    expr::integer(e, 47, 16);
    expr::binary(e, 48, FloorDiv, 44, 47);
    lemma_int_floor_div(pos(h), 16);
    assert(e.node(48) == Value::Int(pos(h) / 16));
    expr::integer(e, 49, 8);
    expr::binary(e, 50, Mul, 46, 49);
    expr::binary(e, 51, Add, 50, 48);
    expr::read(e, 52, 51, page(h));
    expr::integer(e, 53, 16);
    expr::binary(e, 54, Mul, 52, 53);
    expr::integer(e, 55, 16);
    expr::binary(e, 56, Mod, 44, 55);
    expr::binary(e, 57, Add, 54, 56);
    assert(e.node(57) == Value::Int(target(h)));
    expr::axis(e, 58, 0);
    expr::integer(e, 59, 16);
    expr::binary(e, 60, Mul, 58, 59);
    expr::axis(e, 61, 1);
    expr::binary(e, 62, Add, 60, 61);
    expr::binary(e, 99, Eq, 62, 57);
}

} // verus!
