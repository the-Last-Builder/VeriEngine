//! Guarded second stage. Only the two addends for the selected [row, col]
//! enter the dataflow of the single output store.
use super::arithmetic::*;
use super::floating::*;
use super::formula::*;
use super::grid::*;
use super::index::*;
use super::join_contract::*;
use super::load::*;
use super::matrix::*;
use super::op::*;
use super::plan::*;
use super::planes::*;
use super::prologue::*;
use super::store::*;
use super::trace::*;

verus! {

pub open spec fn pointers(l: Lane, z: Trace) -> bool {
    &&& l.ec().trace_at(z)
    &&& spec_state_reg_counts_match(z.st, &l.g.p)
    &&& z.st.mem == l.g.mem && z.iv.words == Map::<int, Cut>::empty() && z.ev.len() == 0
    &&& z.st.pc == 20
    &&& z.st.rd[2] == Some(l.g.addr(l.plane(0)))
    &&& z.st.rd[3] == Some(l.g.addr(l.plane(1)))
    &&& z.st.rd[4] == Some(l.g.addr(l.dst()))
}

#[verifier::rlimit(30)]
proof fn addresses(l: Lane, z: Trace) -> (u: Trace)
    requires
        l.joining(),
        l.prefix(z),
        l.pointers(),
    ensures
        pointers(l, u),
{
    reveal(Plan::code);
    let ec = l.ec();
    let g = l.g;
    let n = l.plan.n;
    plane(l, 0);
    plane(l, 1);
    super::planes::target(l);
    let z = guard(ec, z, 0, 1, 24, true);
    let z = pointer(ec, z, Op::Pointer(0, 0), 0, g.base_ptr(0));
    let z = pointer(ec, z, Op::Pointer(1, 1), 1, g.base_ptr(1));
    let z = index(ec, z, Op::Stride(8, 7, n, 6), 8, l.flat(0));
    let z = index(ec, z, Op::Stride(9, 0, n, 8), 9, l.flat(1));
    let z = address(ec, z, 2, 0, 8, 4);
    let z = address(ec, z, 3, 0, 9, 4);
    address(ec, z, 4, 1, 8, 4)
}

proof fn add_store(l: Lane, z: Trace) -> (u: Trace)
    requires
        l.joining(),
        pointers(l, z),
    ensures
        done(l.g, l.t, u),
        u.st.pc == 24,
        u.ev.len() == 3,
{
    reveal(Plan::code);
    let ec = l.ec();
    let g = l.g;
    plane(l, 0);
    plane(l, 1);
    super::planes::target(l);
    let z = real32(g, l.t, z, l.plane(0), 0, 2);
    assert(g.reads(z.ev));
    let z = real32(g, l.t, z, l.plane(1), 1, 3);
    assert(g.reads(z.ev));
    assert(actual(z, 0) == l.partial(0) && actual(z, 1) == l.partial(1));
    let z = join(ec, z);
    let y = l.partial(0) + l.partial(1);
    meets(g, l.dst(), y, word_at(z, 0), z.iv.regs.get(0), 1real / 131072real);
    one(g, l.t, z, l.dst(), 4, 0)
}

pub proof fn execute(l: Lane) -> (u: Trace)
    requires
        l.launched(),
        l.plan.layout(l.g),
        join_spec(&l.g.s, l.plan),
        input_valid(&l.g.s, &l.g.inp),
    ensures
        l.g.finished(l.t, u),
        u.ev.len() == if l.active() {
            3nat
        } else {
            0nat
        },
{
    reveal(Plan::code);
    let z = prologue(l);
    let z = if l.active() {
        let u = addresses(l, z);
        add_store(l, u)
    } else {
        writes(l);
        let u = guard(l.ec(), z, 0, 1, 24, false);
        empty(l.g, l.t, u);
        u
    };
    finish_label(l.g, l.t, z)
}

} // verus!
