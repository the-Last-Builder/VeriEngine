//! Justify both paths through the K guard before the shared FMA.
use super::arithmetic::*;
use super::floating::*;
use super::grid::*;
use super::index::*;
use super::load::*;
use super::op::*;
use super::operand::*;
use super::plan::*;
use super::round::*;
use super::setup::*;
use super::trace::*;

verus! {

impl Lane {
    pub open spec fn pair(self, z: Trace, i: int) -> bool {
        &&& self.prefix_ok(z, i)
        &&& source(z, 1) && source(z, 2)
        &&& actual(z, 1) == self.term(0, i) && actual(z, 2) == self.term(1, i)
    }
}

pub proof fn read_pair(l: Lane, i: int, z: Trace) -> (u: Trace)
    requires
        l.dot(),
        0 <= i < l.plan.k,
        l.prefix_ok(z, i),
        z.st.pc == 32,
    ensures
        l.pair(u, i),
        u.st.pc == 37,
        u.ev.len() == z.ev.len() + 2,
{
    reveal(Plan::code);
    reveal(Plan::dots);
    let g = l.g;
    let ec = l.ec();
    let a = l.factor(0, i);
    let b = l.factor(1, i);
    operand(l, 0, i);
    operand(l, 1, i);
    let z = pointer(ec, z, Op::Wide(5, 11, 2), 5, i * 2);
    let z = pointer(ec, z, Op::AddPtr(6, 3, 5), 6, g.addr(a));
    let z = pointer(ec, z, Op::AddPtr(7, 4, 5), 7, g.addr(b));
    let z = bf16(g, l.t, z, a, 1, 6);
    assert(g.reads(z.ev));
    let z = bf16(g, l.t, z, b, 2, 7);
    assert(g.reads(z.ev));
    z
}

pub proof fn guarded_pair(l: Lane, i: int, z: Trace) -> (u: Trace)
    requires
        l.dot(),
        0 <= i < l.plan.end,
        l.prefix_ok(z, i),
        z.st.pc == 28,
    ensures
        l.pair(u, i),
        u.st.pc == 38,
        i >= l.plan.k ==> u.ev == z.ev,
        i < l.plan.k ==> u.ev.len() == z.ev.len() + 2,
{
    reveal(Plan::code);
    reveal(Plan::dots);
    let ec = l.ec();
    limits();
    let z = constant(ec, z, 1, 0);
    let z = constant(ec, z, 2, 0);
    let z = compare(ec, z, 2, 11, 13);
    let z = guard(ec, z, 2, 4, 37, i < l.plan.k);
    let y = if i < l.plan.k {
        read_pair(l, i, z)
    } else {
        assert(l.pair(z, i));
        z
    };
    label(ec, y)
}

pub proof fn advance(l: Lane, i: int, z: Trace) -> (u: Trace)
    requires
        l.dot(),
        0 <= i < l.plan.end,
        l.pair(z, i),
        z.st.pc == 38,
    ensures
        l.prefix_ok(u, i + 1),
        u.st.pc == 25,
        u.ev == z.ev,
{
    reveal(Plan::code);
    reveal(Plan::dots);
    let ec = l.ec();
    next_term(l, i);
    let z = accumulate(ec, z, i, l.prefix_sum(i));
    let z = index(ec, z, Op::Inc(11, 11, 1), 11, i + 1);
    jump(ec, z, 2, 25)
}

/// The trace is finite even for the largest symbolic row count.
/// Counting events separately rules out an unobserved tail read.
pub proof fn reduce(l: Lane, i: int, z: Trace) -> (u: Trace)
    requires
        l.dot(),
        0 <= i <= l.plan.end,
        l.prefix_ok(z, i),
        z.st.pc == 25,
    ensures
        l.prefix_ok(u, l.plan.end as int),
        u.st.pc == 42,
        u.ev.len() == z.ev.len() + 2 * (if i < l.plan.k {
            l.plan.k - i
        } else {
            0int
        }),
    decreases l.plan.end - i,
{
    reveal(Plan::code);
    reveal(Plan::dots);
    let ec = l.ec();
    let z = label(ec, z);
    let z = compare(ec, z, 1, 11, 12);
    let z = guard(ec, z, 1, 3, 41, i < l.plan.end);
    if i < l.plan.end {
        let pair = guarded_pair(l, i, z);
        let u = advance(l, i, pair);
        reduce(l, i + 1, u)
    } else {
        label(ec, z)
    }
}

} // verus!
