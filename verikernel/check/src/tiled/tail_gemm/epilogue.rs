//! Final row guard, precise write domain and numerical contract.
use super::arithmetic::*;
use super::floating::*;
use super::formula::*;
use super::geometry::*;
use super::grid::*;
use super::guarded::*;
use super::index::*;
use super::matrix::*;
use super::operand::*;
use super::plan::*;
use super::round::*;
use super::setup::*;
use super::store::*;
use super::trace::*;

verus! {

pub proof fn inactive(l: Lane, z: Trace) -> (u: Trace)
    requires
        l.launched(),
        l.plan.layout(l.g),
        l.plan.k > 0,
        !l.active(),
        l.before_branch(z),
    ensures
        l.g.finished(l.t, u),
        u.ev.len() == 0,
{
    reveal(Plan::code);
    writes(l);
    let ec = l.ec();
    let z = guard(ec, z, 0, 1, 42, false);
    let z = label(ec, z);
    let z = guard(ec, z, 0, 5, 47, false);
    empty(l.g, l.t, z);
    let u = finish_label(l.g, l.t, z);
    u
}

proof fn correct(l: Lane, z: Trace)
    requires
        l.dot(),
        l.prefix_ok(z, l.plan.end as int),
    ensures
        defined(z, 0),
        l.g.value(l.dst(), word_at(z, 0), z.iv.regs.get(0)),
{
    reveal(Plan::dots);
    let i = l.plan.end as int;
    let p = l.point();
    encode(l.h(), l.t);
    let y = l.prefix_sum(i);
    assert(l.g.target(l.dst(), y, budget(i)));
    assert(ideal_f32(word_at(z, 0), z.iv.regs.get(0)) == Some(Cut::point(y)));
    meets(l.g, l.dst(), y, word_at(z, 0), z.iv.regs.get(0), budget(i));
}

pub proof fn write(l: Lane, z: Trace) -> (u: Trace)
    requires
        l.dot(),
        l.plan.layout(l.g),
        l.prefix_ok(z, l.plan.end as int),
        z.st.pc == 42,
    ensures
        l.g.finished(l.t, u),
{
    reveal(Plan::code);
    reveal(Plan::dots);
    let ec = l.ec();
    output_address(l);
    indices(l);
    correct(l, z);
    let z = label(ec, z);
    let z = guard(ec, z, 0, 5, 47, true);
    let z = address(ec, z, 8, 2, 10, 4);
    let z = one(l.g, l.t, z, l.dst(), 8, 0);
    finish_label(l.g, l.t, z)
}

pub proof fn execute(l: Lane) -> (u: Trace)
    requires
        l.launched(),
        l.plan.layout(l.g),
        l.plan.dots(l.g),
    ensures
        l.g.finished(l.t, u),
{
    reveal(Plan::dots);
    let z = prepare(l);
    if l.active() {
        let z = enter(l, z);
        let z = reduce(l, 0, z);
        write(l, z)
    } else {
        inactive(l, z)
    }
}

} // verus!
