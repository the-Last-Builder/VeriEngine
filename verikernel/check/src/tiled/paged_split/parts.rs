//! Store every component of the numerator. Only the first lane continues
//! to the two row-statistic stores. No inactive thread writes a statistic.
use super::accuracy::*;
use super::address::*;
use super::arithmetic::*;
use super::bits::*;
use super::distance::*;
use super::domain::*;
use super::entry::*;
use super::number::*;
use super::output::*;
use super::ownership::*;
use super::prefix::*;
use super::program::*;
use super::publish::*;
use super::reference::*;
use super::rounded::*;
use super::weighted_sum::*;
use crate::tiled::tail_gemm::{grid::*, index::*, op::*, store::*, trace::*};

verus! {

pub open spec fn checked(l: Work, z: Trace, b: u32, d: u32) -> bool {
    defined(z, d) && l.g.value(l.dst(b), word_at(z, d), z.iv.regs.get(d))
}

proof fn meets(l: Work, z: Trace, b: u32, d: u32)
    requires
        l.ready(),
        l.k is Parts,
        reference(&l.g.s, l.k),
        5 <= b < 8,
        live(z, d),
        l.precise(b, value(z, d)),
    ensures
        checked(l, z, b, d),
{
    let a = value(z, d);
    acceptable(l, b, a);
    assert(ideal_f32(a.bits, z.iv.regs.get(d)) == ideal_f32(a.bits, Some(a.ideal)));
}

proof fn outputs(l: Work, z: Trace)
    requires
        l.ready(),
        l.k is Parts,
        reference(&l.g.s, l.k),
        running(l, z, l.x().hi()),
    ensures
        checked(l, z, 5, 5),
        checked(l, z, 6, 0),
        checked(l, z, 7, 6),
{
    locations(l);
    let x = l.x();
    segment(&l.g.s, l.k, x);
    let i = x.hi() - x.lo();
    precision();
    let a = sums(z);
    enlarge(pt(val(a.num.bits)), a.num.ideal, drift(i), 4real);
    enlarge(pt(val(a.mass.bits)), a.mass.ideal, drift(i), 4real);
    meets(l, z, 5, 5);
    meets(l, z, 6, 0);
    meets(l, z, 7, 6);
}

pub open spec fn pending(l: Work, z: Trace) -> bool {
    &&& l.ec().trace_at(z) && spec_state_reg_counts_match(z.st, &l.g.p)
    &&& z.st.r[13] == Some(l.t / 128)
    &&& prefix(l, z, 6)
    &&& checked(l, z, 6, 0) && checked(l, z, 7, 6)
}

proof fn numerator(l: Work) -> (u: Trace)
    requires
        l.ready(),
        l.k is Parts,
        reference(&l.g.s, l.k),
    ensures
        pending(l, u),
        u.st.pc == if l.stats() {
            123nat
        } else {
            131nat
        },
{
    reveal(Stage::code);
    reveal(split_stores);
    locations(l);
    let ec = l.ec();
    let z = super::weighted_sum::execute(l);
    outputs(l, z);
    destination(l, 5);
    begin(l, z);
    let a = address(ec, z, 19, 5, 14, 4);
    let b = publish(l, a, 5, 19, 5);
    let c = first_lane(ec, b);
    guard(ec, c, 6, 11, 131, l.stats())
}

proof fn statistics(l: Work, z: Trace) -> (u: Trace)
    requires
        l.ready(),
        l.k is Parts,
        l.stats(),
        pending(l, z),
        z.st.pc == 123,
    ensures
        l.ec().trace_at(u),
        prefix(l, u, 8),
        u.st.pc == 131,
{
    reveal(Stage::code);
    reveal(split_stores);
    parameters(l);
    let ec = l.ec();
    destination(l, 6);
    destination(l, 7);
    let z = pointer(ec, z, Op::Pointer(20, 6), 20, l.g.base_ptr(6));
    let z = pointer(ec, z, Op::Pointer(21, 7), 21, l.g.base_ptr(7));
    let z = address(ec, z, 22, 20, 13, 4);
    let z = address(ec, z, 23, 21, 13, 4);
    let z = publish(l, z, 6, 22, 0);
    publish(l, z, 7, 23, 6)
}

#[verifier::rlimit(18)]
pub proof fn execute(l: Work) -> (u: Trace)
    requires
        l.ready(),
        l.k is Parts,
        reference(&l.g.s, l.k),
    ensures
        l.g.finished(l.t, u),
{
    hide(common);
    hide(super::passes::pass);
    hide(reference);
    hide(checked);
    hide(Work::precise);
    reveal(Stage::code);
    reveal(split_stores);
    let z = numerator(l);
    let u = if l.stats() {
        statistics(l, z)
    } else {
        z
    };
    complete(l, u);
    finish_label(l.g, l.t, u)
}

} // verus!
