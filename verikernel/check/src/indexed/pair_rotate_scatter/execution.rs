//! Each path publishes exactly one cell. No transformed value reaches the
//! path that restores a non-target slot.
use super::super::code::Op;
use super::super::trace::*;
use super::geometry::*;
use super::lookup::*;
use super::mapping::*;
use super::tensors::*;
use super::*;

verus! {

proof fn restore(h: Grid, t: int, a: Run) -> (b: Run)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
        ready(h, t, a),
        a.pc() == 68,
        a.d(13, h.addr(h.pos(position(t)))),
        slot(position(t)) != target(h),
    ensures
        b.valid(),
        b.src == a.src,
        b.pc() == 70,
        h.lane(t, b.ev(), b.v()),
{
    hide(Op::line);
    hide(tensors::formula);
    hide(correct);
    hide(well_formed);
    locate(h, t);
    let p = position(t);
    tensors::shape(h, p);
    lane::record(h, t, a, h.pos(p));
    let a = load::word(h, a, h.pos(p), 5, 13);
    let b = store::word(h, a, p, 13, 5);
    frame::original(h, p);
    frame::copied(h, p, a);
    assert(b.v().words.get(h.addr(h.pos(p))) == None);
    lane::publish(h, t, p, a, b, h.old(h.pos(p)));
    b
}

proof fn scatter(h: Grid, t: int, a: Run) -> (b: Run)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
        values::channel(h, t, a),
        slot(position(t)) == target(h),
        a.pc() == if position(t)[3] < 128 {
            37nat
        } else {
            59nat
        },
    ensures
        b.valid(),
        b.src == a.src,
        b.pc() == 61,
        h.lane(t, b.ev(), b.v()),
{
    hide(Op::line);
    hide(tensors::formula);
    hide(correct);
    hide(well_formed);
    locate(h, t);
    let p = position(t);
    tensors::shape(h, p);
    assert(!(h.keep)(p));
    if p[3] < 128 {
        let a = rotation::rotate(h, t, a);
        let b = store::word(h, a, p, 8, 2);
        assert(b.v().words.get(h.addr(h.pos(p))) == a.v().regs.get(2));
        lane::publish(h, t, p, a, b, a.bits(2));
        control::jump(b, 5, 61)
    } else {
        let a = control::label(a, 4);
        let b = store::word(h, a, p, 8, 0);
        reference::copy(h, p);
        assert(b.v().words.get(h.addr(h.pos(p))) == None);
        lane::publish(h, t, p, a, b, a.bits(0));
        b
    }
}

proof fn live(h: Grid, t: int, a: Run) -> (b: Run)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
        guarded(h, t, a),
        active(h, t),
    ensures
        b.valid(),
        b.src == a.src,
        b.pc() == 71,
        h.lane(t, b.ev(), b.v()),
{
    hide(Op::line);
    hide(tensors::formula);
    hide(Grid::lane);
    let a = lookup::route(h, t, a);
    let a = lookup::pointer(h, t, a);
    let b = if slot(position(t)) == target(h) {
        let a = values::select(h, t, a);
        let a = scatter(h, t, a);
        let a = control::label(a, 5);
        control::jump(a, 3, 70)
    } else {
        restore(h, t, a)
    };
    control::label(b, 3)
}

pub proof fn execute(h: Grid, t: int)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
    ensures
        completion::returns(h, t),
{
    hide(Op::line);
    hide(tensors::formula);
    locate(h, t);
    let a = guard(h, t);
    let b = if active(h, t) {
        live(h, t, a)
    } else {
        assert(h.lane(t, a.ev(), a.v()));
        a
    };
    let b = control::label(b, 1);
    finish(h, t, b);
}

} // verus!
