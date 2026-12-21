//! Read the source and, for the rotated half, its partner and angle.
use super::super::code::Op;
use super::super::float::*;
use super::super::trace::*;
use super::geometry::*;
use super::lookup::*;
use super::mapping::*;
use super::reference::*;
use super::tensors::*;
use super::*;
use verikernel_model::launch::CmpOp;

verus! {

pub open spec fn loaded(a: Run, i: u32, x: real) -> bool {
    operand(a, i) && real_at(a, i) == x && exact_at(a, i) == Cut::point(x)
}

pub open spec fn channel(h: Grid, t: int, a: Run) -> bool {
    let p = position(t);
    &&& ready(h, t, a) && a.r(4, pos(h)) && a.d(8, h.addr(h.pos(p)))
    &&& a.f(0, h.old(source(p))) && a.v().regs.get(0) == None
    &&& loaded(a, 0, first(h, p))
}

#[verifier::rlimit(24)]
pub proof fn select(h: Grid, t: int, a: Run) -> (b: Run)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
        ready(h, t, a),
        a.pc() == 31,
        a.r(4, pos(h)),
        a.d(8, h.addr(h.pos(position(t)))),
    ensures
        channel(h, t, b),
        b.pc() == if position(t)[3] < 128 {
            37nat
        } else {
            59nat
        },
{
    hide(Op::line);
    hide(tensors::formula);
    hide(well_formed);
    hide(Storage::decode);
    locate(h, t);
    let p = position(t);
    inputs(h, p);
    let x = source(p);
    assert(h.out() == 6);
    assert(access_at(&h.s, 0) == Some(Access::In));
    assert(a.val(2) * 256 + a.val(3) == flat(h, x));
    let a = integer::mad(a, 9, 2, 256, 3);
    let a = address::compute(h, a, x, 9, 9);
    lane::record(h, t, a, x);
    let a = load::word(h, a, x, 0, 9);
    assert(channel(h, t, a));
    let a = control::limit(a, 2, CmpOp::Lt, 3, 128);
    control::test(a, 2, true, 4, 59)
}

proof fn pair(h: Grid, t: int, a: Run) -> (b: Run)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
        channel(h, t, a),
        a.pc() == 37,
        position(t)[3] < 128,
    ensures
        channel(h, t, b),
        b.pc() == 43,
        loaded(b, 1, other(h, position(t))),
{
    hide(Op::line);
    hide(tensors::formula);
    hide(well_formed);
    hide(Storage::decode);
    locate(h, t);
    let p = position(t);
    inputs(h, p);
    bits::pair_bits(p[3]);
    let x = partner(p);
    assert(h.out() == 6);
    assert(access_at(&h.s, 0) == Some(Access::In));
    let a = integer::increment(a, 10, 3, 64);
    let a = control::mask(a, 10, 10, 127);
    assert(a.val(2) * 256 + a.val(10) == flat(h, x));
    let a = integer::mad(a, 10, 2, 256, 10);
    let a = address::compute(h, a, x, 10, 10);
    lane::record(h, t, a, x);
    load::word(h, a, x, 1, 10)
}

proof fn addresses(h: Grid, t: int, a: Run) -> (b: Run)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
        channel(h, t, a),
        a.pc() == 37,
        position(t)[3] < 128,
    ensures
        channel(h, t, b),
        b.pc() == 49,
        loaded(b, 1, other(h, position(t))),
        b.d(11, h.addr(angle(h, position(t), 1))),
        b.d(12, h.addr(angle(h, position(t), 2))),
{
    hide(Op::line);
    hide(tensors::formula);
    hide(well_formed);
    hide(Storage::decode);
    let a = pair(h, t, a);
    locate(h, t);
    let p = position(t);
    mapping::lookup(h);
    inputs(h, p);
    bits::pair_bits(p[3]);
    let c = angle(h, p, 1);
    let s = angle(h, p, 2);
    let a = control::mask(a, 11, 3, 63);
    assert(a.val(4) * 64 + a.val(11) == flat(h, c));
    let a = integer::mad(a, 11, 4, 64, 11);
    let a = address::compute(h, a, c, 11, 11);
    address::compute(h, a, s, 12, 11)
}

pub proof fn factors(h: Grid, t: int, a: Run) -> (b: Run)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
        channel(h, t, a),
        a.pc() == 37,
        position(t)[3] < 128,
    ensures
        channel(h, t, b),
        b.pc() == 51,
        loaded(b, 1, other(h, position(t))),
        loaded(b, 2, cosine(h, position(t))),
        loaded(b, 3, sine(h, position(t))),
{
    hide(Op::line);
    hide(tensors::formula);
    hide(well_formed);
    hide(Storage::decode);
    let a = addresses(h, t, a);
    locate(h, t);
    let p = position(t);
    inputs(h, p);
    let c = angle(h, p, 1);
    let s = angle(h, p, 2);
    assert(h.out() == 6);
    assert(access_at(&h.s, 1) == Some(Access::In));
    assert(access_at(&h.s, 2) == Some(Access::In));
    lane::record(h, t, a, c);
    let a = load::word(h, a, c, 2, 11);
    lane::record(h, t, a, s);
    load::word(h, a, s, 3, 12)
}

} // verus!
