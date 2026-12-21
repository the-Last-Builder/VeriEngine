//! Trace the indirect read and compare the loaded slot with the CTA.
//! A successful comparison makes the loaded page a valid state address.
use super::super::code::Op;
use super::super::trace::*;
use super::geometry::*;
use super::mapping::*;
use super::tensors::*;
use super::*;
use verikernel_model::ir::SpecialReg::*;
use verikernel_model::launch::CmpOp;

verus! {

pub open spec fn ready(h: Grid, t: int, a: Run) -> bool {
    &&& active(h, t)
    &&& prefix(h, t, a)
}

pub open spec fn prefix(h: Grid, t: int, a: Run) -> bool {
    let p = position(t);
    &&& a.valid() && a.src == initial(h, t)
    &&& lane::clean(h, t, a) && spec_state_reg_counts_match(a.s(), &h.p)
    &&& a.r(0, heads(h)) && a.r(1, slot(p)) && a.r(2, p[2]) && a.r(3, p[3])
    &&& address::base(h, a, 0) && address::base(h, a, 1) && address::base(h, a, 2)
    &&& address::base(h, a, 6)
}

pub open spec fn guarded(h: Grid, t: int, a: Run) -> bool {
    &&& prefix(h, t, a)
    &&& a.pc() == if active(h, t) {
        16nat
    } else {
        71nat
    }
    &&& a.ev().len() == 0 && a.v() == empty_ideal()
    &&& address::base(h, a, 3) && address::base(h, a, 4) && address::base(h, a, 5)
}

pub proof fn guard(h: Grid, t: int) -> (a: Run)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
    ensures
        guarded(h, t, a),
{
    hide(Op::line);
    hide(tensors::formula);
    hide(well_formed);
    reveal(g::binding);
    coordinate(h, t);
    let a = address::begin(h, t, 7);
    assert(h.l.params@[7].kind is ScalarDim);
    assert(h.base.params_u32.dom().contains(7u32));
    assert(h.base.params_u32[7u32] == heads(h));
    assert(a.ctx().params_u32 == h.base.params_u32);
    assert(a.d(0, h.c().params_u64[0] as int));
    assert(a.d(1, h.c().params_u64[1] as int));
    assert(a.d(2, h.c().params_u64[2] as int));
    assert(a.d(3, h.c().params_u64[3] as int));
    assert(a.d(4, h.c().params_u64[4] as int));
    assert(a.d(5, h.c().params_u64[5] as int));
    assert(a.d(6, h.c().params_u64[6] as int));
    let a = integer::dimension(a, 0, 7);
    let a = integer::coordinate(a, 1, CtaIdX);
    assert(a.val(1) + 16 == slot(position(t)));
    let a = integer::increment(a, 1, 1, 16);
    let a = integer::coordinate(a, 2, CtaIdY);
    let a = integer::coordinate(a, 3, TidX);
    let a = integer::coordinate(a, 4, TidY);
    assert(a.val(2) * 2 + a.val(4) == position(t)[2]);
    let a = integer::mad(a, 2, 2, 2, 4);
    let a = control::compare(a, 0, CmpOp::Lt, 2, 0);
    control::test(a, 0, true, 1, 71)
}

proof fn begin(h: Grid, t: int, start: Run) -> (a: Run)
    requires
        guarded(h, t, start),
        active(h, t),
        setup(h),
        0 <= t < h.contexts().len(),
    ensures
        ready(h, t, a),
        a.pc() == 18,
        a.r(4, pos(h)),
        a.r(5, seqno(h)),
        address::base(h, a, 5),
{
    hide(Op::line);
    hide(tensors::formula);
    hide(well_formed);
    mapping::lookup(h);
    let a = start;
    assert(h.out() == 6);
    assert(access_at(&h.s, 3) == Some(Access::In));
    assert(access_at(&h.s, 4) == Some(Access::In));
    lane::record(h, t, a, scalar(3));
    let a = load::index(h, a, scalar(3), 4, 3);
    lane::record(h, t, a, scalar(4));
    load::index(h, a, scalar(4), 5, 4)
}

proof fn fetch_page(h: Grid, t: int, start: Run) -> (a: Run)
    requires
        guarded(h, t, start),
        active(h, t),
        setup(h),
        0 <= t < h.contexts().len(),
    ensures
        ready(h, t, a),
        a.r(4, pos(h)),
        a.r(6, h.old(page(h))),
        a.pc() == 23,
{
    hide(Op::line);
    hide(tensors::formula);
    hide(well_formed);
    mapping::lookup(h);
    let a = begin(h, t, start);
    bits::page_bits(pos(h));
    let a = control::shift(a, 6, 4, 4);
    assert(a.val(5) * 8 + a.val(6) == flat(h, page(h)));
    let a = integer::mad(a, 6, 5, 8, 6);
    let a = address::compute(h, a, page(h), 7, 6);
    assert(h.out() == 6);
    assert(access_at(&h.s, 5) == Some(Access::In));
    lane::record(h, t, a, page(h));
    load::index(h, a, page(h), 6, 7)
}

pub proof fn route(h: Grid, t: int, start: Run) -> (a: Run)
    requires
        guarded(h, t, start),
        active(h, t),
        setup(h),
        0 <= t < h.contexts().len(),
    ensures
        ready(h, t, a),
        a.r(4, pos(h)),
        a.r(6, target(h)),
        a.pc() == if slot(position(t)) == target(h) {
            27nat
        } else {
            63nat
        },
{
    hide(Op::line);
    hide(tensors::formula);
    hide(well_formed);
    mapping::lookup(h);
    let a = fetch_page(h, t, start);
    bits::page_bits(pos(h));
    let a = control::mask(a, 7, 4, 15);
    assert(a.val(6) * 16 + a.val(7) == target(h));
    let a = integer::mad(a, 6, 6, 16, 7);
    let a = control::compare(a, 1, CmpOp::Eq, 1, 6);
    control::test(a, 1, true, 2, 63)
}

#[verifier::rlimit(30)]
pub proof fn pointer(h: Grid, t: int, a: Run) -> (b: Run)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
        ready(h, t, a),
        a.r(6, target(h)),
        a.r(4, pos(h)),
        a.pc() == if slot(position(t)) == target(h) {
            27nat
        } else {
            63nat
        },
    ensures
        ready(h, t, b),
        b.r(4, pos(h)),
        if slot(position(t)) == target(h) {
            b.pc() == 31 && b.d(8, h.addr(h.pos(position(t))))
        } else {
            b.pc() == 68 && b.d(13, h.addr(h.pos(position(t))))
        },
{
    hide(Op::line);
    hide(tensors::formula);
    locate(h, t);
    let p = position(t);
    tensors::shape(h, p);
    offset_of(h, p);
    if slot(p) == target(h) {
        assert(a.val(6) * a.val(0) + a.val(2) == column(h, p));
        let a = integer::mad_reg(a, 8, 6, 0, 2);
        assert(a.val(8) * 256 + a.val(3) == flat(h, h.pos(p)));
        let a = integer::mad(a, 8, 8, 256, 3);
        address::compute(h, a, h.pos(p), 8, 8)
    } else {
        let a = control::label(a, 2);
        assert(a.val(1) * a.val(0) + a.val(2) == column(h, p));
        let a = integer::mad_reg(a, 12, 1, 0, 2);
        assert(a.val(12) * 256 + a.val(3) == flat(h, h.pos(p)));
        let a = integer::mad(a, 12, 12, 256, 3);
        address::compute(h, a, h.pos(p), 13, 12)
    }
}

} // verus!
