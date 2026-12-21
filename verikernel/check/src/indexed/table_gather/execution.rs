//! Discharge the two arms of the tail branch against the same row layout.
//! Only the active arm can reach either of the indirect memory transfers.
use super::super::code::Op;
use super::super::trace::*;
use super::geometry::*;
use super::reference::*;
use super::*;
use crate::model_proofs::hardware_packed::*;
use verikernel_model::ir::SpecialReg::*;
use verikernel_model::launch::CmpOp;
use verikernel_model::machine::*;

verus! {

pub open spec fn setup(h: Grid, n: u64) -> bool {
    &&& h.bound()
    &&& geometry::layout(h)
    &&& tensors(&h.s, n)
    &&& program::program(&h.p, h.lines())
    &&& launch::parameters(&h.s, &h.l)
    &&& spec_labels_unique(h.lines())
    &&& 1 <= (h.inp.dims)(0) <= 32768
}

proof fn guard(h: Grid, n: u64, t: int) -> (b: Run)
    requires
        setup(h, n),
        0 <= t < h.contexts().len(),
    ensures
        ({
            let p = position(t);
            &&& b.valid() && b.src == initial(h, t)
            &&& b.pc() == if p[0] < (h.inp.dims)(0) {
                12nat
            } else {
                23nat
            }
            &&& spec_state_reg_counts_match(b.s(), &h.p)
            &&& b.ev().len() == 0 && b.v() == empty_ideal() && b.s().mem == h.mem
            &&& b.r(4, p[0]) && b.r(3, p[1])
            &&& address::base(h, b, 0) && address::base(h, b, 1) && address::base(h, b, 2)
        }),
{
    hide(Op::line);
    hide(well_formed);
    reveal(g::binding);
    locate(h, t, n);
    let a = address::begin(h, t, 3);
    assert(h.l.params@[3].kind is ScalarDim);
    assert(h.base.params_u32.dom().contains(3u32));
    assert(h.base.params_u32[3u32] == (h.inp.dims)(0));
    assert(a.ctx().params_u32 == h.base.params_u32);
    assert(a.d(0, h.c().params_u64[0] as int));
    assert(a.d(1, h.c().params_u64[1] as int));
    assert(a.d(2, h.c().params_u64[2] as int));
    let a = integer::dimension(a, 0, 3);
    let a = integer::coordinate(a, 1, CtaIdX);
    let a = integer::coordinate(a, 2, CtaIdY);
    let a = integer::coordinate(a, 3, TidX);
    let a = integer::coordinate(a, 4, TidY);
    assert(a.val(1) * 32 + a.val(3) == position(t)[1]);
    assert(a.val(2) * 4 + a.val(4) == position(t)[0]);
    let a = integer::mad(a, 3, 1, 32, 3);
    let a = integer::mad(a, 4, 2, 4, 4);
    let a = control::compare(a, 0, CmpOp::Lt, 4, 0);
    control::test(a, 0, true, 1, 23)
}

proof fn copy(h: Grid, n: u64, t: int, a: Run) -> (b: Run)
    requires
        setup(h, n),
        0 <= t < h.contexts().len(),
        lane::unique(h, t, position(t)),
        a.valid(),
        a.src == initial(h, t),
        a.pc() == 12,
        spec_state_reg_counts_match(a.s(), &h.p),
        a.ev().len() == 0,
        a.v() == empty_ideal(),
        a.s().mem == h.mem,
        a.r(4, position(t)[0]),
        a.r(3, position(t)[1]),
        address::base(h, a, 0),
        address::base(h, a, 1),
        address::base(h, a, 2),
    ensures
        b.valid(),
        b.src == a.src,
        b.pc() == 23,
        h.lane(t, b.ev(), b.v()),
{
    hide(Op::line);
    hide(correct);
    hide(well_formed);
    let p = position(t);
    let i = index(p[0]);
    let x = source(h, p);
    lookup(h, n, p);
    assert(h.out() == 2);
    assert(access_at(&h.s, 0) == Some(Access::In));
    assert(access_at(&h.s, 1) == Some(Access::In));
    let a = address::compute(h, a, i, 3, 4);
    lane::record(h, t, a, i);
    let a = load::index(h, a, i, 5, 3);
    assert(lane::clean(h, t, a));
    address(h, x);
    assert(a.val(5) * 4096 + a.val(3) == flat(h, x));
    let a = integer::mad(a, 5, 5, 4096, 3);
    let a = address::compute(h, a, x, 4, 5);
    lane::record(h, t, a, x);
    let a = load::widen(h, a, x, 0, 0, 4);
    assert(lane::clean(h, t, a));
    address(h, h.pos(p));
    assert(a.val(4) * 4096 + a.val(3) == flat(h, h.pos(p)));
    let a = integer::mad(a, 5, 4, 4096, 3);
    let a = address::compute(h, a, h.pos(p), 5, 5);
    budget::finite(Storage::Bf16, h.old(x));
    let (b, w) = store::narrow(h, a, p, 5, 0, 0);
    lemma_exact(a.ctx().target_arch, a.bits(0), w, h.old(x));
    result(h, n, p, w);
    lane::narrow(h, t, p, a, b, w);
    b
}

pub proof fn execute(h: Grid, n: u64, t: int)
    requires
        setup(h, n),
        0 <= t < h.contexts().len(),
    ensures
        completion::returns(h, t),
{
    hide(Op::line);
    locate(h, t, n);
    let a = guard(h, n, t);
    let b = if position(t)[0] < (h.inp.dims)(0) {
        copy(h, n, t, a)
    } else {
        assert(h.lane(t, a.ev(), a.v()));
        a
    };
    let b = control::label(b, 1);
    finish(h, t, b);
}

} // verus!
