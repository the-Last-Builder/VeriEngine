//! Per-element execution with one common byte offset for the three matrices.
use super::super::code::Op;
use super::super::float::*;
use super::super::trace::*;
use super::reference::*;
use super::*;
use verikernel_model::ir::SpecialReg::*;

verus! {

pub open spec fn launch(l: &CoreLaunch) -> bool {
    &&& l.grid[0] == (DimExpr::Const { val: 96 })
    &&& l.grid[1] == (DimExpr::Dim { dim_id: 0 })
    &&& l.grid[2] == (DimExpr::Const { val: 1 })
    &&& l.block[0] == 128 && l.block[1] == 1 && l.block[2] == 1
}

pub fn check(l: &CoreLaunch) -> (ok: bool)
    ensures
        ok ==> launch(l),
{
    matches!(l.grid[0],DimExpr::Const{val:96}) && matches!(l.grid[1],DimExpr::Dim{dim_id:0})
        && matches!(l.grid[2],DimExpr::Const{val:1}) && l.block[0] == 128 && l.block[1] == 1
        && l.block[2] == 1
}

pub open spec fn owner(p: Shape) -> int {
    p[0] * 12288 + p[1]
}

pub open spec fn position(t: int) -> Shape {
    seq![t / 12288, t % 12288]
}

pub open spec fn layout(h: Grid) -> bool {
    &&& launch(&h.l)
    &&& h.owner == (|p: Shape| owner(p))
    &&& h.keep == (|_: Shape| false)
}

pub proof fn count(h: Grid)
    requires
        launch(&h.l),
        1 <= (h.inp.dims)(0) <= 32768,
    ensures
        h.contexts().len() == (h.inp.dims)(0) * 12288 > 0,
{
    let y = (h.inp.dims)(0);
    assert(g::grid_extent_at(&h.l, &h.inp, 1) == y);
    assert(g::block_threads(&h.l) == 128);
    vstd::arithmetic::mul::lemma_mul_basics(96 * y);
    assert(g::grid_ctas(&h.l, &h.inp) == 96 * y);
}

pub open spec fn setup(h: Grid) -> bool {
    &&& h.bound() && layout(h) && tensors(&h.s) && program::program(&h.p, h.lines())
    &&& 1 <= (h.inp.dims)(0) <= 32768
}

pub proof fn assign(h: Grid)
    requires
        setup(h),
    ensures
        h.assigned(),
{
    count(h);
    rows(h, 2, 0, 12288);
    assert(h.out() == 2);
    assert forall|p: Shape| #[trigger] h.output(p) implies 0 <= (h.owner)(p)
        < h.contexts().len() by {
        assert(inside(shape_of(h, 2), p));
        assert(0 <= p[0] < (h.inp.dims)(0) && 0 <= p[1] < 12288);
    }
    assert(!null_slot_protected_at(&h.s, 2));
}

proof fn locate(h: Grid, t: int)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
    ensures
        ({
            let c = h.contexts()[t].coords;
            let p = position(t);
            &&& p[0] == c.cta_y && p[1] == c.cta_x * 128 + c.tid_x
            &&& lane::unique(h, t, p) && flat(h, h.pos(p)) == t
        }),
{
    count(h);
    rows(h, 2, 0, 12288);
    let gy = (h.inp.dims)(0);
    assert(g::grid_extent_at(&h.l, &h.inp, 1) == gy);
    vstd::arithmetic::div_mod::lemma_small_mod((t / 128 / 96) as nat, gy as nat);
    let p = position(t);
    assert(h.out() == 2);
    cell(h, 2, t / 12288, t % 12288);
    assert forall|q: Shape| #[trigger] h.output(q) && (h.owner)(q) == t implies q == p by {
        assert(inside(shape_of(h, 2), q));
        assert(0 <= q[1] < 12288);
        assert(q =~= p);
    }
}

proof fn addresses(h: Grid, t: int) -> (b: Run)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
    ensures
        ({
            let p = position(t);
            &&& b.valid() && b.src == initial(h, t) && b.pc() == 12
            &&& b.ev().len() == 0 && b.v() == empty_ideal() && b.s().mem == h.mem
            &&& spec_state_reg_counts_match(b.s(), &h.p)
            &&& b.d(0, h.addr(Location { b: 0, p })) && b.d(1, h.addr(Location { b: 1, p }))
            &&& b.d(2, h.addr(h.pos(p)))
        }),
{
    hide(Op::line);
    let p = position(t);
    locate(h, t);
    inputs(h, p);
    let a = address::begin(h, t, 3);
    assert(a.d(0, h.c().params_u64[0] as int));
    assert(a.d(1, h.c().params_u64[1] as int));
    assert(a.d(2, h.c().params_u64[2] as int));
    let a = integer::coordinate(a, 0, CtaIdX);
    let a = integer::coordinate(a, 1, CtaIdY);
    let a = integer::coordinate(a, 2, TidX);
    assert(a.val(0) * 128 + a.val(2) == p[1]);
    let a = integer::mad(a, 2, 0, 128, 2);
    assert(a.val(1) * 12288 + a.val(2) == t);
    let a = integer::mad(a, 2, 1, 12288, 2);
    let a = integer::wide(a, 3, 2, 2);
    let x = Location { b: 0, p };
    let y = Location { b: 1, p };
    assert(h.out() == 2);
    address(h, x);
    address(h, y);
    address(h, h.pos(p));
    assert(a.ptr(0) + a.ptr(3) == h.addr(x));
    assert(a.ptr(1) + a.ptr(3) == h.addr(y));
    assert(a.ptr(2) + a.ptr(3) == h.addr(h.pos(p)));
    let a = integer::plus(a, 0, 0, 3);
    let a = integer::plus(a, 1, 1, 3);
    integer::plus(a, 2, 2, 3)
}

pub proof fn execute(h: Grid, t: int)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
    ensures
        completion::returns(h, t),
{
    hide(Op::line);
    hide(correct);
    locate(h, t);
    let p = position(t);
    inputs(h, p);
    assert(h.out() == 2);
    assert(access_at(&h.s, 0) == Some(Access::In));
    assert(access_at(&h.s, 1) == Some(Access::In));
    let x = Location { b: 0, p };
    let y = Location { b: 1, p };
    let a = addresses(h, t);
    lane::record(h, t, a, x);
    let a = load::widen(h, a, x, 0, 0, 0);
    lane::record(h, t, a, y);
    let a = load::widen(h, a, y, 1, 0, 1);
    assert(lane::clean(h, t, a));
    let a = pipeline::evaluate(h, t, a);
    let (b, w) = store::narrow(h, a, p, 2, 0, 0);
    result(h, p, w, a.bits(0), a.ctx().target_arch);
    lane::narrow(h, t, p, a, b, w);
    finish(h, t, b);
}

} // verus!
