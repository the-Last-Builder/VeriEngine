//! Invert the two-dimensional CTA layout, including the last partially
//! populated row group. No owner is assigned to a tail thread.
use super::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;

verus! {

pub open spec fn launch(l: &CoreLaunch) -> bool {
    &&& l.grid[0] == (DimExpr::Const { val: 128 })
    &&& l.grid[1] == (DimExpr::CdivConst { dim_id: 0, divisor: 4 })
    &&& l.grid[2] == (DimExpr::Const { val: 1 })
    &&& l.block[0] == 32 && l.block[1] == 4 && l.block[2] == 1
}

pub fn check(l: &CoreLaunch) -> (ok: bool)
    ensures
        ok ==> launch(l),
{
    matches!(l.grid[0],DimExpr::Const{val:128})
        && matches!(l.grid[1],DimExpr::CdivConst{dim_id:0,divisor:4})
        && matches!(l.grid[2],DimExpr::Const{val:1}) && l.block[0] == 32 && l.block[1] == 4
        && l.block[2] == 1
}

pub open spec fn owner(p: Shape) -> int {
    ((p[0] / 4) * 128 + p[1] / 32) * 128 + (p[0] % 4) * 32 + p[1] % 32
}

pub open spec fn position(t: int) -> Shape {
    seq![t / 16384 * 4 + (t % 128) / 32, (t / 128) % 128 * 32 + t % 32]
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
        h.contexts().len() == ((h.inp.dims)(0) + 3) / 4 * 16384 > 0,
{
    let y = ((h.inp.dims)(0) + 3) / 4;
    assert(g::grid_extent_at(&h.l, &h.inp, 1) == y);
    assert(g::block_threads(&h.l) == 128);
    lemma_mul_basics(128 * y);
    assert(g::grid_ctas(&h.l, &h.inp) == 128 * y);
}

pub proof fn assign(h: Grid, n: u64)
    requires
        h.bound(),
        layout(h),
        reference::tensors(&h.s, n),
        1 <= (h.inp.dims)(0) <= 32768,
    ensures
        h.assigned(),
{
    count(h);
    rows(h, 2, 0, 4096);
    assert(h.out() == 2);
    assert forall|p: Shape| #[trigger] h.output(p) implies 0 <= (h.owner)(p)
        < h.contexts().len() by {
        assert(inside(shape_of(h, 2), p));
        assert(0 <= p[0] < (h.inp.dims)(0));
        assert(0 <= p[1] < 4096);
    }
    assert(!null_slot_protected_at(&h.s, 2));
}

proof fn inverse(p: Shape)
    requires
        p.len() == 2,
        0 <= p[0] < 32768,
        0 <= p[1] < 4096,
    ensures
        position(owner(p)) == p,
{
    let t = owner(p);
    let block = p[0] / 4 * 128 + p[1] / 32;
    let lane = p[0] % 4 * 32 + p[1] % 32;
    assert(0 <= lane < 128 && 0 <= p[1] / 32 < 128);
    lemma_fundamental_div_mod_converse(t, 128, block, lane);
    lemma_fundamental_div_mod_converse(t / 128, 128, p[0] / 4, p[1] / 32);
    lemma_fundamental_div_mod_converse(t % 128, 32, p[0] % 4, p[1] % 32);
    lemma_fundamental_div_mod_converse(t, 32, block * 4 + p[0] % 4, p[1] % 32);
    lemma_fundamental_div_mod_converse(t, 16384, p[0] / 4, p[1] / 32 * 128 + lane);
    assert(position(t) =~= p);
}

proof fn stripe(t: int)
    requires
        0 <= t < 8192 * 16384,
    ensures
        0 <= position(t)[0] < 32768,
        0 <= position(t)[1] < 4096,
        owner(position(t)) == t,
{
    let p = position(t);
    assert(p[0] / 4 == t / 16384 && p[0] % 4 == (t % 128) / 32);
    assert(p[1] / 32 == (t / 128) % 128 && p[1] % 32 == t % 32);
}

#[verifier::rlimit(20)]
pub proof fn locate(h: Grid, t: int, n: u64)
    requires
        h.bound(),
        layout(h),
        reference::tensors(&h.s, n),
        1 <= (h.inp.dims)(0) <= 32768,
        0 <= t < h.contexts().len(),
    ensures
        ({
            let c = h.contexts()[t].coords;
            let p = position(t);
            &&& p[0] == c.cta_y * 4 + c.tid_y && p[1] == c.cta_x * 32 + c.tid_x
            &&& 0 <= p[0] < 32768 && 0 <= p[1] < 4096
            &&& p[0] < (h.inp.dims)(0) ==> lane::unique(h, t, p)
            &&& p[0] >= (h.inp.dims)(0) ==> forall|q: Shape| #[trigger]
                h.output(q) ==> (h.owner)(q) != t
        }),
{
    count(h);
    rows(h, 2, 0, 4096);
    let gy = ((h.inp.dims)(0) + 3) / 4;
    assert(g::grid_extent_at(&h.l, &h.inp, 1) == gy);
    assert(g::block_threads(&h.l) == 128);
    lemma_small_mod((t / 128 / 128) as nat, gy as nat);
    let c = h.contexts()[t].coords;
    let p = position(t);
    stripe(t);
    assert(p[0] == c.cta_y * 4 + c.tid_y && p[1] == c.cta_x * 32 + c.tid_x);
    assert(h.out() == 2);
    if p[0] < (h.inp.dims)(0) {
        cell(h, 2, p[0], p[1]);
        assert(p =~= seq![p[0], p[1]]);
        assert(owner(p) == t);
    }
    assert forall|q: Shape| #[trigger] h.output(q) && (h.owner)(q) == t implies q == p by {
        assert(inside(shape_of(h, 2), q));
        assert(0 <= q[0] < (h.inp.dims)(0) && 0 <= q[1] < 4096);
        inverse(q);
    }
    if p[0] >= (h.inp.dims)(0) {
        assert(!inside(shape_of(h, 2), p));
    }
}

} // verus!
