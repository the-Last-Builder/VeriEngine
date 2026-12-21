//! Each CTA covers a pair of heads and one physical slot. The page-table
//! lookup chooses which slot receives the transformed input.
use super::mapping::*;
use super::tensors::*;
use super::*;
use verikernel_model::machine::*;

verus! {

pub open spec fn launch(l: &CoreLaunch) -> bool {
    &&& l.grid[0] == (DimExpr::Const { val: 256 })
    &&& l.grid[1] == (DimExpr::CdivConst { dim_id: 0, divisor: 2 })
    &&& l.grid[2] == (DimExpr::Const { val: 1 })
    &&& l.block[0] == 256 && l.block[1] == 2 && l.block[2] == 1
}

pub fn check(l: &CoreLaunch) -> (ok: bool)
    ensures
        ok ==> launch(l),
{
    matches!(l.grid[0],DimExpr::Const{val:256})
        && matches!(l.grid[1],DimExpr::CdivConst{dim_id:0,divisor:2})
        && matches!(l.grid[2],DimExpr::Const{val:1}) && l.block[0] == 256 && l.block[1] == 2
        && l.block[2] == 1
}

pub open spec fn owner(p: Shape) -> int {
    ((p[2] / 2 * 256 + slot(p) - 16) * 2 + p[2] % 2) * 256 + p[3]
}

pub open spec fn position(t: int) -> Shape {
    seq![(t / 8192) % 16 + 1, (t / 512) % 16, t / 131072 * 2 + (t / 256) % 2, t % 256]
}

pub open spec fn active(h: Grid, t: int) -> bool {
    position(t)[2] < heads(h)
}

pub open spec fn layout(h: Grid) -> bool {
    &&& launch(&h.l)
    &&& h.owner == (|p: Shape| owner(p))
    &&& h.keep == (|p: Shape| slot(p) != selected(&h.inp))
}

pub open spec fn setup(h: Grid) -> bool {
    &&& h.bound() && layout(h) && tensors(&h.s) && tensors::formula(&h.s)
    &&& 1 <= heads(h) <= 32768 && program::program(&h.p, h.lines())
    &&& spec_labels_unique(h.lines())
    &&& launch::parameters(&h.s, &h.l)
}

pub proof fn count(h: Grid)
    requires
        launch(&h.l),
        1 <= heads(h) <= 32768,
    ensures
        h.contexts().len() == 131072 * ((heads(h) + 1) / 2) > 0,
{
    let y = (heads(h) + 1) / 2;
    assert(g::grid_extent_at(&h.l, &h.inp, 1) == y);
    assert(g::block_threads(&h.l) == 512);
    vstd::arithmetic::mul::lemma_mul_basics(256 * y);
    assert(g::grid_ctas(&h.l, &h.inp) == 256 * y);
}

pub proof fn assign(h: Grid)
    requires
        setup(h),
    ensures
        h.assigned(),
{
    hide(program::program);
    hide(tensors::formula);
    hide(correct);
    count(h);
    lookup(h);
    assert forall|p: Shape| #[trigger] h.output(p) implies 0 <= (h.owner)(p)
        < h.contexts().len() by {
        tensors::shape(h, p);
    }
    assert forall|p: Shape| #[trigger] h.valid(h.pos(p)) && !h.output(p) implies correct(
        &h.s,
        &h.inp,
        p,
        h.old(h.pos(p)),
        None,
    ) by {
        tensors::shape(h, p);
        frame::original(h, p);
    }
}

proof fn split(t: int, n: int)
    requires
        0 <= t < 131072 * n,
        n <= 16384,
    ensures
        t / 512 / 256 == t / 131072 < n,
        (t / 512) % 256 + 16 == slot(position(t)),
        0 <= position(t)[2] < 32768,
        owner(position(t)) == t,
{
    let p = position(t);
    assert(t / 256 == t / 512 * 2 + t / 256 % 2);
    assert(t / 512 == t / 8192 * 16 + t / 512 % 16);
    assert(t / 8192 == t / 131072 * 16 + t / 8192 % 16);
    assert(p[2] / 2 == t / 131072 && p[2] % 2 == t / 256 % 2);
}

proof fn inverse(q: Shape, t: int)
    requires
        q.len() == 4,
        0 < q[0] < 17,
        0 <= q[1] < 16,
        0 <= q[3] < 256,
        owner(q) == t,
    ensures
        q == position(t),
{
    assert(t % 256 == q[3]);
    assert(t / 256 % 2 == q[2] % 2);
    assert(t / 512 == q[2] / 2 * 256 + slot(q) - 16);
    assert(t / 8192 == q[2] / 2 * 16 + q[0] - 1);
    assert(t / 131072 == q[2] / 2);
    assert(q =~= position(t));
}

pub proof fn coordinate(h: Grid, t: int)
    requires
        launch(&h.l),
        1 <= heads(h) <= 32768,
        0 <= t < h.contexts().len(),
    ensures
        ({
            let c = h.contexts()[t].coords;
            let p = position(t);
            &&& slot(p) == c.cta_x + 16 && p[2] == c.cta_y * 2 + c.tid_y && p[3] == c.tid_x
            &&& 0 <= p[2] < 32768
            &&& owner(p) == t
        }),
{
    count(h);
    let y = (heads(h) + 1) / 2;
    assert(g::grid_extent_at(&h.l, &h.inp, 1) == y);
    assert(g::block_threads(&h.l) == 512);
    split(t, y);
    vstd::arithmetic::div_mod::lemma_small_mod((t / 512 / 256) as nat, y as nat);
    let c = h.contexts()[t].coords;
    assert(c.cta_y == t / 131072);
    assert(c.tid_y == (t / 256) % 2);
}

pub proof fn locate(h: Grid, t: int)
    requires
        setup(h),
        0 <= t < h.contexts().len(),
    ensures
        active(h, t) ==> lane::unique(h, t, position(t)) && inside_state(h, position(t))
            && position(t)[0] > 0,
        !active(h, t) ==> forall|q: Shape| #[trigger] h.output(q) ==> (h.owner)(q) != t,
{
    hide(program::program);
    hide(tensors::formula);
    coordinate(h, t);
    let p = position(t);
    tensors::shape(h, p);
    assert forall|q: Shape| #[trigger] h.output(q) && (h.owner)(q) == t implies q == p by {
        tensors::shape(h, q);
        inverse(q, t);
    }
}

} // verus!
