//! Physical rows, full warps and owner lanes for the second traversal.
use super::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;

verus! {

pub open spec fn launch(l: &CoreLaunch) -> bool {
    &&& l.grid[0] == (DimExpr::Const { val: 1 })
    &&& l.grid[1] == (DimExpr::Dim { dim_id: 0 })
    &&& l.grid[2] == (DimExpr::Const { val: 1 })
    &&& l.block[0] == 32 && l.block[1] == 1 && l.block[2] == 1
}

pub fn check(l: &CoreLaunch) -> (ok: bool)
    ensures
        ok ==> launch(l),
{
    matches!(l.grid[0],DimExpr::Const{val:1}) && matches!(l.grid[1],DimExpr::Dim{dim_id:0})
        && matches!(l.grid[2],DimExpr::Const{val:1}) && l.block[0] == 32 && l.block[1] == 1
        && l.block[2] == 1
}

pub open spec fn owner(p: Shape) -> int {
    p[0] * 32 + p[1] % 32
}

pub open spec fn layout(h: Grid) -> bool {
    &&& launch(&h.l)
    &&& h.owner == (|p: Shape| owner(p))
    &&& h.keep == (|_: Shape| false)
}

impl Row {
    pub open spec fn ready(self) -> bool {
        &&& self.described() && layout(self.h)
        &&& program::program(self.c, &self.h.p, self.h.lines())
        &&& spec_labels_unique(self.h.lines())
    }

    pub open spec fn members(self) -> Seq<ThreadContext> {
        joint::members(self.h.contexts(), self.i)
    }

    pub open spec fn owns(self, l: int, p: Shape) -> bool {
        self.h.output(p) && (self.h.owner)(p) == self.thread(l)
    }
}

pub proof fn count(h: Grid)
    requires
        launch(&h.l),
        1 <= (h.inp.dims)(0) <= 32768,
    ensures
        h.contexts().len() == 32 * (h.inp.dims)(0) > 0,
{
    let y = (h.inp.dims)(0);
    assert(g::grid_extent_at(&h.l, &h.inp, 1) == y);
    assert(g::block_threads(&h.l) == 32);
    lemma_mul_basics(y);
    assert(g::grid_ctas(&h.l, &h.inp) == y);
}

pub proof fn assign(h: Grid, c: Config)
    requires
        h.bound(),
        tensors(&h.s, c),
        layout(h),
        1 <= (h.inp.dims)(0) <= 32768,
    ensures
        h.assigned(),
{
    count(h);
    assert(h.out() == c.out());
    rows(h, h.out(), 0, c.width as u64);
    assert forall|p: Shape| #[trigger] h.output(p) implies 0 <= (h.owner)(p)
        < h.contexts().len() by {
        assert(inside(shape_of(h, h.out()), p));
        assert(0 <= p[0] < (h.inp.dims)(0));
    }
    assert(!null_slot_protected_at(&h.s, h.out() as int));
}

pub proof fn owned(r: Row, l: int, p: Shape)
    requires
        r.ready(),
        0 <= l < 32,
        r.owns(l, p),
    ensures
        p == r.coords(p[1]),
        0 <= p[1] < r.width(),
        p[1] % 32 == l,
        p[1] == l + 32 * (p[1] / 32),
        0 <= p[1] / 32 < r.c.trips(),
{
    hide(program::program);
    hide(graph::graph);
    let h = r.h;
    rows(h, h.out(), 0, r.c.width as u64);
    assert(inside(shape_of(h, h.out()), p));
    assert(0 <= p[1] < r.width());
    assert(p =~= r.coords(p[1]));
}

pub proof fn locate(r: Row, l: int)
    requires
        r.ready(),
        0 <= l < 32,
    ensures
        ({
            let t = r.thread(l);
            let h = r.h;
            let a = h.contexts()[t];
            let c = a.coords;
            &&& 0 <= t < h.contexts().len()
            &&& r.members().len() == 32 && r.members()[l] == a
            &&& a.params_u32 == h.base.params_u32 && a.params_u64 == h.base.params_u64
            &&& a.target_arch == h.l.target_arch
            &&& c.tid_x == l && c.lane_id == l && c.tid_y == 0 && c.tid_z == 0
            &&& c.cta_x == 0 && c.cta_y == r.i && c.cta_z == 0
            &&& c.ncta_x == 1 && c.ncta_y == (h.inp.dims)(0) && c.ncta_z == 1
        }),
{
    hide(program::program);
    hide(graph::graph);
    let h = r.h;
    count(h);
    let y = (h.inp.dims)(0);
    assert(g::grid_extent_at(&h.l, &h.inp, 1) == y);
    assert(g::block_threads(&h.l) == 32);
    lemma_mul_basics(y);
    lemma_small_mod(r.i as nat, y as nat);
    lemma_basic_div(r.i, y);
    let t = r.thread(l);
    assert(t / 32 == r.i && t % 32 == l);
}

pub proof fn participants(r: Row)
    requires
        r.ready(),
    ensures
        rounds::participants(r.members()),
{
    hide(program::program);
    hide(graph::graph);
    locate(r, 0);
    assert forall|l: int| #![trigger r.members()[l]] 0 <= l < 32 implies {
        let a = r.members()[l];
        let c = a.coords;
        &&& a.params_u32 == r.h.base.params_u32 && a.params_u64 == r.h.base.params_u64
        &&& a.target_arch == r.h.l.target_arch
        &&& c.tid_x == l && c.lane_id == l && c.tid_y == 0 && c.tid_z == 0
        &&& c.cta_x == 0 && c.cta_y == r.i && c.cta_z == 0
        &&& c.ncta_x == 1 && c.ncta_y == (r.h.inp.dims)(0) && c.ncta_z == 1
    } by {
        locate(r, l);
    }
}

} // verus!
