//! Turn the inverse index map into a total, unique write assignment.
use super::coordinates::*;
use super::domain::*;
use super::inputs;
use super::parameters::*;
use super::prefix::*;
use super::reference::*;
use crate::tiled::tail_gemm::{grid::*, store::*};

verus! {

pub ghost struct Work {
    pub g: Grid,
    pub k: Stage,
    pub t: int,
}

pub open spec fn owner(inp: InputState, k: Stage) -> spec_fn(u32, Shape) -> int {
    |_b: u32, p: Shape| slice(inp, p, k is Parts).thread()
}

impl Work {
    pub open spec fn ec(self) -> Context {
        self.g.lane(self.t)
    }

    pub open spec fn x(self) -> Slice {
        assigned(self.g.inp, self.k, self.t)
    }

    pub open spec fn dst(self, b: u32) -> Cell {
        Cell { b, pos: self.x().at(b as int) }
    }

    pub open spec fn value(self) -> Cell {
        self.dst(self.k.inputs() as u32)
    }

    pub open spec fn stats(self) -> bool {
        self.k is Parts && self.x().row.c == 0
    }

    pub open spec fn ready(self) -> bool {
        let g = self.g;
        let k = self.k;
        &&& g.wf() && k.declares(&g.s) && input_valid(&g.s, &g.inp)
        &&& k.launch(&g.l) && k.room(&g.p) && k.code(g.lines()) && spec_labels_unique(g.lines())
        &&& signature(&g.s, &g.l)
        &&& g.owner == owner(g.inp, k)
        &&& 0 <= self.t < count(g.inp, k)
    }
}

pub proof fn grid_size(g: Grid, k: Stage)
    requires
        k.launch(&g.l),
        1 <= (g.inp.dims)(0) <= 128,
    ensures
        g.ctxs().len() == count(g.inp, k),
        0 < count(g.inp, k),
        gen_grid::grid_extent_at(&g.l, &g.inp, 0) == (g.inp.dims)(0),
        gen_grid::grid_extent_at(&g.l, &g.inp, 1) == 4,
        gen_grid::grid_extent_at(&g.l, &g.inp, 2) == k.z(),
        gen_grid::block_threads(&g.l) == 128,
{
    let m = (g.inp.dims)(0);
    assert(gen_grid::grid_extent_at(&g.l, &g.inp, 0) == m);
    assert(gen_grid::grid_extent_at(&g.l, &g.inp, 2) == k.z());
    assert(m * 4 * k.z() == k.z() * 4 * m) by (nonlinear_arith);
    let nz = k.z();
    assert(0 < nz * 4 * m) by (nonlinear_arith)
        requires
            nz > 0,
            m > 0,
    ;
    assert(gen_grid::grid_ctas(&g.l, &g.inp) == k.z() * 4 * m);
}

proof fn assigned_output(g: Grid, k: Stage, x: Cell)
    requires
        k.declares(&g.s),
        input_valid(&g.s, &g.inp),
        g.output(x),
        g.owner == owner(g.inp, k),
    ensures
        ({
            let t = (g.owner)(x.b, x.pos);
            let y = assigned(g.inp, k, t);
            &&& 0 <= t < count(g.inp, k)
            &&& k.inputs() <= x.b < k.count()
            &&& y.at(x.b as int) == x.pos
            &&& x.b > k.inputs() ==> y.row.c == 0
        }),
{
    let b = x.b as int;
    assert(dim_assignment_ok(&g.s, &g.inp, 0));
    inputs::axes_for(&g.s, k, g.inp, b);
    position(g.inp, k, b, x.pos);
    decode(slice(g.inp, x.pos, k is Parts), k);
}

pub proof fn assemble(g: Grid, k: Stage)
    requires
        k.declares(&g.s),
        k.launch(&g.l),
        g.owner == owner(g.inp, k),
        gen_grid::binding(&g.s, &g.l, &g.inp, g.base, g.mem),
    ensures
        g.wf(),
        g.ctxs().len() == count(g.inp, k),
        input_valid(&g.s, &g.inp),
{
    reveal(Grid::wf);
    reveal(gen_grid::binding);
    assert(dim_assignment_ok(&g.s, &g.inp, 0));
    grid_size(g, k);
    assert forall|b: int| 0 <= b < g.s.domain.buffers@.len() implies {
        &&& access_at(&g.s, b) == Some(Access::In) || (access_at(&g.s, b) == Some(Access::Out)
            && !null_slot_protected_at(&g.s, b) && buffer_dtype_at(&g.s, b) == Storage::F32)
        &&& element::transferable(#[trigger] buffer_dtype_at(&g.s, b))
    } by {
        inputs::axes_for(&g.s, k, g.inp, b);
    }
    assert forall|i: int| 0 <= i < g.s.math.outputs@.len() implies {
        let b = (#[trigger] g.s.math.outputs@[i]).target;
        b < g.s.domain.buffers@.len() && access_at(&g.s, b as int) == Some(Access::Out)
    } by {
        assert(declared(&g.s, k, k.inputs() + i));
    }
    assert forall|x: Cell| #[trigger] g.output(x) implies 0 <= (g.owner)(x.b, x.pos)
        < g.ctxs().len() by {
        assigned_output(g, k, x);
    }
}

pub proof fn locations(l: Work)
    requires
        l.ready(),
    ensures
        1 <= l.x().row.rows() <= 128,
        l.x().fits(l.k),
        l.x().thread() == l.t,
        l.x().cta() == l.t / 128,
        !(l.k is Merge) ==> l.x().legal(&l.g.s, l.k),
        0 <= l.x().z() < l.k.z(),
{
    assert(dim_assignment_ok(&l.g.s, &l.g.inp, 0));
    encode(l.g.inp, l.k, l.t);
}

proof fn destination(l: Work, b: u32)
    requires
        l.ready(),
        l.k.inputs() <= b < l.k.count(),
        b == l.k.inputs() || l.stats(),
    ensures
        l.g.writes(l.t, l.dst(b)),
        l.g.dtype(l.dst(b)) == Storage::F32,
{
    locations(l);
    output_cell(l.x(), l.k, b as int);
    inputs::axes_for(&l.g.s, l.k, l.g.inp, b as int);
}

pub proof fn writes(l: Work)
    requires
        l.ready(),
    ensures
        !l.stats() ==> sole(l.g, l.t, l.value()),
        l.g.writes(l.t, l.value()),
        l.g.dtype(l.value()) == Storage::F32,
        l.stats() ==> l.g.writes(l.t, l.dst(6)) && l.g.writes(l.t, l.dst(7)) && l.g.dtype(l.dst(6))
            == Storage::F32 && l.g.dtype(l.dst(7)) == Storage::F32,
        forall|x: Cell| #[trigger]
            l.g.writes(l.t, x) ==> x == l.value() || l.stats() && (x == l.dst(6) || x == l.dst(7)),
{
    destination(l, l.k.inputs() as u32);
    if l.stats() {
        destination(l, 6);
        destination(l, 7);
    }
    assert forall|x: Cell| #[trigger] l.g.writes(l.t, x) implies x == l.value() || l.stats() && (x
        == l.dst(6) || x == l.dst(7)) by {
        assigned_output(l.g, l.k, x);
        assert(x.b == l.k.inputs() || x.b == 6 || x.b == 7);
    }
}

} // verus!
