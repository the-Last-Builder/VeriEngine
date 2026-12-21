//! Link row/column ownership to output tensors and dynamic thread contexts.
use super::geometry::*;
use super::grid::*;
use super::plan::*;
use super::store::*;

verus! {

impl Plan {
    pub open spec fn output(self) -> u32 {
        (self.params() - 1) as u32
    }

    pub open spec fn matrix(self, g: Grid) -> bool {
        let s = &g.s;
        let b = self.output();
        &&& self.tile(g.inp).valid()
        &&& s.domain.dims@.len() == 1 && s.domain.buffers@.len() == self.params()
        &&& s.numerics.min_acc_dtype == Storage::F32
        &&& s.math.outputs@.len() == 1 && s.math.outputs@[0].target == b
        &&& buffer_shape(s, &g.inp, b as int) == self.tile(g.inp).output()
        &&& access_at(s, b as int) == Some(Access::Out) && !null_slot_protected_at(s, b as int)
        &&& buffer_dtype_at(s, b as int) == Storage::F32
        &&& access_at(s, 0) == Some(Access::In)
        &&& if self.k == 0 {
            buffer_dtype_at(s, 0) == Storage::F32
        } else {
            access_at(s, 1) == Some(Access::In) && buffer_dtype_at(s, 0) == Storage::Bf16
                && buffer_dtype_at(s, 1) == Storage::Bf16
        }
    }

    pub open spec fn layout(self, g: Grid) -> bool {
        &&& self.matrix(g)
        &&& self.launch(&g.l)
        &&& self.room(&g.p)
        &&& self.code(g.lines())
        &&& g.owner == (|_b: u32, q: Shape| self.tile(g.inp).owner(q))
        &&& spec_labels_unique(g.lines())
    }
}

proof fn output_position(g: Grid, p: Plan, x: Cell)
    requires
        p.layout(g),
        g.output(x),
    ensures
        x.b == p.output(),
        inside(p.tile(g.inp).output(), x.pos),
        0 <= (g.owner)(x.b, x.pos) < p.tile(g.inp).count(),
        ({
            let h = p.tile(g.inp);
            let y = h.point((g.owner)(x.b, x.pos));
            h.pos(y) == x.pos && y.row < h.m
        }),
{
    assert(x.b == p.output());
    cell_owner(p.tile(g.inp), x.pos);
}

pub proof fn assemble(g: Grid, p: Plan)
    requires
        p.layout(g),
        gen_grid::binding(&g.s, &g.l, &g.inp, g.base, g.mem),
    ensures
        g.wf(),
        g.ctxs().len() == p.tile(g.inp).count(),
{
    reveal(Grid::wf);
    size_of_grid(g, p);
    tile_limits(p.tile(g.inp));
    assert forall|b: int| 0 <= b < g.s.domain.buffers@.len() implies {
        &&& access_at(&g.s, b) == Some(Access::In) || (access_at(&g.s, b) == Some(Access::Out)
            && !null_slot_protected_at(&g.s, b) && buffer_dtype_at(&g.s, b) == Storage::F32)
        &&& element::transferable(#[trigger] buffer_dtype_at(&g.s, b))
    } by {
        assert(b == 0 || b == 1 || b == p.output());
    }
    assert forall|x: Cell| #[trigger] g.output(x) implies 0 <= (g.owner)(x.b, x.pos)
        < g.ctxs().len() by {
        output_position(g, p, x);
    }
}

pub proof fn writes(l: Lane)
    requires
        l.plan.layout(l.g),
        0 <= l.t < l.h().count(),
    ensures
        l.active() ==> sole(l.g, l.t, l.dst()),
        !l.active() ==> forall|x: Cell| !#[trigger] l.g.writes(l.t, x),
{
    let g = l.g;
    let p = l.plan;
    assert forall|x: Cell| #[trigger] g.writes(l.t, x) implies l.active() && x == l.dst() by {
        output_position(g, p, x);
    }
    if l.active() {
        owner_cell(l.h(), l.t);
        assert(g.output(l.dst()));
        assert((g.owner)(l.dst().b, l.dst().pos) == l.t);
    }
}

/// Rank two and rank three have the same row-major stride computation.
/// Keep the row-stride product in mathematical integers until the wide multiply.
pub proof fn dense(prefix: Shape, m: int, n: int, p: Point)
    requires
        0 <= p.row < m,
        0 <= p.col < n,
        prefix == seq![] && p.split == 0 || prefix.len() == 1 && 0 <= p.split < prefix[0],
    ensures
        ({
            let sh = prefix.push(m).push(n);
            let q = if prefix.len() == 0 {
                seq![p.row, p.col]
            } else {
                seq![p.split, p.row, p.col]
            };
            &&& inside(sh, q)
            &&& offset(sh, q) == (p.split * m + p.row) * n + p.col
        }),
{
    reveal_with_fuel(size, 4);
    reveal_with_fuel(offset, 4);
    let sh = prefix.push(m).push(n);
    let q = if prefix.len() == 0 {
        seq![p.row, p.col]
    } else {
        seq![p.split, p.row, p.col]
    };
    assert forall|i: int| 0 <= i < sh.len() implies 0 <= #[trigger] q[i] < sh[i] by {
        assert(i == 0 || i == 1 || i == 2);
    }
    assert(inside(sh, q));
    let mat = seq![m, n];
    let rc = seq![p.row, p.col];
    assert(mat.skip(1) =~= seq![n]);
    assert(rc.skip(1) =~= seq![p.col]);
    assert(seq![n].skip(1) =~= seq![]);
    assert(seq![p.col].skip(1) =~= seq![]);
    assert(size(seq![]) == 1);
    assert(offset(seq![n], seq![p.col]) == p.col);
    assert(seq![n][0] == n);
    assert((n as nat) == n);
    assert(size(seq![n]) == (seq![n][0] as nat) * size(seq![n].skip(1)));
    assert(size(seq![n]) == n);
    assert(size(mat) == m * n);
    assert(offset(mat, rc) == p.row * n + p.col);
    if prefix.len() == 0 {
        assert(sh =~= mat && q =~= rc);
        assert(p.split == 0);
    } else {
        assert(sh.skip(1) =~= mat);
        assert(q.skip(1) =~= rc);
        assert(offset(sh, q) == p.split * (m * n) + p.row * n + p.col);
        assert(p.split * (m * n) + p.row * n == (p.split * m + p.row) * n) by (nonlinear_arith);
    }
}

} // verus!
