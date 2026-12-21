//! Coordinates and byte strides in the two BF16 input matrices.
use super::geometry::*;
use super::grid::*;
use super::matrix::*;
use super::memory::*;
use super::plan::*;
use super::store::*;

verus! {

impl Lane {
    pub open spec fn dot(self) -> bool {
        self.launched() && self.plan.dots(self.g) && self.active()
    }

    pub open spec fn height(self, b: u32) -> int {
        if b == 0 {
            self.h().m
        } else {
            self.h().n
        }
    }

    pub open spec fn row(self, b: u32) -> int {
        if b == 0 {
            self.point().row
        } else {
            self.point().col
        }
    }

    pub open spec fn index(self, b: u32) -> int {
        self.row(b) * self.h().splits + self.point().split
    }

    pub open spec fn plane_row(self) -> int {
        self.point().split * self.h().m + self.point().row
    }

    pub open spec fn base(self, b: u32) -> int {
        self.g.base_ptr(b) + self.index(b) * (2 * self.plan.k)
    }

    pub open spec fn output_index(self) -> int {
        self.plane_row() * self.h().n + self.point().col
    }

    pub open spec fn factor(self, b: u32, i: int) -> Cell {
        let pos = if self.plan.splits == 2 {
            super::split_read::location(self.h().pos(self.point()), b, i)
        } else {
            seq![self.row(b), i]
        };
        Cell { b, pos }
    }

    pub open spec fn term(self, b: u32, i: int) -> real {
        if i < self.plan.k {
            Storage::Bf16.decode(self.g.bits(self.factor(b, i)))
        } else {
            0real
        }
    }

    pub open spec fn prefix_sum(self, i: int) -> real {
        self.plan.sum(self.g.inp, self.point(), i)
    }
}

pub proof fn indices(l: Lane)
    requires
        l.launched(),
    ensures
        0 <= l.index(0) < 8192,
        0 <= l.plane_row() < 8192,
        0 <= l.index(1) < 311296,
        0 <= l.output_index() <= u32::MAX,
{
    let h = l.h();
    let p = l.point();
    tile_limits(h);
    encode(h, l.t);
    assert(0 <= p.row < 4096 && 0 <= p.col < 155648);
    if p.split == 0 {
        assert(l.plane_row() == p.row);
    } else {
        assert(p.split == 1);
        assert(p.split * h.m == h.m && p.split * h.n == h.n) by (nonlinear_arith)
            requires
                p.split == 1,
        ;
        assert(l.plane_row() == h.m + p.row);
    }
    if h.splits == 1 {
        assert(l.index(0) == p.row && l.index(1) == p.col);
    } else {
        assert(h.splits == 2);
        assert(l.index(0) == p.row * 2 + p.split && l.index(1) == p.col * 2 + p.split);
    }
    let a = l.plane_row();
    assert(0 <= a < 8192 && 0 <= l.index(1) < 311296);
    assert(0 <= a * h.n < 8192 * 155648) by (nonlinear_arith)
        requires
            0 <= a < 8192,
            0 < h.n <= 155648,
    ;
}

pub proof fn operand(l: Lane, b: u32, i: int)
    requires
        l.dot(),
        b < 2,
        0 <= i < l.plan.k,
    ensures
        ({
            let x = l.factor(b, i);
            let a = l.base(b) + 2 * i;
            &&& l.g.input(x) && l.g.dtype(x) == Storage::Bf16
            &&& Storage::Bf16.finite(l.g.bits(x)) && abs(l.term(b, i)) <= 1real / 64real
            &&& l.g.base_ptr(b) <= l.base(b) <= a <= u64::MAX && l.g.addr(x) == a
        }),
{
    reveal(Plan::dots);
    let h = l.h();
    let p = l.point();
    let g = l.g;
    let x = l.factor(b, i);
    let k = l.plan.k as int;
    indices(l);
    encode(h, l.t);
    if h.splits == 1 {
        assert(p.split == 0);
        let r = Point { split: 0, row: l.row(b), col: i };
        dense(seq![], l.height(b), k, r);
        assert(x.pos == seq![r.row, i]);
        assert(l.index(b) == r.split * l.height(b) + r.row) by (nonlinear_arith)
            requires
                h.splits == 1,
                l.index(b) == r.row * h.splits + p.split,
                p.split == 0,
                r.split == 0,
        ;
        assert(l.plan.input(l.height(b)) =~= seq![].push(l.height(b)).push(k));
        assert(offset(l.plan.input(l.height(b)), x.pos) == (r.split * l.height(b) + r.row) * k + i);
    } else {
        let r = Point { split: l.row(b), row: p.split, col: i };
        dense(seq![l.height(b)], 2, k, r);
        assert(h.pos(p) =~= seq![p.split, p.row, p.col]);
        assert(b == 0 || b == 1);
        assert(x.pos =~= seq![r.split, r.row, i]);
        assert(l.plan.input(l.height(b)) =~= seq![l.height(b)].push(2int).push(k));
        assert(l.index(b) == r.split * 2 + r.row) by (nonlinear_arith)
            requires
                h.splits == 2,
                l.index(b) == r.split * h.splits + r.row,
        ;
        assert(offset(l.plan.input(l.height(b)), x.pos) == (r.split * 2 + r.row) * k + i);
    }
    assert(buffer_shape(&g.s, &g.inp, b as int) == l.plan.input(l.height(b)));
    assert(g.input(x));
    span(g, x);
    assert(offset(l.plan.input(l.height(b)), x.pos) == l.index(b) * k + i);
    assert(g.addr(x) == g.base_ptr(b) + 2 * (l.index(b) * k + i));
    assert(2 * (l.index(b) * k + i) == l.index(b) * (2 * k) + 2 * i) by (nonlinear_arith);
    assert(l.index(b) * (2 * k) >= 0) by (nonlinear_arith)
        requires
            l.index(b) >= 0,
            k > 0,
    ;
}

pub proof fn next_term(l: Lane, i: int)
    requires
        l.dot(),
        0 <= i < l.plan.end,
    ensures
        l.prefix_sum(i + 1) == l.prefix_sum(i) + l.term(0, i) * l.term(1, i),
{
    if i >= l.plan.k {
        assert(l.term(0, i) == 0real);
    } else if l.plan.splits == 2 {
        let a = super::split_read::factors(l.g.inp, l.h().pos(l.point()));
        assert((a.left)(i) == l.term(0, i) && (a.right)(i) == l.term(1, i));
        assert(a.prefix(0, i + 1).x == a.prefix(0, i).x + l.term(0, i) * l.term(1, i));
    } else {
        assert(l.factor(0, i).pos =~= seq![].push(l.point().row).push(i));
        assert(l.factor(1, i).pos =~= seq![].push(l.point().col).push(i));
    }
}

pub proof fn output_address(l: Lane)
    requires
        l.launched(),
        l.plan.layout(l.g),
        l.active(),
    ensures
        sole(l.g, l.t, l.dst()),
        l.g.addr(l.dst()) == l.g.base_ptr(l.dst().b) + l.output_index() * 4,
        0 <= l.g.addr(l.dst()) <= u64::MAX,
{
    writes(l);
    let h = l.h();
    let p = l.point();
    encode(h, l.t);
    dense(h.prefix(h.splits), h.m, h.n, p);
    if h.splits == 1 {
        assert(l.dst().pos =~= seq![p.row, p.col]);
    } else {
        assert(l.dst().pos =~= seq![p.split, p.row, p.col]);
    }
    span(l.g, l.dst());
    assert(l.g.dtype(l.dst()) == Storage::F32);
}

} // verus!
