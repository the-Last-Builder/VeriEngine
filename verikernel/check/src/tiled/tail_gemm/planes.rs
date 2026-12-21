//! Map each active lane to the two independent partials it consumes.
use super::expression::*;
use super::geometry::*;
use super::grid::*;
use super::join_contract::*;
use super::join_math::*;
use super::matrix::*;
use super::memory::*;
use super::operand::*;
use super::plan::*;
use super::round::*;
use super::store::*;

verus! {

impl Lane {
    pub open spec fn joining(self) -> bool {
        &&& self.launched() && self.plan.layout(self.g)
        &&& join_spec(&self.g.s, self.plan)
        &&& input_valid(&self.g.s, &self.g.inp)
        &&& self.active()
    }

    pub open spec fn plane(self, k: int) -> Cell {
        Cell { b: 0, pos: seq![k, self.point().row, self.point().col] }
    }

    pub open spec fn flat(self, k: int) -> int {
        (k * self.h().m + self.point().row) * self.h().n + self.point().col
    }

    pub open spec fn partial(self, k: int) -> real {
        val(self.g.bits(self.plane(k)))
    }
}

pub proof fn plane(l: Lane, k: int)
    requires
        l.joining(),
        0 <= k < 2,
    ensures
        ({
            let x = l.plane(k);
            &&& l.g.input(x) && l.g.dtype(x) == Storage::F32
            &&& Storage::F32.finite(l.g.bits(x)) && abs(l.partial(k)) <= 64real
            &&& 0 <= l.flat(k) <= u32::MAX
            &&& l.g.addr(x) == l.g.base_ptr(0) + 4 * l.flat(k)
            &&& 0 <= l.g.addr(x) <= u64::MAX
        }),
        l.flat(0) == l.output_index(),
        l.flat(1) == l.h().m * l.h().n + l.flat(0),
{
    let h = l.h();
    let p = l.point();
    let g = l.g;
    let x = l.plane(k);
    shapes(&g.s, l.plan, g.inp);
    encode(h, l.t);
    assert(seq![2int, h.m, h.n] =~= seq![2int].push(h.m).push(h.n));
    dense(seq![2int], h.m, h.n, Point { split: k, ..p });
    assert(g.input(x));
    span(g, x);
    range(g, l.plan, x);
    let r = p.row;
    let n = h.n;
    let m = h.m;
    assert((m + r) * n == m * n + r * n) by (nonlinear_arith);
    assert(0 <= m * n + r * n + p.col <= u32::MAX && 0 <= r * n + p.col <= u32::MAX)
        by (nonlinear_arith)
        requires
            0 <= r < m <= 4096,
            0 <= p.col < n <= 155648,
    ;
    assert(l.flat(0) == r * n + p.col);
    assert(l.flat(1) == (m + r) * n + p.col);
    if k == 0 {
    } else {
        assert(k == 1);
    }
    assert(0 <= l.flat(k) <= u32::MAX);
    assert(offset(buffer_shape(&g.s, &g.inp, 0), x.pos) == l.flat(k));
    assert(g.addr(x) == g.base_ptr(0) + 4 * l.flat(k));
}

pub proof fn target(l: Lane)
    requires
        l.joining(),
    ensures
        sole(l.g, l.t, l.dst()),
        l.g.target(l.dst(), l.partial(0) + l.partial(1), 1real / 131072real),
        l.g.addr(l.dst()) == l.g.base_ptr(1) + 4 * l.flat(0),
        0 <= l.g.addr(l.dst()) <= u64::MAX,
{
    let g = l.g;
    let p = l.point();
    let q = l.dst().pos;
    output_address(l);
    plane(l, 0);
    evaluation(&g.s, l.plan, g.inp, q);
    let e = Evaluation { inp: g.inp, pos: q, locals: seq![] };
    assert(q =~= seq![p.row, p.col]);
    assert(super::pair::location(e, 0) =~= l.plane(0).pos);
    assert(super::pair::location(e, 1) =~= l.plane(1).pos);
}

} // verus!
