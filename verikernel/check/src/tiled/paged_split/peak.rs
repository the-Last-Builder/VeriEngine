//! Maxima in the rounded and exact executions may be attained at different
//! keys. The lower bound for each mass follows from its own witness.
use super::arithmetic::*;
use super::distance::*;
use super::domain::*;
use super::estimate::*;
use super::history::*;
use super::key;
use super::number::*;
use super::ownership::*;
use super::prefix::*;
use super::row::*;
use super::setup::*;
use super::visit::*;
use crate::tiled::tail_gemm::{floating::*, grid::*, index::*, op::*, trace::*};

verus! {

impl Work {
    pub open spec fn score(self, i: int) -> int {
        self.x().row.score(self.ec().ctx.target_arch, i)
    }

    pub open spec fn seen(self, j: int, m: int) -> bool {
        exists|i: int| self.x().lo() <= i < j && val(#[trigger] self.score(i)) == val(m)
    }

    pub open spec fn maximum(self, j: int, m: Float) -> bool {
        let x = self.x();
        &&& m.peak() && m.ideal == x.peak(j)
        &&& j == x.lo() ==> val(m.bits) == -16real
        &&& j > x.lo() ==> self.seen(j, m.bits)
        &&& forall|i: int| x.lo() <= i < j ==> val(#[trigger] self.score(i)) <= val(m.bits)
    }

    pub open spec fn found(self, m: Float) -> bool {
        self.maximum(self.x().hi(), m) && self.seen(self.x().hi(), m.bits)
    }
}

proof fn extend(v: Visit, m: Float, n: Float)
    requires
        v.ok(),
        v.l.maximum(v.j, m),
        n.peak(),
        n.ideal == greater(m.ideal, v.score().ideal),
        val(n.bits) == max(val(m.bits), val(v.score().bits)),
    ensures
        v.l.maximum(v.j + 1, n),
{
    valid(v);
    let l = v.l;
    let j = v.j;
    let x = l.x();
    samples_at(&l.g.s, l.k, v.r(), j);
    score_at(v.r(), v.arch(), j);
    assert(l.score(j) == v.score().bits);
    assert(x.row.data().scores[j] == v.score().ideal);
    assert(x.peak(j + 1) == n.ideal);
    if val(l.score(j)) == val(n.bits) {
        assert(l.seen(j + 1, n.bits));
    } else {
        assert(x.lo() < j);
        let i = choose|i: int| x.lo() <= i < j && val(#[trigger] l.score(i)) == val(m.bits);
        assert(val(l.score(i)) == val(n.bits));
    }
    assert forall|i: int| x.lo() <= i < j + 1 implies val(#[trigger] l.score(i)) <= val(n.bits) by {
        if i < j {
            assert(val(l.score(i)) <= val(m.bits));
        }
    }
}

pub open spec fn search(l: Work, z: Trace, j: int) -> bool {
    l.looping(z, j) && live(z, 0) && l.maximum(j, value(z, 0))
}

proof fn step(v: Visit, z: Trace) -> (u: Trace)
    requires
        v.ok(),
        !v.second,
        v.stage(z, 3),
        search(v.l, z, v.j),
    ensures
        search(v.l, u, v.j + 1),
        u.st.pc == 35,
{
    reveal(Stage::code);
    reveal(super::program::revisit);
    reveal(super::passes::control);
    valid(v);
    dot(v);
    let ec = v.ec();
    let a = key::read(v, z);
    let b = super::arithmetic::maximum(ec, a, 0, 0, 1);
    extend(v, value(a, 0), value(b, 0));
    let c = index(ec, b, Op::Inc(17, 17, 1), 17, v.j + 1);
    jump(ec, c, 1, 35)
}

proof fn walk(l: Work, z: Trace, j: int) -> (u: Trace)
    requires
        l.paged(),
        l.x().lo() <= j <= l.x().hi(),
        z.st.pc == 35,
        search(l, z, j),
    ensures
        search(l, u, l.x().hi()),
        u.st.pc == 70,
    decreases l.x().hi() - j,
{
    let v = Visit { l, second: false, j };
    let a = test(v, z);
    if j == l.x().hi() {
        a
    } else {
        let b = step(v, a);
        walk(l, b, j + 1)
    }
}

pub proof fn execute(l: Work) -> (u: Trace)
    requires
        l.paged(),
    ensures
        l.looping(u, l.x().lo()),
        u.st.pc == 74,
        live(u, 0),
        l.found(value(u, 0)),
        live(u, 5),
        value(u, 5) == raw(0),
        live(u, 6),
        value(u, 6) == raw(0),
{
    reveal(Stage::code);
    reveal(super::program::revisit);
    locations(l);
    segment(&l.g.s, l.k, l.x());
    seeds();
    literal(0xc1800000);
    let ec = l.ec();
    let j = l.x().lo();
    let z = start(l);
    let z = walk(l, z, j);
    let z = label(ec, z);
    let z = constant(ec, z, 5, 0);
    let z = constant(ec, z, 6, 0);
    index(ec, z, Op::Inc(17, 10, 0), 17, j)
}

} // verus!
