//! One trip through a guarded logical key. Both passes have identical
//! page checks. A trip preserves the accumulators of its enclosing loop.
use super::arithmetic::*;
use super::bits::*;
use super::domain::*;
use super::number::*;
use super::ownership::*;
use super::passes::*;
use super::prefix::*;
use super::row::*;
use super::setup::*;
use super::tensors::*;
use crate::tiled::tail_gemm::{floating::*, grid::*, index::*, load::*, op::*, trace::*};

verus! {

pub ghost struct Visit {
    pub l: Work,
    pub second: bool,
    pub j: int,
}

pub open spec fn same(z: Trace, u: Trace, d: u32) -> bool {
    live(z, d) ==> live(u, d) && value(z, d) == value(u, d)
}

impl Visit {
    pub open spec fn ec(self) -> Context {
        self.l.ec()
    }

    pub open spec fn r(self) -> Row {
        self.l.x().row
    }

    pub open spec fn q(self) -> Pass {
        pass_at(self.second)
    }

    pub open spec fn pc(self) -> usize {
        if self.second {
            74usize
        } else {
            35usize
        }
    }

    pub open spec fn done(self) -> nat {
        if self.second {
            117nat
        } else {
            70nat
        }
    }

    pub open spec fn join(self) -> nat {
        if self.second {
            109nat
        } else {
            66nat
        }
    }

    pub open spec fn keep(self, z: Trace, u: Trace) -> bool {
        same(z, u, 0) && (self.second ==> same(z, u, 5) && same(z, u, 6))
    }

    pub open spec fn ok(self) -> bool {
        self.l.paged() && self.l.x().lo() <= self.j < self.l.x().hi()
    }

    pub open spec fn stage(self, z: Trace, i: int) -> bool {
        self.l.looping(z, self.j) && z.st.pc == self.pc() + i
    }

    pub open spec fn tested(self, z: Trace) -> bool {
        &&& self.stage(z, 12)
        &&& z.st.r[self.q().page as int] == Some(self.r().page(self.j))
        &&& live(z, self.q().score) && value(z, self.q().score) == raw(0)
    }

    pub open spec fn feature(self, z: Trace, d: int) -> bool {
        let q = self.q();
        let i = self.r().block(self.j);
        &&& self.l.looping(z, self.j)
        &&& z.st.r[q.d as int] == Some(d)
        &&& z.st.r[q.page as int] == Some(i)
        &&& z.st.rd[q.keys as int] == Some(self.l.g.base_ptr(1) + i * 256)
    }
}

pub proof fn valid(v: Visit)
    requires
        v.ok(),
    ensures
        0 <= v.j < v.r().end() <= 4096,
        0 <= v.r().page(v.j) < 512,
        0 <= v.r().block(v.j) < 16384,
        pass(v.ec().lines, v.q(), v.pc()),
        v.r().valid(&v.l.g.s, v.l.k),
{
    reveal(Stage::code);
    locations(v.l);
    segment(&v.l.g.s, v.l.k, v.l.x());
    causal(&v.l.g.s, v.l.k, v.r());
    assert(0 <= v.r().page(v.j) < 512);
    if v.second {
    } else {
    }
}

proof fn labels(v: Visit)
    requires
        v.l.paged(),
    ensures
        Op::Label(v.q().done).at(v.ec().lines, v.done() as int),
        Op::Label(v.q().join).at(v.ec().lines, v.join() as int),
        pass(v.ec().lines, v.q(), v.pc()),
{
    reveal(Stage::code);
    reveal(super::program::weighted);
    reveal(super::program::revisit);
    if v.second {
    } else {
    }
}

pub proof fn test(v: Visit, z: Trace) -> (u: Trace)
    requires
        v.l.paged(),
        v.l.x().lo() <= v.j <= v.l.x().hi(),
        v.stage(z, 0),
    ensures
        v.l.looping(u, v.j),
        v.keep(z, u),
        v.j < v.l.x().hi() ==> v.stage(u, 3),
        v.j == v.l.x().hi() ==> u.st.pc == v.done(),
{
    labels(v);
    reveal(control);
    let ec = v.ec();
    let q = v.q();
    let w = label(ec, z);
    let w = compare(ec, w, q.test, 17, 8);
    guard(ec, w, q.test, q.done, v.done(), v.j < v.l.x().hi())
}

proof fn lookup_page(v: Visit, z: Trace) -> (u: Trace)
    requires
        v.ok(),
        v.stage(z, 3),
    ensures
        v.stage(u, 8),
        v.keep(z, u),
        u.st.r[v.q().page as int] == Some(v.r().page(v.j)),
{
    reveal(table);
    valid(v);
    lookup(v.l, v.j);
    parts(v.j);
    let q = v.q();
    let r = v.r();
    let ec = v.ec();
    let w = index(ec, z, Op::Shift(q.page, 17, 4), q.page, v.j / 16);
    let w = index(ec, w, Op::Stride(q.page, 5, 256, q.page), q.page, r.b * 256 + v.j / 16);
    let w = address(ec, w, q.table, 3, q.page, 4);
    integer(v.l.g, v.l.t, w, r.table_cell(v.j), q.page, q.table)
}

proof fn guard_page(v: Visit, z: Trace) -> (u: Trace)
    requires
        v.ok(),
        v.stage(z, 3),
    ensures
        v.tested(u),
        v.keep(z, u),
{
    reveal(table);
    valid(v);
    labels(v);
    seeds();
    let q = v.q();
    let ec = v.ec();
    let w = lookup_page(v, z);
    let w = compare(ec, w, q.valid, q.page, 16);
    let w = constant(ec, w, q.score, 0);
    let w = constant(ec, w, q.value, 0);
    guard(ec, w, q.valid, q.join, v.join(), true)
}

pub proof fn keys(v: Visit, z: Trace) -> (u: Trace)
    requires
        v.ok(),
        v.stage(z, 3),
    ensures
        v.feature(u, 0),
        v.stage(u, 18),
        v.keep(z, u),
        live(u, v.q().score),
        value(u, v.q().score) == raw(0),
{
    reveal(key_address);
    valid(v);
    feature(v.l, 1, v.j, 0);
    parts(v.j);
    let q = v.q();
    let r = v.r();
    let ec = v.ec();
    let w = guard_page(v, z);
    let w = index(ec, w, Op::Mask(q.d, 17, 15), q.d, v.j % 16);
    let w = index(ec, w, Op::Stride(q.page, q.page, 2, 7), q.page, r.page(v.j) * 2 + r.h / 2);
    let w = index(ec, w, Op::Stride(q.page, q.page, 16, q.d), q.page, r.block(v.j));
    let w = address(ec, w, q.keys, 1, q.page, 256);
    index(ec, w, Op::Imm(q.d, 0), q.d, 0)
}

} // verus!
