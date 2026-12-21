//! Each pair of F32 registers reads both splits of one statistic or value.
use super::address::*;
use super::arithmetic::*;
use super::domain::*;
use super::entry::*;
use super::inputs;
use super::materialized::*;
use super::merge::*;
use super::merge_code::*;
use super::number::*;
use super::ownership::*;
use super::split_index;
use crate::tiled::tail_gemm::{grid::*, index::*, load::*, op::*};

verus! {

pub open spec fn buffer(i: u32) -> u32 {
    if i < 2 {
        1u32
    } else if i < 4 {
        0u32
    } else {
        2u32
    }
}

pub open spec fn stride(i: u32) -> u32 {
    ((if 2 <= i < 4 {
        7int
    } else {
        5int
    }) + i as int % 2) as u32
}

impl Work {
    pub open spec fn pair(self) -> Pair {
        pair(self.g.inp, self.x().pos())
    }

    pub open spec fn operand(self, i: u32) -> Float {
        raw(word(self.g.inp, self.x().pos(), i as int % 2, buffer(i) as int))
    }

    pub open spec fn merging(self, z: Trace) -> bool {
        &&& self.reading(z)
        &&& z.st.r[7] == Some(self.t)
        &&& self.base(z, 3)
    }
}

pub open spec fn loaded(l: Work, z: Trace, i: int) -> bool {
    &&& l.merging(z)
    &&& z.st.pc == 14 + 3 * i
    &&& l.base(z, 0) && l.base(z, 1) && l.base(z, 2)
    &&& z.st.r[5] == Some(l.t / 128)
    &&& z.st.r[6] == Some(8 * l.x().row.rows() + l.t / 128)
    &&& z.st.r[8] == Some(8 * l.x().row.rows() * 128 + l.t)
    &&& forall|j: u32| j < i ==> #[trigger] live(z, j) && value(z, j) == l.operand(j)
}

#[verifier::rlimit(24)]
proof fn prepare(l: Work) -> (u: Trace)
    requires
        l.ready(),
        l.k is Merge,
    ensures
        loaded(l, u, 0),
{
    reveal(Stage::code);
    reveal(offsets);
    locations(l);
    let ec = l.ec();
    let z = enter(l);
    let r = l.x().row;
    let i = l.x().cta();
    let j = i + 8 * r.rows();
    assert(l.x().z() == r.b);
    assert(0 <= l.t < 131072);
    assert(i == (r.b * 4 + r.h) * r.rows() + r.i);
    assert(0 <= i < 1024);
    let z = index(ec, z, Op::Stride(5, 3, 4, 2), 5, r.b * 4 + r.h);
    let z = index(ec, z, Op::Mad(5, 5, 0, 1), 5, i);
    let z = index(ec, z, Op::Stride(6, 0, 8, 5), 6, j);
    let z = index(ec, z, Op::Stride(7, 5, 128, 4), 7, l.t);
    index(ec, z, Op::Stride(8, 6, 128, 4), 8, j * 128 + r.c)
}

proof fn instruction(ls: Seq<FlatPtxLine>, i: u32)
    requires
        combine(ls),
        i < 6,
    ensures
        ({
            let pc = 14 + 3 * (i as int);
            let d = (i + 4) as u32;
            &&& address_ops(ls, pc, d, buffer(i), stride(i), 4)
            &&& Op::Read(i, d).at(ls, pc + 2)
        }),
{
    reveal(loads);
    if i == 0 {
    } else if i == 1 {
    } else if i == 2 {
    } else if i == 3 {
    } else if i == 4 {
    } else {
    }
}

proof fn next(l: Work, z: Trace, i: u32) -> (u: Trace)
    requires
        l.ready(),
        l.k is Merge,
        loaded(l, z, i as int),
        i < 6,
    ensures
        loaded(l, u, i + 1),
{
    reveal(Stage::code);
    instruction(l.g.lines(), i);
    locations(l);
    let p = l.x().pos();
    let b = buffer(i);
    let part = i as int % 2;
    let r = stride(i);
    let d = (4 + i) as u32;
    let x = Cell { b, pos: split_index::source(p, part, b as int) };
    merge_operand(l, b, part);
    let m = l.x().row.rows();
    let n = split_index::index(p, m, part, b as int);
    assert(n == reg(z, r)) by {
        let y = l.x().row;
        assert(l.x().z() == y.b);
        assert(p[0] == y.b && p[1] == y.h && p[2] == y.i && p[3] == y.c);
        let h = y.b * 4 + y.h;
        assert(l.t / 128 == h * m + y.i);
        assert(l.t == (h * m + y.i) * 128 + y.c);
        if part == 0 {
            assert(r == 5 || r == 7);
        } else {
            assert(part == 1 && (r == 6 || r == 8));
            assert((8 + h) * m == 8 * m + h * m) by (nonlinear_arith);
        }
    }
    let w = address(l.ec(), z, d, b, r, 4);
    let u = real32(l.g, l.t, w, x, i, d);
    assert(l.reading(u));
    assert(l.merging(u));
    assert(u.st.r == z.st.r);
    assert(l.base(u, 0) && l.base(u, 1) && l.base(u, 2));
    assert(u.st.pc == z.st.pc + 3);
    assert(u.st.pc == 14 + 3 * (i + 1));
    assert(u.st.r[5] == Some(l.t / 128));
    assert(u.st.r[6] == Some(8 * l.x().row.rows() + l.t / 128));
    assert(u.st.r[8] == Some(8 * l.x().row.rows() * 128 + l.t));
    assert forall|j: u32| j < i + 1 implies #[trigger] live(u, j) && value(u, j) == l.operand(
        j,
    ) by {
        if j < i {
            assert(live(z, j));
            assert(z.iv.regs.get(j) == u.iv.regs.get(j));
        }
    }
    assert(loaded(l, u, i + 1));
    u
}

pub proof fn fetch(l: Work) -> (u: Trace)
    requires
        l.ready(),
        l.k is Merge,
    ensures
        loaded(l, u, 6),
        l.pair().legal(),
        forall|i: u32|
            i < 6 ==> {
                let a = #[trigger] l.operand(i);
                &&& inputs::values(l.k, buffer(i) as int, a.bits)
                &&& a.ideal == l.pair().item(i as int % 2, buffer(i) as int)
            },
{
    locations(l);
    query_position(l);
    let p = l.x().pos();
    part(&l.g.s, l.g.inp, p, 0);
    part(&l.g.s, l.g.inp, p, 1);
    assert forall|i: u32| i < 6 implies {
        let a = #[trigger] l.operand(i);
        &&& inputs::values(l.k, buffer(i) as int, a.bits)
        &&& a.ideal == l.pair().item(i as int % 2, buffer(i) as int)
    } by {
        if i as int % 2 == 0 {
        } else {
        }
    }
    let z = prepare(l);
    let z = next(l, z, 0);
    let z = next(l, z, 1);
    let z = next(l, z, 2);
    let z = next(l, z, 3);
    let z = next(l, z, 4);
    next(l, z, 5)
}

} // verus!
