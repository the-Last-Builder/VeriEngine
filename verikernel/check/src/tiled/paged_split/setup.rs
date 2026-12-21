//! Derive the half-open causal interval from the loaded U32 length. Both
//! passes reuse this upper bound and the same page table and query pointer.
use super::arithmetic::*;
use super::bits::*;
use super::domain::*;
use super::entry::*;
use super::number::*;
use super::ownership::*;
use super::prefix::*;
use super::program::*;
use super::row::*;
use super::tensors::*;
use crate::tiled::tail_gemm::{floating::*, grid::*, index::*, load::*, op::*};

verus! {

impl Work {
    pub open spec fn sources(self, z: Trace) -> bool {
        &&& self.base(z, 1) && self.base(z, 2) && self.base(z, 3) && self.base(z, 5)
        &&& z.st.r[4] == Some(self.x().row.c)
        &&& z.st.r[5] == Some(self.x().row.b)
        &&& z.st.r[7] == Some(self.x().row.h / 2)
    }

    pub open spec fn bounds(self, z: Trace) -> bool {
        &&& self.sources(z)
        &&& z.st.r[8] == Some(self.x().hi())
        &&& z.st.r[10] == Some(self.x().lo())
    }

    pub open spec fn common(self, z: Trace) -> bool {
        &&& self.reading(z) && self.bounds(z)
        &&& z.st.r[13] == Some(self.t / 128) && z.st.r[14] == Some(self.t)
        &&& z.st.rd[7] == Some(self.g.base_ptr(0) + self.x().row.query() * 256)
    }

    pub open spec fn looping(self, z: Trace, j: int) -> bool {
        &&& self.common(z)
        &&& z.st.r[15] == Some(128int) && z.st.r[16] == Some(512int)
        &&& z.st.r[17] == Some(j)
    }

    pub open spec fn initialized(self, z: Trace) -> bool {
        self.reading(z) && self.indices(z) && self.sources(z) && self.base(z, 0) && z.st.r[6]
            == Some(self.x().part)
    }
}

proof fn metadata(l: Work) -> (u: Trace)
    requires
        l.paged(),
    ensures
        l.initialized(u),
        u.st.pc == 17,
        u.st.r[8] == Some(l.x().row.length()),
{
    reveal(Stage::code);
    reveal(length_load);
    locations(l);
    let x = l.x();
    let r = x.row;
    causal(&l.g.s, l.k, r);
    parts(x.z());
    parts(r.h);
    length(l);
    let ec = l.ec();
    let z = enter(l);
    let z = index(ec, z, Op::Mask(5, 3, 1), 5, r.b);
    let z = index(ec, z, Op::Shift(6, 3, 1), 6, x.part);
    let z = index(ec, z, Op::Shift(7, 2, 1), 7, r.h / 2);
    let z = address(ec, z, 6, 4, 5, 4);
    integer(l.g, l.t, z, r.length_cell(), 8, 6)
}

proof fn interval(l: Work) -> (u: Trace)
    requires
        l.paged(),
    ensures
        l.initialized(u),
        l.bounds(u),
        u.st.pc == 24,
{
    reveal(Stage::code);
    reveal(super::program::limits);
    locations(l);
    let ec = l.ec();
    let x = l.x();
    let r = x.row;
    segment(&l.g.s, l.k, x);
    causal(&l.g.s, l.k, r);
    let z = metadata(l);
    let z = index(ec, z, Op::Sub(8, 8, 0), 8, r.length() - r.rows());
    let z = index(ec, z, Op::Add(8, 8, 1), 8, r.end() - 1);
    let z = index(ec, z, Op::Inc(8, 8, 1), 8, r.end());
    let z = index(ec, z, Op::Imm(9, 0), 9, 0);
    let z = index(ec, z, Op::Stride(10, 6, 2048, 9), 10, x.lo());
    let z = index(ec, z, Op::Inc(11, 10, l.k.width()), 11, x.cap());
    index(ec, z, Op::Min(8, 8, 11), 8, x.hi())
}

proof fn rows(l: Work) -> (u: Trace)
    requires
        l.paged(),
    ensures
        l.common(u),
        u.st.pc == 31,
{
    reveal(Stage::code);
    reveal(super::program::rows);
    locations(l);
    let ec = l.ec();
    let x = l.x();
    let r = x.row;
    feature(l, 0, 0, 0);
    let m = r.rows();
    let nz = l.k.z();
    assert(l.t < nz * 4 * m * 128);
    assert(nz * 4 * m * 128 <= 262144) by (nonlinear_arith)
        requires
            1 <= m <= 128,
            2 <= nz <= 4,
    ;
    let z = interval(l);
    let z = index(ec, z, Op::Stride(12, 5, 4, 2), 12, r.b * 4 + r.h);
    let z = index(ec, z, Op::Mad(12, 12, 0, 1), 12, r.query());
    let z = index(ec, z, Op::Stride(13, 3, 4, 2), 13, x.z() * 4 + r.h);
    let z = index(ec, z, Op::Mad(13, 13, 0, 1), 13, x.cta());
    let z = index(ec, z, Op::Stride(14, 13, 128, 4), 14, l.t);
    address(ec, z, 7, 0, 12, 256)
}

pub proof fn seeds()
    ensures
        Storage::F32.finite(0xc1800000),
        val(0xc1800000) == -16real,
        Storage::F32.finite(0),
        val(0) == 0real,
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0xc1800000) && val(0xc1800000) == -16real) by (compute);
    assert(Storage::F32.finite(0) && val(0) == 0real) by (compute);
}

pub proof fn start(l: Work) -> (u: Trace)
    requires
        l.paged(),
    ensures
        l.looping(u, l.x().lo()),
        u.st.pc == 35,
        live(u, 0),
        value(u, 0) == raw(0xc1800000),
{
    reveal(Stage::code);
    reveal(constants);
    locations(l);
    seeds();
    let ec = l.ec();
    let z = rows(l);
    let z = index(ec, z, Op::Imm(15, 128), 15, 128);
    let z = index(ec, z, Op::Imm(16, 512), 16, 512);
    let z = constant(ec, z, 0, 0xc1800000);
    index(ec, z, Op::Inc(17, 10, 0), 17, l.x().lo())
}

} // verus!
