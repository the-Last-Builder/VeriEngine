//! Linearize the CTA and feature index in the same order as the output.
//! For a statistic the omitted feature is exactly the publishing lane zero.
use super::domain::*;
use super::layout::*;
use super::prefix::*;
use super::reference::*;
use super::row::*;
use crate::tiled::tail_gemm::{geometry::*, grid::*};
use vstd::arithmetic::div_mod::*;

verus! {

impl Slice {
    pub open spec fn z(self) -> int {
        2 * self.part + self.row.b
    }

    pub open spec fn cta(self) -> int {
        (self.z() * 4 + self.row.h) * self.row.rows() + self.row.i
    }

    pub open spec fn thread(self) -> int {
        self.cta() * 128 + self.row.c
    }

    pub open spec fn fits(self, k: Stage) -> bool {
        let r = self.row;
        &&& self.split == (k is Parts)
        &&& 0 <= self.part < 2 && (!self.split ==> self.part == 0)
        &&& 0 <= r.b < 2 && 0 <= r.h < 4 && 0 <= r.i < r.rows() && 0 <= r.c < 128
    }
}

pub open spec fn assigned(inp: InputState, k: Stage, t: int) -> Slice {
    let m = (inp.dims)(0);
    let group = t / 128 / m;
    let z = group / 4;
    Slice {
        row: Row { inp, b: z % 2, h: group % 4, i: t / 128 % m, c: t % 128 },
        part: z / 2,
        split: k is Parts,
    }
}

pub open spec fn count(inp: InputState, k: Stage) -> int {
    k.z() * 4 * (inp.dims)(0) * 128
}

pub proof fn decode(x: Slice, k: Stage)
    requires
        1 <= x.row.rows() <= 128,
        x.fits(k),
    ensures
        0 <= x.thread() < count(x.row.inp, k),
        assigned(x.row.inp, k, x.thread()) == x,
{
    let r = x.row;
    let m = r.rows();
    flatten(x.part, r.b, 2, 2);
    flatten(x.z(), r.h, k.z(), 4);
    flatten(x.z() * 4 + r.h, r.i, k.z() * 4, m);
    flatten(x.cta(), r.c, k.z() * 4 * m, 128);
}

pub proof fn encode(inp: InputState, k: Stage, t: int)
    requires
        1 <= (inp.dims)(0) <= 128,
        0 <= t < count(inp, k),
    ensures
        ({
            let x = assigned(inp, k, t);
            &&& x.fits(k) && x.thread() == t && x.cta() == t / 128
            &&& x.z() == t / 128 / ((inp.dims)(0) * 4)
            &&& 0 <= x.z() < k.z()
        }),
{
    let m = (inp.dims)(0);
    let n = k.z() * 4;
    radix(t, n * m, 128);
    radix(t / 128, n, m);
    radix(t / 128 / m, k.z(), 4);
    radix(t / 128 / m / 4, 2, 2);
    lemma_div_denominator(t / 128, m, 4);
}

pub proof fn position(inp: InputState, k: Stage, b: int, p: Shape)
    requires
        1 <= (inp.dims)(0) <= 128,
        k.inputs() <= b < k.count(),
        inside(k.layout(b).shape((inp.dims)(0)), p),
    ensures
        ({
            let x = slice(inp, p, k is Parts);
            &&& x.fits(k) && x.at(b) == p
            &&& b > k.inputs() ==> x.row.c == 0
        }),
{
    let x = slice(inp, p, k is Parts);
    let sh = k.layout(b).shape((inp.dims)(0));
    assert(0 <= p[0] < sh[0] && 0 <= p[1] < sh[1] && 0 <= p[2] < sh[2] && 0 <= p[3] < sh[3]);
    if k is Parts && b == 5 {
        assert(0 <= p[4] < sh[4]);
    }
    let q = if b == k.inputs() {
        x.pos()
    } else {
        x.stat()
    };
    assert(q =~= p) by {
        assert forall|i: int| 0 <= i < p.len() implies #[trigger] q[i] == p[i] by {
            assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4);
        }
    }
}

pub proof fn output_cell(x: Slice, k: Stage, b: int)
    requires
        1 <= x.row.rows() <= 128,
        x.fits(k),
        k.inputs() <= b < k.count(),
    ensures
        ({
            let p = if b == k.inputs() {
                x.pos()
            } else {
                x.stat()
            };
            &&& inside(k.layout(b).shape(x.row.rows()), p)
            &&& b == k.inputs() || x.row.c == 0 ==> slice(x.row.inp, p, x.split) == x
        }),
{
    let p = if b == k.inputs() {
        x.pos()
    } else {
        x.stat()
    };
    let sh = k.layout(b).shape(x.row.rows());
    assert forall|i: int| #![trigger p[i]] 0 <= i < p.len() implies 0 <= p[i] < sh[i] by {
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4);
    }
}

} // verus!
