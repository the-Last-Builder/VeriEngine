//! Decode sequence lengths and block numbers before forming byte offsets.
//! Equal table entries may alias the same input page.
use super::address::*;
use super::domain::*;
use super::inputs;
use super::ownership::*;
use super::row::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::online::spec_eval;
use crate::tiled::tail_gemm::grid::*;
use crate::tiled::tc_online::spec_nd_index;

verus! {

impl Row {
    pub open spec fn query(self) -> int {
        (self.b * 4 + self.h) * self.rows() + self.i
    }

    pub open spec fn block(self, j: int) -> int {
        (self.page(j) * 2 + self.h / 2) * 16 + j % 16
    }

    pub open spec fn length_cell(self) -> Cell {
        Cell { b: 4, pos: seq![self.b] }
    }

    pub open spec fn table_cell(self, j: int) -> Cell {
        Cell { b: 3, pos: self.slot(j) }
    }

    pub open spec fn feature(self, b: u32, j: int, d: int) -> Cell {
        Cell {
            b,
            pos: if b == 0 {
                self.q(d)
            } else {
                self.kv(j, d)
            },
        }
    }
}

impl Work {
    pub open spec fn paged(self) -> bool {
        self.ready() && !(self.k is Merge)
    }

    pub open spec fn readable(self, x: Cell, i: int) -> bool {
        let g = self.g;
        let w = if x.b < 3 {
            2int
        } else {
            4int
        };
        &&& g.input(x) && g.dtype(x) == if x.b < 3 {
            Storage::Bf16
        } else {
            Storage::U32
        }
        &&& 0 <= g.base_ptr(x.b) <= g.addr(x) <= u64::MAX
        &&& g.addr(x) == g.base_ptr(x.b) + i * w
        &&& g.dtype(x).finite(g.bits(x))
    }
}

pub proof fn length(l: Work)
    requires
        l.paged(),
    ensures
        l.readable(l.x().row.length_cell(), l.x().row.b),
{
    locations(l);
    let r = l.x().row;
    let p = seq![r.b];
    assert(inside(seq![2int], p));
    spec_eval::lemma_horner_eq_offset(seq![2int], p);
    cell(l, r.length_cell(), r.b);
    inputs::read(&l.g.s, l.k, l.g.inp, 4, p);
}

pub proof fn lookup(l: Work, j: int)
    requires
        l.paged(),
        0 <= j < l.x().row.end(),
    ensures
        l.readable(l.x().row.table_cell(j), l.x().row.b * 256 + j / 16),
        0 <= l.x().row.page(j) < 512,
{
    locations(l);
    let r = l.x().row;
    causal(&l.g.s, l.k, r);
    let p = r.slot(j);
    let sh = seq![2int, 256int];
    assert(inside(sh, p)) by {
        assert forall|d: int| #![trigger p[d]] 0 <= d < 2 implies 0 <= p[d] < sh[d] by {
            assert(d == 0 || d == 1);
        }
    }
    spec_eval::lemma_horner_eq_offset(sh, p);
    reveal_with_fuel(horner_flat, 2);
    assert(sh.drop_last().len() == 1 && p.drop_last()[0] == r.b);
    assert(p.last() == j / 16 && sh.last() == 256);
    cell(l, r.table_cell(j), r.b * 256 + j / 16);
    inputs::read(&l.g.s, l.k, l.g.inp, 3, p);
}

pub proof fn feature(l: Work, b: u32, j: int, d: int)
    requires
        l.paged(),
        b < 3,
        b > 0 ==> 0 <= j < l.x().row.end(),
        0 <= d < 128,
    ensures
        ({
            let r = l.x().row;
            let i = if b == 0 {
                r.query()
            } else {
                r.block(j)
            };
            &&& 0 <= i < 16384
            &&& l.readable(r.feature(b, j, d), i * 128 + d)
        }),
{
    locations(l);
    let r = l.x().row;
    causal(&l.g.s, l.k, r);
    let x = r.feature(b, j, d);
    let i = if b == 0 {
        let m = r.rows();
        spec_nd_index::lemma_horner_4d(2, 4, m, 128, x.pos);
        let h = r.b * 4 + r.h;
        assert(0 <= h * m < 8 * m) by (nonlinear_arith)
            requires
                0 <= h < 8,
                m > 0,
        ;
        r.query()
    } else {
        assert(0 <= r.page(j) < 512);
        spec_nd_index::lemma_horner_4d(512, 2, 16, 128, x.pos);
        r.block(j)
    };
    cell(l, x, i * 128 + d);
    inputs::read(&l.g.s, l.k, l.g.inp, b as int, x.pos);
}

} // verus!
