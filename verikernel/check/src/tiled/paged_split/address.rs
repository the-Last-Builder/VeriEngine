//! Connect the integer strides of the kernels to row-major global addresses.
use super::coordinates::*;
use super::domain::*;
use super::inputs::*;
use super::layout::Layout;
use super::ownership::*;
use super::split_index::*;
use crate::tiled::online::spec_eval;
use crate::tiled::tail_gemm::{grid::*, memory::*};
use crate::tiled::tc_online::spec_nd_index;

verus! {

pub proof fn cell(l: Work, x: Cell, i: int)
    requires
        l.ready(),
        x.b < l.k.count(),
        inside(l.k.layout(x.b as int).shape(l.x().row.rows()), x.pos),
        offset(l.k.layout(x.b as int).shape(l.x().row.rows()), x.pos) == i,
    ensures
        ({
            let g = l.g;
            let w = element::width(g.dtype(x));
            &&& g.dtype(x) == l.k.dtype(x.b as int)
            &&& x.b < l.k.inputs() ==> g.input(x)
            &&& x.b >= l.k.inputs() ==> g.output(x)
            &&& 0 <= g.base_ptr(x.b) <= g.addr(x) && g.addr(x) + w <= 18446744073709551616
            &&& g.addr(x) == g.base_ptr(x.b) + i * w
        }),
{
    locations(l);
    let g = l.g;
    axes_for(&g.s, l.k, g.inp, x.b as int);
    span(g, x);
    let w = element::width(g.dtype(x));
    assert(g.addr(x) == element::address(g.dtype(x), g.base_ptr(x.b), i));
    if g.dtype(x) is Bf16 {
        assert(w == 2 && g.addr(x) == g.base_ptr(x.b) + 2 * i);
    } else {
        assert(w == 4 && g.addr(x) == g.base_ptr(x.b) + 4 * i);
    }
    assert(g.addr(x) == g.base_ptr(x.b) + i * w);
}

pub proof fn query_position(l: Work)
    requires
        l.ready(),
    ensures
        inside(Layout::Query.shape(l.x().row.rows()), l.x().row.coordinate()),
{
    locations(l);
    let r = l.x().row;
    spec_nd_index::lemma_horner_4d(2, 4, r.rows(), 128, r.coordinate());
}

pub proof fn destination(l: Work, b: u32)
    requires
        l.ready(),
        l.k.inputs() <= b < l.k.count(),
    ensures
        ({
            let g = l.g;
            let x = l.dst(b);
            let i = if b == l.k.inputs() {
                l.t
            } else {
                l.t / 128
            };
            &&& g.output(x) && g.dtype(x) == Storage::F32
            &&& 0 <= g.base_ptr(b) <= g.addr(x) <= u64::MAX
            &&& g.addr(x) == g.base_ptr(b) + i * 4
        }),
{
    locations(l);
    let y = l.x();
    let r = y.row;
    let p = r.coordinate();
    let m = r.rows();
    let q = y.at(b as int);
    let sh = l.k.layout(b as int).shape(m);
    output_cell(y, l.k, b as int);
    if l.k is Parts {
        query_position(l);
        let v = b - 5;
        inside_source(p, m, y.part, v);
        assert(source(p, y.part, v) =~= q);
        spec_eval::lemma_horner_eq_offset(sh, q);
    } else {
        spec_nd_index::lemma_horner_4d(2, 4, m, 128, p);
    }
    cell(
        l,
        l.dst(b),
        if b == l.k.inputs() {
            l.t
        } else {
            l.t / 128
        },
    );
}

pub proof fn merge_operand(l: Work, b: u32, z: int)
    requires
        l.ready(),
        l.k is Merge,
        b < 3,
        0 <= z < 2,
    ensures
        ({
            let g = l.g;
            let p = l.x().pos();
            let x = Cell { b, pos: source(p, z, b as int) };
            let i = index(p, l.x().row.rows(), z, b as int);
            &&& g.input(x) && g.dtype(x) == Storage::F32
            &&& 0 <= g.base_ptr(b) <= g.addr(x) <= u64::MAX
            &&& g.addr(x) == g.base_ptr(b) + i * 4
            &&& values(l.k, b as int, g.bits(x))
        }),
{
    locations(l);
    query_position(l);
    let p = l.x().pos();
    let m = l.x().row.rows();
    let x = Cell { b, pos: source(p, z, b as int) };
    inside_source(p, m, z, b as int);
    spec_eval::lemma_horner_eq_offset(l.k.layout(b as int).shape(m), x.pos);
    cell(l, x, index(p, m, z, b as int));
    read(&l.g.s, l.k, l.g.inp, b as int, x.pos);
}

} // verus!
