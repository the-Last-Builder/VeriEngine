//! Rectangular tensor declarations and the row-major address calculation.
use super::*;

verus! {

pub open spec fn axis(n: u64) -> Extent {
    if n == 0 {
        Extent::Dim { dim_id: 0 }
    } else {
        Extent::Const { val: n }
    }
}

pub fn check_axis(e: &Extent, n: u64) -> (ok: bool)
    ensures
        ok ==> *e == axis(n),
{
    match e {
        Extent::Dim { dim_id: 0 } => n == 0,
        Extent::Const { val } => n != 0 && *val == n,
        _ => false,
    }
}

pub open spec fn matrix(b: &BufferDecl, x: u64, y: u64) -> bool {
    b.shape@ == seq![axis(x), axis(y)]
}

pub fn check_matrix(b: &BufferDecl, x: u64, y: u64) -> (ok: bool)
    ensures
        ok ==> matrix(b, x, y),
{
    if b.shape.len() != 2 || !check_axis(&b.shape[0], x) || !check_axis(&b.shape[1], y) {
        return false;
    }
    proof {
        assert(b.shape@ =~= seq![axis(x), axis(y)]);
    }
    true
}

pub fn check_vector(b: &BufferDecl, x: u64) -> (ok: bool)
    ensures
        ok ==> b.shape@ == seq![axis(x)],
{
    if b.shape.len() != 1 || !check_axis(&b.shape[0], x) {
        return false;
    }
    proof {
        assert(b.shape@ =~= seq![axis(x)]);
    }
    true
}

pub open spec fn dim(h: Grid, n: u64) -> int {
    if n == 0 {
        (h.inp.dims)(0)
    } else {
        n as int
    }
}

pub open spec fn shape_of(h: Grid, b: u32) -> Shape {
    buffer_shape(&h.s, &h.inp, b as int)
}

pub proof fn rows(h: Grid, b: u32, m: u64, n: u64)
    requires
        b < h.s.domain.buffers@.len(),
        matrix(&h.s.domain.buffers@[b as int], m, n),
    ensures
        shape_of(h, b) == seq![dim(h, m), dim(h, n)],
{
    assert(shape_of(h, b) =~= seq![dim(h, m), dim(h, n)]);
}

pub proof fn vector(h: Grid, b: u32, n: u64)
    requires
        b < h.s.domain.buffers@.len(),
        h.s.domain.buffers@[b as int].shape@ == seq![axis(n)],
    ensures
        shape_of(h, b) == seq![dim(h, n)],
{
    assert(shape_of(h, b) =~= seq![dim(h, n)]);
}

pub open spec fn entry(b: u32, i: int, j: int) -> Location {
    Location { b, p: seq![i, j] }
}

pub open spec fn flat(h: Grid, x: Location) -> int {
    offset(shape_of(h, x.b), x.p)
}

pub proof fn cell(h: Grid, b: u32, i: int, j: int)
    requires
        b < h.s.domain.buffers@.len(),
        shape_of(h, b).len() == 2,
        0 <= i < shape_of(h, b)[0],
        0 <= j < shape_of(h, b)[1],
    ensures
        h.valid(entry(b, i, j)),
        flat(h, entry(b, i, j)) == i * shape_of(h, b)[1] + j,
{
    let sh = shape_of(h, b);
    let p = seq![i, j];
    assert(inside(sh, p)) by {
        assert forall|k: int| 0 <= k < 2 implies 0 <= #[trigger] p[k] < sh[k] by {}
    }
    reveal_with_fuel(offset, 3);
    reveal_with_fuel(size, 2);
    vstd::arithmetic::mul::lemma_mul_basics(j);
    assert(size(sh.skip(1)) == sh[1]);
    assert(size(sh.skip(1).skip(1)) == 1);
    assert(offset(sh.skip(1), p.skip(1)) == j);
}

pub proof fn singleton(h: Grid, b: u32, i: int)
    requires
        b < h.s.domain.buffers@.len(),
        shape_of(h, b).len() == 1,
        0 <= i < shape_of(h, b)[0],
    ensures
        h.valid(Location { b, p: seq![i] }),
        flat(h, Location { b, p: seq![i] }) == i,
{
    reveal_with_fuel(offset, 2);
    vstd::arithmetic::mul::lemma_mul_basics(i);
    assert(size(shape_of(h, b).skip(1)) == 1);
    assert(inside(shape_of(h, b), seq![i]));
}

pub proof fn address(h: Grid, x: Location)
    requires
        h.bound(),
        h.valid(x),
    ensures
        0 <= flat(h, x) <= u32::MAX,
        h.addr(x) == h.c().params_u64[x.b] as int + x.width(&h.s) * flat(h, x),
        0 <= h.addr(x) <= u64::MAX,
        x.width(&h.s) == 2 || x.width(&h.s) == 4,
{
    binding::bounds(&h.s, &h.l, &h.inp, h.c(), x);
    binding::coordinates(shape_of(h, x.b), x.p);
    assert(g::buffer_interval(&h.s, &h.l, &h.inp, h.c(), x.b));
    if buffer_dtype_at(&h.s, x.b as int) is Bf16 {
        assert(x.width(&h.s) == 2);
    } else {
        assert(x.width(&h.s) == 4);
    }
}

} // verus!
