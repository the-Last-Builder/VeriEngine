//! State is indexed by physical page, slot, head and channel. The zero
//! page is absent from the physical grid and from the page table range.
use super::*;

verus! {

pub const LIMIT: CoreDy = CoreDy { m: 1, e: -20 };

pub open spec fn state(b: &BufferDecl) -> bool {
    &&& b.dtype is F32
    &&& b.shape@ == seq![axis(17), axis(16), axis(0), axis(256)]
}

fn check_state(b: &BufferDecl) -> (ok: bool)
    ensures
        ok ==> state(b),
{
    if !matches!(b.dtype,Storage::F32) || b.shape.len() != 4 || !check_axis(&b.shape[0], 17)
        || !check_axis(&b.shape[1], 16) || !check_axis(&b.shape[2], 0) || !check_axis(
        &b.shape[3],
        256,
    ) {
        return false;
    }
    proof {
        assert(b.shape@ =~= seq![axis(17), axis(16), axis(0), axis(256)]);
    }
    true
}

pub open spec fn unit(b: &BufferDecl, m: u64, n: u64) -> bool {
    b.dtype is F32 && matrix(b, m, n) && domain::bounded(b, -1, 1)
}

fn check_unit(b: &BufferDecl, m: u64, n: u64) -> (ok: bool)
    ensures
        ok ==> unit(b, m, n),
{
    matches!(b.dtype,Storage::F32) && check_matrix(b, m, n) && domain::range(b, -1, 1)
}

pub open spec fn index(b: &BufferDecl, hi: int) -> bool {
    b.dtype is U32 && b.shape@ == seq![axis(1)] && domain::bounded(b, 0, hi)
}

fn check_index(b: &BufferDecl, hi: i128) -> (ok: bool)
    ensures
        ok ==> index(b, hi as int),
{
    matches!(b.dtype,Storage::U32) && check_vector(b, 1) && domain::range(b, 0, hi)
}

pub open spec fn tensors(s: &OpSpec) -> bool {
    let b = s.domain.buffers@;
    &&& b.len() == 7
    &&& unit(&b[0], 0, 256) && unit(&b[1], 128, 64) && unit(&b[2], 128, 64)
    &&& index(&b[3], 127) && index(&b[4], 7)
    &&& b[5].dtype is U32 && matrix(&b[5], 8, 8) && domain::bounded(&b[5], 1, 16)
    &&& state(&b[6])
    &&& access_at(s, 6) == Some(Access::InOut)
    &&& null_slot_protected_at(s, 6)
    &&& budget::policy(s, 6, LIMIT, budget::ZERO)
    &&& s.math.outputs@[0].target == 6
}

pub open spec fn formula(s: &OpSpec) -> bool {
    graph::old_state(s) && graph::paging(s) && graph::coordinates(s) && graph::transform(s)
}

pub fn recognize(s: &OpSpec) -> (ok: bool)
    ensures
        ok ==> tensors(s) && formula(s),
{
    let b = &s.domain.buffers;
    if b.len() != 7 || s.effects.access.len() != 7 || s.effects.null_slot_protected.len() != 7
        || !matches!(s.effects.access[6],Access::InOut) || !s.effects.null_slot_protected[6] {
        return false;
    }
    check_unit(&b[0], 0, 256) && check_unit(&b[1], 128, 64) && check_unit(&b[2], 128, 64)
        && check_index(&b[3], 127) && check_index(&b[4], 7) && matches!(b[5].dtype,Storage::U32)
        && check_matrix(&b[5], 8, 8) && domain::range(&b[5], 1, 16) && check_state(&b[6])
        && budget::check(s, 6, LIMIT, budget::ZERO) && graph::check_old_state(s)
        && graph::check_paging(s) && graph::check_coordinates(s) && graph::check_transform(s)
}

pub open spec fn heads(h: Grid) -> int {
    (h.inp.dims)(0)
}

pub open spec fn slot(p: Shape) -> int {
    p[0] * 16 + p[1]
}

pub open spec fn column(h: Grid, p: Shape) -> int {
    slot(p) * heads(h) + p[2]
}

pub open spec fn inside_state(h: Grid, p: Shape) -> bool {
    p.len() == 4 && 0 <= p[0] < 17 && 0 <= p[1] < 16 && 0 <= p[2] < heads(h) && 0 <= p[3] < 256
}

pub proof fn shape(h: Grid, p: Shape)
    requires
        h.bound(),
        tensors(&h.s),
    ensures
        h.out() == 6,
        h.dtype() == Storage::F32,
        shape_of(h, 6) == seq![17int, 16int, heads(h), 256int],
        h.valid(h.pos(p)) == inside_state(h, p),
        h.output(p) == (inside_state(h, p) && p[0] > 0),
{
    let sh = shape_of(h, 6);
    assert(sh =~= seq![17int, 16int, heads(h), 256int]);
    if inside_state(h, p) {
        assert forall|i: int| 0 <= i < 4 implies 0 <= #[trigger] p[i] < sh[i] by {}
    }
    if inside(sh, p) {
        assert(0 <= p[0] < sh[0] && 0 <= p[1] < sh[1] && 0 <= p[2] < sh[2] && 0 <= p[3] < sh[3]);
    }
}

pub proof fn offset_of(h: Grid, p: Shape)
    requires
        h.bound(),
        tensors(&h.s),
        h.valid(h.pos(p)),
        1 <= heads(h) <= 32768,
    ensures
        0 <= column(h, p) <= u32::MAX,
        flat(h, h.pos(p)) == column(h, p) * 256 + p[3],
        0 <= flat(h, h.pos(p)) <= u32::MAX,
{
    shape(h, p);
    let sh = shape_of(h, 6);
    let n = heads(h);
    let y = sh.skip(1);
    let z = y.skip(1);
    let r = z.skip(1);
    reveal_with_fuel(size, 5);
    reveal_with_fuel(offset, 5);
    vstd::arithmetic::mul::lemma_mul_basics(p[3]);
    assert(size(r) == 256);
    assert(size(z) == n * 256);
    assert(size(y) == 16 * (n * 256));
    assert(flat(h, h.pos(p)) == p[0] * (16 * (n * 256)) + p[1] * (n * 256) + p[2] * 256 + p[3]);
    assert(p[0] * (16 * (n * 256)) + p[1] * (n * 256) + p[2] * 256 == ((p[0] * 16 + p[1]) * n
        + p[2]) * 256) by (nonlinear_arith);
    let s = slot(p);
    assert(0 <= s * n <= 271 * 32768) by (nonlinear_arith)
        requires
            0 <= s <= 271,
            1 <= n <= 32768,
    ;
    address(h, h.pos(p));
}

} // verus!
