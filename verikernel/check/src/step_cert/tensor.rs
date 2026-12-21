//! End-to-end column placement and row-parallel contraction. A single line
//! denotes the contributions to any one output coordinate of a tensor.
use super::flow::*;
use super::partial::Line;
use super::partition::*;
use super::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use vstd::prelude::*;

verus! {

pub open spec fn length(r: &Reduction) -> int {
    start(r, r.world_size as int)
}

/// Byte multiplier used in the engine's Rank * stride input slice.
pub fn rank_stride(r: &Reduction) -> (n: Option<u64>)
    ensures
        n is Some ==> n->Some_0 == 4 * r.width && 4 * length(r) <= u64::MAX,
{
    let Some(stride) = r.width.checked_mul(4) else { return None };
    if stride.checked_mul(r.world_size as u64).is_none() {
        return None;
    }
    assert(4 * length(r) == stride * r.world_size) by (nonlinear_arith)
        requires
            stride == r.width * 4,
            length(r) == r.world_size * r.width,
    ;
    Some(stride)
}

pub open spec fn reads(p: &Plan, i: int, m: Image, rank: int, local: int) -> real {
    Storage::F32.decode(old_bits(&stage::inputs(p, i, m)[rank], 0, seq![local]))
}

/// Splitting and concatenating columns is the identity. The unique rank
/// and local offset select exactly the original value, even for rank zero.
pub proof fn column_parallel(p: &Plan, i: int, m: Image, r: &Reduction, j: int) -> (a: (int, int))
    requires
        scheduled(p),
        0 <= i < p.ops.len(),
        p.step.stages@[i].reduction == Some(*r),
        stage::allowed(p, i, m),
        0 <= j < length(r),
    ensures
        0 <= a.0 < r.world_size,
        0 <= a.1 < r.width,
        index(r, a.0, a.1) == j,
        a.0 * (4 * r.width) + 4 * a.1 == 4 * j,
        reads(p, i, m, a.0, a.1) == stage::line(p, i, m)(j),
        forall|k: int, b: int|
            0 <= b < r.width && #[trigger] index(r, k, b) == j ==> k == a.0 && b == a.1,
{
    assert(composition::selected(p.step, i, p.env, p.kernels[i]@, p.ops[i]));
    assert(valid(p.step, &p.step.stages@[i]));
    let a = column(r, j);
    stage::slice(p, i, m, a.0, r);
    assert(index(r, a.0, a.1) == j);
    assert(a.0 * (4 * r.width) + 4 * a.1 == 4 * j) by (nonlinear_arith)
        requires
            a.0 * r.width + a.1 == j,
    ;
    a
}

pub open spec fn destination(p: &Plan, i: int) -> usize {
    p.step.stages@[i].bindings@[1].slot
}

pub open spec fn combined(p: &Plan, i: int, m: Image) -> int {
    (stage::advance(p, i, m).buffers)(destination(p, i), seq![0int])
}

/// The value published in the shared destination is the rounded AllReduce
/// of all local sums, never the private partial from an arbitrary rank.
pub proof fn row_parallel(p: &Plan, i: int, m: Image, r: &Reduction)
    requires
        scheduled(p),
        0 <= i < p.ops.len(),
        p.step.stages@[i].reduction == Some(*r),
        stage::allowed(p, i, m),
    ensures
        combined(p, i, m) == stage::total(p, i, m),
        Storage::F32.finite(combined(p, i, m)),
        abs(
            Storage::F32.decode(combined(p, i, m)) - partial::series(
                stage::line(p, i, m),
                0,
                length(r),
            ),
        ) <= parallel::bound(r),
{
    let st = &p.step.stages@[i];
    let dest = destination(p, i);
    assert(composition::selected(p.step, i, p.env, p.kernels[i]@, p.ops[i]));
    assert(valid(p.step, st));
    assert(wiring::allowed(p.step, i, st.bindings@[1]));
    assert(st.bindings@[1].page is None);
    assert(wiring::writes(st.bindings@[1], dest, None));
    assert(wiring::produces(st, dest, None));
    stage::run(p, i, m);
}

pub(super) proof fn stability(x: Line, y: Line, j: int, n: int, eps: real)
    requires
        0 <= j <= n,
        0real <= eps,
        forall|k: int| 0 <= k < n ==> abs(#[trigger] x(k) - y(k)) <= eps,
    ensures
        abs(partial::series(x, j, n) - partial::series(y, j, n)) <= (n - j) as real * eps,
    decreases n - j,
{
    if j < n {
        stability(x, y, j + 1, n, eps);
        assert(abs(x(j) - y(j)) <= eps);
        assert((n - j) as real * eps == (n - j - 1) as real * eps + eps) by (nonlinear_arith);
    } else {
        assert((n - j) as real * eps == 0real) by (nonlinear_arith)
            requires
                n == j,
        ;
    }
}

/// For matrix products the same theorem applies to every (row, column)
/// pair. Charge any upstream rounding of the products separately from
/// reduction. For exact input terms this adds no error.
pub proof fn contraction(p: &Plan, i: int, m: Image, left: Line, right: Line, eps: real)
    requires
        scheduled(p),
        0 <= i < p.ops.len(),
        p.step.stages@[i].reduction is Some,
        stage::allowed(p, i, m),
        eps >= 0real,
        forall|j: int|
            0 <= j < length(&p.step.stages@[i].reduction->Some_0) ==> abs(
                #[trigger] stage::line(p, i, m)(j) - left(j) * right(j),
            ) <= eps,
    ensures
        ({
            let r = &p.step.stages@[i].reduction->Some_0;
            let dot = partial::series(|j: int| left(j) * right(j), 0, length(r));
            abs(Storage::F32.decode(combined(p, i, m)) - dot) <= parallel::bound(r) + length(
                r,
            ) as real * eps
        }),
{
    let st = &p.step.stages@[i];
    let r = &st.reduction->Some_0;
    let x = stage::line(p, i, m);
    let y = |j: int| left(j) * right(j);
    assert(composition::selected(p.step, i, p.env, p.kernels[i]@, p.ops[i]));
    assert(valid(p.step, st));
    assert(0 <= length(r)) by (nonlinear_arith)
        requires
            r.width > 0,
            r.world_size > 0,
            length(r) == r.world_size * r.width,
    ;
    row_parallel(p, i, m, r);
    stability(x, y, 0, length(r), eps);
}

} // verus!
