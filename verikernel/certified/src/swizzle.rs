//! Verified 2D-to-1D row-major flattening and byte-denominated conflict-free shared-memory
//! swizzle theorems for all four non-linear canonical layouts (`Pad16B`, `Xor32B`, `Xor64B`, `Xor128B`).
use crate::types::{reject, CheckDomain, CheckRejection, RejectCode, RejectVerdict, SwizzleKind};
#[cfg(verus_only)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add, lemma_mul_is_distributive_sub_other_way,
};
use vstd::prelude::*;

verus! {

/// Proves 2D in-bounds `(r, c..c+width)` inside `[0, rows) x [0, cols)` guarantees 1D linearized
/// `[r * cols + c, r * cols + c + width)` stays strictly inside `[0, rows * cols)`.
pub proof fn lemma_flatten_2d_in_bounds(r: int, c: int, width: int, rows: int, cols: int)
    requires
        0 <= r < rows,
        0 <= c,
        width >= 1,
        c + width <= cols,
    ensures
        0 <= r * cols + c,
        r * cols + c + width <= rows * cols,
{
    lemma_mul_inequality(0, r, cols);
    lemma_mul_inequality(r + 1, rows, cols);
    lemma_mul_is_distributive_add(cols, r, 1);
    lemma_mul_is_commutative(cols, r + 1);
    lemma_mul_is_commutative(cols, r);
}

/// Proves row-major 2D flattening is strictly injective on `[0, cols)`.
pub proof fn lemma_flatten_2d_injective(r1: int, c1: int, r2: int, c2: int, cols: int)
    requires
        cols > 0,
        0 <= c1 < cols,
        0 <= c2 < cols,
        r1 * cols + c1 == r2 * cols + c2,
    ensures
        r1 == r2,
        c1 == c2,
{
    if r1 < r2 {
        lemma_mul_inequality(r1 + 1, r2, cols);
        lemma_mul_is_distributive_add(cols, r1, 1);
        lemma_mul_is_commutative(cols, r1 + 1);
        lemma_mul_is_commutative(cols, r1);
    } else if r2 < r1 {
        lemma_mul_inequality(r2 + 1, r1, cols);
        lemma_mul_is_distributive_add(cols, r2, 1);
        lemma_mul_is_commutative(cols, r2 + 1);
        lemma_mul_is_commutative(cols, r2);
    }
}

/// Inductive Horner-step flattening disjointness lemma for N-D row-major tensors:
/// if outer flattened prefixes differ (`prefix_a != prefix_b`) or innermost spans
/// `[c0_a, c0_a + w_a)` and `[c0_b, c0_b + w_b)` inside `[0, dim0)` are disjoint, then
/// the flattened 1D intervals `[prefix_a * dim0 + c0_a, prefix_a * dim0 + c0_a + w_a)` and
/// `[prefix_b * dim0 + c0_b, prefix_b * dim0 + c0_b + w_b)` are strictly disjoint.
pub proof fn lemma_horner_step_disjoint(
    prefix_a: int,
    prefix_b: int,
    c0_a: int,
    w_a: int,
    c0_b: int,
    w_b: int,
    dim0: int,
)
    requires
        dim0 > 0,
        0 <= c0_a,
        w_a >= 1,
        c0_a + w_a <= dim0,
        0 <= c0_b,
        w_b >= 1,
        c0_b + w_b <= dim0,
        prefix_a != prefix_b || c0_a + w_a <= c0_b || c0_b + w_b <= c0_a,
    ensures
        prefix_a * dim0 + c0_a + w_a <= prefix_b * dim0 + c0_b || prefix_b * dim0 + c0_b + w_b
            <= prefix_a * dim0 + c0_a,
{
    if prefix_a < prefix_b {
        lemma_mul_inequality(prefix_a + 1, prefix_b, dim0);
        lemma_mul_is_distributive_add(dim0, prefix_a, 1);
        lemma_mul_is_commutative(dim0, prefix_a + 1);
        lemma_mul_is_commutative(dim0, prefix_a);
    } else if prefix_b < prefix_a {
        lemma_mul_inequality(prefix_b + 1, prefix_a, dim0);
        lemma_mul_is_distributive_add(dim0, prefix_b, 1);
        lemma_mul_is_commutative(dim0, prefix_b + 1);
        lemma_mul_is_commutative(dim0, prefix_b);
    }
}

/// Row-major N-D Horner flattening (innermost axis `0` first).
pub open spec fn horner_flatten(coords: Seq<int>, dims: Seq<int>) -> int
    decreases coords.len(),
{
    if coords.len() == 0 || dims.len() == 0 {
        0
    } else if coords.len() == 1 {
        coords[0]
    } else {
        horner_flatten(coords.subrange(1, coords.len() as int), dims.subrange(1, dims.len() as int))
            * dims[0] + coords[0]
    }
}

/// Inductive N-D row-major flattening disjointness theorem built directly on
/// `lemma_horner_step_disjoint`.
pub proof fn lemma_nd_slice_disjoint_implies_horner_disjoint(
    coords_a: Seq<int>,
    w_a: int,
    coords_b: Seq<int>,
    w_b: int,
    dims: Seq<int>,
)
    requires
        dims.len() >= 1,
        coords_a.len() == dims.len(),
        coords_b.len() == dims.len(),
        forall|d: int| 0 <= d < dims.len() ==> #[trigger] dims[d] > 0,
        0 <= coords_a[0] && w_a >= 1 && coords_a[0] + w_a <= dims[0],
        0 <= coords_b[0] && w_b >= 1 && coords_b[0] + w_b <= dims[0],
        forall|d: int| 1 <= d < dims.len() ==> 0 <= #[trigger] coords_a[d] && coords_a[d] < dims[d],
        forall|d: int| 1 <= d < dims.len() ==> 0 <= #[trigger] coords_b[d] && coords_b[d] < dims[d],
        (exists|d: int| 1 <= d < dims.len() && #[trigger] coords_a[d] != #[trigger] coords_b[d])
            || coords_a[0] + w_a <= coords_b[0] || coords_b[0] + w_b <= coords_a[0],
    ensures
        horner_flatten(coords_a, dims) + w_a <= horner_flatten(coords_b, dims) || horner_flatten(
            coords_b,
            dims,
        ) + w_b <= horner_flatten(coords_a, dims),
    decreases dims.len(),
{
    if dims.len() == 1 {
    } else {
        let tail_a = coords_a.subrange(1, coords_a.len() as int);
        let tail_b = coords_b.subrange(1, coords_b.len() as int);
        let tail_d = dims.subrange(1, dims.len() as int);
        let prefix_a = horner_flatten(tail_a, tail_d);
        let prefix_b = horner_flatten(tail_b, tail_d);
        if exists|d: int| 1 <= d < dims.len() && coords_a[d] != coords_b[d] {
            let d = choose|d: int| 1 <= d < dims.len() && coords_a[d] != coords_b[d];
            assert(tail_a[d - 1] == coords_a[d]);
            assert(tail_b[d - 1] == coords_b[d]);
            lemma_nd_slice_disjoint_implies_horner_disjoint(tail_a, 1, tail_b, 1, tail_d);
            assert(prefix_a != prefix_b);
        }
        lemma_horner_step_disjoint(prefix_a, prefix_b, coords_a[0], w_a, coords_b[0], w_b, dims[0]);
    }
}

/// Proves that two in-bounds 2D slices disjoint in row or column intervals flatten to strictly
/// non-overlapping 1D element intervals `[r*cols + c, r*cols + c + w)`.
pub proof fn lemma_2d_slice_disjoint_implies_linear_disjoint(
    r1: int,
    c1: int,
    w1: int,
    r2: int,
    c2: int,
    w2: int,
    cols: int,
)
    requires
        cols > 0,
        0 <= c1,
        w1 >= 1,
        c1 + w1 <= cols,
        0 <= c2,
        w2 >= 1,
        c2 + w2 <= cols,
        r1 != r2 || c1 + w1 <= c2 || c2 + w2 <= c1,
    ensures
        r1 * cols + c1 + w1 <= r2 * cols + c2 || r2 * cols + c2 + w2 <= r1 * cols + c1,
{
    lemma_horner_step_disjoint(r1, r2, c1, w1, c2, w2, cols);
}

/// Pure arithmetic 1-bit XOR on `[0, 2)` (for `Xor32B`).
#[verifier::opaque]
pub open spec fn xor1(a: int, b: int) -> int {
    (a % 2 + b % 2) % 2
}

/// Pure arithmetic 2-bit XOR on `[0, 4)` (for `Xor64B`).
#[verifier::opaque]
pub open spec fn xor2(a: int, b: int) -> int {
    let a0 = a % 2;
    let a1 = (a / 2) % 2;
    let b0 = b % 2;
    let b1 = (b / 2) % 2;
    ((a0 + b0) % 2) + 2 * ((a1 + b1) % 2)
}

/// Pure arithmetic 3-bit XOR on `[0, 8)` (for `Xor128B`).
#[verifier::opaque]
pub open spec fn xor3(a: int, b: int) -> int {
    let a0 = a % 2;
    let a1 = (a / 2) % 2;
    let a2 = (a / 4) % 2;
    let b0 = b % 2;
    let b1 = (b / 2) % 2;
    let b2 = (b / 4) % 2;
    let r0 = (a0 + b0) % 2;
    let r1 = (a1 + b1) % 2;
    let r2 = (a2 + b2) % 2;
    r0 + 2 * r1 + 4 * r2
}

pub proof fn lemma_xor1_bijective(a: int, b: int)
    requires
        0 <= a < 2,
        0 <= b < 2,
    ensures
        0 <= xor1(a, b) < 2,
        xor1(xor1(a, b), b) == a,
        xor1(a, b) == xor1(b, a),
{
    reveal(xor1);
}

pub proof fn lemma_xor2_bijective(a: int, b: int)
    requires
        0 <= a < 4,
        0 <= b < 4,
    ensures
        0 <= xor2(a, b) < 4,
        xor2(xor2(a, b), b) == a,
        xor2(a, b) == xor2(b, a),
{
    reveal(xor2);
    let a0 = a % 2;
    let a1 = (a / 2) % 2;
    let b0 = b % 2;
    let b1 = (b / 2) % 2;
    let r0 = (a0 + b0) % 2;
    let r1 = (a1 + b1) % 2;
    let r = r0 + 2 * r1;
    assert(xor2(a, b) == r);
    assert(r % 2 == r0 && (r / 2) % 2 == r1);
}

pub proof fn lemma_xor3_bijective(a: int, b: int)
    requires
        0 <= a < 8,
        0 <= b < 8,
    ensures
        0 <= xor3(a, b) < 8,
        xor3(xor3(a, b), b) == a,
        xor3(a, b) == xor3(b, a),
{
    reveal(xor3);
    let a0 = a % 2;
    let a1 = (a / 2) % 2;
    let a2 = (a / 4) % 2;
    let b0 = b % 2;
    let b1 = (b / 2) % 2;
    let b2 = (b / 4) % 2;
    let r0 = (a0 + b0) % 2;
    let r1 = (a1 + b1) % 2;
    let r2 = (a2 + b2) % 2;
    let r = r0 + 2 * r1 + 4 * r2;
    assert(xor3(a, b) == r);
    assert(r % 2 == r0 && (r / 2) % 2 == r1 && (r / 4) % 2 == r2);
}

pub proof fn lemma_xor32b_zero_bank_conflict(r1: int, r2: int, chunk: int)
    requires
        0 <= r1 < 2,
        0 <= r2 < 2,
        r1 != r2,
        0 <= chunk < 2,
    ensures
        xor1(chunk, r1) != xor1(chunk, r2),
{
    lemma_xor1_bijective(r1, chunk);
    lemma_xor1_bijective(r2, chunk);
}

pub proof fn lemma_xor64b_zero_bank_conflict(r1: int, r2: int, chunk: int)
    requires
        0 <= r1 < 4,
        0 <= r2 < 4,
        r1 != r2,
        0 <= chunk < 4,
    ensures
        xor2(chunk, r1) != xor2(chunk, r2),
{
    lemma_xor2_bijective(r1, chunk);
    lemma_xor2_bijective(r2, chunk);
}

pub proof fn lemma_xor128b_zero_bank_conflict(r1: int, r2: int, chunk: int)
    requires
        0 <= r1 < 8,
        0 <= r2 < 8,
        r1 != r2,
        0 <= chunk < 8,
    ensures
        xor3(chunk, r1) != xor3(chunk, r2),
{
    lemma_xor3_bijective(r1, chunk);
    lemma_xor3_bijective(r2, chunk);
}

/// Swizzled 16-byte chunk index for `Xor128B` (`row_chunks = row_bytes / 16`, divisible by 8).
pub open spec fn swizzle_xor128b_chunk(row: int, chunk: int, row_chunks: int) -> int {
    let block8 = chunk / 8;
    let lane8 = chunk % 8;
    row * row_chunks + block8 * 8 + xor3(lane8, row % 8)
}

pub proof fn lemma_swizzle_xor128b_in_bounds_and_injective(
    r1: int,
    c1: int,
    r2: int,
    c2: int,
    rows: int,
    row_chunks: int,
)
    requires
        rows > 0,
        row_chunks > 0,
        row_chunks % 8 == 0,
        0 <= r1 < rows,
        0 <= c1 < row_chunks,
        0 <= r2 < rows,
        0 <= c2 < row_chunks,
    ensures
        0 <= swizzle_xor128b_chunk(r1, c1, row_chunks) < rows * row_chunks,
        swizzle_xor128b_chunk(r1, c1, row_chunks) == swizzle_xor128b_chunk(r2, c2, row_chunks) ==> (
        r1 == r2 && c1 == c2),
{
    let b1 = c1 / 8;
    let l1 = c1 % 8;
    let b2 = c2 / 8;
    let l2 = c2 % 8;
    let sc1 = b1 * 8 + xor3(l1, r1 % 8);
    let sc2 = b2 * 8 + xor3(l2, r2 % 8);
    lemma_xor3_bijective(l1, r1 % 8);
    lemma_xor3_bijective(l2, r2 % 8);
    assert(0 <= b1 && (b1 + 1) * 8 <= row_chunks);
    assert(0 <= b2 && (b2 + 1) * 8 <= row_chunks);
    assert(0 <= sc1 < row_chunks);
    assert(0 <= sc2 < row_chunks);
    lemma_flatten_2d_in_bounds(r1, sc1, 1, rows, row_chunks);
    if swizzle_xor128b_chunk(r1, c1, row_chunks) == swizzle_xor128b_chunk(r2, c2, row_chunks) {
        lemma_flatten_2d_injective(r1, sc1, r2, sc2, row_chunks);
        assert(sc1 / 8 == b1 && sc1 % 8 == xor3(l1, r1 % 8));
        assert(sc2 / 8 == b2 && sc2 % 8 == xor3(l2, r2 % 8));
        assert(b1 == b2);
        assert(xor3(l1, r1 % 8) == xor3(l2, r2 % 8));
        assert(l1 == l2);
        assert(c1 == c2);
    }
}

/// 4-byte bank index (modulo 32) for a `+16`-byte padded shared-memory row (`row_bytes % 64 == 0`).
pub open spec fn pad16b_bank_group(row: int, row_bytes: int) -> int {
    ((row * (row_bytes + 16)) / 4) % 32
}

proof fn lemma_row8_pad16b_linear(r: int, k: int)
    requires
        0 <= r < 8,
    ensures
        r * (64 * k + 16) == 4 * (r * (16 * k) + 4 * r),
{
    if r == 0 {
    } else if r == 1 {
    } else if r == 2 {
    } else if r == 3 {
    } else if r == 4 {
    } else if r == 5 {
    } else if r == 6 {
    } else {
        assert(r == 7);
    }
}

proof fn lemma_delta_mul_16k(delta: int, k: int)
    requires
        -7 <= delta <= 7,
        delta != 0,
    ensures
        (delta * (16 * k) + 4 * delta) % 32 != 0,
{
    lemma_mul_is_associative(delta, 16, k);
    if delta == -7 {
        assert(delta * (16 * k) + 4 * delta == -112 * k - 28);
        assert((-112 * k - 28) % 8 == 4);
    } else if delta == -6 {
        assert(delta * (16 * k) + 4 * delta == -96 * k - 24);
        assert((-96 * k - 24) % 16 == 8);
    } else if delta == -5 {
        assert(delta * (16 * k) + 4 * delta == -80 * k - 20);
        assert((-80 * k - 20) % 8 == 4);
    } else if delta == -4 {
        assert(delta * (16 * k) + 4 * delta == -64 * k - 16);
        assert((-64 * k - 16) % 32 == 16);
    } else if delta == -3 {
        assert(delta * (16 * k) + 4 * delta == -48 * k - 12);
        assert((-48 * k - 12) % 8 == 4);
    } else if delta == -2 {
        assert(delta * (16 * k) + 4 * delta == -32 * k - 8);
        assert((-32 * k - 8) % 16 == 8);
    } else if delta == -1 {
        assert(delta * (16 * k) + 4 * delta == -16 * k - 4);
        assert((-16 * k - 4) % 8 == 4);
    } else if delta == 1 {
        assert(delta * (16 * k) + 4 * delta == 16 * k + 4);
        assert((16 * k + 4) % 8 == 4);
    } else if delta == 2 {
        assert(delta * (16 * k) + 4 * delta == 32 * k + 8);
        assert((32 * k + 8) % 16 == 8);
    } else if delta == 3 {
        assert(delta * (16 * k) + 4 * delta == 48 * k + 12);
        assert((48 * k + 12) % 8 == 4);
    } else if delta == 4 {
        assert(delta * (16 * k) + 4 * delta == 64 * k + 16);
        assert((64 * k + 16) % 32 == 16);
    } else if delta == 5 {
        assert(delta * (16 * k) + 4 * delta == 80 * k + 20);
        assert((80 * k + 20) % 8 == 4);
    } else if delta == 6 {
        assert(delta * (16 * k) + 4 * delta == 96 * k + 24);
        assert((96 * k + 24) % 16 == 8);
    } else {
        assert(delta == 7);
        assert(delta * (16 * k) + 4 * delta == 112 * k + 28);
        assert((112 * k + 28) % 8 == 4);
    }
}

pub proof fn lemma_pad16b_zero_bank_conflict(r1: int, r2: int, row_bytes: int)
    requires
        row_bytes > 0,
        row_bytes % 64 == 0,
        0 <= r1 < 8,
        0 <= r2 < 8,
        r1 != r2,
    ensures
        pad16b_bank_group(r1, row_bytes) != pad16b_bank_group(r2, row_bytes),
{
    let k = row_bytes / 64;
    assert(row_bytes == 64 * k);
    let d1 = r1 * (16 * k) + 4 * r1;
    let d2 = r2 * (16 * k) + 4 * r2;
    lemma_row8_pad16b_linear(r1, k);
    lemma_row8_pad16b_linear(r2, k);
    assert((r1 * (row_bytes + 16)) / 4 == d1);
    assert((r2 * (row_bytes + 16)) / 4 == d2);
    let delta = r1 - r2;
    lemma_mul_is_distributive_sub_other_way(16 * k, r1, r2);
    assert(d1 - d2 == delta * (16 * k) + 4 * delta);
    lemma_delta_mul_16k(delta, k);
}

/// 4-byte bank index (modulo 32) for a linear shared-memory row (`row_bytes % 32 == 16`).
pub open spec fn linear_bank_group(row: int, row_bytes: int) -> int {
    ((row * row_bytes) / 4) % 32
}

proof fn lemma_row8_linear_stride(r: int, k: int)
    requires
        0 <= r < 8,
    ensures
        r * (32 * k + 16) == 4 * (r * (8 * k) + 4 * r),
{
    if r == 0 {
    } else if r == 1 {
    } else if r == 2 {
    } else if r == 3 {
    } else if r == 4 {
    } else if r == 5 {
    } else if r == 6 {
    } else {
        assert(r == 7);
    }
}

proof fn lemma_delta_mul_8k(delta: int, k: int)
    requires
        -7 <= delta <= 7,
        delta != 0,
    ensures
        (delta * (8 * k) + 4 * delta) % 32 != 0,
{
    lemma_mul_is_associative(delta, 8, k);
    if delta == -7 {
        assert(delta * (8 * k) + 4 * delta == -56 * k - 28);
        assert((-56 * k - 28) % 8 == 4);
    } else if delta == -6 {
        assert(delta * (8 * k) + 4 * delta == -48 * k - 24);
        assert((-48 * k - 24) % 16 == 8);
    } else if delta == -5 {
        assert(delta * (8 * k) + 4 * delta == -40 * k - 20);
        assert((-40 * k - 20) % 8 == 4);
    } else if delta == -4 {
        assert(delta * (8 * k) + 4 * delta == -32 * k - 16);
        assert((-32 * k - 16) % 32 == 16);
    } else if delta == -3 {
        assert(delta * (8 * k) + 4 * delta == -24 * k - 12);
        assert((-24 * k - 12) % 8 == 4);
    } else if delta == -2 {
        assert(delta * (8 * k) + 4 * delta == -16 * k - 8);
        assert((-16 * k - 8) % 16 == 8);
    } else if delta == -1 {
        assert(delta * (8 * k) + 4 * delta == -8 * k - 4);
        assert((-8 * k - 4) % 8 == 4);
    } else if delta == 1 {
        assert(delta * (8 * k) + 4 * delta == 8 * k + 4);
        assert((8 * k + 4) % 8 == 4);
    } else if delta == 2 {
        assert(delta * (8 * k) + 4 * delta == 16 * k + 8);
        assert((16 * k + 8) % 16 == 8);
    } else if delta == 3 {
        assert(delta * (8 * k) + 4 * delta == 24 * k + 12);
        assert((24 * k + 12) % 8 == 4);
    } else if delta == 4 {
        assert(delta * (8 * k) + 4 * delta == 32 * k + 16);
        assert((32 * k + 16) % 32 == 16);
    } else if delta == 5 {
        assert(delta * (8 * k) + 4 * delta == 40 * k + 20);
        assert((40 * k + 20) % 8 == 4);
    } else if delta == 6 {
        assert(delta * (8 * k) + 4 * delta == 48 * k + 24);
        assert((48 * k + 24) % 16 == 8);
    } else {
        assert(delta == 7);
        assert(delta * (8 * k) + 4 * delta == 56 * k + 28);
        assert((56 * k + 28) % 8 == 4);
    }
}

pub proof fn lemma_linear_zero_bank_conflict(r1: int, r2: int, row_bytes: int)
    requires
        row_bytes > 0,
        row_bytes % 32 == 16,
        0 <= r1 < 8,
        0 <= r2 < 8,
        r1 != r2,
    ensures
        linear_bank_group(r1, row_bytes) != linear_bank_group(r2, row_bytes),
{
    let k = row_bytes / 32;
    assert(row_bytes == 32 * k + 16);
    let d1 = r1 * (8 * k) + 4 * r1;
    let d2 = r2 * (8 * k) + 4 * r2;
    assert(r1 * row_bytes == r1 * (32 * k + 16));
    assert(r2 * row_bytes == r2 * (32 * k + 16));
    lemma_row8_linear_stride(r1, k);
    lemma_row8_linear_stride(r2, k);
    assert((r1 * row_bytes) / 4 == d1);
    assert((r2 * row_bytes) / 4 == d2);
    let delta = r1 - r2;
    lemma_mul_is_distributive_sub_other_way(8 * k, r1, r2);
    assert(d1 - d2 == delta * (8 * k) + 4 * delta);
    lemma_delta_mul_8k(delta, k);
}

/// Byte-denominated geometry validity predicate for all canonical swizzle layouts.
pub open spec fn swizzle_geometry_valid(kind: SwizzleKind, rows: int, row_bytes: int) -> bool {
    rows > 0 && row_bytes > 0 && match kind {
        SwizzleKind::Linear => row_bytes % 32 == 16,
        SwizzleKind::Pad16B => row_bytes % 64 == 0,
        SwizzleKind::Xor32B => row_bytes % 32 == 0,
        SwizzleKind::Xor64B => row_bytes % 64 == 0,
        SwizzleKind::Xor128B => row_bytes % 128 == 0,
    }
}

/// Verified executable check validating byte-denominated swizzle geometry and linking every
/// layout directly to its bank-conflict-freedom and bijectivity theorem.
pub fn check_swizzle_layout(kind: SwizzleKind, rows: u32, row_bytes: u32, site_id: u32) -> (res:
    Result<(), CheckRejection>)
    ensures
        res is Ok <==> swizzle_geometry_valid(kind, rows as int, row_bytes as int),
        res is Ok && matches!(kind, SwizzleKind::Linear) ==> (forall|r1: int, r2: int|
            0 <= r1 < 8 && 0 <= r2 < 8 && r1 != r2 ==> #[trigger] linear_bank_group(
                r1,
                row_bytes as int,
            ) != #[trigger] linear_bank_group(r2, row_bytes as int)),
        res is Ok && matches!(kind, SwizzleKind::Xor32B) ==> (forall|r1: int, r2: int, c: int|
            0 <= r1 < 2 && 0 <= r2 < 2 && r1 != r2 && 0 <= c < 2 ==> xor1(c, r1) != xor1(c, r2)),
        res is Ok && matches!(kind, SwizzleKind::Xor64B) ==> (forall|r1: int, r2: int, c: int|
            0 <= r1 < 4 && 0 <= r2 < 4 && r1 != r2 && 0 <= c < 4 ==> xor2(c, r1) != xor2(c, r2)),
        res is Ok && matches!(kind, SwizzleKind::Xor128B) ==> (forall|r1: int, r2: int, c: int|
            0 <= r1 < 8 && 0 <= r2 < 8 && r1 != r2 && 0 <= c < 8 ==> xor3(c, r1) != xor3(c, r2))
            && (forall|r1: int, c1: int, r2: int, c2: int|
            0 <= r1 < rows as int && 0 <= c1 < (row_bytes as int) / 16 && 0 <= r2 < rows as int && 0
                <= c2 < (row_bytes as int) / 16 ==> (#[trigger] swizzle_xor128b_chunk(
                r1,
                c1,
                (row_bytes as int) / 16,
            ) == #[trigger] swizzle_xor128b_chunk(r2, c2, (row_bytes as int) / 16) ==> (r1 == r2
                && c1 == c2))),
        res is Ok && matches!(kind, SwizzleKind::Pad16B) ==> (forall|r1: int, r2: int|
            0 <= r1 < 8 && 0 <= r2 < 8 && r1 != r2 ==> #[trigger] pad16b_bank_group(
                r1,
                row_bytes as int,
            ) != #[trigger] pad16b_bank_group(r2, row_bytes as int)),
{
    if rows == 0 || row_bytes == 0 {
        return Err(
            reject(
                RejectVerdict::Fail,
                CheckDomain::Memory,
                site_id,
                RejectCode::SwizzleLayoutMismatch,
            ),
        );
    }
    let ok = match kind {
        SwizzleKind::Linear => row_bytes % 32 == 16,
        SwizzleKind::Pad16B => row_bytes % 64 == 0,
        SwizzleKind::Xor32B => row_bytes % 32 == 0,
        SwizzleKind::Xor64B => row_bytes % 64 == 0,
        SwizzleKind::Xor128B => row_bytes % 128 == 0,
    };
    if !ok {
        return Err(
            reject(
                RejectVerdict::Fail,
                CheckDomain::Memory,
                site_id,
                RejectCode::SwizzleLayoutMismatch,
            ),
        );
    }
    proof {
        match kind {
            SwizzleKind::Linear => {
                assert forall|r1: int, r2: int|
                    0 <= r1 < 8 && 0 <= r2 < 8 && r1 != r2 implies #[trigger] linear_bank_group(
                    r1,
                    row_bytes as int,
                ) != #[trigger] linear_bank_group(r2, row_bytes as int) by {
                    lemma_linear_zero_bank_conflict(r1, r2, row_bytes as int);
                }
            },
            SwizzleKind::Xor32B => {
                assert forall|r1: int, r2: int, c: int|
                    0 <= r1 < 2 && 0 <= r2 < 2 && r1 != r2 && 0 <= c < 2 implies xor1(c, r1)
                    != xor1(c, r2) by {
                    lemma_xor32b_zero_bank_conflict(r1, r2, c);
                }
            },
            SwizzleKind::Xor64B => {
                assert forall|r1: int, r2: int, c: int|
                    0 <= r1 < 4 && 0 <= r2 < 4 && r1 != r2 && 0 <= c < 4 implies xor2(c, r1)
                    != xor2(c, r2) by {
                    lemma_xor64b_zero_bank_conflict(r1, r2, c);
                }
            },
            SwizzleKind::Xor128B => {
                assert forall|r1: int, r2: int, c: int|
                    0 <= r1 < 8 && 0 <= r2 < 8 && r1 != r2 && 0 <= c < 8 implies xor3(c, r1)
                    != xor3(c, r2) by {
                    lemma_xor128b_zero_bank_conflict(r1, r2, c);
                }
                assert forall|r1: int, c1: int, r2: int, c2: int|
                    0 <= r1 < rows as int && 0 <= c1 < (row_bytes as int) / 16 && 0 <= r2
                        < rows as int && 0 <= c2 < (row_bytes as int) / 16
                        && #[trigger] swizzle_xor128b_chunk(r1, c1, (row_bytes as int) / 16)
                        == #[trigger] swizzle_xor128b_chunk(
                        r2,
                        c2,
                        (row_bytes as int) / 16,
                    ) implies (r1 == r2 && c1 == c2) by {
                    lemma_swizzle_xor128b_in_bounds_and_injective(
                        r1,
                        c1,
                        r2,
                        c2,
                        rows as int,
                        (row_bytes as int) / 16,
                    );
                }
            },
            SwizzleKind::Pad16B => {
                assert forall|r1: int, r2: int|
                    0 <= r1 < 8 && 0 <= r2 < 8 && r1 != r2 implies #[trigger] pad16b_bank_group(
                    r1,
                    row_bytes as int,
                ) != #[trigger] pad16b_bank_group(r2, row_bytes as int) by {
                    lemma_pad16b_zero_bank_conflict(r1, r2, row_bytes as int);
                }
            },
        }
    }
    Ok(())
}

} // verus!
