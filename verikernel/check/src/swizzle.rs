//! Verified 2D-to-1D row-major flattening and byte-denominated conflict-free shared-memory
//! swizzle theorems for all four non-linear canonical layouts (`Pad16B`, `Xor32B`, `Xor64B`, `Xor128B`).
use verikernel_model::launch::SwizzleKind;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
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
pub fn check_swizzle_layout(kind: SwizzleKind, rows: u32, row_bytes: u32) -> (res: bool)
    ensures
        res <==> swizzle_geometry_valid(kind, rows as int, row_bytes as int),
        res && matches!(kind, SwizzleKind::Linear) ==> (forall|r1: int, r2: int|
            0 <= r1 < 8 && 0 <= r2 < 8 && r1 != r2 ==> #[trigger] linear_bank_group(
                r1,
                row_bytes as int,
            ) != #[trigger] linear_bank_group(r2, row_bytes as int)),
        res && matches!(kind, SwizzleKind::Xor32B) ==> (forall|r1: int, r2: int, c: int|
            0 <= r1 < 2 && 0 <= r2 < 2 && r1 != r2 && 0 <= c < 2 ==> xor1(c, r1) != xor1(c, r2)),
        res && matches!(kind, SwizzleKind::Xor64B) ==> (forall|r1: int, r2: int, c: int|
            0 <= r1 < 4 && 0 <= r2 < 4 && r1 != r2 && 0 <= c < 4 ==> xor2(c, r1) != xor2(c, r2)),
        res && matches!(kind, SwizzleKind::Xor128B) ==> (forall|r1: int, r2: int, c: int|
            0 <= r1 < 8 && 0 <= r2 < 8 && r1 != r2 && 0 <= c < 8 ==> xor3(c, r1) != xor3(c, r2))
            && (forall|r1: int, c1: int, r2: int, c2: int|
            0 <= r1 < rows as int && 0 <= c1 < (row_bytes as int) / 16 && 0 <= r2 < rows as int && 0
                <= c2 < (row_bytes as int) / 16 ==> (#[trigger] swizzle_xor128b_chunk(
                r1,
                c1,
                (row_bytes as int) / 16,
            ) == #[trigger] swizzle_xor128b_chunk(r2, c2, (row_bytes as int) / 16) ==> (r1 == r2
                && c1 == c2))),
        res && matches!(kind, SwizzleKind::Pad16B) ==> (forall|r1: int, r2: int|
            0 <= r1 < 8 && 0 <= r2 < 8 && r1 != r2 ==> #[trigger] pad16b_bank_group(
                r1,
                row_bytes as int,
            ) != #[trigger] pad16b_bank_group(r2, row_bytes as int)),
{
    if rows == 0 || row_bytes == 0 {
        return false;
    }
    let ok = match kind {
        SwizzleKind::Linear => row_bytes % 32 == 16,
        SwizzleKind::Pad16B => row_bytes % 64 == 0,
        SwizzleKind::Xor32B => row_bytes % 32 == 0,
        SwizzleKind::Xor64B => row_bytes % 64 == 0,
        SwizzleKind::Xor128B => row_bytes % 128 == 0,
    };
    if !ok {
        return false;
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
    true
}

/// Number of rows (and 16-byte chunks) in one swizzle period.
pub open spec fn swizzle_period_chunks(kind: SwizzleKind) -> int {
    match kind {
        SwizzleKind::Linear | SwizzleKind::Pad16B => 1,
        SwizzleKind::Xor32B => 2,
        SwizzleKind::Xor64B => 4,
        SwizzleKind::Xor128B => 8,
    }
}

/// Canonical inner-row byte atom required for TMA swizzle correspondence.
pub open spec fn swizzle_atom_bytes(kind: SwizzleKind) -> int {
    match kind {
        SwizzleKind::Linear => 16,
        SwizzleKind::Pad16B => 64,
        SwizzleKind::Xor32B => 32,
        SwizzleKind::Xor64B => 64,
        SwizzleKind::Xor128B => 128,
    }
}

/// Required TMA shared-memory base alignment in bytes so hardware physical-address
/// swizzling agrees with tile-relative `ldmatrix`/`stmatrix` XOR addressing.
pub open spec fn tma_base_align(kind: SwizzleKind) -> int {
    match kind {
        SwizzleKind::Linear | SwizzleKind::Pad16B => 128,
        SwizzleKind::Xor32B => 256,
        SwizzleKind::Xor64B => 512,
        SwizzleKind::Xor128B => 1024,
    }
}

/// Executable TMA shared-memory base alignment query.
pub fn tma_required_base_align(kind: SwizzleKind) -> (align: u32)
    ensures
        align as int == tma_base_align(kind),
{
    match kind {
        SwizzleKind::Linear | SwizzleKind::Pad16B => 128,
        SwizzleKind::Xor32B => 256,
        SwizzleKind::Xor64B => 512,
        SwizzleKind::Xor128B => 1024,
    }
}

/// Hardware `Swizzle<B,4,3>` 16-byte chunk permutation (`(byte_off >> 7) & mask` XORed into bits 4..).
pub open spec fn swizzle_lin_chunk(kind: SwizzleKind, lin_chunk: int) -> int {
    match kind {
        SwizzleKind::Linear | SwizzleKind::Pad16B => lin_chunk,
        SwizzleKind::Xor32B => (lin_chunk / 2) * 2 + xor1(lin_chunk % 2, (lin_chunk / 8) % 2),
        SwizzleKind::Xor64B => (lin_chunk / 4) * 4 + xor2(lin_chunk % 4, (lin_chunk / 8) % 4),
        SwizzleKind::Xor128B => (lin_chunk / 8) * 8 + xor3(lin_chunk % 8, (lin_chunk / 8) % 8),
    }
}

/// Column 16-byte chunk permutation for one row under `Swizzle<B,4,3>` at canonical atom width
/// (`Xor32B`: 32B/row -> `(row / 4) % 2`; `Xor64B`: 64B/row -> `(row / 2) % 4`;
/// `Xor128B`: 128B/row -> `row % 8`).
pub open spec fn swizzle_col_chunk(kind: SwizzleKind, row: int, chunk: int) -> int {
    match kind {
        SwizzleKind::Linear | SwizzleKind::Pad16B => chunk,
        SwizzleKind::Xor32B => (chunk / 2) * 2 + xor1(chunk % 2, (row / 4) % 2),
        SwizzleKind::Xor64B => (chunk / 4) * 4 + xor2(chunk % 4, (row / 2) % 4),
        SwizzleKind::Xor128B => (chunk / 8) * 8 + xor3(chunk % 8, row % 8),
    }
}

/// Unified `Swizzle<B,4,3>` 16-byte chunk index inside a tile of `(rows, row_chunks)`.
pub open spec fn swizzle_chunk(kind: SwizzleKind, row: int, chunk: int, row_chunks: int) -> int {
    match kind {
        SwizzleKind::Pad16B => row * (row_chunks + 1) + chunk,
        _ => swizzle_lin_chunk(kind, row * row_chunks + chunk),
    }
}

/// Two-sided inverse of `swizzle_chunk` on `[0, rows * row_chunks)` for all non-padded layouts.
pub open spec fn unswizzle_chunk(kind: SwizzleKind, phys_chunk: int, row_chunks: int) -> (
    int,
    int,
) {
    let lin = swizzle_lin_chunk(kind, phys_chunk);
    (lin / row_chunks, lin % row_chunks)
}

/// Unified swizzled tile-relative byte offset for `(row, col_bytes)`.
pub open spec fn swizzle_byte_offset(
    kind: SwizzleKind,
    row: int,
    col_bytes: int,
    row_bytes: int,
) -> int {
    16 * swizzle_chunk(kind, row, col_bytes / 16, row_bytes / 16) + (col_bytes % 16)
}

/// Two-sided inverse of `swizzle_byte_offset` on `[0, rows * row_bytes)`.
pub open spec fn unswizzle_byte_offset(kind: SwizzleKind, phys_byte: int, row_bytes: int) -> (
    int,
    int,
) {
    let (r, c) = unswizzle_chunk(kind, phys_byte / 16, row_bytes / 16);
    (r, 16 * c + (phys_byte % 16))
}

proof fn lemma_swizzle_lin_chunk_involution(kind: SwizzleKind, lin_chunk: int, total_chunks: int)
    requires
        !matches!(kind, SwizzleKind::Pad16B),
        total_chunks > 0,
        total_chunks % swizzle_period_chunks(kind) == 0,
        0 <= lin_chunk < total_chunks,
    ensures
        0 <= swizzle_lin_chunk(kind, lin_chunk) < total_chunks,
        swizzle_lin_chunk(kind, swizzle_lin_chunk(kind, lin_chunk)) == lin_chunk,
{
    match kind {
        SwizzleKind::Linear => {},
        SwizzleKind::Xor32B => {
            let b = lin_chunk / 2;
            let l = lin_chunk % 2;
            let atom8 = lin_chunk / 8;
            let a = atom8 % 2;
            lemma_xor1_bijective(l, a);
            let xl = xor1(l, a);
            let swz = b * 2 + xl;
            lemma_fundamental_div_mod_converse(swz, 2, b, xl);
            let rem8 = (b % 4) * 2 + xl;
            assert(swz == atom8 * 8 + rem8 && 0 <= rem8 < 8);
            lemma_fundamental_div_mod_converse(swz, 8, atom8, rem8);
            assert(0 <= b && (b + 1) * 2 <= total_chunks);
        },
        SwizzleKind::Xor64B => {
            let b = lin_chunk / 4;
            let l = lin_chunk % 4;
            let atom8 = lin_chunk / 8;
            let a = atom8 % 4;
            lemma_xor2_bijective(l, a);
            let xl = xor2(l, a);
            let swz = b * 4 + xl;
            lemma_fundamental_div_mod_converse(swz, 4, b, xl);
            let rem8 = (b % 2) * 4 + xl;
            assert(swz == atom8 * 8 + rem8 && 0 <= rem8 < 8);
            lemma_fundamental_div_mod_converse(swz, 8, atom8, rem8);
            assert(0 <= b && (b + 1) * 4 <= total_chunks);
        },
        SwizzleKind::Xor128B => {
            let b = lin_chunk / 8;
            let l = lin_chunk % 8;
            let a = b % 8;
            lemma_xor3_bijective(l, a);
            let xl = xor3(l, a);
            let swz = b * 8 + xl;
            lemma_fundamental_div_mod_converse(swz, 8, b, xl);
            assert(0 <= b && (b + 1) * 8 <= total_chunks);
        },
        SwizzleKind::Pad16B => {},
    }
}

/// Full bijectivity (bounds, left-inverse / injectivity, and right-inverse / surjectivity)
/// of `swizzle_chunk` on `[0, rows) x [0, row_chunks)` for all four TMA/WGMMA layouts.
pub proof fn lemma_swizzle_chunk_bijective(
    kind: SwizzleKind,
    row: int,
    chunk: int,
    phys_chunk: int,
    rows: int,
    row_chunks: int,
)
    requires
        !matches!(kind, SwizzleKind::Pad16B),
        rows > 0,
        row_chunks > 0,
        row_chunks % swizzle_period_chunks(kind) == 0,
        0 <= row < rows,
        0 <= chunk < row_chunks,
        0 <= phys_chunk < rows * row_chunks,
    ensures
        0 <= swizzle_chunk(kind, row, chunk, row_chunks) < rows * row_chunks,
        unswizzle_chunk(kind, swizzle_chunk(kind, row, chunk, row_chunks), row_chunks) == (
            row,
            chunk,
        ),
        ({
            let (ur, uc) = unswizzle_chunk(kind, phys_chunk, row_chunks);
            &&& 0 <= ur < rows && 0 <= uc < row_chunks
            &&& swizzle_chunk(kind, ur, uc, row_chunks) == phys_chunk
        }),
{
    let p = swizzle_period_chunks(kind);
    let q = row_chunks / p;
    assert(row_chunks == q * p);
    assert(rows * row_chunks == (rows * q) * p) by (nonlinear_arith)
        requires
            row_chunks == q * p,
    ;
    lemma_fundamental_div_mod_converse(rows * row_chunks, p, rows * q, 0);
    lemma_flatten_2d_in_bounds(row, chunk, 1, rows, row_chunks);
    let lin = row * row_chunks + chunk;
    lemma_fundamental_div_mod_converse(lin, row_chunks, row, chunk);
    lemma_swizzle_lin_chunk_involution(kind, lin, rows * row_chunks);

    lemma_swizzle_lin_chunk_involution(kind, phys_chunk, rows * row_chunks);
    let unlin = swizzle_lin_chunk(kind, phys_chunk);
    let ur = unlin / row_chunks;
    let uc = unlin % row_chunks;
    lemma_fundamental_div_mod(unlin, row_chunks);
    if ur >= rows {
        lemma_mul_inequality(rows, ur, row_chunks);
        lemma_mul_is_commutative(rows, row_chunks);
        lemma_mul_is_commutative(ur, row_chunks);
    }
    assert(0 <= ur < rows && 0 <= uc < row_chunks);
    assert(ur * row_chunks + uc == unlin);
}

/// Full byte-level bijectivity of `swizzle_byte_offset` on `[0, rows) x [0, row_bytes)`.
pub proof fn lemma_swizzle_byte_offset_bijective(
    kind: SwizzleKind,
    row: int,
    col_bytes: int,
    phys_byte: int,
    rows: int,
    row_bytes: int,
)
    requires
        !matches!(kind, SwizzleKind::Pad16B),
        rows > 0,
        row_bytes > 0,
        row_bytes % 16 == 0,
        (row_bytes / 16) % swizzle_period_chunks(kind) == 0,
        0 <= row < rows,
        0 <= col_bytes < row_bytes,
        0 <= phys_byte < rows * row_bytes,
    ensures
        0 <= swizzle_byte_offset(kind, row, col_bytes, row_bytes) < rows * row_bytes,
        unswizzle_byte_offset(kind, swizzle_byte_offset(kind, row, col_bytes, row_bytes), row_bytes)
            == (row, col_bytes),
        ({
            let (ur, uc) = unswizzle_byte_offset(kind, phys_byte, row_bytes);
            &&& 0 <= ur < rows && 0 <= uc < row_bytes
            &&& swizzle_byte_offset(kind, ur, uc, row_bytes) == phys_byte
        }),
{
    let row_chunks = row_bytes / 16;
    assert(rows * row_bytes == 16 * (rows * row_chunks)) by (nonlinear_arith)
        requires
            row_bytes == 16 * row_chunks,
    ;
    let c = col_bytes / 16;
    let intra = col_bytes % 16;
    let pc = phys_byte / 16;
    let pintra = phys_byte % 16;
    lemma_swizzle_chunk_bijective(kind, row, c, pc, rows, row_chunks);
    let sc = swizzle_chunk(kind, row, c, row_chunks);
    let out = 16 * sc + intra;
    assert(out / 16 == sc && out % 16 == intra);
    let (ur, uc) = unswizzle_chunk(kind, pc, row_chunks);
    assert((16 * uc + pintra) / 16 == uc && (16 * uc + pintra) % 16 == pintra);
}

/// Hardware TMA `Swizzle<B,4,3>` physical-address swizzle applied directly to
/// `base + row * row_bytes + col_bytes` (`(lin >> 7) & mask` XORed into bits 4..).
pub open spec fn tma_phys_swizzle_byte(
    kind: SwizzleKind,
    base: int,
    row: int,
    col_bytes: int,
    row_bytes: int,
) -> int {
    let lin = base + row * row_bytes + col_bytes;
    16 * swizzle_lin_chunk(kind, lin / 16) + (lin % 16)
}

/// Tile-relative `ldmatrix`/`stmatrix` XOR swizzled address from `base`.
pub open spec fn ldmatrix_swizzle_byte(
    kind: SwizzleKind,
    base: int,
    row: int,
    col_bytes: int,
    row_bytes: int,
) -> int {
    base + swizzle_byte_offset(kind, row, col_bytes, row_bytes)
}

/// Valid TMA box row width for physical-to-tile swizzle correspondence.
pub open spec fn tma_box_row_bytes_valid(kind: SwizzleKind, row_bytes: int) -> bool {
    match kind {
        SwizzleKind::Linear => row_bytes > 0 && row_bytes % 16 == 0,
        SwizzleKind::Xor32B => row_bytes == 32,
        SwizzleKind::Xor64B => row_bytes == 64,
        SwizzleKind::Xor128B => row_bytes == 128,
        SwizzleKind::Pad16B => false,
    }
}

proof fn lemma_tma_matches_ldmatrix_linear(base: int, row: int, col_bytes: int, row_bytes: int)
    requires
        base >= 0,
        base % 128 == 0,
        row >= 0,
        row_bytes > 0,
        row_bytes % 16 == 0,
        0 <= col_bytes < row_bytes,
    ensures
        tma_phys_swizzle_byte(SwizzleKind::Linear, base, row, col_bytes, row_bytes)
            == ldmatrix_swizzle_byte(SwizzleKind::Linear, base, row, col_bytes, row_bytes),
{
    let base_chunks = base / 16;
    let row_chunks = row_bytes / 16;
    let c = col_bytes / 16;
    let intra = col_bytes % 16;
    let lin = base + row * row_bytes + col_bytes;
    let chunk = base_chunks + row * row_chunks + c;
    assert(lin == 16 * chunk + intra) by (nonlinear_arith)
        requires
            lin == base + row * row_bytes + col_bytes,
            base == 16 * base_chunks,
            row_bytes == 16 * row_chunks,
            col_bytes == 16 * c + intra,
            chunk == base_chunks + row * row_chunks + c,
    ;
    lemma_fundamental_div_mod_converse(lin, 16, chunk, intra);
    assert(swizzle_chunk(SwizzleKind::Linear, row, c, row_chunks) == row * row_chunks + c);
    assert(16 * chunk + intra == base + 16 * (row * row_chunks + c) + intra) by (nonlinear_arith)
        requires
            base == 16 * base_chunks,
            chunk == base_chunks + row * row_chunks + c,
    ;
}

proof fn lemma_tma_matches_ldmatrix_xor32b(base: int, row: int, col_bytes: int)
    requires
        base >= 0,
        base % 256 == 0,
        row >= 0,
        0 <= col_bytes < 32,
    ensures
        tma_phys_swizzle_byte(SwizzleKind::Xor32B, base, row, col_bytes, 32)
            == ldmatrix_swizzle_byte(SwizzleKind::Xor32B, base, row, col_bytes, 32),
        swizzle_chunk(SwizzleKind::Xor32B, row, col_bytes / 16, 2) == row * 2 + swizzle_col_chunk(
            SwizzleKind::Xor32B,
            row,
            col_bytes / 16,
        ),
{
    let k = base / 256;
    let c = col_bytes / 16;
    let intra = col_bytes % 16;
    assert(base == 256 * k);
    lemma_fundamental_div_mod_converse(c, 2, 0, c);
    let tchunk = row * 2 + c;
    let chunk = 16 * k + tchunk;
    let lin = base + row * 32 + col_bytes;
    assert(lin == 16 * chunk + intra);
    lemma_fundamental_div_mod_converse(lin, 16, chunk, intra);
    lemma_fundamental_div_mod_converse(tchunk, 2, row, c);
    lemma_fundamental_div_mod_converse(tchunk, 8, row / 4, (row % 4) * 2 + c);
    lemma_fundamental_div_mod_converse(chunk, 2, 8 * k + row, c);
    lemma_fundamental_div_mod_converse(chunk, 8, 2 * k + row / 4, (row % 4) * 2 + c);
    lemma_fundamental_div_mod_converse(2 * k + row / 4, 2, k + (row / 4) / 2, (row / 4) % 2);
}

proof fn lemma_tma_matches_ldmatrix_xor64b(base: int, row: int, col_bytes: int)
    requires
        base >= 0,
        base % 512 == 0,
        row >= 0,
        0 <= col_bytes < 64,
    ensures
        tma_phys_swizzle_byte(SwizzleKind::Xor64B, base, row, col_bytes, 64)
            == ldmatrix_swizzle_byte(SwizzleKind::Xor64B, base, row, col_bytes, 64),
        swizzle_chunk(SwizzleKind::Xor64B, row, col_bytes / 16, 4) == row * 4 + swizzle_col_chunk(
            SwizzleKind::Xor64B,
            row,
            col_bytes / 16,
        ),
{
    let k = base / 512;
    let c = col_bytes / 16;
    let intra = col_bytes % 16;
    assert(base == 512 * k);
    lemma_fundamental_div_mod_converse(c, 4, 0, c);
    let tchunk = row * 4 + c;
    let chunk = 32 * k + tchunk;
    let lin = base + row * 64 + col_bytes;
    assert(lin == 16 * chunk + intra);
    lemma_fundamental_div_mod_converse(lin, 16, chunk, intra);
    lemma_fundamental_div_mod_converse(tchunk, 4, row, c);
    lemma_fundamental_div_mod_converse(tchunk, 8, row / 2, (row % 2) * 4 + c);
    lemma_fundamental_div_mod_converse(chunk, 4, 8 * k + row, c);
    lemma_fundamental_div_mod_converse(chunk, 8, 4 * k + row / 2, (row % 2) * 4 + c);
    lemma_fundamental_div_mod_converse(4 * k + row / 2, 4, k + (row / 2) / 4, (row / 2) % 4);
}

proof fn lemma_tma_matches_ldmatrix_xor128b(base: int, row: int, col_bytes: int)
    requires
        base >= 0,
        base % 1024 == 0,
        row >= 0,
        0 <= col_bytes < 128,
    ensures
        tma_phys_swizzle_byte(SwizzleKind::Xor128B, base, row, col_bytes, 128)
            == ldmatrix_swizzle_byte(SwizzleKind::Xor128B, base, row, col_bytes, 128),
        swizzle_chunk(SwizzleKind::Xor128B, row, col_bytes / 16, 8) == row * 8 + swizzle_col_chunk(
            SwizzleKind::Xor128B,
            row,
            col_bytes / 16,
        ),
{
    let k = base / 1024;
    let c = col_bytes / 16;
    let intra = col_bytes % 16;
    assert(base == 1024 * k);
    lemma_fundamental_div_mod_converse(c, 8, 0, c);
    let tchunk = row * 8 + c;
    let chunk = 64 * k + tchunk;
    let lin = base + row * 128 + col_bytes;
    assert(lin == 16 * chunk + intra);
    lemma_fundamental_div_mod_converse(lin, 16, chunk, intra);
    lemma_fundamental_div_mod_converse(tchunk, 8, row, c);
    lemma_fundamental_div_mod_converse(chunk, 8, 8 * k + row, c);
    lemma_fundamental_div_mod_converse(8 * k + row, 8, k + row / 8, row % 8);
}

proof fn lemma_xor32b_8row_bank_conflict_free(r1: int, r2: int, col_bytes: int)
    requires
        0 <= r1 < 8,
        0 <= r2 < 8,
        r1 != r2,
        0 <= col_bytes < 32,
    ensures
        swizzle_chunk(SwizzleKind::Xor32B, r1, col_bytes / 16, 2) % 8 != swizzle_chunk(
            SwizzleKind::Xor32B,
            r2,
            col_bytes / 16,
            2,
        ) % 8,
{
    let c = col_bytes / 16;
    lemma_tma_matches_ldmatrix_xor32b(0, r1, col_bytes);
    lemma_tma_matches_ldmatrix_xor32b(0, r2, col_bytes);
    let sc1 = swizzle_chunk(SwizzleKind::Xor32B, r1, c, 2);
    let sc2 = swizzle_chunk(SwizzleKind::Xor32B, r2, c, 2);
    let hi1 = r1 / 4;
    let lo1 = r1 % 4;
    let hi2 = r2 / 4;
    let lo2 = r2 % 4;
    lemma_xor1_bijective(c, hi1);
    lemma_xor1_bijective(c, hi2);
    let x1 = xor1(c, hi1);
    let x2 = xor1(c, hi2);
    let q1 = 2 * lo1 + x1;
    let q2 = 2 * lo2 + x2;
    lemma_fundamental_div_mod_converse(sc1, 8, hi1, q1);
    lemma_fundamental_div_mod_converse(sc2, 8, hi2, q2);
    if q1 == q2 {
        lemma_fundamental_div_mod_converse(q1, 2, lo1, x1);
        lemma_fundamental_div_mod_converse(q2, 2, lo2, x2);
        if hi1 != hi2 {
            lemma_xor32b_zero_bank_conflict(hi1, hi2, c);
        }
        assert(r1 == r2);
    }
}

proof fn lemma_xor64b_8row_bank_conflict_free(r1: int, r2: int, col_bytes: int)
    requires
        0 <= r1 < 8,
        0 <= r2 < 8,
        r1 != r2,
        0 <= col_bytes < 64,
    ensures
        swizzle_chunk(SwizzleKind::Xor64B, r1, col_bytes / 16, 4) % 8 != swizzle_chunk(
            SwizzleKind::Xor64B,
            r2,
            col_bytes / 16,
            4,
        ) % 8,
{
    let c = col_bytes / 16;
    lemma_tma_matches_ldmatrix_xor64b(0, r1, col_bytes);
    lemma_tma_matches_ldmatrix_xor64b(0, r2, col_bytes);
    let sc1 = swizzle_chunk(SwizzleKind::Xor64B, r1, c, 4);
    let sc2 = swizzle_chunk(SwizzleKind::Xor64B, r2, c, 4);
    let hi1 = r1 / 2;
    let lo1 = r1 % 2;
    let hi2 = r2 / 2;
    let lo2 = r2 % 2;
    lemma_xor2_bijective(c, hi1);
    lemma_xor2_bijective(c, hi2);
    let x1 = xor2(c, hi1);
    let x2 = xor2(c, hi2);
    let q1 = 4 * lo1 + x1;
    let q2 = 4 * lo2 + x2;
    lemma_fundamental_div_mod_converse(sc1, 8, hi1, q1);
    lemma_fundamental_div_mod_converse(sc2, 8, hi2, q2);
    if q1 == q2 {
        lemma_fundamental_div_mod_converse(q1, 4, lo1, x1);
        lemma_fundamental_div_mod_converse(q2, 4, lo2, x2);
        if hi1 != hi2 {
            lemma_xor64b_zero_bank_conflict(hi1, hi2, c);
        }
        assert(r1 == r2);
    }
}

proof fn lemma_xor128b_8row_bank_conflict_free(r1: int, r2: int, col_bytes: int)
    requires
        0 <= r1 < 8,
        0 <= r2 < 8,
        r1 != r2,
        0 <= col_bytes < 128,
    ensures
        swizzle_chunk(SwizzleKind::Xor128B, r1, col_bytes / 16, 8) % 8 != swizzle_chunk(
            SwizzleKind::Xor128B,
            r2,
            col_bytes / 16,
            8,
        ) % 8,
{
    let c = col_bytes / 16;
    lemma_tma_matches_ldmatrix_xor128b(0, r1, col_bytes);
    lemma_tma_matches_ldmatrix_xor128b(0, r2, col_bytes);
    let sc1 = swizzle_chunk(SwizzleKind::Xor128B, r1, c, 8);
    let sc2 = swizzle_chunk(SwizzleKind::Xor128B, r2, c, 8);
    lemma_xor3_bijective(c, r1);
    lemma_xor3_bijective(c, r2);
    lemma_fundamental_div_mod_converse(sc1, 8, r1, xor3(c, r1));
    lemma_fundamental_div_mod_converse(sc2, 8, r2, xor3(c, r2));
    lemma_xor128b_zero_bank_conflict(r1, r2, c);
}

/// Proves true 8-row 32-bank (8 x 16B bank-quad) conflict freedom across `Xor32B`, `Xor64B`,
/// and `Xor128B`: any two distinct rows in `[0, 8)` at the same column map to distinct 16B
/// shared-memory bank quads `(addr / 16) % 8` (both tile-relative and from any 128B-aligned base).
pub proof fn lemma_swizzle_8row_bank_conflict_free(
    kind: SwizzleKind,
    base: int,
    r1: int,
    r2: int,
    col_bytes: int,
    row_bytes: int,
)
    requires
        !(kind is Linear || kind is Pad16B),
        base >= 0,
        base % 128 == 0,
        tma_box_row_bytes_valid(kind, row_bytes),
        0 <= r1 < 8,
        0 <= r2 < 8,
        r1 != r2,
        0 <= col_bytes < row_bytes,
    ensures
        (swizzle_byte_offset(kind, r1, col_bytes, row_bytes) / 16) % 8 != (swizzle_byte_offset(
            kind,
            r2,
            col_bytes,
            row_bytes,
        ) / 16) % 8,
        (ldmatrix_swizzle_byte(kind, base, r1, col_bytes, row_bytes) / 16) % 8 != (
        ldmatrix_swizzle_byte(kind, base, r2, col_bytes, row_bytes) / 16) % 8,
{
    let c = col_bytes / 16;
    let intra = col_bytes % 16;
    let b8 = base / 128;
    assert(base == 128 * b8);
    let sc1 = swizzle_chunk(kind, r1, c, row_bytes / 16);
    let sc2 = swizzle_chunk(kind, r2, c, row_bytes / 16);
    lemma_fundamental_div_mod_converse(16 * sc1 + intra, 16, sc1, intra);
    lemma_fundamental_div_mod_converse(16 * sc2 + intra, 16, sc2, intra);
    lemma_fundamental_div_mod_converse(base + (16 * sc1 + intra), 16, 8 * b8 + sc1, intra);
    lemma_fundamental_div_mod_converse(base + (16 * sc2 + intra), 16, 8 * b8 + sc2, intra);
    lemma_fundamental_div_mod_converse(8 * b8 + sc1, 8, b8 + sc1 / 8, sc1 % 8);
    lemma_fundamental_div_mod_converse(8 * b8 + sc2, 8, b8 + sc2 / 8, sc2 % 8);
    match kind {
        SwizzleKind::Xor32B => lemma_xor32b_8row_bank_conflict_free(r1, r2, col_bytes),
        SwizzleKind::Xor64B => lemma_xor64b_8row_bank_conflict_free(r1, r2, col_bytes),
        SwizzleKind::Xor128B => lemma_xor128b_8row_bank_conflict_free(r1, r2, col_bytes),
        _ => {},
    }
}

/// Proves exact byte-for-byte agreement between hardware TMA physical swizzling and
/// tile-relative `ldmatrix`/`stmatrix` XOR addressing whenever `base` satisfies
/// `tma_base_align(kind)` and `row_bytes` matches the swizzle atom.
pub proof fn lemma_tma_matches_ldmatrix_address(
    kind: SwizzleKind,
    base: int,
    row: int,
    col_bytes: int,
    rows: int,
    row_bytes: int,
)
    requires
        base >= 0,
        base % tma_base_align(kind) == 0,
        rows > 0,
        tma_box_row_bytes_valid(kind, row_bytes),
        0 <= row < rows,
        0 <= col_bytes < row_bytes,
    ensures
        tma_phys_swizzle_byte(kind, base, row, col_bytes, row_bytes) == ldmatrix_swizzle_byte(
            kind,
            base,
            row,
            col_bytes,
            row_bytes,
        ),
        base <= ldmatrix_swizzle_byte(kind, base, row, col_bytes, row_bytes) < base + rows
            * row_bytes,
{
    match kind {
        SwizzleKind::Linear => lemma_tma_matches_ldmatrix_linear(base, row, col_bytes, row_bytes),
        SwizzleKind::Xor32B => lemma_tma_matches_ldmatrix_xor32b(base, row, col_bytes),
        SwizzleKind::Xor64B => lemma_tma_matches_ldmatrix_xor64b(base, row, col_bytes),
        SwizzleKind::Xor128B => lemma_tma_matches_ldmatrix_xor128b(base, row, col_bytes),
        SwizzleKind::Pad16B => {},
    }
    assert(rows * row_bytes > 0) by (nonlinear_arith)
        requires
            rows > 0,
            row_bytes > 0,
    ;
    lemma_swizzle_byte_offset_bijective(kind, row, col_bytes, 0, rows, row_bytes);
}

/// 2-bit Hopper WGMMA shared-memory descriptor `layout_type` field (`bits[62..64]`).
pub open spec fn wgmma_layout_type(kind: SwizzleKind) -> Option<int> {
    match kind {
        SwizzleKind::Linear => Some(0),
        SwizzleKind::Xor128B => Some(1),
        SwizzleKind::Xor64B => Some(2),
        SwizzleKind::Xor32B => Some(3),
        SwizzleKind::Pad16B => None,
    }
}

/// Decoded Hopper 64-bit WGMMA shared-memory matrix descriptor fields.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct WgmmaSmemDescSpec {
    pub start_bytes: u32,
    pub lbo_bytes: u32,
    pub sbo_bytes: u32,
    pub swizzle: SwizzleKind,
}

pub open spec fn spec_wgmma_desc_legal(d: WgmmaSmemDescSpec) -> bool {
    &&& d.start_bytes < 262144 && d.start_bytes % 16 == 0
    &&& 0 < d.lbo_bytes < 262144 && d.lbo_bytes % 16 == 0
    &&& 0 < d.sbo_bytes < 262144 && d.sbo_bytes % 16 == 0
    &&& wgmma_layout_type(d.swizzle) is Some
}

pub open spec fn spec_encode_wgmma_desc(d: WgmmaSmemDescSpec) -> int {
    let layout = match wgmma_layout_type(d.swizzle) {
        Some(v) => v,
        None => 0,
    };
    (d.start_bytes as int) / 16 + 65536 * ((d.lbo_bytes as int) / 16) + 4294967296 * ((
    d.sbo_bytes as int) / 16) + 4611686018427387904 * layout
}

pub open spec fn spec_decode_wgmma_desc(word: u64) -> Option<WgmmaSmemDescSpec> {
    let w = word as int;
    let layout = w / 4611686018427387904;
    let swizzle = if layout == 0 {
        SwizzleKind::Linear
    } else if layout == 1 {
        SwizzleKind::Xor128B
    } else if layout == 2 {
        SwizzleKind::Xor64B
    } else {
        SwizzleKind::Xor32B
    };
    let d = WgmmaSmemDescSpec {
        start_bytes: (16 * (w % 16384)) as u32,
        lbo_bytes: (16 * ((w / 65536) % 16384)) as u32,
        sbo_bytes: (16 * ((w / 4294967296) % 16384)) as u32,
        swizzle,
    };
    if spec_wgmma_desc_legal(d) && spec_encode_wgmma_desc(d) == w {
        Some(d)
    } else {
        None
    }
}

proof fn lemma_wgmma_bit_extract(word: u64)
    ensures
        (word & 0x3fffu64) as int == (word as int) % 16384,
        ((word >> 16u64) & 0x3fffu64) as int == ((word as int) / 65536) % 16384,
        ((word >> 32u64) & 0x3fffu64) as int == ((word as int) / 4294967296) % 16384,
        (word >> 62u64) as int == (word as int) / 4611686018427387904,
{
    assert((word & 0x3fffu64) == word % 16384u64) by (bit_vector);
    assert(((word >> 16u64) & 0x3fffu64) == (word / 65536u64) % 16384u64) by (bit_vector);
    assert(((word >> 32u64) & 0x3fffu64) == (word / 4294967296u64) % 16384u64) by (bit_vector);
    assert((word >> 62u64) == word / 4611686018427387904u64) by (bit_vector);
}

proof fn lemma_wgmma_bit_pack(a: u64, l: u64, s: u64, k: u64)
    requires
        a < 16384,
        l < 16384,
        s < 16384,
        k < 4,
    ensures
        (a | (l << 16u64) | (s << 32u64) | (k << 62u64)) as int == (a as int) + 65536 * (l as int)
            + 4294967296 * (s as int) + 4611686018427387904 * (k as int),
{
    assert(a < 16384u64 && l < 16384u64 && s < 16384u64 && k < 4u64 ==> (a | (l << 16u64) | (s
        << 32u64) | (k << 62u64)) == a + 65536u64 * l + 4294967296u64 * s + 4611686018427387904u64
        * k) by (bit_vector);
}

/// Verified executable decoder for a 64-bit Hopper WGMMA shared-memory descriptor.
/// Rejects any nonzero reserved bits or zero strides.
pub fn decode_wgmma_smem_desc(word: u64) -> (res: Option<WgmmaSmemDescSpec>)
    ensures
        res == spec_decode_wgmma_desc(word),
        res is Some ==> spec_wgmma_desc_legal(res->Some_0) && spec_encode_wgmma_desc(res->Some_0)
            == word as int,
{
    proof {
        lemma_wgmma_bit_extract(word);
    }
    let start_u = word & 0x3fffu64;
    let lbo_u = (word >> 16u64) & 0x3fffu64;
    let sbo_u = (word >> 32u64) & 0x3fffu64;
    let layout_u = word >> 62u64;
    if lbo_u == 0 || sbo_u == 0 {
        return None;
    }
    let rebuilt = start_u | (lbo_u << 16u64) | (sbo_u << 32u64) | (layout_u << 62u64);
    proof {
        lemma_wgmma_bit_pack(start_u, lbo_u, sbo_u, layout_u);
    }
    if rebuilt != word {
        return None;
    }
    let swizzle = if layout_u == 0 {
        SwizzleKind::Linear
    } else if layout_u == 1 {
        SwizzleKind::Xor128B
    } else if layout_u == 2 {
        SwizzleKind::Xor64B
    } else {
        SwizzleKind::Xor32B
    };
    Some(
        WgmmaSmemDescSpec {
            start_bytes: (start_u as u32) * 16,
            lbo_bytes: (lbo_u as u32) * 16,
            sbo_bytes: (sbo_u as u32) * 16,
            swizzle,
        },
    )
}

/// TMA tile shared-memory placement and swizzle geometry description.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct TmaTileLayout {
    pub swizzle: SwizzleKind,
    pub box_cols: u32,
    pub box_rows: u32,
    pub elem_bytes: u32,
    pub smem_base: u32,
    pub region_base: u32,
    pub region_bytes: u32,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SwizzleError {
    ZeroExtent,
    InvalidElemBytes,
    UnalignedRowBytes,
    UnalignedBase,
    OutOfBounds,
    SwizzleMismatch,
    InvalidDescriptorField,
    UnsupportedWgmmaSwizzle,
}

pub open spec fn spec_tma_tile_valid(tile: TmaTileLayout) -> bool {
    let row_bytes = (tile.box_cols as int) * (tile.elem_bytes as int);
    let total_bytes = (tile.box_rows as int) * row_bytes;
    &&& tile.box_cols > 0 && tile.box_rows > 0
    &&& (tile.elem_bytes == 1 || tile.elem_bytes == 2 || tile.elem_bytes == 4)
    &&& tma_box_row_bytes_valid(tile.swizzle, row_bytes)
    &&& total_bytes <= u32::MAX
    &&& (tile.smem_base as int) % tma_base_align(tile.swizzle) == 0
    &&& (tile.region_base as int) <= (tile.smem_base as int)
    &&& (tile.smem_base as int) + total_bytes <= (tile.region_base as int) + (
    tile.region_bytes as int)
    &&& (tile.region_base as int) + (tile.region_bytes as int) <= 4294967296
}

/// Bank-conflict-free & bijective TMA-to-`ldmatrix` correspondence property for a validated tile.
pub open spec fn spec_tma_tile_correspondence_holds(tile: TmaTileLayout) -> bool {
    let row_bytes = (tile.box_cols as int) * (tile.elem_bytes as int);
    let total = (tile.box_rows as int) * row_bytes;
    &&& forall|r: int, c: int|
        0 <= r < tile.box_rows as int && 0 <= c < row_bytes ==> #[trigger] tma_phys_swizzle_byte(
            tile.swizzle,
            tile.smem_base as int,
            r,
            c,
            row_bytes,
        ) == ldmatrix_swizzle_byte(tile.swizzle, tile.smem_base as int, r, c, row_bytes)
    &&& forall|r: int, c: int|
        0 <= r < tile.box_rows as int && 0 <= c < row_bytes ==> (tile.smem_base as int)
            <= #[trigger] ldmatrix_swizzle_byte(
            tile.swizzle,
            tile.smem_base as int,
            r,
            c,
            row_bytes,
        ) < (tile.smem_base as int) + total
    &&& forall|r: int, c: int|
        0 <= r < tile.box_rows as int && 0 <= c < row_bytes ==> unswizzle_byte_offset(
            tile.swizzle,
            #[trigger] swizzle_byte_offset(tile.swizzle, r, c, row_bytes),
            row_bytes,
        ) == (r, c)
    &&& (!(tile.swizzle is Linear || tile.swizzle is Pad16B) ==> forall|r1: int, r2: int, c: int|
        0 <= r1 < 8 && 0 <= r2 < 8 && r1 != r2 && 0 <= c < row_bytes ==> (
        #[trigger] swizzle_byte_offset(tile.swizzle, r1, c, row_bytes) / 16) % 8 != (
        #[trigger] swizzle_byte_offset(tile.swizzle, r2, c, row_bytes) / 16) % 8)
    &&& (!(tile.swizzle is Linear || tile.swizzle is Pad16B) ==> forall|r1: int, r2: int, c: int|
        0 <= r1 < 8 && 0 <= r2 < 8 && r1 != r2 && 0 <= c < row_bytes ==> (
        #[trigger] ldmatrix_swizzle_byte(tile.swizzle, tile.smem_base as int, r1, c, row_bytes)
            / 16) % 8 != (#[trigger] ldmatrix_swizzle_byte(
            tile.swizzle,
            tile.smem_base as int,
            r2,
            c,
            row_bytes,
        ) / 16) % 8)
}

pub proof fn lemma_valid_tma_tile_correspondence(tile: TmaTileLayout)
    requires
        spec_tma_tile_valid(tile),
    ensures
        spec_tma_tile_correspondence_holds(tile),
{
    let rb = (tile.box_cols as int) * (tile.elem_bytes as int);
    let total = (tile.box_rows as int) * rb;
    assert(total > 0) by (nonlinear_arith)
        requires
            tile.box_rows > 0,
            rb > 0,
            total == (tile.box_rows as int) * rb,
    ;
    assert forall|r: int, c: int|
        0 <= r < tile.box_rows as int && 0 <= c < rb implies #[trigger] tma_phys_swizzle_byte(
        tile.swizzle,
        tile.smem_base as int,
        r,
        c,
        rb,
    ) == ldmatrix_swizzle_byte(tile.swizzle, tile.smem_base as int, r, c, rb) by {
        lemma_tma_matches_ldmatrix_address(
            tile.swizzle,
            tile.smem_base as int,
            r,
            c,
            tile.box_rows as int,
            rb,
        );
    }
    assert forall|r: int, c: int| 0 <= r < tile.box_rows as int && 0 <= c < rb implies (
    tile.smem_base as int) <= #[trigger] ldmatrix_swizzle_byte(
        tile.swizzle,
        tile.smem_base as int,
        r,
        c,
        rb,
    ) < (tile.smem_base as int) + total by {
        lemma_tma_matches_ldmatrix_address(
            tile.swizzle,
            tile.smem_base as int,
            r,
            c,
            tile.box_rows as int,
            rb,
        );
    }
    assert forall|r: int, c: int|
        0 <= r < tile.box_rows as int && 0 <= c < rb implies unswizzle_byte_offset(
        tile.swizzle,
        #[trigger] swizzle_byte_offset(tile.swizzle, r, c, rb),
        rb,
    ) == (r, c) by {
        lemma_swizzle_byte_offset_bijective(tile.swizzle, r, c, 0, tile.box_rows as int, rb);
    }
    if !(tile.swizzle is Linear || tile.swizzle is Pad16B) {
        assert((tile.smem_base as int) % 128 == 0);
        assert forall|r1: int, r2: int, c: int|
            0 <= r1 < 8 && 0 <= r2 < 8 && r1 != r2 && 0 <= c < rb implies (
        #[trigger] swizzle_byte_offset(tile.swizzle, r1, c, rb) / 16) % 8 != (
        #[trigger] swizzle_byte_offset(tile.swizzle, r2, c, rb) / 16) % 8 by {
            lemma_swizzle_8row_bank_conflict_free(
                tile.swizzle,
                tile.smem_base as int,
                r1,
                r2,
                c,
                rb,
            );
        }
        assert forall|r1: int, r2: int, c: int|
            0 <= r1 < 8 && 0 <= r2 < 8 && r1 != r2 && 0 <= c < rb implies (
        #[trigger] ldmatrix_swizzle_byte(tile.swizzle, tile.smem_base as int, r1, c, rb) / 16) % 8
            != (#[trigger] ldmatrix_swizzle_byte(tile.swizzle, tile.smem_base as int, r2, c, rb)
            / 16) % 8 by {
            lemma_swizzle_8row_bank_conflict_free(
                tile.swizzle,
                tile.smem_base as int,
                r1,
                r2,
                c,
                rb,
            );
        }
    }
}

fn swizzle_eq(a: SwizzleKind, b: SwizzleKind) -> (eq: bool)
    ensures
        eq == (a == b),
{
    matches!(
        (a, b),
        (SwizzleKind::Linear, SwizzleKind::Linear)
            | (SwizzleKind::Pad16B, SwizzleKind::Pad16B)
            | (SwizzleKind::Xor32B, SwizzleKind::Xor32B)
            | (SwizzleKind::Xor64B, SwizzleKind::Xor64B)
            | (SwizzleKind::Xor128B, SwizzleKind::Xor128B)
    )
}

/// Verified executable checker establishing bijective, bank-conflict-free TMA-to-`ldmatrix`
/// tile correspondence and shared-memory bounds for `Linear`, `Xor32B`, `Xor64B`, and `Xor128B`.
pub fn check_tma_ldmatrix_correspondence(tile: &TmaTileLayout) -> (res: Result<u32, SwizzleError>)
    ensures
        res is Ok <==> spec_tma_tile_valid(*tile),
        res is Ok ==> res->Ok_0 as int == (tile.box_rows as int) * ((tile.box_cols as int) * (
        tile.elem_bytes as int)),
        res is Ok ==> spec_tma_tile_correspondence_holds(*tile),
{
    if tile.box_cols == 0 || tile.box_rows == 0 {
        return Err(SwizzleError::ZeroExtent);
    }
    if tile.elem_bytes != 1 && tile.elem_bytes != 2 && tile.elem_bytes != 4 {
        return Err(SwizzleError::InvalidElemBytes);
    }
    let row_bytes_u64 = (tile.box_cols as u64) * (tile.elem_bytes as u64);
    let row_ok = match tile.swizzle {
        SwizzleKind::Linear => row_bytes_u64 > 0 && row_bytes_u64 % 16 == 0,
        SwizzleKind::Xor32B => row_bytes_u64 == 32,
        SwizzleKind::Xor64B => row_bytes_u64 == 64,
        SwizzleKind::Xor128B => row_bytes_u64 == 128,
        SwizzleKind::Pad16B => false,
    };
    if !row_ok {
        return Err(SwizzleError::UnalignedRowBytes);
    }
    if row_bytes_u64 > u32::MAX as u64 {
        proof {
            assert((tile.box_rows as int) * (row_bytes_u64 as int) >= (row_bytes_u64 as int))
                by (nonlinear_arith)
                requires
                    tile.box_rows >= 1,
                    row_bytes_u64 > u32::MAX as u64,
            ;
        }
        return Err(SwizzleError::OutOfBounds);
    }
    proof {
        assert((tile.box_rows as u64) * row_bytes_u64 <= u64::MAX) by (nonlinear_arith)
            requires
                tile.box_rows <= u32::MAX,
                row_bytes_u64 <= u32::MAX as u64,
        ;
    }
    let total_u64 = (tile.box_rows as u64) * row_bytes_u64;
    if total_u64 > u32::MAX as u64 {
        return Err(SwizzleError::OutOfBounds);
    }
    let align = tma_required_base_align(tile.swizzle);
    if tile.smem_base % align != 0 {
        return Err(SwizzleError::UnalignedBase);
    }
    let region_end = (tile.region_base as u64) + (tile.region_bytes as u64);
    let tile_end = (tile.smem_base as u64) + total_u64;
    if tile.smem_base < tile.region_base || region_end > 4294967296 || tile_end > region_end {
        return Err(SwizzleError::OutOfBounds);
    }
    proof {
        lemma_valid_tma_tile_correspondence(*tile);
    }
    Ok(total_u64 as u32)
}

pub open spec fn spec_wgmma_desc_matches_tile(
    tile: TmaTileLayout,
    d: WgmmaSmemDescSpec,
    subtile_byte_offset: u32,
) -> bool {
    let row_bytes = (tile.box_cols as int) * (tile.elem_bytes as int);
    &&& spec_tma_tile_valid(tile)
    &&& spec_wgmma_desc_legal(d)
    &&& d.swizzle == tile.swizzle
    &&& 8 <= tile.box_rows <= 256 && tile.box_rows % 8 == 0
    &&& subtile_byte_offset % 16 == 0
    &&& (subtile_byte_offset as int) + 16 <= row_bytes
    &&& d.start_bytes as int == ((tile.smem_base as int) + (subtile_byte_offset as int)) % 262144
    &&& match d.swizzle {
        SwizzleKind::Linear => (d.lbo_bytes == 128 && d.sbo_bytes == 256) || (d.sbo_bytes == 128
            && d.lbo_bytes as int == 16 * (tile.box_rows as int)),
        SwizzleKind::Xor32B => d.lbo_bytes == 16 && d.sbo_bytes == 256,
        SwizzleKind::Xor64B => d.lbo_bytes == 16 && d.sbo_bytes == 512,
        SwizzleKind::Xor128B => d.lbo_bytes == 16 && d.sbo_bytes == 1024,
        SwizzleKind::Pad16B => false,
    }
}

/// Verified executable checker connecting a TMA shared tile to a Hopper 64-bit WGMMA
/// shared-memory descriptor (including K-subtile byte offsets such as 0, 32, 64, 96).
pub fn check_tma_wgmma_correspondence(
    tile: &TmaTileLayout,
    desc_word: u64,
    subtile_byte_offset: u32,
) -> (res: Result<WgmmaSmemDescSpec, SwizzleError>)
    ensures
        res is Ok ==> spec_decode_wgmma_desc(desc_word) == Some(res->Ok_0),
        res is Ok ==> spec_wgmma_desc_matches_tile(*tile, res->Ok_0, subtile_byte_offset),
        res is Ok ==> spec_tma_tile_correspondence_holds(*tile),
{
    if matches!(tile.swizzle, SwizzleKind::Pad16B) {
        return Err(SwizzleError::UnsupportedWgmmaSwizzle);
    }
    let _total = check_tma_ldmatrix_correspondence(tile)?;
    if tile.box_rows < 8 || tile.box_rows > 256 || tile.box_rows % 8 != 0 {
        return Err(SwizzleError::UnalignedRowBytes);
    }
    let row_bytes_u64 = (tile.box_cols as u64) * (tile.elem_bytes as u64);
    if subtile_byte_offset % 16 != 0 {
        return Err(SwizzleError::UnalignedBase);
    }
    if (subtile_byte_offset as u64) + 16 > row_bytes_u64 {
        return Err(SwizzleError::OutOfBounds);
    }
    let Some(d) = decode_wgmma_smem_desc(desc_word) else {
        return Err(SwizzleError::InvalidDescriptorField);
    };
    if !swizzle_eq(d.swizzle, tile.swizzle) {
        return Err(SwizzleError::SwizzleMismatch);
    }
    let expected_start = (((tile.smem_base as u64) + (subtile_byte_offset as u64)) % 262144) as u32;
    if d.start_bytes != expected_start {
        return Err(SwizzleError::InvalidDescriptorField);
    }
    let strides_ok = match d.swizzle {
        SwizzleKind::Linear => {
            (d.lbo_bytes == 128 && d.sbo_bytes == 256) || (d.sbo_bytes == 128 && (
            d.lbo_bytes as u64) == 16u64 * (tile.box_rows as u64))
        },
        SwizzleKind::Xor32B => d.lbo_bytes == 16 && d.sbo_bytes == 256,
        SwizzleKind::Xor64B => d.lbo_bytes == 16 && d.sbo_bytes == 512,
        SwizzleKind::Xor128B => d.lbo_bytes == 16 && d.sbo_bytes == 1024,
        SwizzleKind::Pad16B => false,
    };
    if !strides_ok {
        return Err(SwizzleError::InvalidDescriptorField);
    }
    Ok(d)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn encode_desc(start: u32, lbo: u32, sbo: u32, layout_type: u64) -> u64 {
        u64::from((start % 262_144) >> 4)
            | (u64::from(lbo >> 4) << 16)
            | (u64::from(sbo >> 4) << 32)
            | (layout_type << 62)
    }

    #[test]
    fn tma_ldmatrix_and_wgmma_correspondence_for_all_four_swizzle_modes() {
        for (swizzle, box_cols, box_rows, base, lbo, sbo, layout_type, subtile) in [
            (SwizzleKind::Linear, 16, 64, 128, 128, 256, 0u64, 0u32),
            (SwizzleKind::Xor32B, 16, 64, 256, 16, 256, 3, 16),
            (SwizzleKind::Xor64B, 32, 64, 512, 16, 512, 2, 32),
            (SwizzleKind::Xor128B, 64, 64, 1024, 16, 1024, 1, 96),
        ] {
            let tile = TmaTileLayout {
                swizzle,
                box_cols,
                box_rows,
                elem_bytes: 2,
                smem_base: base,
                region_base: 0,
                region_bytes: 32_768,
            };
            let total = check_tma_ldmatrix_correspondence(&tile).unwrap();
            assert_eq!(total, box_cols * box_rows * 2);
            let word = encode_desc(base + subtile, lbo, sbo, layout_type);
            let desc = check_tma_wgmma_correspondence(&tile, word, subtile).unwrap();
            assert_eq!(desc.swizzle, swizzle);
            assert_eq!(desc.start_bytes, (base + subtile) % 262_144);
            assert_eq!((desc.lbo_bytes, desc.sbo_bytes), (lbo, sbo));
        }
    }

    #[test]
    fn rejects_unaligned_base_swizzle_mismatch_bad_strides_and_reserved_bits() {
        let mut tile = TmaTileLayout {
            swizzle: SwizzleKind::Xor128B,
            box_cols: 64,
            box_rows: 64,
            elem_bytes: 2,
            smem_base: 512, // Xor128B requires 1024B alignment
            region_base: 0,
            region_bytes: 32_768,
        };
        assert_eq!(
            check_tma_ldmatrix_correspondence(&tile),
            Err(SwizzleError::UnalignedBase)
        );
        tile.smem_base = 1024;
        tile.box_cols = 32; // 64 bytes != 128 bytes for Xor128B
        assert_eq!(
            check_tma_ldmatrix_correspondence(&tile),
            Err(SwizzleError::UnalignedRowBytes)
        );
        tile.box_cols = 64;
        let wrong_layout = encode_desc(1024, 16, 512, 2); // Xor64B descriptor on Xor128B tile
        assert_eq!(
            check_tma_wgmma_correspondence(&tile, wrong_layout, 0),
            Err(SwizzleError::SwizzleMismatch)
        );
        let reserved_bit_set = encode_desc(1024, 16, 1024, 1) | (1u64 << 49);
        assert_eq!(decode_wgmma_smem_desc(reserved_bit_set), None);
        assert_eq!(
            check_tma_wgmma_correspondence(&tile, reserved_bit_set, 0),
            Err(SwizzleError::InvalidDescriptorField)
        );
        let wrong_subtile = encode_desc(1024 + 32, 16, 1024, 1);
        assert_eq!(
            check_tma_wgmma_correspondence(&tile, wrong_subtile, 64),
            Err(SwizzleError::InvalidDescriptorField)
        );
        assert_eq!(
            check_tma_wgmma_correspondence(&tile, encode_desc(1024, 16, 1024, 1), 12),
            Err(SwizzleError::UnalignedBase)
        );
        assert_eq!(
            check_tma_wgmma_correspondence(&tile, encode_desc(1024, 16, 1024, 1), 128),
            Err(SwizzleError::OutOfBounds)
        );
        let mut padded = tile;
        padded.swizzle = SwizzleKind::Pad16B;
        assert_eq!(
            check_tma_wgmma_correspondence(&padded, encode_desc(1024, 16, 1024, 0), 0),
            Err(SwizzleError::UnsupportedWgmmaSwizzle)
        );
    }

    #[test]
    fn xor32b_xor64b_xor128b_8row_bank_quads_match_hardware_and_have_zero_conflicts() {
        for (row_bytes, mask, base) in [(32usize, 1usize, 256usize), (64, 3, 512), (128, 7, 1024)] {
            for col in (0..row_bytes).step_by(16) {
                let mut quads = [false; 8];
                for row in 0..8usize {
                    let off = row * row_bytes + col;
                    let swz_off = off ^ (((off >> 7) & mask) << 4);
                    let phys = base + off;
                    let swz_phys = phys ^ (((phys >> 7) & mask) << 4);
                    assert_eq!(swz_phys, base + swz_off);
                    // Involution recovers exact tile offset.
                    assert_eq!(swz_off ^ (((swz_off >> 7) & mask) << 4), off);
                    let quad = (swz_phys / 16) % 8;
                    assert!(!quads[quad], "bank conflict at row={row} col={col}");
                    quads[quad] = true;
                }
                assert!(quads.iter().all(|&seen| seen));
            }
        }
    }
}
