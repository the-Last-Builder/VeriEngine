//! TMA byte-swizzle involution, parity, and tile-range decomposition lemmas.
use crate::swizzle::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::ir::*;
use verikernel_model::launch::*;
use verikernel_model::satisfaction::general::*;
use verimath_model::opspec::tensor::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_offset_bound(sh: Shape, p: Shape)
    requires
        inside(sh, p),
    ensures
        0 <= offset(sh, p) < size(sh) as int,
    decreases sh.len(),
{
    if sh.len() > 0 {
        let sh1 = sh.skip(1);
        let p1 = p.skip(1);
        lemma_offset_bound(sh1, p1);
        assert(0 <= p[0] * (size(sh1) as int) + offset(sh1, p1) < (sh[0] as int) * (size(
            sh1,
        ) as int)) by (nonlinear_arith)
            requires
                0 <= p[0] < sh[0],
                0 <= offset(sh1, p1) < size(sh1) as int,
        ;
    }
}

proof fn lemma_tma_swizzle_parity(sw: SwizzleKind, x: int, off: int)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        x >= 0 && x % 2 == 0,
        0 <= off < 2,
    ensures
        tma_swizzle_addr(x, sw) % 2 == 0,
        tma_swizzle_addr(x, sw) + off == tma_swizzle_addr(x + off, sw),
        (tma_swizzle_addr(x + off, sw) % 2 == 0) <==> (off == 0),
{
    let q16 = x / 16;
    let r16 = x % 16;
    lemma_fundamental_div_mod(x, 16);
    lemma_mod_bound(x, 16);
    let q2 = x / 2;
    lemma_fundamental_div_mod(x, 2);
    assert(r16 % 2 == 0 && r16 + off < 16) by {
        assert(r16 == x - 16 * q16);
        assert(r16 == 2 * (q2 - 8 * q16));
        lemma_mod_multiples_basic(q2 - 8 * q16, 2);
    }
    lemma_fundamental_div_mod_converse(x + off, 16, q16, r16 + off);
    lemma_div_denominator(x, 16, 8);
    lemma_div_denominator(x + off, 16, 8);
    assert((x + off) / 16 == x / 16 && (x + off) / 128 == x / 128 && (x + off) % 16 == r16 + off);
    let phys = tma_swizzle_addr(x, sw);
    assert(phys + off == tma_swizzle_addr(x + off, sw));
    assert(phys % 16 == r16) by {
        match sw {
            SwizzleKind::Linear => {},
            SwizzleKind::Xor32B => {
                let c = (q16 / 2) * 2 + xor_bits(q16 % 2, (x / 128) % 2, 1);
                lemma_fundamental_div_mod_converse(phys, 16, c, r16);
            },
            SwizzleKind::Xor64B => {
                let c = (q16 / 4) * 4 + xor_bits(q16 % 4, (x / 128) % 4, 2);
                lemma_fundamental_div_mod_converse(phys, 16, c, r16);
            },
            SwizzleKind::Xor128B => {
                let c = (q16 / 8) * 8 + xor_bits(q16 % 8, (x / 128) % 8, 3);
                lemma_fundamental_div_mod_converse(phys, 16, c, r16);
            },
            SwizzleKind::Pad16B => {},
        }
    }
    lemma_fundamental_div_mod(phys, 16);
    let qp16 = phys / 16;
    let qr = r16 / 2;
    lemma_fundamental_div_mod(r16, 2);
    assert(phys == 2 * (8 * qp16 + qr));
    lemma_mod_multiples_basic(8 * qp16 + qr, 2);
    lemma_fundamental_div_mod_converse(phys + off, 2, 8 * qp16 + qr, off);
}

/// Quantifier-free range preservation of `tma_swizzle_addr` within an aligned tile.
pub(super) proof fn lemma_tma_swizzle_in_tile_range(
    sw: SwizzleKind,
    base: int,
    row: int,
    col_bytes: int,
    rows: int,
    row_bytes: int,
)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        base >= 0,
        base % tma_base_align(sw) == 0,
        rows > 0,
        tma_box_row_bytes_valid(sw, row_bytes),
        0 <= row < rows,
        0 <= col_bytes < row_bytes,
    ensures
        base <= tma_swizzle_addr(base + row * row_bytes + col_bytes, sw) < base + rows * row_bytes,
{
    lemma_tma_tile_swizzle_match(sw, base, row, col_bytes, rows, row_bytes);
}

/// Pure integer tile index decomposition returning `(r_a, c_a, row, kk)` without
/// exposing symbolic division `/ tile_k` or `/ (2 * tile_k)` to callers.
pub(super) proof fn lemma_tile_idx_decomp(base: int, rows: int, tile_k: int, x: int) -> (res: (
    int,
    int,
    int,
    int,
))
    requires
        base >= 0 && base % 16 == 0,
        rows > 0 && tile_k >= 16,
        base <= x < base + 2 * rows * tile_k,
    ensures
        ({
            let (r_a, c_a, row, kk) = res;
            let rb = 2 * tile_k;
            let ei = (x - base) / 2;
            let off = (x - base) % 2;
            &&& 0 <= r_a < rows && 0 <= c_a < rb
            &&& base + r_a * rb + c_a == x
            &&& rows * rb == 2 * rows * tile_k
            &&& 0 <= ei < rows * tile_k && 0 <= off < 2
            &&& base + 2 * ei + off == x
            &&& (base + 2 * ei) % 2 == 0
            &&& 0 <= row < rows && 0 <= kk < tile_k
            &&& ei == row * tile_k + kk
            &&& base + row * rb + 2 * kk == base + 2 * ei
            &&& (base + 2 * rows * tile_k) % 2 == 0
        }),
{
    let rb = 2 * tile_k;
    let rel = x - base;
    let r_a = rel / rb;
    let c_a = rel % rb;
    lemma_fundamental_div_mod(rel, rb);
    lemma_mod_bound(rel, rb);
    assert(rows * rb == 2 * rows * tile_k) by (nonlinear_arith)
        requires
            rb == 2 * tile_k,
    ;
    assert(0 <= r_a < rows && base + r_a * rb + c_a == x) by (nonlinear_arith)
        requires
            0 <= rel < rows * rb,
            rel == rb * r_a + c_a,
            0 <= c_a < rb,
            rb > 0,
            rel == x - base,
    ;
    let ei = rel / 2;
    let off = rel % 2;
    lemma_fundamental_div_mod(rel, 2);
    lemma_mod_bound(rel, 2);
    let row = ei / tile_k;
    let kk = ei % tile_k;
    lemma_fundamental_div_mod(ei, tile_k);
    lemma_mod_bound(ei, tile_k);
    assert(0 <= ei < rows * tile_k && 0 <= row < rows && ei == row * tile_k + kk && base + row * rb
        + 2 * kk == base + 2 * ei) by (nonlinear_arith)
        requires
            0 <= rel < 2 * rows * tile_k,
            rel == 2 * ei + off,
            0 <= off < 2,
            ei == tile_k * row + kk,
            0 <= kk < tile_k,
            tile_k >= 16,
            rb == 2 * tile_k,
    ;
    let qb = base / 16;
    lemma_fundamental_div_mod(base, 16);
    assert(base + 2 * ei == 2 * (8 * qb + ei));
    lemma_mod_multiples_basic(8 * qb + ei, 2);
    let n_el = rows * tile_k;
    assert(base + 2 * rows * tile_k == 2 * (8 * qb + n_el)) by (nonlinear_arith)
        requires
            base == 16 * qb,
            n_el == rows * tile_k,
    ;
    lemma_mod_multiples_basic(8 * qb + n_el, 2);
    (r_a, c_a, row, kk)
}

proof fn lemma_even_lt_plus2(x: int, y: int)
    requires
        x % 2 == 0 && y % 2 == 0 && x < y,
    ensures
        x + 2 <= y,
{
    lemma_fundamental_div_mod(x, 2);
    lemma_fundamental_div_mod(y, 2);
}

#[verifier::opaque]
pub(super) open spec fn swz_byte(x: int, sw: SwizzleKind) -> int {
    tma_swizzle_addr(x, sw)
}

pub(super) proof fn lemma_swz_byte_def(x: int, sw: SwizzleKind)
    ensures
        swz_byte(x, sw) == tma_swizzle_addr(x, sw),
{
    reveal(swz_byte);
}

pub(super) proof fn lemma_swz_byte_involution(sw: SwizzleKind, x: int)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        x >= 0,
    ensures
        swz_byte(x, sw) >= 0,
        swz_byte(swz_byte(x, sw), sw) == x,
{
    reveal(swz_byte);
    lemma_tma_swizzle_involution(sw, x);
}

pub(super) proof fn lemma_swz_byte_parity(sw: SwizzleKind, x: int, off: int)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        x >= 0 && x % 2 == 0,
        0 <= off < 2,
    ensures
        swz_byte(x, sw) % 2 == 0,
        swz_byte(x, sw) + off == swz_byte(x + off, sw),
        (swz_byte(x + off, sw) % 2 == 0) <==> (off == 0),
{
    reveal(swz_byte);
    lemma_tma_swizzle_parity(sw, x, off);
}

pub(super) proof fn lemma_swz_byte_in_tile_range(
    sw: SwizzleKind,
    base: int,
    row: int,
    col_bytes: int,
    rows: int,
    row_bytes: int,
)
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        base >= 0,
        base % tma_base_align(sw) == 0,
        rows > 0,
        tma_box_row_bytes_valid(sw, row_bytes),
        0 <= row < rows,
        0 <= col_bytes < row_bytes,
    ensures
        base <= swz_byte(base + row * row_bytes + col_bytes, sw) < base + rows * row_bytes,
{
    reveal(swz_byte);
    lemma_tma_swizzle_in_tile_range(sw, base, row, col_bytes, rows, row_bytes);
}

pub(super) proof fn lemma_swz_byte_inv_core(
    sw: SwizzleKind,
    base: int,
    rows: int,
    tile_k: int,
    a: int,
) -> (res: (int, int))
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        base >= 0,
        base % tma_base_align(sw) == 0,
        rows > 0 && tile_k >= 16,
        tma_box_row_bytes_valid(sw, 2 * tile_k),
        base <= a < base + 2 * rows * tile_k,
    ensures
        ({
            let (row, kk) = res;
            let lin = swz_byte(a, sw);
            let ei = (lin - base) / 2;
            let off = (lin - base) % 2;
            let phys = swz_byte(base + 2 * ei, sw);
            &&& base <= lin < base + 2 * rows * tile_k
            &&& swz_byte(lin, sw) == a
            &&& 0 <= ei < rows * tile_k
            &&& 0 <= off < 2
            &&& 0 <= row < rows && 0 <= kk < tile_k && ei == row * tile_k + kk
            &&& base <= phys && phys + 2 <= base + 2 * rows * tile_k
            &&& phys % 2 == 0
            &&& phys + off == a
            &&& (a % 2 == 0 <==> off == 0)
        }),
{
    let rb = 2 * tile_k;
    assert(base % 16 == 0) by {
        match sw {
            SwizzleKind::Linear => {
                lemma_fundamental_div_mod(base, 128);
            },
            SwizzleKind::Xor32B => {
                lemma_fundamental_div_mod(base, 256);
            },
            SwizzleKind::Xor64B => {
                lemma_fundamental_div_mod(base, 512);
            },
            SwizzleKind::Xor128B => {
                lemma_fundamental_div_mod(base, 1024);
            },
            SwizzleKind::Pad16B => {},
        }
    }
    let (r_a, c_a, _, _) = lemma_tile_idx_decomp(base, rows, tile_k, a);
    lemma_swz_byte_in_tile_range(sw, base, r_a, c_a, rows, rb);
    let lin = swz_byte(a, sw);
    lemma_swz_byte_involution(sw, a);
    let (_, _, row, kk) = lemma_tile_idx_decomp(base, rows, tile_k, lin);
    let ei = (lin - base) / 2;
    let off = (lin - base) % 2;
    let x = base + 2 * ei;
    lemma_swz_byte_parity(sw, x, off);
    let phys = swz_byte(x, sw);
    lemma_swz_byte_in_tile_range(sw, base, row, 2 * kk, rows, rb);
    lemma_even_lt_plus2(phys, base + 2 * rows * tile_k);
    (row, kk)
}

/// Swizzle bijection on `[base, base + 2 * rows * tile_k)` preserving byte parity
/// and intra-2-byte offsets, returning `(row, kk)` without exposing symbolic `/ tile_k`.
pub(super) proof fn lemma_tma_swizzle_byte_inv(
    sw: SwizzleKind,
    base: int,
    rows: int,
    tile_k: int,
    a: int,
) -> (res: (int, int))
    requires
        !matches!(sw, SwizzleKind::Pad16B),
        base >= 0,
        base % tma_base_align(sw) == 0,
        rows > 0 && tile_k >= 16,
        tma_box_row_bytes_valid(sw, 2 * tile_k),
        base <= a < base + 2 * rows * tile_k,
    ensures
        ({
            let (row, kk) = res;
            let lin = tma_swizzle_addr(a, sw);
            let ei = (lin - base) / 2;
            let off = (lin - base) % 2;
            let phys = tma_swizzle_addr(base + 2 * ei, sw);
            &&& base <= lin < base + 2 * rows * tile_k
            &&& tma_swizzle_addr(lin, sw) == a
            &&& 0 <= ei < rows * tile_k
            &&& 0 <= off < 2
            &&& 0 <= row < rows && 0 <= kk < tile_k && ei == row * tile_k + kk
            &&& base <= phys && phys + 2 <= base + 2 * rows * tile_k
            &&& phys % 2 == 0
            &&& phys + off == a
            &&& (a % 2 == 0 <==> off == 0)
        }),
{
    let (row, kk) = lemma_swz_byte_inv_core(sw, base, rows, tile_k, a);
    let lin = swz_byte(a, sw);
    let ei = (lin - base) / 2;
    lemma_swz_byte_def(a, sw);
    lemma_swz_byte_def(lin, sw);
    lemma_swz_byte_def(base + 2 * ei, sw);
    (row, kk)
}

} // verus!
