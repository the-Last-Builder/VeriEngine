//! Operator-agnostic multi-stage TMA, swizzle, WGMMA descriptor relocation,
//! and vector-clock / `MbarrierRing` CTA state lemmas shared by MMA and WGMMA
//! producer-consumer pipeline verifiers.
use crate::spec_laws::warp_descriptor::descriptor as wgmma_desc_laws;
use crate::swizzle::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::placement::{self, Placement};
use verikernel_model::launch::{CoreLaunch, SwizzleKind, TargetArch};
use verikernel_model::satisfaction::general::*;
use verikernel_model::warp::descriptor as wgmma_desc;
use verikernel_model::warp::matrix::SharedRange;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

proof fn lemma_xor_bits_eq(a: int, b: int)
    requires
        0 <= a < 8 && 0 <= b < 8,
    ensures
        (a < 2 && b < 2) ==> xor_bits(a, b, 1) == xor1(a, b),
        (a < 4 && b < 4) ==> xor_bits(a, b, 2) == xor2(a, b),
        xor_bits(a, b, 3) == xor3(a, b),
{
    reveal(xor1);
    reveal(xor2);
    reveal(xor3);
    reveal_with_fuel(xor_bits, 4);
    assert(xor_bits(a / 2, b / 2, 0) == 0);
    assert(xor_bits(a / 4, b / 4, 0) == 0);
    assert(xor_bits(a / 8, b / 8, 0) == 0);
    assert(xor_bits(a, b, 1) == (a % 2 + b % 2) % 2);
    assert(xor_bits(a, b, 2) == (a % 2 + b % 2) % 2 + 2 * (((a / 2) % 2 + (b / 2) % 2) % 2));
    assert(xor_bits(a, b, 3) == (a % 2 + b % 2) % 2 + 2 * (((a / 2) % 2 + (b / 2) % 2) % 2) + 4 * ((
    (a / 4) % 2 + (b / 4) % 2) % 2));
}

proof fn lemma_xor_bits_involution(a: int, b: int, bits: nat)
    requires
        bits <= 3,
        0 <= a < (if bits == 0 {
            1int
        } else if bits == 1 {
            2int
        } else if bits == 2 {
            4int
        } else {
            8int
        }),
        0 <= b < (if bits == 0 {
            1int
        } else if bits == 1 {
            2int
        } else if bits == 2 {
            4int
        } else {
            8int
        }),
    ensures
        0 <= xor_bits(a, b, bits) < (if bits == 0 {
            1int
        } else if bits == 1 {
            2int
        } else if bits == 2 {
            4int
        } else {
            8int
        }),
        xor_bits(xor_bits(a, b, bits), b, bits) == a,
{
    reveal_with_fuel(xor_bits, 4);
    let a0 = a % 2;
    let a1 = (a / 2) % 2;
    let a2 = (a / 4) % 2;
    let b0 = b % 2;
    let b1 = (b / 2) % 2;
    let b2 = (b / 4) % 2;
    let c0 = (a0 + b0) % 2;
    let c1 = (a1 + b1) % 2;
    let c2 = (a2 + b2) % 2;
    assert((c0 + b0) % 2 == a0 && (c1 + b1) % 2 == a1 && (c2 + b2) % 2 == a2);
    if bits == 1 {
        assert(xor_bits(a, b, 1) == c0 && a == a0);
    } else if bits == 2 {
        assert(xor_bits(a, b, 2) == c0 + 2 * c1 && a == a0 + 2 * a1);
    } else if bits == 3 {
        assert(xor_bits(a, b, 3) == c0 + 2 * c1 + 4 * c2 && a == a0 + 2 * a1 + 4 * a2);
    }
}

/// `tma_swizzle_addr` is an exact involution on nonnegative byte addresses.
pub proof fn lemma_tma_swizzle_involution(kind: SwizzleKind, x: int)
    requires
        !matches!(kind, SwizzleKind::Pad16B),
        x >= 0,
    ensures
        tma_swizzle_addr(x, kind) >= 0,
        tma_swizzle_addr(tma_swizzle_addr(x, kind), kind) == x,
{
    let off = x % 16;
    let chunk = x / 16;
    let row = x / 128;
    lemma_fundamental_div_mod(x, 16);
    lemma_div_denominator(x, 16, 8);
    assert(row == chunk / 8);
    match kind {
        SwizzleKind::Linear => {},
        SwizzleKind::Xor32B => {
            lemma_xor_bits_involution(chunk % 2, row % 2, 1);
            let nc = (chunk / 2) * 2 + xor_bits(chunk % 2, row % 2, 1);
            let y = nc * 16 + off;
            lemma_fundamental_div_mod_converse(y, 16, nc, off);
            lemma_div_denominator(y, 16, 8);
            assert(nc / 8 == chunk / 8 && nc / 2 == chunk / 2 && nc % 2 == xor_bits(
                chunk % 2,
                row % 2,
                1,
            ));
        },
        SwizzleKind::Xor64B => {
            lemma_xor_bits_involution(chunk % 4, row % 4, 2);
            let nc = (chunk / 4) * 4 + xor_bits(chunk % 4, row % 4, 2);
            let y = nc * 16 + off;
            lemma_fundamental_div_mod_converse(y, 16, nc, off);
            lemma_div_denominator(y, 16, 8);
            assert(nc / 8 == chunk / 8 && nc / 4 == chunk / 4 && nc % 4 == xor_bits(
                chunk % 4,
                row % 4,
                2,
            ));
        },
        SwizzleKind::Xor128B => {
            lemma_xor_bits_involution(chunk % 8, row % 8, 3);
            let nc = (chunk / 8) * 8 + xor_bits(chunk % 8, row % 8, 3);
            let y = nc * 16 + off;
            lemma_fundamental_div_mod_converse(y, 16, nc, off);
            lemma_div_denominator(y, 16, 8);
            assert(nc / 8 == chunk / 8 && nc % 8 == xor_bits(chunk % 8, row % 8, 3));
        },
        SwizzleKind::Pad16B => {},
    }
}

/// Exact agreement between `general::tma_swizzle_addr` and `crate::swizzle::swizzle_lin_chunk`.
pub proof fn lemma_tma_swizzle_eq_lin_chunk(kind: SwizzleKind, byte_addr: int)
    requires
        !matches!(kind, SwizzleKind::Pad16B),
        byte_addr >= 0,
    ensures
        tma_swizzle_addr(byte_addr, kind) == 16 * swizzle_lin_chunk(kind, byte_addr / 16) + (
        byte_addr % 16),
{
    let off = byte_addr % 16;
    let chunk = byte_addr / 16;
    lemma_fundamental_div_mod(byte_addr, 16);
    lemma_div_denominator(byte_addr, 16, 8);
    assert(byte_addr / 128 == chunk / 8);
    let row = chunk / 8;
    match kind {
        SwizzleKind::Linear => {
            assert(16 * chunk + off == byte_addr);
        },
        SwizzleKind::Xor32B => {
            lemma_xor_bits_eq(chunk % 2, row % 2);
        },
        SwizzleKind::Xor64B => {
            lemma_xor_bits_eq(chunk % 4, row % 4);
        },
        SwizzleKind::Xor128B => {
            lemma_xor_bits_eq(chunk % 8, row % 8);
        },
        SwizzleKind::Pad16B => {},
    }
}

/// Complete TMA-to-`ldmatrix` swizzle equivalence, bounds, and 8-row 32-bank conflict freedom.
pub proof fn lemma_tma_tile_swizzle_match(
    kind: SwizzleKind,
    base: int,
    row: int,
    col_bytes: int,
    rows: int,
    row_bytes: int,
)
    requires
        !matches!(kind, SwizzleKind::Pad16B),
        base >= 0,
        base % tma_base_align(kind) == 0,
        rows > 0,
        tma_box_row_bytes_valid(kind, row_bytes),
        0 <= row < rows,
        0 <= col_bytes < row_bytes,
    ensures
        tma_swizzle_addr(base + row * row_bytes + col_bytes, kind) == ldmatrix_swizzle_byte(
            kind,
            base,
            row,
            col_bytes,
            row_bytes,
        ),
        base <= tma_swizzle_addr(base + row * row_bytes + col_bytes, kind) < base + rows
            * row_bytes,
        base % (tma_swizzle_align(kind) as int) == 0,
        (!(kind is Linear) && base % 128 == 0 && 0 <= row < 8) ==> forall|r2: int|
            0 <= r2 < 8 && r2 != row ==> (tma_swizzle_addr(base + row * row_bytes + col_bytes, kind)
                / 16) % 8 != (#[trigger] tma_swizzle_addr(base + r2 * row_bytes + col_bytes, kind)
                / 16) % 8,
{
    let lin = base + row * row_bytes + col_bytes;
    assert(row * row_bytes >= 0) by (nonlinear_arith)
        requires
            row >= 0,
            row_bytes > 0,
    ;
    lemma_tma_swizzle_eq_lin_chunk(kind, lin);
    assert(tma_swizzle_addr(lin, kind) == tma_phys_swizzle_byte(
        kind,
        base,
        row,
        col_bytes,
        row_bytes,
    ));
    lemma_tma_matches_ldmatrix_address(kind, base, row, col_bytes, rows, row_bytes);
    match kind {
        SwizzleKind::Linear => {
            assert(tma_base_align(kind) == 128 && tma_swizzle_align(kind) == 16);
            lemma_fundamental_div_mod(base, 128);
            assert(base % 16 == 0);
        },
        SwizzleKind::Xor32B => {
            assert(tma_base_align(kind) == 256 && tma_swizzle_align(kind) == 256);
        },
        SwizzleKind::Xor64B => {
            assert(tma_base_align(kind) == 512 && tma_swizzle_align(kind) == 512);
        },
        SwizzleKind::Xor128B => {
            assert(tma_base_align(kind) == 1024 && tma_swizzle_align(kind) == 1024);
        },
        SwizzleKind::Pad16B => {},
    }
    if !(kind is Linear) && base % 128 == 0 && 0 <= row < 8 {
        assert forall|r2: int| 0 <= r2 < 8 && r2 != row implies (tma_swizzle_addr(
            base + row * row_bytes + col_bytes,
            kind,
        ) / 16) % 8 != (#[trigger] tma_swizzle_addr(base + r2 * row_bytes + col_bytes, kind) / 16)
            % 8 by {
            let lin2 = base + r2 * row_bytes + col_bytes;
            assert(r2 * row_bytes >= 0) by (nonlinear_arith)
                requires
                    r2 >= 0,
                    row_bytes > 0,
            ;
            lemma_tma_swizzle_eq_lin_chunk(kind, lin2);
            lemma_tma_matches_ldmatrix_address(
                kind,
                base,
                r2,
                col_bytes,
                if rows >= 8 {
                    rows
                } else {
                    8
                },
                row_bytes,
            );
            lemma_swizzle_8row_bank_conflict_free(kind, base, row, r2, col_bytes, row_bytes);
        }
    }
}

/// Injectivity of `tma_swizzle_addr` within any aligned tile `[base, base + rows * row_bytes)`.
pub proof fn lemma_tma_tile_swizzle_injective(
    kind: SwizzleKind,
    base: int,
    r1: int,
    c1: int,
    r2: int,
    c2: int,
    rows: int,
    row_bytes: int,
)
    requires
        !matches!(kind, SwizzleKind::Pad16B),
        base >= 0,
        base % tma_base_align(kind) == 0,
        rows > 0,
        tma_box_row_bytes_valid(kind, row_bytes),
        0 <= r1 < rows && 0 <= c1 < row_bytes,
        0 <= r2 < rows && 0 <= c2 < row_bytes,
        tma_swizzle_addr(base + r1 * row_bytes + c1, kind) == tma_swizzle_addr(
            base + r2 * row_bytes + c2,
            kind,
        ),
    ensures
        r1 == r2 && c1 == c2,
{
    let x1 = base + r1 * row_bytes + c1;
    let x2 = base + r2 * row_bytes + c2;
    assert(r1 * row_bytes >= 0 && r2 * row_bytes >= 0) by (nonlinear_arith)
        requires
            r1 >= 0 && r2 >= 0 && row_bytes > 0,
    ;
    lemma_tma_swizzle_involution(kind, x1);
    lemma_tma_swizzle_involution(kind, x2);
    assert(x1 == x2);
    assert(r1 * row_bytes + c1 == r2 * row_bytes + c2);
    lemma_fundamental_div_mod_converse(r1 * row_bytes + c1, row_bytes, r1, c1);
    lemma_fundamental_div_mod_converse(r2 * row_bytes + c2, row_bytes, r2, c2);
}

/// Encode a 64-bit Hopper K-major WGMMA shared-memory matrix descriptor word.
#[verifier::opaque]
pub open spec fn encode_general_wgmma_desc(
    addr: int,
    leading: int,
    stride: int,
    kind: SwizzleKind,
) -> int {
    let mode = match wgmma_layout_type(kind) {
        Some(m) => m,
        None => 0,
    };
    (addr % 262144) / 16 + 65536 * (leading / 16) + 4294967296 * (stride / 16) + mode
        * 4611686018427387904
}

/// Exact inverse of `general_wgmma_decode` on `encode_general_wgmma_desc`.
pub proof fn lemma_general_wgmma_decode_encoded(
    addr: int,
    leading: int,
    stride: int,
    kind: SwizzleKind,
)
    requires
        !matches!(kind, SwizzleKind::Pad16B),
        0 <= addr && addr % 16 == 0,
        0 < leading < 262144 && leading % 16 == 0,
        0 < stride < 262144 && stride % 16 == 0,
    ensures
        ({
            let word = encode_general_wgmma_desc(addr, leading, stride, kind);
            let d = wgmma_desc::Descriptor {
                start: (addr % 262144) as u32,
                leading: leading as u32,
                stride: stride as u32,
            };
            0 <= word < 18446744073709551616 && general_wgmma_decode(word) == Some((d, kind))
        }),
{
    let d = wgmma_desc::Descriptor {
        start: (addr % 262144) as u32,
        leading: leading as u32,
        stride: stride as u32,
    };
    assert(d.start % 16 == 0) by {
        lemma_fundamental_div_mod(addr, 262144);
        assert((addr % 262144) % 16 == 0) by (nonlinear_arith)
            requires
                addr == 262144 * (addr / 262144) + (addr % 262144),
                addr % 16 == 0,
        ;
    }
    wgmma_desc_laws::lemma_encode(d);
    let low = wgmma_desc::encode(d);
    assert(0 <= low < 4611686018427387904) by (nonlinear_arith)
        requires
            0 <= d.start < 262144 && 0 <= d.leading < 262144 && 0 <= d.stride < 262144,
            low == d.start / 16 + 65536 * (d.leading / 16) + 4294967296 * (d.stride / 16),
    ;
    let mode = match wgmma_layout_type(kind) {
        Some(m) => m,
        None => 0,
    };
    reveal(encode_general_wgmma_desc);
    let word = encode_general_wgmma_desc(addr, leading, stride, kind);
    assert(word == mode * 4611686018427387904 + low);
    lemma_fundamental_div_mod_converse(word, 4611686018427387904, mode, low);
    assert(word / 4611686018427387904 == mode && word % 4611686018427387904 == low);
}

/// Modulo-`2^18` start relocation uniqueness across all general shared placements:
/// because `max_smem_bytes <= 232448 < 262144` on Hopper and Blackwell, every
/// shared byte lies in `[place.origin, place.origin + 262144)` and regions are
/// pairwise disjoint, so `s.byte % 262144 == byte_addr % 262144` uniquely identifies `s`.
pub proof fn lemma_general_wgmma_start_unique(
    l: &CoreLaunch,
    place: Placement,
    rid: u32,
    range: SharedRange,
    byte_addr: int,
    s2: placement::descriptor::Start,
)
    requires
        placement::general_binding(l, place, rid) == Some(range),
        byte_addr % 16 == 0,
        range.base <= byte_addr && byte_addr + 16 <= range.base + range.bytes,
        general_wgmma_matches_start(l, place, (byte_addr % 262144) as u32, s2),
    ensures
        s2 == (placement::descriptor::Start { id: rid, range, byte: byte_addr }),
{
    reveal(placement::general_shared);
    match l.target_arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    assert(l.max_smem_limit <= spec_hw_profile(l.target_arch).caps.max_smem_bytes);
    assert(l.max_smem_limit < 262144);
    let ds = l.shared_regions@;
    let i1 = choose|i: int| placement::names(ds, rid, i);
    assert(range.base == place.origin + place.offsets[i1]);
    assert(range.bytes == placement::region_bytes(l, ds[i1]));
    assert(place.origin <= byte_addr && byte_addr < place.origin + 262144);
    let i2 = choose|i: int| placement::names(ds, s2.id, i);
    assert(s2.range.base == place.origin + place.offsets[i2]);
    assert(s2.range.bytes == placement::region_bytes(l, ds[i2]));
    assert(place.origin <= s2.byte && s2.byte < place.origin + 262144);
    lemma_fundamental_div_mod(byte_addr, 262144);
    lemma_fundamental_div_mod(s2.byte, 262144);
    assert(s2.byte == byte_addr) by (nonlinear_arith)
        requires
            byte_addr == 262144 * (byte_addr / 262144) + (byte_addr % 262144),
            s2.byte == 262144 * (s2.byte / 262144) + (s2.byte % 262144),
            s2.byte % 262144 == byte_addr % 262144,
            place.origin <= byte_addr < place.origin + 262144,
            place.origin <= s2.byte < place.origin + 262144,
    ;
    if i1 != i2 {
        assert(place.offsets[i1] + placement::region_bytes(l, ds[i1]) <= place.offsets[i2]
            || place.offsets[i2] + placement::region_bytes(l, ds[i2]) <= place.offsets[i1]);
        assert(false);
    }
    assert(s2.id == rid && s2.range == range);
}

proof fn lemma_tma_swizzle_intra16(kind: SwizzleKind, lin_row: int, off: int)
    requires
        !matches!(kind, SwizzleKind::Pad16B),
        lin_row >= 0 && lin_row % 16 == 0,
        0 <= off < 16,
    ensures
        tma_swizzle_addr(lin_row, kind) % 16 == 0,
        tma_swizzle_addr(lin_row, kind) + off == tma_swizzle_addr(lin_row + off, kind),
{
    lemma_fundamental_div_mod_converse(lin_row + off, 16, lin_row / 16, off);
    lemma_div_denominator(lin_row, 16, 8);
    lemma_div_denominator(lin_row + off, 16, 8);
    assert((lin_row + off) / 16 == lin_row / 16 && (lin_row + off) % 16 == off && (lin_row + off)
        / 128 == lin_row / 128);
    let phys = tma_swizzle_addr(lin_row, kind);
    assert(lin_row % 16 == 0);
    match kind {
        SwizzleKind::Linear => {},
        SwizzleKind::Xor32B => {
            let chunk = lin_row / 16;
            let row = lin_row / 128;
            let nc = (chunk / 2) * 2 + xor_bits(chunk % 2, row % 2, 1);
            assert(phys == nc * 16);
            lemma_mod_multiples_basic(nc, 16);
        },
        SwizzleKind::Xor64B => {
            let chunk = lin_row / 16;
            let row = lin_row / 128;
            let nc = (chunk / 4) * 4 + xor_bits(chunk % 4, row % 4, 2);
            assert(phys == nc * 16);
            lemma_mod_multiples_basic(nc, 16);
        },
        SwizzleKind::Xor128B => {
            let chunk = lin_row / 16;
            let row = lin_row / 128;
            let nc = (chunk / 8) * 8 + xor_bits(chunk % 8, row % 8, 3);
            assert(phys == nc * 16);
            lemma_mod_multiples_basic(nc, 16);
        },
        SwizzleKind::Pad16B => {},
    }
}

proof fn lemma_tma_swizzle_row_bounds(
    kind: SwizzleKind,
    tile_base: int,
    line: int,
    col_bytes: int,
    rows: int,
    sw_period: int,
)
    requires
        kind is Xor32B || kind is Xor64B || kind is Xor128B,
        sw_period == (match kind {
            SwizzleKind::Xor32B => 32int,
            SwizzleKind::Xor64B => 64int,
            _ => 128int,
        }),
        tile_base >= 0 && tile_base % tma_base_align(kind) == 0,
        rows > 0 && 0 <= line < rows,
        0 <= col_bytes && col_bytes % 16 == 0 && col_bytes + 16 <= sw_period,
    ensures
        ({
            let lin_row = tile_base + line * sw_period + col_bytes;
            let phys = tma_swizzle_addr(lin_row, kind);
            &&& lin_row >= 0 && lin_row % 16 == 0
            &&& tile_base <= phys && phys + 16 <= tile_base + rows * sw_period
        }),
{
    hide(tma_swizzle_addr);
    lemma_tma_tile_swizzle_match(kind, tile_base, line, col_bytes, rows, sw_period);
    let lin_row = tile_base + line * sw_period + col_bytes;
    let phys = tma_swizzle_addr(lin_row, kind);
    assert(tile_base % 16 == 0 && sw_period % 16 == 0) by {
        match kind {
            SwizzleKind::Xor32B => {
                lemma_fundamental_div_mod(tile_base, 256);
            },
            SwizzleKind::Xor64B => {
                lemma_fundamental_div_mod(tile_base, 512);
            },
            SwizzleKind::Xor128B => {
                lemma_fundamental_div_mod(tile_base, 1024);
            },
            _ => {},
        }
    }
    let tb16 = tile_base / 16;
    let sp16 = sw_period / 16;
    let cb16 = col_bytes / 16;
    lemma_fundamental_div_mod(tile_base, 16);
    lemma_fundamental_div_mod(sw_period, 16);
    lemma_fundamental_div_mod(col_bytes, 16);
    assert(lin_row == 16 * (tb16 + line * sp16 + cb16) && lin_row >= 0) by (nonlinear_arith)
        requires
            tile_base == 16 * tb16 && tile_base >= 0,
            sw_period == 16 * sp16 && sw_period > 0,
            col_bytes == 16 * cb16 && col_bytes >= 0,
            line >= 0,
            lin_row == tile_base + line * sw_period + col_bytes,
    ;
    lemma_fundamental_div_mod_converse(lin_row, 16, tb16 + line * sp16 + cb16, 0);
    lemma_tma_swizzle_intra16(kind, lin_row, 0);
    let end_addr = tile_base + rows * sw_period;
    assert(end_addr == 16 * (tb16 + rows * sp16)) by (nonlinear_arith)
        requires
            tile_base == 16 * tb16,
            sw_period == 16 * sp16,
            end_addr == tile_base + rows * sw_period,
    ;
    lemma_fundamental_div_mod(phys, 16);
    assert(phys + 16 <= end_addr);
}

proof fn lemma_general_wgmma_row_swizzled_apply(
    l: &CoreLaunch,
    place: Placement,
    rid: u32,
    range: SharedRange,
    tile_base: int,
    k_sub: int,
    kind: SwizzleKind,
    rows: int,
    line: int,
    k: int,
    word: int,
    d: wgmma_desc::Descriptor,
    sw_period: int,
    phys: int,
)
    requires
        kind is Xor32B || kind is Xor64B || kind is Xor128B,
        sw_period == (match kind {
            SwizzleKind::Xor32B => 32int,
            SwizzleKind::Xor64B => 64int,
            _ => 128int,
        }),
        placement::general_binding(l, place, rid) == Some(range),
        range.base % 128 == 0 && range.base <= tile_base,
        (tile_base + k_sub) % 16 == 0,
        range.base <= tile_base + k_sub && tile_base + k_sub + 16 <= range.base + range.bytes,
        (tile_base + k_sub) % sw_period == k_sub,
        general_wgmma_decode(word) == Some((d, kind)),
        d.start == ((tile_base + k_sub) % 262144) as u32,
        d.leading == 16 && d.stride as int == 8 * sw_period,
        wgmma_desc::coordinate(rows, line, k),
        k_sub + 16 * (k / 8) + 16 <= sw_period,
        phys == tma_swizzle_addr(tile_base + line * sw_period + k_sub + 16 * (k / 8), kind),
        range.base <= phys && phys + 16 <= range.base + range.bytes,
    ensures
        general_wgmma_row(l, place, word, rows, line, k) == Some(phys),
{
    let byte_addr = tile_base + k_sub;
    let s0 = placement::descriptor::Start { id: rid, range, byte: byte_addr };
    assert(general_wgmma_matches_start(l, place, d.start, s0));
    let s = choose|s: placement::descriptor::Start|
        general_wgmma_matches_start(l, place, d.start, s);
    lemma_general_wgmma_start_unique(l, place, rid, range, byte_addr, s);
    assert(s == s0);
    assert(s.byte - (s.byte % sw_period) == tile_base);
    assert(general_wgmma_row(l, place, word, rows, line, k) == Some(phys));
}

proof fn lemma_swizzle_tile_arith(
    kind: SwizzleKind,
    range_base: int,
    range_bytes: int,
    tile_base: int,
    k_sub: int,
    rows: int,
    k: int,
)
    requires
        kind is Xor32B || kind is Xor64B || kind is Xor128B,
        range_base >= 0 && range_bytes >= 0,
        ({
            let sw_period: int = match kind {
                SwizzleKind::Xor32B => 32,
                SwizzleKind::Xor64B => 64,
                _ => 128,
            };
            &&& rows > 0
            &&& tile_base % tma_base_align(kind) == 0
            &&& range_base <= tile_base && tile_base + rows * sw_period <= range_base + range_bytes
            &&& 0 <= k_sub && k_sub % 16 == 0 && k_sub + 32 <= sw_period
        }),
        0 <= k < 16,
    ensures
        ({
            let sw_period: int = match kind {
                SwizzleKind::Xor32B => 32,
                SwizzleKind::Xor64B => 64,
                _ => 128,
            };
            let byte_addr = tile_base + k_sub;
            let col_bytes = k_sub + 16 * (k / 8);
            &&& tile_base >= 0
            &&& byte_addr >= 0 && byte_addr % 16 == 0
            &&& byte_addr % sw_period == k_sub && byte_addr - k_sub == tile_base
            &&& range_base <= byte_addr && byte_addr + 16 <= range_base + range_bytes
            &&& 0 <= col_bytes && col_bytes % 16 == 0 && col_bytes + 16 <= sw_period
        }),
{
    let sw_period: int = match kind {
        SwizzleKind::Xor32B => 32,
        SwizzleKind::Xor64B => 64,
        _ => 128,
    };
    let byte_addr = tile_base + k_sub;
    assert(tile_base % sw_period == 0 && tile_base % 16 == 0) by {
        match kind {
            SwizzleKind::Xor32B => {
                lemma_fundamental_div_mod(tile_base, 256);
            },
            SwizzleKind::Xor64B => {
                lemma_fundamental_div_mod(tile_base, 512);
            },
            SwizzleKind::Xor128B => {
                lemma_fundamental_div_mod(tile_base, 1024);
            },
            _ => {},
        }
    }
    lemma_fundamental_div_mod(tile_base, 16);
    lemma_fundamental_div_mod(k_sub, 16);
    lemma_fundamental_div_mod_converse(byte_addr, 16, tile_base / 16 + k_sub / 16, 0);
    lemma_fundamental_div_mod_converse(byte_addr, sw_period, tile_base / sw_period, k_sub);
    assert(rows * sw_period >= sw_period) by (nonlinear_arith)
        requires
            rows >= 1 && sw_period > 0,
    ;
    assert(k / 8 == 0 || k / 8 == 1);
}

/// Exact resolution of `general_wgmma_row` for swizzled (`Xor32B`/`Xor64B`/`Xor128B`) K-major
/// TMA tiles, matching `tma_swizzle_addr` byte-for-byte across all general placements.
pub proof fn lemma_general_wgmma_row_swizzled(
    l: &CoreLaunch,
    place: Placement,
    rid: u32,
    range: SharedRange,
    tile_base: int,
    k_sub: int,
    kind: SwizzleKind,
    rows: int,
    line: int,
    k: int,
)
    requires
        kind is Xor32B || kind is Xor64B || kind is Xor128B,
        placement::general_binding(l, place, rid) == Some(range),
        range.base % 128 == 0,
        ({
            let sw_period: int = match kind {
                SwizzleKind::Xor32B => 32,
                SwizzleKind::Xor64B => 64,
                _ => 128,
            };
            &&& rows > 0
            &&& tile_base % tma_base_align(kind) == 0
            &&& range.base <= tile_base && tile_base + rows * sw_period <= range.base + range.bytes
            &&& 0 <= k_sub && k_sub % 16 == 0 && k_sub + 32 <= sw_period
        }),
        wgmma_desc::coordinate(rows, line, k),
    ensures
        ({
            let sw_period: int = match kind {
                SwizzleKind::Xor32B => 32,
                SwizzleKind::Xor64B => 64,
                _ => 128,
            };
            let word = encode_general_wgmma_desc(tile_base + k_sub, 16, 8 * sw_period, kind);
            let lin_row = tile_base + line * sw_period + k_sub + 16 * (k / 8);
            let phys = tma_swizzle_addr(lin_row, kind);
            &&& general_wgmma_row(l, place, word, rows, line, k) == Some(phys)
            &&& tile_base <= phys && phys + 16 <= tile_base + rows * sw_period
            &&& phys + 2 * (k % 8) == tma_swizzle_addr(lin_row + 2 * (k % 8), kind)
        }),
{
    let sw_period: int = match kind {
        SwizzleKind::Xor32B => 32,
        SwizzleKind::Xor64B => 64,
        _ => 128,
    };
    let byte_addr = tile_base + k_sub;
    let col_bytes = k_sub + 16 * (k / 8);
    lemma_swizzle_tile_arith(
        kind,
        range.base as int,
        range.bytes as int,
        tile_base,
        k_sub,
        rows,
        k,
    );
    lemma_general_wgmma_decode_encoded(byte_addr, 16, 8 * sw_period, kind);
    let word = encode_general_wgmma_desc(byte_addr, 16, 8 * sw_period, kind);
    let d = wgmma_desc::Descriptor {
        start: (byte_addr % 262144) as u32,
        leading: 16u32,
        stride: (8 * sw_period) as u32,
    };
    lemma_tma_swizzle_row_bounds(kind, tile_base, line, col_bytes, rows, sw_period);
    let lin_row = tile_base + line * sw_period + col_bytes;
    let phys = tma_swizzle_addr(lin_row, kind);
    lemma_tma_swizzle_intra16(kind, lin_row, 2 * (k % 8));
    assert(tile_base + line * sw_period + k_sub + 16 * (k / 8) == lin_row);
    lemma_general_wgmma_row_swizzled_apply(
        l,
        place,
        rid,
        range,
        tile_base,
        k_sub,
        kind,
        rows,
        line,
        k,
        word,
        d,
        sw_period,
        phys,
    );
}

/// Vector-clock join monotonicity over any thread index `t` in `[lo, hi)`.
pub proof fn lemma_vclock_join_ge(vc: Seq<Seq<nat>>, lo: int, hi: int, n: nat, t: int, u: int)
    requires
        0 <= lo <= t < hi <= vc.len(),
        0 <= u < n,
        forall|k: int| lo <= k < hi ==> (#[trigger] vc[k]).len() == n,
    ensures
        vclock_join_range(vc, lo, hi, n).len() == n,
        vclock_join_range(vc, lo, hi, n)[u] >= vc[t][u],
    decreases hi - lo,
{
    if lo + 1 < hi {
        if t < hi - 1 {
            lemma_vclock_join_ge(vc, lo, hi - 1, n, t, u);
        } else {
            lemma_vclock_join_ge(vc, lo, hi - 1, n, lo, u);
        }
    }
}

/// TMA-acquire join monotonicity over any thread index `t` in `[lo, hi)`.
pub proof fn lemma_tma_acq_join_ge(
    acq: Seq<Map<int, nat>>,
    lo: int,
    hi: int,
    t: int,
    mb: int,
    epoch: nat,
)
    requires
        0 <= lo <= t < hi <= acq.len(),
        tma_has_acquired(acq[t], mb, epoch),
    ensures
        tma_has_acquired(tma_acq_join_range(acq, lo, hi), mb, epoch),
    decreases hi - lo,
{
    if lo + 1 < hi {
        if t < hi - 1 {
            lemma_tma_acq_join_ge(acq, lo, hi - 1, t, mb, epoch);
        }
    }
}

} // verus!
