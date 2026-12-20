//! Bitwise, TMA XOR swizzle, and Hopper WGMMA descriptor arithmetic lemmas
//! supporting the symbolic pipeline step verifier.
use super::sym_val::*;
use crate::model_proofs::operational_bounds::*;
use crate::tiled::pipeline_ring::*;
use verikernel_model::launch::SwizzleKind;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::general::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_and_low(a: u32, b: u32, bits: u32)
    requires
        bits <= 32,
        a < (1u64 << bits),
        b < (1u64 << bits),
    ensures
        (a & b) == spec_and_low(a as int, b as int, bits as nat),
    decreases bits,
{
    if bits == 0 {
        assert(1u64 << 0 == 1) by (bit_vector);
        assert((0u32 & 0u32) == 0) by (bit_vector);
    } else {
        let ha = (a / 2) as u32;
        let hb = (b / 2) as u32;
        let rest = (bits - 1) as u32;
        assert(ha < (1u64 << rest) && hb < (1u64 << rest)) by (bit_vector)
            requires
                1 <= bits <= 32,
                rest == bits - 1,
                a < (1u64 << bits),
                b < (1u64 << bits),
                ha == a / 2,
                hb == b / 2,
        ;
        lemma_and_low(ha, hb, rest);
        assert((a & b) / 2 == (ha & hb)) by (bit_vector)
            requires
                ha == a / 2,
                hb == b / 2,
        ;
        assert(((a & b) % 2 == 1) == (a % 2 == 1 && b % 2 == 1)) by (bit_vector);
    }
}

pub proof fn lemma_and_b32(a: u32, mask: u32)
    ensures
        spec_and_b32(a as int, mask) == (a & mask) as int,
{
    assert(1u64 << 32 == 4294967296) by (bit_vector);
    lemma_and_low(a, mask, 32);
    lemma_small_mod((a & mask) as nat, 4294967296nat);
}

pub proof fn lemma_xor_low(a: u32, b: u32, bits: u32)
    requires
        bits <= 32,
        a < (1u64 << bits),
        b < (1u64 << bits),
    ensures
        (a ^ b) == spec_xor_low(a as int, b as int, bits as nat),
    decreases bits,
{
    if bits == 0 {
        assert(1u64 << 0 == 1) by (bit_vector);
        assert((0u32 ^ 0u32) == 0) by (bit_vector);
    } else {
        let ha = (a / 2) as u32;
        let hb = (b / 2) as u32;
        let rest = (bits - 1) as u32;
        assert(ha < (1u64 << rest) && hb < (1u64 << rest)) by (bit_vector)
            requires
                1 <= bits <= 32,
                rest == bits - 1,
                a < (1u64 << bits),
                b < (1u64 << bits),
                ha == a / 2,
                hb == b / 2,
        ;
        lemma_xor_low(ha, hb, rest);
        assert((a ^ b) / 2 == (ha ^ hb)) by (bit_vector)
            requires
                ha == a / 2,
                hb == b / 2,
        ;
        assert(((a ^ b) % 2 == 1) == ((a % 2 == 1) != (b % 2 == 1))) by (bit_vector);
    }
}

pub proof fn lemma_xor_b32(a: u32, b: u32)
    ensures
        spec_xor_b32(a as int, b as int) == (a ^ b) as int,
{
    assert(1u64 << 32 == 4294967296) by (bit_vector);
    lemma_xor_low(a, b, 32);
    lemma_small_mod((a ^ b) as nat, 4294967296nat);
}

proof fn lemma_xor_swizzle_32(off: int)
    requires
        0 <= off < 1048576,
    ensures
        spec_xor_b32(off, ((((off / 128) as u32 & 1u32) as int) * 16)) == tma_swizzle_addr(
            off,
            SwizzleKind::Xor32B,
        ),
        0 <= tma_swizzle_addr(off, SwizzleKind::Xor32B) < 1048576,
{
    reveal_with_fuel(xor_bits, 4);
    let u = off as u32;
    let sw_u = ((u / 128u32) & 1u32) << 4u32;
    assert(sw_u == (((u / 128u32) & 1u32) * 16u32) && sw_u < 128u32) by (bit_vector)
        requires
            sw_u == (((u / 128u32) & 1u32) << 4u32),
    ;
    lemma_xor_b32(u, sw_u);
    assert((u ^ sw_u) == (((u / 32u32) * 2u32 + (((u / 16u32) % 2u32) ^ ((u / 128u32) % 2u32)))
        * 16u32 + (u % 16u32)) && (u ^ sw_u) < 1048576u32) by (bit_vector)
        requires
            u < 1048576u32,
            sw_u == (((u / 128u32) & 1u32) << 4u32),
    ;
    let x = (u / 16u32) % 2u32;
    let y = (u / 128u32) % 2u32;
    assert(((x ^ y) == 1u32) == ((x == 1u32) != (y == 1u32)) && (x ^ y) < 2u32) by (bit_vector)
        requires
            x < 2u32 && y < 2u32,
    ;
    assert((x ^ y) as int == xor_bits((off / 16) % 2, (off / 128) % 2, 1));
}

proof fn lemma_xor_swizzle_64(off: int)
    requires
        0 <= off < 1048576,
    ensures
        spec_xor_b32(off, ((((off / 128) as u32 & 3u32) as int) * 16)) == tma_swizzle_addr(
            off,
            SwizzleKind::Xor64B,
        ),
        0 <= tma_swizzle_addr(off, SwizzleKind::Xor64B) < 1048576,
{
    reveal_with_fuel(xor_bits, 4);
    let u = off as u32;
    let sw_u = ((u / 128u32) & 3u32) << 4u32;
    assert(sw_u == (((u / 128u32) & 3u32) * 16u32) && sw_u < 128u32) by (bit_vector)
        requires
            sw_u == (((u / 128u32) & 3u32) << 4u32),
    ;
    lemma_xor_b32(u, sw_u);
    assert((u ^ sw_u) == (((u / 64u32) * 4u32 + (((u / 16u32) % 4u32) ^ ((u / 128u32) % 4u32)))
        * 16u32 + (u % 16u32)) && (u ^ sw_u) < 1048576u32) by (bit_vector)
        requires
            u < 1048576u32,
            sw_u == (((u / 128u32) & 3u32) << 4u32),
    ;
    let x = (u / 16u32) % 4u32;
    let y = (u / 128u32) % 4u32;
    assert(((x ^ y) % 2u32 == 1u32) == ((x % 2u32 == 1u32) != (y % 2u32 == 1u32)) && (((x ^ y)
        / 2u32) == 1u32) == ((x / 2u32 == 1u32) != (y / 2u32 == 1u32)) && (x ^ y) < 4u32)
        by (bit_vector)
        requires
            x < 4u32 && y < 4u32,
    ;
    assert((x ^ y) as int == xor_bits((off / 16) % 4, (off / 128) % 4, 2));
}

proof fn lemma_xor_swizzle_128(off: int)
    requires
        0 <= off < 1048576,
    ensures
        spec_xor_b32(off, ((((off / 128) as u32 & 7u32) as int) * 16)) == tma_swizzle_addr(
            off,
            SwizzleKind::Xor128B,
        ),
        0 <= tma_swizzle_addr(off, SwizzleKind::Xor128B) < 1048576,
{
    reveal_with_fuel(xor_bits, 4);
    let u = off as u32;
    let sw_u = ((u / 128u32) & 7u32) << 4u32;
    assert(sw_u == (((u / 128u32) & 7u32) * 16u32) && sw_u < 128u32) by (bit_vector)
        requires
            sw_u == (((u / 128u32) & 7u32) << 4u32),
    ;
    lemma_xor_b32(u, sw_u);
    assert((u ^ sw_u) == (((u / 128u32) * 8u32 + (((u / 16u32) % 8u32) ^ ((u / 128u32) % 8u32)))
        * 16u32 + (u % 16u32)) && (u ^ sw_u) < 1048576u32) by (bit_vector)
        requires
            u < 1048576u32,
            sw_u == (((u / 128u32) & 7u32) << 4u32),
    ;
    let x = (u / 16u32) % 8u32;
    let y = (u / 128u32) % 8u32;
    assert(((x ^ y) % 2u32 == 1u32) == ((x % 2u32 == 1u32) != (y % 2u32 == 1u32)) && ((((x ^ y)
        / 2u32) % 2u32) == 1u32) == (((x / 2u32) % 2u32 == 1u32) != ((y / 2u32) % 2u32 == 1u32))
        && (((x ^ y) / 4u32) == 1u32) == ((x / 4u32 == 1u32) != (y / 4u32 == 1u32)) && (x ^ y)
        < 8u32) by (bit_vector)
        requires
            x < 8u32 && y < 8u32,
    ;
    assert((x ^ y) as int == xor_bits((off / 16) % 8, (off / 128) % 8, 3));
}

pub proof fn lemma_xor_swizzle_eq(off: int, swizzle: SwizzleKind)
    requires
        0 <= off < 1048576,
        swizzle is Xor32B || swizzle is Xor64B || swizzle is Xor128B,
    ensures
        spec_xor_b32(off, ((((off / 128) as u32 & swizzle_mask_u32(swizzle)) as int) * 16))
            == tma_swizzle_addr(off, swizzle),
        0 <= tma_swizzle_addr(off, swizzle) < 1048576,
{
    match swizzle {
        SwizzleKind::Xor32B => lemma_xor_swizzle_32(off),
        SwizzleKind::Xor64B => lemma_xor_swizzle_64(off),
        SwizzleKind::Xor128B => lemma_xor_swizzle_128(off),
        _ => {},
    }
}

pub proof fn lemma_gmma_desc_or(addr: int, swizzle: SwizzleKind)
    requires
        0 <= addr < 4294967296,
        addr % 16 == 0,
        swizzle is Xor32B || swizzle is Xor64B || swizzle is Xor128B,
    ensures
        ({
            let lo = ((addr % 262144) / 16) as u64;
            let upper = wgmma_desc_upper_imm(swizzle);
            let sw_p = swizzle_period_bytes(swizzle);
            let enc = encode_general_wgmma_desc(addr, 16, 8 * sw_p, swizzle);
            &&& spec_or_low(lo as int, upper as int, 64) == enc
            &&& 0 <= enc < 18446744073709551616
        }),
{
    reveal(encode_general_wgmma_desc);
    let lo = ((addr % 262144) / 16) as u64;
    let upper = wgmma_desc_upper_imm(swizzle);
    lemma_or_b64(lo, upper);
    match swizzle {
        SwizzleKind::Xor32B => {
            assert((lo | ((1u64 << 16) | (16u64 << 32) | (3u64 << 62))) == lo + 65536u64
                + 68719476736u64 + 13835058055282163712u64) by (bit_vector)
                requires
                    lo < 16384u64,
            ;
        },
        SwizzleKind::Xor64B => {
            assert((lo | ((1u64 << 16) | (32u64 << 32) | (2u64 << 62))) == lo + 65536u64
                + 137438953472u64 + 9223372036854775808u64) by (bit_vector)
                requires
                    lo < 16384u64,
            ;
        },
        SwizzleKind::Xor128B => {
            assert((lo | ((1u64 << 16) | (64u64 << 32) | (1u64 << 62))) == lo + 65536u64
                + 274877906944u64 + 4611686018427387904u64) by (bit_vector)
                requires
                    lo < 16384u64,
            ;
        },
        _ => {},
    }
}

pub proof fn lemma_gmma_desc_add_offset(
    tile_addr: int,
    sub_off: int,
    delta: u64,
    swizzle: SwizzleKind,
)
    requires
        0 <= tile_addr < 4294967296,
        tile_addr % 128 == 0,
        0 <= sub_off < 128,
        sub_off % 16 == 0,
        0 <= delta <= 8,
        sub_off + 16 * (delta as int) < 128,
        tile_addr + sub_off + 16 * (delta as int) < 4294967296,
        swizzle is Xor32B || swizzle is Xor64B || swizzle is Xor128B,
    ensures
        ({
            let sw_p = swizzle_period_bytes(swizzle);
            let d0 = encode_general_wgmma_desc(tile_addr + sub_off, 16, 8 * sw_p, swizzle);
            let d1 = encode_general_wgmma_desc(
                tile_addr + sub_off + 16 * (delta as int),
                16,
                8 * sw_p,
                swizzle,
            );
            &&& spec_wrap64(d0 + (delta as int)) == d1
            &&& 0 <= d1 < 18446744073709551616
        }),
{
    reveal(encode_general_wgmma_desc);
    let r = tile_addr % 262144;
    assert(r % 128 == 0 && 0 <= r <= 262144 - 128);
    assert((tile_addr + sub_off) % 262144 == r + sub_off);
    assert((tile_addr + sub_off + 16 * (delta as int)) % 262144 == r + sub_off + 16 * (
    delta as int));
    assert(((tile_addr + sub_off + 16 * (delta as int)) % 262144) / 16 == ((tile_addr + sub_off)
        % 262144) / 16 + (delta as int));
    let sw_p = swizzle_period_bytes(swizzle);
    let d1 = encode_general_wgmma_desc(
        tile_addr + sub_off + 16 * (delta as int),
        16,
        8 * sw_p,
        swizzle,
    );
    lemma_small_mod(d1 as nat, 18446744073709551616nat);
}

pub proof fn lemma_and_mask_props(u: u32)
    ensures
        (u & 3u32) == (u % 4u32),
        (u & 7u32) == (u % 8u32),
        (u & 15u32) == (u % 16u32),
        (u & 0x3fffu32) == (u % 16384u32),
        ((u & 16u32) == 16u32) == ((u % 32u32) >= 16u32),
        (u & 16u32) == 0u32 || (u & 16u32) == 16u32,
{
    assert((u & 3u32) == (u % 4u32)) by (bit_vector);
    assert((u & 7u32) == (u % 8u32)) by (bit_vector);
    assert((u & 15u32) == (u % 16u32)) by (bit_vector);
    assert((u & 0x3fffu32) == (u % 16384u32)) by (bit_vector);
    assert(((u & 16u32) == 16u32) == ((u % 32u32) >= 16u32) && ((u & 16u32) == 0u32 || (u & 16u32)
        == 16u32)) by (bit_vector);
}

pub proof fn lemma_shl_small(sv: int)
    requires
        0 <= sv,
        16 * sv < 4294967296,
    ensures
        spec_shl_iter(sv, 1) == 2 * sv,
        spec_shl_iter(sv, 3) == 8 * sv,
        spec_shl_iter(sv, 4) == 16 * sv,
{
    reveal_with_fuel(spec_shl_iter, 6);
    lemma_small_mod((2 * sv) as nat, 4294967296nat);
    lemma_small_mod((4 * sv) as nat, 4294967296nat);
    lemma_small_mod((8 * sv) as nat, 4294967296nat);
    lemma_small_mod((16 * sv) as nat, 4294967296nat);
}

pub proof fn lemma_tma_swizzle_bound_128(off: int, swizzle: SwizzleKind)
    requires
        0 <= off,
        !matches!(swizzle, SwizzleKind::Pad16B),
    ensures
        0 <= tma_swizzle_addr(off, swizzle) < off + 128,
{
    reveal_with_fuel(xor_bits, 4);
    let chunk = off / 16;
    let row = off / 128;
    let rem = off % 16;
    match swizzle {
        SwizzleKind::Linear | SwizzleKind::Pad16B => {},
        SwizzleKind::Xor32B => {
            assert(0 <= xor_bits(chunk % 2, row % 2, 1) < 2);
            assert((chunk / 2) * 32 <= off);
        },
        SwizzleKind::Xor64B => {
            assert(0 <= xor_bits(chunk % 4, row % 4, 2) < 4);
            assert((chunk / 4) * 64 <= off);
        },
        SwizzleKind::Xor128B => {
            assert(0 <= xor_bits(chunk % 8, row % 8, 3) < 8);
            assert((chunk / 8) * 128 <= off);
        },
    }
}

pub proof fn lemma_tid_lane_mods(tid: int, lane: int)
    requires
        0 <= tid,
        lane == tid % 32,
    ensures
        tid % 4 == lane % 4,
        tid % 8 == lane % 8,
        tid % 16 == lane % 16,
        (tid % 32 >= 16) == (lane >= 16),
{
    let q = tid / 32;
    lemma_fundamental_div_mod(tid, 32);
    assert(tid == (q * 8) * 4 + lane);
    assert(tid == (q * 4) * 8 + lane);
    assert(tid == (q * 2) * 16 + lane);
    lemma_mod_multiples_vanish(q * 8, lane, 4);
    lemma_mod_multiples_vanish(q * 4, lane, 8);
    lemma_mod_multiples_vanish(q * 2, lane, 16);
}

} // verus!
