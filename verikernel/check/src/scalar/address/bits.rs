//! Relate native word operations to the operational quotient/remainder recurrences.
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

// After dropping a pair of low bits, both remaining words fit in one fewer bit.
proof fn lemma_low(a: u32, b: u32, bits: u32)
    requires
        bits <= 32,
        a < (1u64 << bits),
        b < (1u64 << bits),
    ensures
        a & b == spec_and_low(a as int, b as int, bits as nat),
        a ^ b == spec_xor_low(a as int, b as int, bits as nat),
    decreases bits,
{
    if bits == 0 {
        assert(1u64 << 0 == 1) by (bit_vector);
        assert(0u32 & 0u32 == 0 && 0u32 ^ 0u32 == 0) by (bit_vector);
    } else {
        let hi_a = (a / 2) as u32;
        let hi_b = (b / 2) as u32;
        let rest = (bits - 1) as u32;
        assert(hi_a < (1u64 << rest) && hi_b < (1u64 << rest)) by (bit_vector)
            requires
                1 <= bits <= 32,
                rest == bits - 1,
                a < (1u64 << bits),
                b < (1u64 << bits),
                hi_a == a / 2,
                hi_b == b / 2,
        ;
        lemma_low(hi_a, hi_b, rest);
        assert((a & b) / 2 == hi_a & hi_b && (a ^ b) / 2 == hi_a ^ hi_b) by (bit_vector)
            requires
                hi_a == a / 2,
                hi_b == b / 2,
        ;
        assert(((a & b) % 2 == 1) == (a % 2 == 1 && b % 2 == 1)) by (bit_vector);
        assert(((a ^ b) % 2 == 1) == (a % 2 != b % 2)) by (bit_vector);
    }
}

pub(super) fn and(a: u32, mask: u32) -> (n: u32)
    ensures
        n == spec_and_b32(a as int, mask),
{
    assert(1u64 << 32 == 4294967296) by (bit_vector);
    proof {
        lemma_low(a, mask, 32);
    }
    a & mask
}

pub(super) fn xor(a: u32, b: u32) -> (n: u32)
    ensures
        n == spec_xor_b32(a as int, b as int),
{
    assert(1u64 << 32 == 4294967296) by (bit_vector);
    proof {
        lemma_low(a, b, 32);
    }
    a ^ b
}

proof fn lemma_shl(a: u32, k: u32)
    requires
        k < 32,
    ensures
        a << k == spec_shl_iter(a as int, k as nat),
    decreases k,
{
    if k == 0 {
        assert(a << 0 == a) by (bit_vector);
    } else {
        assert(a << 1 == ((a * 2) as u64) % 4294967296) by (bit_vector);
        assert(a << k == (a << 1) << ((k - 1) as u32)) by (bit_vector)
            requires
                1 <= k < 32,
        ;
        lemma_shl(a << 1, (k - 1) as u32);
    }
}

proof fn lemma_shr(a: u32, k: u32)
    requires
        k < 32,
    ensures
        a >> k == spec_shr_iter(a as int, k as nat),
    decreases k,
{
    if k == 0 {
        assert(a >> 0 == a) by (bit_vector);
    } else {
        assert(a >> 1 == a / 2) by (bit_vector);
        assert(a >> k == (a >> 1) >> ((k - 1) as u32)) by (bit_vector)
            requires
                1 <= k < 32,
        ;
        lemma_shr(a >> 1, (k - 1) as u32);
    }
}

/// Both orders of the WGMMA start-field projection discard all but bits 4..17.
pub(super) proof fn lemma_start(a: u32)
    ensures
        spec_and_b32(a as int, 262143) == a % 262144,
        spec_shr_u32(a as int, 4) == a / 16,
        spec_shr_u32((a % 262144) as int, 4) == (a % 262144) / 16,
        spec_and_b32((a / 16) as int, 16383) == (a % 262144) / 16,
{
    let m = (a % 262144) as u32;
    let q = (a / 16) as u32;
    assert(1u64 << 32 == 4294967296) by (bit_vector);
    lemma_low(a, 262143, 32);
    lemma_low(q, 16383, 32);
    lemma_shr(a, 4);
    lemma_shr(m, 4);
    assert(a & 262143 == a % 262144) by (bit_vector);
    assert(a >> 4 == a / 16) by (bit_vector);
    assert(m >> 4 == m / 16) by (bit_vector);
    assert((a / 16) & 16383 == (a % 262144) / 16) by (bit_vector);
}

pub(super) fn shl(a: u32, shift: u32) -> (n: u32)
    ensures
        n == spec_shl_b32(a as int, shift),
{
    if shift >= 32 {
        return 0;
    }
    proof {
        lemma_shl(a, shift);
    }
    a << shift
}

pub(super) fn shr(a: u32, shift: u32) -> (n: u32)
    ensures
        n == spec_shr_u32(a as int, shift),
{
    if shift >= 32 {
        return 0;
    }
    proof {
        lemma_shr(a, shift);
    }
    a >> shift
}

} // verus!
