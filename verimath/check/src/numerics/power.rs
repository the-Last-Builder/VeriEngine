//! Single-bit masks for bounded integer arithmetic.
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// The mask with only bit `k` set, or zero when `k` lies outside the word.
pub fn bit_mask_u128(k: u32) -> (p: u128)
    ensures
        k < 128 ==> p as nat == pow2(k as nat),
        k < 128 ==> p > 0,
        k >= 128 ==> p == 0,
{
    if k >= 128 {
        return 0;
    }
    let mut p: u128 = 1;
    let mut i: u32 = 0;
    proof {
        lemma2_to64();
        assert(pow2(0) == 1);
    }
    while i < k
        invariant
            0 <= i <= k <= 127,
            p as nat == pow2(i as nat),
            p > 0,
        decreases k - i,
    {
        proof {
            lemma2_to64();
            lemma_pow2_unfold((i + 1) as nat);
            if i + 1 < 127 {
                lemma_pow2_strictly_increases((i + 1) as nat, 127nat);
            }
            assert(pow2(127) <= u128::MAX as nat) by {
                lemma_pow2_unfold(64);
                assert(pow2(64) == 0x1_0000_0000_0000_0000nat);
                assert(pow2(63) == 0x8000_0000_0000_0000nat);
                vstd::arithmetic::power2::lemma_pow2_adds(64, 63);
            }
        }
        p = p * 2;
        i = i + 1;
    }
    p
}

} // verus!
