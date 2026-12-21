//! Relate unsigned PTX shifts and low-bit masks to the mathematical
//! quotient and remainder used by the paged layout and split coordinates.
use super::*;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::power2::*;

verus! {

proof fn low_bits(x: int, width: nat, n: nat)
    requires
        0 <= x,
        width <= n,
    ensures
        spec_and_low(x, pow2(width) - 1, n) == x % (pow2(width) as int),
    decreases n,
{
    if width == 0 {
        lemma2_to64();
        if n > 0 {
            low_bits(x / 2, 0, (n - 1) as nat);
        }
    } else {
        let rest = (width - 1) as nat;
        let k = pow2(rest) as int;
        lemma_pow2_unfold(width);
        lemma_pow2_pos(rest);
        assert((2 * k - 1) % 2 == 1 && (2 * k - 1) / 2 == k - 1);
        low_bits(x / 2, rest, (n - 1) as nat);
        lemma_mod_breakdown(x, 2, k);
    }
}

pub proof fn page_bits(x: int)
    requires
        0 <= x < 128,
    ensures
        spec_and_b32(x, 15) == x % 16,
        spec_shr_u32(x, 4) == x / 16,
{
    lemma2_to64();
    low_bits(x, 4, 32);
    reveal_with_fuel(spec_shr_iter, 5);
}

pub proof fn pair_bits(x: int)
    requires
        0 <= x < 128,
    ensures
        spec_and_b32(x, 63) == x % 64,
        spec_and_b32(x + 64, 127) == (x + 64) % 128,
{
    lemma2_to64();
    low_bits(x, 6, 32);
    low_bits(x + 64, 7, 32);
}

} // verus!
