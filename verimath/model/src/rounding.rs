//! Exact binary decoding, finite F32 geometry and round-to-nearest-even proofs.
//!
//! `rn_cell` compares a word only with its neighbors. `lemma_bracket` finds a
//! pair enclosing the exact magnitude, and `lemma_same_sign` extends a local
//! win to the whole finite grid on that side of zero. `lemma_rn_cell_canonical`
//! connects the result to `Storage::nearest`. `interval` handles open enclosures
//! and completed real inputs.
use crate::number::*;
use crate::opspec::value::*;
use crate::opspec::Storage;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

pub mod codes;
pub mod completed;
pub mod interval;

verus! {

/// Rational view of `Storage::decode` for the two binary formats with bias 127. The
/// cell tests operate on rationals; no floating arithmetic occurs in this view.
/// For a finite word, `unit` is 2^23 (F32) or 2^7 (BF16). Strip the sign,
/// split off the fraction by remainder, and restore the leading one only for
/// normals. Exponent fields 0 and 1 use the same scale, 2^-126. Thus code 1
/// means 2^-149 or 2^-133, not the real number one. Both zeros decode to zero.
pub open spec fn binary_value(t: Storage, bits: int) -> SpecRat {
    let unit = pow2(t.fraction_bits()) as int;
    let mag = bits % t.sign_bit();
    let e = mag / unit;
    let sig = mag % unit + if e == 0 {
        0
    } else {
        unit
    };
    let num = if bits >= t.sign_bit() {
        -sig
    } else {
        sig
    };
    rat_mul(
        SpecRat { num, den: unit as nat },
        dy_int_to_rat(
            1,
            if e == 0 {
                -126
            } else {
                e - 127
            },
        ),
    )
}

/// Signed-magnitude codes are ordered by magnitude within a sign. A code owns the interval
/// between its two adjacent midpoints, including either tie exactly when even. The outer
/// midpoint (overflow) is handled by `Storage::castable`, not by saturation to max finite.
/// Skip the predecessor at either zero and the successor at either last finite
/// magnitude. For a negative word b + 1 moves farther *below* zero. The sign of
/// nonzero x survives even when rounded to zero; `negative_zero` only breaks
/// the ambiguity when the exact rational itself is zero.
pub open spec fn rn_cell(t: Storage, b: int, x: SpecRat, negative_zero: bool) -> bool {
    let d = rat_abs(rat_sub(binary_value(t, b), x));
    let lo = rat_abs(rat_sub(binary_value(t, b - 1), x));
    let hi = rat_abs(rat_sub(binary_value(t, b + 1), x));
    &&& t.finite(b)
    &&& (b >= t.sign_bit()) == (x.num < 0 || (x.num == 0 && negative_zero))
    &&& b % t.sign_bit() == 0 || rat_lt(d, lo) || (b % 2 == 0 && rat_le(d, lo))
    &&& !t.finite(b + 1) || rat_lt(d, hi) || (b % 2 == 0 && rat_le(d, hi))
}

#[verifier::opaque]
pub open spec fn magnitude(b: int) -> real {
    abs(Storage::F32.decode(b))
}

// e is the stored exponent field, not the unbiased exponent. In units of
// this gap the magnitude is an integer significand s: 0 <= s < 2^23 for
// field zero, 2^23 <= s < 2^24 for a normal. The normal lower bound gives
// the relative error estimate in lemma_cell_error.
#[verifier::opaque]
pub open spec fn spacing(e: int) -> real {
    two(
        if e == 0 {
            -126
        } else {
            e - 127
        },
    ) / 8388608real
}

/// Real interpretation of a well-formed exact rational. The cell tests use
/// `SpecRat` operations, while `Storage::nearest_candidate` compares reals.
/// The following lemmas transfer signs, order and distances between the two;
/// positive denominators preserve the direction of each cross multiplication.
pub open spec fn rat_real(x: SpecRat) -> real {
    x.num as real / x.den as real
}

pub open spec fn distance(b: int, x: SpecRat) -> real {
    abs(Storage::F32.decode(b) - rat_real(x))
}

} // verus!
