//! Proof laws for open nearest-rounding cells and exact scaling cells.
use crate::model_proofs::rounding::f32 as f32_proofs;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::interval::*;
use verimath_model::rounding::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Inside the cell, even the closest competitor loses strictly. This gives
/// uniqueness of the canonical code without appealing to the parity rule.
pub proof fn lemma_strict_cell(b: int, lo: real, hi: real, x: real)
    requires
        strict_cell(b, lo, hi),
        lo < x < hi,
    ensures
        Storage::F32.castable(x),
        Storage::F32.nearest_defined(x),
        Storage::F32.nearest(x) == b,
        forall|c: int| #[trigger]
            Storage::F32.finite(c) && c != b ==> abs(Storage::F32.decode(b) - x) < abs(
                Storage::F32.decode(c) - x,
            ),
{
    let t = Storage::F32;
    f32_proofs::lemma_layout(b - 1);
    f32_proofs::lemma_layout(b);
    f32_proofs::lemma_layout(b + 1);
    f32_proofs::lemma_significand(b - 1);
    f32_proofs::lemma_significand(b);
    f32_proofs::lemma_significand(b + 1);
    f32_proofs::lemma_f32_magnitude_order(b - 1, b);
    f32_proofs::lemma_f32_magnitude_order(b, b + 1);
    // The upper midpoint is below a finite successor, hence below overflow.
    assert(x < t.decode(b + 1));
    f32_proofs::lemma_f32_range(b + 1);
    f32_proofs::lemma_scale(103);
    assert(t.castable(x));

    assert forall|c: int| #[trigger] t.finite(c) && c != b implies abs(t.decode(b) - x) < abs(
        t.decode(c) - x,
    ) by {
        f32_proofs::lemma_layout(c);
        f32_proofs::lemma_significand(c);
        if b < c < t.sign_bit() {
            if b + 1 < c {
                f32_proofs::lemma_f32_magnitude_order(b + 1, c);
            }
            assert(t.decode(b + 1) <= t.decode(c));
        } else {
            // Negative words, including -0, decode no higher than b - 1.
            if c < b - 1 {
                f32_proofs::lemma_f32_magnitude_order(c, b - 1);
            }
            assert(t.decode(c) <= t.decode(b - 1));
        }
    }
    assert(t.nearest_candidate(b, x));
    assert forall|c: int| #[trigger] t.nearest_candidate(c, x) implies c == b by {
        assert(t.finite(b));
    }
    assert(t.nearest_candidate(t.nearest(x), x));
}

/// These are cell boundaries, not claims about which analytic values lie inside.
pub proof fn lemma_scaling_cells()
    ensures
        strict_cell(0x3db504f3, 23726565real / 268435456real, 23726567real / 268435456real),
        strict_cell(0x3fb8aa3b, 24204405real / 16777216real, 24204407real / 16777216real),
{
    reveal(vstd::arithmetic::power::pow);
    assert(strict_cell(0x3db504f3, 23726565real / 268435456real, 23726567real / 268435456real))
        by (compute);
    assert(strict_cell(0x3fb8aa3b, 24204405real / 16777216real, 24204407real / 16777216real))
        by (compute);
}

/// Closing the first interval on the left would give the wrong word: the
/// lower midpoint rounds to the even predecessor, not the odd center.
pub(super) proof fn lemma_scaling_midpoint()
    ensures
        ({
            let t = Storage::F32;
            let x = 23726565real / 268435456real;
            &&& t.nearest_defined(x)
            &&& t.nearest(x) == 0x3db504f2
            &&& t.nearest(x) != 0x3db504f3
        }),
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(rat_mul);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert(rn_cell(Storage::F32, 0x3db504f2, SpecRat { num: 23726565, den: 268435456 }, false))
        by (compute);
    f32_proofs::lemma_rn_cell_canonical(SpecRat { num: 23726565, den: 268435456 }, 0x3db504f2);
}

} // verus!
