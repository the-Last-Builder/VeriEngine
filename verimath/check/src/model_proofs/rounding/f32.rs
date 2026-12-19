//! Proof laws for IEEE-754 F32 nearest-even rounding cells, distances, and error bounds.
pub use super::f32_layout::*;
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use vstd::prelude::*;

verus! {

pub proof fn lemma_distance(b: int, x: SpecRat)
    requires
        Storage::F32.finite(b),
        rat_wf(x),
    ensures
        ({
            let d = rat_abs(rat_sub(binary_value(Storage::F32, b), x));
            &&& rat_wf(d)
            &&& rat_real(d) == distance(b, x)
            &&& (x.num == 0 || (b >= Storage::F32.sign_bit()) == (x.num < 0)) ==> distance(b, x)
                == abs(magnitude(b) - abs(rat_real(x)))
        }),
{
    reveal(magnitude);
    let v = binary_value(Storage::F32, b);
    lemma_binary_value(Storage::F32, b);
    lemma_rat_sub(v, x);
    lemma_rat_abs(rat_sub(v, x));
    lemma_rat_abs(x);
    lemma_layout(b);
    lemma_significand(b);
}

// On a tie this checks only b's parity. Neighbors have opposite parity;
// the predicate alone would not break a tie between the two even zero codes.
spec fn wins(b: int, c: int, x: SpecRat) -> bool {
    distance(b, x) < distance(c, x) || (b % 2 == 0 && distance(b, x) <= distance(c, x))
}

proof fn lemma_comparison(b: int, c: int, x: SpecRat)
    requires
        Storage::F32.finite(b),
        Storage::F32.finite(c),
        rat_wf(x),
    ensures
        ({
            let db = rat_abs(rat_sub(binary_value(Storage::F32, b), x));
            let dc = rat_abs(rat_sub(binary_value(Storage::F32, c), x));
            wins(b, c, x) == (rat_lt(db, dc) || (b % 2 == 0 && rat_le(db, dc)))
        }),
{
    lemma_distance(b, x);
    lemma_distance(c, x);
    lemma_rat_compare(
        rat_abs(rat_sub(binary_value(Storage::F32, b), x)),
        rat_abs(rat_sub(binary_value(Storage::F32, c), x)),
    );
}

// Compare b with the immediate neighbor toward c. If b is no farther from
// |x| than that neighbor, |x| lies on b's side of their midpoint. Beyond
// the neighbor, strict magnitude order then gives strictly larger distance.
// Thus equality for distinct codes can occur only across one step.
proof fn lemma_same_sign(b: int, c: int, x: SpecRat, negative_zero: bool)
    requires
        rat_wf(x),
        rn_cell(Storage::F32, b, x, negative_zero),
        Storage::F32.finite(c),
        (b >= Storage::F32.sign_bit()) == (c >= Storage::F32.sign_bit()),
        b != c,
    ensures
        distance(b, x) <= distance(c, x),
        distance(b, x) == distance(c, x) ==> b % 2 == 0 && c % 2 != 0,
{
    reveal(magnitude);
    lemma_layout(b);
    lemma_layout(c);
    lemma_distance(b, x);
    lemma_distance(c, x);
    if b < c {
        lemma_layout(b + 1);
        lemma_comparison(b, b + 1, x);
        lemma_distance(b + 1, x);
        lemma_spacing(b);
        if b + 1 < c {
            lemma_f32_magnitude_order(b + 1, c);
        }
    } else {
        lemma_layout(b - 1);
        lemma_comparison(b, b - 1, x);
        lemma_distance(b - 1, x);
        lemma_spacing(b - 1);
        if c < b - 1 {
            lemma_f32_magnitude_order(c, b - 1);
        }
    }
}

pub proof fn lemma_zero(negative: bool)
    ensures
        ({
            let t = Storage::F32;
            let z = if negative {
                t.sign_bit()
            } else {
                0
            };
            &&& t.finite(z)
            &&& t.decode(z) == 0real
            &&& z % 2 == 0
        }),
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real && Storage::F32.sign_bit()
        == 0x80000000 && Storage::F32.finite(0x80000000) && Storage::F32.decode(0x80000000)
        == 0real) by (compute);
}

/// The local midpoint tests imply the global nearest-even inequalities,
/// including against finite candidates on the opposite side of zero.
pub proof fn lemma_rn_cell_nearest(b: int, c: int, x: SpecRat, negative_zero: bool)
    requires
        rat_wf(x),
        rn_cell(Storage::F32, b, x, negative_zero),
        Storage::F32.finite(c),
    ensures
        ({
            let db = abs(Storage::F32.decode(b) - rat_real(x));
            let dc = abs(Storage::F32.decode(c) - rat_real(x));
            &&& db <= dc
            &&& db == dc && c % 2 == 0 ==> b % 2 == 0
        }),
{
    let t = Storage::F32;
    if (b >= t.sign_bit()) == (c >= t.sign_bit()) {
        if b != c {
            lemma_same_sign(b, c, x, negative_zero);
        }
    } else {
        // Zero on b's side is no farther from x than any opposite-sign c.
        // If b differs from that zero, it must beat it strictly: zero is
        // already even, so it cannot be the losing neighbor in a tie.
        let z = if b >= t.sign_bit() {
            t.sign_bit()
        } else {
            0
        };
        lemma_zero(b >= t.sign_bit());
        lemma_layout(c);
        if b != z {
            lemma_same_sign(b, z, x, negative_zero);
        }
        lemma_significand(c);
        lemma_rat_abs(x);
    }
}

// Fixing the same exact-zero convention forces both codes onto the same
// side. Distinct winners would each have to be the even one in the same tie.
pub proof fn lemma_rn_cell_unique(b: int, c: int, x: SpecRat, negative_zero: bool)
    requires
        rat_wf(x),
        rn_cell(Storage::F32, b, x, negative_zero),
        rn_cell(Storage::F32, c, x, negative_zero),
    ensures
        b == c,
{
    if b != c {
        lemma_same_sign(b, c, x, negative_zero);
        lemma_same_sign(c, b, x, negative_zero);
    }
}

/// Find adjacent magnitudes bracketing the exact magnitude, or the last finite code.
/// This is an existence proof, not an executable search. Each recursive call
/// preserves the lower bound and increases b toward the end of its finite run;
/// the distance to 2^32 is a strictly decreasing nonnegative integer.
proof fn lemma_bracket(b: int, m: real) -> (lo: int)
    requires
        Storage::F32.finite(b),
        magnitude(b) <= m,
    ensures
        Storage::F32.finite(lo),
        (lo >= Storage::F32.sign_bit()) == (b >= Storage::F32.sign_bit()),
        magnitude(lo) <= m,
        Storage::F32.finite(lo + 1) ==> m < magnitude(lo + 1),
    decreases 0x100000000 - b,
{
    lemma_layout(b);
    lemma_layout(b + 1);
    if Storage::F32.finite(b + 1) && magnitude(b + 1) <= m {
        lemma_bracket(b + 1, m)
    } else {
        b
    }
}

/// This concerns the finite grid only. `castable` still guards actual scalar operations.
pub proof fn lemma_rn_cell_exists(x: SpecRat, negative_zero: bool) -> (b: int)
    requires
        rat_wf(x),
    ensures
        rn_cell(Storage::F32, b, x, negative_zero),
{
    let t = Storage::F32;
    let neg = x.num < 0 || (x.num == 0 && negative_zero);
    let z = if neg {
        t.sign_bit()
    } else {
        0
    };
    lemma_zero(neg);
    lemma_layout(z);
    reveal(magnitude);
    let lo = lemma_bracket(z, abs(rat_real(x)));
    let hi = lo + 1;
    lemma_layout(lo);
    lemma_layout(hi);
    lemma_distance(lo, x);
    if t.finite(hi) {
        lemma_distance(hi, x);
        lemma_comparison(lo, hi, x);
    }
    if !t.finite(hi) || wins(lo, hi, x) {
        // The lower endpoint also beats its predecessor: moving below lo
        // strictly increases the distance to |x|. The upper endpoint has
        // the symmetric argument against its successor in the other branch.
        if lo % t.sign_bit() != 0 {
            lemma_layout(lo - 1);
            lemma_distance(lo - 1, x);
            lemma_spacing(lo - 1);
            assert(wins(lo, lo - 1, x));
            lemma_comparison(lo, lo - 1, x);
        }
        lo
    } else {
        assert(wins(hi, lo, x));
        lemma_comparison(hi, lo, x);
        if t.finite(hi + 1) {
            lemma_layout(hi + 1);
            lemma_distance(hi + 1, x);
            lemma_spacing(hi);
            assert(wins(hi, hi + 1, x));
            lemma_comparison(hi, hi + 1, x);
        }
        hi
    }
}

/// Mathematical casts use positive zero for exact zero. The instruction's
/// separate negative-zero rule must not change that canonical reference.
/// First compare b against every finite c. Then show that any c satisfying
/// the global candidate relation equals b. Only then does `nearest`'s choice
/// identify a specific word. This proves `nearest_defined`, not `castable`.
pub proof fn lemma_rn_cell_canonical(x: SpecRat, b: int)
    requires
        rat_wf(x),
        rn_cell(Storage::F32, b, x, false),
    ensures
        Storage::F32.nearest_defined(rat_real(x)),
        Storage::F32.nearest(rat_real(x)) == b,
{
    let t = Storage::F32;
    let r = rat_real(x);
    lemma_rat_abs(x);
    assert(t.nearest_candidate(b, r)) by {
        assert forall|c: int| #[trigger] t.finite(c) implies {
            let db = abs(t.decode(b) - r);
            let dc = abs(t.decode(c) - r);
            db <= dc && (db == dc && c % 2 == 0 ==> b % 2 == 0)
        } by {
            lemma_rn_cell_nearest(b, c, x, false);
        }
    }
    assert forall|c: int| #[trigger] t.nearest_candidate(c, r) implies c == b by {
        if b != c {
            lemma_same_sign(b, c, x, false);
            assert(t.finite(b));
        }
    }
    assert(t.nearest_candidate(t.nearest(r), r));
}

proof fn lemma_max_finite(b: int)
    requires
        Storage::F32.finite(b),
        !Storage::F32.finite(b + 1),
    ensures
        magnitude(b) == two(128) - two(104),
        magnitude(b) + two(103) == two(128) - two(103),
        magnitude(b) >= 16777216real * two(103),
{
    lemma_layout(b);
    lemma_layout(b + 1);
    reveal(magnitude);
    reveal(vstd::arithmetic::power::pow);
    assert(magnitude(0x7f7fffff) == two(128) - two(104) && magnitude(0xff7fffff) == magnitude(
        0x7f7fffff,
    ) && two(104) == 2real * two(103) && two(128) - two(104) >= 16777216real * two(103))
        by (compute);
}

pub proof fn lemma_f32_range(b: int)
    requires
        Storage::F32.finite(b),
    ensures
        abs(Storage::F32.decode(b)) <= two(128) - two(104),
{
    let last = if b >= Storage::F32.sign_bit() {
        0xff7fffffint
    } else {
        0x7f7fffff
    };
    lemma_layout(b);
    lemma_layout(last);
    lemma_layout(last + 1);
    reveal(magnitude);
    lemma_max_finite(last);
    if b != last {
        lemma_f32_magnitude_order(b, last);
    }
}

/// In a normal binade half the spacing is at most 2^-24 times the
/// magnitude. Below it, the fixed subnormal spacing bounds the error.
/// The scale here is the exact magnitude, not the rounded one. The conclusion
/// is a disjunction: either a relative estimate or an absolute one suffices.
pub proof fn lemma_cell_error(b: int, x: SpecRat, negative_zero: bool)
    requires
        rat_wf(x),
        Storage::F32.castable(rat_real(x)),
        rn_cell(Storage::F32, b, x, negative_zero),
    ensures
        16777216real * distance(b, x) <= abs(rat_real(x)) || distance(b, x) <= two(-149),
{
    let t = Storage::F32;
    let neg = b >= t.sign_bit();
    let z = if neg {
        t.sign_bit()
    } else {
        0
    };
    lemma_zero(neg);
    lemma_layout(z);
    reveal(magnitude);
    let m = abs(rat_real(x));
    let lo = lemma_bracket(z, m);
    lemma_layout(lo);
    lemma_distance(lo, x);
    lemma_rn_cell_nearest(b, lo, x, negative_zero);
    assert(distance(b, x) <= m - magnitude(lo));
    if t.finite(lo + 1) {
        lemma_layout(lo + 1);
        lemma_distance(lo + 1, x);
        lemma_rn_cell_nearest(b, lo + 1, x, negative_zero);
        assert(distance(b, x) <= magnitude(lo + 1) - m);
        // Add the two distance inequalities: twice the error is at most
        // the gap. For a normal lower endpoint, 2^23 times the gap is at
        // most magnitude(lo), so 2^24 times the error is at most m.
        // Otherwise even a full 2^-149 step suffices.
        lemma_spacing(lo);
    } else {
        // Beyond max finite there is no upper neighbor to compare against.
        // Castability puts m strictly below max finite + 2^103. This last
        // half-step still fits the relative estimate by lemma_max_finite.
        lemma_max_finite(lo);
    }
}

} // verus!
