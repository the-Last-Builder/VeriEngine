//! Finite F32 code geometry and round-to-nearest-even proofs.
//!
//! To audit `lemma_fma_singleton`, separate three questions. Does a local
//! `rn_cell` exist on the finite grid (`lemma_bracket`)? Can any other cell win
//! (`lemma_same_sign`)? Does the winner pass the selected profile's extra error
//! filter (`lemma_cell_error` and `lemma_rn_cell_fma_bound`)? Only the last of
//! these needs a guard against overflow. `binary` reuses the geometry for one
//! rounding at a time; `lemma_max_singleton` instead reasons about selection.
use super::*;

pub mod binary;
pub mod interval;

verus! {

// Codes are mathematical integers. The two finite intervals exclude the
// all-ones exponent and out-of-width values; b + 1 never wraps to code zero.
proof fn lemma_layout(b: int)
    ensures
        Storage::F32.sign_bit() == 0x80000000,
        Storage::F32.finite(b) == (0 <= b <= 0x7f7fffff || 0x80000000 <= b <= 0xff7fffff),
        Storage::F32.finite(b) ==> b % Storage::F32.sign_bit() == if b >= 0x80000000 {
            b - 0x80000000
        } else {
            b
        },
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.sign_bit() == 0x80000000 && pow2(Storage::F32.bits()) == 0x100000000)
        by (compute);
}

proof fn lemma_scale(k: int)
    ensures
        two(k) > 0real,
        two(k + 1) == 2real * two(k),
{
    if k >= 0 {
        lemma_pow2_pos(k as nat);
        lemma_pow2_unfold((k + 1) as nat);
    } else {
        // For k < 0, doubling cancels one factor in the denominator. At -1
        // the next scale is 2^0, defined by the nonnegative branch of two.
        let n = (-(k + 1)) as nat;
        lemma_pow2_pos(n);
        lemma_pow2_unfold((-k) as nat);
        let p = pow2(n) as real;
        assert(1real / (2real * p) > 0real && 1real / p == 2real * (1real / (2real * p)))
            by (nonlinear_arith)
            requires
                p > 0real,
        ;
        assert(pow2((-k) as nat) as real == 2real * p);
        assert(two(k) == 1real / (2real * p));
        if k == -1 {
            reveal(vstd::arithmetic::power::pow);
            assert(pow2(0) == 1) by (compute);
            assert(1real / 1real == 1real) by (nonlinear_arith);
        }
    }
}

spec fn magnitude(b: int) -> real {
    abs(Storage::F32.decode(b))
}

// e is the stored exponent field, not the unbiased exponent. In units of
// this gap the magnitude is an integer significand s: 0 <= s < 2^23 for
// field zero, 2^23 <= s < 2^24 for a normal. The normal lower bound gives
// the relative error estimate in lemma_cell_error.
spec fn spacing(e: int) -> real {
    two(
        if e == 0 {
            -126
        } else {
            e - 127
        },
    ) / 8388608real
}

proof fn lemma_significand(b: int)
    requires
        Storage::F32.finite(b),
    ensures
        (b >= 0x80000000 ==> Storage::F32.decode(b) <= 0real),
        (b < 0x80000000 ==> Storage::F32.decode(b) >= 0real),
        ({
            let m = b % 0x80000000;
            let e = m / 8388608;
            let s = m % 8388608 + if e == 0 {
                0int
            } else {
                8388608
            };
            &&& spacing(e) > 0real
            &&& magnitude(b) == s as real * spacing(e)
            &&& e != 0 ==> 8388608real * spacing(e) <= magnitude(b)
        }),
{
    lemma_layout(b);
    assert(pow2(Storage::F32.fraction_bits()) == 8388608) by {
        reveal(vstd::arithmetic::power::pow);
        assert(pow2(Storage::F32.fraction_bits()) == 8388608) by (compute);
    }
    let m = b % 0x80000000;
    let e = m / 8388608;
    let f = (m % 8388608) as real;
    let k = if e == 0 {
        -126
    } else {
        e - 127
    };
    lemma_scale(k);
    let scale = two(k);
    assert(Storage::F32.sign_bit() / (2 * pow2(Storage::F32.fraction_bits()) as int) == 128);
    let v = if e == 0 {
        f / 8388608real * scale
    } else {
        (1real + f / 8388608real) * scale
    };
    assert(Storage::F32.decode(b) == if b >= 0x80000000 {
        -v
    } else {
        v
    });
    assert(spacing(e) > 0real) by (nonlinear_arith)
        requires
            scale > 0real,
            spacing(e) == scale / 8388608real,
    ;
    assert(f / 8388608real * scale == f * spacing(e) && 0real <= f * spacing(e) && (1real + f
        / 8388608real) * scale == (8388608real + f) * spacing(e) && (8388608real + f) * spacing(e)
        >= 8388608real * spacing(e)) by (nonlinear_arith)
        requires
            f >= 0real,
            scale > 0real,
            spacing(e) == scale / 8388608real,
    ;
}

/// A normal binade spans magnitudes from 2^k up to but not including 2^(k+1).
/// The step out of a binade has the old spacing. The first normal binade
/// continues the subnormal grid without a change in spacing.
proof fn lemma_spacing(b: int)
    requires
        Storage::F32.finite(b),
        Storage::F32.finite(b + 1),
    ensures
        magnitude(b) < magnitude(b + 1),
        ({
            let gap = magnitude(b + 1) - magnitude(b);
            gap == two(-149) || 8388608real * gap <= magnitude(b)
        }),
{
    lemma_layout(b);
    lemma_layout(b + 1);
    lemma_significand(b);
    lemma_significand(b + 1);
    let m = b % 0x80000000;
    let e = m / 8388608;
    let f = m % 8388608;
    let s = f + if e == 0 {
        0int
    } else {
        8388608
    };
    assert((b + 1) % 0x80000000 == m + 1);
    // A carry resets the fraction. For two normal binades the new leading
    // one weighs 2^23 * 2 old steps, just one above the old 2^24 - 1.
    // At field 0 -> 1 it weighs 2^23 old steps instead, after 2^23 - 1.
    if f == 8388607 {
        assert((m + 1) % 8388608 == 0 && (m + 1) / 8388608 == e + 1);
        assert(magnitude(b + 1) == 8388608real * spacing(e + 1));
        if e == 0 {
            assert(magnitude(b) == 8388607real * spacing(e));
        } else {
            lemma_scale(e - 127);
            assert(spacing(e + 1) == 2real * spacing(e));
            assert(magnitude(b) == 16777215real * spacing(e));
        }
    } else {
        assert((m + 1) % 8388608 == f + 1 && (m + 1) / 8388608 == e);
        assert((s + 1) as real * spacing(e) == s as real * spacing(e) + spacing(e))
            by (nonlinear_arith);
        assert(magnitude(b + 1) == (s + 1) as real * spacing(e));
    }
    assert(magnitude(b + 1) == magnitude(b) + spacing(e));
    if e == 0 {
        reveal(vstd::arithmetic::power::pow);
        assert(spacing(0) == two(-149)) by (compute);
    }
}

// Same-sign finite codes form one contiguous interval. Induction on the
// code difference lifts strict growth across a single gap to any two points.
// Without the sign premise, the two zero words alone refute strict growth.
pub proof fn lemma_f32_magnitude_order(a: int, b: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        (a >= Storage::F32.sign_bit()) == (b >= Storage::F32.sign_bit()),
        a < b,
    ensures
        abs(Storage::F32.decode(a)) < abs(Storage::F32.decode(b)),
    decreases b - a,
{
    lemma_layout(a);
    lemma_layout(a + 1);
    lemma_layout(b);
    lemma_spacing(a);
    if a + 1 < b {
        lemma_f32_magnitude_order(a + 1, b);
    }
}

/// Real interpretation of a well-formed exact rational. The cell tests use
/// `SpecRat` operations, while `Storage::nearest_candidate` compares reals.
/// The following lemmas transfer signs, order and distances between the two;
/// positive denominators preserve the direction of each cross multiplication.
pub open spec fn rat_real(x: SpecRat) -> real {
    x.num as real / x.den as real
}

proof fn lemma_rat_abs(x: SpecRat)
    requires
        rat_wf(x),
    ensures
        rat_wf(rat_abs(x)),
        rat_real(rat_abs(x)) == abs(rat_real(x)),
        (x.num < 0) == (rat_real(x) < 0real),
        (x.num == 0) == (rat_real(x) == 0real),
{
    reveal(rat_abs);
    let n = x.num as real;
    let d = x.den as real;
    assert((-n) / d == -(n / d) && (n < 0real) == (n / d < 0real) && (n == 0real) == (n / d
        == 0real)) by (nonlinear_arith)
        requires
            d > 0real,
    ;
}

pub proof fn lemma_rat_compare(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_le(a, b) == (rat_real(a) <= rat_real(b)),
        rat_lt(a, b) == (rat_real(a) < rat_real(b)),
{
    reveal(rat_le);
    reveal(rat_lt);
    assert((a.num * b.den <= b.num * a.den) == (a.num as real / (a.den as real) <= b.num as real
        / b.den as real) && (a.num * b.den < b.num * a.den) == (a.num as real / (a.den as real)
        < b.num as real / b.den as real)) by (nonlinear_arith)
        requires
            a.den > 0,
            b.den > 0,
    ;
}

proof fn lemma_rat_sub(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_wf(rat_sub(a, b)),
        rat_real(rat_sub(a, b)) == rat_real(a) - rat_real(b),
{
    reveal(rat_sub);
    assert(a.den * b.den > 0 && (a.num * b.den - b.num * a.den) as real / (a.den * b.den) as real
        == a.num as real / a.den as real - b.num as real / b.den as real) by (nonlinear_arith)
        requires
            a.den > 0,
            b.den > 0,
    ;
}

spec fn distance(b: int, x: SpecRat) -> real {
    abs(Storage::F32.decode(b) - rat_real(x))
}

proof fn lemma_distance(b: int, x: SpecRat)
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

proof fn lemma_zero(negative: bool)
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
    lemma_max_finite(last);
    if b != last {
        lemma_f32_magnitude_order(b, last);
    }
}

/// In a normal binade half the spacing is at most 2^-24 times the
/// magnitude. Below it, the fixed subnormal spacing bounds the error.
/// The scale here is the exact magnitude, not the rounded one. The conclusion
/// is a disjunction: either a relative estimate or an absolute one suffices.
proof fn lemma_cell_error(b: int, x: SpecRat, negative_zero: bool)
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

pub proof fn lemma_rat_add(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_wf(rat_add(a, b)),
        rat_real(rat_add(a, b)) == rat_real(a) + rat_real(b),
{
    reveal(rat_add);
    assert(a.den * b.den > 0 && (a.num * b.den + b.num * a.den) as real / (a.den * b.den) as real
        == a.num as real / a.den as real + b.num as real / b.den as real) by (nonlinear_arith)
        requires
            a.den > 0,
            b.den > 0,
    ;
}

pub proof fn lemma_rat_mul(a: SpecRat, b: SpecRat)
    requires
        rat_wf(a),
        rat_wf(b),
    ensures
        rat_wf(rat_mul(a, b)),
        rat_real(rat_mul(a, b)) == rat_real(a) * rat_real(b),
{
    reveal(rat_mul);
    assert(a.den * b.den > 0 && (a.num * b.num) as real / (a.den * b.den) as real == (a.num as real
        / a.den as real) * (b.num as real / b.den as real)) by (nonlinear_arith)
        requires
            a.den > 0,
            b.den > 0,
    ;
}

/// The actual target's FMA enclosure contains the nearest-even cell result.
pub proof fn lemma_rn_cell_fma_bound(arch: TargetArch, b: int, x: SpecRat, negative_zero: bool)
    requires
        rat_wf(x),
        Storage::F32.castable(rat_real(x)),
        rn_cell(Storage::F32, b, x, negative_zero),
    ensures
        spec_hw_f32_round_axiom(
            binary_value(Storage::F32, b),
            x,
            spec_hw_profile(arch).f32_fma_rel,
            spec_hw_profile(arch).f32_subnormal_abs,
        ),
{
    let p = spec_hw_profile(arch);
    // Splitting on the target exposes the actual dyadics in each table.
    // Neither coefficient is a free proof parameter. Both terms are
    // nonnegative, so their sum covers either case of lemma_cell_error.
    let rel = dy_to_rat(p.f32_fma_rel);
    let sub = dy_to_rat(p.f32_subnormal_abs);
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    assert(rat_wf(rel) && rat_wf(sub) && rat_real(rel) == 1real / 16777216real && rat_real(sub)
        == two(-149) && two(-149) > 0real) by {
        reveal(dy_to_rat);
        reveal(dy_int_to_rat);
        reveal(vstd::arithmetic::power::pow);
        assert(pow2(24) == 16777216 && pow2(149) > 0 && two(-149) > 0real) by (compute);
    }
    lemma_cell_error(b, x, negative_zero);
    lemma_distance(b, x);
    lemma_binary_value(Storage::F32, b);
    lemma_rat_abs(x);
    lemma_rat_mul(rel, rat_abs(x));
    lemma_rat_add(rat_mul(rel, rat_abs(x)), sub);
    let bound = rat_add(rat_mul(rel, rat_abs(x)), sub);
    let m = abs(rat_real(x));
    let d = distance(b, x);
    assert(d <= rat_real(rel) * m + rat_real(sub)) by (nonlinear_arith)
        requires
            rat_real(rel) == 1real / 16777216real,
            rat_real(sub) > 0real,
            m >= 0real,
            16777216real * d <= m || d <= rat_real(sub),
    ;
    lemma_rat_compare(rat_abs(rat_sub(binary_value(Storage::F32, b), x)), bound);
}

/// Exact fused value before any rounding or overflow check.
pub open spec fn fma_exact(a: int, b: int, c: int) -> SpecRat {
    let t = Storage::F32;
    rat_add(rat_mul(binary_value(t, a), binary_value(t, b)), binary_value(t, c))
}

pub proof fn lemma_fma_exact(a: int, b: int, c: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.finite(c),
    ensures
        rat_wf(fma_exact(a, b, c)),
        rat_real(fma_exact(a, b, c)) == Storage::F32.decode(a) * Storage::F32.decode(b)
            + Storage::F32.decode(c),
{
    let t = Storage::F32;
    lemma_binary_value(t, a);
    lemma_binary_value(t, b);
    lemma_binary_value(t, c);
    lemma_rat_mul(binary_value(t, a), binary_value(t, b));
    lemma_rat_add(rat_mul(binary_value(t, a), binary_value(t, b)), binary_value(t, c));
}

/// Under the model's finite and castable guards the allowed set is inhabited
/// and has exactly one member, even when the exact result is zero.
pub proof fn lemma_fma_singleton(arch: TargetArch, a: int, b: int, c: int) -> (y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
        Storage::F32.finite(c),
        Storage::F32.castable(
            Storage::F32.decode(a) * Storage::F32.decode(b) + Storage::F32.decode(c),
        ),
    ensures
        fma_rn_f32(arch, a, b, c).allows(y),
        Storage::F32.finite(y),
        rn_cell(
            Storage::F32,
            y,
            fma_exact(a, b, c),
            ((a >= Storage::F32.sign_bit()) != (b >= Storage::F32.sign_bit())) && c
                >= Storage::F32.sign_bit(),
        ),
        forall|other: int| #[trigger] fma_rn_f32(arch, a, b, c).allows(other) ==> other == y,
{
    let t = Storage::F32;
    lemma_fma_exact(a, b, c);
    let x = fma_exact(a, b, c);
    let neg_zero = ((a >= t.sign_bit()) != (b >= t.sign_bit())) && c >= t.sign_bit();
    // Construct y before considering any other word. Cell membership
    // gives finiteness; the bound and 32-bit range discharge the remaining
    // filter conditions. Uniqueness alone would also hold for an empty set.
    let y = lemma_rn_cell_exists(x, neg_zero);
    lemma_rn_cell_fma_bound(arch, y, x, neg_zero);
    lemma_layout(y);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use ScalarResult::lemma_from_codes;

    assert(fma_rn_f32(arch, a, b, c).allows(y));
    assert forall|other: int| #[trigger] fma_rn_f32(arch, a, b, c).allows(other) implies other
        == y by {
        lemma_rn_cell_unique(y, other, x, neg_zero);
    }
    y
}

/// Any allowed output, compared with an arbitrary finite approximation of
/// the same fused value. The approximation need not have the result's sign.
pub proof fn lemma_fma_nearest(arch: TargetArch, a: int, b: int, c: int, y: int, candidate: int)
    requires
        fma_rn_f32(arch, a, b, c).allows(y),
        Storage::F32.finite(candidate),
    ensures
        Storage::F32.finite(y),
        ({
            let t = Storage::F32;
            let exact = t.decode(a) * t.decode(b) + t.decode(c);
            &&& t.castable(exact)
            &&& abs(t.decode(y) - exact) <= abs(t.decode(candidate) - exact)
            &&& abs(t.decode(y) - exact) == abs(t.decode(candidate) - exact) && candidate % 2 == 0
                ==> y % 2 == 0
        }),
{
    let t = Storage::F32;
    lemma_fma_exact(a, b, c);
    let neg_zero = ((a >= t.sign_bit()) != (b >= t.sign_bit())) && c >= t.sign_bit();
    lemma_rn_cell_nearest(y, candidate, fma_exact(a, b, c), neg_zero);
}

/// Adding half an ulp at one never overflows, even at the largest input.
/// The unmodified input is a finite candidate regardless of cancellation.
proof fn fma_half_ulp_at_one(arch: TargetArch, a: int) -> (y: int)
    requires
        Storage::F32.finite(a),
    ensures
        fma_rn_f32(arch, a, 0x3f800000, 0x33800000).allows(y),
        forall|r: int| #[trigger]
            fma_rn_f32(arch, a, 0x3f800000, 0x33800000).allows(r) ==> abs(
                Storage::F32.decode(r) - (Storage::F32.decode(a) + two(-24)),
            ) <= two(-24),
{
    let t = Storage::F32;
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x3f800000) && Storage::F32.finite(0x33800000)
        && Storage::F32.decode(0x3f800000) == 1real && Storage::F32.decode(0x33800000) == two(-24)
        && 0real < two(-24) < two(103) && two(104) == 2real * two(103)) by (compute);
    lemma_f32_range(a);
    assert(t.decode(a) * t.decode(0x3f800000) == t.decode(a)) by (nonlinear_arith)
        requires
            t.decode(0x3f800000) == 1real,
    ;
    let y = lemma_fma_singleton(arch, a, 0x3f800000, 0x33800000);
    // The candidate a is exactly 2^-24 from the shifted ideal. Nearest
    // cannot do worse; this is not a claim that every a has the spacing at one.
    lemma_fma_nearest(arch, a, 0x3f800000, 0x33800000, y, a);
    y
}

/// Midpoints at one and the subnormal/normal boundary, exact cancellation,
/// negative zero and the last half-spacing before overflow.
proof fn fma_boundaries(arch: TargetArch)
    ensures
        fma_rn_f32(arch, 0x3f800000, 0x3f800000, 0x33800000).allows(0x3f800000),
        !fma_rn_f32(arch, 0x3f800000, 0x3f800000, 0x33800000).allows(0x3f800001),
        fma_rn_f32(arch, 1, 0x3f000000, 0x007fffff).allows(0x00800000),
        !fma_rn_f32(arch, 1, 0x3f000000, 0x007fffff).allows(0x007fffff),
        fma_rn_f32(arch, 0x3f800000, 0x3f800000, 0xbf800000).allows(0),
        !fma_rn_f32(arch, 0x3f800000, 0x3f800000, 0xbf800000).allows(0x80000000),
        fma_rn_f32(arch, 0x80000000, 0x3f800000, 0x80000000).allows(0x80000000),
        !fma_rn_f32(arch, 0x80000000, 0x3f800000, 0x80000000).allows(0),
        fma_rn_f32(arch, 0x7f7fffff, 0x3f800000, 0x72800000).allows(0x7f7fffff),
        fma_rn_f32(arch, 0x7f7fffff, 0x3f800000, 0x73000000) is Exceptional,
        fma_rn_f32(arch, 0x7f800000, 0x3f800000, 0) is Unsupported,
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let t = Storage::F32;
        let one = 0x3f800000int;
        let tie = fma_exact(one, one, 0x33800000);
        let transition = fma_exact(1, 0x3f000000, 0x007fffff);
        let cancel = fma_exact(one, one, 0xbf800000);
        let neg = fma_exact(0x80000000, one, 0x80000000);
        let last = fma_exact(0x7f7fffff, one, 0x72800000);
        &&& t.sign_bit() == 0x80000000 && t.finite(one) && t.finite(0x33800000)
        &&& t.finite(1) && t.finite(0x3f000000) && t.finite(0x007fffff)
        &&& t.finite(0xbf800000) && t.finite(0x80000000)
        &&& t.finite(0x7f7fffff) && t.finite(0x72800000) && t.finite(0x73000000) && !t.finite(
            0x7f800000,
        )
        &&& t.castable(rat_real(tie)) && rn_cell(t, one, tie, false)
        &&& t.castable(rat_real(transition)) && rn_cell(t, 0x00800000, transition, false)
        &&& t.castable(rat_real(cancel)) && rn_cell(t, 0, cancel, false)
        &&& t.castable(rat_real(neg)) && rn_cell(t, 0x80000000, neg, true)
        &&& t.castable(rat_real(last)) && rn_cell(t, 0x7f7fffff, last, false)
        &&& !t.castable(rat_real(fma_exact(0x7f7fffff, one, 0x73000000)))
    }) by (compute);
    // Computation above checks the proposed cells without choosing a target.
    // For each case, the singleton theorem supplies an allowed word on arch;
    // uniqueness identifies that word with the concrete cell just checked.
    let one = 0x3f800000int;
    lemma_fma_exact(one, one, 0x33800000);
    let tie = lemma_fma_singleton(arch, one, one, 0x33800000);
    lemma_rn_cell_unique(tie, one, fma_exact(one, one, 0x33800000), false);
    lemma_fma_exact(1, 0x3f000000, 0x007fffff);
    let transition = lemma_fma_singleton(arch, 1, 0x3f000000, 0x007fffff);
    lemma_rn_cell_unique(transition, 0x00800000, fma_exact(1, 0x3f000000, 0x007fffff), false);
    lemma_fma_exact(one, one, 0xbf800000);
    let cancel = lemma_fma_singleton(arch, one, one, 0xbf800000);
    lemma_rn_cell_unique(cancel, 0, fma_exact(one, one, 0xbf800000), false);
    lemma_fma_exact(0x80000000, one, 0x80000000);
    let neg = lemma_fma_singleton(arch, 0x80000000, one, 0x80000000);
    lemma_rn_cell_unique(neg, 0x80000000, fma_exact(0x80000000, one, 0x80000000), true);
    lemma_fma_exact(0x7f7fffff, one, 0x72800000);
    let last = lemma_fma_singleton(arch, 0x7f7fffff, one, 0x72800000);
    lemma_rn_cell_unique(last, 0x7f7fffff, fma_exact(0x7f7fffff, one, 0x72800000), false);
}

/// The target's rational range includes both endpoints of the finite F32 grid.
proof fn lemma_f32_profile_range(arch: TargetArch, b: int)
    requires
        Storage::F32.finite(b),
    ensures
        spec_hw_f32_finite(spec_hw_profile(arch), binary_value(Storage::F32, b)),
{
    let limit = spec_hw_profile(arch).f32_max_finite;
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => {},
        TargetArch::Sm120 | TargetArch::Sm120a => {},
    }
    lemma_dy_to_rat_def(limit);
    assert(rat_real(dy_to_rat(limit)) == two(128) - two(104)) by {
        reveal(dy_int_to_rat);
        reveal(vstd::arithmetic::power::pow);
        assert(rat_real(dy_int_to_rat(16777215, 104)) == two(128) - two(104)) by (compute);
    }
    let x = binary_value(Storage::F32, b);
    lemma_f32_range(b);
    lemma_binary_value(Storage::F32, b);
    lemma_rat_abs(x);
    lemma_rat_compare(rat_abs(x), dy_to_rat(limit));
}

/// No rounding or castability premise is needed for `max.f32`. The real
/// maximum alone does not distinguish the two encodings of zero.
pub proof fn lemma_max_singleton(arch: TargetArch, a: int, b: int) -> (y: int)
    requires
        Storage::F32.finite(a),
        Storage::F32.finite(b),
    ensures
        max_f32(arch, a, b) == ScalarResult::Finite(set![y]),
        max_f32(arch, a, b).allows(y),
        forall|other: int| #[trigger] max_f32(arch, a, b).allows(other) ==> other == y,
        Storage::F32.finite(y),
        spec_hw_f32_finite(spec_hw_profile(arch), binary_value(Storage::F32, y)),
        y == a || y == b,
        Storage::F32.decode(y) == max(Storage::F32.decode(a), Storage::F32.decode(b)),
        a == 0x80000000 && b == 0 ==> y == 0,
        a == 0 && b == 0x80000000 ==> y == 0,
        a == 0x80000000 && b == 0x80000000 ==> y == 0x80000000,
{
    let t = Storage::F32;
    lemma_binary_value(t, a);
    lemma_binary_value(t, b);
    lemma_rat_compare(binary_value(t, a), binary_value(t, b));
    lemma_layout(a);
    lemma_zero(false);
    lemma_zero(true);
    let y = if t.decode(a) < t.decode(b) || (a == t.sign_bit() && b == 0) {
        b
    } else {
        a
    };
    // y is an operand, so it already lies on the finite grid. Relating the
    // grid endpoint to the profile constant rules out max_f32's failure branch.
    lemma_f32_profile_range(arch, y);
    y
}

pub proof fn lemma_max_nonfinite(arch: TargetArch, a: int, b: int)
    requires
        !Storage::F32.finite(a) || !Storage::F32.finite(b),
    ensures
        max_f32(arch, a, b) == ScalarResult::Unsupported,
{
}

proof fn max_boundaries(arch: TargetArch)
    ensures
        max_f32(arch, 0xff7fffff, 0x7f7fffff).allows(0x7f7fffff),
        !max_f32(arch, 0xff7fffff, 0x7f7fffff).allows(0xff7fffff),
        max_f32(arch, 0x80000001, 0x80000000).allows(0x80000000),
        !max_f32(arch, 0x80000001, 0x80000000).allows(0),
        max_f32(arch, 0x7f800000, 0) is Unsupported,
        max_f32(arch, 0, 0x7fc00000) is Unsupported,
{
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0xff7fffff) && t.finite(0x7f7fffff)
        &&& t.decode(0xff7fffff) < t.decode(0x7f7fffff)
        &&& t.finite(0x80000001) && t.finite(0x80000000)
        &&& t.decode(0x80000001) < t.decode(0x80000000)
        &&& !t.finite(0x7f800000) && !t.finite(0x7fc00000)
    }) by (compute);
    lemma_max_singleton(arch, 0xff7fffff, 0x7f7fffff);
    lemma_max_singleton(arch, 0x80000001, 0x80000000);
    lemma_max_nonfinite(arch, 0x7f800000, 0);
    lemma_max_nonfinite(arch, 0, 0x7fc00000);
}

} // verus!
