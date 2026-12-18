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

pub proof fn lemma_binary_value(t: Storage, bits: int)
    requires
        t == Storage::F32 || t == Storage::Bf16,
        t.finite(bits),
    ensures
        rat_wf(binary_value(t, bits)),
        binary_value(t, bits).num as real / binary_value(t, bits).den as real == t.decode(bits),
{
    reveal(vstd::arithmetic::power::pow);
    reveal(rat_mul);
    reveal(dy_int_to_rat);
    lemma_pow2_pos(t.fraction_bits());
    let unit = pow2(t.fraction_bits()) as int;
    assert(Storage::F32.sign_bit() / (2 * pow2(Storage::F32.fraction_bits()) as int) == 128)
        by (compute);
    assert(Storage::Bf16.sign_bit() / (2 * pow2(Storage::Bf16.fraction_bits()) as int) == 128)
        by (compute);
    assert(t.sign_bit() / (2 * unit) == 128);
    assert(unit > 0);
    let e = (bits % t.sign_bit()) / unit;
    let k = if e == 0 {
        -126
    } else {
        e - 127
    };
    if k < 0 {
        lemma_pow2_pos((-k) as nat);
    }
    let frac = (bits % t.sign_bit()) % unit;
    let sig = frac + if e == 0 {
        0
    } else {
        unit
    };
    let r = binary_value(t, bits);
    // Negative k contributes a power of two to the denominator. Its positivity
    // and unit > 0 justify interpreting the product as a quotient of reals.
    let scale = dy_int_to_rat(1, k);
    assert(scale.num as real / scale.den as real == two(k)) by {
        if k >= 0 {
            assert(scale.num == pow2(k as nat) && scale.den == 1);
            assert(scale.num as real / 1real == scale.num as real) by (nonlinear_arith);
        } else {
            assert(scale.num == 1 && scale.den == pow2((-k) as nat));
        }
    }
    let s = if bits >= t.sign_bit() {
        -sig
    } else {
        sig
    };
    let f = frac as real / unit as real;
    let a = if e == 0 {
        f
    } else {
        1real + f
    };
    let b = two(k);
    let negative = bits >= t.sign_bit();
    assert(t.decode(bits) == if negative {
        -(a * b)
    } else {
        a * b
    });
    assert(r.den > 0 && r.num as real / r.den as real == if negative {
        -(a * b)
    } else {
        a * b
    }) by (nonlinear_arith)
        requires
            unit > 0,
            scale.den > 0,
            r.num == s * scale.num,
            r.den == unit * scale.den,
            b == scale.num as real / scale.den as real,
            s == if negative {
                -sig
            } else {
                sig
            },
            sig == frac + if e == 0 {
                0
            } else {
                unit
            },
            f == frac as real / unit as real,
            a == if e == 0 {
                f
            } else {
                1real + f
            },
    ;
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

// Codes are mathematical integers. The two finite intervals exclude the
// all-ones exponent and out-of-width values; b + 1 never wraps to code zero.
pub proof fn lemma_layout(b: int)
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

pub proof fn lemma_scale(k: int)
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

pub closed spec fn magnitude(b: int) -> real {
    abs(Storage::F32.decode(b))
}

// e is the stored exponent field, not the unbiased exponent. In units of
// this gap the magnitude is an integer significand s: 0 <= s < 2^23 for
// field zero, 2^23 <= s < 2^24 for a normal. The normal lower bound gives
// the relative error estimate in lemma_cell_error.
pub closed spec fn spacing(e: int) -> real {
    two(
        if e == 0 {
            -126
        } else {
            e - 127
        },
    ) / 8388608real
}

pub proof fn lemma_significand(b: int)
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

pub proof fn lemma_rat_abs(x: SpecRat)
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

pub proof fn lemma_rat_sub(a: SpecRat, b: SpecRat)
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

pub open spec fn distance(b: int, x: SpecRat) -> real {
    abs(Storage::F32.decode(b) - rat_real(x))
}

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

} // verus!
