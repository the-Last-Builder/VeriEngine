//! Proof laws for IEEE-754 F32 bit-layout, spacing, and exact rational arithmetic.
use verimath_model::number::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::Storage;
use verimath_model::rounding::*;
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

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
    reveal(magnitude);
    reveal(spacing);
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
pub(super) proof fn lemma_spacing(b: int)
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
            reveal(spacing);
            assert(magnitude(b) == 8388607real * spacing(e));
        } else {
            reveal(spacing);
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
        reveal(spacing);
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
    reveal(magnitude);
    lemma_layout(a);
    lemma_layout(a + 1);
    lemma_layout(b);
    lemma_spacing(a);
    if a + 1 < b {
        lemma_f32_magnitude_order(a + 1, b);
    }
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
