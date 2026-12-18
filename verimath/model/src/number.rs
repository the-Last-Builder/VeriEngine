//! Exact integer-polynomial rationals (`SpecRat`) and dyadic numbers (`CoreDy`).
//!
//! `CoreDy` stores a finite pair of machine integers. `dy_to_rat` interprets it in
//! unbounded Verus `int` and `nat` arithmetic; `opspec::value::real_dy` embeds the
//! fraction in the reals. No intermediate floating-point rounding is implied. The
//! same definitions are available to hardware profiles, PTX semantics and proofs.
use vstd::arithmetic::power2::*;
use vstd::prelude::*;

verus! {

/// Exact mathematical rational `num / den` (`den > 0`), encoded purely in integer arithmetic.
#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost struct SpecRat {
    pub num: int,
    pub den: nat,
}

// `nat` includes zero. Check this invariant before reading the cross products
// below as rational comparisons: a denominator of zero would make even 0/0
// compare equal to every fraction. No reduction to lowest terms is required.
pub open spec fn rat_wf(r: SpecRat) -> bool {
    r.den > 0
}

pub open spec fn rat_zero() -> SpecRat {
    SpecRat { num: 0, den: 1nat }
}

pub open spec fn rat_one() -> SpecRat {
    SpecRat { num: 1, den: 1nat }
}

pub open spec fn rat_from_int(n: int) -> SpecRat {
    SpecRat { num: n, den: 1nat }
}

// For example, 1/2 and 2/4 have different fields but satisfy `rat_eq`.
// Positive denominators also let `rat_le` and `rat_lt` clear both denominators
// without reversing the inequality.
#[verifier::opaque]
pub open spec fn rat_eq(a: SpecRat, b: SpecRat) -> bool {
    a.num * (b.den as int) == b.num * (a.den as int)
}

#[verifier::opaque]
pub open spec fn rat_le(a: SpecRat, b: SpecRat) -> bool {
    a.num * (b.den as int) <= b.num * (a.den as int)
}

#[verifier::opaque]
pub open spec fn rat_lt(a: SpecRat, b: SpecRat) -> bool {
    a.num * (b.den as int) < b.num * (a.den as int)
}

#[verifier::opaque]
pub open spec fn rat_neg(a: SpecRat) -> SpecRat {
    SpecRat { num: -a.num, den: a.den }
}

#[verifier::opaque]
pub open spec fn rat_abs(a: SpecRat) -> SpecRat {
    SpecRat {
        num: if a.num >= 0 {
            a.num
        } else {
            -a.num
        },
        den: a.den,
    }
}

#[verifier::opaque]
pub open spec fn rat_add(a: SpecRat, b: SpecRat) -> SpecRat {
    SpecRat { num: a.num * (b.den as int) + b.num * (a.den as int), den: a.den * b.den }
}

#[verifier::opaque]
pub open spec fn rat_sub(a: SpecRat, b: SpecRat) -> SpecRat {
    SpecRat { num: a.num * (b.den as int) - b.num * (a.den as int), den: a.den * b.den }
}

#[verifier::opaque]
pub open spec fn rat_mul(a: SpecRat, b: SpecRat) -> SpecRat {
    SpecRat { num: a.num * b.num, den: a.den * b.den }
}

/// Exact rational division for well-formed operands and a nonzero divisor.
/// Move a negative divisor's sign into the numerator to keep the denominator
/// positive. The zero case makes this function total; its result is not a
/// mathematical quotient. Expression division rejects zero in `eval_binary`.
pub open spec fn rat_div(a: SpecRat, b: SpecRat) -> SpecRat {
    if b.num > 0 {
        SpecRat { num: a.num * (b.den as int), den: a.den * (b.num as nat) }
    } else if b.num < 0 {
        SpecRat { num: -a.num * (b.den as int), den: a.den * ((-b.num) as nat) }
    } else {
        rat_zero()
    }
}

pub open spec fn rat_max(a: SpecRat, b: SpecRat) -> SpecRat {
    if rat_le(a, b) {
        b
    } else {
        a
    }
}

pub open spec fn rat_min(a: SpecRat, b: SpecRat) -> SpecRat {
    if rat_le(a, b) {
        a
    } else {
        b
    }
}

/// Retained significand precision for outward-rounded dyadic bounds.
pub const CORE_DY_MAX_MANTISSA_BITS: u32 = 96;

/// Safe positive exponent ceiling (`2^(10^9) >> f64::MAX`).
pub const CORE_DY_MAX_EXP: i64 = 1_000_000_000;

/// Safe negative exponent floor (`2^(-10^9) << f64::MIN_POSITIVE`).
pub const CORE_DY_MIN_EXP: i64 = -1_000_000_000;

// The constants above describe bounds for rounding, not restrictions enforced
// by this type or by `dy_to_rat`. For example, (3, -2) and (6, -3) both
// denote 3/4 despite unequal fields.
/// Exact dyadic rational `m * 2^e`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CoreDy {
    pub m: i128,
    pub e: i64,
}

// `scalar_input_ok` and `input_bits_value_ok` compare decoded values, not
// storage codes. The interval [0, 0] admits both signs of floating-point zero.
/// Closed dyadic input value range `[lo, hi]`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CoreValueRange {
    pub lo: CoreDy,
    pub hi: CoreDy,
}

#[verifier::opaque]
pub open spec fn dy_int_to_rat(m: int, e: int) -> SpecRat {
    if e >= 0 {
        SpecRat { num: m * (pow2(e as nat) as int), den: 1nat }
    } else {
        SpecRat { num: m, den: pow2((-e) as nat) }
    }
}

#[verifier::opaque]
pub open spec fn dy_to_rat(d: CoreDy) -> SpecRat {
    dy_int_to_rat(d.m as int, d.e as int)
}

// `opaque` keeps nonlinear products out of automatic unfolding. `reveal`
// exposes each definition locally; the postconditions let callers use these
// particular equations without unfolding every rational in their proof.
pub proof fn lemma_rat_defs(a: SpecRat, b: SpecRat)
    ensures
        rat_eq(a, b) == (a.num * (b.den as int) == b.num * (a.den as int)),
        rat_le(a, b) == (a.num * (b.den as int) <= b.num * (a.den as int)),
        rat_lt(a, b) == (a.num * (b.den as int) < b.num * (a.den as int)),
        rat_neg(a) == (SpecRat { num: -a.num, den: a.den }),
        rat_abs(a) == (SpecRat {
            num: if a.num >= 0 {
                a.num
            } else {
                -a.num
            },
            den: a.den,
        }),
        rat_add(a, b) == (SpecRat {
            num: a.num * (b.den as int) + b.num * (a.den as int),
            den: a.den * b.den,
        }),
        rat_sub(a, b) == (SpecRat {
            num: a.num * (b.den as int) - b.num * (a.den as int),
            den: a.den * b.den,
        }),
        rat_mul(a, b) == (SpecRat { num: a.num * b.num, den: a.den * b.den }),
{
    reveal(rat_eq);
    reveal(rat_le);
    reveal(rat_lt);
    reveal(rat_neg);
    reveal(rat_abs);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_mul);
}

// Only negative exponents need a denominator proof: the other branch uses
// one. `lemma_pow2_pos` rules out zero regardless of the significand.
pub proof fn lemma_dy_to_rat_def(d: CoreDy)
    ensures
        dy_to_rat(d) == dy_int_to_rat(d.m as int, d.e as int),
        dy_int_to_rat(d.m as int, d.e as int) == if d.e >= 0 {
            SpecRat { num: (d.m as int) * (pow2(d.e as nat) as int), den: 1nat }
        } else {
            SpecRat { num: d.m as int, den: pow2((-d.e) as nat) }
        },
        rat_wf(dy_to_rat(d)),
{
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    if d.e < 0 {
        lemma_pow2_pos((-d.e) as nat);
    }
}

pub proof fn lemma_dy_int_to_rat_def(m: int, e: int)
    ensures
        dy_int_to_rat(m, e) == if e >= 0 {
            SpecRat { num: m * (pow2(e as nat) as int), den: 1nat }
        } else {
            SpecRat { num: m, den: pow2((-e) as nat) }
        },
        rat_wf(dy_int_to_rat(m, e)),
{
    reveal(dy_int_to_rat);
    if e < 0 {
        lemma_pow2_pos((-e) as nat);
    }
}

/// Outward-rounded pointwise dual-scale affine + worst-case error envelope over `CoreDy`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CoreErrorEnvelope {
    pub ideal_lo: CoreDy,
    pub ideal_hi: CoreDy,
    pub mag_lo: CoreDy,
    pub mag_hi: CoreDy,
    pub exact_rel: CoreDy,
    pub exact_abs: CoreDy,
    pub mag_rel: CoreDy,
    pub mag_abs: CoreDy,
    pub max_abs_err: CoreDy,
}

/// Structural well-formedness of a `CoreErrorEnvelope`. The sign of the
/// significand suffices for nonnegativity since every power of two is positive.
/// Ordered endpoints and nonnegative budgets alone say nothing about a run.
pub open spec fn env_wf(e: CoreErrorEnvelope) -> bool {
    rat_le(dy_to_rat(e.ideal_lo), dy_to_rat(e.ideal_hi)) && e.mag_lo.m >= 0 && rat_le(
        dy_to_rat(e.mag_lo),
        dy_to_rat(e.mag_hi),
    ) && e.exact_rel.m >= 0 && e.exact_abs.m >= 0 && e.mag_rel.m >= 0 && e.mag_abs.m >= 0
        && e.max_abs_err.m >= 0
}

/// For one observed value `h`, enclose the ideal `x_star` and a magnitude
/// `m_star` at least as large as its absolute value. The same absolute error
/// must meet all three bounds: a fixed cap and two affine bounds, one per
/// scale. At cancellation (`x_star` zero but `m_star` positive), the exact
/// scale contributes no relative allowance. This predicate does not assert
/// that any particular algorithm produces such an envelope.
pub open spec fn env_sound(
    e: CoreErrorEnvelope,
    h: SpecRat,
    x_star: SpecRat,
    m_star: SpecRat,
) -> bool {
    rat_wf(h) && rat_wf(x_star) && rat_wf(m_star) && rat_le(dy_to_rat(e.ideal_lo), x_star)
        && rat_le(x_star, dy_to_rat(e.ideal_hi)) && rat_le(dy_to_rat(e.mag_lo), m_star) && rat_le(
        m_star,
        dy_to_rat(e.mag_hi),
    ) && rat_le(rat_abs(x_star), m_star) && rat_le(
        rat_abs(rat_sub(h, x_star)),
        dy_to_rat(e.max_abs_err),
    ) && rat_le(
        rat_abs(rat_sub(h, x_star)),
        rat_add(rat_mul(dy_to_rat(e.exact_rel), rat_abs(x_star)), dy_to_rat(e.exact_abs)),
    ) && rat_le(
        rat_abs(rat_sub(h, x_star)),
        rat_add(rat_mul(dy_to_rat(e.mag_rel), m_star), dy_to_rat(e.mag_abs)),
    )
}

} // verus!
