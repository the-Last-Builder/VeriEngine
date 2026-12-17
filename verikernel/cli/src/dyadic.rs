//! Conversion between JSON binary64 values and exact core dyadics.
//!
//! `verikernel_spec_model::CoreDy` is the exact dyadic `m * 2^e` with `m: i128` and `e: i64`.
//! Conversion decisions here are a human-audited trust boundary because they turn parsed JSON
//! numbers and Rust source `f64` literals into exact domain bounds, tolerances and ideal-real
//! constants; no proof checks the conversion itself. `math_frontend.rs` uses
//! `f64_to_dy_round_neg_inf`/`f64_to_dy_round_up` for manifest ranges
//! (`resolve_range`), `f64_to_dy_round_down` for nonnegative tolerances (`resolve_policy`), and
//! `f64_to_dy_exact` for Rust `f64` literals in source expressions.
//!
//! `serde_json` with `float_roundtrip` supplies a binary64 value, not the original JSON token.
//! Outward range bounds and inward nonnegative tolerances are relative to its shortest
//! round-trip decimal, not necessarily the authored number. For example, `0.99999999999999999`
//! parses as `1`, whose shortest decimal is also `1`, so the conversion preserves `1`.
//! Preservation requires the shortest decimal to equal the exact binary64 value after dyadic
//! normalization. Being dyadic is not enough: `1e23` is an integer, but its odd factor `5^23`
//! needs more than 53 bits. Rust source literals use the exact binary64 value without adjustment.
//! Both signed zeros normalize to canonical zero; nonfinite values yield `None`.

use verikernel_spec_model::CoreDy;

// Canonicalize a dyadic `m * 2^e` by moving every factor of two from `m` into `e`, leaving an odd
// nonzero mantissa. Zero (including signed zero decoded from binary64) always becomes
// `CoreDy { m: 0, e: 0 }`. Canonicalization makes structural equality (`CoreDy == CoreDy`) equal
// value equality, so comparing `shortest_decimal_dy(x)` with `f64_to_dy_exact(x)` below is
// independent of how the pair `(m, e)` was factored.
fn normalize(m: i128, e: i64) -> CoreDy {
    if m == 0 {
        return CoreDy { m: 0, e: 0 };
    }
    let shift = m.trailing_zeros();
    CoreDy {
        m: m >> shift,
        e: e + i64::from(shift),
    }
}

/// Decode a finite IEEE-754 binary64 exactly, including subnormals and either signed zero.
///
/// The bit pattern is interpreted as an exact rational, not as the shortest decimal that prints
/// it: `0.1_f64` decodes to `3602879701896397 * 2^-55` rather than `1/10`. The biased exponent
/// field is 1023-relative and the 52 fraction bits carry a `-52` scale (so normal values use
/// `(1 << 52 | fraction) * 2^(exp - 1075)`); when `exp == 0` the implicit leading bit is zero and
/// `exp.max(1)` gives the subnormal quantum `2^-1074`. The sign bit negates the significand, so
/// both signed zeros collapse to `{m: 0, e: 0}` via `normalize`. NaN and infinities return `None`.
pub(crate) fn f64_to_dy_exact(x: f64) -> Option<CoreDy> {
    if !x.is_finite() {
        return None;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i64;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    let significand = if exp == 0 {
        fraction
    } else {
        (1 << 52) | fraction
    };
    let m = i128::from(significand);
    Some(normalize(
        if x.is_sign_negative() { -m } else { m },
        exp.max(1) - 1023 - 52,
    ))
}

// The decimal coefficient times 10^power is dyadic exactly when all denominator fives cancel.
// `format!("{x:e}")` is Rust's shortest round-trip scientific decimal for `x` (for example
// `0.125` prints as `1.25e-1` and `0.1` as `1e-1`). Writing the digits as
// `coefficient * 10^power`: for `power >= 0`, `10^power = 5^power * 2^power`, so the dyadic is
// `(coefficient * 5^power) * 2^power`; for `power < 0`, `10^power = 1 / (5^-power * 2^-power)`,
// so it is dyadic only if `5^-power` divides `coefficient`, giving
// `(coefficient / 5^-power) * 2^power`. Overflow in the power of five or product also returns
// `None`. Only a normalized match with `f64_to_dy_exact(x)` avoids a directional adjustment.
fn shortest_decimal_dy(x: f64) -> Option<CoreDy> {
    let text = format!("{x:e}");
    let (digits, exponent) = text.split_once('e')?;
    let places = digits.split_once('.').map_or(0, |(_, frac)| frac.len());
    let power = exponent.parse::<i32>().ok()? - places as i32;
    let coefficient = digits.replace('.', "").parse::<i128>().ok()?;
    let fives = 5_i128.checked_pow(power.unsigned_abs())?;
    let mantissa = if power >= 0 {
        coefficient.checked_mul(fives)?
    } else if coefficient % fives == 0 {
        coefficient / fives
    } else {
        return None;
    };
    Some(normalize(mantissa, i64::from(power)))
}

/// Inward bound for a nonnegative tolerance interpreted as its shortest round-trip decimal.
///
/// Preserve the value on exact equality, mapping both signed zeros to canonical zero.
/// Otherwise the decimal rounds back to `x`, so `x.next_down()` lies below it even if `x`
/// rounded up. For the smallest positive subnormal this gives zero. Negative or nonfinite
/// tolerances return `None`.
pub(crate) fn f64_to_dy_round_down(x: f64) -> Option<CoreDy> {
    if x < 0.0 {
        return None;
    }
    f64_to_dy_round_neg_inf(x)
}

/// Outward upper bound for a finite range endpoint interpreted as its shortest decimal.
///
/// Preserve `d`, the normalized exact dyadic for `x`, only if `shortest_decimal_dy(x)` is
/// `Some(d)`. Otherwise `x.next_up()` bounds the round-trip decimal from above, even for
/// negative `x`. At `f64::MAX` this would give infinity; `2^1024` is a finite dyadic bound
/// above every decimal that rounds to `f64::MAX`. Nonfinite inputs return `None`.
pub(crate) fn f64_to_dy_round_up(x: f64) -> Option<CoreDy> {
    let d = f64_to_dy_exact(x)?;
    if shortest_decimal_dy(x) == Some(d) {
        Some(d)
    } else if x == f64::MAX {
        // Use a finite upper bound outside the binary64 range.
        Some(CoreDy { m: 1, e: 1024 })
    } else {
        f64_to_dy_exact(x.next_up())
    }
}

/// Outward lower bound for a finite range endpoint interpreted as its shortest decimal.
///
/// Defined by symmetry as `-round_up(-x)`: negating reverses real ordering, so rounding `-x`
/// toward positive infinity and then negating yields the lower bound for `x`. This handles
/// positive and negative endpoints uniformly and reuses the `f64::MAX` special case to turn
/// `f64::MIN` into the finite lower bound `-2^1024` (`f64::MIN.next_down()` would be `-inf`).
/// Nonfinite inputs return `None`.
pub(crate) fn f64_to_dy_round_neg_inf(x: f64) -> Option<CoreDy> {
    f64_to_dy_round_up(-x).map(|d| CoreDy { m: -d.m, e: d.e })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Pin exact bit decoding on boundary encodings: both signed zeros, normal and subnormal
    // significands, largest finite, and every nonfinite class returning None from all entry points.
    #[test]
    fn f64_to_dy_exact_preserves_all_binary64_significand_bits() {
        for (x, m, e) in [
            (0.0, 0, 0),
            (-0.0, 0, 0),
            (-1.5, -3, -1),
            (1.0 + f64::EPSILON, (1 << 52) + 1, -52),
            (f64::from_bits(1), 1, -1074),
            (-f64::from_bits((1 << 52) - 1), 1 - (1 << 52), -1074),
            (f64::MIN_POSITIVE, 1, -1022),
            (f64::MAX, (1 << 53) - 1, 971),
        ] {
            let d = CoreDy { m, e };
            assert_eq!(f64_to_dy_exact(x), Some(d));
        }
        for x in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            assert_eq!(f64_to_dy_exact(x), None);
            assert_eq!(f64_to_dy_round_down(x), None);
            assert_eq!(f64_to_dy_round_up(x), None);
            assert_eq!(f64_to_dy_round_neg_inf(x), None);
        }
    }

    // Each value in the first group equals its shortest decimal. For the mismatches in the
    // second group, check adjacent binary64 bounds, including the step down to zero. At the
    // finite extremes check the outward bounds ±2^1024.
    #[test]
    fn f64_to_dy_directed_bounds_distinguish_exact_decimals_and_rounded_literals() {
        for x in [0.0, -0.0, 0.125, 0.5, 1.0, 42.75, 1.0e20] {
            assert_eq!(f64_to_dy_round_down(x), f64_to_dy_exact(x));
            for endpoint in [x, -x] {
                assert_eq!(f64_to_dy_round_up(endpoint), f64_to_dy_exact(endpoint));
                assert_eq!(f64_to_dy_round_neg_inf(endpoint), f64_to_dy_exact(endpoint));
            }
        }
        for literal in ["0.1", "0.3", "1e-6", "1.0000000000000002", "5e-324"] {
            let x: f64 = serde_json::from_str(literal).expect("finite decimal literal");
            assert_eq!(f64_to_dy_round_down(x), f64_to_dy_exact(x.next_down()));
            assert_eq!(f64_to_dy_round_down(-x), None);
            for endpoint in [x, -x] {
                assert_eq!(
                    f64_to_dy_round_up(endpoint),
                    f64_to_dy_exact(endpoint.next_up())
                );
                assert_eq!(
                    f64_to_dy_round_neg_inf(endpoint),
                    f64_to_dy_exact(endpoint.next_down())
                );
            }
        }
        assert_eq!(f64_to_dy_round_down(-0.5), None);
        assert_eq!(f64_to_dy_round_up(f64::MAX), Some(CoreDy { m: 1, e: 1024 }));
        assert_eq!(
            f64_to_dy_round_neg_inf(f64::MIN),
            Some(CoreDy { m: -1, e: 1024 })
        );
    }
}
