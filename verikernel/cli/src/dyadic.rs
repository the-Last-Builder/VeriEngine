//! Conversion between JSON binary64 values and exact core dyadics.

use verikernel_spec_model::CoreDy;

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

/// Inward bound for a nonnegative tolerance. Preserve exact shortest decimals and
/// subtract one binary64 ULP otherwise, so rounding to nearest cannot loosen the bound.
pub(crate) fn f64_to_dy_round_down(x: f64) -> Option<CoreDy> {
    if x < 0.0 {
        return None;
    }
    f64_to_dy_round_neg_inf(x)
}

/// Outward upper bound for a finite range endpoint interpreted as its shortest decimal.
pub(crate) fn f64_to_dy_round_up(x: f64) -> Option<CoreDy> {
    let d = f64_to_dy_exact(x)?;
    if shortest_decimal_dy(x) == Some(d) {
        Some(d)
    } else if x == f64::MAX {
        // The successor overflows binary64, but is representable as a finite dyadic.
        Some(CoreDy { m: 1, e: 1024 })
    } else {
        f64_to_dy_exact(x.next_up())
    }
}

/// Outward lower bound for a finite range endpoint interpreted as its shortest decimal.
pub(crate) fn f64_to_dy_round_neg_inf(x: f64) -> Option<CoreDy> {
    f64_to_dy_round_up(-x).map(|d| CoreDy { m: -d.m, e: d.e })
}

#[cfg(test)]
mod tests {
    use super::*;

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
