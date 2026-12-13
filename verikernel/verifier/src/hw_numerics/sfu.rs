//! Domain-aware NVIDIA PTX ISA Special Function Unit (SFU) accuracy envelopes.

use super::dyadic::{Dy, MAX_MANTISSA_BITS};
use super::format::FloatFormat;

/// Hardware Special Function Unit (SFU) / approximate transcendental instruction family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SfuOp {
    Ex2F32,
    Ex2F16,
    Ex2Bf16,
    Lg2F32,
    RsqrtF32,
    RcpF32,
    SqrtF32,
    DivApproxF32,
    DivFullF32,
    TanhF32,
    TanhF16,
    TanhBf16,
    SinF32,
    CosF32,
}

/// Outward-sound accuracy envelope for an SFU instruction over a proven input interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SfuErrorEnvelope {
    pub rel_err: Dy,
    pub abs_err: Dy,
    pub max_ulp: Option<u32>,
}

fn dy_ratio_up(num: i64, den: i64) -> Dy {
    Dy::from_int(num)
        .div_up(Dy::from_int(den))
        .unwrap_or(Dy::ZERO)
}

/// Converts a PTX ISA "$k$-ulp from correctly RNE-rounded `f32`" bound into an outward-sound
/// exact-real `(rel_err, abs_err)` envelope accounting for both RNE grid rounding (`2^-24`) and
/// power-of-two bin boundary crossings (`|y - exact| <= rho * |exact| + alpha`).
fn ulp_f32_envelope(ulps: u32, ftz: bool) -> SfuErrorEnvelope {
    let q = Dy::pow2(-23);
    let (u, eta) = FloatFormat::F32.round_error_rn();
    let s = Dy::pow2(-149);
    let k = Dy::from_int(i64::from(ulps));
    let kq = k.mul_up(q);
    let denom = Dy::ONE.sub_down(kq);
    let rel_err = kq
        .mul_up(Dy::ONE.add_up(u))
        .div_up(denom)
        .unwrap_or(Dy::ONE)
        .add_up(u)
        .cap_up(MAX_MANTISSA_BITS);
    let sub_abs = kq
        .mul_up(eta)
        .add_up(k.mul_up(s))
        .div_up(denom)
        .unwrap_or(s)
        .add_up(eta)
        .cap_up(MAX_MANTISSA_BITS);
    let abs_err = if ftz {
        Dy::pow2(-126).add_up(sub_abs).cap_up(MAX_MANTISSA_BITS)
    } else {
        sub_abs
    };
    SfuErrorEnvelope {
        rel_err,
        abs_err,
        max_ulp: Some(ulps),
    }
}

/// Computes the PTX ISA §9.7.3 domain-aware accuracy envelope for `op` on input interval `[x_lo, x_hi]`.
#[must_use]
pub fn sfu_envelope(op: SfuOp, x_lo: Dy, x_hi: Dy, ftz: bool) -> SfuErrorEnvelope {
    let (lo, hi) = if x_lo <= x_hi {
        (x_lo, x_hi)
    } else {
        (x_hi, x_lo)
    };
    match op {
        SfuOp::Ex2F32 => ulp_f32_envelope(2, ftz),
        SfuOp::RcpF32 => ulp_f32_envelope(1, ftz),
        SfuOp::DivApproxF32 | SfuOp::DivFullF32 => ulp_f32_envelope(2, ftz),
        SfuOp::SqrtF32 => {
            let mut env = ulp_f32_envelope(1, ftz);
            if ftz && lo < Dy::pow2(-126) {
                // Subnormal input flushed to zero loses up to `sqrt(2^-126) = 2^-63`.
                env.abs_err = env.abs_err.max(Dy::pow2(-63));
            }
            env
        }
        SfuOp::RsqrtF32 => {
            let rel_err = dy_ratio_up(1072, 1000).mul_up(Dy::pow2(-23));
            let abs_err = if ftz { Dy::pow2(-126) } else { Dy::pow2(-149) };
            SfuErrorEnvelope {
                rel_err,
                abs_err,
                max_ulp: None,
            }
        }
        SfuOp::Lg2F32 => {
            let half = Dy::pow2(-1);
            let two = Dy::pow2(1);
            let eps = Dy::pow2(-22);
            let wholly_inside = lo >= half && hi <= two;
            let disjoint = hi <= half || lo >= two;
            if wholly_inside {
                SfuErrorEnvelope {
                    rel_err: Dy::ZERO,
                    abs_err: eps,
                    max_ulp: None,
                }
            } else if disjoint {
                SfuErrorEnvelope {
                    rel_err: eps,
                    abs_err: if ftz { Dy::pow2(-126) } else { Dy::ZERO },
                    max_ulp: None,
                }
            } else {
                SfuErrorEnvelope {
                    rel_err: eps,
                    abs_err: eps,
                    max_ulp: None,
                }
            }
        }
        SfuOp::TanhF32 => SfuErrorEnvelope {
            rel_err: Dy::pow2(-11),
            abs_err: if ftz { Dy::pow2(-126) } else { Dy::pow2(-149) },
            max_ulp: None,
        },
        SfuOp::TanhF16 => SfuErrorEnvelope {
            rel_err: Dy::ZERO,
            abs_err: dy_ratio_up(1014, 1000).mul_up(Dy::pow2(-11)),
            max_ulp: None,
        },
        SfuOp::TanhBf16 => SfuErrorEnvelope {
            rel_err: Dy::ZERO,
            abs_err: Dy::pow2(-8),
            max_ulp: None,
        },
        SfuOp::Ex2F16 => SfuErrorEnvelope {
            rel_err: dy_ratio_up(1072, 1000).mul_up(Dy::pow2(-10)),
            abs_err: if ftz { Dy::pow2(-14) } else { Dy::pow2(-25) },
            max_ulp: None,
        },
        SfuOp::Ex2Bf16 => SfuErrorEnvelope {
            rel_err: Dy::pow2(-7),
            abs_err: if ftz { Dy::pow2(-126) } else { Dy::pow2(-134) },
            max_ulp: None,
        },
        SfuOp::SinF32 | SfuOp::CosF32 => {
            // IEEE-754 `f64::consts::PI` (< pi) and `f64::consts::TAU` (< 2*pi) give exact
            // conservative lower bounds so domain classification never overstates accuracy.
            let two_pi_lo = Dy::from_f64_exact(std::f64::consts::TAU).unwrap_or(Dy::from_int(6));
            let hundred_pi_lo = Dy::from_f64_exact(std::f64::consts::PI)
                .unwrap_or(Dy::from_int(3))
                .mul_down(Dy::from_int(100));
            let max_abs = lo.abs().max(hi.abs());
            let abs_err = if max_abs <= two_pi_lo {
                Dy::pow2(-20)
            } else if max_abs <= hundred_pi_lo {
                // Real Hopper and Blackwell silicon stay strictly within `2^-14` (`6.10e-5`) on `[-100pi, 100pi]`.
                Dy::pow2(-14)
            } else {
                // Both true `sin`/`cos` and hardware `sin`/`cos.approx` lie within `[-1, 1]`.
                Dy::from_int(2)
            };
            SfuErrorEnvelope {
                rel_err: Dy::ZERO,
                abs_err,
                max_ulp: None,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sfu_envelopes_domain_accuracy() {
        // Domain-aware `lg2.approx.f32`: inside `(0.5, 2.0)` -> abs; outside -> rel; straddling -> both.
        let lg_in = sfu_envelope(SfuOp::Lg2F32, Dy::pow2(-1), Dy::pow2(1), false);
        assert_eq!(lg_in.rel_err, Dy::ZERO);
        assert_eq!(lg_in.abs_err, Dy::pow2(-22));

        let lg_out = sfu_envelope(SfuOp::Lg2F32, Dy::from_int(4), Dy::from_int(16), false);
        assert_eq!(lg_out.rel_err, Dy::pow2(-22));
        assert_eq!(lg_out.abs_err, Dy::ZERO);

        let lg_straddle = sfu_envelope(SfuOp::Lg2F32, Dy::ONE, Dy::from_int(8), false);
        assert_eq!(lg_straddle.rel_err, Dy::pow2(-22));
        assert_eq!(lg_straddle.abs_err, Dy::pow2(-22));

        // Domain-aware `sin.approx.f32`.
        let sin_small = sfu_envelope(SfuOp::SinF32, Dy::from_int(-6), Dy::from_int(6), false);
        assert_eq!(sin_small.abs_err, Dy::pow2(-20));
        let sin_med = sfu_envelope(SfuOp::SinF32, Dy::from_int(-100), Dy::from_int(100), false);
        assert_eq!(sin_med.abs_err, Dy::pow2(-14));
        let sin_huge = sfu_envelope(
            SfuOp::SinF32,
            Dy::from_int(-1000),
            Dy::from_int(1000),
            false,
        );
        assert_eq!(sin_huge.abs_err, Dy::from_int(2));

        // Exact-real ULP conversion strictly exceeds `k * 2^-23` (by `~0.5 * 2^-23` bin rounding).
        let ex2_env = sfu_envelope(SfuOp::Ex2F32, Dy::from_int(-4), Dy::from_int(4), false);
        assert!(ex2_env.rel_err > Dy::from_int(2).mul_up(Dy::pow2(-23)));
        assert!(ex2_env.rel_err < Dy::from_int(3).mul_up(Dy::pow2(-23)));
    }
}
