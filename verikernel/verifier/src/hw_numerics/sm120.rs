//! NVIDIA Blackwell (`sm_120`/`sm_120a`) Tensor Core BFMA configurations, per-step MMA
//! error bounds, and domain-aware SFU accuracy envelopes.

use super::dyadic::{Dy, MAX_MANTISSA_BITS};
use super::format::FloatFormat;
use verikernel_core::ir::MmaKind;

/// Final mantissa rounding mode of a Tensor Core BFMA accumulator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinalRoundMode {
    Rz,
    Rne,
}

/// Block-scale staging mode for `sm_120a` block-scaled MMA instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockScaleStaging {
    /// Unscaled MMA (`bf16` / `f16`).
    None,
    /// Shared power-of-two exponent bias (`ue8m0`, `MXFP8` `scale_vec::1X`).
    SharedExpBiasUe8m0,
    /// Per-element `ue4m3` scaling prior to BFMA accumulation (`NVFP4` `scale_vec::4X`).
    PerElementScaleUe4m3,
}

/// Parameterized hardware numerical model for NVIDIA Blackwell (`sm_120`/`sm_120a`) Tensor Core BFMA.
///
/// On `sm_120`/`sm_120a`, the `C` accumulator addend is always staged globally in the same wide
/// fixed-point accumulator as the product terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sm120BfmaConfig {
    pub fma_group_width: usize,
    pub extra_align_bits: u32,
    pub unnormalized_products: bool,
    pub alignment_sticky_bit: bool,
    pub min_exp_limit: i32,
    pub input_subnormals: bool,
    pub output_subnormals: bool,
    pub final_round: FinalRoundMode,
    pub scale_staging: BlockScaleStaging,
    pub canonical_nan_bits: u32,
}

impl Sm120BfmaConfig {
    /// Returns the calibrated `sm_120`/`sm_120a` BFMA configuration for a canonical [`MmaKind`].
    #[must_use]
    pub const fn for_mma_kind(kind: MmaKind, out_is_f16: bool) -> Self {
        match kind {
            MmaKind::M16N8K16Bf16 => Self {
                fma_group_width: 16,
                extra_align_bits: 2,
                unnormalized_products: true,
                alignment_sticky_bit: false,
                min_exp_limit: -133,
                input_subnormals: true,
                output_subnormals: true,
                final_round: FinalRoundMode::Rz,
                scale_staging: BlockScaleStaging::None,
                canonical_nan_bits: 0x7fff_ffff,
            },
            MmaKind::M16N8K16F16 => Self {
                fma_group_width: 16,
                extra_align_bits: 2,
                unnormalized_products: true,
                alignment_sticky_bit: false,
                min_exp_limit: if out_is_f16 { -21 } else { -133 },
                input_subnormals: true,
                output_subnormals: true,
                final_round: if out_is_f16 {
                    FinalRoundMode::Rne
                } else {
                    FinalRoundMode::Rz
                },
                scale_staging: BlockScaleStaging::None,
                canonical_nan_bits: 0x7fff_ffff,
            },
            MmaKind::M16N8K32MxFp8 => Self {
                fma_group_width: 32,
                extra_align_bits: 2,
                unnormalized_products: true,
                alignment_sticky_bit: false,
                min_exp_limit: -133,
                input_subnormals: true,
                output_subnormals: true,
                final_round: FinalRoundMode::Rz,
                scale_staging: BlockScaleStaging::SharedExpBiasUe8m0,
                canonical_nan_bits: 0x7fff_ffff,
            },
            MmaKind::M16N8K64NvFp4 => Self {
                fma_group_width: 64,
                extra_align_bits: 12,
                unnormalized_products: true,
                alignment_sticky_bit: false,
                min_exp_limit: -133,
                input_subnormals: true,
                output_subnormals: true,
                final_round: FinalRoundMode::Rz,
                scale_staging: BlockScaleStaging::PerElementScaleUe4m3,
                canonical_nan_bits: 0x7fff_ffff,
            },
        }
    }
}

/// Derives outward-sound per-step `(step_rel, step_abs)` error bounds for one `mma.sync`
/// accumulation step directly from [`Sm120BfmaConfig`].
#[must_use]
pub fn mma_step_error(kind: MmaKind, out_is_f16: bool) -> (Dy, Dy) {
    let cfg = Sm120BfmaConfig::for_mma_kind(kind, out_is_f16);
    let out_fmt = if out_is_f16 {
        FloatFormat::F16
    } else {
        FloatFormat::F32
    };
    let (u_out, eta_out) = match cfg.final_round {
        FinalRoundMode::Rne => out_fmt.round_error_rn(),
        FinalRoundMode::Rz => out_fmt.round_error_rz(),
    };
    let n_terms = cfg.fma_group_width as i64;
    // For `OMMA.SF.16864` (`PerElementScaleUe4m3`), alignment is anchored at `esa + esb`
    // without normalizing `e2m1` (`>= 2^-1`) or subnormal `ue4m3` (`>= 2^-3 * 2^e`), so a
    // non-zero product can sit up to 8 bits below `2^(esa + esb)`, leaving `23 + neab - 8`
    // effective fractional bits relative to the largest product magnitude.
    let eff_align_bits = match cfg.scale_staging {
        BlockScaleStaging::PerElementScaleUe4m3 => {
            (23 + i64::from(cfg.extra_align_bits) - 8).max(23)
        }
        BlockScaleStaging::None | BlockScaleStaging::SharedExpBiasUe8m0 => {
            23 + i64::from(cfg.extra_align_bits)
        }
    };
    let align_quantum = Dy::pow2(-eff_align_bits);
    let trunc = Dy::from_int(n_terms + 1).mul_up(align_quantum);
    let one_plus_u = Dy::ONE.add_up(u_out);
    let trunc_scaled = trunc.mul_up(one_plus_u);
    let step_rel = trunc_scaled.add_up(u_out).cap_up(MAX_MANTISSA_BITS);
    let step_abs = trunc_scaled
        .mul_up(Dy::pow2(i64::from(out_fmt.spec().emin)))
        .add_up(eta_out)
        .cap_up(MAX_MANTISSA_BITS);
    (step_rel, step_abs)
}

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

fn ulp_f32_envelope(ulps: u32, ftz: bool) -> SfuErrorEnvelope {
    let k = Dy::from_int(i64::from(ulps));
    let rel_err = k.mul_up(Dy::pow2(-23));
    let sub_abs = k.mul_up(Dy::pow2(-149));
    let abs_err = if ftz {
        Dy::pow2(-126).add_up(sub_abs)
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
            let abs_err = if ftz && lo < Dy::pow2(-126) {
                // Subnormal input flushed to zero loses up to `sqrt(2^-126) = 2^-63`.
                Dy::pow2(-63)
            } else {
                Dy::pow2(-149)
            };
            SfuErrorEnvelope {
                rel_err: Dy::pow2(-23),
                abs_err,
                max_ulp: Some(1),
            }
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
                // Real RTX PRO 6000 Blackwell silicon reaches `3.65e-5` on `[-100pi, 100pi]`,
                // strictly contained inside `2^-14` (`6.10e-5`).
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
    fn mma_step_error_and_sfu_envelopes() {
        let (bf16_rel, bf16_abs) = mma_step_error(MmaKind::M16N8K16Bf16, false);
        // `17 * 2^-25 * (1 + 2^-23) + 2^-23` is strictly positive and < 1e-6.
        assert!(bf16_rel > Dy::pow2(-23));
        assert!(bf16_rel.to_f64_up() < 1e-6);
        assert!(bf16_abs > Dy::pow2(-149));

        let (f16_rel, _) = mma_step_error(MmaKind::M16N8K16F16, true);
        assert!(f16_rel > Dy::pow2(-11));
        assert!(f16_rel.to_f64_up() < 1e-3);

        let (mx_rel, _) = mma_step_error(MmaKind::M16N8K32MxFp8, false);
        assert!(mx_rel > bf16_rel);

        let (nv_rel, _) = mma_step_error(MmaKind::M16N8K64NvFp4, false);
        assert!(nv_rel < bf16_rel);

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
    }
}
