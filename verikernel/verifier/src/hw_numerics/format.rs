//! IEEE-754 and NVIDIA Blackwell (`sm_120a`) floating-point format specifications and rounding modes.

use super::dyadic::Dy;
use crate::spec::SpecDType;

/// IEEE-754 and NVIDIA Blackwell (`sm_120a`) floating-point / block-scale formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatFormat {
    F32,
    F64,
    Bf16,
    F16,
    E4m3,
    E5m2,
    E2m1,
    Ue4m3,
    Ue8m0,
}

/// Parametric specification of a floating-point format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FloatFormatSpec {
    /// Total significand precision including implicit leading 1 bit (`p`).
    pub sig_bits: u32,
    /// Minimum normal unbiased exponent (`emin`).
    pub emin: i32,
    /// Maximum finite unbiased exponent (`emax`).
    pub emax: i32,
    /// Whether the format has `+/-Inf` encodings.
    pub has_inf: bool,
    /// Whether the format encodes only non-negative values.
    pub unsigned: bool,
}

impl FloatFormat {
    #[must_use]
    pub const fn spec(self) -> FloatFormatSpec {
        match self {
            Self::F32 => FloatFormatSpec {
                sig_bits: 24,
                emin: -126,
                emax: 127,
                has_inf: true,
                unsigned: false,
            },
            Self::F64 => FloatFormatSpec {
                sig_bits: 53,
                emin: -1022,
                emax: 1023,
                has_inf: true,
                unsigned: false,
            },
            Self::Bf16 => FloatFormatSpec {
                sig_bits: 8,
                emin: -126,
                emax: 127,
                has_inf: true,
                unsigned: false,
            },
            Self::F16 => FloatFormatSpec {
                sig_bits: 11,
                emin: -14,
                emax: 15,
                has_inf: true,
                unsigned: false,
            },
            Self::E4m3 => FloatFormatSpec {
                sig_bits: 4,
                emin: -6,
                emax: 8,
                has_inf: false,
                unsigned: false,
            },
            Self::E5m2 => FloatFormatSpec {
                sig_bits: 3,
                emin: -14,
                emax: 15,
                has_inf: true,
                unsigned: false,
            },
            Self::E2m1 => FloatFormatSpec {
                sig_bits: 2,
                emin: 0,
                emax: 2,
                has_inf: false,
                unsigned: false,
            },
            Self::Ue4m3 => FloatFormatSpec {
                sig_bits: 4,
                emin: -6,
                emax: 8,
                has_inf: false,
                unsigned: true,
            },
            Self::Ue8m0 => FloatFormatSpec {
                sig_bits: 1,
                emin: -127,
                emax: 127,
                has_inf: false,
                unsigned: true,
            },
        }
    }

    /// Maximum finite representable value in this format.
    #[must_use]
    pub fn max_finite(self) -> Dy {
        match self {
            // OCP E4M3FN reserves `exp=15, man=7` for NaN, so max finite is `1.75 * 2^8 = 448`.
            Self::E4m3 | Self::Ue4m3 => Dy::from_int(448),
            other => {
                let s = other.spec();
                let mant = (1i128 << s.sig_bits) - 1;
                Dy::normalize(mant, i64::from(s.emax) - i64::from(s.sig_bits - 1))
            }
        }
    }

    /// Minimum positive normal representable value (`2^emin`).
    #[must_use]
    pub fn min_pos_normal(self) -> Dy {
        Dy::pow2(i64::from(self.spec().emin))
    }

    /// Round-to-nearest-even overflow threshold (`max_finite + 2^(emax - sig_bits)`).
    #[must_use]
    pub fn rn_overflow_threshold(self) -> Dy {
        let s = self.spec();
        self.max_finite()
            .add_up(Dy::pow2(i64::from(s.emax) - i64::from(s.sig_bits)))
    }

    /// Round-to-nearest-even error parameters `(u = 2^-sig_bits, eta = 2^(emin - sig_bits))`.
    #[must_use]
    pub fn round_error_rn(self) -> (Dy, Dy) {
        let s = self.spec();
        (
            Dy::pow2(-i64::from(s.sig_bits)),
            Dy::pow2(i64::from(s.emin) - i64::from(s.sig_bits)),
        )
    }

    /// Round-toward-zero error parameters `(2^(1 - sig_bits), 2^(emin - sig_bits + 1))`.
    #[must_use]
    pub fn round_error_rz(self) -> (Dy, Dy) {
        let s = self.spec();
        (
            Dy::pow2(1 - i64::from(s.sig_bits)),
            Dy::pow2(i64::from(s.emin) - i64::from(s.sig_bits) + 1),
        )
    }

    /// Maps an `OpSpec` storage dtype to its corresponding [`FloatFormat`], if floating/quantized.
    #[must_use]
    pub fn from_spec_dtype(dtype: SpecDType) -> Option<Self> {
        match dtype {
            SpecDType::F32 => Some(Self::F32),
            SpecDType::Bf16 => Some(Self::Bf16),
            SpecDType::F16 => Some(Self::F16),
            SpecDType::E4m3 => Some(Self::E4m3),
            SpecDType::E5m2 => Some(Self::E5m2),
            SpecDType::E2m1x2 => Some(Self::E2m1),
            SpecDType::Ue4m3 => Some(Self::Ue4m3),
            SpecDType::Ue8m0 => Some(Self::Ue8m0),
            SpecDType::U8 | SpecDType::U16 | SpecDType::U32 | SpecDType::I32 | SpecDType::U64 => {
                None
            }
        }
    }

    /// Returns `(rel_err, abs_err)` for rounding into `self` under `mode` and optional `.ftz`.
    pub fn round_error(self, mode: FloatRoundMode, ftz: bool) -> (Dy, Dy) {
        let (u, mut eta) = match mode {
            FloatRoundMode::Rn => self.round_error_rn(),
            FloatRoundMode::Rz | FloatRoundMode::Rm | FloatRoundMode::Rp => self.round_error_rz(),
        };
        if ftz {
            eta = eta.max(self.min_pos_normal());
        }
        (u, eta)
    }
}

/// IEEE-754 / PTX directed floating-point rounding modes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatRoundMode {
    Rn,
    Rz,
    Rm,
    Rp,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_format_specs_and_thresholds() {
        assert_eq!(FloatFormat::F16.max_finite(), Dy::from_int(65504));
        assert_eq!(
            FloatFormat::F16.rn_overflow_threshold(),
            Dy::from_int(65520)
        );
        assert_eq!(FloatFormat::F16.min_pos_normal(), Dy::pow2(-14));

        assert_eq!(FloatFormat::E4m3.max_finite(), Dy::from_int(448));
        assert_eq!(FloatFormat::E4m3.rn_overflow_threshold(), Dy::from_int(464));
        assert_eq!(FloatFormat::Ue4m3.max_finite(), Dy::from_int(448));

        assert_eq!(FloatFormat::E2m1.max_finite(), Dy::from_int(6));
        assert_eq!(FloatFormat::E2m1.rn_overflow_threshold(), Dy::from_int(7));

        assert_eq!(FloatFormat::Ue8m0.max_finite(), Dy::pow2(127));
        assert_eq!(FloatFormat::Ue8m0.min_pos_normal(), Dy::pow2(-127));

        assert_eq!(
            FloatFormat::F32.round_error_rn(),
            (Dy::pow2(-24), Dy::pow2(-150))
        );
        assert_eq!(
            FloatFormat::F32.round_error_rz(),
            (Dy::pow2(-23), Dy::pow2(-149))
        );
        assert_eq!(
            FloatFormat::from_spec_dtype(SpecDType::F32),
            Some(FloatFormat::F32)
        );
        assert_eq!(FloatFormat::from_spec_dtype(SpecDType::U32), None);
    }
}
