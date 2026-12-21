//! Unified silicon-calibrated Tensor Core (`mma.sync` and `wgmma.mma_async`) hardware
//! configurations and outward-sound per-step error bounds for NVIDIA Hopper (`sm_90`/`sm_90a`)
//! and Blackwell (`sm_120`/`sm_120a`).

use super::dyadic::{Dy, MAX_MANTISSA_BITS};
use super::format::FloatFormat;
use crate::ptx::{MmaKind, WgmmaInputKind, WgmmaKind};
use verikernel_model::launch::TargetArch;

/// Final mantissa rounding mode of a Tensor Core fixed-point accumulator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinalRoundMode {
    Rz,
    Rne,
}

/// Block-scale staging mode for Blackwell (`sm_120a`) block-scaled MMA instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockScaleStaging {
    /// Unscaled MMA (`bf16` / `f16` / `fp8`).
    None,
    /// Shared power-of-two exponent bias (`ue8m0`, `MXFP8` `scale_vec::1X`).
    SharedExpBiasUe8m0,
    /// Per-element `ue4m3` scaling prior to accumulation (`NVFP4` `scale_vec::4X`).
    PerElementScaleUe4m3,
}

/// Calibrated hardware numerical model for a single Tensor Core dot-accumulate execution unit
/// across NVIDIA Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120`/`sm_120a`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorCoreConfig {
    /// Number of dot-product terms accumulated per hardware FMA reduction group (`K`).
    pub fma_group_width: usize,
    /// Effective fractional alignment bit width relative to the largest exponent in the group:
    /// - Hopper & Blackwell BF16/F16 (`HMMA`/`HGMMA`) and Blackwell FP8/MXFP8: `25` bits.
    /// - Blackwell NVFP4 (`OMMA.SF.16864`): `35` bits (`23 + 12`).
    /// - Hopper FP8 `wgmma` (`QGMMA` FP22): `13` bits.
    pub acc_frac_bits: u32,
    /// Fractional significand bit width retained on output (`23` for IEEE `f32`, `13` for Hopper
    /// `QGMMA` FP22 `f32` output, `10` for IEEE `f16`).
    pub out_frac_bits: u32,
    /// Minimum alignment exponent floor (`-133` for F32 `HMMA`/`OMMA`, `-21` for F16 output,
    /// `-126` for Hopper `QGMMA` FP22).
    pub min_exp_limit: i32,
    /// Whether subnormal `C` addends are preserved (`true`) or flushed to zero (`false`, Hopper `QGMMA`).
    pub input_c_subnormals: bool,
    /// Whether subnormal outputs are preserved (`true`) or flushed to zero (`false`, Hopper `QGMMA`).
    pub output_subnormals: bool,
    /// Whether RZ normal-exponent overflow saturates to max finite (`true` on Hopper) or `+/-Inf` (`false` on Blackwell).
    pub rz_overflow_to_max_finite: bool,
    /// Final mantissa rounding mode (`Rz` for F32 outputs, `Rne` for F16 outputs).
    pub final_round: FinalRoundMode,
    /// Block-scale staging mode (`None` for unscaled MMA/WGMMA, `Ue8m0`/`Ue4m3` on Blackwell).
    pub scale_staging: BlockScaleStaging,
}

/// Architecture-dispatched hardware lowering for warp-level `mma.sync`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorCoreLowering {
    /// Single native Tensor Core fixed-point dot-accumulate instruction (`HMMA`, `OMMA`, `QGMMA`).
    Single(TensorCoreConfig),
    /// Hopper (`sm_90`/`sm_90a`) warp-level FP8 `mma.sync.m16n8k32`: `ptxas` lowers to
    /// `F2FP.F16.{E4M3,E5M2}.UNPACK_B` + two chained `HMMA.16816.F32` instructions + `FADD.RN`
    /// (followed by `cvt.rn.f16.f32` when the destination accumulator is `f16`).
    HopperFp8ViaDualHmma { hmma_cfg: TensorCoreConfig },
}

impl TensorCoreConfig {
    /// Hopper `HMMA`/`HGMMA` BF16 -> F32 configuration (calibrated on H20 `sm_90a`).
    #[must_use]
    pub const fn sm90_hmma_bf16() -> Self {
        Self {
            fma_group_width: 16,
            acc_frac_bits: 25,
            out_frac_bits: 23,
            min_exp_limit: -133,
            input_c_subnormals: true,
            output_subnormals: true,
            rz_overflow_to_max_finite: true,
            final_round: FinalRoundMode::Rz,
            scale_staging: BlockScaleStaging::None,
        }
    }

    /// Hopper `HMMA`/`HGMMA` F16 -> F32/F16 configuration (calibrated on H20 `sm_90a`).
    #[must_use]
    pub const fn sm90_hmma_f16(out_is_f16: bool) -> Self {
        Self {
            fma_group_width: 16,
            acc_frac_bits: 25,
            out_frac_bits: if out_is_f16 { 10 } else { 23 },
            min_exp_limit: if out_is_f16 { -21 } else { -133 },
            input_c_subnormals: true,
            output_subnormals: true,
            rz_overflow_to_max_finite: true,
            final_round: if out_is_f16 {
                FinalRoundMode::Rne
            } else {
                FinalRoundMode::Rz
            },
            scale_staging: BlockScaleStaging::None,
        }
    }

    /// Hopper `QGMMA` FP8 (`e4m3`/`e5m2`) FP22 accumulator configuration (calibrated on H20 `sm_90a`).
    #[must_use]
    pub const fn sm90_qgmma_fp8() -> Self {
        Self {
            fma_group_width: 32,
            acc_frac_bits: 13,
            out_frac_bits: 13,
            min_exp_limit: -126,
            input_c_subnormals: false,
            output_subnormals: false,
            rz_overflow_to_max_finite: true,
            final_round: FinalRoundMode::Rz,
            scale_staging: BlockScaleStaging::None,
        }
    }

    /// Returns the calibrated Hopper (`sm_90a`) `wgmma.mma_async` configuration, or `None` on
    /// architectures that do not support `wgmma`.
    #[must_use]
    pub const fn for_wgmma(arch: TargetArch, kind: WgmmaKind, out_is_f16: bool) -> Option<Self> {
        if !matches!(arch, TargetArch::Sm90a) {
            return None;
        }
        Some(match kind.input {
            WgmmaInputKind::Bf16 => Self::sm90_hmma_bf16(),
            WgmmaInputKind::F16 => Self::sm90_hmma_f16(out_is_f16),
            WgmmaInputKind::Fp8 { .. } => Self::sm90_qgmma_fp8(),
        })
    }
}

impl TensorCoreLowering {
    /// Returns the calibrated hardware lowering for warp-level `mma.sync` on `arch`, or `None`
    /// when `kind` is unsupported on `arch` (e.g., Blackwell block-scaled MMA on Hopper).
    #[must_use]
    pub const fn for_mma(arch: TargetArch, kind: MmaKind, out_is_f16: bool) -> Option<Self> {
        match arch {
            TargetArch::Sm90 | TargetArch::Sm90a => match kind {
                MmaKind::M16N8K16Bf16 => Some(Self::Single(TensorCoreConfig::sm90_hmma_bf16())),
                MmaKind::M16N8K16F16 => {
                    Some(Self::Single(TensorCoreConfig::sm90_hmma_f16(out_is_f16)))
                }
                MmaKind::M16N8K32Fp8 { .. } => Some(Self::HopperFp8ViaDualHmma {
                    hmma_cfg: TensorCoreConfig::sm90_hmma_f16(false),
                }),
                MmaKind::M16N8K32MxFp8 | MmaKind::M16N8K64NvFp4 => None,
            },
            TargetArch::Sm120 | TargetArch::Sm120a => {
                let cfg = match kind {
                    MmaKind::M16N8K16Bf16 => TensorCoreConfig {
                        fma_group_width: 16,
                        acc_frac_bits: 25,
                        out_frac_bits: 23,
                        min_exp_limit: -133,
                        input_c_subnormals: true,
                        output_subnormals: true,
                        rz_overflow_to_max_finite: false,
                        final_round: FinalRoundMode::Rz,
                        scale_staging: BlockScaleStaging::None,
                    },
                    MmaKind::M16N8K16F16 => TensorCoreConfig {
                        fma_group_width: 16,
                        acc_frac_bits: 25,
                        out_frac_bits: if out_is_f16 { 10 } else { 23 },
                        min_exp_limit: if out_is_f16 { -21 } else { -133 },
                        input_c_subnormals: true,
                        output_subnormals: true,
                        rz_overflow_to_max_finite: false,
                        final_round: if out_is_f16 {
                            FinalRoundMode::Rne
                        } else {
                            FinalRoundMode::Rz
                        },
                        scale_staging: BlockScaleStaging::None,
                    },
                    MmaKind::M16N8K32Fp8 { .. } => TensorCoreConfig {
                        fma_group_width: 32,
                        acc_frac_bits: 25,
                        out_frac_bits: if out_is_f16 { 10 } else { 23 },
                        min_exp_limit: -133,
                        input_c_subnormals: true,
                        output_subnormals: true,
                        rz_overflow_to_max_finite: false,
                        final_round: FinalRoundMode::Rz,
                        scale_staging: BlockScaleStaging::None,
                    },
                    MmaKind::M16N8K32MxFp8 => TensorCoreConfig {
                        fma_group_width: 32,
                        acc_frac_bits: 25,
                        out_frac_bits: 23,
                        min_exp_limit: -133,
                        input_c_subnormals: true,
                        output_subnormals: true,
                        rz_overflow_to_max_finite: false,
                        final_round: FinalRoundMode::Rz,
                        scale_staging: BlockScaleStaging::SharedExpBiasUe8m0,
                    },
                    MmaKind::M16N8K64NvFp4 => TensorCoreConfig {
                        fma_group_width: 64,
                        acc_frac_bits: 35,
                        out_frac_bits: 23,
                        min_exp_limit: -133,
                        input_c_subnormals: true,
                        output_subnormals: true,
                        rz_overflow_to_max_finite: false,
                        final_round: FinalRoundMode::Rz,
                        scale_staging: BlockScaleStaging::PerElementScaleUe4m3,
                    },
                };
                Some(Self::Single(cfg))
            }
        }
    }
}

fn single_trunc_scaled(cfg: TensorCoreConfig, out_is_f16: bool) -> (Dy, Dy, Dy, FloatFormat) {
    let out_fmt = if out_is_f16 {
        FloatFormat::F16
    } else {
        FloatFormat::F32
    };
    let (u_out, eta_out) = if !out_is_f16 && cfg.out_frac_bits < 23 {
        let u = Dy::pow2(-i64::from(cfg.out_frac_bits));
        let eta = if cfg.output_subnormals {
            Dy::pow2(-149)
        } else {
            Dy::pow2(i64::from(out_fmt.spec().emin))
        };
        (u, eta)
    } else {
        match cfg.final_round {
            FinalRoundMode::Rne => out_fmt.round_error_rn(),
            FinalRoundMode::Rz => out_fmt.round_error_rz(),
        }
    };
    let n_terms = cfg.fma_group_width as i64;
    // For `OMMA.SF.16864` (`PerElementScaleUe4m3`), alignment is anchored at `esa + esb`
    // without normalizing `e2m1` (`>= 2^-1`) or subnormal `ue4m3` (`>= 2^-3 * 2^e`), so a
    // non-zero product can sit up to 8 bits below `2^(esa + esb)`, leaving `acc_frac_bits - 8`
    // effective fractional bits relative to the largest product magnitude.
    let eff_align_bits = match cfg.scale_staging {
        BlockScaleStaging::PerElementScaleUe4m3 => (i64::from(cfg.acc_frac_bits) - 8).max(23),
        BlockScaleStaging::None | BlockScaleStaging::SharedExpBiasUe8m0 => {
            i64::from(cfg.acc_frac_bits)
        }
    };
    let align_quantum = Dy::pow2(-eff_align_bits);
    let trunc = Dy::from_int(n_terms + 1).mul_up(align_quantum);
    let one_plus_u = Dy::ONE.add_up(u_out);
    let trunc_scaled = trunc.mul_up(one_plus_u);
    (trunc_scaled, u_out, eta_out, out_fmt)
}

fn single_step_error(cfg: TensorCoreConfig, out_is_f16: bool) -> (Dy, Dy) {
    let (trunc_scaled, u_out, eta_out, out_fmt) = single_trunc_scaled(cfg, out_is_f16);
    let step_rel = trunc_scaled.add_up(u_out).cap_up(MAX_MANTISSA_BITS);
    let c_ftz_abs = if !cfg.input_c_subnormals && !out_is_f16 {
        Dy::pow2(i64::from(out_fmt.spec().emin))
    } else {
        Dy::ZERO
    };
    let step_abs = trunc_scaled
        .mul_up(Dy::pow2(i64::from(out_fmt.spec().emin)))
        .add_up(eta_out)
        .add_up(c_ftz_abs)
        .cap_up(MAX_MANTISSA_BITS);
    (step_rel, step_abs)
}

/// Architecture-dispatched per-step `(step_rel, step_abs)` error bounds for warp-level `mma.sync`.
#[must_use]
pub fn mma_step_error(arch: TargetArch, kind: MmaKind, out_is_f16: bool) -> (Dy, Dy) {
    match TensorCoreLowering::for_mma(arch, kind, out_is_f16) {
        Some(TensorCoreLowering::Single(cfg)) => single_step_error(cfg, out_is_f16),
        Some(TensorCoreLowering::HopperFp8ViaDualHmma { hmma_cfg }) => {
            let (h_rel, h_abs) = single_step_error(hmma_cfg, false);
            let (u_rn, eta_rn) = FloatFormat::F32.round_error_rn();
            let two_h_rel = h_rel.add_up(h_rel);
            let f32_rel = two_h_rel
                .add_up(u_rn.mul_up(Dy::ONE.add_up(two_h_rel)))
                .cap_up(MAX_MANTISSA_BITS);
            let f32_abs = h_abs
                .add_up(h_abs)
                .mul_up(Dy::ONE.add_up(u_rn))
                .add_up(eta_rn)
                .cap_up(MAX_MANTISSA_BITS);
            if !out_is_f16 {
                return (f32_rel, f32_abs);
            }
            let (u16, eta16) = FloatFormat::F16.round_error_rn();
            let step_rel = f32_rel
                .add_up(u16.mul_up(Dy::ONE.add_up(f32_rel)))
                .cap_up(MAX_MANTISSA_BITS);
            let step_abs = f32_abs
                .mul_up(Dy::ONE.add_up(u16))
                .add_up(eta16)
                .cap_up(MAX_MANTISSA_BITS);
            (step_rel, step_abs)
        }
        None => single_step_error(TensorCoreConfig::sm90_qgmma_fp8(), out_is_f16),
    }
}

/// Derives outward-sound per-step `(step_rel, step_abs)` bounds for a Hopper `wgmma.mma_async` step.
#[must_use]
pub fn wgmma_step_error(kind: WgmmaKind, out_is_f16: bool) -> (Dy, Dy) {
    let cfg = TensorCoreConfig::for_wgmma(TargetArch::Sm90a, kind, out_is_f16)
        .unwrap_or_else(TensorCoreConfig::sm90_qgmma_fp8);
    single_step_error(cfg, out_is_f16)
}

/// Architecture-dispatched extra Tensor Core subnormal alignment anchor error for `mma.sync`.
///
/// Returns `Dy::ZERO` for `NvFp4` (already covered by `eff_align_bits`) and whenever both `A`
/// and `B` are provably normal-only (`min_abs >= 2^in_emin`) or identically zero.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn mma_subnormal_anchor_abs(
    arch: TargetArch,
    kind: MmaKind,
    out_is_f16: bool,
    a_min_abs: Dy,
    a_max_abs: Dy,
    b_min_abs: Dy,
    b_max_abs: Dy,
    scale_prod_hi: Dy,
) -> Dy {
    let in_emin = match kind {
        MmaKind::M16N8K16Bf16 => -126,
        MmaKind::M16N8K16F16 => -14,
        MmaKind::M16N8K32Fp8 {
            a_is_e5m2,
            b_is_e5m2,
        } => {
            if a_is_e5m2 || b_is_e5m2 {
                -14
            } else {
                -6
            }
        }
        MmaKind::M16N8K32MxFp8 => -6,
        MmaKind::M16N8K64NvFp4 => return Dy::ZERO,
    };
    let min_norm = Dy::pow2(in_emin);
    if a_max_abs.is_zero()
        || b_max_abs.is_zero()
        || (a_min_abs >= min_norm && b_min_abs >= min_norm)
    {
        return Dy::ZERO;
    }
    let a_sub = scale_prod_hi
        .mul_up(min_norm)
        .mul_up(a_max_abs.max(b_max_abs).max(min_norm));
    match TensorCoreLowering::for_mma(arch, kind, out_is_f16) {
        Some(TensorCoreLowering::Single(cfg)) => {
            let (trunc_scaled, _, _, _) = single_trunc_scaled(cfg, out_is_f16);
            trunc_scaled.mul_up(a_sub).cap_up(MAX_MANTISSA_BITS)
        }
        Some(TensorCoreLowering::HopperFp8ViaDualHmma { hmma_cfg }) => {
            let (trunc_scaled, _, _, _) = single_trunc_scaled(hmma_cfg, false);
            let base = trunc_scaled.mul_up(a_sub);
            if out_is_f16 {
                let (u16, _) = FloatFormat::F16.round_error_rn();
                base.mul_up(Dy::ONE.add_up(u16)).cap_up(MAX_MANTISSA_BITS)
            } else {
                base.cap_up(MAX_MANTISSA_BITS)
            }
        }
        None => Dy::ZERO,
    }
}

/// Computes the extra Hopper `wgmma.mma_async` subnormal alignment anchor error.
#[must_use]
pub fn wgmma_subnormal_anchor_abs(
    kind: WgmmaKind,
    out_is_f16: bool,
    a_min_abs: Dy,
    a_max_abs: Dy,
    b_min_abs: Dy,
    b_max_abs: Dy,
) -> Dy {
    let in_emin = match kind.input {
        WgmmaInputKind::Bf16 => -126,
        WgmmaInputKind::F16 => -14,
        WgmmaInputKind::Fp8 {
            a_is_e5m2,
            b_is_e5m2,
        } => {
            if a_is_e5m2 || b_is_e5m2 {
                -14
            } else {
                -6
            }
        }
    };
    let min_norm = Dy::pow2(in_emin);
    if a_max_abs.is_zero()
        || b_max_abs.is_zero()
        || (a_min_abs >= min_norm && b_min_abs >= min_norm)
    {
        return Dy::ZERO;
    }
    let a_sub = min_norm.mul_up(a_max_abs.max(b_max_abs).max(min_norm));
    let cfg = TensorCoreConfig::for_wgmma(TargetArch::Sm90a, kind, out_is_f16)
        .unwrap_or_else(TensorCoreConfig::sm90_qgmma_fp8);
    let (trunc_scaled, _, _, _) = single_trunc_scaled(cfg, out_is_f16);
    trunc_scaled.mul_up(a_sub).cap_up(MAX_MANTISSA_BITS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_core_lowering_and_step_error_bounds() {
        // Blackwell MMA bounds.
        let (bf16_rel, bf16_abs) = mma_step_error(TargetArch::Sm120a, MmaKind::M16N8K16Bf16, false);
        assert!(bf16_rel > Dy::pow2(-23));
        assert!(bf16_rel.to_f64_up() < 1e-6);
        assert!(bf16_abs > Dy::pow2(-149));

        let (f16_rel, _) = mma_step_error(TargetArch::Sm120a, MmaKind::M16N8K16F16, true);
        assert!(f16_rel > Dy::pow2(-11));
        assert!(f16_rel.to_f64_up() < 1e-3);

        let (mx_rel, _) = mma_step_error(TargetArch::Sm120a, MmaKind::M16N8K32MxFp8, false);
        assert!(mx_rel > bf16_rel);

        let (nv_rel, _) = mma_step_error(TargetArch::Sm120a, MmaKind::M16N8K64NvFp4, false);
        assert!(nv_rel < bf16_rel);

        // Hopper rejects Blackwell-only block-scaled MMA kinds cleanly with `None`.
        assert!(
            TensorCoreLowering::for_mma(TargetArch::Sm90a, MmaKind::M16N8K32MxFp8, false).is_none()
        );
        assert!(
            TensorCoreLowering::for_mma(TargetArch::Sm90a, MmaKind::M16N8K64NvFp4, false).is_none()
        );
        assert!(
            TensorCoreLowering::for_mma(TargetArch::Sm90, MmaKind::M16N8K32MxFp8, false).is_none()
        );
        assert!(
            TensorCoreConfig::for_wgmma(
                TargetArch::Sm120a,
                WgmmaKind {
                    n_dim: 64,
                    input: WgmmaInputKind::Bf16
                },
                false,
            )
            .is_none()
        );

        // Hopper warp FP8 `mma.sync` selects `HopperFp8ViaDualHmma` for BOTH F32 and F16 output.
        let fp8_kind = MmaKind::M16N8K32Fp8 {
            a_is_e5m2: false,
            b_is_e5m2: false,
        };
        assert!(matches!(
            TensorCoreLowering::for_mma(TargetArch::Sm90a, fp8_kind, false),
            Some(TensorCoreLowering::HopperFp8ViaDualHmma { .. })
        ));
        assert!(matches!(
            TensorCoreLowering::for_mma(TargetArch::Sm90a, fp8_kind, true),
            Some(TensorCoreLowering::HopperFp8ViaDualHmma { .. })
        ));
        let (fp8_f32_rel, fp8_f32_abs) = mma_step_error(TargetArch::Sm90a, fp8_kind, false);
        let (fp8_f16_rel, fp8_f16_abs) = mma_step_error(TargetArch::Sm90a, fp8_kind, true);
        let (u16, eta16) = FloatFormat::F16.round_error_rn();
        assert!(fp8_f16_rel > fp8_f32_rel);
        assert!(fp8_f16_rel > u16);
        assert!(fp8_f16_abs > fp8_f32_abs);
        assert!(fp8_f16_abs >= eta16);

        // Subnormal `f16` (`2^-24`) x `2^14` anchor exceeds `2^-26`, while normal-only is `0`.
        let f16_sub_anchor = mma_subnormal_anchor_abs(
            TargetArch::Sm120a,
            MmaKind::M16N8K16F16,
            false,
            Dy::ZERO,
            Dy::pow2(-24),
            Dy::pow2(14),
            Dy::pow2(14),
            Dy::ONE,
        );
        assert!(f16_sub_anchor > Dy::pow2(-26));
        let f16_norm_anchor = mma_subnormal_anchor_abs(
            TargetArch::Sm120a,
            MmaKind::M16N8K16F16,
            false,
            Dy::pow2(-14),
            Dy::ONE,
            Dy::pow2(-14),
            Dy::pow2(14),
            Dy::ONE,
        );
        assert_eq!(f16_norm_anchor, Dy::ZERO);
    }
}
