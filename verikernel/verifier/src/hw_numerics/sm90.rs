//! NVIDIA Hopper (`sm_90`/`sm_90a`) Tensor Core (`mma.sync` and `wgmma.mma_async`)
//! accumulation configurations and outward-sound per-step error bounds.
//!
//! Architecture dispatch keeps Blackwell (`sm_120`/`sm_120a`) bounds bit-identical to
//! [`super::sm120::Sm120BfmaConfig`] while modeling Hopper's distinct FP8 fixed-point accumulator
//! alignment width independently.

use super::dyadic::{Dy, MAX_MANTISSA_BITS};
use super::format::FloatFormat;
use super::sm120::{FinalRoundMode, mma_step_error, mma_subnormal_anchor_abs};
use verikernel_core::ir::{MmaKind, TargetArch, WgmmaInputKind, WgmmaKind};

/// Calibrated hardware numerical model for NVIDIA Hopper (`sm_90`/`sm_90a`) Tensor Core
/// dot-accumulate instructions (`mma.sync` and `wgmma.mma_async`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sm90TensorCoreConfig {
    /// Number of dot-product terms accumulated per hardware FMA reduction group (`K`).
    pub fma_group_width: usize,
    /// Effective fractional alignment bit width relative to the largest exponent in the group.
    ///
    /// - Hopper BF16/F16 F32-acc: 25 bits (23-bit mantissa + 2 extra alignment bits, RZ).
    /// - Hopper FP8 (`e4m3`/`e5m2`) F32-acc: narrower fixed-point alignment width (calibrated
    ///   directly against real local H20 `sm_90a` silicon).
    pub acc_frac_bits: u32,
    pub unnormalized_products: bool,
    pub alignment_sticky_bit: bool,
    pub min_exp_limit: i32,
    pub input_subnormals: bool,
    pub output_subnormals: bool,
    pub final_round: FinalRoundMode,
    pub canonical_nan_bits: u32,
}

impl Sm90TensorCoreConfig {
    /// Returns the Hopper (`sm_90`/`sm_90a`) Tensor Core config for warp-level `mma.sync`.
    #[must_use]
    pub const fn for_mma_kind(kind: MmaKind, out_is_f16: bool) -> Self {
        match kind {
            MmaKind::M16N8K16Bf16 => Self {
                fma_group_width: 16,
                acc_frac_bits: 25,
                unnormalized_products: true,
                alignment_sticky_bit: false,
                min_exp_limit: -133,
                input_subnormals: true,
                output_subnormals: true,
                final_round: FinalRoundMode::Rz,
                canonical_nan_bits: 0x7fff_ffff,
            },
            MmaKind::M16N8K16F16 => Self {
                fma_group_width: 16,
                acc_frac_bits: if out_is_f16 { 12 } else { 25 },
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
                canonical_nan_bits: 0x7fff_ffff,
            },
            MmaKind::M16N8K32Fp8 { .. } | MmaKind::M16N8K32MxFp8 | MmaKind::M16N8K64NvFp4 => Self {
                fma_group_width: 32,
                acc_frac_bits: 13,
                unnormalized_products: true,
                alignment_sticky_bit: false,
                min_exp_limit: -133,
                input_subnormals: true,
                output_subnormals: true,
                final_round: FinalRoundMode::Rz,
                canonical_nan_bits: 0x7fff_ffff,
            },
        }
    }

    /// Returns the Hopper (`sm_90a`) Tensor Core config for warpgroup `wgmma.mma_async`.
    #[must_use]
    pub const fn for_wgmma_kind(kind: WgmmaKind, out_is_f16: bool) -> Self {
        match kind.input {
            WgmmaInputKind::Bf16 => Self::for_mma_kind(MmaKind::M16N8K16Bf16, false),
            WgmmaInputKind::F16 => Self::for_mma_kind(MmaKind::M16N8K16F16, out_is_f16),
            WgmmaInputKind::Fp8 {
                a_is_e5m2,
                b_is_e5m2,
            } => Self::for_mma_kind(
                MmaKind::M16N8K32Fp8 {
                    a_is_e5m2,
                    b_is_e5m2,
                },
                false,
            ),
        }
    }
}

fn sm90_trunc_scaled(cfg: Sm90TensorCoreConfig, out_is_f16: bool) -> (Dy, Dy, Dy, FloatFormat) {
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
    let align_quantum = Dy::pow2(-i64::from(cfg.acc_frac_bits));
    let trunc = Dy::from_int(n_terms + 1).mul_up(align_quantum);
    let one_plus_u = Dy::ONE.add_up(u_out);
    let trunc_scaled = trunc.mul_up(one_plus_u);
    (trunc_scaled, u_out, eta_out, out_fmt)
}

/// Derives outward-sound per-step `(step_rel, step_abs)` bounds for a Hopper `mma.sync` step.
#[must_use]
pub fn sm90_mma_step_error(kind: MmaKind, out_is_f16: bool) -> (Dy, Dy) {
    let cfg = Sm90TensorCoreConfig::for_mma_kind(kind, out_is_f16);
    let (trunc_scaled, u_out, eta_out, out_fmt) = sm90_trunc_scaled(cfg, out_is_f16);
    let step_rel = trunc_scaled.add_up(u_out).cap_up(MAX_MANTISSA_BITS);
    let step_abs = trunc_scaled
        .mul_up(Dy::pow2(i64::from(out_fmt.spec().emin)))
        .add_up(eta_out)
        .cap_up(MAX_MANTISSA_BITS);
    (step_rel, step_abs)
}

/// Derives outward-sound per-step `(step_rel, step_abs)` bounds for a Hopper `wgmma.mma_async` step.
#[must_use]
pub fn sm90_wgmma_step_error(kind: WgmmaKind, out_is_f16: bool) -> (Dy, Dy) {
    let cfg = Sm90TensorCoreConfig::for_wgmma_kind(kind, out_is_f16);
    let (trunc_scaled, u_out, eta_out, out_fmt) = sm90_trunc_scaled(cfg, out_is_f16);
    let step_rel = trunc_scaled.add_up(u_out).cap_up(MAX_MANTISSA_BITS);
    let step_abs = trunc_scaled
        .mul_up(Dy::pow2(i64::from(out_fmt.spec().emin)))
        .add_up(eta_out)
        .cap_up(MAX_MANTISSA_BITS);
    (step_rel, step_abs)
}

/// Architecture-dispatched per-step `(step_rel, step_abs)` bounds for warp-level `mma.sync`.
/// Preserves Blackwell (`sm_120`/`sm_120a`) bounds bit-identically.
#[must_use]
pub fn mma_step_error_for_arch(arch: TargetArch, kind: MmaKind, out_is_f16: bool) -> (Dy, Dy) {
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => sm90_mma_step_error(kind, out_is_f16),
        TargetArch::Sm120 | TargetArch::Sm120a => mma_step_error(kind, out_is_f16),
    }
}

/// Architecture-dispatched subnormal alignment anchor error for warp-level `mma.sync`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn mma_subnormal_anchor_abs_for_arch(
    arch: TargetArch,
    kind: MmaKind,
    out_is_f16: bool,
    a_min_abs: Dy,
    a_max_abs: Dy,
    b_min_abs: Dy,
    b_max_abs: Dy,
    scale_prod_hi: Dy,
) -> Dy {
    match arch {
        TargetArch::Sm120 | TargetArch::Sm120a => mma_subnormal_anchor_abs(
            kind,
            out_is_f16,
            a_min_abs,
            a_max_abs,
            b_min_abs,
            b_max_abs,
            scale_prod_hi,
        ),
        TargetArch::Sm90 | TargetArch::Sm90a => {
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
            let cfg = Sm90TensorCoreConfig::for_mma_kind(kind, out_is_f16);
            let (trunc_scaled, _, _, _) = sm90_trunc_scaled(cfg, out_is_f16);
            trunc_scaled.mul_up(a_sub).cap_up(MAX_MANTISSA_BITS)
        }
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
    let mma_equiv = match kind.input {
        WgmmaInputKind::Bf16 => MmaKind::M16N8K16Bf16,
        WgmmaInputKind::F16 => MmaKind::M16N8K16F16,
        WgmmaInputKind::Fp8 {
            a_is_e5m2,
            b_is_e5m2,
        } => MmaKind::M16N8K32Fp8 {
            a_is_e5m2,
            b_is_e5m2,
        },
    };
    mma_subnormal_anchor_abs_for_arch(
        TargetArch::Sm90a,
        mma_equiv,
        out_is_f16,
        a_min_abs,
        a_max_abs,
        b_min_abs,
        b_max_abs,
        Dy::ONE,
    )
}
