//! Hardware-accurate numerical semantics, exact outward-capped dyadic arithmetic,
//! floating-point format specifications, NVIDIA Hopper (`sm_90`/`sm_90a`) and Blackwell
//! (`sm_120`/`sm_120a`) Tensor Core configurations & error bounds, SFU accuracy envelopes,
//! and bit-exact scalar/packed codecs.

#[cfg(test)]
mod calibration_tests;
mod codecs;
mod dyadic;
mod format;
mod sfu;
mod tensor_core;

pub use codecs::{
    CANONICAL_F32_QNAN, CANONICAL_F64_QNAN, bf16_to_f32, bf16x2_binop, bf16x2_fma,
    cvt_e2m1x2_to_f16x2, cvt_e4m3x2_to_f16x2, cvt_e5m2x2_to_f16x2, cvt_f32x2_to_bf16x2_rn,
    cvt_f32x2_to_e2m1x2_rn_satfinite, cvt_f32x2_to_e4m3x2_rn_satfinite,
    cvt_f32x2_to_e5m2x2_rn_satfinite, cvt_f32x2_to_f16x2_rn, cvt_f32x2_to_ue8m0x2_rp_satfinite,
    cvt_ue8m0x2_to_bf16x2_rn, e2m1_to_f32, e4m3_to_f32, e5m2_to_f32, erf_f64, f16_to_f32,
    f16x2_binop, f16x2_fma, f32_to_bf16_rn, f32_to_e2m1_rn_satfinite, f32_to_e4m3_rn_satfinite,
    f32_to_e5m2_rn_satfinite, f32_to_f16_rn, f32_to_ue4m3_rn_sat, f32_to_ue8m0_rp_satfinite,
    f64_to_f16_rn, round_dy_to_f32, round_dy_to_f32_signed, round_dy_to_f64_signed, ue4m3_to_f32,
    ue8m0_to_f32,
};
pub use dyadic::{Dy, MAX_MANTISSA_BITS};
pub use format::{FloatFormat, FloatFormatSpec, FloatRoundMode};
pub use sfu::{SfuErrorEnvelope, SfuOp, sfu_envelope};
pub use tensor_core::{
    BlockScaleStaging, FinalRoundMode, TensorCoreConfig, TensorCoreLowering, mma_step_error,
    mma_subnormal_anchor_abs, wgmma_step_error, wgmma_subnormal_anchor_abs,
};

pub use verikernel_hardware_numerics::{
    HwArchCaps, HwNumericProfile as HwNumericsProfile, hw_profile,
};

/// Certified 96-bit dyadic lower/upper enclosures for `log2(e)` (`1.4426950408889634...`).
const LOG2_E_95_LO: i128 = 57_151_038_579_037_013_201_318_837_968;
const LOG2_E_95_HI: i128 = 57_151_038_579_037_013_201_318_837_969;

/// Certified 96-bit dyadic lower/upper enclosures for `ln(2)` (`0.6931471805599453...`).
const LN2_96_LO: i128 = 54_916_777_467_707_473_351_141_471_128;
const LN2_96_HI: i128 = 54_916_777_467_707_473_351_141_471_129;

/// Returns certified outward dyadic bounds `(lo, hi)` enclosing `log2(e)`.
pub fn dy_log2_e_bounds() -> (Dy, Dy) {
    (
        Dy::normalize(LOG2_E_95_LO, -95),
        Dy::normalize(LOG2_E_95_HI, -95),
    )
}

/// Returns certified outward dyadic bounds `(lo, hi)` enclosing `ln(2)`.
pub fn dy_ln_2_bounds() -> (Dy, Dy) {
    (Dy::normalize(LN2_96_LO, -96), Dy::normalize(LN2_96_HI, -96))
}
