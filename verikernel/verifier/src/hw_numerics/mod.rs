//! Hardware-accurate numerical semantics, exact outward-capped dyadic arithmetic,
//! floating-point format specifications, NVIDIA Blackwell (`sm_120`/`sm_120a`) Tensor Core
//! BFMA configuration & error bounds, SFU accuracy envelopes, and bit-exact scalar/packed codecs.

mod codecs;
mod dyadic;
mod format;
mod sm120;

pub use codecs::{
    CANONICAL_F32_QNAN, CANONICAL_F64_QNAN, bf16_to_f32, bf16x2_binop, bf16x2_fma,
    cvt_e2m1x2_to_f16x2, cvt_e4m3x2_to_f16x2, cvt_f32x2_to_bf16x2_rn,
    cvt_f32x2_to_e2m1x2_rn_satfinite, cvt_f32x2_to_e4m3x2_rn_satfinite, cvt_f32x2_to_f16x2_rn,
    cvt_f32x2_to_ue8m0x2_rp_satfinite, cvt_ue8m0x2_to_bf16x2_rn, e2m1_to_f32, e4m3_to_f32,
    f16_to_f32, f16x2_binop, f16x2_fma, f32_to_bf16_rn, f32_to_e2m1_rn_satfinite,
    f32_to_e4m3_rn_satfinite, f32_to_f16_rn, f32_to_ue8m0_rp_satfinite, f64_to_f16_rn,
    round_dy_to_f32, round_dy_to_f32_signed, round_dy_to_f64_signed, ue4m3_to_f32, ue8m0_to_f32,
};
pub use dyadic::{Dy, MAX_MANTISSA_BITS};
pub use format::{FloatFormat, FloatFormatSpec, FloatRoundMode};
pub use sm120::{
    BlockScaleStaging, FinalRoundMode, SfuErrorEnvelope, SfuOp, Sm120BfmaConfig, mma_step_error,
    sfu_envelope,
};
