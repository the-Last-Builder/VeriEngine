//! Hopper (`sm_90` / `sm_90a`) capability and error assumptions. The calibration
//! context below motivates the constants; proofs using them do not establish
//! how silicon orders the products or handles every subnormal or cancellation.
//!
//! Calibration provenance:
//! - GPU SKU: NVIDIA H20 (Hopper, Compute Capability 9.0)
//! - Toolchain: CUDA 13.0 / `ptxas` 13.0
//! - BF16 model for `mma.m16n8k16` and `wgmma.m64nNk16`: 16 terms, 25-bit
//!   alignment, rounding toward zero (RZ) to F32, subnormal nominal exponent `-126`.
//! - SFU: PTX ISA §9.7.3 (`ex2.approx.ftz.f32`: 2 ULP + FTZ; `rcp.approx.ftz.f32`: 1 ULP + FTZ).
use super::{HwArchCaps, HwNumericProfile};
use crate::launch::TargetArch;
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

/// Bounds on the real base-change factor `log2(e)` (`1.4426950408889634...`).
/// The adjacent 96-bit mantissas give a width of 2^-95, not the error of
/// using the separately encoded F32 constant in an instruction.
pub const HOPPER_LOG2_E_LO: CoreDy = CoreDy { m: 57_151_038_579_037_013_201_318_837_968, e: -95 };

pub const HOPPER_LOG2_E_HI: CoreDy = CoreDy { m: 57_151_038_579_037_013_201_318_837_969, e: -95 };

pub const HOPPER_LOG2_E_F32_BITS: u32 = 0x3fb8_aa3b;

/// Error coefficients for one 16-term BF16 update. ABS = REL times 2^-126.
/// `spec_hw_bf16_mma_step_axiom` adds the alignment allowance separately;
/// neither coefficient is a bound for an arbitrary chain of updates.
pub const HOPPER_MMA_BF16_STEP_REL: CoreDy = CoreDy { m: 176_160_785, e: -48 };

pub const HOPPER_MMA_BF16_STEP_ABS: CoreDy = CoreDy { m: 176_160_785, e: -174 };

/// SFU envelopes for the final, possibly flushed value. The relative term
/// scales with the ideal result. Near underflow a purely relative budget
/// that small could not cover losing an entire nonzero result to zero.
pub const HOPPER_EX2_APPROX_REL: CoreDy = CoreDy {
    m: 49_517_613_377_334_232_920_516_198_561,
    e: -117,
};

pub const HOPPER_EX2_APPROX_ABS: CoreDy = CoreDy {
    m: 39_614_093_063_051_190_721_323_204_769,
    e: -221,
};

pub const HOPPER_RCP_APPROX_REL: CoreDy = CoreDy {
    m: 59_421_128_969_248_821_924_656_578_573,
    e: -118,
};

pub const HOPPER_RCP_APPROX_ABS: CoreDy = CoreDy {
    m: 39_614_088_340_682_737_526_270_590_989,
    e: -221,
};

/// Exact IEEE-754 F32 maximum finite value `(2^24 - 1) * 2^104`.
pub const HOPPER_F32_MAX_FINITE: CoreDy = CoreDy { m: 16_777_215, e: 104 };

// Both Hopper tags use 227 KiB per CTA and the same error coefficients.
// Only Sm90a enables the two accelerated features here. The WGMMA flag is
// not a warp-group execution model; tensor.rs describes a warp MMA dot.
pub open spec fn spec_hopper_profile(arch: TargetArch) -> HwNumericProfile {
    let accel = matches!(arch, TargetArch::Sm90a);
    HwNumericProfile {
        target_arch: arch,
        caps: HwArchCaps {
            supports_wgmma: accel,
            supports_setmaxnreg: accel,
            max_smem_bytes: 232_448u32,
            max_regs_per_thread: 255u32,
            max_regs_per_cta: 65_536u32,
            max_threads_per_cta: 1024u32,
        },
        mma_bf16_step_rel: HOPPER_MMA_BF16_STEP_REL,
        mma_bf16_step_abs: HOPPER_MMA_BF16_STEP_ABS,
        bf16_subnormal_exp: -126i64,
        // One rounding of a 24-bit significand per operation, including FMA.
        // The binary proofs use equality of these coefficients, not equality
        // of a fused result and a product rounded before addition.
        f32_add_rel: CoreDy { m: 1i128, e: -24i64 },
        f32_mul_rel: CoreDy { m: 1i128, e: -24i64 },
        f32_fma_rel: CoreDy { m: 1i128, e: -24i64 },
        f32_subnormal_abs: CoreDy { m: 1i128, e: -149i64 },
        ex2_approx_rel: HOPPER_EX2_APPROX_REL,
        ex2_approx_abs: HOPPER_EX2_APPROX_ABS,
        rcp_approx_rel: HOPPER_RCP_APPROX_REL,
        rcp_approx_abs: HOPPER_RCP_APPROX_ABS,
        // PTX ISA bounds rsqrt.approx.f32 by 2^-22.9 relative error; the
        // profile assumes 2^-22 plus the smallest subnormal step.
        rsqrt_approx_rel: CoreDy { m: 1i128, e: -22i64 },
        rsqrt_approx_abs: CoreDy { m: 1i128, e: -149i64 },
        // Half the spacing at one (2^-8) and half a subnormal step (2^-134)
        // for a BF16 destination with seven stored fraction bits.
        bf16_cast_rel: CoreDy { m: 1i128, e: -8i64 },
        bf16_cast_abs: CoreDy { m: 1i128, e: -134i64 },
        f32_max_finite: HOPPER_F32_MAX_FINITE,
        log2_e_f32_bits: HOPPER_LOG2_E_F32_BITS,
        log2_e_lo: HOPPER_LOG2_E_LO,
        log2_e_hi: HOPPER_LOG2_E_HI,
    }
}

} // verus!
