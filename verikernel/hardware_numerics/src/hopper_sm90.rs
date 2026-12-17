//! Hopper (`sm_90` / `sm_90a`) silicon-calibrated hardware capability and numerical error axioms.
//!
//! Calibration provenance:
//! - GPU SKU: NVIDIA H20 (Hopper, Compute Capability 9.0)
//! - Toolchain: CUDA 13.0 / `ptxas` 13.0
//! - Reference vectors: `verikernel/corpus/hw_calibration/` & `sm90a_silicon_vectors.json`
//! - Tensor Core BF16 (`mma.m16n8k16` & `wgmma.m64nNk16`): 16-term FMA group, 25-bit internal
//!   alignment accumulator, final RZ rounding to IEEE F32, BF16 subnormal nominal exponent `-126`.
//! - SFU: PTX ISA §9.7.3 (`ex2.approx.ftz.f32`: 2 ULP + FTZ; `rcp.approx.ftz.f32`: 1 ULP + FTZ).
use crate::{HwArchCaps, HwNumericProfile};
use verikernel_spec_model::{CoreDy, TargetArch};
use vstd::prelude::*;

verus! {

/// Certified 96-bit dyadic lower/upper enclosures for `log2(e)` (`1.4426950408889634...`).
pub const HOPPER_LOG2_E_LO: CoreDy = CoreDy { m: 57_151_038_579_037_013_201_318_837_968, e: -95 };

pub const HOPPER_LOG2_E_HI: CoreDy = CoreDy { m: 57_151_038_579_037_013_201_318_837_969, e: -95 };

pub const HOPPER_LOG2_E_F32_BITS: u32 = 0x3fb8_aa3b;

/// Outward-sound per-step BF16 MMA / WGMMA error bounds (16-term, 25-bit aligner, RZ F32).
pub const HOPPER_MMA_BF16_STEP_REL: CoreDy = CoreDy { m: 176_160_785, e: -48 };

pub const HOPPER_MMA_BF16_STEP_ABS: CoreDy = CoreDy { m: 176_160_785, e: -174 };

/// Outward-sound FTZ-inclusive SFU error envelopes for `ex2.approx` (2 ULP) and `rcp.approx` (1 ULP).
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
        f32_add_rel: CoreDy { m: 1i128, e: -24i64 },
        f32_mul_rel: CoreDy { m: 1i128, e: -24i64 },
        f32_fma_rel: CoreDy { m: 1i128, e: -24i64 },
        f32_subnormal_abs: CoreDy { m: 1i128, e: -149i64 },
        ex2_approx_rel: HOPPER_EX2_APPROX_REL,
        ex2_approx_abs: HOPPER_EX2_APPROX_ABS,
        rcp_approx_rel: HOPPER_RCP_APPROX_REL,
        rcp_approx_abs: HOPPER_RCP_APPROX_ABS,
        bf16_cast_rel: CoreDy { m: 1i128, e: -8i64 },
        bf16_cast_abs: CoreDy { m: 1i128, e: -134i64 },
        f32_max_finite: HOPPER_F32_MAX_FINITE,
        log2_e_f32_bits: HOPPER_LOG2_E_F32_BITS,
        log2_e_lo: HOPPER_LOG2_E_LO,
        log2_e_hi: HOPPER_LOG2_E_HI,
    }
}

pub fn hopper_profile(arch: TargetArch) -> (res: HwNumericProfile)
    ensures
        res == spec_hopper_profile(arch),
{
    let accel = matches!(arch, TargetArch::Sm90a);
    HwNumericProfile {
        target_arch: arch,
        caps: HwArchCaps {
            supports_wgmma: accel,
            supports_setmaxnreg: accel,
            max_smem_bytes: 232_448,
            max_regs_per_thread: 255,
            max_regs_per_cta: 65_536,
            max_threads_per_cta: 1024,
        },
        mma_bf16_step_rel: HOPPER_MMA_BF16_STEP_REL,
        mma_bf16_step_abs: HOPPER_MMA_BF16_STEP_ABS,
        bf16_subnormal_exp: -126,
        f32_add_rel: CoreDy { m: 1, e: -24 },
        f32_mul_rel: CoreDy { m: 1, e: -24 },
        f32_fma_rel: CoreDy { m: 1, e: -24 },
        f32_subnormal_abs: CoreDy { m: 1, e: -149 },
        ex2_approx_rel: HOPPER_EX2_APPROX_REL,
        ex2_approx_abs: HOPPER_EX2_APPROX_ABS,
        rcp_approx_rel: HOPPER_RCP_APPROX_REL,
        rcp_approx_abs: HOPPER_RCP_APPROX_ABS,
        bf16_cast_rel: CoreDy { m: 1, e: -8 },
        bf16_cast_abs: CoreDy { m: 1, e: -134 },
        f32_max_finite: HOPPER_F32_MAX_FINITE,
        log2_e_f32_bits: HOPPER_LOG2_E_F32_BITS,
        log2_e_lo: HOPPER_LOG2_E_LO,
        log2_e_hi: HOPPER_LOG2_E_HI,
    }
}

} // verus!
