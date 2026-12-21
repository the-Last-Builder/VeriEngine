//! Workstation Blackwell (`sm_120` / `sm_120a`) capability and error assumptions.
//! Calibration describes particular runs, not a guarantee for all inputs or devices.
//! In particular, `tensor::Bf16Dot::permits` checks an error interval, not a trace
//! of the alignment and rounding stages suggested by the measurements.
//!
//! Calibration provenance:
//! - GPU SKU: NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (Compute Capability 12.0)
//! - Toolchain: CUDA 13.0 / `ptxas` 13.0
//! - Calibration data: see `sm120_error_bounds_calibration.json` in the optional simulator.
//!   The repository path is listed in `verikernel/docs/tcb-and-audit.md`.
//! - BF16 `mma.m16n8k16` model behind the budget: 16 terms, 25-bit alignment,
//!   rounding toward zero (RZ) to F32, nominal exponent `-126` for subnormals.
//! - Note: Workstation Blackwell (`sm_120`/`sm_120a`) does NOT support Hopper `wgmma` or datacenter
//!   `sm_100a` `tcgen05`; maximum CTA shared memory is `101,376` bytes.
use super::{HwArchCaps, HwNumericProfile};
use crate::launch::TargetArch;
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

/// Dyadic bounds for `log2(e)` (`1.4426950408889634...`), one step of 2^-95 apart.
/// The F32 bit pattern below is a rounded approximation, not a third endpoint.
pub const BLACKWELL_LOG2_E_LO: CoreDy = CoreDy {
    m: 57_151_038_579_037_013_201_318_837_968,
    e: -95,
};

pub const BLACKWELL_LOG2_E_HI: CoreDy = CoreDy {
    m: 57_151_038_579_037_013_201_318_837_969,
    e: -95,
};

pub const BLACKWELL_LOG2_E_F32_BITS: u32 = 0x3fb8_aa3b;

/// One BF16 MMA result: multiply REL by |C| + sum of absolute products. ABS
/// has the same mantissa and an exponent lower by 126, so it contributes as
/// much as a magnitude of 2^-126 before any range-dependent alignment charge.
pub const BLACKWELL_MMA_BF16_STEP_REL: CoreDy = CoreDy { m: 176_160_785, e: -48 };

pub const BLACKWELL_MMA_BF16_STEP_ABS: CoreDy = CoreDy { m: 176_160_785, e: -174 };

/// SFU budgets based on `ex2.approx` (2 ULP) and `rcp.approx` (1 ULP) with
/// flush-to-zero. These are relative and absolute coefficients, not counts
/// of neighboring words. `scalar::sfu_enclosures` checks examples on Sm120.
pub const BLACKWELL_EX2_APPROX_REL: CoreDy = CoreDy {
    m: 49_517_613_377_334_232_920_516_198_561,
    e: -117,
};

pub const BLACKWELL_EX2_APPROX_ABS: CoreDy = CoreDy {
    m: 39_614_093_063_051_190_721_323_204_769,
    e: -221,
};

pub const BLACKWELL_RCP_APPROX_REL: CoreDy = CoreDy {
    m: 59_421_128_969_248_821_924_656_578_573,
    e: -118,
};

pub const BLACKWELL_RCP_APPROX_ABS: CoreDy = CoreDy {
    m: 39_614_088_340_682_737_526_270_590_989,
    e: -221,
};

/// Exact IEEE-754 F32 maximum finite value `(2^24 - 1) * 2^104`.
pub const BLACKWELL_F32_MAX_FINITE: CoreDy = CoreDy { m: 16_777_215, e: 104 };

// Only setmaxnreg changes with the suffix. The 99 KiB per-CTA limit and
// numerical assumptions are common to both tags; neither enables WGMMA.
pub open spec fn spec_blackwell_profile(arch: TargetArch) -> HwNumericProfile {
    let accel = matches!(arch, TargetArch::Sm120a);
    HwNumericProfile {
        target_arch: arch,
        caps: HwArchCaps {
            supports_wgmma: false,
            supports_setmaxnreg: accel,
            max_smem_bytes: 101_376u32,
            max_regs_per_thread: 255u32,
            max_regs_per_cta: 65_536u32,
            max_threads_per_cta: 1024u32,
        },
        mma_bf16_step_rel: BLACKWELL_MMA_BF16_STEP_REL,
        mma_bf16_step_abs: BLACKWELL_MMA_BF16_STEP_ABS,
        bf16_subnormal_exp: -126i64,
        // F32 has 24 significant bits for normals. At one the step is 2^-23;
        // the relative coefficient is half that. The absolute allowance is a
        // full subnormal step, not a directive to flush small scalar results.
        f32_add_rel: CoreDy { m: 1i128, e: -24i64 },
        f32_mul_rel: CoreDy { m: 1i128, e: -24i64 },
        f32_fma_rel: CoreDy { m: 1i128, e: -24i64 },
        f32_subnormal_abs: CoreDy { m: 1i128, e: -149i64 },
        ex2_approx_rel: BLACKWELL_EX2_APPROX_REL,
        ex2_approx_abs: BLACKWELL_EX2_APPROX_ABS,
        rcp_approx_rel: BLACKWELL_RCP_APPROX_REL,
        rcp_approx_abs: BLACKWELL_RCP_APPROX_ABS,
        // PTX ISA bounds rsqrt.approx.f32 by 2^-22.9 relative error; the
        // profile assumes 2^-22 plus the smallest subnormal step.
        rsqrt_approx_rel: CoreDy { m: 1i128, e: -22i64 },
        rsqrt_approx_abs: CoreDy { m: 1i128, e: -149i64 },
        // BF16 has eight significant bits for normals. Half of its smallest
        // step (2^-126 times 2^-7) is 2^-134 in the result's units.
        bf16_cast_rel: CoreDy { m: 1i128, e: -8i64 },
        bf16_cast_abs: CoreDy { m: 1i128, e: -134i64 },
        f32_max_finite: BLACKWELL_F32_MAX_FINITE,
        log2_e_f32_bits: BLACKWELL_LOG2_E_F32_BITS,
        log2_e_lo: BLACKWELL_LOG2_E_LO,
        log2_e_hi: BLACKWELL_LOG2_E_HI,
    }
}

} // verus!
