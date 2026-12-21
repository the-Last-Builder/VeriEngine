//! Executable construction of the sealed per-architecture hardware numerical profile.
use crate::model_proofs::hardware::core::*;
use verikernel_model::hardware::*;
use verikernel_model::launch::TargetArch;
use verimath_model::CoreDy;
use vstd::prelude::*;

verus! {

/// Total architecture-to-profile dispatcher over every supported `TargetArch`.
pub fn hw_profile(arch: TargetArch) -> (res: HwNumericProfile)
    ensures
        res == spec_hw_profile(arch),
        profile_log2_e(res),
{
    proof {
        lemma_profile_log2_e(arch);
    }
    match arch {
        TargetArch::Sm90 | TargetArch::Sm90a => hopper_profile(arch),
        TargetArch::Sm120 | TargetArch::Sm120a => blackwell_profile(arch),
    }
}

fn hopper_profile(arch: TargetArch) -> (res: HwNumericProfile)
    ensures
        res == hopper_sm90::spec_hopper_profile(arch),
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
        mma_bf16_step_rel: hopper_sm90::HOPPER_MMA_BF16_STEP_REL,
        mma_bf16_step_abs: hopper_sm90::HOPPER_MMA_BF16_STEP_ABS,
        bf16_subnormal_exp: -126,
        f32_add_rel: CoreDy { m: 1, e: -24 },
        f32_mul_rel: CoreDy { m: 1, e: -24 },
        f32_fma_rel: CoreDy { m: 1, e: -24 },
        f32_subnormal_abs: CoreDy { m: 1, e: -149 },
        ex2_approx_rel: hopper_sm90::HOPPER_EX2_APPROX_REL,
        ex2_approx_abs: hopper_sm90::HOPPER_EX2_APPROX_ABS,
        rcp_approx_rel: hopper_sm90::HOPPER_RCP_APPROX_REL,
        rcp_approx_abs: hopper_sm90::HOPPER_RCP_APPROX_ABS,
        rsqrt_approx_rel: CoreDy { m: 1, e: -22 },
        rsqrt_approx_abs: CoreDy { m: 1, e: -149 },
        bf16_cast_rel: CoreDy { m: 1, e: -8 },
        bf16_cast_abs: CoreDy { m: 1, e: -134 },
        f32_max_finite: hopper_sm90::HOPPER_F32_MAX_FINITE,
        log2_e_f32_bits: hopper_sm90::HOPPER_LOG2_E_F32_BITS,
        log2_e_lo: hopper_sm90::HOPPER_LOG2_E_LO,
        log2_e_hi: hopper_sm90::HOPPER_LOG2_E_HI,
    }
}

fn blackwell_profile(arch: TargetArch) -> (res: HwNumericProfile)
    ensures
        res == blackwell_sm120::spec_blackwell_profile(arch),
{
    let accel = matches!(arch, TargetArch::Sm120a);
    HwNumericProfile {
        target_arch: arch,
        caps: HwArchCaps {
            supports_wgmma: false,
            supports_setmaxnreg: accel,
            max_smem_bytes: 101_376,
            max_regs_per_thread: 255,
            max_regs_per_cta: 65_536,
            max_threads_per_cta: 1024,
        },
        mma_bf16_step_rel: blackwell_sm120::BLACKWELL_MMA_BF16_STEP_REL,
        mma_bf16_step_abs: blackwell_sm120::BLACKWELL_MMA_BF16_STEP_ABS,
        bf16_subnormal_exp: -126,
        f32_add_rel: CoreDy { m: 1, e: -24 },
        f32_mul_rel: CoreDy { m: 1, e: -24 },
        f32_fma_rel: CoreDy { m: 1, e: -24 },
        f32_subnormal_abs: CoreDy { m: 1, e: -149 },
        ex2_approx_rel: blackwell_sm120::BLACKWELL_EX2_APPROX_REL,
        ex2_approx_abs: blackwell_sm120::BLACKWELL_EX2_APPROX_ABS,
        rcp_approx_rel: blackwell_sm120::BLACKWELL_RCP_APPROX_REL,
        rcp_approx_abs: blackwell_sm120::BLACKWELL_RCP_APPROX_ABS,
        rsqrt_approx_rel: CoreDy { m: 1, e: -22 },
        rsqrt_approx_abs: CoreDy { m: 1, e: -149 },
        bf16_cast_rel: CoreDy { m: 1, e: -8 },
        bf16_cast_abs: CoreDy { m: 1, e: -134 },
        f32_max_finite: blackwell_sm120::BLACKWELL_F32_MAX_FINITE,
        log2_e_f32_bits: blackwell_sm120::BLACKWELL_LOG2_E_F32_BITS,
        log2_e_lo: blackwell_sm120::BLACKWELL_LOG2_E_LO,
        log2_e_hi: blackwell_sm120::BLACKWELL_LOG2_E_HI,
    }
}

/// Derived target capability: `wgmma` is Hopper acceleration only.
pub fn target_supports_wgmma(arch: TargetArch) -> (res: bool)
    ensures
        res == arch.spec_supports_wgmma(),
        res == spec_hw_profile(arch).caps.supports_wgmma,
{
    matches!(arch, TargetArch::Sm90a)
}

/// Derived target capability: dynamic register reallocation requires an acceleration target.
pub fn target_supports_setmaxnreg(arch: TargetArch) -> (res: bool)
    ensures
        res == arch.spec_supports_setmaxnreg(),
        res == spec_hw_profile(arch).caps.supports_setmaxnreg,
{
    matches!(arch, TargetArch::Sm90a | TargetArch::Sm120a)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{hw_profile, target_supports_setmaxnreg, target_supports_wgmma};
    use verikernel_model::hardware::{HwArchCaps, HwNumericProfile};
    use verikernel_model::launch::TargetArch;
    use verimath_model::CoreDy;

    #[test]
    fn hw_profile_dispatches_all_target_architectures() {
        // Pin the independent simulator calibration (BF16 K16, full-range FTZ SFUs,
        // IEEE rounding and 96-bit log2(e) bounds), not shared spec constants.
        let dy = |m, e| CoreDy { m, e };
        for arch in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            let expected = HwNumericProfile {
                target_arch: arch,
                caps: HwArchCaps {
                    supports_wgmma: arch == TargetArch::Sm90a,
                    supports_setmaxnreg: matches!(arch, TargetArch::Sm90a | TargetArch::Sm120a),
                    max_smem_bytes: match arch {
                        TargetArch::Sm90 | TargetArch::Sm90a => 227 * 1024,
                        TargetArch::Sm120 | TargetArch::Sm120a => 99 * 1024,
                    },
                    max_regs_per_thread: 255,
                    max_regs_per_cta: 65_536,
                    max_threads_per_cta: 1024,
                },
                mma_bf16_step_rel: dy(176_160_785, -48),
                mma_bf16_step_abs: dy(176_160_785, -174),
                bf16_subnormal_exp: -126,
                f32_add_rel: dy(1, -24),
                f32_mul_rel: dy(1, -24),
                f32_fma_rel: dy(1, -24),
                f32_subnormal_abs: dy(1, -149),
                ex2_approx_rel: dy(49_517_613_377_334_232_920_516_198_561, -117),
                ex2_approx_abs: dy(39_614_093_063_051_190_721_323_204_769, -221),
                rcp_approx_rel: dy(59_421_128_969_248_821_924_656_578_573, -118),
                rcp_approx_abs: dy(39_614_088_340_682_737_526_270_590_989, -221),
                rsqrt_approx_rel: dy(1, -22),
                rsqrt_approx_abs: dy(1, -149),
                bf16_cast_rel: dy(1, -8),
                bf16_cast_abs: dy(1, -134),
                f32_max_finite: dy((1 << 24) - 1, 104),
                log2_e_f32_bits: std::f32::consts::LOG2_E.to_bits(),
                log2_e_lo: dy(57_151_038_579_037_013_201_318_837_968, -95),
                log2_e_hi: dy(57_151_038_579_037_013_201_318_837_969, -95),
            };
            assert_eq!(hw_profile(arch), expected, "calibration drift for {arch:?}");
        }
    }

    #[test]
    fn hw_profile_does_not_conflate_targets_or_architecture_families() {
        let sm90 = hw_profile(TargetArch::Sm90);
        let sm90a = hw_profile(TargetArch::Sm90a);
        let sm120 = hw_profile(TargetArch::Sm120);
        let sm120a = hw_profile(TargetArch::Sm120a);
        assert_ne!(sm90, sm90a);
        assert_ne!(sm120, sm120a);
        assert_ne!(sm90, sm120);
        assert_ne!(sm90a, sm120a);
        assert_ne!(sm90.caps.max_smem_bytes, sm120.caps.max_smem_bytes);
    }

    #[test]
    fn target_capability_helpers_follow_target_and_profile() {
        for arch in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            let profile = hw_profile(arch);
            assert_eq!(target_supports_wgmma(arch), profile.caps.supports_wgmma);
            assert_eq!(
                target_supports_setmaxnreg(arch),
                profile.caps.supports_setmaxnreg
            );
        }
        assert!(!target_supports_wgmma(TargetArch::Sm90));
        assert!(target_supports_wgmma(TargetArch::Sm90a));
        assert!(!target_supports_wgmma(TargetArch::Sm120));
        assert!(!target_supports_wgmma(TargetArch::Sm120a));
        assert!(!target_supports_setmaxnreg(TargetArch::Sm90));
        assert!(target_supports_setmaxnreg(TargetArch::Sm90a));
        assert!(!target_supports_setmaxnreg(TargetArch::Sm120));
        assert!(target_supports_setmaxnreg(TargetArch::Sm120a));
    }
}
