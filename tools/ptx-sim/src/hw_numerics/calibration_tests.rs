//! Cross-check the fixed hardware profiles against independent simulator arithmetic.
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::ptx::{MmaKind, WgmmaInputKind, WgmmaKind};
    use crate::spec::ErrorTolerance;
    use serde::Deserialize;
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    use verikernel_certified::hw_profile;
    use verikernel_spec_model::{CoreDy, TargetArch};

    #[derive(Deserialize)]
    struct Calibration {
        compute_capability: String,
        trials_per_kernel: usize,
        total_kernels: usize,
        total_certified_outputs: usize,
        total_trials_executed: usize,
        total_certified_violations: usize,
        kernels: Vec<Kernel>,
    }

    #[derive(Deserialize)]
    struct Kernel {
        case_id: String,
        registers: u32,
        smem_bytes: u32,
        trials_evaluated: usize,
        outputs: BTreeMap<String, Observation>,
    }

    #[derive(Deserialize)]
    struct Observation {
        certified_tolerance: Option<ErrorTolerance>,
        parity_class: String,
        total_elements_checked: usize,
        violation_count: usize,
        max_budget_utilization: f64,
        max_sim_vs_silicon_abs: f64,
        max_sim_vs_silicon_ulp: u64,
        sim_trials_checked: usize,
    }

    // The corpus records whole-kernel observations on Blackwell, not per-instruction constants.
    // Pin the measured data and check the aggregate bounds separately from the derivation below.
    fn check_silicon_observations(caps: HwArchCaps) {
        let raw =
            include_bytes!("../../../corpus/hw_calibration/sm120_error_bounds_calibration.json");
        assert_eq!(
            format!("{:x}", Sha256::digest(raw)),
            "5025de8fd63000c271b50aee1ca1ec6adf9fd3233b1d20c694360169353d4985",
            "silicon measurements changed; review the calibration before updating the digest"
        );
        let report: Calibration = serde_json::from_slice(raw).expect("parse calibration report");
        assert_eq!(report.compute_capability, "12.0");
        assert_eq!(report.trials_per_kernel, 256);
        assert_eq!(report.total_kernels, 19);
        assert_eq!(report.kernels.len(), report.total_kernels);
        assert_eq!(
            report.total_trials_executed,
            report.total_kernels * report.trials_per_kernel
        );
        assert_eq!(report.total_certified_violations, 0);
        let mut certified = 0;
        for kernel in report.kernels {
            assert!((1..=caps.max_regs_per_thread).contains(&kernel.registers));
            assert!(kernel.smem_bytes <= caps.max_smem_bytes);
            assert_eq!(kernel.trials_evaluated, report.trials_per_kernel);
            assert!(!kernel.outputs.is_empty());
            for (name, output) in kernel.outputs {
                let label = format!("{}/{name}", kernel.case_id);
                assert!(output.total_elements_checked > 0, "{label}");
                assert_eq!(
                    output.sim_trials_checked, kernel.trials_evaluated,
                    "{label}"
                );
                assert_eq!(output.violation_count, 0, "{label}");
                if output.certified_tolerance.is_some() {
                    certified += 1;
                    assert!(
                        (0.0..=1.0).contains(&output.max_budget_utilization),
                        "{label}"
                    );
                }
                if output.parity_class == "bit_exact_zero_ulp" {
                    assert_eq!(output.max_sim_vs_silicon_abs, 0.0, "{label}");
                    assert_eq!(output.max_sim_vs_silicon_ulp, 0, "{label}");
                }
            }
        }
        assert_eq!(certified, 20);
        assert_eq!(certified, report.total_certified_outputs);
    }

    #[test]
    fn hardware_numerics_tier0_matches_silicon_calibration() {
        check_silicon_observations(hw_profile(TargetArch::Sm120a).caps);
        let core = |d: Dy| CoreDy { m: d.m, e: d.e };
        let max = FloatFormat::F32.max_finite();
        let f32_rel = core(FloatFormat::F32.round_error_rn().0);
        let (bf16_rel, bf16_abs) = FloatFormat::Bf16.round_error_rn();
        let ex2 = sfu_envelope(SfuOp::Ex2F32, max.neg(), max, true);
        let rcp = sfu_envelope(SfuOp::RcpF32, max.neg(), max, true);
        for arch in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            let (mma_rel, mma_abs) = mma_step_error(arch, MmaKind::M16N8K16Bf16, false);
            if arch == TargetArch::Sm90a {
                let kind = WgmmaKind {
                    n_dim: 64,
                    input: WgmmaInputKind::Bf16,
                };
                assert_eq!(wgmma_step_error(kind, false), (mma_rel, mma_abs));
            }
            let expected = HwNumericsProfile {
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
                mma_bf16_step_rel: core(mma_rel),
                mma_bf16_step_abs: core(mma_abs),
                bf16_subnormal_exp: i64::from(FloatFormat::Bf16.spec().emin),
                f32_add_rel: f32_rel,
                f32_mul_rel: f32_rel,
                f32_fma_rel: f32_rel,
                f32_subnormal_abs: core(FloatFormat::F32.round_error_rz().1),
                ex2_approx_rel: core(ex2.rel_err),
                ex2_approx_abs: core(ex2.abs_err),
                rcp_approx_rel: core(rcp.rel_err),
                rcp_approx_abs: core(rcp.abs_err),
                bf16_cast_rel: core(bf16_rel),
                bf16_cast_abs: core(bf16_abs),
                f32_max_finite: core(max),
                log2_e_f32_bits: std::f32::consts::LOG2_E.to_bits(),
                // Preserve the common exponent of the two adjacent 96-bit enclosure endpoints.
                log2_e_lo: CoreDy {
                    m: LOG2_E_95_LO,
                    e: -95,
                },
                log2_e_hi: CoreDy {
                    m: LOG2_E_95_HI,
                    e: -95,
                },
            };
            assert_eq!(hw_profile(arch), expected, "calibration drift for {arch:?}");
        }
    }
}
