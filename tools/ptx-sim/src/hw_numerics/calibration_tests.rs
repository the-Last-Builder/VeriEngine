//! Historical silicon observations and independent simulator arithmetic regressions.
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::ptx::{MmaKind, WgmmaInputKind, WgmmaKind};
    use serde::Deserialize;
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    use verikernel_model::launch::TargetArch;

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
        certified_tolerance: Option<serde::de::IgnoredAny>,
        parity_class: String,
        total_elements_checked: usize,
        violation_count: usize,
        max_budget_utilization: f64,
        max_sim_vs_silicon_abs: f64,
        max_sim_vs_silicon_ulp: u64,
        sim_trials_checked: usize,
    }

    // These measurements describe whole kernels, not per-instruction bounds.
    #[test]
    fn sm120_silicon_observations() {
        let raw = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/calibration/sm120_error_bounds_calibration.json"
        ));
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
            assert!((1..=255).contains(&kernel.registers));
            assert!(kernel.smem_bytes <= 99 * 1024);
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
    fn tensor_core_and_sfu_error_envelopes() {
        let bf16_step = (
            Dy::normalize(176_160_785, -48),
            Dy::normalize(176_160_785, -174),
        );
        for arch in [
            TargetArch::Sm90,
            TargetArch::Sm90a,
            TargetArch::Sm120,
            TargetArch::Sm120a,
        ] {
            assert_eq!(
                mma_step_error(arch, MmaKind::M16N8K16Bf16, false),
                bf16_step,
                "{arch:?}"
            );
        }
        let kind = WgmmaKind {
            n_dim: 64,
            input: WgmmaInputKind::Bf16,
        };
        assert_eq!(wgmma_step_error(kind, false), bf16_step);
        assert_eq!(
            FloatFormat::Bf16.round_error_rn(),
            (Dy::pow2(-8), Dy::pow2(-134))
        );
        let max = FloatFormat::F32.max_finite();
        let ex2 = sfu_envelope(SfuOp::Ex2F32, max.neg(), max, true);
        let rcp = sfu_envelope(SfuOp::RcpF32, max.neg(), max, true);
        assert_eq!(
            ex2.rel_err,
            Dy::normalize(49_517_613_377_334_232_920_516_198_561, -117)
        );
        assert_eq!(
            ex2.abs_err,
            Dy::normalize(39_614_093_063_051_190_721_323_204_769, -221)
        );
        assert_eq!(
            rcp.rel_err,
            Dy::normalize(59_421_128_969_248_821_924_656_578_573, -118)
        );
        assert_eq!(
            rcp.abs_err,
            Dy::normalize(39_614_088_340_682_737_526_270_590_989, -221)
        );
    }
}
