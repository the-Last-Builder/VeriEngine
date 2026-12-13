#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
use verikernel::hw_numerics::{Dy, SfuOp, TensorCoreLowering, sfu_envelope};
use verikernel::ptx::parse_ptx;
use verikernel::sim::{MmaDotInput, SimConfig, eval_mma_dot, simulate_grid};
use verikernel_core::ir::{MmaKind, TargetArch};

#[derive(Debug, Deserialize)]
struct SiliconReport {
    device_name: String,
    compute_capability: String,
    driver_version: i32,
    cases: Vec<SiliconCase>,
    hpec_stress_cases: BTreeMap<String, Vec<HpecStressCase>>,
    sfu_bounds: BTreeMap<String, SfuSweepReport>,
}

#[derive(Debug, Deserialize)]
struct SiliconCase {
    name: String,
    out_bytes: usize,
    ptx: String,
    u32_words: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct HpecStressCase {
    case_index: usize,
    a0: [u32; 4],
    a2: [u32; 4],
    b0: [u32; 4],
    b1: [u32; 4],
    c0: u32,
    sfa: u32,
    sfb: u32,
    d0: u32,
}

#[derive(Debug, Deserialize)]
struct SfuSweepReport {
    total_tested: usize,
    regimes: BTreeMap<String, SfuRegimeMetrics>,
}

#[derive(Debug, Deserialize)]
struct SfuRegimeMetrics {
    count: usize,
    max_ulp: f64,
    max_rel_err: f64,
    max_rel_x_hex: String,
    max_rel_hw_hex: String,
    max_abs_err: f64,
}

fn load_silicon_report() -> SiliconReport {
    let json_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/sm120_silicon_vectors.json");
    let raw = std::fs::read_to_string(&json_path)
        .expect("missing golden sm_120 silicon calibration vectors JSON");
    serde_json::from_str(&raw).expect("valid sm_120 silicon calibration JSON")
}

fn parse_hex_u32(s: &str) -> u32 {
    let trimmed = s.strip_prefix("0x").unwrap_or(s);
    u32::from_str_radix(trimmed, 16).unwrap_or_else(|e| panic!("invalid hex `{s}`: {e}"))
}

#[test]
fn simulator_matches_real_sm120_silicon_bit_for_bit() {
    let report = load_silicon_report();

    assert!(
        report.compute_capability.starts_with("12."),
        "expected Blackwell sm_120 silicon (12.x), got {} ({}, driver {})",
        report.compute_capability,
        report.device_name,
        report.driver_version
    );
    assert_eq!(
        report.cases.len(),
        23,
        "expected all 23 calibrated sm_120a micro-kernels"
    );

    for case in &report.cases {
        let module = parse_ptx(&case.ptx)
            .unwrap_or_else(|e| panic!("failed to parse silicon PTX `{}`: {e:?}", case.name));

        let mut cfg = SimConfig {
            grid: [1, 1, 1],
            block: [32, 1, 1],
            ..Default::default()
        };
        cfg.buffers
            .insert("out_ptr".to_string(), vec![0u8; case.out_bytes]);

        let sim_out = simulate_grid(&module, &case.name, &cfg)
            .unwrap_or_else(|e| panic!("simulator trapped on silicon case `{}`: {e}", case.name));
        let bytes = &sim_out.buffers["out_ptr"];
        assert_eq!(bytes.len(), case.out_bytes);

        let sim_words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert_eq!(sim_words.len(), case.u32_words.len());

        let words_per_lane = (sim_words.len() / 32).max(1);
        let mut mismatches = Vec::new();
        for (idx, (&hw, &sim)) in case.u32_words.iter().zip(sim_words.iter()).enumerate() {
            if hw != sim {
                mismatches.push(format!(
                    "word[{idx}] (lane {}, reg {}): hw=0x{hw:08x} ({:.6}) vs sim=0x{sim:08x} ({:.6})",
                    idx / words_per_lane,
                    idx % words_per_lane,
                    f32::from_bits(hw),
                    f32::from_bits(sim)
                ));
                if mismatches.len() >= 12 {
                    break;
                }
            }
        }
        assert!(
            mismatches.is_empty(),
            "BIT-EXACT SILICON MISMATCH on `{}` ({} CC {}):\n{}",
            case.name,
            report.device_name,
            report.compute_capability,
            mismatches.join("\n")
        );
    }
}

#[test]
fn bfma_model_matches_all_512_rtx_pro_6000_hpec_stress_cases_bit_for_bit() {
    let report = load_silicon_report();
    assert_eq!(
        report.hpec_stress_cases.len(),
        4,
        "expected 4 MMA families in hpec_stress_cases"
    );

    let mut total_checked = 0usize;
    for (family, rows) in &report.hpec_stress_cases {
        assert_eq!(
            rows.len(),
            128,
            "expected 128 stress cases for `{family}`, got {}",
            rows.len()
        );
        let kind = match family.as_str() {
            "bf16" => MmaKind::M16N8K16Bf16,
            "f16" => MmaKind::M16N8K16F16,
            "mxfp8" => MmaKind::M16N8K32MxFp8,
            "nvfp4" => MmaKind::M16N8K64NvFp4,
            other => panic!("unexpected hpec_stress_cases family `{other}`"),
        };
        let Some(TensorCoreLowering::Single(cfg)) =
            TensorCoreLowering::for_mma(TargetArch::Sm120a, kind, false)
        else {
            panic!("expected Single lowering for Blackwell {kind:?}");
        };
        let mut mismatches = Vec::new();

        for row in rows {
            total_checked += 1;
            let got = match kind {
                MmaKind::M16N8K16Bf16 | MmaKind::M16N8K16F16 => {
                    let mut a = [0u16; 16];
                    let mut b = [0u16; 16];
                    for t in 0..4 {
                        a[2 * t] = (row.a0[t] & 0xffff) as u16;
                        a[2 * t + 1] = (row.a0[t] >> 16) as u16;
                        a[8 + 2 * t] = (row.a2[t] & 0xffff) as u16;
                        a[8 + 2 * t + 1] = (row.a2[t] >> 16) as u16;
                        b[2 * t] = (row.b0[t] & 0xffff) as u16;
                        b[2 * t + 1] = (row.b0[t] >> 16) as u16;
                        b[8 + 2 * t] = (row.b1[t] & 0xffff) as u16;
                        b[8 + 2 * t + 1] = (row.b1[t] >> 16) as u16;
                    }
                    let input = if kind == MmaKind::M16N8K16Bf16 {
                        MmaDotInput::Bf16 { a: &a, b: &b }
                    } else {
                        MmaDotInput::F16 { a: &a, b: &b }
                    };
                    eval_mma_dot(input, row.c0, false, &cfg)
                }
                MmaKind::M16N8K32Fp8 {
                    a_is_e5m2,
                    b_is_e5m2,
                } => {
                    let mut a = [0u8; 32];
                    let mut b = [0u8; 32];
                    for t in 0..4 {
                        for byte in 0..4 {
                            a[4 * t + byte] = ((row.a0[t] >> (8 * byte)) & 0xff) as u8;
                            a[16 + 4 * t + byte] = ((row.a2[t] >> (8 * byte)) & 0xff) as u8;
                            b[4 * t + byte] = ((row.b0[t] >> (8 * byte)) & 0xff) as u8;
                            b[16 + 4 * t + byte] = ((row.b1[t] >> (8 * byte)) & 0xff) as u8;
                        }
                    }
                    eval_mma_dot(
                        MmaDotInput::Fp8 {
                            a: &a,
                            b: &b,
                            a_is_e5m2,
                            b_is_e5m2,
                        },
                        row.c0,
                        false,
                        &cfg,
                    )
                }
                MmaKind::M16N8K32MxFp8 => {
                    let mut a = [0u8; 32];
                    let mut b = [0u8; 32];
                    for t in 0..4 {
                        for byte in 0..4 {
                            a[4 * t + byte] = ((row.a0[t] >> (8 * byte)) & 0xff) as u8;
                            a[16 + 4 * t + byte] = ((row.a2[t] >> (8 * byte)) & 0xff) as u8;
                            b[4 * t + byte] = ((row.b0[t] >> (8 * byte)) & 0xff) as u8;
                            b[16 + 4 * t + byte] = ((row.b1[t] >> (8 * byte)) & 0xff) as u8;
                        }
                    }
                    eval_mma_dot(
                        MmaDotInput::MxFp8 {
                            a: &a,
                            b: &b,
                            sfa: (row.sfa & 0xff) as u8,
                            sfb: (row.sfb & 0xff) as u8,
                        },
                        row.c0,
                        false,
                        &cfg,
                    )
                }
                MmaKind::M16N8K64NvFp4 => {
                    let mut a = [0u8; 64];
                    let mut b = [0u8; 64];
                    for t in 0..4 {
                        for nib in 0..8 {
                            a[8 * t + nib] = ((row.a0[t] >> (4 * nib)) & 0xf) as u8;
                            a[32 + 8 * t + nib] = ((row.a2[t] >> (4 * nib)) & 0xf) as u8;
                            b[8 * t + nib] = ((row.b0[t] >> (4 * nib)) & 0xf) as u8;
                            b[32 + 8 * t + nib] = ((row.b1[t] >> (4 * nib)) & 0xf) as u8;
                        }
                    }
                    eval_mma_dot(
                        MmaDotInput::NvFp4 {
                            a: &a,
                            b: &b,
                            sfa: row.sfa.to_le_bytes(),
                            sfb: row.sfb.to_le_bytes(),
                        },
                        row.c0,
                        false,
                        &cfg,
                    )
                }
            };
            if got != row.d0 {
                mismatches.push(format!(
                    "case[{}]: hw=0x{:08x} ({:.6e}) vs sim=0x{:08x} ({:.6e})",
                    row.case_index,
                    row.d0,
                    f32::from_bits(row.d0),
                    got,
                    f32::from_bits(got)
                ));
            }
        }
        assert!(
            mismatches.is_empty(),
            "HPEC stress mismatch in `{family}` ({}/{}):\n{}",
            mismatches.len(),
            rows.len(),
            mismatches
                .iter()
                .take(12)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
    assert_eq!(total_checked, 512);
}

#[test]
fn sfu_envelopes_strictly_contain_all_11_rtx_pro_6000_sweeps() {
    let report = load_silicon_report();
    assert_eq!(
        report.sfu_bounds.len(),
        11,
        "expected all 11 SFU sweeps in sfu_bounds"
    );

    let f32_max_dy = Dy::from_f32_bits(f32::MAX.to_bits()).expect("finite");

    for (name, sweep) in &report.sfu_bounds {
        assert!(
            sweep.total_tested > 0,
            "SFU sweep `{name}` must contain tested inputs"
        );
        let (op, ftz) = match name.as_str() {
            "sfu_ex2" => (SfuOp::Ex2F32, false),
            "sfu_ex2_ftz" => (SfuOp::Ex2F32, true),
            "sfu_lg2" => (SfuOp::Lg2F32, false),
            "sfu_lg2_ftz" => (SfuOp::Lg2F32, true),
            "sfu_rsqrt" => (SfuOp::RsqrtF32, false),
            "sfu_rsqrt_ftz" => (SfuOp::RsqrtF32, true),
            "sfu_rcp" => (SfuOp::RcpF32, false),
            "sfu_rcp_ftz" => (SfuOp::RcpF32, true),
            "sfu_tanh" => (SfuOp::TanhF32, false),
            "sfu_sin" => (SfuOp::SinF32, false),
            "sfu_cos" => (SfuOp::CosF32, false),
            other => panic!("unexpected SFU sweep `{other}`"),
        };

        for (regime, m) in &sweep.regimes {
            assert!(m.count > 0, "empty regime `{name}.{regime}`");
            let (x_lo, x_hi, check_abs_only) = match (op, regime.as_str()) {
                (SfuOp::Lg2F32, "near_one_0p5_to_2p0") => (Dy::pow2(-1), Dy::pow2(1), true),
                (SfuOp::Lg2F32, "outside_near_one") => (Dy::pow2(1), f32_max_dy, false),
                (SfuOp::Lg2F32, "subnormal_inputs") => (Dy::pow2(-149), Dy::pow2(-126), false),
                (SfuOp::SinF32 | SfuOp::CosF32, "primary_2pi" | "small_subnormal") => {
                    (Dy::from_int(-6), Dy::from_int(6), true)
                }
                (SfuOp::SinF32 | SfuOp::CosF32, "extended_100pi") => {
                    (Dy::from_int(-314), Dy::from_int(314), true)
                }
                (SfuOp::Ex2F32, "primary_octave" | "normal_domain" | "subnormal_output") => {
                    (Dy::from_int(-150), Dy::from_int(127), false)
                }
                (
                    SfuOp::RsqrtF32,
                    "primary_two_octaves_1_to_4" | "normal_domain" | "subnormal_inputs",
                ) => (Dy::pow2(-149), f32_max_dy, false),
                (
                    SfuOp::RcpF32,
                    "primary_octave_1_to_2"
                    | "normal_domain"
                    | "subnormal_output"
                    | "subnormal_inputs",
                ) => (Dy::pow2(-149), f32_max_dy, false),
                (SfuOp::TanhF32, "primary_neg10_to_10" | "small_linear" | "large_finite") => {
                    (f32_max_dy.neg(), f32_max_dy, false)
                }
                (_, other) => panic!("unexpected SFU regime `{name}.{other}`"),
            };

            let env = sfu_envelope(op, x_lo, x_hi, ftz);
            let rel_bound = env.rel_err.to_f64_down();
            let abs_bound = env.abs_err.to_f64_down();

            if let Some(u) = env.max_ulp {
                // Sweep `max_ulp` is measured against 50-digit exact reals, which adds up to
                // `0.5` ULP above correctly-rounded `f32`.
                assert!(
                    m.max_ulp <= f64::from(u) + 0.5,
                    "`{name}.{regime}` max_ulp {} exceeds envelope {} + 0.5",
                    m.max_ulp,
                    u
                );
            }

            if check_abs_only {
                assert!(
                    m.max_abs_err <= abs_bound,
                    "`{name}.{regime}` max_abs_err {:.4e} exceeds envelope abs_err {:.4e}",
                    m.max_abs_err,
                    abs_bound
                );
            } else if regime == "subnormal_output" {
                assert!(
                    m.max_abs_err <= abs_bound,
                    "`{name}.{regime}` subnormal max_abs_err {:.4e} exceeds envelope abs_err {:.4e}",
                    m.max_abs_err,
                    abs_bound
                );
            } else {
                let hw_bits = parse_hex_u32(&m.max_rel_hw_hex);
                let hw_exp = (hw_bits >> 23) & 0xff;
                if hw_exp == 0 {
                    // Worst relative error occurred on a subnormal or flushed-zero output:
                    // reconstruct exact reference magnitude `|y_ref(x)|` in `f64` from
                    // `max_rel_x_hex` so flushed-zero outputs (`hw_bits == 0`) are checked
                    // non-vacuously against the combined `rel * |y_ref| + abs` envelope.
                    let x_bits = parse_hex_u32(&m.max_rel_x_hex);
                    let x_f64 = f64::from(f32::from_bits(x_bits));
                    let y_ref_abs = match op {
                        SfuOp::Ex2F32 | SfuOp::Ex2F16 | SfuOp::Ex2Bf16 => x_f64.exp2().abs(),
                        SfuOp::Lg2F32 => x_f64.log2().abs(),
                        SfuOp::RsqrtF32 => (1.0 / x_f64.sqrt()).abs(),
                        SfuOp::RcpF32 => (1.0 / x_f64).abs(),
                        SfuOp::SqrtF32 => x_f64.sqrt().abs(),
                        SfuOp::TanhF32 | SfuOp::TanhF16 | SfuOp::TanhBf16 => x_f64.tanh().abs(),
                        SfuOp::SinF32 => x_f64.sin().abs(),
                        SfuOp::CosF32 => x_f64.cos().abs(),
                        SfuOp::DivApproxF32 | SfuOp::DivFullF32 => {
                            panic!("unary SFU sweep cannot evaluate binary `{op:?}`")
                        }
                    };
                    if m.max_rel_err > 0.0 {
                        assert!(
                            y_ref_abs > 0.0,
                            "`{name}.{regime}` non-zero max_rel_err {:.4e} requires positive reference magnitude",
                            m.max_rel_err
                        );
                    }
                    let err_est = m.max_rel_err * y_ref_abs;
                    let combined = env.rel_err.to_f64_up() * y_ref_abs + env.abs_err.to_f64_up();
                    assert!(
                        err_est <= combined,
                        "`{name}.{regime}` subnormal worst-rel error {err_est:.4e} exceeds combined envelope {combined:.4e}"
                    );
                } else {
                    assert!(
                        m.max_rel_err <= rel_bound,
                        "`{name}.{regime}` max_rel_err {:.4e} exceeds envelope rel_err {:.4e}",
                        m.max_rel_err,
                        rel_bound
                    );
                }
            }
        }
    }
}
