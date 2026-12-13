#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
use verikernel::hw_numerics::{
    Dy, MAX_MANTISSA_BITS, SfuOp, TensorCoreConfig, TensorCoreLowering, bf16_to_f32,
    cvt_e5m2x2_to_f16x2, cvt_f32x2_to_e5m2x2_rn_satfinite, e4m3_to_f32, e5m2_to_f32, f16_to_f32,
    mma_step_error, mma_subnormal_anchor_abs, sfu_envelope, wgmma_step_error,
    wgmma_subnormal_anchor_abs,
};
use verikernel::ptx::parse_ptx;
use verikernel::sim::{
    MmaDotInput, SimConfig, SimTensorMap, eval_mma_dot, eval_sm90_fp8_warp_mma_dot, simulate_grid,
    simulate_grid_with_tensor_maps,
};
use verikernel_core::ir::{MmaKind, SwizzleKind, TargetArch, WgmmaInputKind, WgmmaKind};

#[derive(Debug, Deserialize)]
struct Sm90SiliconReport {
    device_name: String,
    compute_capability: String,
    driver_version: i32,
    tensor_core_probes: BTreeMap<String, FamilyProbe>,
    cvt_e5m2_probes: CvtE5m2Probes,
    e2e_cases: Vec<E2eCase>,
    noswizzle_probes: Vec<NoSwizzleProbe>,
    sfu_bounds: BTreeMap<String, SfuSweepReport>,
}

#[derive(Debug, Deserialize)]
struct FamilyProbe {
    out_is_f16: bool,
    discriminators: Vec<SingleStepTrial>,
    stress_cases: Vec<SingleStepTrial>,
    multi_k_trials: Vec<MultiKTrial>,
}

#[derive(Debug, Deserialize)]
struct SingleStepTrial {
    #[serde(default)]
    name: String,
    #[serde(default)]
    case_index: usize,
    a0: [u32; 4],
    a2: [u32; 4],
    b0: [u32; 4],
    b1: [u32; 4],
    c0: u32,
    mma_d0: u32,
    wgmma_ss_d0: u32,
    wgmma_rs_d0: u32,
}

#[derive(Debug, Deserialize)]
struct MultiKTrial {
    trial_index: usize,
    a_hex: String,
    b_hex: String,
    hw_d0: u32,
}

#[derive(Debug, Deserialize)]
struct CvtE5m2Probes {
    f32_to_e5m2x2: Vec<F32ToE5m2Case>,
    e5m2x2_to_f16x2: Vec<E5m2ToF16Case>,
}

#[derive(Debug, Deserialize)]
struct F32ToE5m2Case {
    lo_u32: u32,
    hi_u32: u32,
    hw_e5m2x2: u32,
}

#[derive(Debug, Deserialize)]
struct E5m2ToF16Case {
    in_e5m2x2: u32,
    hw_f16x2: u32,
}

#[derive(Debug, Deserialize)]
struct E2eCase {
    name: String,
    mode: String,
    grid: [u32; 3],
    block: [u32; 3],
    cluster_ctas: u32,
    dynamic_smem_bytes: usize,
    ptx: String,
    a_cfg: (String, u32, usize, usize, usize, usize, String),
    b_cfg: (String, u32, usize, usize, usize, usize, String),
    c_cfg: (String, u32, usize, usize, usize, usize, String),
    a_hex: String,
    b_hex: String,
    hw_c_hex: String,
}

#[derive(Debug, Deserialize)]
struct NoSwizzleProbe {
    name: String,
    ptx: String,
    a_staged_hex: String,
    b_staged_hex: String,
    hw_c_hex: String,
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

fn load_h20_report() -> Sm90SiliconReport {
    let json_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/sm90a_silicon_vectors.json");
    let raw = std::fs::read_to_string(&json_path)
        .expect("missing golden sm_90a H20 silicon calibration vectors JSON");
    let report: Sm90SiliconReport =
        serde_json::from_str(&raw).expect("valid sm_90a H20 silicon calibration JSON");
    assert_eq!(
        report.compute_capability, "9.0",
        "expected Hopper sm_90 silicon (9.0), got {} ({}, driver {})",
        report.compute_capability, report.device_name, report.driver_version
    );
    report
}

fn decode_hex(s: &str) -> Vec<u8> {
    assert!(s.len().is_multiple_of(2), "hex string length must be even");
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = (pair[0] as char).to_digit(16).expect("valid hex") as u8;
        let lo = (pair[1] as char).to_digit(16).expect("valid hex") as u8;
        out.push((hi << 4) | lo);
    }
    out
}

fn parse_hex_u32(s: &str) -> u32 {
    let trimmed = s.strip_prefix("0x").unwrap_or(s);
    u32::from_str_radix(trimmed, 16).unwrap_or_else(|e| panic!("invalid hex `{s}`: {e}"))
}

fn family_kinds(family: &str) -> (MmaKind, WgmmaKind) {
    match family {
        "bf16_f32" => (
            MmaKind::M16N8K16Bf16,
            WgmmaKind {
                input: WgmmaInputKind::Bf16,
                n_dim: 8,
            },
        ),
        "f16_f32" | "f16_f16" => (
            MmaKind::M16N8K16F16,
            WgmmaKind {
                input: WgmmaInputKind::F16,
                n_dim: 8,
            },
        ),
        "fp8_e4m3_e4m3" => (
            MmaKind::M16N8K32Fp8 {
                a_is_e5m2: false,
                b_is_e5m2: false,
            },
            WgmmaKind {
                input: WgmmaInputKind::Fp8 {
                    a_is_e5m2: false,
                    b_is_e5m2: false,
                },
                n_dim: 8,
            },
        ),
        "fp8_e5m2_e4m3" => (
            MmaKind::M16N8K32Fp8 {
                a_is_e5m2: true,
                b_is_e5m2: false,
            },
            WgmmaKind {
                input: WgmmaInputKind::Fp8 {
                    a_is_e5m2: true,
                    b_is_e5m2: false,
                },
                n_dim: 8,
            },
        ),
        "fp8_e4m3_e5m2" => (
            MmaKind::M16N8K32Fp8 {
                a_is_e5m2: false,
                b_is_e5m2: true,
            },
            WgmmaKind {
                input: WgmmaInputKind::Fp8 {
                    a_is_e5m2: false,
                    b_is_e5m2: true,
                },
                n_dim: 8,
            },
        ),
        "fp8_e5m2_e5m2" => (
            MmaKind::M16N8K32Fp8 {
                a_is_e5m2: true,
                b_is_e5m2: true,
            },
            WgmmaKind {
                input: WgmmaInputKind::Fp8 {
                    a_is_e5m2: true,
                    b_is_e5m2: true,
                },
                n_dim: 8,
            },
        ),
        other => panic!("unexpected sm_90a Tensor Core family `{other}`"),
    }
}

fn unpack_u16_16(a0: &[u32; 4], a2: &[u32; 4]) -> [u16; 16] {
    let mut out = [0u16; 16];
    for t in 0..4 {
        out[2 * t] = (a0[t] & 0xffff) as u16;
        out[2 * t + 1] = (a0[t] >> 16) as u16;
        out[8 + 2 * t] = (a2[t] & 0xffff) as u16;
        out[8 + 2 * t + 1] = (a2[t] >> 16) as u16;
    }
    out
}

fn unpack_u8_32(a0: &[u32; 4], a2: &[u32; 4]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for t in 0..4 {
        for byte in 0..4 {
            out[4 * t + byte] = ((a0[t] >> (8 * byte)) & 0xff) as u8;
            out[16 + 4 * t + byte] = ((a2[t] >> (8 * byte)) & 0xff) as u8;
        }
    }
    out
}

fn eval_single_step_pair(
    mma_kind: MmaKind,
    wgmma_kind: WgmmaKind,
    out_is_f16: bool,
    row: &SingleStepTrial,
) -> (u32, u32) {
    let c_f32_bits = if out_is_f16 {
        f16_to_f32((row.c0 & 0xffff) as u16).to_bits()
    } else {
        row.c0
    };
    let wgmma_cfg = TensorCoreConfig::for_wgmma(TargetArch::Sm90a, wgmma_kind, out_is_f16)
        .expect("sm_90a supports wgmma");
    match mma_kind {
        MmaKind::M16N8K16Bf16 => {
            let a = unpack_u16_16(&row.a0, &row.a2);
            let b = unpack_u16_16(&row.b0, &row.b1);
            let Some(TensorCoreLowering::Single(mma_cfg)) =
                TensorCoreLowering::for_mma(TargetArch::Sm90a, mma_kind, out_is_f16)
            else {
                panic!("expected Single lowering for Hopper bf16");
            };
            let input = MmaDotInput::Bf16 { a: &a, b: &b };
            (
                eval_mma_dot(input, c_f32_bits, out_is_f16, &mma_cfg),
                eval_mma_dot(input, c_f32_bits, out_is_f16, &wgmma_cfg),
            )
        }
        MmaKind::M16N8K16F16 => {
            let a = unpack_u16_16(&row.a0, &row.a2);
            let b = unpack_u16_16(&row.b0, &row.b1);
            let Some(TensorCoreLowering::Single(mma_cfg)) =
                TensorCoreLowering::for_mma(TargetArch::Sm90a, mma_kind, out_is_f16)
            else {
                panic!("expected Single lowering for Hopper f16");
            };
            let input = MmaDotInput::F16 { a: &a, b: &b };
            (
                eval_mma_dot(input, c_f32_bits, out_is_f16, &mma_cfg),
                eval_mma_dot(input, c_f32_bits, out_is_f16, &wgmma_cfg),
            )
        }
        MmaKind::M16N8K32Fp8 {
            a_is_e5m2,
            b_is_e5m2,
        } => {
            let a = unpack_u8_32(&row.a0, &row.a2);
            let b = unpack_u8_32(&row.b0, &row.b1);
            let mma_res =
                eval_sm90_fp8_warp_mma_dot(&a, &b, a_is_e5m2, b_is_e5m2, c_f32_bits, out_is_f16);
            let wgmma_res = eval_mma_dot(
                MmaDotInput::Fp8 {
                    a: &a,
                    b: &b,
                    a_is_e5m2,
                    b_is_e5m2,
                },
                c_f32_bits,
                out_is_f16,
                &wgmma_cfg,
            );
            (mma_res, wgmma_res)
        }
        other => panic!("unexpected sm_90a MmaKind `{other:?}`"),
    }
}

fn eval_multi_k_4step(wgmma_kind: WgmmaKind, out_is_f16: bool, a_raw: &[u8], b_raw: &[u8]) -> u32 {
    let cfg = TensorCoreConfig::for_wgmma(TargetArch::Sm90a, wgmma_kind, out_is_f16)
        .expect("sm_90a supports wgmma");
    let mut acc_bits = 0u32;
    match wgmma_kind.input {
        WgmmaInputKind::Bf16 | WgmmaInputKind::F16 => {
            assert_eq!(a_raw.len(), 64 * 2);
            assert_eq!(b_raw.len(), 64 * 2);
            let is_f16 = matches!(wgmma_kind.input, WgmmaInputKind::F16);
            for step in 0..4 {
                let mut a = [0u16; 16];
                let mut b = [0u16; 16];
                for k in 0..16 {
                    let off = (step * 16 + k) * 2;
                    a[k] = u16::from_le_bytes([a_raw[off], a_raw[off + 1]]);
                    b[k] = u16::from_le_bytes([b_raw[off], b_raw[off + 1]]);
                }
                let c_f32_bits = if out_is_f16 {
                    f16_to_f32((acc_bits & 0xffff) as u16).to_bits()
                } else {
                    acc_bits
                };
                let input = if is_f16 {
                    MmaDotInput::F16 { a: &a, b: &b }
                } else {
                    MmaDotInput::Bf16 { a: &a, b: &b }
                };
                acc_bits = eval_mma_dot(input, c_f32_bits, out_is_f16, &cfg);
            }
        }
        WgmmaInputKind::Fp8 {
            a_is_e5m2,
            b_is_e5m2,
        } => {
            assert_eq!(a_raw.len(), 128);
            assert_eq!(b_raw.len(), 128);
            for step in 0..4 {
                let mut a = [0u8; 32];
                let mut b = [0u8; 32];
                a.copy_from_slice(&a_raw[step * 32..(step + 1) * 32]);
                b.copy_from_slice(&b_raw[step * 32..(step + 1) * 32]);
                acc_bits = eval_mma_dot(
                    MmaDotInput::Fp8 {
                        a: &a,
                        b: &b,
                        a_is_e5m2,
                        b_is_e5m2,
                    },
                    acc_bits,
                    false,
                    &cfg,
                );
            }
        }
    }
    acc_bits
}

fn decode_vec_dy(kind: MmaKind, a0: &[u32; 4], a2: &[u32; 4], is_a: bool) -> Option<Vec<Dy>> {
    match kind {
        MmaKind::M16N8K16Bf16 => {
            let vals = unpack_u16_16(a0, a2);
            vals.iter()
                .map(|&h| Dy::from_f32_bits(bf16_to_f32(h).to_bits()))
                .collect()
        }
        MmaKind::M16N8K16F16 => {
            let vals = unpack_u16_16(a0, a2);
            vals.iter()
                .map(|&h| Dy::from_f32_bits(f16_to_f32(h).to_bits()))
                .collect()
        }
        MmaKind::M16N8K32Fp8 {
            a_is_e5m2,
            b_is_e5m2,
        } => {
            let is_e5m2 = if is_a { a_is_e5m2 } else { b_is_e5m2 };
            let vals = unpack_u8_32(a0, a2);
            vals.iter()
                .map(|&x| {
                    let f = if is_e5m2 {
                        e5m2_to_f32(x)
                    } else {
                        e4m3_to_f32(x)
                    };
                    Dy::from_f32_bits(f.to_bits())
                })
                .collect()
        }
        other => panic!("unexpected MmaKind `{other:?}`"),
    }
}

fn min_max_abs(vals: &[Dy]) -> (Dy, Dy) {
    let mut min_nz: Option<Dy> = None;
    let mut max_a = Dy::ZERO;
    for &v in vals {
        let a = v.abs();
        if a > max_a {
            max_a = a;
        }
        if !a.is_zero() {
            min_nz = Some(min_nz.map_or(a, |cur| cur.min(a)));
        }
    }
    (min_nz.unwrap_or(Dy::ZERO), max_a)
}

fn decode_out_dy(bits: u32, out_is_f16: bool) -> Option<Dy> {
    if out_is_f16 {
        Dy::from_f32_bits(f16_to_f32((bits & 0xffff) as u16).to_bits())
    } else {
        Dy::from_f32_bits(bits)
    }
}

fn parse_swizzle(s: &str) -> SwizzleKind {
    match s {
        "none" => SwizzleKind::Linear,
        "b32" => SwizzleKind::Xor32B,
        "b64" => SwizzleKind::Xor64B,
        "b128" => SwizzleKind::Xor128B,
        other => panic!("unexpected swizzle string `{other}`"),
    }
}

#[test]
fn sm90a_tensor_core_models_match_h20_silicon_bit_for_bit() {
    let report = load_h20_report();
    assert_eq!(
        report.tensor_core_probes.len(),
        7,
        "expected all 7 Hopper Tensor Core dtype families"
    );

    let mut total_checks = 0usize;
    for (family, probe) in &report.tensor_core_probes {
        let (mma_kind, wgmma_kind) = family_kinds(family);
        assert_eq!(
            probe.stress_cases.len(),
            256,
            "expected 256 stress cases for `{family}`"
        );
        assert_eq!(
            probe.multi_k_trials.len(),
            256,
            "expected 256 4-step multi-K trials for `{family}`"
        );

        let mut mismatches = Vec::new();
        for (tag, rows) in [
            ("disc", probe.discriminators.as_slice()),
            ("stress", probe.stress_cases.as_slice()),
        ] {
            for row in rows {
                let (sim_mma, sim_wgmma) =
                    eval_single_step_pair(mma_kind, wgmma_kind, probe.out_is_f16, row);
                total_checks += 3;
                let id = if row.name.is_empty() {
                    format!("{tag}[{}]", row.case_index)
                } else {
                    format!("{tag}:{}", row.name)
                };
                if sim_mma != row.mma_d0 {
                    mismatches.push(format!(
                        "{family} {id} mma: hw=0x{:08x} vs sim=0x{:08x}",
                        row.mma_d0, sim_mma
                    ));
                }
                if sim_wgmma != row.wgmma_ss_d0 {
                    mismatches.push(format!(
                        "{family} {id} wgmma_ss: hw=0x{:08x} vs sim=0x{:08x}",
                        row.wgmma_ss_d0, sim_wgmma
                    ));
                }
                if sim_wgmma != row.wgmma_rs_d0 {
                    mismatches.push(format!(
                        "{family} {id} wgmma_rs: hw=0x{:08x} vs sim=0x{:08x}",
                        row.wgmma_rs_d0, sim_wgmma
                    ));
                }
            }
        }

        for trial in &probe.multi_k_trials {
            let a_raw = decode_hex(&trial.a_hex);
            let b_raw = decode_hex(&trial.b_hex);
            let sim_d0 = eval_multi_k_4step(wgmma_kind, probe.out_is_f16, &a_raw, &b_raw);
            total_checks += 1;
            if sim_d0 != trial.hw_d0 {
                mismatches.push(format!(
                    "{family} multi_k[{}]: hw=0x{:08x} vs sim=0x{:08x}",
                    trial.trial_index, trial.hw_d0, sim_d0
                ));
            }
        }

        assert!(
            mismatches.is_empty(),
            "H20 bit-exact Tensor Core mismatch in `{family}` ({} diffs):\n{}",
            mismatches.len(),
            mismatches
                .iter()
                .take(12)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    assert_eq!(
        total_checks, 8116,
        "expected 8,116 Hopper Tensor Core hardware outputs checked"
    );
}

#[test]
fn sm90a_step_error_bounds_have_zero_violations_on_h20_silicon() {
    let report = load_h20_report();
    let mut single_checked = 0usize;
    let mut multi_k_checked = 0usize;

    for (family, probe) in &report.tensor_core_probes {
        let (mma_kind, wgmma_kind) = family_kinds(family);
        let (mma_rel, mma_abs) = mma_step_error(TargetArch::Sm90a, mma_kind, probe.out_is_f16);
        let (wgmma_rel, wgmma_abs) = wgmma_step_error(wgmma_kind, probe.out_is_f16);

        for (tag, rows) in [
            ("disc", probe.discriminators.as_slice()),
            ("stress", probe.stress_cases.as_slice()),
        ] {
            for row in rows {
                let (Some(a_dy), Some(b_dy), Some(c_dy)) = (
                    decode_vec_dy(mma_kind, &row.a0, &row.a2, true),
                    decode_vec_dy(mma_kind, &row.b0, &row.b1, false),
                    decode_out_dy(row.c0, probe.out_is_f16),
                ) else {
                    continue;
                };
                let (Some(hw_mma), Some(hw_wg)) = (
                    decode_out_dy(row.mma_d0, probe.out_is_f16),
                    decode_out_dy(row.wgmma_ss_d0, probe.out_is_f16),
                ) else {
                    continue;
                };
                single_checked += 1;

                let (a_min, a_max) = min_max_abs(&a_dy);
                let (b_min, b_max) = min_max_abs(&b_dy);
                let mut exact_lo = c_dy;
                let mut exact_hi = c_dy;
                let mut pre_mag = c_dy.abs();
                for (&av, &bv) in a_dy.iter().zip(b_dy.iter()) {
                    let p_lo = av.mul_down(bv);
                    let p_hi = av.mul_up(bv);
                    exact_lo = exact_lo.add_down(p_lo);
                    exact_hi = exact_hi.add_up(p_hi);
                    pre_mag = pre_mag.add_up(p_lo.abs().max(p_hi.abs()));
                }

                let mma_sub = mma_subnormal_anchor_abs(
                    TargetArch::Sm90a,
                    mma_kind,
                    probe.out_is_f16,
                    a_min,
                    a_max,
                    b_min,
                    b_max,
                    Dy::ONE,
                );
                let mma_bound = pre_mag
                    .mul_up(mma_rel)
                    .add_up(mma_abs)
                    .add_up(mma_sub)
                    .cap_up(MAX_MANTISSA_BITS);
                assert!(
                    hw_mma >= exact_lo.sub_down(mma_bound) && hw_mma <= exact_hi.add_up(mma_bound),
                    "{family} {tag}({}) mma error bound violated: hw={hw_mma:?} exact=[{exact_lo:?},{exact_hi:?}] bound={mma_bound:?}",
                    if row.name.is_empty() {
                        row.case_index.to_string()
                    } else {
                        row.name.clone()
                    }
                );

                let wg_sub = wgmma_subnormal_anchor_abs(
                    wgmma_kind,
                    probe.out_is_f16,
                    a_min,
                    a_max,
                    b_min,
                    b_max,
                );
                let wg_bound = pre_mag
                    .mul_up(wgmma_rel)
                    .add_up(wgmma_abs)
                    .add_up(wg_sub)
                    .cap_up(MAX_MANTISSA_BITS);
                assert!(
                    hw_wg >= exact_lo.sub_down(wg_bound) && hw_wg <= exact_hi.add_up(wg_bound),
                    "{family} {tag}({}) wgmma error bound violated: hw={hw_wg:?} exact=[{exact_lo:?},{exact_hi:?}] bound={wg_bound:?}",
                    if row.name.is_empty() {
                        row.case_index.to_string()
                    } else {
                        row.name.clone()
                    }
                );
            }
        }

        for trial in &probe.multi_k_trials {
            let Some(hw_dy) = decode_out_dy(trial.hw_d0, probe.out_is_f16) else {
                continue;
            };
            let a_raw = decode_hex(&trial.a_hex);
            let b_raw = decode_hex(&trial.b_hex);
            let mut exact_lo = Dy::ZERO;
            let mut exact_hi = Dy::ZERO;
            let mut err_bound = Dy::ZERO;
            let mut valid = true;

            for step in 0..4 {
                let (step_a, step_b): (Vec<Dy>, Vec<Dy>) = match wgmma_kind.input {
                    WgmmaInputKind::Bf16 => {
                        let mut av = Vec::with_capacity(16);
                        let mut bv = Vec::with_capacity(16);
                        for k in 0..16 {
                            let off = (step * 16 + k) * 2;
                            let ha = u16::from_le_bytes([a_raw[off], a_raw[off + 1]]);
                            let hb = u16::from_le_bytes([b_raw[off], b_raw[off + 1]]);
                            let (Some(da), Some(db)) = (
                                Dy::from_f32_bits(bf16_to_f32(ha).to_bits()),
                                Dy::from_f32_bits(bf16_to_f32(hb).to_bits()),
                            ) else {
                                valid = false;
                                break;
                            };
                            av.push(da);
                            bv.push(db);
                        }
                        (av, bv)
                    }
                    WgmmaInputKind::F16 => {
                        let mut av = Vec::with_capacity(16);
                        let mut bv = Vec::with_capacity(16);
                        for k in 0..16 {
                            let off = (step * 16 + k) * 2;
                            let ha = u16::from_le_bytes([a_raw[off], a_raw[off + 1]]);
                            let hb = u16::from_le_bytes([b_raw[off], b_raw[off + 1]]);
                            let (Some(da), Some(db)) = (
                                Dy::from_f32_bits(f16_to_f32(ha).to_bits()),
                                Dy::from_f32_bits(f16_to_f32(hb).to_bits()),
                            ) else {
                                valid = false;
                                break;
                            };
                            av.push(da);
                            bv.push(db);
                        }
                        (av, bv)
                    }
                    WgmmaInputKind::Fp8 {
                        a_is_e5m2,
                        b_is_e5m2,
                    } => {
                        let mut av = Vec::with_capacity(32);
                        let mut bv = Vec::with_capacity(32);
                        for k in 0..32 {
                            let off = step * 32 + k;
                            let fa = if a_is_e5m2 {
                                e5m2_to_f32(a_raw[off])
                            } else {
                                e4m3_to_f32(a_raw[off])
                            };
                            let fb = if b_is_e5m2 {
                                e5m2_to_f32(b_raw[off])
                            } else {
                                e4m3_to_f32(b_raw[off])
                            };
                            let (Some(da), Some(db)) = (
                                Dy::from_f32_bits(fa.to_bits()),
                                Dy::from_f32_bits(fb.to_bits()),
                            ) else {
                                valid = false;
                                break;
                            };
                            av.push(da);
                            bv.push(db);
                        }
                        (av, bv)
                    }
                };
                if !valid {
                    break;
                }
                let c_mag_hi = exact_lo.abs().max(exact_hi.abs()).add_up(err_bound);
                let mut dot_mag = Dy::ZERO;
                for (&av, &bv) in step_a.iter().zip(step_b.iter()) {
                    let p_lo = av.mul_down(bv);
                    let p_hi = av.mul_up(bv);
                    exact_lo = exact_lo.add_down(p_lo);
                    exact_hi = exact_hi.add_up(p_hi);
                    dot_mag = dot_mag.add_up(p_lo.abs().max(p_hi.abs()));
                }
                let (a_min, a_max) = min_max_abs(&step_a);
                let (b_min, b_max) = min_max_abs(&step_b);
                let sub_abs = wgmma_subnormal_anchor_abs(
                    wgmma_kind,
                    probe.out_is_f16,
                    a_min,
                    a_max,
                    b_min,
                    b_max,
                );
                let pre_mag = c_mag_hi.add_up(dot_mag);
                let step_err = pre_mag
                    .mul_up(wgmma_rel)
                    .add_up(wgmma_abs)
                    .add_up(sub_abs)
                    .cap_up(MAX_MANTISSA_BITS);
                err_bound = err_bound.add_up(step_err).cap_up(MAX_MANTISSA_BITS);
            }
            if !valid {
                continue;
            }
            multi_k_checked += 1;
            assert!(
                hw_dy >= exact_lo.sub_down(err_bound) && hw_dy <= exact_hi.add_up(err_bound),
                "{family} multi_k[{}] 4-step error bound violated: hw={hw_dy:?} exact=[{exact_lo:?},{exact_hi:?}] bound={err_bound:?}",
                trial.trial_index
            );
        }
    }

    assert!(
        single_checked > 2000 && multi_k_checked == 7 * 256,
        "unexpected checked trial counts: single={single_checked}, multi_k={multi_k_checked}"
    );
}

#[test]
fn sm90a_cvt_e5m2_matches_h20_silicon_bit_for_bit() {
    let report = load_h20_report();
    assert_eq!(report.cvt_e5m2_probes.f32_to_e5m2x2.len(), 384);
    assert_eq!(report.cvt_e5m2_probes.e5m2x2_to_f16x2.len(), 256);

    for (idx, row) in report.cvt_e5m2_probes.f32_to_e5m2x2.iter().enumerate() {
        let got = u32::from(cvt_f32x2_to_e5m2x2_rn_satfinite(
            f32::from_bits(row.hi_u32),
            f32::from_bits(row.lo_u32),
        ));
        assert_eq!(
            got, row.hw_e5m2x2,
            "f32_to_e5m2x2[{idx}] mismatch (hi=0x{:08x}, lo=0x{:08x}): hw=0x{:04x} vs sim=0x{:04x}",
            row.hi_u32, row.lo_u32, row.hw_e5m2x2, got
        );
    }

    for (idx, row) in report.cvt_e5m2_probes.e5m2x2_to_f16x2.iter().enumerate() {
        let got = cvt_e5m2x2_to_f16x2(row.in_e5m2x2 as u16);
        assert_eq!(
            got, row.hw_f16x2,
            "e5m2x2_to_f16x2[{idx}] mismatch (in=0x{:04x}): hw=0x{:08x} vs sim=0x{:08x}",
            row.in_e5m2x2, row.hw_f16x2, got
        );
    }
}

#[test]
fn sm90a_simulator_matches_h20_e2e_and_noswizzle_kernels_bit_for_bit() {
    let report = load_h20_report();
    assert_eq!(report.e2e_cases.len(), 8);
    assert_eq!(report.noswizzle_probes.len(), 2);

    for case in &report.e2e_cases {
        let module = parse_ptx(&case.ptx)
            .unwrap_or_else(|e| panic!("failed to parse E2E PTX `{}`: {e:?}", case.name));
        let a_bytes = decode_hex(&case.a_hex);
        let b_bytes = decode_hex(&case.b_hex);
        let hw_c = decode_hex(&case.hw_c_hex);

        let mut buffers = BTreeMap::new();
        buffers.insert("a".to_string(), a_bytes);
        buffers.insert("b".to_string(), b_bytes);
        let c_buf_key = if case.mode == "TMA_ABC" { "c" } else { "c_ptr" };
        buffers.insert(c_buf_key.to_string(), vec![0u8; hw_c.len()]);

        let mut tmaps = BTreeMap::new();
        tmaps.insert(
            "tmap_a".to_string(),
            SimTensorMap {
                buf_name: "a".to_string(),
                elem_bytes: case.a_cfg.1,
                dims: vec![case.a_cfg.2, case.a_cfg.3],
                box_dims: vec![case.a_cfg.4, case.a_cfg.5],
                elem_strides: vec![1, 1],
                swizzle: parse_swizzle(&case.a_cfg.6),
                oob_zero_fill: true,
            },
        );
        tmaps.insert(
            "tmap_b".to_string(),
            SimTensorMap {
                buf_name: "b".to_string(),
                elem_bytes: case.b_cfg.1,
                dims: vec![case.b_cfg.2, case.b_cfg.3],
                box_dims: vec![case.b_cfg.4, case.b_cfg.5],
                elem_strides: vec![1, 1],
                swizzle: parse_swizzle(&case.b_cfg.6),
                oob_zero_fill: true,
            },
        );
        if case.mode == "TMA_ABC" {
            tmaps.insert(
                "tmap_c".to_string(),
                SimTensorMap {
                    buf_name: "c".to_string(),
                    elem_bytes: case.c_cfg.1,
                    dims: vec![case.c_cfg.2, case.c_cfg.3],
                    box_dims: vec![case.c_cfg.4, case.c_cfg.5],
                    elem_strides: vec![1, 1],
                    swizzle: parse_swizzle(&case.c_cfg.6),
                    oob_zero_fill: true,
                },
            );
        }

        let sim_cfg = SimConfig {
            grid: case.grid,
            block: case.block,
            cluster_ctas: case.cluster_ctas,
            smem_bytes: case.dynamic_smem_bytes.max(65_536),
            buffers,
            max_steps_per_cta: 2_000_000,
            ..Default::default()
        };
        let sim_out = simulate_grid_with_tensor_maps(&module, &case.name, &sim_cfg, &tmaps)
            .unwrap_or_else(|e| panic!("simulator trapped on H20 E2E `{}`: {e}", case.name));
        let sim_c = &sim_out.buffers[c_buf_key];
        assert_eq!(
            sim_c.len(),
            hw_c.len(),
            "{}: output len mismatch",
            case.name
        );
        assert_eq!(
            sim_c,
            &hw_c,
            "BIT-EXACT H20 E2E MISMATCH on `{}` ({} bytes)",
            case.name,
            hw_c.len()
        );
    }

    for probe in &report.noswizzle_probes {
        let module = parse_ptx(&probe.ptx)
            .unwrap_or_else(|e| panic!("failed to parse NoSwizzle PTX `{}`: {e:?}", probe.name));
        let a_staged = decode_hex(&probe.a_staged_hex);
        let b_staged = decode_hex(&probe.b_staged_hex);
        let hw_c = decode_hex(&probe.hw_c_hex);

        let mut buffers = BTreeMap::new();
        buffers.insert("a_raw_ptr".to_string(), a_staged);
        buffers.insert("b_raw_ptr".to_string(), b_staged);
        buffers.insert("c_ptr".to_string(), vec![0u8; hw_c.len()]);
        let sim_cfg = SimConfig {
            grid: [1, 1, 1],
            block: [128, 1, 1],
            cluster_ctas: 1,
            smem_bytes: 65_536,
            buffers,
            max_steps_per_cta: 2_000_000,
            ..Default::default()
        };
        let sim_out = simulate_grid(&module, &probe.name, &sim_cfg)
            .unwrap_or_else(|e| panic!("simulator trapped on NoSwizzle `{}`: {e}", probe.name));
        let sim_c = &sim_out.buffers["c_ptr"];
        assert_eq!(
            sim_c, &hw_c,
            "BIT-EXACT H20 NoSwizzle MISMATCH on `{}`",
            probe.name
        );
    }
}

#[test]
fn sm90a_sfu_envelopes_strictly_contain_all_11_h20_sweeps() {
    let report = load_h20_report();
    assert_eq!(
        report.sfu_bounds.len(),
        11,
        "expected all 11 SFU sweeps in H20 sfu_bounds"
    );
    let f32_max_dy = Dy::from_f32_bits(f32::MAX.to_bits()).expect("finite");

    for (name, sweep) in &report.sfu_bounds {
        assert!(
            sweep.total_tested > 0,
            "H20 SFU sweep `{name}` must contain tested inputs"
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
            other => panic!("unexpected H20 SFU sweep `{other}`"),
        };

        for (regime, m) in &sweep.regimes {
            assert!(m.count > 0, "empty H20 SFU regime `{name}.{regime}`");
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
                (_, other) => panic!("unexpected H20 SFU regime `{name}.{other}`"),
            };

            let env = sfu_envelope(op, x_lo, x_hi, ftz);
            let rel_bound = env.rel_err.to_f64_down();
            let abs_bound = env.abs_err.to_f64_down();

            if let Some(u) = env.max_ulp {
                assert!(
                    m.max_ulp <= f64::from(u) + 0.5,
                    "H20 `{name}.{regime}` max_ulp {} exceeds envelope {} + 0.5",
                    m.max_ulp,
                    u
                );
            }

            if check_abs_only || regime == "subnormal_output" {
                assert!(
                    m.max_abs_err <= abs_bound,
                    "H20 `{name}.{regime}` max_abs_err {:.4e} exceeds envelope abs_err {:.4e}",
                    m.max_abs_err,
                    abs_bound
                );
            } else {
                let hw_bits = parse_hex_u32(&m.max_rel_hw_hex);
                let hw_exp = (hw_bits >> 23) & 0xff;
                if hw_exp == 0 {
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
                    let err_est = m.max_rel_err * y_ref_abs;
                    let combined = env.rel_err.to_f64_up() * y_ref_abs + env.abs_err.to_f64_up();
                    assert!(
                        err_est <= combined,
                        "H20 `{name}.{regime}` subnormal worst-rel error {err_est:.4e} exceeds combined envelope {combined:.4e}"
                    );
                } else {
                    assert!(
                        m.max_rel_err <= rel_bound,
                        "H20 `{name}.{regime}` max_rel_err {:.4e} exceeds envelope rel_err {:.4e}",
                        m.max_rel_err,
                        rel_bound
                    );
                }
            }
        }
    }
}
