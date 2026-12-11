#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod common;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use verikernel::ptx::parse_ptx;
use verikernel::sim::numerics::{bf16_to_f32, f16_to_f32};
use verikernel::sim::simulate_grid;
use verikernel::spec::{BufferAccess, ParamSpec, SpecDType, eval_op_spec};

#[derive(Debug, Serialize)]
struct ValidationBundle {
    kernels: Vec<BundleKernel>,
}

#[derive(Debug, Serialize)]
struct BundleKernel {
    name: String,
    ptx_sha256: String,
    spec_sha256: String,
    launch_sha256: String,
    val_grid: [u32; 3],
    buffers_hex: BTreeMap<String, String>,
    scalars_u64: BTreeMap<String, u64>,
}

#[derive(Debug, Deserialize)]
struct HwReport {
    gpu_name: String,
    compute_capability: String,
    driver_version: u32,
    ptxas_version: String,
    nvcc_version: String,
    input_bundle_sha256: String,
    kernels: Vec<KernelHwEntry>,
}

#[derive(Debug, Deserialize)]
struct KernelHwEntry {
    name: String,
    ptx_sha256: String,
    spec_sha256: String,
    launch_sha256: String,
    baseline_kind: String,
    timing_regime: String,
    bench_grid: [u32; 3],
    bench_batch: u32,
    verikernel_us: f64,
    nvcc_us: f64,
    speedup_vs_nvcc: Option<f64>,
    registers: u32,
    smem_bytes: u32,
    spill_bytes: u32,
    nvcc_registers: u32,
    nvcc_smem_bytes: u32,
    nvcc_spill_bytes: u32,
    verikernel_outputs_hex: BTreeMap<String, String>,
    nvcc_outputs_hex: BTreeMap<String, String>,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn sha256_file(path: &Path) -> String {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read `{}`: {e}", path.display()));
    sha256_hex(&bytes)
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn decode_hex(hex: &str) -> Vec<u8> {
    assert_eq!(hex.len() % 2, 0, "odd-length hex payload");
    let mut out = Vec::with_capacity(hex.len() / 2);
    let b = hex.as_bytes();
    for i in (0..b.len()).step_by(2) {
        let hi = hex_nibble(b[i]);
        let lo = hex_nibble(b[i + 1]);
        out.push((hi << 4) | lo);
    }
    out
}

fn hex_nibble(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        b'A'..=b'F' => c - b'A' + 10,
        other => panic!("invalid hex byte `{other}`"),
    }
}

/// Ordered-integer distance for sign-magnitude IEEE-754 BF16 (`+0.0` and `-0.0` have distance 0).
fn bf16_ulp_dist(a: u16, b: u16) -> u32 {
    let norm = |u: u16| -> i32 {
        if (u & 0x7fff) == 0 {
            0
        } else if (u & 0x8000) != 0 {
            -i32::from(u & 0x7fff)
        } else {
            i32::from(u)
        }
    };
    norm(a).abs_diff(norm(b))
}

/// Ordered-integer distance for sign-magnitude IEEE-754 F32 (`+0.0` and `-0.0` have distance 0).
fn f32_ulp_dist(a: u32, b: u32) -> u64 {
    let norm = |u: u32| -> i64 {
        if (u & 0x7fff_ffff) == 0 {
            0
        } else if (u & 0x8000_0000) != 0 {
            -i64::from(u & 0x7fff_ffff)
        } else {
            i64::from(u)
        }
    };
    norm(a).abs_diff(norm(b))
}

fn build_canonical_bundle_bytes() -> (ValidationBundle, Vec<u8>, String) {
    let names = common::flagship_manifest();
    let mut kernels = Vec::with_capacity(names.len());
    for name in names {
        let (dir, _ptx, spec, launch) = common::load_flagship_artifacts(&name);
        let fixture = common::synthesize_flagship_inputs(&name, &spec, &launch);
        let buffers_hex = fixture
            .concrete
            .raw_buffers
            .iter()
            .map(|(k, v)| (k.clone(), encode_hex(v)))
            .collect();
        kernels.push(BundleKernel {
            name,
            ptx_sha256: sha256_file(&dir.join("kernel.ptx")),
            spec_sha256: sha256_file(&dir.join("spec.json")),
            launch_sha256: sha256_file(&dir.join("launch.json")),
            val_grid: fixture.sim_cfg.grid,
            buffers_hex,
            scalars_u64: fixture.concrete.scalars_u64,
        });
    }
    let bundle = ValidationBundle { kernels };
    let mut bytes = serde_json::to_vec_pretty(&bundle).expect("serialize validation bundle");
    bytes.push(b'\n');
    let hash = sha256_hex(&bytes);
    (bundle, bytes, hash)
}

fn check_buffer_against_spec(
    kernel_name: &str,
    label: &str,
    buf_name: &str,
    dtype: SpecDType,
    got_bytes: &[u8],
    exp_vals: &[f64],
) {
    let elem_b = dtype.elem_bytes() as usize;
    assert_eq!(
        got_bytes.len(),
        exp_vals.len() * elem_b,
        "{label} `{kernel_name}` `{buf_name}` byte length mismatch"
    );
    let tol = match dtype {
        SpecDType::F32 => 5e-4_f64,
        SpecDType::Bf16 | SpecDType::F16 => 2e-2_f64,
        other => panic!("unsupported output dtype `{other:?}` in `{kernel_name}`"),
    };
    for (idx, &exp) in exp_vals.iter().enumerate() {
        assert!(
            exp.is_finite(),
            "{label} `{kernel_name}` `{buf_name}`[{idx}] expected value is non-finite ({exp})"
        );
        let got = match dtype {
            SpecDType::F32 => f64::from(f32::from_le_bytes([
                got_bytes[idx * 4],
                got_bytes[idx * 4 + 1],
                got_bytes[idx * 4 + 2],
                got_bytes[idx * 4 + 3],
            ])),
            SpecDType::Bf16 => f64::from(bf16_to_f32(u16::from_le_bytes([
                got_bytes[idx * 2],
                got_bytes[idx * 2 + 1],
            ]))),
            SpecDType::F16 => f64::from(f16_to_f32(u16::from_le_bytes([
                got_bytes[idx * 2],
                got_bytes[idx * 2 + 1],
            ]))),
            other => panic!("unsupported output dtype `{other:?}` in `{kernel_name}`"),
        };
        assert!(
            got.is_finite(),
            "{label} `{kernel_name}` `{buf_name}`[{idx}] actual value is non-finite ({got})"
        );
        let diff = (got - exp).abs();
        assert!(
            diff <= tol * (1.0 + exp.abs()),
            "{label} `{kernel_name}` `{buf_name}`[{idx}] vs OpSpec mismatch: got={got} exp={exp} diff={diff}"
        );
    }
}

fn check_buffer_against_sim(
    kernel_name: &str,
    buf_name: &str,
    dtype: SpecDType,
    sim_bytes: &[u8],
    hw_bytes: &[u8],
) {
    assert_eq!(
        sim_bytes.len(),
        hw_bytes.len(),
        "sim vs silicon `{kernel_name}` `{buf_name}` length mismatch"
    );
    match dtype {
        SpecDType::F32 => {
            assert_eq!(hw_bytes.len() % 4, 0);
            let bit_exact = matches!(
                kernel_name,
                "causal_conv1d_pdl" | "block_scaled_gemm_nvfp4" | "block_scaled_gemm_mxfp8"
            );
            for idx in 0..(hw_bytes.len() / 4) {
                let sw = u32::from_le_bytes([
                    sim_bytes[idx * 4],
                    sim_bytes[idx * 4 + 1],
                    sim_bytes[idx * 4 + 2],
                    sim_bytes[idx * 4 + 3],
                ]);
                let hw = u32::from_le_bytes([
                    hw_bytes[idx * 4],
                    hw_bytes[idx * 4 + 1],
                    hw_bytes[idx * 4 + 2],
                    hw_bytes[idx * 4 + 3],
                ]);
                if bit_exact {
                    assert_eq!(
                        sw, hw,
                        "bit-exact silicon vs sim mismatch in `{kernel_name}` `{buf_name}`[{idx}]: sim=0x{sw:08x} hw=0x{hw:08x}"
                    );
                } else {
                    // `decode_gemv_bf16_pdl` and `cluster_decode_gemv_dsmem` allow `ptxas -O3`
                    // `FFMA` contraction on step 0 of warp reduction (`mul.f32` + `add.f32`), and
                    // `tiled_gemm_bf16` uses Blackwell Tensor Core multi-product wide-accumulator
                    // rounding (26-bit intermediate rounding, 2^-26 = 1.49e-8) rather than
                    // sequential FMA. For signed inner products of K <= 64 elements bounded by
                    // |a_k|, |b_k| <= 0.75, intermediate rounding stays <= 5e-7 even when positive
                    // and negative terms cancel near zero (magnifying 2^-26 into >4 ULPs of the
                    // cancelled sum).
                    let ulp = f32_ulp_dist(sw, hw);
                    let sf = f32::from_bits(sw);
                    let hf = f32::from_bits(hw);
                    let abs_diff = (sf - hf).abs();
                    assert!(
                        sf.is_finite() && hf.is_finite() && (ulp <= 4 || abs_diff <= 5e-7),
                        "silicon vs sim f32 parity mismatch in `{kernel_name}` `{buf_name}`[{idx}]: sim={sf} (0x{sw:08x}) hw={hf} (0x{hw:08x}) ulp={ulp} abs_diff={abs_diff:.3e}"
                    );
                }
            }
        }
        SpecDType::Bf16 => {
            assert_eq!(hw_bytes.len() % 2, 0);
            for idx in 0..(hw_bytes.len() / 2) {
                let sh = u16::from_le_bytes([sim_bytes[idx * 2], sim_bytes[idx * 2 + 1]]);
                let hh = u16::from_le_bytes([hw_bytes[idx * 2], hw_bytes[idx * 2 + 1]]);
                let ulp = bf16_ulp_dist(sh, hh);
                assert!(
                    ulp <= 1,
                    "silicon vs sim bf16 ULP mismatch in `{kernel_name}` `{buf_name}`[{idx}]: sim=0x{sh:04x}({}) hw=0x{hh:04x}({}) ulp={ulp}",
                    bf16_to_f32(sh),
                    bf16_to_f32(hh),
                );
            }
        }
        other => panic!("unexpected output dtype `{other:?}` in `{kernel_name}`"),
    }
}

#[test]
#[ignore]
fn export_flagship_bundle() {
    let out_path = PathBuf::from(
        std::env::var("VERIKERNEL_BUNDLE_OUT")
            .unwrap_or_else(|_| "/tmp/vk_flagship_bundle.json".to_string()),
    );
    let (_bundle, bytes, hash) = build_canonical_bundle_bytes();
    std::fs::write(&out_path, &bytes).expect("write validation bundle");
    eprintln!(
        "exported flagship validation bundle to {} ({} bytes, sha256={hash})",
        out_path.display(),
        bytes.len()
    );
}

#[test]
fn sm120_flagship_silicon_report_and_simulator_parity() {
    let report_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/sm120_flagship_hw_report.json");
    let report: HwReport = serde_json::from_str(
        &std::fs::read_to_string(&report_path).expect("read sm120_flagship_hw_report.json"),
    )
    .expect("parse sm120_flagship_hw_report.json");

    assert_eq!(report.compute_capability, "12.0");
    assert!(!report.gpu_name.is_empty());
    assert!(report.driver_version >= 12080);
    assert!(!report.ptxas_version.is_empty());
    assert!(!report.nvcc_version.is_empty());

    let (bundle, _bundle_bytes, expected_bundle_sha256) = build_canonical_bundle_bytes();
    assert_eq!(
        report.input_bundle_sha256, expected_bundle_sha256,
        "sm120_flagship_hw_report.json is stale: input_bundle_sha256 drifted from current flagship fixtures"
    );

    let expected_names: Vec<String> = bundle.kernels.iter().map(|k| k.name.clone()).collect();
    let actual_names: Vec<String> = report.kernels.iter().map(|k| k.name.clone()).collect();
    assert_eq!(actual_names, expected_names);

    for (bk, k) in bundle.kernels.iter().zip(report.kernels.iter()) {
        // 1. Cryptographic provenance: fail closed if any PTX, spec, or launch file changed.
        assert_eq!(
            k.ptx_sha256, bk.ptx_sha256,
            "stale silicon report: kernel.ptx changed for `{}`",
            k.name
        );
        assert_eq!(
            k.spec_sha256, bk.spec_sha256,
            "stale silicon report: spec.json changed for `{}`",
            k.name
        );
        assert_eq!(
            k.launch_sha256, bk.launch_sha256,
            "stale silicon report: launch.json changed for `{}`",
            k.name
        );

        let (_dir, ptx, spec, launch) = common::load_flagship_artifacts(&k.name);
        let fixture = common::synthesize_flagship_inputs(&k.name, &spec, &launch);

        // 2. Compiler resource and zero-spill guarantees for both verikernel and nvcc cubins.
        assert!(k.registers > 0, "missing register count for `{}`", k.name);
        assert_eq!(k.spill_bytes, 0, "non-zero spill bytes for `{}`", k.name);
        assert_eq!(
            k.smem_bytes, launch.static_smem_bytes,
            "ptxas smem_bytes mismatch vs launch.json static_smem_bytes for `{}`",
            k.name
        );
        assert!(
            k.nvcc_registers > 0,
            "missing nvcc register count for `{}`",
            k.name
        );
        assert_eq!(
            k.nvcc_spill_bytes, 0,
            "non-zero nvcc spill bytes for `{}`",
            k.name
        );
        assert!(k.nvcc_smem_bytes <= 65536);

        // 3. Honest baseline classification & interleaved timing checks.
        assert!(k.bench_grid[0] >= 1 && k.bench_grid[1] >= 1 && k.bench_grid[2] == 1);
        assert!(k.bench_batch >= 1);
        assert!(k.verikernel_us > 0.0 && k.nvcc_us > 0.0);
        match k.baseline_kind.as_str() {
            "scalar_cuda_ref" => {
                assert_eq!(k.timing_regime, "micro_tile_latency");
                assert!(
                    k.speedup_vs_nvcc.is_none(),
                    "scalar_cuda_ref `{}` must not claim speedup_vs_nvcc",
                    k.name
                );
            }
            "same_isa_nvcc" => {
                assert_eq!(k.timing_regime, "sustained");
                let sp = k
                    .speedup_vs_nvcc
                    .unwrap_or_else(|| panic!("missing speedup_vs_nvcc for `{}`", k.name));
                assert!(
                    (sp - (k.nvcc_us / k.verikernel_us)).abs() <= 1e-6,
                    "inconsistent speedup_vs_nvcc for `{}`",
                    k.name
                );
                // Every sustained same-ISA flagship achieves parity (>= 0.95x) against
                // `nvcc -O3 -arch=sm_120a` under identical Driver-API interleaved A/B timing.
                // (On `online_softmax_swa_attn_bf16`, `nvcc` 4x-unrolls the 8-step SWA window
                // using 38 regs vs `verikernel`'s compact 1x-rolled loop in 21 regs: 0.99x.)
                assert!(
                    sp >= 0.95,
                    "sustained same-ISA parity below 0.95x on `{}`: {sp:.3}x (vk={:.2}us, nvcc={:.2}us)",
                    k.name,
                    k.verikernel_us,
                    k.nvcc_us
                );
            }
            other => panic!("unexpected baseline_kind `{other}` for `{}`", k.name),
        }

        // 4. Full 100% Out + InOut buffer validation against OpSpec AND CPU simulate_grid.
        let expected_spec = eval_op_spec(&spec, &fixture.concrete)
            .unwrap_or_else(|e| panic!("eval_op_spec failed for `{}`: {e}", k.name));
        let module = parse_ptx(&ptx).expect("parse flagship ptx");
        let sim_res = simulate_grid(&module, &launch.entry, &fixture.sim_cfg)
            .unwrap_or_else(|e| panic!("simulate_grid failed for `{}`: {e:?}", k.name));

        let mut checked_buffers = 0usize;
        for p in &spec.params {
            if let ParamSpec::Buffer {
                name: bname,
                dtype,
                access,
                null_slot_protected,
                ..
            } = p
                && matches!(access, BufferAccess::Out | BufferAccess::InOut)
            {
                checked_buffers += 1;
                let vk_hex = k.verikernel_outputs_hex.get(bname).unwrap_or_else(|| {
                    panic!(
                        "missing silicon verikernel output `{bname}` for `{}`",
                        k.name
                    )
                });
                let nv_hex = k.nvcc_outputs_hex.get(bname).unwrap_or_else(|| {
                    panic!("missing silicon nvcc output `{bname}` for `{}`", k.name)
                });
                let vk_bytes = decode_hex(vk_hex);
                let nv_bytes = decode_hex(nv_hex);

                if *null_slot_protected
                    && let Some((ref ns_name, ref orig_slot0)) = fixture.initial_null_slot_bytes
                    && ns_name == bname
                {
                    assert_eq!(
                        &vk_bytes[..orig_slot0.len()],
                        orig_slot0.as_slice(),
                        "silicon verikernel mutated null slot 0 of `{bname}` in `{}`",
                        k.name
                    );
                    assert_eq!(
                        &nv_bytes[..orig_slot0.len()],
                        orig_slot0.as_slice(),
                        "silicon nvcc mutated null slot 0 of `{bname}` in `{}`",
                        k.name
                    );
                }

                let exp_vals = expected_spec.get(bname).unwrap_or_else(|| {
                    panic!("missing OpSpec expected output `{bname}` for `{}`", k.name)
                });
                check_buffer_against_spec(
                    &k.name,
                    "silicon-vk",
                    bname,
                    *dtype,
                    &vk_bytes,
                    exp_vals,
                );
                check_buffer_against_spec(
                    &k.name,
                    "silicon-nvcc",
                    bname,
                    *dtype,
                    &nv_bytes,
                    exp_vals,
                );

                let sim_bytes = sim_res
                    .buffers
                    .get(bname)
                    .unwrap_or_else(|| panic!("missing sim output `{bname}` for `{}`", k.name));
                check_buffer_against_sim(&k.name, bname, *dtype, sim_bytes, &vk_bytes);
            }
        }
        assert!(
            checked_buffers >= 1,
            "no output buffers checked for `{}`",
            k.name
        );
        assert_eq!(k.verikernel_outputs_hex.len(), checked_buffers);
        assert_eq!(k.nvcc_outputs_hex.len(), checked_buffers);
    }
}
