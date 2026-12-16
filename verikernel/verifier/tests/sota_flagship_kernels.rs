#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod common;
mod sota_dsl;

use sha2::{Digest, Sha256};
use sota_dsl::SotaKernelArtifact;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use verikernel::hw_numerics::{bf16_to_f32, f32_to_bf16_rn};
use verikernel::ptx::parse_ptx;
use verikernel::sim::{SimConfig, simulate_grid_with_spec};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BufferAccess, ConcreteInputs, LaunchBinding, OpSpec, ParamSpec, SpecDType, eval_op_spec,
};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, verify_ptx};

fn assert_ptxas_zero_spill(art: &SotaKernelArtifact) {
    assert!(
        art.launch.static_smem_bytes <= 49_152,
        "`{}` static_smem_bytes ({}) exceeds 48 KB hardware static ceiling",
        art.name,
        art.launch.static_smem_bytes
    );
    let tmp_dir = std::env::temp_dir().join(format!(
        "vk_sota_ptxas_{}_{}_{}",
        std::process::id(),
        art.target_sm,
        art.name
    ));
    std::fs::create_dir_all(&tmp_dir).expect("mkdir temp ptxas dir");
    let ptx_path = tmp_dir.join(format!("{}.ptx", art.name));
    let cubin_path = tmp_dir.join(format!("{}.cubin", art.name));
    std::fs::write(&ptx_path, &art.ptx).expect("write temp ptx");

    let arch_flag = format!("-arch={}", art.target_sm);
    let out = Command::new("ptxas")
        .args(["-O3", &arch_flag, "-v", "--warn-on-spills", "-o"])
        .arg(&cubin_path)
        .arg(&ptx_path)
        .output()
        .expect("spawn ptxas");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "ptxas {arch_flag} failed for `{}`:\n{stderr}",
        art.name
    );
    assert!(
        stderr.contains("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"),
        "ptxas reported stack frame or register spills for `{}` ({}):\n{stderr}",
        art.name,
        art.target_sm
    );
    let regs: u32 = stderr
        .lines()
        .find_map(|line| {
            let rest = line.split("Used ").nth(1)?;
            rest.split_whitespace().next()?.parse::<u32>().ok()
        })
        .unwrap_or_else(|| {
            panic!(
                "ptxas -v missing register count for `{}`:\n{stderr}",
                art.name
            )
        });
    let block_threads: u32 = art.launch.block.iter().copied().product();
    assert!(
        regs <= 255,
        "`{}` ({}) uses {regs} registers (> 255 hardware limit)",
        art.name,
        art.target_sm
    );
    assert!(
        u64::from(regs) * u64::from(block_threads) <= 65_536,
        "`{}` ({}) uses {regs} * {block_threads} = {} CTA registers (> 65536 SM register-file limit)",
        art.name,
        art.target_sm,
        u64::from(regs) * u64::from(block_threads)
    );
    let max_smem_bytes: u32 = if art.target_sm == "sm_90a" {
        232_448
    } else {
        101_376
    };
    let total_smem = art
        .launch
        .static_smem_bytes
        .saturating_add(art.launch.dynamic_smem_bytes);
    assert!(
        total_smem <= max_smem_bytes,
        "`{}` ({}) total SMEM ({total_smem} B) exceeds hardware limit ({max_smem_bytes} B)",
        art.name,
        art.target_sm
    );
}

fn assert_dual_smt_verified(art: &SotaKernelArtifact) {
    art.spec
        .validate()
        .unwrap_or_else(|e| panic!("OpSpec invalid for `{}`: {e:?}", art.name));
    let report = verify_ptx(
        &art.ptx,
        &art.spec,
        &art.launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_eq!(
        report.verdict,
        Verdict::Pass,
        "`{}` ({}) failed 5-domain Dual-SMT verification:\ndomains={:#?}\nfailures={:#?}",
        art.name,
        art.target_sm,
        report.domains,
        report.failures
    );
    for d in [
        Domain::Contract,
        Domain::Sync,
        Domain::Memory,
        Domain::Functional,
        Domain::Numerics,
    ] {
        assert_eq!(
            report.domains.get(&d),
            Some(&DomainStatus::Pass),
            "`{}` domain {d:?} did not pass",
            art.name
        );
    }
}

fn synth_bf16_vec(len: usize, seed: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 2);
    for i in 0..len {
        let v = (((i.wrapping_mul(7).wrapping_add(seed * 13)) % 9) as f32 - 4.0) * 0.0625;
        out.extend_from_slice(&f32_to_bf16_rn(v).to_le_bytes());
    }
    out
}

fn synth_e4m3_vec(len: usize, seed: usize) -> Vec<u8> {
    // Exact E4M3fn bit encodings for {-0.5, -0.25, -0.125, 0.0, 0.125, 0.25, 0.5}:
    // E4M3 bias = 7: 0.5 -> exp=6 (0x30), 0.25 -> exp=5 (0x28), 0.125 -> exp=4 (0x20).
    const CODES: [u8; 7] = [0xb0, 0xa8, 0xa0, 0x00, 0x20, 0x28, 0x30];
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        out.push(CODES[i.wrapping_mul(5).wrapping_add(seed * 11) % CODES.len()]);
    }
    out
}

fn synth_e2m1x2_vec(len_bytes: usize, seed: usize) -> Vec<u8> {
    // Exact E2M1 nibble encodings in [-1.5, 1.5]: {-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5}.
    const NIBS: [u8; 7] = [0x0b, 0x0a, 0x09, 0x00, 0x01, 0x02, 0x03];
    let mut out = Vec::with_capacity(len_bytes);
    for i in 0..len_bytes {
        let lo = NIBS[i.wrapping_mul(3).wrapping_add(seed * 7) % NIBS.len()];
        let hi = NIBS[i.wrapping_mul(5).wrapping_add(seed * 13 + 1) % NIBS.len()];
        out.push(lo | (hi << 4));
    }
    out
}

fn synth_ue4m3_vec(len: usize, seed: usize) -> Vec<u8> {
    // Exact unsigned UE4M3 encodings in [0.125, 0.5]: {0.125, 0.25, 0.5}.
    const SCALES: [u8; 3] = [0x20, 0x28, 0x30];
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        out.push(SCALES[i.wrapping_mul(7).wrapping_add(seed * 5) % SCALES.len()]);
    }
    out
}

fn synth_f32_vec(len: usize, seed: usize, lo: f32, hi: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 4);
    for i in 0..len {
        let frac = ((i.wrapping_mul(17).wrapping_add(seed * 31)) % 17) as f32 / 16.0;
        let v = lo + frac * (hi - lo);
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn build_val_inputs(art: &SotaKernelArtifact) -> (ConcreteInputs, [u32; 3]) {
    let mut dims = BTreeMap::new();
    let mut raw_buffers = BTreeMap::new();
    let mut scalars_u64 = BTreeMap::new();
    let grid: [u32; 3] = match art.name {
        "tiled_gemm_bf16_wgmma" => {
            let (m, n, k) = (128usize, 128usize, 192usize);
            dims.insert("M".into(), m);
            dims.insert("N".into(), n);
            dims.insert("K".into(), k);
            raw_buffers.insert("a".into(), synth_bf16_vec(m * k, 1));
            raw_buffers.insert("b".into(), synth_bf16_vec(n * k, 2));
            raw_buffers.insert("c".into(), vec![0u8; m * n * 2]);
            scalars_u64.insert("k_dim".into(), k as u64);
            [2, 1, 1]
        }
        "tiled_gemm_bf16_mma" => {
            let (m, n, k) = (256usize, 128usize, 128usize);
            dims.insert("M".into(), m);
            dims.insert("N".into(), n);
            dims.insert("K".into(), k);
            raw_buffers.insert("a".into(), synth_bf16_vec(m * k, 1));
            raw_buffers.insert("b".into(), synth_bf16_vec(n * k, 2));
            raw_buffers.insert("c".into(), vec![0u8; m * n * 2]);
            scalars_u64.insert("k_dim".into(), k as u64);
            [1, 1, 1]
        }
        "tiled_gemm_nvfp4_mma" => {
            let (m, n, k_bytes) = (256usize, 128usize, 256usize);
            dims.insert("M".into(), m);
            dims.insert("N".into(), n);
            dims.insert("K_bytes".into(), k_bytes);
            raw_buffers.insert("a_codes".into(), synth_e2m1x2_vec(m * k_bytes, 21));
            raw_buffers.insert("a_scales".into(), synth_ue4m3_vec(m * (k_bytes / 8), 22));
            raw_buffers.insert("b_codes".into(), synth_e2m1x2_vec(n * k_bytes, 23));
            raw_buffers.insert("b_scales".into(), synth_ue4m3_vec(n * (k_bytes / 8), 24));
            raw_buffers.insert("tensor_scale".into(), 0.5_f32.to_le_bytes().to_vec());
            raw_buffers.insert("c".into(), vec![0u8; m * n * 2]);
            scalars_u64.insert("n_dim".into(), n as u64);
            scalars_u64.insert("k_bytes".into(), k_bytes as u64);
            [1, 1, 1]
        }
        "tiled_gemm_fp8_wgmma" => {
            let (m, n, k) = (128usize, 128usize, 256usize);
            dims.insert("M".into(), m);
            dims.insert("N".into(), n);
            dims.insert("K".into(), k);
            raw_buffers.insert("a".into(), synth_e4m3_vec(m * k, 3));
            raw_buffers.insert("b".into(), synth_e4m3_vec(n * k, 4));
            raw_buffers.insert("c".into(), vec![0u8; m * n * 2]);
            raw_buffers.insert("a_scale".into(), 0.5_f32.to_le_bytes().to_vec());
            raw_buffers.insert("b_scale".into(), 0.75_f32.to_le_bytes().to_vec());
            scalars_u64.insert("k_dim".into(), k as u64);
            [2, 1, 1]
        }
        "flash_attention_gqa_wgmma" | "flash_attention_gqa_mma" => {
            let s = if art.name == "flash_attention_gqa_mma" {
                256usize
            } else {
                128usize
            };
            let (b, hq, hkv, d) = (1usize, 4usize, 1usize, 128usize);
            dims.insert("B".into(), b);
            dims.insert("H_q".into(), hq);
            dims.insert("S".into(), s);
            dims.insert("D".into(), d);
            raw_buffers.insert("q".into(), synth_bf16_vec(b * hq * s * d, 5));
            raw_buffers.insert("k".into(), synth_bf16_vec(b * hkv * s * d, 6));
            raw_buffers.insert("v".into(), synth_bf16_vec(b * hkv * s * d, 7));
            raw_buffers.insert("out".into(), vec![0u8; b * hq * s * d * 2]);
            scalars_u64.insert("seq_len".into(), s as u64);
            let q_tiles = (s / 128) as u32;
            if art.name == "flash_attention_gqa_mma" {
                [hq as u32, b as u32, q_tiles]
            } else {
                [q_tiles, hq as u32, b as u32]
            }
        }
        "gated_delta_rule_step" => {
            let (slots, b, h, dk, dv) = (257usize, 4usize, 32usize, 64usize, 128usize);
            dims.insert("slots".into(), slots);
            dims.insert("B".into(), b);
            dims.insert("H".into(), h);
            dims.insert("D_k".into(), dk);
            dims.insert("D_v".into(), dv);
            let mut state_bytes = synth_f32_vec(6 * h * dk * dv, 8, -0.4, 0.4);
            state_bytes.resize(slots * h * dk * dv * 4, 0);
            raw_buffers.insert("state".into(), state_bytes);
            // Include null slot 0 + distinct active slots {3, 1, 5}.
            let slot_ids: [u32; 4] = [0, 3, 1, 5];
            let mut slot_bytes = Vec::with_capacity(16);
            for s in slot_ids {
                slot_bytes.extend_from_slice(&s.to_le_bytes());
            }
            raw_buffers.insert("slot_ids".into(), slot_bytes);
            raw_buffers.insert("q".into(), synth_f32_vec(b * h * dk, 9, -0.4, 0.4));
            raw_buffers.insert("k".into(), synth_f32_vec(b * h * dk, 10, -0.4, 0.4));
            raw_buffers.insert("v".into(), synth_f32_vec(b * h * dv, 11, -0.4, 0.4));
            raw_buffers.insert("g".into(), synth_f32_vec(b * h, 12, -2.0, -0.1));
            raw_buffers.insert("beta".into(), synth_f32_vec(b * h, 13, 0.1, 0.9));
            raw_buffers.insert("out".into(), vec![0u8; b * h * dv * 4]);
            scalars_u64.insert("num_slots".into(), slots as u64);
            [h as u32, b as u32, 1]
        }
        "grouped_moe_gemm_bf16_wgmma" | "grouped_moe_gemm_bf16_mma" => {
            let (m, n, k, e) = (256usize, 128usize, 256usize, 4usize);
            dims.insert("M".into(), m);
            dims.insert("N".into(), n);
            dims.insert("K".into(), k);
            dims.insert("E".into(), e);
            raw_buffers.insert("x_sorted".into(), synth_bf16_vec(m * k, 14));
            raw_buffers.insert("w".into(), synth_bf16_vec(e * n * k, 15));
            raw_buffers.insert("out".into(), vec![0u8; m * n * 2]);
            let mut eids = Vec::with_capacity(8);
            for eid in [2u32, 0u32] {
                eids.extend_from_slice(&eid.to_le_bytes());
            }
            raw_buffers.insert("tile_expert_ids".into(), eids);
            scalars_u64.insert("k_dim".into(), k as u64);
            [1, 2, 1]
        }
        other => panic!("unexpected kernel `{other}`"),
    };

    (
        ConcreteInputs {
            dims,
            raw_buffers,
            scalars_f64: BTreeMap::new(),
            scalars_u64,
        },
        grid,
    )
}

fn assert_sim_parity(art: &SotaKernelArtifact) {
    let (concrete, grid) = build_val_inputs(art);
    let expected = eval_op_spec(&art.spec, &concrete)
        .unwrap_or_else(|e| panic!("eval_op_spec failed for `{}`: {e}", art.name));

    let init_slot0: Option<(String, Vec<u8>)> = art.spec.params.iter().find_map(|p| {
        if let ParamSpec::Buffer {
            name,
            null_slot_protected: true,
            shape,
            dtype,
            ..
        } = p
        {
            let total = concrete.raw_buffers.get(name)?.len();
            let slots = *concrete.dims.get(&shape[0])?;
            let _ = dtype;
            let slot0_bytes = total / slots;
            Some((
                name.clone(),
                concrete.raw_buffers[name][..slot0_bytes].to_vec(),
            ))
        } else {
            None
        }
    });

    let sim_cfg = SimConfig {
        grid,
        block: art.launch.block,
        cluster_ctas: art.launch.cluster_ctas.max(1),
        smem_bytes: (art.launch.static_smem_bytes.next_multiple_of(1024)
            + art.launch.dynamic_smem_bytes) as usize,
        buffers: concrete.raw_buffers.clone(),
        scalars: concrete.scalars_u64.clone(),
        max_steps_per_cta: 30_000_000,
        ..Default::default()
    };
    let module = parse_ptx(&art.ptx).unwrap_or_else(|e| panic!("parse `{}`: {e:?}", art.name));
    let sim_out =
        simulate_grid_with_spec(&module, &art.spec, &art.launch, &concrete.dims, &sim_cfg)
            .unwrap_or_else(|e| panic!("simulate_grid_with_spec `{}` failed: {e}", art.name));

    for p in &art.spec.params {
        if let ParamSpec::Buffer {
            name: bname,
            dtype,
            access,
            ..
        } = p
            && matches!(access, BufferAccess::Out | BufferAccess::InOut)
        {
            let got_bytes = sim_out
                .buffers
                .get(bname)
                .unwrap_or_else(|| panic!("missing `{bname}` in `{}`", art.name));
            if let Some((ref ns_name, ref orig_slot0)) = init_slot0
                && ns_name == bname
            {
                assert_eq!(
                    &got_bytes[..orig_slot0.len()],
                    orig_slot0.as_slice(),
                    "null slot 0 of `{bname}` was mutated in `{}`!",
                    art.name
                );
            }
            let Some(exp_vals) = expected.get(bname) else {
                continue;
            };
            let tol = match dtype {
                SpecDType::F32 => 5e-3_f64,
                SpecDType::Bf16 => 3e-2_f64,
                other => panic!("unsupported output dtype `{other:?}`"),
            };
            let elem_b = dtype.elem_bytes() as usize;
            assert_eq!(got_bytes.len(), exp_vals.len() * elem_b);
            for (idx, &exp) in exp_vals.iter().enumerate() {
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
                    _ => unreachable!(),
                };
                let diff = (got - exp).abs();
                assert!(
                    diff <= tol * (1.0 + exp.abs()),
                    "`{}` `{bname}`[{idx}] mismatch: sim={got}, spec={exp}, diff={diff}",
                    art.name
                );
            }
        }
    }
}

#[test]
fn sm90a_tiled_gemm_bf16_wgmma_certified() {
    let art = sota_dsl::sm90a::all_sm90a_kernels()
        .into_iter()
        .find(|k| k.name == "tiled_gemm_bf16_wgmma")
        .expect("kernel");
    assert_ptxas_zero_spill(&art);
    assert_dual_smt_verified(&art);
    assert_sim_parity(&art);
}

#[test]
fn sm90a_tiled_gemm_fp8_wgmma_certified() {
    let art = sota_dsl::sm90a::all_sm90a_kernels()
        .into_iter()
        .find(|k| k.name == "tiled_gemm_fp8_wgmma")
        .expect("kernel");
    assert_ptxas_zero_spill(&art);
    assert_dual_smt_verified(&art);
    assert_sim_parity(&art);
}

#[test]
fn sm90a_flash_attention_gqa_wgmma_certified() {
    let art = sota_dsl::sm90a::all_sm90a_kernels()
        .into_iter()
        .find(|k| k.name == "flash_attention_gqa_wgmma")
        .expect("kernel");
    assert_ptxas_zero_spill(&art);
    assert_dual_smt_verified(&art);
    assert_sim_parity(&art);
}

#[test]
fn sm90a_gated_delta_rule_step_certified() {
    let art = sota_dsl::sm90a::all_sm90a_kernels()
        .into_iter()
        .find(|k| k.name == "gated_delta_rule_step")
        .expect("kernel");
    assert_ptxas_zero_spill(&art);
    assert_dual_smt_verified(&art);
    assert_sim_parity(&art);
}

#[test]
fn sm90a_grouped_moe_gemm_bf16_wgmma_certified() {
    let art = sota_dsl::sm90a::all_sm90a_kernels()
        .into_iter()
        .find(|k| k.name == "grouped_moe_gemm_bf16_wgmma")
        .expect("kernel");
    assert_ptxas_zero_spill(&art);
    assert_dual_smt_verified(&art);
    assert_sim_parity(&art);
}

#[test]
fn sm120a_tiled_gemm_bf16_mma_certified() {
    let art = sota_dsl::sm120a::all_sm120a_kernels()
        .into_iter()
        .find(|k| k.name == "tiled_gemm_bf16_mma")
        .expect("kernel");
    assert_ptxas_zero_spill(&art);
    assert_dual_smt_verified(&art);
    assert_sim_parity(&art);
}

#[test]
fn sm120a_tiled_gemm_nvfp4_mma_certified() {
    let art = sota_dsl::sm120a::all_sm120a_kernels()
        .into_iter()
        .find(|k| k.name == "tiled_gemm_nvfp4_mma")
        .expect("kernel");
    assert_ptxas_zero_spill(&art);
    assert_dual_smt_verified(&art);
    assert_sim_parity(&art);
}

#[test]
fn sm120a_flash_attention_gqa_mma_certified() {
    let art = sota_dsl::sm120a::all_sm120a_kernels()
        .into_iter()
        .find(|k| k.name == "flash_attention_gqa_mma")
        .expect("kernel");
    assert_ptxas_zero_spill(&art);
    assert_dual_smt_verified(&art);
    assert_sim_parity(&art);
}

#[test]
fn sm120a_gated_delta_rule_step_certified() {
    let art = sota_dsl::sm120a::all_sm120a_kernels()
        .into_iter()
        .find(|k| k.name == "gated_delta_rule_step")
        .expect("kernel");
    assert_ptxas_zero_spill(&art);
    assert_dual_smt_verified(&art);
    assert_sim_parity(&art);
}

#[test]
fn state_reads_must_not_alias_an_earlier_loop_iteration() {
    let art = sota_dsl::sm120a::all_sm120a_kernels()
        .into_iter()
        .find(|k| k.name == "gated_delta_rule_step")
        .expect("kernel");
    // Truncate the block index to two bits, so the final four updates
    // read the slots already written by the first four iterations.
    let ptx = art
        .ptx
        .replace("and.b32 %r30, %r29, 7;", "and.b32 %r30, %r29, 3;");
    assert_ne!(ptx, art.ptx);
    let result = verify_ptx(
        &ptx,
        &art.spec,
        &art.launch,
        &VerifyConfig::all_domains(SolverMode::Dual),
    );
    assert_ne!(result.verdict, Verdict::Pass);
    assert!(
        result.failures.iter().any(|d| {
            d.code == "UnprovedStateUpdate" && d.message.contains("across iterations")
        }),
        "{result:#?}"
    );
}

#[test]
fn sm120a_grouped_moe_gemm_bf16_mma_certified() {
    let art = sota_dsl::sm120a::all_sm120a_kernels()
        .into_iter()
        .find(|k| k.name == "grouped_moe_gemm_bf16_mma")
        .expect("kernel");
    assert_ptxas_zero_spill(&art);
    assert_dual_smt_verified(&art);
    assert_sim_parity(&art);
}

fn verikernel_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("verikernel root")
        .to_path_buf()
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn expected_corpus_files(art: &SotaKernelArtifact) -> (String, String, String) {
    let ptx = art.ptx.clone();
    let mut spec_json = serde_json::to_string_pretty(&art.spec).expect("serialize spec");
    spec_json.push('\n');
    let mut launch_json = serde_json::to_string_pretty(&art.launch).expect("serialize launch");
    launch_json.push('\n');
    (ptx, spec_json, launch_json)
}

#[test]
fn sota_corpora_checked_in_and_byte_synced() {
    let root = verikernel_root();
    let export = std::env::var("VERIKERNEL_EXPORT_SOTA_CORPORA").as_deref() == Ok("1");
    let groups: [(&str, Vec<SotaKernelArtifact>); 2] = [
        ("sota_sm90a", sota_dsl::sm90a::all_sm90a_kernels()),
        ("sota_sm120a", sota_dsl::sm120a::all_sm120a_kernels()),
    ];
    for (dir_name, artifacts) in groups {
        assert_eq!(
            artifacts.len(),
            5,
            "{dir_name} must contain 5 flagship kernels"
        );
        for art in artifacts {
            let dir = root.join("corpus").join(dir_name).join(art.name);
            let (exp_ptx, exp_spec, exp_launch) = expected_corpus_files(&art);
            if export {
                std::fs::create_dir_all(&dir).expect("mkdir corpus entry");
                std::fs::write(dir.join("kernel.ptx"), &exp_ptx).expect("write kernel.ptx");
                std::fs::write(dir.join("spec.json"), &exp_spec).expect("write spec.json");
                std::fs::write(dir.join("launch.json"), &exp_launch).expect("write launch.json");
            }
            let got_ptx = std::fs::read_to_string(dir.join("kernel.ptx"))
                .unwrap_or_else(|e| panic!("missing {dir_name}/{}/kernel.ptx: {e}", art.name));
            let got_spec = std::fs::read_to_string(dir.join("spec.json"))
                .unwrap_or_else(|e| panic!("missing {dir_name}/{}/spec.json: {e}", art.name));
            let got_launch = std::fs::read_to_string(dir.join("launch.json"))
                .unwrap_or_else(|e| panic!("missing {dir_name}/{}/launch.json: {e}", art.name));
            assert_eq!(
                got_ptx, exp_ptx,
                "{dir_name}/{}/kernel.ptx out of sync with DSL emitter",
                art.name
            );
            assert_eq!(
                got_spec, exp_spec,
                "{dir_name}/{}/spec.json out of sync with DSL emitter",
                art.name
            );
            assert_eq!(
                got_launch, exp_launch,
                "{dir_name}/{}/launch.json out of sync with DSL emitter",
                art.name
            );
            let parsed_spec = OpSpec::from_json_str(&got_spec).expect("parse checked-in spec");
            parsed_spec.validate().unwrap_or_else(|e| {
                panic!("invalid checked-in {dir_name}/{} spec: {e:?}", art.name)
            });
            let parsed_launch =
                LaunchBinding::from_json_str(&got_launch).expect("parse checked-in launch");
            assert_eq!(parsed_launch.entry, art.launch.entry);
            assert_eq!(parsed_launch.target_sm, art.target_sm);
        }
    }
}

#[test]
fn sota_silicon_reports_verified() {
    let root = verikernel_root();
    let data_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let targets: [(&str, &str, Vec<&str>); 2] = [
        (
            "sota_sm90a",
            "sm90a_sota_hw_report.json",
            sota_dsl::sm90a::all_sm90a_kernels()
                .into_iter()
                .map(|a| a.name)
                .collect(),
        ),
        (
            "sota_sm120a",
            "sm120_sota_hw_report.json",
            sota_dsl::sm120a::all_sm120a_kernels()
                .into_iter()
                .map(|a| a.name)
                .collect(),
        ),
    ];

    for (corpus_dir, report_file, expected_kernels) in targets {
        let report_path = data_dir.join(report_file);
        let raw = std::fs::read_to_string(&report_path)
            .unwrap_or_else(|e| panic!("missing silicon report {}: {e}", report_path.display()));
        let doc: serde_json::Value = serde_json::from_str(&raw)
            .unwrap_or_else(|e| panic!("invalid JSON in {}: {e}", report_path.display()));
        let kernels = doc["kernels"]
            .as_array()
            .unwrap_or_else(|| panic!("missing `kernels` array in {}", report_path.display()));
        assert_eq!(
            kernels.len(),
            expected_kernels.len(),
            "{report_file} must report all {} flagship kernels",
            expected_kernels.len()
        );
        let mut by_name = BTreeMap::new();
        for entry in kernels {
            let kname = entry["name"]
                .as_str()
                .unwrap_or_else(|| panic!("missing kernel name in {report_file}"));
            by_name.insert(kname.to_string(), entry);
        }
        for kname in expected_kernels {
            let entry = by_name
                .get(kname)
                .unwrap_or_else(|| panic!("{report_file} missing kernel `{kname}`"));
            let ptx_path = root
                .join("corpus")
                .join(corpus_dir)
                .join(kname)
                .join("kernel.ptx");
            let ptx_bytes = std::fs::read(&ptx_path)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", ptx_path.display()));
            let expected_sha = sha256_hex(&ptx_bytes);
            assert_eq!(
                entry["ptx_sha256"].as_str(),
                Some(expected_sha.as_str()),
                "{report_file} `{kname}` ptx_sha256 mismatch against checked-in corpus"
            );
            assert_eq!(
                entry["parity_ok"].as_bool(),
                Some(true),
                "{report_file} `{kname}` failed live silicon parity check"
            );
            let ratio = entry["sota_ratio"]
                .as_f64()
                .unwrap_or_else(|| panic!("{report_file} `{kname}` missing numeric sota_ratio"));
            assert!(
                ratio >= 0.95,
                "{report_file} `{kname}` sota_ratio {ratio:.4} is below 0.95 gate"
            );
        }
    }
}
