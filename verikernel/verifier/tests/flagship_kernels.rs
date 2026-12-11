#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::process::Command;
use verikernel::ptx::parse_ptx;
use verikernel::sim::numerics::{bf16_to_f32, f16_to_f32, f32_to_bf16_rn, f32_to_f16_rn};
use verikernel::sim::{SimConfig, simulate_grid};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    BufferAccess, ConcreteInputs, LaunchBinding, OpSpec, ParamSpec, SpecDType, eval_op_spec,
};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, verify_ptx};
use verikernel_dsl::flagship::all_flagship_kernels;

struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32_unit(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        bits * 2.0 - 1.0
    }
}

fn choose_dims(spec: &OpSpec) -> BTreeMap<String, usize> {
    let mut dims = BTreeMap::new();
    for (name, b) in &spec.dims {
        let v = if let Some(eq) = b.eq {
            eq as usize
        } else {
            let lo = b.min.unwrap_or(1) as usize;
            let hi = b.max.unwrap_or(16).min(16) as usize;
            let target = match name.as_str() {
                "T" => 10,
                "tokens" => 5,
                "slots" => 6,
                "N" => 4,
                _ => 4,
            };
            target.clamp(lo, hi.max(lo))
        };
        dims.insert(name.clone(), v);
    }
    dims
}

fn resolve_grid_dim(tok: &str, dims: &BTreeMap<String, usize>) -> u32 {
    if let Ok(v) = tok.trim().parse::<u32>() {
        return v;
    }
    *dims.get(tok.trim()).expect("resolve grid dim") as u32
}

fn verify_sim_parity(name: &str, ptx: &str, spec: &OpSpec, launch: &LaunchBinding) {
    let module = parse_ptx(ptx).unwrap_or_else(|e| panic!("parse flagship `{name}`: {e:?}"));
    let dims = choose_dims(spec);
    let mut rng = DetRng::new(0x0f1a_65a1_0007 ^ (name.len() as u64));

    let mut concrete = ConcreteInputs {
        dims: dims.clone(),
        raw_buffers: BTreeMap::new(),
        scalars_f64: BTreeMap::new(),
        scalars_u64: BTreeMap::new(),
    };
    let mut sim_cfg = SimConfig {
        grid: [
            resolve_grid_dim(&launch.grid[0], &dims),
            resolve_grid_dim(&launch.grid[1], &dims),
            resolve_grid_dim(&launch.grid[2], &dims),
        ],
        block: launch.block,
        cluster_ctas: launch.cluster_ctas,
        smem_bytes: ((launch.static_smem_bytes + launch.dynamic_smem_bytes) as usize).max(4096),
        pdl_enabled: launch.pdl,
        pdl_dependent_params: launch
            .pdl_dependent
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>(),
        buffers: BTreeMap::new(),
        scalars: BTreeMap::new(),
        max_steps_per_cta: 300_000,
    };

    let mut saved_null_slot_bytes: Option<Vec<u8>> = None;
    const E4M3_POOL: [u8; 8] = [0x38, 0x3c, 0x34, 0x30, 0xb8, 0xb4, 0xb0, 0x28];
    const UE4M3_POOL: [u8; 4] = [0x38, 0x30, 0x3c, 0x40];
    const UE8M0_POOL: [u8; 3] = [126, 127, 128];

    for p in &spec.params {
        match p {
            ParamSpec::Buffer {
                name: bname,
                dtype,
                shape,
                access,
                null_slot_protected,
            } => {
                let mut total_elems: usize = 1;
                for tok in shape {
                    let d = tok
                        .trim()
                        .parse::<usize>()
                        .unwrap_or_else(|_| *dims.get(tok.trim()).expect("dim"));
                    total_elems *= d;
                }
                let elem_b = dtype.elem_bytes() as usize;
                let mut bytes = vec![0u8; total_elems * elem_b];
                if matches!(access, BufferAccess::In | BufferAccess::InOut) {
                    if bname == "slot_ids" {
                        let slots = *dims.get("slots").unwrap_or(&4);
                        for i in 0..total_elems {
                            let s = if i == 0 {
                                0u32
                            } else {
                                ((i % (slots - 1)) + 1) as u32
                            };
                            bytes[i * 4..(i + 1) * 4].copy_from_slice(&s.to_le_bytes());
                        }
                    } else if bname == "positions" {
                        for i in 0..total_elems {
                            let pos = (i % 3) as u32;
                            bytes[i * 4..(i + 1) * 4].copy_from_slice(&pos.to_le_bytes());
                        }
                    } else if bname == "tensor_scale" {
                        let ts = 0.75_f32;
                        bytes[0..4].copy_from_slice(&ts.to_le_bytes());
                    } else {
                        for i in 0..total_elems {
                            let v = rng.next_f32_unit() * 0.75;
                            match dtype {
                                SpecDType::F32 => {
                                    bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                                }
                                SpecDType::Bf16 => {
                                    let b16 = f32_to_bf16_rn(v);
                                    bytes[i * 2..(i + 1) * 2].copy_from_slice(&b16.to_le_bytes());
                                }
                                SpecDType::F16 => {
                                    let h16 = f32_to_f16_rn(v);
                                    bytes[i * 2..(i + 1) * 2].copy_from_slice(&h16.to_le_bytes());
                                }
                                SpecDType::E2m1x2 => {
                                    let lo = (rng.next_u64() & 0x0f) as u8;
                                    let hi = ((rng.next_u64() >> 4) & 0x0f) as u8;
                                    bytes[i] = lo | (hi << 4);
                                }
                                SpecDType::E4m3 => {
                                    bytes[i] =
                                        E4M3_POOL[(rng.next_u64() as usize) % E4M3_POOL.len()];
                                }
                                SpecDType::Ue4m3 => {
                                    bytes[i] =
                                        UE4M3_POOL[(rng.next_u64() as usize) % UE4M3_POOL.len()];
                                }
                                SpecDType::Ue8m0 => {
                                    bytes[i] =
                                        UE8M0_POOL[(rng.next_u64() as usize) % UE8M0_POOL.len()];
                                }
                                SpecDType::U32 => {
                                    let u = (rng.next_u64() % 7) as u32;
                                    bytes[i * 4..(i + 1) * 4].copy_from_slice(&u.to_le_bytes());
                                }
                                other => {
                                    panic!(
                                        "unsupported input dtype `{other:?}` in flagship `{name}`"
                                    )
                                }
                            }
                        }
                    }
                    if *null_slot_protected && shape.len() >= 2 {
                        let row_bytes = (total_elems / dims[&shape[0]]) * elem_b;
                        saved_null_slot_bytes = Some(bytes[..row_bytes].to_vec());
                    }
                }
                concrete.raw_buffers.insert(bname.clone(), bytes.clone());
                sim_cfg.buffers.insert(bname.clone(), bytes);
            }
            ParamSpec::Scalar {
                name: sname,
                binds_dim,
                ..
            } => {
                let val = binds_dim
                    .as_ref()
                    .and_then(|d| dims.get(d).copied())
                    .unwrap_or(1) as u64;
                concrete.scalars_u64.insert(sname.clone(), val);
                sim_cfg.scalars.insert(sname.clone(), val);
            }
        }
    }

    let expected = eval_op_spec(spec, &concrete)
        .unwrap_or_else(|e| panic!("eval_op_spec failed for flagship `{name}`: {e}"));
    let sim_out = simulate_grid(&module, &launch.entry, &sim_cfg)
        .unwrap_or_else(|e| panic!("simulate_grid failed for flagship `{name}`: {e}"));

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
            let got_bytes = sim_out
                .buffers
                .get(bname)
                .unwrap_or_else(|| panic!("missing output `{bname}` in flagship `{name}`"));
            if *null_slot_protected && let Some(ref orig_slot0) = saved_null_slot_bytes {
                assert_eq!(
                    &got_bytes[..orig_slot0.len()],
                    orig_slot0.as_slice(),
                    "null slot 0 of `{bname}` was mutated in flagship `{name}`!"
                );
            }
            let Some(exp_vals) = expected.get(bname) else {
                continue;
            };
            let tol = match dtype {
                SpecDType::F32 => 5e-4_f64,
                SpecDType::Bf16 | SpecDType::F16 => 2e-2_f64,
                other => panic!("unsupported output dtype `{other:?}` in flagship `{name}`"),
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
                    SpecDType::F16 => f64::from(f16_to_f32(u16::from_le_bytes([
                        got_bytes[idx * 2],
                        got_bytes[idx * 2 + 1],
                    ]))),
                    other => panic!("unsupported output dtype `{other:?}` in flagship `{name}`"),
                };
                let diff = (got - exp).abs();
                assert!(
                    diff <= tol * (1.0 + exp.abs()),
                    "flagship `{name}` `{bname}`[{idx}] mismatch: sim={got}, spec={exp}, diff={diff}"
                );
            }
        }
    }
}

fn verify_ptxas_zero_spills(name: &str, ptx_path: &std::path::Path) {
    let pid = std::process::id();
    let out_cubin = std::env::temp_dir().join(format!("verikernel_flagship_{name}_{pid}.cubin"));
    let output = Command::new("ptxas")
        .args([
            "-O3",
            "-arch=sm_120a",
            "-v",
            "--warn-on-spills",
            ptx_path.to_str().expect("utf8 ptx path"),
            "-o",
            out_cubin.to_str().expect("utf8 cubin path"),
        ])
        .output()
        .expect("ptxas must be installed in verification container");
    let _ = std::fs::remove_file(&out_cubin);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "ptxas -O3 -arch=sm_120a failed on flagship `{name}`:\n{stderr}"
    );
    assert!(
        stderr.contains("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"),
        "flagship `{name}` reported register spills or stack frame:\n{stderr}"
    );
}

fn flagship_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../corpus/flagship")
        .join(name)
}

fn load_flagship_bundle(name: &str) -> (String, OpSpec, LaunchBinding) {
    let dir = flagship_dir(name);
    let ptx = std::fs::read_to_string(dir.join("kernel.ptx"))
        .unwrap_or_else(|e| panic!("read `{name}` kernel.ptx: {e}"));
    let spec_str = std::fs::read_to_string(dir.join("spec.json"))
        .unwrap_or_else(|e| panic!("read `{name}` spec.json: {e}"));
    let launch_str = std::fs::read_to_string(dir.join("launch.json"))
        .unwrap_or_else(|e| panic!("read `{name}` launch.json: {e}"));
    let spec = OpSpec::from_json_str(&spec_str).expect("valid flagship spec");
    let launch = LaunchBinding::from_json_str(&launch_str).expect("valid flagship launch");
    (ptx, spec, launch)
}

fn replace_once(src: &str, needle: &str, replacement: &str, label: &str) -> String {
    assert!(
        src.contains(needle),
        "mutation `{label}` could not locate pattern `{needle}` in PTX:\n{src}"
    );
    src.replacen(needle, replacement, 1)
}

#[test]
fn flagship_sm120a_kernels_pass_dual_smt_sim_parity_and_ptxas_zero_spills() {
    let emitted = all_flagship_kernels();
    assert_eq!(emitted.len(), 8, "expected 8 flagship sm_120a kernels");

    let flagship_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../corpus/flagship");
    let update_mode = std::env::var("VERIKERNEL_UPDATE_FLAGSHIP").as_deref() == Ok("1");

    if update_mode {
        for k in &emitted {
            let dir = flagship_root.join(k.name);
            std::fs::create_dir_all(&dir).expect("create kernel dir");
            std::fs::write(dir.join("kernel.ptx"), &k.ptx).expect("write kernel.ptx");
        }
    }

    let manifest_raw = std::fs::read_to_string(flagship_root.join("manifest.json"))
        .expect("missing flagship manifest.json");
    let manifest_names: Vec<String> =
        serde_json::from_str(&manifest_raw).expect("valid flagship manifest.json");
    let expected_names: Vec<String> = emitted.iter().map(|k| k.name.to_string()).collect();
    assert_eq!(manifest_names, expected_names, "flagship manifest mismatch");

    let cfg = VerifyConfig::all_domains(SolverMode::Dual);

    for k in &emitted {
        let dir = flagship_root.join(k.name);
        let ptx_path = dir.join("kernel.ptx");
        let disk_ptx = std::fs::read_to_string(&ptx_path)
            .unwrap_or_else(|e| panic!("missing checked-in `{}` kernel.ptx: {e}", k.name));
        let disk_spec = std::fs::read_to_string(dir.join("spec.json"))
            .unwrap_or_else(|e| panic!("missing checked-in `{}` spec.json: {e}", k.name));
        let disk_launch = std::fs::read_to_string(dir.join("launch.json"))
            .unwrap_or_else(|e| panic!("missing checked-in `{}` launch.json: {e}", k.name));

        // 1. Checked-in PTX & static SMEM must match isolated pure-std DSL output byte-for-byte.
        assert_eq!(
            disk_ptx, k.ptx,
            "checked-in kernel.ptx drifted for `{}`",
            k.name
        );

        let spec = OpSpec::from_json_str(&disk_spec)
            .unwrap_or_else(|e| panic!("invalid flagship spec `{}`: {e}", k.name));
        let launch = LaunchBinding::from_json_str(&disk_launch)
            .unwrap_or_else(|e| panic!("invalid flagship launch `{}`: {e}", k.name));
        assert_eq!(
            launch.static_smem_bytes, k.static_smem_bytes,
            "launch.static_smem_bytes drifted for `{}`",
            k.name
        );

        // 2. Real CUDA 13.0 ptxas -O3 -arch=sm_120a with ZERO register spills / stack frame.
        verify_ptxas_zero_spills(k.name, &ptx_path);

        // 3. Full 5-domain dual-SMT (Z3 ∧ CVC5) formal verification of raw untrusted PTX.
        let rep = verify_ptx(&disk_ptx, &spec, &launch, &cfg);
        assert_eq!(
            rep.verdict,
            Verdict::Pass,
            "flagship `{}` failed dual-SMT verification:\nfailures={:#?}",
            k.name,
            rep.failures
        );

        // 4. Deterministic CPU simulation parity against pure mathematical `eval_op_spec`.
        verify_sim_parity(k.name, &disk_ptx, &spec, &launch);
    }
}

#[test]
fn flagship_negative_mutations_fail_closed() {
    let cfg = VerifyConfig::all_domains(SolverMode::Dual);

    // 1. Constant-K warp GEMV (replaces `%tid.x` with `0`).
    {
        let (ptx, spec, launch) = load_flagship_bundle("decode_gemv_bf16_pdl");
        let bad = replace_once(
            &ptx,
            "mov.u32 %r2, %tid.x;",
            "mov.u32 %r2, 0;",
            "const_k_gemv",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_ne!(
            rep.verdict,
            Verdict::Pass,
            "const-K warp GEMV must not pass"
        );
        assert_ne!(rep.domain_status(Domain::Functional), DomainStatus::Pass);
    }

    // 2. Constant-K split-K cluster GEMV (replaces `mad.lo.u32 k_col, rank, 32, tid` with `0`).
    {
        let (ptx, spec, launch) = load_flagship_bundle("cluster_decode_gemv_dsmem");
        let bad = replace_once(
            &ptx,
            "mad.lo.u32 %r4, %r3, 32, %r2;",
            "mov.u32 %r4, 0;",
            "const_k_split_k",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_ne!(
            rep.verdict,
            Verdict::Pass,
            "const-K split-K GEMV must not pass"
        );
        assert_ne!(rep.domain_status(Domain::Functional), DomainStatus::Pass);
    }

    // 3. Constant-column RMSNorm (`x` and `r` read col 0 while `y` still writes all 32 cols).
    {
        let (ptx, spec, launch) = load_flagship_bundle("residual_rmsnorm_bf16");
        let bad = replace_once(
            &ptx,
            "add.u64 %rd6, %rd0, %rd5;\n    add.u64 %rd7, %rd1, %rd5;",
            "add.u64 %rd6, %rd0, %rd4;\n    add.u64 %rd7, %rd1, %rd4;",
            "const_col_rmsnorm",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_ne!(
            rep.verdict,
            Verdict::Pass,
            "const-col RMSNorm must not pass"
        );
        assert_ne!(rep.domain_status(Domain::Functional), DomainStatus::Pass);
    }

    // 4. Cluster DSMEM `mapa` self-send (`peer_rank = rank` instead of `1 - rank`).
    {
        let (ptx, spec, launch) = load_flagship_bundle("cluster_decode_gemv_dsmem");
        let bad = replace_once(
            &ptx,
            "sub.u32 %r7, %r6, %r3;",
            "mov.u32 %r7, %r3;",
            "mapa_self_send",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_ne!(rep.verdict, Verdict::Pass, "mapa self-send must not pass");
        assert_ne!(rep.domain_status(Domain::Functional), DomainStatus::Pass);
    }

    // 5. Cluster DSMEM `mapa` out-of-bounds target CTA rank (`peer_rank = 99`) -> Memory witness.
    {
        let (ptx, spec, launch) = load_flagship_bundle("cluster_decode_gemv_dsmem");
        let bad = replace_once(
            &ptx,
            "sub.u32 %r7, %r6, %r3;",
            "mov.u32 %r7, 99;",
            "mapa_oob_rank",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_eq!(rep.verdict, Verdict::Fail, "OOB mapa rank must fail");
        assert_eq!(rep.domain_status(Domain::Memory), DomainStatus::Fail);
        assert!(
            rep.failures
                .iter()
                .any(|f| f.code == "ClusterRankOutOfBounds" && !f.witness.is_empty()),
            "expected ClusterRankOutOfBounds with witness, got: {:?}",
            rep.failures
        );
    }

    // 6. Cluster DSMEM `st.async.shared::cluster` payload vs mbarrier rank disagreement -> Sync fail.
    {
        let (ptx, spec, launch) = load_flagship_bundle("cluster_decode_gemv_dsmem");
        let bad = replace_once(
            &ptx,
            "mapa.shared::cluster.u32 %r12, %r11, %r7;",
            "mapa.shared::cluster.u32 %r12, %r11, %r3;",
            "mapa_mbar_rank_mismatch",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_eq!(
            rep.verdict,
            Verdict::Fail,
            "mismatched payload/mbar rank must fail"
        );
        assert_eq!(rep.domain_status(Domain::Sync), DomainStatus::Fail);
    }

    // 7. Tiled GEMM dropped second MMA (`stage1` omitted -> only `[0, 16)` covered).
    {
        let (ptx, spec, launch) = load_flagship_bundle("tiled_gemm_bf16");
        let mma_line = ptx
            .lines()
            .filter(|l| l.contains("mma.sync.aligned.m16n8k16"))
            .nth(1)
            .expect("second mma line")
            .to_string();
        let bad = replace_once(
            &ptx,
            &mma_line,
            "    // dropped second mma",
            "drop_stage1_mma",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_eq!(rep.verdict, Verdict::Fail, "dropped stage1 MMA must fail");
        assert_eq!(rep.domain_status(Domain::Functional), DomainStatus::Fail);
    }

    // 8. Tiled GEMM duplicate `stage0` accumulation (`[0, 16)` accumulated twice).
    {
        let (ptx, spec, launch) = load_flagship_bundle("tiled_gemm_bf16");
        let ldmat_lines: Vec<&str> = ptx
            .lines()
            .filter(|l| l.contains("ldmatrix.sync.aligned"))
            .collect();
        assert_eq!(ldmat_lines.len(), 2);
        let s0_bracket = ldmat_lines[0].rsplit('[').next().expect("s0 addr");
        let s1_bracket = ldmat_lines[1].rsplit('[').next().expect("s1 addr");
        let mut bad = replace_once(
            &ptx,
            ldmat_lines[1],
            &ldmat_lines[1].replace(s1_bracket, s0_bracket),
            "dup_stage0_ldmatrix",
        );
        bad = replace_once(
            &bad,
            "add.u64 %rd18, %rd17, 32;",
            "add.u64 %rd18, %rd17, 0;",
            "dup_stage0_b_off",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_ne!(
            rep.verdict,
            Verdict::Pass,
            "duplicate stage0 MMA must not pass"
        );
        assert_ne!(rep.domain_status(Domain::Functional), DomainStatus::Pass);
    }

    // 9. Tiled GEMM wrong lane-split predicate (`lane < 8` instead of `lane < 16`).
    {
        let (ptx, spec, launch) = load_flagship_bundle("tiled_gemm_bf16");
        let bad = replace_once(
            &ptx,
            "setp.lt.u32 %p0, %r4, 16;",
            "setp.lt.u32 %p0, %r4, 8;",
            "wrong_lane_split",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_ne!(
            rep.verdict,
            Verdict::Pass,
            "wrong lane < 8 split must not pass"
        );
        assert_ne!(rep.domain_status(Domain::Functional), DomainStatus::Pass);
    }

    // 10. Tiled GEMM under-aligned `.shared .align 16` with `Xor128B` swizzle -> Memory fail.
    {
        let (ptx, spec, launch) = load_flagship_bundle("tiled_gemm_bf16");
        let bad = replace_once(
            &ptx,
            ".shared .align 128 .b8 stage0[4096];",
            ".shared .align 16 .b8 stage0[4096];",
            "low_align_swizzle",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_eq!(rep.verdict, Verdict::Fail, "align 16 Xor128B must fail");
        assert_eq!(rep.domain_status(Domain::Memory), DomainStatus::Fail);
    }

    // 11. NVFP4 dropped `b0 * 8` on `sfa_row` (`sfa_row = a_row0`) -> Numerics & Functional fail.
    {
        let (ptx, spec, launch) = load_flagship_bundle("block_scaled_gemm_nvfp4");
        let bad = replace_once(
            &ptx,
            "mad.lo.u32 %r16, %r7, 8, %r8;",
            "mov.u32 %r16, %r8;",
            "nvfp4_drop_b0_8",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_eq!(rep.verdict, Verdict::Fail, "dropped b0*8 on sfa must fail");
        assert_eq!(rep.domain_status(Domain::Numerics), DomainStatus::Fail);
        assert_ne!(rep.domain_status(Domain::Functional), DomainStatus::Pass);
    }

    // 12. NVFP4 swapped `a1` and `a2` fragment registers in MMA tuple -> Functional fail.
    {
        let (ptx, spec, launch) = load_flagship_bundle("block_scaled_gemm_nvfp4");
        let bad = replace_once(
            &ptx,
            "{%r10, %r11, %r12, %r13}",
            "{%r10, %r12, %r11, %r13}",
            "nvfp4_swap_a1_a2",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_ne!(
            rep.verdict,
            Verdict::Pass,
            "swapped A1/A2 MMA must not pass"
        );
        assert_ne!(rep.domain_status(Domain::Functional), DomainStatus::Pass);
    }

    // 13. NVFP4 duplicated `d[0]` output store into slot 1 (`[addr + 4]`) -> Functional fail.
    {
        let (ptx, spec, launch) = load_flagship_bundle("block_scaled_gemm_nvfp4");
        let bad = replace_once(
            &ptx,
            "st.global.f32 [%rd24], %f6;",
            "st.global.f32 [%rd24], %f5;",
            "nvfp4_dup_d0_store",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_eq!(
            rep.verdict,
            Verdict::Fail,
            "duplicated d[0] store must fail"
        );
        assert_eq!(rep.domain_status(Domain::Functional), DomainStatus::Fail);
    }

    // 14. NVFP4 corrupted `c[1]` initial accumulator (`1.0` instead of `0.0`) -> Functional fail.
    {
        let (ptx, spec, launch) = load_flagship_bundle("block_scaled_gemm_nvfp4");
        let bad = replace_once(
            &ptx,
            "mov.f32 %f1, 0f00000000;",
            "mov.f32 %f1, 0f3f800000;",
            "nvfp4_corrupt_c1",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_ne!(
            rep.verdict,
            Verdict::Pass,
            "corrupted c[1] accumulator must not pass"
        );
        assert_ne!(rep.domain_status(Domain::Functional), DomainStatus::Pass);
    }

    // 15. MXFP8 non-zero scale selector `{1, 0}` -> Functional fail.
    {
        let (ptx, spec, launch) = load_flagship_bundle("block_scaled_gemm_mxfp8");
        let bad = replace_once(&ptx, "{0, 0}", "{1, 0}", "mxfp8_bad_selector");
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_ne!(
            rep.verdict,
            Verdict::Pass,
            "non-zero scale selector must not pass"
        );
        assert_ne!(rep.domain_status(Domain::Functional), DomainStatus::Pass);
    }

    // 16. RMSNorm `bf16` -> `cvt.f32.f16` dtype punning -> Numerics fail.
    {
        let (ptx, spec, launch) = load_flagship_bundle("residual_rmsnorm_bf16");
        let bad = replace_once(
            &ptx,
            "cvt.f32.bf16 %f0, %h0;",
            "cvt.f32.f16 %f0, %h0;",
            "bf16_cvt_f16_pun",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_eq!(
            rep.verdict,
            Verdict::Fail,
            "bf16->f16 dtype punning must fail"
        );
        assert_eq!(rep.domain_status(Domain::Numerics), DomainStatus::Fail);
    }

    // 17. Online Softmax `max.NaN.f32` replacing `max.f32` -> Numerics fail.
    {
        let (ptx, spec, launch) = load_flagship_bundle("online_softmax_swa_attn_bf16");
        let bad = replace_once(&ptx, "max.f32", "max.NaN.f32", "max_nan_softmax");
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_eq!(
            rep.verdict,
            Verdict::Fail,
            "max.NaN.f32 in online softmax must fail"
        );
        assert_eq!(rep.domain_status(Domain::Numerics), DomainStatus::Fail);
    }

    // 18. Tiled GEMM dropped `else` half-tile `cp.async` -> Functional fail.
    {
        let (ptx, spec, launch) = load_flagship_bundle("tiled_gemm_bf16");
        let bad = replace_once(
            &ptx,
            "cp.async.cg.shared.global [%r12], [%rd9], 16;",
            "// dropped hi-half cp.async",
            "drop_else_half_tile",
        );
        let rep = verify_ptx(&bad, &spec, &launch, &cfg);
        assert_ne!(
            rep.verdict,
            Verdict::Pass,
            "dropped hi-half cp.async must not pass"
        );
        assert_ne!(rep.domain_status(Domain::Functional), DomainStatus::Pass);
    }

    // 19. Shared-memory NaN laundering (`ld.shared.f32` fed into `rsqrt` after `x*x`) -> Numerics fail.
    {
        let (ptx, spec, launch) = load_flagship_bundle("residual_rmsnorm_bf16");
        let mut bad = replace_once(
            &ptx,
            ".reg .f32 %f<16>;",
            ".reg .f32 %f<16>;\n    .shared .align 16 .f32 scratch[32];",
            "smem_launder_decl",
        );
        bad = replace_once(
            &bad,
            "add.f32 %f3, %f0, %f1;",
            "st.shared.f32 [scratch], %f0;\n    bar.sync 0;\n    ld.shared.f32 %f3, [scratch];",
            "smem_launder_load",
        );
        let mut l2 = launch.clone();
        l2.static_smem_bytes = 128;
        let rep = verify_ptx(&bad, &spec, &l2, &cfg);
        assert_eq!(
            rep.verdict,
            Verdict::Fail,
            "ld.shared NaN laundering must fail"
        );
        assert_eq!(rep.domain_status(Domain::Numerics), DomainStatus::Fail);
    }
}
