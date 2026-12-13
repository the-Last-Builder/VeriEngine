#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod common;
mod flagship_dsl;

use flagship_dsl::all_flagship_kernels;
use std::path::PathBuf;
use std::process::Command;
use verikernel::hw_numerics::{bf16_to_f32, f16_to_f32};
use verikernel::ptx::parse_ptx;
use verikernel::sim::simulate_grid;
use verikernel::smt::SolverMode;
use verikernel::spec::{BufferAccess, LaunchBinding, OpSpec, ParamSpec, SpecDType, eval_op_spec};
use verikernel::verify::{Domain, DomainStatus, Verdict, VerifyConfig, verify_ptx};

fn verify_sim_parity(name: &str, ptx: &str, spec: &OpSpec, launch: &LaunchBinding) {
    let module = parse_ptx(ptx).unwrap_or_else(|e| panic!("parse flagship `{name}`: {e:?}"));
    let fixture = common::synthesize_flagship_inputs(name, spec, launch);

    let expected = eval_op_spec(spec, &fixture.concrete)
        .unwrap_or_else(|e| panic!("eval_op_spec failed for flagship `{name}`: {e}"));
    let sim_out = simulate_grid(&module, &launch.entry, &fixture.sim_cfg)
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
            if *null_slot_protected
                && let Some((ref ns_name, ref orig_slot0)) = fixture.initial_null_slot_bytes
                && ns_name == bname
            {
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

fn load_flagship_bundle(name: &str) -> (String, OpSpec, LaunchBinding) {
    let (_, ptx, spec, launch) = common::load_flagship_artifacts(name);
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

    let manifest_names = common::flagship_manifest();
    let expected_names: Vec<String> = emitted.iter().map(|k| k.name.to_string()).collect();
    assert_eq!(manifest_names, expected_names, "flagship manifest mismatch");

    let cfg = VerifyConfig::all_domains(SolverMode::Dual);

    for k in &emitted {
        let (dir, disk_ptx, spec, launch) = common::load_flagship_artifacts(k.name);
        let ptx_path = dir.join("kernel.ptx");

        // 1. Checked-in PTX & static SMEM must match isolated pure-std DSL output byte-for-byte.
        assert_eq!(
            disk_ptx, k.ptx,
            "checked-in kernel.ptx drifted for `{}`",
            k.name
        );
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
