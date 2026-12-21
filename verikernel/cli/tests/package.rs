#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod collective_p2p;
mod decode_sota;
mod indexed_ops;
mod step_cert;
mod tiled_sota;
mod verigraph_binder;
mod word_access;

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use verikernel::{Launch, Projection, SwizzleKind, TargetArch, build};
use verikernel_check::{Verdict, verify};
use verikernel_cli::{
    DTypeJson, DimExprJson, KernelArgJson, LaunchActionJson, ModuleKindJson, OpCandidateJson,
    PackageError, PackageSpec, SwizzleModeJson, build_candidate, package_checked_kernel,
    parse_ptxas_report, sha256_hex,
};
use verikernel_format::{read_hints, read_launch, read_spec};
use verimath::{
    Contract, CoreDy, CoreValueRange, Real, Tensor, TolerancePolicy, ToleranceScale, Value,
    function,
};
use verimath_check::verigraph::GraphCertificate;

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_dir(label: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "verikernel-cli-test-{label}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[function(outputs(y))]
fn add_one(x: Value<Real, 1>) -> Value<Real, 1> {
    x + CoreDy { m: 1, e: 0 }
}

#[function(outputs(y))]
fn copy_2d(x: Value<Real, 2>) -> Value<Real, 2> {
    x
}

fn bounded_f32_1() -> Tensor<Real, 1> {
    Tensor::f32([1]).range(CoreValueRange {
        lo: CoreDy { m: -16, e: 0 },
        hi: CoreDy { m: 16, e: 0 },
    })
}

fn add_one_contract() -> Contract {
    Contract::algebraic(TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: 1, e: -16 },
        rel_tol: CoreDy { m: 0, e: 0 },
        scale: ToleranceScale::Exact,
    })
}

fn build_verified_add_one(target: TargetArch) -> verikernel::Submission {
    let op = add_one::freeze(
        add_one::Tensors {
            x: bounded_f32_1(),
            y: Tensor::f32([1]),
        },
        add_one_contract(),
    )
    .unwrap();
    build(&op, Launch::scalar("add_one_f32", target), |k, op| {
        let (src, dst, val) = (k.rd()?, k.rd()?, k.f32()?);
        let src = k.ld_param_u64(src, op.ports().x)?;
        let dst = k.ld_param_u64(dst, op.ports().y)?;
        let x = k.ld_global_f32(val, src)?;
        let y = k.add_rn_f32(val, x, 1.0f32.to_bits())?;
        k.st_global_f32(dst, y)
    })
    .unwrap()
}

fn build_bad_add_one(target: TargetArch) -> verikernel::Submission {
    let op = add_one::freeze(
        add_one::Tensors {
            x: bounded_f32_1(),
            y: Tensor::f32([1]),
        },
        add_one_contract(),
    )
    .unwrap();
    build(&op, Launch::scalar("bad_add_one", target), |k, op| {
        let (src, dst, val) = (k.rd()?, k.rd()?, k.f32()?);
        let src = k.ld_param_u64(src, op.ports().x)?;
        let dst = k.ld_param_u64(dst, op.ports().y)?;
        let x = k.ld_global_f32(val, src)?;
        let wrong = k.add_rn_f32(val, x, 2.0f32.to_bits())?;
        k.st_global_f32(dst, wrong)
    })
    .unwrap()
}

#[test]
fn certified_kernel_packages_into_zero_spill_cubin_and_schema_exact_candidate() {
    for (target, expected_sm) in [
        (TargetArch::Sm90a, "sm_90a"),
        (TargetArch::Sm120a, "sm_120a"),
    ] {
        let sub = build_verified_add_one(target);
        let (s, p, l) = sub.frames();
        let Verdict::Pass(checked) = verify(s, p, l, None).verdict else {
            panic!("expected verified add_one to pass for {expected_sm}");
        };

        let out_dir = fresh_temp_dir(expected_sm);
        let spec = PackageSpec::new(
            "add_one",
            "cand_add_one",
            &out_dir,
            "verikernel package --op add_one",
        );
        let cert = GraphCertificate {
            call_count: 1,
            slot_count: 2,
            verified_outputs: vec![1],
            verified_states: vec![],
            output_envelopes: vec![],
        };
        let artifact = package_checked_kernel(&checked, &spec, Some(&cert)).unwrap();
        assert_eq!(artifact.target_sm, expected_sm);
        assert_eq!(artifact.entry, "add_one_f32");
        assert_eq!(artifact.sha256.len(), 64);
        assert!(
            artifact
                .sha256
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );
        assert_eq!(artifact.graph_calls, Some(1));
        assert!(artifact.cubin_bytes > 64);

        let cubin_bytes = fs::read(&artifact.cubin_path).unwrap();
        assert_eq!(&cubin_bytes[..4], b"\x7fELF");
        assert_eq!(sha256_hex(&cubin_bytes), artifact.sha256);

        let raw_json = fs::read_to_string(&artifact.candidate_path).unwrap();
        let decoded: OpCandidateJson = serde_json::from_str(&raw_json).unwrap();
        assert_eq!(decoded, artifact.candidate);
        assert_eq!(decoded.op, "add_one");
        assert_eq!(decoded.provenance.target_sm, expected_sm);
        assert_eq!(decoded.modules.len(), 1);
        assert_eq!(decoded.modules[0].kind, ModuleKindJson::Cubin);
        assert_eq!(decoded.modules[0].sha256, artifact.sha256);
        assert_eq!(decoded.modules[0].source, artifact.sha256);
        assert_eq!(decoded.launches.len(), 1);
        match &decoded.launches[0].action {
            LaunchActionJson::Kernel {
                module,
                entry,
                grid,
                block,
                shared_mem,
                args,
                ..
            } => {
                assert_eq!(*module, 0);
                assert_eq!(entry, "add_one_f32");
                assert_eq!(
                    *grid,
                    [
                        DimExprJson::Const(1),
                        DimExprJson::Const(1),
                        DimExprJson::Const(1)
                    ]
                );
                assert_eq!(*block, [1, 1, 1]);
                assert_eq!(*shared_mem, DimExprJson::Const(0));
                assert_eq!(args.len(), 2);
                assert!(matches!(args[0], KernelArgJson::Slice(_)));
                assert!(matches!(args[1], KernelArgJson::Slice(_)));
            }
        }

        // Empty GraphCertificate is rejected cleanly.
        let empty_cert = GraphCertificate {
            call_count: 0,
            slot_count: 0,
            verified_outputs: vec![],
            verified_states: vec![],
            output_envelopes: vec![],
        };
        assert!(matches!(
            package_checked_kernel(&checked, &spec, Some(&empty_cert)),
            Err(PackageError::EmptyGraphCertificate)
        ));

        let _ = fs::remove_dir_all(&out_dir);
    }
}

#[test]
fn spill_parser_rejects_nonzero_stack_or_spills_and_missing_diagnostics() {
    let ok = parse_ptxas_report(
        "sm_120a",
        "ptxas info    : Used 32 registers\nptxas info    : 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n",
    )
    .unwrap();
    assert_eq!(ok.registers, Some(32));

    for bad in [
        "",
        "ptxas info    : Used 32 registers\n",
        "ptxas info    : 16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n",
        "ptxas info    : 0 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads\n",
    ] {
        assert!(
            matches!(
                parse_ptxas_report("sm_120a", bad),
                Err(PackageError::SpillOrStackDetected { .. })
            ),
            "expected spill rejection for: {bad:?}"
        );
    }
}

#[test]
fn candidate_builder_translates_tma_tensor_maps_and_dynamic_smem() {
    let t = Tensor::bf16([64, 128]);
    let op = copy_2d::freeze(copy_2d::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    let sub = build(
        &op,
        Launch {
            entry: "tma_copy",
            target: TargetArch::Sm90a,
            grid: [2, 1, 1],
            block: [128, 1, 1],
        }
        .with_dynamic_smem(32_768),
        |k, op| {
            let _arena = k.shared_arena(32_768, 128)?;
            let _tm = k.tensor_map_2d(op.ports().x, [64, 64], SwizzleKind::Xor128B, false)?;
            Ok(())
        },
    )
    .unwrap();
    let (s, _, l) = sub.frames();
    let op_spec = read_spec(s).unwrap();
    let launch = read_launch(l).unwrap();
    let sha = "a".repeat(64);
    let cand = build_candidate(
        &op_spec,
        &launch,
        "copy_2d",
        "cand_tma_copy",
        &sha,
        "verikernel package --op copy_2d",
        &BTreeMap::new(),
    )
    .unwrap();
    let LaunchActionJson::Kernel {
        shared_mem, args, ..
    } = &cand.launches[0].action;
    assert_eq!(*shared_mem, DimExprJson::Const(32_768));
    assert_eq!(args.len(), 3);
    match &args[2] {
        KernelArgJson::TensorMap(tm) => {
            assert_eq!(tm.dtype, DTypeJson::BF16);
            assert_eq!(
                tm.dims,
                vec![DimExprJson::Const(128), DimExprJson::Const(64)]
            );
            assert_eq!(tm.box_dims, vec![64, 64]);
            assert_eq!(tm.strides, vec![DimExprJson::Const(256)]);
            assert_eq!(tm.swizzle, SwizzleModeJson::B128);
        }
        other => panic!("expected TensorMap arg, got {other:?}"),
    }
}

#[test]
fn cli_binary_enforces_verdict_exit_codes_and_json_contract() {
    let bin = env!("CARGO_BIN_EXE_verikernel");
    let work = fresh_temp_dir("cli-bin");

    // 1. Verified PASS -> verify exit 0 & package exit 0 (text + --json)
    let good = build_verified_add_one(TargetArch::Sm120a);
    let (s, p, l) = good.frames();
    let s_path = work.join("good.spec");
    let p_path = work.join("good.prog");
    let l_path = work.join("good.launch");
    fs::write(&s_path, s).unwrap();
    fs::write(&p_path, p).unwrap();
    fs::write(&l_path, l).unwrap();

    let out_dir = work.join("packaged");
    let out = Command::new(bin)
        .args([
            "package",
            "--spec",
            s_path.to_str().unwrap(),
            "--program",
            p_path.to_str().unwrap(),
            "--launch",
            l_path.to_str().unwrap(),
            "--op",
            "add_one",
            "--out-dir",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let last_line = stdout.lines().last().unwrap();
    assert!(
        last_line.starts_with("PASS "),
        "unexpected final line: {stdout}"
    );

    let out_json = Command::new(bin)
        .args([
            "package",
            "--spec",
            s_path.to_str().unwrap(),
            "--program",
            p_path.to_str().unwrap(),
            "--launch",
            l_path.to_str().unwrap(),
            "--op",
            "add_one",
            "--out-dir",
            out_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(out_json.status.code(), Some(0));
    let val: serde_json::Value = serde_json::from_slice(&out_json.stdout).unwrap();
    assert_eq!(val["verdict"], "PASS");
    assert_eq!(val["exit_code"], 0);
    assert_eq!(val["target_sm"], "sm_120a");
    assert!(out_dir.join("candidate.json").is_file());

    // 2. Semantic violation FAIL -> exit 1 and zero cubin written
    let bad = build_bad_add_one(TargetArch::Sm120a);
    let (bs, bp, bl) = bad.frames();
    let bs_path = work.join("bad.spec");
    let bp_path = work.join("bad.prog");
    let bl_path = work.join("bad.launch");
    fs::write(&bs_path, bs).unwrap();
    fs::write(&bp_path, bp).unwrap();
    fs::write(&bl_path, bl).unwrap();
    let bad_out = work.join("bad_out");
    let fail_res = Command::new(bin)
        .args([
            "package",
            "--spec",
            bs_path.to_str().unwrap(),
            "--program",
            bp_path.to_str().unwrap(),
            "--launch",
            bl_path.to_str().unwrap(),
            "--op",
            "add_one",
            "--out-dir",
            bad_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(fail_res.status.code(), Some(1));
    let fail_stdout = String::from_utf8(fail_res.stdout).unwrap();
    assert!(fail_stdout.lines().last().unwrap().starts_with("FAIL "));
    assert!(!bad_out.exists());

    // 3. Unsupported TMA kernel -> INCONCLUSIVE exit 2
    let t = Tensor::f32([16, 16]);
    let op2 = copy_2d::freeze(copy_2d::Tensors { x: t, y: t }, Contract::exact_bits()).unwrap();
    let inc = build(
        &op2,
        Launch::scalar("tma_inc", TargetArch::Sm120a),
        |k, op| {
            let _tm = k.tensor_map_2d(op.ports().x, [16, 16], SwizzleKind::Linear, false)?;
            Ok(())
        },
    )
    .unwrap();
    let (is, ip, il) = inc.frames();
    let is_path = work.join("inc.spec");
    let ip_path = work.join("inc.prog");
    let il_path = work.join("inc.launch");
    fs::write(&is_path, is).unwrap();
    fs::write(&ip_path, ip).unwrap();
    fs::write(&il_path, il).unwrap();
    let inc_res = Command::new(bin)
        .args([
            "verify",
            "--spec",
            is_path.to_str().unwrap(),
            "--program",
            ip_path.to_str().unwrap(),
            "--launch",
            il_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(inc_res.status.code(), Some(2));
    let inc_val: serde_json::Value = serde_json::from_slice(&inc_res.stdout).unwrap();
    assert_eq!(inc_val["verdict"], "INCONCLUSIVE");
    assert_eq!(inc_val["exit_code"], 2);

    let _ = fs::remove_dir_all(&work);
}

#[test]
fn template_kernel_candidate_json_deserializes_with_exact_schema_parity() {
    let raw = include_str!("../../../templates/kernel/candidate.json");
    let decoded: OpCandidateJson = serde_json::from_str(raw).unwrap();
    assert_eq!(decoded.op, "residual_add");
    assert_eq!(decoded.modules.len(), 1);
    assert_eq!(decoded.modules[0].kind, ModuleKindJson::Cubin);
    assert_eq!(decoded.launches.len(), 1);
}

#[test]
fn cli_hints_flag_proves_hint_erasure_and_rejects_malformed_frames() {
    let bin = env!("CARGO_BIN_EXE_verikernel");
    let work = fresh_temp_dir("cli-hints");

    // 1. Author `add_one` with all 3 hint primitives attached via the DSL.
    let add_op = add_one::freeze(
        add_one::Tensors {
            x: bounded_f32_1(),
            y: Tensor::f32([1]),
        },
        add_one_contract(),
    )
    .unwrap();
    let add_plain = build_verified_add_one(TargetArch::Sm120a);
    let add_hinted = build(
        &add_op,
        Launch::scalar("add_one_f32", TargetArch::Sm120a),
        |k, op| {
            let (src, dst, val) = (k.rd()?, k.rd()?, k.f32()?);
            let src = k.ld_param_u64(src, op.ports().x)?;
            let dst = k.ld_param_u64(dst, op.ports().y)?;
            let x = k.ld_global_f32(val, src)?;
            let prod_site = k.hint_site()?;
            let y = k.add_rn_f32(val, x, 1.0f32.to_bits())?;
            let cons_site = k.hint_site()?;
            k.hint(y).represents(op.math().y, [0]);
            k.hint(y).represents_point(op.math().y, 0);
            k.hint(y).represents_symbolic(op.math().y);
            k.hint_reads_from(cons_site, prod_site, 1, 0);
            k.hint_track_at(cons_site, |t| {
                let reg_v = t.reg(y, Projection::Ideal);
                let spec_v = t.spec_value(op.math().y);
                t.eq(reg_v, spec_v)
            })?;
            k.st_global_f32(dst, y)
        },
    )
    .unwrap();
    assert_eq!(add_plain.frames(), add_hinted.frames());
    let add_hints_bytes = add_hinted.hints_bytes().unwrap();
    let decoded_add_hints = read_hints(&add_hints_bytes).unwrap();
    assert_eq!(decoded_add_hints.observations.len(), 1);
    assert_eq!(decoded_add_hints.scoped.len(), 2);
    assert_eq!(decoded_add_hints.reads_from.len(), 1);
    assert_eq!(decoded_add_hints.tracks.len(), 1);

    // 2. Author Hopper sm_90a multi-stage WGMMA GEMM with looped 3-primitive hints.
    let wgmma_cfg = tiled_sota::gemm_wgmma::WgmmaGemmCfg::hopper_baseline();
    let wgmma_plain = tiled_sota::gemm_wgmma::build_wgmma_gemm_submission(wgmma_cfg, false);
    let wgmma_hinted = tiled_sota::gemm_wgmma::build_wgmma_gemm_submission(wgmma_cfg, true);
    assert_eq!(wgmma_plain.frames(), wgmma_hinted.frames());
    let wgmma_hints_bytes = wgmma_hinted.hints_bytes().unwrap();
    let decoded_wgmma_hints = read_hints(&wgmma_hints_bytes).unwrap();
    assert_eq!(decoded_wgmma_hints.scoped.len(), 1);
    assert_eq!(decoded_wgmma_hints.reads_from.len(), 1);
    assert_eq!(decoded_wgmma_hints.tracks.len(), 1);

    // Cross-wire each kernel's hints as a stale/foreign `'H'` frame for the other.
    let cases = [
        ("add_one", &add_hinted, &add_hints_bytes, &wgmma_hints_bytes),
        (
            "bf16_gemm",
            &wgmma_hinted,
            &wgmma_hints_bytes,
            &add_hints_bytes,
        ),
    ];

    for (op_name, sub, own_hints, foreign_hints) in cases {
        let dir = work.join(op_name);
        fs::create_dir_all(&dir).unwrap();
        let (s, p, l) = sub.frames();
        let s_path = dir.join("op.spec");
        let p_path = dir.join("op.prog");
        let l_path = dir.join("op.launch");
        let own_path = dir.join("own.hints");
        let foreign_path = dir.join("foreign.hints");
        let corrupt_path = dir.join("corrupt.hints");
        fs::write(&s_path, s).unwrap();
        fs::write(&p_path, p).unwrap();
        fs::write(&l_path, l).unwrap();
        fs::write(&own_path, own_hints).unwrap();
        fs::write(&foreign_path, foreign_hints).unwrap();
        fs::write(&corrupt_path, &own_hints[..own_hints.len() - 3]).unwrap();

        let mut verify_ptx_sha: Option<String> = None;
        let mut pkg_cubin_sha: Option<String> = None;
        let mut pkg_cubin_bytes: Option<Vec<u8>> = None;

        for (tag, hint_arg) in [
            ("absent", None),
            ("valid", Some(&own_path)),
            ("foreign", Some(&foreign_path)),
        ] {
            let mut vcmd = Command::new(bin);
            vcmd.args([
                "verify",
                "--spec",
                s_path.to_str().unwrap(),
                "--program",
                p_path.to_str().unwrap(),
                "--launch",
                l_path.to_str().unwrap(),
                "--json",
            ]);
            if let Some(hp) = hint_arg {
                vcmd.args(["--hints", hp.to_str().unwrap()]);
            }
            let vout = vcmd.output().unwrap();
            assert_eq!(
                vout.status.code(),
                Some(0),
                "{op_name} verify [{tag}] failed: {}",
                String::from_utf8_lossy(&vout.stdout)
            );
            let vjson: serde_json::Value = serde_json::from_slice(&vout.stdout).unwrap();
            assert_eq!(vjson["verdict"], "PASS");
            let ptx_sha = vjson["ptx_sha256"].as_str().unwrap().to_owned();
            assert_eq!(ptx_sha.len(), 64);
            if let Some(ref exp) = verify_ptx_sha {
                assert_eq!(
                    &ptx_sha, exp,
                    "{op_name} verify [{tag}] PTX SHA-256 drifted"
                );
            } else {
                verify_ptx_sha = Some(ptx_sha);
            }

            let out_dir = dir.join(format!("pkg_{tag}"));
            let mut pcmd = Command::new(bin);
            pcmd.args([
                "package",
                "--spec",
                s_path.to_str().unwrap(),
                "--program",
                p_path.to_str().unwrap(),
                "--launch",
                l_path.to_str().unwrap(),
                "--op",
                op_name,
                "--out-dir",
                out_dir.to_str().unwrap(),
                "--json",
            ]);
            if let Some(hp) = hint_arg {
                pcmd.args(["--hints", hp.to_str().unwrap()]);
            }
            let pout = pcmd.output().unwrap();
            assert_eq!(
                pout.status.code(),
                Some(0),
                "{op_name} package [{tag}] failed: {}",
                String::from_utf8_lossy(&pout.stdout)
            );
            let pjson: serde_json::Value = serde_json::from_slice(&pout.stdout).unwrap();
            assert_eq!(pjson["verdict"], "PASS");
            assert_eq!(
                pjson["ptx_sha256"].as_str().unwrap(),
                verify_ptx_sha.as_deref().unwrap()
            );
            let cubin_sha = pjson["sha256"].as_str().unwrap().to_owned();
            let cubin_bytes = fs::read(pjson["cubin_path"].as_str().unwrap()).unwrap();
            assert_eq!(sha256_hex(&cubin_bytes), cubin_sha);
            if let Some(ref exp_sha) = pkg_cubin_sha {
                assert_eq!(
                    &cubin_sha, exp_sha,
                    "{op_name} package [{tag}] cubin SHA-256 drifted"
                );
                assert_eq!(
                    &cubin_bytes,
                    pkg_cubin_bytes.as_ref().unwrap(),
                    "{op_name} package [{tag}] cubin bytes drifted"
                );
            } else {
                pkg_cubin_sha = Some(cubin_sha);
                pkg_cubin_bytes = Some(cubin_bytes);
            }
        }

        // Malformed/truncated hints frame must fail closed with CallerApi and emit zero cubin.
        let bad_v = Command::new(bin)
            .args([
                "verify",
                "--spec",
                s_path.to_str().unwrap(),
                "--program",
                p_path.to_str().unwrap(),
                "--launch",
                l_path.to_str().unwrap(),
                "--hints",
                corrupt_path.to_str().unwrap(),
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(bad_v.status.code(), Some(1));
        let bad_vjson: serde_json::Value = serde_json::from_slice(&bad_v.stdout).unwrap();
        assert_eq!(bad_vjson["verdict"], "FAIL");
        assert_eq!(bad_vjson["category"], "CallerApi");

        let bad_dir = dir.join("pkg_corrupt");
        let bad_p = Command::new(bin)
            .args([
                "package",
                "--spec",
                s_path.to_str().unwrap(),
                "--program",
                p_path.to_str().unwrap(),
                "--launch",
                l_path.to_str().unwrap(),
                "--hints",
                corrupt_path.to_str().unwrap(),
                "--op",
                op_name,
                "--out-dir",
                bad_dir.to_str().unwrap(),
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(bad_p.status.code(), Some(1));
        let bad_pjson: serde_json::Value = serde_json::from_slice(&bad_p.stdout).unwrap();
        assert_eq!(bad_pjson["verdict"], "FAIL");
        assert_eq!(bad_pjson["category"], "CallerApi");
        assert!(!bad_dir.exists());
    }

    let _ = fs::remove_dir_all(&work);
}
