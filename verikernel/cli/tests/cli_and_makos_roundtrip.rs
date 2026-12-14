#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use makos_opt::{OpCandidate, apply_patch};
use makos_step::{
    Access, DType, DimExpr, KernelArg, LaunchAction, ModuleKind, ParamIdx, StepBuilder, StepGraph,
    graph_ir, sha256_hex, verify,
};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use verikernel::spec::{LaunchBinding, OpSpec};
use verikernel_cli::makos_adapter::{CandidateBuildInput, build_op_candidate};

fn flagship_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../corpus/flagship")
        .join(name)
}

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("verikernel-cli-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_verikernel")
}

fn base_gemv_graph(op_name: &str, dtype_in: DType, k_dim: u64) -> StepGraph {
    let mut g = StepBuilder::new();
    let n_out = g.var("n_out", 256);
    let x = g.input("x", dtype_in, [DimExpr::Const(1), DimExpr::Const(k_dim)]);
    let w = g.input("w", dtype_in, [DimExpr::var(n_out), DimExpr::Const(k_dim)]);
    let y = g.output("y", DType::F32, [DimExpr::Const(1), DimExpr::var(n_out)]);
    let m0 = g.module(
        "baseline_mod",
        "a".repeat(64),
        "baseline.cubin",
        ModuleKind::Cubin,
        "sm_120",
    );
    let op = g.op(op_name, |op| {
        let px = op.buf("x", dtype_in, Access::In);
        let pw = op.buf("w", dtype_in, Access::In);
        let py = op.buf("y", DType::F32, Access::Out);
        let pn = op.dim("n_out");
        op.kernel_1d(
            m0,
            "baseline_gemv",
            pn,
            32,
            vec![
                KernelArg::param(px),
                KernelArg::param(pw),
                KernelArg::param(py),
                KernelArg::dim_u32(DimExpr::Param(pn)),
            ],
        );
    });
    g.step_program("decode_step", true, |p| {
        p.call(op, |c| {
            c.buf(x).buf(w).buf(y).dim(n_out);
        });
    });
    g.build()
}

#[test]
fn cli_verify_passes_flagship_fails_mutated_and_formats_invalid_require() {
    let fdir = flagship_dir("decode_gemv_bf16_pdl");
    let ptx = fdir.join("kernel.ptx");
    let spec = fdir.join("spec.json");
    let launch = fdir.join("launch.json");

    // 1. Text protocol PASS (exit 0).
    let out = Command::new(cli_bin())
        .args([
            "verify",
            "--ptx",
            ptx.to_str().expect("utf8"),
            "--spec",
            spec.to_str().expect("utf8"),
            "--launch",
            launch.to_str().expect("utf8"),
        ])
        .output()
        .expect("run verikernel verify");
    assert_eq!(
        out.status.code(),
        Some(0),
        "expected exit 0, stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert!(
        lines.len() >= 2,
        "expected structured fact lines:\n{stdout}"
    );
    assert!(lines[0].starts_with("verify · "), "got: {}", lines[0]);
    assert!(
        lines.last().expect("verdict line").starts_with("PASS · "),
        "expected final PASS line:\n{stdout}"
    );

    // 2. JSON PASS (exit 0).
    let out_json = Command::new(cli_bin())
        .args([
            "verify",
            "--ptx",
            ptx.to_str().expect("utf8"),
            "--spec",
            spec.to_str().expect("utf8"),
            "--launch",
            launch.to_str().expect("utf8"),
            "--json",
        ])
        .output()
        .expect("run verikernel verify --json");
    assert_eq!(out_json.status.code(), Some(0));
    let parsed: serde_json::Value =
        serde_json::from_slice(&out_json.stdout).expect("valid JSON output");
    assert_eq!(parsed["verdict"], "PASS");
    assert_eq!(parsed["command"], "verify");
    assert_eq!(parsed["solver"], "dual");

    // 3. Invalid --require still honors --json verdict protocol cleanly.
    let bad_req = Command::new(cli_bin())
        .args([
            "verify",
            "--ptx",
            ptx.to_str().expect("utf8"),
            "--spec",
            spec.to_str().expect("utf8"),
            "--launch",
            launch.to_str().expect("utf8"),
            "--require",
            "bogus_domain",
            "--json",
        ])
        .output()
        .expect("run verikernel verify --require bogus --json");
    assert_eq!(bad_req.status.code(), Some(1));
    let bad_req_json: serde_json::Value =
        serde_json::from_slice(&bad_req.stdout).expect("valid JSON on invalid --require");
    assert_eq!(bad_req_json["verdict"], "FAIL");
    assert_eq!(bad_req_json["failures"][0]["code"], "InvalidCliArg");

    // 4. Mutated buggy PTX -> FAIL (exit 1) in both text and JSON.
    let tmp = temp_dir("verify-fail");
    let bad_ptx_path = tmp.join("bad.ptx");
    let bad_ptx = fs::read_to_string(&ptx).expect("read ptx").replacen(
        "mov.u32 %r2, %tid.x;",
        "mov.u32 %r2, 0;",
        1,
    );
    fs::write(&bad_ptx_path, &bad_ptx).expect("write bad ptx");

    let fail_text = Command::new(cli_bin())
        .args([
            "verify",
            "--ptx",
            bad_ptx_path.to_str().expect("utf8"),
            "--spec",
            spec.to_str().expect("utf8"),
            "--launch",
            launch.to_str().expect("utf8"),
        ])
        .output()
        .expect("run verikernel verify bad");
    assert_eq!(fail_text.status.code(), Some(1));
    let fail_stdout = String::from_utf8_lossy(&fail_text.stdout);
    assert!(
        fail_stdout.contains("failure · domain=functional"),
        "expected functional failure fact:\n{fail_stdout}"
    );
    assert!(
        fail_stdout
            .lines()
            .last()
            .expect("verdict line")
            .starts_with("FAIL · "),
        "expected final FAIL line:\n{fail_stdout}"
    );

    let fail_json = Command::new(cli_bin())
        .args([
            "verify",
            "--ptx",
            bad_ptx_path.to_str().expect("utf8"),
            "--spec",
            spec.to_str().expect("utf8"),
            "--launch",
            launch.to_str().expect("utf8"),
            "--json",
        ])
        .output()
        .expect("run verikernel verify bad --json");
    assert_eq!(fail_json.status.code(), Some(1));
    let fail_val: serde_json::Value =
        serde_json::from_slice(&fail_json.stdout).expect("valid fail JSON");
    assert_eq!(fail_val["verdict"], "FAIL");
    assert!(
        !fail_val["failures"]
            .as_array()
            .expect("failures")
            .is_empty()
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn cli_compile_emits_verified_cubin_splices_makos_and_stages_atomically() {
    let tmp = temp_dir("compile-makos");

    // Case 1: PDL kernel (`decode_gemv_bf16_pdl`) -> OpCandidate -> apply_patch -> VerifiedStepGraph.
    let verified_after_v1 = {
        let fdir = flagship_dir("decode_gemv_bf16_pdl");
        let out_cubin = tmp.join("decode_gemv.cubin");
        let out_cand = tmp.join("decode_gemv.candidate.json");
        let out = Command::new(cli_bin())
            .args([
                "compile",
                "--ptx",
                fdir.join("kernel.ptx").to_str().expect("utf8"),
                "--spec",
                fdir.join("spec.json").to_str().expect("utf8"),
                "--launch",
                fdir.join("launch.json").to_str().expect("utf8"),
                "--out-cubin",
                out_cubin.to_str().expect("utf8"),
                "--out-candidate",
                out_cand.to_str().expect("utf8"),
                "--op",
                "proj_gemv",
                "--json",
            ])
            .output()
            .expect("run verikernel compile");
        assert_eq!(
            out.status.code(),
            Some(0),
            "compile failed:\nstdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out_cubin.is_file(), "cubin must be written");
        let out_cert = PathBuf::from(format!("{}.vkcert.json", out_cubin.display()));
        assert!(out_cert.is_file(), "sibling .vkcert.json must be written");
        assert!(out_cand.is_file(), "candidate.json must be written");

        let cubin_bytes = fs::read(&out_cubin).expect("read cubin");
        let expected_sha = sha256_hex(&cubin_bytes);
        let cert_json: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&out_cert).expect("read vkcert"))
                .expect("parse vkcert");
        assert_eq!(cert_json["cubin_sha256"], expected_sha);
        assert_eq!(cert_json["entry"], "decode_gemv_bf16_pdl");
        assert_eq!(cert_json["target_sm"], "sm_120a");
        assert_eq!(cert_json["solver"], "dual");
        assert_eq!(cert_json["multicast_verified"], false);
        let cand: OpCandidate =
            serde_json::from_str(&fs::read_to_string(&out_cand).expect("read candidate"))
                .expect("parse OpCandidate");
        assert_eq!(cand.op, "proj_gemv");
        assert_eq!(cand.patch.modules.len(), 1);
        assert_eq!(
            cand.patch.modules[0].name,
            format!("decode_gemv_bf16_pdl_{}", &expected_sha[..8])
        );
        assert_eq!(cand.patch.modules[0].sha256, expected_sha);
        assert_eq!(cand.patch.modules[0].target_sm, "sm_120a");

        let base = base_gemv_graph("proj_gemv", DType::BF16, 32);
        let _verified_base = verify(base.clone()).expect("base graph valid");
        let verified_patched = apply_patch(&base, &cand.op, &cand.patch)
            .expect("OpCandidate must splice cleanly into makos StepGraph");
        let op_id = verified_patched
            .graph()
            .op_id("proj_gemv")
            .expect("op exists");
        let op = graph_ir(verified_patched.graph())
            .op(op_id)
            .expect("op decl");
        match &op.launches[0].action {
            LaunchAction::Kernel {
                entry,
                pdl,
                cluster,
                block,
                ..
            } => {
                assert_eq!(entry, "decode_gemv_bf16_pdl");
                assert!(*pdl);
                assert_eq!(*cluster, None);
                assert_eq!(*block, [32, 1, 1]);
            }
            other => panic!("expected Kernel launch, got {other:?}"),
        }

        // Case 1b: Sequential patch of a second variant sharing the SAME `.entry` symbol must NOT
        // collide on `module_name` (`<entry>_<sha8>`).
        let alt_cand = OpCandidate {
            op: "proj_gemv".to_owned(),
            patch: {
                let mut p = cand.patch.clone();
                p.modules[0].sha256 = "b".repeat(64);
                p.modules[0].name = "decode_gemv_bf16_pdl_bbbbbbbb".to_owned();
                p
            },
        };
        apply_patch(verified_patched.graph(), &alt_cand.op, &alt_cand.patch)
            .expect("second variant with same entry must splice without module_name collision")
    };
    assert!(verified_after_v1.graph().op_id("proj_gemv").is_some());

    // Case 2: 2-CTA Cluster DSMEM kernel (`cluster_decode_gemv_dsmem`) -> OpCandidate -> VerifiedStepGraph.
    {
        let fdir = flagship_dir("cluster_decode_gemv_dsmem");
        let out_cubin = tmp.join("cluster_gemv.cubin");
        let out_cand = tmp.join("cluster_gemv.candidate.json");
        let out = Command::new(cli_bin())
            .args([
                "compile",
                "--ptx",
                fdir.join("kernel.ptx").to_str().expect("utf8"),
                "--spec",
                fdir.join("spec.json").to_str().expect("utf8"),
                "--launch",
                fdir.join("launch.json").to_str().expect("utf8"),
                "--out-cubin",
                out_cubin.to_str().expect("utf8"),
                "--out-candidate",
                out_cand.to_str().expect("utf8"),
                "--op",
                "cluster_gemv",
            ])
            .output()
            .expect("run verikernel compile cluster");
        assert_eq!(
            out.status.code(),
            Some(0),
            "cluster compile failed:\n{}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("ptxas · arch=sm_120a"), "got:\n{stdout}");
        assert!(
            stdout
                .lines()
                .last()
                .expect("verdict")
                .starts_with("PASS · "),
            "got:\n{stdout}"
        );

        let cand: OpCandidate =
            serde_json::from_str(&fs::read_to_string(&out_cand).expect("read candidate"))
                .expect("parse cluster OpCandidate");
        let base = base_gemv_graph("cluster_gemv", DType::F32, 64);
        let verified_patched = apply_patch(&base, &cand.op, &cand.patch)
            .expect("cluster OpCandidate must splice cleanly into makos StepGraph");
        let op_id = verified_patched
            .graph()
            .op_id("cluster_gemv")
            .expect("op exists");
        let op = graph_ir(verified_patched.graph())
            .op(op_id)
            .expect("op decl");
        match &op.launches[0].action {
            LaunchAction::Kernel {
                entry,
                cluster,
                pdl,
                ..
            } => {
                assert_eq!(entry, "cluster_decode_gemv_dsmem");
                assert_eq!(*cluster, Some([2, 1, 1]));
                assert!(!*pdl);
            }
            other => panic!("expected Kernel launch, got {other:?}"),
        }
    }

    // Case 3: Atomic preservation on BOTH Gate 1 (bad PTX) AND Gate 3 (invalid `--op ""`) failure:
    // a pre-existing `--out-cubin` sentinel must remain byte-for-byte untouched!
    {
        let fdir = flagship_dir("decode_gemv_bf16_pdl");
        let sentinel = b"PREVIOUS_VALID_CUBIN_SENTINEL";
        let out_cubin = tmp.join("existing.cubin");
        let out_cand = tmp.join("should_not_exist.candidate.json");
        fs::write(&out_cubin, sentinel).expect("write sentinel cubin");

        // 3a. Gate 1 failure (mutated PTX).
        let bad_ptx_path = tmp.join("bad_compile.ptx");
        let bad_ptx = fs::read_to_string(fdir.join("kernel.ptx"))
            .expect("read ptx")
            .replacen("mov.u32 %r2, %tid.x;", "mov.u32 %r2, 0;", 1);
        fs::write(&bad_ptx_path, &bad_ptx).expect("write bad ptx");

        let out_g1 = Command::new(cli_bin())
            .args([
                "compile",
                "--ptx",
                bad_ptx_path.to_str().expect("utf8"),
                "--spec",
                fdir.join("spec.json").to_str().expect("utf8"),
                "--launch",
                fdir.join("launch.json").to_str().expect("utf8"),
                "--out-cubin",
                out_cubin.to_str().expect("utf8"),
                "--out-candidate",
                out_cand.to_str().expect("utf8"),
                "--op",
                "proj_gemv",
            ])
            .output()
            .expect("run verikernel compile gate1 fail");
        assert_eq!(out_g1.status.code(), Some(1));
        assert_eq!(
            fs::read(&out_cubin).expect("sentinel intact after gate 1"),
            sentinel
        );
        assert!(!out_cand.exists());

        // 3b. Gate 3 failure (valid PTX passes Gate 1 + Gate 2, fails Gate 3 on empty `--op ""`).
        let out_g3 = Command::new(cli_bin())
            .args([
                "compile",
                "--ptx",
                fdir.join("kernel.ptx").to_str().expect("utf8"),
                "--spec",
                fdir.join("spec.json").to_str().expect("utf8"),
                "--launch",
                fdir.join("launch.json").to_str().expect("utf8"),
                "--out-cubin",
                out_cubin.to_str().expect("utf8"),
                "--out-candidate",
                out_cand.to_str().expect("utf8"),
                "--op",
                "",
                "--json",
            ])
            .output()
            .expect("run verikernel compile gate3 fail");
        assert_eq!(out_g3.status.code(), Some(1));
        assert_eq!(
            fs::read(&out_cubin).expect("sentinel intact after gate 3"),
            sentinel
        );
        assert!(!out_cand.exists());
        let g3_json: serde_json::Value =
            serde_json::from_slice(&out_g3.stdout).expect("valid gate3 fail JSON");
        assert_eq!(g3_json["verdict"], "FAIL");
        assert!(g3_json["cubin"].is_null());
        assert!(g3_json.get("compile_error").is_none());
        let g3_failures = g3_json["failures"].as_array().expect("failures array");
        assert!(
            !g3_failures.is_empty(),
            "FAIL compile JSON must always populate failures"
        );
        assert_eq!(g3_failures[0]["code"], "MakosAdapterError");
        assert!(
            !g3_failures[0]["message"]
                .as_str()
                .unwrap_or_default()
                .is_empty()
        );

        // 3c. Gate 3 failure in text mode emits uniform 6-field `failure · ... · witness=none · ... · 0ms`.
        let out_g3_text = Command::new(cli_bin())
            .args([
                "compile",
                "--ptx",
                fdir.join("kernel.ptx").to_str().expect("utf8"),
                "--spec",
                fdir.join("spec.json").to_str().expect("utf8"),
                "--launch",
                fdir.join("launch.json").to_str().expect("utf8"),
                "--out-cubin",
                out_cubin.to_str().expect("utf8"),
                "--out-candidate",
                out_cand.to_str().expect("utf8"),
                "--op",
                "",
            ])
            .output()
            .expect("run verikernel compile gate3 fail text");
        assert_eq!(out_g3_text.status.code(), Some(1));
        let g3_stdout = String::from_utf8_lossy(&out_g3_text.stdout);
        let g3_fail_line = g3_stdout
            .lines()
            .find(|l| l.starts_with("failure · "))
            .expect("expected failure fact line in Gate 3 text output");
        assert!(
            g3_fail_line.contains(
                "failure · domain=contract · code=MakosAdapterError · line=0 · witness=none · message="
            ) && g3_fail_line.ends_with(" · 0ms"),
            "unexpected Gate 3 failure line:\n{g3_stdout}"
        );
        assert!(
            g3_stdout
                .lines()
                .last()
                .expect("verdict")
                .starts_with("FAIL · ")
        );

        // 3d. Gate 2 failure (`PtxasCompileError`) in BOTH text mode and `--json` mode:
        // placing `--out-cubin` beneath a regular file forces Gate 2 staging failure after Gate 1 PASS.
        let file_blocker = tmp.join("not_a_dir");
        fs::write(&file_blocker, b"blocker").expect("write blocker file");
        let blocked_cubin = file_blocker.join("out.cubin");

        let out_g2_text = Command::new(cli_bin())
            .args([
                "compile",
                "--ptx",
                fdir.join("kernel.ptx").to_str().expect("utf8"),
                "--spec",
                fdir.join("spec.json").to_str().expect("utf8"),
                "--launch",
                fdir.join("launch.json").to_str().expect("utf8"),
                "--out-cubin",
                blocked_cubin.to_str().expect("utf8"),
            ])
            .output()
            .expect("run verikernel compile gate2 fail text");
        assert_eq!(out_g2_text.status.code(), Some(1));
        let g2_stdout = String::from_utf8_lossy(&out_g2_text.stdout);
        let g2_fail_line = g2_stdout
            .lines()
            .find(|l| l.starts_with("failure · "))
            .expect("expected failure fact line in Gate 2 text output");
        assert!(
            g2_fail_line.contains(
                "failure · domain=contract · code=PtxasCompileError · line=0 · witness=none · message="
            ) && g2_fail_line.ends_with(" · 0ms"),
            "unexpected Gate 2 failure line:\n{g2_stdout}"
        );

        let out_g2_json = Command::new(cli_bin())
            .args([
                "compile",
                "--ptx",
                fdir.join("kernel.ptx").to_str().expect("utf8"),
                "--spec",
                fdir.join("spec.json").to_str().expect("utf8"),
                "--launch",
                fdir.join("launch.json").to_str().expect("utf8"),
                "--out-cubin",
                blocked_cubin.to_str().expect("utf8"),
                "--json",
            ])
            .output()
            .expect("run verikernel compile gate2 fail json");
        assert_eq!(out_g2_json.status.code(), Some(1));
        let g2_json: serde_json::Value =
            serde_json::from_slice(&out_g2_json.stdout).expect("valid gate2 fail JSON");
        assert_eq!(g2_json["verdict"], "FAIL");
        assert!(g2_json["cubin"].is_null());
        let g2_failures = g2_json["failures"].as_array().expect("failures array");
        assert!(!g2_failures.is_empty());
        assert_eq!(g2_failures[0]["code"], "PtxasCompileError");

        // 3e. Gate 3 commit rollback: when `--out-candidate` is an existing directory so
        //     `fs::rename(&tmp_cand, &final_cand)` fails after `fs::rename(&tmp_cubin, &out_cubin)`,
        //     both pre-existing sentinel cubins and fresh absent cubins must be rolled back cleanly.
        let cand_dir_blocker = tmp.join("cand_is_a_dir");
        fs::create_dir_all(&cand_dir_blocker).expect("create candidate dir blocker");
        let out_g3_rollback_sentinel = Command::new(cli_bin())
            .args([
                "compile",
                "--ptx",
                fdir.join("kernel.ptx").to_str().expect("utf8"),
                "--spec",
                fdir.join("spec.json").to_str().expect("utf8"),
                "--launch",
                fdir.join("launch.json").to_str().expect("utf8"),
                "--out-cubin",
                out_cubin.to_str().expect("utf8"),
                "--out-candidate",
                cand_dir_blocker.to_str().expect("utf8"),
                "--op",
                "proj_gemv",
            ])
            .output()
            .expect("run verikernel compile gate3 rename rollback with sentinel");
        assert_eq!(out_g3_rollback_sentinel.status.code(), Some(1));
        assert_eq!(
            fs::read(&out_cubin).expect("sentinel cubin restored after candidate rename failure"),
            sentinel
        );

        let fresh_cubin = tmp.join("fresh_uncommitted.cubin");
        let out_g3_rollback_fresh = Command::new(cli_bin())
            .args([
                "compile",
                "--ptx",
                fdir.join("kernel.ptx").to_str().expect("utf8"),
                "--spec",
                fdir.join("spec.json").to_str().expect("utf8"),
                "--launch",
                fdir.join("launch.json").to_str().expect("utf8"),
                "--out-cubin",
                fresh_cubin.to_str().expect("utf8"),
                "--out-candidate",
                cand_dir_blocker.to_str().expect("utf8"),
                "--op",
                "proj_gemv",
            ])
            .output()
            .expect("run verikernel compile gate3 rename rollback on fresh cubin");
        assert_eq!(out_g3_rollback_fresh.status.code(), Some(1));
        assert!(
            !fresh_cubin.exists(),
            "fresh cubin must be removed on candidate commit failure"
        );
        let fresh_cert = PathBuf::from(format!("{}.vkcert.json", fresh_cubin.display()));
        assert!(
            !fresh_cert.exists(),
            "fresh .vkcert.json must be removed on candidate commit failure"
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn makos_adapter_follows_exact_ptx_abi_order_arg_map_zero_and_omitted_spec_params() {
    let fdir = flagship_dir("decode_gemv_bf16_pdl");
    let spec = OpSpec::from_json_str(&fs::read_to_string(fdir.join("spec.json")).expect("spec"))
        .expect("parse spec");
    let mut launch = LaunchBinding::from_json_str(
        &fs::read_to_string(fdir.join("launch.json")).expect("launch"),
    )
    .expect("parse launch");

    // PTX declares parameters in REORDERED ABI order `(y, pad_zero, x, w)` — omitting `n_out`
    // and injecting a `"zero"` scalar via `launch.arg_map`.
    let reordered_ptx = "\
.version 8.7
.target sm_120a
.address_size 64
.visible .entry decode_gemv_bf16_pdl(
    .param .u64 p_y,
    .param .u32 p_zero,
    .param .u64 p_x,
    .param .u64 p_w
) {
    ret;
}
";
    launch.arg_map = vec![
        "y".to_owned(),
        "zero".to_owned(),
        "x".to_owned(),
        "w".to_owned(),
    ];

    let cand = build_op_candidate(&CandidateBuildInput {
        op_name: "proj_gemv",
        module_name: "decode_gemv_reordered",
        cubin_source: "reordered.cubin",
        cubin_sha256: &"c".repeat(64),
        target_sm: "sm_120a",
        repro_cmd: "verikernel compile --ptx reordered.ptx",
        ptx_src: reordered_ptx,
        spec: &spec,
        launch: &launch,
    })
    .expect("build reordered OpCandidate");

    // `spec.params` order is: 0=x, 1=w, 2=y, 3=n_out.
    // Exact PTX `.entry` ABI order MUST be: [Param(2)=y, Dim(Const(0))=zero, Param(0)=x, Param(1)=w].
    match &cand.patch.launches[0].action {
        LaunchAction::Kernel { args, .. } => {
            assert_eq!(
                args,
                &vec![
                    KernelArg::param(ParamIdx(2)),
                    KernelArg::dim_u32(DimExpr::Const(0)),
                    KernelArg::param(ParamIdx(0)),
                    KernelArg::param(ParamIdx(1)),
                ]
            );
        }
        other => panic!("expected Kernel launch, got {other:?}"),
    }

    // And the reordered candidate must still splice cleanly into `makos_step::StepGraph`!
    let base = base_gemv_graph("proj_gemv", DType::BF16, 32);
    let _ =
        apply_patch(&base, &cand.op, &cand.patch).expect("reordered OpCandidate splices cleanly");
}

#[test]
fn cli_usage_errors_exit_fail_with_structured_protocol_and_help_exits_zero() {
    // 1. Unknown CLI flag with `--json` MUST exit 1 (FAIL), NOT clap's 2 (INCONCLUSIVE),
    //    and emit valid JSON with `verdict == "FAIL"` and `code == "InvalidCliArg"`.
    let bad_flag_json = Command::new(cli_bin())
        .args(["verify", "--nonexistent-flag", "--json"])
        .output()
        .expect("run verikernel verify --nonexistent-flag --json");
    assert_eq!(
        bad_flag_json.status.code(),
        Some(1),
        "bad CLI flag must exit 1 (FAIL), not 2 (INCONCLUSIVE); stdout={}",
        String::from_utf8_lossy(&bad_flag_json.stdout)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&bad_flag_json.stdout)
        .expect("bad CLI flag with --json must emit valid JSON");
    assert_eq!(parsed["verdict"], "FAIL");
    assert_eq!(parsed["command"], "verify");
    assert_eq!(parsed["solver"], "none");
    assert_eq!(parsed["failures"][0]["code"], "InvalidCliArg");

    // 2. Bad CLI flag without `--json` MUST exit 1 and emit 6-field `failure · ... · witness=none · ...`.
    let bad_flag_text = Command::new(cli_bin())
        .args(["compile", "--bogus-flag"])
        .output()
        .expect("run verikernel compile --bogus-flag");
    assert_eq!(bad_flag_text.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&bad_flag_text.stdout);
    assert!(
        stdout
            .contains("failure · domain=contract · code=InvalidCliArg · line=0 · witness=none · "),
        "expected structured 6-field failure line with witness=none:\n{stdout}"
    );
    assert!(
        stdout
            .lines()
            .last()
            .expect("verdict line")
            .starts_with("FAIL · "),
        "expected final FAIL verdict line:\n{stdout}"
    );

    // 3. `--help` and `--version` exit 0 cleanly.
    let help = Command::new(cli_bin())
        .arg("--help")
        .output()
        .expect("run verikernel --help");
    assert_eq!(help.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&help.stdout).contains("verikernel"));

    let version = Command::new(cli_bin())
        .arg("--version")
        .output()
        .expect("run verikernel --version");
    assert_eq!(version.status.code(), Some(0));
}

#[test]
fn cli_verify_require_subset_fails_closed_on_garbage_ptx() {
    let fdir = flagship_dir("decode_gemv_bf16_pdl");
    let tmp = temp_dir("require_subset_fail_closed");
    let garbage_ptx = tmp.join("garbage.ptx");
    fs::write(&garbage_ptx, "not valid ptx {{{ garbage").expect("write garbage ptx");

    let out = Command::new(cli_bin())
        .args([
            "verify",
            "--ptx",
            garbage_ptx.to_str().expect("utf8"),
            "--spec",
            fdir.join("spec.json").to_str().expect("utf8"),
            "--launch",
            fdir.join("launch.json").to_str().expect("utf8"),
            "--require",
            "memory",
            "--json",
        ])
        .output()
        .expect("run verikernel verify --require memory on garbage ptx");
    assert_eq!(
        out.status.code(),
        Some(1),
        "garbage PTX with --require memory must exit 1 FAIL, stdout={}",
        String::from_utf8_lossy(&out.stdout)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&out.stdout).expect("valid JSON output");
    assert_eq!(parsed["verdict"], "FAIL");
    assert_eq!(parsed["domains"]["contract"], "fail");
    assert_eq!(parsed["domains"]["memory"], "skipped");
    assert!(!parsed["failures"].as_array().expect("failures").is_empty());

    let _ = fs::remove_dir_all(&tmp);
}
