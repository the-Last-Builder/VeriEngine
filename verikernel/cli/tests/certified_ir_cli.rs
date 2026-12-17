#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use serde_json::{Value, json};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use veriengine_opt::OpCandidate;
use veriengine_step::{Access, DType, KernelArg, ModuleKind, StepBuilder, sha256_hex};
use verikernel_dsl::KernelBuilder;
use verikernel_ptx_semantics::{
    F32Operand, KernelInst, KernelStmt, MbarTarget, ParityOperand, SpecialReg, U32Operand,
};
use verikernel_spec_io::{LaunchBinding, OpSpec};
use verikernel_synth::lift_ptx_to_core_program;
use verikernel_synth::ptx::{PtxEntry, PtxStmt, parse_ptx};
use verikernel_synth::wire::{
    CmpOpJson, F32OperandJson, MbarTargetJson, ParamKindJson, ProofWitnessJson, SharedElemKindJson,
    SpecialRegJson, U32OperandJson, VkirInstJson, VkirParamJson, VkirProgramJson, VkirRegsJson,
    VkirSharedJson, VkirStmtJson, lower_launch_and_vkir_to_core, parse_proof_json,
};

const GEMM_SM120A: &str = "sota_sm120a/tiled_gemm_bf16_mma";
const GEMM_SM90A: &str = "sota_sm90a/tiled_gemm_bf16_wgmma";
const ATTN_SM120A: &str = "sota_sm120a/flash_attention_gqa_mma";
const ATTN_SM90A: &str = "sota_sm90a/flash_attention_gqa_wgmma";
const CANDIDATE_ARGS: [&str; 4] = [
    "--out-candidate",
    "out.candidate.json",
    "--op-name",
    "verified_tile",
];

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

// The core has no serde dependency. Mirror only instructions used by the corpus, and
// check the entire lowered tree against the original lift before testing the CLI.
fn wire_inst(inst: &KernelInst, entry: &PtxEntry) -> TestResult<VkirInstJson> {
    let uint = |x| match x {
        U32Operand::Reg { reg } => U32OperandJson::Reg(reg.id),
        U32Operand::Imm { val } => U32OperandJson::Imm(val),
    };
    let float = |x| match x {
        F32Operand::Reg { reg } => F32OperandJson::Reg(reg.id),
        F32Operand::Bits { bits } => F32OperandJson::Bits(bits),
    };
    let wire_parity = |x| match x {
        ParityOperand::Reg { reg } => U32OperandJson::Reg(reg.id),
        ParityOperand::Imm { val } => U32OperandJson::Imm(val),
    };
    let barrier = |x| match x {
        MbarTarget::AddrReg { addr } => MbarTargetJson::AddrReg(addr.id),
        MbarTarget::StaticRegion { region_id } => MbarTargetJson::StaticRegion(region_id),
    };
    let special = |reg| match reg {
        SpecialReg::TidX => SpecialRegJson::TidX,
        SpecialReg::TidY => SpecialRegJson::TidY,
        SpecialReg::TidZ => SpecialRegJson::TidZ,
        SpecialReg::LaneId => SpecialRegJson::LaneId,
        SpecialReg::CtaIdX => SpecialRegJson::CtaIdX,
        SpecialReg::CtaIdY => SpecialRegJson::CtaIdY,
        SpecialReg::CtaIdZ => SpecialRegJson::CtaIdZ,
        SpecialReg::NCtaIdX => SpecialRegJson::NCtaIdX,
        SpecialReg::NCtaIdY => SpecialRegJson::NCtaIdY,
        SpecialReg::NCtaIdZ => SpecialRegJson::NCtaIdZ,
    };
    // Recover the wire spelling from the parsed PTX, not debug formatting or discriminants.
    let comparison = |op| -> TestResult<CmpOpJson> {
        let name = entry
            .stmts
            .iter()
            .find_map(|stmt| match stmt {
                PtxStmt::Inst(i) if i.opcode == "setp" && i.parse_setp_cmp() == Some(op) => {
                    i.modifiers.first()
                }
                _ => None,
            })
            .ok_or("comparison not found in PTX")?;
        Ok(serde_json::from_value(Value::String(name.clone()))?)
    };

    macro_rules! instructions {
        (@field $x:ident) => { *$x };
        (@field $x:ident: id) => { $x.id };
        (@field $x:ident: array) => { $x.map(|r| r.id) };
        (@field $x:ident: ids) => { $x.iter().map(|r| r.id).collect() };
        (@field $x:ident: cmp) => { comparison(*$x)? };
        (@field $x:ident: $convert:ident) => { $convert(*$x) };
        ($($unit:ident),+; $($name:ident { $($field:ident $(: $convert:ident)?),+ }),+ $(,)?) => {
            match inst {
                $(KernelInst::$unit => VkirInstJson::$unit {},)+
                $(KernelInst::$name { $($field),+ } => VkirInstJson::$name {
                    $($field: instructions!(@field $field $(: $convert)?)),+
                },)+
                other => return Err(format!("unsupported corpus instruction: {other:?}").into()),
            }
        };
    }
    Ok(instructions! {
        BarSync, FenceMbarrierInitReleaseCluster, FenceProxyAsyncSharedCta,
        BulkCommitGroup, WgmmaFence, WgmmaCommitGroup;
        LoadParamU32 { dst_r: id, param_id },
        LoadParamTensorMap { dst_rd: id, param_id },
        ReadSpecial { dst_r: id, reg: special },
        MovU32 { dst_r: id, src_u32: uint },
        MovF32 { dst_f: id, src_f32: float },
        SmemBase { dst_r: id, region_id },
        AddU32 { dst_r: id, lhs_r: id, rhs_u32: uint },
        SubU32 { dst_r: id, lhs_r: id, rhs_u32: uint },
        MulLoU32 { dst_r: id, lhs_r: id, rhs_u32: uint },
        MadLoU32 { dst_r: id, a_r: id, b_u32: uint, c_r: id },
        MinU32 { dst_r: id, lhs_r: id, rhs_r: id },
        ShlB32 { dst_r: id, src_r: id, shift },
        ShrU32 { dst_r: id, src_r: id, shift },
        AndB32 { dst_r: id, src_r: id, mask },
        XorB32 { dst_r: id, lhs_r: id, rhs_u32: uint },
        SelpU32 { dst_r: id, a_u32: uint, b_u32: uint, pred: id },
        CvtU64U32 { dst_rd: id, src_r: id },
        OrB64Imm { dst_rd: id, src_rd: id, imm64 },
        AddU64Imm { dst_rd: id, lhs_rd: id, imm64 },
        SetpU32 { dst_p: id, op: cmp, lhs_r: id, rhs_u32: uint },
        AddF32 { dst_f: id, lhs_f: id, rhs_f32: float },
        SubF32 { dst_f: id, lhs_f: id, rhs_f: id },
        MulF32 { dst_f: id, lhs_f: id, rhs_f32: float },
        FmaRnF32 { dst_f: id, a_f: id, b_f: id, c_f: id },
        MaxF32 { dst_f: id, lhs_f: id, rhs_f: id },
        SelpF32 { dst_f: id, a_f32: float, b_f: id, pred: id },
        Ex2ApproxF32 { dst_f: id, src_f: id, ftz },
        RcpApproxFtzF32 { dst_f: id, src_f: id },
        CvtRnBf16x2F32 { dst_r: id, hi_f: id, lo_f: id },
        ShflSyncBflyF32 { dst_f: id, src_f: id, offset, clamp, membermask },
        LdMatrixX4B16 { dst_r4: array, addr_r: id, trans },
        StMatrixX4B16 { addr_r: id, vals_r4: array, trans },
        TmaLoadG2S { map_id, desc_rd: id, dst_smem: id, coords: ids, mbar: barrier },
        TmaStoreS2G { map_id, desc_rd: id, coords: ids, src_smem: id },
        BulkWaitGroup { max_pending, read_only },
        MbarrierInit { target: barrier, expected_arrivals },
        MbarrierArriveExpectTx { target: barrier, tx_bytes },
        MbarrierArrive { target: barrier },
        MbarrierWaitParity { target: barrier, parity: wire_parity, pred: id },
        SetMaxNReg { regs, is_inc },
        MmaSyncBf16M16N8K16 { d_f4: array, a_r4: array, b_r2: array, c_f4: array },
        WgmmaMmaAsyncSsBf16 { d_regs: ids, desc_a: id, desc_b: id, n_dim, scale_d, trans_a, trans_b },
        WgmmaMmaAsyncRsBf16 { d_regs: ids, a_r4: array, desc_b: id, n_dim, scale_d, trans_b },
        WgmmaWaitGroup { max_pending },
    })
}

fn wire_body(body: &[KernelStmt], entry: &PtxEntry) -> TestResult<Vec<VkirStmtJson>> {
    let mut result = Vec::with_capacity(body.len());
    for stmt in body {
        result.push(match stmt {
            KernelStmt::Inst { site_id, inst } => VkirStmtJson::Inst {
                site_id: *site_id,
                inst: wire_inst(inst, entry)?,
            },
            KernelStmt::If {
                site_id,
                cond,
                then_body,
                else_body,
            } => VkirStmtJson::If {
                site_id: *site_id,
                cond: cond.id,
                then_body: wire_body(then_body, entry)?,
                else_body: wire_body(else_body, entry)?,
            },
            KernelStmt::WhileLtU32 {
                site_id,
                iv,
                limit,
                step,
                cond_pred,
                loop_state_u32,
                loop_state_f32,
                body,
            } => VkirStmtJson::WhileLtU32 {
                site_id: *site_id,
                iv: iv.id,
                limit: limit.id,
                step: *step,
                cond_pred: cond_pred.id,
                loop_state_u32: loop_state_u32.iter().map(|r| r.id).collect(),
                loop_state_f32: loop_state_f32.iter().map(|r| r.id).collect(),
                body: wire_body(body, entry)?,
            },
        });
    }
    Ok(result)
}

fn lift(corpus: &Path, ptx: &str) -> TestResult<VkirProgramJson> {
    let spec = OpSpec::from_json_str(&fs::read_to_string(corpus.join("spec.json"))?)
        .map_err(|e| e.to_string())?;
    let launch = LaunchBinding::from_json_str(&fs::read_to_string(corpus.join("launch.json"))?)
        .map_err(|e| e.to_string())?;
    let module = parse_ptx(ptx).map_err(|errors| format!("invalid PTX: {errors:?}"))?;
    let entry = module.entry(&launch.entry).ok_or("missing kernel entry")?;
    let mut params = Vec::new();
    for param in &entry.params {
        params.push(VkirParamJson {
            name: param.name.clone(),
            kind: match (param.dtype.as_str(), param.align, param.array_len) {
                ("b8", Some(64), Some(128)) => ParamKindJson::TensorMap,
                ("u32", None, None) => ParamKindJson::U32,
                _ => return Err(format!("unexpected parameter {param:?}").into()),
            },
        });
    }
    let mut shared = Vec::new();
    for decl in module.extern_shared.iter().chain(&entry.shared) {
        let (elem_kind, elem_bytes) = match decl.elem_type.as_str() {
            "b8" => (SharedElemKindJson::B8, 1),
            "b64" => (SharedElemKindJson::B64, 8),
            _ => return Err(format!("unexpected shared declaration {decl:?}").into()),
        };
        shared.push(VkirSharedJson {
            name: decl.name.clone(),
            align: decl.align,
            elem_kind,
            elem_bytes,
            count: decl.count.unwrap_or_default(),
            is_extern: decl.is_extern,
        });
    }
    // Bind tensor map and shared region IDs in declaration order before lifting instructions.
    let mut ir = VkirProgramJson {
        format: "vkir-1".into(),
        entry: entry.name.clone(),
        target_sm: module.target.to_string(),
        maxnreg: entry.maxnreg,
        params,
        shared,
        regs: VkirRegsJson {
            p: 0,
            h: 0,
            r: 0,
            rd: 0,
            f: 0,
        },
        body: Vec::new(),
    };
    let (_, abi, _, _) = lower_launch_and_vkir_to_core(&spec, &launch, &ir)?;
    let program = lift_ptx_to_core_program(ptx, &abi)?;
    ir.regs = VkirRegsJson {
        p: program.reg_p_count,
        h: program.reg_h_count,
        r: program.reg_r_count,
        rd: program.reg_rd_count,
        f: program.reg_f_count,
    };
    ir.body = wire_body(&program.body, entry)?;
    let (_, _, lowered, _) = lower_launch_and_vkir_to_core(&spec, &launch, &ir)?;
    assert_eq!(lowered, program);
    Ok(ir)
}

struct Fixture {
    corpus: PathBuf,
    spec: PathBuf,
    dir: PathBuf,
    ir: VkirProgramJson,
}

impl Fixture {
    fn new(kernel: &str) -> TestResult<Self> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let corpus = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../corpus")
            .join(kernel);
        let ir = lift(&corpus, &fs::read_to_string(corpus.join("kernel.ptx"))?)?;
        let dir = env::temp_dir().join(format!(
            "vk-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir)?;
        let spec = corpus.join("spec.json");
        let fixture = Self {
            corpus,
            spec,
            dir,
            ir,
        };
        fixture.write_ir()?;
        Ok(fixture)
    }

    fn write_ir(&self) -> TestResult {
        fs::write(
            self.dir.join("kernel.vkir.json"),
            serde_json::to_vec(&self.ir)?,
        )?;
        Ok(())
    }

    fn command(&self, command: &str) -> TestResult<Command> {
        let mut cmd = self.base_command(command, "--ir", Path::new("kernel.vkir.json"))?;
        if command == "compile" {
            cmd.args([
                "--out-proof",
                "out.proof.json",
                "--out-ptx",
                "out.ptx",
                "--out-attestation",
                "statement.intoto.json",
            ]);
        }
        Ok(cmd)
    }

    fn base_command(&self, command: &str, source: &str, path: &Path) -> TestResult<Command> {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_verikernel"));
        cmd.current_dir(&self.dir)
            .env_remove("VERUS_Z3_PATH")
            .args([command, source])
            .arg(path)
            .arg("--spec")
            .arg(&self.spec)
            .arg("--launch")
            .arg(self.corpus.join("launch.json"))
            .arg("--json");
        if command == "compile" {
            // Keep the real CUDA assembler available without restoring the solver paths.
            let path = env::var_os("PATH").ok_or("missing PATH")?;
            let cuda_bin = env::split_paths(&path)
                .find(|dir| dir.join("ptxas").is_file())
                .ok_or("ptxas is required for certified compilation")?;
            assert!(!cuda_bin.join("z3").exists());
            cmd.env("PATH", cuda_bin).args(["--out-cubin", "out.cubin"]);
        } else {
            cmd.env("PATH", "/nonexistent-solvers-dir");
        }
        Ok(cmd)
    }

    fn assert_unpublished(&self, report: &Value) -> TestResult {
        assert_eq!(report.get("cubin"), Some(&Value::Null));
        assert_eq!(report.get("candidate_path"), Some(&Value::Null));
        // Only inputs may remain, not even temporary assembler files.
        for entry in fs::read_dir(&self.dir)? {
            let name = entry?.file_name();
            assert!(
                name == "kernel.vkir.json" || name == "proof.json",
                "unexpected artifact {name:?}: {report}"
            );
        }
        Ok(())
    }

    fn reject(&self, extra_args: &[&str], code: &str) -> TestResult {
        for command in ["verify", "compile"] {
            let mut cmd = self.command(command)?;
            if command == "compile" {
                cmd.args(CANDIDATE_ARGS);
            } else {
                cmd.args(["--out-proof", "out.proof.json", "--out-ptx", "out.ptx"]);
            }
            let report = run(cmd.args(extra_args), 1)?;
            assert_eq!(report["failures"][0]["code"], code, "{report}");
            assert_eq!(report["timing_ms"].get("ptxas_ms"), Some(&Value::Null));
            self.assert_unpublished(&report)?;
        }
        Ok(())
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn run(cmd: &mut Command, expected_exit: i32) -> TestResult<Value> {
    run_mode(cmd, expected_exit, "certified_ir")
}

fn run_mode(cmd: &mut Command, expected_exit: i32, expected_mode: &str) -> TestResult<Value> {
    let out = cmd.output()?;
    assert_eq!(
        out.status.code(),
        Some(expected_exit),
        "{cmd:?}\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout)?;
    assert_eq!(
        report["verdict"],
        match expected_exit {
            0 => "PASS",
            2 => "INCONCLUSIVE",
            _ => "FAIL",
        }
    );
    if expected_exit == 0 {
        assert_eq!(report["failures"].as_array().map(Vec::len), Some(0));
    }
    assert_eq!(report["verification_mode"], expected_mode);
    assert_eq!(report["online_smt_used"], false);
    Ok(report)
}

fn check_times(report: &Value, compiled: bool) -> TestResult {
    let times = &report["timing_ms"];
    let mut sum = 0.0;
    for key in ["synth_ms", "check_emit_ms", "ptxas_ms"] {
        if key == "ptxas_ms" && !compiled {
            assert_eq!(times.get(key), Some(&Value::Null));
            continue;
        }
        let ms = times[key]
            .as_f64()
            .ok_or_else(|| format!("invalid {key}: {times}"))?;
        assert!(ms > 0.0, "{times}");
        sum += ms;
    }
    assert!(
        times["total_ms"].as_f64().is_some_and(|ms| ms >= sum),
        "{times}"
    );
    Ok(())
}

fn verify_and_compile(kernel: &str) -> TestResult {
    let f = Fixture::new(kernel)?;
    let verify = run(
        f.command("verify")?
            .args(["--out-proof", "proof.json", "--out-ptx", "verified.ptx"]),
        0,
    )?;
    assert_eq!(verify["command"], "verify");
    check_times(&verify, false)?;
    let proof = fs::read_to_string(f.dir.join("proof.json"))?;
    parse_proof_json(&proof)?;
    let ptx = fs::read_to_string(f.dir.join("verified.ptx"))?;
    assert!(
        ptx.contains("L_1:"),
        "expected canonical control flow labels"
    );
    assert_eq!(lift(&f.corpus, &ptx)?, f.ir);

    let replay = run(f.command("verify")?.args(["--proof", "proof.json"]), 0)?;
    assert!(verify["proof_digest"].is_u64());
    assert_eq!(replay["proof_digest"], verify["proof_digest"]);

    let compile = check_compile(&f, &[])?;
    assert_eq!(verify["proof_digest"], compile["proof_digest"]);
    assert_eq!(compile.get("candidate_path"), Some(&Value::Null));
    assert!(!f.dir.join("out.candidate.json").try_exists()?);
    assert_eq!(fs::read_to_string(f.dir.join("out.ptx"))?, ptx);
    assert_eq!(fs::read_to_string(f.dir.join("out.proof.json"))?, proof);
    Ok(())
}

fn check_compile(f: &Fixture, extra_args: &[&str]) -> TestResult<Value> {
    let compile = run(f.command("compile")?.args(extra_args), 0)?;
    assert_eq!(compile["command"], "compile");
    check_times(&compile, true)?;
    let binary = fs::read(f.dir.join("out.cubin"))?;
    assert!(binary.starts_with(b"\x7fELF"));
    assert_eq!(compile["cubin"]["entry"], f.ir.entry);
    assert_eq!(compile["cubin"]["arch"], f.ir.target_sm);
    assert_eq!(compile["cubin"]["cubin_bytes"], binary.len());
    assert_eq!(compile["cubin"]["spill_bytes"], 0);
    assert_eq!(compile["cubin"]["sha256"], sha256_hex(&binary));

    let statement: Value = serde_json::from_slice(&fs::read(f.dir.join("statement.intoto.json"))?)?;
    assert_eq!(compile["attestation_path"], "statement.intoto.json");
    assert_eq!(statement["_type"], "https://in-toto.io/Statement/v1");
    assert_eq!(
        statement["predicateType"],
        "https://verikernel.dev/attestation/v1"
    );
    assert_eq!(
        statement["subject"],
        json!([{"name":"out.cubin", "digest":{"sha256":sha256_hex(&binary)}}])
    );
    let predicate = &statement["predicate"];
    assert_eq!(predicate["verification_mode"], "certified_ir");
    assert_eq!(predicate["online_smt_used"], false);
    assert_eq!(predicate["multicast_verified"], false);
    assert_eq!(predicate["entry"], f.ir.entry);
    assert_eq!(predicate["target_sm"], f.ir.target_sm);
    assert_eq!(predicate["proof_digest"], compile["proof_digest"]);
    assert!(predicate.get("ptx_attribution").is_none());
    check_times(predicate, true)?;
    for key in ["synth_ms", "check_emit_ms", "ptxas_ms"] {
        assert_eq!(
            predicate["timing_ms"][key], compile["timing_ms"][key],
            "{key}"
        );
    }
    let materials = predicate["materials"]
        .as_array()
        .ok_or("missing materials")?;
    assert_eq!(materials.len(), 5);
    for (name, path) in [
        ("kernel.vkir.json", f.dir.join("kernel.vkir.json")),
        ("spec.json", f.spec.clone()),
        ("launch.json", f.corpus.join("launch.json")),
        ("proof.json", f.dir.join("out.proof.json")),
        ("emitted.ptx", f.dir.join("out.ptx")),
    ] {
        let hash = sha256_hex(&fs::read(path)?);
        assert!(
            materials.contains(&json!({"name":name,"digest":{"sha256":hash}})),
            "{name}"
        );
    }
    let spec: OpSpec = serde_json::from_slice(&fs::read(&f.spec)?)?;
    let launch: LaunchBinding = serde_json::from_slice(&fs::read(f.corpus.join("launch.json"))?)?;
    assert_eq!(predicate["op_name"], spec.op_name);
    let contract = &predicate["verified_contract"];
    for (name, bound) in &spec.dims {
        let (min, max) = bound.admissible_bounds().ok_or("empty bounds")?;
        assert_eq!(contract["dims"][name]["min"], min);
        assert_eq!(contract["dims"][name]["max"], max);
        assert_eq!(
            contract["dims"][name]["multiple_of"],
            bound.multiple_of.unwrap_or(1)
        );
    }
    assert_eq!(contract["block"], json!(launch.block));
    assert_eq!(contract["static_smem_bytes"], launch.static_smem_bytes);
    assert_eq!(contract["dynamic_smem_bytes"], launch.dynamic_smem_bytes);
    assert_eq!(contract["max_smem_limit"], launch.max_smem_limit);
    let alignment =
        f.ir.shared
            .iter()
            .find(|s| s.is_extern)
            .ok_or("no extern shared memory")?
            .align;
    let aligned = launch.static_smem_bytes.next_multiple_of(alignment);
    assert_eq!(contract["aligned_static_smem_bytes"], aligned);
    let smem = compile["cubin"]["smem_bytes"]
        .as_u64()
        .ok_or("missing static SMEM")?;
    assert!(smem > 0 && smem <= u64::from(aligned));
    assert!(smem + u64::from(launch.dynamic_smem_bytes) <= u64::from(launch.max_smem_limit));
    if spec.op_name == "tiled_gemm_bf16_mma" {
        assert_eq!(
            contract["value_ranges"]["a"],
            json!({"lo":{"m":"-1","e":-1},"hi":{"m":"1","e":-1}})
        );
        let tolerance = verikernel_spec_io::f64_to_dy_round_down(0.01).ok_or("tolerance")?;
        assert_eq!(
            contract["tolerances"]["c"]["abs_tol"],
            json!({"m":tolerance.m.to_string(),"e":tolerance.e})
        );
        assert_eq!(contract["tolerances"]["c"]["scale_by_magnitude"], true);
    }
    Ok(compile)
}

fn check_candidate(kernel: &str, grid_dims: [(&str, u64); 2]) -> TestResult {
    let mut f = Fixture::new(kernel)?;
    // The grid depends on dimensions absent from the PTX scalar ABI. VeriEngine cannot
    // express those as op parameters, even though the dynamic kernel is certified.
    let failure = run(f.command("compile")?.args(CANDIDATE_ARGS), 1)?;
    assert_eq!(
        failure["failures"][0]["code"], "VeriEngineAdapterError",
        "{failure}"
    );
    assert!(
        failure["failures"][0]["message"]
            .as_str()
            .is_some_and(|m| m.contains("grid dimension"))
    );
    assert!(failure["timing_ms"]["ptxas_ms"].is_number());
    f.assert_unpublished(&failure)?;

    // Specialize only the missing grid dimensions, leaving the reduction dimension dynamic.
    let mut spec: OpSpec = serde_json::from_slice(&fs::read(&f.spec)?)?;
    for (name, value) in grid_dims {
        let dim = spec.dims.get_mut(name).ok_or("missing grid dimension")?;
        assert_eq!(dim.eq, None);
        dim.eq = Some(value);
        assert_eq!(dim.admissible_bounds(), Some((value, value)));
    }
    f.spec = f.dir.join("fixed-grid.spec.json");
    fs::write(&f.spec, serde_json::to_vec(&spec)?)?;
    let compile = check_compile(&f, &CANDIDATE_ARGS)?;
    assert_eq!(compile["candidate_path"], "out.candidate.json");
    let candidate: OpCandidate =
        serde_json::from_slice(&fs::read(f.dir.join("out.candidate.json"))?)?;
    assert_eq!(candidate.op, "verified_tile");
    assert_eq!(candidate.patch.modules.len(), 1);
    let module = &candidate.patch.modules[0];
    assert_eq!(module.target_sm, f.ir.target_sm);
    assert_eq!(module.source, "out.cubin");
    assert_eq!(compile["cubin"]["sha256"], module.sha256);
    Ok(())
}

#[test]
fn gemm_sm120a() -> TestResult {
    verify_and_compile(GEMM_SM120A)
}

#[test]
fn gemm_sm90a() -> TestResult {
    verify_and_compile(GEMM_SM90A)
}

#[test]
fn attn_sm120a() -> TestResult {
    verify_and_compile(ATTN_SM120A)
}

#[test]
fn attn_sm90a() -> TestResult {
    verify_and_compile(ATTN_SM90A)
}

#[test]
fn gemm_candidate_requires_fixed_unbound_grid_dimensions() -> TestResult {
    for kernel in [GEMM_SM120A, GEMM_SM90A] {
        check_candidate(kernel, [("M", 4096), ("N", 4096)])?;
    }
    Ok(())
}

#[test]
fn attention_candidate_requires_fixed_unbound_grid_dimensions() -> TestResult {
    for kernel in [ATTN_SM120A, ATTN_SM90A] {
        check_candidate(kernel, [("B", 1), ("H_q", 32)])?;
    }
    Ok(())
}

// Both warpgroup roles have one reduction loop in the sm_120a programs.
fn reduction_loop(
    ir: &mut VkirProgramJson,
    iv_id: u32,
) -> TestResult<(&mut u32, &mut [VkirStmtJson])> {
    for stmt in &mut ir.body {
        if let VkirStmtJson::If {
            then_body,
            else_body,
            ..
        } = stmt
        {
            for child in then_body.iter_mut().chain(else_body) {
                if let VkirStmtJson::WhileLtU32 { iv, step, body, .. } = child
                    && *iv == iv_id
                {
                    return Ok((step, body));
                }
            }
        }
    }
    Err(format!("missing reduction loop for %r{iv_id}").into())
}

#[test]
fn skip_k_tiles() -> TestResult {
    let mut f = Fixture::new(GEMM_SM120A)?;
    // Preserve matching producer and consumer trip counts while skipping alternate K tiles.
    for iv in [22, 53] {
        let (step, _) = reduction_loop(&mut f.ir, iv)?;
        assert_eq!(*step, 64);
        *step = 128;
    }
    f.write_ir()?;
    f.reject(&[], "LoopStepMismatch")
}

#[test]
fn unmask_future() -> TestResult {
    let mut f = Fixture::new(ATTN_SM120A)?;
    let (_, body) = reduction_loop(&mut f.ir, 152)?;
    let guard = body
        .iter_mut()
        .find_map(|stmt| match stmt {
            VkirStmtJson::Inst {
                inst: VkirInstJson::SetpU32 { dst_p: 8, op, .. },
                ..
            } => Some(op),
            _ => None,
        })
        .ok_or("missing diagonal tile guard")?;
    assert_eq!(*guard, CmpOpJson::Ge);
    *guard = CmpOpJson::Gt;
    f.write_ir()?;
    f.reject(&[], "CausalMaskMismatch")
}

#[test]
fn late_rescale() -> TestResult {
    let mut f = Fixture::new(ATTN_SM120A)?;
    let (_, body) = reduction_loop(&mut f.ir, 152)?;
    let rescale = body
        .iter()
        .position(|s| {
            matches!(
                s,
                VkirStmtJson::Inst {
                    inst: VkirInstJson::MulF32 {
                        dst_f: 65,
                        lhs_f: 65,
                        rhs_f32: F32OperandJson::Reg(186)
                    },
                    ..
                }
            )
        })
        .ok_or("missing accumulator rescale")?;
    let update = body
        .iter()
        .position(|s| {
            matches!(
                s,
                VkirStmtJson::Inst {
                    inst: VkirInstJson::MmaSyncBf16M16N8K16 {
                        d_f4: [65, 66, 67, 68],
                        ..
                    },
                    ..
                }
            )
        })
        .ok_or("missing probability-value update")?;
    assert!(rescale < update);
    body[rescale..=update].rotate_left(1);
    f.write_ir()?;
    f.reject(&[], "AttentionLateRescale")
}

#[test]
fn tampered_proof_is_not_replaced_by_synthesis() -> TestResult {
    let f = Fixture::new(GEMM_SM90A)?;
    run(f.command("verify")?.args(["--out-proof", "proof.json"]), 0)?;
    let path = f.dir.join("proof.json");
    let mut proof = parse_proof_json(&fs::read_to_string(&path)?)?;
    let ProofWitnessJson::Gemm(gemm) = &mut proof else {
        return Err("expected a GEMM witness".into());
    };
    assert_eq!(gemm.tile_k, 64);
    gemm.tile_k = 128;
    fs::write(path, serde_json::to_vec(&proof)?)?;
    f.reject(&["--proof", "proof.json"], "LoopStepMismatch")
}

#[test]
fn ir_rejects_legacy_solver_and_domain_flags() -> TestResult {
    let f = Fixture::new(GEMM_SM120A)?;
    for flags in [["--solver", "dual"], ["--require", "memory"]] {
        let report = run(f.command("verify")?.args(flags), 1)?;
        assert_eq!(report["failures"][0]["code"], "InvalidCliArg", "{report}");
    }
    Ok(())
}

#[test]
fn default_compile_publishes_only_the_cubin() -> TestResult {
    let f = Fixture::new(GEMM_SM120A)?;
    let report = run(
        &mut f.base_command("compile", "--ir", Path::new("kernel.vkir.json"))?,
        0,
    )?;
    assert!(report["attestation_path"].is_null());
    assert!(report["candidate_path"].is_null());
    assert_eq!(report["cubin"]["spill_bytes"], 0);
    assert!(fs::read(f.dir.join("out.cubin"))?.starts_with(b"\x7fELF"));
    assert_eq!(fs::read_dir(&f.dir)?.count(), 2);
    Ok(())
}

#[test]
fn ptx_replays_ir_proof_and_only_emitted_bytes_are_assembled() -> TestResult {
    let f = Fixture::new(GEMM_SM120A)?;
    let ir = check_compile(&f, &[])?;
    let bytes = fs::read(f.dir.join("out.cubin"))?;
    let emitted = fs::read_to_string(f.dir.join("out.ptx"))?;
    let original = format!("// Not part of certified emission.\n{emitted}");
    fs::write(f.dir.join("input.ptx"), &original)?;
    let proof = format!(
        "  {}\r\n",
        fs::read_to_string(f.dir.join("out.proof.json"))?
    );
    fs::write(f.dir.join("proof.json"), &proof)?;
    for command in ["verify", "compile"] {
        let mut cmd = f.base_command(command, "--ptx", Path::new("input.ptx"))?;
        cmd.args([
            "--proof",
            "proof.json",
            "--out-proof",
            "checked.json",
            "--out-ptx",
            "checked.ptx",
        ]);
        if command == "compile" {
            cmd.args(["--out-attestation", "out.cubin.intoto.json"]);
        }
        let report = run(&mut cmd, 0)?;
        assert_eq!(report["ptx_attribution"], "emitted_canonical_only");
        assert_eq!(report["first_diff_byte"], 0);
        assert_eq!(report["proof_digest"], ir["proof_digest"]);
        assert_eq!(report["timing_ms"]["synth_ms"], 0.0);
        assert_eq!(fs::read_to_string(f.dir.join("checked.ptx"))?, emitted);
        assert_eq!(fs::read_to_string(f.dir.join("checked.json"))?, proof);
    }
    assert_eq!(fs::read(f.dir.join("out.cubin"))?, bytes);
    let statement: Value = serde_json::from_slice(&fs::read(f.dir.join("out.cubin.intoto.json"))?)?;
    let predicate = &statement["predicate"];
    assert_eq!(predicate["ptx_attribution"], "emitted_canonical_only");
    assert_eq!(predicate["first_diff_byte"], 0);
    for (name, raw) in [
        ("kernel.ptx", original),
        ("emitted.ptx", emitted),
        ("proof.json", proof),
    ] {
        assert!(
            predicate["materials"]
                .as_array()
                .ok_or("missing materials")?
                .contains(&json!({"name":name,"digest":{"sha256":sha256_hex(raw.as_bytes())}}))
        );
    }
    let exact = run(
        &mut f.base_command("verify", "--ptx", Path::new("checked.ptx"))?,
        0,
    )?;
    assert_eq!(exact["ptx_attribution"], "exact_match");
    assert!(exact.get("first_diff_byte").is_none());
    let text = Command::new(env!("CARGO_BIN_EXE_verikernel"))
        .current_dir(&f.dir)
        .env("PATH", "/nonexistent-solvers-dir")
        .args(["verify", "--ptx", "input.ptx", "--spec"])
        .arg(&f.spec)
        .arg("--launch")
        .arg(f.corpus.join("launch.json"))
        .output()?;
    let stdout = String::from_utf8(text.stdout)?;
    assert!(text.status.success(), "{stdout}");
    assert!(stdout.contains("ptx_attribution=emitted_canonical_only · first_diff_byte=0"));
    assert!(
        stdout
            .lines()
            .all(|s| s.contains(" · ") && s.ends_with("ms"))
    );
    assert!(
        stdout
            .lines()
            .last()
            .is_some_and(|s| s.starts_with("PASS · "))
    );
    Ok(())
}

#[test]
fn lifted_ptx_must_pass_the_same_checker_before_assembly() -> TestResult {
    let f = Fixture::new(GEMM_SM120A)?;
    let ptx = fs::read_to_string(f.corpus.join("kernel.ptx"))?
        .replace("%r22, %r22, 64;", "%r22, %r22, 128;")
        .replace("%r53, %r53, 64;", "%r53, %r53, 128;");
    fs::write(f.dir.join("bad.ptx"), ptx)?;
    for command in ["verify", "compile"] {
        let report = run(
            &mut f.base_command(command, "--ptx", Path::new("bad.ptx"))?,
            1,
        )?;
        assert_eq!(report["failures"][0]["code"], "LoopStepMismatch");
        assert!(report["timing_ms"]["ptxas_ms"].is_null());
        assert!(!f.dir.join("out.cubin").exists());
    }
    Ok(())
}

#[test]
fn dsl_candidate_applies_to_verified_veriengine_graph() -> TestResult {
    let mut f = Fixture::new(GEMM_SM120A)?;
    let mut kernel = KernelBuilder::new("scale");
    let tid = kernel.tid_x();
    let cta = kernel.ctaid_x();
    let index = kernel.mad_lo_u32_imm(cta, 32, tid);
    let dst = kernel.param_ptr("dst");
    let src = kernel.param_ptr("src");
    let input = kernel.global_addr_1d(src, index, 4);
    let output = kernel.global_addr_1d(dst, index, 4);
    let value = kernel.ld_global_f32(input);
    let scaled = kernel.mul_f32_imm(value, 0.5);
    kernel.st_global_f32(output, scaled);
    let (ir, ptx, _) = kernel.finish_vkir_json()?;
    f.corpus = f.dir.clone();
    f.spec = f.dir.join("spec.json");
    fs::write(f.dir.join("kernel.vkir.json"), ir)?;
    fs::write(f.dir.join("kernel.ptx"), ptx)?;
    fs::write(
        &f.spec,
        r#"{
        "op_name":"scale", "dims":{"L":{"eq":32,"multiple_of":32}},
        "params":[{"kind":"buffer","name":"x","dtype":"f32","shape":["L"],"access":"in",
                   "value_range":{"min":-0.5,"max":0.5}},
                  {"kind":"buffer","name":"y","dtype":"f32","shape":["L"],"access":"out",
                   "tolerance":{"abs_tol":0.25,"rel_tol":0.015625,"scale":"magnitude"}}],
        "numerics":{"mode":"exact_algebraic","min_acc_dtype":"f32"},
        "math":[{"op":"pointwise","out":"y","func":"scale","inputs":["x"],"const_f64":0.5}]
    }"#,
    )?;
    fs::write(
        f.dir.join("launch.json"),
        r#"{
        "entry":"scale", "target_sm":"sm_120a", "block":[32,1,1],
        "grid":["cdiv(L,32)","1","1"], "arg_map":["y","x"]
    }"#,
    )?;
    let verified = run(&mut f.command("verify")?, 0)?;
    let compiled = run(
        f.base_command("compile", "--ptx", Path::new("kernel.ptx"))?
            .args(CANDIDATE_ARGS)
            .args(["--module-name", "scaled_module"]),
        0,
    )?;
    assert_eq!(verified["proof_digest"], compiled["proof_digest"]);
    let candidate: OpCandidate =
        serde_json::from_slice(&fs::read(f.dir.join("out.candidate.json"))?)?;
    assert_eq!(candidate.op, "verified_tile");
    assert_eq!(candidate.patch.modules[0].name, "scaled_module");
    assert_eq!(
        candidate.patch.modules[0].sha256,
        compiled["cubin"]["sha256"]
    );
    assert!(
        candidate
            .patch
            .provenance
            .repro_cmd
            .contains("--ptx 'kernel.ptx'")
    );
    assert!(
        candidate
            .patch
            .provenance
            .repro_cmd
            .contains("--op-name 'verified_tile'")
    );
    let mut graph = StepBuilder::new();
    let x = graph.input("x", DType::F32, [32]);
    let y = graph.output("y", DType::F32, [32]);
    let module = graph.module(
        "baseline",
        "a".repeat(64),
        "baseline.cubin",
        ModuleKind::Cubin,
        "sm_120a",
    );
    let op = graph.op("verified_tile", |op| {
        let src = op.buf("x", DType::F32, Access::In);
        let dst = op.buf("y", DType::F32, Access::Out);
        op.kernel_1d(
            module,
            "baseline",
            1u64,
            32,
            vec![KernelArg::param(src), KernelArg::param(dst)],
        );
    });
    graph.step_program("step", true, |p| {
        p.call(op, |call| {
            call.buf(x).buf(y);
        });
    });
    let baseline = veriengine_step::verify(graph.build())?;
    let patched = veriengine_opt::apply_patch(baseline.graph(), &candidate.op, &candidate.patch)?;
    let checked = veriengine_step::verify(patched.graph().clone())?;
    let veriengine_step::LaunchAction::Kernel { args, .. } =
        &veriengine_step::graph_ir(checked.graph()).ops[0].launches[0].action
    else {
        return Err("not a kernel launch".into());
    };
    assert_eq!(
        *args,
        [
            KernelArg::param(veriengine_step::ParamIdx(1)),
            KernelArg::param(veriengine_step::ParamIdx(0))
        ]
    );
    Ok(())
}

#[test]
fn conflicting_attestation_path_leaves_previous_artifacts_intact() -> TestResult {
    let f = Fixture::new(GEMM_SM120A)?;
    fs::write(f.dir.join("out.cubin"), "old")?;
    let report = run(
        f.base_command("compile", "--ir", Path::new("kernel.vkir.json"))?
            .args([
                "--out-attestation",
                "./out.cubin",
                "--out-proof",
                "out.proof.json",
            ]),
        1,
    )?;
    assert_eq!(report["failures"][0]["code"], "IoWriteOutput");
    assert_eq!(fs::read(f.dir.join("out.cubin"))?, b"old");
    assert_eq!(fs::read_dir(&f.dir)?.count(), 2);
    Ok(())
}

#[test]
fn lifted_projections_cannot_authorize_assembly_or_replace_a_proof() -> TestResult {
    let mut f = Fixture::new(GEMM_SM120A)?;
    f.corpus = f.dir.clone();
    f.spec = f.dir.join("spec.json");
    let ptx = r#".version 8.7
.target sm_120a
.address_size 64

.visible .entry scale_general(
    .param .u64 x,
    .param .u64 y,
    .param .u32 n
) {
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [x];
    ld.param.u64 %rd1, [y];
    ld.param.u32 %r0, [n];
    mov.u32 %r1, %ctaid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r1, 32, %r2;
    setp.ge.u32 %p0, %r3, %r0;
    @%p0 bra DONE;
    mul.wide.u32 %rd2, %r3, 4;
    add.u64 %rd3, %rd0, %rd2;
    add.u64 %rd4, %rd1, %rd2;
    ld.global.f32 %f0, [%rd3];
    mul.f32 %f1, %f0, 0f40000000;
    st.global.f32 [%rd4], %f1;
DONE:
    ret;
}
"#;
    let spec = r#"{
        "op_name": "scale_general",
        "dims": {"n": {"min": 1, "max": 4096}},
        "params": [
            {"kind": "buffer", "name": "x", "dtype": "f32", "shape": ["n"], "access": "in",
             "value_range": {"min": -16.0, "max": 16.0}},
            {"kind": "buffer", "name": "y", "dtype": "f32", "shape": ["n"], "access": "out"},
            {"kind": "scalar", "name": "n", "dtype": "u32", "binds_dim": "n"}
        ],
        "numerics": {"mode": "exact_algebraic", "min_acc_dtype": "f32", "require_finite": true},
        "math": [{"op": "pointwise", "out": "y", "func": "scale", "inputs": ["x"], "const_f64": 2.0}]
    }"#;
    let launch = r#"{
        "entry": "scale_general",
        "target_sm": "sm_120a",
        "block": [32, 1, 1],
        "grid": ["cdiv(n, 32)", "1", "1"],
        "arg_map": ["x", "y", "n"]
    }"#;

    let kernel = Path::new("kernel.ptx");
    fs::write(f.dir.join(kernel), ptx)?;
    fs::write(&f.spec, spec)?;
    fs::write(f.dir.join("launch.json"), launch)?;

    let mut cmd = f.base_command("verify", "--ptx", kernel)?;
    cmd.arg("--lifted");
    let ok = run_mode(&mut cmd, 0, "lifted_projections")?;
    assert_eq!(ok["ptx_attribution"], "lifted_input_ptx");
    assert!(ok["proof_digest"].is_null());
    for key in ["safety_obligations", "cfg_blocks", "func_obligations"] {
        assert!(ok["projections"][key].as_u64().is_some_and(|n| n > 0));
    }

    // This guarded kernel is outside the canonical emitter's instruction subset.
    for command in ["verify", "compile"] {
        let mut canonical = f.base_command(command, "--ptx", kernel)?;
        canonical.args(["--out-ptx", "out.ptx", "--out-proof", "out.proof.json"]);
        if command == "compile" {
            canonical.args(["--out-attestation", "statement.intoto.json"]);
        }
        let rejected = run(&mut canonical, 1)?;
        assert!(rejected["timing_ms"]["ptxas_ms"].is_null());
        assert!(rejected.get("projections").is_none());
    }
    for file in [
        "out.cubin",
        "statement.intoto.json",
        "out.ptx",
        "out.proof.json",
    ] {
        assert!(!f.dir.join(file).exists());
    }

    fs::write(f.dir.join(kernel), ptx.replace("0f40000000", "0f40400000"))?;
    let mismatch = run_mode(&mut cmd, 1, "lifted_projections")?;
    assert_eq!(mismatch["entry"], "scale_general");
    let failure = &mismatch["failures"][0];
    assert_eq!(failure["domain"], "functional");
    assert_eq!(failure["code"], "OutputValueMismatch");
    assert!(failure["site_id"].as_u64().is_some_and(|i| i > 0));

    fs::write(
        f.dir.join(kernel),
        ptx.replace(".target sm_120a", ".target sm_90a"),
    )?;
    let unknown = run_mode(&mut cmd, 2, "lifted_projections")?;
    assert_eq!(unknown["failures"][0]["code"], "SafetyCertSynthesisFailed");
    Ok(())
}
