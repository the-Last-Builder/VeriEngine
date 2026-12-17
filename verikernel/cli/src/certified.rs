//! Canonical certification, diagnostic projection replay and atomic artifact publication.

use crate::certified_backend::{
    CheckedKernel, ProjectionCounts, Reject, check_and_emit, check_projections,
};
use crate::ptxas::{CubinBuildInfo, compile_ptx_to_cubin};
use crate::veriengine_adapter::{CandidateBuildInput, build_op_candidate};
use clap::{Args, Subcommand};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;
use veriengine_step::sha256_hex;
use verikernel_spec_model::{CoreDy, DimExpr};
use verikernel_synth::PtxAttribution;

const MODE: &str = "certified_ir";

#[derive(Subcommand)]
pub enum Command {
    /// Check a kernel and its supplied or synthesized proof without an online solver.
    Verify {
        #[command(flatten)]
        args: VerifyArgs,
        /// Check lifted IR projections only, without certifying or emitting PTX.
        #[arg(long, conflicts_with_all = ["ir", "proof", "out_proof", "out_ptx"])]
        lifted: bool,
    },
    /// Check a kernel and assemble only its certified PTX emission.
    Compile(CompileArgs),
}

#[derive(Args)]
#[command(group(clap::ArgGroup::new("kernel").args(["ir", "ptx"]).required(true)))]
pub struct VerifyArgs {
    /// Structured VKIR JSON kernel.
    #[arg(long)]
    ir: Option<PathBuf>,
    /// Lift PTX; only byte-identical input shares the canonical emission's guarantee.
    #[arg(long)]
    ptx: Option<PathBuf>,
    #[arg(long)]
    spec: PathBuf,
    #[arg(long)]
    launch: PathBuf,
    /// Check an existing witness rather than synthesizing one.
    #[arg(long)]
    proof: Option<PathBuf>,
    #[arg(long)]
    out_proof: Option<PathBuf>,
    /// Write exactly the certified emitter's bytes.
    #[arg(long)]
    out_ptx: Option<PathBuf>,
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
pub struct CompileArgs {
    #[command(flatten)]
    verify: VerifyArgs,
    #[arg(long)]
    out_cubin: PathBuf,
    /// Write an in-toto statement for the assembled cubin.
    #[arg(long)]
    out_attestation: Option<PathBuf>,
    /// Write a VeriEngine OpCandidate.
    #[arg(long)]
    out_candidate: Option<PathBuf>,
    /// Override the candidate's op name (defaults to the specification's op name).
    #[arg(long)]
    op_name: Option<String>,
    /// Override the candidate's module name.
    #[arg(long)]
    module_name: Option<String>,
}

pub struct CliOutcome {
    pub stdout: String,
    pub exit_code: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub(crate) enum Verdict {
    Pass,
    Fail,
    Inconclusive,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(crate) struct Timing {
    pub synth_ms: f64,
    pub check_emit_ms: f64,
    ptxas_ms: Option<f64>,
    total_ms: f64,
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

pub(crate) fn measure_ms<T>(operation: impl FnOnce() -> T) -> (T, f64) {
    let start = Instant::now();
    let result = operation();
    (result, elapsed_ms(start))
}

pub(crate) enum KernelSource {
    Ir(String),
    Ptx(String),
}

pub(crate) struct Inputs {
    pub kernel: KernelSource,
    pub spec: String,
    pub launch: String,
    pub proof: Option<String>,
}

impl Inputs {
    fn read(args: &VerifyArgs) -> Result<Self, Reject> {
        let read = |path: &Path| {
            fs::read_to_string(path).map_err(|e| {
                Reject::failure(
                    "IoReadInput",
                    format!("failed to read `{}`: {e}", path.display()),
                )
            })
        };
        Ok(Self {
            kernel: match (&args.ir, &args.ptx) {
                (Some(ir), None) => KernelSource::Ir(read(ir)?),
                (None, Some(ptx)) => KernelSource::Ptx(read(ptx)?),
                _ => {
                    return Err(Reject::failure(
                        "InvalidCliArg",
                        "expected exactly one of --ir or --ptx",
                    ));
                }
            },
            spec: read(&args.spec)?,
            launch: read(&args.launch)?,
            proof: args.proof.as_deref().map(read).transpose()?,
        })
    }
}

impl Command {
    pub fn run(&self) -> CliOutcome {
        let (command, args, compile, lifted) = match self {
            Self::Verify { args, lifted } => ("verify", args, None, *lifted),
            Self::Compile(args) => ("compile", &args.verify, Some(args), false),
        };
        let start = Instant::now();
        let mut timing = Timing::default();
        let mut checked = None;
        let mut contract = None;
        let mut projections = None;
        let result = Inputs::read(args).and_then(|inputs| {
            if lifted {
                let (spec, launch) = contract.insert(inputs.contract()?);
                projections = Some(check_projections(&inputs, spec, launch, &mut timing)?);
                return Ok(None);
            }
            let pass = check_and_emit(&inputs, &mut timing)?;
            let result = publish(args, compile, &inputs, &pass, &mut timing, start);
            checked = Some(pass);
            result
        });
        timing.total_ms = elapsed_ms(start);
        let (cubin, failures) = match result {
            Ok(cubin) => (cubin, Vec::new()),
            Err(error) => (None, vec![error]),
        };
        let published = cubin.as_ref().and(compile);
        Report {
            command,
            verdict: failures.first().map_or(Verdict::Pass, |e| e.verdict),
            verification: if lifted {
                Verification {
                    verification_mode: "lifted_projections",
                    entry: contract.as_ref().map(|(_, launch)| launch.entry.as_str()),
                    target_sm: contract
                        .as_ref()
                        .map(|(_, launch)| launch.target_sm.as_str()),
                    op_name: contract.as_ref().map(|(spec, _)| spec.op_name.as_str()),
                    ptx_attribution: Some("lifted_input_ptx"),
                    projections,
                    ..Verification::from(None)
                }
            } else {
                Verification::from(checked.as_ref())
            },
            timing_ms: timing,
            candidate_path: published.and_then(|c| c.out_candidate.as_deref()),
            attestation_path: published.and_then(|c| c.out_attestation.as_deref()),
            cubin,
            failures,
        }
        .render(args.json)
    }
}

pub fn argument_error(command: &'static str, message: String, json: bool) -> CliOutcome {
    Report {
        command,
        verdict: Verdict::Fail,
        verification: Verification::from(None),
        timing_ms: Timing::default(),
        candidate_path: None,
        attestation_path: None,
        cubin: None,
        failures: vec![Reject::failure("InvalidCliArg", message)],
    }
    .render(json)
}

fn publish(
    args: &VerifyArgs,
    compile: Option<&CompileArgs>,
    inputs: &Inputs,
    pass: &CheckedKernel,
    timing: &mut Timing,
    start: Instant,
) -> Result<Option<CubinBuildInfo>, Reject> {
    let mut files = Vec::new();
    if let Some(path) = &args.out_proof {
        files.push(PendingFile::write(path, pass.proof_json.as_bytes())?);
    }
    let Some(compile) = compile else {
        if let Some(path) = &args.out_ptx {
            files.push(PendingFile::write(path, &pass.emitted_ptx)?);
        }
        commit(files)?;
        return Ok(None);
    };
    let info = assemble(compile, pass, timing, &mut files)?;
    if let Some(path) = &compile.out_candidate {
        files.push(candidate_file(compile, path, pass, &info)?);
    }
    if let Some(path) = &compile.out_attestation {
        let name = compile
            .out_cubin
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| output_error(&compile.out_cubin, "expected a UTF-8 cubin file name"))?;
        let (source_name, source) = match &inputs.kernel {
            KernelSource::Ir(raw) => ("kernel.vkir.json", raw),
            KernelSource::Ptx(raw) => ("kernel.ptx", raw),
        };
        let material = |name: &str, bytes: &[u8]| json!({"name": name, "digest": {"sha256": sha256_hex(bytes)}});
        let predicate = Predicate {
            verification: Verification::from(Some(pass)),
            multicast_verified: false,
            verified_contract: verified_contract(pass),
            materials: [
                material(source_name, source.as_bytes()),
                material("spec.json", inputs.spec.as_bytes()),
                material("launch.json", inputs.launch.as_bytes()),
                material("proof.json", pass.proof_json.as_bytes()),
                material("emitted.ptx", &pass.emitted_ptx),
            ],
            timing_ms: Timing {
                total_ms: elapsed_ms(start),
                ..*timing
            },
        };
        files.push(PendingFile::json(
            path,
            &json!({
                "_type": "https://in-toto.io/Statement/v1",
                "subject": [{"name": name, "digest": {"sha256": info.sha256}}],
                "predicateType": "https://verikernel.dev/attestation/v1",
                "predicate": predicate,
            }),
        )?);
    }
    commit(files)?;
    Ok(Some(info))
}

#[derive(Serialize)]
struct Predicate<'a> {
    #[serde(flatten)]
    verification: Verification<'a>,
    multicast_verified: bool,
    verified_contract: Value,
    materials: [Value; 5],
    timing_ms: Timing,
}

// Echo the checker's normalized bounds, not the caller's decimal spellings. Each dyadic
// denotes m * 2^e; a decimal string preserves even a full-width mantissa for JSON readers.
fn verified_contract(pass: &CheckedKernel) -> Value {
    let tables = &pass.tables;
    let checked = &pass.checked;
    let spec = checked.spec();
    let launch = checked.launch();
    let dy = |d: CoreDy| json!({"m": d.m.to_string(), "e": d.e});
    let mut dims = BTreeMap::new();
    for (name, id) in &tables.dim_ids {
        let d = &spec.dims[*id as usize];
        dims.insert(
            name,
            json!({"dim_id": d.dim_id, "min": d.min, "max": d.max, "multiple_of": d.multiple_of}),
        );
    }
    let mut value_ranges = BTreeMap::new();
    let mut tolerances = BTreeMap::new();
    for (name, id) in &tables.buf_ids {
        let buffer = &spec.buffers[*id as usize];
        if let Some(r) = buffer.value_range {
            value_ranges.insert(name, json!({"lo": dy(r.lo), "hi": dy(r.hi)}));
        }
        if let Some(t) = buffer.tolerance {
            tolerances.insert(name, json!({"abs_tol": dy(t.abs_tol), "rel_tol": dy(t.rel_tol), "scale_by_magnitude": t.scale_by_magnitude}));
        }
    }
    let grid = launch.grid.map(|axis| match axis {
        DimExpr::Const { val } => json!({"kind": "const", "val": val}),
        DimExpr::Dim { dim_id } => json!({"kind": "dim", "dim_id": dim_id}),
        DimExpr::DivConst { dim_id, divisor } => {
            json!({"kind": "div_const", "dim_id": dim_id, "divisor": divisor})
        }
        DimExpr::CdivConst { dim_id, divisor } => {
            json!({"kind": "cdiv_const", "dim_id": dim_id, "divisor": divisor})
        }
    });
    json!({
        "dims": dims, "value_ranges": value_ranges, "tolerances": tolerances,
        "min_acc_dtype": format!("{:?}", spec.min_acc_dtype).to_ascii_lowercase(),
        "require_finite": spec.require_finite,
        "block": launch.block, "grid": grid,
        "static_smem_bytes": launch.static_smem_bytes,
        "aligned_static_smem_bytes": pass.aligned_static_smem_bytes,
        "dynamic_smem_bytes": launch.dynamic_smem_bytes,
        "max_smem_limit": launch.max_smem_limit,
    })
}

fn assemble(
    args: &CompileArgs,
    pass: &CheckedKernel,
    timing: &mut Timing,
    files: &mut Vec<PendingFile>,
) -> Result<CubinBuildInfo, Reject> {
    // Without --out-ptx, keep the assembler input only as a temporary sibling of the cubin.
    let path = args.verify.out_ptx.as_ref().unwrap_or(&args.out_cubin);
    let ptx = PendingFile::write(path, &pass.emitted_ptx)?;
    let binary = PendingFile::write(&args.out_cubin, &[])?;
    let (assembled, ms) = measure_ms(|| {
        compile_ptx_to_cubin(
            &ptx.tmp,
            &binary.tmp,
            &pass.launch.entry,
            &pass.launch.target_sm,
        )
    });
    timing.ptxas_ms = Some(ms);
    let info = assembled.map_err(|e| Reject::failure("PtxasCompileError", e))?;
    check_ptxas_smem(pass, info.smem_bytes)?;
    if args.verify.out_ptx.is_some() {
        files.push(ptx);
    }
    files.push(binary);
    Ok(info)
}

fn check_ptxas_smem(pass: &CheckedKernel, static_bytes: u32) -> Result<(), Reject> {
    if static_bytes > pass.aligned_static_smem_bytes {
        return Err(Reject::failure(
            "PtxasCompileError",
            format!(
                "ptxas allocated {static_bytes} bytes of static shared memory, launch permits {}",
                pass.aligned_static_smem_bytes
            ),
        ));
    }
    let total = u64::from(static_bytes) + u64::from(pass.launch.dynamic_smem_bytes);
    if total > u64::from(pass.launch.max_smem_limit) {
        return Err(Reject::failure(
            "PtxasCompileError",
            format!(
                "ptxas static and launch dynamic shared memory total {total} bytes, limit is {}",
                pass.launch.max_smem_limit
            ),
        ));
    }
    Ok(())
}

fn candidate_file(
    args: &CompileArgs,
    path: &Path,
    pass: &CheckedKernel,
    cubin: &CubinBuildInfo,
) -> Result<PendingFile, Reject> {
    let op = args.op_name.as_deref().unwrap_or(&pass.spec.op_name);
    let default_module = format!("{}_{:.8}", pass.launch.entry, cubin.sha256);
    let module = args.module_name.as_deref().unwrap_or(&default_module);
    let mut repro = String::from("verikernel compile");
    let mut arg = |name: &str, value: &str| {
        let _ = write!(repro, " --{name} '{}'", value.replace('\'', "'\\''"));
    };
    for (name, value) in [
        ("ir", args.verify.ir.as_ref()),
        ("ptx", args.verify.ptx.as_ref()),
        ("spec", Some(&args.verify.spec)),
        ("launch", Some(&args.verify.launch)),
        ("proof", args.verify.proof.as_ref()),
        ("out-proof", args.verify.out_proof.as_ref()),
        ("out-ptx", args.verify.out_ptx.as_ref()),
        ("out-cubin", Some(&args.out_cubin)),
        ("out-candidate", args.out_candidate.as_ref()),
        ("out-attestation", args.out_attestation.as_ref()),
    ] {
        if let Some(value) = value {
            arg(name, &value.to_string_lossy());
        }
    }
    arg("op-name", op);
    arg("module-name", module);
    let ptx_src = std::str::from_utf8(&pass.emitted_ptx)
        .map_err(|e| Reject::failure("InvalidPtx", e.to_string()))?;
    let candidate = build_op_candidate(&CandidateBuildInput {
        op_name: op,
        module_name: module,
        cubin_source: &args.out_cubin.to_string_lossy(),
        cubin_sha256: &cubin.sha256,
        target_sm: &pass.launch.target_sm,
        repro_cmd: &repro,
        ptx_src,
        spec: &pass.spec,
        launch: &pass.launch,
    })
    .map_err(|e| Reject::failure("VeriEngineAdapterError", e))?;
    PendingFile::json(path, &candidate)
}

/// All temporary files live next to their destinations so every rename is atomic.
struct PendingFile {
    dest: PathBuf,
    tmp: PathBuf,
    backup: Option<PathBuf>,
}

fn output_error(path: &Path, error: impl std::fmt::Display) -> Reject {
    Reject::failure(
        "IoWriteOutput",
        format!("cannot publish `{}`: {error}", path.display()),
    )
}

impl PendingFile {
    fn write(path: &Path, bytes: &[u8]) -> Result<Self, Reject> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let name = path
            .file_name()
            .ok_or_else(|| output_error(path, "expected a file name"))?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        fs::create_dir_all(parent).map_err(|e| output_error(path, e))?;
        let parent = fs::canonicalize(parent).map_err(|e| output_error(path, e))?;
        let tmp = parent.join(format!(
            ".vk.{}.{}.tmp",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = fs::File::create_new(&tmp).map_err(|e| output_error(path, e))?;
        let pending = Self {
            dest: parent.join(name),
            tmp,
            backup: None,
        };
        file.write_all(bytes).map_err(|e| output_error(path, e))?;
        Ok(pending)
    }

    fn json(path: &Path, value: &impl Serialize) -> Result<Self, Reject> {
        let mut bytes = serde_json::to_vec_pretty(value).map_err(|e| output_error(path, e))?;
        bytes.push(b'\n');
        Self::write(path, &bytes)
    }

    fn backup(&mut self) -> io::Result<()> {
        match fs::symlink_metadata(&self.dest) {
            Ok(meta) if meta.is_file() => {
                let backup = self.tmp.with_extension("bak");
                fs::hard_link(&self.dest, &backup)?;
                self.backup = Some(backup);
                Ok(())
            }
            Ok(_) => Err(io::Error::other("expected a regular file")),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }
}

impl Drop for PendingFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.tmp);
        if let Some(path) = &self.backup {
            let _ = fs::remove_file(path);
        }
    }
}

fn commit(mut files: Vec<PendingFile>) -> Result<(), Reject> {
    for (i, file) in files.iter().enumerate() {
        if files[..i].iter().any(|prev| prev.dest == file.dest)
            || files
                .iter()
                .any(|f| f.tmp == file.dest || f.tmp.with_extension("bak") == file.dest)
        {
            return Err(output_error(&file.dest, "conflicting output paths"));
        }
    }
    for file in &mut files {
        file.backup().map_err(|e| output_error(&file.dest, e))?;
    }
    for (i, file) in files.iter().enumerate() {
        if let Err(e) = fs::rename(&file.tmp, &file.dest) {
            let mut error = output_error(&file.dest, e);
            for prev in files[..i].iter_mut().rev() {
                let restored = match prev.backup.take() {
                    Some(backup) => fs::rename(backup, &prev.dest),
                    None => fs::remove_file(&prev.dest),
                };
                if let Err(e) = restored {
                    let _ = write!(
                        error.message,
                        "; failed to restore `{}`: {e}",
                        prev.dest.display()
                    );
                }
            }
            return Err(error);
        }
    }
    Ok(())
}

#[derive(Serialize)]
struct Verification<'a> {
    verification_mode: &'static str,
    online_smt_used: bool,
    entry: Option<&'a str>,
    op_name: Option<&'a str>,
    target_sm: Option<&'a str>,
    proof_digest: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ptx_attribution: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    first_diff_byte: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    projections: Option<ProjectionCounts>,
}

impl<'a> From<Option<&'a CheckedKernel>> for Verification<'a> {
    fn from(pass: Option<&'a CheckedKernel>) -> Self {
        let (ptx_attribution, first_diff_byte) = match pass.and_then(|p| p.attribution) {
            None => (None, None),
            Some(PtxAttribution::IdenticalToOriginal) => (Some("exact_match"), None),
            Some(PtxAttribution::EmittedCanonicalOnly { first_diff_byte }) => {
                (Some("emitted_canonical_only"), Some(first_diff_byte))
            }
        };
        Self {
            verification_mode: MODE,
            projections: None,
            online_smt_used: false,
            entry: pass.map(|p| p.launch.entry.as_str()),
            target_sm: pass.map(|p| p.launch.target_sm.as_str()),
            op_name: pass.map(|p| p.spec.op_name.as_str()),
            proof_digest: pass.map(|p| p.checked.proof_digest()),
            ptx_attribution,
            first_diff_byte,
        }
    }
}

#[derive(Serialize)]
struct Report<'a> {
    command: &'static str,
    verdict: Verdict,
    #[serde(flatten)]
    verification: Verification<'a>,
    timing_ms: Timing,
    cubin: Option<CubinBuildInfo>,
    candidate_path: Option<&'a Path>,
    attestation_path: Option<&'a Path>,
    failures: Vec<Reject>,
}

impl Report<'_> {
    fn render(&self, json: bool) -> CliOutcome {
        let (verdict, exit_code) = match self.verdict {
            Verdict::Pass => ("PASS", 0),
            Verdict::Fail => ("FAIL", 1),
            Verdict::Inconclusive => ("INCONCLUSIVE", 2),
        };
        if json {
            return match serde_json::to_string_pretty(self) {
                Ok(out) => CliOutcome {
                    exit_code,
                    stdout: format!("{out}\n"),
                },
                Err(_) => CliOutcome {
                    exit_code: 1,
                    stdout: "{\"verdict\":\"FAIL\",\"error\":\"cannot serialize report\"}\n".into(),
                },
            };
        }
        let inline = |s: &str| s.replace(['\r', '\n'], " ");
        let t = self.timing_ms;
        let v = &self.verification;
        let mut stdout = format!(
            "{} · verification_mode={} · online_smt_used=false · {:.6}ms\n\
             synth · op={} · {:.6}ms\n\
             check_emit · proof_digest={} · entry={} · target_sm={} · {:.6}ms\n",
            self.command,
            v.verification_mode,
            t.total_ms,
            inline(v.op_name.unwrap_or("none")),
            t.synth_ms,
            v.proof_digest
                .map_or_else(|| "none".into(), |digest| digest.to_string()),
            inline(v.entry.unwrap_or("none")),
            inline(v.target_sm.unwrap_or("none")),
            t.check_emit_ms,
        );
        if let Some(scope) = v.ptx_attribution {
            let diff = v
                .first_diff_byte
                .map(|i| format!(" · first_diff_byte={i}"))
                .unwrap_or_default();
            let _ = writeln!(stdout, "ptx · ptx_attribution={scope}{diff} · 0ms");
        }
        if let Some(c) = &v.projections {
            let _ = writeln!(
                stdout,
                "projections · safety={} · cfg_blocks={} · functional={} · literals={} · ptx_certified=false · 0ms",
                c.safety_obligations, c.cfg_blocks, c.func_obligations, c.binary32_literals
            );
        }
        if let Some(ms) = t.ptxas_ms {
            if let Some(info) = &self.cubin {
                let _ = writeln!(
                    stdout,
                    "ptxas · arch={} · regs={} · smem={}B · spills={}B · sha256={} · {ms:.6}ms",
                    info.arch, info.registers, info.smem_bytes, info.spill_bytes, info.sha256
                );
            } else {
                let _ = writeln!(stdout, "ptxas · published=false · {ms:.6}ms");
            }
        }
        for (section, path) in [
            ("candidate", self.candidate_path),
            ("attestation", self.attestation_path),
        ] {
            if let Some(path) = path {
                let _ = writeln!(
                    stdout,
                    "{section} · path={} · 0ms",
                    inline(&path.to_string_lossy())
                );
            }
        }
        for err in &self.failures {
            let _ = writeln!(
                stdout,
                "failure · domain={} · site_id={} · code={} · message={} · 0ms",
                err.domain,
                err.site_id,
                inline(&err.code),
                inline(&err.message)
            );
        }
        let _ = writeln!(
            stdout,
            "{verdict} · command={} · {:.6}ms",
            self.command, t.total_ms
        );
        CliOutcome { exit_code, stdout }
    }
}
