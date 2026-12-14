//! Execution engine and machine-friendly output formatter for `verikernel verify` and
//! `verikernel compile`.

use crate::makos_adapter::{CandidateBuildInput, build_op_candidate};
use crate::ptxas::{CubinBuildInfo, compile_ptx_to_cubin};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use verikernel::smt::SolverMode;
use verikernel::spec::{LaunchBinding, OpSpec, SymmetricBufferView, SyncChannelKind};
use verikernel::verify::{
    Domain, DomainStatus, FailureDiagnostic, Verdict, VerifyConfig, VerifyReport, verify_ptx,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Shared verification inputs for `verify`.
#[derive(Clone, Debug)]
pub struct VerifyArgs {
    pub ptx_path: PathBuf,
    pub spec_path: PathBuf,
    pub launch_path: PathBuf,
    pub solver: SolverMode,
    pub required_domains: BTreeSet<Domain>,
    pub timeout_ms: u64,
    pub json: bool,
}

/// Fail-closed compilation inputs for `compile` (unconditionally enforces `SolverMode::Dual`,
/// all 5 verification domains, and target SM derived solely from `launch.target_sm`).
#[derive(Clone, Debug)]
pub struct CompileArgs {
    pub ptx_path: PathBuf,
    pub spec_path: PathBuf,
    pub launch_path: PathBuf,
    pub out_cubin: PathBuf,
    pub out_candidate: Option<PathBuf>,
    pub op_name: Option<String>,
    pub module_name: Option<String>,
    pub timeout_ms: u64,
    pub json: bool,
}

/// Complete CLI invocation outcome ready for `main.rs` to print to `stdout` and exit with.
#[derive(Clone, Debug)]
pub struct CliOutcome {
    pub verdict: Verdict,
    pub stdout: String,
}

impl CliOutcome {
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        match self.verdict {
            Verdict::Pass => 0,
            Verdict::Fail => 1,
            Verdict::Inconclusive => 2,
        }
    }
}

#[derive(Serialize)]
struct VerifyJsonOutput {
    command: &'static str,
    verdict: Verdict,
    entry: Option<String>,
    op_name: Option<String>,
    solver: &'static str,
    duration_ms: u64,
    obligations_checked: usize,
    domains: BTreeMap<Domain, DomainStatus>,
    failures: Vec<FailureDiagnostic>,
}

#[derive(Serialize)]
struct CompileJsonOutput {
    command: &'static str,
    verdict: Verdict,
    entry: Option<String>,
    op_name: Option<String>,
    solver: &'static str,
    duration_ms: u64,
    obligations_checked: usize,
    domains: BTreeMap<Domain, DomainStatus>,
    failures: Vec<FailureDiagnostic>,
    cubin: Option<CubinBuildInfo>,
    candidate_path: Option<String>,
}

pub fn parse_domains_csv(raw: &str) -> Result<BTreeSet<Domain>, String> {
    let mut out = BTreeSet::new();
    for tok in raw.split(',') {
        let t = tok.trim().to_ascii_lowercase();
        if t.is_empty() {
            continue;
        }
        let d = match t.as_str() {
            "contract" => Domain::Contract,
            "memory" => Domain::Memory,
            "sync" => Domain::Sync,
            "functional" => Domain::Functional,
            "numerics" => Domain::Numerics,
            other => {
                return Err(format!(
                    "unknown domain `{other}` (expected contract, memory, sync, functional, numerics)"
                ));
            }
        };
        out.insert(d);
    }
    if out.is_empty() {
        return Err("at least one verification domain must be required".into());
    }
    Ok(out)
}

/// Formats a CLI argument validation error using the exact structured fact / JSON verdict protocol.
pub fn format_cli_arg_error(
    command: &'static str,
    solver: Option<SolverMode>,
    message: String,
    json: bool,
) -> CliOutcome {
    let diag = FailureDiagnostic {
        domain: Domain::Contract,
        code: "InvalidCliArg".into(),
        line: 0,
        message,
        witness: BTreeMap::new(),
    };
    format_input_error(command, solver, Duration::ZERO, diag, json)
}

pub fn run_verify(args: &VerifyArgs) -> CliOutcome {
    let start = Instant::now();
    let loaded = match load_inputs(&args.ptx_path, &args.spec_path, &args.launch_path) {
        Ok(v) => v,
        Err(diag) => {
            return format_input_error(
                "verify",
                Some(args.solver),
                start.elapsed(),
                diag,
                args.json,
            );
        }
    };
    let LoadedInputs {
        ptx, spec, launch, ..
    } = loaded;
    let cfg = VerifyConfig {
        solver_mode: args.solver,
        timeout_ms: args.timeout_ms,
        required_domains: args.required_domains.clone(),
        extern_transports: std::collections::BTreeMap::new(),
    };
    let report = verify_ptx(&ptx, &spec, &launch, &cfg);
    let elapsed = start.elapsed();

    if args.json {
        let payload = VerifyJsonOutput {
            command: "verify",
            verdict: report.verdict,
            entry: Some(launch.entry.clone()),
            op_name: Some(spec.op_name.clone()),
            solver: solver_label(args.solver),
            duration_ms: duration_ms(elapsed),
            obligations_checked: report.obligations_checked,
            domains: report.domains.clone(),
            failures: report.failures.clone(),
        };
        return CliOutcome {
            verdict: report.verdict,
            stdout: serialize_json(&payload),
        };
    }

    let mut out = String::new();
    write_verify_facts(&mut out, &spec, &launch, args.solver, &report, elapsed);
    let _ = writeln!(
        &mut out,
        "{} · entry={} · obligations={} · failures={} · {}",
        report.verdict,
        launch.entry,
        report.obligations_checked,
        report.failures.len(),
        fmt_duration(elapsed)
    );
    CliOutcome {
        verdict: report.verdict,
        stdout: out,
    }
}

pub fn run_compile(args: &CompileArgs) -> CliOutcome {
    let start = Instant::now();
    let loaded = match load_inputs(&args.ptx_path, &args.spec_path, &args.launch_path) {
        Ok(v) => v,
        Err(diag) => {
            return format_input_error(
                "compile",
                Some(SolverMode::Dual),
                start.elapsed(),
                diag,
                args.json,
            );
        }
    };
    let LoadedInputs {
        ptx,
        spec_raw,
        launch_raw,
        spec,
        launch,
    } = loaded;

    // Gate 1: Unconditionally enforce full 5-domain dual-SMT verification before touching any file.
    let mut cfg = VerifyConfig::all_domains(SolverMode::Dual);
    cfg.timeout_ms = args.timeout_ms;
    let verify_start = Instant::now();
    let report = verify_ptx(&ptx, &spec, &launch, &cfg);
    let verify_dur = verify_start.elapsed();
    if report.verdict != Verdict::Pass {
        return render_compile_outcome(
            args,
            &spec,
            &launch,
            &CompileReportParts {
                report: &report,
                verify_dur,
                cubin: None,
                ptxas_dur: None,
                candidate_path: None,
                compile_error: None,
                total_dur: start.elapsed(),
            },
        );
    }

    // Gate 2: Compile verified PTX to a unique sibling temp `.cubin` derived solely from
    // `launch.target_sm` so existing `--out-cubin` files are never clobbered on failure.
    let target_sm = launch.target_sm.as_str();
    let tmp_cubin = make_temp_sibling(&args.out_cubin);
    let ptxas_start = Instant::now();
    let cubin = match compile_ptx_to_cubin(&args.ptx_path, &tmp_cubin, &launch.entry, target_sm) {
        Ok(info) => {
            if info.smem_bytes > launch.static_smem_bytes {
                let _ = fs::remove_file(&tmp_cubin);
                let err = format!(
                    "ptxas allocated {} bytes static smem > declared launch.static_smem_bytes ({})",
                    info.smem_bytes, launch.static_smem_bytes
                );
                return render_compile_outcome(
                    args,
                    &spec,
                    &launch,
                    &CompileReportParts {
                        report: &report,
                        verify_dur,
                        cubin: None,
                        ptxas_dur: Some(ptxas_start.elapsed()),
                        candidate_path: None,
                        compile_error: Some(("PtxasCompileError", err)),
                        total_dur: start.elapsed(),
                    },
                );
            }
            info
        }
        Err(err) => {
            let _ = fs::remove_file(&tmp_cubin);
            return render_compile_outcome(
                args,
                &spec,
                &launch,
                &CompileReportParts {
                    report: &report,
                    verify_dur,
                    cubin: None,
                    ptxas_dur: Some(ptxas_start.elapsed()),
                    candidate_path: None,
                    compile_error: Some(("PtxasCompileError", err)),
                    total_dur: start.elapsed(),
                },
            );
        }
    };
    let ptxas_dur = ptxas_start.elapsed();

    // Gate 3: Stage `<out-cubin>.vkcert.json` provenance certificate and optional `makos`
    // `OpCandidate` JSON to sibling temp files before atomically committing all outputs.
    match stage_and_commit_compile_outputs(&StageOutputsInput {
        args,
        ptx: &ptx,
        spec_raw: &spec_raw,
        launch_raw: &launch_raw,
        spec: &spec,
        launch: &launch,
        target_sm,
        cubin: &cubin,
        tmp_cubin: &tmp_cubin,
    }) {
        Ok(candidate_written) => render_compile_outcome(
            args,
            &spec,
            &launch,
            &CompileReportParts {
                report: &report,
                verify_dur,
                cubin: Some(cubin),
                ptxas_dur: Some(ptxas_dur),
                candidate_path: candidate_written,
                compile_error: None,
                total_dur: start.elapsed(),
            },
        ),
        Err(compile_err) => render_compile_outcome(
            args,
            &spec,
            &launch,
            &CompileReportParts {
                report: &report,
                verify_dur,
                cubin: None,
                ptxas_dur: Some(ptxas_dur),
                candidate_path: None,
                compile_error: Some(compile_err),
                total_dur: start.elapsed(),
            },
        ),
    }
}

struct StageOutputsInput<'a> {
    args: &'a CompileArgs,
    ptx: &'a str,
    spec_raw: &'a str,
    launch_raw: &'a str,
    spec: &'a OpSpec,
    launch: &'a LaunchBinding,
    target_sm: &'a str,
    cubin: &'a CubinBuildInfo,
    tmp_cubin: &'a Path,
}

fn stage_and_commit_compile_outputs(
    input: &StageOutputsInput<'_>,
) -> Result<Option<String>, (&'static str, String)> {
    let StageOutputsInput {
        args,
        ptx,
        spec_raw,
        launch_raw,
        spec,
        launch,
        target_sm,
        cubin,
        tmp_cubin,
    } = *input;
    let cert_path = PathBuf::from(format!("{}.vkcert.json", args.out_cubin.display()));
    let tmp_cert = make_temp_sibling(&cert_path);
    let multicast_verified = launch.multi_gpu.as_ref().is_some_and(|mg| {
        mg.buffer_views
            .values()
            .any(|v| matches!(v, SymmetricBufferView::Multicast { .. }))
            || mg
                .sync_channels
                .values()
                .any(|ch| matches!(ch.kind, SyncChannelKind::MulticastCounter { .. }))
    });
    let cert_json = serde_json::json!({
        "format_version": 1u32,
        "cubin_sha256": cubin.sha256,
        "ptx_sha256": makos_step::sha256_hex(ptx.as_bytes()),
        "spec_sha256": makos_step::sha256_hex(spec_raw.as_bytes()),
        "launch_sha256": makos_step::sha256_hex(launch_raw.as_bytes()),
        "entry": launch.entry,
        "target_sm": target_sm,
        "solver": "dual",
        "multicast_verified": multicast_verified,
    });
    let cert_body = serde_json::to_string_pretty(&cert_json)
        .map(|b| format!("{b}\n"))
        .map_err(|e| {
            let _ = fs::remove_file(tmp_cubin);
            (
                "MakosAdapterError",
                format!("failed to serialize vkcert certificate: {e}"),
            )
        })?;
    if let Err(e) = fs::write(&tmp_cert, cert_body) {
        let _ = fs::remove_file(tmp_cubin);
        let _ = fs::remove_file(&tmp_cert);
        return Err((
            "PtxasCompileError",
            format!(
                "failed to write staged certificate `{}`: {e}",
                tmp_cert.display()
            ),
        ));
    }

    let mut staged_cand: Option<(PathBuf, PathBuf)> = None;
    if let Some(ref cand_path) = args.out_candidate {
        let op_name = args.op_name.as_deref().unwrap_or(&spec.op_name);
        let default_mod_name = format!("{}_{}", launch.entry, &cubin.sha256[..8]);
        let module_name = args.module_name.as_deref().unwrap_or(&default_mod_name);
        let cubin_source = args.out_cubin.display().to_string();
        let repro_cmd = build_repro_cmd(args, op_name, module_name);
        let tmp_cand = make_temp_sibling(cand_path);

        let stage_res = build_op_candidate(&CandidateBuildInput {
            op_name,
            module_name,
            cubin_source: &cubin_source,
            cubin_sha256: &cubin.sha256,
            target_sm,
            repro_cmd: &repro_cmd,
            ptx_src: ptx,
            spec,
            launch,
        })
        .and_then(|cand| {
            if let Some(parent) = tmp_cand.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|e| {
                    format!(
                        "failed to create candidate directory `{}`: {e}",
                        parent.display()
                    )
                })?;
            }
            let body = serde_json::to_string_pretty(&cand)
                .map_err(|e| format!("failed to serialize OpCandidate: {e}"))?;
            fs::write(&tmp_cand, format!("{body}\n")).map_err(|e| {
                format!(
                    "failed to write staged candidate `{}`: {e}",
                    tmp_cand.display()
                )
            })?;
            Ok(())
        });

        if let Err(err) = stage_res {
            let _ = fs::remove_file(tmp_cubin);
            let _ = fs::remove_file(&tmp_cert);
            let _ = fs::remove_file(&tmp_cand);
            return Err(("MakosAdapterError", err));
        }
        staged_cand = Some((tmp_cand, cand_path.clone()));
    }

    let cleanup_staged = |cubin_bak: Option<&Path>, cert_bak: Option<&Path>| {
        let _ = fs::remove_file(tmp_cubin);
        let _ = fs::remove_file(&tmp_cert);
        if let Some(bak) = cubin_bak {
            let _ = fs::remove_file(bak);
        }
        if let Some(bak) = cert_bak {
            let _ = fs::remove_file(bak);
        }
        if let Some((ref tmp_cand, _)) = staged_cand {
            let _ = fs::remove_file(tmp_cand);
        }
    };
    let cubin_backup: Option<PathBuf> = if args.out_cubin.exists() {
        let bak = make_temp_sibling(&args.out_cubin);
        fs::copy(&args.out_cubin, &bak).map_err(|e| {
            cleanup_staged(None, None);
            (
                "PtxasCompileError",
                format!(
                    "failed to back up existing cubin `{}`: {e}",
                    args.out_cubin.display()
                ),
            )
        })?;
        Some(bak)
    } else {
        None
    };
    let cert_backup: Option<PathBuf> = if cert_path.exists() {
        let bak = make_temp_sibling(&cert_path);
        fs::copy(&cert_path, &bak).map_err(|e| {
            cleanup_staged(cubin_backup.as_deref(), None);
            (
                "PtxasCompileError",
                format!(
                    "failed to back up existing certificate `{}`: {e}",
                    cert_path.display()
                ),
            )
        })?;
        Some(bak)
    } else {
        None
    };

    if let Err(e) = fs::rename(tmp_cubin, &args.out_cubin) {
        cleanup_staged(cubin_backup.as_deref(), cert_backup.as_deref());
        return Err((
            "PtxasCompileError",
            format!("failed to commit cubin `{}`: {e}", args.out_cubin.display()),
        ));
    }
    if let Err(e) = fs::rename(&tmp_cert, &cert_path) {
        let _ = fs::remove_file(&tmp_cert);
        if let Some(ref bak) = cubin_backup {
            let _ = fs::rename(bak, &args.out_cubin);
        } else {
            let _ = fs::remove_file(&args.out_cubin);
        }
        if let Some(ref bak) = cert_backup {
            let _ = fs::remove_file(bak);
        }
        if let Some((ref tmp_cand, _)) = staged_cand {
            let _ = fs::remove_file(tmp_cand);
        }
        return Err((
            "PtxasCompileError",
            format!(
                "failed to commit certificate `{}`: {e}",
                cert_path.display()
            ),
        ));
    }

    let mut candidate_written: Option<String> = None;
    if let Some((tmp_cand, final_cand)) = staged_cand {
        if let Err(e) = fs::rename(&tmp_cand, &final_cand) {
            let _ = fs::remove_file(&tmp_cand);
            if let Some(ref bak) = cubin_backup {
                let _ = fs::rename(bak, &args.out_cubin);
            } else {
                let _ = fs::remove_file(&args.out_cubin);
            }
            if let Some(ref bak) = cert_backup {
                let _ = fs::rename(bak, &cert_path);
            } else {
                let _ = fs::remove_file(&cert_path);
            }
            return Err((
                "MakosAdapterError",
                format!("failed to commit candidate `{}`: {e}", final_cand.display()),
            ));
        }
        candidate_written = Some(final_cand.display().to_string());
    }
    if let Some(ref bak) = cubin_backup {
        let _ = fs::remove_file(bak);
    }
    if let Some(ref bak) = cert_backup {
        let _ = fs::remove_file(bak);
    }
    Ok(candidate_written)
}

struct CompileReportParts<'a> {
    report: &'a VerifyReport,
    verify_dur: Duration,
    cubin: Option<CubinBuildInfo>,
    ptxas_dur: Option<Duration>,
    candidate_path: Option<String>,
    compile_error: Option<(&'static str, String)>,
    total_dur: Duration,
}

fn render_compile_outcome(
    args: &CompileArgs,
    spec: &OpSpec,
    launch: &LaunchBinding,
    parts: &CompileReportParts<'_>,
) -> CliOutcome {
    let final_verdict = if parts.report.verdict != Verdict::Pass {
        parts.report.verdict
    } else if parts.compile_error.is_some() {
        Verdict::Fail
    } else {
        Verdict::Pass
    };

    let mut failures = parts.report.failures.clone();
    if let Some((code, ref err)) = parts.compile_error {
        failures.push(FailureDiagnostic {
            domain: Domain::Contract,
            code: (*code).to_owned(),
            line: 0,
            message: err.clone(),
            witness: BTreeMap::new(),
        });
    }

    if args.json {
        let payload = CompileJsonOutput {
            command: "compile",
            verdict: final_verdict,
            entry: Some(launch.entry.clone()),
            op_name: Some(args.op_name.clone().unwrap_or_else(|| spec.op_name.clone())),
            solver: solver_label(SolverMode::Dual),
            duration_ms: duration_ms(parts.total_dur),
            obligations_checked: parts.report.obligations_checked,
            domains: parts.report.domains.clone(),
            failures,
            cubin: parts.cubin.clone(),
            candidate_path: parts.candidate_path.clone(),
        };
        return CliOutcome {
            verdict: final_verdict,
            stdout: serialize_json(&payload),
        };
    }

    let mut out = String::new();
    write_compile_facts(&mut out, args, spec, launch, parts, &failures);
    let _ = writeln!(
        &mut out,
        "{} · entry={} · cubin={} · {}",
        final_verdict,
        launch.entry,
        if parts.cubin.is_some() && parts.compile_error.is_none() {
            args.out_cubin.display().to_string()
        } else {
            "none".to_owned()
        },
        fmt_duration(parts.total_dur)
    );
    CliOutcome {
        verdict: final_verdict,
        stdout: out,
    }
}

fn make_temp_sibling(dest: &Path) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let fname = dest
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "artifact".to_owned());
    dest.with_file_name(format!(".{fname}.tmp.{pid}.{seq}"))
}

fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b':'))
    {
        return s.to_owned();
    }
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn build_repro_cmd(args: &CompileArgs, op_name: &str, module_name: &str) -> String {
    let mut parts = vec![
        "verikernel".to_owned(),
        "compile".to_owned(),
        "--ptx".to_owned(),
        shell_quote(&args.ptx_path.display().to_string()),
        "--spec".to_owned(),
        shell_quote(&args.spec_path.display().to_string()),
        "--launch".to_owned(),
        shell_quote(&args.launch_path.display().to_string()),
        "--out-cubin".to_owned(),
        shell_quote(&args.out_cubin.display().to_string()),
    ];
    if let Some(ref cand) = args.out_candidate {
        parts.push("--out-candidate".to_owned());
        parts.push(shell_quote(&cand.display().to_string()));
    }
    parts.push("--op".to_owned());
    parts.push(shell_quote(op_name));
    parts.push("--module-name".to_owned());
    parts.push(shell_quote(module_name));
    if args.timeout_ms != 5000 {
        parts.push("--timeout-ms".to_owned());
        parts.push(args.timeout_ms.to_string());
    }
    parts.join(" ")
}

struct LoadedInputs {
    ptx: String,
    spec_raw: String,
    launch_raw: String,
    spec: OpSpec,
    launch: LaunchBinding,
}

fn load_inputs(
    ptx_path: &Path,
    spec_path: &Path,
    launch_path: &Path,
) -> Result<LoadedInputs, FailureDiagnostic> {
    let ptx = fs::read_to_string(ptx_path).map_err(|e| FailureDiagnostic {
        domain: Domain::Contract,
        code: "IoReadPtx".into(),
        line: 0,
        message: format!("failed to read PTX `{}`: {e}", ptx_path.display()),
        witness: BTreeMap::new(),
    })?;
    let spec_raw = fs::read_to_string(spec_path).map_err(|e| FailureDiagnostic {
        domain: Domain::Contract,
        code: "IoReadSpec".into(),
        line: 0,
        message: format!("failed to read spec `{}`: {e}", spec_path.display()),
        witness: BTreeMap::new(),
    })?;
    let launch_raw = fs::read_to_string(launch_path).map_err(|e| FailureDiagnostic {
        domain: Domain::Contract,
        code: "IoReadLaunch".into(),
        line: 0,
        message: format!("failed to read launch `{}`: {e}", launch_path.display()),
        witness: BTreeMap::new(),
    })?;
    let spec = OpSpec::from_json_str(&spec_raw).map_err(|e| FailureDiagnostic {
        domain: Domain::Contract,
        code: "InvalidSpecJson".into(),
        line: 0,
        message: format!("invalid OpSpec `{}`: {e}", spec_path.display()),
        witness: BTreeMap::new(),
    })?;
    let launch = LaunchBinding::from_json_str(&launch_raw).map_err(|e| FailureDiagnostic {
        domain: Domain::Contract,
        code: "InvalidLaunchJson".into(),
        line: 0,
        message: format!("invalid LaunchBinding `{}`: {e}", launch_path.display()),
        witness: BTreeMap::new(),
    })?;
    Ok(LoadedInputs {
        ptx,
        spec_raw,
        launch_raw,
        spec,
        launch,
    })
}

fn format_input_error(
    command: &'static str,
    solver: Option<SolverMode>,
    elapsed: Duration,
    diag: FailureDiagnostic,
    json: bool,
) -> CliOutcome {
    if json {
        if command == "compile" {
            let payload = CompileJsonOutput {
                command,
                verdict: Verdict::Fail,
                entry: None,
                op_name: None,
                solver: opt_solver_label(solver),
                duration_ms: duration_ms(elapsed),
                obligations_checked: 0,
                domains: BTreeMap::new(),
                failures: vec![diag],
                cubin: None,
                candidate_path: None,
            };
            return CliOutcome {
                verdict: Verdict::Fail,
                stdout: serialize_json(&payload),
            };
        }
        let payload = VerifyJsonOutput {
            command,
            verdict: Verdict::Fail,
            entry: None,
            op_name: None,
            solver: opt_solver_label(solver),
            duration_ms: duration_ms(elapsed),
            obligations_checked: 0,
            domains: BTreeMap::new(),
            failures: vec![diag],
        };
        return CliOutcome {
            verdict: Verdict::Fail,
            stdout: serialize_json(&payload),
        };
    }

    let mut out = String::new();
    let _ = writeln!(
        &mut out,
        "failure · domain={} · code={} · line={} · witness=none · message={} · {}",
        diag.domain,
        diag.code,
        diag.line,
        sanitize_inline(&diag.message),
        fmt_duration(elapsed)
    );
    let _ = writeln!(
        &mut out,
        "FAIL · reason={} · {}",
        diag.code,
        fmt_duration(elapsed)
    );
    CliOutcome {
        verdict: Verdict::Fail,
        stdout: out,
    }
}

fn write_verify_summary_fact(
    out: &mut String,
    spec: &OpSpec,
    launch: &LaunchBinding,
    solver: SolverMode,
    report: &VerifyReport,
    elapsed: Duration,
) {
    let domain_summary = report
        .domains
        .iter()
        .map(|(d, st)| format!("{d}={}", status_label(*st)))
        .collect::<Vec<_>>()
        .join(" ");
    let _ = writeln!(
        out,
        "verify · entry={} · op={} · solver={} · obligations={} · {} · {}",
        launch.entry,
        spec.op_name,
        solver_label(solver),
        report.obligations_checked,
        domain_summary,
        fmt_duration(elapsed)
    );
}

fn write_failure_facts(out: &mut String, failures: &[FailureDiagnostic]) {
    for f in failures {
        let witness_str = if f.witness.is_empty() {
            "none".to_owned()
        } else {
            f.witness
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        let _ = writeln!(
            out,
            "failure · domain={} · code={} · line={} · witness={} · message={} · {}",
            f.domain,
            f.code,
            f.line,
            witness_str,
            sanitize_inline(&f.message),
            fmt_duration(Duration::ZERO)
        );
    }
}

fn write_verify_facts(
    out: &mut String,
    spec: &OpSpec,
    launch: &LaunchBinding,
    solver: SolverMode,
    report: &VerifyReport,
    elapsed: Duration,
) {
    write_verify_summary_fact(out, spec, launch, solver, report, elapsed);
    write_failure_facts(out, &report.failures);
}

fn write_compile_facts(
    out: &mut String,
    args: &CompileArgs,
    spec: &OpSpec,
    launch: &LaunchBinding,
    parts: &CompileReportParts<'_>,
    failures: &[FailureDiagnostic],
) {
    write_verify_summary_fact(
        out,
        spec,
        launch,
        SolverMode::Dual,
        parts.report,
        parts.verify_dur,
    );
    if let Some(ref c) = parts.cubin {
        let _ = writeln!(
            out,
            "ptxas · arch={} · regs={} · smem={}B · spills={}B · bytes={} · sha256={} · {}",
            c.arch,
            c.registers,
            c.smem_bytes,
            c.spill_bytes,
            c.cubin_bytes,
            c.sha256,
            fmt_duration(parts.ptxas_dur.unwrap_or_default())
        );
    }
    if let Some(ref cp) = parts.candidate_path {
        let _ = writeln!(
            out,
            "candidate · op={} · path={} · {}",
            args.op_name.as_deref().unwrap_or(&spec.op_name),
            cp,
            fmt_duration(Duration::ZERO)
        );
    }
    write_failure_facts(out, failures);
}

fn opt_solver_label(mode: Option<SolverMode>) -> &'static str {
    match mode {
        Some(m) => solver_label(m),
        None => "none",
    }
}

fn solver_label(mode: SolverMode) -> &'static str {
    match mode {
        SolverMode::Dual => "dual",
        SolverMode::Z3 => "z3",
        SolverMode::Cvc5 => "cvc5",
    }
}

fn status_label(st: DomainStatus) -> &'static str {
    match st {
        DomainStatus::Pass => "pass",
        DomainStatus::Fail => "fail",
        DomainStatus::Inconclusive => "inconclusive",
        DomainStatus::Skipped => "skipped",
    }
}

fn duration_ms(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

fn fmt_duration(d: Duration) -> String {
    format!("{}ms", duration_ms(d))
}

fn sanitize_inline(s: &str) -> String {
    s.replace(['\n', '\r'], " ")
}

fn serialize_json<T: Serialize>(v: &T) -> String {
    match serde_json::to_string_pretty(v) {
        Ok(mut s) => {
            s.push('\n');
            s
        }
        Err(e) => format!("{{\"verdict\":\"FAIL\",\"error\":\"json serialization error: {e}\"}}\n"),
    }
}
