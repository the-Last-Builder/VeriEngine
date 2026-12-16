//! Execution engine and machine-friendly output formatter for `verikernel verify`,
//! `verikernel compile`, and `verikernel fuse-spec`.

use crate::fusion::{
    FusionPlan, StandaloneFusionManifest, StepGraphFusionRequest, build_fuse_pattern_from_plan,
    build_opt_recipe_from_fuse_pattern, canonical_op_spec_sha256, load_specs_for_ops,
    plan_step_graph_fusion,
};
use crate::makos_adapter::{CandidateBuildInput, build_op_candidate};
use crate::ptxas::{CubinBuildInfo, compile_ptx_to_cubin};
use makos_step::StepGraph;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
use verikernel::smt::SolverMode;
use verikernel::spec::{
    CastElisionPolicy, LaunchBinding, OpSpec, SymmetricBufferView, SyncChannelKind, fuse_op_specs,
};
use verikernel::verify::{
    Domain, DomainStatus, FailureDiagnostic, Verdict, VerifyConfig, VerifyReport, verify_ptx,
};

mod graph;
pub use graph::{GraphVerifyArgs, run_graph_verify};
mod partition;
pub use partition::run_partition_compile;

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
    pub fusion_plan: Option<PathBuf>,
    pub out_fuse_pattern: Option<PathBuf>,
    pub out_recipe: Option<PathBuf>,
    pub op_name: Option<String>,
    pub module_name: Option<String>,
    pub timeout_ms: u64,
    pub json: bool,
}

/// Execution mode for `verikernel fuse-spec`.
#[derive(Clone, Debug)]
pub enum FuseSpecMode {
    /// Layer 1 standalone pure `OpSpec` fusion from a JSON request manifest.
    Standalone { request_path: PathBuf },
    /// Layer 2 `StepGraph`-driven spec fusion with whole-program liveness and `FusionPlan` emission.
    StepGraph {
        graph_path: PathBuf,
        program: String,
        op_sequence: Vec<String>,
        specs_path: PathBuf,
        fused_op: String,
        all_occurrences: bool,
        cast_elision: CastElisionPolicy,
        out_plan: Option<PathBuf>,
    },
}

/// Inputs for `verikernel fuse-spec`.
#[derive(Clone, Debug)]
pub struct FuseSpecArgs {
    pub mode: FuseSpecMode,
    pub out_spec: PathBuf,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    fuse_pattern_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    recipe_path: Option<String>,
}

#[derive(Serialize)]
struct FuseSpecJsonOutput {
    command: &'static str,
    verdict: Verdict,
    mode: &'static str,
    fused_op: Option<String>,
    fused_spec_sha256: Option<String>,
    out_spec_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    out_plan_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    matched_occurrences: Option<usize>,
    eliminated_intermediates: Vec<String>,
    elided_casts: Vec<String>,
    duration_ms: u64,
    failures: Vec<FailureDiagnostic>,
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
        kernel: Kernel { ptx, launch, .. },
        spec,
        ..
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
    if args.fusion_plan.is_none() && (args.out_fuse_pattern.is_some() || args.out_recipe.is_some())
    {
        return format_input_error(
            "compile",
            Some(SolverMode::Dual),
            start.elapsed(),
            FailureDiagnostic {
                domain: Domain::Contract,
                code: "InvalidCliArg".into(),
                line: 0,
                message: "--out-fuse-pattern and --out-recipe require --fusion-plan".into(),
                witness: BTreeMap::new(),
            },
            args.json,
        );
    }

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
        kernel: Kernel {
            ptx,
            launch_raw,
            launch,
        },
        spec_raw,
        spec,
    } = loaded;

    // Gate 0: When compiling against a `FusionPlan`, fail fast if the plan is malformed or the
    // canonical SHA-256 of `spec` disagrees with `plan.fused_spec_sha256` (tamper protection).
    let loaded_plan: Option<FusionPlan> = if let Some(ref plan_path) = args.fusion_plan {
        match load_and_precheck_fusion_plan(plan_path, &spec, &launch) {
            Ok(plan) => Some(plan),
            Err(msg) => {
                return format_input_error(
                    "compile",
                    Some(SolverMode::Dual),
                    start.elapsed(),
                    FailureDiagnostic {
                        domain: Domain::Contract,
                        code: "FusionPlanMismatch".into(),
                        line: 0,
                        message: msg,
                        witness: BTreeMap::new(),
                    },
                    args.json,
                );
            }
        }
    } else {
        None
    };

    // Gate 1: Unconditionally enforce full 5-domain dual-SMT verification before touching any file.
    let verify_start = Instant::now();
    let report = verify_for_compile(&ptx, &spec, &launch, args.timeout_ms);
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
                fuse_pattern_path: None,
                recipe_path: None,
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
    let cubin = match assemble(&args.ptx_path, &tmp_cubin, &launch) {
        Ok(info) => info,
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
                    fuse_pattern_path: None,
                    recipe_path: None,
                    compile_error: Some(("PtxasCompileError", err)),
                    total_dur: start.elapsed(),
                },
            );
        }
    };
    let ptxas_dur = ptxas_start.elapsed();

    // Gate 3: Stage `<out-cubin>.vkcert.json` provenance certificate and optional `makos`
    // artifacts (`OpCandidate`, `FusePatternSpec`, `OptRecipe`) to sibling temp files before
    // atomically committing all outputs.
    match stage_and_commit_compile_outputs(&StageOutputsInput {
        args,
        ptx: &ptx,
        spec_raw: &spec_raw,
        launch_raw: &launch_raw,
        spec: &spec,
        launch: &launch,
        fusion_plan: loaded_plan.as_ref(),
        target_sm,
        cubin: &cubin,
        tmp_cubin: &tmp_cubin,
    }) {
        Ok(written) => render_compile_outcome(
            args,
            &spec,
            &launch,
            &CompileReportParts {
                report: &report,
                verify_dur,
                cubin: Some(cubin),
                ptxas_dur: Some(ptxas_dur),
                candidate_path: written.candidate_path,
                fuse_pattern_path: written.fuse_pattern_path,
                recipe_path: written.recipe_path,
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
                fuse_pattern_path: None,
                recipe_path: None,
                compile_error: Some(compile_err),
                total_dur: start.elapsed(),
            },
        ),
    }
}

fn verify_for_compile(
    ptx: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
    timeout_ms: u64,
) -> VerifyReport {
    let mut cfg = VerifyConfig::all_domains(SolverMode::Dual);
    cfg.timeout_ms = timeout_ms;
    verify_ptx(ptx, spec, launch, &cfg)
}

fn assemble(ptx: &Path, cubin: &Path, launch: &LaunchBinding) -> Result<CubinBuildInfo, String> {
    let info = compile_ptx_to_cubin(ptx, cubin, &launch.entry, &launch.target_sm)?;
    if info.smem_bytes > launch.static_smem_bytes {
        let _ = fs::remove_file(cubin);
        return Err(format!(
            "ptxas allocated {} bytes static smem > declared launch.static_smem_bytes ({})",
            info.smem_bytes, launch.static_smem_bytes
        ));
    }
    Ok(info)
}

fn load_and_precheck_fusion_plan(
    plan_path: &Path,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<FusionPlan, String> {
    let raw = fs::read_to_string(plan_path)
        .map_err(|e| format!("failed to read FusionPlan `{}`: {e}", plan_path.display()))?;
    let plan: FusionPlan = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid FusionPlan JSON `{}`: {e}", plan_path.display()))?;
    if plan.format_version != crate::fusion::FUSION_PLAN_FORMAT_VERSION {
        return Err(format!(
            "unsupported FusionPlan format_version {} (expected {})",
            plan.format_version,
            crate::fusion::FUSION_PLAN_FORMAT_VERSION
        ));
    }
    if launch.multi_gpu.is_some() {
        return Err(
            "multi_gpu LaunchBinding is not yet supported with single-GPU FusionPlan".to_owned(),
        );
    }
    let actual_sha = canonical_op_spec_sha256(spec)?;
    if actual_sha != plan.fused_spec_sha256 {
        return Err(format!(
            "OpSpec canonical SHA-256 mismatch against FusionPlan `{}` (expected `{}`, got `{actual_sha}`)",
            plan_path.display(),
            plan.fused_spec_sha256
        ));
    }
    Ok(plan)
}

struct FuseSpecWorkResult {
    fused_spec: OpSpec,
    plan_with_dest: Option<(FusionPlan, Option<PathBuf>)>,
    eliminated: Vec<String>,
    elided_casts: Vec<String>,
    matched_occurrences: Option<usize>,
}

/// Executes `verikernel fuse-spec` (Layer 1 standalone or Layer 2 `StepGraph`-driven).
pub fn run_fuse_spec(args: &FuseSpecArgs) -> CliOutcome {
    let start = Instant::now();
    let mode_label = match args.mode {
        FuseSpecMode::Standalone { .. } => "standalone",
        FuseSpecMode::StepGraph { .. } => "step_graph",
    };

    let res: Result<FuseSpecWorkResult, (&'static str, String)> = match &args.mode {
        FuseSpecMode::Standalone { request_path } => fs::read_to_string(request_path)
            .map_err(|e| {
                (
                    "IoReadRequest",
                    format!(
                        "failed to read fusion request `{}`: {e}",
                        request_path.display()
                    ),
                )
            })
            .and_then(|raw| {
                serde_json::from_str::<StandaloneFusionManifest>(&raw).map_err(|e| {
                    (
                        "InvalidFusionRequest",
                        format!("invalid fusion request `{}`: {e}", request_path.display()),
                    )
                })
            })
            .and_then(|manifest| {
                manifest
                    .into_request(request_path.parent())
                    .map_err(|e| ("InvalidFusionRequest", e))
            })
            .and_then(|req| fuse_op_specs(&req).map_err(|e| ("SpecFusionError", e.to_string())))
            .map(|fusion| FuseSpecWorkResult {
                fused_spec: fusion.spec,
                plan_with_dest: None,
                eliminated: fusion.eliminated_intermediates,
                elided_casts: fusion.elided_casts,
                matched_occurrences: None,
            }),
        FuseSpecMode::StepGraph {
            graph_path,
            program,
            op_sequence,
            specs_path,
            fused_op,
            all_occurrences,
            cast_elision,
            out_plan,
        } => fs::read_to_string(graph_path)
            .map_err(|e| {
                (
                    "IoReadGraph",
                    format!("failed to read StepGraph `{}`: {e}", graph_path.display()),
                )
            })
            .and_then(|raw| {
                serde_json::from_str::<StepGraph>(&raw).map_err(|e| {
                    (
                        "InvalidStepGraph",
                        format!("invalid StepGraph JSON `{}`: {e}", graph_path.display()),
                    )
                })
            })
            .and_then(|graph| {
                let specs = load_specs_for_ops(specs_path, op_sequence)
                    .map_err(|e| ("InvalidComponentSpec", e))?;
                let outcome = plan_step_graph_fusion(&StepGraphFusionRequest {
                    graph: &graph,
                    program,
                    op_sequence,
                    fused_op,
                    specs: &specs,
                    all_occurrences: *all_occurrences,
                    cast_elision: *cast_elision,
                    dim_aliases: BTreeMap::new(),
                    output_tolerances: BTreeMap::new(),
                })
                .map_err(|e| ("StepGraphFusionError", e))?;
                let matched = outcome.plan.matched_occurrences;
                Ok(FuseSpecWorkResult {
                    fused_spec: outcome.fusion.spec,
                    plan_with_dest: Some((outcome.plan, out_plan.clone())),
                    eliminated: outcome.fusion.eliminated_intermediates,
                    elided_casts: outcome.fusion.elided_casts,
                    matched_occurrences: Some(matched),
                })
            }),
    };

    let FuseSpecWorkResult {
        fused_spec,
        plan_with_dest: plan_opt,
        eliminated,
        elided_casts,
        matched_occurrences,
    } = match res {
        Ok(v) => v,
        Err((code, message)) => {
            return render_fuse_spec_failure(mode_label, code, message, start.elapsed(), args.json);
        }
    };

    let fused_sha = match canonical_op_spec_sha256(&fused_spec) {
        Ok(s) => s,
        Err(msg) => {
            return render_fuse_spec_failure(
                mode_label,
                "SerializeSpecError",
                msg,
                start.elapsed(),
                args.json,
            );
        }
    };

    // Stage fused OpSpec and optional FusionPlan atomically to sibling temp files before commit.
    let tmp_spec = match stage_json_file(&args.out_spec, &fused_spec, "fused OpSpec") {
        Ok(p) => p,
        Err(msg) => {
            return render_fuse_spec_failure(
                mode_label,
                "IoWriteSpec",
                msg,
                start.elapsed(),
                args.json,
            );
        }
    };
    let mut staged_plan: Option<(PathBuf, PathBuf)> = None;
    if let Some((ref plan, Some(ref plan_path))) = plan_opt {
        match stage_json_file(plan_path, plan, "FusionPlan") {
            Ok(tmp) => staged_plan = Some((tmp, plan_path.clone())),
            Err(msg) => {
                let _ = fs::remove_file(&tmp_spec);
                return render_fuse_spec_failure(
                    mode_label,
                    "IoWritePlan",
                    msg,
                    start.elapsed(),
                    args.json,
                );
            }
        }
    }

    if let Err(e) = fs::rename(&tmp_spec, &args.out_spec) {
        let _ = fs::remove_file(&tmp_spec);
        if let Some((ref tmp_p, _)) = staged_plan {
            let _ = fs::remove_file(tmp_p);
        }
        return render_fuse_spec_failure(
            mode_label,
            "IoWriteSpec",
            format!(
                "failed to commit fused OpSpec `{}`: {e}",
                args.out_spec.display()
            ),
            start.elapsed(),
            args.json,
        );
    }

    let mut plan_written: Option<String> = None;
    if let Some((tmp_p, final_p)) = staged_plan {
        if let Err(e) = fs::rename(&tmp_p, &final_p) {
            let _ = fs::remove_file(&tmp_p);
            return render_fuse_spec_failure(
                mode_label,
                "IoWritePlan",
                format!("failed to commit FusionPlan `{}`: {e}", final_p.display()),
                start.elapsed(),
                args.json,
            );
        }
        plan_written = Some(final_p.display().to_string());
    }

    let elapsed = start.elapsed();
    if args.json {
        let payload = FuseSpecJsonOutput {
            command: "fuse-spec",
            verdict: Verdict::Pass,
            mode: mode_label,
            fused_op: Some(fused_spec.op_name.clone()),
            fused_spec_sha256: Some(fused_sha),
            out_spec_path: Some(args.out_spec.display().to_string()),
            out_plan_path: plan_written,
            matched_occurrences,
            eliminated_intermediates: eliminated,
            elided_casts,
            duration_ms: duration_ms(elapsed),
            failures: Vec::new(),
        };
        return CliOutcome {
            verdict: Verdict::Pass,
            stdout: serialize_json(&payload),
        };
    }

    let mut out = String::new();
    let _ = writeln!(
        &mut out,
        "fuse-spec · mode={mode_label} · op={} · eliminated={} · elided_casts={} · sha256={} · {}",
        fused_spec.op_name,
        eliminated.len(),
        elided_casts.len(),
        fused_sha,
        fmt_duration(elapsed)
    );
    if let Some(ref pp) = plan_written {
        let _ = writeln!(
            &mut out,
            "fusion-plan · matches={} · path={} · {}",
            matched_occurrences.unwrap_or(0),
            pp,
            fmt_duration(Duration::ZERO)
        );
    }
    let _ = writeln!(
        &mut out,
        "PASS · op={} · spec={} · {}",
        fused_spec.op_name,
        args.out_spec.display(),
        fmt_duration(elapsed)
    );
    CliOutcome {
        verdict: Verdict::Pass,
        stdout: out,
    }
}

fn render_fuse_spec_failure(
    mode_label: &'static str,
    code: &'static str,
    message: String,
    elapsed: Duration,
    json: bool,
) -> CliOutcome {
    let diag = FailureDiagnostic {
        domain: Domain::Contract,
        code: code.to_owned(),
        line: 0,
        message,
        witness: BTreeMap::new(),
    };
    if json {
        let payload = FuseSpecJsonOutput {
            command: "fuse-spec",
            verdict: Verdict::Fail,
            mode: mode_label,
            fused_op: None,
            fused_spec_sha256: None,
            out_spec_path: None,
            out_plan_path: None,
            matched_occurrences: None,
            eliminated_intermediates: Vec::new(),
            elided_casts: Vec::new(),
            duration_ms: duration_ms(elapsed),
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
        "failure · domain={} · code={} · line=0 · witness=none · message={} · {}",
        diag.domain,
        diag.code,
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

fn stage_json_file<T: Serialize>(dest: &Path, value: &T, label: &str) -> Result<PathBuf, String> {
    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| {
            format!(
                "failed to create directory `{}` for {label}: {e}",
                parent.display()
            )
        })?;
    }
    let tmp = make_temp_sibling(dest);
    let body = serde_json::to_string_pretty(value)
        .map_err(|e| format!("failed to serialize {label}: {e}"))?;
    fs::write(&tmp, format!("{body}\n"))
        .map_err(|e| format!("failed to write staged {label} `{}`: {e}", tmp.display()))?;
    Ok(tmp)
}

struct StageOutputsInput<'a> {
    args: &'a CompileArgs,
    ptx: &'a str,
    spec_raw: &'a str,
    launch_raw: &'a str,
    spec: &'a OpSpec,
    launch: &'a LaunchBinding,
    fusion_plan: Option<&'a FusionPlan>,
    target_sm: &'a str,
    cubin: &'a CubinBuildInfo,
    tmp_cubin: &'a Path,
}

struct CommittedOutputs {
    candidate_path: Option<String>,
    fuse_pattern_path: Option<String>,
    recipe_path: Option<String>,
}

fn certificate(
    ptx: &str,
    spec_raw: &str,
    launch_raw: &str,
    launch: &LaunchBinding,
    cubin: &CubinBuildInfo,
) -> Result<String, String> {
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
        "target_sm": launch.target_sm,
        "solver": "dual",
        "multicast_verified": multicast_verified,
    });
    serde_json::to_string_pretty(&cert_json)
        .map(|b| format!("{b}\n"))
        .map_err(|e| format!("failed to serialize vkcert certificate: {e}"))
}

fn stage_and_commit_compile_outputs(
    input: &StageOutputsInput<'_>,
) -> Result<CommittedOutputs, (&'static str, String)> {
    let StageOutputsInput {
        args,
        ptx,
        spec_raw,
        launch_raw,
        spec,
        launch,
        fusion_plan,
        target_sm,
        cubin,
        tmp_cubin,
    } = *input;
    let cert_path = PathBuf::from(format!("{}.vkcert.json", args.out_cubin.display()));
    let tmp_cert = make_temp_sibling(&cert_path);
    let cert_body = certificate(ptx, spec_raw, launch_raw, launch, cubin).map_err(|e| {
        let _ = fs::remove_file(tmp_cubin);
        ("MakosAdapterError", e)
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

    let need_candidate = args.out_candidate.is_some()
        || args.out_fuse_pattern.is_some()
        || args.out_recipe.is_some();

    let mut staged_extras: Vec<(&'static str, PathBuf, PathBuf)> = Vec::new();
    let cleanup_extras = |extras: &[(&'static str, PathBuf, PathBuf)]| {
        for (_, tmp, _) in extras {
            let _ = fs::remove_file(tmp);
        }
    };

    if need_candidate {
        let op_name = args
            .op_name
            .as_deref()
            .or_else(|| fusion_plan.map(|p| p.fused_op.as_str()))
            .unwrap_or(&spec.op_name);
        let default_mod_name = format!("{}_{}", launch.entry, &cubin.sha256[..8]);
        let module_name = args.module_name.as_deref().unwrap_or(&default_mod_name);
        let cubin_source = args.out_cubin.display().to_string();
        let repro_cmd = build_repro_cmd(args, op_name, module_name);

        let candidate = match build_op_candidate(&CandidateBuildInput {
            op_name,
            module_name,
            cubin_source: &cubin_source,
            cubin_sha256: &cubin.sha256,
            target_sm,
            repro_cmd: &repro_cmd,
            ptx_src: ptx,
            spec,
            launch,
        }) {
            Ok(c) => c,
            Err(err) => {
                let _ = fs::remove_file(tmp_cubin);
                let _ = fs::remove_file(&tmp_cert);
                return Err(("MakosAdapterError", err));
            }
        };

        if let Some(ref cand_path) = args.out_candidate {
            match stage_json_file(cand_path, &candidate, "OpCandidate") {
                Ok(tmp) => staged_extras.push(("candidate", tmp, cand_path.clone())),
                Err(err) => {
                    let _ = fs::remove_file(tmp_cubin);
                    let _ = fs::remove_file(&tmp_cert);
                    cleanup_extras(&staged_extras);
                    return Err(("MakosAdapterError", err));
                }
            }
        }

        if args.out_fuse_pattern.is_some() || args.out_recipe.is_some() {
            let plan = match fusion_plan {
                Some(p) => p,
                None => {
                    let _ = fs::remove_file(tmp_cubin);
                    let _ = fs::remove_file(&tmp_cert);
                    cleanup_extras(&staged_extras);
                    return Err((
                        "MakosAdapterError",
                        "missing FusionPlan when emitting FusePatternSpec/OptRecipe".to_owned(),
                    ));
                }
            };
            let fuse_pattern = match build_fuse_pattern_from_plan(plan, &candidate, spec, launch) {
                Ok(fp) => fp,
                Err(err) => {
                    let _ = fs::remove_file(tmp_cubin);
                    let _ = fs::remove_file(&tmp_cert);
                    cleanup_extras(&staged_extras);
                    return Err(("FusionPlanMismatch", err));
                }
            };
            if let Some(ref fp_path) = args.out_fuse_pattern {
                match stage_json_file(fp_path, &fuse_pattern, "FusePatternSpec") {
                    Ok(tmp) => staged_extras.push(("fuse_pattern", tmp, fp_path.clone())),
                    Err(err) => {
                        let _ = fs::remove_file(tmp_cubin);
                        let _ = fs::remove_file(&tmp_cert);
                        cleanup_extras(&staged_extras);
                        return Err(("MakosAdapterError", err));
                    }
                }
            }
            if let Some(ref recipe_path) = args.out_recipe {
                let recipe = build_opt_recipe_from_fuse_pattern(fuse_pattern);
                match stage_json_file(recipe_path, &recipe, "OptRecipe") {
                    Ok(tmp) => staged_extras.push(("recipe", tmp, recipe_path.clone())),
                    Err(err) => {
                        let _ = fs::remove_file(tmp_cubin);
                        let _ = fs::remove_file(&tmp_cert);
                        cleanup_extras(&staged_extras);
                        return Err(("MakosAdapterError", err));
                    }
                }
            }
        }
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
        cleanup_extras(&staged_extras);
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
        cleanup_extras(&staged_extras);
        return Err((
            "PtxasCompileError",
            format!(
                "failed to commit certificate `{}`: {e}",
                cert_path.display()
            ),
        ));
    }

    let mut committed = CommittedOutputs {
        candidate_path: None,
        fuse_pattern_path: None,
        recipe_path: None,
    };
    for (idx, (kind, tmp, final_dest)) in staged_extras.iter().enumerate() {
        if let Err(e) = fs::rename(tmp, final_dest) {
            for (_, rem_tmp, _) in staged_extras.iter().skip(idx) {
                let _ = fs::remove_file(rem_tmp);
            }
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
                format!("failed to commit {kind} `{}`: {e}", final_dest.display()),
            ));
        }
        let path_str = final_dest.display().to_string();
        match *kind {
            "candidate" => committed.candidate_path = Some(path_str),
            "fuse_pattern" => committed.fuse_pattern_path = Some(path_str),
            "recipe" => committed.recipe_path = Some(path_str),
            _ => {}
        }
    }
    if let Some(ref bak) = cubin_backup {
        let _ = fs::remove_file(bak);
    }
    if let Some(ref bak) = cert_backup {
        let _ = fs::remove_file(bak);
    }
    Ok(committed)
}

struct CompileReportParts<'a> {
    report: &'a VerifyReport,
    verify_dur: Duration,
    cubin: Option<CubinBuildInfo>,
    ptxas_dur: Option<Duration>,
    candidate_path: Option<String>,
    fuse_pattern_path: Option<String>,
    recipe_path: Option<String>,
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
            fuse_pattern_path: parts.fuse_pattern_path.clone(),
            recipe_path: parts.recipe_path.clone(),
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
    if let Some(ref plan) = args.fusion_plan {
        parts.push("--fusion-plan".to_owned());
        parts.push(shell_quote(&plan.display().to_string()));
    }
    if let Some(ref fp) = args.out_fuse_pattern {
        parts.push("--out-fuse-pattern".to_owned());
        parts.push(shell_quote(&fp.display().to_string()));
    }
    if let Some(ref recipe) = args.out_recipe {
        parts.push("--out-recipe".to_owned());
        parts.push(shell_quote(&recipe.display().to_string()));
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
    kernel: Kernel,
    spec_raw: String,
    spec: OpSpec,
}

struct Kernel {
    ptx: String,
    launch_raw: String,
    launch: LaunchBinding,
}

fn read_spec(spec_path: &Path) -> Result<(String, OpSpec), FailureDiagnostic> {
    let spec_raw = fs::read_to_string(spec_path).map_err(|e| FailureDiagnostic {
        domain: Domain::Contract,
        code: "IoReadSpec".into(),
        line: 0,
        message: format!("failed to read spec `{}`: {e}", spec_path.display()),
        witness: BTreeMap::new(),
    })?;
    let spec = OpSpec::from_json_str(&spec_raw).map_err(|e| FailureDiagnostic {
        domain: Domain::Contract,
        code: "InvalidSpecJson".into(),
        line: 0,
        message: format!("invalid OpSpec `{}`: {e}", spec_path.display()),
        witness: BTreeMap::new(),
    })?;
    Ok((spec_raw, spec))
}

fn read_kernel(ptx_path: &Path, launch_path: &Path) -> Result<Kernel, FailureDiagnostic> {
    let ptx = fs::read_to_string(ptx_path).map_err(|e| FailureDiagnostic {
        domain: Domain::Contract,
        code: "IoReadPtx".into(),
        line: 0,
        message: format!("failed to read PTX `{}`: {e}", ptx_path.display()),
        witness: BTreeMap::new(),
    })?;
    let launch_raw = fs::read_to_string(launch_path).map_err(|e| FailureDiagnostic {
        domain: Domain::Contract,
        code: "IoReadLaunch".into(),
        line: 0,
        message: format!("failed to read launch `{}`: {e}", launch_path.display()),
        witness: BTreeMap::new(),
    })?;
    let launch = LaunchBinding::from_json_str(&launch_raw).map_err(|e| FailureDiagnostic {
        domain: Domain::Contract,
        code: "InvalidLaunchJson".into(),
        line: 0,
        message: format!("invalid LaunchBinding `{}`: {e}", launch_path.display()),
        witness: BTreeMap::new(),
    })?;
    Ok(Kernel {
        ptx,
        launch_raw,
        launch,
    })
}

fn load_inputs(
    ptx_path: &Path,
    spec_path: &Path,
    launch_path: &Path,
) -> Result<LoadedInputs, FailureDiagnostic> {
    let (spec_raw, spec) = read_spec(spec_path)?;
    Ok(LoadedInputs {
        kernel: read_kernel(ptx_path, launch_path)?,
        spec_raw,
        spec,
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
                fuse_pattern_path: None,
                recipe_path: None,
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
        sanitize_inline(&launch.entry),
        sanitize_inline(&spec.op_name),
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
    if let Some(ref fp) = parts.fuse_pattern_path {
        let _ = writeln!(
            out,
            "fuse-pattern · op={} · path={} · {}",
            args.op_name.as_deref().unwrap_or(&spec.op_name),
            fp,
            fmt_duration(Duration::ZERO)
        );
    }
    if let Some(ref rp) = parts.recipe_path {
        let _ = writeln!(
            out,
            "recipe · op={} · path={} · {}",
            args.op_name.as_deref().unwrap_or(&spec.op_name),
            rp,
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
