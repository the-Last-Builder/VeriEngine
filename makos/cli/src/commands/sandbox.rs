//! `makos sandbox` and hidden `makos sandbox-worker` subcommands isolating candidate kernel
//! verification inside a disposable child subprocess without reloading model weights.

use std::path::PathBuf;
use std::time::Instant;

use makos_contract::ModelPackage;
use makos_step::Diagnostic;
use makos_verify::{CommandReport, FactLine, SandboxOutcome, Verdict};

use crate::sandbox::{
    SANDBOX_OUTCOME_PREFIX, run_candidate_sandbox_subprocess, run_isolated_op_sandbox_in_process,
};

use super::resolve::{load_candidate_file, load_verified_graph_file, resolve_command_graph};
use super::{SandboxArgs, SandboxWorkerArgs};

pub(super) fn exec_sandbox(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    default_artifact_roots: &[PathBuf],
    args: &SandboxArgs,
    start: Instant,
) -> Result<CommandReport, Diagnostic> {
    let (base_verified, _) = resolve_command_graph(
        package,
        default_graph_name,
        args.profile.as_deref(),
        args.graph.as_deref(),
        None,
    )?;

    let mut roots = default_artifact_roots.to_vec();
    roots.extend(args.artifact_root.iter().cloned());

    let report = run_candidate_sandbox_subprocess(
        base_verified.graph(),
        &args.candidate,
        &roots,
        args.device,
        args.timeout_secs,
        None,
    )?;

    let total_ms = start.elapsed().as_millis() as u64;
    let (verdict, summary, fact) = match &report.outcome {
        SandboxOutcome::Passed { shapes_tested } => (
            Verdict::Pass,
            format!("sandbox passed ({shapes_tested} boundary shape(s) verified finite)"),
            FactLine::new("sandbox", Some(report.duration_ms))
                .field("status", "passed")
                .field("shapes_tested", shapes_tested),
        ),
        SandboxOutcome::Timeout { timeout_secs } => (
            Verdict::Fail,
            format!("sandbox killed worker after {timeout_secs}s timeout"),
            FactLine::new("sandbox", Some(report.duration_ms))
                .field("status", "timeout")
                .field("timeout_secs", timeout_secs),
        ),
        SandboxOutcome::Crashed { signal } => (
            Verdict::Fail,
            format!("sandbox worker crashed with signal {signal}"),
            FactLine::new("sandbox", Some(report.duration_ms))
                .field("status", "crashed")
                .field("signal", signal),
        ),
        SandboxOutcome::Rejected {
            category,
            subject,
            detail,
        } => (
            Verdict::Fail,
            format!("sandbox rejected candidate [{category}] {subject}: {detail}"),
            FactLine::new("sandbox", Some(report.duration_ms))
                .field("status", "rejected")
                .field("category", category)
                .field("subject", subject),
        ),
    };

    Ok(CommandReport {
        command: "sandbox".to_owned(),
        verdict,
        summary,
        facts: vec![fact],
        total_duration_ms: Some(total_ms),
        details: serde_json::to_value(&report).unwrap_or_else(|_| serde_json::json!({})),
    })
}

/// Runs inside the disposable child worker subprocess (`makos sandbox-worker`) without loading
/// full model weights, printing a single structured `MAKOS_SANDBOX_OUTCOME:<json>` line.
pub(super) fn exec_sandbox_worker(package: &dyn ModelPackage, args: &SandboxWorkerArgs) -> i32 {
    let serving = package.serving_bindings();
    let outcome = match (
        load_verified_graph_file(&args.graph),
        load_candidate_file(&args.candidate),
    ) {
        (Ok(base), Ok(cand)) => run_isolated_op_sandbox_in_process(
            base.graph(),
            &cand,
            Some(&serving),
            &args.artifact_root,
            args.device,
        ),
        (Err(err), _) | (_, Err(err)) => {
            let detail = err.to_string();
            SandboxOutcome::Rejected {
                category: err.category.to_string(),
                subject: err.subject,
                detail,
            }
        }
    };

    let code = match outcome {
        SandboxOutcome::Passed { .. } => Verdict::Pass.exit_code(),
        _ => Verdict::Fail.exit_code(),
    };
    if let Ok(json) = serde_json::to_string(&outcome) {
        println!("{SANDBOX_OUTCOME_PREFIX}{json}");
    }
    code
}
