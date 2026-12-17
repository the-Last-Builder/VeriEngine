//! `veriengine workload` subcommand: synthesizes `workload.toml` from a recorded `step_trace.jsonl`
//! with automatic `fidelity` self-checking.

use std::fs;
use std::time::Instant;

use veriengine_bench::{
    WorkloadSynthConfig, format_workload_toml, read_step_trace, synthesize_workload,
};
use veriengine_step::{Diagnostic, sha256_hex};
use veriengine_verify::{CommandReport, FactLine, Verdict};

use super::WorkloadArgs;

pub(super) fn exec_workload(
    args: &WorkloadArgs,
    start: Instant,
) -> Result<CommandReport, Diagnostic> {
    let raw_bytes = fs::read(&args.trace).map_err(|err| {
        Diagnostic::caller_api(
            args.trace.display().to_string(),
            "readable step_trace.jsonl file",
            err.to_string(),
            "failed to read step trace JSONL file",
        )
    })?;
    let trace_sha = sha256_hex(&raw_bytes);

    let read_t0 = Instant::now();
    let rows = read_step_trace(&args.trace)?;
    let read_ms = read_t0.elapsed().as_millis() as u64;

    let synth_t0 = Instant::now();
    let cfg = WorkloadSynthConfig {
        max_fidelity_rel_error: args.max_fidelity_error,
        ..WorkloadSynthConfig::default()
    };
    let spec = synthesize_workload(&rows, Some(&raw_bytes), &cfg)?;
    let toml_text = format_workload_toml(&spec)?;
    let synth_ms = synth_t0.elapsed().as_millis() as u64;

    if let Some(parent) = args.out.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            Diagnostic::caller_api(
                parent.display().to_string(),
                "creatable workload output directory",
                err.to_string(),
                "failed to create output directory for workload.toml",
            )
        })?;
    }
    fs::write(&args.out, &toml_text).map_err(|err| {
        Diagnostic::caller_api(
            args.out.display().to_string(),
            "writable workload.toml path",
            err.to_string(),
            "failed to write workload.toml",
        )
    })?;

    let facts = vec![
        FactLine::new("trace", Some(read_ms))
            .field("rows", rows.len())
            .field("observed_us", spec.workload.total_observed_us)
            .field("sha256", &trace_sha),
        FactLine::new("workload", Some(synth_ms))
            .field("buckets", spec.buckets.len())
            .field("total_weight", spec.total_weight())
            .field("out", args.out.display().to_string()),
        FactLine::new("fidelity", None)
            .field("available", spec.workload.fidelity_available)
            .field(
                "rel_error",
                format!("{:.5}", spec.workload.fidelity_relative_error),
            )
            .field("wape", format!("{:.5}", spec.workload.fidelity_wape))
            .field(
                "threshold",
                format!("{:.5}", spec.workload.fidelity_threshold),
            )
            .field("passed", spec.workload.fidelity_passed),
    ];

    let passed = !spec.workload.fidelity_available
        || spec.workload.fidelity_passed
        || args.allow_low_fidelity;
    let verdict = if passed { Verdict::Pass } else { Verdict::Fail };
    let summary = if passed {
        format!(
            "synthesized {} workload bucket(s) from {} step(s) (fidelity_err={:.3}%)",
            spec.buckets.len(),
            rows.len(),
            spec.workload.fidelity_relative_error * 100.0
        )
    } else {
        format!(
            "workload fidelity self-check failed: rel_error={:.3}% exceeds threshold {:.3}%",
            spec.workload.fidelity_relative_error * 100.0,
            spec.workload.fidelity_threshold * 100.0
        )
    };

    Ok(CommandReport {
        command: "workload".to_owned(),
        verdict,
        summary,
        facts,
        total_duration_ms: Some(start.elapsed().as_millis() as u64),
        details: serde_json::json!({
            "out": args.out.display().to_string(),
            "workload": spec.workload,
            "buckets": spec.buckets.len(),
        }),
    })
}
