//! `makos diff` subcommand implementation: 64B write-set Span divergence localization.

use std::fs;
use std::time::Instant;

use makos_contract::ModelPackage;
use makos_step::{ResolvedProfile, VerifiedStepGraph, splice_and_verify};
use makos_verify::{CommandReport, FactLine, SpanDiffConfig, VerifyError, run_span_diff};

use crate::ModelRuntimeBundle;
use crate::span_driver::GpuSpanDiffRunner;

use super::DiffArgs;
use super::resolve::{
    load_candidate_file, load_verified_graph_file, resolve_command_graph, resolve_diff_step_input,
};

pub(super) type ResolvedDiffGraphs = (
    VerifiedStepGraph,
    Option<ResolvedProfile>,
    VerifiedStepGraph,
    Option<ResolvedProfile>,
);

pub(super) fn resolve_diff_graphs(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    args: &DiffArgs,
) -> Result<ResolvedDiffGraphs, VerifyError> {
    let (graph_a, profile_a) = resolve_command_graph(
        package,
        default_graph_name,
        args.profile_a.as_deref(),
        args.graph_a.as_deref(),
        None,
    )?;

    let b_choices = usize::from(args.profile_b.is_some())
        + usize::from(args.graph_b.is_some())
        + usize::from(args.candidate.is_some());
    if b_choices == 0 {
        return Err(VerifyError::caller_api(
            "diff",
            "exactly one of --profile-b, --graph-b, or --candidate",
            "none provided",
            "diff requires --profile-b, --graph-b, or --candidate to specify graph B",
        ));
    }
    if b_choices > 1 {
        return Err(VerifyError::caller_api(
            "diff",
            "exactly one of --profile-b, --graph-b, or --candidate",
            format!("{b_choices} provided"),
            "specify only one of --profile-b, --graph-b, or --candidate",
        ));
    }

    let (graph_b, profile_b) = if let Some(ref prof_b_path) = args.profile_b {
        let (vb, pb) = resolve_command_graph(
            package,
            default_graph_name,
            Some(prof_b_path.as_path()),
            None,
            None,
        )?;
        (vb, pb)
    } else if let Some(ref path_b) = args.graph_b {
        (load_verified_graph_file(path_b)?, None)
    } else if let Some(ref cand_path) = args.candidate {
        let cand = load_candidate_file(cand_path)?;
        let spliced = splice_and_verify(graph_a.graph(), &cand).map_err(|errs| {
            VerifyError::verify(
                cand_path.display().to_string(),
                "valid spliceable Candidate",
                format!("{} errors", errs.len()),
                errs.to_string(),
            )
        })?;
        if let Some(ref pa) = profile_a {
            pa.check_graph_target_sm(&spliced).map_err(|errs| {
                VerifyError::verify(
                    cand_path.display().to_string(),
                    format!(
                        "candidate modules compatible with profile `{}`",
                        pa.target_sm
                    ),
                    format!("{} errors", errs.len()),
                    errs.to_string(),
                )
            })?;
        }
        (spliced, None)
    } else {
        return Err(VerifyError::caller_api(
            "diff",
            "exactly one of --profile-b, --graph-b, or --candidate",
            "none provided",
            "diff requires --profile-b, --graph-b, or --candidate to specify graph B",
        ));
    };

    Ok((graph_a, profile_a, graph_b, profile_b))
}

pub(super) fn exec_diff(
    bundle: &ModelRuntimeBundle,
    args: &DiffArgs,
    start: Instant,
) -> Result<CommandReport, VerifyError> {
    let (graph_a, profile_a, graph_b, profile_b) =
        resolve_diff_graphs(bundle.package.as_ref(), &bundle.default_graph_name, args)?;

    let (prompt_tokens, output_prefix) =
        resolve_diff_step_input(args, profile_a.as_ref(), profile_b.as_ref())?;

    let mut side =
        GpuSpanDiffRunner::new(bundle, graph_a, graph_b, &prompt_tokens, &output_prefix)?;
    let dispatched = side.dispatched_program().to_owned();
    let program = match &args.program {
        Some(requested) if requested != &dispatched => {
            return Err(VerifyError::caller_api(
                "diff.program",
                format!("program matching staged step input (`{dispatched}`)"),
                requested.clone(),
                format!(
                    "staged step_index={} dispatches `{dispatched}`; omit --program or select a matching --step-index",
                    args.step_index
                ),
            ));
        }
        Some(requested) => requested.clone(),
        None => dispatched,
    };

    eprintln!(
        "[makos] running 64B write-set Span diff on program `{}` (prompt_len={}, step_index={})...",
        program,
        prompt_tokens.len(),
        args.step_index
    );

    let mut cfg = SpanDiffConfig::new(&program);
    cfg.atol = args.atol;
    cfg.rtol = args.rtol;
    cfg.state_dtypes = bundle.state_dtypes.clone();
    cfg.capture_failing_tensors = args.export_dir.is_some();

    let outcome = run_span_diff(&mut side, &cfg)?;
    let load_stats = side.load_stats().clone();

    if let Some(ref export_dir) = args.export_dir
        && !outcome.exported_tensors.is_empty()
    {
        fs::create_dir_all(export_dir).map_err(|err| {
            VerifyError::caller_api(
                export_dir.display().to_string(),
                "creatable export_dir",
                err.to_string(),
                "failed to create diff tensor export directory",
            )
        })?;
        for (res_label, dtype_name, bytes_a, bytes_b) in &outcome.exported_tensors {
            let safe = res_label.replace('.', "_");
            fs::write(
                export_dir.join(format!("{safe}_{dtype_name}_a.bin")),
                bytes_a,
            )
            .map_err(|err| {
                VerifyError::caller_api(
                    export_dir.display().to_string(),
                    "writable export file",
                    err.to_string(),
                    "failed to write tensor A dump",
                )
            })?;
            fs::write(
                export_dir.join(format!("{safe}_{dtype_name}_b.bin")),
                bytes_b,
            )
            .map_err(|err| {
                VerifyError::caller_api(
                    export_dir.display().to_string(),
                    "writable export file",
                    err.to_string(),
                    "failed to write tensor B dump",
                )
            })?;
        }
    }

    let total_ms = start.elapsed().as_millis() as u64;
    let mut cmd_rep = outcome.report.into_command_report(Some(total_ms));
    cmd_rep.facts.push(
        FactLine::new("swap_graph", None)
            .field("disk_bytes_a", load_stats.disk_bytes_after_load_a)
            .field("swap_disk_bytes", load_stats.disk_bytes_read_during_swap)
            .field("weight_ptrs_preserved", load_stats.weight_ptrs_preserved)
            .field("state_ptrs_preserved", load_stats.state_ptrs_preserved),
    );
    Ok(cmd_rep)
}
