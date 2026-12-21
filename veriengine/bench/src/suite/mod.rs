//! Pure-CPU in-situ benchmarking core: baseline noise self-calibration, correctness disqualification,
//! exact DP minimal `when`-interval composition, greedy whole-graph `confirm`, full-range tail
//! `guard`, objective CUPTI summary, and [`BenchLatencyTable`] export.

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use veriengine_contract::{BenchLatencyEntry, BenchLatencyTable};
use veriengine_opt::{OpCandidate, OpPatch, apply_patch, baseline_patch_for_op, tile_op};
use veriengine_step::{
    CallArg, Diagnostic, DimExpr, ParamKind, ProgramKind, StepGraph, VerifiedStepGraph, graph_ir,
};

use crate::profile::{ProfileKernelEvent, ProfileSummary, analyze_profile_segments};
use crate::when_dp::{ShapeGapWarning, SolvedWhenInterval, solve_minimal_when_intervals};
use crate::workload::{WorkloadBucket, WorkloadSpec};

/// Measured output of a single workload bucket on one graph configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BucketMeasurement {
    pub bucket_id: String,
    pub p50_us: f64,
    pub sample_us: Vec<f64>,
    /// Actual executed `(batch_seqs, query_tokens, context_tokens)` when clamped to runtime/pool
    /// bounds so exported [`BenchLatencyTable`] rows never mislabel clamped buckets.
    #[serde(default)]
    pub actual_shape: Option<(usize, usize, usize)>,
    /// Representative logits/output vector for correctness verification against baseline.
    #[serde(skip)]
    pub output_logits: Vec<f32>,
    /// Per-kernel CUPTI records captured on the representative timed sample.
    pub cupti_events: Vec<ProfileKernelEvent>,
}

/// Measured output of one full-range tail `guard` shape check.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GuardMeasurement {
    pub batch_seqs: usize,
    pub query_tokens: usize,
    pub context_tokens: usize,
    pub p50_us: f64,
    #[serde(skip)]
    pub output_logits: Vec<f32>,
}

/// Abstract benchmark execution side implemented by GPU drivers in `veriengine-cli` and synthetic
/// doubles in pure-CPU tests.
pub trait BenchSide {
    /// Target SM architecture tag reported for exported [`BenchLatencyTable`]s.
    fn target_sm(&self) -> String;

    /// Active profile/graph label.
    fn profile_name(&self) -> String;

    /// Active base [`VerifiedStepGraph`].
    fn base_graph(&self) -> &VerifiedStepGraph;

    /// Maximum supported `(batch_seqs, batch_tokens, context_tokens)` for tail `guard` checks.
    fn model_bounds(&self) -> (usize, usize, usize);

    /// Switches the execution engine to `graph` via `swap_graph` (reusing resident weights with 0 disk reads).
    fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), Diagnostic>;

    /// Measures all `buckets` on the currently active graph.
    fn measure_workload(
        &mut self,
        buckets: &[WorkloadBucket],
    ) -> Result<Vec<BucketMeasurement>, Diagnostic>;

    /// Measures representative boundary shapes spanning the full allowed batch range (`guard`).
    fn measure_guard_shapes(
        &mut self,
        shapes: &[(usize, usize, usize)],
    ) -> Result<Vec<GuardMeasurement>, Diagnostic>;
}

/// Configuration controlling noise tolerances, correctness bounds, and tail guard checks.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchConfig {
    /// Maximum allowed elementwise `max_abs` difference from baseline logits before disqualifying
    /// a candidate (default `1e-2`).
    pub correctness_max_abs: f32,
    /// Minimum relative noise floor (`0.005` = 0.5%) preventing meaningless noise-level splits.
    pub min_relative_noise: f64,
    /// Maximum tolerated latency ratio on full-range tail `guard` shapes (`1.10` = +10% regression cap).
    pub guard_max_regression_ratio: f64,
    /// Shape variable name used for `when`-interval solving (e.g., `"tokens"` or `"seqs"`).
    pub when_var: Option<String>,
    /// Whether `when_var` tracks sequence count (`batch_seqs`) rather than `query_tokens`.
    pub when_var_is_seqs: bool,
    /// Upper bound for `when_var` (`1..=when_var_max`).
    pub when_var_max: Option<u64>,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            correctness_max_abs: 1e-2,
            min_relative_noise: 0.005,
            guard_max_regression_ratio: 1.10,
            when_var: None,
            when_var_is_seqs: false,
            when_var_max: None,
        }
    }
}

/// Final disposition of a benchmarked candidate after screening, `confirm`, and `guard`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateStatus {
    Accepted,
    RejectedCorrectness,
    RejectedNoGain,
    RejectedOnConfirm,
    RejectedGuard,
}

impl CandidateStatus {
    /// Canonical snake_case status label matching the JSON wire representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            CandidateStatus::Accepted => "accepted",
            CandidateStatus::RejectedCorrectness => "rejected_correctness",
            CandidateStatus::RejectedNoGain => "rejected_no_gain",
            CandidateStatus::RejectedOnConfirm => "rejected_on_confirm",
            CandidateStatus::RejectedGuard => "rejected_guard",
        }
    }
}

impl std::fmt::Display for CandidateStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Evaluation outcome of one candidate during screening and greedy whole-graph `confirm`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateBenchOutcome {
    pub name: String,
    pub correctness_ok: bool,
    pub max_abs_diff: f32,
    pub gpu_seconds: f64,
    pub delta_gpu_seconds: f64,
    pub speedup_pct: f64,
    pub status: CandidateStatus,
}

/// Tail `guard` evaluation summary across the full declared batch range.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GuardCheckSummary {
    pub passed: bool,
    pub shapes_checked: usize,
    pub worst_regression_ratio: f64,
    pub max_abs_diff: f32,
    pub failing_shape: Option<(usize, usize, usize)>,
}

/// Complete structured report produced by [`run_bench_suite`].
#[must_use]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchSuiteReport {
    pub passed: bool,
    pub baseline_gpu_seconds: f64,
    pub baseline_noise_gpu_seconds: f64,
    pub confirmed_gpu_seconds: f64,
    pub confirmed_speedup_pct: f64,
    pub candidates: Vec<CandidateBenchOutcome>,
    pub when_intervals: Vec<SolvedWhenInterval>,
    pub gap_warnings: Vec<ShapeGapWarning>,
    pub guard: GuardCheckSummary,
    pub latency_table: BenchLatencyTable,
    pub profile_summary: ProfileSummary,
}

/// Runs the in-situ benchmark protocol for op-level `candidates` over `side`.
pub fn run_bench_suite<S: BenchSide>(
    side: &mut S,
    workload: &WorkloadSpec,
    candidates: &[(String, OpCandidate)],
    config: &BenchConfig,
) -> Result<(BenchSuiteReport, VerifiedStepGraph), Diagnostic> {
    run_bench_suite_with_graphs(side, workload, &[], candidates, config)
}

/// Runs the full in-situ benchmark protocol over `side`, evaluating optional whole-graph
/// candidates (such as compiled `OptRecipe` graphs) against `side.base_graph()` before screening
/// and composing any op-level `candidates` on top of the confirmed graph.
pub fn run_bench_suite_with_graphs<S: BenchSide>(
    side: &mut S,
    workload: &WorkloadSpec,
    whole_graph_candidates: &[(String, VerifiedStepGraph)],
    candidates: &[(String, OpCandidate)],
    config: &BenchConfig,
) -> Result<(BenchSuiteReport, VerifiedStepGraph), Diagnostic> {
    if workload.buckets.is_empty() {
        return Err(Diagnostic::caller_api(
            "bench.workload",
            "at least 1 workload bucket",
            "0 buckets",
            "cannot run bench on an empty workload",
        ));
    }

    let baseline = calibrate_baseline(side, workload, config)?;
    let mut confirmed = ConfirmedState {
        graph: baseline.graph.clone(),
        gpu_seconds: baseline.gpu_seconds,
        meas: baseline.run_a.clone(),
        whole_idx: None,
    };
    let mut worst_failed_guard: Option<GuardCheckSummary> = None;

    let mut whole_outcomes = evaluate_whole_graph_candidates(
        side,
        workload,
        &baseline,
        whole_graph_candidates,
        config,
        &mut confirmed,
        &mut worst_failed_guard,
    )?;

    let mut op_screen = screen_op_candidates(
        side,
        workload,
        &baseline,
        whole_graph_candidates,
        &whole_outcomes,
        candidates,
        &confirmed,
        config,
    )?;

    let (when_var_name, when_var_max, when_uses_seqs) = resolve_when_var(
        confirmed.graph.graph(),
        config,
        baseline.model_bounds.0,
        baseline.model_bounds.1,
    );
    let when_plan = solve_op_when_proposals(
        workload,
        &op_screen,
        &baseline,
        &confirmed,
        &when_var_name,
        when_var_max,
        when_uses_seqs,
    );

    confirm_op_proposals(
        side,
        workload,
        &baseline,
        candidates,
        &when_var_name,
        when_plan.tiled_proposals,
        &mut op_screen,
        &mut whole_outcomes,
        &mut confirmed,
        &mut worst_failed_guard,
        config,
    )?;

    let guard_summary = finalize_guard(
        side,
        &baseline,
        &confirmed.graph,
        worst_failed_guard,
        config,
    )?;
    let latency_table = build_latency_table(side, workload, &confirmed.meas);
    let cupti_segments: Vec<&[ProfileKernelEvent]> = confirmed
        .meas
        .iter()
        .map(|m| m.cupti_events.as_slice())
        .collect();
    let profile_summary = analyze_profile_segments(&cupti_segments);

    let confirmed_speedup_pct = pct_speedup(baseline.gpu_seconds, confirmed.gpu_seconds);
    let mut all_outcomes = whole_outcomes;
    all_outcomes.extend(op_screen.outcomes);
    let any_correctness_fail = all_outcomes.iter().any(|c| !c.correctness_ok);
    let any_guard_fail = all_outcomes
        .iter()
        .any(|c| c.status == CandidateStatus::RejectedGuard);
    let passed = guard_summary.passed && !any_correctness_fail && !any_guard_fail;

    Ok((
        BenchSuiteReport {
            passed,
            baseline_gpu_seconds: baseline.gpu_seconds,
            baseline_noise_gpu_seconds: baseline.noise_gpu_seconds,
            confirmed_gpu_seconds: confirmed.gpu_seconds,
            confirmed_speedup_pct,
            candidates: all_outcomes,
            when_intervals: when_plan.intervals,
            gap_warnings: when_plan.gaps,
            guard: guard_summary,
            latency_table,
            profile_summary,
        },
        confirmed.graph,
    ))
}

struct BaselineCalibration {
    graph: VerifiedStepGraph,
    run_a: Vec<BucketMeasurement>,
    bucket_us: Vec<f64>,
    gpu_seconds: f64,
    noise_gpu_seconds: f64,
    model_bounds: (usize, usize, usize),
    guard_shapes: Vec<(usize, usize, usize)>,
    guard_meas: Vec<GuardMeasurement>,
}

struct ConfirmedState {
    graph: VerifiedStepGraph,
    gpu_seconds: f64,
    meas: Vec<BucketMeasurement>,
    whole_idx: Option<usize>,
}

enum CandidateSpliceMode {
    OntoCandBase,
    Standalone(VerifiedStepGraph),
}

struct OpScreenResult {
    outcomes: Vec<CandidateBenchOutcome>,
    splice_modes: Vec<Option<CandidateSpliceMode>>,
    profitable_single: Vec<(usize, f64)>,
    per_op_bucket_us: BTreeMap<String, BTreeMap<String, Vec<f64>>>,
    cand_name_to_idx: BTreeMap<String, usize>,
    cand_base_bucket_us: Vec<f64>,
}

struct WhenProposalPlan {
    intervals: Vec<SolvedWhenInterval>,
    gaps: Vec<ShapeGapWarning>,
    tiled_proposals: Vec<(String, f64, Vec<SolvedWhenInterval>)>,
}

fn calibrate_baseline<S: BenchSide>(
    side: &mut S,
    workload: &WorkloadSpec,
    config: &BenchConfig,
) -> Result<BaselineCalibration, Diagnostic> {
    let graph = side.base_graph().clone();
    side.load_graph(&graph)?;
    let run_a = side.measure_workload(&workload.buckets)?;
    let run_b = side.measure_workload(&workload.buckets)?;
    let secs_a = weighted_gpu_seconds(&workload.buckets, &run_a);
    let secs_b = weighted_gpu_seconds(&workload.buckets, &run_b);
    let gpu_seconds = 0.5 * (secs_a + secs_b);
    let raw_noise = (secs_a - secs_b).abs();
    let noise_gpu_seconds = raw_noise.max(gpu_seconds * config.min_relative_noise);

    let model_bounds = side.model_bounds();
    let guard_shapes = build_guard_shapes(model_bounds.0, model_bounds.1, model_bounds.2);
    let guard_meas = side.measure_guard_shapes(&guard_shapes)?;
    let bucket_us = run_a
        .iter()
        .zip(&run_b)
        .map(|(a, b)| 0.5 * (a.p50_us + b.p50_us))
        .collect();

    Ok(BaselineCalibration {
        graph,
        run_a,
        bucket_us,
        gpu_seconds,
        noise_gpu_seconds,
        model_bounds,
        guard_shapes,
        guard_meas,
    })
}

fn evaluate_whole_graph_candidates<S: BenchSide>(
    side: &mut S,
    workload: &WorkloadSpec,
    baseline: &BaselineCalibration,
    whole_graph_candidates: &[(String, VerifiedStepGraph)],
    config: &BenchConfig,
    confirmed: &mut ConfirmedState,
    worst_failed_guard: &mut Option<GuardCheckSummary>,
) -> Result<Vec<CandidateBenchOutcome>, Diagnostic> {
    let mut outcomes = Vec::with_capacity(whole_graph_candidates.len());
    let mut profitable: Vec<(usize, f64)> = Vec::new();

    for (idx, (name, graph)) in whole_graph_candidates.iter().enumerate() {
        side.load_graph(graph)?;
        let meas = side.measure_workload(&workload.buckets)?;
        let (ok, max_diff) =
            check_bucket_correctness(&baseline.run_a, &meas, config.correctness_max_abs);
        let gpu_secs = weighted_gpu_seconds(&workload.buckets, &meas);
        let delta = baseline.gpu_seconds - gpu_secs;
        let speedup_pct = pct_speedup(baseline.gpu_seconds, gpu_secs);

        if !ok {
            outcomes.push(CandidateBenchOutcome {
                name: name.clone(),
                correctness_ok: false,
                max_abs_diff: max_diff,
                gpu_seconds: gpu_secs,
                delta_gpu_seconds: delta,
                speedup_pct,
                status: CandidateStatus::RejectedCorrectness,
            });
            continue;
        }

        let trial_guard = side.measure_guard_shapes(&baseline.guard_shapes)?;
        let guard_res = evaluate_guard(
            &baseline.guard_shapes,
            &baseline.guard_meas,
            &trial_guard,
            config.guard_max_regression_ratio,
            config.correctness_max_abs,
        );
        let combined_diff = max_diff.max(guard_res.max_abs_diff);
        let guard_math_ok = guard_res.max_abs_diff.is_finite()
            && guard_res.max_abs_diff <= config.correctness_max_abs;

        if !guard_res.passed {
            update_worst_failed_guard(worst_failed_guard, guard_res, config.correctness_max_abs);
            outcomes.push(CandidateBenchOutcome {
                name: name.clone(),
                correctness_ok: guard_math_ok,
                max_abs_diff: combined_diff,
                gpu_seconds: gpu_secs,
                delta_gpu_seconds: delta,
                speedup_pct,
                status: CandidateStatus::RejectedGuard,
            });
            continue;
        }

        let status = if delta > baseline.noise_gpu_seconds {
            profitable.push((idx, delta));
            CandidateStatus::RejectedOnConfirm
        } else {
            CandidateStatus::RejectedNoGain
        };
        outcomes.push(CandidateBenchOutcome {
            name: name.clone(),
            correctness_ok: true,
            max_abs_diff: combined_diff,
            gpu_seconds: gpu_secs,
            delta_gpu_seconds: delta,
            speedup_pct,
            status,
        });
    }

    profitable.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (w_idx, _) in profitable {
        if confirmed.whole_idx.is_some() {
            outcomes[w_idx].status = CandidateStatus::RejectedOnConfirm;
            continue;
        }
        let (_, ref trial_graph) = whole_graph_candidates[w_idx];
        side.load_graph(trial_graph)?;
        let confirm_meas = side.measure_workload(&workload.buckets)?;
        let (ok, confirm_diff) =
            check_bucket_correctness(&baseline.run_a, &confirm_meas, config.correctness_max_abs);
        let confirm_secs = weighted_gpu_seconds(&workload.buckets, &confirm_meas);
        let confirm_delta = baseline.gpu_seconds - confirm_secs;
        let confirm_speedup = pct_speedup(baseline.gpu_seconds, confirm_secs);
        outcomes[w_idx].max_abs_diff = outcomes[w_idx].max_abs_diff.max(confirm_diff);
        outcomes[w_idx].gpu_seconds = confirm_secs;
        outcomes[w_idx].delta_gpu_seconds = confirm_delta;
        outcomes[w_idx].speedup_pct = confirm_speedup;

        if !ok {
            outcomes[w_idx].correctness_ok = false;
            outcomes[w_idx].status = CandidateStatus::RejectedCorrectness;
            continue;
        }

        if (confirmed.gpu_seconds - confirm_secs) > baseline.noise_gpu_seconds {
            let confirm_guard_meas = side.measure_guard_shapes(&baseline.guard_shapes)?;
            let confirm_guard = evaluate_guard(
                &baseline.guard_shapes,
                &baseline.guard_meas,
                &confirm_guard_meas,
                config.guard_max_regression_ratio,
                config.correctness_max_abs,
            );
            let guard_math_ok = confirm_guard.max_abs_diff.is_finite()
                && confirm_guard.max_abs_diff <= config.correctness_max_abs;
            outcomes[w_idx].max_abs_diff =
                outcomes[w_idx].max_abs_diff.max(confirm_guard.max_abs_diff);

            if confirm_guard.passed {
                confirmed.graph = trial_graph.clone();
                confirmed.gpu_seconds = confirm_secs;
                confirmed.meas = confirm_meas;
                confirmed.whole_idx = Some(w_idx);
                outcomes[w_idx].status = CandidateStatus::Accepted;
            } else {
                outcomes[w_idx].correctness_ok = outcomes[w_idx].correctness_ok && guard_math_ok;
                outcomes[w_idx].status = CandidateStatus::RejectedGuard;
                update_worst_failed_guard(
                    worst_failed_guard,
                    confirm_guard,
                    config.correctness_max_abs,
                );
            }
        } else {
            outcomes[w_idx].status = CandidateStatus::RejectedOnConfirm;
        }
    }

    Ok(outcomes)
}

#[allow(clippy::too_many_arguments)]
fn screen_op_candidates<S: BenchSide>(
    side: &mut S,
    workload: &WorkloadSpec,
    baseline: &BaselineCalibration,
    whole_graph_candidates: &[(String, VerifiedStepGraph)],
    whole_outcomes: &[CandidateBenchOutcome],
    candidates: &[(String, OpCandidate)],
    confirmed: &ConfirmedState,
    config: &BenchConfig,
) -> Result<OpScreenResult, Diagnostic> {
    let cand_base_bucket_us: Vec<f64> = if confirmed.graph == baseline.graph {
        baseline.bucket_us.clone()
    } else {
        confirmed.meas.iter().map(|m| m.p50_us).collect()
    };

    let mut outcomes = Vec::with_capacity(candidates.len());
    let mut splice_modes = Vec::with_capacity(candidates.len());
    let mut profitable_single = Vec::new();
    let mut per_op_bucket_us: BTreeMap<String, BTreeMap<String, Vec<f64>>> = BTreeMap::new();
    let mut cand_name_to_idx: BTreeMap<String, usize> = BTreeMap::new();

    for (idx, (name, cand)) in candidates.iter().enumerate() {
        let Some((spliced, splice_mode)) = resolve_op_candidate_splice(
            name,
            cand,
            &confirmed.graph,
            &baseline.graph,
            whole_graph_candidates,
            whole_outcomes,
        )?
        else {
            splice_modes.push(None);
            outcomes.push(CandidateBenchOutcome {
                name: name.clone(),
                correctness_ok: true,
                max_abs_diff: 0.0,
                gpu_seconds: baseline.gpu_seconds,
                delta_gpu_seconds: 0.0,
                speedup_pct: 0.0,
                status: CandidateStatus::RejectedOnConfirm,
            });
            continue;
        };

        side.load_graph(&spliced)?;
        let meas = side.measure_workload(&workload.buckets)?;
        let (ok, max_diff) =
            check_bucket_correctness(&baseline.run_a, &meas, config.correctness_max_abs);
        let gpu_secs = weighted_gpu_seconds(&workload.buckets, &meas);
        let delta = baseline.gpu_seconds - gpu_secs;
        let marginal_delta = confirmed.gpu_seconds - gpu_secs;
        let speedup_pct = pct_speedup(baseline.gpu_seconds, gpu_secs);

        if !ok {
            splice_modes.push(None);
            outcomes.push(CandidateBenchOutcome {
                name: name.clone(),
                correctness_ok: false,
                max_abs_diff: max_diff,
                gpu_seconds: gpu_secs,
                delta_gpu_seconds: delta,
                speedup_pct,
                status: CandidateStatus::RejectedCorrectness,
            });
            continue;
        }

        if matches!(splice_mode, CandidateSpliceMode::OntoCandBase) {
            cand_name_to_idx.insert(name.clone(), idx);
            let op_map = per_op_bucket_us.entry(cand.op.clone()).or_insert_with(|| {
                BTreeMap::from([("baseline".to_owned(), cand_base_bucket_us.clone())])
            });
            op_map.insert(name.clone(), meas.iter().map(|m| m.p50_us).collect());
        }
        splice_modes.push(Some(splice_mode));

        let status = if marginal_delta > baseline.noise_gpu_seconds {
            profitable_single.push((idx, marginal_delta));
            CandidateStatus::RejectedOnConfirm
        } else {
            CandidateStatus::RejectedNoGain
        };
        outcomes.push(CandidateBenchOutcome {
            name: name.clone(),
            correctness_ok: true,
            max_abs_diff: max_diff,
            gpu_seconds: gpu_secs,
            delta_gpu_seconds: delta,
            speedup_pct,
            status,
        });
    }

    Ok(OpScreenResult {
        outcomes,
        splice_modes,
        profitable_single,
        per_op_bucket_us,
        cand_name_to_idx,
        cand_base_bucket_us,
    })
}

fn resolve_op_candidate_splice(
    name: &str,
    cand: &OpCandidate,
    cand_base: &VerifiedStepGraph,
    base_verified: &VerifiedStepGraph,
    whole_graph_candidates: &[(String, VerifiedStepGraph)],
    whole_outcomes: &[CandidateBenchOutcome],
) -> Result<Option<(VerifiedStepGraph, CandidateSpliceMode)>, Diagnostic> {
    match apply_patch(cand_base.graph(), &cand.op, &cand.patch) {
        Ok(g) => Ok(Some((g, CandidateSpliceMode::OntoCandBase))),
        Err(cand_base_errs) => {
            if whole_graph_candidates.is_empty() {
                return Err(Diagnostic::verify(
                    format!("bench.candidate.{name}"),
                    "valid spliceable OpCandidate",
                    format!("{} errors", cand_base_errs.len()),
                    cand_base_errs.to_string(),
                ));
            }
            if cand_base != base_verified
                && let Ok(alt) = apply_patch(base_verified.graph(), &cand.op, &cand.patch)
            {
                return Ok(Some((alt.clone(), CandidateSpliceMode::Standalone(alt))));
            }
            for (w_idx, (_, rec_graph)) in whole_graph_candidates.iter().enumerate() {
                if let Ok(rec_spliced) = apply_patch(rec_graph.graph(), &cand.op, &cand.patch) {
                    let recipe_failed_safety = !whole_outcomes[w_idx].correctness_ok
                        || whole_outcomes[w_idx].status == CandidateStatus::RejectedGuard;
                    if recipe_failed_safety {
                        return Ok(None);
                    }
                    return Ok(Some((
                        rec_spliced.clone(),
                        CandidateSpliceMode::Standalone(rec_spliced),
                    )));
                }
            }
            Err(Diagnostic::verify(
                format!("bench.candidate.{name}"),
                "valid spliceable OpCandidate",
                format!("{} errors", cand_base_errs.len()),
                cand_base_errs.to_string(),
            ))
        }
    }
}

fn solve_op_when_proposals(
    workload: &WorkloadSpec,
    op_screen: &OpScreenResult,
    baseline: &BaselineCalibration,
    confirmed: &ConfirmedState,
    when_var_name: &str,
    when_var_max: u64,
    when_uses_seqs: bool,
) -> WhenProposalPlan {
    let mut intervals = Vec::new();
    let mut gaps = Vec::new();
    let mut tiled_proposals = Vec::new();

    if op_screen.per_op_bucket_us.is_empty() {
        let base_only =
            BTreeMap::from([("baseline".to_owned(), op_screen.cand_base_bucket_us.clone())]);
        let (iv, g) = solve_workload_when(
            workload,
            &base_only,
            baseline.noise_gpu_seconds * 1e6,
            when_var_name,
            when_var_max,
            when_uses_seqs,
        );
        intervals = iv;
        gaps = g;
    } else {
        for (op_name, op_map) in &op_screen.per_op_bucket_us {
            let (mut op_intervals, op_gaps) = solve_workload_when(
                workload,
                op_map,
                baseline.noise_gpu_seconds * 1e6,
                when_var_name,
                when_var_max,
                when_uses_seqs,
            );
            if gaps.is_empty() {
                gaps = op_gaps;
            }
            for iv in &mut op_intervals {
                iv.target_op = Some(op_name.clone());
            }
            let has_candidate_winner = op_intervals.iter().any(|iv| iv.winner != "baseline");
            if op_intervals.len() >= 2 && has_candidate_winner {
                let tiled_cost_secs: f64 = op_intervals
                    .iter()
                    .map(|iv| iv.weighted_cost_us)
                    .sum::<f64>()
                    * 1e-6;
                let expected_delta = confirmed.gpu_seconds - tiled_cost_secs;
                if expected_delta > baseline.noise_gpu_seconds {
                    tiled_proposals.push((op_name.clone(), expected_delta, op_intervals.clone()));
                }
            }
            intervals.extend(op_intervals);
        }
    }

    WhenProposalPlan {
        intervals,
        gaps,
        tiled_proposals,
    }
}

#[allow(clippy::too_many_arguments)]
fn confirm_op_proposals<S: BenchSide>(
    side: &mut S,
    workload: &WorkloadSpec,
    baseline: &BaselineCalibration,
    candidates: &[(String, OpCandidate)],
    when_var_name: &str,
    tiled_proposals: Vec<(String, f64, Vec<SolvedWhenInterval>)>,
    op_screen: &mut OpScreenResult,
    whole_outcomes: &mut [CandidateBenchOutcome],
    confirmed: &mut ConfirmedState,
    worst_failed_guard: &mut Option<GuardCheckSummary>,
    config: &BenchConfig,
) -> Result<(), Diagnostic> {
    enum ConfirmProposal {
        TiledOp {
            op_name: String,
            intervals: Vec<SolvedWhenInterval>,
        },
        SingleCandidate {
            cand_idx: usize,
        },
    }

    let mut proposals: Vec<(f64, ConfirmProposal)> = Vec::new();
    for (op_name, delta, intervals) in tiled_proposals {
        proposals.push((delta, ConfirmProposal::TiledOp { op_name, intervals }));
    }
    for &(cand_idx, delta) in &op_screen.profitable_single {
        proposals.push((delta, ConfirmProposal::SingleCandidate { cand_idx }));
    }
    proposals.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut tiled_accepted_ops: BTreeSet<String> = BTreeSet::new();

    for (_, proposal) in proposals {
        match proposal {
            ConfirmProposal::TiledOp { op_name, intervals } => {
                if tiled_accepted_ops.contains(&op_name) {
                    continue;
                }
                let Some((trial_graph, contributing_indices)) = build_tiled_trial_graph(
                    confirmed.graph.graph(),
                    &op_name,
                    when_var_name,
                    &intervals,
                    &op_screen.cand_name_to_idx,
                    candidates,
                ) else {
                    continue;
                };
                side.load_graph(&trial_graph)?;
                let trial_meas = side.measure_workload(&workload.buckets)?;
                let (ok, confirm_diff) = check_bucket_correctness(
                    &baseline.run_a,
                    &trial_meas,
                    config.correctness_max_abs,
                );
                let trial_secs = weighted_gpu_seconds(&workload.buckets, &trial_meas);

                if !ok {
                    for cidx in contributing_indices {
                        op_screen.outcomes[cidx].correctness_ok = false;
                        op_screen.outcomes[cidx].max_abs_diff =
                            op_screen.outcomes[cidx].max_abs_diff.max(confirm_diff);
                        op_screen.outcomes[cidx].status = CandidateStatus::RejectedCorrectness;
                    }
                } else if (confirmed.gpu_seconds - trial_secs) > baseline.noise_gpu_seconds {
                    let trial_guard = side.measure_guard_shapes(&baseline.guard_shapes)?;
                    let guard_res = evaluate_guard(
                        &baseline.guard_shapes,
                        &baseline.guard_meas,
                        &trial_guard,
                        config.guard_max_regression_ratio,
                        config.correctness_max_abs,
                    );
                    if guard_res.passed {
                        confirmed.graph = trial_graph;
                        confirmed.gpu_seconds = trial_secs;
                        confirmed.meas = trial_meas;
                        tiled_accepted_ops.insert(op_name);
                        for cidx in contributing_indices {
                            op_screen.outcomes[cidx].status = CandidateStatus::Accepted;
                        }
                    } else {
                        let guard_math_ok = guard_res.max_abs_diff.is_finite()
                            && guard_res.max_abs_diff <= config.correctness_max_abs;
                        let guard_diff = guard_res.max_abs_diff;
                        update_worst_failed_guard(
                            worst_failed_guard,
                            guard_res,
                            config.correctness_max_abs,
                        );
                        for cidx in contributing_indices {
                            if op_screen.outcomes[cidx].status != CandidateStatus::Accepted {
                                op_screen.outcomes[cidx].correctness_ok =
                                    op_screen.outcomes[cidx].correctness_ok && guard_math_ok;
                                op_screen.outcomes[cidx].max_abs_diff =
                                    op_screen.outcomes[cidx].max_abs_diff.max(guard_diff);
                                op_screen.outcomes[cidx].status = CandidateStatus::RejectedGuard;
                            }
                        }
                    }
                }
            }
            ConfirmProposal::SingleCandidate { cand_idx } => {
                if op_screen.outcomes[cand_idx].status == CandidateStatus::Accepted {
                    continue;
                }
                let (_, ref cand) = candidates[cand_idx];
                let (trial_graph, replaces_confirmed_base) = match &op_screen.splice_modes[cand_idx]
                {
                    Some(CandidateSpliceMode::OntoCandBase) => {
                        if tiled_accepted_ops.contains(&cand.op) {
                            continue;
                        }
                        let Ok(g) = apply_patch(confirmed.graph.graph(), &cand.op, &cand.patch)
                        else {
                            op_screen.outcomes[cand_idx].status =
                                CandidateStatus::RejectedOnConfirm;
                            continue;
                        };
                        (g, false)
                    }
                    Some(CandidateSpliceMode::Standalone(standalone)) => (standalone.clone(), true),
                    None => continue,
                };
                side.load_graph(&trial_graph)?;
                let trial_meas = side.measure_workload(&workload.buckets)?;
                let (ok, confirm_diff) = check_bucket_correctness(
                    &baseline.run_a,
                    &trial_meas,
                    config.correctness_max_abs,
                );
                let trial_secs = weighted_gpu_seconds(&workload.buckets, &trial_meas);
                op_screen.outcomes[cand_idx].max_abs_diff =
                    op_screen.outcomes[cand_idx].max_abs_diff.max(confirm_diff);

                if !ok {
                    op_screen.outcomes[cand_idx].correctness_ok = false;
                    op_screen.outcomes[cand_idx].status = CandidateStatus::RejectedCorrectness;
                } else if (confirmed.gpu_seconds - trial_secs) > baseline.noise_gpu_seconds {
                    let trial_guard = side.measure_guard_shapes(&baseline.guard_shapes)?;
                    let guard_res = evaluate_guard(
                        &baseline.guard_shapes,
                        &baseline.guard_meas,
                        &trial_guard,
                        config.guard_max_regression_ratio,
                        config.correctness_max_abs,
                    );
                    if guard_res.passed {
                        if replaces_confirmed_base {
                            if let Some(w_idx) = confirmed.whole_idx.take()
                                && whole_outcomes[w_idx].status == CandidateStatus::Accepted
                            {
                                whole_outcomes[w_idx].status = CandidateStatus::RejectedOnConfirm;
                            }
                            for prev in &mut op_screen.outcomes {
                                if prev.status == CandidateStatus::Accepted {
                                    prev.status = CandidateStatus::RejectedOnConfirm;
                                }
                            }
                        }
                        confirmed.graph = trial_graph;
                        confirmed.gpu_seconds = trial_secs;
                        confirmed.meas = trial_meas;
                        op_screen.outcomes[cand_idx].status = CandidateStatus::Accepted;
                    } else {
                        let guard_math_ok = guard_res.max_abs_diff.is_finite()
                            && guard_res.max_abs_diff <= config.correctness_max_abs;
                        op_screen.outcomes[cand_idx].correctness_ok =
                            op_screen.outcomes[cand_idx].correctness_ok && guard_math_ok;
                        op_screen.outcomes[cand_idx].max_abs_diff = op_screen.outcomes[cand_idx]
                            .max_abs_diff
                            .max(guard_res.max_abs_diff);
                        op_screen.outcomes[cand_idx].status = CandidateStatus::RejectedGuard;
                        update_worst_failed_guard(
                            worst_failed_guard,
                            guard_res,
                            config.correctness_max_abs,
                        );
                    }
                } else {
                    op_screen.outcomes[cand_idx].status = CandidateStatus::RejectedOnConfirm;
                }
            }
        }
    }

    Ok(())
}

fn build_tiled_trial_graph(
    graph: &StepGraph,
    op_name: &str,
    when_var_name: &str,
    intervals: &[SolvedWhenInterval],
    cand_name_to_idx: &BTreeMap<String, usize>,
    candidates: &[(String, OpCandidate)],
) -> Option<(VerifiedStepGraph, Vec<usize>)> {
    let dim_param = find_op_dim_param_for_var(graph, op_name, when_var_name)?;
    let mut tiles: Vec<(u64, u64, OpPatch)> = Vec::with_capacity(intervals.len());
    let mut contributing_indices: Vec<usize> = Vec::new();
    for iv in intervals {
        if iv.winner == "baseline" {
            let base_p = baseline_patch_for_op(graph, op_name)?;
            tiles.push((iv.min, iv.max, base_p));
        } else if let Some(&cidx) = cand_name_to_idx.get(&iv.winner) {
            contributing_indices.push(cidx);
            tiles.push((iv.min, iv.max, candidates[cidx].1.patch.clone()));
        } else {
            return None;
        }
    }
    let trial_graph = tile_op(graph, op_name, &dim_param, &tiles).ok()?;
    Some((trial_graph, contributing_indices))
}

fn finalize_guard<S: BenchSide>(
    side: &mut S,
    baseline: &BaselineCalibration,
    confirmed_graph: &VerifiedStepGraph,
    worst_failed_guard: Option<GuardCheckSummary>,
    config: &BenchConfig,
) -> Result<GuardCheckSummary, Diagnostic> {
    if *confirmed_graph == baseline.graph
        && let Some(failed) = worst_failed_guard
    {
        return Ok(failed);
    }
    side.load_graph(confirmed_graph)?;
    let final_guard_meas = side.measure_guard_shapes(&baseline.guard_shapes)?;
    Ok(evaluate_guard(
        &baseline.guard_shapes,
        &baseline.guard_meas,
        &final_guard_meas,
        config.guard_max_regression_ratio,
        config.correctness_max_abs,
    ))
}

fn build_latency_table<S: BenchSide>(
    side: &S,
    workload: &WorkloadSpec,
    confirmed_meas: &[BucketMeasurement],
) -> BenchLatencyTable {
    BenchLatencyTable {
        target_sm: side.target_sm(),
        profile_name: side.profile_name(),
        entries: workload
            .buckets
            .iter()
            .zip(confirmed_meas)
            .map(|(b, m)| {
                let (batch_seqs, query_tokens, context_tokens) =
                    m.actual_shape
                        .unwrap_or((b.batch_seqs, b.query_tokens, b.context_tokens));
                BenchLatencyEntry {
                    program: b.program.clone(),
                    is_single_token_step: b.is_single_token_step,
                    batch_seqs,
                    query_tokens,
                    context_tokens,
                    p50_us: m.p50_us,
                }
            })
            .collect(),
    }
}

fn pct_speedup(baseline_secs: f64, cand_secs: f64) -> f64 {
    if baseline_secs > 0.0 {
        (baseline_secs - cand_secs) * 100.0 / baseline_secs
    } else {
        0.0
    }
}

/// Computes weighted total GPU seconds (`sum_i weight_i * p50_us_i / 1e6`).
#[must_use]
pub fn weighted_gpu_seconds(buckets: &[WorkloadBucket], meas: &[BucketMeasurement]) -> f64 {
    buckets
        .iter()
        .zip(meas)
        .map(|(b, m)| (b.weight as f64) * m.p50_us * 1e-6)
        .sum()
}

fn build_guard_shapes(
    max_seqs: usize,
    max_tokens: usize,
    max_ctx: usize,
) -> Vec<(usize, usize, usize)> {
    let s_max = max_seqs.max(1);
    let t_max = max_tokens.max(1);
    let c_tail = max_ctx.clamp(1, 64);
    let mut shapes = vec![(1, 1, c_tail.min(max_ctx.max(1)))];
    let mid_s = (s_max / 2).max(1).min(t_max);
    if mid_s > 1 {
        shapes.push((mid_s, mid_s, c_tail.min(max_ctx.max(1))));
    }
    let tail_s = s_max.min(t_max);
    if tail_s > 1 && !shapes.iter().any(|s| s.0 == tail_s && s.1 == tail_s) {
        shapes.push((tail_s, tail_s, c_tail.min(max_ctx.max(1))));
    }
    if t_max > 1 {
        shapes.push((1, t_max, t_max.min(max_ctx.max(t_max))));
    }
    shapes
}

fn check_bucket_correctness(
    base: &[BucketMeasurement],
    cand: &[BucketMeasurement],
    max_abs_tol: f32,
) -> (bool, f32) {
    if base.len() != cand.len() {
        return (false, f32::INFINITY);
    }
    let mut worst = 0.0f32;
    for (b, c) in base.iter().zip(cand) {
        if b.output_logits.len() != c.output_logits.len() {
            return (false, f32::INFINITY);
        }
        for (&bv, &cv) in b.output_logits.iter().zip(&c.output_logits) {
            if !bv.is_finite() || !cv.is_finite() {
                return (false, f32::INFINITY);
            }
            let diff = (bv - cv).abs();
            if diff > worst {
                worst = diff;
            }
        }
    }
    (worst <= max_abs_tol, worst)
}

fn update_worst_failed_guard(
    slot: &mut Option<GuardCheckSummary>,
    failed: GuardCheckSummary,
    max_abs_tol: f32,
) {
    let replace = match slot {
        None => true,
        Some(prev) => {
            let prev_math_fail = !prev.max_abs_diff.is_finite() || prev.max_abs_diff > max_abs_tol;
            let next_math_fail =
                !failed.max_abs_diff.is_finite() || failed.max_abs_diff > max_abs_tol;
            match (next_math_fail, prev_math_fail) {
                (true, false) => true,
                (false, true) => false,
                (true, true) => failed.max_abs_diff.total_cmp(&prev.max_abs_diff).is_gt(),
                (false, false) => failed
                    .worst_regression_ratio
                    .total_cmp(&prev.worst_regression_ratio)
                    .is_gt(),
            }
        }
    };
    if replace {
        *slot = Some(failed);
    }
}

fn evaluate_guard(
    shapes: &[(usize, usize, usize)],
    base: &[GuardMeasurement],
    cand: &[GuardMeasurement],
    max_ratio: f64,
    max_abs_tol: f32,
) -> GuardCheckSummary {
    if base.len() != shapes.len() || cand.len() != shapes.len() {
        return GuardCheckSummary {
            passed: false,
            shapes_checked: shapes.len(),
            worst_regression_ratio: f64::INFINITY,
            max_abs_diff: f32::INFINITY,
            failing_shape: shapes.first().copied(),
        };
    }
    let mut worst_ratio = 0.0f64;
    let mut worst_diff = 0.0f32;
    let mut failing_shape = None;
    let mut passed = true;

    for ((&shape, b), c) in shapes.iter().zip(base).zip(cand) {
        if b.output_logits.len() != c.output_logits.len() {
            passed = false;
            worst_diff = f32::INFINITY;
            failing_shape = Some(shape);
            break;
        }
        for (&bv, &cv) in b.output_logits.iter().zip(&c.output_logits) {
            if !bv.is_finite() || !cv.is_finite() {
                passed = false;
                worst_diff = f32::INFINITY;
                failing_shape = Some(shape);
                break;
            }
            worst_diff = worst_diff.max((bv - cv).abs());
        }
        if worst_diff > max_abs_tol {
            passed = false;
            failing_shape = Some(shape);
            break;
        }
        let ratio = if b.p50_us > 1e-6 {
            c.p50_us / b.p50_us
        } else {
            1.0
        };
        if ratio > worst_ratio {
            worst_ratio = ratio;
        }
        if ratio > max_ratio {
            passed = false;
            failing_shape = Some(shape);
        }
    }

    GuardCheckSummary {
        passed,
        shapes_checked: shapes.len(),
        worst_regression_ratio: worst_ratio,
        max_abs_diff: worst_diff,
        failing_shape,
    }
}

fn resolve_when_var(
    graph: &StepGraph,
    config: &BenchConfig,
    max_seqs: usize,
    max_tokens: usize,
) -> (String, u64, bool) {
    let graph = graph_ir(graph);
    let var_name = config
        .when_var
        .clone()
        .or_else(|| graph.vars.first().map(|v| v.name.clone()))
        .unwrap_or_else(|| "x".to_owned());
    let uses_seqs = config.when_var_is_seqs;
    let default_bound = if uses_seqs {
        u64::try_from(max_seqs).unwrap_or(u64::MAX)
    } else {
        u64::try_from(max_tokens).unwrap_or(u64::MAX)
    };
    let var_max = config
        .when_var_max
        .or_else(|| {
            graph
                .var_id(&var_name)
                .and_then(|id| graph.var(id))
                .map(|v| v.max)
        })
        .unwrap_or(default_bound)
        .max(1);
    (var_name, var_max, uses_seqs)
}

fn find_op_dim_param_for_var(graph: &StepGraph, op_name: &str, var_name: &str) -> Option<String> {
    let graph = graph_ir(graph);
    let op_id = graph.op_id(op_name)?;
    let op_decl = graph.op(op_id)?;
    if let Some(var_id) = graph.var_id(var_name) {
        for prog in &graph.programs {
            if !matches!(prog.kind, ProgramKind::Step { .. }) {
                continue;
            }
            for call in &prog.calls {
                if call.op != op_id {
                    continue;
                }
                for (param, arg) in op_decl.params.iter().zip(&call.args) {
                    if matches!(param.kind, ParamKind::Dim)
                        && matches!(arg, CallArg::Dim(DimExpr::Var(v)) if *v == var_id)
                    {
                        return Some(param.name.clone());
                    }
                }
            }
        }
    }
    op_decl
        .params
        .iter()
        .find(|p| matches!(p.kind, ParamKind::Dim) && p.name == var_name)
        .map(|p| p.name.clone())
}

fn solve_workload_when(
    workload: &WorkloadSpec,
    per_cand_bucket_us: &BTreeMap<String, Vec<f64>>,
    noise_budget_us: f64,
    var_name: &str,
    var_max: u64,
    uses_seqs: bool,
) -> (Vec<SolvedWhenInterval>, Vec<ShapeGapWarning>) {
    let mut point_map: BTreeMap<u64, BTreeMap<String, f64>> = BTreeMap::new();
    for (b_idx, bucket) in workload.buckets.iter().enumerate() {
        let raw_x = if uses_seqs {
            u64::try_from(bucket.batch_seqs).unwrap_or(u64::MAX)
        } else {
            u64::try_from(bucket.query_tokens).unwrap_or(u64::MAX)
        };
        let x = raw_x.clamp(1, var_max);
        let entry = point_map.entry(x).or_default();
        for (lbl, us_vec) in per_cand_bucket_us {
            if let Some(&us) = us_vec.get(b_idx) {
                *entry.entry(lbl.clone()).or_insert(0.0) += (bucket.weight as f64) * us;
            }
        }
    }

    let sample_points: Vec<u64> = point_map.keys().copied().collect();
    let mut cand_costs: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for lbl in per_cand_bucket_us.keys() {
        let vec: Vec<f64> = sample_points
            .iter()
            .map(|x| point_map[x].get(lbl).copied().unwrap_or(f64::INFINITY))
            .collect();
        cand_costs.insert(lbl.clone(), vec);
    }

    solve_minimal_when_intervals(
        var_name,
        var_max,
        &sample_points,
        &cand_costs,
        noise_budget_us,
    )
}

/// Computes the deterministic median (p50) of a non-empty `f64` slice.
#[must_use]
pub fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n.is_multiple_of(2) {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    } else {
        sorted[n / 2]
    }
}
