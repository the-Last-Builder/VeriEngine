//! Pure-CPU in-situ benchmarking core: baseline noise self-calibration, correctness disqualification,
//! exact DP minimal `when`-interval solver, >2× shape `gap` warnings, greedy whole-graph `confirm`,
//! full-range tail `guard`, and [`BenchLatencyTable`] export.
//!
//! All optimization and verdict math runs deterministically on CPU over the abstract [`BenchSide`]
//! interface so full end-to-end tests execute without a GPU using synthetic sides.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use makos_contract::{BenchLatencyEntry, BenchLatencyTable};
use makos_step::{
    Candidate, CandidateTarget, ProgramKind, StepGraph, VerifiedStepGraph,
    baseline_candidate_for_op, splice_and_verify, tile_and_verify,
};

use crate::error::VerifyError;
use crate::profile_analysis::{
    ProfileAnalysisReport, ProfileKernelEvent, analyze_profile_segments,
};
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

/// Abstract benchmark execution side implemented by GPU drivers in `makos-cli` and synthetic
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
    fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), VerifyError>;

    /// Measures all `buckets` on the currently active graph (with independent prefixes, 8×L2 flush,
    /// and CUPTI kernel timing on real GPU sides).
    fn measure_workload(
        &mut self,
        buckets: &[WorkloadBucket],
    ) -> Result<Vec<BucketMeasurement>, VerifyError>;

    /// Measures representative boundary shapes spanning the full allowed batch range (`guard`).
    fn measure_guard_shapes(
        &mut self,
        shapes: &[(usize, usize, usize)],
    ) -> Result<Vec<GuardMeasurement>, VerifyError>;
}

/// Configuration controlling noise tolerances, correctness bounds, and tail guard checks.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchConfig {
    /// Maximum allowed elementwise `max_abs` difference from baseline logits before disqualifying
    /// a candidate (default `1e-2`; cross-precision checks should use `e2e-logits`).
    pub correctness_max_abs: f32,
    /// Minimum relative noise floor (`0.005` = 0.5%) preventing meaningless noise-level splits.
    pub min_relative_noise: f64,
    /// Maximum tolerated latency ratio on full-range tail `guard` shapes (`1.10` = +10% regression cap).
    pub guard_max_regression_ratio: f64,
    /// Shape variable name used for `when`-interval solving (e.g., `"tokens"` or `"seqs"`).
    pub when_var: Option<String>,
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
            when_var_max: None,
        }
    }
}

/// One contiguous inclusive `when` shape tile produced by [`solve_minimal_when_intervals`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolvedWhenInterval {
    /// Target op name when solved for a specific `CandidateTarget::Op` group (`None` in standalone DP calls).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_op: Option<String>,
    pub var: String,
    pub min: u64,
    pub max: u64,
    /// Chosen label (`"baseline"` or candidate name).
    pub winner: String,
    pub weighted_cost_us: f64,
}

/// Warning emitted when adjacent sampled shape points jump by more than 2× (unsampled gap).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShapeGapWarning {
    pub var: String,
    pub low: u64,
    pub high: u64,
    pub ratio: f64,
}

/// Exact DP solver finding the **minimum number of contiguous `when` intervals** covering
/// `1..=var_max` whose total weighted cost stays within `noise_budget_us` of the unconstrained
/// pointwise optimum.
///
/// `sample_points` must be strictly ascending (`x_0 < x_1 < ... < x_{m-1}`), and `candidate_costs`
/// maps each label (including `"baseline"`) to its weighted cost vector of length `m`.
pub fn solve_minimal_when_intervals(
    var: &str,
    var_max: u64,
    sample_points: &[u64],
    candidate_costs: &BTreeMap<String, Vec<f64>>,
    noise_budget_us: f64,
) -> (Vec<SolvedWhenInterval>, Vec<ShapeGapWarning>) {
    let m = sample_points.len();
    if m == 0 || candidate_costs.is_empty() || var_max == 0 {
        return (Vec::new(), Vec::new());
    }

    // 1. Detect >2x shape gaps across sampled points and domain boundaries.
    let mut gaps = Vec::new();
    if sample_points[0] > 2 {
        gaps.push(ShapeGapWarning {
            var: var.to_owned(),
            low: 1,
            high: sample_points[0],
            ratio: sample_points[0] as f64,
        });
    }
    for pair in sample_points.windows(2) {
        if pair[0] > 0 && pair[1] > pair[0].saturating_mul(2) {
            gaps.push(ShapeGapWarning {
                var: var.to_owned(),
                low: pair[0],
                high: pair[1],
                ratio: (pair[1] as f64) / (pair[0] as f64),
            });
        }
    }
    if let Some(&last) = sample_points.last()
        && last > 0
        && var_max > last.saturating_mul(2)
    {
        gaps.push(ShapeGapWarning {
            var: var.to_owned(),
            low: last,
            high: var_max,
            ratio: (var_max as f64) / (last as f64),
        });
    }

    // Deterministic candidate list ("baseline" first so ties prefer baseline without churning).
    let mut labels: Vec<String> = candidate_costs.keys().cloned().collect();
    labels.sort_by(|a, b| match (a == "baseline", b == "baseline") {
        (true, false) => std::cmp::Ordering::Less,
        (false, true) => std::cmp::Ordering::Greater,
        _ => a.cmp(b),
    });

    // 2. Pointwise optimal cost at each sampled point.
    let mut best_point = vec![f64::INFINITY; m];
    for (i, slot) in best_point.iter_mut().enumerate() {
        for lbl in &labels {
            if let Some(costs) = candidate_costs.get(lbl)
                && i < costs.len()
            {
                *slot = (*slot).min(costs[i]);
            }
        }
    }

    // 3. Precompute best candidate & minimum regret for every contiguous segment [l..=r].
    let mut seg_regret = vec![vec![f64::INFINITY; m]; m];
    let mut seg_cost = vec![vec![0.0f64; m]; m];
    let mut seg_winner = vec![vec![0usize; m]; m];
    for l in 0..m {
        for r in l..m {
            let mut best_r = f64::INFINITY;
            let mut best_c = 0.0f64;
            let mut best_idx = 0usize;
            for (c_idx, lbl) in labels.iter().enumerate() {
                let costs = &candidate_costs[lbl];
                let mut total_c = 0.0f64;
                let mut regret = 0.0f64;
                for i in l..=r {
                    total_c += costs[i];
                    regret += (costs[i] - best_point[i]).max(0.0);
                }
                if regret + 1e-12 < best_r {
                    best_r = regret;
                    best_c = total_c;
                    best_idx = c_idx;
                }
            }
            seg_regret[l][r] = best_r;
            seg_cost[l][r] = best_c;
            seg_winner[l][r] = best_idx;
        }
    }

    // 4. Exact DP over `k` segments (k = 1..=m): pick smallest `k` achieving regret <= noise_budget_us.
    let mut dp = vec![vec![f64::INFINITY; m + 1]; m + 1];
    let mut split = vec![vec![0usize; m + 1]; m + 1];
    dp[0][0] = 0.0;

    let mut chosen_k = m;
    for k in 1..=m {
        for i in k..=m {
            for j in (k - 1)..i {
                let cand_val = dp[k - 1][j] + seg_regret[j][i - 1];
                if cand_val + 1e-12 < dp[k][i] {
                    dp[k][i] = cand_val;
                    split[k][i] = j;
                }
            }
        }
        if dp[k][m] <= noise_budget_us + 1e-9 {
            chosen_k = k;
            break;
        }
    }

    // Backtrack segment index ranges.
    let mut raw_segs: Vec<(usize, usize, usize)> = Vec::with_capacity(chosen_k);
    let mut cur_i = m;
    for k in (1..=chosen_k).rev() {
        let prev_j = split[k][cur_i];
        raw_segs.push((prev_j, cur_i - 1, seg_winner[prev_j][cur_i - 1]));
        cur_i = prev_j;
    }
    raw_segs.reverse();

    // Merge adjacent segments that happen to pick the same winner.
    let mut merged: Vec<(usize, usize, usize)> = Vec::new();
    for seg in raw_segs {
        if let Some(last) = merged.last_mut()
            && last.2 == seg.2
        {
            last.1 = seg.1;
        } else {
            merged.push(seg);
        }
    }

    // Map discrete sample segments to contiguous inclusive `WhenRange`s strictly covering `1..=var_max`.
    let mut intervals = Vec::with_capacity(merged.len());
    let mut cur_min = 1u64;
    for (idx, &(l, r, winner_idx)) in merged.iter().enumerate() {
        if cur_min > var_max {
            break;
        }
        let is_last = idx + 1 == merged.len();
        let remaining_after = (merged.len() - 1 - idx) as u64;
        let max_bound = if is_last {
            var_max
        } else {
            let right_pt = sample_points[r];
            let next_pt = sample_points[r + 1];
            let mid = right_pt.saturating_add(next_pt) / 2;
            let upper = var_max.saturating_sub(remaining_after).max(cur_min);
            mid.max(cur_min).min(upper)
        };
        let winner_label = &labels[winner_idx];
        let winner_cost = candidate_costs
            .get(winner_label)
            .map_or(seg_cost[l][r], |costs| costs[l..=r].iter().sum());
        intervals.push(SolvedWhenInterval {
            target_op: None,
            var: var.to_owned(),
            min: cur_min,
            max: max_bound,
            winner: winner_label.clone(),
            weighted_cost_us: winner_cost,
        });
        cur_min = max_bound.saturating_add(1);
    }
    if let Some(last) = intervals.last_mut() {
        last.max = var_max;
    }

    (intervals, gaps)
}

/// Evaluation outcome of one candidate during individual screening and greedy whole-graph `confirm`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateBenchOutcome {
    pub name: String,
    pub correctness_ok: bool,
    pub max_abs_diff: f32,
    pub gpu_seconds: f64,
    pub delta_gpu_seconds: f64,
    pub speedup_pct: f64,
    /// `"accepted"`, `"rejected_correctness"`, `"rejected_no_gain"`, `"rejected_on_confirm"`, or `"rejected_guard"`.
    pub status: String,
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
    pub profile_analysis: ProfileAnalysisReport,
}

/// Runs the full in-situ benchmark protocol over `side`:
/// 1. Two baseline passes to self-calibrate measurement noise (`baseline_noise_gpu_seconds`);
/// 2. Individual candidate screening with correctness disqualification;
/// 3. Exact DP minimal `when`-interval solve + >2× `gap` warnings;
/// 4. Greedy descending-savings whole-graph `confirm` with automatic rollback on non-linear regression;
/// 5. Full-range tail `guard` verification across declared batch bounds;
/// 6. Exports GPU-calibrated [`BenchLatencyTable`] + CUPTI [`ProfileAnalysisReport`].
pub fn run_bench_suite<S: BenchSide>(
    side: &mut S,
    workload: &WorkloadSpec,
    candidates: &[(String, Candidate)],
    config: &BenchConfig,
) -> Result<(BenchSuiteReport, VerifiedStepGraph), VerifyError> {
    run_bench_suite_with_graphs(side, workload, &[], candidates, config)
}

/// Runs the full in-situ benchmark protocol over `side`, evaluating optional whole-graph
/// candidates (such as compiled `StepRecipe` graphs) **against `side.base_graph()` as the
/// baseline** before screening and composing any op-level `candidates` on top of the confirmed
/// graph (still validating numerical correctness and full-range tail `guard` against the true
/// `base_graph()` baseline).
pub fn run_bench_suite_with_graphs<S: BenchSide>(
    side: &mut S,
    workload: &WorkloadSpec,
    whole_graph_candidates: &[(String, VerifiedStepGraph)],
    candidates: &[(String, Candidate)],
    config: &BenchConfig,
) -> Result<(BenchSuiteReport, VerifiedStepGraph), VerifyError> {
    if workload.buckets.is_empty() {
        return Err(VerifyError::caller_api(
            "bench.workload",
            "at least 1 workload bucket",
            "0 buckets",
            "cannot run bench on an empty workload",
        ));
    }

    let base_verified = side.base_graph().clone();
    side.load_graph(&base_verified)?;

    // 1. Baseline noise self-calibration (2 independent passes).
    let base_run_a = side.measure_workload(&workload.buckets)?;
    let base_run_b = side.measure_workload(&workload.buckets)?;
    let base_secs_a = weighted_gpu_seconds(&workload.buckets, &base_run_a);
    let base_secs_b = weighted_gpu_seconds(&workload.buckets, &base_run_b);
    let baseline_gpu_seconds = 0.5 * (base_secs_a + base_secs_b);
    let raw_noise = (base_secs_a - base_secs_b).abs();
    let baseline_noise_gpu_seconds =
        raw_noise.max(baseline_gpu_seconds * config.min_relative_noise);

    let (max_seqs, max_tokens, max_ctx) = side.model_bounds();
    let guard_shapes = build_guard_shapes(max_seqs, max_tokens, max_ctx);
    let base_guard = side.measure_guard_shapes(&guard_shapes)?;

    let baseline_bucket_us: Vec<f64> = base_run_a
        .iter()
        .zip(&base_run_b)
        .map(|(a, b)| 0.5 * (a.p50_us + b.p50_us))
        .collect();

    let mut confirmed_graph = base_verified.clone();
    let mut confirmed_gpu_seconds = baseline_gpu_seconds;
    let mut confirmed_meas = base_run_a.clone();

    // 2a. Whole-graph / recipe candidate screening and greedy whole-graph `confirm` against the
    //     true `base_verified` baseline.
    let mut worst_failed_guard: Option<GuardCheckSummary> = None;
    let mut whole_outcomes: Vec<CandidateBenchOutcome> =
        Vec::with_capacity(whole_graph_candidates.len());
    let mut profitable_whole: Vec<(usize, f64)> = Vec::new();

    for (idx, (name, graph)) in whole_graph_candidates.iter().enumerate() {
        side.load_graph(graph)?;
        let meas = side.measure_workload(&workload.buckets)?;
        let (ok, max_diff) =
            check_bucket_correctness(&base_run_a, &meas, config.correctness_max_abs);
        let gpu_secs = weighted_gpu_seconds(&workload.buckets, &meas);
        let delta = baseline_gpu_seconds - gpu_secs;
        let speedup_pct = if baseline_gpu_seconds > 0.0 {
            delta * 100.0 / baseline_gpu_seconds
        } else {
            0.0
        };

        if !ok {
            whole_outcomes.push(CandidateBenchOutcome {
                name: name.clone(),
                correctness_ok: false,
                max_abs_diff: max_diff,
                gpu_seconds: gpu_secs,
                delta_gpu_seconds: delta,
                speedup_pct,
                status: "rejected_correctness".to_owned(),
            });
            continue;
        }

        // Always verify tail `guard` against the true baseline for whole-graph candidates so tail
        // regressions or tail numerical corruption are never masked by neutral workload deltas.
        let trial_guard = side.measure_guard_shapes(&guard_shapes)?;
        let guard_res = evaluate_guard(
            &guard_shapes,
            &base_guard,
            &trial_guard,
            config.guard_max_regression_ratio,
            config.correctness_max_abs,
        );
        let combined_diff = max_diff.max(guard_res.max_abs_diff);
        let guard_math_ok = guard_res.max_abs_diff.is_finite()
            && guard_res.max_abs_diff <= config.correctness_max_abs;

        if !guard_res.passed {
            update_worst_failed_guard(
                &mut worst_failed_guard,
                guard_res,
                config.correctness_max_abs,
            );
            whole_outcomes.push(CandidateBenchOutcome {
                name: name.clone(),
                correctness_ok: guard_math_ok,
                max_abs_diff: combined_diff,
                gpu_seconds: gpu_secs,
                delta_gpu_seconds: delta,
                speedup_pct,
                status: "rejected_guard".to_owned(),
            });
            continue;
        }

        if delta > baseline_noise_gpu_seconds {
            whole_outcomes.push(CandidateBenchOutcome {
                name: name.clone(),
                correctness_ok: true,
                max_abs_diff: combined_diff,
                gpu_seconds: gpu_secs,
                delta_gpu_seconds: delta,
                speedup_pct,
                status: "pending_confirm".to_owned(),
            });
            profitable_whole.push((idx, delta));
        } else {
            whole_outcomes.push(CandidateBenchOutcome {
                name: name.clone(),
                correctness_ok: true,
                max_abs_diff: combined_diff,
                gpu_seconds: gpu_secs,
                delta_gpu_seconds: delta,
                speedup_pct,
                status: "rejected_no_gain".to_owned(),
            });
        }
    }

    // Independent descending-savings whole-graph `confirm` pass so transient screening spikes are
    // rejected and rolled back (falling through to the next profitable whole-graph candidate).
    profitable_whole.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut confirmed_whole_idx: Option<usize> = None;
    for (w_idx, _) in profitable_whole {
        if confirmed_whole_idx.is_some() {
            whole_outcomes[w_idx].status = "rejected_on_confirm".to_owned();
            continue;
        }
        let (_, ref trial_graph) = whole_graph_candidates[w_idx];
        side.load_graph(trial_graph)?;
        let confirm_meas = side.measure_workload(&workload.buckets)?;
        let (ok, confirm_diff) =
            check_bucket_correctness(&base_run_a, &confirm_meas, config.correctness_max_abs);
        let confirm_secs = weighted_gpu_seconds(&workload.buckets, &confirm_meas);
        let confirm_delta = baseline_gpu_seconds - confirm_secs;
        let confirm_speedup = if baseline_gpu_seconds > 0.0 {
            confirm_delta * 100.0 / baseline_gpu_seconds
        } else {
            0.0
        };
        whole_outcomes[w_idx].max_abs_diff = whole_outcomes[w_idx].max_abs_diff.max(confirm_diff);

        if !ok {
            whole_outcomes[w_idx].correctness_ok = false;
            whole_outcomes[w_idx].gpu_seconds = confirm_secs;
            whole_outcomes[w_idx].delta_gpu_seconds = confirm_delta;
            whole_outcomes[w_idx].speedup_pct = confirm_speedup;
            whole_outcomes[w_idx].status = "rejected_correctness".to_owned();
            continue;
        }

        if (confirmed_gpu_seconds - confirm_secs) > baseline_noise_gpu_seconds {
            let confirm_guard_meas = side.measure_guard_shapes(&guard_shapes)?;
            let confirm_guard = evaluate_guard(
                &guard_shapes,
                &base_guard,
                &confirm_guard_meas,
                config.guard_max_regression_ratio,
                config.correctness_max_abs,
            );
            let guard_math_ok = confirm_guard.max_abs_diff.is_finite()
                && confirm_guard.max_abs_diff <= config.correctness_max_abs;
            whole_outcomes[w_idx].max_abs_diff = whole_outcomes[w_idx]
                .max_abs_diff
                .max(confirm_guard.max_abs_diff);

            if confirm_guard.passed {
                confirmed_graph = trial_graph.clone();
                confirmed_gpu_seconds = confirm_secs;
                confirmed_meas = confirm_meas;
                confirmed_whole_idx = Some(w_idx);
                whole_outcomes[w_idx].gpu_seconds = confirm_secs;
                whole_outcomes[w_idx].delta_gpu_seconds = confirm_delta;
                whole_outcomes[w_idx].speedup_pct = confirm_speedup;
                whole_outcomes[w_idx].status = "accepted".to_owned();
            } else {
                whole_outcomes[w_idx].correctness_ok =
                    whole_outcomes[w_idx].correctness_ok && guard_math_ok;
                whole_outcomes[w_idx].gpu_seconds = confirm_secs;
                whole_outcomes[w_idx].delta_gpu_seconds = confirm_delta;
                whole_outcomes[w_idx].speedup_pct = confirm_speedup;
                whole_outcomes[w_idx].status = "rejected_guard".to_owned();
                update_worst_failed_guard(
                    &mut worst_failed_guard,
                    confirm_guard,
                    config.correctness_max_abs,
                );
            }
        } else {
            whole_outcomes[w_idx].gpu_seconds = confirm_secs;
            whole_outcomes[w_idx].delta_gpu_seconds = confirm_delta;
            whole_outcomes[w_idx].speedup_pct = confirm_speedup;
            whole_outcomes[w_idx].status = "rejected_on_confirm".to_owned();
        }
    }

    // 2b. Individual op-level candidate evaluation & correctness disqualification.
    //     Splices onto the current confirmed graph (either `base_verified` or an accepted
    //     whole-graph candidate) while always checking numerical correctness and guard against
    //     the true `base_verified` baseline. When a whole-graph recipe added or pruned the
    //     candidate's target op, falls back cleanly without turning a recipe failure into an
    //     `INCONCLUSIVE` splice error.
    enum CandidateSpliceMode {
        OntoCandBase,
        Standalone(VerifiedStepGraph),
    }

    let cand_base = confirmed_graph.clone();
    let cand_base_gpu_seconds = confirmed_gpu_seconds;
    let cand_base_bucket_us: Vec<f64> = if cand_base == base_verified {
        baseline_bucket_us
    } else {
        confirmed_meas.iter().map(|m| m.p50_us).collect()
    };

    let mut cand_outcomes: Vec<CandidateBenchOutcome> = Vec::with_capacity(candidates.len());
    let mut cand_splice_modes: Vec<Option<CandidateSpliceMode>> =
        Vec::with_capacity(candidates.len());
    let mut profitable_single: Vec<(usize, f64)> = Vec::new();
    // Group correctness-passing `CandidateTarget::Op` candidates by target op name so `when`
    // interval solving never mixes mutually-independent ops into one dispatch table.
    let mut per_op_bucket_us: BTreeMap<String, BTreeMap<String, Vec<f64>>> = BTreeMap::new();
    let mut cand_name_to_idx: BTreeMap<String, usize> = BTreeMap::new();

    for (idx, (name, cand)) in candidates.iter().enumerate() {
        let (spliced, splice_mode) = match splice_and_verify(cand_base.graph(), cand) {
            Ok(g) => (g, CandidateSpliceMode::OntoCandBase),
            Err(cand_base_errs) => {
                if whole_graph_candidates.is_empty() {
                    return Err(VerifyError::verify(
                        format!("bench.candidate.{name}"),
                        "valid spliceable Candidate",
                        format!("{} errors", cand_base_errs.len()),
                        cand_base_errs.to_string(),
                    ));
                }
                if cand_base != base_verified
                    && let Ok(alt) = splice_and_verify(base_verified.graph(), cand)
                {
                    (alt.clone(), CandidateSpliceMode::Standalone(alt))
                } else {
                    let mut matched_recipe: Option<(usize, VerifiedStepGraph)> = None;
                    for (w_idx, (_, rec_graph)) in whole_graph_candidates.iter().enumerate() {
                        if let Ok(rec_spliced) = splice_and_verify(rec_graph.graph(), cand) {
                            matched_recipe = Some((w_idx, rec_spliced));
                            break;
                        }
                    }
                    match matched_recipe {
                        Some((w_idx, rec_spliced)) => {
                            let recipe_failed_safety = !whole_outcomes[w_idx].correctness_ok
                                || whole_outcomes[w_idx].status == "rejected_guard";
                            if recipe_failed_safety {
                                cand_splice_modes.push(None);
                                cand_outcomes.push(CandidateBenchOutcome {
                                    name: name.clone(),
                                    correctness_ok: true,
                                    max_abs_diff: 0.0,
                                    gpu_seconds: baseline_gpu_seconds,
                                    delta_gpu_seconds: 0.0,
                                    speedup_pct: 0.0,
                                    status: "rejected_on_confirm".to_owned(),
                                });
                                continue;
                            }
                            (
                                rec_spliced.clone(),
                                CandidateSpliceMode::Standalone(rec_spliced),
                            )
                        }
                        None => {
                            return Err(VerifyError::verify(
                                format!("bench.candidate.{name}"),
                                "valid spliceable Candidate",
                                format!("{} errors", cand_base_errs.len()),
                                cand_base_errs.to_string(),
                            ));
                        }
                    }
                }
            }
        };
        side.load_graph(&spliced)?;
        let meas = side.measure_workload(&workload.buckets)?;
        let (ok, max_diff) =
            check_bucket_correctness(&base_run_a, &meas, config.correctness_max_abs);
        let gpu_secs = weighted_gpu_seconds(&workload.buckets, &meas);
        let delta = baseline_gpu_seconds - gpu_secs;
        let marginal_delta = cand_base_gpu_seconds - gpu_secs;
        let speedup_pct = if baseline_gpu_seconds > 0.0 {
            delta * 100.0 / baseline_gpu_seconds
        } else {
            0.0
        };

        if !ok {
            cand_splice_modes.push(None);
            cand_outcomes.push(CandidateBenchOutcome {
                name: name.clone(),
                correctness_ok: false,
                max_abs_diff: max_diff,
                gpu_seconds: gpu_secs,
                delta_gpu_seconds: delta,
                speedup_pct,
                status: "rejected_correctness".to_owned(),
            });
            continue;
        }

        if matches!(splice_mode, CandidateSpliceMode::OntoCandBase) {
            cand_name_to_idx.insert(name.clone(), idx);
            if let CandidateTarget::Op(ref target_op) = cand.target {
                let op_map = per_op_bucket_us
                    .entry(target_op.clone())
                    .or_insert_with(|| {
                        BTreeMap::from([("baseline".to_owned(), cand_base_bucket_us.clone())])
                    });
                op_map.insert(name.clone(), meas.iter().map(|m| m.p50_us).collect());
            }
        }
        cand_splice_modes.push(Some(splice_mode));

        if marginal_delta > baseline_noise_gpu_seconds {
            profitable_single.push((idx, marginal_delta));
            cand_outcomes.push(CandidateBenchOutcome {
                name: name.clone(),
                correctness_ok: true,
                max_abs_diff: max_diff,
                gpu_seconds: gpu_secs,
                delta_gpu_seconds: delta,
                speedup_pct,
                status: "pending_confirm".to_owned(),
            });
        } else {
            cand_outcomes.push(CandidateBenchOutcome {
                name: name.clone(),
                correctness_ok: true,
                max_abs_diff: max_diff,
                gpu_seconds: gpu_secs,
                delta_gpu_seconds: delta,
                speedup_pct,
                status: "rejected_no_gain".to_owned(),
            });
        }
    }

    // 3. Solve minimal `when` intervals per target op (or over baseline when no Op candidates passed).
    let (when_var_name, when_var_max, when_uses_seqs) =
        resolve_when_var(cand_base.graph(), config, max_seqs, max_tokens);
    let mut when_intervals: Vec<SolvedWhenInterval> = Vec::new();
    let mut gap_warnings: Vec<ShapeGapWarning> = Vec::new();
    let mut tiled_proposals: Vec<(String, f64, Vec<SolvedWhenInterval>)> = Vec::new();

    if per_op_bucket_us.is_empty() {
        let base_only = BTreeMap::from([("baseline".to_owned(), cand_base_bucket_us.clone())]);
        let (intervals, gaps) = solve_workload_when(
            workload,
            &base_only,
            baseline_noise_gpu_seconds * 1e6,
            &when_var_name,
            when_var_max,
            when_uses_seqs,
        );
        when_intervals = intervals;
        gap_warnings = gaps;
    } else {
        for (op_name, op_map) in &per_op_bucket_us {
            let (mut op_intervals, gaps) = solve_workload_when(
                workload,
                op_map,
                baseline_noise_gpu_seconds * 1e6,
                &when_var_name,
                when_var_max,
                when_uses_seqs,
            );
            if gap_warnings.is_empty() {
                gap_warnings = gaps;
            }
            for iv in &mut op_intervals {
                iv.target_op = Some(op_name.clone());
            }
            // If the minimal DP solution splits into >= 2 intervals involving at least one non-baseline
            // winner, compute its expected piecewise savings for whole-graph `confirm`.
            let has_candidate_winner = op_intervals.iter().any(|iv| iv.winner != "baseline");
            if op_intervals.len() >= 2 && has_candidate_winner {
                let tiled_cost_secs: f64 = op_intervals
                    .iter()
                    .map(|iv| iv.weighted_cost_us)
                    .sum::<f64>()
                    * 1e-6;
                let expected_delta = cand_base_gpu_seconds - tiled_cost_secs;
                if expected_delta > baseline_noise_gpu_seconds {
                    tiled_proposals.push((op_name.clone(), expected_delta, op_intervals.clone()));
                }
            }
            when_intervals.extend(op_intervals);
        }
    }

    // 4. Greedy descending-savings whole-graph `confirm` with automatic rollback (covering both
    //    multi-tile `when` compositions and single-candidate replacements).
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
    for (cand_idx, delta) in profitable_single {
        proposals.push((delta, ConfirmProposal::SingleCandidate { cand_idx }));
    }
    proposals.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut tiled_accepted_ops: std::collections::BTreeSet<String> =
        std::collections::BTreeSet::new();

    for (_, proposal) in proposals {
        match proposal {
            ConfirmProposal::TiledOp { op_name, intervals } => {
                if tiled_accepted_ops.contains(&op_name) {
                    continue;
                }
                let mut tiles: Vec<(u64, u64, Candidate)> = Vec::with_capacity(intervals.len());
                let mut contributing_indices: Vec<usize> = Vec::new();
                let mut build_ok = true;
                for iv in &intervals {
                    if iv.winner == "baseline" {
                        match baseline_candidate_for_op(confirmed_graph.graph(), &op_name) {
                            Ok(base_c) => tiles.push((iv.min, iv.max, base_c)),
                            Err(_) => {
                                build_ok = false;
                                break;
                            }
                        }
                    } else if let Some(&cidx) = cand_name_to_idx.get(&iv.winner) {
                        contributing_indices.push(cidx);
                        tiles.push((iv.min, iv.max, candidates[cidx].1.clone()));
                    } else {
                        build_ok = false;
                        break;
                    }
                }
                if !build_ok {
                    continue;
                }
                let Ok(trial_graph) =
                    tile_and_verify(confirmed_graph.graph(), &op_name, &when_var_name, &tiles)
                else {
                    continue;
                };
                side.load_graph(&trial_graph)?;
                let trial_meas = side.measure_workload(&workload.buckets)?;
                let (ok, confirm_diff) =
                    check_bucket_correctness(&base_run_a, &trial_meas, config.correctness_max_abs);
                let trial_secs = weighted_gpu_seconds(&workload.buckets, &trial_meas);

                if !ok {
                    for cidx in contributing_indices {
                        cand_outcomes[cidx].correctness_ok = false;
                        cand_outcomes[cidx].max_abs_diff =
                            cand_outcomes[cidx].max_abs_diff.max(confirm_diff);
                        cand_outcomes[cidx].status = "rejected_correctness".to_owned();
                    }
                } else if (confirmed_gpu_seconds - trial_secs) > baseline_noise_gpu_seconds {
                    let trial_guard = side.measure_guard_shapes(&guard_shapes)?;
                    let guard_res = evaluate_guard(
                        &guard_shapes,
                        &base_guard,
                        &trial_guard,
                        config.guard_max_regression_ratio,
                        config.correctness_max_abs,
                    );
                    if guard_res.passed {
                        confirmed_graph = trial_graph;
                        confirmed_gpu_seconds = trial_secs;
                        confirmed_meas = trial_meas;
                        tiled_accepted_ops.insert(op_name);
                        for cidx in contributing_indices {
                            cand_outcomes[cidx].status = "accepted".to_owned();
                        }
                    } else {
                        let guard_math_ok = guard_res.max_abs_diff.is_finite()
                            && guard_res.max_abs_diff <= config.correctness_max_abs;
                        let guard_diff = guard_res.max_abs_diff;
                        update_worst_failed_guard(
                            &mut worst_failed_guard,
                            guard_res,
                            config.correctness_max_abs,
                        );
                        for cidx in contributing_indices {
                            if cand_outcomes[cidx].status != "accepted" {
                                cand_outcomes[cidx].correctness_ok =
                                    cand_outcomes[cidx].correctness_ok && guard_math_ok;
                                cand_outcomes[cidx].max_abs_diff =
                                    cand_outcomes[cidx].max_abs_diff.max(guard_diff);
                                cand_outcomes[cidx].status = "rejected_guard".to_owned();
                            }
                        }
                    }
                }
            }
            ConfirmProposal::SingleCandidate { cand_idx } => {
                if cand_outcomes[cand_idx].status == "accepted" {
                    continue;
                }
                let (_, ref cand) = candidates[cand_idx];
                let (trial_graph, replaces_confirmed_base) = match &cand_splice_modes[cand_idx] {
                    Some(CandidateSpliceMode::OntoCandBase) => {
                        if let CandidateTarget::Op(ref target_op) = cand.target
                            && tiled_accepted_ops.contains(target_op)
                        {
                            if cand_outcomes[cand_idx].status == "pending_confirm" {
                                cand_outcomes[cand_idx].status = "rejected_on_confirm".to_owned();
                            }
                            continue;
                        }
                        let Ok(g) = splice_and_verify(confirmed_graph.graph(), cand) else {
                            cand_outcomes[cand_idx].status = "rejected_on_confirm".to_owned();
                            continue;
                        };
                        (g, false)
                    }
                    Some(CandidateSpliceMode::Standalone(standalone)) => (standalone.clone(), true),
                    None => continue,
                };
                side.load_graph(&trial_graph)?;
                let trial_meas = side.measure_workload(&workload.buckets)?;
                let (ok, confirm_diff) =
                    check_bucket_correctness(&base_run_a, &trial_meas, config.correctness_max_abs);
                let trial_secs = weighted_gpu_seconds(&workload.buckets, &trial_meas);
                cand_outcomes[cand_idx].max_abs_diff =
                    cand_outcomes[cand_idx].max_abs_diff.max(confirm_diff);

                if !ok {
                    cand_outcomes[cand_idx].correctness_ok = false;
                    cand_outcomes[cand_idx].status = "rejected_correctness".to_owned();
                } else if (confirmed_gpu_seconds - trial_secs) > baseline_noise_gpu_seconds {
                    let trial_guard = side.measure_guard_shapes(&guard_shapes)?;
                    let guard_res = evaluate_guard(
                        &guard_shapes,
                        &base_guard,
                        &trial_guard,
                        config.guard_max_regression_ratio,
                        config.correctness_max_abs,
                    );
                    if guard_res.passed {
                        if replaces_confirmed_base {
                            if let Some(w_idx) = confirmed_whole_idx.take()
                                && whole_outcomes[w_idx].status == "accepted"
                            {
                                whole_outcomes[w_idx].status = "rejected_on_confirm".to_owned();
                            }
                            for prev in &mut cand_outcomes {
                                if prev.status == "accepted" {
                                    prev.status = "rejected_on_confirm".to_owned();
                                }
                            }
                        }
                        confirmed_graph = trial_graph;
                        confirmed_gpu_seconds = trial_secs;
                        confirmed_meas = trial_meas;
                        cand_outcomes[cand_idx].status = "accepted".to_owned();
                    } else {
                        let guard_math_ok = guard_res.max_abs_diff.is_finite()
                            && guard_res.max_abs_diff <= config.correctness_max_abs;
                        cand_outcomes[cand_idx].correctness_ok =
                            cand_outcomes[cand_idx].correctness_ok && guard_math_ok;
                        cand_outcomes[cand_idx].max_abs_diff = cand_outcomes[cand_idx]
                            .max_abs_diff
                            .max(guard_res.max_abs_diff);
                        cand_outcomes[cand_idx].status = "rejected_guard".to_owned();
                        update_worst_failed_guard(
                            &mut worst_failed_guard,
                            guard_res,
                            config.correctness_max_abs,
                        );
                    }
                } else {
                    cand_outcomes[cand_idx].status = "rejected_on_confirm".to_owned();
                }
            }
        }
    }

    // 5. Final tail `guard` check on the confirmed graph. When everything rolled back to
    //    `base_verified` because a recipe or candidate failed tail `guard`, surface the failing
    //    `GuardCheckSummary` instead of masking it with a `base vs base` self-comparison.
    let guard_summary = if confirmed_graph == base_verified
        && let Some(failed) = worst_failed_guard
    {
        failed
    } else {
        side.load_graph(&confirmed_graph)?;
        let final_guard_meas = side.measure_guard_shapes(&guard_shapes)?;
        evaluate_guard(
            &guard_shapes,
            &base_guard,
            &final_guard_meas,
            config.guard_max_regression_ratio,
            config.correctness_max_abs,
        )
    };

    let latency_table = BenchLatencyTable {
        target_sm: side.target_sm(),
        profile_name: side.profile_name(),
        entries: workload
            .buckets
            .iter()
            .zip(&confirmed_meas)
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
    };

    let cupti_segments: Vec<&[ProfileKernelEvent]> = confirmed_meas
        .iter()
        .map(|m| m.cupti_events.as_slice())
        .collect();
    let profile_analysis = analyze_profile_segments(&cupti_segments, Some(confirmed_graph.graph()));
    let confirmed_speedup_pct = if baseline_gpu_seconds > 0.0 {
        (baseline_gpu_seconds - confirmed_gpu_seconds) * 100.0 / baseline_gpu_seconds
    } else {
        0.0
    };

    // Overall verdict: FAIL if final guard failed, OR any candidate failed numerical correctness,
    // OR any candidate broke the full-range tail `guard` check.
    let mut all_outcomes = whole_outcomes;
    all_outcomes.extend(cand_outcomes);
    let any_correctness_fail = all_outcomes.iter().any(|c| !c.correctness_ok);
    let any_guard_fail = all_outcomes.iter().any(|c| c.status == "rejected_guard");
    let passed = guard_summary.passed && !any_correctness_fail && !any_guard_fail;

    Ok((
        BenchSuiteReport {
            passed,
            baseline_gpu_seconds,
            baseline_noise_gpu_seconds,
            confirmed_gpu_seconds,
            confirmed_speedup_pct,
            candidates: all_outcomes,
            when_intervals,
            gap_warnings,
            guard: guard_summary,
            latency_table,
            profile_analysis,
        },
        confirmed_graph,
    ))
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

/// Resolves the dynamic shape variable name, declared upper bound, and whether it maps to
/// `batch_seqs` purely from the `StepGraph`'s `BatchRole` metadata (zero hardcoded var literals).
fn resolve_when_var(
    graph: &StepGraph,
    config: &BenchConfig,
    max_seqs: usize,
    max_tokens: usize,
) -> (String, u64, bool) {
    let mut role_tokens_var: Option<String> = None;
    let mut role_seqs_var: Option<String> = None;
    for prog in graph.programs.values() {
        if let ProgramKind::Step {
            batch_role: Some(ref role),
            ..
        } = prog.kind
        {
            role_tokens_var = Some(role.tokens_var.clone());
            role_seqs_var = role.seqs_var.clone();
            break;
        }
    }
    let var_name = config
        .when_var
        .clone()
        .or(role_tokens_var)
        .or_else(|| graph.vars.keys().next().cloned())
        .unwrap_or_else(|| "x".to_owned());
    let uses_seqs = role_seqs_var.as_deref() == Some(var_name.as_str());
    let default_bound = if uses_seqs {
        max_seqs as u64
    } else {
        max_tokens as u64
    };
    let var_max = config
        .when_var_max
        .or_else(|| graph.vars.get(&var_name).map(|v| v.max))
        .unwrap_or(default_bound)
        .max(1);
    (var_name, var_max, uses_seqs)
}

fn solve_workload_when(
    workload: &WorkloadSpec,
    per_cand_bucket_us: &BTreeMap<String, Vec<f64>>,
    noise_budget_us: f64,
    var_name: &str,
    var_max: u64,
    uses_seqs: bool,
) -> (Vec<SolvedWhenInterval>, Vec<ShapeGapWarning>) {
    // Aggregate weighted costs by distinct sampled shape point `x` clamped to `1..=var_max`.
    let mut point_map: BTreeMap<u64, BTreeMap<String, f64>> = BTreeMap::new();
    for (b_idx, bucket) in workload.buckets.iter().enumerate() {
        let raw_x = if uses_seqs {
            bucket.batch_seqs as u64
        } else {
            bucket.query_tokens as u64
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

/// Convenience helper returning the underlying `StepGraph` of a confirmed graph.
#[must_use]
pub fn confirmed_graph_ref(v: &VerifiedStepGraph) -> &StepGraph {
    v.graph()
}

#[cfg(test)]
mod tests {
    use super::*;
    use makos_step::{
        BatchRole, CandidateProvenance, CandidateTarget, DType, InputRole, LaunchArg, LaunchDecl,
        LaunchTarget, ModuleDecl, ModuleKind, OpDecl, OpImpl, OpParam, OutputRole, ParamAccess,
        ParamKind, ProvenanceKind, ScalarExpr, StepBuilder, verify,
    };

    #[test]
    fn minimal_when_dp_solver_avoids_noise_splits_and_emits_gap_warnings() {
        // Points: 1, 2, 4, 16, 64 (gaps between 4->16 and 16->64 are > 2x!).
        // Cand A wins on {1,2,4}, Cand B wins on {16,64}.
        let pts = vec![1, 2, 4, 16, 64];
        let mut costs = BTreeMap::new();
        costs.insert(
            "baseline".to_owned(),
            vec![100.0, 120.0, 150.0, 400.0, 1200.0],
        );
        costs.insert(
            "cand_small".to_owned(),
            vec![70.0, 85.0, 110.0, 500.0, 1500.0],
        );
        costs.insert(
            "cand_large".to_owned(),
            vec![130.0, 140.0, 170.0, 260.0, 800.0],
        );

        let (intervals, gaps) = solve_minimal_when_intervals("tokens", 128, &pts, &costs, 10.0);
        assert_eq!(intervals.len(), 2, "must split into exactly 2 intervals");
        assert_eq!(intervals[0].min, 1);
        assert_eq!(intervals[0].max, 10); // midpoint(4, 16) = 10
        assert_eq!(intervals[0].winner, "cand_small");
        assert_eq!(intervals[1].min, 11);
        assert_eq!(intervals[1].max, 128);
        assert_eq!(intervals[1].winner, "cand_large");

        // Gaps: 4->16 (4x) and 16->64 (4x). (64->128 is exactly 2x so not > 2x.)
        assert_eq!(gaps.len(), 2);
        assert_eq!((gaps[0].low, gaps[0].high), (4, 16));
        assert_eq!((gaps[1].low, gaps[1].high), (16, 64));

        // When noise budget is huge, solver keeps a SINGLE interval (no meaningless splits)!
        let (single, _) = solve_minimal_when_intervals("tokens", 128, &pts, &costs, 10_000.0);
        assert_eq!(single.len(), 1);
        assert_eq!((single[0].min, single[0].max), (1, 128));
    }

    struct FakeBenchSide {
        base: VerifiedStepGraph,
        active_mod: String,
    }

    impl BenchSide for FakeBenchSide {
        fn target_sm(&self) -> String {
            "sm_90a".to_owned()
        }
        fn profile_name(&self) -> String {
            "fake_ref".to_owned()
        }
        fn base_graph(&self) -> &VerifiedStepGraph {
            &self.base
        }
        fn model_bounds(&self) -> (usize, usize, usize) {
            (8, 32, 64)
        }
        fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), VerifyError> {
            self.active_mod = match &graph.graph().ops["op0"].implementation.launches[0].target {
                LaunchTarget::Kernel { module, .. } => module.clone(),
                _ => String::new(),
            };
            Ok(())
        }
        fn measure_workload(
            &mut self,
            buckets: &[WorkloadBucket],
        ) -> Result<Vec<BucketMeasurement>, VerifyError> {
            let (scale, bad_logits) = match self.active_mod.as_str() {
                "fast_good" => (0.70, false),
                "fast_bad_math" => (0.40, true),
                // Appears faster than `fast_good` on sampled buckets, so greedy confirm tries it
                // first and must catch its 2x tail regression via `guard` and roll back.
                "fast_bad_tail" => (0.60, false),
                _ => (1.0, false),
            };
            Ok(buckets
                .iter()
                .map(|b| {
                    let base_us = 100.0 + (b.query_tokens as f64) * 5.0;
                    let us = base_us * scale;
                    BucketMeasurement {
                        bucket_id: b.id.clone(),
                        p50_us: us,
                        sample_us: vec![us],
                        actual_shape: None,
                        output_logits: if bad_logits {
                            vec![99.0, -50.0]
                        } else {
                            vec![1.0, 2.0]
                        },
                        cupti_events: Vec::new(),
                    }
                })
                .collect())
        }
        fn measure_guard_shapes(
            &mut self,
            shapes: &[(usize, usize, usize)],
        ) -> Result<Vec<GuardMeasurement>, VerifyError> {
            let tail_mult = if self.active_mod == "fast_bad_tail" {
                2.0 // Regresses badly on tail shapes!
            } else if self.active_mod == "fast_good" {
                0.8
            } else {
                1.0
            };
            Ok(shapes
                .iter()
                .map(|&(s, q, c)| GuardMeasurement {
                    batch_seqs: s,
                    query_tokens: q,
                    context_tokens: c,
                    p50_us: (100.0 + q as f64 * 4.0) * if q >= 8 { tail_mult } else { 1.0 },
                    output_logits: vec![1.0, 2.0],
                })
                .collect())
        }
    }

    fn make_cand(mod_name: &str, ch: char) -> Candidate {
        let tok = ScalarExpr::var("tokens");
        Candidate {
            target: CandidateTarget::Op("op0".to_owned()),
            provenance: CandidateProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_90a".to_owned(),
                repro_cmd: "build".to_owned(),
            },
            modules: BTreeMap::from([(
                mod_name.to_owned(),
                ModuleDecl {
                    sha256: std::iter::repeat_n(ch, 64).collect(),
                    source: format!("{mod_name}.cubin"),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_90a".to_owned(),
                },
            )]),
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: mod_name.to_owned(),
                        entry: "k0".to_owned(),
                    },
                    grid: [tok, ScalarExpr::constant(1), ScalarExpr::constant(1)],
                    block: [32, 1, 1],
                    shared_mem: ScalarExpr::constant(0),
                    cluster: None,
                    pdl: false,
                    when: None,
                    args: vec![
                        LaunchArg::Param {
                            name: "x".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "y".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ],
                }],
            },
        }
    }

    #[test]
    fn bench_suite_disqualifies_bad_math_rejects_tail_regression_and_confirms_winner() {
        let tok = || ScalarExpr::var("tokens");
        let base_cand = make_cand("base_m", 'a');
        let base = verify(
            StepBuilder::new()
                .var("tokens", 32)
                .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 64)
                .output_buf("out_y", OutputRole::Logits, DType::F32, tok() * 64)
                .module("base_m", base_cand.modules["base_m"].clone())
                .op(
                    "op0",
                    OpDecl {
                        params: vec![
                            OpParam {
                                name: "x".to_owned(),
                                kind: ParamKind::Buffer { dtype: DType::F32 },
                                access: ParamAccess::In,
                            },
                            OpParam {
                                name: "y".to_owned(),
                                kind: ParamKind::Buffer { dtype: DType::F32 },
                                access: ParamAccess::Out,
                            },
                        ],
                        implementation: base_cand.implementation,
                    },
                )
                .step_program("main", true, Some(BatchRole::tokens("tokens")), |p| {
                    p.call("op0", |c| c.bufs([("x", "in_x"), ("y", "out_y")]));
                })
                .build(),
        )
        .expect("base graph");

        let mut side = FakeBenchSide {
            base,
            active_mod: "base_m".to_owned(),
        };
        let workload = WorkloadSpec::default_synthetic("main", 8, 32, 64);
        let cands = vec![
            ("bad_math".to_owned(), make_cand("fast_bad_math", 'b')),
            ("bad_tail".to_owned(), make_cand("fast_bad_tail", 'c')),
            ("good_fast".to_owned(), make_cand("fast_good", 'd')),
        ];

        let (report, confirmed) =
            run_bench_suite(&mut side, &workload, &cands, &BenchConfig::default())
                .expect("bench suite");

        assert_eq!(report.candidates[0].status, "rejected_correctness");
        assert_eq!(report.candidates[1].status, "rejected_guard");
        assert_eq!(report.candidates[2].status, "accepted");
        assert!(report.guard.passed);
        assert!(report.confirmed_speedup_pct > 20.0);
        assert!(confirmed.graph().modules.contains_key("fast_good"));
        assert_eq!(report.latency_table.entries.len(), workload.buckets.len());
    }

    #[test]
    fn bench_suite_composes_when_tiled_graph_during_confirm_and_fails_on_guard_regression() {
        struct TiledFakeSide {
            base: VerifiedStepGraph,
            launches: Vec<(Option<(u64, u64)>, String)>,
        }

        impl TiledFakeSide {
            fn active_mod_for_tokens(&self, q: u64) -> &str {
                for (when, m) in &self.launches {
                    match when {
                        Some((lo, hi)) if q >= *lo && q <= *hi => return m.as_str(),
                        None => return m.as_str(),
                        _ => {}
                    }
                }
                "base_m"
            }

            fn cost_for(&self, q: usize) -> f64 {
                let m = self.active_mod_for_tokens(q as u64);
                let base_us = 100.0 + (q as f64) * 10.0;
                match m {
                    // Wins strongly on small tokens (<= 4), slower on large tokens (>= 8).
                    "small_opt" => {
                        if q <= 4 {
                            base_us * 0.55
                        } else {
                            base_us * 1.15
                        }
                    }
                    // Wins strongly on large tokens (>= 8), slower on small tokens (<= 4).
                    "large_opt" => {
                        if q >= 8 {
                            base_us * 0.55
                        } else {
                            base_us * 1.15
                        }
                    }
                    "bad_tail" => {
                        if q <= 16 {
                            base_us * 0.70
                        } else {
                            base_us * 2.50
                        }
                    }
                    _ => base_us,
                }
            }
        }

        impl BenchSide for TiledFakeSide {
            fn target_sm(&self) -> String {
                "sm_90a".to_owned()
            }
            fn profile_name(&self) -> String {
                "tiled_ref".to_owned()
            }
            fn base_graph(&self) -> &VerifiedStepGraph {
                &self.base
            }
            fn model_bounds(&self) -> (usize, usize, usize) {
                (8, 32, 64)
            }
            fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), VerifyError> {
                self.launches = graph.graph().ops["op0"]
                    .implementation
                    .launches
                    .iter()
                    .map(|l| {
                        let m = match &l.target {
                            LaunchTarget::Kernel { module, .. } => module.clone(),
                            _ => String::new(),
                        };
                        let w = l.when.as_ref().map(|r| (r.min, r.max));
                        (w, m)
                    })
                    .collect();
                Ok(())
            }
            fn measure_workload(
                &mut self,
                buckets: &[WorkloadBucket],
            ) -> Result<Vec<BucketMeasurement>, VerifyError> {
                Ok(buckets
                    .iter()
                    .map(|b| {
                        let us = self.cost_for(b.query_tokens);
                        BucketMeasurement {
                            bucket_id: b.id.clone(),
                            p50_us: us,
                            sample_us: vec![us],
                            actual_shape: Some((b.batch_seqs, b.query_tokens, b.context_tokens)),
                            output_logits: vec![1.0, 2.0, 3.0],
                            cupti_events: Vec::new(),
                        }
                    })
                    .collect())
            }
            fn measure_guard_shapes(
                &mut self,
                shapes: &[(usize, usize, usize)],
            ) -> Result<Vec<GuardMeasurement>, VerifyError> {
                Ok(shapes
                    .iter()
                    .map(|&(s, q, c)| GuardMeasurement {
                        batch_seqs: s,
                        query_tokens: q,
                        context_tokens: c,
                        p50_us: self.cost_for(q),
                        output_logits: vec![1.0, 2.0, 3.0],
                    })
                    .collect())
            }
        }

        let tok = || ScalarExpr::var("tokens");
        let base_cand = make_cand("base_m", 'a');
        let base = verify(
            StepBuilder::new()
                .var("tokens", 32)
                .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 64)
                .output_buf("out_y", OutputRole::Logits, DType::F32, tok() * 64)
                .module("base_m", base_cand.modules["base_m"].clone())
                .op(
                    "op0",
                    OpDecl {
                        params: vec![
                            OpParam {
                                name: "x".to_owned(),
                                kind: ParamKind::Buffer { dtype: DType::F32 },
                                access: ParamAccess::In,
                            },
                            OpParam {
                                name: "y".to_owned(),
                                kind: ParamKind::Buffer { dtype: DType::F32 },
                                access: ParamAccess::Out,
                            },
                        ],
                        implementation: base_cand.implementation,
                    },
                )
                .step_program("main", true, Some(BatchRole::tokens("tokens")), |p| {
                    p.call("op0", |c| c.bufs([("x", "in_x"), ("y", "out_y")]));
                })
                .build(),
        )
        .expect("base graph");

        let workload = WorkloadSpec::default_synthetic("main", 8, 32, 64);

        // 1. Complementary small + large candidates MUST compose into a 2-tile `when` confirmed graph!
        let mut side = TiledFakeSide {
            base: base.clone(),
            launches: vec![(None, "base_m".to_owned())],
        };
        let cands = vec![
            ("small_opt".to_owned(), make_cand("small_opt", 'b')),
            ("large_opt".to_owned(), make_cand("large_opt", 'c')),
        ];
        let (report, confirmed) =
            run_bench_suite(&mut side, &workload, &cands, &BenchConfig::default())
                .expect("tiled bench suite");
        assert!(report.passed, "complementary tiled bench must PASS");
        assert_eq!(report.when_intervals.len(), 2);
        assert_eq!(report.when_intervals[0].target_op.as_deref(), Some("op0"));
        assert_eq!(report.when_intervals[0].winner, "small_opt");
        assert_eq!(report.when_intervals[1].winner, "large_opt");
        assert_eq!(report.candidates[0].status, "accepted");
        assert_eq!(report.candidates[1].status, "accepted");
        assert_eq!(
            confirmed.graph().ops["op0"].implementation.launches.len(),
            2,
            "confirmed graph must actually contain the 2 when-tiled launches"
        );
        assert!(
            report.confirmed_speedup_pct > 35.0,
            "tiled graph must beat both individual whole-op candidates (got {:.1}%)",
            report.confirmed_speedup_pct
        );

        // 2. A candidate that passes workload buckets (q<=16) but regresses on tail guard (q=32)
        //    must be rejected AND set `report.passed == false`.
        let small_wl = WorkloadSpec::default_synthetic("main", 4, 16, 64);
        let mut side_bad = TiledFakeSide {
            base,
            launches: vec![(None, "base_m".to_owned())],
        };
        let (bad_rep, _) = run_bench_suite(
            &mut side_bad,
            &small_wl,
            &[("bad_tail".to_owned(), make_cand("bad_tail", 'e'))],
            &BenchConfig::default(),
        )
        .expect("tail guard bench");
        assert_eq!(bad_rep.candidates[0].status, "rejected_guard");
        assert!(
            !bad_rep.passed,
            "candidate rejected by tail guard must cause report.passed == false"
        );
        assert!(
            !bad_rep.guard.passed,
            "rolled-back guard summary must surface the failing candidate's guard failure"
        );
        assert!(bad_rep.guard.worst_regression_ratio >= 2.0);
        assert!(bad_rep.guard.failing_shape.is_some());
    }

    #[test]
    fn bench_suite_with_graphs_evaluates_recipe_against_true_baseline_for_pass_and_fail_cases() {
        use makos_step::{RecipeTransform, StepRecipe, compile_recipe};

        #[derive(Clone, Copy)]
        enum RecipeBehavior {
            FastGood,
            BadMath,
            BadTailRegression,
            NeutralBadTailLogits,
        }

        struct RecipeFakeSide {
            base: VerifiedStepGraph,
            active_mod: String,
            active_pdl: bool,
            recipe_behavior: RecipeBehavior,
        }

        impl BenchSide for RecipeFakeSide {
            fn target_sm(&self) -> String {
                "sm_120".to_owned()
            }
            fn profile_name(&self) -> String {
                "reference".to_owned()
            }
            fn base_graph(&self) -> &VerifiedStepGraph {
                &self.base
            }
            fn model_bounds(&self) -> (usize, usize, usize) {
                (8, 32, 64)
            }
            fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), VerifyError> {
                let launch = &graph.graph().ops["op0"].implementation.launches[0];
                self.active_pdl = launch.pdl;
                self.active_mod = match &launch.target {
                    LaunchTarget::Kernel { module, .. } => module.clone(),
                    _ => String::new(),
                };
                Ok(())
            }
            fn measure_workload(
                &mut self,
                buckets: &[WorkloadBucket],
            ) -> Result<Vec<BucketMeasurement>, VerifyError> {
                let (scale, bad_logits) = match (self.active_pdl, self.active_mod.as_str()) {
                    (false, "base_m") => (1.0, false),
                    (true, "base_m") => match self.recipe_behavior {
                        RecipeBehavior::FastGood => (0.75, false),
                        RecipeBehavior::BadMath => (0.70, true),
                        RecipeBehavior::BadTailRegression => (0.80, false),
                        RecipeBehavior::NeutralBadTailLogits => (1.0, false),
                    },
                    // Composed op-level candidates spliced on top of the accepted recipe:
                    // `cand_faster` improves further (0.60 vs 0.75), while `cand_slower_than_recipe`
                    // is slower than the recipe (0.85 vs 0.75) even though faster than raw baseline.
                    (true, "cand_faster") => (0.60, false),
                    (true, "cand_slower_than_recipe") => (0.85, false),
                    (_, "cand_faster") => (0.80, false),
                    _ => (1.0, false),
                };
                Ok(buckets
                    .iter()
                    .map(|b| {
                        let base_us = 100.0 + (b.query_tokens as f64) * 5.0;
                        let us = base_us * scale;
                        let kernel_name = if self.active_pdl {
                            format!("{}_pdl", self.active_mod)
                        } else {
                            self.active_mod.clone()
                        };
                        BucketMeasurement {
                            bucket_id: b.id.clone(),
                            p50_us: us,
                            sample_us: vec![us],
                            actual_shape: Some((b.batch_seqs, b.query_tokens, b.context_tokens)),
                            output_logits: if bad_logits {
                                vec![42.0, -42.0]
                            } else {
                                vec![1.0, 2.0]
                            },
                            cupti_events: vec![ProfileKernelEvent {
                                program_name: Some("main".to_owned()),
                                call_idx: Some(0),
                                op_name: Some("op0".to_owned()),
                                lane: Some(0),
                                kernel_name,
                                start_ns: 1_000,
                                end_ns: 1_000 + (us * 1_000.0) as u64,
                            }],
                        }
                    })
                    .collect())
            }
            fn measure_guard_shapes(
                &mut self,
                shapes: &[(usize, usize, usize)],
            ) -> Result<Vec<GuardMeasurement>, VerifyError> {
                Ok(shapes
                    .iter()
                    .map(|&(s, q, c)| {
                        let base_us = 100.0 + (q as f64) * 4.0;
                        let (mult, logits) = match (self.active_pdl, self.active_mod.as_str()) {
                            (false, "base_m") => (1.0, vec![1.0, 2.0]),
                            (true, "base_m") => match self.recipe_behavior {
                                RecipeBehavior::FastGood => (0.80, vec![1.0, 2.0]),
                                RecipeBehavior::BadMath => (0.80, vec![42.0, -42.0]),
                                RecipeBehavior::BadTailRegression => {
                                    (if q >= 16 { 2.0 } else { 0.85 }, vec![1.0, 2.0])
                                }
                                RecipeBehavior::NeutralBadTailLogits => (
                                    1.0,
                                    if q >= 16 {
                                        vec![99.0, 2.0]
                                    } else {
                                        vec![1.0, 2.0]
                                    },
                                ),
                            },
                            (true, "cand_faster") => (0.70, vec![1.0, 2.0]),
                            _ => (1.0, vec![1.0, 2.0]),
                        };
                        GuardMeasurement {
                            batch_seqs: s,
                            query_tokens: q,
                            context_tokens: c,
                            p50_us: base_us * mult,
                            output_logits: logits,
                        }
                    })
                    .collect())
            }
        }

        let tok = || ScalarExpr::var("tokens");
        let base_cand = make_cand("base_m", 'a');
        let base = verify(
            StepBuilder::new()
                .var("tokens", 32)
                .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 64)
                .output_buf("out_y", OutputRole::Logits, DType::F32, tok() * 64)
                .module("base_m", base_cand.modules["base_m"].clone())
                .op(
                    "op0",
                    OpDecl {
                        params: vec![
                            OpParam {
                                name: "x".to_owned(),
                                kind: ParamKind::Buffer { dtype: DType::F32 },
                                access: ParamAccess::In,
                            },
                            OpParam {
                                name: "y".to_owned(),
                                kind: ParamKind::Buffer { dtype: DType::F32 },
                                access: ParamAccess::Out,
                            },
                        ],
                        implementation: base_cand.implementation,
                    },
                )
                .step_program("main", true, Some(BatchRole::tokens("tokens")), |p| {
                    p.call("op0", |c| c.bufs([("x", "in_x"), ("y", "out_y")]));
                })
                .build(),
        )
        .expect("base graph");

        let pdl_recipe = StepRecipe {
            name: "enable_pdl".to_owned(),
            description: "Enable PDL on op0".to_owned(),
            transforms: vec![RecipeTransform::SetPdl {
                op: Some("op0".to_owned()),
                launch_index: None,
                enable: true,
            }],
        };
        let compiled_recipe =
            compile_recipe(base.graph(), &pdl_recipe, None).expect("compile recipe");
        let workload = WorkloadSpec::default_synthetic("main", 8, 32, 64);

        // 1. Speedup PASS: recipe evaluated against true base_verified reports real +25% speedup,
        //    confirms compiled_recipe, and exports recipe latencies & CUPTI events.
        let mut side_ok = RecipeFakeSide {
            base: base.clone(),
            active_mod: "base_m".to_owned(),
            active_pdl: false,
            recipe_behavior: RecipeBehavior::FastGood,
        };
        let (rep_ok, confirmed_ok) = run_bench_suite_with_graphs(
            &mut side_ok,
            &workload,
            &[("recipe:enable_pdl".to_owned(), compiled_recipe.clone())],
            &[],
            &BenchConfig::default(),
        )
        .expect("recipe pass bench");
        assert!(rep_ok.passed, "fast, accurate recipe must PASS");
        assert_eq!(rep_ok.candidates.len(), 1);
        assert_eq!(rep_ok.candidates[0].name, "recipe:enable_pdl");
        assert_eq!(rep_ok.candidates[0].status, "accepted");
        assert!(
            (rep_ok.confirmed_speedup_pct - 25.0).abs() < 1e-6,
            "expected +25% speedup against baseline, got {}",
            rep_ok.confirmed_speedup_pct
        );
        assert!(
            rep_ok.confirmed_gpu_seconds < rep_ok.baseline_gpu_seconds,
            "confirmed must be strictly faster than baseline"
        );
        assert_eq!(confirmed_ok, compiled_recipe);
        assert!(rep_ok.guard.passed);
        assert!(
            rep_ok.guard.worst_regression_ratio < 0.9,
            "guard must compare recipe against baseline, not against itself"
        );
        assert!(
            rep_ok
                .profile_analysis
                .op_hotspots
                .iter()
                .any(|h| h.op_name == "op0")
        );
        // Latency table must report the confirmed recipe's p50_us (0.75x of baseline), not baseline.
        let first_b = &workload.buckets[0];
        let expected_recipe_p50 = (100.0 + (first_b.query_tokens as f64) * 5.0) * 0.75;
        assert!(
            (rep_ok.latency_table.entries[0].p50_us - expected_recipe_p50).abs() < 1e-6,
            "latency table must export confirmed recipe latencies"
        );

        // 2. Correctness FAIL: recipe with numerical mismatch vs baseline is rejected and FAILS.
        let mut side_bad_math = RecipeFakeSide {
            base: base.clone(),
            active_mod: "base_m".to_owned(),
            active_pdl: false,
            recipe_behavior: RecipeBehavior::BadMath,
        };
        let (rep_math, confirmed_math) = run_bench_suite_with_graphs(
            &mut side_bad_math,
            &workload,
            &[("recipe:enable_pdl".to_owned(), compiled_recipe.clone())],
            &[],
            &BenchConfig::default(),
        )
        .expect("recipe bad math bench");
        assert!(!rep_math.passed, "numerically broken recipe must FAIL");
        assert_eq!(rep_math.candidates[0].status, "rejected_correctness");
        assert!(!rep_math.candidates[0].correctness_ok);
        assert_eq!(confirmed_math, base, "broken recipe must roll back to base");

        // 3. Tail guard regression FAIL: faster on workload buckets, 2x slower on tail guard.
        let small_wl = WorkloadSpec::default_synthetic("main", 4, 8, 64);
        let mut side_bad_tail = RecipeFakeSide {
            base: base.clone(),
            active_mod: "base_m".to_owned(),
            active_pdl: false,
            recipe_behavior: RecipeBehavior::BadTailRegression,
        };
        let (rep_tail, confirmed_tail) = run_bench_suite_with_graphs(
            &mut side_bad_tail,
            &small_wl,
            &[("recipe:enable_pdl".to_owned(), compiled_recipe.clone())],
            &[],
            &BenchConfig::default(),
        )
        .expect("recipe bad tail bench");
        assert!(
            !rep_tail.passed,
            "tail-regressing recipe must FAIL against baseline"
        );
        assert_eq!(rep_tail.candidates[0].status, "rejected_guard");
        assert_eq!(confirmed_tail, base);
        assert!(
            !rep_tail.guard.passed,
            "tail-regressing recipe must surface guard.passed == false instead of base-vs-base 1.0"
        );
        assert!(
            rep_tail.guard.worst_regression_ratio >= 1.9,
            "expected ~2.0x guard regression ratio, got {}",
            rep_tail.guard.worst_regression_ratio
        );
        assert!(rep_tail.guard.failing_shape.is_some());

        // 4. Neutral-speedup recipe that corrupts tail guard logits is STILL caught and FAILS.
        let mut side_tail_logits = RecipeFakeSide {
            base: base.clone(),
            active_mod: "base_m".to_owned(),
            active_pdl: false,
            recipe_behavior: RecipeBehavior::NeutralBadTailLogits,
        };
        let (rep_tail_logits, confirmed_tail_logits) = run_bench_suite_with_graphs(
            &mut side_tail_logits,
            &small_wl,
            &[("recipe:enable_pdl".to_owned(), compiled_recipe.clone())],
            &[],
            &BenchConfig::default(),
        )
        .expect("recipe neutral bad tail logits bench");
        assert!(
            !rep_tail_logits.passed,
            "neutral recipe with bad tail logits must FAIL"
        );
        assert_eq!(rep_tail_logits.candidates[0].status, "rejected_guard");
        assert!(!rep_tail_logits.candidates[0].correctness_ok);
        assert_eq!(confirmed_tail_logits, base);
        assert!(!rep_tail_logits.guard.passed);
        assert!(rep_tail_logits.guard.max_abs_diff > 50.0);
        assert!(rep_tail_logits.guard.failing_shape.is_some());

        // 5. Composition: recipe + op candidates compose on top of accepted recipe while still
        //    measuring speedup and correctness against the original base_verified baseline.
        let mut side_comp = RecipeFakeSide {
            base,
            active_mod: "base_m".to_owned(),
            active_pdl: false,
            recipe_behavior: RecipeBehavior::FastGood,
        };
        let mut fast_pdl_cand = make_cand("cand_faster", 'f');
        fast_pdl_cand.implementation.launches[0].pdl = true;
        let mut slower_pdl_cand = make_cand("cand_slower_than_recipe", '1');
        slower_pdl_cand.implementation.launches[0].pdl = true;

        let (rep_comp, confirmed_comp) = run_bench_suite_with_graphs(
            &mut side_comp,
            &workload,
            &[("recipe:enable_pdl".to_owned(), compiled_recipe)],
            &[
                ("slower_than_recipe".to_owned(), slower_pdl_cand),
                ("faster_on_recipe".to_owned(), fast_pdl_cand),
            ],
            &BenchConfig::default(),
        )
        .expect("recipe + candidates composition bench");
        assert!(rep_comp.passed, "composed recipe + candidate must PASS");
        assert_eq!(rep_comp.candidates.len(), 3);
        assert_eq!(rep_comp.candidates[0].status, "accepted");
        assert_eq!(
            rep_comp.candidates[1].status, "rejected_no_gain",
            "candidate slower than accepted recipe must not be accepted"
        );
        assert_eq!(rep_comp.candidates[2].status, "accepted");
        assert!(
            (rep_comp.confirmed_speedup_pct - 40.0).abs() < 1e-6,
            "cumulative speedup vs baseline must be 40%, got {}",
            rep_comp.confirmed_speedup_pct
        );
        assert!(confirmed_comp.graph().modules.contains_key("cand_faster"));
    }

    #[test]
    fn bench_suite_with_graphs_confirms_whole_graphs_and_composes_fused_recipe_candidates() {
        use makos_step::{
            FusePatternSpec, PatternArgBinding, RecipeTransform, StepRecipe, compile_recipe,
        };

        // 1. Whole-graph `confirm` re-measurement rejects a transient screening spike and falls
        //    through to confirm a genuinely repeatable second whole-graph candidate.
        struct TransientWholeSide {
            base: VerifiedStepGraph,
            active_mod: String,
            spike_calls: usize,
        }

        impl BenchSide for TransientWholeSide {
            fn target_sm(&self) -> String {
                "sm_120".to_owned()
            }
            fn profile_name(&self) -> String {
                "ref".to_owned()
            }
            fn base_graph(&self) -> &VerifiedStepGraph {
                &self.base
            }
            fn model_bounds(&self) -> (usize, usize, usize) {
                (4, 16, 32)
            }
            fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), VerifyError> {
                self.active_mod = match &graph.graph().ops["op0"].implementation.launches[0].target
                {
                    LaunchTarget::Kernel { module, .. } => module.clone(),
                    _ => String::new(),
                };
                Ok(())
            }
            fn measure_workload(
                &mut self,
                buckets: &[WorkloadBucket],
            ) -> Result<Vec<BucketMeasurement>, VerifyError> {
                let scale = match self.active_mod.as_str() {
                    "spike_mod" => {
                        self.spike_calls += 1;
                        // Pass 1 (screen) shows a 35% transient spike; pass 2 (confirm) regresses!
                        if self.spike_calls == 1 { 0.65 } else { 1.03 }
                    }
                    "steady_mod" => 0.80,
                    _ => 1.0,
                };
                Ok(buckets
                    .iter()
                    .map(|b| {
                        let us = (100.0 + b.query_tokens as f64 * 5.0) * scale;
                        BucketMeasurement {
                            bucket_id: b.id.clone(),
                            p50_us: us,
                            sample_us: vec![us],
                            actual_shape: Some((b.batch_seqs, b.query_tokens, b.context_tokens)),
                            output_logits: vec![1.0, 2.0],
                            cupti_events: Vec::new(),
                        }
                    })
                    .collect())
            }
            fn measure_guard_shapes(
                &mut self,
                shapes: &[(usize, usize, usize)],
            ) -> Result<Vec<GuardMeasurement>, VerifyError> {
                Ok(shapes
                    .iter()
                    .map(|&(s, q, c)| GuardMeasurement {
                        batch_seqs: s,
                        query_tokens: q,
                        context_tokens: c,
                        p50_us: 100.0 + q as f64 * 4.0,
                        output_logits: vec![1.0, 2.0],
                    })
                    .collect())
            }
        }

        let tok = || ScalarExpr::var("tokens");
        let base_cand = make_cand("base_m", 'a');
        let single_op_base = verify(
            StepBuilder::new()
                .var("tokens", 16)
                .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 64)
                .output_buf("out_y", OutputRole::Logits, DType::F32, tok() * 64)
                .module("base_m", base_cand.modules["base_m"].clone())
                .op(
                    "op0",
                    OpDecl {
                        params: vec![
                            OpParam {
                                name: "x".to_owned(),
                                kind: ParamKind::Buffer { dtype: DType::F32 },
                                access: ParamAccess::In,
                            },
                            OpParam {
                                name: "y".to_owned(),
                                kind: ParamKind::Buffer { dtype: DType::F32 },
                                access: ParamAccess::Out,
                            },
                        ],
                        implementation: base_cand.implementation,
                    },
                )
                .step_program("main", true, Some(BatchRole::tokens("tokens")), |p| {
                    p.call("op0", |c| c.bufs([("x", "in_x"), ("y", "out_y")]));
                })
                .build(),
        )
        .expect("single_op_base");

        let spike_graph =
            splice_and_verify(single_op_base.graph(), &make_cand("spike_mod", 'b')).unwrap();
        let steady_graph =
            splice_and_verify(single_op_base.graph(), &make_cand("steady_mod", 'c')).unwrap();
        let wl_small = WorkloadSpec::default_synthetic("main", 4, 16, 32);

        let mut spike_side = TransientWholeSide {
            base: single_op_base,
            active_mod: "base_m".to_owned(),
            spike_calls: 0,
        };
        let (rep_confirm, confirmed_steady) = run_bench_suite_with_graphs(
            &mut spike_side,
            &wl_small,
            &[
                ("recipe:transient_spike".to_owned(), spike_graph),
                ("recipe:steady_fast".to_owned(), steady_graph.clone()),
            ],
            &[],
            &BenchConfig::default(),
        )
        .expect("whole-graph confirm fallthrough");
        assert!(rep_confirm.passed);
        assert_eq!(
            spike_side.spike_calls, 2,
            "whole-graph candidate must be re-measured on confirm"
        );
        assert_eq!(rep_confirm.candidates[0].status, "rejected_on_confirm");
        assert_eq!(rep_confirm.candidates[1].status, "accepted");
        assert_eq!(confirmed_steady, steady_graph);
        assert!((rep_confirm.confirmed_speedup_pct - 20.0).abs() < 1e-6);

        // 2. FusePattern recipe (`op_a + op_b -> fused_ab`, pruning `op_a` and `op_b`) paired with
        //    op-level candidates targeting either `fused_ab` or `op_a`.
        let make_unary_cand = |op_name: &str, mod_name: &str, ch: char| Candidate {
            target: CandidateTarget::Op(op_name.to_owned()),
            provenance: CandidateProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_120".to_owned(),
                repro_cmd: "build".to_owned(),
            },
            modules: BTreeMap::from([(
                mod_name.to_owned(),
                ModuleDecl {
                    sha256: std::iter::repeat_n(ch, 64).collect(),
                    source: format!("{mod_name}.cubin"),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )]),
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: mod_name.to_owned(),
                        entry: "k_u".to_owned(),
                    },
                    grid: [tok(), ScalarExpr::constant(1), ScalarExpr::constant(1)],
                    block: [32, 1, 1],
                    shared_mem: ScalarExpr::constant(0),
                    cluster: None,
                    pdl: false,
                    when: None,
                    args: vec![
                        LaunchArg::Param {
                            name: "src".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "dst".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ],
                }],
            },
        };
        let unary_params = vec![
            OpParam {
                name: "src".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::In,
            },
            OpParam {
                name: "dst".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: ParamAccess::Out,
            },
        ];
        let base_a = make_unary_cand("op_a", "base_ab", 'a');
        let base_b = make_unary_cand("op_b", "base_ab", 'a');
        let two_op_base = verify(
            StepBuilder::new()
                .var("tokens", 16)
                .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 64)
                .output_buf("out_y", OutputRole::Logits, DType::F32, tok() * 64)
                .workspace("ws_mid", DType::F32, tok() * 64)
                .module("base_ab", base_a.modules["base_ab"].clone())
                .op(
                    "op_a",
                    OpDecl {
                        params: unary_params.clone(),
                        implementation: base_a.implementation,
                    },
                )
                .op(
                    "op_b",
                    OpDecl {
                        params: unary_params.clone(),
                        implementation: base_b.implementation,
                    },
                )
                .step_program("main", true, Some(BatchRole::tokens("tokens")), |p| {
                    p.call("op_a", |c| c.bufs([("src", "in_x"), ("dst", "ws_mid")]));
                    p.call("op_b", |c| c.bufs([("src", "ws_mid"), ("dst", "out_y")]));
                })
                .build(),
        )
        .expect("two_op_base");

        let fused_ref = make_unary_cand("fused_ab", "fused_ref_mod", 'd');
        let fuse_recipe = StepRecipe {
            name: "fuse_ab".to_owned(),
            description: "Fuse op_a + op_b into fused_ab".to_owned(),
            transforms: vec![RecipeTransform::FusePattern(Box::new(FusePatternSpec {
                program: "main".to_owned(),
                op_sequence: vec!["op_a".to_owned(), "op_b".to_owned()],
                fused_op: "fused_ab".to_owned(),
                params: unary_params,
                arg_bindings: BTreeMap::from([
                    (
                        "src".to_owned(),
                        PatternArgBinding::FromCall {
                            step_offset: 0,
                            param: "src".to_owned(),
                        },
                    ),
                    (
                        "dst".to_owned(),
                        PatternArgBinding::FromCall {
                            step_offset: 1,
                            param: "dst".to_owned(),
                        },
                    ),
                ]),
                provenance: fused_ref.provenance.clone(),
                modules: fused_ref.modules.clone(),
                implementation: fused_ref.implementation.clone(),
                all_occurrences: true,
            }))],
        };
        let compiled_fuse =
            compile_recipe(two_op_base.graph(), &fuse_recipe, None).expect("compile fuse recipe");
        assert!(!compiled_fuse.graph().ops.contains_key("op_a"));
        assert!(compiled_fuse.graph().ops.contains_key("fused_ab"));

        #[derive(Clone, Copy)]
        enum FuseMode {
            BadMath,
            FastGood,
            NeutralRecipe,
        }

        struct FuseFakeSide {
            base: VerifiedStepGraph,
            active_mods: Vec<String>,
            mode: FuseMode,
        }

        impl BenchSide for FuseFakeSide {
            fn target_sm(&self) -> String {
                "sm_120".to_owned()
            }
            fn profile_name(&self) -> String {
                "ref".to_owned()
            }
            fn base_graph(&self) -> &VerifiedStepGraph {
                &self.base
            }
            fn model_bounds(&self) -> (usize, usize, usize) {
                (4, 16, 32)
            }
            fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), VerifyError> {
                self.active_mods = graph.graph().modules.keys().cloned().collect();
                Ok(())
            }
            fn measure_workload(
                &mut self,
                buckets: &[WorkloadBucket],
            ) -> Result<Vec<BucketMeasurement>, VerifyError> {
                let (scale, bad) = if self.active_mods.iter().any(|m| m == "fast_fused_mod") {
                    (0.65, false)
                } else if self.active_mods.iter().any(|m| m == "fused_ref_mod") {
                    match self.mode {
                        FuseMode::BadMath => (0.75, true),
                        FuseMode::FastGood => (0.80, false),
                        FuseMode::NeutralRecipe => (1.0, false),
                    }
                } else if self.active_mods.iter().any(|m| m == "opt_a_mod") {
                    (0.90, false)
                } else {
                    (1.0, false)
                };
                Ok(buckets
                    .iter()
                    .map(|b| {
                        let us = (100.0 + b.query_tokens as f64 * 5.0) * scale;
                        BucketMeasurement {
                            bucket_id: b.id.clone(),
                            p50_us: us,
                            sample_us: vec![us],
                            actual_shape: Some((b.batch_seqs, b.query_tokens, b.context_tokens)),
                            output_logits: if bad {
                                vec![77.0, -77.0]
                            } else {
                                vec![1.0, 2.0]
                            },
                            cupti_events: Vec::new(),
                        }
                    })
                    .collect())
            }
            fn measure_guard_shapes(
                &mut self,
                shapes: &[(usize, usize, usize)],
            ) -> Result<Vec<GuardMeasurement>, VerifyError> {
                Ok(shapes
                    .iter()
                    .map(|&(s, q, c)| GuardMeasurement {
                        batch_seqs: s,
                        query_tokens: q,
                        context_tokens: c,
                        p50_us: 100.0 + q as f64 * 4.0,
                        output_logits: vec![1.0, 2.0],
                    })
                    .collect())
            }
        }

        let cand_fast_fused = make_unary_cand("fused_ab", "fast_fused_mod", 'e');
        let cand_opt_a = make_unary_cand("op_a", "opt_a_mod", 'f');
        let cand_missing = make_unary_cand("does_not_exist", "missing_mod", '1');

        // (2a) Recipe fails correctness + candidate targets recipe-introduced `fused_ab`:
        //      must return FAIL report (NOT Err / INCONCLUSIVE)!
        let mut side_2a = FuseFakeSide {
            base: two_op_base.clone(),
            active_mods: Vec::new(),
            mode: FuseMode::BadMath,
        };
        let (rep_2a, conf_2a) = run_bench_suite_with_graphs(
            &mut side_2a,
            &wl_small,
            &[("recipe:fuse_ab".to_owned(), compiled_fuse.clone())],
            &[("fast_fused".to_owned(), cand_fast_fused.clone())],
            &BenchConfig::default(),
        )
        .expect("failed recipe + fused-op candidate must not abort with VerifyError");
        assert!(!rep_2a.passed, "broken recipe must produce FAIL verdict");
        assert_eq!(rep_2a.candidates[0].status, "rejected_correctness");
        assert_eq!(rep_2a.candidates[1].status, "rejected_on_confirm");
        assert_eq!(conf_2a, two_op_base);

        // (2b) Recipe accepted (pruning `op_a`) + candidate targets `op_a`:
        //      must screen `op_a` against base cleanly without crashing!
        let mut side_2b = FuseFakeSide {
            base: two_op_base.clone(),
            active_mods: Vec::new(),
            mode: FuseMode::FastGood,
        };
        let (rep_2b, conf_2b) = run_bench_suite_with_graphs(
            &mut side_2b,
            &wl_small,
            &[("recipe:fuse_ab".to_owned(), compiled_fuse.clone())],
            &[("opt_a".to_owned(), cand_opt_a)],
            &BenchConfig::default(),
        )
        .expect("accepted fusing recipe + base-op candidate must not abort with VerifyError");
        assert!(rep_2b.passed);
        assert_eq!(rep_2b.candidates[0].status, "accepted");
        assert_eq!(rep_2b.candidates[1].status, "rejected_no_gain");
        assert_eq!(conf_2b, compiled_fuse);

        // (2c) Neutral structural fuse recipe (`rejected_no_gain`) + fast candidate for `fused_ab`:
        //      composes onto recipe and confirms +35% speedup against `two_op_base`!
        let mut side_2c = FuseFakeSide {
            base: two_op_base.clone(),
            active_mods: Vec::new(),
            mode: FuseMode::NeutralRecipe,
        };
        let (rep_2c, conf_2c) = run_bench_suite_with_graphs(
            &mut side_2c,
            &wl_small,
            &[("recipe:fuse_ab".to_owned(), compiled_fuse.clone())],
            &[("fast_fused".to_owned(), cand_fast_fused)],
            &BenchConfig::default(),
        )
        .expect("neutral fuse recipe + fast fused candidate must compose cleanly");
        assert!(rep_2c.passed);
        assert_eq!(rep_2c.candidates[0].status, "rejected_no_gain");
        assert_eq!(rep_2c.candidates[1].status, "accepted");
        assert!((rep_2c.confirmed_speedup_pct - 35.0).abs() < 1e-6);
        assert!(conf_2c.graph().modules.contains_key("fast_fused_mod"));

        // (2d) Candidate targeting an op absent from BOTH base and recipe still returns VerifyError.
        let mut side_2d = FuseFakeSide {
            base: two_op_base,
            active_mods: Vec::new(),
            mode: FuseMode::FastGood,
        };
        assert!(
            run_bench_suite_with_graphs(
                &mut side_2d,
                &wl_small,
                &[("recipe:fuse_ab".to_owned(), compiled_fuse)],
                &[("missing".to_owned(), cand_missing)],
                &BenchConfig::default(),
            )
            .is_err(),
            "truly unmatchable candidate must still return VerifyError"
        );
    }
}
