//! `veriengine bench` subcommand: in-situ GPU benchmarking with subprocess sandbox pre-screening,
//! independent real KV prefixes, 8x L2 cache flush, runtime-`dlopen` CUPTI kernel timing,
//! baseline noise self-calibration, minimal `when` interval DP solver, greedy whole-graph
//! `confirm`, full-range tail `guard`, CUPTI bottleneck/ROI analysis, and `BenchLatencyTable`
//! export.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::time::Instant;

use veriengine_bench::{
    BenchConfig, BenchSide, BucketMeasurement, GuardMeasurement, ProfileKernelEvent,
    WorkloadBucket, WorkloadSpec, median_f64, parse_workload_toml, run_bench_suite_with_graphs,
};
use veriengine_cuda::debug::L2CacheFlusher;
use veriengine_cuda::{CacheSession, CacheSessionConfig, CuptiSession, KernelTimingRecord};
use veriengine_opt::{OpCandidate, apply_patch, compile_recipe, load_recipe_file};
use veriengine_pool::{Lease, StateSpec};
use veriengine_runtime::{
    GpuModelRunner, ModelRuntimeBundle, load_gpu_model_runner_on_device, map_pool_err,
};
use veriengine_step::{
    Diagnostic, StepGraph, VerifiedStepGraph, graph_ir, verify_swap_graph_compatible,
};
use veriengine_verify::{CommandReport, FactLine, SandboxOutcome, Verdict};

use crate::debug_driver::BenchStateSnapshot;
use crate::sandbox::run_candidate_sandbox_subprocess;

use super::BenchArgs;
use super::resolve::{load_candidate_file, read_text_file, resolve_command_graph};

/// Live GPU implementation of [`BenchSide`] over [`GpuModelRunner`], switching graphs in-place
/// via `swap_graph` (zero weight disk reads), preparing independent physical KV prefixes per
/// sequence, flushing 8x L2 before every timed iteration, and capturing runtime CUPTI timestamps.
pub struct GpuBenchSide<'r, 'b> {
    runner: &'r mut GpuModelRunner<'b>,
    base_graph: VerifiedStepGraph,
    target_sm: String,
    profile_name: String,
    warmup: usize,
    samples: usize,
    l2_flusher: Option<L2CacheFlusher>,
    last_l2_flush_bytes: usize,
    cupti_source: String,
}

impl<'r, 'b> GpuBenchSide<'r, 'b> {
    /// Wraps an initialized [`GpuModelRunner`] for in-situ benchmarking.
    pub fn new(
        runner: &'r mut GpuModelRunner<'b>,
        base_graph: VerifiedStepGraph,
        target_sm: String,
        profile_name: String,
        warmup: usize,
        samples: usize,
    ) -> Self {
        Self {
            runner,
            base_graph,
            target_sm,
            profile_name,
            warmup,
            samples: samples.max(1),
            l2_flusher: None,
            last_l2_flush_bytes: 0,
            cupti_source: "none".to_owned(),
        }
    }

    /// Bytes flushed during the most recent 8x L2 flush call.
    #[must_use]
    pub const fn last_l2_flush_bytes(&self) -> usize {
        self.last_l2_flush_bytes
    }

    /// Timestamp source reported by the most recent CUPTI capture (`hw_event_system`,
    /// `activity_software`, or `none`).
    #[must_use]
    pub fn cupti_source(&self) -> &str {
        &self.cupti_source
    }

    fn effective_max_seqs(&self) -> usize {
        effective_max_batch_seqs(
            self.runner.bundle().max_batch_seqs,
            self.runner.bundle().per_seq_slots,
            !self.runner.state_layout().per_seq_states.is_empty(),
        )
    }

    fn measure_single_shape(
        &mut self,
        bucket_id: &str,
        is_single_token_step: bool,
        req_seqs: usize,
        req_query_tokens: usize,
        req_context_tokens: usize,
    ) -> Result<BucketMeasurement, Diagnostic> {
        let max_seqs = self.effective_max_seqs();
        let max_tokens = self.runner.bundle().max_batch_tokens.max(1);
        let max_ctx = self
            .runner
            .bundle()
            .package
            .capabilities()
            .max_context_tokens
            .max(1);
        let vocab = self.runner.bundle().vocab_size.max(2);

        let batch_seqs = req_seqs.clamp(1, max_seqs);
        let query_tokens = if is_single_token_step {
            batch_seqs.min(max_tokens)
        } else {
            req_query_tokens.clamp(batch_seqs, max_tokens)
        };
        let actual_seqs = batch_seqs.min(query_tokens);
        let max_q_per_seq = query_tokens.div_ceil(actual_seqs);

        // Compute max context per sequence that safely fits the available KV pool with
        // strictly independent physical pages per sequence (zero shared prefix pages!).
        let has_paged = !self.runner.state_layout().paged_states.is_empty();
        let tokens_per_page = self.runner.state_layout().primary_tpp.unwrap_or(1).max(1);
        let pool_pages = match self
            .runner
            .cuda_engine()
            .state_pools()
            .paged_pool()
            .map(veriengine_cuda::VmmStatePool::layout)
        {
            Some(veriengine_cuda::VmmStateLayout::Paged { total_pages, .. })
                if *total_pages > 0 =>
            {
                *total_pages
            }
            _ => self.runner.bundle().kv_pool_pages.max(1),
        } as usize;
        let ctx_tokens = if has_paged {
            let pages_needed_for_query = max_q_per_seq.div_ceil(tokens_per_page);
            if actual_seqs.saturating_mul(pages_needed_for_query) > pool_pages {
                return Err(Diagnostic::caller_api(
                    format!("bench.bucket.{bucket_id}.kv_pool_pages"),
                    format!(
                        ">= {} pages ({actual_seqs} seqs * {pages_needed_for_query} pages/seq)",
                        actual_seqs.saturating_mul(pages_needed_for_query)
                    ),
                    format!("{pool_pages} pages"),
                    "kv_pool_pages too small to allocate independent physical prefixes for benchmark bucket",
                ));
            }
            let max_pages_per_seq_budget = (pool_pages / actual_seqs).max(1);
            let pool_ctx_cap = max_pages_per_seq_budget.saturating_mul(tokens_per_page);
            let clamped = req_context_tokens
                .clamp(max_q_per_seq, max_ctx)
                .min(pool_ctx_cap);
            if clamped < req_context_tokens.min(max_ctx) {
                eprintln!(
                    "[veriengine bench] warning: bucket `{bucket_id}` clamped context_tokens {req_context_tokens} -> {clamped} to fit {actual_seqs} independent leases in {pool_pages} KV pool pages"
                );
            }
            clamped
        } else {
            req_context_tokens.clamp(max_q_per_seq, max_ctx)
        };
        let prefix_len = ctx_tokens.saturating_sub(max_q_per_seq);

        let mut session = CacheSession::open(
            self.runner.cuda_engine().state_pools_arc(),
            CacheSessionConfig::ephemeral(),
        )?;
        // 1. Allocate strictly independent physical KV leases per sequence.
        let mut leases: Vec<Lease> = Vec::with_capacity(actual_seqs);
        for _ in 0..actual_seqs {
            let (lease, plan) = self
                .runner
                .pool()
                .lease(session.cache_mut(), ctx_tokens)
                .map_err(map_pool_err)?;
            self.runner.cuda_engine().apply_copy_plan_async(&plan)?;
            leases.push(lease);
        }

        // 2. Populate each independent sequence's KV prefix using deterministic real tokens.
        if prefix_len > 0 {
            for (seq_idx, lease) in leases.iter_mut().enumerate() {
                let prefix_toks = deterministic_tokens(seq_idx, 0, prefix_len, vocab);
                let _ = self.runner.ingest_prompt_chunks(lease, &prefix_toks, 0)?;
            }
        }

        // Snapshot mutable PerSeq / Carry state after prefix population so every warmup and
        // timed iteration starts from identical writable state.
        let per_seq_names = self.runner.state_layout().per_seq_states.clone();
        let state_snapshot =
            BenchStateSnapshot::capture(self.runner.cuda_engine(), &per_seq_names, &leases)?;

        // 3. Build the exact step batch for this bucket.
        let lease_refs: Vec<&Lease> = leases.iter().collect();
        let owned_chunks: Vec<Vec<u32>>;
        let batch = if is_single_token_step {
            let toks: Vec<u32> = (0..actual_seqs)
                .map(|s| deterministic_token(s, prefix_len, vocab))
                .collect();
            let positions: Vec<u32> = vec![prefix_len as u32; actual_seqs];
            self.runner
                .build_single_token_batch(&lease_refs, &toks, &positions)
        } else {
            let base_q = query_tokens / actual_seqs;
            let rem_q = query_tokens % actual_seqs;
            owned_chunks = (0..actual_seqs)
                .map(|s| {
                    let q = base_q + usize::from(s < rem_q);
                    deterministic_tokens(s, prefix_len, q, vocab)
                })
                .collect();
            let chunk_refs: Vec<(&[u32], usize)> = owned_chunks
                .iter()
                .map(|c| (c.as_slice(), prefix_len))
                .collect();
            self.runner
                .build_multi_prompt_batch(&lease_refs, &chunk_refs)
        };

        // 4. Warmup runs: capture CUDA Graph under CUPTI on the final warmup pass so
        //    `sample_idx == 0` replays an already-attributed graph with zero capture skew.
        for w_idx in 0..self.warmup {
            state_snapshot.restore(self.runner.cuda_engine())?;
            let capture_warmup_cupti = w_idx + 1 == self.warmup;
            let cupti_session = if capture_warmup_cupti {
                CuptiSession::start(self.runner.cuda_engine()).ok()
            } else {
                None
            };
            let res = self.runner.exec_batch_logits(&batch);
            if let Some(cupti) = cupti_session {
                let _ = cupti.finish(self.runner.cuda_engine());
            }
            let _ = res?;
        }

        // 5. Timed runs with state restoration + 8x L2 cache flush + CUPTI timing.
        let mut sample_us = Vec::with_capacity(self.samples);
        let mut repr_logits = Vec::new();
        let mut repr_events = Vec::new();
        if self.l2_flusher.is_none() {
            self.l2_flusher = Some(L2CacheFlusher::new(std::sync::Arc::clone(
                self.runner.cuda_engine().context(),
            ))?);
        }

        for sample_idx in 0..self.samples {
            state_snapshot.restore(self.runner.cuda_engine())?;
            if let Some(ref mut flusher) = self.l2_flusher {
                self.last_l2_flush_bytes = flusher.flush(self.runner.cuda_engine())?;
            }

            let cupti_session = CuptiSession::start(self.runner.cuda_engine()).ok();
            let wall_t0 = Instant::now();
            let exec_res = self.runner.exec_batch_logits(&batch);
            let wall_us = wall_t0.elapsed().as_secs_f64() * 1e6;

            let cupti_capture =
                cupti_session.and_then(|cupti| cupti.finish(self.runner.cuda_engine()).ok());
            let logits_rows = exec_res?;

            let mut measured_us = wall_us;
            if let Some(capture) = cupti_capture {
                self.cupti_source = capture.timestamp_source.as_str().to_owned();
                if let Some(gpu_us) = cupti_span_us(&capture.records) {
                    measured_us = gpu_us;
                }
                if sample_idx == 0 {
                    repr_events = capture
                        .records
                        .iter()
                        .map(kernel_timing_to_profile_event)
                        .collect();
                }
            }

            sample_us.push(measured_us);
            if sample_idx == 0 {
                // Concatenate ALL sequences' logits so grid-truncation bugs on seq >= 1 are caught.
                repr_logits = logits_rows.into_iter().flatten().collect();
            }
        }

        drop(leases);
        let _ = self
            .runner
            .pool()
            .poll(session.cache_mut())
            .map_err(map_pool_err)?;
        session.shutdown()?;

        let p50 = median_f64(&sample_us);
        Ok(BucketMeasurement {
            bucket_id: bucket_id.to_owned(),
            p50_us: p50,
            sample_us,
            actual_shape: Some((actual_seqs, query_tokens, ctx_tokens)),
            output_logits: repr_logits,
            cupti_events: repr_events,
        })
    }
}

impl BenchSide for GpuBenchSide<'_, '_> {
    fn target_sm(&self) -> String {
        self.target_sm.clone()
    }

    fn profile_name(&self) -> String {
        self.profile_name.clone()
    }

    fn base_graph(&self) -> &VerifiedStepGraph {
        &self.base_graph
    }

    fn model_bounds(&self) -> (usize, usize, usize) {
        (
            self.effective_max_seqs(),
            self.runner.bundle().max_batch_tokens.max(1),
            self.runner
                .bundle()
                .package
                .capabilities()
                .max_context_tokens
                .max(1),
        )
    }

    fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), Diagnostic> {
        let roots = self.runner.bundle().artifact_roots.clone();
        self.runner
            .cuda_engine_mut()
            .swap_graph(graph.clone(), &roots)
    }

    fn measure_workload(
        &mut self,
        buckets: &[WorkloadBucket],
    ) -> Result<Vec<BucketMeasurement>, Diagnostic> {
        let mut out = Vec::with_capacity(buckets.len());
        for b in buckets {
            out.push(self.measure_single_shape(
                &b.id,
                b.is_single_token_step,
                b.batch_seqs,
                b.query_tokens,
                b.context_tokens,
            )?);
        }
        Ok(out)
    }

    fn measure_guard_shapes(
        &mut self,
        shapes: &[(usize, usize, usize)],
    ) -> Result<Vec<GuardMeasurement>, Diagnostic> {
        let mut out = Vec::with_capacity(shapes.len());
        for (idx, &(s, q, c)) in shapes.iter().enumerate() {
            let is_single = s == q;
            let m = self.measure_single_shape(&format!("guard_{idx}"), is_single, s, q, c)?;
            out.push(GuardMeasurement {
                batch_seqs: s,
                query_tokens: q,
                context_tokens: c,
                p50_us: m.p50_us,
                output_logits: m.output_logits,
            });
        }
        Ok(out)
    }
}

pub(super) fn exec_bench(
    bundle: &ModelRuntimeBundle,
    args: &BenchArgs,
    eager: bool,
    device_ordinal: i32,
    start: Instant,
) -> Result<CommandReport, Diagnostic> {
    let (base_verified, resolved_profile) = resolve_command_graph(
        bundle.package.as_ref(),
        args.profile.as_deref(),
        args.graph.as_deref(),
        None,
    )?;

    let mut used_cand_names: BTreeSet<String> = BTreeSet::new();
    let mut whole_graph_candidates: Vec<(String, VerifiedStepGraph)> = Vec::new();
    if let Some(ref recipe_path) = args.recipe {
        let recipe = load_recipe_file(recipe_path)?;
        let recipe_dir = recipe_path.parent().unwrap_or_else(|| Path::new("."));
        let compiled =
            compile_recipe(base_verified.graph(), &recipe, Some(recipe_dir)).map_err(|e| {
                Diagnostic::verify(
                    recipe_path.display().to_string(),
                    "valid compiled StepRecipe",
                    format!("{} errors", e.len()),
                    e.to_string(),
                )
            })?;
        verify_swap_graph_compatible(base_verified.graph(), compiled.graph()).map_err(|e| {
            Diagnostic::verify(
                recipe_path.display().to_string(),
                "swap_graph-compatible StepRecipe",
                format!("{} errors", e.len()),
                e.to_string(),
            )
        })?;
        if let Some(ref prof) = resolved_profile {
            prof.check_graph_target_sm(&compiled).map_err(|e| {
                Diagnostic::verify(
                    recipe_path.display().to_string(),
                    format!(
                        "StepRecipe compatible with profile target_sm `{}`",
                        prof.target_sm
                    ),
                    format!("{} errors", e.len()),
                    e.to_string(),
                )
            })?;
        }
        let recipe_name = recipe_candidate_name(&recipe.name, recipe_path);
        used_cand_names.insert(recipe_name.clone());
        whole_graph_candidates.push((recipe_name, compiled));
    }

    let target_sm = resolved_profile
        .as_ref()
        .map(|p| p.target_sm.clone())
        .or_else(|| {
            graph_ir(base_verified.graph())
                .modules
                .first()
                .map(|m| m.target_sm.clone())
        })
        .unwrap_or_else(|| "unknown".to_owned());
    let profile_name = resolved_profile
        .as_ref()
        .map(|p| p.name.clone())
        .unwrap_or_else(|| bundle.package.package_id().to_owned());

    let workload = if let Some(ref wl_path) = args.workload {
        let raw = read_text_file(
            wl_path,
            "readable workload.toml",
            "failed to read --workload file",
        )?;
        parse_workload_toml(&raw, &wl_path.display().to_string())?
    } else {
        let default_prog = graph_ir(base_verified.graph())
            .programs
            .iter()
            .find(|p| matches!(p.kind, veriengine_step::ProgramKind::Step { .. }))
            .map(|p| p.name.as_str())
            .unwrap_or("step");
        let caps = bundle.package.capabilities();
        let has_per_seq = has_per_seq_state(&veriengine_contract::state_specs_from_graph(
            base_verified.graph(),
        ));
        let max_seqs =
            effective_max_batch_seqs(bundle.max_batch_seqs, bundle.per_seq_slots, has_per_seq);
        WorkloadSpec::default_synthetic(
            default_prog,
            max_seqs,
            bundle.max_batch_tokens.max(1),
            caps.max_context_tokens.max(1),
        )
    };

    let mut facts: Vec<FactLine> = Vec::new();
    let mut safe_candidates: Vec<(String, OpCandidate)> = Vec::new();
    let mut sandbox_rejected: Vec<(String, SandboxOutcome)> = Vec::new();
    let recipe_graph_opt = whole_graph_candidates.first().map(|(_, g)| g.graph());

    // 1. Subprocess sandbox pre-screening for every candidate (zero parent CUDA poisoning).
    for cand_path in &args.candidate {
        let base_stem = cand_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("candidate");
        let mut cand_name = base_stem.to_owned();
        let mut suffix = 2usize;
        while !used_cand_names.insert(cand_name.clone()) {
            cand_name = format!("{base_stem}_{suffix}");
            suffix += 1;
        }
        let cand = load_candidate_file(cand_path)?;
        if !args.skip_sandbox {
            let sandbox_base_graph =
                select_sandbox_base_graph(base_verified.graph(), recipe_graph_opt, &cand);
            let sb = run_candidate_sandbox_subprocess(
                sandbox_base_graph,
                cand_path,
                &bundle.artifact_roots,
                device_ordinal,
                args.sandbox_timeout_secs,
                None,
            )?;
            match sb.outcome {
                SandboxOutcome::Passed { shapes_tested } => {
                    facts.push(
                        FactLine::new("sandbox", Some(sb.duration_ms))
                            .field("candidate", &cand_name)
                            .field("status", "passed")
                            .field("shapes", shapes_tested),
                    );
                }
                other => {
                    facts.push(
                        FactLine::new("sandbox", Some(sb.duration_ms))
                            .field("candidate", &cand_name)
                            .field("status", "rejected"),
                    );
                    sandbox_rejected.push((cand_name, other));
                    continue;
                }
            }
        }
        safe_candidates.push((cand_name, cand));
    }

    // 2. Load GpuModelRunner once on the true baseline graph (weights streamed once;
    //    recipes and candidates are switched in-place via `swap_graph`).
    let load_t0 = Instant::now();
    let mut runner = load_gpu_model_runner_on_device(
        bundle,
        Some(base_verified.clone()),
        eager,
        device_ordinal,
    )?;
    let (ws_arena, ws_unshared) = runner.cuda_engine().workspace_memory_stats();
    facts.push(
        FactLine::new("engine", Some(load_t0.elapsed().as_millis() as u64))
            .field("target_sm", &target_sm)
            .field("ws_unshared_bytes", ws_unshared)
            .field("ws_arena_bytes", ws_arena),
    );

    let bench_t0 = Instant::now();
    let mut side = GpuBenchSide::new(
        &mut runner,
        base_verified,
        target_sm,
        profile_name,
        args.warmup,
        args.samples,
    );
    let serving = bundle.package.serving_bindings();
    let first_role = serving.program_batches.values().next();
    let when_var = args
        .when_var
        .clone()
        .or_else(|| first_role.map(|r| r.tokens_var.clone()));
    let when_var_is_seqs = when_var.as_deref().is_some_and(|w| {
        serving
            .program_batches
            .values()
            .any(|r| r.seqs_var.as_deref() == Some(w))
    });
    let bench_cfg = BenchConfig {
        correctness_max_abs: args.correctness_max_abs,
        guard_max_regression_ratio: args.guard_max_regression,
        when_var,
        when_var_is_seqs,
        ..BenchConfig::default()
    };
    let (report, confirmed_graph) = run_bench_suite_with_graphs(
        &mut side,
        &workload,
        &whole_graph_candidates,
        &safe_candidates,
        &bench_cfg,
    )?;
    let bench_ms = bench_t0.elapsed().as_millis() as u64;

    facts.push(
        FactLine::new("bench", Some(bench_ms))
            .field("buckets", workload.buckets.len())
            .field(
                "baseline_gpu_s",
                format!("{:.6}", report.baseline_gpu_seconds),
            )
            .field(
                "noise_gpu_s",
                format!("{:.6}", report.baseline_noise_gpu_seconds),
            )
            .field(
                "confirmed_gpu_s",
                format!("{:.6}", report.confirmed_gpu_seconds),
            )
            .field(
                "speedup_pct",
                format!("{:.2}", report.confirmed_speedup_pct),
            )
            .field("l2_flush_bytes", side.last_l2_flush_bytes())
            .field("cupti_source", side.cupti_source()),
    );

    for cand in &report.candidates {
        facts.push(
            FactLine::new("candidate", None)
                .field("name", &cand.name)
                .field("status", cand.status.as_str())
                .field("speedup_pct", format!("{:.2}", cand.speedup_pct))
                .field("max_abs_diff", format!("{:.3e}", cand.max_abs_diff)),
        );
    }
    for interval in &report.when_intervals {
        facts.push(
            FactLine::new("when_tile", None)
                .field("var", &interval.var)
                .field("range", format!("{}..={}", interval.min, interval.max))
                .field("winner", &interval.winner),
        );
    }
    for gap in &report.gap_warnings {
        facts.push(
            FactLine::new("shape_gap_warning", None)
                .field("var", &gap.var)
                .field("low", gap.low)
                .field("high", gap.high)
                .field("ratio", format!("{:.2}", gap.ratio)),
        );
    }
    facts.push(
        FactLine::new("guard", None)
            .field("shapes", report.guard.shapes_checked)
            .field(
                "max_ratio",
                format!("{:.3}", report.guard.worst_regression_ratio),
            )
            .field("passed", report.guard.passed),
    );
    facts.push(
        FactLine::new("profile_summary", None)
            .field("kernels", report.profile_summary.kernel_count)
            .field(
                "bubble_pct",
                format!("{:.2}", report.profile_summary.bubble_pct),
            )
            .field(
                "overlap_factor",
                format!("{:.2}", report.profile_summary.overlap_factor),
            ),
    );

    if let Some(ref table_path) = args.export_table {
        write_json_pretty(table_path, &report.latency_table, "export_table")?;
        facts.push(
            FactLine::new("export_table", None)
                .field("path", table_path.display().to_string())
                .field("entries", report.latency_table.entries.len()),
        );
    }
    if let Some(ref out_graph_path) = args.out_graph {
        write_json_pretty(out_graph_path, confirmed_graph.graph(), "out_graph")?;
        facts.push(
            FactLine::new("out_graph", None)
                .field("path", out_graph_path.display().to_string())
                .field("digest", confirmed_graph.digest_hex()),
        );
    }
    if let Some(ref ps_path) = args.out_profile_summary {
        write_json_pretty(ps_path, &report.profile_summary, "out_profile_summary")?;
    }

    let verdict = if report.passed && sandbox_rejected.is_empty() {
        Verdict::Pass
    } else {
        Verdict::Fail
    };
    let summary = format!(
        "bench completed: baseline={:.6}s confirmed={:.6}s speedup={:+.2}% guard={} sandbox_rejected={}",
        report.baseline_gpu_seconds,
        report.confirmed_gpu_seconds,
        report.confirmed_speedup_pct,
        report.guard.passed,
        sandbox_rejected.len(),
    );

    Ok(CommandReport {
        command: "bench".to_owned(),
        verdict,
        summary,
        facts,
        total_duration_ms: Some(start.elapsed().as_millis() as u64),
        details: serde_json::json!({
            "bench": report,
            "sandbox_rejected": sandbox_rejected,
            "confirmed_graph_digest": confirmed_graph.digest_hex(),
        }),
    })
}

fn write_json_pretty<T: serde::Serialize>(
    path: &Path,
    value: &T,
    label: &str,
) -> Result<(), Diagnostic> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            Diagnostic::caller_api(
                parent.display().to_string(),
                format!("creatable directory for --{label}"),
                err.to_string(),
                "failed to create output directory",
            )
        })?;
    }
    let text = serde_json::to_string_pretty(value).map_err(|err| {
        Diagnostic::verify(
            label,
            "serializable JSON artifact",
            err.to_string(),
            "failed to serialize JSON output",
        )
    })?;
    fs::write(path, text).map_err(|err| {
        Diagnostic::caller_api(
            path.display().to_string(),
            format!("writable JSON path for --{label}"),
            err.to_string(),
            "failed to write JSON artifact",
        )
    })
}

fn deterministic_token(seq_idx: usize, pos: usize, vocab: usize) -> u32 {
    let modulo = vocab.saturating_sub(1).max(1);
    let val = (seq_idx
        .wrapping_mul(131)
        .wrapping_add(pos.wrapping_mul(17))
        .wrapping_add(1))
        % modulo;
    (val + 1) as u32
}

fn deterministic_tokens(seq_idx: usize, start_pos: usize, len: usize, vocab: usize) -> Vec<u32> {
    (0..len)
        .map(|i| deterministic_token(seq_idx, start_pos + i, vocab))
        .collect()
}

fn cupti_span_us(records: &[KernelTimingRecord]) -> Option<f64> {
    let mut min_start = u64::MAX;
    let mut max_end = 0u64;
    for r in records {
        if r.start_ns > 0 && r.end_ns >= r.start_ns {
            min_start = min_start.min(r.start_ns);
            max_end = max_end.max(r.end_ns);
        }
    }
    if min_start < u64::MAX && max_end > min_start {
        Some((max_end - min_start) as f64 / 1000.0)
    } else {
        None
    }
}

fn has_per_seq_state(specs: &[StateSpec]) -> bool {
    specs
        .iter()
        .any(|spec| matches!(spec, StateSpec::PerSeq { .. }))
}

/// Computes the maximum concurrently benchmarkable sequences across `measure_single_shape`,
/// `model_bounds`, and default synthetic workload generation:
/// - Models without `PerSeq` state (`!has_per_seq`) are bounded solely by `max_batch_seqs.max(1)`
///   (even when `per_seq_slots == 0`).
/// - Models with `PerSeq` state permanently reserve slot `0` as `NULL_SLOT_ID`, leaving
///   `per_seq_slots.saturating_sub(1)` usable slots.
fn effective_max_batch_seqs(max_batch_seqs: usize, per_seq_slots: u32, has_per_seq: bool) -> usize {
    if has_per_seq {
        let usable_slots = (per_seq_slots as usize).saturating_sub(1).max(1);
        max_batch_seqs.min(usable_slots).max(1)
    } else {
        max_batch_seqs.max(1)
    }
}

fn select_sandbox_base_graph<'a>(
    base: &'a StepGraph,
    recipe_graph: Option<&'a StepGraph>,
    candidate: &OpCandidate,
) -> &'a StepGraph {
    if let Some(rec) = recipe_graph
        && apply_patch(rec, &candidate.op, &candidate.patch).is_ok()
    {
        return rec;
    }
    base
}

fn recipe_candidate_name(recipe_name: &str, recipe_path: &Path) -> String {
    let trimmed = recipe_name.trim();
    let label = if !trimmed.is_empty() {
        trimmed
    } else {
        recipe_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("recipe")
    };
    format!("recipe:{label}")
}

fn kernel_timing_to_profile_event(r: &KernelTimingRecord) -> ProfileKernelEvent {
    ProfileKernelEvent {
        program_name: r.program_name.clone(),
        call_idx: r.call_idx,
        op_name: r.op_name.clone(),
        lane: r.lane,
        kernel_name: r.kernel_name.clone(),
        start_ns: r.start_ns,
        end_ns: r.end_ns,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_max_batch_seqs_handles_non_per_seq_and_reserved_null_slot() {
        // Pure Paged-KV model (no PerSeq state, per_seq_slots == 0) must NOT clamp to 1!
        assert_eq!(effective_max_batch_seqs(8, 0, false), 8);
        assert_eq!(effective_max_batch_seqs(32, 0, false), 32);
        // Unused small per_seq_slots must also not clamp when has_per_seq == false.
        assert_eq!(effective_max_batch_seqs(16, 2, false), 16);
        assert_eq!(effective_max_batch_seqs(0, 0, false), 1);

        // Model with PerSeq state reserves slot 0 as NULL_SLOT_ID -> usable = per_seq_slots - 1.
        assert_eq!(effective_max_batch_seqs(8, 8, true), 7);
        assert_eq!(effective_max_batch_seqs(16, 4, true), 3);
        assert_eq!(effective_max_batch_seqs(4, 12, true), 4);
        assert_eq!(effective_max_batch_seqs(8, 2, true), 1);
        assert_eq!(effective_max_batch_seqs(8, 1, true), 1);
        assert_eq!(effective_max_batch_seqs(8, 0, true), 1);
        assert_eq!(effective_max_batch_seqs(0, 12, true), 1);
    }

    #[test]
    fn has_per_seq_state_detects_per_seq_declarations() {
        let paged_only = vec![StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 16,
        }];
        assert!(!has_per_seq_state(&paged_only));

        let hybrid = vec![
            StateSpec::Paged {
                name: "kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 16,
            },
            StateSpec::PerSeq {
                name: "recurrent".to_owned(),
                bytes_per_seq: 128,
            },
        ];
        assert!(has_per_seq_state(&hybrid));
        assert!(!has_per_seq_state(&[]));
    }

    #[test]
    fn recipe_candidate_name_prefers_recipe_name_and_falls_back_to_file_stem() {
        assert_eq!(
            recipe_candidate_name("optimize_pdl", Path::new("recipes/other.toml")),
            "recipe:optimize_pdl"
        );
        assert_eq!(
            recipe_candidate_name("   ", Path::new("recipes/optimize.toml")),
            "recipe:optimize"
        );
    }

    #[test]
    fn select_sandbox_base_graph_handles_fused_and_pruned_ops() {
        use std::collections::BTreeMap;

        use veriengine_opt::{
            FusePatternSpec, GraphPass, OpPatch, OptRecipe, PatchProvenance, PatternArgBinding,
        };
        use veriengine_step::{
            Access, DType, DimExpr, KernelArg, LaunchAction, LaunchSpec, ModuleDecl, ModuleId,
            ModuleKind, OpParam, ParamIdx, ParamKind, StepBuilder,
        };

        let make_cand = |op_name: &str, mod_name: &str, ch: char| OpCandidate {
            op: op_name.to_owned(),
            patch: OpPatch {
                provenance: PatchProvenance {
                    target_sm: "sm_120".to_owned(),
                    repro_cmd: "build".to_owned(),
                },
                modules: vec![ModuleDecl {
                    name: mod_name.to_owned(),
                    sha256: std::iter::repeat_n(ch, 64).collect(),
                    source: format!("{mod_name}.cubin"),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                }],
                locals: Vec::new(),
                launches: vec![LaunchSpec {
                    action: LaunchAction::Kernel {
                        module: ModuleId(0),
                        entry: "k_u".to_owned(),
                        grid: [
                            DimExpr::Param(ParamIdx(2)),
                            DimExpr::Const(1),
                            DimExpr::Const(1),
                        ],
                        block: [32, 1, 1],
                        shared_mem: DimExpr::Const(0),
                        cluster: None,
                        pdl: false,
                        args: vec![KernelArg::param(ParamIdx(0)), KernelArg::param(ParamIdx(1))],
                    },
                    when: None,
                }],
            },
        };
        let params = vec![
            OpParam {
                name: "src".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: Access::In,
            },
            OpParam {
                name: "dst".to_owned(),
                kind: ParamKind::Buffer { dtype: DType::F32 },
                access: Access::Out,
            },
            OpParam {
                name: "n".to_owned(),
                kind: ParamKind::Dim,
                access: Access::In,
            },
        ];
        let base = {
            let mut b = StepBuilder::new();
            let v_tok = b.var("tokens", 16);
            let in_x = b.input("in_x", DType::F32, [DimExpr::from(v_tok), 16.into()]);
            let out_y = b.output("out_y", DType::F32, [DimExpr::from(v_tok), 16.into()]);
            let ws_mid = b.workspace("ws_mid", DType::F32, [DimExpr::from(v_tok), 16.into()]);
            let m = b.module(
                "base_m",
                "a".repeat(64),
                "base_m.cubin",
                ModuleKind::Cubin,
                "sm_120",
            );
            let op_a = b.op("op_a", |o| {
                let src = o.buf("src", DType::F32, Access::In);
                let dst = o.buf("dst", DType::F32, Access::Out);
                let n = o.dim("n");
                o.kernel_1d(
                    m,
                    "k_u",
                    n,
                    32,
                    vec![KernelArg::param(src), KernelArg::param(dst)],
                );
            });
            let op_b = b.op("op_b", |o| {
                let src = o.buf("src", DType::F32, Access::In);
                let dst = o.buf("dst", DType::F32, Access::Out);
                let n = o.dim("n");
                o.kernel_1d(
                    m,
                    "k_u",
                    n,
                    32,
                    vec![KernelArg::param(src), KernelArg::param(dst)],
                );
            });
            b.step_program("main", true, |p| {
                p.call(op_a, |c| {
                    c.buf(in_x).buf(ws_mid).dim(v_tok);
                });
                p.call(op_b, |c| {
                    c.buf(ws_mid).buf(out_y).dim(v_tok);
                });
            });
            b.build()
        };

        let fused_ref = make_cand("fused_ab", "fused_m", 'b');
        let recipe = OptRecipe {
            name: "fuse".to_owned(),
            description: String::new(),
            passes: vec![GraphPass::FusePattern(Box::new(FusePatternSpec {
                program: "main".to_owned(),
                op_sequence: vec!["op_a".to_owned(), "op_b".to_owned()],
                fused_op: "fused_ab".to_owned(),
                params,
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
                    (
                        "n".to_owned(),
                        PatternArgBinding::FromCall {
                            step_offset: 0,
                            param: "n".to_owned(),
                        },
                    ),
                ]),
                patch: fused_ref.patch.clone(),
                all_occurrences: true,
            }))],
        };
        let compiled = compile_recipe(&base, &recipe, None).expect("compile fuse recipe");

        let cand_fused = make_cand("fused_ab", "opt_fused", 'c');
        let cand_pruned = make_cand("op_a", "opt_a", 'd');

        // Candidate targeting recipe-introduced `fused_ab` picks the compiled recipe graph.
        assert!(std::ptr::eq(
            select_sandbox_base_graph(&base, Some(compiled.graph()), &cand_fused),
            compiled.graph()
        ));
        // Candidate targeting `op_a` (pruned by recipe) falls back to `base`.
        assert!(std::ptr::eq(
            select_sandbox_base_graph(&base, Some(compiled.graph()), &cand_pruned),
            &base
        ));
    }
}
