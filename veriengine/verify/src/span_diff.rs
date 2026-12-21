//! Static `StepGraph` call alignment, 64-byte write-set delta snapshots, and
//! A→`swap_graph`→B binary-search + isolated Span differential replay.

mod align;
mod delta;
mod metrics;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use serde::{Deserialize, Serialize};
use veriengine_step::{
    Access, BufferKind, CallArg, DType, Diagnostic, DimExpr, LaunchAction, StepGraph, graph_ir,
};

use crate::report::{CommandReport, FactLine, Verdict};
use crate::runner::{ResourceId, SpanDiffRunner};

pub use align::{
    AlignedRegion, GraphDiffPlan, RangeIoSets, compute_range_io_sets, diff_step_graphs,
};
pub use delta::{DeltaChunk64, DeltaSnapshot64, WRITE_SET_LINE_BYTES};
pub use metrics::{ResourceDiffMetrics, dtype_diff_metrics};

/// Configuration for [`run_span_diff`].
#[derive(Clone, Debug, PartialEq)]
pub struct SpanDiffConfig {
    pub program: String,
    pub atol: f64,
    pub rtol: f64,
    /// Optional dtype hint for opaque `State` pools (defaults to `None` -> exact byte diff,
    /// or e.g. `Some(DType::BF16)` / `Some(DType::F32)` for floating-point KV pools).
    pub state_dtypes: BTreeMap<String, DType>,
    /// When `true`, returns raw A vs B bytes for the worst diverging resource in [`SpanDiffOutcome`].
    pub capture_failing_tensors: bool,
}

impl SpanDiffConfig {
    /// Creates a default span-diff configuration targeting `program`.
    pub fn new(program: impl Into<String>) -> Self {
        Self {
            program: program.into(),
            atol: 1e-4,
            rtol: 1e-3,
            state_dtypes: BTreeMap::new(),
            capture_failing_tensors: false,
        }
    }
}

/// Diagnostic details identifying the exact first diverging call/span.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DivergingSpanDetail {
    pub boundary_index: usize,
    pub a_call_range: Range<usize>,
    pub b_call_range: Range<usize>,
    pub a_ops: Vec<String>,
    pub b_ops: Vec<String>,
    pub b_entries: Vec<String>,
    pub isolated_replay_confirmed: bool,
    pub isolated_resources: Vec<ResourceDiffMetrics>,
    pub cumulative_resources: Vec<ResourceDiffMetrics>,
}

/// Structured report emitted by [`run_span_diff`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpanDiffReport {
    pub verdict: Verdict,
    pub program: String,
    pub calls_a: usize,
    pub calls_b: usize,
    pub aligned_intervals: usize,
    pub changed_regions: usize,
    pub binary_search_probes: usize,
    pub delta64_scanned_bytes: u64,
    pub delta64_stored_bytes: u64,
    pub diverging_span: Option<DivergingSpanDetail>,
}

/// Formats a [`SpanDiffReport`] into the unified CLI [`CommandReport`].
pub fn span_diff_command_report(
    report: SpanDiffReport,
    total_duration_ms: Option<u64>,
) -> CommandReport {
    let ratio = if report.delta64_scanned_bytes > 0 {
        (report.delta64_stored_bytes as f64) / (report.delta64_scanned_bytes as f64)
    } else {
        0.0
    };
    let mut facts = vec![
        FactLine::new("graph_diff", None)
            .field("program", &report.program)
            .field("calls_a", report.calls_a)
            .field("calls_b", report.calls_b)
            .field("intervals", report.aligned_intervals)
            .field("changed_regions", report.changed_regions),
        FactLine::new("delta64", None)
            .field("scanned_bytes", report.delta64_scanned_bytes)
            .field("stored_bytes", report.delta64_stored_bytes)
            .field("density", format!("{ratio:.4}"))
            .field("bsearch_probes", report.binary_search_probes),
    ];

    let summary = if let Some(ref div) = report.diverging_span {
        let primary_metrics = div
            .isolated_resources
            .iter()
            .find(|m| m.exceeds_tolerance)
            .or_else(|| {
                div.cumulative_resources
                    .iter()
                    .find(|m| m.exceeds_tolerance)
            });
        let mut f = FactLine::new("first_divergence", None)
            .field(
                "a_calls",
                format!("{}..{}", div.a_call_range.start, div.a_call_range.end),
            )
            .field(
                "b_calls",
                format!("{}..{}", div.b_call_range.start, div.b_call_range.end),
            )
            .field("b_ops", div.b_ops.join(","))
            .field("isolated_confirmed", div.isolated_replay_confirmed);
        if !div.b_entries.is_empty() {
            f = f.field("targets", div.b_entries.join(","));
        }
        if let Some(m) = primary_metrics {
            f = f
                .field("resource", &m.resource)
                .field("max_abs_diff", format!("{:.6e}", m.max_abs_diff))
                .field("rmse", format!("{:.6e}", m.rmse))
                .field("cosine", format!("{:.6}", m.cosine_sim));
        }
        facts.push(f);
        format!(
            "localized first divergence at B calls {}..{} ({})",
            div.b_call_range.start,
            div.b_call_range.end,
            div.b_ops.join(",")
        )
    } else {
        format!(
            "program `{}` matched across {} aligned intervals within tolerance",
            report.program, report.aligned_intervals
        )
    };

    let verdict = report.verdict;
    let details = serde_json::to_value(&report).unwrap_or(serde_json::Value::Null);
    CommandReport {
        command: "diff".to_owned(),
        verdict,
        summary,
        facts,
        total_duration_ms,
        details,
    }
}

/// Complete outcome of [`run_span_diff`], including optional exported raw bytes for the failing tensor.
#[derive(Clone, Debug)]
pub struct SpanDiffOutcome {
    pub report: SpanDiffReport,
    /// Optional `(resource_label, dtype_name, bytes_a, bytes_b)` captured when `capture_failing_tensors = true`.
    pub exported_tensors: Vec<(String, String, Vec<u8>, Vec<u8>)>,
}

/// Executes full A→`swap_graph`→B 64-byte write-set Span differential localization:
/// 1. Aligns calls of `graph_a` and `graph_b` statically;
/// 2. Runs A once through aligned intervals, recording compact 64B write-set deltas;
/// 3. Unloads A and hot-loads B via [`SpanDiffRunner::switch_to_candidate`] (zero double weight VRAM);
/// 4. Verifies end-to-end equivalence; if divergent, binary-searches aligned boundaries in O(log M);
/// 5. Performs isolated span replay at the narrowed span by restoring A's exact pre-span 64B
///    state onto `read_set ∪ write_set` and running only that span on B.
pub fn run_span_diff(
    side: &mut dyn SpanDiffRunner,
    config: &SpanDiffConfig,
) -> Result<SpanDiffOutcome, Diagnostic> {
    let graph_a = side.graph_a().clone();
    let graph_b = side.graph_b().clone();
    let plan = diff_step_graphs(&graph_a, &graph_b, &config.program)?;

    let intervals = plan.boundaries.len().saturating_sub(1);
    if intervals == 0 {
        return Ok(SpanDiffOutcome {
            report: SpanDiffReport {
                verdict: Verdict::Pass,
                program: config.program.clone(),
                calls_a: plan.calls_a,
                calls_b: plan.calls_b,
                aligned_intervals: 0,
                changed_regions: 0,
                binary_search_probes: 0,
                delta64_scanned_bytes: 0,
                delta64_stored_bytes: 0,
                diverging_span: None,
            },
            exported_tensors: Vec::new(),
        });
    }

    let io_all_a = compute_range_io_sets(graph_a.graph(), &config.program, 0..plan.calls_a)?;
    let io_all_b = compute_range_io_sets(graph_b.graph(), &config.program, 0..plan.calls_b)?;
    let mut tracked_a: BTreeSet<ResourceId> = BTreeSet::new();
    tracked_a.extend(io_all_a.reads.iter().cloned());
    tracked_a.extend(io_all_a.writes.iter().cloned());
    for res in io_all_b.reads.iter().chain(io_all_b.writes.iter()) {
        if resource_exists_in_graph(graph_a.graph(), res) {
            tracked_a.insert(res.clone());
        }
    }

    // Phase A: Single pass on reference graph A recording compact 64B write-set deltas.
    side.reset_to_step_start()?;
    let mut initial_state: BTreeMap<ResourceId, Vec<u8>> = BTreeMap::new();
    for res in &tracked_a {
        initial_state.insert(res.clone(), side.read_resource(res)?);
    }

    let mut cur_a = initial_state.clone();
    let mut a_deltas: Vec<DeltaSnapshot64> = Vec::with_capacity(intervals);
    let mut total_scanned = 0u64;
    let mut total_stored = 0u64;

    for idx in 0..intervals {
        let a_start = plan.boundaries[idx].0;
        let a_end = plan.boundaries[idx + 1].0;
        let mut delta = DeltaSnapshot64::default();
        if a_start < a_end {
            side.run_call_range(&config.program, a_start..a_end)?;
            let io_span = compute_range_io_sets(graph_a.graph(), &config.program, a_start..a_end)?;
            for res in &io_span.writes {
                let after = side.read_resource(res)?;
                if let Some(before) = cur_a.get(res) {
                    delta.record_resource_diff(res.clone(), before, &after)?;
                }
                cur_a.insert(res.clone(), after);
            }
        }
        total_scanned = total_scanned.saturating_add(delta.total_scanned_bytes);
        total_stored = total_stored.saturating_add(delta.total_changed_bytes);
        a_deltas.push(delta);
    }

    // Swap A -> B via `swap_graph` (never holding A and B resident simultaneously).
    side.switch_to_candidate()?;

    // Compare full step output first (1 probe).
    let mut probes = 1usize;
    let end_metrics = evaluate_b_prefix(
        side,
        graph_a.graph(),
        graph_b.graph(),
        &config.program,
        plan.calls_a,
        plan.calls_b,
        &initial_state,
        &a_deltas,
        intervals,
        config,
    )?;
    if !end_metrics.iter().any(|m| m.exceeds_tolerance) {
        return Ok(SpanDiffOutcome {
            report: SpanDiffReport {
                verdict: Verdict::Pass,
                program: config.program.clone(),
                calls_a: plan.calls_a,
                calls_b: plan.calls_b,
                aligned_intervals: intervals,
                changed_regions: plan.changed_region_count,
                binary_search_probes: probes,
                delta64_scanned_bytes: total_scanned,
                delta64_stored_bytes: total_stored,
                diverging_span: None,
            },
            exported_tensors: Vec::new(),
        });
    }

    // Phase B1: Binary search across aligned boundaries 1..=intervals in O(log M).
    let mut lo = 1usize;
    let mut hi = intervals;
    let mut hi_metrics = end_metrics;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        probes += 1;
        let (ba, bb) = plan.boundaries[mid];
        let metrics = evaluate_b_prefix(
            side,
            graph_a.graph(),
            graph_b.graph(),
            &config.program,
            ba,
            bb,
            &initial_state,
            &a_deltas,
            mid,
            config,
        )?;
        if metrics.iter().any(|m| m.exceeds_tolerance) {
            hi = mid;
            hi_metrics = metrics;
        } else {
            lo = mid + 1;
        }
    }

    let div_idx = lo - 1;
    let a_start = plan.boundaries[div_idx].0;
    let a_end = plan.boundaries[div_idx + 1].0;
    let b_start = plan.boundaries[div_idx].1;
    let b_end = plan.boundaries[div_idx + 1].1;

    // Phase B2: Isolated span replay on B using A's exact pre-span 64B state!
    let io_span_a = compute_range_io_sets(graph_a.graph(), &config.program, a_start..a_end)?;
    let io_span_b = compute_range_io_sets(graph_b.graph(), &config.program, b_start..b_end)?;
    let check_writes = observable_shared_writes(
        graph_a.graph(),
        graph_b.graph(),
        &config.program,
        &io_span_a.writes,
        &io_span_b.writes,
        a_end,
        b_end,
    )?;

    let mut seed_resources: BTreeSet<ResourceId> = BTreeSet::new();
    for res in io_span_b
        .reads
        .iter()
        .chain(io_span_b.writes.iter())
        .chain(check_writes.iter())
    {
        if resource_exists_in_graph(graph_a.graph(), res)
            && resource_exists_in_graph(graph_b.graph(), res)
        {
            seed_resources.insert(res.clone());
        }
    }

    side.reset_to_step_start()?;
    let mut pre_span_a: BTreeMap<ResourceId, Vec<u8>> = BTreeMap::new();
    for res in &seed_resources {
        let mut buf = initial_state.get(res).cloned().unwrap_or_default();
        for d in &a_deltas[..div_idx] {
            d.apply_to_host(res, &mut buf)?;
        }
        // Apply only the compact 64B diff between initial_state and pre_span_a onto `side`.
        let mut restore_delta = DeltaSnapshot64::default();
        if let Some(init_buf) = initial_state.get(res) {
            restore_delta.record_resource_diff(res.clone(), init_buf, &buf)?;
        }
        if let Some(chunks) = restore_delta.resources.get(res) {
            for chunk in chunks {
                side.write_resource_slice(
                    res,
                    chunk.line_offset,
                    &chunk.data[..chunk.len as usize],
                )?;
            }
        }
        pre_span_a.insert(res.clone(), buf);
    }

    if b_start < b_end {
        side.run_call_range(&config.program, b_start..b_end)?;
    }

    let mut isolated_resources = Vec::new();
    let mut exported_tensors = Vec::new();
    for res in &check_writes {
        let mut expected_post_a = pre_span_a.get(res).cloned().unwrap_or_default();
        a_deltas[div_idx].apply_to_host(res, &mut expected_post_a)?;
        let actual_post_b = side.read_resource(res)?;
        let dtype = resource_dtype(graph_b.graph(), res, &config.state_dtypes);
        let metrics = dtype_diff_metrics(
            res,
            dtype,
            &expected_post_a,
            &actual_post_b,
            config.atol,
            config.rtol,
        )?;
        if config.capture_failing_tensors && metrics.exceeds_tolerance {
            exported_tensors.push((
                metrics.resource.clone(),
                metrics.dtype.clone(),
                expected_post_a,
                actual_post_b,
            ));
        }
        isolated_resources.push(metrics);
    }

    let isolated_replay_confirmed = isolated_resources.iter().any(|m| m.exceeds_tolerance);
    let ga_ir = graph_ir(graph_a.graph());
    let gb_ir = graph_ir(graph_b.graph());
    let a_ops: Vec<String> = ga_ir
        .program_id(&config.program)
        .and_then(|id| ga_ir.program(id))
        .map(|p| {
            p.calls[a_start..a_end]
                .iter()
                .map(|c| {
                    ga_ir
                        .op(c.op)
                        .map_or("<missing>", |o| o.name.as_str())
                        .to_owned()
                })
                .collect()
        })
        .unwrap_or_default();
    let b_ops: Vec<String> = gb_ir
        .program_id(&config.program)
        .and_then(|id| gb_ir.program(id))
        .map(|p| {
            p.calls[b_start..b_end]
                .iter()
                .map(|c| {
                    gb_ir
                        .op(c.op)
                        .map_or("<missing>", |o| o.name.as_str())
                        .to_owned()
                })
                .collect()
        })
        .unwrap_or_default();
    let b_entries = collect_launch_targets(graph_b.graph(), &config.program, b_start..b_end);

    let report = SpanDiffReport {
        verdict: Verdict::Fail,
        program: config.program.clone(),
        calls_a: plan.calls_a,
        calls_b: plan.calls_b,
        aligned_intervals: intervals,
        changed_regions: plan.changed_region_count,
        binary_search_probes: probes,
        delta64_scanned_bytes: total_scanned,
        delta64_stored_bytes: total_stored,
        diverging_span: Some(DivergingSpanDetail {
            boundary_index: div_idx,
            a_call_range: a_start..a_end,
            b_call_range: b_start..b_end,
            a_ops,
            b_ops,
            b_entries,
            isolated_replay_confirmed,
            isolated_resources,
            cumulative_resources: hi_metrics,
        }),
    };

    Ok(SpanDiffOutcome {
        report,
        exported_tensors,
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_b_prefix(
    side: &mut dyn SpanDiffRunner,
    ga: &StepGraph,
    gb: &StepGraph,
    program: &str,
    bound_a: usize,
    bound_b: usize,
    initial_state: &BTreeMap<ResourceId, Vec<u8>>,
    a_deltas: &[DeltaSnapshot64],
    delta_count: usize,
    config: &SpanDiffConfig,
) -> Result<Vec<ResourceDiffMetrics>, Diagnostic> {
    side.reset_to_step_start()?;
    if bound_b > 0 {
        side.run_call_range(program, 0..bound_b)?;
    }

    let io_a = compute_range_io_sets(ga, program, 0..bound_a)?;
    let io_b = compute_range_io_sets(gb, program, 0..bound_b)?;
    let written = observable_shared_writes(
        ga,
        gb,
        program,
        &io_a.writes,
        &io_b.writes,
        bound_a,
        bound_b,
    )?;

    let mut out = Vec::with_capacity(written.len());
    for res in &written {
        let mut expected_a = initial_state.get(res).cloned().unwrap_or_default();
        for d in &a_deltas[..delta_count] {
            d.apply_to_host(res, &mut expected_a)?;
        }
        let actual_b = side.read_resource(res)?;
        let dtype = resource_dtype(gb, res, &config.state_dtypes);
        out.push(dtype_diff_metrics(
            res,
            dtype,
            &expected_a,
            &actual_b,
            config.atol,
            config.rtol,
        )?);
    }
    Ok(out)
}

fn resource_exists_in_graph(graph: &StepGraph, res: &ResourceId) -> bool {
    match res {
        ResourceId::Buffer(name) => graph.buf_id(name).is_some(),
        ResourceId::State(name) => graph.state_id(name).is_some(),
    }
}

fn is_externally_observable(graph: &StepGraph, res: &ResourceId) -> bool {
    let graph = graph_ir(graph);
    match res {
        ResourceId::State(_) => true,
        ResourceId::Buffer(name) => matches!(
            graph
                .buf_id(name)
                .and_then(|id| graph.buf(id))
                .map(|b| &b.kind),
            Some(BufferKind::Io(Access::Out | Access::InOut) | BufferKind::Carry)
        ),
    }
}

/// Computes resources live-out at `bound` via kill-aware forward scan over `calls[bound..]`.
///
/// A resource is live-out if any call in `bound..` reads it before a guaranteed full-buffer
/// overwrite (`Access::Out` at `byte_offset == Const(0)` on an unconditional `Workspace`).
fn compute_live_out_resources(
    graph: &StepGraph,
    program: &str,
    bound: usize,
) -> Result<BTreeSet<ResourceId>, Diagnostic> {
    let graph = graph_ir(graph);
    let prog = graph
        .program_id(program)
        .and_then(|id| graph.program(id))
        .ok_or_else(|| {
            Diagnostic::verify(
                format!("programs.{program}"),
                "declared program in StepGraph",
                program,
                "program not found in StepGraph",
            )
        })?;
    if bound > prog.calls.len() {
        return Err(Diagnostic::caller_api(
            format!("programs.{program}.bound"),
            format!("<= {}", prog.calls.len()),
            bound.to_string(),
            "liveness bound exceeds call count",
        ));
    }

    // Any Workspace accessed with a non-zero `byte_offset` anywhere in the program may be
    // sub-sliced across calls; never kill it on a `Const(0)` write because higher slices can
    // still be live for subsequent reads.
    let mut sub_sliced_workspaces: BTreeSet<String> = BTreeSet::new();
    for call in &prog.calls {
        for arg in &call.args {
            if let CallArg::Buffer { buf, byte_offset } = arg
                && !matches!(byte_offset, DimExpr::Const(0))
                && let Some(bdecl) = graph.buf(*buf)
                && matches!(bdecl.kind, BufferKind::Workspace)
            {
                sub_sliced_workspaces.insert(bdecl.name.clone());
            }
        }
    }

    let mut killed: BTreeSet<ResourceId> = BTreeSet::new();
    let mut live: BTreeSet<ResourceId> = BTreeSet::new();

    for call in &prog.calls[bound..] {
        let Some(op_decl) = graph.op(call.op) else {
            continue;
        };
        let mut call_reads: BTreeSet<ResourceId> = BTreeSet::new();
        for (param, arg) in op_decl.params.iter().zip(&call.args) {
            if !param.access.is_read() {
                continue;
            }
            match arg {
                CallArg::Buffer { buf, .. } => {
                    let Some(buf_decl) = graph.buf(*buf) else {
                        continue;
                    };
                    if matches!(
                        buf_decl.kind,
                        BufferKind::Weight { .. }
                            | BufferKind::Staging
                            | BufferKind::Peer { .. }
                            | BufferKind::Multicast { .. }
                    ) {
                        continue;
                    }
                    let id = ResourceId::Buffer(buf_decl.name.clone());
                    if !killed.contains(&id) {
                        live.insert(id.clone());
                    }
                    call_reads.insert(id);
                }
                CallArg::State { state, .. } => {
                    let Some(st_decl) = graph.state(*state) else {
                        continue;
                    };
                    let id = ResourceId::State(st_decl.name.clone());
                    if !killed.contains(&id) {
                        live.insert(id.clone());
                    }
                    call_reads.insert(id);
                }
                CallArg::Dim(_) | CallArg::Const(_) => {}
            }
        }

        let unconditional_op =
            !op_decl.launches.is_empty() && op_decl.launches.iter().all(|l| l.when.is_none());
        if !unconditional_op {
            continue;
        }
        for (param, arg) in op_decl.params.iter().zip(&call.args) {
            if param.access != Access::Out {
                continue;
            }
            if let CallArg::Buffer { buf, byte_offset } = arg
                && matches!(byte_offset, DimExpr::Const(0))
                && let Some(bdecl) = graph.buf(*buf)
                && !sub_sliced_workspaces.contains(&bdecl.name)
                && matches!(bdecl.kind, BufferKind::Workspace)
            {
                let id = ResourceId::Buffer(bdecl.name.clone());
                if !call_reads.contains(&id) {
                    killed.insert(id);
                }
            }
        }
    }

    Ok(live)
}

/// Filters candidate write sets at an aligned boundary `(bound_a, bound_b)` to shared live-out
/// or externally observable resources, ignoring dead `Workspace` intermediates (including
/// reused multi-layer workspaces overwritten before their next read).
fn observable_shared_writes(
    ga: &StepGraph,
    gb: &StepGraph,
    program: &str,
    writes_a: &BTreeSet<ResourceId>,
    writes_b: &BTreeSet<ResourceId>,
    bound_a: usize,
    bound_b: usize,
) -> Result<BTreeSet<ResourceId>, Diagnostic> {
    let live_a = compute_live_out_resources(ga, program, bound_a)?;
    let live_b = compute_live_out_resources(gb, program, bound_b)?;

    let mut out = BTreeSet::new();
    for res in writes_a.union(writes_b) {
        if !resource_exists_in_graph(ga, res) || !resource_exists_in_graph(gb, res) {
            continue;
        }
        let live = live_a.contains(res) || live_b.contains(res);
        let observable = is_externally_observable(ga, res) || is_externally_observable(gb, res);
        if live || observable {
            out.insert(res.clone());
        }
    }
    Ok(out)
}

fn resource_dtype(
    graph: &StepGraph,
    res: &ResourceId,
    state_dtypes: &BTreeMap<String, DType>,
) -> Option<DType> {
    let graph = graph_ir(graph);
    match res {
        ResourceId::Buffer(name) => graph
            .buf_id(name)
            .and_then(|id| graph.buf(id))
            .map(|b| b.dtype),
        ResourceId::State(name) => state_dtypes.get(name).copied(),
    }
}

fn collect_launch_targets(graph: &StepGraph, program: &str, range: Range<usize>) -> Vec<String> {
    let graph = graph_ir(graph);
    let mut out = Vec::new();
    let Some(prog) = graph.program_id(program).and_then(|id| graph.program(id)) else {
        return out;
    };
    for call in &prog.calls[range] {
        if let Some(op) = graph.op(call.op) {
            for launch in &op.launches {
                let label = match &launch.action {
                    LaunchAction::Kernel { module, entry, .. } => {
                        let mname = graph
                            .module(*module)
                            .map_or("<missing>", |m| m.name.as_str());
                        format!("{mname}::{entry}")
                    }
                    LaunchAction::Gemm {
                        trans_a,
                        trans_b,
                        accumulate,
                        ..
                    } => format!("gemm(ta={trans_a},tb={trans_b},acc={accumulate})"),
                    LaunchAction::Collective { op, group, .. } => {
                        let gname = graph.group(*group).map_or("<missing>", |g| g.name.as_str());
                        format!("collective:{op:?}({gname})")
                    }
                    LaunchAction::Send { group, peer, .. } => {
                        let gname = graph.group(*group).map_or("<missing>", |g| g.name.as_str());
                        format!("send({gname},peer={peer})")
                    }
                    LaunchAction::Recv { group, peer, .. } => {
                        let gname = graph.group(*group).map_or("<missing>", |g| g.name.as_str());
                        format!("recv({gname},peer={peer})")
                    }
                };
                if !out.contains(&label) {
                    out.push(label);
                }
            }
        }
    }
    out
}
