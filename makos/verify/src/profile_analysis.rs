//! Pure-CPU CUPTI bottleneck, inter-kernel bubble, multi-lane overlap, parallel-lane opportunity,
//! and adjacent-op fusion ROI analyzer.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use makos_step::{BufferKind, CallArg, LaunchTarget, ParamAccess, StepGraph};

/// Pure-CPU kernel execution record (decoupled from `makos-cuda` so analysis runs on any host).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileKernelEvent {
    pub program_name: Option<String>,
    pub call_idx: Option<usize>,
    pub op_name: Option<String>,
    pub lane: Option<usize>,
    pub kernel_name: String,
    pub start_ns: u64,
    pub end_ns: u64,
}

impl ProfileKernelEvent {
    /// Duration of this kernel execution in nanoseconds.
    #[must_use]
    pub const fn duration_ns(&self) -> u64 {
        self.end_ns.saturating_sub(self.start_ns)
    }
}

/// Aggregated execution time hotspot for one `StepGraph` op (or raw kernel name).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpHotspotSummary {
    pub op_name: String,
    pub invocations: usize,
    pub total_ns: u64,
    pub mean_ns: f64,
    pub share_of_busy_pct: f64,
}

/// Individual idle GPU gap observed between consecutive active execution intervals.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelBubble {
    pub prev_call_idx: Option<usize>,
    pub prev_op: String,
    pub next_call_idx: Option<usize>,
    pub next_op: String,
    pub gap_ns: u64,
}

/// Ranked adjacent-call fusion opportunity connected by a short-lived workspace intermediate.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusionRoiCandidate {
    pub program: String,
    pub first_call_idx: usize,
    pub second_call_idx: usize,
    pub first_op: String,
    pub second_op: String,
    pub shared_workspace: String,
    pub workspace_max_bytes: u64,
    pub combined_kernel_ns: u64,
    pub inter_call_bubble_ns: u64,
    /// Heuristic ROI score combining eliminated launch bubble + intermediate traffic potential.
    pub estimated_saved_ns: u64,
}

/// Independent adjacent calls currently serialized on `lane 0` that could run in parallel lanes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParallelOpportunity {
    pub program: String,
    pub first_call_idx: usize,
    pub second_call_idx: usize,
    pub first_op: String,
    pub second_op: String,
    pub first_ns: u64,
    pub second_ns: u64,
    /// Theoretical overlap savings (`min(first_ns, second_ns)`).
    pub overlap_potential_ns: u64,
}

/// Complete structured CUPTI bottleneck, bubble, and optimization ROI analysis report.
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProfileAnalysisReport {
    pub kernel_count: usize,
    pub total_gpu_span_ns: u64,
    pub active_union_ns: u64,
    pub sum_kernel_ns: u64,
    pub total_bubble_ns: u64,
    pub bubble_pct: f64,
    /// Ratio `sum_kernel_ns / active_union_ns` (`> 1.0` indicates real multi-lane overlap).
    pub overlap_factor: f64,
    pub op_hotspots: Vec<OpHotspotSummary>,
    pub top_bubbles: Vec<KernelBubble>,
    pub fusion_candidates: Vec<FusionRoiCandidate>,
    pub parallel_opportunities: Vec<ParallelOpportunity>,
}

type CallInvocationMap = BTreeMap<(String, usize), Vec<(u64, u64, u64)>>;

/// Analyzes attributed kernel timing records (and optional [`StepGraph`] topology) to report
/// hotspots, GPU idle bubbles, multi-lane overlap, fusion ROI, and parallelization opportunities.
pub fn analyze_profile(
    events: &[ProfileKernelEvent],
    graph: Option<&StepGraph>,
) -> ProfileAnalysisReport {
    analyze_profile_segments(&[events], graph)
}

/// Analyzes multiple independent CUPTI trace segments (for example, one per benchmark bucket)
/// without counting idle wall-clock gaps *between* separate segments as intra-step GPU bubbles.
pub fn analyze_profile_segments(
    segments: &[&[ProfileKernelEvent]],
    graph: Option<&StepGraph>,
) -> ProfileAnalysisReport {
    let mut kernel_count = 0usize;
    let mut total_gpu_span_ns = 0u64;
    let mut active_union_ns = 0u64;
    let mut sum_kernel_ns = 0u64;
    let mut top_bubbles: Vec<KernelBubble> = Vec::new();
    let mut by_op: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    let mut call_invocations: CallInvocationMap = BTreeMap::new();

    for seg in segments {
        let mut valid: Vec<&ProfileKernelEvent> = seg
            .iter()
            .filter(|e| e.end_ns >= e.start_ns && e.start_ns > 0)
            .collect();
        if valid.is_empty() {
            continue;
        }
        valid.sort_by_key(|e| (e.start_ns, e.end_ns));

        let min_start = valid.iter().map(|e| e.start_ns).min().unwrap_or(0);
        let max_end = valid.iter().map(|e| e.end_ns).max().unwrap_or(0);
        total_gpu_span_ns = total_gpu_span_ns.saturating_add(max_end.saturating_sub(min_start));
        kernel_count += valid.len();

        let seg_sum: u64 = valid.iter().map(|e| e.duration_ns()).sum();
        sum_kernel_ns = sum_kernel_ns.saturating_add(seg_sum);

        // Compute interval union strictly within this segment so inter-bucket pauses never
        // pollute intra-step bubble percentages.
        let mut cur_start = valid[0].start_ns;
        let mut cur_end = valid[0].end_ns;
        let mut cur_end_ev = valid[0];

        for &ev in &valid[1..] {
            if ev.start_ns > cur_end {
                active_union_ns = active_union_ns.saturating_add(cur_end.saturating_sub(cur_start));
                let gap_ns = ev.start_ns.saturating_sub(cur_end);
                top_bubbles.push(KernelBubble {
                    prev_call_idx: cur_end_ev.call_idx,
                    prev_op: cur_end_ev
                        .op_name
                        .clone()
                        .unwrap_or_else(|| cur_end_ev.kernel_name.clone()),
                    next_call_idx: ev.call_idx,
                    next_op: ev.op_name.clone().unwrap_or_else(|| ev.kernel_name.clone()),
                    gap_ns,
                });
                cur_start = ev.start_ns;
                cur_end = ev.end_ns;
                cur_end_ev = ev;
            } else if ev.end_ns > cur_end {
                cur_end = ev.end_ns;
                cur_end_ev = ev;
            }
        }
        active_union_ns = active_union_ns.saturating_add(cur_end.saturating_sub(cur_start));

        for &ev in &valid {
            let key = ev.op_name.clone().unwrap_or_else(|| ev.kernel_name.clone());
            let dur = ev.duration_ns();
            let entry = by_op.entry(key).or_insert((0, 0));
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(dur);

            if let (Some(prog), Some(cidx)) = (&ev.program_name, ev.call_idx) {
                call_invocations
                    .entry((prog.clone(), cidx))
                    .or_default()
                    .push((ev.start_ns, ev.end_ns, dur));
            }
        }
    }

    if kernel_count == 0 {
        return ProfileAnalysisReport::default();
    }

    let total_bubble_ns = total_gpu_span_ns.saturating_sub(active_union_ns);
    let bubble_pct = if total_gpu_span_ns > 0 {
        (total_bubble_ns as f64) * 100.0 / (total_gpu_span_ns as f64)
    } else {
        0.0
    };
    let overlap_factor = if active_union_ns > 0 {
        (sum_kernel_ns as f64) / (active_union_ns as f64)
    } else {
        1.0
    };

    top_bubbles.sort_by_key(|a| std::cmp::Reverse(a.gap_ns));
    top_bubbles.truncate(10);

    let denom_ns = sum_kernel_ns.max(1) as f64;
    let mut op_hotspots: Vec<OpHotspotSummary> = by_op
        .into_iter()
        .map(|(op_name, (invocations, total_ns))| OpHotspotSummary {
            op_name,
            invocations,
            total_ns,
            mean_ns: (total_ns as f64) / (invocations.max(1) as f64),
            share_of_busy_pct: (total_ns as f64) * 100.0 / denom_ns,
        })
        .collect();
    op_hotspots.sort_by(|a, b| {
        b.total_ns
            .cmp(&a.total_ns)
            .then_with(|| a.op_name.cmp(&b.op_name))
    });

    let (fusion_candidates, parallel_opportunities) = match graph {
        Some(g) => find_graph_opportunities(g, &call_invocations),
        None => (Vec::new(), Vec::new()),
    };

    ProfileAnalysisReport {
        kernel_count,
        total_gpu_span_ns,
        active_union_ns,
        sum_kernel_ns,
        total_bubble_ns,
        bubble_pct,
        overlap_factor,
        op_hotspots,
        top_bubbles,
        fusion_candidates,
        parallel_opportunities,
    }
}

fn call_requires_lane_zero(graph: &StepGraph, call: &makos_step::CallDecl) -> bool {
    if let Some(op) = graph.ops.get(&call.op)
        && op.implementation.launches.iter().any(|l| {
            matches!(
                l.target,
                LaunchTarget::Extern(ref ext) if ext.collective_group().is_some()
            )
        })
    {
        return true;
    }
    call.args.values().any(|arg| {
        matches!(
            arg,
            CallArg::Buffer { name, .. }
                if matches!(graph.buffers.get(name).map(|b| &b.kind), Some(BufferKind::Peer { .. }))
        )
    })
}

fn mean_duration_ns(invocations: &[(u64, u64, u64)]) -> u64 {
    if invocations.is_empty() {
        return 0;
    }
    let sum: u64 = invocations.iter().map(|&(_, _, d)| d).sum();
    sum / (invocations.len() as u64)
}

fn mean_inter_call_bubble_ns(first_inv: &[(u64, u64, u64)], second_inv: &[(u64, u64, u64)]) -> u64 {
    let pairs = first_inv.len().min(second_inv.len());
    if pairs == 0 {
        return 0;
    }
    let mut sum_gap = 0u64;
    let mut matched = 0u64;
    for k in 0..pairs {
        let (_, e_i, _) = first_inv[k];
        let (s_j, _, _) = second_inv[k];
        if s_j >= e_i {
            sum_gap = sum_gap.saturating_add(s_j - e_i);
            matched += 1;
        }
    }
    sum_gap.checked_div(matched).unwrap_or(0)
}

fn find_graph_opportunities(
    graph: &StepGraph,
    call_invocations: &CallInvocationMap,
) -> (Vec<FusionRoiCandidate>, Vec<ParallelOpportunity>) {
    let mut fusions = Vec::new();
    let mut parallels = Vec::new();

    for (prog_name, prog) in &graph.programs {
        // Count how many calls access each workspace so we detect private producer->consumer edges.
        let mut ws_readers: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
        let mut call_io: Vec<Vec<(String, ParamAccess)>> = Vec::with_capacity(prog.calls.len());

        for (idx, call) in prog.calls.iter().enumerate() {
            let mut io = Vec::new();
            if let Some(op_decl) = graph.ops.get(&call.op) {
                for param in &op_decl.params {
                    if let Some(arg) = call.args.get(&param.name) {
                        match arg {
                            CallArg::Buffer { name, .. } => {
                                if param.access.is_read()
                                    && matches!(
                                        graph.buffers.get(name).map(|b| &b.kind),
                                        Some(BufferKind::Workspace)
                                    )
                                {
                                    ws_readers.entry(name.as_str()).or_default().insert(idx);
                                }
                                io.push((format!("buf:{name}"), param.access));
                            }
                            CallArg::State { name, .. } => {
                                io.push((format!("state:{name}"), param.access));
                            }
                            CallArg::Scalar(_) => {}
                        }
                    }
                }
            }
            call_io.push(io);
        }

        for i in 0..prog.calls.len().saturating_sub(1) {
            let j = i + 1;
            let ci = &prog.calls[i];
            let cj = &prog.calls[j];
            if ci.lane != cj.lane {
                continue;
            }
            let Some(inv_i) = call_invocations.get(&(prog_name.clone(), i)) else {
                continue;
            };
            let Some(inv_j) = call_invocations.get(&(prog_name.clone(), j)) else {
                continue;
            };
            let d_i = mean_duration_ns(inv_i);
            let d_j = mean_duration_ns(inv_j);

            // Check if call i writes a Workspace exclusively consumed by call j (fusion candidate).
            let mut shared_ws: Option<(String, u64)> = None;
            for (res_i, acc_i) in &call_io[i] {
                if !acc_i.is_write() {
                    continue;
                }
                if let Some(ws_name) = res_i.strip_prefix("buf:")
                    && let Some(bdecl) = graph.buffers.get(ws_name)
                    && matches!(bdecl.kind, BufferKind::Workspace)
                    && call_io[j].iter().any(|(r, a)| r == res_i && a.is_read())
                    && ws_readers
                        .get(ws_name)
                        .is_some_and(|set| set.len() == 1 && set.contains(&j))
                {
                    let max_bytes = bdecl.size_bytes.max_bound(&graph.vars).unwrap_or(0);
                    shared_ws = Some((ws_name.to_owned(), max_bytes));
                    break;
                }
            }

            if let Some((ws_name, ws_bytes)) = shared_ws {
                let bubble_ns = mean_inter_call_bubble_ns(inv_i, inv_j);
                // Conservative memory-roundtrip saving heuristic (~2 TB/s reference HBM = 0.5 ns/KB)
                // plus eliminated launch bubble.
                let traffic_ns = (ws_bytes * 2) / 2000;
                let estimated_saved_ns = bubble_ns.saturating_add(traffic_ns);
                fusions.push(FusionRoiCandidate {
                    program: prog_name.clone(),
                    first_call_idx: i,
                    second_call_idx: j,
                    first_op: ci.op.clone(),
                    second_op: cj.op.clone(),
                    shared_workspace: ws_name,
                    workspace_max_bytes: ws_bytes,
                    combined_kernel_ns: d_i.saturating_add(d_j),
                    inter_call_bubble_ns: bubble_ns,
                    estimated_saved_ns,
                });
                continue;
            }

            // Otherwise, check if calls i and j are completely data-independent on lane 0 -> parallel opportunity!
            // Collectives and Peer-buffer calls are restricted strictly to lane 0.
            if ci.lane == 0
                && !call_requires_lane_zero(graph, ci)
                && !call_requires_lane_zero(graph, cj)
            {
                let has_hazard = call_io[i].iter().any(|(ra, aa)| {
                    call_io[j]
                        .iter()
                        .any(|(rb, ab)| ra == rb && (aa.is_write() || ab.is_write()))
                });
                let scratch_conflict = ci.op == cj.op
                    && graph
                        .ops
                        .get(&ci.op)
                        .is_some_and(|o| !o.implementation.scratch.is_empty());
                if !has_hazard && !scratch_conflict {
                    let overlap_potential_ns = d_i.min(d_j);
                    if overlap_potential_ns > 0 {
                        parallels.push(ParallelOpportunity {
                            program: prog_name.clone(),
                            first_call_idx: i,
                            second_call_idx: j,
                            first_op: ci.op.clone(),
                            second_op: cj.op.clone(),
                            first_ns: d_i,
                            second_ns: d_j,
                            overlap_potential_ns,
                        });
                    }
                }
            }
        }
    }

    fusions.sort_by_key(|a| std::cmp::Reverse(a.estimated_saved_ns));
    parallels.sort_by_key(|a| std::cmp::Reverse(a.overlap_potential_ns));
    (fusions, parallels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use makos_step::{
        BatchRole, DType, InputRole, LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl, ModuleKind,
        OpDecl, OpImpl, OpParam, OutputRole, ParamKind, ScalarExpr, StepBuilder,
    };

    fn dummy_mod() -> ModuleDecl {
        ModuleDecl {
            sha256: "a".repeat(64),
            source: "k.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: "sm_90a".to_owned(),
        }
    }

    fn unary_op(entry: &str) -> OpDecl {
        OpDecl {
            params: vec![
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
            ],
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: "m".to_owned(),
                        entry: entry.to_owned(),
                    },
                    grid: [
                        ScalarExpr::var("tokens"),
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                    ],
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
        }
    }

    #[test]
    fn profile_analysis_detects_hotspots_bubbles_fusion_roi_and_parallel_branches() {
        let tok = || ScalarExpr::var("tokens");
        let graph = StepBuilder::new()
            .var("tokens", 32)
            .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 1024)
            .output_buf("out_a", OutputRole::Logits, DType::F32, tok() * 1024)
            .output_buf(
                "out_b",
                OutputRole::Custom("aux".to_owned()),
                DType::F32,
                tok() * 1024,
            )
            .workspace("ws_mid", DType::F32, tok() * 1024)
            .module("m", dummy_mod())
            .op("op_norm", unary_op("k_norm"))
            .op("op_act", unary_op("k_act"))
            .op("op_side", unary_op("k_side"))
            .step_program("main", true, Some(BatchRole::tokens("tokens")), |p| {
                p.call("op_norm", |c| c.bufs([("src", "in_x"), ("dst", "ws_mid")]));
                p.call("op_act", |c| c.bufs([("src", "ws_mid"), ("dst", "out_a")]));
                p.call("op_side", |c| c.bufs([("src", "in_x"), ("dst", "out_b")]));
            })
            .build();

        let events = vec![
            ProfileKernelEvent {
                program_name: Some("main".to_owned()),
                call_idx: Some(0),
                op_name: Some("op_norm".to_owned()),
                lane: Some(0),
                kernel_name: "k_norm".to_owned(),
                start_ns: 1_000,
                end_ns: 5_000,
            },
            ProfileKernelEvent {
                program_name: Some("main".to_owned()),
                call_idx: Some(1),
                op_name: Some("op_act".to_owned()),
                lane: Some(0),
                kernel_name: "k_act".to_owned(),
                start_ns: 8_000, // 3000ns bubble!
                end_ns: 10_000,
            },
            ProfileKernelEvent {
                program_name: Some("main".to_owned()),
                call_idx: Some(2),
                op_name: Some("op_side".to_owned()),
                lane: Some(0),
                kernel_name: "k_side".to_owned(),
                start_ns: 11_000, // 1000ns bubble!
                end_ns: 16_000,
            },
        ];

        let rep = analyze_profile(&events, Some(&graph));
        assert_eq!(rep.kernel_count, 3);
        assert_eq!(rep.total_gpu_span_ns, 15_000);
        assert_eq!(rep.active_union_ns, 11_000);
        assert_eq!(rep.total_bubble_ns, 4_000);
        assert_eq!(rep.op_hotspots[0].op_name, "op_side");
        assert_eq!(rep.fusion_candidates.len(), 1);
        assert_eq!(rep.fusion_candidates[0].shared_workspace, "ws_mid");
        assert_eq!(rep.fusion_candidates[0].inter_call_bubble_ns, 3_000);
        assert_eq!(rep.parallel_opportunities.len(), 1);
        assert_eq!(rep.parallel_opportunities[0].first_op, "op_act");
        assert_eq!(rep.parallel_opportunities[0].second_op, "op_side");
        assert_eq!(rep.parallel_opportunities[0].overlap_potential_ns, 2_000);

        // Multi-sample trace (2 passes) must preserve exact per-pass inter-call bubble!
        let mut two_pass = events.clone();
        for ev in &events {
            let mut second = ev.clone();
            second.start_ns += 50_000;
            second.end_ns += 50_000;
            two_pass.push(second);
        }
        let rep2 = analyze_profile(&two_pass, Some(&graph));
        assert_eq!(rep2.fusion_candidates[0].inter_call_bubble_ns, 3_000);
        assert_eq!(rep2.fusion_candidates[0].combined_kernel_ns, 6_000);
    }

    #[test]
    fn analyze_profile_segments_excludes_inter_segment_pauses() {
        let seg_a = vec![
            ProfileKernelEvent {
                program_name: Some("prog_a".to_owned()),
                call_idx: Some(0),
                op_name: Some("op_a".to_owned()),
                lane: Some(0),
                kernel_name: "k_a".to_owned(),
                start_ns: 1_000,
                end_ns: 5_000,
            },
            ProfileKernelEvent {
                program_name: Some("prog_a".to_owned()),
                call_idx: Some(1),
                op_name: Some("op_b".to_owned()),
                lane: Some(0),
                kernel_name: "k_b".to_owned(),
                start_ns: 6_000,
                end_ns: 11_000,
            },
        ];
        // Second segment captured 10 seconds later after L2 flush and prefix setup.
        let seg_b = vec![
            ProfileKernelEvent {
                program_name: Some("prog_b".to_owned()),
                call_idx: Some(0),
                op_name: Some("op_a".to_owned()),
                lane: Some(0),
                kernel_name: "k_a".to_owned(),
                start_ns: 10_000_001_000,
                end_ns: 10_000_011_000,
            },
            ProfileKernelEvent {
                program_name: Some("prog_b".to_owned()),
                call_idx: Some(1),
                op_name: Some("op_b".to_owned()),
                lane: Some(0),
                kernel_name: "k_b".to_owned(),
                start_ns: 10_000_013_000,
                end_ns: 10_000_021_000,
            },
        ];
        let rep = analyze_profile_segments(&[&seg_a, &seg_b], None);
        assert_eq!(rep.kernel_count, 4);
        assert_eq!(rep.total_gpu_span_ns, 10_000 + 20_000);
        assert_eq!(rep.active_union_ns, 9_000 + 18_000);
        assert_eq!(rep.total_bubble_ns, 1_000 + 2_000);
        assert!((rep.bubble_pct - 10.0).abs() < 1e-6);
        assert_eq!(rep.top_bubbles.len(), 2);
        assert_eq!(rep.top_bubbles[0].gap_ns, 2_000);
    }
}
