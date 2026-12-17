//! Static `StepGraph` call alignment and mutable resource I/O set extraction.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use veriengine_step::{
    BufferKind, CallArg, Diagnostic, DimExpr, LaunchAction, ModuleDecl, OpDecl, ScalarConst,
    StepGraph, StepGraphIr, VerifiedStepGraph, graph_ir,
};

use crate::runner::ResourceId;

/// Static alignment region between reference program A and candidate program B.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AlignedRegion {
    Equal {
        a_range: Range<usize>,
        b_range: Range<usize>,
    },
    Changed {
        a_range: Range<usize>,
        b_range: Range<usize>,
        summary: String,
    },
}

/// Static `StepGraph` diff plan providing aligned checkpoint boundaries `(bound_a, bound_b)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphDiffPlan {
    pub program: String,
    pub calls_a: usize,
    pub calls_b: usize,
    pub regions: Vec<AlignedRegion>,
    /// Monotonically increasing checkpoint boundary pairs `(a_idx, b_idx)` starting at `(0, 0)`
    /// and ending at `(calls_a, calls_b)`. Never splits the interior of a fused span.
    pub boundaries: Vec<(usize, usize)>,
    pub changed_region_count: usize,
}

/// Static read-set and write-set of mutable resources for a call range.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RangeIoSets {
    pub reads: BTreeSet<ResourceId>,
    pub writes: BTreeSet<ResourceId>,
}

/// Computes the exact mutable `reads` and `writes` sets for `graph.programs[program].calls[range]`.
/// Read-only `Weight`, `Staging`, and `Peer` buffers are excluded because they cannot mutate during a step.
pub fn compute_range_io_sets(
    graph: &StepGraph,
    program: &str,
    range: Range<usize>,
) -> Result<RangeIoSets, Diagnostic> {
    compute_range_io_sets_ir(graph_ir(graph), program, range)
}

fn compute_range_io_sets_ir(
    graph: &StepGraphIr,
    program: &str,
    range: Range<usize>,
) -> Result<RangeIoSets, Diagnostic> {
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
    if range.start > range.end || range.end > prog.calls.len() {
        return Err(Diagnostic::caller_api(
            format!("programs.{program}.call_range"),
            format!("0 <= start <= end <= {}", prog.calls.len()),
            format!("{}..{}", range.start, range.end),
            "invalid call range",
        ));
    }

    let mut io = RangeIoSets::default();
    for call in &prog.calls[range] {
        let Some(op_decl) = graph.op(call.op) else {
            continue;
        };
        for (param, arg) in op_decl.params.iter().zip(&call.args) {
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
                    if param.access.is_read() {
                        io.reads.insert(id.clone());
                    }
                    if param.access.is_write() {
                        io.writes.insert(id);
                    }
                }
                CallArg::State { state, .. } => {
                    let Some(st_decl) = graph.state(*state) else {
                        continue;
                    };
                    let id = ResourceId::State(st_decl.name.clone());
                    if param.access.is_read() {
                        io.reads.insert(id.clone());
                    }
                    if param.access.is_write() {
                        io.writes.insert(id);
                    }
                }
                CallArg::Dim(_) | CallArg::Const(_) => {}
            }
        }
    }
    Ok(io)
}

/// Computes a deterministic static call alignment between `graph_a` and `graph_b` for `program`.
pub fn diff_step_graphs(
    graph_a: &VerifiedStepGraph,
    graph_b: &VerifiedStepGraph,
    program: &str,
) -> Result<GraphDiffPlan, Diagnostic> {
    let ga = graph_ir(graph_a.graph());
    let gb = graph_ir(graph_b.graph());
    let prog_a = ga
        .program_id(program)
        .and_then(|id| ga.program(id))
        .ok_or_else(|| {
            Diagnostic::verify(
                format!("graph_a.programs.{program}"),
                "declared program",
                program,
                "program missing in reference graph A",
            )
        })?;
    let prog_b = gb
        .program_id(program)
        .and_then(|id| gb.program(id))
        .ok_or_else(|| {
            Diagnostic::verify(
                format!("graph_b.programs.{program}"),
                "declared program",
                program,
                "program missing in candidate graph B",
            )
        })?;

    let sigs_a: Vec<[u8; 32]> = prog_a
        .calls
        .iter()
        .map(|c| canonical_call_digest(ga, c))
        .collect::<Result<Vec<_>, _>>()?;
    let sigs_b: Vec<[u8; 32]> = prog_b
        .calls
        .iter()
        .map(|c| canonical_call_digest(gb, c))
        .collect::<Result<Vec<_>, _>>()?;

    let na = sigs_a.len();
    let nb = sigs_b.len();

    // Standard deterministic LCS alignment over call signatures.
    let mut dp = vec![vec![0u32; nb + 1]; na + 1];
    for i in (0..na).rev() {
        for j in (0..nb).rev() {
            dp[i][j] = if sigs_a[i] == sigs_b[j] {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }

    let mut matched_pairs: Vec<(usize, usize)> = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < na && j < nb {
        if sigs_a[i] == sigs_b[j] {
            matched_pairs.push((i, j));
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }

    let mut regions = Vec::new();
    let mut boundaries = vec![(0usize, 0usize)];
    let mut changed_region_count = 0usize;
    let (mut cur_a, mut cur_b) = (0usize, 0usize);
    let mut p_idx = 0usize;

    while p_idx < matched_pairs.len() {
        let (ma, mb) = matched_pairs[p_idx];
        if cur_a < ma || cur_b < mb {
            emit_changed_region(
                ga,
                gb,
                program,
                cur_a..ma,
                cur_b..mb,
                &mut regions,
                &mut boundaries,
            );
            changed_region_count += 1;
            cur_a = ma;
            cur_b = mb;
        }
        let eq_start_a = cur_a;
        let eq_start_b = cur_b;
        while p_idx < matched_pairs.len()
            && matched_pairs[p_idx].0 == cur_a
            && matched_pairs[p_idx].1 == cur_b
        {
            cur_a += 1;
            cur_b += 1;
            boundaries.push((cur_a, cur_b));
            p_idx += 1;
        }
        regions.push(AlignedRegion::Equal {
            a_range: eq_start_a..cur_a,
            b_range: eq_start_b..cur_b,
        });
    }

    if cur_a < na || cur_b < nb {
        emit_changed_region(
            ga,
            gb,
            program,
            cur_a..na,
            cur_b..nb,
            &mut regions,
            &mut boundaries,
        );
        changed_region_count += 1;
    }

    Ok(GraphDiffPlan {
        program: program.to_owned(),
        calls_a: na,
        calls_b: nb,
        regions,
        boundaries,
        changed_region_count,
    })
}

fn emit_changed_region(
    ga: &StepGraphIr,
    gb: &StepGraphIr,
    program: &str,
    a_range: Range<usize>,
    b_range: Range<usize>,
    regions: &mut Vec<AlignedRegion>,
    boundaries: &mut Vec<(usize, usize)>,
) {
    let ops_a: Vec<&str> = ga
        .program_id(program)
        .and_then(|id| ga.program(id))
        .map(|p| {
            p.calls[a_range.clone()]
                .iter()
                .map(|c| ga.op(c.op).map_or("<missing>", |o| o.name.as_str()))
                .collect()
        })
        .unwrap_or_default();
    let ops_b: Vec<&str> = gb
        .program_id(program)
        .and_then(|id| gb.program(id))
        .map(|p| {
            p.calls[b_range.clone()]
                .iter()
                .map(|c| gb.op(c.op).map_or("<missing>", |o| o.name.as_str()))
                .collect()
        })
        .unwrap_or_default();

    // Split an equal-length changed hunk 1-to-1 ONLY when it is a single call OR every aligned
    // pair writes the exact same resource set (e.g., global kernel replacement across layers).
    // Reordered independent ops `[op1(->b1), op2(->b2)] -> [op2(->b2), op1(->b1)]` have differing
    // per-offset write sets and must stay atomic so binary search never splits their interior.
    let can_split_one_to_one = a_range.len() == b_range.len()
        && !a_range.is_empty()
        && (a_range.len() == 1
            || (0..a_range.len()).all(|offset| {
                let ca = a_range.start + offset;
                let cb = b_range.start + offset;
                let wa = compute_range_io_sets_ir(ga, program, ca..(ca + 1))
                    .map(|io| io.writes)
                    .unwrap_or_default();
                let wb = compute_range_io_sets_ir(gb, program, cb..(cb + 1))
                    .map(|io| io.writes)
                    .unwrap_or_default();
                wa == wb
            }));

    if can_split_one_to_one {
        for offset in 0..a_range.len() {
            let ca = a_range.start + offset;
            let cb = b_range.start + offset;
            let summary = format!("{} -> {}", ops_a[offset], ops_b[offset]);
            regions.push(AlignedRegion::Changed {
                a_range: ca..(ca + 1),
                b_range: cb..(cb + 1),
                summary,
            });
            boundaries.push((ca + 1, cb + 1));
        }
    } else {
        let summary = format!("[{}] -> [{}]", ops_a.join(", "), ops_b.join(", "));
        regions.push(AlignedRegion::Changed {
            a_range: a_range.clone(),
            b_range: b_range.clone(),
            summary,
        });
        boundaries.push((a_range.end, b_range.end));
    }
}

#[derive(Serialize)]
enum CanonicalDimExpr<'a> {
    Const(u64),
    Var(&'a str),
    Param(u16),
    Rank(&'a str),
    Add(Box<CanonicalDimExpr<'a>>, Box<CanonicalDimExpr<'a>>),
    Mul(Box<CanonicalDimExpr<'a>>, Box<CanonicalDimExpr<'a>>),
    CeilDiv(Box<CanonicalDimExpr<'a>>, u64),
    Clamp(Box<CanonicalDimExpr<'a>>, u64, u64),
}

fn canonicalize_dim<'a>(graph: &'a StepGraphIr, expr: &'a DimExpr) -> CanonicalDimExpr<'a> {
    match expr {
        DimExpr::Const(c) => CanonicalDimExpr::Const(*c),
        DimExpr::Var(v) => {
            CanonicalDimExpr::Var(graph.var(*v).map_or("<missing>", |d| d.name.as_str()))
        }
        DimExpr::Param(p) => CanonicalDimExpr::Param(p.0),
        DimExpr::Rank(g) => {
            CanonicalDimExpr::Rank(graph.group(*g).map_or("<missing>", |d| d.name.as_str()))
        }
        DimExpr::Add(a, b) => CanonicalDimExpr::Add(
            Box::new(canonicalize_dim(graph, a)),
            Box::new(canonicalize_dim(graph, b)),
        ),
        DimExpr::Mul(a, b) => CanonicalDimExpr::Mul(
            Box::new(canonicalize_dim(graph, a)),
            Box::new(canonicalize_dim(graph, b)),
        ),
        DimExpr::CeilDiv(expr, divisor) => {
            CanonicalDimExpr::CeilDiv(Box::new(canonicalize_dim(graph, expr)), *divisor)
        }
        DimExpr::Clamp { expr, start, len } => {
            CanonicalDimExpr::Clamp(Box::new(canonicalize_dim(graph, expr)), *start, *len)
        }
    }
}

#[derive(Serialize)]
enum CanonicalCallArg<'a> {
    Buffer {
        name: &'a str,
        byte_offset: CanonicalDimExpr<'a>,
    },
    State {
        name: &'a str,
        byte_offset: CanonicalDimExpr<'a>,
    },
    Dim(CanonicalDimExpr<'a>),
    ScalarConst(ScalarConst),
}

#[derive(Serialize)]
struct CanonicalCall<'a> {
    op: &'a str,
    args: Vec<(&'a str, CanonicalCallArg<'a>)>,
    lane: u32,
    op_decl: &'a OpDecl,
    /// Resolved modules in the exact order referenced by `op_decl.launches`, making the digest
    /// invariant to `ModuleId` compaction across orphan pruning.
    launch_modules: Vec<Option<&'a ModuleDecl>>,
    /// Resolved topology group names for collective launches.
    launch_groups: Vec<Option<&'a str>>,
}

fn canonical_call_digest(
    graph: &StepGraphIr,
    call: &veriengine_step::CallDecl,
) -> Result<[u8; 32], Diagnostic> {
    let op_decl = graph.op(call.op).ok_or_else(|| {
        Diagnostic::verify(
            format!("ops.{}", call.op.0),
            "declared op",
            call.op.0.to_string(),
            "call references missing op",
        )
    })?;

    let mut args = Vec::with_capacity(call.args.len());
    for (param, arg) in op_decl.params.iter().zip(&call.args) {
        let carg = match arg {
            CallArg::Buffer { buf, byte_offset } => CanonicalCallArg::Buffer {
                name: graph.buf(*buf).map_or("<missing>", |b| b.name.as_str()),
                byte_offset: canonicalize_dim(graph, byte_offset),
            },
            CallArg::State { state, byte_offset } => CanonicalCallArg::State {
                name: graph.state(*state).map_or("<missing>", |s| s.name.as_str()),
                byte_offset: canonicalize_dim(graph, byte_offset),
            },
            CallArg::Dim(expr) => CanonicalCallArg::Dim(canonicalize_dim(graph, expr)),
            CallArg::Const(c) => CanonicalCallArg::ScalarConst(*c),
        };
        args.push((param.name.as_str(), carg));
    }

    let mut launch_modules = Vec::with_capacity(op_decl.launches.len());
    let mut launch_groups = Vec::with_capacity(op_decl.launches.len());
    let mut module_index_remap: BTreeMap<u32, u32> = BTreeMap::new();
    let mut normalized_op = op_decl.clone();
    for spec in &mut normalized_op.launches {
        match &mut spec.action {
            LaunchAction::Kernel { module, .. } => {
                let mdecl = graph.module(*module);
                let next_idx = module_index_remap.len() as u32;
                let norm = *module_index_remap.entry(module.0).or_insert(next_idx);
                module.0 = norm;
                launch_modules.push(mdecl);
                launch_groups.push(None);
            }
            LaunchAction::Collective { group, .. }
            | LaunchAction::Send { group, .. }
            | LaunchAction::Recv { group, .. } => {
                let gname = graph.group(*group).map(|g| g.name.as_str());
                group.0 = 0;
                launch_modules.push(None);
                launch_groups.push(gname);
            }
            LaunchAction::Gemm { .. } => {
                launch_modules.push(None);
                launch_groups.push(None);
            }
        }
    }

    let canon = CanonicalCall {
        op: &op_decl.name,
        args,
        lane: call.lane,
        op_decl: &normalized_op,
        launch_modules,
        launch_groups,
    };
    let bytes = serde_json::to_vec(&canon).map_err(|err| {
        Diagnostic::verify(
            format!("canonical_call.{}", op_decl.name),
            "serializable call",
            err.to_string(),
            "failed to serialize canonical call signature",
        )
    })?;
    Ok(Sha256::digest(&bytes).into())
}
