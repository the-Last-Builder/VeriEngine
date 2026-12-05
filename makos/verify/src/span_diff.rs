//! Static `StepGraph` call alignment, 64-byte write-set delta snapshots, and
//! A→`load_over`→B binary-search + isolated Span differential replay.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use makos_step::{
    BufferKind, CallArg, DType, LaunchTarget, ModuleDecl, OpDecl, ParamAccess, ScalarExpr,
    StepGraph, VerifiedStepGraph,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::VerifyError;
use crate::report::{CommandReport, FactLine, Verdict};
use crate::side::{ResourceId, SpanDiffSide, bf16_to_f32, f16_to_f32};

/// Alignment granularity (bytes) of compact write-set delta snapshots.
pub const WRITE_SET_LINE_BYTES: usize = 64;

/// Single modified 64-byte aligned line inside a [`DeltaSnapshot64`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaChunk64 {
    pub line_offset: u64,
    pub len: u8,
    pub data: [u8; WRITE_SET_LINE_BYTES],
}

/// Compact 64-byte write-set delta capturing only bytes modified across one span or call range.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeltaSnapshot64 {
    pub resources: BTreeMap<ResourceId, Vec<DeltaChunk64>>,
    pub total_scanned_bytes: u64,
    pub total_changed_bytes: u64,
}

impl DeltaSnapshot64 {
    /// Computes the 64-byte aligned delta from `before` to `after` for `res` and appends any
    /// modified chunks into `self`.
    pub fn record_resource_diff(
        &mut self,
        res: ResourceId,
        before: &[u8],
        after: &[u8],
    ) -> Result<(), VerifyError> {
        if before.len() != after.len() {
            return Err(VerifyError::verify(
                format!("delta64.{}", res.label()),
                format!("{} bytes matching pre-span size", before.len()),
                format!("{} bytes", after.len()),
                "resource active byte length changed mid-step",
            ));
        }
        self.total_scanned_bytes = self.total_scanned_bytes.saturating_add(after.len() as u64);
        let mut chunks = Vec::new();
        let mut off = 0usize;
        while off < after.len() {
            let len = (after.len() - off).min(WRITE_SET_LINE_BYTES);
            if before[off..off + len] != after[off..off + len] {
                let mut data = [0u8; WRITE_SET_LINE_BYTES];
                data[..len].copy_from_slice(&after[off..off + len]);
                chunks.push(DeltaChunk64 {
                    line_offset: off as u64,
                    len: len as u8,
                    data,
                });
                self.total_changed_bytes = self.total_changed_bytes.saturating_add(len as u64);
            }
            off += WRITE_SET_LINE_BYTES;
        }
        if !chunks.is_empty() {
            self.resources.insert(res, chunks);
        }
        Ok(())
    }

    /// Applies all stored 64-byte deltas for `res` onto host buffer `dst`.
    pub fn apply_to_host(&self, res: &ResourceId, dst: &mut [u8]) -> Result<(), VerifyError> {
        let Some(chunks) = self.resources.get(res) else {
            return Ok(());
        };
        for chunk in chunks {
            let start = usize::try_from(chunk.line_offset).map_err(|_| {
                VerifyError::verify(
                    format!("delta64.{}", res.label()),
                    "offset fitting in usize",
                    chunk.line_offset.to_string(),
                    "delta chunk offset overflow",
                )
            })?;
            let end = start.saturating_add(chunk.len as usize);
            if end > dst.len() {
                return Err(VerifyError::verify(
                    format!("delta64.{}", res.label()),
                    format!("<= {} bytes", dst.len()),
                    format!("{start}..{end}"),
                    "delta chunk exceeds target buffer size",
                ));
            }
            dst[start..end].copy_from_slice(&chunk.data[..chunk.len as usize]);
        }
        Ok(())
    }
}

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
/// Read-only `Weight` and `Peer` buffers are excluded because they cannot mutate during a step.
pub fn compute_range_io_sets(
    graph: &StepGraph,
    program: &str,
    range: Range<usize>,
) -> Result<RangeIoSets, VerifyError> {
    let prog = graph.programs.get(program).ok_or_else(|| {
        VerifyError::verify(
            format!("programs.{program}"),
            "declared program in StepGraph",
            program,
            "program not found in StepGraph",
        )
    })?;
    if range.start > range.end || range.end > prog.calls.len() {
        return Err(VerifyError::caller_api(
            format!("programs.{program}.call_range"),
            format!("0 <= start <= end <= {}", prog.calls.len()),
            format!("{}..{}", range.start, range.end),
            "invalid call range",
        ));
    }

    let mut io = RangeIoSets::default();
    for call in &prog.calls[range] {
        let Some(op_decl) = graph.ops.get(&call.op) else {
            continue;
        };
        for param in &op_decl.params {
            match call.args.get(&param.name) {
                Some(CallArg::Buffer { name, .. }) => {
                    let Some(buf_decl) = graph.buffers.get(name) else {
                        continue;
                    };
                    if matches!(
                        buf_decl.kind,
                        BufferKind::Weight { .. }
                            | BufferKind::Source { .. }
                            | BufferKind::Peer { .. }
                    ) {
                        continue;
                    }
                    let id = ResourceId::Buffer(name.clone());
                    if param.access.is_read() {
                        io.reads.insert(id.clone());
                    }
                    if param.access.is_write() {
                        io.writes.insert(id);
                    }
                }
                Some(CallArg::State { name, .. }) => {
                    let id = ResourceId::State(name.clone());
                    if param.access.is_read() {
                        io.reads.insert(id.clone());
                    }
                    if param.access.is_write() {
                        io.writes.insert(id);
                    }
                }
                _ => {}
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
) -> Result<GraphDiffPlan, VerifyError> {
    let ga = graph_a.graph();
    let gb = graph_b.graph();
    let prog_a = ga.programs.get(program).ok_or_else(|| {
        VerifyError::verify(
            format!("graph_a.programs.{program}"),
            "declared program",
            program,
            "program missing in reference graph A",
        )
    })?;
    let prog_b = gb.programs.get(program).ok_or_else(|| {
        VerifyError::verify(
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
    ga: &StepGraph,
    gb: &StepGraph,
    program: &str,
    a_range: Range<usize>,
    b_range: Range<usize>,
    regions: &mut Vec<AlignedRegion>,
    boundaries: &mut Vec<(usize, usize)>,
) {
    let ops_a: Vec<&str> = ga.programs[program].calls[a_range.clone()]
        .iter()
        .map(|c| c.op.as_str())
        .collect();
    let ops_b: Vec<&str> = gb.programs[program].calls[b_range.clone()]
        .iter()
        .map(|c| c.op.as_str())
        .collect();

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
                let wa = compute_range_io_sets(ga, program, ca..(ca + 1))
                    .map(|io| io.writes)
                    .unwrap_or_default();
                let wb = compute_range_io_sets(gb, program, cb..(cb + 1))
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
struct CanonicalCall<'a> {
    op: &'a str,
    args: &'a BTreeMap<String, CallArg>,
    lane: u32,
    op_decl: &'a OpDecl,
    modules: BTreeMap<String, &'a ModuleDecl>,
}

fn canonical_call_digest(
    graph: &StepGraph,
    call: &makos_step::CallDecl,
) -> Result<[u8; 32], VerifyError> {
    let op_decl = graph.ops.get(&call.op).ok_or_else(|| {
        VerifyError::verify(
            format!("ops.{}", call.op),
            "declared op",
            &call.op,
            "call references missing op",
        )
    })?;
    let mut modules = BTreeMap::new();
    for launch in &op_decl.implementation.launches {
        if let LaunchTarget::Kernel { module, .. } = &launch.target
            && let Some(mdecl) = graph.modules.get(module)
        {
            modules.insert(module.clone(), mdecl);
        }
    }
    let canon = CanonicalCall {
        op: &call.op,
        args: &call.args,
        lane: call.lane,
        op_decl,
        modules,
    };
    let bytes = serde_json::to_vec(&canon).map_err(|err| {
        VerifyError::verify(
            format!("canonical_call.{}", call.op),
            "serializable call",
            err.to_string(),
            "failed to serialize canonical call signature",
        )
    })?;
    Ok(Sha256::digest(&bytes).into())
}

/// Dtype-aware numerical difference metrics comparing two byte slices of one resource.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResourceDiffMetrics {
    pub resource: String,
    pub dtype: String,
    pub total_bytes: usize,
    pub mismatch_bytes: usize,
    pub first_mismatch_offset: Option<usize>,
    pub nan_count_a: usize,
    pub nan_count_b: usize,
    pub max_abs_diff: f64,
    pub mean_abs_diff: f64,
    pub rmse: f64,
    pub cosine_sim: f64,
    pub exceeds_tolerance: bool,
}

/// Computes dtype-aware numerical metrics comparing raw little-endian bytes `a` vs `b`.
pub fn dtype_diff_metrics(
    resource: &ResourceId,
    dtype: Option<DType>,
    a: &[u8],
    b: &[u8],
    atol: f64,
    rtol: f64,
) -> Result<ResourceDiffMetrics, VerifyError> {
    if a.len() != b.len() {
        return Err(VerifyError::verify(
            format!("diff.{}", resource.label()),
            format!("{} bytes matching reference", a.len()),
            format!("{} bytes", b.len()),
            "resource byte length mismatch between graph A and graph B",
        ));
    }

    let mut mismatch_bytes = 0usize;
    let mut first_mismatch_offset = None;
    for (idx, (&ba, &bb)) in a.iter().zip(b.iter()).enumerate() {
        if ba != bb {
            mismatch_bytes += 1;
            if first_mismatch_offset.is_none() {
                first_mismatch_offset = Some(idx);
            }
        }
    }

    let dtype_label = match dtype {
        Some(dt) => format!("{dt:?}"),
        None => "OpaqueBytes".to_owned(),
    };

    match dtype {
        Some(DType::F32) if a.len().is_multiple_of(4) => {
            let va: Vec<f64> = a
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f64::from(f32::from_le_bytes(c)))
                .collect();
            let vb: Vec<f64> = b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f64::from(f32::from_le_bytes(c)))
                .collect();
            Ok(float_vec_metrics(
                resource.label(),
                dtype_label,
                a.len(),
                mismatch_bytes,
                first_mismatch_offset,
                &va,
                &vb,
                atol,
                rtol,
            ))
        }
        Some(DType::BF16) if a.len().is_multiple_of(2) => {
            let va: Vec<f64> = a
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f64::from(bf16_to_f32(u16::from_le_bytes(c))))
                .collect();
            let vb: Vec<f64> = b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f64::from(bf16_to_f32(u16::from_le_bytes(c))))
                .collect();
            Ok(float_vec_metrics(
                resource.label(),
                dtype_label,
                a.len(),
                mismatch_bytes,
                first_mismatch_offset,
                &va,
                &vb,
                atol,
                rtol,
            ))
        }
        Some(DType::F16) if a.len().is_multiple_of(2) => {
            let va: Vec<f64> = a
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f64::from(f16_to_f32(u16::from_le_bytes(c))))
                .collect();
            let vb: Vec<f64> = b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f64::from(f16_to_f32(u16::from_le_bytes(c))))
                .collect();
            Ok(float_vec_metrics(
                resource.label(),
                dtype_label,
                a.len(),
                mismatch_bytes,
                first_mismatch_offset,
                &va,
                &vb,
                atol,
                rtol,
            ))
        }
        _ => {
            // Exact byte/integer comparison (also applies to opaque State pools unless BF16/F32).
            let max_abs = if mismatch_bytes > 0 {
                a.iter()
                    .zip(b.iter())
                    .map(|(&x, &y)| f64::from((x as i16 - y as i16).abs()))
                    .fold(0.0f64, f64::max)
            } else {
                0.0
            };
            Ok(ResourceDiffMetrics {
                resource: resource.label(),
                dtype: dtype_label,
                total_bytes: a.len(),
                mismatch_bytes,
                first_mismatch_offset,
                nan_count_a: 0,
                nan_count_b: 0,
                max_abs_diff: max_abs,
                mean_abs_diff: if a.is_empty() {
                    0.0
                } else {
                    (mismatch_bytes as f64) / (a.len() as f64)
                },
                rmse: max_abs,
                cosine_sim: if mismatch_bytes == 0 { 1.0 } else { 0.0 },
                exceeds_tolerance: mismatch_bytes > 0,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn float_vec_metrics(
    resource: String,
    dtype: String,
    total_bytes: usize,
    mismatch_bytes: usize,
    first_mismatch_offset: Option<usize>,
    va: &[f64],
    vb: &[f64],
    atol: f64,
    rtol: f64,
) -> ResourceDiffMetrics {
    let mut nan_count_a = 0usize;
    let mut nan_count_b = 0usize;
    let mut max_abs = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    let mut exceeds = false;
    let mut finite_pairs = 0usize;

    for (&x, &y) in va.iter().zip(vb.iter()) {
        if !x.is_finite() {
            nan_count_a += 1;
        }
        if !y.is_finite() {
            nan_count_b += 1;
        }
        if !x.is_finite() || !y.is_finite() {
            if x.is_nan() != y.is_nan() || x != y {
                exceeds = true;
            }
            continue;
        }
        let d = (x - y).abs();
        if d > atol + rtol * x.abs().max(y.abs()) {
            exceeds = true;
        }
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += d;
        sum_sq += d * d;
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
        finite_pairs += 1;
    }

    let mean_abs = if finite_pairs == 0 {
        0.0
    } else {
        sum_abs / (finite_pairs as f64)
    };
    let rmse = if finite_pairs == 0 {
        0.0
    } else {
        (sum_sq / (finite_pairs as f64)).sqrt()
    };
    let denom = norm_a.sqrt() * norm_b.sqrt();
    let cosine_sim = if denom > 0.0 {
        (dot / denom).clamp(-1.0, 1.0)
    } else if max_abs == 0.0 {
        1.0
    } else {
        0.0
    };

    ResourceDiffMetrics {
        resource,
        dtype,
        total_bytes,
        mismatch_bytes,
        first_mismatch_offset,
        nan_count_a,
        nan_count_b,
        max_abs_diff: max_abs,
        mean_abs_diff: mean_abs,
        rmse,
        cosine_sim,
        exceeds_tolerance: exceeds || nan_count_a > 0 || nan_count_b > 0,
    }
}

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

impl SpanDiffReport {
    /// Formats this span-diff report into the unified CLI [`CommandReport`].
    pub fn into_command_report(self, total_duration_ms: Option<u64>) -> CommandReport {
        let ratio = if self.delta64_scanned_bytes > 0 {
            (self.delta64_stored_bytes as f64) / (self.delta64_scanned_bytes as f64)
        } else {
            0.0
        };
        let mut facts = vec![
            FactLine::new("graph_diff", None)
                .field("program", &self.program)
                .field("calls_a", self.calls_a)
                .field("calls_b", self.calls_b)
                .field("intervals", self.aligned_intervals)
                .field("changed_regions", self.changed_regions),
            FactLine::new("delta64", None)
                .field("scanned_bytes", self.delta64_scanned_bytes)
                .field("stored_bytes", self.delta64_stored_bytes)
                .field("density", format!("{ratio:.4}"))
                .field("bsearch_probes", self.binary_search_probes),
        ];

        let summary = if let Some(ref div) = self.diverging_span {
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
                self.program, self.aligned_intervals
            )
        };

        let verdict = self.verdict;
        let details = serde_json::to_value(&self).unwrap_or(serde_json::Value::Null);
        CommandReport {
            command: "diff".to_owned(),
            verdict,
            summary,
            facts,
            total_duration_ms,
            details,
        }
    }
}

/// Complete outcome of [`run_span_diff`], including optional exported raw bytes for the failing tensor.
#[derive(Clone, Debug)]
pub struct SpanDiffOutcome {
    pub report: SpanDiffReport,
    /// Optional `(resource_label, dtype_name, bytes_a, bytes_b)` captured when `capture_failing_tensors = true`.
    pub exported_tensors: Vec<(String, String, Vec<u8>, Vec<u8>)>,
}

/// Executes full A→`load_over`→B 64-byte write-set Span differential localization:
/// 1. Aligns calls of `graph_a` and `graph_b` statically;
/// 2. Runs A once through aligned intervals, recording compact 64B write-set deltas;
/// 3. Unloads A and hot-loads B via [`SpanDiffSide::switch_to_candidate`] (zero double weight VRAM);
/// 4. Verifies end-to-end equivalence; if divergent, binary-searches aligned boundaries in O(log M);
/// 5. Performs isolated span replay at the narrowed span by restoring A's exact pre-span 64B
///    state onto `read_set ∪ write_set` and running only that span on B.
pub fn run_span_diff(
    side: &mut dyn SpanDiffSide,
    config: &SpanDiffConfig,
) -> Result<SpanDiffOutcome, VerifyError> {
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

    // Swap A -> B via `load_over` (never holding A and B resident simultaneously).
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
    let a_ops: Vec<String> = graph_a.graph().programs[&config.program].calls[a_start..a_end]
        .iter()
        .map(|c| c.op.clone())
        .collect();
    let b_ops: Vec<String> = graph_b.graph().programs[&config.program].calls[b_start..b_end]
        .iter()
        .map(|c| c.op.clone())
        .collect();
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
    side: &mut dyn SpanDiffSide,
    ga: &StepGraph,
    gb: &StepGraph,
    program: &str,
    bound_a: usize,
    bound_b: usize,
    initial_state: &BTreeMap<ResourceId, Vec<u8>>,
    a_deltas: &[DeltaSnapshot64],
    delta_count: usize,
    config: &SpanDiffConfig,
) -> Result<Vec<ResourceDiffMetrics>, VerifyError> {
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
        ResourceId::Buffer(name) => graph.buffers.contains_key(name),
        ResourceId::State(name) => graph.states.contains_key(name),
    }
}

fn is_externally_observable(graph: &StepGraph, res: &ResourceId) -> bool {
    match res {
        ResourceId::State(_) => true,
        ResourceId::Buffer(name) => matches!(
            graph.buffers.get(name).map(|b| &b.kind),
            Some(BufferKind::Output { .. } | BufferKind::InOut | BufferKind::Carry)
        ),
    }
}

/// Computes resources live-out at `bound` via kill-aware forward scan over `calls[bound..]`.
///
/// A resource is live-out if any call in `bound..` reads it before a guaranteed full-buffer
/// overwrite (`ParamAccess::Out` at `byte_offset == Const(0)` on an unconditional `Workspace`).
fn compute_live_out_resources(
    graph: &StepGraph,
    program: &str,
    bound: usize,
) -> Result<BTreeSet<ResourceId>, VerifyError> {
    let prog = graph.programs.get(program).ok_or_else(|| {
        VerifyError::verify(
            format!("programs.{program}"),
            "declared program in StepGraph",
            program,
            "program not found in StepGraph",
        )
    })?;
    if bound > prog.calls.len() {
        return Err(VerifyError::caller_api(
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
        for arg in call.args.values() {
            if let CallArg::Buffer { name, byte_offset } = arg
                && !matches!(byte_offset, ScalarExpr::Const(0))
                && matches!(
                    graph.buffers.get(name).map(|b| &b.kind),
                    Some(BufferKind::Workspace)
                )
            {
                sub_sliced_workspaces.insert(name.clone());
            }
        }
    }

    let mut killed: BTreeSet<ResourceId> = BTreeSet::new();
    let mut live: BTreeSet<ResourceId> = BTreeSet::new();

    for call in &prog.calls[bound..] {
        let Some(op_decl) = graph.ops.get(&call.op) else {
            continue;
        };
        let mut call_reads: BTreeSet<ResourceId> = BTreeSet::new();
        for param in &op_decl.params {
            if !param.access.is_read() {
                continue;
            }
            match call.args.get(&param.name) {
                Some(CallArg::Buffer { name, .. }) => {
                    let Some(buf_decl) = graph.buffers.get(name) else {
                        continue;
                    };
                    if matches!(
                        buf_decl.kind,
                        BufferKind::Weight { .. }
                            | BufferKind::Source { .. }
                            | BufferKind::Peer { .. }
                    ) {
                        continue;
                    }
                    let id = ResourceId::Buffer(name.clone());
                    if !killed.contains(&id) {
                        live.insert(id.clone());
                    }
                    call_reads.insert(id);
                }
                Some(CallArg::State { name, .. }) => {
                    let id = ResourceId::State(name.clone());
                    if !killed.contains(&id) {
                        live.insert(id.clone());
                    }
                    call_reads.insert(id);
                }
                _ => {}
            }
        }

        let unconditional_op = !op_decl.implementation.launches.is_empty()
            && op_decl
                .implementation
                .launches
                .iter()
                .all(|l| l.when.is_none());
        if !unconditional_op {
            continue;
        }
        for param in &op_decl.params {
            if param.access != ParamAccess::Out {
                continue;
            }
            if let Some(CallArg::Buffer { name, byte_offset }) = call.args.get(&param.name)
                && matches!(byte_offset, ScalarExpr::Const(0))
                && !sub_sliced_workspaces.contains(name)
                && matches!(
                    graph.buffers.get(name).map(|b| &b.kind),
                    Some(BufferKind::Workspace)
                )
            {
                let id = ResourceId::Buffer(name.clone());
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
) -> Result<BTreeSet<ResourceId>, VerifyError> {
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
    match res {
        ResourceId::Buffer(name) => graph.buffers.get(name).map(|b| b.dtype),
        ResourceId::State(name) => state_dtypes.get(name).copied(),
    }
}

fn collect_launch_targets(graph: &StepGraph, program: &str, range: Range<usize>) -> Vec<String> {
    let mut out = Vec::new();
    let Some(prog) = graph.programs.get(program) else {
        return out;
    };
    for call in &prog.calls[range] {
        if let Some(op) = graph.ops.get(&call.op) {
            for launch in &op.implementation.launches {
                let label = match &launch.target {
                    LaunchTarget::Kernel { module, entry } => format!("{module}::{entry}"),
                    LaunchTarget::Extern(ext) => format!("extern:{ext:?}"),
                };
                if !out.contains(&label) {
                    out.push(label);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use makos_step::{
        BatchRole, BufferDecl, BufferKind, CallArg, CallDecl, Candidate, CandidateProvenance,
        CandidateTarget, DType, InputRole, LaunchArg, LaunchDecl, LaunchTarget, ModuleDecl,
        ModuleKind, OpDecl, OpImpl, OpParam, OutputRole, ParamAccess, ParamKind, ProgramDecl,
        ProgramKind, ProvenanceKind, ScalarExpr, StateDecl, StateKind, StepBuilder,
        splice_and_verify,
    };

    use super::*;

    fn sha(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    /// Builds a 4-call graph exercising separated read/write across buffers AND state:
    ///   call 0: op_write_mid  (in_x -> ws_mid, state_kv)
    ///   call 1: op_scale_mid  (ws_mid -> ws_scaled)   [reads what call 0 wrote!]
    ///   call 2: op_read_state (ws_scaled, state_kv -> ws_post) [reads BOTH ws_scaled & state_kv!]
    ///   call 3: op_finalize   (ws_post -> out_y)
    fn four_stage_graph(mod_sha: char, scale_const: f32) -> VerifiedStepGraph {
        let mk_unary_op = |entry: &str, scale: f32| OpDecl {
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
                        module: "m0".to_owned(),
                        entry: entry.to_owned(),
                    },
                    grid: [
                        ScalarExpr::constant(1),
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
                        LaunchArg::const_f32(scale),
                    ],
                }],
            },
        };

        let op_write_mid = OpDecl {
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
                OpParam {
                    name: "st".to_owned(),
                    kind: ParamKind::State,
                    access: ParamAccess::InOut,
                },
            ],
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: "m0".to_owned(),
                        entry: "write_mid_and_state".to_owned(),
                    },
                    grid: [
                        ScalarExpr::constant(1),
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
                        LaunchArg::Param {
                            name: "st".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ],
                }],
            },
        };

        let op_read_state = OpDecl {
            params: vec![
                OpParam {
                    name: "src".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::In,
                },
                OpParam {
                    name: "st".to_owned(),
                    kind: ParamKind::State,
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
                        module: "m0".to_owned(),
                        entry: "combine_with_state".to_owned(),
                    },
                    grid: [
                        ScalarExpr::constant(1),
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
                            name: "st".to_owned(),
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

        StepBuilder::new()
            .var("n_tok", 8)
            .buffer(
                "in_x",
                BufferDecl {
                    kind: BufferKind::Input {
                        fill: Some(InputRole::Custom("x".to_owned())),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(256),
                    export: false,
                },
            )
            .buffer(
                "ws_mid",
                BufferDecl {
                    kind: BufferKind::Workspace,
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(256),
                    export: false,
                },
            )
            .buffer(
                "ws_scaled",
                BufferDecl {
                    kind: BufferKind::Workspace,
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(256),
                    export: false,
                },
            )
            .buffer(
                "ws_post",
                BufferDecl {
                    kind: BufferKind::Workspace,
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(256),
                    export: false,
                },
            )
            .buffer(
                "out_y",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logits),
                    },
                    dtype: DType::F32,
                    size_bytes: ScalarExpr::constant(256),
                    export: false,
                },
            )
            .state(
                "kv_st",
                StateDecl {
                    kind: StateKind::Paged {
                        bytes_per_token: 64,
                        tokens_per_page: 4,
                    },
                    export: false,
                    shard: None,
                },
            )
            .module(
                "m0",
                ModuleDecl {
                    sha256: sha(mod_sha),
                    source: "m0.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )
            .op("op_write_mid", op_write_mid)
            .op("op_scale_mid", mk_unary_op("scale_mid", scale_const))
            .op("op_read_state", op_read_state)
            .op("op_finalize", mk_unary_op("finalize", 1.0))
            .program(
                "main_step",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: true,
                        batch_role: Some(BatchRole {
                            tokens_var: "n_tok".to_owned(),
                            seqs_var: None,
                        }),
                    },
                    calls: vec![
                        CallDecl {
                            op: "op_write_mid".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "src".to_owned(),
                                    CallArg::Buffer {
                                        name: "in_x".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "dst".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws_mid".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "st".to_owned(),
                                    CallArg::State {
                                        name: "kv_st".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: 0,
                            after: vec![],
                        },
                        CallDecl {
                            op: "op_scale_mid".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "src".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws_mid".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "dst".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws_scaled".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: 0,
                            after: vec![0],
                        },
                        CallDecl {
                            op: "op_read_state".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "src".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws_scaled".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "st".to_owned(),
                                    CallArg::State {
                                        name: "kv_st".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "dst".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws_post".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: 0,
                            after: vec![1],
                        },
                        CallDecl {
                            op: "op_finalize".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "src".to_owned(),
                                    CallArg::Buffer {
                                        name: "ws_post".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "dst".to_owned(),
                                    CallArg::Buffer {
                                        name: "out_y".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: 0,
                            after: vec![2],
                        },
                    ],
                },
            )
            .verify()
            .unwrap()
    }

    struct FakeSpanSide {
        ga: VerifiedStepGraph,
        gb: VerifiedStepGraph,
        on_b: bool,
        swapped_count: usize,
        mem: BTreeMap<ResourceId, Vec<u8>>,
        init_x: Vec<u8>,
        bug_on_b_op: Option<String>,
    }

    impl FakeSpanSide {
        fn new(ga: VerifiedStepGraph, gb: VerifiedStepGraph, bug_on_b_op: Option<&str>) -> Self {
            let mut init_x = Vec::with_capacity(256);
            for i in 0..64u32 {
                let v = (i as f32 + 1.0) * 0.25;
                init_x.extend_from_slice(&v.to_le_bytes());
            }
            let mut s = Self {
                ga,
                gb,
                on_b: false,
                swapped_count: 0,
                mem: BTreeMap::new(),
                init_x,
                bug_on_b_op: bug_on_b_op.map(str::to_owned),
            };
            s.reset_to_step_start().unwrap();
            s
        }

        fn read_f32(&self, res: &ResourceId) -> Vec<f32> {
            self.mem[res]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()
        }

        fn write_f32(&mut self, res: &ResourceId, vals: &[f32]) {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.mem.insert(res.clone(), bytes);
        }
    }

    impl SpanDiffSide for FakeSpanSide {
        fn graph_a(&self) -> &VerifiedStepGraph {
            &self.ga
        }

        fn graph_b(&self) -> &VerifiedStepGraph {
            &self.gb
        }

        fn reset_to_step_start(&mut self) -> Result<(), VerifyError> {
            self.mem
                .insert(ResourceId::Buffer("in_x".to_owned()), self.init_x.clone());
            for name in ["ws_mid", "ws_scaled", "ws_post", "out_y"] {
                self.mem
                    .insert(ResourceId::Buffer(name.to_owned()), vec![0u8; 256]);
            }
            // Large state pool (4096 bytes) where op_write_mid only mutates the first 256 bytes!
            self.mem
                .insert(ResourceId::State("kv_st".to_owned()), vec![0u8; 4096]);
            Ok(())
        }

        fn run_call_range(
            &mut self,
            program: &str,
            call_range: Range<usize>,
        ) -> Result<(), VerifyError> {
            let active = if self.on_b {
                self.gb.graph()
            } else {
                self.ga.graph()
            };
            let calls: Vec<String> = active.programs[program].calls[call_range]
                .iter()
                .map(|c| c.op.clone())
                .collect();
            for op in calls {
                let bugged = self.on_b && self.bug_on_b_op.as_deref() == Some(op.as_str());
                match op.as_str() {
                    "op_write_mid" => {
                        let x = self.read_f32(&ResourceId::Buffer("in_x".to_owned()));
                        let mid: Vec<f32> = x.iter().map(|&v| v + 1.0).collect();
                        self.write_f32(&ResourceId::Buffer("ws_mid".to_owned()), &mid);
                        // Mutate ONLY first 64 f32s (256 bytes) of the 4096-byte KV state pool!
                        let st_buf = self
                            .mem
                            .get_mut(&ResourceId::State("kv_st".to_owned()))
                            .unwrap();
                        for (i, &v) in x.iter().enumerate() {
                            let val = v * 0.5;
                            st_buf[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
                        }
                    }
                    "op_scale_mid" => {
                        let mid = self.read_f32(&ResourceId::Buffer("ws_mid".to_owned()));
                        let factor = if bugged { 2.5 } else { 2.0 };
                        let out: Vec<f32> = mid.iter().map(|&v| v * factor).collect();
                        self.write_f32(&ResourceId::Buffer("ws_scaled".to_owned()), &out);
                    }
                    "op_read_state" => {
                        let sc = self.read_f32(&ResourceId::Buffer("ws_scaled".to_owned()));
                        let st = self.read_f32(&ResourceId::State("kv_st".to_owned()));
                        let factor = if bugged { 3.0 } else { 1.0 };
                        let out: Vec<f32> = sc
                            .iter()
                            .enumerate()
                            .map(|(i, &v)| v + factor * st[i])
                            .collect();
                        self.write_f32(&ResourceId::Buffer("ws_post".to_owned()), &out);
                    }
                    "op_finalize" => {
                        let post = self.read_f32(&ResourceId::Buffer("ws_post".to_owned()));
                        let out: Vec<f32> = post.iter().map(|&v| v - 0.5).collect();
                        self.write_f32(&ResourceId::Buffer("out_y".to_owned()), &out);
                    }
                    "fused_scale_and_state" => {
                        let mid = self.read_f32(&ResourceId::Buffer("ws_mid".to_owned()));
                        let st = self.read_f32(&ResourceId::State("kv_st".to_owned()));
                        let factor = if bugged { 2.3 } else { 2.0 };
                        let out: Vec<f32> = mid
                            .iter()
                            .enumerate()
                            .map(|(i, &v)| v * factor + st[i])
                            .collect();
                        self.write_f32(&ResourceId::Buffer("ws_post".to_owned()), &out);
                    }
                    other => panic!("unexpected op {other}"),
                }
            }
            Ok(())
        }

        fn read_resource(&self, res: &ResourceId) -> Result<Vec<u8>, VerifyError> {
            Ok(self.mem[res].clone())
        }

        fn write_resource_slice(
            &mut self,
            res: &ResourceId,
            byte_offset: u64,
            bytes: &[u8],
        ) -> Result<(), VerifyError> {
            let dst = self.mem.get_mut(res).unwrap();
            let off = byte_offset as usize;
            dst[off..off + bytes.len()].copy_from_slice(bytes);
            Ok(())
        }

        fn switch_to_candidate(&mut self) -> Result<(), VerifyError> {
            self.on_b = true;
            self.swapped_count += 1;
            Ok(())
        }
    }

    #[test]
    fn span_diff_pinpoints_separated_read_write_bug_with_compact_64b_deltas() {
        // Test the critical separated read/write case:
        // call 0 (`op_write_mid`) writes `ws_mid` and 256B of 4096B `kv_st`;
        // call 1 (`op_scale_mid`) reads `ws_mid` and writes `ws_scaled`;
        // call 2 (`op_read_state`) reads BOTH `ws_scaled` (from call 1) AND `kv_st` (from call 0)
        // and has an injected bug on B!
        let ga = four_stage_graph('a', 2.0);
        let gb = four_stage_graph('b', 2.0);
        let mut side = FakeSpanSide::new(ga, gb, Some("op_read_state"));

        let mut cfg = SpanDiffConfig::new("main_step");
        cfg.state_dtypes.insert("kv_st".to_owned(), DType::F32);
        cfg.capture_failing_tensors = true;

        let outcome = run_span_diff(&mut side, &cfg).unwrap();
        assert_eq!(side.swapped_count, 1);
        assert_eq!(outcome.report.verdict, Verdict::Fail);
        // 4096B kv_st had only 256B modified -> stored bytes must be much smaller than scanned bytes!
        assert!(outcome.report.delta64_stored_bytes < outcome.report.delta64_scanned_bytes);

        let div = outcome.report.diverging_span.as_ref().unwrap();
        assert_eq!(div.a_call_range, 2..3);
        assert_eq!(div.b_call_range, 2..3);
        assert_eq!(div.b_ops, vec!["op_read_state".to_owned()]);
        assert!(
            div.isolated_replay_confirmed,
            "isolated replay must restore ws_scaled AND kv_st via 64B deltas and confirm call 2"
        );
        assert_eq!(outcome.exported_tensors.len(), 1);
        assert_eq!(outcome.exported_tensors[0].0, "buffers.ws_post");
    }

    #[test]
    fn span_diff_handles_fused_call_span_pass_and_fail() {
        let ga = four_stage_graph('a', 2.0);
        // Fuse calls 1..3 (op_scale_mid + op_read_state) into one `fused_scale_and_state` op!
        let cand = Candidate {
            target: CandidateTarget::CallSpan {
                program: "main_step".to_owned(),
                start: 1,
                end: 3,
                op_name: "fused_scale_and_state".to_owned(),
                params: vec![
                    OpParam {
                        name: "mid".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "st".to_owned(),
                        kind: ParamKind::State,
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "post".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::F32 },
                        access: ParamAccess::Out,
                    },
                ],
                args: BTreeMap::from([
                    (
                        "mid".to_owned(),
                        CallArg::Buffer {
                            name: "ws_mid".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                    (
                        "st".to_owned(),
                        CallArg::State {
                            name: "kv_st".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                    (
                        "post".to_owned(),
                        CallArg::Buffer {
                            name: "ws_post".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                ]),
            },
            provenance: CandidateProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_120".to_owned(),
                repro_cmd: "nvcc".to_owned(),
            },
            modules: BTreeMap::from([(
                "m_fused".to_owned(),
                ModuleDecl {
                    sha256: sha('f'),
                    source: "fused.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )]),
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: "m_fused".to_owned(),
                        entry: "fused_k".to_owned(),
                    },
                    grid: [
                        ScalarExpr::constant(1),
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
                            name: "mid".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "st".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "post".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ],
                }],
            },
        };
        let gb = splice_and_verify(ga.graph(), &cand).unwrap();

        // Equivalent fusion -> PASS!
        let mut ok_side = FakeSpanSide::new(ga.clone(), gb.clone(), None);
        let mut cfg = SpanDiffConfig::new("main_step");
        cfg.state_dtypes.insert("kv_st".to_owned(), DType::F32);
        let ok_res = run_span_diff(&mut ok_side, &cfg).unwrap();
        assert_eq!(ok_res.report.verdict, Verdict::Pass);
        assert!(ok_res.report.diverging_span.is_none());

        // Buggy fusion -> pinpoints A calls 1..3 vs B call 1..2 (`fused_scale_and_state`)!
        let mut bad_side = FakeSpanSide::new(ga, gb, Some("fused_scale_and_state"));
        let bad_res = run_span_diff(&mut bad_side, &cfg).unwrap();
        assert_eq!(bad_res.report.verdict, Verdict::Fail);
        let div = bad_res.report.diverging_span.unwrap();
        assert_eq!(div.a_call_range, 1..3);
        assert_eq!(div.b_call_range, 1..2);
        assert_eq!(div.b_ops, vec!["fused_scale_and_state".to_owned()]);
        assert!(div.isolated_replay_confirmed);
    }

    #[test]
    fn span_diff_kill_aware_liveness_and_reordered_independent_ops() {
        let mk_unary_op = |entry: &str| OpDecl {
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
                        module: "m0".to_owned(),
                        entry: entry.to_owned(),
                    },
                    grid: [
                        ScalarExpr::constant(1),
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
        };
        let mk_call = |op: &str, src: &str, dst: &str| CallDecl {
            op: op.to_owned(),
            args: BTreeMap::from([
                (
                    "src".to_owned(),
                    CallArg::Buffer {
                        name: src.to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
                (
                    "dst".to_owned(),
                    CallArg::Buffer {
                        name: dst.to_owned(),
                        byte_offset: ScalarExpr::constant(0),
                    },
                ),
            ]),
            lane: 0,
            after: vec![],
        };
        let build_graph = |ws_names: &[&str], ops: &[(&str, &str)], calls: Vec<CallDecl>| {
            let mut b = StepBuilder::new()
                .var("n_tok", 8)
                .buffer(
                    "in_x",
                    BufferDecl {
                        kind: BufferKind::Input {
                            fill: Some(InputRole::Custom("x".to_owned())),
                        },
                        dtype: DType::F32,
                        size_bytes: ScalarExpr::constant(64),
                        export: false,
                    },
                )
                .buffer(
                    "out_y",
                    BufferDecl {
                        kind: BufferKind::Output {
                            role: Some(OutputRole::Logits),
                        },
                        dtype: DType::F32,
                        size_bytes: ScalarExpr::constant(64),
                        export: false,
                    },
                )
                .module(
                    "m0",
                    ModuleDecl {
                        sha256: sha('a'),
                        source: "m0.cubin".to_owned(),
                        kind: ModuleKind::Cubin,
                        target_sm: "sm_120".to_owned(),
                    },
                );
            for &ws in ws_names {
                b = b.buffer(
                    ws,
                    BufferDecl {
                        kind: BufferKind::Workspace,
                        dtype: DType::F32,
                        size_bytes: ScalarExpr::constant(64),
                        export: false,
                    },
                );
            }
            for &(op_name, entry) in ops {
                b = b.op(op_name, mk_unary_op(entry));
            }
            b.program(
                "step",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: true,
                        batch_role: Some(BatchRole {
                            tokens_var: "n_tok".to_owned(),
                            seqs_var: None,
                        }),
                    },
                    calls,
                },
            )
            .verify()
            .unwrap()
        };

        // 1. Multi-layer reused Workspace (`ws_tmp`): Layer 0 fuses [op_a(in_x->ws_tmp),
        //    op_b(ws_tmp->ws_h)] into op_fused(in_x->ws_h), while Layer 1 reuses `ws_tmp`
        //    (writing `ws_tmp` first via op_a before reading it in op_b).
        let ga_layers = build_graph(
            &["ws_tmp", "ws_h"],
            &[("op_a", "ka"), ("op_b", "kb")],
            vec![
                mk_call("op_a", "in_x", "ws_tmp"),
                mk_call("op_b", "ws_tmp", "ws_h"),
                mk_call("op_a", "ws_h", "ws_tmp"),
                mk_call("op_b", "ws_tmp", "out_y"),
            ],
        );
        let gb_layers = build_graph(
            &["ws_tmp", "ws_h"],
            &[("op_a", "ka"), ("op_b", "kb"), ("op_fused", "kfused")],
            vec![
                mk_call("op_fused", "in_x", "ws_h"),
                mk_call("op_a", "ws_h", "ws_tmp"),
                mk_call("op_b", "ws_tmp", "out_y"),
            ],
        );
        let writes_a = BTreeSet::from([
            ResourceId::Buffer("ws_tmp".to_owned()),
            ResourceId::Buffer("ws_h".to_owned()),
        ]);
        let writes_b = BTreeSet::from([ResourceId::Buffer("ws_h".to_owned())]);
        let obs = observable_shared_writes(
            ga_layers.graph(),
            gb_layers.graph(),
            "step",
            &writes_a,
            &writes_b,
            2,
            1,
        )
        .unwrap();
        // `ws_tmp` is killed by Layer 1's `op_a(ws_h -> ws_tmp)` before any read -> MUST NOT be compared!
        assert_eq!(obs, BTreeSet::from([ResourceId::Buffer("ws_h".to_owned())]));

        // 2. Reordered independent ops `[op_a(in_x->ws_b1), op_b(in_x->ws_b2)]` vs
        //    `[op_b(in_x->ws_b2), op_a(in_x->ws_b1)]` must NOT split at an interior boundary (1, 1)!
        let ga_reorder = build_graph(
            &["ws_b1", "ws_b2"],
            &[("op_a", "ka"), ("op_b", "kb")],
            vec![
                mk_call("op_a", "in_x", "ws_b1"),
                mk_call("op_b", "in_x", "ws_b2"),
                mk_call("op_a", "ws_b1", "out_y"),
            ],
        );
        let gb_reorder = build_graph(
            &["ws_b1", "ws_b2"],
            &[("op_a", "ka"), ("op_b", "kb")],
            vec![
                mk_call("op_b", "in_x", "ws_b2"),
                mk_call("op_a", "in_x", "ws_b1"),
                mk_call("op_a", "ws_b1", "out_y"),
            ],
        );
        let plan = diff_step_graphs(&ga_reorder, &gb_reorder, "step").unwrap();
        assert!(
            !plan.boundaries.contains(&(1, 1)),
            "reordered independent ops must stay atomic, got boundaries {:?}",
            plan.boundaries
        );
        assert!(plan.boundaries.contains(&(2, 2)));
        assert!(plan.boundaries.contains(&(3, 3)));

        // 3. Sub-sliced Workspace (non-zero byte_offset access) must NOT be killed by an
        //    unconditional Out write at byte_offset=0.
        let mut sliced_read = mk_call("op_b", "ws_slab", "out_y");
        sliced_read.args.insert(
            "src".to_owned(),
            CallArg::Buffer {
                name: "ws_slab".to_owned(),
                byte_offset: ScalarExpr::constant(32),
            },
        );
        let ga_slab = build_graph(
            &["ws_slab"],
            &[("op_a", "ka"), ("op_b", "kb")],
            vec![
                mk_call("op_a", "in_x", "ws_slab"),
                // Overwrite at offset 0 before reading offset 32:
                mk_call("op_a", "in_x", "ws_slab"),
                sliced_read,
            ],
        );
        let slab_live = compute_live_out_resources(ga_slab.graph(), "step", 1).unwrap();
        assert!(
            slab_live.contains(&ResourceId::Buffer("ws_slab".to_owned())),
            "sub-sliced workspace must remain live across offset-0 overwrite"
        );
    }
}
