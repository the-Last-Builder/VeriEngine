//! Layer 2 `StepGraph`-driven mathematical `OpSpec` fusion and ABI-aligned `makos_opt`
//! [`FusePatternSpec`] / [`OptRecipe`] synthesis.
//!
//! Bridges `makos-step` (`StepGraph`, `ScheduleAnalysis`, `BufferKind`) with `verikernel::spec`
//! (`fuse_op_specs`) inside `verikernel-cli`, preserving strict crate isolation:
//! - Validates every component `OpSpec` against its corresponding `StepGraph` `OpDecl` signature
//!   and call-site `VarDecl` bounds.
//! - Computes whole-program buffer liveness using `ScheduleAnalysis` (eliminating only dead
//!   `BufferKind::Workspace` intermediates while keeping `Io`, `Carry`, `State`, exported, and
//!   downstream-read buffers as live outputs).
//! - Verifies identical internal dataflow topology and liveness across all matched occurrences
//!   when `all_occurrences == true`.
//! - Produces a tamper-evident [`FusionPlan`] carrying canonical SHA-256 digests of the derived
//!   fused `OpSpec` and every component `OpSpec`, verified at `verikernel compile --fusion-plan`
//!   before emitting a ready-to-apply `makos_opt::FusePatternSpec` / `OptRecipe`.

use crate::makos_adapter::{build_op_params, map_buffer_access_to_makos, map_spec_dtype_to_makos};
use makos_opt::{FusePatternSpec, GraphPass, OpCandidate, OptRecipe, PatternArgBinding};
use makos_step::{
    Access, BufId, BufferKind, CallArg, CallDecl, DimExpr, LaunchAction, OpDecl, OpParam,
    ParamKind, ProgramKind, ScalarConst, ScheduleAnalysis, StateId, StepGraph, StepGraphIr,
    VarDecl, graph_ir, sha256_hex, verify as verify_step_graph,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use verikernel::spec::{
    CastElisionPolicy, ErrorTolerance, FusionStage, LaunchBinding, OpSpec, ParamSpec, SpecDType,
    SpecFusionRequest, SpecFusionResult, StageDimRef, fuse_op_specs,
};

/// Current serialization format version for [`FusionPlan`].
pub const FUSION_PLAN_FORMAT_VERSION: u32 = 1;

/// Request to derive a fused `OpSpec` and [`FusionPlan`] directly from a verified [`StepGraph`].
#[derive(Clone, Debug)]
pub struct StepGraphFusionRequest<'a> {
    pub graph: &'a StepGraph,
    pub program: &'a str,
    pub op_sequence: &'a [String],
    pub fused_op: &'a str,
    pub specs: &'a BTreeMap<String, OpSpec>,
    pub all_occurrences: bool,
    pub cast_elision: CastElisionPolicy,
    pub dim_aliases: BTreeMap<String, Vec<StageDimRef>>,
    pub output_tolerances: BTreeMap<String, ErrorTolerance>,
}

/// Tamper-evident fusion plan linking a machine-derived fused `OpSpec` back to `StepGraph`
/// call-site bindings for `makos_opt::GraphPass::FusePattern`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusionPlan {
    pub format_version: u32,
    pub program: String,
    pub op_sequence: Vec<String>,
    pub fused_op: String,
    pub all_occurrences: bool,
    pub matched_occurrences: usize,
    /// Formal `makos_step::OpParam` signature aligned 1:1 with `fused_spec.params`.
    pub params: Vec<OpParam>,
    /// Call-site argument wiring for each fused parameter.
    pub arg_bindings: BTreeMap<String, PatternArgBinding>,
    /// Eliminated dead `BufferKind::Workspace` intermediates.
    pub eliminated_intermediates: Vec<String>,
    /// Externally observable fused output buffer names.
    pub live_outputs: Vec<String>,
    /// Storage-epilogue casts elided under mathematical semantics.
    pub elided_casts: Vec<String>,
    /// Canonical JSON SHA-256 of the machine-derived fused `OpSpec`.
    pub fused_spec_sha256: String,
    /// Component op name -> canonical JSON SHA-256 of its input `OpSpec`.
    pub component_spec_sha256s: BTreeMap<String, String>,
}

/// Combined result of Layer 2 `StepGraph` spec fusion planning.
#[derive(Clone, Debug)]
pub struct StepGraphFusionOutcome {
    pub fusion: SpecFusionResult,
    pub plan: FusionPlan,
}

/// Flexible standalone fusion stage descriptor accepting either an inline `OpSpec` or a file path
/// resolved relative to the manifest directory.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StandaloneStageInput {
    #[serde(default)]
    pub spec: Option<OpSpec>,
    #[serde(default)]
    pub spec_path: Option<String>,
    pub args: BTreeMap<String, String>,
}

/// Standalone Layer 1 CLI manifest (`--request`) accepting inline or path-referenced component specs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StandaloneFusionManifest {
    pub fused_op_name: String,
    pub stages: Vec<StandaloneStageInput>,
    pub live_outputs: Vec<String>,
    #[serde(default)]
    pub dim_aliases: BTreeMap<String, Vec<StageDimRef>>,
    #[serde(default)]
    pub output_tolerances: BTreeMap<String, ErrorTolerance>,
    #[serde(default)]
    pub cast_elision: CastElisionPolicy,
}

impl StandaloneFusionManifest {
    /// Resolves any `spec_path` entries relative to `base_dir` into a [`SpecFusionRequest`].
    pub fn into_request(self, base_dir: Option<&Path>) -> Result<SpecFusionRequest, String> {
        let mut stages = Vec::with_capacity(self.stages.len());
        for (idx, st) in self.stages.into_iter().enumerate() {
            let spec = match (st.spec, st.spec_path) {
                (Some(s), None) => s,
                (None, Some(rel)) => {
                    let full = match base_dir {
                        Some(dir) if !Path::new(&rel).is_absolute() => dir.join(&rel),
                        _ => Path::new(&rel).to_path_buf(),
                    };
                    let raw = fs::read_to_string(&full).map_err(|e| {
                        format!(
                            "stage[{idx}] failed to read spec_path `{}`: {e}",
                            full.display()
                        )
                    })?;
                    OpSpec::from_json_str(&raw).map_err(|e| {
                        format!("stage[{idx}] invalid OpSpec at `{}`: {e}", full.display())
                    })?
                }
                (Some(_), Some(_)) => {
                    return Err(format!(
                        "stage[{idx}] cannot specify both inline `spec` and `spec_path`"
                    ));
                }
                (None, None) => {
                    return Err(format!(
                        "stage[{idx}] must specify either inline `spec` or `spec_path`"
                    ));
                }
            };
            stages.push(FusionStage {
                spec,
                args: st.args,
            });
        }
        Ok(SpecFusionRequest {
            fused_op_name: self.fused_op_name,
            stages,
            live_outputs: self.live_outputs,
            dim_aliases: self.dim_aliases,
            output_tolerances: self.output_tolerances,
            cast_elision: self.cast_elision,
        })
    }
}

/// Computes the deterministic canonical JSON SHA-256 digest of an [`OpSpec`].
pub fn canonical_op_spec_sha256(spec: &OpSpec) -> Result<String, String> {
    let bytes = serde_json::to_vec(spec)
        .map_err(|e| format!("failed to serialize canonical OpSpec JSON: {e}"))?;
    Ok(sha256_hex(&bytes))
}

/// Loads a `BTreeMap<op_name, OpSpec>` from either a directory (`<op>.json` or `<op>/spec.json`)
/// or a JSON spec-map file (`{ "<op_name>": "path/to/spec.json" | { ...inline OpSpec... } }`)
/// for the requested `op_names`.
pub fn load_specs_for_ops(
    specs_path: &Path,
    op_names: &[String],
) -> Result<BTreeMap<String, OpSpec>, String> {
    let mut out = BTreeMap::new();
    let unique_ops: BTreeSet<&str> = op_names.iter().map(String::as_str).collect();

    if specs_path.is_dir() {
        for op in unique_ops {
            let direct = specs_path.join(format!("{op}.json"));
            let nested = specs_path.join(op).join("spec.json");
            let chosen = if direct.is_file() {
                direct
            } else if nested.is_file() {
                nested
            } else {
                return Err(format!(
                    "missing OpSpec for op `{op}` in `{}` (checked `{}` and `{}`)",
                    specs_path.display(),
                    direct.display(),
                    nested.display()
                ));
            };
            let raw = fs::read_to_string(&chosen).map_err(|e| {
                format!(
                    "failed to read OpSpec `{}` for op `{op}`: {e}",
                    chosen.display()
                )
            })?;
            let spec = OpSpec::from_json_str(&raw)
                .map_err(|e| format!("invalid OpSpec `{}` for op `{op}`: {e}", chosen.display()))?;
            out.insert(op.to_owned(), spec);
        }
        return Ok(out);
    }

    let raw_manifest = fs::read_to_string(specs_path).map_err(|e| {
        format!(
            "failed to read specs manifest `{}`: {e}",
            specs_path.display()
        )
    })?;
    let map: BTreeMap<String, serde_json::Value> =
        serde_json::from_str(&raw_manifest).map_err(|e| {
            format!(
                "specs manifest `{}` must be a JSON object mapping op_name -> path or OpSpec: {e}",
                specs_path.display()
            )
        })?;
    let base_dir = specs_path.parent();
    for op in unique_ops {
        let val = map.get(op).ok_or_else(|| {
            format!(
                "specs manifest `{}` is missing entry for op `{op}`",
                specs_path.display()
            )
        })?;
        let spec = if let Some(rel) = val.as_str() {
            let full = match base_dir {
                Some(dir) if !Path::new(rel).is_absolute() => dir.join(rel),
                _ => Path::new(rel).to_path_buf(),
            };
            let raw = fs::read_to_string(&full).map_err(|e| {
                format!(
                    "failed to read OpSpec `{}` for op `{op}`: {e}",
                    full.display()
                )
            })?;
            OpSpec::from_json_str(&raw)
                .map_err(|e| format!("invalid OpSpec `{}` for op `{op}`: {e}", full.display()))?
        } else {
            let spec: OpSpec = serde_json::from_value(val.clone())
                .map_err(|e| format!("invalid inline OpSpec for op `{op}` in manifest: {e}"))?;
            spec.validate()
                .map_err(|e| format!("invalid inline OpSpec for op `{op}`: {e}"))?;
            spec
        };
        out.insert(op.to_owned(), spec);
    }
    Ok(out)
}

// ============================================================================
// StepGraph ABI, Dim Bounds, and Liveness Helpers
// ============================================================================

fn eval_dim_expr_bounds(expr: &DimExpr, vars: &[VarDecl]) -> Result<(u64, u64), String> {
    match expr {
        DimExpr::Const(v) => Ok((*v, *v)),
        DimExpr::Var(id) => {
            let v = vars
                .get(id.index())
                .ok_or_else(|| format!("unknown VarId `{id}` in StepGraph"))?;
            Ok((v.min, v.max))
        }
        DimExpr::Param(p) => Err(format!(
            "unexpected op-scoped DimExpr::Param({p}) in call-site argument"
        )),
        DimExpr::Rank(g) => Err(format!(
            "multi-GPU DimExpr::Rank({g}) is not yet supported in single-GPU spec fusion"
        )),
        DimExpr::Add(a, b) => {
            let (al, ah) = eval_dim_expr_bounds(a, vars)?;
            let (bl, bh) = eval_dim_expr_bounds(b, vars)?;
            let lo = al
                .checked_add(bl)
                .ok_or_else(|| "overflow computing min dim bound for Add".to_owned())?;
            let hi = ah
                .checked_add(bh)
                .ok_or_else(|| "overflow computing max dim bound for Add".to_owned())?;
            Ok((lo, hi))
        }
        DimExpr::Mul(a, b) => {
            let (al, ah) = eval_dim_expr_bounds(a, vars)?;
            let (bl, bh) = eval_dim_expr_bounds(b, vars)?;
            let lo = al
                .checked_mul(bl)
                .ok_or_else(|| "overflow computing min dim bound for Mul".to_owned())?;
            let hi = ah
                .checked_mul(bh)
                .ok_or_else(|| "overflow computing max dim bound for Mul".to_owned())?;
            Ok((lo, hi))
        }
        DimExpr::CeilDiv(inner, d) => {
            if *d == 0 {
                return Err("zero divisor in DimExpr::CeilDiv".to_owned());
            }
            let (lo, hi) = eval_dim_expr_bounds(inner, vars)?;
            Ok((lo.div_ceil(*d), hi.div_ceil(*d)))
        }
        DimExpr::Clamp { expr, start, len } => {
            let (lo, hi) = eval_dim_expr_bounds(expr, vars)?;
            let clamp_val = |v: u64| v.saturating_sub(*start).min(*len);
            Ok((clamp_val(lo), clamp_val(hi)))
        }
    }
}

fn validate_op_spec_matches_op_decl(
    op_name: &str,
    op_decl: &OpDecl,
    spec: &OpSpec,
) -> Result<(), String> {
    spec.validate()
        .map_err(|e| format!("component OpSpec for `{op_name}` failed validation: {e}"))?;

    for (l_idx, launch) in op_decl.launches.iter().enumerate() {
        if matches!(
            launch.action,
            LaunchAction::Collective { .. } | LaunchAction::Send { .. } | LaunchAction::Recv { .. }
        ) {
            return Err(format!(
                "op `{op_name}` launch[{l_idx}] is a multi-GPU collective/P2P action, which is outside single-GPU spec fusion scope"
            ));
        }
    }

    if spec.params.len() != op_decl.params.len() {
        return Err(format!(
            "op `{op_name}` parameter count mismatch: OpSpec has {}, StepGraph OpDecl has {}",
            spec.params.len(),
            op_decl.params.len()
        ));
    }

    for (idx, (sp, op_p)) in spec.params.iter().zip(op_decl.params.iter()).enumerate() {
        if sp.name() != op_p.name {
            return Err(format!(
                "op `{op_name}` param[{idx}] name mismatch: OpSpec `{}` vs StepGraph `{}`",
                sp.name(),
                op_p.name
            ));
        }
        match sp {
            ParamSpec::Buffer { dtype, access, .. } => {
                let expected_acc = map_buffer_access_to_makos(*access);
                if op_p.access != expected_acc {
                    return Err(format!(
                        "op `{op_name}` buffer param `{}` access mismatch: OpSpec `{expected_acc:?}` vs StepGraph `{:?}`",
                        op_p.name, op_p.access
                    ));
                }
                let expected_dt = map_spec_dtype_to_makos(*dtype);
                match op_p.kind {
                    ParamKind::Buffer { dtype: m_dt } if m_dt == expected_dt => {}
                    ParamKind::State => {}
                    other => {
                        return Err(format!(
                            "op `{op_name}` buffer param `{}` kind/dtype mismatch: OpSpec expects Buffer({expected_dt:?}) or State, StepGraph has `{other:?}`",
                            op_p.name
                        ));
                    }
                }
            }
            ParamSpec::Scalar {
                dtype,
                binds_dim: Some(_),
                ..
            } => {
                if !matches!(dtype, SpecDType::U32 | SpecDType::I32 | SpecDType::U64) {
                    return Err(format!(
                        "op `{op_name}` dim scalar `{}` has non-integer dtype `{dtype:?}`",
                        op_p.name
                    ));
                }
                if op_p.kind != ParamKind::Dim || op_p.access != Access::In {
                    return Err(format!(
                        "op `{op_name}` dim scalar `{}` mismatch: StepGraph has ({:?}, {:?}), expected (Dim, In)",
                        op_p.name, op_p.kind, op_p.access
                    ));
                }
            }
            ParamSpec::Scalar {
                dtype,
                binds_dim: None,
                ..
            } => {
                let expected_dt = map_spec_dtype_to_makos(*dtype);
                if op_p.kind != (ParamKind::Const { dtype: expected_dt })
                    || op_p.access != Access::In
                {
                    return Err(format!(
                        "op `{op_name}` const scalar `{}` mismatch: StepGraph has ({:?}, {:?}), expected (Const({expected_dt:?}), In)",
                        op_p.name, op_p.kind, op_p.access
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Deterministic structural canonical key for a [`DimExpr`] (since `DimExpr` does not derive `Ord`).
fn dim_expr_key(expr: &DimExpr) -> String {
    match expr {
        DimExpr::Const(v) => format!("C({v})"),
        DimExpr::Var(id) => format!("V({})", id.0),
        DimExpr::Param(p) => format!("P({})", p.0),
        DimExpr::Rank(g) => format!("R({})", g.0),
        DimExpr::Add(a, b) => format!("A({},{})", dim_expr_key(a), dim_expr_key(b)),
        DimExpr::Mul(a, b) => format!("M({},{})", dim_expr_key(a), dim_expr_key(b)),
        DimExpr::CeilDiv(inner, d) => format!("D({},{d})", dim_expr_key(inner)),
        DimExpr::Clamp { expr, start, len } => {
            format!("L({},{start},{len})", dim_expr_key(expr))
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SpanKey {
    Buffer(BufId, String),
    State(StateId, String),
    Dim(String),
    Const(ScalarConst),
}

struct OccurrenceAnalysis {
    start_idx: usize,
    /// `step_offset -> param_idx -> group_id`
    param_to_group: Vec<Vec<usize>>,
    /// Per-group `ParamKind` as declared on `StepGraph` `OpDecl`.
    group_param_kind: Vec<ParamKind>,
    /// Per-group first `(step_offset, param_name)` occurrence.
    group_first_param: Vec<(usize, String)>,
    /// Per-group whether written inside the span.
    group_written: Vec<bool>,
    /// Per-group whether externally live after this span.
    group_is_live_output: Vec<bool>,
}

/// Checks if external call `w_idx` unconditionally full-overwrites `buf` (killing any prior
/// value before later readers).
fn call_is_unconditional_full_overwrite(
    ir: &StepGraphIr,
    call: &CallDecl,
    target_buf: BufId,
) -> bool {
    let Some(op) = ir.op(call.op) else {
        return false;
    };
    // Require unconditional launch coverage (no `when` filter that could leave partial coverage).
    if op.launches.is_empty() || op.launches.iter().any(|l| l.when.is_some()) {
        return false;
    }
    let mut writes_full_out = false;
    let mut also_reads = false;
    for (p, arg) in op.params.iter().zip(call.args.iter()) {
        if let CallArg::Buffer { buf, byte_offset } = arg
            && *buf == target_buf
        {
            if p.access.is_read() {
                also_reads = true;
            }
            if p.access == Access::Out && *byte_offset == DimExpr::Const(0) {
                writes_full_out = true;
            }
        }
    }
    writes_full_out && !also_reads
}

fn call_reads_buf(ir: &StepGraphIr, call: &CallDecl, target_buf: BufId) -> bool {
    let Some(op) = ir.op(call.op) else {
        return false;
    };
    op.params.iter().zip(call.args.iter()).any(|(p, arg)| {
        matches!(arg, CallArg::Buffer { buf, .. } if *buf == target_buf && p.access.is_read())
    })
}

#[derive(Clone, Copy)]
struct SpanWriteWindow {
    start: usize,
    end: usize,
    first_write: usize,
    last_write: usize,
}

/// Conservative whole-program liveness check for a buffer written inside `calls[win.start..win.end]`.
fn is_written_buffer_live_after_span(
    ir: &StepGraphIr,
    calls: &[CallDecl],
    schedule: &ScheduleAnalysis,
    win: SpanWriteWindow,
    buf: BufId,
) -> bool {
    let Some(bdecl) = ir.buf(buf) else {
        return true;
    };
    if bdecl.kind != BufferKind::Workspace || bdecl.export {
        return true;
    }

    for (c_idx, call) in calls.iter().enumerate() {
        if c_idx >= win.start && c_idx < win.end {
            continue;
        }
        if !call_reads_buf(ir, call, buf) {
            continue;
        }
        // A call strictly before the span's first write reads a prior version, not our output.
        if schedule.happens_before(c_idx, win.first_write) {
            continue;
        }
        // Check if an unconditional full-overwrite strictly sits between `win.last_write`
        // and `c_idx` (classic workspace slot reuse across layers).
        let killed_before_read = calls.iter().enumerate().any(|(w_idx, w_call)| {
            w_idx != c_idx
                && (w_idx < win.start || w_idx >= win.end)
                && schedule.happens_before(win.last_write, w_idx)
                && schedule.happens_before(w_idx, c_idx)
                && call_is_unconditional_full_overwrite(ir, w_call, buf)
        });
        if !killed_before_read {
            return true;
        }
    }
    false
}

fn analyze_occurrence(
    ir: &StepGraphIr,
    calls: &[CallDecl],
    schedule: &ScheduleAnalysis,
    start: usize,
    pat_len: usize,
    specs: &BTreeMap<String, OpSpec>,
    occ_idx: usize,
) -> Result<OccurrenceAnalysis, String> {
    let end = start + pat_len;
    let span = &calls[start..end];

    let mut key_to_group: BTreeMap<SpanKey, usize> = BTreeMap::new();
    let mut group_keys: Vec<SpanKey> = Vec::new();
    let mut group_param_kind: Vec<ParamKind> = Vec::new();
    let mut group_first_param: Vec<(usize, String)> = Vec::new();
    let mut group_written: Vec<bool> = Vec::new();
    let mut group_write_range: Vec<Option<(usize, usize)>> = Vec::new();
    let mut param_to_group: Vec<Vec<usize>> = Vec::with_capacity(pat_len);

    // Track byte_offsets per BufId and StateId within this span to fail closed on partial-offset
    // aliasing when a write occurs.
    let mut buf_offsets: BTreeMap<BufId, (BTreeSet<String>, bool)> = BTreeMap::new();
    let mut state_offsets: BTreeMap<StateId, (BTreeSet<String>, bool)> = BTreeMap::new();

    for (step_offset, call) in span.iter().enumerate() {
        let abs_call_idx = start + step_offset;
        let op = ir
            .op(call.op)
            .ok_or_else(|| format!("occurrence[{occ_idx}] step {step_offset}: missing OpDecl"))?;
        let spec = specs
            .get(&op.name)
            .ok_or_else(|| format!("missing OpSpec for op `{}`", op.name))?;
        let mut step_groups = Vec::with_capacity(op.params.len());

        for (p_idx, ((op_p, sp), arg)) in op
            .params
            .iter()
            .zip(spec.params.iter())
            .zip(call.args.iter())
            .enumerate()
        {
            let key = match arg {
                CallArg::Buffer { buf, byte_offset } => {
                    let bdecl = ir.buf(*buf).ok_or_else(|| {
                        format!(
                            "occurrence[{occ_idx}] step {step_offset} param `{}` references unknown buffer `{buf}`",
                            op_p.name
                        )
                    })?;
                    if matches!(
                        bdecl.kind,
                        BufferKind::Peer { .. } | BufferKind::Multicast { .. }
                    ) {
                        return Err(format!(
                            "occurrence[{occ_idx}] step {step_offset} param `{}` uses multi-GPU buffer `{}` ({:?}), which is outside single-GPU spec fusion scope",
                            op_p.name, bdecl.name, bdecl.kind
                        ));
                    }
                    let off_key = dim_expr_key(byte_offset);
                    let entry = buf_offsets.entry(*buf).or_default();
                    entry.0.insert(off_key.clone());
                    if op_p.access.is_write() {
                        entry.1 = true;
                    }
                    SpanKey::Buffer(*buf, off_key)
                }
                CallArg::State { state, byte_offset } => {
                    let off_key = dim_expr_key(byte_offset);
                    let entry = state_offsets.entry(*state).or_default();
                    entry.0.insert(off_key.clone());
                    if op_p.access.is_write() {
                        entry.1 = true;
                    }
                    SpanKey::State(*state, off_key)
                }
                CallArg::Dim(expr) => {
                    // Validate call-site StepGraph DimExpr bounds against OpSpec DimBound.
                    if let ParamSpec::Scalar {
                        binds_dim: Some(dim_name),
                        ..
                    } = sp
                        && let Some(bound) = spec.dims.get(dim_name)
                    {
                        let (lo, hi) = eval_dim_expr_bounds(expr, &ir.vars).map_err(|e| {
                            format!(
                                "occurrence[{occ_idx}] step {step_offset} param `{}`: {e}",
                                op_p.name
                            )
                        })?;
                        if let Some(eq) = bound.eq
                            && (lo != eq || hi != eq)
                        {
                            return Err(format!(
                                "occurrence[{occ_idx}] step {step_offset} param `{}` dim range [{lo}, {hi}] violates OpSpec dim `{dim_name}` eq={eq}",
                                op_p.name
                            ));
                        }
                        if let Some(min_req) = bound.min
                            && lo < min_req
                        {
                            return Err(format!(
                                "occurrence[{occ_idx}] step {step_offset} param `{}` min dim {lo} < OpSpec dim `{dim_name}` min={min_req}",
                                op_p.name
                            ));
                        }
                        if let Some(max_req) = bound.max
                            && hi > max_req
                        {
                            return Err(format!(
                                "occurrence[{occ_idx}] step {step_offset} param `{}` max dim {hi} > OpSpec dim `{dim_name}` max={max_req}",
                                op_p.name
                            ));
                        }
                        if let Some(mult) = bound.multiple_of
                            && mult > 0
                            && lo == hi
                            && lo % mult != 0
                        {
                            return Err(format!(
                                "occurrence[{occ_idx}] step {step_offset} param `{}` constant dim {lo} is not divisible by OpSpec dim `{dim_name}` multiple_of={mult}",
                                op_p.name
                            ));
                        }
                    }
                    SpanKey::Dim(dim_expr_key(expr))
                }
                CallArg::Const(sc) => SpanKey::Const(*sc),
            };

            let gid = if let Some(&existing) = key_to_group.get(&key) {
                existing
            } else {
                let id = group_keys.len();
                key_to_group.insert(key.clone(), id);
                group_keys.push(key);
                group_param_kind.push(op_p.kind);
                group_first_param.push((step_offset, op_p.name.clone()));
                group_written.push(false);
                group_write_range.push(None);
                id
            };

            if op_p.access.is_write() {
                group_written[gid] = true;
                group_write_range[gid] = match group_write_range[gid] {
                    None => Some((abs_call_idx, abs_call_idx)),
                    Some((first_w, _)) => Some((first_w, abs_call_idx)),
                };
            }

            let _ = p_idx;
            step_groups.push(gid);
        }
        param_to_group.push(step_groups);
    }

    // Fail closed on mixed byte-offsets on the same written buffer/state inside one span.
    for (buf, (offsets, has_write)) in buf_offsets {
        if has_write && offsets.len() > 1 {
            let bname = ir
                .buf(buf)
                .map_or_else(|| buf.to_string(), |b| b.name.clone());
            return Err(format!(
                "occurrence[{occ_idx}] accesses written buffer `{bname}` at multiple distinct byte_offsets within the fused span (partial-slice aliasing is unsupported)"
            ));
        }
    }
    for (state, (offsets, has_write)) in state_offsets {
        if has_write && offsets.len() > 1 {
            let sname = ir
                .state(state)
                .map_or_else(|| state.to_string(), |s| s.name.clone());
            return Err(format!(
                "occurrence[{occ_idx}] accesses written state `{sname}` at multiple distinct byte_offsets within the fused span"
            ));
        }
    }

    // Compute whole-program liveness for every written group.
    let mut group_is_live_output = vec![false; group_keys.len()];
    for (gid, key) in group_keys.iter().enumerate() {
        if !group_written[gid] {
            continue;
        }
        group_is_live_output[gid] = match key {
            SpanKey::State(_, _) => true,
            SpanKey::Buffer(buf, _) => {
                if let Some((first_write, last_write)) = group_write_range[gid] {
                    is_written_buffer_live_after_span(
                        ir,
                        calls,
                        schedule,
                        SpanWriteWindow {
                            start,
                            end,
                            first_write,
                            last_write,
                        },
                        *buf,
                    )
                } else {
                    true
                }
            }
            SpanKey::Dim(_) | SpanKey::Const(_) => false,
        };
    }

    Ok(OccurrenceAnalysis {
        start_idx: start,
        param_to_group,
        group_param_kind,
        group_first_param,
        group_written,
        group_is_live_output,
    })
}

/// Analyzes `req.graph`, performs whole-program liveness and cross-occurrence consistency checks,
/// invokes Layer 1 [`fuse_op_specs`], and emits a tamper-evident [`FusionPlan`].
pub fn plan_step_graph_fusion(
    req: &StepGraphFusionRequest<'_>,
) -> Result<StepGraphFusionOutcome, String> {
    if req.fused_op.trim().is_empty() {
        return Err("fused_op must not be empty".to_owned());
    }
    if req.op_sequence.len() < 2 {
        return Err(format!(
            "StepGraph fusion requires at least 2 ops in op_sequence, got {}",
            req.op_sequence.len()
        ));
    }

    // 1. Refuse to fuse an invalid StepGraph.
    let verified = verify_step_graph(req.graph.clone())
        .map_err(|e| format!("StepGraph failed static verification before fusion: {e}"))?;
    let ir = graph_ir(verified.graph());

    let prog_id = ir
        .program_id(req.program)
        .ok_or_else(|| format!("StepGraph has no program named `{}`", req.program))?;
    let prog = &ir.programs[prog_id.index()];
    if !matches!(prog.kind, ProgramKind::Step { .. }) {
        return Err(format!(
            "program `{}` is not a Step program (FusePattern only transforms Step programs)",
            req.program
        ));
    }

    // 2. Validate every op in op_sequence against its component OpSpec.
    let mut component_spec_sha256s: BTreeMap<String, String> = BTreeMap::new();
    for op_name in req.op_sequence {
        let op_id = ir
            .op_id(op_name)
            .ok_or_else(|| format!("StepGraph has no op named `{op_name}`"))?;
        let op_decl = &ir.ops[op_id.index()];
        let spec = req
            .specs
            .get(op_name)
            .ok_or_else(|| format!("missing component OpSpec for op `{op_name}`"))?;
        validate_op_spec_matches_op_decl(op_name, op_decl, spec)?;
        if !component_spec_sha256s.contains_key(op_name) {
            component_spec_sha256s.insert(op_name.clone(), canonical_op_spec_sha256(spec)?);
        }
    }

    // 3. Find all contiguous same-lane matches identically to `makos_opt::apply_fuse_pattern`.
    let pat_len = req.op_sequence.len();
    let mut matched_starts: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i + pat_len <= prog.calls.len() {
        let matches_here = (0..pat_len).all(|k| {
            ir.op(prog.calls[i + k].op)
                .is_some_and(|o| o.name == req.op_sequence[k])
        }) && (1..pat_len).all(|k| prog.calls[i + k].lane == prog.calls[i].lane);
        if matches_here {
            matched_starts.push(i);
            if !req.all_occurrences {
                break;
            }
            i += pat_len;
        } else {
            i += 1;
        }
    }
    if matched_starts.is_empty() {
        return Err(format!(
            "program `{}` matched 0 contiguous same-lane occurrences of {:?}",
            req.program, req.op_sequence
        ));
    }

    // 4. Run dataflow + liveness analysis on every matched occurrence.
    let schedule = ScheduleAnalysis::from_verified(&prog.calls);
    let mut analyses = Vec::with_capacity(matched_starts.len());
    for (occ_idx, &start) in matched_starts.iter().enumerate() {
        analyses.push(analyze_occurrence(
            ir,
            &prog.calls,
            &schedule,
            start,
            pat_len,
            req.specs,
            occ_idx,
        )?);
    }

    // 5. Require identical internal dataflow topology & liveness across all matched occurrences.
    let base = &analyses[0];
    for (occ_idx, other) in analyses.iter().enumerate().skip(1) {
        if other.param_to_group != base.param_to_group {
            return Err(format!(
                "occurrence[{occ_idx}] (call index {}) has different internal buffer/dim sharing topology than occurrence[0] (call index {}); set `all_occurrences = false` or align graph wiring",
                other.start_idx, base.start_idx
            ));
        }
        if other.group_is_live_output != base.group_is_live_output {
            return Err(format!(
                "occurrence[{occ_idx}] (call index {}) has different output liveness than occurrence[0] (call index {}); set `all_occurrences = false` or align workspace lifetimes",
                other.start_idx, base.start_idx
            ));
        }
        if other.group_param_kind != base.group_param_kind {
            return Err(format!(
                "occurrence[{occ_idx}] (call index {}) has different parameter kinds than occurrence[0] (call index {})",
                other.start_idx, base.start_idx
            ));
        }
    }

    // 6. Assign clean deterministic logical names to every resource group.
    let num_groups = base.group_first_param.len();
    let mut desired_name_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, pname) in &base.group_first_param {
        *desired_name_counts.entry(pname.as_str()).or_insert(0) += 1;
    }

    let mut used_logical: BTreeSet<String> = BTreeSet::new();
    let mut group_logical_name: Vec<String> = Vec::with_capacity(num_groups);
    let mut logical_to_group: BTreeMap<String, usize> = BTreeMap::new();
    for (gid, (step_offset, pname)) in base.group_first_param.iter().enumerate() {
        let mut cand = if desired_name_counts
            .get(pname.as_str())
            .copied()
            .unwrap_or(0)
            == 1
            && !used_logical.contains(pname)
        {
            pname.clone()
        } else {
            format!("s{step_offset}_{pname}")
        };
        let mut suffix = 2usize;
        while !used_logical.insert(cand.clone()) {
            cand = format!("s{step_offset}_{pname}_{suffix}");
            suffix += 1;
        }
        logical_to_group.insert(cand.clone(), gid);
        group_logical_name.push(cand);
    }

    // 7. Construct Layer 1 SpecFusionRequest and invoke `fuse_op_specs`.
    let mut stages = Vec::with_capacity(pat_len);
    for (step_offset, op_name) in req.op_sequence.iter().enumerate() {
        let spec = req
            .specs
            .get(op_name)
            .ok_or_else(|| format!("missing OpSpec for op `{op_name}`"))?
            .clone();
        let mut args = BTreeMap::new();
        for (p_idx, sp) in spec.params.iter().enumerate() {
            let gid = base.param_to_group[step_offset][p_idx];
            args.insert(sp.name().to_owned(), group_logical_name[gid].clone());
        }
        stages.push(FusionStage { spec, args });
    }

    let live_outputs: Vec<String> = (0..num_groups)
        .filter(|&gid| base.group_written[gid] && base.group_is_live_output[gid])
        .map(|gid| group_logical_name[gid].clone())
        .collect();

    let layer1_req = SpecFusionRequest {
        fused_op_name: req.fused_op.to_owned(),
        stages,
        live_outputs: live_outputs.clone(),
        dim_aliases: req.dim_aliases.clone(),
        output_tolerances: req.output_tolerances.clone(),
        cast_elision: req.cast_elision,
    };

    let fusion = fuse_op_specs(&layer1_req).map_err(|e| e.to_string())?;

    // 8. Build `FusionPlan` params & `arg_bindings` strictly matching `fusion.spec.params`.
    let mut params = Vec::with_capacity(fusion.spec.params.len());
    let mut arg_bindings = BTreeMap::new();
    for sp in &fusion.spec.params {
        let logical = sp.name();
        let &gid = logical_to_group.get(logical).ok_or_else(|| {
            format!("internal error: fused param `{logical}` missing from StepGraph group map")
        })?;
        let (step_offset, ref src_param) = base.group_first_param[gid];
        let op_param = match sp {
            ParamSpec::Buffer {
                name,
                dtype,
                access,
                ..
            } => {
                let kind = if base.group_param_kind[gid] == ParamKind::State {
                    ParamKind::State
                } else {
                    ParamKind::Buffer {
                        dtype: map_spec_dtype_to_makos(*dtype),
                    }
                };
                OpParam {
                    name: name.clone(),
                    kind,
                    access: map_buffer_access_to_makos(*access),
                }
            }
            ParamSpec::Scalar {
                name,
                dtype,
                binds_dim,
                ..
            } => {
                let kind = if binds_dim.is_some() {
                    ParamKind::Dim
                } else {
                    ParamKind::Const {
                        dtype: map_spec_dtype_to_makos(*dtype),
                    }
                };
                OpParam {
                    name: name.clone(),
                    kind,
                    access: Access::In,
                }
            }
        };
        params.push(op_param);
        arg_bindings.insert(
            logical.to_owned(),
            PatternArgBinding::FromCall {
                step_offset,
                param: src_param.clone(),
            },
        );
    }

    let fused_spec_sha256 = canonical_op_spec_sha256(&fusion.spec)?;
    let plan = FusionPlan {
        format_version: FUSION_PLAN_FORMAT_VERSION,
        program: req.program.to_owned(),
        op_sequence: req.op_sequence.to_vec(),
        fused_op: req.fused_op.to_owned(),
        all_occurrences: req.all_occurrences,
        matched_occurrences: matched_starts.len(),
        params,
        arg_bindings,
        eliminated_intermediates: fusion.eliminated_intermediates.clone(),
        live_outputs,
        elided_casts: fusion.elided_casts.clone(),
        fused_spec_sha256,
        component_spec_sha256s,
    };

    Ok(StepGraphFusionOutcome { fusion, plan })
}

/// Verifies a [`FusionPlan`] against the compiled `(spec, launch, candidate)` and assembles an
/// ABI-aligned [`makos_opt::FusePatternSpec`] ready for `makos_opt::apply_passes`.
pub fn build_fuse_pattern_from_plan(
    plan: &FusionPlan,
    candidate: &OpCandidate,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<FusePatternSpec, String> {
    if plan.format_version != FUSION_PLAN_FORMAT_VERSION {
        return Err(format!(
            "unsupported FusionPlan format_version {} (expected {FUSION_PLAN_FORMAT_VERSION})",
            plan.format_version
        ));
    }
    if launch.multi_gpu.is_some() {
        return Err(
            "multi_gpu LaunchBinding is not yet supported with single-GPU FusionPlan".to_owned(),
        );
    }

    let actual_sha = canonical_op_spec_sha256(spec)?;
    if actual_sha != plan.fused_spec_sha256 {
        return Err(format!(
            "OpSpec canonical SHA-256 mismatch against FusionPlan (expected `{}`, got `{actual_sha}`): fused spec was modified after `fuse-spec`",
            plan.fused_spec_sha256
        ));
    }

    let spec_params = build_op_params(spec, launch)?;
    if plan.params.len() != spec_params.len() {
        return Err(format!(
            "FusionPlan param count ({}) disagrees with OpSpec param count ({})",
            plan.params.len(),
            spec_params.len()
        ));
    }
    for (idx, (pp, sp)) in plan.params.iter().zip(spec_params.iter()).enumerate() {
        let kind_compat = pp.kind == sp.kind
            || (pp.kind == ParamKind::State && matches!(sp.kind, ParamKind::Buffer { .. }));
        if pp.name != sp.name || pp.access != sp.access || !kind_compat {
            return Err(format!(
                "FusionPlan param[{idx}] ({:?}) disagrees with OpSpec param ({:?})",
                pp, sp
            ));
        }
        if !plan.arg_bindings.contains_key(&pp.name) {
            return Err(format!(
                "FusionPlan missing arg_bindings entry for param `{}`",
                pp.name
            ));
        }
    }

    Ok(FusePatternSpec {
        program: plan.program.clone(),
        op_sequence: plan.op_sequence.clone(),
        fused_op: plan.fused_op.clone(),
        params: plan.params.clone(),
        arg_bindings: plan.arg_bindings.clone(),
        patch: candidate.patch.clone(),
        all_occurrences: plan.all_occurrences,
    })
}

/// Wraps a [`FusePatternSpec`] in a ready-to-apply [`makos_opt::OptRecipe`].
pub fn build_opt_recipe_from_fuse_pattern(fuse_pattern: FusePatternSpec) -> OptRecipe {
    let name = format!("fuse_{}", fuse_pattern.fused_op);
    let description = format!(
        "Verified mathematical fusion of [{}] into `{}` in program `{}`.",
        fuse_pattern.op_sequence.join(" -> "),
        fuse_pattern.fused_op,
        fuse_pattern.program,
    );
    OptRecipe {
        name,
        description,
        passes: vec![GraphPass::FusePattern(Box::new(fuse_pattern))],
    }
}
