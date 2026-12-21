//! Pure-CPU subprocess sandbox protocol types, isolated single-op probe [`StepGraph`] builder,
//! and floating-point NaN/Inf output verifier.
//!
//! Building a minimal standalone single-op probe graph lets the sandbox worker verify a new or
//! untrusted candidate kernel's ELF/ABI/SASS, boundary shapes, crash safety, and numerical
//! finiteness inside a disposable child process without reloading multi-gigabyte model weights.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use veriengine_opt::{OpCandidate, apply_patch};
use veriengine_step::{
    Access, BufId, BufferDecl, BufferKind, CallArg, CallDecl, CallId, DType, Diagnostic, DimExpr,
    GroupId, LaunchAction, LaunchSpec, ModuleId, OpDecl, OpId, ParamKind, ProgramDecl, ProgramKind,
    StateId, StateShardDecl, StepGraph, StepGraphIr, VarId, VerifiedStepGraph, VerifyErrors,
    bf16_to_f32, collect_dim_groups, collect_dim_vars, f16_to_f32, from_graph_ir, graph_ir, verify,
};

/// Result classification returned by the sandbox supervisor after executing a worker subprocess.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum SandboxOutcome {
    /// All boundary shapes executed cleanly with valid ABI/SASS and finite outputs.
    Passed { shapes_tested: usize },
    /// Worker exceeded wall-clock timeout and was killed (`SIGKILL`, catches infinite loops / GPU hangs).
    Timeout { timeout_secs: u64 },
    /// Worker terminated abnormally via OS signal (`SIGSEGV`, `SIGABRT`, `SIGBUS`, etc.).
    Crashed { signal: i32 },
    /// Worker rejected the candidate cleanly with a structured diagnostic (ABI, SASS, CUDA error, NaN/Inf).
    Rejected {
        category: String,
        subject: String,
        detail: String,
    },
}

/// Complete structured report produced by a sandbox screening run.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxReport {
    pub mode: String,
    pub target_op: Option<String>,
    pub outcome: SandboxOutcome,
    pub duration_ms: u64,
}

/// Minimal isolated 1-call probe graph built from a base [`StepGraph`] + [`OpCandidate`] without
/// carrying any bound `Weight` or `Staging` tensors (zero weight loading in sandbox worker).
#[must_use]
#[derive(Clone, Debug)]
pub struct IsolatedOpProbe {
    pub op_name: String,
    pub program_name: String,
    pub verified_graph: VerifiedStepGraph,
    /// Dynamic variables used by this isolated probe together with their declared upper bounds.
    pub var_maxes: BTreeMap<String, u64>,
    /// Input / InOut buffer names and their dtypes for deterministic synthetic boundary filling.
    pub input_buffers: BTreeMap<String, DType>,
    /// Output / InOut buffer names and their dtypes to inspect for NaN/Inf after each probe step.
    pub output_buffers: BTreeMap<String, DType>,
}

fn remap_dim_expr(
    expr: &DimExpr,
    var_map: &BTreeMap<VarId, VarId>,
    group_map: &BTreeMap<GroupId, GroupId>,
) -> DimExpr {
    match expr {
        DimExpr::Const(c) => DimExpr::Const(*c),
        DimExpr::Var(v) => DimExpr::Var(var_map.get(v).copied().unwrap_or(*v)),
        DimExpr::Param(p) => DimExpr::Param(*p),
        DimExpr::Rank(g) => DimExpr::Rank(group_map.get(g).copied().unwrap_or(*g)),
        DimExpr::Add(a, b) => DimExpr::Add(
            Box::new(remap_dim_expr(a, var_map, group_map)),
            Box::new(remap_dim_expr(b, var_map, group_map)),
        ),
        DimExpr::Mul(a, b) => DimExpr::Mul(
            Box::new(remap_dim_expr(a, var_map, group_map)),
            Box::new(remap_dim_expr(b, var_map, group_map)),
        ),
        DimExpr::CeilDiv(expr, divisor) => {
            DimExpr::CeilDiv(Box::new(remap_dim_expr(expr, var_map, group_map)), *divisor)
        }
        DimExpr::Clamp { expr, start, len } => DimExpr::Clamp {
            expr: Box::new(remap_dim_expr(expr, var_map, group_map)),
            start: *start,
            len: *len,
        },
    }
}

fn remap_launch_for_probe(
    spec: &LaunchSpec,
    mod_map: &BTreeMap<ModuleId, ModuleId>,
    group_map: &BTreeMap<GroupId, GroupId>,
) -> LaunchSpec {
    let mut cloned = spec.clone();
    match &mut cloned.action {
        LaunchAction::Kernel { module, .. } => {
            if let Some(&mapped) = mod_map.get(module) {
                *module = mapped;
            }
        }
        LaunchAction::Collective { group, .. }
        | LaunchAction::Send { group, .. }
        | LaunchAction::Recv { group, .. } => {
            if let Some(&mapped) = group_map.get(group) {
                *group = mapped;
            }
        }
        LaunchAction::Gemm { .. } => {}
    }
    cloned
}

/// Builds a minimal standalone 1-call [`IsolatedOpProbe`] graph targeting `candidate` without
/// retaining any `Weight` or `Staging` buffers (all weight arguments are converted to standalone
/// `Io` buffers sized identically to their original declarations).
pub fn build_isolated_op_probe_graph(
    base: &StepGraph,
    candidate: &OpCandidate,
) -> Result<IsolatedOpProbe, VerifyErrors> {
    let spliced_verified = apply_patch(base, &candidate.op, &candidate.patch)?;
    let spliced = graph_ir(spliced_verified.graph());
    let target_op_name = candidate.op.clone();

    let Some(op_id) = spliced.op_id(&target_op_name) else {
        return Err(VerifyErrors::from(Diagnostic::verify(
            format!("sandbox.op.{target_op_name}"),
            "present spliced op in StepGraph",
            "missing",
            "spliced candidate op not found when building isolated sandbox probe",
        )));
    };
    let Some(op_decl) = spliced.op(op_id) else {
        return Err(VerifyErrors::from(Diagnostic::verify(
            format!("sandbox.op.{target_op_name}"),
            "present spliced op in StepGraph",
            "missing",
            "spliced candidate op not found when building isolated sandbox probe",
        )));
    };

    // Locate the first call invoking `op_id` inside a `Step` program to mirror its exact
    // buffer/state/dim/const bindings and offsets.
    let mut matched_call: Option<&CallDecl> = None;
    for prog in &spliced.programs {
        if !matches!(prog.kind, ProgramKind::Step { .. }) {
            continue;
        }
        if let Some(call) = prog.calls.iter().find(|c| c.op == op_id) {
            matched_call = Some(call);
            break;
        }
    }
    let Some(call) = matched_call else {
        return Err(VerifyErrors::from(Diagnostic::verify(
            format!("sandbox.op.{target_op_name}"),
            "at least 1 Step call invoking target op",
            "0 calls",
            "candidate target op is not invoked by any ProgramKind::Step program",
        )));
    };

    // Ensure at least one observable write exists (output/inout buffer or writable state).
    let has_param_write = op_decl.params.iter().any(|p| {
        p.access.is_write() && matches!(p.kind, ParamKind::Buffer { .. } | ParamKind::State)
    });
    if !has_param_write {
        return Err(VerifyErrors::from(Diagnostic::verify(
            format!("sandbox.op.{target_op_name}"),
            "op with at least one writable buffer or state parameter",
            "read-only op",
            "isolated sandbox probe requires an op with an observable write",
        )));
    }

    // Collect referenced VarIds, GroupIds, ModuleIds, BufIds, StateIds.
    let mut used_vars: BTreeSet<VarId> = BTreeSet::new();
    let mut used_groups: BTreeSet<GroupId> = BTreeSet::new();
    let mut used_modules: BTreeSet<ModuleId> = BTreeSet::new();

    for spec in &op_decl.launches {
        match &spec.action {
            LaunchAction::Kernel { module, .. } => {
                used_modules.insert(*module);
            }
            LaunchAction::Collective { group, .. }
            | LaunchAction::Send { group, .. }
            | LaunchAction::Recv { group, .. } => {
                used_groups.insert(*group);
            }
            LaunchAction::Gemm { .. } => {}
        }
    }

    for arg in &call.args {
        match arg {
            CallArg::Buffer { buf, byte_offset } => {
                collect_dim_vars(byte_offset, &mut used_vars);
                collect_dim_groups(byte_offset, &mut used_groups);
                if let Some(orig) = spliced.buf(*buf) {
                    for dim in &orig.shape {
                        collect_dim_vars(dim, &mut used_vars);
                    }
                    if let BufferKind::Peer { group, target }
                    | BufferKind::Multicast { group, target } = orig.kind
                    {
                        used_groups.insert(group);
                        if let Some(tb) = spliced.buf(target) {
                            for dim in &tb.shape {
                                collect_dim_vars(dim, &mut used_vars);
                            }
                        }
                    }
                }
            }
            CallArg::State { state, byte_offset } => {
                collect_dim_vars(byte_offset, &mut used_vars);
                collect_dim_groups(byte_offset, &mut used_groups);
                if let Some(st) = spliced.state(*state)
                    && let Some(sh) = st.shard
                {
                    match sh {
                        StateShardDecl::ByPosition { group }
                        | StateShardDecl::ByHeads { group, .. } => {
                            used_groups.insert(group);
                        }
                    }
                }
            }
            CallArg::Dim(expr) => {
                collect_dim_vars(expr, &mut used_vars);
                collect_dim_groups(expr, &mut used_groups);
            }
            CallArg::Const(_) => {}
        }
    }

    let mut probe = StepGraphIr::default();

    // Populate vars.
    let mut var_map: BTreeMap<VarId, VarId> = BTreeMap::new();
    let mut var_maxes: BTreeMap<String, u64> = BTreeMap::new();
    for old_vid in used_vars {
        if let Some(vdecl) = spliced.var(old_vid) {
            let new_vid = VarId(probe.vars.len() as u32);
            var_map.insert(old_vid, new_vid);
            var_maxes.insert(vdecl.name.clone(), vdecl.max);
            probe.vars.push(vdecl.clone());
        }
    }

    // Populate groups.
    let mut group_map: BTreeMap<GroupId, GroupId> = BTreeMap::new();
    for old_gid in used_groups {
        if let Some(gdecl) = spliced.group(old_gid) {
            let new_gid = GroupId(probe.groups.len() as u32);
            group_map.insert(old_gid, new_gid);
            probe.groups.push(gdecl.clone());
        }
    }

    // Populate modules.
    let mut mod_map: BTreeMap<ModuleId, ModuleId> = BTreeMap::new();
    for old_mid in used_modules {
        if let Some(mdecl) = spliced.module(old_mid) {
            let new_mid = ModuleId(probe.modules.len() as u32);
            mod_map.insert(old_mid, new_mid);
            probe.modules.push(mdecl.clone());
        }
    }

    // Populate buffers, states, and remapped call args.
    let mut buf_map: BTreeMap<BufId, BufId> = BTreeMap::new();
    let mut state_map: BTreeMap<StateId, StateId> = BTreeMap::new();
    let mut input_buffers: BTreeMap<String, DType> = BTreeMap::new();
    let mut output_buffers: BTreeMap<String, DType> = BTreeMap::new();
    let mut probe_args: Vec<CallArg> = Vec::with_capacity(call.args.len());

    for (param, arg) in op_decl.params.iter().zip(&call.args) {
        match arg {
            CallArg::Buffer { buf, byte_offset } => {
                let mapped_offset = remap_dim_expr(byte_offset, &var_map, &group_map);
                let new_bid = if let Some(&existing_id) = buf_map.get(buf) {
                    if let Some(existing) = probe.buffers.get_mut(existing_id.index())
                        && let BufferKind::Io(cur_acc) = existing.kind
                    {
                        let merged = merge_access(cur_acc, param.access);
                        existing.kind = BufferKind::Io(merged);
                        if merged.is_read() {
                            input_buffers.insert(existing.name.clone(), existing.dtype);
                        }
                        if merged.is_write() {
                            output_buffers.insert(existing.name.clone(), existing.dtype);
                        }
                    }
                    existing_id
                } else if let Some(orig) = spliced.buf(*buf) {
                    let ensure_exported_target = |target: BufId,
                                                  probe: &mut StepGraphIr,
                                                  buf_map: &mut BTreeMap<BufId, BufId>,
                                                  input_buffers: &mut BTreeMap<String, DType>,
                                                  output_buffers: &mut BTreeMap<String, DType>|
                     -> BufId {
                        if let Some(&mapped_t) = buf_map.get(&target) {
                            if let Some(tb) = probe.buffers.get_mut(mapped_t.index()) {
                                tb.export = true;
                            }
                            return mapped_t;
                        }
                        if let Some(tb_orig) = spliced.buf(target) {
                            let t_shape = tb_orig
                                .shape
                                .iter()
                                .map(|d| remap_dim_expr(d, &var_map, &group_map))
                                .collect();
                            let t_id =
                                BufId(u32::try_from(probe.buffers.len()).unwrap_or(u32::MAX));
                            buf_map.insert(target, t_id);
                            input_buffers.insert(tb_orig.name.clone(), tb_orig.dtype);
                            output_buffers.insert(tb_orig.name.clone(), tb_orig.dtype);
                            probe.buffers.push(BufferDecl {
                                name: tb_orig.name.clone(),
                                kind: BufferKind::Io(Access::InOut),
                                dtype: tb_orig.dtype,
                                shape: t_shape,
                                export: true,
                            });
                            t_id
                        } else {
                            target
                        }
                    };
                    let shape = orig
                        .shape
                        .iter()
                        .map(|d| remap_dim_expr(d, &var_map, &group_map))
                        .collect();
                    let kind = match orig.kind {
                        BufferKind::Peer { group, target } => {
                            let mapped_t = ensure_exported_target(
                                target,
                                &mut probe,
                                &mut buf_map,
                                &mut input_buffers,
                                &mut output_buffers,
                            );
                            BufferKind::Peer {
                                group: group_map.get(&group).copied().unwrap_or(group),
                                target: mapped_t,
                            }
                        }
                        BufferKind::Multicast { group, target } => {
                            let mapped_t = ensure_exported_target(
                                target,
                                &mut probe,
                                &mut buf_map,
                                &mut input_buffers,
                                &mut output_buffers,
                            );
                            BufferKind::Multicast {
                                group: group_map.get(&group).copied().unwrap_or(group),
                                target: mapped_t,
                            }
                        }
                        _ => {
                            if param.access.is_read() {
                                input_buffers.insert(orig.name.clone(), orig.dtype);
                            }
                            if param.access.is_write() {
                                output_buffers.insert(orig.name.clone(), orig.dtype);
                            }
                            BufferKind::Io(param.access)
                        }
                    };
                    let id = BufId(u32::try_from(probe.buffers.len()).unwrap_or(u32::MAX));
                    buf_map.insert(*buf, id);
                    probe.buffers.push(BufferDecl {
                        name: orig.name.clone(),
                        kind,
                        dtype: orig.dtype,
                        shape,
                        export: orig.export,
                    });
                    id
                } else {
                    *buf
                };
                probe_args.push(CallArg::Buffer {
                    buf: new_bid,
                    byte_offset: mapped_offset,
                });
            }
            CallArg::State { state, byte_offset } => {
                let mapped_offset = remap_dim_expr(byte_offset, &var_map, &group_map);
                let new_sid = if let Some(&existing_id) = state_map.get(state) {
                    existing_id
                } else if let Some(st) = spliced.state(*state) {
                    let mut st_clone = st.clone();
                    if let Some(ref mut sh) = st_clone.shard {
                        match sh {
                            StateShardDecl::ByPosition { group }
                            | StateShardDecl::ByHeads { group, .. } => {
                                *group = group_map.get(group).copied().unwrap_or(*group);
                            }
                        }
                    }
                    let id = StateId(u32::try_from(probe.states.len()).unwrap_or(u32::MAX));
                    state_map.insert(*state, id);
                    probe.states.push(st_clone);
                    id
                } else {
                    *state
                };
                probe_args.push(CallArg::State {
                    state: new_sid,
                    byte_offset: mapped_offset,
                });
            }
            CallArg::Dim(expr) => {
                probe_args.push(CallArg::Dim(remap_dim_expr(expr, &var_map, &group_map)));
            }
            CallArg::Const(val) => {
                probe_args.push(CallArg::Const(*val));
            }
        }
    }

    let remapped_launches = op_decl
        .launches
        .iter()
        .map(|spec| remap_launch_for_probe(spec, &mod_map, &group_map))
        .collect();
    let probe_op_id = OpId(0);
    probe.ops.push(OpDecl {
        name: target_op_name.clone(),
        params: op_decl.params.clone(),
        locals: op_decl.locals.clone(),
        launches: remapped_launches,
    });

    let program_name = "sandbox_probe".to_owned();
    probe.programs.push(ProgramDecl {
        name: program_name.clone(),
        kind: ProgramKind::Step {
            graph_capture: false,
        },
        calls: vec![CallDecl {
            id: CallId(0),
            op: probe_op_id,
            args: probe_args,
            lane: 0,
            after: Vec::new(),
        }],
    });

    let verified_graph = verify(from_graph_ir(probe))?;
    Ok(IsolatedOpProbe {
        op_name: target_op_name,
        program_name,
        verified_graph,
        var_maxes,
        input_buffers,
        output_buffers,
    })
}

const fn merge_access(a: Access, b: Access) -> Access {
    match (a, b) {
        (Access::In, Access::In) => Access::In,
        (Access::Out, Access::Out) => Access::Out,
        _ => Access::InOut,
    }
}

/// Generates deterministic boundary variable assignments `(min=1, odd/mid, max)` covering a
/// probe's declared dynamic variables for edge-case safety screening.
#[must_use]
pub fn boundary_var_assignments(var_maxes: &BTreeMap<String, u64>) -> Vec<BTreeMap<String, u64>> {
    if var_maxes.is_empty() {
        return vec![BTreeMap::new()];
    }
    let mut points: Vec<BTreeMap<String, u64>> = Vec::new();
    // 1. Minimum corner (all vars = 1).
    points.push(var_maxes.keys().map(|k| (k.clone(), 1u64)).collect());
    // 2. Non-aligned odd interior shape (min(7, max)).
    let odd: BTreeMap<String, u64> = var_maxes
        .iter()
        .map(|(k, &m)| (k.clone(), 7u64.min(m).max(1)))
        .collect();
    if !points.contains(&odd) {
        points.push(odd);
    }
    // 3. Upper-bound corner (all vars = declared max).
    let max_pt: BTreeMap<String, u64> = var_maxes.iter().map(|(k, &m)| (k.clone(), m)).collect();
    if !points.contains(&max_pt) {
        points.push(max_pt);
    }
    points
}

/// Fills a host byte slice with deterministic finite small-magnitude values appropriate for `dtype`.
pub fn fill_finite_sandbox_bytes(dtype: DType, byte_len: usize, seed: u32) -> Vec<u8> {
    let mut out = vec![0u8; byte_len];
    match dtype {
        DType::F32 => {
            for (idx, chunk) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let v = (((idx as u32).wrapping_add(seed) % 17) as f32 - 8.0) * 0.05;
                *chunk = v.to_le_bytes();
            }
        }
        DType::BF16 => {
            for (idx, chunk) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let v = (((idx as u32).wrapping_add(seed) % 17) as f32 - 8.0) * 0.05;
                let bits = veriengine_step::f32_to_bf16(v);
                *chunk = bits.to_le_bytes();
            }
        }
        DType::F16 => {
            // 0x3800 = 0.5 in IEEE F16; 0x3400 = 0.25.
            for (idx, chunk) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let bits: u16 = if (idx as u32 + seed).is_multiple_of(2) {
                    0x3400
                } else {
                    0x3800
                };
                *chunk = bits.to_le_bytes();
            }
        }
        DType::U32 | DType::I32 => {
            // Small valid indices (`0`) so page_table / slot_ids / token indices stay safely in bounds.
            for chunk in out.as_chunks_mut::<4>().0 {
                *chunk = 0u32.to_le_bytes();
            }
        }
        _ => {
            // Safe bounded non-NaN byte pattern (0x10).
            out.fill(0x10);
        }
    }
    out
}

/// Verifies that every floating-point element in `raw` is finite (rejecting `NaN` and `±Inf`).
///
/// Returns `Ok(())` for integer/opaque dtypes and finite floating-point buffers, or
/// `Err((element_index, description))` on the first non-finite element encountered.
pub fn check_buffer_bytes_finite(raw: &[u8], dtype: DType) -> Result<(), (usize, String)> {
    match dtype {
        DType::F32 => {
            for (idx, chunk) in raw.as_chunks::<4>().0.iter().enumerate() {
                let v = f32::from_le_bytes(*chunk);
                if !v.is_finite() {
                    return Err((idx, format!("non-finite F32 value `{v}` at element {idx}")));
                }
            }
            Ok(())
        }
        DType::BF16 => {
            for (idx, chunk) in raw.as_chunks::<2>().0.iter().enumerate() {
                let v = bf16_to_f32(u16::from_le_bytes(*chunk));
                if !v.is_finite() {
                    return Err((idx, format!("non-finite BF16 value `{v}` at element {idx}")));
                }
            }
            Ok(())
        }
        DType::F16 => {
            for (idx, chunk) in raw.as_chunks::<2>().0.iter().enumerate() {
                let v = f16_to_f32(u16::from_le_bytes(*chunk));
                if !v.is_finite() {
                    return Err((idx, format!("non-finite F16 value `{v}` at element {idx}")));
                }
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use veriengine_opt::{OpPatch, PatchProvenance};
    use veriengine_step::{KernelArg, ModuleDecl, ModuleKind, StepBuilder};

    #[test]
    fn isolated_op_probe_strips_model_weights_and_checks_nan_inf() {
        let mut b = StepBuilder::new();
        let v_tok = b.var("tokens", 32);
        let in_x = b.input("in_x", DType::F32, [DimExpr::from(v_tok), 16.into()]);
        let w_big = b.weight("w_big", DType::F32, [16]);
        let out_y = b.output("out_y", DType::F32, [DimExpr::from(v_tok), 16.into()]);
        let m = b.module("m", "a".repeat(64), "k.cubin", ModuleKind::Cubin, "sm_90a");
        let scale = b.op("scale", |o| {
            let x = o.buf("x", DType::F32, Access::In);
            let w = o.buf("w", DType::F32, Access::In);
            let out = o.buf("out", DType::F32, Access::Out);
            let n = o.dim("n");
            o.kernel_1d(
                m,
                "scale",
                n,
                32,
                vec![
                    KernelArg::param(x),
                    KernelArg::param(w),
                    KernelArg::param(out),
                ],
            );
        });
        b.step_program("main", true, |p| {
            p.call(scale, |c| {
                c.buf(in_x).buf(w_big).buf(out_y).dim(v_tok);
            });
        });
        let base = b.build();

        let cand = OpCandidate {
            op: "scale".to_owned(),
            patch: OpPatch {
                provenance: PatchProvenance {
                    target_sm: "sm_90a".to_owned(),
                    repro_cmd: "nvcc scale.cu".to_owned(),
                },
                modules: vec![ModuleDecl {
                    name: "m".to_owned(),
                    sha256: "a".repeat(64),
                    source: "k.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_90a".to_owned(),
                }],
                locals: Vec::new(),
                launches: graph_ir(&base).ops[0].launches.clone(),
            },
        };

        let probe = build_isolated_op_probe_graph(&base, &cand).expect("probe builds");
        // Verify zero Weight or Staging buffers exist in the isolated probe.
        let probe_ir = graph_ir(probe.verified_graph.graph());
        for b in &probe_ir.buffers {
            assert!(!matches!(
                b.kind,
                BufferKind::Weight { .. } | BufferKind::Staging
            ));
        }
        let in_x_id = probe.verified_graph.graph().buf_id("in_x").unwrap();
        assert_eq!(
            probe_ir.buffers[in_x_id.index()].kind,
            BufferKind::Io(Access::In)
        );
        assert_eq!(boundary_var_assignments(&probe.var_maxes).len(), 3);

        let finite = fill_finite_sandbox_bytes(DType::F32, 32, 1);
        assert!(check_buffer_bytes_finite(&finite, DType::F32).is_ok());

        let mut with_nan = finite;
        with_nan[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        let (idx, _) = check_buffer_bytes_finite(&with_nan, DType::F32).unwrap_err();
        assert_eq!(idx, 2);
    }
}
