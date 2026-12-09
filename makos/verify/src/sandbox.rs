//! Pure-CPU subprocess sandbox protocol types, isolated single-op probe [`StepGraph`] builder,
//! and floating-point NaN/Inf output verifier.
//!
//! Building a minimal standalone single-op probe graph lets the sandbox worker verify a new or
//! untrusted candidate kernel's ELF/ABI/SASS, boundary shapes, crash safety, and numerical
//! finiteness inside a disposable child process without reloading multi-gigabyte model weights.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use makos_step::{
    BufferDecl, BufferKind, CallArg, CallDecl, Candidate, CandidateTarget, DType, Diagnostic,
    LaunchArg, LaunchTarget, OpParam, ParamAccess, ParamKind, ProgramDecl, ProgramKind, StepGraph,
    VerifiedStepGraph, VerifyErrors, bf16_to_f32, f16_to_f32, splice_candidate, verify,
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

/// Minimal isolated 1-call probe graph built from a base [`StepGraph`] + [`Candidate`] without
/// carrying any bound `Weight` or `Source` tensors (zero weight loading in sandbox worker).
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

/// Builds a minimal standalone 1-call [`IsolatedOpProbe`] graph targeting `candidate` without
/// retaining any `Weight` or `Source` buffers (all weight arguments are converted to standalone
/// `Input` buffers sized identically to their original declarations).
pub fn build_isolated_op_probe_graph(
    base: &StepGraph,
    candidate: &Candidate,
) -> Result<IsolatedOpProbe, VerifyErrors> {
    let spliced = splice_candidate(base, candidate)?;
    let target_op_name = match &candidate.target {
        CandidateTarget::Op(name) => name.clone(),
        CandidateTarget::CallSpan { op_name, .. } => op_name.clone(),
    };

    let Some(op_decl) = spliced.ops.get(&target_op_name) else {
        return Err(VerifyErrors::from(Diagnostic::verify(
            format!("sandbox.op.{target_op_name}"),
            "present spliced op in StepGraph",
            "missing",
            "spliced candidate op not found when building isolated sandbox probe",
        )));
    };

    // Locate the first call invoking `target_op_name` inside a `Step` program to mirror its
    // exact buffer/state/scalar bindings and offsets.
    let mut matched_call: Option<&CallDecl> = None;
    for prog in spliced.programs.values() {
        if !matches!(prog.kind, ProgramKind::Step { .. }) {
            continue;
        }
        if let Some(call) = prog.calls.iter().find(|c| c.op == target_op_name) {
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

    let mut probe = StepGraph {
        vars: BTreeMap::new(),
        topology: spliced.topology.clone(),
        buffers: BTreeMap::new(),
        states: BTreeMap::new(),
        modules: BTreeMap::new(),
        ops: BTreeMap::new(),
        programs: BTreeMap::new(),
    };

    // Copy modules referenced by `op_decl`.
    for launch in &op_decl.implementation.launches {
        if let LaunchTarget::Kernel { module, .. } = &launch.target
            && let Some(mdecl) = spliced.modules.get(module)
        {
            probe.modules.insert(module.clone(), mdecl.clone());
        }
    }

    // Collect buffers, states, and vars touched by `call` and `op_decl`.
    let mut used_vars: BTreeSet<String> = BTreeSet::new();
    let mut input_buffers: BTreeMap<String, DType> = BTreeMap::new();
    let mut output_buffers: BTreeMap<String, DType> = BTreeMap::new();
    let param_map: BTreeMap<&str, &OpParam> = op_decl
        .params
        .iter()
        .map(|p| (p.name.as_str(), p))
        .collect();

    for (pname, arg) in &call.args {
        let access = param_map
            .get(pname.as_str())
            .map(|p| p.access)
            .unwrap_or(ParamAccess::In);
        match arg {
            CallArg::Buffer { name, byte_offset } => {
                byte_offset.collect_vars(&mut used_vars);
                if let Some(orig) = spliced.buffers.get(name) {
                    orig.size_bytes.collect_vars(&mut used_vars);
                    let orig_fill = match &orig.kind {
                        BufferKind::Input { fill } => fill.clone(),
                        _ => None,
                    };
                    if let BufferKind::Peer { group } = &orig.kind {
                        probe
                            .buffers
                            .entry(name.clone())
                            .or_insert_with(|| BufferDecl {
                                kind: BufferKind::Peer {
                                    group: group.clone(),
                                },
                                dtype: orig.dtype,
                                size_bytes: orig.size_bytes.clone(),
                                export: false,
                            });
                        continue;
                    }
                    let probe_kind = match access {
                        ParamAccess::In => {
                            input_buffers.insert(name.clone(), orig.dtype);
                            BufferKind::Input { fill: orig_fill }
                        }
                        ParamAccess::Out => {
                            output_buffers.insert(name.clone(), orig.dtype);
                            BufferKind::Output { role: None }
                        }
                        ParamAccess::InOut => {
                            input_buffers.insert(name.clone(), orig.dtype);
                            output_buffers.insert(name.clone(), orig.dtype);
                            BufferKind::InOut
                        }
                    };
                    // If the same buffer is bound across multiple params, keep `InOut` if both read and written.
                    probe
                        .buffers
                        .entry(name.clone())
                        .and_modify(|existing| {
                            if existing.kind != probe_kind {
                                existing.kind = BufferKind::InOut;
                                input_buffers.insert(name.clone(), orig.dtype);
                                output_buffers.insert(name.clone(), orig.dtype);
                            }
                        })
                        .or_insert(BufferDecl {
                            kind: probe_kind,
                            dtype: orig.dtype,
                            size_bytes: orig.size_bytes.clone(),
                            export: false,
                        });
                }
            }
            CallArg::State { name, byte_offset } => {
                byte_offset.collect_vars(&mut used_vars);
                if let Some(st) = spliced.states.get(name) {
                    probe.states.insert(name.clone(), st.clone());
                }
            }
            CallArg::Scalar(expr) => {
                expr.collect_vars(&mut used_vars);
            }
        }
    }

    for scratch in op_decl.implementation.scratch.values() {
        scratch.size_bytes.collect_vars(&mut used_vars);
    }
    for launch in &op_decl.implementation.launches {
        for g in &launch.grid {
            g.collect_vars(&mut used_vars);
        }
        launch.shared_mem.collect_vars(&mut used_vars);
        if let Some(ref w) = launch.when {
            used_vars.insert(w.var.clone());
        }
        collect_launch_arg_vars(&launch.args, &mut used_vars);
    }

    let mut var_maxes = BTreeMap::new();
    for vname in &used_vars {
        if let Some(vdecl) = spliced.vars.get(vname) {
            probe.vars.insert(vname.clone(), vdecl.clone());
            var_maxes.insert(vname.clone(), vdecl.max);
        }
    }
    // Prune unused topology groups from the isolated probe (preserving groups needed by states or Peer buffers).
    let mut used_groups = BTreeSet::new();
    for st in probe.states.values() {
        if let Some(ref sh) = st.shard {
            match sh {
                makos_step::StateShardDecl::ByPosition { group }
                | makos_step::StateShardDecl::ByHeads { group, .. } => {
                    used_groups.insert(group.clone());
                }
            }
        }
    }
    for b in probe.buffers.values() {
        if let BufferKind::Peer { group } = &b.kind {
            used_groups.insert(group.clone());
        }
    }
    probe.topology.groups.retain(|g, _| used_groups.contains(g));

    probe.ops.insert(target_op_name.clone(), op_decl.clone());
    let program_name = "sandbox_probe".to_owned();
    probe.programs.insert(
        program_name.clone(),
        ProgramDecl {
            kind: ProgramKind::Step {
                graph_capture: false,
                batch_role: None,
            },
            calls: vec![CallDecl {
                op: target_op_name.clone(),
                args: call.args.clone(),
                lane: 0,
                after: Vec::new(),
            }],
        },
    );

    // Ensure at least one observable write exists (already true if output/inout/state is written).
    let has_param_write = op_decl
        .params
        .iter()
        .any(|p| p.access.is_write() && !matches!(p.kind, ParamKind::Scalar { .. }));
    if !has_param_write {
        return Err(VerifyErrors::from(Diagnostic::verify(
            format!("sandbox.op.{target_op_name}"),
            "op with at least one writable output/inout/state parameter",
            "read-only op",
            "isolated sandbox probe requires an op with an observable write",
        )));
    }

    let verified_graph = verify(probe)?;
    Ok(IsolatedOpProbe {
        op_name: target_op_name,
        program_name,
        verified_graph,
        var_maxes,
        input_buffers,
        output_buffers,
    })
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
    // 2. Non-aligned odd interior shape (min(7, max) / min(3, max)).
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
                let bits = makos_step::f32_to_bf16(v);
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
            // Small valid indices (`0`) so page_table / slot_ids / token indices stay safely in bounds!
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

fn collect_launch_arg_vars(args: &[LaunchArg], out: &mut BTreeSet<String>) {
    for arg in args {
        match arg {
            LaunchArg::Param { byte_offset, .. } | LaunchArg::Scratch { byte_offset, .. } => {
                byte_offset.collect_vars(out);
            }
            LaunchArg::Scalar { expr, .. } => expr.collect_vars(out),
            LaunchArg::Pack(pack) => {
                for field in &pack.fields {
                    collect_launch_arg_vars(std::slice::from_ref(field.value.as_ref()), out);
                }
            }
            LaunchArg::TensorMap(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use makos_step::{
        BatchRole, CandidateProvenance, InputRole, LaunchDecl, ModuleDecl, ModuleKind, OpDecl,
        OpImpl, OutputRole, ProvenanceKind, ScalarExpr, StepBuilder, WeightBind,
    };

    #[test]
    fn isolated_op_probe_strips_model_weights_and_checks_nan_inf() {
        let tok = || ScalarExpr::var("tokens");
        let m = ModuleDecl {
            sha256: "a".repeat(64),
            source: "k.cubin".to_owned(),
            kind: ModuleKind::Cubin,
            target_sm: "sm_90a".to_owned(),
        };
        let op = OpDecl {
            params: vec![
                OpParam {
                    name: "x".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::In,
                },
                OpParam {
                    name: "w".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::In,
                },
                OpParam {
                    name: "out".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::Out,
                },
            ],
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: "m".to_owned(),
                        entry: "scale".to_owned(),
                    },
                    grid: [tok(), ScalarExpr::constant(1), ScalarExpr::constant(1)],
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
                            name: "w".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "out".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ],
                }],
            },
        };
        let base = StepBuilder::new()
            .var("tokens", 32)
            .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 64)
            .weight_bound("w_big", DType::F32, 64, WeightBind::tensor("w"))
            .output_buf("out_y", OutputRole::Logits, DType::F32, tok() * 64)
            .module("m", m.clone())
            .op("scale", op.clone())
            .step_program("main", true, Some(BatchRole::tokens("tokens")), |p| {
                p.call("scale", |c| {
                    c.bufs([("x", "in_x"), ("w", "w_big"), ("out", "out_y")])
                });
            })
            .build();

        let cand = Candidate {
            target: CandidateTarget::Op("scale".to_owned()),
            provenance: CandidateProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_90a".to_owned(),
                repro_cmd: "nvcc scale.cu".to_owned(),
            },
            modules: BTreeMap::from([("m".to_owned(), m)]),
            implementation: op.implementation,
        };

        let probe = build_isolated_op_probe_graph(&base, &cand).expect("probe builds");
        // Verify zero Weight or Source buffers exist in the isolated probe, while InputRole is preserved!
        for b in probe.verified_graph.graph().buffers.values() {
            assert!(!matches!(
                b.kind,
                BufferKind::Weight { .. } | BufferKind::Source { .. }
            ));
        }
        assert_eq!(
            probe.verified_graph.graph().buffers["in_x"].kind,
            BufferKind::Input {
                fill: Some(InputRole::TokenIds)
            }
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
