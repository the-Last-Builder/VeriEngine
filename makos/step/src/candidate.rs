//! Structured kernel [`Candidate`] splicing and `when`-range tiling onto [`StepGraph`].

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::ir::{
    CallArg, CallDecl, Diagnostic, LaunchArg, LaunchTarget, ModuleDecl, OpDecl, OpImpl, OpParam,
    ProgramKind, StepGraph, TensorMapBase, VerifyErrors, WhenRange,
};
use crate::verify::{
    VerifiedStepGraph, is_valid_sha256, is_valid_target_sm, target_sms_compatible, verify,
};

/// Provenance metadata recording how a candidate kernel artifact was produced.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProvenanceKind {
    /// Authored and compiled from source.
    Authored,
    /// Extracted from an upstream library binary with capture evidence.
    Mined {
        upstream: String,
        license: String,
        evidence_sha256: String,
    },
}

/// Reproducibility metadata attached to a [`Candidate`] replacement fragment.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateProvenance {
    pub kind: ProvenanceKind,
    pub target_sm: String,
    pub repro_cmd: String,
}

/// Target location in a [`StepGraph`] replaced by a [`Candidate`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CandidateTarget {
    /// Replace the [`OpImpl`] of an existing op while keeping its formal interface intact.
    Op(String),
    /// Fuse a contiguous half-open range of calls `start..end` in `program` into one op.
    CallSpan {
        program: String,
        start: usize,
        end: usize,
        op_name: String,
        params: Vec<OpParam>,
        args: BTreeMap<String, CallArg>,
    },
}

/// Code-free replacement fragment delivered by kernel authors or mining pipelines.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Candidate {
    pub target: CandidateTarget,
    pub provenance: CandidateProvenance,
    pub modules: BTreeMap<String, ModuleDecl>,
    pub implementation: OpImpl,
}

/// Splices a single [`Candidate`] into a clone of `base`, merging modules and pruning
/// any modules or ops orphaned by the replacement.
pub fn splice_candidate(
    base: &StepGraph,
    candidate: &Candidate,
) -> Result<StepGraph, VerifyErrors> {
    let mut errors = VerifyErrors::new();
    validate_provenance(&candidate.provenance, &candidate.modules, &mut errors);

    let mut out = base.clone();

    match &candidate.target {
        CandidateTarget::Op(op_name) => match out.ops.get_mut(op_name) {
            Some(op_decl) => {
                op_decl.implementation = candidate.implementation.clone();
            }
            None => {
                errors.push(Diagnostic::verify(
                    format!("candidate.target.op.{op_name}"),
                    "declared op in base StepGraph",
                    op_name,
                    "candidate targets an op that does not exist in base StepGraph",
                ));
            }
        },
        CandidateTarget::CallSpan {
            program,
            start,
            end,
            op_name,
            params,
            args,
        } => {
            splice_call_span(
                &mut out,
                program,
                *start,
                *end,
                op_name,
                params,
                args,
                &candidate.implementation,
                &mut errors,
            );
        }
    }

    let surviving_base_modules = surviving_modules_outside_target(base, &candidate.target);
    let mut candidate_defined_modules = BTreeMap::new();
    merge_modules(
        &mut out.modules,
        &candidate.modules,
        &surviving_base_modules,
        &mut candidate_defined_modules,
        &mut errors,
    );

    if is_valid_target_sm(&candidate.provenance.target_sm) {
        check_candidate_sm_against_surviving(
            &candidate.provenance.target_sm,
            base,
            &surviving_base_modules,
            &mut errors,
        );
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    let candidate_mod_names: BTreeSet<String> = candidate.modules.keys().cloned().collect();
    prune_orphans(&mut out, base, &candidate_mod_names);
    Ok(out)
}

/// Splices a [`Candidate`] and runs full static verification on the resulting graph.
pub fn splice_and_verify(
    base: &StepGraph,
    candidate: &Candidate,
) -> Result<VerifiedStepGraph, VerifyErrors> {
    let spliced = splice_candidate(base, candidate)?;
    verify(spliced)
}

/// Combines multiple `(min, max, Candidate)` tiles over `var` into a single `when`-tiled
/// implementation on `op_name`.
pub fn tile_op_when(
    base: &StepGraph,
    op_name: &str,
    var: &str,
    tiles: &[(u64, u64, Candidate)],
) -> Result<StepGraph, VerifyErrors> {
    let mut errors = VerifyErrors::new();
    if tiles.is_empty() {
        errors.push(Diagnostic::verify(
            format!("tile_op_when.{op_name}"),
            "at least 1 tile",
            "0 tiles",
            "tile_op_when requires at least one shape tile",
        ));
        return Err(errors);
    }
    if !base.ops.contains_key(op_name) {
        errors.push(Diagnostic::verify(
            format!("tile_op_when.{op_name}"),
            "declared op in base StepGraph",
            op_name,
            "target op for when-tiling does not exist",
        ));
    }

    let mut out = base.clone();
    let surviving_base_modules =
        surviving_modules_outside_target(base, &CandidateTarget::Op(op_name.to_owned()));
    let mut candidate_defined_modules = BTreeMap::new();
    let mut candidate_mod_names = BTreeSet::new();
    let mut combined_scratch = BTreeMap::new();
    let mut combined_launches = Vec::new();
    let mut tile_ranges: Vec<(u64, u64, usize)> = Vec::with_capacity(tiles.len());
    let mut tile_sms: BTreeSet<&str> = BTreeSet::new();

    for (tile_idx, (min, max, cand)) in tiles.iter().enumerate() {
        validate_provenance(&cand.provenance, &cand.modules, &mut errors);
        if is_valid_target_sm(&cand.provenance.target_sm) {
            tile_sms.insert(cand.provenance.target_sm.as_str());
            check_candidate_sm_against_surviving(
                &cand.provenance.target_sm,
                base,
                &surviving_base_modules,
                &mut errors,
            );
        }
        merge_modules(
            &mut out.modules,
            &cand.modules,
            &surviving_base_modules,
            &mut candidate_defined_modules,
            &mut errors,
        );
        candidate_mod_names.extend(cand.modules.keys().cloned());

        match &cand.target {
            CandidateTarget::Op(target_op) if target_op == op_name => {}
            other => {
                errors.push(Diagnostic::verify(
                    format!("tile_op_when.{op_name}.tiles[{tile_idx}].target"),
                    format!("CandidateTarget::Op({op_name:?})"),
                    format!("{other:?}"),
                    "tiled candidate target does not match target op_name",
                ));
            }
        }

        if *min == 0 || *min > *max {
            errors.push(Diagnostic::verify(
                format!("tile_op_when.{op_name}.tiles[{tile_idx}]"),
                "1 <= min <= max",
                format!("min={min}, max={max}"),
                "invalid tile when-interval",
            ));
        } else {
            tile_ranges.push((*min, *max, tile_idx));
        }

        // Share identical scratch declarations across tiles; automatically namespace
        // colliding scratch names that differ in size or dtype so independent tiles compose cleanly.
        let mut scratch_renames: BTreeMap<String, String> = BTreeMap::new();
        for (sname, sdecl) in &cand.implementation.scratch {
            if let Some(existing) = combined_scratch.get(sname) {
                if existing != sdecl {
                    let mut unique = format!("{sname}__tile{tile_idx}");
                    let mut suffix = 1usize;
                    while combined_scratch.contains_key(&unique)
                        || cand.implementation.scratch.contains_key(&unique)
                    {
                        unique = format!("{sname}__tile{tile_idx}_{suffix}");
                        suffix += 1;
                    }
                    scratch_renames.insert(sname.clone(), unique.clone());
                    combined_scratch.insert(unique, sdecl.clone());
                }
            } else {
                combined_scratch.insert(sname.clone(), sdecl.clone());
            }
        }

        if cand.implementation.launches.is_empty() {
            errors.push(Diagnostic::verify(
                format!("tile_op_when.{op_name}.tiles[{tile_idx}].launches"),
                "at least 1 launch per tile",
                "0 launches",
                "candidate passed to tile_op_when must contain at least one launch",
            ));
        }

        for (l_idx, launch) in cand.implementation.launches.iter().enumerate() {
            if launch.when.is_some() {
                errors.push(Diagnostic::verify(
                    format!("tile_op_when.{op_name}.tiles[{tile_idx}].launches[{l_idx}].when"),
                    "when = None on untiled candidate launch",
                    format!("{:?}", launch.when),
                    "candidate passed to tile_op_when must not already declare a when predicate",
                ));
            }
            let mut tiled_launch = launch.clone();
            if !scratch_renames.is_empty() {
                rewrite_launch_arg_scratches(&mut tiled_launch.args, &scratch_renames);
            }
            tiled_launch.when = Some(WhenRange {
                var: var.to_owned(),
                min: *min,
                max: *max,
            });
            combined_launches.push(tiled_launch);
        }
    }

    if tile_sms.len() > 1 && !target_sms_compatible(tile_sms.iter().copied()) {
        errors.push(Diagnostic::verify(
            format!("tile_op_when.{op_name}.target_sm"),
            "mutually compatible NVIDIA SM architectures across tiles",
            format!("{tile_sms:?}"),
            "tiled candidates target incompatible NVIDIA SM architectures",
        ));
    }

    tile_ranges.sort_unstable();
    for pair in tile_ranges.windows(2) {
        let (s0, e0, idx0) = pair[0];
        let (s1, e1, idx1) = pair[1];
        if s1 <= e0 {
            errors.push(Diagnostic::verify(
                format!("tile_op_when.{op_name}.tiles[{idx0},{idx1}]"),
                "disjoint tile when-intervals",
                format!("{s0}..={e0} overlaps {s1}..={e1}"),
                "separate tiles in tile_op_when have duplicate or overlapping intervals",
            ));
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    if let Some(op_decl) = out.ops.get_mut(op_name) {
        op_decl.implementation = OpImpl {
            scratch: combined_scratch,
            launches: combined_launches,
        };
    }

    prune_orphans(&mut out, base, &candidate_mod_names);
    Ok(out)
}

/// Tiles an op across `when` intervals and runs full static verification.
pub fn tile_and_verify(
    base: &StepGraph,
    op_name: &str,
    var: &str,
    tiles: &[(u64, u64, Candidate)],
) -> Result<VerifiedStepGraph, VerifyErrors> {
    let tiled = tile_op_when(base, op_name, var, tiles)?;
    verify(tiled)
}

fn validate_provenance(
    prov: &CandidateProvenance,
    modules: &BTreeMap<String, ModuleDecl>,
    errors: &mut VerifyErrors,
) {
    if !is_valid_target_sm(&prov.target_sm) {
        errors.push(Diagnostic::verify(
            "candidate.provenance.target_sm",
            "valid NVIDIA SM tag such as sm_86, sm_90a, sm_120, or sm_120f",
            &prov.target_sm,
            "candidate provenance target_sm is invalid",
        ));
    }
    for (mod_name, decl) in modules {
        if decl.target_sm != prov.target_sm {
            errors.push(Diagnostic::verify(
                format!("candidate.modules.{mod_name}.target_sm"),
                &prov.target_sm,
                &decl.target_sm,
                "candidate module target_sm does not match provenance target_sm",
            ));
        }
    }
    if prov.repro_cmd.is_empty() {
        errors.push(Diagnostic::verify(
            "candidate.provenance.repro_cmd",
            "non-empty reproducible build or extraction command",
            "empty string",
            "candidate provenance must record a reproducible command",
        ));
    }
    if let ProvenanceKind::Mined {
        upstream,
        license,
        evidence_sha256,
    } = &prov.kind
    {
        if upstream.is_empty() {
            errors.push(Diagnostic::verify(
                "candidate.provenance.upstream",
                "non-empty upstream library version",
                "empty string",
                "mined candidate must record upstream version",
            ));
        }
        if license.is_empty() {
            errors.push(Diagnostic::verify(
                "candidate.provenance.license",
                "non-empty license identifier",
                "empty string",
                "mined candidate must record upstream license",
            ));
        }
        if !is_valid_sha256(evidence_sha256) {
            errors.push(Diagnostic::verify(
                "candidate.provenance.evidence_sha256",
                "64 lowercase hex characters",
                evidence_sha256,
                "mined candidate must attach a valid 64-hex capture evidence sha256",
            ));
        }
    }
}

fn surviving_modules_outside_target(
    base: &StepGraph,
    target: &CandidateTarget,
) -> BTreeSet<String> {
    let mut surviving_ops: BTreeSet<&str> = BTreeSet::new();
    match target {
        CandidateTarget::Op(replaced_op) => {
            for op_name in base.ops.keys() {
                if op_name != replaced_op {
                    surviving_ops.insert(op_name.as_str());
                }
            }
        }
        CandidateTarget::CallSpan {
            program,
            start,
            end,
            ..
        } => {
            for (pname, prog) in &base.programs {
                for (idx, call) in prog.calls.iter().enumerate() {
                    if !(pname == program && idx >= *start && idx < *end) {
                        surviving_ops.insert(call.op.as_str());
                    }
                }
            }
        }
    }

    let mut mods = BTreeSet::new();
    for op_name in surviving_ops {
        if let Some(op) = base.ops.get(op_name) {
            for launch in &op.implementation.launches {
                if let LaunchTarget::Kernel { module, .. } = &launch.target {
                    mods.insert(module.clone());
                }
            }
        }
    }
    mods
}

fn check_candidate_sm_against_surviving(
    candidate_sm: &str,
    base: &StepGraph,
    surviving_base_modules: &BTreeSet<String>,
    errors: &mut VerifyErrors,
) {
    let mut tags: BTreeSet<&str> = BTreeSet::new();
    tags.insert(candidate_sm);
    for mod_name in surviving_base_modules {
        if let Some(decl) = base.modules.get(mod_name)
            && is_valid_target_sm(&decl.target_sm)
        {
            tags.insert(decl.target_sm.as_str());
        }
    }
    if tags.len() > 1 && !target_sms_compatible(tags.iter().copied()) {
        errors.push(Diagnostic::verify(
            "candidate.provenance.target_sm",
            "NVIDIA SM architecture compatible with surviving base StepGraph modules",
            format!("{candidate_sm} alongside {tags:?}"),
            "candidate target_sm is incompatible with surviving base graph modules",
        ));
    }
}

fn merge_modules(
    dst: &mut BTreeMap<String, ModuleDecl>,
    src: &BTreeMap<String, ModuleDecl>,
    surviving_base_modules: &BTreeSet<String>,
    candidate_defined: &mut BTreeMap<String, ModuleDecl>,
    errors: &mut VerifyErrors,
) {
    for (name, decl) in src {
        if let Some(prev_cand) = candidate_defined.get(name) {
            if prev_cand != decl {
                errors.push(Diagnostic::verify(
                    format!("candidate.modules.{name}"),
                    format!("{prev_cand:?}"),
                    format!("{decl:?}"),
                    "conflicting module declarations across candidates",
                ));
            }
            continue;
        }
        if surviving_base_modules.contains(name)
            && let Some(existing) = dst.get(name)
            && existing != decl
        {
            errors.push(Diagnostic::verify(
                format!("candidate.modules.{name}"),
                format!("{existing:?}"),
                format!("{decl:?}"),
                "candidate module name collides with a different module still used in base graph",
            ));
            continue;
        }
        candidate_defined.insert(name.clone(), decl.clone());
        dst.insert(name.clone(), decl.clone());
    }
}

fn rewrite_launch_arg_scratches(args: &mut [LaunchArg], renames: &BTreeMap<String, String>) {
    for arg in args {
        match arg {
            LaunchArg::Scratch { name, .. } => {
                if let Some(new_name) = renames.get(name) {
                    *name = new_name.clone();
                }
            }
            LaunchArg::TensorMap(tm) => {
                if let TensorMapBase::Scratch(ref mut name) = tm.base
                    && let Some(new_name) = renames.get(name)
                {
                    *name = new_name.clone();
                }
            }
            LaunchArg::Pack(pack) => {
                for field in &mut pack.fields {
                    rewrite_launch_arg_scratches(
                        std::slice::from_mut(field.value.as_mut()),
                        renames,
                    );
                }
            }
            LaunchArg::Param { .. } | LaunchArg::Scalar { .. } => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn splice_call_span(
    graph: &mut StepGraph,
    program_name: &str,
    start: usize,
    end: usize,
    op_name: &str,
    params: &[OpParam],
    args: &BTreeMap<String, CallArg>,
    implementation: &OpImpl,
    errors: &mut VerifyErrors,
) {
    if op_name.is_empty() {
        errors.push(Diagnostic::verify(
            format!("candidate.target.span({program_name}).op_name"),
            "non-empty fused op name",
            "empty string",
            "CallSpan fused op_name must not be empty",
        ));
        return;
    }

    let op_used_elsewhere = graph.programs.iter().any(|(pname, p)| {
        p.calls.iter().enumerate().any(|(idx, c)| {
            c.op == op_name && !(pname == program_name && idx >= start && idx < end)
        })
    });
    if graph.ops.contains_key(op_name) && op_used_elsewhere {
        errors.push(Diagnostic::verify(
            format!("candidate.target.span({program_name}).op_name"),
            "unused or unique fused op_name",
            op_name,
            "CallSpan op_name collides with an existing op still referenced elsewhere in the graph",
        ));
        return;
    }

    let Some(prog) = graph.programs.get_mut(program_name) else {
        errors.push(Diagnostic::verify(
            format!("candidate.target.program.{program_name}"),
            "declared program in base StepGraph",
            program_name,
            "CallSpan candidate references undeclared program",
        ));
        return;
    };

    if start >= end || end > prog.calls.len() {
        errors.push(Diagnostic::verify(
            format!("candidate.target.span({program_name})"),
            format!("0 <= start < end <= {}", prog.calls.len()),
            format!("{start}..{end}"),
            "CallSpan bounds are invalid",
        ));
        return;
    }

    let span_lane = prog.calls[start].lane;
    let mut external_after = BTreeSet::new();
    for (rel_idx, call) in prog.calls[start..end].iter().enumerate() {
        if call.lane != span_lane {
            errors.push(Diagnostic::verify(
                format!("candidate.target.span({program_name})[{}]", start + rel_idx),
                format!("single uniform lane {span_lane}"),
                format!("lane {}", call.lane),
                "all calls inside a fused CallSpan must reside on the same lane",
            ));
        }
        for &dep in &call.after {
            if dep < start {
                external_after.insert(dep);
            } else if dep >= start + rel_idx {
                errors.push(Diagnostic::verify(
                    format!(
                        "candidate.target.span({program_name})[{}].after",
                        start + rel_idx
                    ),
                    format!("call index < {}", start + rel_idx),
                    dep.to_string(),
                    "CallSpan contains a call with an invalid non-preceding `after` dependency",
                ));
            }
        }
    }

    // Subsequent calls may only depend on the span exit (or calls outside the span),
    // and dependencies on `start..end` remap to the fused call at index `start`.
    let span_removed = end - start - 1;
    let mut remapped_calls = Vec::with_capacity(prog.calls.len() - span_removed);
    for (idx, call) in prog.calls.iter().enumerate() {
        if idx < start {
            remapped_calls.push(call.clone());
        } else if idx == start {
            remapped_calls.push(CallDecl {
                op: op_name.to_owned(),
                args: args.clone(),
                lane: span_lane,
                after: external_after.iter().copied().collect(),
            });
        } else if idx >= end {
            let mut updated = call.clone();
            let mut new_after = BTreeSet::new();
            for &dep in &call.after {
                if dep < start {
                    new_after.insert(dep);
                } else if dep < end {
                    new_after.insert(start);
                } else {
                    new_after.insert(dep - span_removed);
                }
            }
            updated.after = new_after.into_iter().collect();
            remapped_calls.push(updated);
        }
    }
    prog.calls = remapped_calls;

    graph.ops.insert(
        op_name.to_owned(),
        OpDecl {
            params: params.to_vec(),
            implementation: implementation.clone(),
        },
    );
}

/// Removes ops, modules, and workspace buffers that existed in `base` and became
/// completely unreferenced after candidate replacement.
fn prune_orphans(graph: &mut StepGraph, base: &StepGraph, candidate_modules: &BTreeSet<String>) {
    let mut live_ops = BTreeSet::new();
    let mut live_buffers = BTreeSet::new();
    for prog in graph.programs.values() {
        for call in &prog.calls {
            live_ops.insert(call.op.clone());
            for arg in call.args.values() {
                if let CallArg::Buffer { name, .. } = arg {
                    live_buffers.insert(name.clone());
                }
            }
        }
    }
    graph
        .ops
        .retain(|name, _| live_ops.contains(name) || !base.ops.contains_key(name));

    let mut live_modules = BTreeSet::new();
    for op in graph.ops.values() {
        for launch in &op.implementation.launches {
            if let LaunchTarget::Kernel { module, .. } = &launch.target {
                live_modules.insert(module.clone());
            }
        }
    }
    graph.modules.retain(|name, _| {
        live_modules.contains(name)
            || !base.modules.contains_key(name)
            || candidate_modules.contains(name)
    });

    graph.buffers.retain(|name, decl| {
        if matches!(decl.kind, crate::ir::BufferKind::Workspace) && base.buffers.contains_key(name)
        {
            live_buffers.contains(name)
        } else {
            true
        }
    });

    // Prune base vars that became completely unreferenced after splicing.
    let mut live_vars = BTreeSet::new();
    for buf in graph.buffers.values() {
        buf.size_bytes.collect_vars(&mut live_vars);
    }
    for op in graph.ops.values() {
        for scratch in op.implementation.scratch.values() {
            scratch.size_bytes.collect_vars(&mut live_vars);
        }
        for launch in &op.implementation.launches {
            for dim in &launch.grid {
                dim.collect_vars(&mut live_vars);
            }
            launch.shared_mem.collect_vars(&mut live_vars);
            if let Some(ref when) = launch.when {
                live_vars.insert(when.var.clone());
            }
            collect_launch_arg_vars(&launch.args, &mut live_vars);
        }
    }
    for prog in graph.programs.values() {
        if let ProgramKind::Step {
            batch_role: Some(ref role),
            ..
        } = prog.kind
        {
            live_vars.insert(role.tokens_var.clone());
            if let Some(ref sv) = role.seqs_var {
                live_vars.insert(sv.clone());
            }
        }
        for call in &prog.calls {
            for arg in call.args.values() {
                match arg {
                    CallArg::Buffer { byte_offset, .. } => byte_offset.collect_vars(&mut live_vars),
                    CallArg::Scalar(expr) => expr.collect_vars(&mut live_vars),
                    CallArg::State { byte_offset, .. } => byte_offset.collect_vars(&mut live_vars),
                }
            }
        }
    }
    graph
        .vars
        .retain(|name, _| live_vars.contains(name) || !base.vars.contains_key(name));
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
    use crate::builder::StepBuilder;
    use crate::ir::{
        BufferDecl, BufferKind, DType, LaunchArg, LaunchDecl, ModuleKind, OutputRole, ParamAccess,
        ParamKind, ProgramDecl, ProgramKind, ScalarExpr,
    };

    fn sha(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn two_stage_graph() -> StepGraph {
        StepBuilder::new()
            .var("tokens", 64)
            .buffer(
                "x",
                BufferDecl {
                    kind: BufferKind::Input { fill: None },
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                    export: false,
                },
            )
            .buffer(
                "mid",
                BufferDecl {
                    kind: BufferKind::Workspace,
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                    export: false,
                },
            )
            .buffer(
                "y",
                BufferDecl {
                    kind: BufferKind::Output {
                        role: Some(OutputRole::Logits),
                    },
                    dtype: DType::BF16,
                    size_bytes: ScalarExpr::mul_const(ScalarExpr::var("tokens"), 64),
                    export: false,
                },
            )
            .module(
                "orig_mod",
                ModuleDecl {
                    sha256: sha('1'),
                    source: "blobs/orig.cubin".to_owned(),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )
            .op(
                "stage_a",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "in_buf".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "out_buf".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "orig_mod".to_owned(),
                                entry: "stage_a_entry".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("tokens"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [128, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "in_buf".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "out_buf".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .op(
                "stage_b",
                OpDecl {
                    params: vec![
                        OpParam {
                            name: "in_buf".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::In,
                        },
                        OpParam {
                            name: "out_buf".to_owned(),
                            kind: ParamKind::Buffer { dtype: DType::BF16 },
                            access: ParamAccess::Out,
                        },
                    ],
                    implementation: OpImpl {
                        scratch: BTreeMap::new(),
                        launches: vec![LaunchDecl {
                            target: LaunchTarget::Kernel {
                                module: "orig_mod".to_owned(),
                                entry: "stage_b_entry".to_owned(),
                            },
                            grid: [
                                ScalarExpr::var("tokens"),
                                ScalarExpr::constant(1),
                                ScalarExpr::constant(1),
                            ],
                            block: [128, 1, 1],
                            shared_mem: ScalarExpr::constant(0),
                            cluster: None,
                            pdl: false,
                            when: None,
                            args: vec![
                                LaunchArg::Param {
                                    name: "in_buf".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                                LaunchArg::Param {
                                    name: "out_buf".to_owned(),
                                    byte_offset: ScalarExpr::constant(0),
                                },
                            ],
                        }],
                    },
                },
            )
            .program(
                "main_step",
                ProgramDecl {
                    kind: ProgramKind::Step {
                        graph_capture: true,
                        batch_role: None,
                    },
                    calls: vec![
                        CallDecl {
                            op: "stage_a".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "in_buf".to_owned(),
                                    CallArg::Buffer {
                                        name: "x".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "out_buf".to_owned(),
                                    CallArg::Buffer {
                                        name: "mid".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: 0,
                            after: vec![],
                        },
                        CallDecl {
                            op: "stage_b".to_owned(),
                            args: BTreeMap::from([
                                (
                                    "in_buf".to_owned(),
                                    CallArg::Buffer {
                                        name: "mid".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                                (
                                    "out_buf".to_owned(),
                                    CallArg::Buffer {
                                        name: "y".to_owned(),
                                        byte_offset: ScalarExpr::constant(0),
                                    },
                                ),
                            ]),
                            lane: 0,
                            after: vec![],
                        },
                    ],
                },
            )
            .build()
    }

    fn make_op_candidate(op: &str, mod_name: &str, sha_char: char, entry: &str) -> Candidate {
        Candidate {
            target: CandidateTarget::Op(op.to_owned()),
            provenance: CandidateProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_120".to_owned(),
                repro_cmd: "python3 build.py --arch sm_120".to_owned(),
            },
            modules: BTreeMap::from([(
                mod_name.to_owned(),
                ModuleDecl {
                    sha256: sha(sha_char),
                    source: format!("blobs/{mod_name}.cubin"),
                    kind: ModuleKind::Cubin,
                    target_sm: "sm_120".to_owned(),
                },
            )]),
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: mod_name.to_owned(),
                        entry: entry.to_owned(),
                    },
                    grid: [
                        ScalarExpr::var("tokens"),
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                    ],
                    block: [256, 1, 1],
                    shared_mem: ScalarExpr::constant(0),
                    cluster: None,
                    pdl: true,
                    when: None,
                    args: vec![
                        LaunchArg::Param {
                            name: "in_buf".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "out_buf".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ],
                }],
            },
        }
    }

    #[test]
    fn splice_op_replacement_and_when_tiling_verify_cleanly() {
        let base = two_stage_graph();
        assert!(verify(base.clone()).is_ok());

        // Single op replacement
        let fast_a = make_op_candidate("stage_a", "fast_a_mod", '2', "stage_a_fast");
        let replaced = splice_and_verify(&base, &fast_a).unwrap();
        assert!(replaced.graph().modules.contains_key("fast_a_mod"));
        assert!(replaced.graph().modules.contains_key("orig_mod")); // still used by stage_b

        // Multi-tile when dispatch across 1..=16 and 17..=64 on stage_a
        let tile_lo = make_op_candidate("stage_a", "tile_lo_mod", '3', "stage_a_lo");
        let tile_hi = make_op_candidate("stage_a", "tile_hi_mod", '4', "stage_a_hi");
        let tiled = tile_and_verify(
            &base,
            "stage_a",
            "tokens",
            &[(1, 16, tile_lo), (17, 64, tile_hi)],
        )
        .unwrap();
        assert_eq!(
            tiled.graph().ops["stage_a"].implementation.launches.len(),
            2
        );

        // Uncovered gap in tiling is rejected by verifier.
        let bad_lo = make_op_candidate("stage_a", "tile_lo_mod", '3', "stage_a_lo");
        let bad_hi = make_op_candidate("stage_a", "tile_hi_mod", '4', "stage_a_hi");
        assert!(
            tile_and_verify(
                &base,
                "stage_a",
                "tokens",
                &[(1, 16, bad_lo), (20, 64, bad_hi)]
            )
            .is_err()
        );
    }

    #[test]
    fn splice_call_span_fuses_calls_and_prunes_orphaned_ops_modules_and_workspace() {
        let base = two_stage_graph();
        let fused = Candidate {
            target: CandidateTarget::CallSpan {
                program: "main_step".to_owned(),
                start: 0,
                end: 2,
                op_name: "fused_ab".to_owned(),
                params: vec![
                    OpParam {
                        name: "in_buf".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::In,
                    },
                    OpParam {
                        name: "out_buf".to_owned(),
                        kind: ParamKind::Buffer { dtype: DType::BF16 },
                        access: ParamAccess::Out,
                    },
                ],
                args: BTreeMap::from([
                    (
                        "in_buf".to_owned(),
                        CallArg::Buffer {
                            name: "x".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                    (
                        "out_buf".to_owned(),
                        CallArg::Buffer {
                            name: "y".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ),
                ]),
            },
            provenance: CandidateProvenance {
                kind: ProvenanceKind::Mined {
                    upstream: "vendor-lib-1.0".to_owned(),
                    license: "Apache-2.0".to_owned(),
                    evidence_sha256: sha('9'),
                },
                target_sm: "sm_120".to_owned(),
                repro_cmd: "python3 mine.py".to_owned(),
            },
            modules: BTreeMap::from([(
                "fused_mod".to_owned(),
                ModuleDecl {
                    sha256: sha('5'),
                    source: "blobs/fused.cubin".to_owned(),
                    kind: ModuleKind::NvFatbin,
                    target_sm: "sm_120".to_owned(),
                },
            )]),
            implementation: OpImpl {
                scratch: BTreeMap::new(),
                launches: vec![LaunchDecl {
                    target: LaunchTarget::Kernel {
                        module: "fused_mod".to_owned(),
                        entry: "fused_ab_entry".to_owned(),
                    },
                    grid: [
                        ScalarExpr::var("tokens"),
                        ScalarExpr::constant(1),
                        ScalarExpr::constant(1),
                    ],
                    block: [256, 1, 1],
                    shared_mem: ScalarExpr::constant(0),
                    cluster: None,
                    pdl: true,
                    when: None,
                    args: vec![
                        LaunchArg::Param {
                            name: "in_buf".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "out_buf".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ],
                }],
            },
        };

        let verified = splice_and_verify(&base, &fused).unwrap();
        let g = verified.graph();
        assert_eq!(g.programs["main_step"].calls.len(), 1);
        assert_eq!(g.programs["main_step"].calls[0].op, "fused_ab");
        // Replaced ops, unused intermediate workspace `mid`, and `orig_mod` were cleanly pruned.
        assert!(!g.ops.contains_key("stage_a"));
        assert!(!g.ops.contains_key("stage_b"));
        assert!(!g.modules.contains_key("orig_mod"));
        assert!(!g.buffers.contains_key("mid"));
    }

    #[test]
    fn tile_and_verify_supports_multi_launch_candidates_and_rejects_mismatched_target_sm() {
        let base = two_stage_graph();

        // Build a 2-launch candidate for the lower shape tile (e.g., split-K + combine).
        let mut multi_lo = make_op_candidate("stage_a", "tile_lo_mod", '3', "stage_a_part1");
        let mut second_launch = multi_lo.implementation.launches[0].clone();
        second_launch.target = LaunchTarget::Kernel {
            module: "tile_lo_mod".to_owned(),
            entry: "stage_a_combine".to_owned(),
        };
        multi_lo.implementation.launches.push(second_launch);

        let single_hi = make_op_candidate("stage_a", "tile_hi_mod", '4', "stage_a_hi");
        let tiled = tile_and_verify(
            &base,
            "stage_a",
            "tokens",
            &[(1, 16, multi_lo), (17, 64, single_hi)],
        )
        .unwrap();
        assert_eq!(
            tiled.graph().ops["stage_a"].implementation.launches.len(),
            3
        );

        // Duplicate tile interval across two separate tiles must still be rejected.
        let dup_a = make_op_candidate("stage_a", "tile_a", '5', "a");
        let dup_b = make_op_candidate("stage_a", "tile_b", '6', "b");
        assert!(
            tile_and_verify(
                &base,
                "stage_a",
                "tokens",
                &[(1, 64, dup_a), (1, 64, dup_b)]
            )
            .is_err()
        );

        // Candidate targeting wrong op_name in tile_op_when must be rejected.
        let wrong_op = make_op_candidate("stage_b", "tile_x", '7', "x");
        assert!(tile_and_verify(&base, "stage_a", "tokens", &[(1, 64, wrong_op)]).is_err());

        // Deploying an sm_100a module inside an sm_120 candidate must be rejected.
        let mut bad_sm = make_op_candidate("stage_a", "bad_sm_mod", '8', "bad_kernel");
        bad_sm.modules.get_mut("bad_sm_mod").unwrap().target_sm = "sm_100a".to_owned();
        let err = splice_and_verify(&base, &bad_sm).unwrap_err().to_string();
        assert!(err.contains("target_sm does not match provenance target_sm"));

        // CallSpan must reject colliding op_name still referenced elsewhere.
        let colliding = Candidate {
            target: CandidateTarget::CallSpan {
                program: "main_step".to_owned(),
                start: 0,
                end: 1,
                op_name: "stage_b".to_owned(),
                params: base.ops["stage_a"].params.clone(),
                args: base.programs["main_step"].calls[0].args.clone(),
            },
            provenance: CandidateProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_120".to_owned(),
                repro_cmd: "build".to_owned(),
            },
            modules: BTreeMap::new(),
            implementation: base.ops["stage_a"].implementation.clone(),
        };
        let col_err = splice_candidate(&base, &colliding).unwrap_err().to_string();
        assert!(col_err.contains("collides with an existing op"));

        // Empty-launch tile candidate must be rejected explicitly by tile_op_when.
        let mut empty_tile = make_op_candidate("stage_a", "empty_mod", '9', "unused");
        empty_tile.implementation.launches.clear();
        let empty_err = tile_op_when(&base, "stage_a", "tokens", &[(1, 64, empty_tile)])
            .unwrap_err()
            .to_string();
        assert!(empty_err.contains("must contain at least one launch"));
    }

    #[test]
    fn splice_rejects_cross_sm_candidate_reuses_dead_module_name_and_namespaces_tile_scratch() {
        let base = two_stage_graph();

        // 1. Candidate whose provenance AND module are both `sm_100a` must be rejected
        //    when spliced into an `sm_120` base graph with surviving `sm_120` modules.
        let mut sm100_cand = make_op_candidate("stage_a", "sm100_mod", 'a', "fast_b200");
        sm100_cand.provenance.target_sm = "sm_100a".to_owned();
        sm100_cand.modules.get_mut("sm100_mod").unwrap().target_sm = "sm_100a".to_owned();
        let sm_err = splice_and_verify(&base, &sm100_cand)
            .unwrap_err()
            .to_string();
        assert!(sm_err.contains("incompatible with surviving base graph modules"));

        // 2. Reusing a module name that is ONLY referenced by the replaced op succeeds,
        //    while colliding with a module still used by another op fails.
        let mut base_two_mods = base.clone();
        base_two_mods.modules.insert(
            "only_a_mod".to_owned(),
            ModuleDecl {
                sha256: sha('7'),
                source: "blobs/only_a.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            },
        );
        base_two_mods
            .ops
            .get_mut("stage_a")
            .unwrap()
            .implementation
            .launches[0]
            .target = LaunchTarget::Kernel {
            module: "only_a_mod".to_owned(),
            entry: "old_a".to_owned(),
        };
        let reuse_dead = make_op_candidate("stage_a", "only_a_mod", '8', "new_a");
        let replaced = splice_and_verify(&base_two_mods, &reuse_dead).unwrap();
        assert_eq!(replaced.graph().modules["only_a_mod"].sha256, sha('8'));

        let collide_live = make_op_candidate("stage_a", "orig_mod", '8', "bad_a");
        let col_err = splice_candidate(&base_two_mods, &collide_live)
            .unwrap_err()
            .to_string();
        assert!(col_err.contains("collides with a different module still used in base graph"));

        // 3. Independent tiles declaring the same scratch name `tmp` with different sizes
        //    compose cleanly via automatic scratch namespacing.
        let mut t_lo = make_op_candidate("stage_a", "t_lo_mod", 'b', "lo_k");
        t_lo.implementation.scratch.insert(
            "tmp".to_owned(),
            crate::ir::ScratchDecl {
                dtype: DType::BF16,
                size_bytes: ScalarExpr::constant(128),
            },
        );
        t_lo.implementation.launches[0]
            .args
            .push(LaunchArg::Scratch {
                name: "tmp".to_owned(),
                byte_offset: ScalarExpr::constant(0),
            });

        let mut t_hi = make_op_candidate("stage_a", "t_hi_mod", 'c', "hi_k");
        t_hi.implementation.scratch.insert(
            "tmp".to_owned(),
            crate::ir::ScratchDecl {
                dtype: DType::F32,
                size_bytes: ScalarExpr::constant(512),
            },
        );
        t_hi.implementation.launches[0]
            .args
            .push(LaunchArg::Scratch {
                name: "tmp".to_owned(),
                byte_offset: ScalarExpr::constant(0),
            });

        let tiled =
            tile_and_verify(&base, "stage_a", "tokens", &[(1, 16, t_lo), (17, 64, t_hi)]).unwrap();
        assert_eq!(tiled.graph().ops["stage_a"].implementation.scratch.len(), 2);
    }
}
