//! Self-contained operator replacement patch (`OpPatch`), provenance validation, module
//! remapping, and orphan pruning on typed-ID [`StepGraph`] arenas.

use std::collections::{BTreeMap, BTreeSet};

use makos_step::{
    BufferKind, Diagnostic, LaunchAction, LaunchSpec, LocalTempDecl, ModuleDecl, ModuleId, OpId,
    StepGraph, VerifyErrors, is_valid_sha256, is_valid_target_sm, target_sms_compatible,
};
use serde::{Deserialize, Serialize};

/// Provenance metadata recording how a replacement kernel artifact was produced.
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

/// Reproducibility metadata attached to an [`OpPatch`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PatchProvenance {
    pub kind: ProvenanceKind,
    pub target_sm: String,
    pub repro_cmd: String,
}

/// Self-contained operator implementation replacement package.
///
/// Any [`ModuleId`] referenced inside `launches` indexes `self.modules` directly; splicing into
/// a target [`StepGraph`] automatically merges/deduplicates modules and remaps `ModuleId`s.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpPatch {
    pub provenance: PatchProvenance,
    pub modules: Vec<ModuleDecl>,
    #[serde(default)]
    pub locals: Vec<LocalTempDecl>,
    pub launches: Vec<LaunchSpec>,
}

/// Standalone target-bound [`OpPatch`] artifact (for example, `candidate.json` passed to CLI
/// verification, sandboxing, diffing, or in-situ benchmarking).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpCandidate {
    pub op: String,
    #[serde(flatten)]
    pub patch: OpPatch,
}

/// Extracts an existing op's current implementation and referenced modules from `base` into a
/// self-contained [`OpPatch`] (for example, as a baseline fallback tile in `TileOp`).
#[must_use]
pub fn baseline_patch_for_op(base: &StepGraph, op_name: &str) -> Option<OpPatch> {
    let op_id = base.op_id(op_name)?;
    let op = base.op(op_id)?;

    let mut old_to_new: BTreeMap<ModuleId, ModuleId> = BTreeMap::new();
    let mut modules: Vec<ModuleDecl> = Vec::new();
    let mut first_sm: Option<String> = None;

    for spec in &op.launches {
        if let LaunchAction::Kernel { module, .. } = &spec.action
            && !old_to_new.contains_key(module)
        {
            let m = base.module(*module)?;
            if first_sm.is_none() {
                first_sm = Some(m.target_sm.clone());
            }
            let new_id = ModuleId(u32::try_from(modules.len()).unwrap_or(u32::MAX));
            old_to_new.insert(*module, new_id);
            modules.push(m.clone());
        }
    }

    let launches = op
        .launches
        .iter()
        .map(|spec| remap_launch_spec(spec, &old_to_new))
        .collect();

    let target_sm = first_sm
        .or_else(|| base.modules.first().map(|m| m.target_sm.clone()))
        .unwrap_or_else(|| "sm_120".to_owned());

    Some(OpPatch {
        provenance: PatchProvenance {
            kind: ProvenanceKind::Authored,
            target_sm,
            repro_cmd: format!("baseline:{op_name}"),
        },
        modules,
        locals: op.locals.clone(),
        launches,
    })
}

pub(crate) fn validate_patch_provenance(subject: &str, patch: &OpPatch, errors: &mut VerifyErrors) {
    let prov = &patch.provenance;
    if !is_valid_target_sm(&prov.target_sm) {
        errors.push(Diagnostic::verify(
            format!("{subject}.provenance.target_sm"),
            "valid NVIDIA target_sm tag",
            &prov.target_sm,
            "invalid OpPatch provenance target_sm",
        ));
    }
    if prov.repro_cmd.trim().is_empty() {
        errors.push(Diagnostic::verify(
            format!("{subject}.provenance.repro_cmd"),
            "non-empty reproduction command",
            "empty string",
            "OpPatch provenance repro_cmd must not be empty",
        ));
    }
    if let ProvenanceKind::Mined {
        upstream,
        license,
        evidence_sha256,
    } = &prov.kind
    {
        if upstream.trim().is_empty() {
            errors.push(Diagnostic::verify(
                format!("{subject}.provenance.upstream"),
                "non-empty upstream name",
                "empty string",
                "Mined provenance must specify upstream library",
            ));
        }
        if license.trim().is_empty() {
            errors.push(Diagnostic::verify(
                format!("{subject}.provenance.license"),
                "non-empty license identifier",
                "empty string",
                "Mined provenance must specify license",
            ));
        }
        if !is_valid_sha256(evidence_sha256) {
            errors.push(Diagnostic::verify(
                format!("{subject}.provenance.evidence_sha256"),
                "64 lowercase hex characters",
                evidence_sha256,
                "invalid Mined provenance evidence_sha256",
            ));
        }
    }

    for (idx, m) in patch.modules.iter().enumerate() {
        if !is_valid_sha256(&m.sha256) {
            errors.push(Diagnostic::verify(
                format!("{subject}.modules[{idx}].sha256"),
                "64 lowercase hex characters",
                &m.sha256,
                "invalid module SHA-256 digest in OpPatch",
            ));
        }
        if !is_valid_target_sm(&m.target_sm) {
            errors.push(Diagnostic::verify(
                format!("{subject}.modules[{idx}].target_sm"),
                "valid NVIDIA target_sm tag",
                &m.target_sm,
                "invalid module target_sm in OpPatch",
            ));
        } else if is_valid_target_sm(&prov.target_sm)
            && !target_sms_compatible([prov.target_sm.as_str(), m.target_sm.as_str()])
        {
            errors.push(Diagnostic::verify(
                format!("{subject}.modules[{idx}].target_sm"),
                format!("compatible with provenance target_sm `{}`", prov.target_sm),
                &m.target_sm,
                "OpPatch module target_sm conflicts with provenance target_sm",
            ));
        }
    }
}

/// Merges `patch_modules` into `graph.modules`, returning a mapping from patch-local `ModuleId`
/// to target graph `ModuleId`. Reuses existing identical module entries by name and rejects
/// conflicting redefinitions of surviving modules.
pub(crate) fn merge_patch_modules(
    subject: &str,
    graph: &mut StepGraph,
    patch_modules: &[ModuleDecl],
    errors: &mut VerifyErrors,
) -> BTreeMap<ModuleId, ModuleId> {
    let mut map = BTreeMap::new();
    for (idx, decl) in (0u32..).zip(patch_modules) {
        let local_id = ModuleId(idx);
        if let Some(existing_id) = graph.module_id(&decl.name) {
            let existing = &graph.modules[existing_id.index()];
            if existing == decl {
                map.insert(local_id, existing_id);
            } else {
                // Allow replacing a module entry if identical name is overwritten only when
                // unused elsewhere; for safety, allocate under existing slot only if identical
                // or report conflict so surviving ops cannot silently change binaries.
                errors.push(Diagnostic::verify(
                    format!("{subject}.modules.{}", decl.name),
                    format!("consistent ModuleDecl matching `{}`", existing.sha256),
                    &decl.sha256,
                    "OpPatch redefines an existing module name with different content",
                ));
                map.insert(local_id, existing_id);
            }
        } else {
            let new_id = ModuleId(u32::try_from(graph.modules.len()).unwrap_or(u32::MAX));
            graph.modules.push(decl.clone());
            map.insert(local_id, new_id);
        }
    }
    map
}

pub(crate) fn remap_launch_spec(
    spec: &LaunchSpec,
    mod_map: &BTreeMap<ModuleId, ModuleId>,
) -> LaunchSpec {
    let mut out = spec.clone();
    if let LaunchAction::Kernel { module, .. } = &mut out.action
        && let Some(&mapped) = mod_map.get(module)
    {
        *module = mapped;
    }
    out
}

/// Prunes unreferenced ops, modules, and unused workspaces after graph transformations while
/// compacting typed arena IDs (`OpId`, `ModuleId`, `BufId`) consistently across the entire graph.
pub(crate) fn prune_orphans(graph: &mut StepGraph) {
    // 1. Prune ops never called by any program and remap CallDecl.op.
    let mut used_ops = BTreeSet::new();
    for prog in &graph.programs {
        for call in &prog.calls {
            used_ops.insert(call.op);
        }
    }
    if used_ops.len() < graph.ops.len() {
        let mut op_remap: BTreeMap<OpId, OpId> = BTreeMap::new();
        let mut new_ops = Vec::with_capacity(used_ops.len());
        for (idx, op) in (0u32..).zip(std::mem::take(&mut graph.ops)) {
            let old_id = OpId(idx);
            if used_ops.contains(&old_id) {
                let new_id = OpId(u32::try_from(new_ops.len()).unwrap_or(u32::MAX));
                op_remap.insert(old_id, new_id);
                new_ops.push(op);
            }
        }
        graph.ops = new_ops;
        for prog in &mut graph.programs {
            for call in &mut prog.calls {
                if let Some(&mapped) = op_remap.get(&call.op) {
                    call.op = mapped;
                }
            }
        }
    }

    // 2. Prune modules never referenced by any surviving op kernel launch and remap ModuleId.
    let mut used_mods = BTreeSet::new();
    for op in &graph.ops {
        for spec in &op.launches {
            if let LaunchAction::Kernel { module, .. } = &spec.action {
                used_mods.insert(*module);
            }
        }
    }
    if used_mods.len() < graph.modules.len() {
        let mut mod_remap: BTreeMap<ModuleId, ModuleId> = BTreeMap::new();
        let mut new_mods = Vec::with_capacity(used_mods.len());
        for (idx, m) in (0u32..).zip(std::mem::take(&mut graph.modules)) {
            let old_id = ModuleId(idx);
            if used_mods.contains(&old_id) {
                let new_id = ModuleId(u32::try_from(new_mods.len()).unwrap_or(u32::MAX));
                mod_remap.insert(old_id, new_id);
                new_mods.push(m);
            }
        }
        graph.modules = new_mods;
        for op in &mut graph.ops {
            for spec in &mut op.launches {
                if let LaunchAction::Kernel { module, .. } = &mut spec.action
                    && let Some(&mapped) = mod_remap.get(module)
                {
                    *module = mapped;
                }
            }
        }
    }

    // 3. Prune Workspace buffers that became completely unreferenced after fusion and remap BufId.
    let mut used_bufs = BTreeSet::new();
    for prog in &graph.programs {
        for call in &prog.calls {
            for arg in &call.args {
                if let makos_step::CallArg::Buffer { buf, .. } = arg {
                    used_bufs.insert(*buf);
                }
            }
        }
    }
    let has_dead_ws = (0u32..).zip(&graph.buffers).any(|(idx, b)| {
        matches!(b.kind, BufferKind::Workspace) && !used_bufs.contains(&makos_step::BufId(idx))
    });
    if has_dead_ws {
        let mut buf_remap: BTreeMap<makos_step::BufId, makos_step::BufId> = BTreeMap::new();
        let mut new_bufs = Vec::with_capacity(graph.buffers.len());
        for (idx, b) in (0u32..).zip(std::mem::take(&mut graph.buffers)) {
            let old_id = makos_step::BufId(idx);
            if matches!(b.kind, BufferKind::Workspace) && !used_bufs.contains(&old_id) {
                continue;
            }
            let new_id = makos_step::BufId(u32::try_from(new_bufs.len()).unwrap_or(u32::MAX));
            buf_remap.insert(old_id, new_id);
            new_bufs.push(b);
        }
        graph.buffers = new_bufs;
        for prog in &mut graph.programs {
            for call in &mut prog.calls {
                for arg in &mut call.args {
                    if let makos_step::CallArg::Buffer { buf, .. } = arg
                        && let Some(&mapped) = buf_remap.get(buf)
                    {
                        *buf = mapped;
                    }
                }
            }
        }
    }
}
