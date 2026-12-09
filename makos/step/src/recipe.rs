//! Declarative pure-CPU [`StepGraph`] optimization recipe compiler.
//!
//! Composes code-free graph transforms (`replace_op`, `tile_when`, `fuse_pattern`,
//! `parallel_lanes` with automatic minimal `after` derivation, and `set_pdl`) strictly on `Step`
//! programs while statically guaranteeing `swap_graph` compatibility (identical `topology`,
//! `states`, resident `Weight`/`Source`/`Carry` bindings, and `Derive`/`Once` programs).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::candidate::{
    Candidate, CandidateProvenance, CandidateTarget, baseline_candidate_for_op, prune_orphans,
    splice_candidate, tile_op_when,
};
use crate::ir::{
    BufferKind, CallArg, Diagnostic, LaunchTarget, ModuleDecl, OpImpl, OpParam, ParamAccess,
    ProgramDecl, ProgramKind, StepGraph, VerifyErrors,
};
use crate::verify::{VerifiedStepGraph, verify};

/// Declarative source of a [`Candidate`] inside a [`StepRecipe`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CandidateSource {
    /// Inline serialized [`Candidate`] structure.
    Inline(Box<Candidate>),
    /// Path to an external `candidate.json` resolved relative to the recipe file directory.
    File { candidate_path: String },
    /// Reuses the target op's existing implementation from the current base graph (`use_baseline = true`).
    Baseline { use_baseline: bool },
}

/// One inclusive shape tile entry for [`RecipeTransform::TileWhen`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhenTileEntry {
    pub min: u64,
    pub max: u64,
    #[serde(flatten)]
    pub source: CandidateSource,
}

/// Argument binding rule for a fused call produced by [`RecipeTransform::FusePattern`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum PatternArgBinding {
    /// Copies the argument bound to `param` from the matched call at `step_offset` (`0..op_sequence.len()`).
    FromCall { step_offset: usize, param: String },
    /// Supplies an explicit [`CallArg`] directly.
    Literal { arg: CallArg },
}

fn default_true() -> bool {
    true
}

mod usize_key_map {
    use std::collections::BTreeMap;

    use serde::de::{Deserialize, Deserializer, Error as DeError};
    use serde::ser::{Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(
        map: &BTreeMap<usize, u32>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let str_map: BTreeMap<String, u32> =
            map.iter().map(|(&k, &v)| (k.to_string(), v)).collect();
        str_map.serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<usize, u32>, D::Error> {
        let str_map = BTreeMap::<String, u32>::deserialize(deserializer)?;
        let mut out = BTreeMap::new();
        for (k, v) in str_map {
            let idx = k.parse::<usize>().map_err(|err| {
                D::Error::custom(format!(
                    "invalid call index key `{k}` in lane_assignments: {err}"
                ))
            })?;
            out.insert(idx, v);
        }
        Ok(out)
    }
}

/// Specification for fusing contiguous occurrences of `op_sequence` inside `program` into
/// `fused_op` via [`RecipeTransform::FusePattern`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusePatternSpec {
    pub program: String,
    pub op_sequence: Vec<String>,
    pub fused_op: String,
    pub params: Vec<OpParam>,
    pub arg_bindings: BTreeMap<String, PatternArgBinding>,
    pub provenance: CandidateProvenance,
    pub modules: BTreeMap<String, ModuleDecl>,
    pub implementation: OpImpl,
    #[serde(default = "default_true")]
    pub all_occurrences: bool,
}

/// Single composable step-graph optimization transform.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecipeTransform {
    /// Replaces an existing op's implementation via [`splice_candidate`].
    ReplaceOp {
        op: String,
        #[serde(flatten)]
        source: CandidateSource,
    },
    /// Tiles an existing op over disjoint inclusive `when` intervals via [`tile_op_when`].
    TileWhen {
        op: String,
        var: String,
        tiles: Vec<WhenTileEntry>,
    },
    /// Fuses contiguous occurrences of `op_sequence` inside `program` into `fused_op`.
    FusePattern(Box<FusePatternSpec>),
    /// Assigns selected calls in `program` to parallel lanes and optionally derives minimal
    /// transitive-reduced `after` dependencies automatically from resource & scratch hazards.
    ParallelLanes {
        program: String,
        #[serde(with = "usize_key_map")]
        lane_assignments: BTreeMap<usize, u32>,
        #[serde(default = "default_true")]
        auto_derive_after: bool,
    },
    /// Enables or disables Programmatic Dependent Launch (`pdl`) on matching `Step` kernel launches.
    SetPdl {
        #[serde(default)]
        op: Option<String>,
        #[serde(default)]
        launch_index: Option<usize>,
        enable: bool,
    },
}

/// Declarative optimization recipe compiled over a base [`StepGraph`].
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepRecipe {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub transforms: Vec<RecipeTransform>,
}

/// Parses a [`StepRecipe`] from TOML text.
pub fn parse_recipe_toml(raw: &str, subject: &str) -> Result<StepRecipe, Diagnostic> {
    toml::from_str(raw).map_err(|err| {
        Diagnostic::verify(
            subject,
            "valid makos StepRecipe TOML",
            err.to_string(),
            "failed to parse StepRecipe TOML",
        )
    })
}

/// Parses a [`StepRecipe`] from JSON text.
pub fn parse_recipe_json(raw: &str, subject: &str) -> Result<StepRecipe, Diagnostic> {
    serde_json::from_str(raw).map_err(|err| {
        Diagnostic::verify(
            subject,
            "valid makos StepRecipe JSON",
            err.to_string(),
            "failed to parse StepRecipe JSON",
        )
    })
}

/// Loads a [`StepRecipe`] from a `.toml` or `.json` file on disk.
pub fn load_recipe_file(path: &Path) -> Result<StepRecipe, Diagnostic> {
    let raw = fs::read_to_string(path).map_err(|err| {
        Diagnostic::caller_api(
            path.display().to_string(),
            "readable StepRecipe TOML or JSON file",
            err.to_string(),
            "failed to read StepRecipe file",
        )
    })?;
    let subject = path.display().to_string();
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("json") => parse_recipe_json(&raw, &subject),
        _ => parse_recipe_toml(&raw, &subject),
    }
}

/// Compiles `recipe` onto `base`, enforcing strict `swap_graph` compatibility and running
/// single-pass static verification on the resulting graph.
///
/// Relative `candidate_path` references inside `recipe` are resolved against `base_dir`
/// (when `Some`).
pub fn compile_recipe(
    base: &StepGraph,
    recipe: &StepRecipe,
    base_dir: Option<&Path>,
) -> Result<VerifiedStepGraph, VerifyErrors> {
    let mut errors = VerifyErrors::new();
    if recipe.name.trim().is_empty() {
        errors.push(Diagnostic::verify(
            "recipe.name",
            "non-empty recipe name",
            "empty string",
            "StepRecipe name must not be empty",
        ));
    }

    let load_time_ops = collect_load_time_ops(base);
    let mut current = base.clone();

    for (t_idx, transform) in recipe.transforms.iter().enumerate() {
        let subj = format!("recipe.transforms[{t_idx}]");
        match transform {
            RecipeTransform::ReplaceOp { op, source } => {
                if load_time_ops.contains(op) {
                    errors.push(Diagnostic::verify(
                        format!("{subj}.op"),
                        "Step-only op not used in Derive/Once programs",
                        op,
                        "recipe cannot modify an op used by load-time Derive/Once programs (breaks swap_graph)",
                    ));
                    continue;
                }
                match resolve_candidate_source(&current, op, source, base_dir, &subj) {
                    Ok(mut cand) => {
                        cand.target = CandidateTarget::Op(op.clone());
                        match splice_candidate(&current, &cand) {
                            Ok(next) => current = next,
                            Err(errs) => errors.diagnostics.extend(errs.diagnostics),
                        }
                    }
                    Err(diag) => errors.push(diag),
                }
            }
            RecipeTransform::TileWhen { op, var, tiles } => {
                if load_time_ops.contains(op) {
                    errors.push(Diagnostic::verify(
                        format!("{subj}.op"),
                        "Step-only op not used in Derive/Once programs",
                        op,
                        "recipe cannot tile an op used by load-time Derive/Once programs (breaks swap_graph)",
                    ));
                    continue;
                }
                let mut resolved_tiles = Vec::with_capacity(tiles.len());
                let mut tile_failed = false;
                for (i, entry) in tiles.iter().enumerate() {
                    let tile_subj = format!("{subj}.tiles[{i}]");
                    match resolve_candidate_source(
                        &current,
                        op,
                        &entry.source,
                        base_dir,
                        &tile_subj,
                    ) {
                        Ok(mut cand) => {
                            cand.target = CandidateTarget::Op(op.clone());
                            resolved_tiles.push((entry.min, entry.max, cand));
                        }
                        Err(diag) => {
                            errors.push(diag);
                            tile_failed = true;
                        }
                    }
                }
                if !tile_failed {
                    match tile_op_when(&current, op, var, &resolved_tiles) {
                        Ok(next) => current = next,
                        Err(errs) => errors.diagnostics.extend(errs.diagnostics),
                    }
                }
            }
            RecipeTransform::FusePattern(spec) => {
                apply_fuse_pattern(
                    &mut current,
                    &subj,
                    &spec.program,
                    &spec.op_sequence,
                    &spec.fused_op,
                    &spec.params,
                    &spec.arg_bindings,
                    &spec.provenance,
                    &spec.modules,
                    &spec.implementation,
                    spec.all_occurrences,
                    &mut errors,
                );
            }
            RecipeTransform::ParallelLanes {
                program,
                lane_assignments,
                auto_derive_after,
            } => {
                apply_parallel_lanes(
                    &mut current,
                    &subj,
                    program,
                    lane_assignments,
                    *auto_derive_after,
                    &mut errors,
                );
            }
            RecipeTransform::SetPdl {
                op,
                launch_index,
                enable,
            } => {
                apply_set_pdl(
                    &mut current,
                    &subj,
                    op.as_deref(),
                    *launch_index,
                    *enable,
                    &load_time_ops,
                    &mut errors,
                );
            }
        }
    }

    check_swap_graph_preserved(base, &current, &mut errors);

    if !errors.is_empty() {
        return Err(errors);
    }

    verify(current)
}

/// Checks purely on CPU that `candidate` preserves every `swap_graph` invariant relative to `base`:
/// identical `topology`, `states`, resident `Weight`/`Source`/`Carry` buffers, and `Derive`/`Once`
/// programs (including their referenced ops and modules).
pub fn verify_swap_graph_compatible_cpu(
    base: &StepGraph,
    candidate: &StepGraph,
) -> Result<(), VerifyErrors> {
    let mut errors = VerifyErrors::new();
    check_swap_graph_preserved(base, candidate, &mut errors);
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn resolve_candidate_source(
    current: &StepGraph,
    target_op: &str,
    source: &CandidateSource,
    base_dir: Option<&Path>,
    subject: &str,
) -> Result<Candidate, Diagnostic> {
    match source {
        CandidateSource::Inline(cand) => Ok((**cand).clone()),
        CandidateSource::Baseline { use_baseline } => {
            if !*use_baseline {
                return Err(Diagnostic::verify(
                    format!("{subject}.use_baseline"),
                    "true",
                    "false",
                    "Baseline tile source requires `use_baseline = true`",
                ));
            }
            baseline_candidate_for_op(current, target_op).map_err(|mut errs| {
                errs.diagnostics.pop().unwrap_or_else(|| {
                    Diagnostic::verify(
                        subject,
                        "declared op in base graph",
                        target_op,
                        "failed to extract baseline candidate",
                    )
                })
            })
        }
        CandidateSource::File { candidate_path } => {
            let p = Path::new(candidate_path);
            let full = if p.is_absolute() {
                p.to_path_buf()
            } else if let Some(dir) = base_dir {
                dir.join(p)
            } else {
                p.to_path_buf()
            };
            let raw = fs::read_to_string(&full).map_err(|err| {
                Diagnostic::caller_api(
                    format!("{subject}.candidate_path"),
                    format!("readable Candidate JSON at `{}`", full.display()),
                    err.to_string(),
                    "failed to read candidate_path referenced by StepRecipe",
                )
            })?;
            serde_json::from_str::<Candidate>(&raw).map_err(|err| {
                Diagnostic::verify(
                    format!("{subject}.candidate_path"),
                    format!("valid Candidate JSON at `{}`", full.display()),
                    err.to_string(),
                    "failed to deserialize Candidate JSON referenced by StepRecipe",
                )
            })
        }
    }
}

fn collect_load_time_ops(graph: &StepGraph) -> BTreeSet<String> {
    let mut ops = BTreeSet::new();
    for prog in graph.programs.values() {
        if matches!(prog.kind, ProgramKind::Derive | ProgramKind::Once) {
            for call in &prog.calls {
                ops.insert(call.op.clone());
            }
        }
    }
    ops
}

#[allow(clippy::too_many_arguments)]
fn apply_fuse_pattern(
    graph: &mut StepGraph,
    subj: &str,
    program: &str,
    op_sequence: &[String],
    fused_op: &str,
    params: &[OpParam],
    arg_bindings: &BTreeMap<String, PatternArgBinding>,
    provenance: &CandidateProvenance,
    modules: &BTreeMap<String, ModuleDecl>,
    implementation: &OpImpl,
    all_occurrences: bool,
    errors: &mut VerifyErrors,
) {
    if op_sequence.len() < 2 {
        errors.push(Diagnostic::verify(
            format!("{subj}.op_sequence"),
            "at least 2 ops to fuse",
            format!("{} op(s)", op_sequence.len()),
            "fuse_pattern requires at least two consecutive ops",
        ));
        return;
    }
    let Some(prog) = graph.programs.get(program) else {
        errors.push(Diagnostic::verify(
            format!("{subj}.program"),
            "declared Step program",
            program,
            "fuse_pattern targets an undeclared program",
        ));
        return;
    };
    if !matches!(prog.kind, ProgramKind::Step { .. }) {
        errors.push(Diagnostic::verify(
            format!("{subj}.program"),
            "ProgramKind::Step",
            format!("{:?}", prog.kind),
            "fuse_pattern can only target ProgramKind::Step programs (swap_graph invariant)",
        ));
        return;
    }

    // Find non-overlapping contiguous occurrences of `op_sequence`.
    let pat_len = op_sequence.len();
    let mut matches: Vec<usize> = Vec::new();
    let mut idx = 0usize;
    while idx + pat_len <= prog.calls.len() {
        let matched = (0..pat_len).all(|k| prog.calls[idx + k].op == op_sequence[k]);
        if matched {
            matches.push(idx);
            if !all_occurrences {
                break;
            }
            idx += pat_len;
        } else {
            idx += 1;
        }
    }

    if matches.is_empty() {
        errors.push(Diagnostic::verify(
            format!("{subj}.op_sequence"),
            format!("at least 1 occurrence of {op_sequence:?} in `{program}`"),
            "0 occurrences",
            "fuse_pattern did not match any contiguous call span",
        ));
        return;
    }

    // Snapshot pre-fusion graph so orphan pruning after ALL occurrences removes every dead
    // intermediate workspace, unfused op, module, and var cleanly across multi-layer models.
    let pre_fusion_base = graph.clone();
    let new_mod_names: BTreeSet<String> = modules.keys().cloned().collect();

    // Check if an identical `fused_op` already exists (e.g., fused in an earlier Step program).
    let pre_existing_identical = graph.ops.get(fused_op).is_some_and(|existing| {
        existing.params == params
            && existing.implementation == *implementation
            && modules
                .iter()
                .all(|(k, v)| graph.modules.get(k).is_none_or(|em| em == v))
    });

    // Splice in reverse index order so earlier call indices remain stable across multiple matches.
    for (occ_num, start) in matches.into_iter().rev().enumerate() {
        let end = start + pat_len;
        let Some(cur_prog) = graph.programs.get(program) else {
            break;
        };
        let mut resolved_args: BTreeMap<String, CallArg> = BTreeMap::new();
        let mut binding_ok = true;
        for (param_name, rule) in arg_bindings {
            match rule {
                PatternArgBinding::FromCall { step_offset, param } => {
                    if *step_offset >= pat_len {
                        errors.push(Diagnostic::verify(
                            format!("{subj}.arg_bindings.{param_name}"),
                            format!("step_offset < {pat_len}"),
                            step_offset.to_string(),
                            "fuse_pattern step_offset out of range",
                        ));
                        binding_ok = false;
                        continue;
                    }
                    let call = &cur_prog.calls[start + step_offset];
                    match call.args.get(param) {
                        Some(arg) => {
                            resolved_args.insert(param_name.clone(), arg.clone());
                        }
                        None => {
                            errors.push(Diagnostic::verify(
                                format!("{subj}.arg_bindings.{param_name}"),
                                format!("param `{param}` on matched call[{}]", start + step_offset),
                                "missing",
                                "fuse_pattern arg binding references missing parameter on matched call",
                            ));
                            binding_ok = false;
                        }
                    }
                }
                PatternArgBinding::Literal { arg } => {
                    resolved_args.insert(param_name.clone(), arg.clone());
                }
            }
        }
        if !binding_ok {
            return;
        }

        let cand = Candidate {
            target: CandidateTarget::CallSpan {
                program: program.to_owned(),
                start,
                end,
                op_name: fused_op.to_owned(),
                params: params.to_vec(),
                args: resolved_args,
            },
            provenance: provenance.clone(),
            modules: modules.clone(),
            implementation: implementation.clone(),
        };

        // Allow repeated occurrences (or cross-program reuse) to share the identical `fused_op`.
        if (occ_num > 0 || pre_existing_identical) && graph.ops.contains_key(fused_op) {
            if let Err(errs) =
                splice_repeated_fused_span(graph, program, start, end, fused_op, &cand.target)
            {
                errors.diagnostics.extend(errs.diagnostics);
                return;
            }
        } else {
            match splice_candidate(graph, &cand) {
                Ok(next) => *graph = next,
                Err(errs) => {
                    errors.diagnostics.extend(errs.diagnostics);
                    return;
                }
            }
        }
    }

    // Re-run orphan pruning after ALL occurrences have been spliced so intermediate workspaces
    // and unfused ops/modules from earlier occurrences (occ_num > 0) are pruned cleanly.
    prune_orphans(graph, &pre_fusion_base, &new_mod_names);
}

fn splice_repeated_fused_span(
    graph: &mut StepGraph,
    program_name: &str,
    start: usize,
    end: usize,
    fused_op: &str,
    target: &CandidateTarget,
) -> Result<(), VerifyErrors> {
    let CandidateTarget::CallSpan { args, .. } = target else {
        return Ok(());
    };
    let Some(prog) = graph.programs.get_mut(program_name) else {
        return Ok(());
    };
    let span_lane = prog.calls[start].lane;
    let mut external_after = BTreeSet::new();
    for (rel, call) in prog.calls[start..end].iter().enumerate() {
        if call.lane != span_lane {
            return Err(VerifyErrors::from(Diagnostic::verify(
                format!("fuse_pattern.{program_name}[{}]", start + rel),
                format!("uniform lane {span_lane}"),
                format!("lane {}", call.lane),
                "all calls inside a fused span must reside on the same lane",
            )));
        }
        for &dep in &call.after {
            if dep < start {
                external_after.insert(dep);
            }
        }
    }
    let removed = end - start - 1;
    let mut remapped = Vec::with_capacity(prog.calls.len() - removed);
    for (idx, call) in prog.calls.iter().enumerate() {
        if idx < start {
            remapped.push(call.clone());
        } else if idx == start {
            remapped.push(crate::ir::CallDecl {
                op: fused_op.to_owned(),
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
                    new_after.insert(dep - removed);
                }
            }
            updated.after = new_after.into_iter().collect();
            remapped.push(updated);
        }
    }
    prog.calls = remapped;
    Ok(())
}

fn apply_parallel_lanes(
    graph: &mut StepGraph,
    subj: &str,
    program: &str,
    lane_assignments: &BTreeMap<usize, u32>,
    auto_derive_after: bool,
    errors: &mut VerifyErrors,
) {
    let Some(prog_ref) = graph.programs.get(program) else {
        errors.push(Diagnostic::verify(
            format!("{subj}.program"),
            "declared Step program",
            program,
            "parallel_lanes targets an undeclared program",
        ));
        return;
    };
    if !matches!(prog_ref.kind, ProgramKind::Step { .. }) {
        errors.push(Diagnostic::verify(
            format!("{subj}.program"),
            "ProgramKind::Step",
            format!("{:?}", prog_ref.kind),
            "parallel_lanes can only target ProgramKind::Step programs (swap_graph invariant)",
        ));
        return;
    }

    let num_calls = prog_ref.calls.len();
    let mut had_error = false;
    for (&call_idx, &lane) in lane_assignments {
        if call_idx >= num_calls {
            errors.push(Diagnostic::verify(
                format!("{subj}.lane_assignments[{call_idx}]"),
                format!("call index < {num_calls}"),
                call_idx.to_string(),
                "parallel_lanes call index out of bounds",
            ));
            had_error = true;
            continue;
        }
        if lane != 0 {
            let call = &prog_ref.calls[call_idx];
            if call_requires_lane_zero(graph, call) {
                errors.push(Diagnostic::verify(
                    format!("{subj}.lane_assignments[{call_idx}]"),
                    "lane 0 (collective or Peer buffer call)",
                    format!("lane {lane}"),
                    "collectives and Peer buffer accesses must remain on lane 0",
                ));
                had_error = true;
            }
        }
    }
    if had_error {
        return;
    }

    let mut updated_prog = prog_ref.clone();
    for (&call_idx, &lane) in lane_assignments {
        updated_prog.calls[call_idx].lane = lane;
    }

    if auto_derive_after {
        derive_minimal_after_edges(graph, &mut updated_prog);
    }

    graph.programs.insert(program.to_owned(), updated_prog);
}

fn call_requires_lane_zero(graph: &StepGraph, call: &crate::ir::CallDecl) -> bool {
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

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum ResourceKey {
    Buffer(String),
    State(String),
}

fn derive_minimal_after_edges(graph: &StepGraph, prog: &mut ProgramDecl) {
    let n = prog.calls.len();
    let mut call_res: Vec<Vec<(ResourceKey, ParamAccess)>> = Vec::with_capacity(n);
    for call in &prog.calls {
        let mut list = Vec::new();
        if let Some(op_decl) = graph.ops.get(&call.op) {
            for param in &op_decl.params {
                if let Some(arg) = call.args.get(&param.name) {
                    match arg {
                        CallArg::Buffer { name, .. } => {
                            list.push((ResourceKey::Buffer(name.clone()), param.access));
                        }
                        CallArg::State { name, .. } => {
                            list.push((ResourceKey::State(name.clone()), param.access));
                        }
                        CallArg::Scalar(_) => {}
                    }
                }
            }
        }
        call_res.push(list);
    }

    let mut clocks: Vec<BTreeMap<u32, usize>> = Vec::with_capacity(n);
    let mut last_on_lane: BTreeMap<u32, usize> = BTreeMap::new();

    for j in 0..n {
        let lane_j = prog.calls[j].lane;
        let mut vc: BTreeMap<u32, usize> = BTreeMap::new();
        if let Some(&prev) = last_on_lane.get(&lane_j) {
            merge_vc(&mut vc, &clocks[prev]);
        }

        // Preserve any valid user-supplied `after` edges that are still cross-lane and non-redundant,
        // alongside all auto-derived resource and op-scratch hazard predecessors.
        let mut explicit_after: Vec<usize> = Vec::new();
        let mut candidates_set: BTreeSet<usize> = BTreeSet::new();
        for &dep in &prog.calls[j].after {
            if dep < j {
                candidates_set.insert(dep);
            }
        }

        for i in 0..j {
            let mut conflicts = false;
            for (ra, acc_a) in &call_res[i] {
                for (rb, acc_b) in &call_res[j] {
                    if ra == rb && (acc_a.is_write() || acc_b.is_write()) {
                        conflicts = true;
                        break;
                    }
                }
                if conflicts {
                    break;
                }
            }
            if !conflicts
                && prog.calls[i].op == prog.calls[j].op
                && graph
                    .ops
                    .get(&prog.calls[i].op)
                    .is_some_and(|op| !op.implementation.scratch.is_empty())
            {
                conflicts = true;
            }
            if conflicts {
                candidates_set.insert(i);
            }
        }

        // Iterate conflicting/explicit predecessors from nearest (`j-1`) down to `0` so closer edges
        // transitively subsume older edges on the same chain (transitive reduction!).
        for i in candidates_set.into_iter().rev() {
            let lane_i = prog.calls[i].lane;
            let already_ordered = vc.get(&lane_i).copied().unwrap_or(0) > i;
            if !already_ordered {
                explicit_after.push(i);
                merge_vc(&mut vc, &clocks[i]);
            }
        }

        explicit_after.sort_unstable();
        explicit_after.dedup();
        prog.calls[j].after = explicit_after;

        vc.insert(lane_j, j + 1);
        clocks.push(vc);
        last_on_lane.insert(lane_j, j);
    }
}

fn merge_vc(dst: &mut BTreeMap<u32, usize>, src: &BTreeMap<u32, usize>) {
    for (&lane, &ts) in src {
        dst.entry(lane)
            .and_modify(|cur| {
                if ts > *cur {
                    *cur = ts;
                }
            })
            .or_insert(ts);
    }
}

fn apply_set_pdl(
    graph: &mut StepGraph,
    subj: &str,
    op_filter: Option<&str>,
    launch_index: Option<usize>,
    enable: bool,
    load_time_ops: &BTreeSet<String>,
    errors: &mut VerifyErrors,
) {
    match op_filter {
        Some(op_name) => {
            if load_time_ops.contains(op_name) {
                errors.push(Diagnostic::verify(
                    format!("{subj}.op"),
                    "Step-only op not used in Derive/Once programs",
                    op_name,
                    "set_pdl cannot modify an op used by Derive/Once programs (breaks swap_graph)",
                ));
                return;
            }
            let Some(op_decl) = graph.ops.get_mut(op_name) else {
                errors.push(Diagnostic::verify(
                    format!("{subj}.op"),
                    "declared op in StepGraph",
                    op_name,
                    "set_pdl targets an undeclared op",
                ));
                return;
            };
            if let Some(l_idx) = launch_index {
                let Some(launch) = op_decl.implementation.launches.get_mut(l_idx) else {
                    errors.push(Diagnostic::verify(
                        format!("{subj}.launch_index"),
                        format!("< {}", op_decl.implementation.launches.len()),
                        l_idx.to_string(),
                        "set_pdl launch_index out of bounds",
                    ));
                    return;
                };
                if matches!(launch.target, LaunchTarget::Kernel { .. }) {
                    launch.pdl = enable;
                } else {
                    errors.push(Diagnostic::verify(
                        format!("{subj}.launch_index"),
                        "LaunchTarget::Kernel",
                        format!("{:?}", launch.target),
                        "set_pdl cannot be applied to Extern launches",
                    ));
                }
            } else {
                for launch in &mut op_decl.implementation.launches {
                    if matches!(launch.target, LaunchTarget::Kernel { .. }) {
                        launch.pdl = enable;
                    }
                }
            }
        }
        None => {
            for (op_name, op_decl) in &mut graph.ops {
                if load_time_ops.contains(op_name) {
                    continue;
                }
                for (l_idx, launch) in op_decl.implementation.launches.iter_mut().enumerate() {
                    if launch_index.is_some_and(|want| want != l_idx) {
                        continue;
                    }
                    if matches!(launch.target, LaunchTarget::Kernel { .. }) {
                        launch.pdl = enable;
                    }
                }
            }
        }
    }
}

fn check_swap_graph_preserved(base: &StepGraph, next: &StepGraph, errors: &mut VerifyErrors) {
    if base.topology != next.topology {
        errors.push(Diagnostic::verify(
            "recipe.swap_graph.topology",
            format!("{:?}", base.topology),
            format!("{:?}", next.topology),
            "recipe altered topology groups (breaks swap_graph compatibility)",
        ));
    }
    if base.states != next.states {
        errors.push(Diagnostic::verify(
            "recipe.swap_graph.states",
            "identical StateDecl layout",
            "modified states",
            "recipe altered persistent state declarations (breaks swap_graph compatibility)",
        ));
    }

    // Resident Weight / Source / Carry buffers must remain identical.
    for (name, base_buf) in &base.buffers {
        if matches!(
            base_buf.kind,
            BufferKind::Weight { .. } | BufferKind::Source { .. } | BufferKind::Carry
        ) {
            match next.buffers.get(name) {
                Some(next_buf) if next_buf == base_buf => {}
                Some(_) => errors.push(Diagnostic::verify(
                    format!("recipe.swap_graph.buffers.{name}"),
                    "unchanged resident Weight/Source/Carry declaration",
                    "modified buffer declaration",
                    "recipe modified a resident buffer (breaks swap_graph compatibility)",
                )),
                None => errors.push(Diagnostic::verify(
                    format!("recipe.swap_graph.buffers.{name}"),
                    "present resident Weight/Source/Carry buffer",
                    "removed",
                    "recipe removed a resident buffer (breaks swap_graph compatibility)",
                )),
            }
        }
    }
    for (name, next_buf) in &next.buffers {
        if matches!(
            next_buf.kind,
            BufferKind::Weight { .. } | BufferKind::Source { .. } | BufferKind::Carry
        ) && !base.buffers.contains_key(name)
        {
            errors.push(Diagnostic::verify(
                format!("recipe.swap_graph.buffers.{name}"),
                "no newly introduced resident Weight/Source/Carry buffers",
                name,
                "recipe introduced a new resident buffer (breaks swap_graph compatibility)",
            ));
        }
    }

    // Derive and Once programs (plus all ops and modules they invoke) must remain identical.
    for (pname, base_prog) in &base.programs {
        if !matches!(base_prog.kind, ProgramKind::Derive | ProgramKind::Once) {
            continue;
        }
        match next.programs.get(pname) {
            Some(next_prog) if next_prog == base_prog => {
                for call in &base_prog.calls {
                    if base.ops.get(&call.op) != next.ops.get(&call.op) {
                        errors.push(Diagnostic::verify(
                            format!("recipe.swap_graph.ops.{}", call.op),
                            "unchanged Derive/Once op implementation",
                            "modified",
                            "recipe modified an op used by Derive/Once (breaks swap_graph compatibility)",
                        ));
                    }
                    if let Some(op_decl) = base.ops.get(&call.op) {
                        for launch in &op_decl.implementation.launches {
                            if let LaunchTarget::Kernel { module, .. } = &launch.target
                                && base.modules.get(module) != next.modules.get(module)
                            {
                                errors.push(Diagnostic::verify(
                                    format!("recipe.swap_graph.modules.{module}"),
                                    "unchanged Derive/Once module",
                                    "modified",
                                    "recipe modified a module used by Derive/Once (breaks swap_graph compatibility)",
                                ));
                            }
                        }
                    }
                }
            }
            _ => errors.push(Diagnostic::verify(
                format!("recipe.swap_graph.programs.{pname}"),
                "unchanged load-time Derive/Once program",
                "modified or removed",
                "recipe altered a load-time Derive/Once program (breaks swap_graph compatibility)",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::StepBuilder;
    use crate::candidate::ProvenanceKind;
    use crate::ir::{
        BatchRole, DType, InputRole, LaunchArg, LaunchDecl, ModuleKind, OutputRole, ParamKind,
        ScalarExpr,
    };

    fn dummy_mod(ch: char, name: &str) -> ModuleDecl {
        ModuleDecl {
            sha256: std::iter::repeat_n(ch, 64).collect(),
            source: format!("{name}.cubin"),
            kind: ModuleKind::Cubin,
            target_sm: "sm_90a".to_owned(),
        }
    }

    fn unary_op(module: &str, entry: &str) -> crate::ir::OpDecl {
        crate::ir::OpDecl {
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
                        module: module.to_owned(),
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

    fn binary_op(module: &str, entry: &str) -> crate::ir::OpDecl {
        crate::ir::OpDecl {
            params: vec![
                OpParam {
                    name: "a".to_owned(),
                    kind: ParamKind::Buffer { dtype: DType::F32 },
                    access: ParamAccess::In,
                },
                OpParam {
                    name: "b".to_owned(),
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
                        module: module.to_owned(),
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
                            name: "a".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "b".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                        LaunchArg::Param {
                            name: "out".to_owned(),
                            byte_offset: ScalarExpr::constant(0),
                        },
                    ],
                }],
            },
        }
    }

    fn sample_graph() -> StepGraph {
        // Call 0: op_a(in_x -> ws_l0)
        // Call 1: op_b(ws_l0 -> ws_l1)
        // Call 2: op_a(in_x -> ws_r0)   (independent branch!)
        // Call 3: op_add(ws_l1, ws_r0 -> out_y)
        let tok = || ScalarExpr::var("tokens");
        StepBuilder::new()
            .var("tokens", 64)
            .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 64)
            .output_buf("out_y", OutputRole::Logits, DType::F32, tok() * 64)
            .workspace("ws_l0", DType::F32, tok() * 64)
            .workspace("ws_l1", DType::F32, tok() * 64)
            .workspace("ws_r0", DType::F32, tok() * 64)
            .module("base_mod", dummy_mod('a', "base"))
            .op("op_a", unary_op("base_mod", "k_a"))
            .op("op_b", unary_op("base_mod", "k_b"))
            .op("op_add", binary_op("base_mod", "k_add"))
            .step_program("forward", true, Some(BatchRole::tokens("tokens")), |p| {
                p.call("op_a", |c| c.bufs([("src", "in_x"), ("dst", "ws_l0")]));
                p.call("op_b", |c| c.bufs([("src", "ws_l0"), ("dst", "ws_l1")]));
                p.call("op_a", |c| c.bufs([("src", "in_x"), ("dst", "ws_r0")]));
                p.call("op_add", |c| {
                    c.bufs([("a", "ws_l1"), ("b", "ws_r0"), ("out", "out_y")])
                });
            })
            .build()
    }

    #[test]
    fn recipe_fuses_pattern_parallelizes_lanes_auto_derives_after_and_sets_pdl() {
        let base = sample_graph();
        let fused_op_decl = unary_op("fused_mod", "k_ab");
        let recipe = StepRecipe {
            name: "fuse_and_parallel".to_owned(),
            description: "Fuse op_a+op_b, split right branch to lane 1, enable PDL".to_owned(),
            transforms: vec![
                RecipeTransform::FusePattern(Box::new(FusePatternSpec {
                    program: "forward".to_owned(),
                    op_sequence: vec!["op_a".to_owned(), "op_b".to_owned()],
                    fused_op: "op_ab".to_owned(),
                    params: fused_op_decl.params,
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
                    ]),
                    provenance: CandidateProvenance {
                        kind: ProvenanceKind::Authored,
                        target_sm: "sm_90a".to_owned(),
                        repro_cmd: "nvcc -cubin -arch=sm_90a fused.cu".to_owned(),
                    },
                    modules: BTreeMap::from([("fused_mod".to_owned(), dummy_mod('b', "fused"))]),
                    implementation: fused_op_decl.implementation,
                    all_occurrences: true,
                })),
                // After fusion, calls are: 0: op_ab(in_x -> ws_l1), 1: op_a(in_x -> ws_r0), 2: op_add(ws_l1, ws_r0 -> out_y)
                RecipeTransform::ParallelLanes {
                    program: "forward".to_owned(),
                    lane_assignments: BTreeMap::from([(1, 1)]),
                    auto_derive_after: true,
                },
                RecipeTransform::SetPdl {
                    op: None,
                    launch_index: None,
                    enable: true,
                },
            ],
        };

        let compiled = compile_recipe(&base, &recipe, None).expect("recipe must compile cleanly");
        let g = compiled.graph();
        let prog = &g.programs["forward"];
        assert_eq!(prog.calls.len(), 3);
        assert_eq!(prog.calls[0].op, "op_ab");
        assert_eq!(prog.calls[0].lane, 0);
        assert_eq!(prog.calls[1].op, "op_a");
        assert_eq!(prog.calls[1].lane, 1);
        assert!(
            prog.calls[1].after.is_empty(),
            "independent branch on lane 1 needs no cross-lane after"
        );
        assert_eq!(prog.calls[2].op, "op_add");
        assert_eq!(prog.calls[2].lane, 0);
        assert_eq!(
            prog.calls[2].after,
            vec![1],
            "join call on lane 0 must auto-derive minimal after=[1] (lane 0 pred 0 is implicit)"
        );
        assert!(
            !g.buffers.contains_key("ws_l0"),
            "orphaned intermediate workspace ws_l0 must be pruned"
        );
        for op in g.ops.values() {
            for launch in &op.implementation.launches {
                assert!(launch.pdl, "set_pdl must enable pdl on all Step kernels");
            }
        }
        verify_swap_graph_compatible_cpu(&base, g)
            .expect("recipe output must stay swap_graph safe");
    }

    #[test]
    fn recipe_round_trips_toml_and_tiles_when_ranges() {
        let base = sample_graph();
        let c_small = Candidate {
            target: CandidateTarget::Op("op_add".to_owned()),
            provenance: CandidateProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_90a".to_owned(),
                repro_cmd: "build.py small".to_owned(),
            },
            modules: BTreeMap::from([("small_m".to_owned(), dummy_mod('c', "small"))]),
            implementation: binary_op("small_m", "add_small").implementation,
        };
        let c_large = Candidate {
            target: CandidateTarget::Op("op_add".to_owned()),
            provenance: CandidateProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_90a".to_owned(),
                repro_cmd: "build.py large".to_owned(),
            },
            modules: BTreeMap::from([("large_m".to_owned(), dummy_mod('d', "large"))]),
            implementation: binary_op("large_m", "add_large").implementation,
        };

        let recipe = StepRecipe {
            name: "tile_add".to_owned(),
            description: "Tile op_add across tokens".to_owned(),
            transforms: vec![RecipeTransform::TileWhen {
                op: "op_add".to_owned(),
                var: "tokens".to_owned(),
                tiles: vec![
                    WhenTileEntry {
                        min: 1,
                        max: 16,
                        source: CandidateSource::Inline(Box::new(c_small)),
                    },
                    WhenTileEntry {
                        min: 17,
                        max: 64,
                        source: CandidateSource::Inline(Box::new(c_large)),
                    },
                ],
            }],
        };

        let json_text = serde_json::to_string_pretty(&recipe).expect("serialize recipe JSON");
        let parsed = parse_recipe_json(&json_text, "tile_add.json").expect("parse recipe JSON");
        assert_eq!(parsed, recipe);

        let verified = compile_recipe(&base, &parsed, None).expect("tiled recipe compiles");
        assert_eq!(
            verified.graph().ops["op_add"].implementation.launches.len(),
            2
        );
    }

    #[test]
    fn recipe_fuses_multiple_occurrences_across_layers_and_programs_pruning_all_orphans() {
        let tok = || ScalarExpr::var("tokens");
        let graph = StepBuilder::new()
            .var("tokens", 64)
            .input_buf("in_x", InputRole::TokenIds, DType::F32, tok() * 64)
            .output_buf("out_y", OutputRole::Logits, DType::F32, tok() * 64)
            .workspace("ws_l0", DType::F32, tok() * 64)
            .workspace("ws_mid", DType::F32, tok() * 64)
            .workspace("ws_l1", DType::F32, tok() * 64)
            .module("base_mod", dummy_mod('a', "base"))
            .op("op_a", unary_op("base_mod", "k_a"))
            .op("op_b", unary_op("base_mod", "k_b"))
            .step_program("prog_a", true, Some(BatchRole::tokens("tokens")), |p| {
                // Layer 0: op_a -> ws_l0 -> op_b -> ws_mid
                p.call("op_a", |c| c.bufs([("src", "in_x"), ("dst", "ws_l0")]));
                p.call("op_b", |c| c.bufs([("src", "ws_l0"), ("dst", "ws_mid")]));
                // Layer 1: op_a -> ws_l1 -> op_b -> out_y
                p.call("op_a", |c| c.bufs([("src", "ws_mid"), ("dst", "ws_l1")]));
                p.call("op_b", |c| c.bufs([("src", "ws_l1"), ("dst", "out_y")]));
            })
            .step_program("prog_b", true, Some(BatchRole::tokens("tokens")), |p| {
                p.call("op_a", |c| c.bufs([("src", "in_x"), ("dst", "ws_l0")]));
                p.call("op_b", |c| c.bufs([("src", "ws_l0"), ("dst", "out_y")]));
            })
            .build();

        let fused_op_decl = unary_op("fused_mod", "k_ab");
        let make_spec = |program: &str| FusePatternSpec {
            program: program.to_owned(),
            op_sequence: vec!["op_a".to_owned(), "op_b".to_owned()],
            fused_op: "op_ab".to_owned(),
            params: fused_op_decl.params.clone(),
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
            ]),
            provenance: CandidateProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_90a".to_owned(),
                repro_cmd: "nvcc -cubin -arch=sm_90a fused.cu".to_owned(),
            },
            modules: BTreeMap::from([("fused_mod".to_owned(), dummy_mod('b', "fused"))]),
            implementation: fused_op_decl.implementation.clone(),
            all_occurrences: true,
        };

        let recipe = StepRecipe {
            name: "multi_layer_cross_prog_fuse".to_owned(),
            description: "Fuse all layers across both Step programs".to_owned(),
            transforms: vec![
                RecipeTransform::FusePattern(Box::new(make_spec("prog_a"))),
                RecipeTransform::FusePattern(Box::new(make_spec("prog_b"))),
            ],
        };

        let compiled = compile_recipe(&graph, &recipe, None)
            .expect("multi-occurrence cross-program FusePattern must verify cleanly");
        let g = compiled.graph();
        assert_eq!(g.programs["prog_a"].calls.len(), 2);
        assert_eq!(g.programs["prog_b"].calls.len(), 1);
        assert!(!g.buffers.contains_key("ws_l0"));
        assert!(!g.buffers.contains_key("ws_l1"));
        assert!(!g.ops.contains_key("op_a"));
        assert!(!g.ops.contains_key("op_b"));
        assert!(!g.modules.contains_key("base_mod"));
        assert!(g.buffers.contains_key("ws_mid"));
    }

    #[test]
    fn recipe_tile_when_supports_baseline_source_in_toml() {
        let base = sample_graph();
        let dir = crate::test_util::TestTempDir::new("tile_baseline");
        let c_small = Candidate {
            target: CandidateTarget::Op("op_add".to_owned()),
            provenance: CandidateProvenance {
                kind: ProvenanceKind::Authored,
                target_sm: "sm_90a".to_owned(),
                repro_cmd: "build.py small".to_owned(),
            },
            modules: BTreeMap::from([("small_m".to_owned(), dummy_mod('c', "small"))]),
            implementation: binary_op("small_m", "add_small").implementation,
        };
        dir.write(
            "small.json",
            &serde_json::to_string_pretty(&c_small).unwrap(),
        );
        let recipe_toml = r#"
name = "mixed_baseline_tile"
description = "Use small candidate for tokens<=16 and keep baseline above 16"

[[transforms]]
kind = "tile_when"
op = "op_add"
var = "tokens"

[[transforms.tiles]]
min = 1
max = 16
candidate_path = "small.json"

[[transforms.tiles]]
min = 17
max = 64
use_baseline = true
"#;
        let recipe = parse_recipe_toml(recipe_toml, "mixed.toml").expect("parse baseline tile");
        let verified = compile_recipe(&base, &recipe, Some(&dir.path))
            .expect("mixed baseline+candidate tile_when must verify");
        let launches = &verified.graph().ops["op_add"].implementation.launches;
        assert_eq!(launches.len(), 2);
        assert_eq!(
            launches[0].when,
            Some(crate::ir::WhenRange {
                var: "tokens".to_owned(),
                min: 1,
                max: 16
            })
        );
        assert_eq!(
            launches[1].when,
            Some(crate::ir::WhenRange {
                var: "tokens".to_owned(),
                min: 17,
                max: 64
            })
        );
    }
}
