//! Unified composable `StepGraph` optimization passes (`GraphPass`, `OptRecipe`, `apply_passes`).
//!
//! Replaces separate candidate-splicing and recipe pipelines with one typed-ID pass engine
//! backed by [`veriengine_step::derive_minimal_after`] and [`veriengine_step::verify_swap_graph_compatible`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use veriengine_step::{
    Access, BufId, BufferKind, CallArg, CallDecl, CallId, Diagnostic, LaunchAction, LaunchSpec,
    LocalIdx, OpDecl, OpId, OpParam, OpResource, ParamIdx, ProgramKind, StateId, StepGraph,
    StepGraphIr, VerifiedStepGraph, VerifyErrors, WhenRange, derive_minimal_after, from_graph_ir,
    into_graph_ir, verify, verify_swap_graph_compatible,
};

use crate::patch::{
    OpPatch, baseline_patch_for_op_ir, merge_patch_modules, prune_orphans, remap_launch_spec,
    validate_patch_provenance,
};

fn default_true() -> bool {
    true
}

/// Declarative source of an [`OpPatch`] inside a [`GraphPass`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PatchSource {
    /// Inline serialized [`OpPatch`].
    Inline(Box<OpPatch>),
    /// External JSON patch file resolved relative to the recipe directory.
    File { patch_path: String },
    /// Reuses the target op's current baseline implementation (`use_baseline = true`).
    Baseline { use_baseline: bool },
}

/// One inclusive shape tile entry for [`GraphPass::TileOp`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhenTile {
    pub min: u64,
    pub max: u64,
    #[serde(flatten)]
    pub source: PatchSource,
}

/// Stable call selector immune to index shifting across earlier fusion passes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "by", rename_all = "snake_case")]
pub enum CallSelector {
    /// Selects the call with exact stable [`CallId`].
    Id { id: CallId },
    /// Selects the `occurrence`-th (0-based) invocation of `op` in the target program.
    OpOccurrence { op: String, occurrence: usize },
}

/// One lane assignment rule inside [`GraphPass::ScheduleLanes`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaneRule {
    #[serde(flatten)]
    pub selector: CallSelector,
    pub lane: u32,
}

/// Argument binding rule for a fused call produced by [`GraphPass::FusePattern`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum PatternArgBinding {
    /// Copies the argument bound to parameter `param` on matched call `step_offset`.
    FromCall { step_offset: usize, param: String },
    /// Supplies an explicit [`CallArg`] directly.
    Literal { arg: CallArg },
}

/// Specification for fusing contiguous occurrences of `op_sequence` inside `program`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FusePatternSpec {
    pub program: String,
    pub op_sequence: Vec<String>,
    pub fused_op: String,
    pub params: Vec<OpParam>,
    pub arg_bindings: BTreeMap<String, PatternArgBinding>,
    pub patch: OpPatch,
    #[serde(default = "default_true")]
    pub all_occurrences: bool,
}

/// Single composable `StepGraph` optimization pass.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GraphPass {
    /// Replaces an existing op's implementation (`locals` + `launches`) without touching call sites.
    ReplaceOp {
        op: String,
        #[serde(flatten)]
        source: PatchSource,
    },
    /// Tiles an existing op over disjoint inclusive `when` intervals on `dim_param`.
    TileOp {
        op: String,
        dim_param: String,
        tiles: Vec<WhenTile>,
    },
    /// Fuses contiguous occurrences of `op_sequence` inside a `Step` program into `fused_op`.
    FusePattern(Box<FusePatternSpec>),
    /// Assigns selected calls to parallel lanes and optionally derives minimal transitive-reduced
    /// `after` dependencies automatically.
    ScheduleLanes {
        program: String,
        #[serde(default)]
        rules: Vec<LaneRule>,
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
pub struct OptRecipe {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub passes: Vec<GraphPass>,
}

/// Parses an [`OptRecipe`] from TOML text.
pub fn parse_recipe_toml(raw: &str, subject: &str) -> Result<OptRecipe, Diagnostic> {
    toml::from_str(raw).map_err(|err| {
        Diagnostic::verify(
            subject,
            "valid VeriEngine OptRecipe TOML",
            err.to_string(),
            "failed to parse OptRecipe TOML",
        )
    })
}

/// Parses an [`OptRecipe`] from JSON text.
pub fn parse_recipe_json(raw: &str, subject: &str) -> Result<OptRecipe, Diagnostic> {
    serde_json::from_str(raw).map_err(|err| {
        Diagnostic::verify(
            subject,
            "valid VeriEngine OptRecipe JSON",
            err.to_string(),
            "failed to parse OptRecipe JSON",
        )
    })
}

/// Loads an [`OptRecipe`] from a `.toml` or `.json` file on disk.
pub fn load_recipe_file(path: &Path) -> Result<OptRecipe, Diagnostic> {
    let raw = fs::read_to_string(path).map_err(|err| {
        Diagnostic::caller_api(
            path.display().to_string(),
            "readable OptRecipe file",
            err.to_string(),
            "failed to read OptRecipe file",
        )
    })?;
    let subj = path.display().to_string();
    let is_json = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
    if is_json {
        parse_recipe_json(&raw, &subj)
    } else {
        parse_recipe_toml(&raw, &subj)
    }
}

/// Applies a single [`OpPatch`] to `op_name` on `base`, prunes orphans, verifies static
/// correctness, and verifies `swap_graph` compatibility.
pub fn apply_patch(
    base: &StepGraph,
    op_name: &str,
    patch: &OpPatch,
) -> Result<VerifiedStepGraph, VerifyErrors> {
    let pass = GraphPass::ReplaceOp {
        op: op_name.to_owned(),
        source: PatchSource::Inline(Box::new(patch.clone())),
    };
    apply_passes(base, &[pass], None)
}

/// Tiles `op_name` across disjoint inclusive `(min, max, OpPatch)` ranges on `dim_param`,
/// verifying static correctness and `swap_graph` compatibility.
pub fn tile_op(
    base: &StepGraph,
    op_name: &str,
    dim_param: &str,
    tiles: &[(u64, u64, OpPatch)],
) -> Result<VerifiedStepGraph, VerifyErrors> {
    let entries = tiles
        .iter()
        .map(|(min, max, patch)| WhenTile {
            min: *min,
            max: *max,
            source: PatchSource::Inline(Box::new(patch.clone())),
        })
        .collect();
    let pass = GraphPass::TileOp {
        op: op_name.to_owned(),
        dim_param: dim_param.to_owned(),
        tiles: entries,
    };
    apply_passes(base, &[pass], None)
}

/// Compiles an [`OptRecipe`] over `base`, resolving relative external patch files against `base_dir`.
pub fn compile_recipe(
    base: &StepGraph,
    recipe: &OptRecipe,
    base_dir: Option<&Path>,
) -> Result<VerifiedStepGraph, VerifyErrors> {
    if recipe.name.trim().is_empty() {
        return Err(VerifyErrors::from(Diagnostic::verify(
            "recipe.name",
            "non-empty recipe name",
            "empty string",
            "OptRecipe name must not be empty",
        )));
    }
    apply_passes(base, &recipe.passes, base_dir)
}

/// Applies an ordered list of [`GraphPass`] transforms to `base`, prunes orphaned entities,
/// runs full static verification, and checks `swap_graph` compatibility against `base`.
pub fn apply_passes(
    base: &StepGraph,
    passes: &[GraphPass],
    base_dir: Option<&Path>,
) -> Result<VerifiedStepGraph, VerifyErrors> {
    let mut current = into_graph_ir(base.clone());
    let mut errors = VerifyErrors::new();

    for (idx, pass) in passes.iter().enumerate() {
        let p_subj = format!("passes[{idx}]");
        match pass {
            GraphPass::ReplaceOp { op, source } => {
                apply_replace_op(&p_subj, &mut current, op, source, base_dir, &mut errors);
            }
            GraphPass::TileOp {
                op,
                dim_param,
                tiles,
            } => {
                apply_tile_op(
                    &p_subj,
                    &mut current,
                    op,
                    dim_param,
                    tiles,
                    base_dir,
                    &mut errors,
                );
            }
            GraphPass::FusePattern(spec) => {
                apply_fuse_pattern(&p_subj, &mut current, spec, &mut errors);
            }
            GraphPass::ScheduleLanes {
                program,
                rules,
                auto_derive_after,
            } => {
                apply_schedule_lanes(
                    &p_subj,
                    &mut current,
                    program,
                    rules,
                    *auto_derive_after,
                    &mut errors,
                );
            }
            GraphPass::SetPdl {
                op,
                launch_index,
                enable,
            } => {
                apply_set_pdl(
                    &p_subj,
                    &mut current,
                    op.as_deref(),
                    *launch_index,
                    *enable,
                    &mut errors,
                );
            }
        }
    }

    prune_orphans(&mut current);
    let current = from_graph_ir(current);

    if let Err(compat_errs) = verify_swap_graph_compatible(base, &current) {
        errors.diagnostics.extend(compat_errs.diagnostics);
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    verify(current)
}

fn resolve_patch_source(
    subject: &str,
    current: &StepGraphIr,
    op_name: &str,
    source: &PatchSource,
    base_dir: Option<&Path>,
    errors: &mut VerifyErrors,
) -> Option<OpPatch> {
    match source {
        PatchSource::Inline(patch) => Some((**patch).clone()),
        PatchSource::Baseline { use_baseline } => {
            if !*use_baseline {
                errors.push(Diagnostic::verify(
                    subject,
                    "use_baseline = true",
                    "use_baseline = false",
                    "Baseline PatchSource must set use_baseline = true",
                ));
                return None;
            }
            match baseline_patch_for_op_ir(current, op_name) {
                Some(p) => Some(p),
                None => {
                    errors.push(Diagnostic::verify(
                        subject,
                        format!("existing op `{op_name}` in base StepGraph"),
                        op_name,
                        "cannot extract baseline patch for missing op",
                    ));
                    None
                }
            }
        }
        PatchSource::File { patch_path } => {
            let resolved = match base_dir {
                Some(dir) if !Path::new(patch_path).is_absolute() => dir.join(patch_path),
                _ => Path::new(patch_path).to_path_buf(),
            };
            let raw = match fs::read_to_string(&resolved) {
                Ok(s) => s,
                Err(err) => {
                    errors.push(Diagnostic::caller_api(
                        format!("{subject}.patch_path"),
                        format!("readable OpPatch JSON at `{}`", resolved.display()),
                        err.to_string(),
                        "failed to read OpPatch file",
                    ));
                    return None;
                }
            };
            match serde_json::from_str::<OpPatch>(&raw) {
                Ok(p) => Some(p),
                Err(err) => {
                    errors.push(Diagnostic::verify(
                        format!("{subject}.patch_path"),
                        "valid OpPatch JSON",
                        err.to_string(),
                        "failed to parse OpPatch JSON",
                    ));
                    None
                }
            }
        }
    }
}

fn apply_replace_op(
    subject: &str,
    graph: &mut StepGraphIr,
    op_name: &str,
    source: &PatchSource,
    base_dir: Option<&Path>,
    errors: &mut VerifyErrors,
) {
    let Some(op_id) = graph.op_id(op_name) else {
        errors.push(Diagnostic::verify(
            format!("{subject}.op"),
            "declared op in StepGraph",
            op_name,
            "ReplaceOp targets an op that does not exist",
        ));
        return;
    };
    let Some(patch) = resolve_patch_source(subject, graph, op_name, source, base_dir, errors)
    else {
        return;
    };
    validate_patch_provenance(subject, &patch, errors);
    let mod_map = merge_patch_modules(subject, graph, &patch.modules, errors);
    let remapped_launches: Vec<LaunchSpec> = patch
        .launches
        .iter()
        .map(|s| remap_launch_spec(s, &mod_map))
        .collect();
    let op = &mut graph.ops[op_id.index()];
    op.locals = patch.locals;
    op.launches = remapped_launches;
}

fn apply_tile_op(
    subject: &str,
    graph: &mut StepGraphIr,
    op_name: &str,
    dim_param: &str,
    tiles: &[WhenTile],
    base_dir: Option<&Path>,
    errors: &mut VerifyErrors,
) {
    if tiles.is_empty() {
        errors.push(Diagnostic::verify(
            format!("{subject}.tiles"),
            "at least 1 tile",
            "0 tiles",
            "TileOp requires at least one shape tile",
        ));
        return;
    }
    let Some(op_id) = graph.op_id(op_name) else {
        errors.push(Diagnostic::verify(
            format!("{subject}.op"),
            "declared op in StepGraph",
            op_name,
            "TileOp targets an op that does not exist",
        ));
        return;
    };
    let Some(param_pos) = graph.ops[op_id.index()]
        .params
        .iter()
        .position(|p| p.name == dim_param)
    else {
        errors.push(Diagnostic::verify(
            format!("{subject}.dim_param"),
            format!("declared Dim param on op `{op_name}`"),
            dim_param,
            "TileOp dim_param does not exist on target op",
        ));
        return;
    };
    let param_idx = ParamIdx(u16::try_from(param_pos).unwrap_or(u16::MAX));

    // Resolve all patches against the pre-tiling graph first so `use_baseline = true` sees
    // the original implementation cleanly.
    let mut resolved_tiles = Vec::with_capacity(tiles.len());
    for (t_idx, tile) in tiles.iter().enumerate() {
        let t_subj = format!("{subject}.tiles[{t_idx}]");
        if let Some(patch) =
            resolve_patch_source(&t_subj, graph, op_name, &tile.source, base_dir, errors)
        {
            validate_patch_provenance(&t_subj, &patch, errors);
            resolved_tiles.push((tile.min, tile.max, patch));
        }
    }

    let mut combined_locals = Vec::new();
    let mut combined_launches = Vec::new();
    for (t_idx, (min, max, patch)) in resolved_tiles.into_iter().enumerate() {
        let t_subj = format!("{subject}.tiles[{t_idx}]");
        let mod_map = merge_patch_modules(&t_subj, graph, &patch.modules, errors);
        let local_base = u16::try_from(combined_locals.len()).unwrap_or(u16::MAX);
        for mut loc in patch.locals {
            loc.name = format!("tile{t_idx}_{}", loc.name);
            combined_locals.push(loc);
        }
        for spec in &patch.launches {
            let mut remapped = remap_launch_spec(spec, &mod_map);
            shift_launch_locals(&mut remapped, local_base);
            remapped.when = Some(WhenRange {
                param: param_idx,
                min,
                max,
            });
            combined_launches.push(remapped);
        }
    }

    let op = &mut graph.ops[op_id.index()];
    op.locals = combined_locals;
    op.launches = combined_launches;
}

fn shift_launch_locals(spec: &mut LaunchSpec, base: u16) {
    if base == 0 {
        return;
    }
    let shift_res = |res: &mut OpResource| {
        if let OpResource::Local(l) = res {
            *l = LocalIdx(l.0 + base);
        }
    };
    match &mut spec.action {
        LaunchAction::Kernel { args, .. } => {
            for arg in args {
                shift_kernel_arg_locals(arg, base);
            }
        }
        LaunchAction::Gemm {
            a,
            b,
            d,
            scale_a,
            scale_b,
            ..
        } => {
            shift_res(&mut a.resource);
            shift_res(&mut b.resource);
            shift_res(&mut d.resource);
            if let Some(sa) = scale_a {
                shift_res(&mut sa.resource);
            }
            if let Some(sb) = scale_b {
                shift_res(&mut sb.resource);
            }
        }
        LaunchAction::Collective { src, dst, .. } => {
            shift_res(&mut src.resource);
            shift_res(&mut dst.resource);
        }
        LaunchAction::Send { src, .. } => {
            shift_res(&mut src.resource);
        }
        LaunchAction::Recv { dst, .. } => {
            shift_res(&mut dst.resource);
        }
    }
}

fn shift_kernel_arg_locals(arg: &mut veriengine_step::KernelArg, base: u16) {
    match arg {
        veriengine_step::KernelArg::Slice(s) => {
            if let OpResource::Local(l) = &mut s.resource {
                *l = LocalIdx(l.0 + base);
            }
        }
        veriengine_step::KernelArg::TensorMap(tm) => {
            if let OpResource::Local(l) = &mut tm.base {
                *l = LocalIdx(l.0 + base);
            }
        }
        veriengine_step::KernelArg::Pack(pack) => {
            for f in &mut pack.fields {
                shift_kernel_arg_locals(&mut f.value, base);
            }
        }
        veriengine_step::KernelArg::Dim { .. }
        | veriengine_step::KernelArg::Const(_)
        | veriengine_step::KernelArg::ParamConst(_) => {}
    }
}

fn apply_fuse_pattern(
    subject: &str,
    graph: &mut StepGraphIr,
    spec: &FusePatternSpec,
    errors: &mut VerifyErrors,
) {
    if spec.op_sequence.len() < 2 {
        errors.push(Diagnostic::verify(
            format!("{subject}.op_sequence"),
            "sequence of at least 2 ops",
            format!("{} ops", spec.op_sequence.len()),
            "FusePattern requires at least two consecutive ops to fuse",
        ));
        return;
    }
    let Some(prog_id) = graph.program_id(&spec.program) else {
        errors.push(Diagnostic::verify(
            format!("{subject}.program"),
            "declared Step program",
            &spec.program,
            "FusePattern targets unknown program",
        ));
        return;
    };
    if !matches!(
        graph.programs[prog_id.index()].kind,
        ProgramKind::Step { .. }
    ) {
        errors.push(Diagnostic::verify(
            format!("{subject}.program"),
            "ProgramKind::Step",
            "ProgramKind::Init",
            "FusePattern may only transform Step programs",
        ));
        return;
    }

    validate_patch_provenance(subject, &spec.patch, errors);
    let mod_map = merge_patch_modules(subject, graph, &spec.patch.modules, errors);
    let launches: Vec<LaunchSpec> = spec
        .patch
        .launches
        .iter()
        .map(|s| remap_launch_spec(s, &mod_map))
        .collect();

    let fused_op_id = if let Some(existing) = graph.op_id(&spec.fused_op) {
        graph.ops[existing.index()] = OpDecl {
            name: spec.fused_op.clone(),
            params: spec.params.clone(),
            locals: spec.patch.locals.clone(),
            launches,
        };
        existing
    } else {
        let id = OpId(u32::try_from(graph.ops.len()).unwrap_or(u32::MAX));
        graph.ops.push(OpDecl {
            name: spec.fused_op.clone(),
            params: spec.params.clone(),
            locals: spec.patch.locals.clone(),
            launches,
        });
        id
    };

    let pat_len = spec.op_sequence.len();
    let old_calls = std::mem::take(&mut graph.programs[prog_id.index()].calls);
    let mut new_calls: Vec<CallDecl> = Vec::with_capacity(old_calls.len());
    // Maps every replaced CallId in a fused span to the surviving fused CallId (the first call's ID).
    let mut call_id_remap: BTreeMap<CallId, CallId> = BTreeMap::new();
    let mut fused_count = 0usize;
    let mut i = 0usize;

    while i < old_calls.len() {
        let matches_here = i + pat_len <= old_calls.len()
            && (spec.all_occurrences || fused_count == 0)
            && (0..pat_len).all(|k| {
                graph
                    .op(old_calls[i + k].op)
                    .is_some_and(|o| o.name == spec.op_sequence[k])
            })
            && (1..pat_len).all(|k| old_calls[i + k].lane == old_calls[i].lane);

        if !matches_here {
            let mut c = old_calls[i].clone();
            remap_after_ids(&mut c.after, &call_id_remap, c.id);
            new_calls.push(c);
            i += 1;
            continue;
        }

        let span = &old_calls[i..i + pat_len];
        let fused_id = span[0].id;
        let span_ids: BTreeSet<CallId> = span.iter().map(|c| c.id).collect();
        for c in span {
            call_id_remap.insert(c.id, fused_id);
        }

        // Assemble fused call arguments strictly matching `spec.params`.
        let mut fused_args = Vec::with_capacity(spec.params.len());
        for param in &spec.params {
            match spec.arg_bindings.get(&param.name) {
                Some(PatternArgBinding::Literal { arg }) => fused_args.push(arg.clone()),
                Some(PatternArgBinding::FromCall {
                    step_offset,
                    param: src_param,
                }) => {
                    if let Some(src_call) = span.get(*step_offset)
                        && let Some(src_op) = graph.op(src_call.op)
                        && let Some(p_idx) = src_op.params.iter().position(|p| p.name == *src_param)
                        && let Some(arg) = src_call.args.get(p_idx)
                    {
                        fused_args.push(arg.clone());
                    } else {
                        errors.push(Diagnostic::verify(
                            format!("{subject}.arg_bindings.{}", param.name),
                            format!("param `{src_param}` on matched step {step_offset}"),
                            "not found",
                            "FusePattern arg binding failed to resolve source call argument",
                        ));
                    }
                }
                None => {
                    errors.push(Diagnostic::verify(
                        format!("{subject}.arg_bindings.{}", param.name),
                        "PatternArgBinding entry",
                        "missing",
                        "FusePattern missing binding for fused op parameter",
                    ));
                }
            }
        }

        // Union all external `after` dependencies entering the fused span, remapped cleanly by CallId!
        let mut fused_after = Vec::new();
        for c in span {
            for &dep in &c.after {
                if span_ids.contains(&dep) {
                    continue;
                }
                let mapped = call_id_remap.get(&dep).copied().unwrap_or(dep);
                if mapped != fused_id && !fused_after.contains(&mapped) {
                    fused_after.push(mapped);
                }
            }
        }

        new_calls.push(CallDecl {
            id: fused_id,
            op: fused_op_id,
            args: fused_args,
            lane: span[0].lane,
            after: fused_after,
        });
        fused_count += 1;
        i += pat_len;
    }

    if fused_count == 0 {
        errors.push(Diagnostic::verify(
            format!("{subject}.op_sequence"),
            format!("at least 1 contiguous match of {:?}", spec.op_sequence),
            "0 matches",
            "FusePattern matched zero call sequences in target program",
        ));
    }

    graph.programs[prog_id.index()].calls = new_calls;
}

fn remap_after_ids(after: &mut Vec<CallId>, remap: &BTreeMap<CallId, CallId>, self_id: CallId) {
    let mut dedup = Vec::with_capacity(after.len());
    for &dep in after.iter() {
        let mapped = remap.get(&dep).copied().unwrap_or(dep);
        if mapped != self_id && !dedup.contains(&mapped) {
            dedup.push(mapped);
        }
    }
    *after = dedup;
}

fn apply_schedule_lanes(
    subject: &str,
    graph: &mut StepGraphIr,
    program_name: &str,
    rules: &[LaneRule],
    auto_derive_after: bool,
    errors: &mut VerifyErrors,
) {
    let Some(prog_id) = graph.program_id(program_name) else {
        errors.push(Diagnostic::verify(
            format!("{subject}.program"),
            "declared Step program",
            program_name,
            "ScheduleLanes targets unknown program",
        ));
        return;
    };
    if !matches!(
        graph.programs[prog_id.index()].kind,
        ProgramKind::Step { .. }
    ) {
        errors.push(Diagnostic::verify(
            format!("{subject}.program"),
            "ProgramKind::Step",
            "ProgramKind::Init",
            "ScheduleLanes may only transform Step programs",
        ));
        return;
    }

    let calls_len = graph.programs[prog_id.index()].calls.len();
    let mut new_lanes: Vec<u32> = graph.programs[prog_id.index()]
        .calls
        .iter()
        .map(|c| c.lane)
        .collect();

    for (r_idx, rule) in rules.iter().enumerate() {
        let target_idx = match &rule.selector {
            CallSelector::Id { id } => graph.programs[prog_id.index()]
                .calls
                .iter()
                .position(|c| c.id == *id),
            CallSelector::OpOccurrence { op, occurrence } => {
                let mut seen = 0usize;
                let mut found = None;
                for (c_idx, call) in graph.programs[prog_id.index()].calls.iter().enumerate() {
                    if graph.op(call.op).is_some_and(|o| o.name == *op) {
                        if seen == *occurrence {
                            found = Some(c_idx);
                            break;
                        }
                        seen += 1;
                    }
                }
                found
            }
        };
        match target_idx {
            Some(idx) => {
                let call = &graph.programs[prog_id.index()].calls[idx];
                if rule.lane != 0 && call_requires_lane_zero(graph, call) {
                    errors.push(Diagnostic::verify(
                        format!("{subject}.rules[{r_idx}]"),
                        "lane 0 (required for collective or Peer call)",
                        format!("lane {}", rule.lane),
                        "cannot schedule collective or Peer call off lane 0",
                    ));
                } else {
                    new_lanes[idx] = rule.lane;
                }
            }
            None => errors.push(Diagnostic::verify(
                format!("{subject}.rules[{r_idx}]"),
                "matching call in target program",
                format!("{:?}", rule.selector),
                "ScheduleLanes selector matched no call",
            )),
        }
    }

    if auto_derive_after {
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        enum Res {
            Buf(BufId),
            State(StateId),
        }

        let calls = &graph.programs[prog_id.index()].calls;
        let call_ids: Vec<CallId> = calls.iter().map(|c| c.id).collect();
        let mut accesses: Vec<Vec<(Res, Access)>> = Vec::with_capacity(calls_len);
        for call in calls {
            let mut list = Vec::new();
            if let Some(op) = graph.op(call.op) {
                for (param, arg) in op.params.iter().zip(call.args.iter()) {
                    match arg {
                        CallArg::Buffer { buf, .. } => list.push((Res::Buf(*buf), param.access)),
                        CallArg::State { state, .. } => {
                            list.push((Res::State(*state), param.access));
                        }
                        CallArg::Dim(_) | CallArg::Const(_) => {}
                    }
                }
            }
            accesses.push(list);
        }

        let mut hazard_preds: Vec<Vec<usize>> = vec![Vec::new(); calls_len];
        for i in 0..calls_len {
            for j in 0..i {
                let has_hazard = accesses[j].iter().any(|(r1, a1)| {
                    accesses[i]
                        .iter()
                        .any(|(r2, a2)| r1 == r2 && (a1.is_write() || a2.is_write()))
                });
                if has_hazard {
                    hazard_preds[i].push(j);
                }
            }
        }

        let minimal_after = derive_minimal_after(&call_ids, &new_lanes, &hazard_preds);
        for (idx, call) in graph.programs[prog_id.index()].calls.iter_mut().enumerate() {
            call.lane = new_lanes[idx];
            call.after = minimal_after[idx].clone();
        }
    } else {
        for (idx, call) in graph.programs[prog_id.index()].calls.iter_mut().enumerate() {
            call.lane = new_lanes[idx];
        }
    }
}

fn call_requires_lane_zero(graph: &StepGraphIr, call: &CallDecl) -> bool {
    if let Some(op) = graph.op(call.op)
        && op.launches.iter().any(|s| {
            matches!(
                s.action,
                LaunchAction::Collective { .. }
                    | LaunchAction::Send { .. }
                    | LaunchAction::Recv { .. }
            )
        })
    {
        return true;
    }
    call.args.iter().any(|arg| {
        matches!(
            arg,
            CallArg::Buffer { buf, .. }
                if graph.buf(*buf).is_some_and(|b| {
                    matches!(
                        b.kind,
                        BufferKind::Peer { .. } | BufferKind::Multicast { .. }
                    )
                })
        )
    })
}

fn apply_set_pdl(
    subject: &str,
    graph: &mut StepGraphIr,
    target_op: Option<&str>,
    launch_index: Option<usize>,
    enable: bool,
    errors: &mut VerifyErrors,
) {
    let mut step_ops = BTreeSet::new();
    let mut init_ops = BTreeSet::new();
    for prog in &graph.programs {
        for call in &prog.calls {
            match prog.kind {
                ProgramKind::Step { .. } => {
                    step_ops.insert(call.op);
                }
                ProgramKind::Init => {
                    init_ops.insert(call.op);
                }
            }
        }
    }

    if let Some(name) = target_op
        && graph.op_id(name).is_none()
    {
        errors.push(Diagnostic::verify(
            format!("{subject}.op"),
            "declared op in StepGraph",
            name,
            "SetPdl targets unknown op",
        ));
        return;
    }

    for (idx, op) in graph.ops.iter_mut().enumerate() {
        let op_id = OpId(idx as u32);
        if !step_ops.contains(&op_id) || init_ops.contains(&op_id) {
            continue;
        }
        if let Some(filter) = target_op
            && op.name != filter
        {
            continue;
        }
        for (l_idx, spec) in op.launches.iter_mut().enumerate() {
            if let Some(want_idx) = launch_index
                && l_idx != want_idx
            {
                continue;
            }
            if let LaunchAction::Kernel { pdl, .. } = &mut spec.action {
                *pdl = enable;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patch::PatchProvenance;
    use veriengine_step::{DType, DimExpr, KernelArg, ModuleDecl, ModuleKind, StepBuilder};

    fn sha(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn two_branch_graph() -> VerifiedStepGraph {
        let mut g = StepBuilder::new();
        let n = g.var("tokens", 64);
        let x = g.input("in_x", DType::F32, [DimExpr::var(n), DimExpr::Const(16)]);
        let ws_l = g.workspace("ws_left", DType::F32, [DimExpr::var(n), DimExpr::Const(16)]);
        let ws_r = g.workspace(
            "ws_right",
            DType::F32,
            [DimExpr::var(n), DimExpr::Const(16)],
        );
        let y = g.output("out_y", DType::F32, [DimExpr::var(n), DimExpr::Const(16)]);
        let m0 = g.module("m0", sha('a'), "m0.cubin", ModuleKind::Cubin, "sm_120");
        let left = g.op("branch_left", |op| {
            let s = op.buf("src", DType::F32, Access::In);
            let d = op.buf("dst", DType::F32, Access::Out);
            let cnt = op.dim("cnt");
            op.kernel_1d(
                m0,
                "k_left",
                cnt,
                32,
                vec![KernelArg::param(s), KernelArg::param(d)],
            );
        });
        let right = g.op("branch_right", |op| {
            let s = op.buf("src", DType::F32, Access::In);
            let d = op.buf("dst", DType::F32, Access::Out);
            let cnt = op.dim("cnt");
            op.kernel_1d(
                m0,
                "k_right",
                cnt,
                32,
                vec![KernelArg::param(s), KernelArg::param(d)],
            );
        });
        let merge = g.op("merge_add", |op| {
            let a = op.buf("a", DType::F32, Access::In);
            let b = op.buf("b", DType::F32, Access::In);
            let o = op.buf("out", DType::F32, Access::Out);
            let cnt = op.dim("cnt");
            op.kernel_1d(
                m0,
                "k_merge",
                cnt,
                32,
                vec![
                    KernelArg::param(a),
                    KernelArg::param(b),
                    KernelArg::param(o),
                ],
            );
        });
        g.step_program("forward", true, |p| {
            p.call(left, |c| {
                c.buf(x).buf(ws_l).dim(n);
            });
            p.call(right, |c| {
                c.buf(x).buf(ws_r).dim(n);
            });
            p.call(merge, |c| {
                c.buf(ws_l).buf(ws_r).buf(y).dim(n);
            });
        });
        g.verify().expect("valid base")
    }

    #[test]
    fn unified_passes_support_replace_tile_schedule_and_pdl_with_orphan_pruning() {
        let base = two_branch_graph();
        let fast_patch = OpPatch {
            provenance: PatchProvenance {
                target_sm: "sm_120".to_owned(),
                repro_cmd: "nvcc -arch=sm_120".to_owned(),
            },
            modules: vec![ModuleDecl {
                name: "m_fast".to_owned(),
                sha256: sha('b'),
                source: "m_fast.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            }],
            locals: Vec::new(),
            launches: vec![LaunchSpec {
                when: None,
                action: LaunchAction::Kernel {
                    module: veriengine_step::ModuleId(0),
                    entry: "k_merge_fast".to_owned(),
                    grid: [
                        DimExpr::Param(ParamIdx(3)),
                        DimExpr::Const(1),
                        DimExpr::Const(1),
                    ],
                    block: [64, 1, 1],
                    shared_mem: DimExpr::Const(0),
                    cluster: None,
                    pdl: false,
                    args: vec![
                        KernelArg::param(ParamIdx(0)),
                        KernelArg::param(ParamIdx(1)),
                        KernelArg::param(ParamIdx(2)),
                    ],
                },
            }],
        };

        let recipe = OptRecipe {
            name: "opt_all".to_owned(),
            description: "Tile merge_add, parallelize branch_right onto lane 1, enable PDL"
                .to_owned(),
            passes: vec![
                GraphPass::TileOp {
                    op: "merge_add".to_owned(),
                    dim_param: "cnt".to_owned(),
                    tiles: vec![
                        WhenTile {
                            min: 1,
                            max: 16,
                            source: PatchSource::Inline(Box::new(fast_patch)),
                        },
                        WhenTile {
                            min: 17,
                            max: 64,
                            source: PatchSource::Baseline { use_baseline: true },
                        },
                    ],
                },
                GraphPass::ScheduleLanes {
                    program: "forward".to_owned(),
                    rules: vec![LaneRule {
                        selector: CallSelector::OpOccurrence {
                            op: "branch_right".to_owned(),
                            occurrence: 0,
                        },
                        lane: 1,
                    }],
                    auto_derive_after: true,
                },
                GraphPass::SetPdl {
                    op: None,
                    launch_index: None,
                    enable: true,
                },
            ],
        };

        let compiled = compile_recipe(base.graph(), &recipe, None).expect("recipe compiles");
        let compiled_ir = veriengine_step::graph_ir(compiled.graph());
        let prog = &compiled_ir.programs[0];
        assert_eq!(prog.calls[0].lane, 0);
        assert_eq!(prog.calls[1].lane, 1);
        assert_eq!(prog.calls[2].lane, 0);
        assert_eq!(prog.calls[2].after, vec![prog.calls[1].id]);
        let merge_id = compiled.graph().op_id("merge_add").unwrap();
        assert_eq!(compiled_ir.ops[merge_id.index()].launches.len(), 2);
        for spec in &compiled_ir.ops[merge_id.index()].launches {
            if let LaunchAction::Kernel { pdl, .. } = spec.action {
                assert!(pdl);
            }
        }
    }

    #[test]
    fn fuse_pattern_rewrites_calls_by_call_id_and_prunes_dead_workspace() {
        let mut g = StepBuilder::new();
        let n = g.var("tokens", 32);
        let x = g.input("in_x", DType::F32, [DimExpr::var(n)]);
        let mid = g.workspace("ws_mid", DType::F32, [DimExpr::var(n)]);
        let y = g.output("out_y", DType::F32, [DimExpr::var(n)]);
        let m0 = g.module("m0", sha('a'), "m0.cubin", ModuleKind::Cubin, "sm_120");
        let op1 = g.op("step1", |op| {
            let s = op.buf("src", DType::F32, Access::In);
            let d = op.buf("dst", DType::F32, Access::Out);
            let cnt = op.dim("cnt");
            op.kernel_1d(
                m0,
                "k1",
                cnt,
                32,
                vec![KernelArg::param(s), KernelArg::param(d)],
            );
        });
        let op2 = g.op("step2", |op| {
            let s = op.buf("src", DType::F32, Access::In);
            let d = op.buf("dst", DType::F32, Access::Out);
            let cnt = op.dim("cnt");
            op.kernel_1d(
                m0,
                "k2",
                cnt,
                32,
                vec![KernelArg::param(s), KernelArg::param(d)],
            );
        });
        g.step_program("forward", true, |p| {
            p.call(op1, |c| {
                c.buf(x).buf(mid).dim(n);
            });
            p.call(op2, |c| {
                c.buf(mid).buf(y).dim(n);
            });
        });
        let base = g.verify().expect("valid");

        let fused_patch = OpPatch {
            provenance: PatchProvenance {
                target_sm: "sm_120".to_owned(),
                repro_cmd: "nvcc".to_owned(),
            },
            modules: vec![ModuleDecl {
                name: "m_fused".to_owned(),
                sha256: sha('d'),
                source: "m_fused.cubin".to_owned(),
                kind: ModuleKind::Cubin,
                target_sm: "sm_120".to_owned(),
            }],
            locals: Vec::new(),
            launches: vec![LaunchSpec {
                when: None,
                action: LaunchAction::Kernel {
                    module: veriengine_step::ModuleId(0),
                    entry: "k_fused".to_owned(),
                    grid: [
                        DimExpr::Param(ParamIdx(2)),
                        DimExpr::Const(1),
                        DimExpr::Const(1),
                    ],
                    block: [32, 1, 1],
                    shared_mem: DimExpr::Const(0),
                    cluster: None,
                    pdl: false,
                    args: vec![KernelArg::param(ParamIdx(0)), KernelArg::param(ParamIdx(1))],
                },
            }],
        };

        let pass = GraphPass::FusePattern(Box::new(FusePatternSpec {
            program: "forward".to_owned(),
            op_sequence: vec!["step1".to_owned(), "step2".to_owned()],
            fused_op: "fused_12".to_owned(),
            params: vec![
                OpParam {
                    name: "src".to_owned(),
                    kind: veriengine_step::ParamKind::Buffer { dtype: DType::F32 },
                    access: Access::In,
                },
                OpParam {
                    name: "dst".to_owned(),
                    kind: veriengine_step::ParamKind::Buffer { dtype: DType::F32 },
                    access: Access::Out,
                },
                OpParam {
                    name: "cnt".to_owned(),
                    kind: veriengine_step::ParamKind::Dim,
                    access: Access::In,
                },
            ],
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
                (
                    "cnt".to_owned(),
                    PatternArgBinding::FromCall {
                        step_offset: 0,
                        param: "cnt".to_owned(),
                    },
                ),
            ]),
            patch: fused_patch,
            all_occurrences: true,
        }));

        let fused = apply_passes(base.graph(), &[pass], None).expect("fusion succeeds");
        let fused_ir = veriengine_step::graph_ir(fused.graph());
        assert_eq!(fused_ir.programs[0].calls.len(), 1);
        // Orphaned ws_mid workspace, step1/step2 ops, and m0 module were all pruned cleanly!
        assert!(fused.graph().buf_id("ws_mid").is_none());
        assert_eq!(fused_ir.ops.len(), 1);
        assert_eq!(fused_ir.modules.len(), 1);
    }
}
