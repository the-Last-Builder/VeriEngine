//! `makos verify` subcommand implementation: static graph, artifact, state, and baseline checks.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use makos_contract::{GraphRoleBindings, ModelPackage, state_spec_to_kind};
use makos_cuda::artifact::load_verified_artifact_bytes;
use makos_opt::{
    OpCandidate, ResolvedGraphSource, ResolvedProfile, apply_patch, compile_recipe,
    load_recipe_file, parse_kernel_index_toml, resolve_profile, validate_kernel_index,
};
use makos_pool::{PoolConfig, StateSpec, recommended_frame_size};
use makos_step::{
    Diagnostic, ErrorCategory, ProgramKind, StateKind, StepGraph, VerifiedStepGraph,
    plan_workspace_reuse, sha256_hex, verify, verify_swap_graph_compatible_cpu,
};
use makos_verify::{CommandReport, FactLine, Verdict};

use super::VerifyArgs;
use super::resolve::read_text_file;

pub(super) fn exec_verify(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    artifact_roots: &[PathBuf],
    args: &VerifyArgs,
    start: Instant,
) -> Result<CommandReport, Diagnostic> {
    if args.target.profile.is_some() && args.target.graph.is_some() {
        return Err(Diagnostic::caller_api(
            "verify",
            "at most one of --profile or --graph",
            "both provided",
            "cannot combine --profile and --graph simultaneously",
        ));
    }
    if args.check_baselines && args.target.profile.is_none() {
        return Err(Diagnostic::caller_api(
            "verify.check_baselines",
            "--profile <path.toml>",
            "missing --profile",
            "--check-baselines requires --profile",
        ));
    }

    let mut facts: Vec<FactLine> = Vec::new();
    let mut diagnostics: Vec<Diagnostic> = Vec::new();

    let mut graphs = package.build_reference_graphs();
    let Some(default_graph) = graphs.remove(default_graph_name) else {
        diagnostics.push(Diagnostic::verify(
            format!("graphs.{default_graph_name}"),
            "declared reference graph",
            default_graph_name,
            "default reference graph missing from ModelPackage::build_reference_graphs()",
        ));
        return Ok(finalize_verify_report(
            facts,
            diagnostics,
            None,
            None,
            args,
            start,
        ));
    };

    // 1. Resolve base graph (via --profile, --graph, or default package graph).
    let step1_t0 = Instant::now();
    let mut resolved_profile: Option<ResolvedProfile> = None;
    let mut base_verified: Option<VerifiedStepGraph> = None;
    let mut source_label = "package_default";

    if let Some(ref profile_path) = args.target.profile {
        match resolve_profile(profile_path, package.package_id(), &default_graph) {
            Ok(prof) => {
                let profile_ms = step1_t0.elapsed().as_millis() as u64;
                source_label = match prof.graph_source {
                    ResolvedGraphSource::PackageDefault => "package_default",
                    ResolvedGraphSource::File(_) => "file",
                };
                facts.push(
                    FactLine::new("profile", Some(profile_ms))
                        .field("name", &prof.name)
                        .field("kind", prof.kind)
                        .field("package", &prof.package)
                        .field("target_sm", &prof.target_sm)
                        .field("inherits", prof.inheritance_chain.len()),
                );
                base_verified = Some(prof.verified_graph.clone());
                resolved_profile = Some(prof);
            }
            Err(errs) => {
                if let Some(caller_diag) = errs
                    .diagnostics
                    .iter()
                    .find(|d| d.category == ErrorCategory::CallerApi)
                {
                    return Err(caller_diag.clone());
                }
                diagnostics.extend(errs.diagnostics);
            }
        }
    } else if let Some(ref graph_path) = args.target.graph {
        source_label = "file";
        let raw = read_text_file(
            graph_path,
            "readable StepGraph JSON file",
            "failed to read StepGraph file",
        )?;
        match serde_json::from_str::<StepGraph>(&raw) {
            Ok(graph) => match verify(graph) {
                Ok(v) => base_verified = Some(v),
                Err(errs) => diagnostics.extend(errs.diagnostics),
            },
            Err(err) => diagnostics.push(Diagnostic::verify(
                graph_path.display().to_string(),
                "valid StepGraph JSON",
                err.to_string(),
                "failed to deserialize StepGraph JSON",
            )),
        }
    } else {
        match verify(default_graph) {
            Ok(v) => base_verified = Some(v),
            Err(errs) => diagnostics.extend(errs.diagnostics),
        }
    }

    // 2. Optional candidate splicing (and SM re-verification when stacked on --profile) or recipe compilation.
    let mut active_verified = match (&args.target.candidate, base_verified) {
        (Some(cand_path), Some(base)) => {
            let raw = read_text_file(
                cand_path,
                "readable OpCandidate JSON file",
                "failed to read OpCandidate JSON file",
            )?;
            match serde_json::from_str::<OpCandidate>(&raw) {
                Ok(cand) => {
                    let spliced_res = if let Some(ref prof) = resolved_profile {
                        prof.apply_patch(&cand.op, &cand.patch)
                    } else {
                        apply_patch(base.graph(), &cand.op, &cand.patch)
                    };
                    match spliced_res {
                        Ok(v) => Some(v),
                        Err(errs) => {
                            diagnostics.extend(errs.diagnostics);
                            None
                        }
                    }
                }
                Err(err) => {
                    diagnostics.push(Diagnostic::verify(
                        cand_path.display().to_string(),
                        "valid OpCandidate JSON",
                        err.to_string(),
                        "failed to deserialize OpCandidate JSON",
                    ));
                    None
                }
            }
        }
        (_, base_verified) => base_verified,
    };

    if let Some(ref recipe_path) = args.target.recipe
        && let Some(base) = active_verified.take()
    {
        let rec_t0 = Instant::now();
        match load_recipe_file(recipe_path) {
            Ok(recipe) => {
                let recipe_dir = recipe_path
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."));
                match compile_recipe(base.graph(), &recipe, Some(recipe_dir)) {
                    Ok(compiled) => {
                        if let Err(swap_errs) =
                            verify_swap_graph_compatible_cpu(base.graph(), compiled.graph())
                        {
                            diagnostics.extend(swap_errs.diagnostics);
                        }
                        if let Some(ref prof) = resolved_profile
                            && let Err(sm_errs) = prof.check_graph_target_sm(&compiled)
                        {
                            diagnostics.extend(sm_errs.diagnostics);
                        }
                        facts.push(
                            FactLine::new("recipe", Some(rec_t0.elapsed().as_millis() as u64))
                                .field("name", &recipe.name)
                                .field("passes", recipe.passes.len()),
                        );
                        active_verified = Some(compiled);
                    }
                    Err(errs) => diagnostics.extend(errs.diagnostics),
                }
            }
            Err(diag) => diagnostics.push(diag),
        }
    }

    let graph_ms = step1_t0.elapsed().as_millis() as u64;
    let mut step_calls_total: Option<usize> = None;

    if let Some(ref verified) = active_verified {
        let step_calls = count_step_calls(verified.graph());
        step_calls_total = Some(step_calls);
        let mut graph_fact = FactLine::new("graph", Some(graph_ms))
            .field("source", source_label)
            .field("programs", verified.graph().programs.len())
            .field("calls", step_calls)
            .field("modules", verified.graph().modules.len())
            .field("digest", verified.digest_hex());
        if args.target.candidate.is_some() {
            graph_fact = graph_fact.field("candidate", true);
        }
        facts.push(graph_fact);

        let ws_plan = plan_workspace_reuse(verified);
        facts.push(
            FactLine::new("workspace", None)
                .field("unshared_bytes", ws_plan.unshared_total_bytes)
                .field("arena_bytes", ws_plan.total_arena_bytes)
                .field("saved_bytes", ws_plan.saved_bytes()),
        );

        // 3. GraphRoleBindings semantic role projection + WeightBindings validation.
        let proj_t0 = Instant::now();
        let caps = package.capabilities();
        let serving = package.serving_bindings();
        match GraphRoleBindings::project(
            verified,
            &serving,
            caps.max_context_tokens,
            caps.tool_parser_hint,
        ) {
            Ok(projected) => {
                facts.push(
                    FactLine::new("projection", Some(proj_t0.elapsed().as_millis() as u64))
                        .field("inputs", projected.inputs.len())
                        .field("outputs", projected.outputs.len())
                        .field("states", projected.states.len())
                        .field("step_programs", projected.step_programs.len()),
                );
            }
            Err(proj_errs) => {
                for err in proj_errs.errors {
                    diagnostics.push(Diagnostic::verify(
                        "GraphRoleBindings",
                        "valid driver role projection",
                        err.to_string(),
                        "StepGraph failed driver role projection",
                    ));
                }
            }
        }

        // 4. Exact StateSpec <-> graph.states agreement + PoolConfig + recommended_frame_size.
        let pool_t0 = Instant::now();
        let specs = package.state_specs();
        diagnostics.extend(validate_state_specs_match_graph(&specs, verified.graph()));

        let has_paged = specs.iter().any(|s| matches!(s, StateSpec::Paged { .. }));
        let has_per_seq = specs.iter().any(|s| matches!(s, StateSpec::PerSeq { .. }));
        if has_paged || has_per_seq {
            let probe_pages = u32::from(has_paged);
            let probe_slots = if has_per_seq { 2 } else { 0 };
            if let Err(err) = PoolConfig::from_specs(&specs, probe_pages, probe_slots) {
                diagnostics.push(Diagnostic::verify(
                    "state_pool",
                    "valid pure-CPU PoolConfig",
                    err.to_string(),
                    "ModelPackage::state_specs() failed PoolConfig validation",
                ));
            }
        }
        let frame_bytes = if specs.is_empty() {
            0usize
        } else {
            match recommended_frame_size(&specs) {
                Ok(bytes) => bytes,
                Err(err) => {
                    diagnostics.push(Diagnostic::verify(
                        "state_pool.frame_size",
                        "valid 4096-byte aligned frame size",
                        err.to_string(),
                        "ModelPackage::state_specs() failed recommended_frame_size validation",
                    ));
                    0
                }
            }
        };
        facts.push(
            FactLine::new("state_pool", Some(pool_t0.elapsed().as_millis() as u64))
                .field("paged_frame_bytes", frame_bytes)
                .field("specs", specs.len()),
        );

        // 5. Optional pure-CPU KernelArtifact existence + SHA-256 check.
        let art_t0 = Instant::now();
        let module_count = verified.graph().modules.len();
        if args.check_artifacts {
            let mut art_failed = 0usize;
            for decl in &verified.graph().modules {
                if let Err(diag) = load_verified_artifact_bytes(&decl.name, decl, artifact_roots) {
                    art_failed += 1;
                    diagnostics.push(diag);
                }
            }
            let mut fact = FactLine::new("artifacts", Some(art_t0.elapsed().as_millis() as u64))
                .field("checked", true)
                .field("modules", module_count);
            if art_failed > 0 {
                fact = fact.field("failed", art_failed);
            }
            facts.push(fact);
        } else {
            facts.push(
                FactLine::new("artifacts", Some(0))
                    .field("checked", false)
                    .field("modules", module_count),
            );
        }

        // 6. Optional pure-CPU frozen `.logits` baseline existence + SHA-256 check.
        let bl_t0 = Instant::now();
        let tier_count = resolved_profile.as_ref().map_or(0, |p| p.baselines.len());
        if args.check_baselines {
            let mut bl_failed = 0usize;
            if let Some(ref prof) = resolved_profile {
                for (tier, baseline) in &prof.baselines {
                    match fs::read(&baseline.path) {
                        Ok(bytes) => {
                            let actual = sha256_hex(&bytes);
                            if actual != baseline.sha256 {
                                bl_failed += 1;
                                diagnostics.push(Diagnostic::verify(
                                    format!("baselines.{tier}.sha256"),
                                    &baseline.sha256,
                                    actual,
                                    format!(
                                        "frozen .logits baseline SHA-256 mismatch at `{}`",
                                        baseline.path.display()
                                    ),
                                ));
                            }
                        }
                        Err(err) => {
                            bl_failed += 1;
                            diagnostics.push(Diagnostic::verify(
                                format!("baselines.{tier}"),
                                format!(
                                    "readable .logits baseline at `{}`",
                                    baseline.path.display()
                                ),
                                err.to_string(),
                                "frozen .logits baseline file not found or unreadable",
                            ));
                        }
                    }
                }
            }
            let mut fact = FactLine::new("baselines", Some(bl_t0.elapsed().as_millis() as u64))
                .field("checked", true)
                .field("tiers", tier_count);
            if bl_failed > 0 {
                fact = fact.field("failed", bl_failed);
            }
            facts.push(fact);
        } else {
            facts.push(
                FactLine::new("baselines", Some(0))
                    .field("checked", false)
                    .field("tiers", tier_count),
            );
        }
    }

    // 7. Optional pure-CPU `kernel_index/<family>.toml` + content-addressed blob validation.
    if let Some(ref ki_path) = args.kernel_index {
        let ki_t0 = Instant::now();
        let raw = read_text_file(
            ki_path,
            "readable kernel_index TOML manifest",
            "failed to read --kernel-index file",
        )?;
        match parse_kernel_index_toml(&raw, &ki_path.display().to_string()) {
            Ok(manifest) => {
                let variant_count = manifest.variants.len();
                let pick_count = manifest.picks.len();
                let blobs_root = args.blobs_dir.as_deref();
                let mut ki_errs = 0usize;
                let ki_subject = ki_path.display().to_string();
                if let Err(errs) = validate_kernel_index(&manifest, &ki_subject, blobs_root) {
                    ki_errs = errs.len();
                    diagnostics.extend(errs.diagnostics);
                }
                let mut fact =
                    FactLine::new("kernel_index", Some(ki_t0.elapsed().as_millis() as u64))
                        .field("family", &manifest.family.name)
                        .field("variants", variant_count)
                        .field("picks", pick_count)
                        .field("blobs_checked", blobs_root.is_some());
                if ki_errs > 0 {
                    fact = fact.field("failed", ki_errs);
                }
                facts.push(fact);
            }
            Err(diag) => diagnostics.push(diag),
        }
    }

    // 8. Optional verified StepGraph JSON emission (only when verification succeeded with 0 errors).
    if diagnostics.is_empty()
        && let Some(ref emit_path) = args.emit_graph
        && let Some(ref verified) = active_verified
    {
        if let Some(parent) = emit_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                Diagnostic::caller_api(
                    parent.display().to_string(),
                    "creatable directory for --emit-graph",
                    err.to_string(),
                    "failed to create output directory for verified StepGraph JSON",
                )
            })?;
        }
        let pretty = serde_json::to_string_pretty(verified.graph()).map_err(|err| {
            Diagnostic::verify(
                "verify.emit_graph",
                "serializable StepGraph JSON",
                err.to_string(),
                "failed to serialize verified StepGraph JSON",
            )
        })?;
        fs::write(emit_path, pretty).map_err(|err| {
            Diagnostic::caller_api(
                emit_path.display().to_string(),
                "writable StepGraph JSON path",
                err.to_string(),
                "failed to write verified StepGraph JSON",
            )
        })?;
        facts.push(
            FactLine::new("emit_graph", None)
                .field("path", emit_path.display().to_string())
                .field("digest", verified.digest_hex()),
        );
    }

    Ok(finalize_verify_report(
        facts,
        diagnostics,
        resolved_profile.as_ref(),
        step_calls_total,
        args,
        start,
    ))
}

fn finalize_verify_report(
    mut facts: Vec<FactLine>,
    diagnostics: Vec<Diagnostic>,
    resolved_profile: Option<&ResolvedProfile>,
    step_calls: Option<usize>,
    args: &VerifyArgs,
    start: Instant,
) -> CommandReport {
    let total_ms = start.elapsed().as_millis() as u64;
    if diagnostics.is_empty() {
        let calls = step_calls.unwrap_or(0);
        let summary = match resolved_profile {
            Some(prof) => format!(
                "verified profile `{}` ({}, {} calls, 0 errors)",
                prof.name, prof.target_sm, calls
            ),
            None => format!("verified StepGraph ({calls} calls, 0 errors)"),
        };
        CommandReport {
            command: "verify".to_owned(),
            verdict: Verdict::Pass,
            summary,
            facts,
            total_duration_ms: Some(total_ms),
            details: serde_json::json!({
                "profile": resolved_profile.map(|p| serde_json::json!({
                    "name": p.name,
                    "kind": p.kind.as_str(),
                    "package": p.package,
                    "target_sm": p.target_sm,
                    "inherits": p.inheritance_chain.len(),
                    "graph_digest": p.graph_digest,
                    "batch_invariant": p.batch_invariant,
                    "kl_budget": p.kl_budget,
                    "baselines": p.baselines.len(),
                })),
                "check_artifacts": args.check_artifacts,
                "check_baselines": args.check_baselines,
                "errors": 0,
            }),
        }
    } else {
        for diag in &diagnostics {
            facts.push(
                FactLine::new("error", None)
                    .field("category", diag.category)
                    .field("subject", &diag.subject)
                    .field("expected", &diag.expected)
                    .field("actual", &diag.actual),
            );
        }
        let first_summary = diagnostics
            .first()
            .map(|d| format!("[{}] {}", d.category, d.subject))
            .unwrap_or_else(|| "unknown error".to_owned());
        let summary = format!(
            "verification failed with {} error(s) (first: {})",
            diagnostics.len(),
            first_summary
        );
        let details = serde_json::json!({
            "check_artifacts": args.check_artifacts,
            "check_baselines": args.check_baselines,
            "errors": diagnostics.len(),
            "diagnostics": diagnostics,
        });
        CommandReport {
            command: "verify".to_owned(),
            verdict: Verdict::Fail,
            summary,
            facts,
            total_duration_ms: Some(total_ms),
            details,
        }
    }
}

fn count_step_calls(graph: &StepGraph) -> usize {
    graph
        .programs
        .iter()
        .filter(|prog| matches!(prog.kind, ProgramKind::Step { .. }))
        .map(|prog| prog.calls.len())
        .sum()
}

fn validate_state_specs_match_graph(specs: &[StateSpec], graph: &StepGraph) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    let mut spec_map: BTreeMap<&str, StateKind> = BTreeMap::new();

    for spec in specs {
        let kind = state_spec_to_kind(spec);
        if spec_map.insert(spec.name(), kind).is_some() {
            diags.push(Diagnostic::verify(
                format!("state_specs.{}", spec.name()),
                "unique state name in ModelPackage::state_specs()",
                spec.name(),
                "duplicate state name returned by ModelPackage::state_specs()",
            ));
        }
    }

    for (name, expected_kind) in &spec_map {
        match graph.state_id(name).and_then(|id| graph.state(id)) {
            None => diags.push(Diagnostic::verify(
                format!("states.{name}"),
                format!(
                    "declared graph state matching ModelPackage::state_specs() ({expected_kind:?})"
                ),
                "missing",
                "StepGraph is missing a persistent state declared by ModelPackage::state_specs()",
            )),
            Some(decl) if &decl.kind != expected_kind => diags.push(Diagnostic::verify(
                format!("states.{name}"),
                format!("{expected_kind:?}"),
                format!("{:?}", decl.kind),
                "StepGraph state layout does not match ModelPackage::state_specs()",
            )),
            Some(_) => {}
        }
    }

    for decl in &graph.states {
        if !spec_map.contains_key(decl.name.as_str()) {
            diags.push(Diagnostic::verify(
                format!("states.{}", decl.name),
                "state declared in ModelPackage::state_specs()",
                format!("{:?}", decl.kind),
                "StepGraph declares an unexpected persistent state absent from ModelPackage::state_specs()",
            ));
        }
    }

    diags
}
