//! `makos recipe` subcommand: compiles a declarative step-graph optimization `StepRecipe`
//! (`replace_op`, `tile_when`, `fuse_pattern`, `parallel_lanes`, `set_pdl`) onto a base graph,
//! verifies static correctness and `swap_graph` compatibility purely on CPU, and optionally
//! writes the compiled `StepGraph` JSON.

use std::fs;
use std::time::Instant;

use makos_contract::{GraphRoleBindings, ModelPackage};
use makos_opt::{compile_recipe, load_recipe_file};
use makos_step::{plan_workspace_reuse, verify_swap_graph_compatible_cpu};
use makos_verify::{CommandReport, FactLine, Verdict, VerifyError};

use super::RecipeArgs;
use super::resolve::resolve_command_graph;

pub(super) fn exec_recipe(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    args: &RecipeArgs,
    start: Instant,
) -> Result<CommandReport, VerifyError> {
    let (base_verified, resolved_profile) = resolve_command_graph(
        package,
        default_graph_name,
        args.profile.as_deref(),
        args.graph.as_deref(),
        None,
    )?;

    let compile_t0 = Instant::now();
    let recipe = load_recipe_file(&args.recipe)?;
    let recipe_dir = args
        .recipe
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    let mut diagnostics = Vec::new();
    let compiled = match compile_recipe(base_verified.graph(), &recipe, Some(recipe_dir)) {
        Ok(v) => Some(v),
        Err(errs) => {
            diagnostics.extend(errs.diagnostics);
            None
        }
    };
    let compile_ms = compile_t0.elapsed().as_millis() as u64;

    let mut facts = vec![
        FactLine::new("recipe", Some(compile_ms))
            .field("name", &recipe.name)
            .field("passes", recipe.passes.len()),
    ];
    if let Some(ref prof) = resolved_profile {
        facts.push(
            FactLine::new("profile", None)
                .field("name", &prof.name)
                .field("target_sm", &prof.target_sm),
        );
    }

    if let Some(ref verified) = compiled {
        // Verify swap_graph compatibility (WeightBind / Derive / Once / StateSpec untouched).
        if let Err(errs) = verify_swap_graph_compatible_cpu(base_verified.graph(), verified.graph())
        {
            diagnostics.extend(errs.diagnostics);
        }
        if let Some(ref prof) = resolved_profile
            && let Err(errs) = prof.check_graph_target_sm(verified)
        {
            diagnostics.extend(errs.diagnostics);
        }

        // Verify driver role projection still holds.
        let caps = package.capabilities();
        let serving = package.serving_bindings();
        if let Err(proj_errs) = GraphRoleBindings::project(
            verified,
            &serving,
            caps.max_context_tokens,
            caps.tool_parser_hint,
        ) {
            for err in proj_errs.errors {
                diagnostics.push(VerifyError::verify(
                    "GraphRoleBindings",
                    "valid driver role projection",
                    err.to_string(),
                    "compiled recipe StepGraph failed driver role projection",
                ));
            }
        }

        let ws_plan = plan_workspace_reuse(verified);
        facts.push(
            FactLine::new("workspace", None)
                .field("unshared_bytes", ws_plan.unshared_total_bytes)
                .field("arena_bytes", ws_plan.total_arena_bytes)
                .field("saved_bytes", ws_plan.saved_bytes()),
        );
        facts.push(
            FactLine::new("graph", None)
                .field("digest", verified.digest_hex())
                .field("swap_graph_compatible", diagnostics.is_empty()),
        );

        if diagnostics.is_empty()
            && let Some(ref out_path) = args.out
        {
            if let Some(parent) = out_path.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent).map_err(|err| {
                    VerifyError::caller_api(
                        parent.display().to_string(),
                        "creatable output directory",
                        err.to_string(),
                        "failed to create output directory for compiled StepGraph",
                    )
                })?;
            }
            let pretty = serde_json::to_string_pretty(verified.graph()).map_err(|err| {
                VerifyError::verify(
                    "recipe.out",
                    "serializable StepGraph JSON",
                    err.to_string(),
                    "failed to serialize compiled StepGraph",
                )
            })?;
            fs::write(out_path, pretty).map_err(|err| {
                VerifyError::caller_api(
                    out_path.display().to_string(),
                    "writable StepGraph JSON path",
                    err.to_string(),
                    "failed to write compiled StepGraph JSON",
                )
            })?;
            facts.push(FactLine::new("output", None).field("path", out_path.display().to_string()));
        }
    }

    let total_ms = start.elapsed().as_millis() as u64;
    if diagnostics.is_empty() {
        let digest = compiled
            .as_ref()
            .map_or_else(String::new, |v| v.digest_hex().to_owned());
        Ok(CommandReport {
            command: "recipe".to_owned(),
            verdict: Verdict::Pass,
            summary: format!(
                "compiled recipe `{}` ({} passes, swap_graph compatible)",
                recipe.name,
                recipe.passes.len()
            ),
            facts,
            total_duration_ms: Some(total_ms),
            details: serde_json::json!({
                "recipe": recipe.name,
                "passes": recipe.passes.len(),
                "graph_digest": digest,
                "out": args.out.as_ref().map(|p| p.display().to_string()),
            }),
        })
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
        Ok(CommandReport {
            command: "recipe".to_owned(),
            verdict: Verdict::Fail,
            summary: format!(
                "recipe `{}` failed with {} error(s)",
                recipe.name,
                diagnostics.len()
            ),
            facts,
            total_duration_ms: Some(total_ms),
            details: serde_json::json!({
                "recipe": recipe.name,
                "errors": diagnostics.len(),
                "diagnostics": diagnostics,
            }),
        })
    }
}
