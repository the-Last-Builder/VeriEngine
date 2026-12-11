//! Shared graph, profile, candidate, prompt, CSV, and file resolution helpers for CLI commands.

use std::fs;
use std::path::{Path, PathBuf};

use makos_contract::ModelPackage;
use makos_opt::{
    BaselineTier, OpCandidate, ResolvedProfile, apply_patch, compile_recipe, load_recipe_file,
    resolve_profile,
};
use makos_step::{
    Diagnostic, ErrorCategory, StepGraph, VerifiedStepGraph, verify,
    verify_swap_graph_compatible_cpu,
};
use makos_verify::{CorpusTier, FactLine, read_logits_baseline};

use crate::ModelTokenizer;

use super::{DiffArgs, GraphTargetArgs, RunArgs};

pub(super) fn resolve_target_graph(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    target: &GraphTargetArgs,
) -> Result<(VerifiedStepGraph, Option<ResolvedProfile>), Diagnostic> {
    let (mut verified, resolved_profile) = resolve_command_graph(
        package,
        default_graph_name,
        target.profile.as_deref(),
        target.graph.as_deref(),
        target.candidate.as_deref(),
    )?;

    if let Some(ref recipe_path) = target.recipe {
        let recipe = load_recipe_file(recipe_path)?;
        let recipe_dir = recipe_path
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."));
        let compiled =
            compile_recipe(verified.graph(), &recipe, Some(recipe_dir)).map_err(|e| {
                Diagnostic::verify(
                    recipe_path.display().to_string(),
                    "valid compilable OptRecipe",
                    format!("{} errors", e.len()),
                    e.to_string(),
                )
            })?;
        verify_swap_graph_compatible_cpu(verified.graph(), compiled.graph()).map_err(|e| {
            Diagnostic::verify(
                recipe_path.display().to_string(),
                "swap_graph compatible OptRecipe",
                format!("{} errors", e.len()),
                e.to_string(),
            )
        })?;
        if let Some(ref prof) = resolved_profile {
            prof.check_graph_target_sm(&compiled).map_err(|e| {
                Diagnostic::verify(
                    recipe_path.display().to_string(),
                    format!("recipe compatible with profile `{}`", prof.target_sm),
                    format!("{} errors", e.len()),
                    e.to_string(),
                )
            })?;
        }
        verified = compiled;
    }

    Ok((verified, resolved_profile))
}

pub(super) fn resolve_command_graph(
    package: &dyn ModelPackage,
    default_graph_name: &str,
    profile_path: Option<&Path>,
    graph_path: Option<&Path>,
    candidate_path: Option<&Path>,
) -> Result<(VerifiedStepGraph, Option<ResolvedProfile>), Diagnostic> {
    if profile_path.is_some() && graph_path.is_some() {
        return Err(Diagnostic::caller_api(
            "graph_override",
            "at most one of --profile or --graph",
            "both provided",
            "cannot combine --profile and --graph simultaneously",
        ));
    }

    let (base_verified, resolved_profile) = if let Some(pp) = profile_path {
        let default_graph = extract_default_graph(package, default_graph_name)?;
        let prof = resolve_profile(pp, package.package_id(), &default_graph).map_err(|errs| {
            if let Some(caller_diag) = errs
                .diagnostics
                .iter()
                .find(|d| d.category == ErrorCategory::CallerApi)
            {
                caller_diag.clone()
            } else {
                Diagnostic::verify(
                    pp.display().to_string(),
                    "0 profile verification errors",
                    format!("{} errors", errs.len()),
                    errs.to_string(),
                )
            }
        })?;
        let verified = prof.verified_graph.clone();
        (verified, Some(prof))
    } else if let Some(gp) = graph_path {
        (load_verified_graph_file(gp)?, None)
    } else {
        let base = extract_default_graph(package, default_graph_name)?;
        let verified = verify(base).map_err(|errs| {
            Diagnostic::verify(
                "StepGraph",
                "0 verification errors",
                format!("{} errors", errs.len()),
                errs.to_string(),
            )
        })?;
        (verified, None)
    };

    if let Some(cp) = candidate_path {
        let cand = load_candidate_file(cp)?;
        let spliced = if let Some(ref prof) = resolved_profile {
            prof.apply_patch(&cand.op, &cand.patch)
        } else {
            apply_patch(base_verified.graph(), &cand.op, &cand.patch)
        }
        .map_err(|errs| {
            Diagnostic::verify(
                cp.display().to_string(),
                "valid spliceable OpCandidate",
                format!("{} errors", errs.len()),
                errs.to_string(),
            )
        })?;
        return Ok((spliced, resolved_profile));
    }

    Ok((base_verified, resolved_profile))
}

pub(super) fn extract_default_graph(
    package: &dyn ModelPackage,
    default_graph_name: &str,
) -> Result<StepGraph, Diagnostic> {
    let mut graphs = package.build_reference_graphs();
    graphs.remove(default_graph_name).ok_or_else(|| {
        Diagnostic::verify(
            format!("graphs.{default_graph_name}"),
            "declared reference graph",
            default_graph_name,
            "default reference graph missing",
        )
    })
}

pub(super) fn read_text_file(
    path: &Path,
    expected: &str,
    message: &str,
) -> Result<String, Diagnostic> {
    fs::read_to_string(path).map_err(|err| {
        Diagnostic::caller_api(
            path.display().to_string(),
            expected,
            err.to_string(),
            message,
        )
    })
}

pub(super) fn write_bytes_file(
    path: &Path,
    bytes: impl AsRef<[u8]>,
    expected: &str,
    message: &str,
) -> Result<(), Diagnostic> {
    fs::write(path, bytes).map_err(|err| {
        Diagnostic::caller_api(
            path.display().to_string(),
            expected,
            err.to_string(),
            message,
        )
    })
}

pub(super) fn load_verified_graph_file(path: &Path) -> Result<VerifiedStepGraph, Diagnostic> {
    let raw = read_text_file(
        path,
        "readable StepGraph JSON file",
        "failed to read StepGraph file",
    )?;
    let graph: StepGraph = serde_json::from_str(&raw).map_err(|err| {
        Diagnostic::verify(
            path.display().to_string(),
            "valid StepGraph JSON",
            err.to_string(),
            "failed to deserialize StepGraph JSON",
        )
    })?;
    verify(graph).map_err(|errs| {
        Diagnostic::verify(
            path.display().to_string(),
            "0 verification errors",
            format!("{} errors", errs.len()),
            errs.to_string(),
        )
    })
}

pub(super) fn load_candidate_file(path: &Path) -> Result<OpCandidate, Diagnostic> {
    let raw = read_text_file(
        path,
        "readable OpCandidate JSON file",
        "failed to read OpCandidate JSON file",
    )?;
    serde_json::from_str(&raw).map_err(|err| {
        Diagnostic::verify(
            path.display().to_string(),
            "valid OpCandidate JSON",
            err.to_string(),
            "failed to deserialize OpCandidate JSON",
        )
    })
}

pub(super) fn corpus_tier_to_baseline_tier(tier: CorpusTier) -> BaselineTier {
    match tier {
        CorpusTier::Smoke => BaselineTier::Smoke,
        CorpusTier::Standard => BaselineTier::Standard,
        CorpusTier::Custom => BaselineTier::Custom,
    }
}

pub(super) fn profile_fact_line(prof: &ResolvedProfile) -> FactLine {
    FactLine::new("profile", None)
        .field("name", &prof.name)
        .field("kind", prof.kind)
        .field("target_sm", &prof.target_sm)
}

pub(super) fn resolve_single_prompt(
    tokenizer: &dyn ModelTokenizer,
    args: &RunArgs,
) -> Result<Vec<u32>, Diagnostic> {
    if let Some(ref csv) = args.prompt_tokens {
        return parse_u32_csv(csv);
    }
    if let Some(ref text) = args.prompt {
        return tokenizer.encode_text(text);
    }
    Err(Diagnostic::caller_api(
        "run",
        "--prompt, --prompt-tokens, or --turns-json",
        "none provided",
        "run requires an input prompt",
    ))
}

pub(super) fn resolve_turns_input(
    tokenizer: &dyn ModelTokenizer,
    args: &RunArgs,
) -> Result<Vec<Vec<u32>>, Diagnostic> {
    if let Some(ref path) = args.turns_json {
        let raw = fs::read_to_string(path).map_err(|err| {
            Diagnostic::caller_api(
                path.display().to_string(),
                "readable turns JSON",
                err.to_string(),
                "failed to read --turns-json file",
            )
        })?;
        let turns: Vec<Vec<u32>> = serde_json::from_str(&raw).map_err(|err| {
            Diagnostic::verify(
                path.display().to_string(),
                "JSON array of token arrays Vec<Vec<u32>>",
                err.to_string(),
                "failed to parse --turns-json",
            )
        })?;
        return Ok(turns);
    }
    Ok(vec![resolve_single_prompt(tokenizer, args)?])
}

pub(super) fn resolve_diff_step_input(
    args: &DiffArgs,
    profile_a: Option<&ResolvedProfile>,
    profile_b: Option<&ResolvedProfile>,
) -> Result<(Vec<u32>, Vec<u32>), Diagnostic> {
    if let Some(ref csv) = args.prompt_tokens {
        return Ok((parse_u32_csv(csv)?, Vec::new()));
    }

    let baseline_target: Option<(PathBuf, Option<String>)> = if let Some(ref path) = args.baseline {
        Some((path.clone(), None))
    } else if let Some(prof) = profile_a.or(profile_b) {
        let tier_str = args.tier.as_deref().unwrap_or("smoke");
        let tier = BaselineTier::parse(tier_str)?;
        let locked = prof.baselines.get(&tier).ok_or_else(|| {
            Diagnostic::verify(
                format!("diff.profile.baselines.{tier}"),
                format!("frozen baseline entry for tier `{tier}` locked in profile"),
                "missing",
                "profile has no frozen baseline locked for the requested tier",
            )
        })?;
        Some((locked.path.clone(), Some(locked.sha256.clone())))
    } else {
        None
    };

    if let Some((base_path, expected_sha)) = baseline_target {
        let (baseline, _) = read_logits_baseline(&base_path, expected_sha.as_deref())?;
        let row = match &args.source {
            Some(src) => baseline
                .rows
                .iter()
                .find(|r| r.source == *src)
                .ok_or_else(|| {
                    Diagnostic::caller_api(
                        "diff.source",
                        "source id present in .logits baseline",
                        src,
                        "requested source id not found in baseline",
                    )
                })?,
            None => baseline.rows.first().ok_or_else(|| {
                Diagnostic::verify(
                    base_path.display().to_string(),
                    "at least 1 baseline row",
                    "0 rows",
                    ".logits baseline contains no conversation rows",
                )
            })?,
        };
        if args.step_index > row.output.len() {
            return Err(Diagnostic::caller_api(
                "diff.step_index",
                format!("0..={}", row.output.len()),
                args.step_index.to_string(),
                "requested step_index exceeds baseline row output length",
            ));
        }
        return Ok((row.prompt.clone(), row.output[..args.step_index].to_vec()));
    }

    Err(Diagnostic::caller_api(
        "diff",
        "--prompt-tokens, --baseline, or a profile with frozen baselines",
        "none provided",
        "diff requires --prompt-tokens, --baseline, or a profile with frozen baselines to define the target step",
    ))
}

pub(super) fn parse_u32_csv(raw: &str) -> Result<Vec<u32>, Diagnostic> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: u32 = trimmed.parse().map_err(|err| {
            Diagnostic::caller_api(
                "prompt_tokens",
                "comma-separated u32 integers",
                format!("{trimmed} ({err})"),
                "failed to parse token integer",
            )
        })?;
        out.push(val);
    }
    if out.is_empty() {
        return Err(Diagnostic::caller_api(
            "prompt_tokens",
            "at least 1 token integer",
            "empty list",
            "prompt token list must not be empty",
        ));
    }
    Ok(out)
}

pub(super) fn parse_usize_csv(raw: &str) -> Result<Vec<usize>, Diagnostic> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: usize = trimmed.parse().map_err(|err| {
            Diagnostic::caller_api(
                "dump_calls",
                "comma-separated usize call indices",
                format!("{trimmed} ({err})"),
                "failed to parse call index",
            )
        })?;
        out.push(val);
    }
    Ok(out)
}

pub(super) fn write_f32_bin(path: &Path, values: &[f32]) -> Result<(), Diagnostic> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            Diagnostic::caller_api(
                parent.display().to_string(),
                "creatable directory",
                err.to_string(),
                "failed to create output directory for logits dump",
            )
        })?;
    }
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    write_bytes_file(
        path,
        raw,
        "writable logits dump path",
        "failed to write raw f32 logits binary",
    )
}
