//! `makos run` subcommand implementation (single-turn and multi-turn VeriCache execution).

use std::fs;
use std::time::Instant;

use makos_contract::SamplingParams;
use makos_runtime::{GpuModelRunner, ModelRuntimeBundle, VeriCacheRunConfig};
use makos_verify::{CommandReport, FactLine, Verdict, VerifyError};

use crate::ModelTokenizer;
use crate::debug_driver::dump_prompt_call_tensors;

use super::RunArgs;
use super::resolve::{
    parse_usize_csv, profile_fact_line, resolve_command_graph, resolve_single_prompt,
    resolve_turns_input, write_bytes_file, write_f32_bin,
};

pub(super) fn exec_run(
    bundle: &ModelRuntimeBundle,
    tokenizer: &dyn ModelTokenizer,
    args: &RunArgs,
    eager: bool,
    start: Instant,
) -> Result<CommandReport, VerifyError> {
    let (verified, resolved_profile) = resolve_command_graph(
        bundle.package.as_ref(),
        &bundle.default_graph_name,
        args.profile.as_deref(),
        args.graph.as_deref(),
        args.candidate.as_deref(),
    )?;

    if let Some(ref export_path) = args.export_graph {
        let graph_digest = verified.digest_hex();
        let json = serde_json::to_string_pretty(verified.graph()).map_err(|err| {
            VerifyError::verify(
                "export_graph",
                "serializable StepGraph",
                err.to_string(),
                "failed to serialize StepGraph",
            )
        })?;
        if let Some(parent) = export_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|err| {
                VerifyError::caller_api(
                    parent.display().to_string(),
                    "creatable directory",
                    err.to_string(),
                    "failed to create export_graph parent dir",
                )
            })?;
        }
        write_bytes_file(
            export_path,
            json,
            "writable path",
            "failed to write exported StepGraph JSON",
        )?;
        if args.prompt.is_none() && args.prompt_tokens.is_none() && args.turns_json.is_none() {
            let ms = start.elapsed().as_millis() as u64;
            let mut facts = Vec::new();
            if let Some(ref prof) = resolved_profile {
                facts.push(profile_fact_line(prof));
            }
            facts.push(
                FactLine::new("export_graph", Some(ms))
                    .field("path", export_path.display())
                    .field("programs", verified.graph().programs.len())
                    .field("graph_digest", &graph_digest),
            );
            return Ok(CommandReport {
                command: "run".to_owned(),
                verdict: Verdict::Pass,
                summary: format!("exported verified StepGraph to {}", export_path.display()),
                facts,
                total_duration_ms: Some(ms),
                details: serde_json::json!({
                    "export_graph": export_path,
                    "graph_digest": graph_digest,
                }),
            });
        }
    }

    eprintln!("[makos] loading model engine (eager={eager})...");
    let load_t0 = Instant::now();
    let mut side = GpuModelRunner::load(bundle, Some(verified), eager)?;
    let load_ms = load_t0.elapsed().as_millis() as u64;

    let sampling = SamplingParams {
        temperature: args.temperature,
        top_p: 1.0,
        top_k: 0,
        seed: args.seed,
    };

    // Multi-turn VeriCache mode when `--vericache-dram-frames` is specified.
    if let Some(dram_frames) = args.vericache_dram_frames {
        let turns = resolve_turns_input(tokenizer, args)?;
        let vc_cfg = VeriCacheRunConfig {
            dram_frames,
            per_seq_dram_frames: args.vericache_per_seq_dram_frames,
            nvme_dir: args.vericache_nvme_dir.clone(),
            nvme_frames: args.vericache_nvme_frames,
            per_seq_nvme_frames: args.vericache_per_seq_nvme_frames,
            tenant_id: args.vericache_tenant.clone(),
            evict_gpu_between_turns: args.evict_gpu_between_turns,
        };
        let run_t0 = Instant::now();
        let vc_rep =
            side.run_multi_turn_with_vericache(&turns, args.max_tokens, &sampling, &vc_cfg)?;
        let run_ms = run_t0.elapsed().as_millis() as u64;
        let total_ms = start.elapsed().as_millis() as u64;

        let mut facts = Vec::new();
        if let Some(ref prof) = resolved_profile {
            facts.push(profile_fact_line(prof));
        }
        facts.push(FactLine::new("load", Some(load_ms)).field("eager", eager));
        facts.push(
            FactLine::new("vericache", Some(run_ms))
                .field("frame_bytes", vc_rep.frame_size_bytes)
                .field("dram_frames", vc_rep.dram_frames)
                .field("nvme_frames", vc_rep.nvme_frames)
                .field("dram_hits", vc_rep.total_dram_hits)
                .field("nvme_hits", vc_rep.total_nvme_hits)
                .field("published", vc_rep.total_published_chunks),
        );
        for t in &vc_rep.turns {
            facts.push(
                FactLine::new("turn", None)
                    .field("idx", t.turn_index)
                    .field("prompt_len", t.prompt_len)
                    .field("hydrated_tokens", t.hydrated_tokens)
                    .field("dram_hits", t.dram_hit_pages)
                    .field("nvme_hits", t.nvme_hit_pages)
                    .field("output_len", t.output_tokens.len()),
            );
        }

        let details = serde_json::to_value(&vc_rep).unwrap_or(serde_json::Value::Null);
        return Ok(CommandReport {
            command: "run".to_owned(),
            verdict: Verdict::Pass,
            summary: format!(
                "completed {} turns (dram_hits={}, nvme_hits={})",
                vc_rep.turns.len(),
                vc_rep.total_dram_hits,
                vc_rep.total_nvme_hits
            ),
            facts,
            total_duration_ms: Some(total_ms),
            details,
        });
    }

    let prompt_toks = resolve_single_prompt(tokenizer, args)?;
    let run_t0 = Instant::now();
    let mut dumped_calls = Vec::new();
    let mut dumped_logits = None;

    if let Some(ref dump_dir) = args.dump_call_tensors {
        let call_indices = parse_usize_csv(args.dump_calls.as_deref().unwrap_or(""))?;
        let (logits, dumps) =
            dump_prompt_call_tensors(&mut side, &prompt_toks, dump_dir, &call_indices)?;
        dumped_calls = dumps;
        dumped_logits = Some(logits);
    }

    let turn_out = side.run_single_turn(&prompt_toks, args.max_tokens, &sampling)?;
    let run_ms = run_t0.elapsed().as_millis() as u64;

    if let Some(ref logits_path) = args.dump_logits {
        let logits_ref = dumped_logits
            .as_deref()
            .unwrap_or(turn_out.first_step_logits.as_slice());
        write_f32_bin(logits_path, logits_ref)?;
    }

    let decoded_text = tokenizer.decode_tokens(&turn_out.output_tokens)?;
    let total_ms = start.elapsed().as_millis() as u64;

    let mut facts = Vec::new();
    if let Some(ref prof) = resolved_profile {
        facts.push(profile_fact_line(prof));
    }
    facts.push(FactLine::new("load", Some(load_ms)).field("eager", eager));
    facts.push(
        FactLine::new("generate", Some(run_ms))
            .field("prompt_len", turn_out.prompt_len)
            .field("output_len", turn_out.output_tokens.len())
            .field(
                "top1",
                turn_out.first_step_top5_ids.first().copied().unwrap_or(0),
            ),
    );
    if !dumped_calls.is_empty() {
        facts.push(FactLine::new("call_dumps", None).field("count", dumped_calls.len()));
    }

    Ok(CommandReport {
        command: "run".to_owned(),
        verdict: Verdict::Pass,
        summary: format!(
            "generated {} tokens from {} prompt tokens",
            turn_out.output_tokens.len(),
            turn_out.prompt_len
        ),
        facts,
        total_duration_ms: Some(total_ms),
        details: serde_json::json!({
            "prompt": prompt_toks,
            "output_tokens": turn_out.output_tokens,
            "output_text": decoded_text,
            "first_step_top5_ids": turn_out.first_step_top5_ids,
            "first_step_top5_logprobs": turn_out.first_step_top5_logprobs,
            "dumped_calls": dumped_calls,
        }),
    })
}
