//! `veriengine run` subcommand implementation (single-turn and multi-turn VeriCache execution).

use std::time::Instant;

use veriengine_contract::SamplingParams;
use veriengine_runtime::{
    ClusterRunner, ModelRuntimeBundle, VeriCacheRunConfig, load_gpu_model_runner_on_device,
};
use veriengine_step::Diagnostic;
use veriengine_verify::{CommandReport, FactLine, Verdict};

use crate::ModelTokenizer;
use crate::debug_driver::dump_prompt_call_tensors;

use super::resolve::{
    parse_usize_csv, profile_fact_line, resolve_single_prompt, resolve_target_graph,
    resolve_turns_input, write_f32_bin,
};
use super::{RunArgs, effective_single_device, resolve_cli_topology};

pub(super) fn exec_run(
    bundle: &ModelRuntimeBundle,
    tokenizer: &dyn ModelTokenizer,
    args: &RunArgs,
    eager: bool,
    devices: &[i32],
    groups: &[String],
    start: Instant,
) -> Result<CommandReport, Diagnostic> {
    let (verified, resolved_profile) = resolve_target_graph(bundle.package.as_ref(), &args.target)?;
    let effective_topo = resolve_cli_topology(bundle, verified.graph(), devices, groups)?;

    let sampling = SamplingParams {
        temperature: args.temperature,
        top_p: 1.0,
        top_k: 0,
        seed: args.seed,
    };

    if let Some(topo) = effective_topo {
        let prompt_toks = resolve_single_prompt(tokenizer, args)?;
        eprintln!(
            "[veriengine] loading distributed cluster (world_size={}, eager={eager})...",
            topo.world_size()
        );
        let load_t0 = Instant::now();
        let mut cluster =
            ClusterRunner::load_with_topology(bundle, Some(topo), Some(verified), eager)?;
        let load_ms = load_t0.elapsed().as_millis() as u64;
        let run_t0 = Instant::now();
        let turn_out = cluster.run_single_turn(&prompt_toks, args.max_tokens, &sampling)?;
        let run_ms = run_t0.elapsed().as_millis() as u64;
        if let Some(ref logits_path) = args.dump_logits {
            write_f32_bin(logits_path, turn_out.first_step_logits.as_slice())?;
        }
        let decoded_text = tokenizer.decode_tokens(&turn_out.output_tokens)?;
        let total_ms = start.elapsed().as_millis() as u64;
        let mut facts = Vec::new();
        if let Some(ref prof) = resolved_profile {
            facts.push(profile_fact_line(prof));
        }
        facts.push(
            FactLine::new("load", Some(load_ms))
                .field("eager", eager)
                .field("world_size", cluster.world_size()),
        );
        facts.push(
            FactLine::new("generate", Some(run_ms))
                .field("prompt_len", turn_out.prompt_len)
                .field("output_len", turn_out.output_tokens.len())
                .field(
                    "top1",
                    turn_out.first_step_top5_ids.first().copied().unwrap_or(0),
                ),
        );
        return Ok(CommandReport {
            command: "run".to_owned(),
            verdict: Verdict::Pass,
            summary: format!(
                "generated {} tokens from {} prompt tokens across {} GPUs",
                turn_out.output_tokens.len(),
                turn_out.prompt_len,
                cluster.world_size()
            ),
            facts,
            total_duration_ms: Some(total_ms),
            details: serde_json::json!({
                "world_size": cluster.world_size(),
                "prompt": prompt_toks,
                "output_tokens": turn_out.output_tokens,
                "output_text": decoded_text,
                "first_step_top5_ids": turn_out.first_step_top5_ids,
                "first_step_top5_logprobs": turn_out.first_step_top5_logprobs,
            }),
        });
    }

    eprintln!("[veriengine] loading model engine (eager={eager})...");
    let load_t0 = Instant::now();
    let device = effective_single_device(bundle, devices);
    let mut side = load_gpu_model_runner_on_device(bundle, Some(verified), eager, device)?;
    let load_ms = load_t0.elapsed().as_millis() as u64;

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
