//! Multi-turn `VeriCache` (GPU HBM -> Host DRAM -> Local NVMe) prefix caching session driver.

use std::path::PathBuf;

use makos_contract::{SamplingParams, log_softmax_top_k, sample_from_logits_with_params};
use makos_pool::{Denied, PAGED_ARENA, PER_SEQ_ARENA, PoolError, TierKind, recommended_frame_size};
use makos_step::Diagnostic;
use serde::{Deserialize, Serialize};

use crate::cache_ops::{
    ensure_nvme_staging_slot, evict_all_cold_pages_and_wipe_vmm, prepare_gpu_capacity,
};
use crate::runner::{GpuModelRunner, map_pool_err};
use crate::state_layout::StateRuntimeLayout;

/// Configuration for optional `VeriCache` Host DRAM + Local NVMe prefix caching during `run`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VeriCacheRunConfig {
    pub dram_frames: u32,
    #[serde(default)]
    pub per_seq_dram_frames: Option<u32>,
    pub nvme_dir: Option<PathBuf>,
    pub nvme_frames: u32,
    #[serde(default)]
    pub per_seq_nvme_frames: Option<u32>,
    pub tenant_id: String,
    /// When `true`, demotes cold GPU blocks to DRAM / NVMe then wipes GPU VMM pages and slots
    /// between turns so subsequent turns must rehydrate strictly from `VeriCache` DRAM / NVMe.
    pub evict_gpu_between_turns: bool,
}

/// Output of one turn executed via [`GpuModelRunner::run_single_turn`] or
/// [`GpuModelRunner::run_multi_turn_with_vericache`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunTurnOutput {
    pub turn_index: usize,
    pub prompt_len: usize,
    pub hydrated_tokens: usize,
    pub dram_hit_pages: usize,
    pub nvme_hit_pages: usize,
    pub published_pages: usize,
    pub output_tokens: Vec<u32>,
    pub first_step_top5_ids: Vec<u32>,
    pub first_step_top5_logprobs: Vec<f32>,
    #[serde(skip)]
    pub first_step_logits: Vec<f32>,
}

/// Aggregate report returned by [`GpuModelRunner::run_multi_turn_with_vericache`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiTurnVeriCacheReport {
    pub frame_size_bytes: usize,
    pub dram_frames: u32,
    pub nvme_frames: u32,
    pub total_dram_hits: usize,
    pub total_nvme_hits: usize,
    pub total_published_chunks: usize,
    pub turns: Vec<RunTurnOutput>,
}

impl GpuModelRunner<'_> {
    /// Executes a sequence of multi-turn prompts backed directly by a resident multi-arena
    /// `VeriCache` session (`PAGED_ARENA` + `PER_SEQ_ARENA`, GPU HBM -> Host DRAM -> Local NVMe).
    pub fn run_multi_turn_with_vericache(
        &mut self,
        turns: &[Vec<u32>],
        max_output_tokens: usize,
        sampling: &SamplingParams,
        vc_cfg: &VeriCacheRunConfig,
    ) -> Result<MultiTurnVeriCacheReport, Diagnostic> {
        if turns.is_empty() {
            return Err(Diagnostic::caller_api(
                "run_multi_turn_with_vericache.turns",
                "at least 1 conversation turn",
                "0 turns",
                "multi-turn VeriCache session requires at least one turn",
            ));
        }
        let Some(primary_tpp) = self.state_layout.primary_tpp else {
            return Err(Diagnostic::verify(
                "state_specs",
                "at least 1 Paged state spec for VeriCache prefix caching",
                "0 Paged states",
                "model declares no Paged state for prefix caching",
            ));
        };

        let frame_size = recommended_frame_size(&self.state_layout.specs).map_err(map_pool_err)?;
        let (turn_pool, _ns) = self.state_layout.build_pool(
            self.bundle.kv_pool_pages,
            self.bundle.per_seq_slots,
            &self.bundle.layout_tag,
            &vc_cfg.tenant_id,
        )?;
        let cache_cfg = StateRuntimeLayout::build_cache_config_with_per_seq(
            vc_cfg.dram_frames.max(1),
            vc_cfg.per_seq_dram_frames,
            vc_cfg.nvme_dir.as_deref(),
            vc_cfg.nvme_frames,
            vc_cfg.per_seq_nvme_frames,
        )?;

        let resident = self.engine.resident_arc();
        let has_per_seq = !self.state_layout.per_seq_states.is_empty();
        let mut total_dram_hits = 0usize;
        let mut total_nvme_hits = 0usize;
        let mut total_published_chunks = 0usize;
        let mut turn_outputs = Vec::with_capacity(turns.len());

        resident.with_cache_session(cache_cfg, |session| {
            let compute_stream = session.register_engine_compute_stream(&self.engine)?;

            for (turn_idx, prompt) in turns.iter().enumerate() {
                if prompt.is_empty() {
                    return Err(Diagnostic::caller_api(
                        format!("turns[{turn_idx}]"),
                        "non-empty turn prompt",
                        "0 tokens",
                        "turn prompt must not be empty",
                    ));
                }
                let max_len = prompt.len().saturating_add(max_output_tokens);
                if max_len > self.max_context_tokens {
                    return Err(Diagnostic::caller_api(
                        format!("turns[{turn_idx}].len"),
                        format!("<= {}", self.max_context_tokens),
                        max_len.to_string(),
                        "turn prompt + max_output_tokens exceeds max_context_tokens",
                    ));
                }

                // Leave at least 1 trailing token un-hydrated so the model computes exact
                // next-token logits at `prompt.len() - 1`.
                const MAX_HYDRATE_RETRIES: usize = 3;
                let max_hydrate_tokens = prompt.len().saturating_sub(1);
                let mut hyd_opt = None;
                for attempt in 0..MAX_HYDRATE_RETRIES {
                    // Ensure at least one DRAM staging slot when NVMe is configured so 2-hop
                    // NVMe -> DRAM -> GPU hydration streams cleanly alongside resident DRAM hits.
                    ensure_nvme_staging_slot(session, PAGED_ARENA)?;
                    if has_per_seq {
                        ensure_nvme_staging_slot(session, PER_SEQ_ARENA)?;
                    }
                    match turn_pool.hydrate_from_cache(
                        session.cache_mut(),
                        None,
                        prompt,
                        max_hydrate_tokens,
                        max_len,
                        Some(compute_stream),
                    ) {
                        Ok(h) => {
                            hyd_opt = Some(h);
                            break;
                        }
                        Err(PoolError::Denied(Denied::Busy {
                            needed_pages,
                            needed_slots,
                            ..
                        })) if attempt + 1 < MAX_HYDRATE_RETRIES => {
                            prepare_gpu_capacity(session, needed_pages, needed_slots)?;
                        }
                        Err(err) => return Err(map_pool_err(err)),
                    }
                }
                let hyd = hyd_opt.ok_or_else(|| {
                    Diagnostic::caller_api(
                        "run_multi_turn_with_vericache",
                        "hydrated lease within retry bound",
                        "exhausted retries",
                        "state pool hydration retries exhausted",
                    )
                })?;

                let mut dram_hits_turn = 0usize;
                let mut nvme_hits_turn = 0usize;
                for tier in hyd.hit_tiers.into_iter().flatten() {
                    match tier {
                        TierKind::Dram => dram_hits_turn += 1,
                        TierKind::Nvme => nvme_hits_turn += 1,
                        TierKind::Gpu => {}
                    }
                }
                match hyd.per_seq_hit_tier {
                    Some(TierKind::Dram) => dram_hits_turn += 1,
                    Some(TierKind::Nvme) => nvme_hits_turn += 1,
                    _ => {}
                }

                let hydrated_tokens = hyd.hydrated_tokens;
                let mut lease = hyd.lease;
                let copy_plan = hyd.copy_plan;
                let mut used_slots = std::collections::BTreeSet::new();
                if let Some((src_sid, dst_sid)) = copy_plan.slot_copy {
                    used_slots.insert(src_sid);
                    used_slots.insert(dst_sid);
                }
                if let Some(sid) = lease.slot_id() {
                    used_slots.insert(sid);
                }
                lease.set_in_flight_stream(Some(compute_stream));
                self.engine.apply_copy_plan_async(&copy_plan)?;
                if !copy_plan.pinned_sources.is_empty() {
                    let copy_sync = session.record_engine_compute_sync(compute_stream)?;
                    session.record_copy_plan_reads(&copy_plan, copy_sync)?;
                }
                // Release copy-plan source pins immediately after recording the compute-stream
                // read watermark so Observed Reclamation can evict/reclaim them cleanly.
                drop(copy_plan);

                total_dram_hits += dram_hits_turn;
                total_nvme_hits += nvme_hits_turn;

                let mut published_turn = 0usize;
                let full_prompt_tokens = (prompt.len() / primary_tpp) * primary_tpp;
                let first_logits = if has_per_seq
                    && full_prompt_tokens > hydrated_tokens
                    && full_prompt_tokens < prompt.len()
                {
                    // Ingest up to the exact full-page boundary first so PerSeq state is frozen
                    // natively on GPU aligned with the last full KV page.
                    let _ = self.ingest_prompt_chunks(
                        &mut lease,
                        &prompt[..full_prompt_tokens],
                        hydrated_tokens,
                    )?;
                    let shared_before = lease.shared_pages();
                    let (ckpt, ckpt_plan) = match turn_pool.checkpoint(
                        session.cache_mut(),
                        &mut lease,
                        Some(compute_stream),
                    ) {
                        Ok(pair) => pair,
                        Err(PoolError::Denied(Denied::Busy {
                            needed_pages,
                            needed_slots,
                            ..
                        })) => {
                            prepare_gpu_capacity(session, needed_pages, needed_slots)?;
                            turn_pool
                                .checkpoint(session.cache_mut(), &mut lease, Some(compute_stream))
                                .map_err(map_pool_err)?
                        }
                        Err(err) => return Err(map_pool_err(err)),
                    };
                    if let Some(sid) = ckpt.slot_id() {
                        used_slots.insert(sid);
                    }
                    let has_ckpt_slot = ckpt.has_slot();
                    self.engine.apply_copy_plan_async(&ckpt_plan)?;
                    let snap_sync = session.record_engine_compute_sync(compute_stream)?;
                    ckpt.record_read(session.cache_mut(), snap_sync);
                    session.record_copy_plan_reads(&ckpt_plan, snap_sync)?;
                    drop(ckpt);
                    drop(ckpt_plan);
                    published_turn += lease.shared_pages().saturating_sub(shared_before)
                        + usize::from(has_ckpt_slot);
                    self.ingest_prompt_chunks(&mut lease, prompt, full_prompt_tokens)?
                } else {
                    let logits = self.ingest_prompt_chunks(&mut lease, prompt, hydrated_tokens)?;
                    if has_per_seq
                        && prompt.len().is_multiple_of(primary_tpp)
                        && prompt.len() > hydrated_tokens
                    {
                        let shared_before = lease.shared_pages();
                        let (ckpt, ckpt_plan) = match turn_pool.checkpoint(
                            session.cache_mut(),
                            &mut lease,
                            Some(compute_stream),
                        ) {
                            Ok(pair) => pair,
                            Err(PoolError::Denied(Denied::Busy {
                                needed_pages,
                                needed_slots,
                                ..
                            })) => {
                                prepare_gpu_capacity(session, needed_pages, needed_slots)?;
                                turn_pool
                                    .checkpoint(
                                        session.cache_mut(),
                                        &mut lease,
                                        Some(compute_stream),
                                    )
                                    .map_err(map_pool_err)?
                            }
                            Err(err) => return Err(map_pool_err(err)),
                        };
                        if let Some(sid) = ckpt.slot_id() {
                            used_slots.insert(sid);
                        }
                        let has_ckpt_slot = ckpt.has_slot();
                        self.engine.apply_copy_plan_async(&ckpt_plan)?;
                        let snap_sync = session.record_engine_compute_sync(compute_stream)?;
                        ckpt.record_read(session.cache_mut(), snap_sync);
                        session.record_copy_plan_reads(&ckpt_plan, snap_sync)?;
                        drop(ckpt);
                        drop(ckpt_plan);
                        published_turn += lease.shared_pages().saturating_sub(shared_before)
                            + usize::from(has_ckpt_slot);
                    }
                    logits
                };
                let top5 = log_softmax_top_k(&first_logits, 5)?;

                // Freeze newly completed full prompt pages directly in place in VeriCache.
                published_turn += turn_pool
                    .seal_full_pages(session.cache_mut(), &mut lease, Some(compute_stream))
                    .map_err(map_pool_err)?;
                let _ = session.poll()?;

                // Generate turn output tokens.
                let eos = &self.bundle.eos_token_ids;
                let mut output_tokens = Vec::with_capacity(max_output_tokens);
                let mut filled_tokens = prompt.to_vec();
                if let Some(sid) = lease.slot_id() {
                    used_slots.insert(sid);
                }
                let mut cur_logits = first_logits.clone();
                for step_idx in 0..max_output_tokens {
                    let tok = sample_from_logits_with_params(
                        &cur_logits,
                        sampling,
                        ((turn_idx as u64) << 32) | (step_idx as u64),
                    )?;
                    output_tokens.push(tok);
                    if eos.contains(&tok) || step_idx + 1 == max_output_tokens {
                        break;
                    }
                    let pos = prompt.len() + step_idx;
                    let batch = self.build_single_token_batch(&[&lease], &[tok], &[pos as u32]);
                    let mut rows = self.exec_batch_logits(&batch)?;
                    lease.advance_filled_tokens(&[tok]).map_err(map_pool_err)?;
                    filled_tokens.push(tok);
                    let shared_before = lease.shared_pages();
                    if has_per_seq && filled_tokens.len().is_multiple_of(primary_tpp) {
                        let ckpt_res = match turn_pool.checkpoint(
                            session.cache_mut(),
                            &mut lease,
                            Some(compute_stream),
                        ) {
                            Ok(pair) => Some(pair),
                            Err(PoolError::Denied(Denied::Busy {
                                needed_pages,
                                needed_slots,
                                ..
                            })) => {
                                prepare_gpu_capacity(session, needed_pages, needed_slots)?;
                                turn_pool
                                    .checkpoint(
                                        session.cache_mut(),
                                        &mut lease,
                                        Some(compute_stream),
                                    )
                                    .ok()
                            }
                            Err(_) => None,
                        };
                        if let Some((ckpt, ckpt_plan)) = ckpt_res {
                            if let Some(sid) = ckpt.slot_id() {
                                used_slots.insert(sid);
                            }
                            let has_ckpt_slot = ckpt.has_slot();
                            self.engine.apply_copy_plan_async(&ckpt_plan)?;
                            let snap_sync = session.record_engine_compute_sync(compute_stream)?;
                            ckpt.record_read(session.cache_mut(), snap_sync);
                            session.record_copy_plan_reads(&ckpt_plan, snap_sync)?;
                            drop(ckpt);
                            drop(ckpt_plan);
                            published_turn += lease.shared_pages().saturating_sub(shared_before)
                                + usize::from(has_ckpt_slot);
                        }
                    }
                    cur_logits = rows.pop().ok_or_else(|| {
                        Diagnostic::cuda_driver(
                            "exec_batch_logits",
                            "1 row",
                            "0 rows",
                            "missing logits row",
                        )
                    })?;
                }

                // Freeze newly formed full pages across prompt + generated response.
                published_turn += turn_pool
                    .seal_full_pages(session.cache_mut(), &mut lease, Some(compute_stream))
                    .map_err(map_pool_err)?;
                total_published_chunks += published_turn;

                // Record read watermark and retire in-flight seals before optional cascade.
                let read_sync = session.record_engine_compute_sync(compute_stream)?;
                lease.record_read(session.cache_mut(), read_sync);
                self.engine.synchronize_compute()?;
                let _ = session.poll()?;

                let wipe_pages = lease.page_table().to_vec();
                if let Some(sid) = lease.slot_id() {
                    used_slots.insert(sid);
                }
                let wipe_slots: Vec<u32> = used_slots.into_iter().collect();
                drop(lease);
                let _ = session.poll()?;

                if vc_cfg.evict_gpu_between_turns {
                    let _ = evict_all_cold_pages_and_wipe_vmm(session, &wipe_pages, &wipe_slots)?;
                    let _ = session.poll()?;
                }

                turn_outputs.push(RunTurnOutput {
                    turn_index: turn_idx,
                    prompt_len: prompt.len(),
                    hydrated_tokens,
                    dram_hit_pages: dram_hits_turn,
                    nvme_hit_pages: nvme_hits_turn,
                    published_pages: published_turn,
                    output_tokens,
                    first_step_top5_ids: top5.top_ids,
                    first_step_top5_logprobs: top5.top_logprobs,
                    first_step_logits: first_logits,
                });
            }
            Ok(())
        })?;

        Ok(MultiTurnVeriCacheReport {
            frame_size_bytes: frame_size,
            dram_frames: vc_cfg.dram_frames,
            nvme_frames: if vc_cfg.nvme_dir.is_some() {
                vc_cfg.nvme_frames
            } else {
                0
            },
            total_dram_hits,
            total_nvme_hits,
            total_published_chunks,
            turns: turn_outputs,
        })
    }
}
