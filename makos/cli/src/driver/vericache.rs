//! Multi-turn `VeriCache` (GPU HBM -> Host DRAM -> Local NVMe) prefix caching session driver.

use std::fs;
use std::path::PathBuf;

use makos_cuda::{CudaError, ResidentCacheConfig, ResidentCacheSession};
use makos_pool::{
    HitLocation, KeyNamespace, ObjectKey, Pool, PoolConfig, PrefixHasher, layout_fingerprint,
    recommended_frame_size,
};
use makos_verify::{RecordSampling, VerifyError, log_softmax_top_k, sample_from_logits};
use serde::{Deserialize, Serialize};

use super::{GpuModelRunner, map_cuda_err, map_pool_err, verify_to_cuda_err};

/// Configuration for optional `VeriCache` Host DRAM + Local NVMe prefix caching during `run`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VeriCacheRunConfig {
    pub dram_frames: u32,
    pub nvme_dir: Option<PathBuf>,
    pub nvme_frames: u32,
    pub tenant_id: String,
    /// When `true`, publishes computed pages then wipes GPU VMM pages and drops leases between
    /// turns so subsequent turns must rehydrate strictly from `VeriCache` DRAM / NVMe.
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
    /// Executes a sequence of multi-turn prompts backed directly by a resident `VeriCache`
    /// external-VMM `PageLedger` (GPU HBM -> Host DRAM -> optional Local NVMe cascade).
    pub fn run_multi_turn_with_vericache(
        &mut self,
        turns: &[Vec<u32>],
        max_output_tokens: usize,
        sampling: &RecordSampling,
        vc_cfg: &VeriCacheRunConfig,
    ) -> Result<MultiTurnVeriCacheReport, VerifyError> {
        if turns.is_empty() {
            return Err(VerifyError::caller_api(
                "run_multi_turn_with_vericache.turns",
                "at least 1 conversation turn",
                "0 turns",
                "multi-turn VeriCache session requires at least one turn",
            ));
        }
        if self.paged_states.is_empty() {
            return Err(VerifyError::verify(
                "state_specs",
                "at least 1 Paged state spec for VeriCache prefix caching",
                "0 Paged states",
                "model declares no Paged state for prefix caching",
            ));
        }

        let frame_size = recommended_frame_size(&self.specs).map_err(map_pool_err)?;
        let fp = layout_fingerprint(&self.specs, &self.bundle.layout_tag).map_err(map_pool_err)?;
        let ns = KeyNamespace::new(&vc_cfg.tenant_id, fp).map_err(map_pool_err)?;
        let pool_cfg = PoolConfig::from_specs(
            &self.specs,
            self.bundle.kv_pool_pages,
            self.bundle.per_seq_slots,
        )
        .map_err(map_pool_err)?;
        let turn_pool = Pool::new(pool_cfg, ns.clone()).map_err(map_pool_err)?;

        let mut cache_cfg = ResidentCacheConfig::new(vc_cfg.dram_frames);
        if let Some(ref nvme_dir) = vc_cfg.nvme_dir {
            fs::create_dir_all(nvme_dir).map_err(|err| {
                VerifyError::caller_api(
                    nvme_dir.display().to_string(),
                    "creatable NVMe cache directory",
                    err.to_string(),
                    "failed to create VeriCache NVMe directory",
                )
            })?;
            cache_cfg = cache_cfg.with_nvme(nvme_dir, vc_cfg.nvme_frames);
        }

        let resident = self.engine.resident_arc();
        let mut total_dram_hits = 0usize;
        let mut total_nvme_hits = 0usize;
        let mut total_published_chunks = 0usize;
        let mut turn_outputs = Vec::with_capacity(turns.len());

        let primary_tpp = self.paged_states[0].1 as usize;
        for &(_, tpp) in &self.paged_states[1..] {
            if tpp as usize != primary_tpp {
                return Err(VerifyError::verify(
                    "state_specs.tokens_per_page",
                    format!("uniform tokens_per_page={primary_tpp}"),
                    tpp.to_string(),
                    "all Paged states must share tokens_per_page",
                ));
            }
        }

        resident
            .with_cache_session(cache_cfg, |session| {
                let compute_stream = session.register_engine_compute_stream(&self.engine)?;

                for (turn_idx, prompt) in turns.iter().enumerate() {
                    if prompt.is_empty() {
                        return Err(CudaError::caller_api(
                            format!("turns[{turn_idx}]"),
                            "non-empty turn prompt",
                            "0 tokens",
                            "turn prompt must not be empty",
                        ));
                    }
                    let max_len = prompt.len().saturating_add(max_output_tokens);
                    if max_len > self.max_context_tokens {
                        return Err(CudaError::caller_api(
                            format!("turns[{turn_idx}].len"),
                            format!("<= {}", self.max_context_tokens),
                            max_len.to_string(),
                            "turn prompt + max_output_tokens exceeds max_context_tokens",
                        ));
                    }

                    let layout = VeriCacheLayout {
                        ns: &ns,
                        tpp: primary_tpp,
                        frame_size,
                    };
                    // Leave at least 1 trailing token un-hydrated so the model computes exact
                    // next-token logits at `prompt.len() - 1`.
                    let max_hydratable_pages = prompt.len().saturating_sub(1) / primary_tpp;
                    let (target_hydrate_pages, per_seq_hit_keys) = probe_cached_prefix(
                        session,
                        &resident,
                        &layout,
                        &self.per_seq_states,
                        prompt,
                        max_hydratable_pages,
                    )?;

                    let mut dram_hits_turn = 0usize;
                    let mut nvme_hits_turn = 0usize;

                    // Fetch PerSeq blobs into host memory BEFORE promoting KV pages so DRAM
                    // evictions caused by KV hydration cannot evict probed PerSeq chunks.
                    let mut fetched_per_seq: Vec<(String, Vec<u8>)> =
                        Vec::with_capacity(per_seq_hit_keys.len());
                    let mut effective_hydrate_pages = target_hydrate_pages;
                    if target_hydrate_pages > 0 && !per_seq_hit_keys.is_empty() {
                        let mut all_fetched = true;
                        for (state_name, keys) in &per_seq_hit_keys {
                            if let Some(blob) =
                                session.fetch_per_seq_slot_bytes(state_name, keys)?
                            {
                                for hit in blob.hits {
                                    match hit.location {
                                        HitLocation::LocalDram => dram_hits_turn += 1,
                                        HitLocation::LocalNvme => nvme_hits_turn += 1,
                                        _ => {}
                                    }
                                }
                                fetched_per_seq.push((state_name.clone(), blob.bytes));
                            } else {
                                all_fetched = false;
                                break;
                            }
                        }
                        if !all_fetched {
                            fetched_per_seq.clear();
                            effective_hydrate_pages = 0;
                        }
                    }

                    let hyd = turn_pool
                        .hydrate_from_ledger(
                            session.ledger(),
                            None,
                            prompt,
                            effective_hydrate_pages * primary_tpp,
                            max_len,
                            Some(compute_stream),
                        )
                        .map_err(CudaError::from)?;
                    // On hybrid models, PerSeq state is valid only at the exact token boundary
                    // it was captured for; fall back to fresh prefill if KV hydration came up short.
                    let hyd = if !fetched_per_seq.is_empty()
                        && hyd.hydrated_tokens != effective_hydrate_pages * primary_tpp
                    {
                        fetched_per_seq.clear();
                        drop(hyd);
                        let _ = turn_pool.poll(session.ledger()).map_err(CudaError::from)?;
                        turn_pool
                            .hydrate_from_ledger(
                                session.ledger(),
                                None,
                                prompt,
                                0,
                                max_len,
                                Some(compute_stream),
                            )
                            .map_err(CudaError::from)?
                    } else {
                        hyd
                    };
                    let hydrated_tokens = hyd.hydrated_tokens;
                    for loc in hyd.hit_locations.into_iter().flatten() {
                        match loc {
                            HitLocation::LocalDram => dram_hits_turn += 1,
                            HitLocation::LocalNvme => nvme_hits_turn += 1,
                            _ => {}
                        }
                    }

                    let mut lease = hyd.lease;
                    lease.set_in_flight_stream(Some(compute_stream));
                    self.engine.apply_copy_plan_async(&hyd.copy_plan)?;

                    if hydrated_tokens > 0
                        && !fetched_per_seq.is_empty()
                        && let Some(dst_slot) = lease.slot_id()
                    {
                        for (state_name, bytes) in &fetched_per_seq {
                            session.write_per_seq_slot_bytes(state_name, dst_slot, bytes)?;
                        }
                    }

                    total_dram_hits += dram_hits_turn;
                    total_nvme_hits += nvme_hits_turn;

                    let mut published_turn = 0usize;
                    let full_prompt_tokens = (prompt.len() / primary_tpp) * primary_tpp;
                    let first_logits = if !self.per_seq_states.is_empty()
                        && full_prompt_tokens > hydrated_tokens
                        && full_prompt_tokens < prompt.len()
                    {
                        // Ingest up to the exact full-page boundary first so PerSeq state can be
                        // published aligned with the last full KV page even when prompt.len() is
                        // not a multiple of tokens_per_page.
                        let _ = self
                            .ingest_prompt_chunks(
                                &mut lease,
                                &prompt[..full_prompt_tokens],
                                hydrated_tokens,
                            )
                            .map_err(verify_to_cuda_err)?;
                        if let Some(slot_id) = lease.slot_id() {
                            published_turn += publish_per_seq_snapshot(
                                session,
                                &resident,
                                &layout,
                                &self.per_seq_states,
                                slot_id,
                                &prompt[..full_prompt_tokens],
                            )?;
                        }
                        self.ingest_prompt_chunks(&mut lease, prompt, full_prompt_tokens)
                            .map_err(verify_to_cuda_err)?
                    } else {
                        let logits = self
                            .ingest_prompt_chunks(&mut lease, prompt, hydrated_tokens)
                            .map_err(verify_to_cuda_err)?;
                        if !self.per_seq_states.is_empty()
                            && prompt.len().is_multiple_of(primary_tpp)
                            && prompt.len() > hydrated_tokens
                            && let Some(slot_id) = lease.slot_id()
                        {
                            published_turn += publish_per_seq_snapshot(
                                session,
                                &resident,
                                &layout,
                                &self.per_seq_states,
                                slot_id,
                                prompt,
                            )?;
                        }
                        logits
                    };
                    let top5 = log_softmax_top_k(&first_logits, 5).map_err(verify_to_cuda_err)?;

                    // Seal newly completed full prompt pages directly in place in the VeriCache ledger.
                    published_turn += turn_pool
                        .seal_full_pages(session.ledger(), &mut lease, Some(compute_stream))
                        .map_err(CudaError::from)?;
                    let _ = turn_pool.poll(session.ledger()).map_err(CudaError::from)?;

                    // Generate turn output tokens.
                    let eos = self.bundle.tokenizer.eos_token_ids();
                    let mut output_tokens = Vec::with_capacity(max_output_tokens);
                    let mut filled_tokens = prompt.to_vec();
                    let mut cur_logits = first_logits.clone();
                    for step_idx in 0..max_output_tokens {
                        let tok = sample_from_logits(
                            &cur_logits,
                            sampling.temperature,
                            sampling.seed,
                            ((turn_idx as u64) << 32) | (step_idx as u64),
                        )
                        .map_err(verify_to_cuda_err)?;
                        output_tokens.push(tok);
                        if eos.contains(&tok) || step_idx + 1 == max_output_tokens {
                            break;
                        }
                        let pos = prompt.len() + step_idx;
                        let batch = self.build_single_token_batch(&[&lease], &[tok], &[pos as u32]);
                        let mut rows =
                            self.exec_batch_logits(&batch).map_err(verify_to_cuda_err)?;
                        lease
                            .advance_filled_tokens(&[tok])
                            .map_err(CudaError::from)?;
                        filled_tokens.push(tok);
                        if !self.per_seq_states.is_empty()
                            && filled_tokens.len().is_multiple_of(primary_tpp)
                            && let Some(slot_id) = lease.slot_id()
                        {
                            published_turn += publish_per_seq_snapshot(
                                session,
                                &resident,
                                &layout,
                                &self.per_seq_states,
                                slot_id,
                                &filled_tokens,
                            )?;
                        }
                        cur_logits = rows.pop().ok_or_else(|| {
                            CudaError::cuda_driver(
                                "exec_batch_logits",
                                "1 row",
                                "0 rows",
                                "missing logits row",
                            )
                        })?;
                    }

                    // Seal newly formed full pages across prompt + generated response.
                    published_turn += turn_pool
                        .seal_full_pages(session.ledger(), &mut lease, Some(compute_stream))
                        .map_err(CudaError::from)?;
                    total_published_chunks += published_turn;

                    // Record read watermark and retire in-flight seals before optional cascade.
                    let read_sync = session.record_engine_compute_sync(compute_stream)?;
                    lease.record_read(session.ledger(), read_sync);
                    self.engine.synchronize_compute()?;
                    let _ = turn_pool.poll(session.ledger()).map_err(CudaError::from)?;

                    let wipe_pages = lease.page_table().to_vec();
                    let wipe_slot = lease.slot_id();
                    drop(lease);
                    let _ = turn_pool.poll(session.ledger()).map_err(CudaError::from)?;

                    if vc_cfg.evict_gpu_between_turns {
                        let per_seq_refs: Vec<&str> =
                            self.per_seq_states.iter().map(String::as_str).collect();
                        let _ = session.evict_all_cold_pages_and_wipe_vmm(
                            &wipe_pages,
                            wipe_slot,
                            &per_seq_refs,
                        )?;
                        let _ = turn_pool.poll(session.ledger()).map_err(CudaError::from)?;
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
            })
            .map_err(map_cuda_err)?;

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

type SlotKeyGroup = (String, Vec<ObjectKey>);

struct VeriCacheLayout<'a> {
    ns: &'a KeyNamespace,
    tpp: usize,
    frame_size: usize,
}

fn probe_cached_prefix(
    session: &ResidentCacheSession<'_, '_, '_>,
    resident: &makos_cuda::ResidentResources,
    layout: &VeriCacheLayout<'_>,
    per_seq_states: &[String],
    prompt: &[u32],
    max_pages: usize,
) -> Result<(usize, Vec<SlotKeyGroup>), CudaError> {
    let VeriCacheLayout {
        ns,
        tpp,
        frame_size,
    } = *layout;
    if max_pages == 0 {
        return Ok((0, Vec::new()));
    }

    let mut hasher = PrefixHasher::new();
    let mut digests = Vec::with_capacity(max_pages);
    let mut merged_keys = Vec::with_capacity(max_pages);
    for p in 0..max_pages {
        hasher.update_tokens(&prompt[p * tpp..(p + 1) * tpp]);
        let digest = hasher.digest();
        digests.push(digest);
        merged_keys.push(ns.derive_full_page_key(digest, p as u64));
    }

    // Find the longest contiguous merged-frame prefix cached locally.
    let probes = session.probe_local(&merged_keys);
    let mut min_contiguous_pages = 0usize;
    for loc in probes {
        if loc.is_some() {
            min_contiguous_pages += 1;
        } else {
            break;
        }
    }

    // If PerSeq states exist, walk down from `min_contiguous_pages` to find the longest prefix
    // that also has a cached PerSeq snapshot at exact `pages * tpp`.
    let mut final_pages = min_contiguous_pages;
    let mut final_slot_keys = Vec::new();
    if !per_seq_states.is_empty() {
        final_pages = 0;
        for cand_pages in (1..=min_contiguous_pages).rev() {
            let tok_len = (cand_pages * tpp) as u64;
            let digest = digests[cand_pages - 1];
            let mut all_present = true;
            let mut candidate_slot_keys = Vec::with_capacity(per_seq_states.len());
            for state_name in per_seq_states {
                let pool_ref = resident.state(state_name).ok_or_else(|| {
                    CudaError::caller_api(state_name, "resident state", "missing", "state missing")
                })?;
                let (_, slot_bytes) = pool_ref.slot_span(1)?;
                let ks = ns
                    .chunk_keys_for_per_seq_slot(
                        state_name,
                        digest,
                        tok_len,
                        slot_bytes as u64,
                        frame_size,
                    )
                    .map_err(CudaError::from)?;
                let slot_probes = session.probe_local(&ks);
                if slot_probes.iter().all(|loc| loc.is_some()) {
                    candidate_slot_keys.push((state_name.clone(), ks));
                } else {
                    all_present = false;
                    break;
                }
            }
            if all_present {
                final_pages = cand_pages;
                final_slot_keys = candidate_slot_keys;
                break;
            }
        }
    }

    Ok((final_pages, final_slot_keys))
}

fn publish_per_seq_snapshot(
    session: &mut ResidentCacheSession<'_, '_, '_>,
    resident: &makos_cuda::ResidentResources,
    layout: &VeriCacheLayout<'_>,
    per_seq_states: &[String],
    slot_id: u32,
    tokens: &[u32],
) -> Result<usize, CudaError> {
    let VeriCacheLayout { ns, frame_size, .. } = *layout;
    let exact_digest = PrefixHasher::digest_of(tokens);
    let mut published = 0usize;
    for state_name in per_seq_states {
        let pool_ref = resident.state(state_name).ok_or_else(|| {
            CudaError::caller_api(
                state_name,
                "resident state",
                "missing",
                "state pool missing",
            )
        })?;
        let (_, slot_bytes) = pool_ref.slot_span(slot_id)?;
        let ks = ns
            .chunk_keys_for_per_seq_slot(
                state_name,
                exact_digest,
                tokens.len() as u64,
                slot_bytes as u64,
                frame_size,
            )
            .map_err(CudaError::from)?;
        published += session.publish_per_seq_slot(state_name, slot_id, &ks)?;
    }
    Ok(published)
}
