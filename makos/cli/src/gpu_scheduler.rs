//! Conservative model-agnostic continuous-batching GPU [`Scheduler`] implementing the northbound
//! `makos-contract` step contract with optional `VeriCache` DRAM/NVMe prefix reuse and Parquet
//! step-shape tracing.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, mpsc};

use makos_contract::{
    Capabilities, ErrorCategory, FatalEngineError, FinishReason, QueuedRequest, RejectReason,
    RequestId, RequestLedger, Scheduler, SchedulerHandle, SchedulerMetrics, TokenOutput,
    spawn_scheduler_with,
};
use makos_cuda::{CudaError, ResidentCacheSession, ResidentResources};
use makos_pool::{
    ComputeStreamId, KeyNamespace, Lease, Pool, PoolError, StateSpec, recommended_frame_size,
};
use makos_step::VerifiedStepGraph;
use makos_verify::{StepTraceWriter, VerifyError, sample_from_logits_with_params};

use crate::ModelRuntimeBundle;
use crate::driver::{
    GpuModelRunner, StateRuntimeLayout, VeriCacheLayout, fetch_per_seq_blobs, probe_cached_prefix,
    publish_per_seq_snapshot,
};

const DEFAULT_MAX_QUEUE_DEPTH: usize = 256;

/// Configuration for [`spawn_gpu_scheduler`].
#[derive(Clone, Debug)]
pub struct GpuSchedulerConfig {
    /// Maximum number of queued waiting requests before returning `RejectReason::QueueFull`.
    pub max_queue_depth: usize,
    /// When `true`, skips CUDA Graph capture and executes launches eagerly.
    pub eager_mode: bool,
    /// When `true`, advertises `supports_sampling = true` and runs deterministic temperature /
    /// `top_p` / `top_k` sampling on host logits (greedy argmax when `temperature == 0.0`).
    pub supports_sampling: bool,
    /// Host DRAM frame capacity for `VeriCache` prefix caching (`0` disables persistent prefix
    /// caching and uses an ephemeral session).
    pub vericache_dram_frames: u32,
    /// Optional local NVMe spill/promotion directory (active when `vericache_dram_frames > 0`).
    pub vericache_nvme_dir: Option<PathBuf>,
    /// Local NVMe frame capacity when `vericache_nvme_dir` is set.
    pub vericache_nvme_frames: u32,
    /// Namespace tenant identifier eligible for `VeriCache` prefix reuse and sealing.
    pub vericache_tenant_id: String,
    /// Optional directory where per-step `(step, q_lens, seq_lens)` shapes are written to
    /// `step_trace.parquet`.
    pub trace_dir: Option<PathBuf>,
}

impl Default for GpuSchedulerConfig {
    fn default() -> Self {
        Self {
            max_queue_depth: DEFAULT_MAX_QUEUE_DEPTH,
            eager_mode: false,
            supports_sampling: true,
            vericache_dram_frames: 0,
            vericache_nvme_dir: None,
            vericache_nvme_frames: 0,
            vericache_tenant_id: "default".to_owned(),
            trace_dir: None,
        }
    }
}

enum SeqPhase {
    Ingesting {
        cursor: usize,
    },
    Generating {
        next_input_token: u32,
        next_pos: usize,
    },
}

struct ActiveGpuSeq {
    req: QueuedRequest,
    lease: Lease,
    phase: SeqPhase,
    generated: usize,
    filled_tokens: Vec<u32>,
    cache_eligible: bool,
}

struct ScheduledItem {
    id: RequestId,
    chunk_tokens: Vec<u32>,
    start_pos: usize,
    produces_output: bool,
    next_cursor: usize,
}

/// Conservative FCFS continuous-batching GPU scheduler backed by a scoped `ResidentCacheSession`.
struct GpuScheduler<'s, 'b, 'r, 'c, 'v> {
    side: &'s mut GpuModelRunner<'b>,
    session: &'s mut ResidentCacheSession<'r, 'c, 'v>,
    resident: Arc<ResidentResources>,
    pool: Pool,
    namespace: KeyNamespace,
    frame_size: usize,
    compute_stream: ComputeStreamId,
    caps: Capabilities,
    config: GpuSchedulerConfig,
    primary_tpp: Option<usize>,
    eos_token_ids: BTreeSet<u32>,
    intake: VecDeque<QueuedRequest>,
    waiting: VecDeque<QueuedRequest>,
    active: BTreeMap<RequestId, ActiveGpuSeq>,
    trace_writer: Option<StepTraceWriter>,
    metrics: SchedulerMetrics,
}

impl<'s, 'b, 'r, 'c, 'v> GpuScheduler<'s, 'b, 'r, 'c, 'v> {
    fn cache_enabled(&self) -> bool {
        self.config.vericache_dram_frames > 0 && self.primary_tpp.is_some()
    }

    fn refresh_metrics(&mut self) {
        let mut unique_active_pages = BTreeSet::new();
        let mut active_pages = 0usize;
        for seq in self.active.values() {
            let pt = seq.lease.page_table();
            active_pages = active_pages.saturating_add(pt.len());
            unique_active_pages.extend(pt.iter().copied());
        }
        let stats = self.pool.stats(self.session.ledger_ref());
        let occupied_pages = stats.total_pages.saturating_sub(stats.free_pages);

        self.metrics.queued = self.waiting.len();
        self.metrics.active = self.active.len();
        self.metrics.active_pages = active_pages;
        self.metrics.cached_pages = occupied_pages.saturating_sub(unique_active_pages.len());
    }

    fn retire_sequence(&mut self, mut seq: ActiveGpuSeq) -> Result<(), FatalEngineError> {
        if seq.cache_eligible {
            let _ = self
                .pool
                .seal_full_pages(
                    self.session.ledger(),
                    &mut seq.lease,
                    Some(self.compute_stream),
                )
                .map_err(|err| fatal_cuda(format!("seal_full_pages failed on retire: {err}")))?;
        }
        let read_sync = self
            .session
            .record_engine_compute_sync(self.compute_stream)
            .map_err(|err| fatal_cuda(err.to_string()))?;
        seq.lease.record_read(self.session.ledger(), read_sync);
        drop(seq.lease);
        let _ = self
            .pool
            .poll(self.session.ledger())
            .map_err(|err| fatal_cuda(format!("pool.poll failed on retire: {err}")))?;
        Ok(())
    }

    fn admit_pool_lease(
        &mut self,
        req: &QueuedRequest,
        max_len: usize,
        cache_eligible: bool,
    ) -> Result<(Lease, usize), PoolError> {
        if cache_eligible && let Some(tpp) = self.primary_tpp {
            // Keep at least 1 trailing prompt token un-hydrated so next-token logits at
            // `prompt.len() - 1` are always produced by a real forward step.
            let max_hydratable_pages = req.prompt_tokens.len().saturating_sub(1) / tpp;
            let has_per_seq = !self.side.state_layout.per_seq_states.is_empty();
            let mut fetched_per_seq: Vec<(String, Vec<u8>)> = Vec::new();
            let mut effective_hydrate_pages = max_hydratable_pages;

            if has_per_seq && max_hydratable_pages > 0 {
                let layout = VeriCacheLayout {
                    ns: &self.namespace,
                    tpp,
                    frame_size: self.frame_size,
                };
                let (target_pages, per_seq_keys) = probe_cached_prefix(
                    self.session,
                    &self.resident,
                    &layout,
                    &self.side.state_layout.per_seq_states,
                    &req.prompt_tokens,
                    max_hydratable_pages,
                )
                .map_err(|err| PoolError::CacheBridge {
                    detail: err.to_string(),
                })?;
                effective_hydrate_pages = target_pages;
                if target_pages > 0 && !per_seq_keys.is_empty() {
                    match fetch_per_seq_blobs(self.session, &per_seq_keys) {
                        Ok(Some(fetched)) => fetched_per_seq = fetched.blobs,
                        Ok(None) => effective_hydrate_pages = 0,
                        Err(err) => {
                            return Err(PoolError::CacheBridge {
                                detail: format!("PerSeq VeriCache hydration fetch failed: {err}"),
                            });
                        }
                    }
                }
            }

            let max_hydrate_tokens = effective_hydrate_pages * tpp;
            let hyd = self.pool.hydrate_from_ledger(
                self.session.ledger(),
                None,
                &req.prompt_tokens,
                max_hydrate_tokens,
                max_len,
                Some(self.compute_stream),
            )?;
            // On hybrid models, PerSeq state is valid only at the exact token boundary it was
            // captured for; fall back to fresh prefill if KV hydration came up short.
            let hyd = if !fetched_per_seq.is_empty() && hyd.hydrated_tokens != max_hydrate_tokens {
                fetched_per_seq.clear();
                drop(hyd);
                let _ = self.pool.poll(self.session.ledger())?;
                self.pool.hydrate_from_ledger(
                    self.session.ledger(),
                    None,
                    &req.prompt_tokens,
                    0,
                    max_len,
                    Some(self.compute_stream),
                )?
            } else {
                hyd
            };

            let mut lease = hyd.lease;
            lease.set_in_flight_stream(Some(self.compute_stream));
            self.side
                .engine
                .apply_copy_plan_async(&hyd.copy_plan)
                .map_err(|err| PoolError::CacheBridge {
                    detail: err.to_string(),
                })?;
            if hyd.hydrated_tokens > 0
                && !fetched_per_seq.is_empty()
                && let Some(dst_slot) = lease.slot_id()
            {
                for (state_name, bytes) in &fetched_per_seq {
                    self.session
                        .write_per_seq_slot_bytes(state_name, dst_slot, bytes)
                        .map_err(|err| PoolError::CacheBridge {
                            detail: err.to_string(),
                        })?;
                }
            }
            Ok((lease, hyd.hydrated_tokens))
        } else {
            let (lease, plan) = self.pool.lease(self.session.ledger(), max_len)?;
            self.side
                .engine
                .apply_copy_plan_async(&plan)
                .map_err(|err| PoolError::CacheBridge {
                    detail: err.to_string(),
                })?;
            Ok((lease, 0))
        }
    }

    fn try_admit_request(
        &mut self,
        req: QueuedRequest,
        ledger: &mut RequestLedger,
    ) -> Result<Option<QueuedRequest>, FatalEngineError> {
        if req.abort.is_aborted() {
            ledger.cancel(req.id).map_err(fatal_ledger)?;
            self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
            return Ok(None);
        }
        if req.max_tokens == 0 {
            ledger.admit(req.id).map_err(fatal_ledger)?;
            ledger
                .finish(req.id, FinishReason::Length)
                .map_err(fatal_ledger)?;
            self.metrics.finished_total = self.metrics.finished_total.saturating_add(1);
            return Ok(None);
        }

        let max_len = req.prompt_tokens.len().saturating_add(req.max_tokens);
        let cache_eligible =
            self.cache_enabled() && req.tenant_id.0 == self.config.vericache_tenant_id;

        let _ = self
            .pool
            .poll(self.session.ledger())
            .map_err(|err| fatal_cuda(format!("pool.poll failed before admit: {err}")))?;

        let admit_res = self.admit_pool_lease(&req, max_len, cache_eligible);

        match admit_res {
            Ok((lease, hydrated_tokens)) => {
                let id = req.id;
                let filled_tokens = req.prompt_tokens[..hydrated_tokens].to_vec();
                ledger.admit(id).map_err(fatal_ledger)?;
                self.active.insert(
                    id,
                    ActiveGpuSeq {
                        req,
                        lease,
                        phase: SeqPhase::Ingesting {
                            cursor: hydrated_tokens,
                        },
                        generated: 0,
                        filled_tokens,
                        cache_eligible,
                    },
                );
                Ok(None)
            }
            Err(PoolError::Denied(_)) => {
                if self.active.is_empty() {
                    ledger
                        .reject(
                            req.id,
                            RejectReason::ContextLength {
                                requested_tokens: max_len,
                                max_context_tokens: self.caps.max_context_tokens,
                            },
                        )
                        .map_err(fatal_ledger)?;
                    self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                    Ok(None)
                } else {
                    Ok(Some(req))
                }
            }
            Err(err) => Err(fatal_cuda(format!("state pool admission failed: {err}"))),
        }
    }

    fn finish_trace(&mut self) {
        if let Some(writer) = self.trace_writer.take() {
            let _ = writer.finish();
        }
    }
}

impl Drop for GpuScheduler<'_, '_, '_, '_, '_> {
    fn drop(&mut self) {
        self.finish_trace();
    }
}

impl Scheduler for GpuScheduler<'_, '_, '_, '_, '_> {
    fn capabilities(&self) -> Capabilities {
        self.caps.clone()
    }

    fn submit(&mut self, req: QueuedRequest) {
        self.intake.push_back(req);
    }

    fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError> {
        self.metrics.logical_step = self.metrics.logical_step.saturating_add(1);

        // 1. Retire aborted active sequences first to reclaim GPU KV pages immediately.
        let aborted_active: Vec<RequestId> = self
            .active
            .iter()
            .filter_map(|(&id, seq)| seq.req.abort.is_aborted().then_some(id))
            .collect();
        for id in aborted_active {
            if let Some(seq) = self.active.remove(&id) {
                self.retire_sequence(seq)?;
                ledger.cancel(id).map_err(fatal_ledger)?;
                self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
            }
        }

        // 2. Evict aborted waiting requests before checking queue depth.
        let waiting_len = self.waiting.len();
        for _ in 0..waiting_len {
            if let Some(req) = self.waiting.pop_front() {
                if req.abort.is_aborted() {
                    ledger.cancel(req.id).map_err(fatal_ledger)?;
                    self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
                } else {
                    self.waiting.push_back(req);
                }
            }
        }

        // 3. Validate new intake items and append them to the FCFS waiting queue.
        while let Some(req) = self.intake.pop_front() {
            if req.abort.is_aborted() {
                ledger.cancel(req.id).map_err(fatal_ledger)?;
                self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
                continue;
            }
            if let Err(reason) = self.caps.validate_request(&req) {
                ledger.reject(req.id, reason).map_err(fatal_ledger)?;
                self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                continue;
            }
            if self.waiting.len() >= self.config.max_queue_depth {
                ledger
                    .reject(req.id, RejectReason::QueueFull)
                    .map_err(fatal_ledger)?;
                self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                continue;
            }
            self.waiting.push_back(req);
        }

        // 4. Admit from waiting in strict FCFS order while batch and KV pool capacity permit.
        let max_seqs = self.side.bundle.max_batch_seqs.max(1);
        while self.active.len() < max_seqs {
            let Some(req) = self.waiting.pop_front() else {
                break;
            };
            if let Some(deferred) = self.try_admit_request(req, ledger)? {
                self.waiting.push_front(deferred);
                break;
            }
        }

        if self.active.is_empty() {
            self.refresh_metrics();
            return Ok(());
        }

        // 5. Pack one continuous-batching step within `max_batch_tokens`: prioritize active
        //    generating sequences (1 token each), then fill remaining budget with prompt chunks.
        let mut remaining_tokens = self.side.bundle.max_batch_tokens.max(1);
        let mut scheduled: Vec<ScheduledItem> = Vec::with_capacity(self.active.len());

        for (&id, seq) in &self.active {
            if remaining_tokens == 0 {
                break;
            }
            if let SeqPhase::Generating {
                next_input_token,
                next_pos,
            } = seq.phase
            {
                scheduled.push(ScheduledItem {
                    id,
                    chunk_tokens: vec![next_input_token],
                    start_pos: next_pos,
                    produces_output: true,
                    next_cursor: next_pos + 1,
                });
                remaining_tokens -= 1;
            }
        }

        for (&id, seq) in &self.active {
            if remaining_tokens == 0 {
                break;
            }
            if let SeqPhase::Ingesting { cursor } = seq.phase {
                let remaining_prompt = seq.req.prompt_tokens.len().saturating_sub(cursor);
                if remaining_prompt == 0 {
                    continue;
                }
                let mut take = remaining_prompt.min(remaining_tokens);
                if seq.cache_eligible
                    && !self.side.state_layout.per_seq_states.is_empty()
                    && let Some(tpp) = self.primary_tpp
                {
                    let full_prompt_tokens = (seq.req.prompt_tokens.len() / tpp) * tpp;
                    if cursor < full_prompt_tokens
                        && full_prompt_tokens < seq.req.prompt_tokens.len()
                    {
                        take = take.min(full_prompt_tokens - cursor);
                    }
                }
                let end = cursor + take;
                scheduled.push(ScheduledItem {
                    id,
                    chunk_tokens: seq.req.prompt_tokens[cursor..end].to_vec(),
                    start_pos: cursor,
                    produces_output: end == seq.req.prompt_tokens.len(),
                    next_cursor: end,
                });
                remaining_tokens -= take;
            }
        }

        if scheduled.is_empty() {
            self.refresh_metrics();
            return Ok(());
        }

        // Build unified StepBatch borrowing active leases.
        let batch = {
            let mut lease_refs: Vec<&Lease> = Vec::with_capacity(scheduled.len());
            let mut chunks: Vec<(&[u32], usize)> = Vec::with_capacity(scheduled.len());
            for item in &scheduled {
                let Some(seq) = self.active.get(&item.id) else {
                    return Err(fatal_cuda(format!(
                        "scheduled sequence {} vanished before batch build",
                        item.id
                    )));
                };
                lease_refs.push(&seq.lease);
                chunks.push((&item.chunk_tokens, item.start_pos));
            }
            self.side.build_multi_prompt_batch(&lease_refs, &chunks)
        };

        if let Some(ref mut writer) = self.trace_writer {
            writer
                .record_step(
                    self.metrics.logical_step,
                    &batch.query_lens,
                    &batch.seq_lens,
                )
                .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;
        }

        let has_per_seq = !self.side.state_layout.per_seq_states.is_empty();
        let logits_rows = self
            .side
            .exec_batch_logits_slices(&batch)
            .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;

        if logits_rows.len() != scheduled.len() {
            return Err(fatal_cuda(format!(
                "exec_batch_logits returned {} rows for {} scheduled sequences",
                logits_rows.len(),
                scheduled.len()
            )));
        }

        // 6. Advance leases, seal full pages, sample tokens, and retire completed sequences.
        let mut finished_ids: Vec<RequestId> = Vec::new();
        let mut per_seq_snaps: Vec<(u32, Vec<u32>)> = Vec::new();
        for (item, logits) in scheduled.into_iter().zip(logits_rows) {
            let Some(seq) = self.active.get_mut(&item.id) else {
                continue;
            };
            seq.lease
                .advance_filled_tokens(&item.chunk_tokens)
                .map_err(|err| fatal_cuda(format!("advance_filled_tokens failed: {err}")))?;
            seq.filled_tokens.extend_from_slice(&item.chunk_tokens);

            if seq.cache_eligible {
                let _ = self
                    .pool
                    .seal_full_pages(
                        self.session.ledger(),
                        &mut seq.lease,
                        Some(self.compute_stream),
                    )
                    .map_err(|err| fatal_cuda(format!("seal_full_pages failed: {err}")))?;
                if has_per_seq
                    && let Some(tpp) = self.primary_tpp
                    && !seq.filled_tokens.is_empty()
                    && seq.filled_tokens.len().is_multiple_of(tpp)
                    && let Some(slot_id) = seq.lease.slot_id()
                {
                    per_seq_snaps.push((slot_id, seq.filled_tokens.clone()));
                }
            }

            if !item.produces_output {
                seq.phase = SeqPhase::Ingesting {
                    cursor: item.next_cursor,
                };
                continue;
            }

            let next_tok = sample_from_logits_with_params(
                logits,
                seq.req.sampling.temperature,
                seq.req.sampling.top_p,
                seq.req.sampling.top_k,
                seq.req.sampling.seed,
                seq.generated as u64,
            )
            .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;

            ledger
                .emit_token(
                    item.id,
                    TokenOutput {
                        token_id: next_tok,
                        logprob: None,
                    },
                )
                .map_err(fatal_ledger)?;
            seq.generated += 1;

            if self.eos_token_ids.contains(&next_tok) {
                ledger
                    .finish(item.id, FinishReason::Stop)
                    .map_err(fatal_ledger)?;
                self.metrics.finished_total = self.metrics.finished_total.saturating_add(1);
                finished_ids.push(item.id);
            } else if seq.generated >= seq.req.max_tokens {
                ledger
                    .finish(item.id, FinishReason::Length)
                    .map_err(fatal_ledger)?;
                self.metrics.finished_total = self.metrics.finished_total.saturating_add(1);
                finished_ids.push(item.id);
            } else {
                seq.phase = SeqPhase::Generating {
                    next_input_token: next_tok,
                    next_pos: seq.filled_tokens.len(),
                };
            }
        }

        if !per_seq_snaps.is_empty()
            && let Some(tpp) = self.primary_tpp
        {
            self.side
                .engine
                .synchronize_compute()
                .map_err(|err| fatal_cuda(err.to_string()))?;
            let layout = VeriCacheLayout {
                ns: &self.namespace,
                tpp,
                frame_size: self.frame_size,
            };
            for (slot_id, tokens) in &per_seq_snaps {
                publish_per_seq_snapshot(
                    self.session,
                    &self.resident,
                    &layout,
                    &self.side.state_layout.per_seq_states,
                    *slot_id,
                    tokens,
                )
                .map_err(|err| fatal_cuda(format!("PerSeq VeriCache snapshot failed: {err}")))?;
            }
        }

        for id in finished_ids {
            if let Some(seq) = self.active.remove(&id) {
                self.retire_sequence(seq)?;
            }
        }

        self.refresh_metrics();
        Ok(())
    }

    fn metrics(&self) -> SchedulerMetrics {
        self.metrics
    }
}

/// Spawns a dedicated GPU scheduler thread owning the CUDA context, loaded `Engine`, permanent VMM
/// state pools, and scoped `ResidentCacheSession`, returning a standard [`SchedulerHandle`] once
/// GPU initialization succeeds.
///
/// All CUDA/weight/graph/cache startup errors are returned synchronously before returning the
/// handle so callers can fail fast before binding HTTP ports.
pub fn spawn_gpu_scheduler(
    bundle: ModelRuntimeBundle,
    verified_override: Option<VerifiedStepGraph>,
    config: GpuSchedulerConfig,
) -> Result<SchedulerHandle, VerifyError> {
    let mut caps = bundle.package.capabilities();
    if config.supports_sampling {
        caps.supports_sampling = true;
    }
    if bundle
        .package
        .state_specs()
        .iter()
        .any(|spec| matches!(spec, StateSpec::PerSeq { .. }))
    {
        caps.requires_turn_boundaries = true;
    }

    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), VerifyError>>(1);
    let worker_caps = caps.clone();

    let handle = spawn_scheduler_with(caps, move |runner| {
        let mut side = match GpuModelRunner::load(&bundle, verified_override, config.eager_mode) {
            Ok(s) => s,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        };

        let primary_tpp = side.state_layout.primary_tpp;
        let frame_size = match recommended_frame_size(&side.state_layout.specs) {
            Ok(sz) => sz,
            Err(err) => {
                let _ = ready_tx.send(Err(crate::driver::map_pool_err(err)));
                return;
            }
        };
        let (pool, namespace) = match side.state_layout.build_pool(
            bundle.kv_pool_pages,
            bundle.per_seq_slots,
            &bundle.layout_tag,
            &config.vericache_tenant_id,
        ) {
            Ok(pair) => pair,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        };

        let trace_writer = match config.trace_dir {
            Some(ref dir) => match StepTraceWriter::create_in_dir(dir) {
                Ok(w) => Some(w),
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            },
            None => None,
        };

        let cache_cfg = match StateRuntimeLayout::build_cache_config(
            config.vericache_dram_frames,
            config.vericache_nvme_dir.as_deref(),
            config.vericache_nvme_frames,
        ) {
            Ok(cfg) => cfg,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        };

        let eos_token_ids: BTreeSet<u32> =
            bundle.tokenizer.eos_token_ids().iter().copied().collect();
        let resident = side.engine.resident_arc();

        let mut ready_slot = Some(ready_tx);
        let mut runner_slot = Some(runner);
        let mut trace_slot = trace_writer;
        let mut pool_slot = Some(pool);
        let mut ns_slot = Some(namespace);
        let resident_for_sched = Arc::clone(&resident);

        let session_res = resident.with_cache_session(cache_cfg, |session| {
            let compute_stream = session.register_engine_compute_stream(&side.engine)?;
            let Some(pool) = pool_slot.take() else {
                return Err(CudaError::caller_api(
                    "spawn_gpu_scheduler",
                    "single pool initialization",
                    "missing pool",
                    "internal initialization error",
                ));
            };
            let Some(namespace) = ns_slot.take() else {
                return Err(CudaError::caller_api(
                    "spawn_gpu_scheduler",
                    "single namespace initialization",
                    "missing namespace",
                    "internal initialization error",
                ));
            };
            let Some(runner) = runner_slot.take() else {
                return Err(CudaError::caller_api(
                    "spawn_gpu_scheduler",
                    "single runner initialization",
                    "missing runner",
                    "internal initialization error",
                ));
            };

            let scheduler = GpuScheduler {
                side: &mut side,
                session,
                resident: Arc::clone(&resident_for_sched),
                pool,
                namespace,
                frame_size,
                compute_stream,
                caps: worker_caps,
                config,
                primary_tpp,
                eos_token_ids,
                intake: VecDeque::new(),
                waiting: VecDeque::new(),
                active: BTreeMap::new(),
                trace_writer: trace_slot.take(),
                metrics: SchedulerMetrics::default(),
            };

            if let Some(tx) = ready_slot.take() {
                let _ = tx.send(Ok(()));
            }
            runner.run(scheduler);
            Ok(())
        });

        if let Err(err) = session_res
            && let Some(tx) = ready_slot.take()
        {
            let _ = tx.send(Err(err));
        }
    });

    match ready_rx.recv() {
        Ok(Ok(())) => Ok(handle),
        Ok(Err(err)) => {
            handle.shutdown();
            Err(err)
        }
        Err(_) => {
            handle.shutdown();
            Err(VerifyError::cuda_driver(
                "spawn_gpu_scheduler",
                "scheduler startup handshake",
                "channel disconnected",
                "GPU scheduler thread exited before completing initialization",
            ))
        }
    }
}

fn fatal_cuda(message: String) -> FatalEngineError {
    FatalEngineError::new(ErrorCategory::CudaDriver, message)
}

fn fatal_ledger(err: makos_contract::LedgerError) -> FatalEngineError {
    FatalEngineError::new(ErrorCategory::CallerApi, err.to_string())
}
