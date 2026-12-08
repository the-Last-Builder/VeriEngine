//! Conservative model-agnostic continuous-batching GPU [`Scheduler`] implementing the northbound
//! `makos-contract` step contract with optional `VeriCache` DRAM/NVMe prefix reuse and pluggable
//! [`StepTraceSink`] step-shape recording.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc;

use makos_contract::{
    Capabilities, ErrorCategory, FatalEngineError, FinishReason, History, QueuedRequest,
    RejectReason, RequestId, RequestLedger, Scheduler, SchedulerHandle, SchedulerMetrics,
    StepTraceSink, TokenOutput, sample_from_logits_with_params, spawn_scheduler_with,
};
use makos_cuda::ResidentCacheSession;
use makos_pool::{Denied, Lease, PAGED_ARENA, PER_SEQ_ARENA, Pool, PoolError, StateSpec, StreamId};
use makos_step::{Diagnostic, VerifiedStepGraph};

use crate::ModelRuntimeBundle;
use crate::cache_ops::{ensure_nvme_staging_slot, prepare_gpu_capacity};
use crate::runner::GpuModelRunner;
use crate::state_layout::StateRuntimeLayout;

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
    per_seq_snapshot_targets: BTreeSet<usize>,
}

struct ScheduledItem {
    id: RequestId,
    chunk_tokens: Vec<u32>,
    start_pos: usize,
    produces_output: bool,
    next_cursor: usize,
}

/// Conservative FCFS continuous-batching GPU scheduler backed by a scoped `ResidentCacheSession`.
struct GpuScheduler<'s, 'b, 'r> {
    side: &'s mut GpuModelRunner<'b>,
    session: &'s mut ResidentCacheSession<'r>,
    pool: Pool,
    compute_stream: StreamId,
    caps: Capabilities,
    config: GpuSchedulerConfig,
    primary_tpp: Option<usize>,
    has_per_seq: bool,
    eos_token_ids: BTreeSet<u32>,
    intake: VecDeque<QueuedRequest>,
    waiting: VecDeque<QueuedRequest>,
    active: BTreeMap<RequestId, ActiveGpuSeq>,
    trace_sink: Option<Box<dyn StepTraceSink>>,
    metrics: SchedulerMetrics,
}

impl<'s, 'b, 'r> GpuScheduler<'s, 'b, 'r> {
    fn cache_enabled(&self) -> bool {
        self.config.vericache_dram_frames > 0 && self.primary_tpp.is_some()
    }

    fn per_seq_cache_enabled(&self) -> bool {
        self.cache_enabled() && self.has_per_seq
    }

    fn refresh_metrics(&mut self) {
        let mut unique_active_pages = BTreeSet::new();
        let mut active_pages = 0usize;
        for seq in self.active.values() {
            let pt = seq.lease.page_table();
            active_pages = active_pages.saturating_add(pt.len());
            unique_active_pages.extend(pt.iter().copied());
        }
        let stats = self.pool.stats(self.session.cache());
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
                    self.session.cache_mut(),
                    &mut seq.lease,
                    Some(self.compute_stream),
                )
                .map_err(|err| fatal_cuda(format!("seal_full_pages failed on retire: {err}")))?;
        }
        let read_sync = self
            .session
            .record_engine_compute_sync(self.compute_stream)
            .map_err(|err| fatal_cuda(err.to_string()))?;
        seq.lease.record_read(self.session.cache_mut(), read_sync);
        drop(seq.lease);
        let _ = self
            .session
            .poll()
            .map_err(|err| fatal_cuda(format!("session.poll failed on retire: {err}")))?;
        Ok(())
    }

    fn admit_pool_lease(
        &mut self,
        req: &QueuedRequest,
        max_len: usize,
        cache_eligible: bool,
    ) -> Result<(Lease, usize), PoolError> {
        const MAX_ADMIT_RETRIES: usize = 3;

        if cache_eligible && self.primary_tpp.is_some() {
            // Keep at least 1 trailing prompt token un-hydrated so next-token logits at
            // `prompt.len() - 1` are always produced by a real forward step.
            let max_hydrate_tokens = req.prompt_tokens.len().saturating_sub(1);
            let mut hyd_opt = None;
            let mut last_busy: Option<PoolError> = None;
            for attempt in 0..MAX_ADMIT_RETRIES {
                ensure_nvme_staging_slot(self.session, PAGED_ARENA).map_err(|err| {
                    PoolError::CacheBridge {
                        detail: err.to_string(),
                    }
                })?;
                if self.has_per_seq {
                    ensure_nvme_staging_slot(self.session, PER_SEQ_ARENA).map_err(|err| {
                        PoolError::CacheBridge {
                            detail: err.to_string(),
                        }
                    })?;
                }
                match self.pool.hydrate_from_cache(
                    self.session.cache_mut(),
                    None,
                    &req.prompt_tokens,
                    max_hydrate_tokens,
                    max_len,
                    Some(self.compute_stream),
                ) {
                    Ok(h) => {
                        hyd_opt = Some(h);
                        break;
                    }
                    Err(PoolError::Denied(Denied::Busy {
                        needed_pages,
                        needed_slots,
                        ..
                    })) if attempt + 1 < MAX_ADMIT_RETRIES => {
                        prepare_gpu_capacity(self.session, needed_pages, needed_slots).map_err(
                            |err| PoolError::CacheBridge {
                                detail: err.to_string(),
                            },
                        )?;
                    }
                    Err(err @ PoolError::Denied(Denied::Busy { .. })) => {
                        last_busy = Some(err);
                        break;
                    }
                    Err(err) => return Err(err),
                }
            }

            if let Some(hyd) = hyd_opt {
                let mut lease = hyd.lease;
                lease.set_in_flight_stream(Some(self.compute_stream));
                self.side
                    .engine
                    .apply_copy_plan_async(&hyd.copy_plan)
                    .map_err(|err| PoolError::CacheBridge {
                        detail: err.to_string(),
                    })?;
                if !hyd.copy_plan.pinned_sources.is_empty() {
                    let copy_sync = self
                        .session
                        .record_engine_compute_sync(self.compute_stream)
                        .map_err(|err| PoolError::CacheBridge {
                            detail: err.to_string(),
                        })?;
                    self.session
                        .record_copy_plan_reads(&hyd.copy_plan, copy_sync)
                        .map_err(|err| PoolError::CacheBridge {
                            detail: err.to_string(),
                        })?;
                }
                return Ok((lease, hyd.hydrated_tokens));
            }
            // If other sequences are active, defer rather than discarding prefix reuse; when idle,
            // fall through to a cold lease so transient cache pressure never rejects a valid prompt.
            if !self.active.is_empty()
                && let Some(err) = last_busy
            {
                return Err(err);
            }
        }

        let mut lease_pair = None;
        for attempt in 0..MAX_ADMIT_RETRIES {
            match self.pool.lease(self.session.cache_mut(), max_len) {
                Ok(pair) => {
                    lease_pair = Some(pair);
                    break;
                }
                Err(PoolError::Denied(Denied::Busy {
                    needed_pages,
                    needed_slots,
                    ..
                })) if attempt + 1 < MAX_ADMIT_RETRIES => {
                    prepare_gpu_capacity(self.session, needed_pages, needed_slots).map_err(
                        |err| PoolError::CacheBridge {
                            detail: err.to_string(),
                        },
                    )?;
                }
                Err(err) => return Err(err),
            }
        }
        let (lease, plan) = lease_pair.ok_or_else(|| PoolError::CacheBridge {
            detail: "state pool lease retries exhausted".to_owned(),
        })?;
        self.side
            .engine
            .apply_copy_plan_async(&plan)
            .map_err(|err| PoolError::CacheBridge {
                detail: err.to_string(),
            })?;
        Ok((lease, 0))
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
            .session
            .poll()
            .map_err(|err| fatal_cuda(format!("session.poll failed before admit: {err}")))?;

        let admit_res = self.admit_pool_lease(&req, max_len, cache_eligible);

        match admit_res {
            Ok((lease, hydrated_tokens)) => {
                let id = req.id;
                let filled_tokens = req.prompt_tokens[..hydrated_tokens].to_vec();
                let per_seq_snapshot_targets = if cache_eligible
                    && self.per_seq_cache_enabled()
                    && let Some(tpp) = self.primary_tpp
                {
                    plan_per_seq_snapshot_targets(
                        &req.history,
                        req.prompt_tokens.len(),
                        hydrated_tokens,
                        tpp,
                    )
                } else {
                    BTreeSet::new()
                };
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
                        per_seq_snapshot_targets,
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
        if let Some(mut sink) = self.trace_sink.take()
            && let Err(err) = sink.finish()
        {
            eprintln!("[makos] warning: failed to finalize step trace: {err}");
        }
    }
}

impl Drop for GpuScheduler<'_, '_, '_> {
    fn drop(&mut self) {
        self.finish_trace();
    }
}

impl Scheduler for GpuScheduler<'_, '_, '_> {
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
                if let Some(&next_target) =
                    seq.per_seq_snapshot_targets.range((cursor + 1)..).next()
                    && next_target < seq.req.prompt_tokens.len()
                {
                    take = take.min(next_target - cursor);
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

        if let Some(ref mut sink) = self.trace_sink {
            sink.record_step(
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
        let mut per_seq_ckpt_ids: Vec<RequestId> = Vec::new();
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
                        self.session.cache_mut(),
                        &mut seq.lease,
                        Some(self.compute_stream),
                    )
                    .map_err(|err| fatal_cuda(format!("seal_full_pages failed: {err}")))?;
                if has_per_seq
                    && seq
                        .per_seq_snapshot_targets
                        .remove(&seq.filled_tokens.len())
                {
                    per_seq_ckpt_ids.push(item.id);
                }
            }

            if !item.produces_output {
                seq.phase = SeqPhase::Ingesting {
                    cursor: item.next_cursor,
                };
                continue;
            }

            let next_tok =
                sample_from_logits_with_params(logits, &seq.req.sampling, seq.generated as u64)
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

        for id in per_seq_ckpt_ids {
            let Some(seq) = self.active.get_mut(&id) else {
                continue;
            };
            let ckpt_res = match self.pool.checkpoint(
                self.session.cache_mut(),
                &mut seq.lease,
                Some(self.compute_stream),
            ) {
                Ok(pair) => Ok(pair),
                Err(PoolError::Denied(Denied::Busy {
                    needed_pages,
                    needed_slots,
                    ..
                })) => {
                    if let Err(err) = prepare_gpu_capacity(self.session, needed_pages, needed_slots)
                    {
                        Err(PoolError::CacheBridge {
                            detail: err.to_string(),
                        })
                    } else {
                        self.pool.checkpoint(
                            self.session.cache_mut(),
                            &mut seq.lease,
                            Some(self.compute_stream),
                        )
                    }
                }
                Err(err) => Err(err),
            };
            match ckpt_res {
                Ok((ckpt, ckpt_plan)) => {
                    self.side
                        .engine
                        .apply_copy_plan_async(&ckpt_plan)
                        .map_err(|err| fatal_cuda(err.to_string()))?;
                    let snap_sync = self
                        .session
                        .record_engine_compute_sync(self.compute_stream)
                        .map_err(|err| fatal_cuda(err.to_string()))?;
                    ckpt.record_read(self.session.cache_mut(), snap_sync);
                    self.session
                        .record_copy_plan_reads(&ckpt_plan, snap_sync)
                        .map_err(|err| fatal_cuda(err.to_string()))?;
                    drop(ckpt);
                }
                Err(err) => {
                    // PerSeq prefix caching is best-effort; never abort serving on cache pressure.
                    eprintln!(
                        "[makos] warning: skipping PerSeq VeriCache snapshot at {} tokens: {err}",
                        seq.filled_tokens.len()
                    );
                }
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
    trace_sink: Option<Box<dyn StepTraceSink>>,
) -> Result<SchedulerHandle, Diagnostic> {
    let mut caps = bundle.package.capabilities();
    caps.supports_sampling = config.supports_sampling;
    caps.supports_logprobs = false;
    caps.supports_logit_mask = false;
    if bundle
        .package
        .state_specs()
        .iter()
        .any(|spec| matches!(spec, StateSpec::PerSeq { .. }))
    {
        caps.requires_turn_boundaries = true;
    }

    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), Diagnostic>>(1);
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
        let has_per_seq = !side.state_layout.per_seq_states.is_empty();
        let (pool, _namespace) = match side.state_layout.build_pool(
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

        let eos_token_ids: BTreeSet<u32> = bundle.eos_token_ids.iter().copied().collect();
        let resident = side.engine.resident_arc();

        let mut ready_slot = Some(ready_tx);
        let mut runner_slot = Some(runner);
        let mut trace_slot = trace_sink;
        let mut pool_slot = Some(pool);

        let session_res = resident.with_cache_session(cache_cfg, |session| {
            let compute_stream = session.register_engine_compute_stream(&side.engine)?;
            let Some(pool) = pool_slot.take() else {
                return Err(Diagnostic::caller_api(
                    "spawn_gpu_scheduler",
                    "single pool initialization",
                    "missing pool",
                    "internal initialization error",
                ));
            };
            let Some(runner) = runner_slot.take() else {
                return Err(Diagnostic::caller_api(
                    "spawn_gpu_scheduler",
                    "single runner initialization",
                    "missing runner",
                    "internal initialization error",
                ));
            };

            let scheduler = GpuScheduler {
                side: &mut side,
                session,
                pool,
                compute_stream,
                caps: worker_caps,
                config,
                primary_tpp,
                has_per_seq,
                eos_token_ids,
                intake: VecDeque::new(),
                waiting: VecDeque::new(),
                active: BTreeMap::new(),
                trace_sink: trace_slot.take(),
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
            Err(Diagnostic::cuda_driver(
                "spawn_gpu_scheduler",
                "scheduler startup handshake",
                "channel disconnected",
                "GPU scheduler thread exited before completing initialization",
            ))
        }
    }
}

fn plan_per_seq_snapshot_targets(
    history: &History,
    prompt_len: usize,
    hydrated_tokens: usize,
    tokens_per_page: usize,
) -> BTreeSet<usize> {
    let mut targets = BTreeSet::new();
    if tokens_per_page == 0 {
        return targets;
    }
    if let History::Boundary { turn_end_tokens } = history {
        for &boundary in turn_end_tokens {
            let aligned = (boundary.min(prompt_len) / tokens_per_page) * tokens_per_page;
            if aligned > hydrated_tokens {
                targets.insert(aligned);
            }
        }
    }
    let final_full_page = (prompt_len / tokens_per_page) * tokens_per_page;
    if final_full_page > hydrated_tokens {
        targets.insert(final_full_page);
    }
    targets
}

fn fatal_cuda(message: String) -> FatalEngineError {
    FatalEngineError::new(ErrorCategory::CudaDriver, message)
}

fn fatal_ledger(err: makos_contract::LedgerError) -> FatalEngineError {
    FatalEngineError::new(ErrorCategory::CallerApi, err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_per_seq_snapshot_targets_flat_snaps_only_final_full_page() {
        // A 64K single-turn prompt emits exactly one snapshot target (at 65536),
        // rather than thrashing at every 1024-token prompt chunk.
        let targets = plan_per_seq_snapshot_targets(&History::Flat, 65_536, 0, 64);
        assert_eq!(targets, BTreeSet::from([65_536]));

        let partial = plan_per_seq_snapshot_targets(&History::Flat, 200, 0, 64);
        assert_eq!(partial, BTreeSet::from([192]));

        let short = plan_per_seq_snapshot_targets(&History::Flat, 40, 0, 64);
        assert!(short.is_empty());
    }

    #[test]
    fn plan_per_seq_snapshot_targets_honors_history_boundaries_and_skips_hydrated() {
        let hist = History::Boundary {
            turn_end_tokens: vec![150, 320],
        };
        let targets = plan_per_seq_snapshot_targets(&hist, 410, 128, 64);
        // 150 aligns to 128 (already hydrated -> skipped); 320 aligns to 320; prompt tail aligns to 384.
        assert_eq!(targets, BTreeSet::from([320, 384]));
    }
}
