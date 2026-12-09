//! Pure-mechanism GPU [`ExecutionBackend`] ([`GpuBackend`]) and background scheduler spawners
//! ([`spawn_gpu_scheduler`] / [`spawn_gpu_scheduler_with`]).
//!
//! Encapsulates `GpuModelRunner`, single-token CUDA Graph shape bucketing with an isolated
//! padding lease, `ResidentCacheSession` + `Pool`, async `CopyPlan` execution, stream read
//! watermarks, step-boundary `params.toml` file watching, and [`StepTraceSink`] /
//! [`RequestTraceSink`] recording so any generic [`makos_contract::SchedulerFactory`] executes
//! identically on live GPUs and in pure-CPU simulation.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime};

use makos_contract::{
    AnonymizedRequestEvent, BackendInfo, BackendPoolStats, BaselineParams,
    BaselineSchedulerFactory, ErrorCategory, ExecutionBackend, FatalEngineError, PageTier,
    PrefixProbe, RequestTraceSink, SchedulerFactory, SchedulerHandle, StepExecOutput, StepItem,
    StepTraceSink, TokenOutput, sample_from_logits_with_params, spawn_scheduler_with,
};
use makos_cuda::ResidentCacheSession;
use makos_pool::{
    Checkpoint, Lease, PAGED_ARENA, PER_SEQ_ARENA, Pool, PoolError, StateSpec, StreamId, TierKind,
};
use makos_step::{Diagnostic, VerifiedStepGraph};

use crate::ModelRuntimeBundle;
use crate::cache_ops::{ensure_nvme_staging_slot, prepare_gpu_capacity};
use crate::runner::{GpuModelRunner, ShapeBucketingConfig};
use crate::state_layout::StateRuntimeLayout;

const DEFAULT_MAX_QUEUE_DEPTH: usize = 256;
const FAST_STAT_GRACE_WINDOW: Duration = Duration::from_millis(100);

/// Configuration for [`spawn_gpu_scheduler`] and [`spawn_gpu_scheduler_with`].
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
    /// Optional Host DRAM frame capacity override for `PER_SEQ_ARENA` (defaults to `vericache_dram_frames`).
    pub vericache_per_seq_dram_frames: Option<u32>,
    /// Optional local NVMe spill/promotion directory (active when `vericache_dram_frames > 0`).
    pub vericache_nvme_dir: Option<PathBuf>,
    /// Local NVMe frame capacity when `vericache_nvme_dir` is set.
    pub vericache_nvme_frames: u32,
    /// Optional local NVMe frame capacity override for `PER_SEQ_ARENA` (defaults to `vericache_nvme_frames`).
    pub vericache_per_seq_nvme_frames: Option<u32>,
    /// Namespace tenant identifier eligible for `VeriCache` prefix reuse and sealing.
    pub vericache_tenant_id: String,
    /// Optional path to a `params.toml` file checked and atomically hot-reloaded at step boundaries.
    pub policy_params_path: Option<PathBuf>,
    /// Optional sorted CUDA Graph shape buckets for pure single-token autoregressive steps
    /// (e.g., `vec![1, 2, 4, 8, 16]`; empty disables padding).
    pub single_token_batch_buckets: Vec<usize>,
}

impl Default for GpuSchedulerConfig {
    fn default() -> Self {
        Self {
            max_queue_depth: DEFAULT_MAX_QUEUE_DEPTH,
            eager_mode: false,
            supports_sampling: true,
            vericache_dram_frames: 0,
            vericache_per_seq_dram_frames: None,
            vericache_nvme_dir: None,
            vericache_nvme_frames: 0,
            vericache_per_seq_nvme_frames: None,
            vericache_tenant_id: "default".to_owned(),
            policy_params_path: None,
            single_token_batch_buckets: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileStatKey {
    modified: Option<SystemTime>,
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
}

impl FileStatKey {
    fn from_meta(meta: &fs::Metadata) -> Self {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Self {
            modified: meta.modified().ok(),
            len: meta.len(),
            #[cfg(unix)]
            dev: meta.dev(),
            #[cfg(unix)]
            ino: meta.ino(),
            #[cfg(unix)]
            ctime: meta.ctime(),
            #[cfg(unix)]
            ctime_nsec: meta.ctime_nsec(),
        }
    }
}

struct ParamsHotReloader {
    path: PathBuf,
    initial_raw: Option<String>,
    last_stat: Option<FileStatKey>,
    last_raw: String,
    last_change_at: Instant,
}

impl ParamsHotReloader {
    fn open(path: PathBuf) -> Result<Self, Diagnostic> {
        let raw = fs::read_to_string(&path).map_err(|err| {
            Diagnostic::caller_api(
                path.display().to_string(),
                "readable scheduler params.toml",
                err.to_string(),
                "failed to read initial scheduler params.toml",
            )
        })?;
        let last_stat = fs::metadata(&path).ok().map(|m| FileStatKey::from_meta(&m));
        Ok(Self {
            path,
            initial_raw: Some(raw.clone()),
            last_stat,
            last_raw: raw,
            last_change_at: Instant::now(),
        })
    }

    /// Delivers the initial `params.toml` text on first poll, and subsequently returns updated
    /// raw TOML text whenever on-disk contents change (deduplicating identical contents so
    /// invalid edits are attempted once without per-step spam).
    fn poll_raw(&mut self) -> Option<String> {
        if let Some(init) = self.initial_raw.take() {
            return Some(init);
        }
        let stat = fs::metadata(&self.path)
            .ok()
            .map(|m| FileStatKey::from_meta(&m));
        if stat.is_some()
            && stat == self.last_stat
            && self.last_change_at.elapsed() >= FAST_STAT_GRACE_WINDOW
        {
            return None;
        }
        let Ok(raw) = fs::read_to_string(&self.path) else {
            return None;
        };
        if raw == self.last_raw {
            self.last_stat = stat;
            return None;
        }
        self.last_stat = stat;
        self.last_raw = raw.clone();
        self.last_change_at = Instant::now();
        Some(raw)
    }
}

/// Live GPU [`ExecutionBackend`] backed by a scoped `ResidentCacheSession` and `GpuModelRunner`.
pub struct GpuBackend<'s, 'b, 'r> {
    side: &'s mut GpuModelRunner<'b>,
    session: &'s mut ResidentCacheSession<'r>,
    pool: Pool,
    info: BackendInfo,
    params_reloader: Option<ParamsHotReloader>,
    bucketing: ShapeBucketingConfig,
    pad_lease: Option<Lease>,
    compute_stream: StreamId,
    trace_sink: Option<Box<dyn StepTraceSink>>,
    request_trace_sink: Option<Box<dyn RequestTraceSink>>,
    started_at: Instant,
    step_counter: u64,
}

impl GpuBackend<'_, '_, '_> {
    fn finish_traces(&mut self) {
        if let Some(mut sink) = self.trace_sink.take()
            && let Err(err) = sink.finish()
        {
            eprintln!("[makos] warning: failed to finalize step trace: {err}");
        }
        if let Some(mut sink) = self.request_trace_sink.take()
            && let Err(err) = sink.finish()
        {
            eprintln!("[makos] warning: failed to finalize request trace: {err}");
        }
    }
}

impl Drop for GpuBackend<'_, '_, '_> {
    fn drop(&mut self) {
        self.pad_lease = None;
        let _ = self.session.poll();
        self.finish_traces();
    }
}

impl ExecutionBackend for GpuBackend<'_, '_, '_> {
    type Lease = Lease;
    type Checkpoint = Checkpoint;

    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn pool_stats(&self, active_leases: &[&Lease]) -> BackendPoolStats {
        let stats = self.pool.stats(self.session.cache());
        let occupied = stats.total_pages.saturating_sub(stats.free_pages);
        let mut unique_active_pages = BTreeSet::new();
        for lease in active_leases {
            unique_active_pages.extend(lease.page_table().iter().copied());
        }
        if let Some(ref pad) = self.pad_lease {
            unique_active_pages.extend(pad.page_table().iter().copied());
        }
        let cached_pages = occupied.saturating_sub(unique_active_pages.len());

        let pad_pages = self
            .pad_lease
            .as_ref()
            .map_or(0, |pad| pad.page_table().len());
        let pad_slots = self
            .pad_lease
            .as_ref()
            .and_then(Lease::slot_id)
            .map_or(0, |_| 1);
        BackendPoolStats {
            total_pages: stats.total_pages.saturating_sub(pad_pages),
            free_pages: stats.free_pages,
            cached_pages,
            total_slots: stats.usable_slots.saturating_sub(pad_slots),
            free_slots: stats.free_slots,
            quarantined_slots: stats.quarantined_slots,
        }
    }

    fn probe_prefix(&self, prompt_tokens: &[u32], max_tokens: usize) -> PrefixProbe {
        if !self.info.cache_enabled {
            return PrefixProbe::default();
        }
        let Some(tpp) = self.info.primary_tpp else {
            return PrefixProbe::default();
        };
        if self.info.has_per_seq {
            let stats = self.pool.stats(self.session.cache());
            let pad_slots = self
                .pad_lease
                .as_ref()
                .and_then(Lease::slot_id)
                .map_or(0, |_| 1);
            if stats.usable_slots.saturating_sub(pad_slots) < 2 {
                return PrefixProbe::default();
            }
        }
        let tiers = self
            .pool
            .probe_prefix(self.session.cache(), prompt_tokens, max_tokens);
        let page_tiers: Vec<PageTier> = tiers
            .into_iter()
            .map(|tier| match tier {
                TierKind::Gpu => PageTier::HotGpu,
                TierKind::Dram => PageTier::HostDram,
                TierKind::Nvme => PageTier::LocalNvme,
            })
            .collect();
        let hit_pages = page_tiers.len();
        PrefixProbe {
            hit_pages,
            hit_tokens: hit_pages.saturating_mul(tpp),
            page_tiers,
        }
    }

    fn poll_cache(&mut self) -> Result<(), FatalEngineError> {
        let _ = self
            .session
            .poll()
            .map_err(|err| fatal_cuda(format!("session.poll failed: {err}")))?;
        Ok(())
    }

    fn evict_cold(
        &mut self,
        target_pages: usize,
        target_slots: usize,
    ) -> Result<usize, FatalEngineError> {
        let before = self.pool.stats(self.session.cache());
        let pad_pages = self
            .pad_lease
            .as_ref()
            .map_or(0, |pad| pad.page_table().len());
        let pad_slots = self
            .pad_lease
            .as_ref()
            .and_then(Lease::slot_id)
            .map_or(0, |_| 1);
        let max_free_pages = before.total_pages.saturating_sub(pad_pages);
        let max_free_slots = before.usable_slots.saturating_sub(pad_slots);
        // Translate delta eviction targets (`target_pages`/`target_slots` additional blocks to
        // reclaim) into absolute desired free counts expected by `prepare_gpu_capacity`.
        let desired_free_pages = if target_pages > 0 {
            before
                .free_pages
                .saturating_add(target_pages)
                .min(max_free_pages)
        } else {
            0
        };
        let desired_free_slots = if target_slots > 0 {
            before
                .free_slots
                .saturating_add(target_slots)
                .min(max_free_slots)
        } else {
            0
        };
        prepare_gpu_capacity(self.session, desired_free_pages, desired_free_slots)
            .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;
        let _ = self
            .session
            .poll()
            .map_err(|err| fatal_cuda(format!("session.poll failed after evict_cold: {err}")))?;
        let after = self.pool.stats(self.session.cache());
        let freed_pages = after.free_pages.saturating_sub(before.free_pages);
        let freed_slots = after.free_slots.saturating_sub(before.free_slots);
        Ok(freed_pages.saturating_add(freed_slots))
    }

    fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Lease, PoolError> {
        let (mut lease, plan) = self.pool.lease(self.session.cache_mut(), capacity_tokens)?;
        lease.set_in_flight_stream(Some(self.compute_stream));
        self.side
            .engine
            .apply_copy_plan_async(&plan)
            .map_err(|err| PoolError::CacheBridge {
                detail: err.to_string(),
            })?;
        Ok(lease)
    }

    fn hydrate_prefix(
        &mut self,
        prompt_tokens: &[u32],
        max_hydrate_tokens: usize,
        capacity_tokens: usize,
    ) -> Result<(Lease, usize), PoolError> {
        ensure_nvme_staging_slot(self.session, PAGED_ARENA).map_err(|err| {
            PoolError::CacheBridge {
                detail: err.to_string(),
            }
        })?;
        if self.info.has_per_seq {
            ensure_nvme_staging_slot(self.session, PER_SEQ_ARENA).map_err(|err| {
                PoolError::CacheBridge {
                    detail: err.to_string(),
                }
            })?;
        }
        let hyd = self.pool.hydrate_from_cache(
            self.session.cache_mut(),
            None,
            prompt_tokens,
            max_hydrate_tokens,
            capacity_tokens,
            Some(self.compute_stream),
        )?;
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
        Ok((lease, hyd.hydrated_tokens))
    }

    fn grow_lease(
        &mut self,
        lease: &mut Lease,
        new_capacity_tokens: usize,
    ) -> Result<(), PoolError> {
        self.pool
            .ensure_capacity(self.session.cache_mut(), lease, new_capacity_tokens)
    }

    fn fork_lease(
        &mut self,
        src: &mut Lease,
        prefix_tokens: usize,
        new_capacity_tokens: usize,
    ) -> Result<Lease, PoolError> {
        let (mut child, plan) = self.pool.fork(
            self.session.cache_mut(),
            src,
            prefix_tokens,
            new_capacity_tokens,
            Some(self.compute_stream),
        )?;
        child.set_in_flight_stream(Some(self.compute_stream));
        self.side
            .engine
            .apply_copy_plan_async(&plan)
            .map_err(|err| PoolError::CacheBridge {
                detail: err.to_string(),
            })?;
        if !plan.pinned_sources.is_empty() {
            let copy_sync = self
                .session
                .record_engine_compute_sync(self.compute_stream)
                .map_err(|err| PoolError::CacheBridge {
                    detail: err.to_string(),
                })?;
            self.session
                .record_copy_plan_reads(&plan, copy_sync)
                .map_err(|err| PoolError::CacheBridge {
                    detail: err.to_string(),
                })?;
        }
        Ok(child)
    }

    fn seal_full_pages(&mut self, lease: &mut Lease) -> Result<usize, FatalEngineError> {
        self.pool
            .seal_full_pages(self.session.cache_mut(), lease, Some(self.compute_stream))
            .map_err(|err| fatal_cuda(format!("seal_full_pages failed: {err}")))
    }

    fn checkpoint_lease(
        &mut self,
        lease: &mut Lease,
        token_len: usize,
    ) -> Result<Checkpoint, PoolError> {
        if token_len != lease.filled_len() {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "checkpoint_lease token_len ({token_len}) must match lease.filled_len() ({})",
                    lease.filled_len()
                ),
            });
        }
        let (ckpt, ckpt_plan) =
            self.pool
                .checkpoint(self.session.cache_mut(), lease, Some(self.compute_stream))?;
        self.side
            .engine
            .apply_copy_plan_async(&ckpt_plan)
            .map_err(|err| PoolError::CacheBridge {
                detail: err.to_string(),
            })?;
        let snap_sync = self
            .session
            .record_engine_compute_sync(self.compute_stream)
            .map_err(|err| PoolError::CacheBridge {
                detail: err.to_string(),
            })?;
        ckpt.record_read(self.session.cache_mut(), snap_sync);
        self.session
            .record_copy_plan_reads(&ckpt_plan, snap_sync)
            .map_err(|err| PoolError::CacheBridge {
                detail: err.to_string(),
            })?;
        Ok(ckpt)
    }

    fn release_lease(
        &mut self,
        mut lease: Lease,
        seal_before_release: bool,
    ) -> Result<(), FatalEngineError> {
        if seal_before_release {
            let _ = self
                .pool
                .seal_full_pages(
                    self.session.cache_mut(),
                    &mut lease,
                    Some(self.compute_stream),
                )
                .map_err(|err| fatal_cuda(format!("seal_full_pages failed on release: {err}")))?;
        }
        let read_sync = self
            .session
            .record_engine_compute_sync(self.compute_stream)
            .map_err(|err| fatal_cuda(err.to_string()))?;
        lease.record_read(self.session.cache_mut(), read_sync);
        drop(lease);
        let _ = self
            .session
            .poll()
            .map_err(|err| fatal_cuda(format!("session.poll failed on release: {err}")))?;
        Ok(())
    }

    fn execute_step(
        &mut self,
        items: &[StepItem<'_, Lease>],
    ) -> Result<StepExecOutput, FatalEngineError> {
        self.step_counter = self.step_counter.saturating_add(1);
        let mut lease_refs: Vec<&Lease> = Vec::with_capacity(items.len());
        let mut chunks: Vec<(&[u32], usize)> = Vec::with_capacity(items.len());
        for item in items {
            lease_refs.push(item.lease);
            chunks.push((item.chunk_tokens, item.start_pos));
        }
        let batch = self.side.build_multi_prompt_batch(&lease_refs, &chunks);

        let use_in_graph_greedy = self.side.supports_in_graph_sampled_tokens()
            && items
                .iter()
                .all(|item| !item.produces_output || item.sampling.is_greedy());

        let step_t0 = Instant::now();
        let (sampled_tokens, step_us) = if use_in_graph_greedy {
            let token_ids = self
                .side
                .exec_batch_greedy_tokens_bucketed(&batch, self.pad_lease.as_ref(), &self.bucketing)
                .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;
            let step_us = step_t0.elapsed().as_micros() as u64;
            if token_ids.len() != items.len() {
                return Err(fatal_cuda(format!(
                    "exec_batch_greedy_tokens returned {} tokens for {} scheduled sequences",
                    token_ids.len(),
                    items.len()
                )));
            }
            let mut out = Vec::with_capacity(items.len());
            for (item, token_id) in items.iter().zip(token_ids) {
                if !item.produces_output {
                    out.push(None);
                } else {
                    out.push(Some(TokenOutput {
                        token_id,
                        logprob: None,
                    }));
                }
            }
            (out, step_us)
        } else {
            let logits_rows = self
                .side
                .exec_batch_logits_slices_bucketed(&batch, self.pad_lease.as_ref(), &self.bucketing)
                .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;
            let step_us = step_t0.elapsed().as_micros() as u64;

            if logits_rows.len() != items.len() {
                return Err(fatal_cuda(format!(
                    "exec_batch_logits returned {} rows for {} scheduled sequences",
                    logits_rows.len(),
                    items.len()
                )));
            }

            let mut out = Vec::with_capacity(items.len());
            for (item, logits) in items.iter().zip(logits_rows) {
                if !item.produces_output {
                    out.push(None);
                    continue;
                }
                let next_tok = sample_from_logits_with_params(
                    logits,
                    &item.sampling,
                    item.generated_so_far as u64,
                )
                .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;
                out.push(Some(TokenOutput {
                    token_id: next_tok,
                    logprob: None,
                }));
            }
            (out, step_us)
        };

        let program_name = self.side.last_program_name().to_owned();
        if let Some(ref mut sink) = self.trace_sink {
            sink.record_step(
                self.step_counter,
                &program_name,
                &batch.query_lens,
                &batch.seq_lens,
                step_us,
            )
            .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;
        }

        Ok(StepExecOutput {
            sampled_tokens,
            step_us,
            program_name,
        })
    }

    fn poll_params_toml(&mut self) -> Option<String> {
        self.params_reloader
            .as_mut()
            .and_then(ParamsHotReloader::poll_raw)
    }

    fn record_request_event(
        &mut self,
        mut event: AnonymizedRequestEvent,
    ) -> Result<(), FatalEngineError> {
        if let Some(ref mut sink) = self.request_trace_sink {
            if event.arrival_us == 0 {
                event.arrival_us = self.started_at.elapsed().as_micros() as u64;
            }
            sink.record_request(&event)
                .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;
        }
        Ok(())
    }
}

/// Spawns a dedicated GPU scheduler thread using the default [`BaselineSchedulerFactory`]
/// (configured from `bundle` and `config`, with optional step-boundary `params.toml` hot reload).
pub fn spawn_gpu_scheduler(
    bundle: ModelRuntimeBundle,
    verified_override: Option<VerifiedStepGraph>,
    config: GpuSchedulerConfig,
    trace_sink: Option<Box<dyn StepTraceSink>>,
) -> Result<SchedulerHandle, Diagnostic> {
    let default_params = BaselineParams {
        max_batch_tokens: bundle.max_batch_tokens.max(1),
        max_batch_seqs: bundle.max_batch_seqs.max(1),
        max_prompt_chunk_tokens: bundle.max_batch_tokens.max(1),
        max_queue_depth: config.max_queue_depth.max(1),
        prioritize_generating: true,
        min_prefix_cache_tokens: 1,
        ..BaselineParams::default()
    };
    let factory = BaselineSchedulerFactory::new(default_params)?;
    spawn_gpu_scheduler_with(bundle, verified_override, config, factory, trace_sink, None)
}

/// Spawns a dedicated GPU scheduler thread driving an arbitrary generic [`SchedulerFactory`]
/// over [`GpuBackend`], with optional step-boundary `params.toml` hot reload and trace sinks.
pub fn spawn_gpu_scheduler_with<F: SchedulerFactory>(
    bundle: ModelRuntimeBundle,
    verified_override: Option<VerifiedStepGraph>,
    config: GpuSchedulerConfig,
    factory: F,
    trace_sink: Option<Box<dyn StepTraceSink>>,
    request_trace_sink: Option<Box<dyn RequestTraceSink>>,
) -> Result<SchedulerHandle, Diagnostic> {
    let params_reloader = match config.policy_params_path.clone() {
        Some(path) => Some(ParamsHotReloader::open(path)?),
        None => None,
    };

    let state_specs = bundle.package.state_specs();
    let mut caps = bundle.package.capabilities();
    caps.supports_sampling = config.supports_sampling;
    caps.supports_logprobs = false;
    caps.supports_logit_mask = false;
    if state_specs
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

        let cache_cfg = match StateRuntimeLayout::build_cache_config_with_per_seq(
            config.vericache_dram_frames,
            config.vericache_per_seq_dram_frames,
            config.vericache_nvme_dir.as_deref(),
            config.vericache_nvme_frames,
            config.vericache_per_seq_nvme_frames,
        ) {
            Ok(cfg) => cfg,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        };

        let eos_token_ids: BTreeSet<u32> = bundle.eos_token_ids.iter().copied().collect();
        let cache_enabled = config.vericache_dram_frames > 0 && primary_tpp.is_some();
        let info = BackendInfo {
            capabilities: worker_caps,
            state_specs,
            primary_tpp,
            has_per_seq,
            cache_enabled,
            cache_tenant_id: Some(config.vericache_tenant_id.clone()),
            max_batch_tokens: side.bundle.max_batch_tokens.max(1),
            max_batch_seqs: side.bundle.max_batch_seqs.max(1),
            graph_buckets: config.single_token_batch_buckets.clone(),
            eos_token_ids,
        };
        let resident = side.engine.resident_arc();

        let mut ready_slot = Some(ready_tx);
        let mut runner_slot = Some(runner);
        let mut trace_slot = trace_sink;
        let mut req_trace_slot = request_trace_sink;
        let mut pool_slot = Some(pool);
        let mut factory_slot = Some(factory);
        let mut reloader_slot = params_reloader;
        let mut info_slot = Some(info);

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
            let Some(factory) = factory_slot.take() else {
                return Err(Diagnostic::caller_api(
                    "spawn_gpu_scheduler",
                    "single scheduler factory initialization",
                    "missing scheduler factory",
                    "internal initialization error",
                ));
            };
            let Some(info) = info_slot.take() else {
                return Err(Diagnostic::caller_api(
                    "spawn_gpu_scheduler",
                    "single backend info initialization",
                    "missing backend info",
                    "internal initialization error",
                ));
            };

            let bucketing = ShapeBucketingConfig {
                single_token_batch_buckets: config.single_token_batch_buckets.clone(),
            };
            let pad_lease = if !bucketing.single_token_batch_buckets.is_empty()
                && !side.state_layout.paged_states.is_empty()
            {
                let lease = pool
                    .lease_paged_only(session.cache_mut(), 1)
                    .map_err(|err| {
                        Diagnostic::caller_api(
                            "single_token_batch_buckets",
                            "1 free GPU page for shape-bucketing padding lease",
                            err.to_string(),
                            "failed to reserve isolated padding page for CUDA Graph shape bucketing",
                        )
                    })?;
                Some(lease)
            } else {
                None
            };

            let backend = GpuBackend {
                side: &mut side,
                session,
                pool,
                info,
                params_reloader: reloader_slot.take(),
                bucketing,
                pad_lease,
                compute_stream,
                trace_sink: trace_slot.take(),
                request_trace_sink: req_trace_slot.take(),
                started_at: Instant::now(),
                step_counter: 0,
            };

            let scheduler = factory.build(backend)?;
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

fn fatal_cuda(message: String) -> FatalEngineError {
    FatalEngineError::new(ErrorCategory::CudaDriver, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_hot_reloader_delivers_initial_deduplicates_and_detects_same_tick_updates() {
        let dir = std::env::temp_dir().join(format!(
            "makos-runtime-params-reload-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("params.toml");

        let initial_toml = "max_prompt_chunk_tokens = 128\n";
        fs::write(&path, initial_toml).unwrap();
        let mut reloader = ParamsHotReloader::open(path.clone()).expect("open initial");
        assert_eq!(reloader.poll_raw().as_deref(), Some(initial_toml));
        assert!(reloader.poll_raw().is_none());

        // Write invalid TOML -> delivered once, then deduplicated on repeat polls.
        let bad_toml = "max_batch_tokens = 0\n";
        fs::write(&path, bad_toml).unwrap();
        assert_eq!(reloader.poll_raw().as_deref(), Some(bad_toml));
        assert!(reloader.poll_raw().is_none());

        // Same-tick overwrite with same-length valid update -> detected immediately!
        let updated_toml = "max_prompt_chunk_tokens = 256\n";
        fs::write(&path, updated_toml).unwrap();
        assert_eq!(reloader.poll_raw().as_deref(), Some(updated_toml));
        assert!(reloader.poll_raw().is_none());

        // Atomic rename replacement with identical length after grace window -> detected via inode/ctime!
        reloader.last_change_at = Instant::now() - Duration::from_secs(1);
        let tmp_path = dir.join("params.toml.tmp");
        let renamed_toml = "max_prompt_chunk_tokens = 512\n";
        fs::write(&tmp_path, renamed_toml).unwrap();
        fs::rename(&tmp_path, &path).unwrap();
        assert_eq!(reloader.poll_raw().as_deref(), Some(renamed_toml));
        assert!(reloader.poll_raw().is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shape_bucketing_selects_smallest_covering_bucket_within_max() {
        let cfg = ShapeBucketingConfig {
            single_token_batch_buckets: vec![1, 2, 4, 8, 16],
        };
        assert_eq!(cfg.select_bucket(1, 8), Some(1));
        assert_eq!(cfg.select_bucket(3, 8), Some(4));
        assert_eq!(cfg.select_bucket(5, 8), Some(8));
        assert_eq!(cfg.select_bucket(9, 8), None);
        assert_eq!(ShapeBucketingConfig::default().select_bucket(3, 8), None);
    }
}
