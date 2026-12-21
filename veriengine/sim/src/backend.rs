//! Pure-CPU [`ExecutionBackend`] backed by real [`veriengine_pool::Pool`], real HostDram `VeriCache`
//! (`1 page = 1 frame`), calibrated [`BenchLatencyTable`] interpolation, and [`VeriCacheCurve`]
//! transfer timing.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard};

use veriengine_contract::{
    BackendInfo, BackendPoolStats, BenchLatencyTable, Capabilities, ErrorCategory,
    ExecutionBackend, FatalEngineError, PageTier, PrefixProbe, RequestId, StepExecOutput, StepItem,
    TokenOutput, VeriCacheCurve,
};
use veriengine_pool::{
    Checkpoint, CpuSimCacheConfig, Denied, KeyNamespace, Lease, MediaSpan, PAGED_ARENA,
    PER_SEQ_ARENA, Pool, PoolConfig, PoolError, StateSpec, TierKind, VeriCache,
    close_cpu_sim_cache, evict_cold_cpu_dram, layout_fingerprint, open_cpu_sim_cache,
};
use veriengine_step::Diagnostic;

use crate::replay::{SimReport, SimRunConfig};

pub(crate) fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(crate) struct SimReqTiming {
    pub(crate) event_idx: usize,
    pub(crate) arrival_us: f64,
    pub(crate) first_token_us: Option<f64>,
    pub(crate) last_token_us: Option<f64>,
}

pub(crate) struct SimState {
    pub(crate) pool: Pool,
    pub(crate) cache: VeriCache,
    pub(crate) has_paged: bool,
    pub(crate) has_per_seq: bool,
    pub(crate) tokens_per_page: usize,
    pub(crate) paged_pool_pages: u32,
    pub(crate) per_seq_slots: u32,
    pub(crate) latency_table: BenchLatencyTable,
    pub(crate) cache_curve: VeriCacheCurve,
    pub(crate) now_us: f64,
    pub(crate) logical_step: u64,
    pub(crate) step_executed_this_tick: bool,
    pub(crate) pending_hydrate_cost_us: f64,
    pub(crate) req_timing: BTreeMap<RequestId, SimReqTiming>,
    pub(crate) ttfts: Vec<f64>,
    pub(crate) tpots: Vec<f64>,
    pub(crate) report: SimReport,
    pub(crate) scheduled_params_toml: BTreeMap<u64, String>,
}

impl SimState {
    pub(crate) fn open(cfg: &SimRunConfig) -> Result<(Self, BackendInfo), Diagnostic> {
        let pool_cfg = PoolConfig::from_specs(&cfg.specs, cfg.paged_pool_pages, cfg.per_seq_slots)
            .map_err(|e| {
                Diagnostic::verify(
                    "SimRunConfig.specs",
                    "valid PoolConfig",
                    "PoolError",
                    format!("invalid PoolConfig: {e}"),
                )
            })?;
        let has_paged = cfg
            .specs
            .iter()
            .any(|s| matches!(s, StateSpec::Paged { .. }));
        let has_per_seq = cfg
            .specs
            .iter()
            .any(|s| matches!(s, StateSpec::PerSeq { .. }));
        let primary_tpp = cfg.specs.iter().find_map(|s| match s {
            StateSpec::Paged {
                tokens_per_page, ..
            } => Some(*tokens_per_page as usize),
            _ => None,
        });
        let tokens_per_page = primary_tpp.unwrap_or(1).max(1);

        let fp = layout_fingerprint(&cfg.specs, "policy-sim").map_err(|e| {
            Diagnostic::verify(
                "SimRunConfig.specs",
                "valid layout fingerprint",
                "PoolError",
                format!("layout_fingerprint failed: {e}"),
            )
        })?;
        let ns = KeyNamespace::new("policy-sim", fp).map_err(|e| {
            Diagnostic::verify(
                "SimRunConfig.namespace",
                "valid KeyNamespace",
                "PoolError",
                format!("KeyNamespace::new failed: {e}"),
            )
        })?;
        let sim_cache_cfg = CpuSimCacheConfig::new(
            cfg.paged_pool_pages.max(1),
            if has_per_seq {
                cfg.per_seq_slots.max(2)
            } else {
                0
            },
        );
        let cache = open_cpu_sim_cache(&cfg.specs, &sim_cache_cfg).map_err(|e| {
            Diagnostic::verify(
                "SimRunConfig.cache",
                "open CPU simulation VeriCache",
                "PoolError",
                format!("open_cpu_sim_cache failed: {e}"),
            )
        })?;
        let pool = Pool::new(pool_cfg, ns).map_err(|e| {
            Diagnostic::verify(
                "SimRunConfig.pool",
                "valid Pool",
                "PoolError",
                format!("Pool::new failed: {e}"),
            )
        })?;

        let info = BackendInfo {
            capabilities: Capabilities {
                supports_sampling: true,
                supports_logprobs: false,
                supports_logit_mask: false,
                max_context_tokens: cfg.max_context_tokens,
                tool_parser_hint: None,
                requires_turn_boundaries: has_per_seq,
                max_speculative_tokens: 0,
                supported_modalities: vec![
                    veriengine_pool::MediaModality::Image,
                    veriengine_pool::MediaModality::Video,
                    veriengine_pool::MediaModality::Audio,
                ],
                batch_invariant: false,
            },
            state_specs: cfg.specs.clone(),
            primary_tpp,
            has_per_seq,
            cache_enabled: has_paged || has_per_seq,
            cache_tenant_id: cfg.cache_tenant_id.clone(),
            max_batch_tokens: cfg.max_batch_tokens.max(1),
            max_batch_seqs: cfg.max_batch_seqs.max(1),
            graph_buckets: cfg.graph_buckets.clone(),
            eos_token_ids: BTreeSet::new(),
        };

        let state = Self {
            pool,
            cache,
            has_paged,
            has_per_seq,
            tokens_per_page,
            paged_pool_pages: cfg.paged_pool_pages,
            per_seq_slots: cfg.per_seq_slots,
            latency_table: cfg.latency_table.clone(),
            cache_curve: cfg.cache_curve.clone(),
            now_us: 0.0,
            logical_step: 0,
            step_executed_this_tick: false,
            pending_hydrate_cost_us: 0.0,
            req_timing: BTreeMap::new(),
            ttfts: Vec::new(),
            tpots: Vec::new(),
            report: SimReport::default(),
            scheduled_params_toml: cfg.scheduled_params_toml.clone(),
        };
        Ok((state, info))
    }

    pub(crate) fn finalize(mut self) -> Result<SimReport, Diagnostic> {
        let mut cache = self.cache;
        let _ = self.pool.poll(&mut cache);
        if self.has_paged {
            let _ = evict_cold_cpu_dram(
                &mut cache,
                PAGED_ARENA,
                (self.paged_pool_pages as usize).saturating_mul(4),
            );
        }
        if self.has_per_seq {
            let _ = evict_cold_cpu_dram(
                &mut cache,
                PER_SEQ_ARENA,
                (self.per_seq_slots as usize).saturating_mul(4),
            );
        }
        let _ = self.pool.poll(&mut cache);
        let final_stats = self.pool.stats(&cache);
        self.report.leaked_pages = final_stats
            .total_pages
            .saturating_sub(final_stats.free_pages) as u32;
        self.report.leaked_slots = final_stats
            .usable_slots
            .saturating_sub(final_stats.free_slots) as u32;
        let _ = close_cpu_sim_cache(cache);

        self.report.ttft_p50_us = percentile(&mut self.ttfts, 0.50);
        self.report.ttft_p99_us = percentile(&mut self.ttfts, 0.99);
        self.report.tpot_p50_us = percentile(&mut self.tpots, 0.50);
        self.report.tpot_p99_us = percentile(&mut self.tpots, 0.99);
        self.report.throughput_tok_per_s = if self.report.total_sim_us > 0.0 {
            (self.report.total_generated_tokens as f64) / (self.report.total_sim_us * 1e-6)
        } else {
            0.0
        };
        Ok(self.report)
    }
}

/// Pure-CPU [`ExecutionBackend`] backed by real [`veriengine_pool::Pool`], real HostDram `VeriCache`
/// (`1 page = 1 frame`), calibrated [`BenchLatencyTable`] interpolation, and [`VeriCacheCurve`]
/// transfer timing.
pub struct SimBackend {
    info: BackendInfo,
    state: Arc<Mutex<SimState>>,
}

impl SimBackend {
    pub(crate) fn new(info: BackendInfo, state: Arc<Mutex<SimState>>) -> Self {
        Self { info, state }
    }
}

impl ExecutionBackend for SimBackend {
    type Lease = Lease;
    type Checkpoint = Checkpoint;

    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn pool_stats(&self, active_leases: &[&Lease]) -> BackendPoolStats {
        let guard = lock_unpoisoned(&self.state);
        let stats = guard.pool.stats(&guard.cache);
        let occupied = stats.total_pages.saturating_sub(stats.free_pages);
        let mut unique_active_pages = BTreeSet::new();
        for lease in active_leases {
            unique_active_pages.extend(lease.page_table().iter().copied());
        }
        let cached_pages = occupied.saturating_sub(unique_active_pages.len());
        BackendPoolStats {
            total_pages: stats.total_pages,
            free_pages: stats.free_pages,
            cached_pages,
            total_slots: stats.usable_slots,
            free_slots: stats.free_slots,
            quarantined_slots: stats.quarantined_slots,
        }
    }

    fn probe_prefix(
        &self,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        max_tokens: usize,
    ) -> PrefixProbe {
        if !self.info.cache_enabled {
            return PrefixProbe::default();
        }
        let guard = lock_unpoisoned(&self.state);
        if !guard.has_paged {
            let bounds = guard.pool.probe_hydratable_boundaries_with_media(
                &guard.cache,
                prompt_tokens,
                media_spans,
                max_tokens,
            );
            let Some((hit_tokens, tiers)) = bounds.into_iter().last() else {
                return PrefixProbe::default();
            };
            let page_tiers: Vec<PageTier> = tiers
                .into_iter()
                .map(|tier| match tier {
                    TierKind::Gpu => PageTier::HotGpu,
                    TierKind::Dram => PageTier::HostDram,
                    TierKind::Nvme => PageTier::LocalNvme,
                })
                .collect();
            return PrefixProbe {
                hit_pages: page_tiers.len(),
                hit_tokens,
                page_tiers,
            };
        }
        let tiers = guard.pool.probe_prefix_with_media(
            &guard.cache,
            prompt_tokens,
            media_spans,
            max_tokens,
        );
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
            hit_tokens: hit_pages.saturating_mul(guard.tokens_per_page),
            page_tiers,
        }
    }

    fn poll_cache(&mut self) -> Result<(), FatalEngineError> {
        let mut guard = lock_unpoisoned(&self.state);
        let SimState { pool, cache, .. } = &mut *guard;
        let _ = pool
            .poll(cache)
            .map_err(|err| FatalEngineError::new(ErrorCategory::CallerApi, err.to_string()))?;
        Ok(())
    }

    fn evict_cold(
        &mut self,
        target_pages: usize,
        target_slots: usize,
    ) -> Result<usize, FatalEngineError> {
        let mut guard = lock_unpoisoned(&self.state);
        let SimState {
            cache,
            has_paged,
            has_per_seq,
            report,
            ..
        } = &mut *guard;
        let mut evicted_pages = 0usize;
        let mut evicted_slots = 0usize;
        if *has_paged && target_pages > 0 {
            evicted_pages = evict_cold_cpu_dram(cache, PAGED_ARENA, target_pages);
        }
        if *has_per_seq && target_slots > 0 {
            evicted_slots = evict_cold_cpu_dram(cache, PER_SEQ_ARENA, target_slots);
        }
        report.evicted_pages = report.evicted_pages.saturating_add(evicted_pages);
        Ok(evicted_pages.saturating_add(evicted_slots))
    }

    fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Lease, PoolError> {
        let mut guard = lock_unpoisoned(&self.state);
        let SimState {
            pool,
            cache,
            report,
            ..
        } = &mut *guard;
        match pool.lease(cache, capacity_tokens) {
            Ok((lease, _plan)) => Ok(lease),
            Err(err @ PoolError::Denied(Denied::Busy { .. })) => {
                report.busy_retries = report.busy_retries.saturating_add(1);
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    fn hydrate_prefix(
        &mut self,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        max_hydrate_tokens: usize,
        capacity_tokens: usize,
    ) -> Result<(Lease, usize), PoolError> {
        let mut guard = lock_unpoisoned(&self.state);
        let SimState {
            pool,
            cache,
            cache_curve,
            pending_hydrate_cost_us,
            report,
            ..
        } = &mut *guard;
        match pool.hydrate_from_cache_with_media(
            cache,
            None,
            (prompt_tokens, media_spans),
            max_hydrate_tokens,
            capacity_tokens,
            None,
        ) {
            Ok(hyd) => {
                if hyd.cache_hit_pages > 0 {
                    report.dram_hit_pages =
                        report.dram_hit_pages.saturating_add(hyd.cache_hit_pages);
                    *pending_hydrate_cost_us +=
                        cache_curve.estimate_dram_fetch_us(hyd.cache_hit_pages);
                }
                Ok((hyd.lease, hyd.hydrated_tokens))
            }
            Err(err @ PoolError::Denied(Denied::Busy { .. })) => {
                report.busy_retries = report.busy_retries.saturating_add(1);
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    fn grow_lease(
        &mut self,
        lease: &mut Lease,
        new_capacity_tokens: usize,
    ) -> Result<(), PoolError> {
        let mut guard = lock_unpoisoned(&self.state);
        let SimState {
            pool,
            cache,
            report,
            ..
        } = &mut *guard;
        match pool.ensure_capacity(cache, lease, new_capacity_tokens) {
            Ok(()) => Ok(()),
            Err(err @ PoolError::Denied(Denied::Busy { .. })) => {
                report.busy_retries = report.busy_retries.saturating_add(1);
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    fn fork_lease(
        &mut self,
        src: &mut Lease,
        prefix_tokens: usize,
        new_capacity_tokens: usize,
    ) -> Result<Lease, PoolError> {
        let mut guard = lock_unpoisoned(&self.state);
        let SimState {
            pool,
            cache,
            report,
            ..
        } = &mut *guard;
        match pool.fork(cache, src, prefix_tokens, new_capacity_tokens, None) {
            Ok((child, _plan)) => Ok(child),
            Err(err @ PoolError::Denied(Denied::Busy { .. })) => {
                report.busy_retries = report.busy_retries.saturating_add(1);
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    fn seal_full_pages(&mut self, lease: &mut Lease) -> Result<usize, FatalEngineError> {
        let mut guard = lock_unpoisoned(&self.state);
        let SimState {
            pool,
            cache,
            cache_curve,
            now_us,
            report,
            ..
        } = &mut *guard;
        let sealed = pool
            .seal_full_pages(cache, lease, None)
            .map_err(|err| FatalEngineError::new(ErrorCategory::CallerApi, err.to_string()))?;
        if sealed > 0 {
            report.published_pages = report.published_pages.saturating_add(sealed);
            let pub_us = cache_curve.estimate_dram_publish_us(sealed);
            *now_us += pub_us;
            report.total_sim_us += pub_us;
        }
        Ok(sealed)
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
        let mut guard = lock_unpoisoned(&self.state);
        let SimState {
            pool,
            cache,
            cache_curve,
            now_us,
            report,
            ..
        } = &mut *guard;
        let shared_before = lease.shared_pages();
        match pool.checkpoint(cache, lease, None) {
            Ok((ckpt, _plan)) => {
                let newly_sealed = lease.shared_pages().saturating_sub(shared_before);
                if newly_sealed > 0 {
                    report.published_pages = report.published_pages.saturating_add(newly_sealed);
                    let pub_us = cache_curve.estimate_dram_publish_us(newly_sealed);
                    *now_us += pub_us;
                    report.total_sim_us += pub_us;
                }
                Ok(ckpt)
            }
            Err(err @ PoolError::Denied(Denied::Busy { .. })) => {
                report.busy_retries = report.busy_retries.saturating_add(1);
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    fn release_lease(
        &mut self,
        mut lease: Lease,
        seal_before_release: bool,
    ) -> Result<(), FatalEngineError> {
        let mut guard = lock_unpoisoned(&self.state);
        let has_paged = guard.has_paged;
        let SimState {
            pool,
            cache,
            cache_curve,
            now_us,
            report,
            ..
        } = &mut *guard;
        if seal_before_release && has_paged {
            let sealed = pool
                .seal_full_pages(cache, &mut lease, None)
                .map_err(|err| FatalEngineError::new(ErrorCategory::CallerApi, err.to_string()))?;
            if sealed > 0 {
                report.published_pages = report.published_pages.saturating_add(sealed);
                let pub_us = cache_curve.estimate_dram_publish_us(sealed);
                *now_us += pub_us;
                report.total_sim_us += pub_us;
            }
        }
        pool.abort(cache, lease, None)
            .map_err(|err| FatalEngineError::new(ErrorCategory::CallerApi, err.to_string()))?;
        let _ = pool
            .poll(cache)
            .map_err(|err| FatalEngineError::new(ErrorCategory::CallerApi, err.to_string()))?;
        Ok(())
    }

    fn execute_step(
        &mut self,
        items: &[StepItem<'_, Lease>],
    ) -> Result<StepExecOutput, FatalEngineError> {
        let mut guard = lock_unpoisoned(&self.state);
        if items.is_empty() {
            return Ok(StepExecOutput {
                emitted_tokens: Vec::new(),
                accepted_chunk_lens: Vec::new(),
                next_draft_tokens: Vec::new(),
                step_us: 0,
                program_name: "forward".to_owned(),
            });
        }

        let mut total_q = 0usize;
        let mut sum_ctx = 0usize;
        let mut all_single_token = true;
        for item in items {
            let q = item.chunk_tokens.len().max(1);
            if q > 1 {
                all_single_token = false;
            }
            total_q = total_q.saturating_add(q);
            sum_ctx = sum_ctx.saturating_add(item.lease.filled_len().saturating_add(q));
        }

        let mean_ctx = sum_ctx.div_ceil(items.len()).max(1);
        let hydrate_add_us = std::mem::take(&mut guard.pending_hydrate_cost_us);
        let step_us_f64 =
            guard
                .latency_table
                .estimate_step_us(all_single_token, items.len(), total_q, mean_ctx)
                + hydrate_add_us;
        guard.now_us += step_us_f64;
        guard.report.total_sim_us += step_us_f64;
        guard.report.steps_executed = guard.report.steps_executed.saturating_add(1);
        guard.step_executed_this_tick = true;
        let now_us = guard.now_us;

        let mut emitted_tokens = Vec::with_capacity(items.len());
        let mut accepted_chunk_lens = Vec::with_capacity(items.len());
        let next_draft_tokens = vec![Vec::new(); items.len()];
        for item in items {
            accepted_chunk_lens.push(item.chunk_tokens.len());
            if !item.produces_output {
                emitted_tokens.push(Vec::new());
                continue;
            }
            let event_idx = if let Some(meta) = guard.req_timing.get_mut(&item.id) {
                let idx = meta.event_idx;
                if item.generated_so_far == 0 {
                    let ttft = (now_us - meta.arrival_us).max(0.0);
                    meta.first_token_us = Some(now_us);
                    meta.last_token_us = Some(now_us);
                    guard.ttfts.push(ttft);
                } else {
                    let prev_us = meta.last_token_us.unwrap_or(now_us);
                    meta.last_token_us = Some(now_us);
                    guard.tpots.push((now_us - prev_us).max(0.0));
                }
                idx
            } else {
                usize::try_from(item.id.0).unwrap_or(0)
            };
            let emit_count = item.draft_tokens.len().saturating_add(1);
            let mut seq_emitted = Vec::with_capacity(emit_count);
            for offset in 0..emit_count {
                guard.report.total_generated_tokens =
                    guard.report.total_generated_tokens.saturating_add(1);
                let synth_tok = ((event_idx as u32)
                    .wrapping_mul(31)
                    .wrapping_add((item.generated_so_far + offset) as u32)
                    .wrapping_add(7))
                    % 63_999
                    + 1;
                seq_emitted.push(TokenOutput {
                    token_id: synth_tok,
                    logprob: None,
                });
            }
            emitted_tokens.push(seq_emitted);
        }

        Ok(StepExecOutput {
            emitted_tokens,
            accepted_chunk_lens,
            next_draft_tokens,
            step_us: step_us_f64.round().max(1.0) as u64,
            program_name: "forward".to_owned(),
        })
    }

    fn begin_speculative_step(&mut self, lease: &mut Lease) -> Result<(), PoolError> {
        let mut guard = lock_unpoisoned(&self.state);
        let SimState {
            pool,
            cache,
            report,
            ..
        } = &mut *guard;
        match pool.begin_speculative_step(cache, lease, None) {
            Ok(_plan) => Ok(()),
            Err(err @ PoolError::Denied(Denied::Busy { .. })) => {
                report.busy_retries = report.busy_retries.saturating_add(1);
                Err(err)
            }
            Err(err) => Err(err),
        }
    }

    fn commit_speculative_step(&mut self, lease: &mut Lease) -> Result<(), FatalEngineError> {
        let mut guard = lock_unpoisoned(&self.state);
        let SimState { pool, cache, .. } = &mut *guard;
        pool.commit_speculative_step(cache, lease, None)
            .map_err(|err| FatalEngineError::new(ErrorCategory::CallerApi, err.to_string()))
    }

    fn rollback_speculative_step(&mut self, lease: &mut Lease) -> Result<(), FatalEngineError> {
        let mut guard = lock_unpoisoned(&self.state);
        let SimState { pool, cache, .. } = &mut *guard;
        pool.rollback_speculative_step(cache, lease, None)
            .map_err(|err| FatalEngineError::new(ErrorCategory::CallerApi, err.to_string()))
    }

    fn poll_params_toml(&mut self) -> Option<String> {
        let mut guard = lock_unpoisoned(&self.state);
        let step = guard.logical_step;
        let next_key = guard
            .scheduled_params_toml
            .range(..=step)
            .next()
            .map(|(&k, _)| k)?;
        guard.scheduled_params_toml.remove(&next_key)
    }
}

fn percentile(values: &mut [f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let idx = ((values.len() - 1) as f64 * q).round() as usize;
    values[idx.min(values.len() - 1)]
}
