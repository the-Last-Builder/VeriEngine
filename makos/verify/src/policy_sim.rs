//! Pure-CPU calibrated trace-replay simulator ([`SimBackend`], [`run_trace_replay`]) and seeded
//! randomized property-testing harness ([`run_scheduler_property_suite`]) for generic
//! [`makos_contract::SchedulerFactory`] implementations.
//!
//! Executes the exact same `Scheduler<B: ExecutionBackend>` code on CPU over the real
//! [`makos_pool::Pool`] allocator and real HostDram `VeriCache` (strict `1 page = 1 frame`),
//! consuming GPU-calibrated [`BenchLatencyTable`] and [`VeriCacheCurve`] measurements with zero
//! CUDA dependencies, zero wall-clock reads, and bit-exact determinism.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::RangeInclusive;
use std::sync::{Arc, Mutex, MutexGuard};

use makos_contract::{
    AbortFlag, AnonymizedRequestEvent, BackendInfo, BackendPoolStats, BenchLatencyTable,
    Capabilities, ErrorCategory, ExecutionBackend, FatalEngineError, FinishReason, History,
    PageTier, PrefixProbe, QueuedRequest, RequestId, SamplingParams, SchedulerDriver,
    SchedulerFactory, StepExecOutput, StepItem, TenantId, TerminalState, TokenOutput,
    VeriCacheCurve,
};
use makos_pool::{
    Checkpoint, CpuSimCacheConfig, Denied, KeyNamespace, Lease, PAGED_ARENA, PER_SEQ_ARENA, Pool,
    PoolConfig, PoolError, StateSpec, TierKind, VeriCache, close_cpu_sim_cache,
    evict_cold_cpu_dram, layout_fingerprint, open_cpu_sim_cache,
};
use makos_step::Diagnostic;

fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Pure-CPU trace-replay simulator configuration consuming GPU-calibrated [`BenchLatencyTable`]
/// and [`VeriCacheCurve`] measurements.
#[derive(Clone, Debug)]
pub struct SimRunConfig {
    pub specs: Vec<StateSpec>,
    pub paged_pool_pages: u32,
    pub per_seq_slots: u32,
    pub max_context_tokens: usize,
    pub max_batch_tokens: usize,
    pub max_batch_seqs: usize,
    pub max_steps: u64,
    pub graph_buckets: Vec<usize>,
    pub latency_table: BenchLatencyTable,
    pub cache_curve: VeriCacheCurve,
    /// Optional single-tenant cache filter (`None` = all tenants cache-eligible in simulation).
    pub cache_tenant_id: Option<String>,
    /// Optional request indices aborted mid-flight after generating `k` tokens (`0` = while waiting).
    pub abort_after_tokens: BTreeMap<usize, usize>,
    /// Optional step-keyed raw `params.toml` updates delivered via `poll_params_toml`
    /// (`0` = initial startup config; `k >= 1` = delivered at logical step `k`).
    pub scheduled_params_toml: BTreeMap<u64, String>,
}

impl SimRunConfig {
    /// Creates a simulation configuration with sensible batching defaults (`max_batch_tokens = 1024`,
    /// `max_batch_seqs = 64`, `max_steps = 2000`, all tenants cache-eligible).
    #[must_use]
    pub fn new(
        specs: Vec<StateSpec>,
        paged_pool_pages: u32,
        per_seq_slots: u32,
        max_context_tokens: usize,
        latency_table: BenchLatencyTable,
        cache_curve: VeriCacheCurve,
    ) -> Self {
        Self {
            specs,
            paged_pool_pages,
            per_seq_slots,
            max_context_tokens,
            max_batch_tokens: 1024,
            max_batch_seqs: 64,
            max_steps: 2000,
            graph_buckets: Vec::new(),
            latency_table,
            cache_curve,
            cache_tenant_id: None,
            abort_after_tokens: BTreeMap::new(),
            scheduled_params_toml: BTreeMap::new(),
        }
    }
}

/// Complete deterministic replay metrics emitted by [`run_trace_replay`].
#[must_use]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SimReport {
    pub completed: usize,
    pub rejected: usize,
    pub aborted: usize,
    pub steps_executed: u64,
    pub total_sim_us: f64,
    pub total_generated_tokens: usize,
    pub throughput_tok_per_s: f64,
    pub ttft_p50_us: f64,
    pub ttft_p99_us: f64,
    pub tpot_p50_us: f64,
    pub tpot_p99_us: f64,
    pub max_wait_steps: u64,
    pub dram_hit_pages: usize,
    pub published_pages: usize,
    pub evicted_pages: usize,
    pub busy_retries: usize,
    pub leaked_pages: u32,
    pub leaked_slots: u32,
}

struct SimReqTiming {
    event_idx: usize,
    arrival_us: f64,
    first_token_us: Option<f64>,
    last_token_us: Option<f64>,
}

struct SimState {
    pool: Pool,
    cache: VeriCache,
    has_paged: bool,
    has_per_seq: bool,
    tokens_per_page: usize,
    paged_pool_pages: u32,
    per_seq_slots: u32,
    latency_table: BenchLatencyTable,
    cache_curve: VeriCacheCurve,
    now_us: f64,
    logical_step: u64,
    step_executed_this_tick: bool,
    pending_hydrate_cost_us: f64,
    req_timing: BTreeMap<RequestId, SimReqTiming>,
    ttfts: Vec<f64>,
    tpots: Vec<f64>,
    report: SimReport,
    scheduled_params_toml: BTreeMap<u64, String>,
}

impl SimState {
    fn open(cfg: &SimRunConfig) -> Result<(Self, BackendInfo), crate::error::VerifyError> {
        let pool_cfg = PoolConfig::from_specs(&cfg.specs, cfg.paged_pool_pages, cfg.per_seq_slots)
            .map_err(|e| {
                crate::error::VerifyError::verify(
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
            crate::error::VerifyError::verify(
                "SimRunConfig.specs",
                "valid layout fingerprint",
                "PoolError",
                format!("layout_fingerprint failed: {e}"),
            )
        })?;
        let ns = KeyNamespace::new("policy-sim", fp).map_err(|e| {
            crate::error::VerifyError::verify(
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
            crate::error::VerifyError::verify(
                "SimRunConfig.cache",
                "open CPU simulation VeriCache",
                "PoolError",
                format!("open_cpu_sim_cache failed: {e}"),
            )
        })?;
        let pool = Pool::new(pool_cfg, ns).map_err(|e| {
            crate::error::VerifyError::verify(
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
            },
            state_specs: cfg.specs.clone(),
            primary_tpp,
            has_per_seq,
            cache_enabled: has_paged,
            cache_tenant_id: cfg.cache_tenant_id.clone(),
            max_batch_tokens: cfg.max_batch_tokens.max(1),
            max_batch_seqs: cfg.max_batch_seqs.max(1),
            graph_buckets: cfg.graph_buckets.clone(),
            // Keep eos_token_ids empty in simulation so synthetic tokens generate exact output_tokens.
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

    fn finalize(mut self) -> Result<SimReport, crate::error::VerifyError> {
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

/// Pure-CPU [`ExecutionBackend`] backed by real [`makos_pool::Pool`], real HostDram `VeriCache`
/// (`1 page = 1 frame`), calibrated [`BenchLatencyTable`] interpolation, and [`VeriCacheCurve`]
/// transfer timing.
pub struct SimBackend {
    info: BackendInfo,
    state: Arc<Mutex<SimState>>,
}

impl SimBackend {
    fn new(info: BackendInfo, state: Arc<Mutex<SimState>>) -> Self {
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

    fn probe_prefix(&self, prompt_tokens: &[u32], max_tokens: usize) -> PrefixProbe {
        if !self.info.cache_enabled {
            return PrefixProbe::default();
        }
        let guard = lock_unpoisoned(&self.state);
        let tiers = guard
            .pool
            .probe_prefix(&guard.cache, prompt_tokens, max_tokens);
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
        match pool.hydrate_from_cache(
            cache,
            None,
            prompt_tokens,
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
                sampled_tokens: Vec::new(),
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

        let mut sampled_tokens = Vec::with_capacity(items.len());
        for item in items {
            if !item.produces_output {
                sampled_tokens.push(None);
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
                item.id.0 as usize
            };
            guard.report.total_generated_tokens =
                guard.report.total_generated_tokens.saturating_add(1);
            let synth_tok = ((event_idx as u32)
                .wrapping_mul(31)
                .wrapping_add(item.generated_so_far as u32)
                .wrapping_add(7))
                % 63_999
                + 1;
            sampled_tokens.push(Some(TokenOutput {
                token_id: synth_tok,
                logprob: None,
            }));
        }

        Ok(StepExecOutput {
            sampled_tokens,
            step_us: step_us_f64.round().max(1.0) as u64,
            program_name: "forward".to_owned(),
        })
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

struct PendingArrival {
    req_id: RequestId,
    event_idx: usize,
    tenant: TenantId,
    arrival_us: u64,
    prompt_tokens: Vec<u32>,
    output_tokens: usize,
    history: History,
    abort_after_tokens: Option<usize>,
}

/// Replays `events` through any generic [`SchedulerFactory`] over [`SimBackend`] and standard
/// [`SchedulerDriver`], returning deterministic latency, throughput, cache-hit, and leak metrics.
pub fn run_trace_replay<F: SchedulerFactory>(
    factory: F,
    events: &[AnonymizedRequestEvent],
    cfg: &SimRunConfig,
) -> Result<SimReport, crate::error::VerifyError> {
    let (mut state, info) = SimState::open(cfg)?;

    let mut arrivals: Vec<PendingArrival> = events
        .iter()
        .enumerate()
        .map(|(idx, ev)| {
            let prompt_tokens = ev.synthesize_prompt_tokens(64_000);
            let history = if ev.turn_end_tokens.is_empty() {
                History::Flat
            } else {
                History::Boundary {
                    turn_end_tokens: ev.turn_end_tokens.clone(),
                }
            };
            let abort_after_tokens = cfg
                .abort_after_tokens
                .get(&idx)
                .copied()
                .or(ev.abort_after_tokens);
            PendingArrival {
                req_id: RequestId((idx as u64) + 1),
                event_idx: idx,
                tenant: TenantId(ev.tenant_id.clone()),
                arrival_us: ev.arrival_us,
                prompt_tokens,
                output_tokens: ev.output_tokens.max(1),
                history,
                abort_after_tokens,
            }
        })
        .collect();
    arrivals.sort_by_key(|a| (a.arrival_us, a.req_id));

    state.now_us = arrivals.first().map_or(0.0, |a| a.arrival_us as f64);
    let shared_state = Arc::new(Mutex::new(state));

    {
        let backend = SimBackend::new(info, Arc::clone(&shared_state));
        let scheduler = factory.build(backend)?;
        let mut driver = SchedulerDriver::new(scheduler);

        let mut next_arrival_cursor = 0usize;
        let mut sim_step: u64 = 0;
        let mut abort_trackers: BTreeMap<RequestId, (AbortFlag, Option<usize>, usize)> =
            BTreeMap::new();
        let mut waiting_since: BTreeMap<RequestId, u64> = BTreeMap::new();

        while sim_step < cfg.max_steps {
            let cur_now_us = lock_unpoisoned(&shared_state).now_us;
            while next_arrival_cursor < arrivals.len()
                && (arrivals[next_arrival_cursor].arrival_us as f64) <= cur_now_us
            {
                let a = &arrivals[next_arrival_cursor];
                {
                    let mut guard = lock_unpoisoned(&shared_state);
                    guard.req_timing.insert(
                        a.req_id,
                        SimReqTiming {
                            event_idx: a.event_idx,
                            arrival_us: a.arrival_us as f64,
                            first_token_us: None,
                            last_token_us: None,
                        },
                    );
                }
                let req = QueuedRequest {
                    id: a.req_id,
                    tenant_id: a.tenant.clone(),
                    prompt_tokens: a.prompt_tokens.clone(),
                    max_tokens: a.output_tokens,
                    history: a.history.clone(),
                    sampling: SamplingParams::greedy(),
                    want_logprobs: false,
                    logit_mask: None,
                    abort: AbortFlag::new(),
                };
                let abort_flag = driver.submit(req).map_err(|err| {
                    crate::error::VerifyError::caller_api(
                        "policy_sim.submit",
                        "valid request submission",
                        "LedgerError",
                        format!("driver.submit failed: {err}"),
                    )
                })?;
                if a.abort_after_tokens == Some(0) {
                    abort_flag.abort();
                }
                abort_trackers.insert(a.req_id, (abort_flag, a.abort_after_tokens, 0));
                waiting_since.insert(a.req_id, sim_step);
                next_arrival_cursor += 1;
            }

            if driver.live_requests() == 0 {
                if next_arrival_cursor < arrivals.len() {
                    lock_unpoisoned(&shared_state).now_us =
                        arrivals[next_arrival_cursor].arrival_us as f64;
                    continue;
                }
                break;
            }

            {
                let mut guard = lock_unpoisoned(&shared_state);
                guard.logical_step = sim_step.saturating_add(1);
                guard.step_executed_this_tick = false;
                for &enq_step in waiting_since.values() {
                    let wait = sim_step.saturating_sub(enq_step);
                    guard.report.max_wait_steps = guard.report.max_wait_steps.max(wait);
                }
            }

            let Some(outputs) = driver.step() else {
                return Err(crate::error::VerifyError::caller_api(
                    "policy_sim.step",
                    "live scheduler driver",
                    "None",
                    "scheduler driver terminated unexpectedly",
                ));
            };
            if let Some(fatal) = driver.fatal_error() {
                return Err(crate::error::VerifyError::new(
                    fatal.category,
                    "policy_sim.step",
                    "error-free scheduler step",
                    fatal.to_string(),
                    format!("scheduler fatal error: {fatal}"),
                ));
            }

            let mut completed_delta = 0usize;
            let mut rejected_delta = 0usize;
            let mut aborted_delta = 0usize;
            for upd in outputs.updates {
                if upd.admitted {
                    waiting_since.remove(&upd.id);
                }
                if !upd.tokens.is_empty()
                    && let Some((flag, abort_at, emitted)) = abort_trackers.get_mut(&upd.id)
                {
                    *emitted = emitted.saturating_add(upd.tokens.len());
                    if upd.terminal.is_none()
                        && let Some(limit) = *abort_at
                        && *emitted >= limit
                    {
                        flag.abort();
                    }
                }
                if let Some(term) = upd.terminal {
                    abort_trackers.remove(&upd.id);
                    waiting_since.remove(&upd.id);
                    match term {
                        TerminalState::Finished(FinishReason::EngineError(msg)) => {
                            return Err(crate::error::VerifyError::cuda_driver(
                                format!("policy_sim.request({})", upd.id),
                                "clean request termination",
                                msg.clone(),
                                format!("request {} failed with engine error: {msg}", upd.id),
                            ));
                        }
                        TerminalState::Finished(_) => completed_delta += 1,
                        TerminalState::Rejected(_) => rejected_delta += 1,
                        TerminalState::Aborted => aborted_delta += 1,
                        other => {
                            return Err(crate::error::VerifyError::verify(
                                format!("policy_sim.request({})", upd.id),
                                "supported TerminalState",
                                format!("{other:?}"),
                                format!(
                                    "request {} ended with unsupported terminal state: {other:?}",
                                    upd.id
                                ),
                            ));
                        }
                    }
                }
            }

            {
                let mut guard = lock_unpoisoned(&shared_state);
                guard.report.completed = guard.report.completed.saturating_add(completed_delta);
                guard.report.rejected = guard.report.rejected.saturating_add(rejected_delta);
                guard.report.aborted = guard.report.aborted.saturating_add(aborted_delta);
                if !guard.step_executed_this_tick {
                    guard.now_us += 50.0;
                }
            }
            sim_step = sim_step.saturating_add(1);
        }
        // `driver`, `scheduler`, and `SimBackend` drop here, releasing every active lease.
    }

    let final_state = Arc::try_unwrap(shared_state)
        .map_err(|_| {
            crate::error::VerifyError::caller_api(
                "policy_sim.finalize",
                "unique SimState ownership after driver drop",
                "shared Arc",
                "internal simulation state still referenced after driver drop",
            )
        })?
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    final_state.finalize()
}

/// Configuration for [`run_scheduler_property_suite`].
#[derive(Clone, Debug)]
pub struct PropertySuiteConfig {
    pub specs: Vec<StateSpec>,
    pub seeds: RangeInclusive<u64>,
    pub events_per_seed: usize,
    pub paged_pool_pages: u32,
    pub per_seq_slots: u32,
    pub max_context_tokens: usize,
    pub max_steps: u64,
    pub max_wait_steps_limit: Option<u64>,
}

impl PropertySuiteConfig {
    /// Tight hybrid `Paged + PerSeq` stress configuration (`12` pages, `4` per-sequence slots,
    /// `20` seeds × `16` events) exercising eviction, backpressure, multi-tenant contention,
    /// `History::Boundary` checkpoints, and mid-flight client aborts.
    #[must_use]
    pub fn default_tight_hybrid() -> Self {
        Self {
            specs: vec![
                StateSpec::Paged {
                    name: "kv".to_owned(),
                    bytes_per_token: 256,
                    tokens_per_page: 16,
                },
                StateSpec::PerSeq {
                    name: "rec".to_owned(),
                    bytes_per_seq: 4096,
                },
            ],
            seeds: 1..=20,
            events_per_seed: 16,
            paged_pool_pages: 12,
            per_seq_slots: 4,
            max_context_tokens: 128,
            max_steps: 2000,
            max_wait_steps_limit: None,
        }
    }
}

/// Summary emitted by [`run_scheduler_property_suite`] when every seed passes all invariants.
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PropertySuiteReport {
    pub seeds_passed: usize,
    pub total_completed: usize,
    pub total_rejected: usize,
    pub total_aborted: usize,
    pub worst_wait_steps: u64,
}

/// Failure report emitted by [`run_scheduler_property_suite`] with a delta-debugged minimal
/// counterexample trace.
#[derive(Clone, Debug)]
pub struct PropertyFailure {
    pub seed: u64,
    pub reason: String,
    pub minimal_counterexample: Vec<AnonymizedRequestEvent>,
}

impl fmt::Display for PropertyFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "property violation on seed={}: {} (minimal counterexample: {} events)",
            self.seed,
            self.reason,
            self.minimal_counterexample.len()
        )
    }
}

impl std::error::Error for PropertyFailure {}

/// Deterministically generates a randomized stress trace with shared prefixes, multi-tenant
/// arrivals, `History::Boundary` turn points, and mid-flight aborts.
#[must_use]
pub fn generate_stress_trace(seed: u64, count: usize) -> Vec<AnonymizedRequestEvent> {
    let mut rng = fastrand::Rng::with_seed(seed);
    let tenants = ["tenant-a", "tenant-b", "tenant-c"];
    let mut events = Vec::with_capacity(count);
    let mut t_us = 0u64;

    for idx in 0..count {
        t_us = t_us.saturating_add(rng.u64(0..800));
        let shared = rng.bool();
        let prompt_tokens = rng.usize(8..=80);
        let output_tokens = rng.usize(2..=12);
        let (shared_prefix_id, shared_prefix_tokens) = if shared {
            (Some(1001u64), 32.min(prompt_tokens))
        } else {
            (Some(2000 + rng.u64(0..8)), 16.min(prompt_tokens))
        };
        let turn_end_tokens = if prompt_tokens > 32 && rng.bool() {
            vec![16, 32]
        } else if prompt_tokens > 16 && rng.bool() {
            vec![16]
        } else {
            Vec::new()
        };
        let abort_after_tokens = match rng.u8(0..5) {
            0 => Some(rng.usize(1..output_tokens.max(2))),
            _ => None,
        };
        events.push(AnonymizedRequestEvent {
            request_id: (idx as u64) + 1,
            arrival_us: t_us,
            tenant_id: tenants[rng.usize(0..tenants.len())].to_owned(),
            prompt_tokens,
            output_tokens,
            shared_prefix_id,
            shared_prefix_tokens,
            turn_end_tokens,
            abort_after_tokens,
        });
    }
    events
}

fn check_single_trace<F, M>(
    make_factory: &M,
    events: &[AnonymizedRequestEvent],
    cfg: &PropertySuiteConfig,
) -> Result<SimReport, String>
where
    F: SchedulerFactory,
    M: Fn() -> Result<F, Diagnostic>,
{
    let sim_cfg = SimRunConfig {
        specs: cfg.specs.clone(),
        paged_pool_pages: cfg.paged_pool_pages,
        per_seq_slots: cfg.per_seq_slots,
        max_context_tokens: cfg.max_context_tokens,
        max_batch_tokens: 1024,
        max_batch_seqs: 64,
        max_steps: cfg.max_steps,
        graph_buckets: Vec::new(),
        latency_table: BenchLatencyTable {
            target_sm: "sm_90a".to_owned(),
            profile_name: "prop-test".to_owned(),
            entries: Vec::new(),
        },
        cache_curve: VeriCacheCurve::default(),
        cache_tenant_id: None,
        abort_after_tokens: BTreeMap::new(),
        scheduled_params_toml: BTreeMap::new(),
    };

    let factory_a = make_factory().map_err(|e| e.to_string())?;
    let rep_a = run_trace_replay(factory_a, events, &sim_cfg).map_err(|e| e.to_string())?;

    let factory_b = make_factory().map_err(|e| e.to_string())?;
    let rep_b = run_trace_replay(factory_b, events, &sim_cfg).map_err(|e| e.to_string())?;
    if rep_a != rep_b {
        return Err(format!(
            "nondeterminism detected across identical replays: run_a={rep_a:?} != run_b={rep_b:?}"
        ));
    }

    let accounted = rep_a.completed + rep_a.rejected + rep_a.aborted;
    if accounted != events.len() {
        return Err(format!(
            "deadlock/livelock: only {accounted}/{} requests terminated (steps={})",
            events.len(),
            rep_a.steps_executed
        ));
    }
    if rep_a.leaked_pages != 0 || rep_a.leaked_slots != 0 {
        return Err(format!(
            "resource leak: leaked_pages={}, leaked_slots={}",
            rep_a.leaked_pages, rep_a.leaked_slots
        ));
    }
    if let Some(limit) = cfg.max_wait_steps_limit
        && rep_a.max_wait_steps > limit
    {
        return Err(format!(
            "wait starvation: max_wait_steps={} exceeded limit={limit}",
            rep_a.max_wait_steps
        ));
    }
    Ok(rep_a)
}

/// Deterministic delta-debugging shrinker isolating a minimal failing trace subset.
#[must_use]
pub fn shrink_counterexample<F, M>(
    make_factory: &M,
    events: &[AnonymizedRequestEvent],
    cfg: &PropertySuiteConfig,
) -> Vec<AnonymizedRequestEvent>
where
    F: SchedulerFactory,
    M: Fn() -> Result<F, Diagnostic>,
{
    let mut current = events.to_vec();
    let mut changed = true;
    while changed && current.len() > 1 {
        changed = false;
        for drop_idx in 0..current.len() {
            let mut candidate = current.clone();
            let _ = candidate.remove(drop_idx);
            if check_single_trace(make_factory, &candidate, cfg).is_err() {
                current = candidate;
                changed = true;
                break;
            }
        }
    }
    current
}

/// Runs the seeded randomized property suite over `make_factory`, verifying zero deadlocks,
/// zero page/slot leaks, bounded starvation (when configured), and bit-exact determinism,
/// with automatic minimal counterexample shrinking on any failure.
pub fn run_scheduler_property_suite<F, M>(
    make_factory: M,
    cfg: &PropertySuiteConfig,
) -> Result<PropertySuiteReport, PropertyFailure>
where
    F: SchedulerFactory,
    M: Fn() -> Result<F, Diagnostic>,
{
    let mut summary = PropertySuiteReport::default();
    for seed in cfg.seeds.clone() {
        let events = generate_stress_trace(seed, cfg.events_per_seed);
        match check_single_trace(&make_factory, &events, cfg) {
            Ok(rep) => {
                summary.seeds_passed = summary.seeds_passed.saturating_add(1);
                summary.total_completed = summary.total_completed.saturating_add(rep.completed);
                summary.total_rejected = summary.total_rejected.saturating_add(rep.rejected);
                summary.total_aborted = summary.total_aborted.saturating_add(rep.aborted);
                summary.worst_wait_steps = summary.worst_wait_steps.max(rep.max_wait_steps);
            }
            Err(reason) => {
                let minimal = shrink_counterexample(&make_factory, &events, cfg);
                return Err(PropertyFailure {
                    seed,
                    reason,
                    minimal_counterexample: minimal,
                });
            }
        }
    }
    Ok(summary)
}

fn percentile(values: &mut [f64], q: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let idx = ((values.len() - 1) as f64 * q).round() as usize;
    values[idx.min(values.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use makos_contract::{
        BaselineParams, BaselineSchedulerFactory, RequestLedger, Scheduler, SchedulerMetrics,
    };

    #[test]
    fn baseline_scheduler_passes_tight_hybrid_property_suite_and_hits_dram_prefix() {
        let cfg = PropertySuiteConfig {
            seeds: 1..=10,
            events_per_seed: 14,
            ..PropertySuiteConfig::default_tight_hybrid()
        };
        let report = run_scheduler_property_suite(
            || {
                BaselineSchedulerFactory::new(BaselineParams {
                    max_batch_tokens: 128,
                    max_batch_seqs: 8,
                    max_prompt_chunk_tokens: 64,
                    min_prefix_cache_tokens: 16,
                    max_waiting_steps_before_boost: 16,
                    evict_batch_pages: 8,
                    ..BaselineParams::default()
                })
            },
            &cfg,
        )
        .expect("BaselineScheduler must pass tight hybrid property suite");
        assert_eq!(report.seeds_passed, 10);
        assert!(report.total_completed > 0);
        assert!(report.total_aborted > 0);

        // Shared prefix replay achieves real HostDram hits with zero leaks.
        let events = vec![
            AnonymizedRequestEvent {
                request_id: 1,
                arrival_us: 0,
                tenant_id: "t1".to_owned(),
                prompt_tokens: 48,
                output_tokens: 4,
                shared_prefix_id: Some(777),
                shared_prefix_tokens: 32,
                turn_end_tokens: Vec::new(),
                abort_after_tokens: None,
            },
            AnonymizedRequestEvent {
                request_id: 2,
                arrival_us: 5000,
                tenant_id: "t1".to_owned(),
                prompt_tokens: 48,
                output_tokens: 4,
                shared_prefix_id: Some(777),
                shared_prefix_tokens: 32,
                turn_end_tokens: Vec::new(),
                abort_after_tokens: None,
            },
        ];
        let sim_cfg = SimRunConfig::new(
            vec![StateSpec::Paged {
                name: "kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 16,
            }],
            32,
            0,
            256,
            BenchLatencyTable::default(),
            VeriCacheCurve::default(),
        );
        let rep = run_trace_replay(
            BaselineSchedulerFactory::new(BaselineParams {
                min_prefix_cache_tokens: 32,
                ..BaselineParams::default()
            })
            .unwrap(),
            &events,
            &sim_cfg,
        )
        .expect("shared prefix replay");
        assert_eq!(rep.completed, 2);
        assert_eq!(rep.leaked_pages, 0);
        assert!(
            rep.dram_hit_pages >= 2,
            "expected >= 2 DRAM hit pages, got {}",
            rep.dram_hit_pages
        );
    }

    #[test]
    fn hybrid_boundary_and_tight_pool_preserve_cached_prefix_with_real_dram_hits() {
        // 1. Multi-turn hybrid Paged + PerSeq trace with explicit History::Boundary turn at 32:
        //    Turn 1 captures PerSeq checkpoint at 32; Turn 2 MUST achieve real dram_hit_pages >= 2
        //    with zero leaks!
        let hybrid_events = vec![
            AnonymizedRequestEvent {
                request_id: 1,
                arrival_us: 0,
                tenant_id: "hybrid-t1".to_owned(),
                prompt_tokens: 48,
                output_tokens: 4,
                shared_prefix_id: Some(909),
                shared_prefix_tokens: 32,
                turn_end_tokens: vec![32],
                abort_after_tokens: None,
            },
            AnonymizedRequestEvent {
                request_id: 2,
                arrival_us: 5000,
                tenant_id: "hybrid-t1".to_owned(),
                prompt_tokens: 48,
                output_tokens: 4,
                shared_prefix_id: Some(909),
                shared_prefix_tokens: 32,
                turn_end_tokens: vec![32],
                abort_after_tokens: None,
            },
        ];
        let hybrid_cfg = SimRunConfig::new(
            vec![
                StateSpec::Paged {
                    name: "kv".to_owned(),
                    bytes_per_token: 256,
                    tokens_per_page: 16,
                },
                StateSpec::PerSeq {
                    name: "rec".to_owned(),
                    bytes_per_seq: 4096,
                },
            ],
            12,
            6,
            256,
            BenchLatencyTable::default(),
            VeriCacheCurve::default(),
        );
        let rep_hybrid = run_trace_replay(
            BaselineSchedulerFactory::new(BaselineParams {
                min_prefix_cache_tokens: 32,
                ..BaselineParams::default()
            })
            .unwrap(),
            &hybrid_events,
            &hybrid_cfg,
        )
        .expect("hybrid boundary replay");
        assert_eq!(rep_hybrid.completed, 2);
        assert_eq!(rep_hybrid.leaked_pages, 0);
        assert_eq!(rep_hybrid.leaked_slots, 0);
        assert!(
            rep_hybrid.dram_hit_pages >= 2,
            "hybrid Paged + PerSeq History::Boundary replay must hit >= 2 DRAM pages, got {}",
            rep_hybrid.dram_hit_pages
        );

        // 2. Tight-pool prefix preservation regression:
        //    Pool has ONLY 6 pages. Turn 1 caches 3 full pages (48 tokens), leaving 3 free pages.
        //    Turn 2 needs 5 total pages (3 shared + 2 writable <= 3 free).
        //    Scheduler MUST hydrate Turn 2 directly with >= 3 hit pages and 0 premature evictions!
        let tight_events = vec![
            AnonymizedRequestEvent {
                request_id: 10,
                arrival_us: 0,
                tenant_id: "tight".to_owned(),
                prompt_tokens: 52,
                output_tokens: 4,
                shared_prefix_id: Some(555),
                shared_prefix_tokens: 48,
                turn_end_tokens: Vec::new(),
                abort_after_tokens: None,
            },
            AnonymizedRequestEvent {
                request_id: 11,
                arrival_us: 5000,
                tenant_id: "tight".to_owned(),
                prompt_tokens: 64,
                output_tokens: 8,
                shared_prefix_id: Some(555),
                shared_prefix_tokens: 48,
                turn_end_tokens: Vec::new(),
                abort_after_tokens: None,
            },
        ];
        let tight_cfg = SimRunConfig::new(
            vec![StateSpec::Paged {
                name: "kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 16,
            }],
            6,
            0,
            256,
            BenchLatencyTable::default(),
            VeriCacheCurve::default(),
        );
        let rep_tight = run_trace_replay(
            BaselineSchedulerFactory::new(BaselineParams {
                min_prefix_cache_tokens: 16,
                evict_batch_pages: 16,
                ..BaselineParams::default()
            })
            .unwrap(),
            &tight_events,
            &tight_cfg,
        )
        .expect("tight pool prefix replay");
        assert_eq!(rep_tight.completed, 2);
        assert_eq!(rep_tight.leaked_pages, 0);
        assert!(
            rep_tight.dram_hit_pages >= 3,
            "tight-pool Turn 2 must preserve and hit >= 3 cached pages without premature eviction, got hits={} evicted={}",
            rep_tight.dram_hit_pages,
            rep_tight.evicted_pages
        );
        assert_eq!(
            rep_tight.evicted_pages, 0,
            "tight-pool Turn 2 needed only 2 writable pages out of 3 free -> must perform 0 evictions"
        );
    }

    #[test]
    fn counterexample_shrinker_isolates_single_failing_event_on_stalling_scheduler() {
        // Intentionally buggy scheduler that drops/ignores requests with prompt_tokens > 60,
        // causing a deadlock whenever such an event appears in a trace.
        struct StallingScheduler<B: ExecutionBackend> {
            backend: B,
            pending: Vec<QueuedRequest>,
            metrics: SchedulerMetrics,
        }

        impl<B: ExecutionBackend> Scheduler for StallingScheduler<B> {
            fn capabilities(&self) -> Capabilities {
                self.backend.info().capabilities.clone()
            }

            fn submit(&mut self, req: QueuedRequest) {
                self.pending.push(req);
            }

            fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError> {
                self.metrics.logical_step += 1;
                let mut stuck = Vec::new();
                for req in std::mem::take(&mut self.pending) {
                    if req.prompt_tokens.len() > 60 {
                        stuck.push(req);
                    } else {
                        let _ = ledger.admit(req.id);
                        let _ = ledger.finish(req.id, FinishReason::Length);
                    }
                }
                self.pending = stuck;
                self.metrics.queued = self.pending.len();
                Ok(())
            }

            fn metrics(&self) -> SchedulerMetrics {
                self.metrics
            }
        }

        struct StallingFactory;
        impl SchedulerFactory for StallingFactory {
            type Scheduler<B: ExecutionBackend> = StallingScheduler<B>;

            fn build<B: ExecutionBackend>(
                self,
                backend: B,
            ) -> Result<Self::Scheduler<B>, Diagnostic> {
                Ok(StallingScheduler {
                    backend,
                    pending: Vec::new(),
                    metrics: SchedulerMetrics::default(),
                })
            }
        }

        let cfg = PropertySuiteConfig {
            seeds: 1..=1,
            events_per_seed: 10,
            max_steps: 50,
            ..PropertySuiteConfig::default_tight_hybrid()
        };
        let err = run_scheduler_property_suite(|| Ok(StallingFactory), &cfg)
            .expect_err("stalling scheduler must trigger property failure");
        assert_eq!(
            err.minimal_counterexample.len(),
            1,
            "delta shrinker must minimize failing trace to 1 event: {:?}",
            err.minimal_counterexample
        );
        assert!(err.minimal_counterexample[0].prompt_tokens > 60);
    }
}
