//! Reference generic continuous-batching scheduler ([`BaselineScheduler<B>`]) operating over
//! any [`ExecutionBackend`] with step-boundary hot-reloadable [`BaselineParams`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use veriengine_pool::{Denied, PoolError};
use veriengine_step::{Diagnostic, ErrorCategory};

use crate::backend::{
    BackendInfo, BackendPoolStats, ExecutionBackend, PageTier, PrefixProbe, SchedulerFactory,
    StateLease, StepItem,
};
use crate::ledger::RequestLedger;
use crate::scheduler::Scheduler;
use crate::types::{
    Capabilities, FatalEngineError, FinishReason, History, QueuedRequest, RejectReason, RequestId,
    SchedulerMetrics,
};

/// Step-boundary hot-reloadable scheduling and cache tuning parameters for [`BaselineScheduler`].
#[must_use]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BaselineParams {
    /// Maximum total tokens packed into one forward step across generating and ingesting sequences.
    pub max_batch_tokens: usize,
    /// Maximum number of simultaneously active sequences.
    pub max_batch_seqs: usize,
    /// Maximum prompt tokens ingested for a single sequence in one step (chunked prompt limit).
    pub max_prompt_chunk_tokens: usize,
    /// Maximum waiting queue length before rejecting new submissions with `RejectReason::QueueFull`.
    pub max_queue_depth: usize,
    /// When `true`, single-token generating steps claim token budget before prompt ingestion chunks.
    pub prioritize_generating: bool,
    /// Minimum prompt length (tokens) before consulting or publishing prefix state in the cache.
    pub min_prefix_cache_tokens: usize,
    /// Ratio threshold for `fetch-vs-recompute` selection (`fetch_us <= ratio * recompute_us`).
    pub fetch_vs_recompute_ratio: f64,
    /// Anti-starvation threshold: waiting requests aged `>=` this many logical steps receive
    /// admission priority over younger requests.
    pub max_waiting_steps_before_boost: u64,
    /// Maximum simultaneously active sequences per tenant (`0` = unlimited).
    pub per_tenant_max_active: usize,
    /// Target number of cold cached pages to evict in one step when pool pressure occurs.
    pub evict_batch_pages: usize,
}

impl Default for BaselineParams {
    fn default() -> Self {
        Self {
            max_batch_tokens: 512,
            max_batch_seqs: 16,
            max_prompt_chunk_tokens: 256,
            max_queue_depth: 256,
            prioritize_generating: true,
            min_prefix_cache_tokens: 32,
            fetch_vs_recompute_ratio: 0.85,
            max_waiting_steps_before_boost: 64,
            per_tenant_max_active: 0,
            evict_batch_pages: 16,
        }
    }
}

impl BaselineParams {
    /// Parses `params.toml` strictly (rejecting unknown fields) and validates all numeric bounds.
    pub fn from_toml_str(raw: &str, subject: &str) -> Result<Self, Diagnostic> {
        let params: Self = toml::from_str(raw).map_err(|err| {
            Diagnostic::verify(
                subject,
                "valid BaselineParams TOML",
                err.to_string(),
                "failed to parse scheduler params.toml",
            )
        })?;
        params.validate(subject)?;
        Ok(params)
    }

    /// Validates parameter ranges so invalid hot-reloaded configs are rejected atomically.
    pub fn validate(&self, subject: &str) -> Result<(), Diagnostic> {
        if self.max_batch_tokens == 0 {
            return Err(Diagnostic::verify(
                format!("{subject}.max_batch_tokens"),
                ">= 1",
                "0",
                "max_batch_tokens must be positive",
            ));
        }
        if self.max_batch_seqs == 0 {
            return Err(Diagnostic::verify(
                format!("{subject}.max_batch_seqs"),
                ">= 1",
                "0",
                "max_batch_seqs must be positive",
            ));
        }
        if self.max_prompt_chunk_tokens == 0 {
            return Err(Diagnostic::verify(
                format!("{subject}.max_prompt_chunk_tokens"),
                ">= 1",
                "0",
                "max_prompt_chunk_tokens must be positive",
            ));
        }
        if self.max_queue_depth == 0 {
            return Err(Diagnostic::verify(
                format!("{subject}.max_queue_depth"),
                ">= 1",
                "0",
                "max_queue_depth must be positive",
            ));
        }
        if !self.fetch_vs_recompute_ratio.is_finite() || self.fetch_vs_recompute_ratio <= 0.0 {
            return Err(Diagnostic::verify(
                format!("{subject}.fetch_vs_recompute_ratio"),
                "finite f64 > 0.0",
                self.fetch_vs_recompute_ratio.to_string(),
                "fetch_vs_recompute_ratio must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Computes aligned full-page token lengths where a `PerSeq` recurrent-state checkpoint should be
/// captured for a prompt, honoring explicit [`History::Boundary`] turn positions and skipping
/// positions already covered by `hydrated_tokens`.
#[must_use]
pub fn plan_per_seq_snapshot_targets(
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

struct WaitingEntry {
    req: QueuedRequest,
    enqueued_step: u64,
}

enum SeqPhase {
    Ingesting {
        cursor: usize,
    },
    Generating {
        pending_accepted: Vec<u32>,
        draft_tokens: Vec<u32>,
        next_pos: usize,
    },
}

const IGNORE_EOS_CUSTOM_KEY: &str = "veriengine_ignore_eos";

struct ActiveSeq<L> {
    req: QueuedRequest,
    lease: L,
    phase: SeqPhase,
    generated: usize,
    filled_len: usize,
    cache_eligible: bool,
    ignore_eos: bool,
    per_seq_snapshot_targets: BTreeSet<usize>,
}

struct ScheduledPlan {
    id: RequestId,
    start_pos: usize,
    chunk_tokens: Vec<u32>,
    draft_k: usize,
    produces_output: bool,
    next_cursor: usize,
    is_generating: bool,
    speculative_savepoint: bool,
}

/// [`SchedulerFactory`] constructing a [`BaselineScheduler`] configured with [`BaselineParams`].
#[must_use]
#[derive(Clone, Debug, Default)]
pub struct BaselineSchedulerFactory {
    pub params: BaselineParams,
}

impl BaselineSchedulerFactory {
    /// Creates a factory with validated [`BaselineParams`].
    pub fn new(params: BaselineParams) -> Result<Self, Diagnostic> {
        params.validate("baseline_scheduler.params")?;
        Ok(Self { params })
    }

    /// Creates a factory with default conservative [`BaselineParams`].
    pub fn with_defaults() -> Self {
        Self::default()
    }
}

impl SchedulerFactory for BaselineSchedulerFactory {
    type Scheduler<B: ExecutionBackend> = BaselineScheduler<B>;

    fn build<B: ExecutionBackend>(self, backend: B) -> Result<Self::Scheduler<B>, Diagnostic> {
        BaselineScheduler::new(backend, self.params)
    }
}

/// Reference continuous-batching [`Scheduler`] generic over any [`ExecutionBackend`].
///
/// Supports chunked prompt ingestion, prioritized single-token generation, anti-starvation aging,
/// per-tenant concurrency caps, `PerSeq` boundary checkpointing, tier-aware prefix cache
/// hydration, `Denied::Busy` recovery, and step-boundary atomic `params.toml` hot reload.
#[must_use]
pub struct BaselineScheduler<B: ExecutionBackend> {
    backend: B,
    /// Immutable backend metadata cached once at construction to avoid per-step deep clones.
    info: BackendInfo,
    params: BaselineParams,
    intake: VecDeque<QueuedRequest>,
    waiting: VecDeque<WaitingEntry>,
    active: BTreeMap<RequestId, ActiveSeq<B::Lease>>,
    last_step_us: u64,
    metrics: SchedulerMetrics,
    last_reload_error: Option<Diagnostic>,
}

enum AllocOutcome<L> {
    Allocated(L, usize),
    ExceedsPool,
    Busy { quarantined_slots: usize },
}

impl<B: ExecutionBackend> BaselineScheduler<B> {
    /// Constructs a [`BaselineScheduler`] over `backend` with validated `params`.
    ///
    /// If `backend.poll_params_toml()` yields an initial configuration file at startup, it is
    /// parsed and validated immediately so malformed startup files fail fast.
    pub fn new(mut backend: B, params: BaselineParams) -> Result<Self, Diagnostic> {
        params.validate("baseline_scheduler.params")?;
        let active_params = match backend.poll_params_toml() {
            Some(raw) => BaselineParams::from_toml_str(&raw, "baseline_scheduler.initial_params")?,
            None => params,
        };
        let info = backend.info().clone();
        Ok(Self {
            backend,
            info,
            params: active_params,
            intake: VecDeque::new(),
            waiting: VecDeque::new(),
            active: BTreeMap::new(),
            last_step_us: 0,
            metrics: SchedulerMetrics::default(),
            last_reload_error: None,
        })
    }

    /// Returns the currently active [`BaselineParams`].
    pub fn params(&self) -> &BaselineParams {
        &self.params
    }

    /// Atomically parses, validates, and replaces active parameters from raw TOML text.
    ///
    /// On error, active parameters remain untouched.
    pub fn reload_params_toml(&mut self, raw: &str) -> Result<(), Diagnostic> {
        let parsed = BaselineParams::from_toml_str(raw, "baseline_scheduler.reload_params")?;
        self.params = parsed;
        self.last_reload_error = None;
        Ok(())
    }

    /// Returns the most recent hot-reload diagnostic error, if a step-boundary reload failed.
    pub fn last_reload_error(&self) -> Option<&Diagnostic> {
        self.last_reload_error.as_ref()
    }

    /// Measured or simulated duration of the previous forward step in microseconds.
    pub fn last_step_us(&self) -> u64 {
        self.last_step_us
    }

    /// Borrows the underlying [`ExecutionBackend`].
    pub fn backend(&self) -> &B {
        &self.backend
    }

    fn current_pool_stats(&self) -> BackendPoolStats {
        let lease_refs: Vec<&B::Lease> = self.active.values().map(|s| &s.lease).collect();
        self.backend.pool_stats(&lease_refs)
    }

    fn refresh_metrics(&mut self) {
        let stats = self.current_pool_stats();
        let active_pages: usize = self.active.values().map(|s| s.lease.capacity_pages()).sum();
        self.metrics.queued = self.waiting.len();
        self.metrics.active = self.active.len();
        self.metrics.active_pages = active_pages;
        self.metrics.cached_pages = stats.cached_pages;
    }

    fn should_hydrate_probe(&self, probe: &PrefixProbe) -> bool {
        if probe.hit_pages == 0 || probe.hit_tokens == 0 {
            return false;
        }
        let all_hot_gpu =
            !probe.page_tiers.is_empty() && probe.page_tiers.iter().all(|&t| t == PageTier::HotGpu);
        if !all_hot_gpu {
            let has_nvme = probe
                .page_tiers
                .iter()
                .any(|&t| matches!(t, PageTier::LocalNvme | PageTier::Remote));
            let threshold = if has_nvme {
                self.params.min_prefix_cache_tokens.saturating_mul(2)
            } else {
                self.params.min_prefix_cache_tokens
            };
            if probe.hit_tokens < threshold {
                return false;
            }
        }
        if !probe.page_tiers.is_empty() {
            let total_rel_cost: f64 = probe
                .page_tiers
                .iter()
                .map(|t| match t {
                    PageTier::HotGpu => 0.0,
                    PageTier::HostDram => 0.15,
                    PageTier::LocalNvme => 0.60,
                    PageTier::Remote => 0.90,
                })
                .sum();
            let avg_rel_cost = total_rel_cost / (probe.page_tiers.len() as f64);
            if avg_rel_cost > self.params.fetch_vs_recompute_ratio {
                return false;
            }
        }
        true
    }

    fn allocate_for_request(
        &mut self,
        req: &QueuedRequest,
        total_tokens: usize,
        cache_eligible: bool,
    ) -> Result<AllocOutcome<B::Lease>, FatalEngineError> {
        const MAX_ATTEMPTS: usize = 3;
        let max_hydrate_tokens = req.prompt_tokens.len().saturating_sub(1);
        let can_probe = cache_eligible && max_hydrate_tokens > 0;
        let tpp = self.info.primary_tpp.unwrap_or(1).max(1);
        let has_per_seq = self.info.has_per_seq;

        let map_alloc_err = |err: PoolError| -> Result<AllocOutcome<B::Lease>, FatalEngineError> {
            match err {
                PoolError::Denied(Denied::ExceedsPool { .. }) => Ok(AllocOutcome::ExceedsPool),
                PoolError::Denied(Denied::Busy {
                    quarantined_slots, ..
                }) => Ok(AllocOutcome::Busy { quarantined_slots }),
                other => Err(FatalEngineError::new(
                    ErrorCategory::CudaDriver,
                    format!("state pool admission failed: {other}"),
                )),
            }
        };

        for attempt in 0..MAX_ATTEMPTS {
            // Re-probe fresh on every attempt so we never reuse stale hit info after eviction.
            let try_hydrate = can_probe && {
                let probe = self.backend.probe_prefix(
                    &req.prompt_tokens,
                    &req.media_spans,
                    max_hydrate_tokens,
                );
                self.should_hydrate_probe(&probe)
            };

            let res = if try_hydrate {
                self.backend.hydrate_prefix(
                    &req.prompt_tokens,
                    &req.media_spans,
                    max_hydrate_tokens,
                    total_tokens,
                )
            } else {
                self.backend.lease_cold(total_tokens).map(|mut l| {
                    if !req.media_spans.is_empty() {
                        l.set_media_spans(&req.media_spans);
                    }
                    (l, 0)
                })
            };

            match res {
                Ok((lease, hydrated)) => return Ok(AllocOutcome::Allocated(lease, hydrated)),
                Err(PoolError::Denied(Denied::Busy {
                    needed_pages,
                    free_pages,
                    needed_slots,
                    free_slots,
                    quarantined_slots,
                })) if attempt + 1 < MAX_ATTEMPTS => {
                    let stats = self.current_pool_stats();
                    let cold_slots = if has_per_seq {
                        stats
                            .total_slots
                            .saturating_sub(stats.free_slots)
                            .saturating_sub(self.active.len())
                    } else {
                        0
                    };
                    if !self.active.is_empty()
                        && stats.cached_pages == 0
                        && cold_slots == 0
                        && quarantined_slots == 0
                        && stats.quarantined_slots == 0
                    {
                        return Ok(AllocOutcome::Busy { quarantined_slots });
                    }

                    let deficit_pages = needed_pages.saturating_sub(free_pages);
                    let deficit_slots = needed_slots.saturating_sub(free_slots);
                    let (mut evict_pages, mut evict_slots) = if try_hydrate && attempt == 0 {
                        // First hydration retry evicts only the exact deficit so the request's
                        // own cached prefix survives LRU eviction whenever possible.
                        (deficit_pages, deficit_slots)
                    } else {
                        let p = if deficit_pages > 0 {
                            deficit_pages.max(self.params.evict_batch_pages)
                        } else {
                            0
                        };
                        (p, deficit_slots)
                    };
                    if evict_pages == 0 && evict_slots == 0 {
                        evict_pages = if needed_pages > 0 {
                            needed_pages.max(self.params.evict_batch_pages)
                        } else {
                            0
                        };
                        evict_slots = needed_slots;
                    }

                    self.backend.poll_cache()?;
                    if evict_pages > 0 || evict_slots > 0 {
                        let _ = self.backend.evict_cold(evict_pages, evict_slots)?;
                        self.backend.poll_cache()?;
                    }
                }
                Err(PoolError::Denied(Denied::Busy { .. }))
                    if try_hydrate && self.active.is_empty() =>
                {
                    // Last-resort cold allocation on an idle pool: evict any cold blocks (including
                    // blocks promoted during the failed hydration attempt) before calling lease_cold
                    // so a valid request is never falsely rejected as ContextLength.
                    let stats = self.current_pool_stats();
                    let cold_pages = if stats.total_pages == 0 {
                        0
                    } else {
                        total_tokens.div_ceil(tpp).saturating_sub(stats.free_pages)
                    };
                    let cold_slots = if has_per_seq {
                        1usize.saturating_sub(stats.free_slots)
                    } else {
                        0
                    };
                    self.backend.poll_cache()?;
                    if cold_pages > 0 || cold_slots > 0 {
                        let _ = self.backend.evict_cold(
                            if cold_pages > 0 {
                                cold_pages.max(self.params.evict_batch_pages)
                            } else {
                                0
                            },
                            cold_slots,
                        )?;
                        self.backend.poll_cache()?;
                    }
                    return match self.backend.lease_cold(total_tokens) {
                        Ok(mut lease) => {
                            if !req.media_spans.is_empty() {
                                lease.set_media_spans(&req.media_spans);
                            }
                            Ok(AllocOutcome::Allocated(lease, 0))
                        }
                        Err(cold_err) => map_alloc_err(cold_err),
                    };
                }
                Err(err) => return map_alloc_err(err),
            }
        }

        match self.backend.lease_cold(total_tokens) {
            Ok(mut lease) => {
                if !req.media_spans.is_empty() {
                    lease.set_media_spans(&req.media_spans);
                }
                Ok(AllocOutcome::Allocated(lease, 0))
            }
            Err(err) => map_alloc_err(err),
        }
    }

    fn admit_waiting(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError> {
        let effective_max_seqs = self
            .params
            .max_batch_seqs
            .min(self.info.max_batch_seqs)
            .max(1);
        let tpp = self.info.primary_tpp.unwrap_or(1).max(1);
        let has_per_seq = self.info.has_per_seq;
        let max_context_tokens = self.info.capabilities.max_context_tokens;
        let boost_age = self.params.max_waiting_steps_before_boost;
        let step = self.metrics.logical_step;

        let initial_stats = self.current_pool_stats();
        if initial_stats.quarantined_slots > 0 || !self.waiting.is_empty() {
            self.backend.poll_cache()?;
        }

        if self.waiting.is_empty() {
            return Ok(());
        }

        // Prioritize aged waiting requests (>= boost_age) ahead of younger ones, preserving FIFO
        // within each priority tier in O(W log W) rather than repeated linear queue removals.
        let mut candidates: Vec<(bool, WaitingEntry)> = self
            .waiting
            .drain(..)
            .map(|e| {
                let age = step.saturating_sub(e.enqueued_step);
                let boosted = boost_age > 0 && age >= boost_age;
                (boosted, e)
            })
            .collect();
        candidates.sort_by_key(|(boosted, e)| (!*boosted, e.enqueued_step, e.req.id));

        let mut active_per_tenant: BTreeMap<String, usize> = BTreeMap::new();
        if self.params.per_tenant_max_active > 0 {
            for seq in self.active.values() {
                *active_per_tenant
                    .entry(seq.req.tenant_id.0.clone())
                    .or_insert(0) += 1;
            }
        }

        let mut deferred_back: Vec<WaitingEntry> = Vec::new();
        let mut iter = candidates.into_iter();
        while let Some((boosted, entry)) = iter.next() {
            let req_id = entry.req.id;
            if entry.req.abort.is_aborted() {
                ledger.cancel(req_id)?;
                self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
                continue;
            }
            if entry.req.max_tokens == 0 {
                ledger.admit(req_id)?;
                ledger.finish(req_id, FinishReason::Length)?;
                self.metrics.finished_total = self.metrics.finished_total.saturating_add(1);
                continue;
            }

            let total_tokens = entry
                .req
                .prompt_tokens
                .len()
                .saturating_add(entry.req.max_tokens);
            let stats = self.current_pool_stats();
            let pages_needed = if stats.total_pages == 0 {
                0
            } else {
                total_tokens.div_ceil(tpp)
            };
            let slots_needed = usize::from(has_per_seq);

            if total_tokens > max_context_tokens
                || (stats.total_pages > 0 && pages_needed > stats.total_pages)
                || (has_per_seq && slots_needed > stats.total_slots)
            {
                ledger.reject(
                    req_id,
                    RejectReason::ContextLength {
                        requested_tokens: total_tokens,
                        max_context_tokens,
                    },
                )?;
                self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                continue;
            }

            if self.active.len() >= effective_max_seqs {
                self.waiting.push_back(entry);
                self.waiting.extend(iter.map(|(_, e)| e));
                break;
            }

            if self.params.per_tenant_max_active > 0 && !boosted {
                let t_active = active_per_tenant
                    .get(&entry.req.tenant_id.0)
                    .copied()
                    .unwrap_or(0);
                if t_active >= self.params.per_tenant_max_active {
                    deferred_back.push(entry);
                    continue;
                }
            }

            let cache_eligible = self.info.is_cache_eligible(&entry.req.tenant_id);
            match self.allocate_for_request(&entry.req, total_tokens, cache_eligible)? {
                AllocOutcome::Allocated(lease, hydrated_tokens) => {
                    if hydrated_tokens >= entry.req.prompt_tokens.len() {
                        let _ = self.backend.release_lease(lease, false);
                        return Err(FatalEngineError::new(
                            ErrorCategory::CudaDriver,
                            format!(
                                "hydrate_prefix returned hydrated_tokens ({hydrated_tokens}) >= prompt_len ({}) for {req_id}",
                                entry.req.prompt_tokens.len()
                            ),
                        ));
                    }
                    let per_seq_snapshot_targets = if cache_eligible
                        && has_per_seq
                        && let Some(primary_tpp) = self.info.primary_tpp
                    {
                        plan_per_seq_snapshot_targets(
                            &entry.req.history,
                            entry.req.prompt_tokens.len(),
                            hydrated_tokens,
                            primary_tpp,
                        )
                    } else {
                        BTreeSet::new()
                    };
                    ledger.admit(req_id)?;
                    if self.params.per_tenant_max_active > 0 {
                        *active_per_tenant
                            .entry(entry.req.tenant_id.0.clone())
                            .or_insert(0) += 1;
                    }
                    let mut req = entry.req;
                    let ignore_eos = req.custom_inputs.contains_key(IGNORE_EOS_CUSTOM_KEY);
                    if ignore_eos {
                        if req.custom_inputs.len() == 1 {
                            req.custom_inputs = Arc::default();
                        } else {
                            let mut stripped = (*req.custom_inputs).clone();
                            stripped.remove(IGNORE_EOS_CUSTOM_KEY);
                            req.custom_inputs = Arc::new(stripped);
                        }
                    }
                    self.active.insert(
                        req_id,
                        ActiveSeq {
                            req,
                            lease,
                            phase: SeqPhase::Ingesting {
                                cursor: hydrated_tokens,
                            },
                            generated: 0,
                            filled_len: hydrated_tokens,
                            cache_eligible,
                            ignore_eos,
                            per_seq_snapshot_targets,
                        },
                    );
                }
                AllocOutcome::ExceedsPool => {
                    ledger.reject(
                        req_id,
                        RejectReason::ContextLength {
                            requested_tokens: total_tokens,
                            max_context_tokens,
                        },
                    )?;
                    self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                }
                AllocOutcome::Busy { quarantined_slots } => {
                    let post_stats = self.current_pool_stats();
                    if self.active.is_empty()
                        && quarantined_slots == 0
                        && post_stats.quarantined_slots == 0
                    {
                        ledger.reject(
                            req_id,
                            RejectReason::ContextLength {
                                requested_tokens: total_tokens,
                                max_context_tokens,
                            },
                        )?;
                        self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                    } else {
                        self.waiting.push_back(entry);
                        self.waiting.extend(iter.map(|(_, e)| e));
                        break;
                    }
                }
            }
        }
        self.waiting.extend(deferred_back);
        Ok(())
    }

    fn plan_batch(&self) -> Vec<ScheduledPlan> {
        let info = &self.info;
        let effective_max_tokens = self
            .params
            .max_batch_tokens
            .min(info.max_batch_tokens)
            .max(1);
        let chunk_cap = self
            .params
            .max_prompt_chunk_tokens
            .min(effective_max_tokens)
            .max(1);

        let mut generating_ids = Vec::new();
        let mut ingesting_ids = Vec::new();
        for (&id, seq) in &self.active {
            match seq.phase {
                SeqPhase::Generating { .. } => generating_ids.push(id),
                SeqPhase::Ingesting { .. } => ingesting_ids.push(id),
            }
        }

        let mut remaining_tokens = effective_max_tokens;
        let mut plan = Vec::with_capacity(self.active.len());

        let pack_generating = |ids: &[RequestId], rem: &mut usize, out: &mut Vec<ScheduledPlan>| {
            for &id in ids {
                if *rem == 0 {
                    break;
                }
                if let Some(seq) = self.active.get(&id)
                    && let SeqPhase::Generating {
                        ref pending_accepted,
                        ref draft_tokens,
                        next_pos,
                    } = seq.phase
                {
                    if pending_accepted.is_empty() {
                        continue;
                    }
                    if pending_accepted.len() > *rem {
                        let take = *rem;
                        out.push(ScheduledPlan {
                            id,
                            start_pos: next_pos,
                            chunk_tokens: pending_accepted[..take].to_vec(),
                            draft_k: 0,
                            produces_output: false,
                            next_cursor: next_pos + take,
                            is_generating: true,
                            speculative_savepoint: false,
                        });
                        *rem = 0;
                        continue;
                    }
                    let max_rem_out = seq.req.max_tokens.saturating_sub(seq.generated);
                    let cap_room = if seq.lease.is_unpaged() {
                        usize::MAX
                    } else {
                        seq.lease
                            .capacity_tokens()
                            .saturating_sub(next_pos.saturating_add(pending_accepted.len()))
                    };
                    let draft_k = if self.backend.is_pd_export_active(id) {
                        0
                    } else {
                        draft_tokens
                            .len()
                            .min(info.capabilities.max_speculative_tokens)
                            .min(rem.saturating_sub(pending_accepted.len()))
                            .min(max_rem_out.saturating_sub(1))
                            .min(cap_room)
                    };
                    let mut chunk = Vec::with_capacity(pending_accepted.len() + draft_k);
                    chunk.extend_from_slice(pending_accepted);
                    chunk.extend_from_slice(&draft_tokens[..draft_k]);
                    let chunk_len = chunk.len();
                    out.push(ScheduledPlan {
                        id,
                        start_pos: next_pos,
                        chunk_tokens: chunk,
                        draft_k,
                        produces_output: true,
                        next_cursor: next_pos + chunk_len,
                        is_generating: true,
                        speculative_savepoint: false,
                    });
                    *rem = rem.saturating_sub(chunk_len);
                }
            }
        };

        let pack_ingesting = |ids: &[RequestId], rem: &mut usize, out: &mut Vec<ScheduledPlan>| {
            for &id in ids {
                if *rem == 0 {
                    break;
                }
                if let Some(seq) = self.active.get(&id)
                    && let SeqPhase::Ingesting { cursor } = seq.phase
                {
                    let prompt_len = seq.req.prompt_tokens.len();
                    let remaining_prompt = prompt_len.saturating_sub(cursor);
                    if remaining_prompt == 0 {
                        continue;
                    }
                    let mut take = remaining_prompt.min(chunk_cap).min(*rem);
                    if let Some(&target) = seq.per_seq_snapshot_targets.range((cursor + 1)..).next()
                        && target < prompt_len
                    {
                        take = take.min(target - cursor);
                    }
                    if take > 0 {
                        let end = cursor + take;
                        out.push(ScheduledPlan {
                            id,
                            start_pos: cursor,
                            chunk_tokens: seq.req.prompt_tokens[cursor..end].to_vec(),
                            draft_k: 0,
                            produces_output: end == prompt_len,
                            next_cursor: end,
                            is_generating: false,
                            speculative_savepoint: false,
                        });
                        *rem -= take;
                    }
                }
            }
        };

        if self.params.prioritize_generating {
            pack_generating(&generating_ids, &mut remaining_tokens, &mut plan);
            pack_ingesting(&ingesting_ids, &mut remaining_tokens, &mut plan);
        } else {
            pack_ingesting(&ingesting_ids, &mut remaining_tokens, &mut plan);
            pack_generating(&generating_ids, &mut remaining_tokens, &mut plan);
        }
        plan
    }
}

impl<B: ExecutionBackend> Drop for BaselineScheduler<B> {
    fn drop(&mut self) {
        let remaining: Vec<ActiveSeq<B::Lease>> =
            std::mem::take(&mut self.active).into_values().collect();
        for seq in remaining {
            let _ = self.backend.release_lease(seq.lease, false);
        }
    }
}

impl<B: ExecutionBackend> Scheduler for BaselineScheduler<B> {
    fn capabilities(&self) -> Capabilities {
        self.info.capabilities.clone()
    }

    fn submit(&mut self, req: QueuedRequest) {
        self.intake.push_back(req);
    }

    fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError> {
        self.metrics.logical_step = self.metrics.logical_step.saturating_add(1);
        self.backend.poll_cache()?;

        // 0. Step-boundary atomic hot reload of raw `params.toml` (invalid edits preserve old params).
        if let Some(raw_toml) = self.backend.poll_params_toml()
            && let Err(err) = self.reload_params_toml(&raw_toml)
        {
            self.last_reload_error = Some(err);
        }

        // 1. Retire aborted active sequences first to reclaim pool capacity immediately.
        let aborted_active: Vec<RequestId> = self
            .active
            .iter()
            .filter_map(|(&id, seq)| seq.req.abort.is_aborted().then_some(id))
            .collect();
        for id in aborted_active {
            if let Some(seq) = self.active.remove(&id) {
                self.backend.release_lease(seq.lease, false)?;
                ledger.cancel(id)?;
                self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
            }
        }

        // 2. Evict aborted waiting requests before enforcing queue depth limits.
        let waiting_len = self.waiting.len();
        for _ in 0..waiting_len {
            if let Some(entry) = self.waiting.pop_front() {
                if entry.req.abort.is_aborted() {
                    ledger.cancel(entry.req.id)?;
                    self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
                } else {
                    self.waiting.push_back(entry);
                }
            }
        }

        // 3. Drain intake and validate capabilities and queue bounds.
        let max_q = self.params.max_queue_depth.max(1);
        while let Some(req) = self.intake.pop_front() {
            if req.abort.is_aborted() {
                ledger.cancel(req.id)?;
                self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
                continue;
            }
            if let Err(reason) = self.info.capabilities.validate_request(&req) {
                ledger.reject(req.id, reason)?;
                self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                continue;
            }
            if self.waiting.len() >= max_q {
                ledger.reject(req.id, RejectReason::QueueFull)?;
                self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                continue;
            }
            self.waiting.push_back(WaitingEntry {
                req,
                enqueued_step: self.metrics.logical_step,
            });
        }

        // 4. Admit eligible waiting requests into the active set (paused while draining).
        if !self.backend.is_draining() {
            self.admit_waiting(ledger)?;
        }
        if self.active.is_empty() {
            self.refresh_metrics();
            return Ok(());
        }

        // 5. Pack active sequences into a single mixed batch (zero double-decide passes).
        let mut plan = self.plan_batch();
        if plan.is_empty() {
            self.refresh_metrics();
            return Ok(());
        }

        // Capture ephemeral in-lease PerSeq savepoints for hybrid speculative sequences,
        // degrading gracefully to K = 0 if scratch slots are temporarily unavailable.
        if self.info.has_per_seq {
            for p in &mut plan {
                if p.draft_k == 0 {
                    continue;
                }
                let Some(seq) = self.active.get_mut(&p.id) else {
                    continue;
                };
                match self.backend.begin_speculative_step(&mut seq.lease) {
                    Ok(()) => p.speculative_savepoint = true,
                    Err(PoolError::Denied(_)) => {
                        let base_len = p.chunk_tokens.len().saturating_sub(p.draft_k);
                        p.chunk_tokens.truncate(base_len);
                        p.draft_k = 0;
                        p.next_cursor = p.start_pos + base_len;
                    }
                    Err(err) => {
                        return Err(FatalEngineError::new(
                            ErrorCategory::CudaDriver,
                            format!("begin_speculative_step failed for {}: {err}", p.id),
                        ));
                    }
                }
            }
        }

        let exec_out = {
            let mut items: Vec<StepItem<'_, B::Lease>> = Vec::with_capacity(plan.len());
            for p in &plan {
                let Some(seq) = self.active.get(&p.id) else {
                    return Err(FatalEngineError::new(
                        ErrorCategory::CallerApi,
                        format!("scheduled sequence {} missing from active map", p.id),
                    ));
                };
                let draft_start = p.chunk_tokens.len().saturating_sub(p.draft_k);
                items.push(StepItem {
                    id: p.id,
                    lease: &seq.lease,
                    chunk_tokens: &p.chunk_tokens,
                    start_pos: p.start_pos,
                    produces_output: p.produces_output,
                    sampling: seq.req.sampling,
                    generated_so_far: seq.generated,
                    draft_tokens: &p.chunk_tokens[draft_start..],
                    media_spans: &seq.req.media_spans,
                    custom_inputs: &seq.req.custom_inputs,
                });
            }
            self.backend.execute_step(&items)?
        };
        self.last_step_us = exec_out.step_us;

        if exec_out.emitted_tokens.len() != plan.len()
            || exec_out.accepted_chunk_lens.len() != plan.len()
            || exec_out.next_draft_tokens.len() != plan.len()
        {
            return Err(FatalEngineError::new(
                ErrorCategory::CudaDriver,
                format!(
                    "execute_step output counts ({}/{}/{}) mismatch scheduled items ({})",
                    exec_out.emitted_tokens.len(),
                    exec_out.accepted_chunk_lens.len(),
                    exec_out.next_draft_tokens.len(),
                    plan.len()
                ),
            ));
        }

        // 6. Advance leases (or rollback hybrid PerSeq savepoints on partial draft rejection),
        //    seal newly completed full pages, emit accepted tokens, and collect completions.
        let has_per_seq = self.info.has_per_seq;
        let primary_tpp = self.info.primary_tpp.unwrap_or(0);
        let min_prefix = self.params.min_prefix_cache_tokens;
        let mut per_seq_ckpt_ids = Vec::new();
        let mut finished_ids = Vec::new();

        for (((p, emitted), accepted_len), next_drafts) in plan
            .into_iter()
            .zip(exec_out.emitted_tokens)
            .zip(exec_out.accepted_chunk_lens)
            .zip(exec_out.next_draft_tokens)
        {
            let Some(seq) = self.active.get_mut(&p.id) else {
                continue;
            };
            let chunk_len = p.chunk_tokens.len();
            let base_len = chunk_len.saturating_sub(p.draft_k);
            if accepted_len > chunk_len || accepted_len < base_len {
                return Err(FatalEngineError::new(
                    ErrorCategory::CudaDriver,
                    format!(
                        "execute_step returned invalid accepted_chunk_len {accepted_len} for {} (expected {base_len}..={chunk_len})",
                        p.id
                    ),
                ));
            }
            if p.draft_k > 0 {
                let accepted_drafts = accepted_len - base_len;
                self.metrics.spec_drafted_tokens = self
                    .metrics
                    .spec_drafted_tokens
                    .saturating_add(u64::try_from(p.draft_k).unwrap_or(u64::MAX));
                self.metrics.spec_accepted_tokens = self
                    .metrics
                    .spec_accepted_tokens
                    .saturating_add(u64::try_from(accepted_drafts).unwrap_or(u64::MAX));
            }

            if !p.produces_output {
                seq.lease
                    .advance_filled_tokens(&p.chunk_tokens)
                    .map_err(|err| {
                        FatalEngineError::new(
                            ErrorCategory::CudaDriver,
                            format!("advance_filled_tokens failed for {}: {err}", p.id),
                        )
                    })?;
                seq.filled_len = seq.filled_len.saturating_add(chunk_len);
                if seq.cache_eligible && seq.req.prompt_tokens.len() >= min_prefix {
                    let _ = self.backend.seal_full_pages(&mut seq.lease)?;
                    if has_per_seq && seq.per_seq_snapshot_targets.remove(&seq.filled_len) {
                        per_seq_ckpt_ids.push(p.id);
                    }
                }
                match &mut seq.phase {
                    SeqPhase::Ingesting { cursor } => *cursor = p.next_cursor,
                    SeqPhase::Generating {
                        pending_accepted,
                        next_pos,
                        ..
                    } => {
                        pending_accepted.drain(..chunk_len.min(pending_accepted.len()));
                        *next_pos = p.next_cursor;
                    }
                }
                continue;
            }

            if emitted.is_empty() {
                return Err(FatalEngineError::new(
                    ErrorCategory::CudaDriver,
                    format!(
                        "execute_step omitted emitted tokens for output-producing {}",
                        p.id
                    ),
                ));
            }
            if !p.is_generating && !seq.req.custom_inputs.is_empty() {
                seq.req.custom_inputs = Arc::default();
            }

            let mut finish_reason: Option<FinishReason> = None;
            let mut last_emitted_id = emitted[0].token_id;
            for tok_out in emitted {
                ledger.emit_token(p.id, tok_out)?;
                seq.generated = seq.generated.saturating_add(1);
                last_emitted_id = tok_out.token_id;
                if !seq.ignore_eos && self.info.eos_token_ids.contains(&tok_out.token_id) {
                    finish_reason = Some(FinishReason::Stop);
                    break;
                }
                if seq.generated >= seq.req.max_tokens {
                    finish_reason = Some(FinishReason::Length);
                    break;
                }
            }

            let all_accepted = accepted_len == chunk_len;
            if let Some(reason) = finish_reason {
                if p.speculative_savepoint {
                    if all_accepted {
                        self.backend.commit_speculative_step(&mut seq.lease)?;
                        let _ = seq.lease.advance_filled_tokens(&p.chunk_tokens);
                        seq.filled_len = seq.filled_len.saturating_add(chunk_len);
                    } else {
                        self.backend.rollback_speculative_step(&mut seq.lease)?;
                    }
                } else {
                    let _ = seq
                        .lease
                        .advance_filled_tokens(&p.chunk_tokens[..accepted_len]);
                    seq.filled_len = seq.filled_len.saturating_add(accepted_len);
                }
                ledger.finish(p.id, reason)?;
                self.metrics.finished_total = self.metrics.finished_total.saturating_add(1);
                finished_ids.push(p.id);
                continue;
            }

            if p.speculative_savepoint && !all_accepted {
                // Hybrid PerSeq rejection: restore pre-step recurrent state via zero-copy slot
                // swap and queue accepted prefix + bonus token for single-pass ingestion next step.
                self.backend.rollback_speculative_step(&mut seq.lease)?;
                let mut next_pending = Vec::with_capacity(accepted_len + 1);
                next_pending.extend_from_slice(&p.chunk_tokens[..accepted_len]);
                next_pending.push(last_emitted_id);
                seq.phase = SeqPhase::Generating {
                    pending_accepted: next_pending,
                    draft_tokens: next_drafts,
                    next_pos: seq.filled_len,
                };
            } else {
                if p.speculative_savepoint {
                    self.backend.commit_speculative_step(&mut seq.lease)?;
                }
                seq.lease
                    .advance_filled_tokens(&p.chunk_tokens[..accepted_len])
                    .map_err(|err| {
                        FatalEngineError::new(
                            ErrorCategory::CudaDriver,
                            format!("advance_filled_tokens failed for {}: {err}", p.id),
                        )
                    })?;
                seq.filled_len = seq.filled_len.saturating_add(accepted_len);

                if seq.cache_eligible && seq.req.prompt_tokens.len() >= min_prefix {
                    let _ = self.backend.seal_full_pages(&mut seq.lease)?;
                    // Only capture opportunistic generated PerSeq snapshots on exact page-aligned
                    // boundaries (never freeze unaligned positions skipped past by multi-token MTP).
                    let aligned_generated_page = p.is_generating
                        && primary_tpp > 0
                        && seq.filled_len.is_multiple_of(primary_tpp);
                    if has_per_seq
                        && (seq.per_seq_snapshot_targets.remove(&seq.filled_len)
                            || aligned_generated_page)
                    {
                        per_seq_ckpt_ids.push(p.id);
                    }
                }
                seq.phase = SeqPhase::Generating {
                    pending_accepted: vec![last_emitted_id],
                    draft_tokens: next_drafts,
                    next_pos: seq.filled_len,
                };
            }
        }

        // 7. Capture scheduled PerSeq checkpoints (best-effort with Denied::Busy eviction retry).
        for id in per_seq_ckpt_ids {
            let Some(seq) = self.active.get_mut(&id) else {
                continue;
            };
            let target_len = seq.filled_len;
            match self.backend.checkpoint_lease(&mut seq.lease, target_len) {
                Ok(ckpt) => drop(ckpt),
                Err(PoolError::Denied(Denied::Busy {
                    needed_pages,
                    free_pages,
                    needed_slots,
                    free_slots,
                    ..
                })) => {
                    let mut evict_p = needed_pages.saturating_sub(free_pages);
                    let mut evict_s = needed_slots.saturating_sub(free_slots);
                    if evict_p == 0 && evict_s == 0 {
                        evict_p = needed_pages;
                        evict_s = needed_slots;
                    }
                    self.backend.poll_cache()?;
                    let _ = self.backend.evict_cold(evict_p, evict_s)?;
                    self.backend.poll_cache()?;
                    if let Some(seq_retry) = self.active.get_mut(&id) {
                        match self
                            .backend
                            .checkpoint_lease(&mut seq_retry.lease, target_len)
                        {
                            Ok(ckpt) => drop(ckpt),
                            Err(PoolError::Denied(_)) => {}
                            Err(err) => {
                                return Err(FatalEngineError::new(
                                    ErrorCategory::CudaDriver,
                                    format!("PerSeq checkpoint retry failed for {id}: {err}"),
                                ));
                            }
                        }
                    }
                }
                Err(PoolError::Denied(_)) => {
                    // Best-effort cache checkpoint capacity denial never interrupts generation.
                }
                Err(err) => {
                    return Err(FatalEngineError::new(
                        ErrorCategory::CudaDriver,
                        format!("PerSeq checkpoint failed for {id}: {err}"),
                    ));
                }
            }
        }

        // 8. Release completed leases (sealing completed full pages when cache-eligible).
        for id in finished_ids {
            if let Some(seq) = self.active.remove(&id) {
                let seal = seq.cache_eligible && seq.req.prompt_tokens.len() >= min_prefix;
                self.backend.release_lease(seq.lease, seal)?;
            }
        }

        self.refresh_metrics();
        Ok(())
    }

    fn metrics(&self) -> SchedulerMetrics {
        self.metrics
    }

    fn has_pending_backend_work(&self) -> bool {
        self.backend.has_pending_backend_work()
            || (!self.waiting.is_empty()
                && self.active.is_empty()
                && self.current_pool_stats().quarantined_slots > 0)
    }

    fn poll_idle(&mut self) -> Result<(), FatalEngineError> {
        self.backend.poll_cache()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BackendInfo, StateCheckpoint, StepExecOutput};
    use crate::scheduler::{SchedulerDriver, spawn_scheduler};
    use crate::types::{AbortFlag, SamplingParams, TenantId, TerminalState, TokenOutput};

    #[derive(Clone, Debug)]
    struct MockLease {
        tpp: u32,
        capacity_pages: usize,
        shared_pages: usize,
        filled_len: usize,
        has_slot: bool,
    }

    impl StateLease for MockLease {
        fn filled_len(&self) -> usize {
            self.filled_len
        }

        fn shared_pages(&self) -> usize {
            self.shared_pages
        }

        fn frozen_tokens(&self) -> usize {
            self.shared_pages * self.tpp as usize
        }

        fn capacity_pages(&self) -> usize {
            self.capacity_pages
        }

        fn capacity_tokens(&self) -> usize {
            self.capacity_pages * self.tpp as usize
        }

        fn is_unpaged(&self) -> bool {
            false
        }

        fn tokens_per_page(&self) -> u32 {
            self.tpp
        }

        fn advance_filled_tokens(&mut self, tokens: &[u32]) -> Result<(), PoolError> {
            let next = self.filled_len + tokens.len();
            if next > self.capacity_tokens() {
                return Err(PoolError::OutOfBounds {
                    pos: next,
                    capacity_tokens: self.capacity_tokens(),
                });
            }
            self.filled_len = next;
            Ok(())
        }
    }

    #[derive(Clone, Debug)]
    struct MockCheckpoint {
        token_len: usize,
        full_pages: usize,
        has_slot: bool,
    }

    impl StateCheckpoint for MockCheckpoint {
        fn token_len(&self) -> usize {
            self.token_len
        }

        fn full_pages(&self) -> usize {
            self.full_pages
        }

        fn total_pages(&self) -> usize {
            self.full_pages
        }

        fn is_published(&self) -> bool {
            true
        }

        fn has_slot(&self) -> bool {
            self.has_slot
        }
    }

    struct MockBackend {
        info: BackendInfo,
        total_pages: usize,
        used_pages: usize,
        cached_pages: usize,
        total_slots: usize,
        used_slots: usize,
        next_probe: PrefixProbe,
        pending_toml: VecDeque<String>,
        executed_batches: Vec<Vec<(RequestId, usize, usize)>>,
        checkpoint_lens: Vec<usize>,
        evict_calls: usize,
        poll_calls: usize,
        released_count: usize,
        force_first_lease_busy: bool,
        quarantined_slots_polls_remaining: usize,
        fail_hydrate_and_fill_cache: bool,
        hydrate_calls: usize,
        info_calls: std::sync::atomic::AtomicUsize,
    }

    impl MockBackend {
        fn new(total_pages: usize, total_slots: usize, tpp: usize) -> Self {
            Self {
                info: BackendInfo {
                    capabilities: Capabilities {
                        supports_sampling: true,
                        supports_logprobs: false,
                        supports_logit_mask: false,
                        max_context_tokens: 512,
                        tool_parser_hint: None,
                        requires_turn_boundaries: total_slots > 0,
                        max_speculative_tokens: 0,
                        supported_modalities: Vec::new(),
                        batch_invariant: false,
                    },
                    state_specs: Vec::new(),
                    primary_tpp: Some(tpp),
                    has_per_seq: total_slots > 0,
                    cache_enabled: true,
                    cache_tenant_id: None,
                    max_batch_tokens: 256,
                    max_batch_seqs: 8,
                    graph_buckets: vec![1, 2, 4, 8],
                    eos_token_ids: BTreeSet::from([0]),
                },
                total_pages,
                used_pages: 0,
                cached_pages: 0,
                total_slots,
                used_slots: 0,
                next_probe: PrefixProbe::default(),
                pending_toml: VecDeque::new(),
                executed_batches: Vec::new(),
                checkpoint_lens: Vec::new(),
                evict_calls: 0,
                poll_calls: 0,
                released_count: 0,
                force_first_lease_busy: false,
                quarantined_slots_polls_remaining: 0,
                fail_hydrate_and_fill_cache: false,
                hydrate_calls: 0,
                info_calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn free_pages(&self) -> usize {
            self.total_pages
                .saturating_sub(self.used_pages + self.cached_pages)
        }
    }

    impl ExecutionBackend for MockBackend {
        type Lease = MockLease;
        type Checkpoint = MockCheckpoint;

        fn info(&self) -> &BackendInfo {
            self.info_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            &self.info
        }

        fn pool_stats(&self, _active_leases: &[&Self::Lease]) -> BackendPoolStats {
            let q = usize::from(self.quarantined_slots_polls_remaining > 0);
            BackendPoolStats {
                total_pages: self.total_pages,
                free_pages: self.free_pages(),
                cached_pages: self.cached_pages,
                total_slots: self.total_slots,
                free_slots: self
                    .total_slots
                    .saturating_sub(self.used_slots.saturating_add(q)),
                quarantined_slots: q,
            }
        }

        fn probe_prefix(
            &self,
            _prompt_tokens: &[u32],
            _media_spans: &[veriengine_pool::MediaSpan],
            max_tokens: usize,
        ) -> PrefixProbe {
            let mut p = self.next_probe.clone();
            let tpp = self.info.primary_tpp.unwrap_or(1);
            let max_pages = max_tokens / tpp;
            if p.hit_pages > max_pages {
                p.hit_pages = max_pages;
                p.hit_tokens = max_pages * tpp;
                p.page_tiers.truncate(max_pages);
            }
            p
        }

        fn poll_cache(&mut self) -> Result<(), FatalEngineError> {
            self.poll_calls += 1;
            if self.quarantined_slots_polls_remaining > 0 {
                self.quarantined_slots_polls_remaining -= 1;
            }
            Ok(())
        }

        fn evict_cold(
            &mut self,
            target_pages: usize,
            _target_slots: usize,
        ) -> Result<usize, FatalEngineError> {
            self.evict_calls += 1;
            let freed = self.cached_pages.min(target_pages);
            self.cached_pages -= freed;
            Ok(freed)
        }

        fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Self::Lease, PoolError> {
            let tpp = self.info.primary_tpp.unwrap_or(1);
            let pages = capacity_tokens.div_ceil(tpp);
            if pages > self.total_pages || (self.info.has_per_seq && self.total_slots == 0) {
                return Err(PoolError::Denied(Denied::ExceedsPool {
                    requested_pages: pages,
                    total_pages: self.total_pages,
                    needed_slots: usize::from(self.info.has_per_seq),
                    usable_slots: self.total_slots,
                }));
            }
            if self.force_first_lease_busy {
                self.force_first_lease_busy = false;
                return Err(PoolError::Denied(Denied::Busy {
                    needed_pages: pages,
                    free_pages: self.free_pages(),
                    needed_slots: usize::from(self.info.has_per_seq),
                    free_slots: self.total_slots.saturating_sub(self.used_slots),
                    quarantined_slots: 0,
                }));
            }
            let need_slot = usize::from(self.info.has_per_seq);
            let q = usize::from(self.quarantined_slots_polls_remaining > 0);
            let free_slots = self
                .total_slots
                .saturating_sub(self.used_slots.saturating_add(q));
            if pages > self.free_pages() || need_slot > free_slots {
                return Err(PoolError::Denied(Denied::Busy {
                    needed_pages: pages,
                    free_pages: self.free_pages(),
                    needed_slots: need_slot,
                    free_slots,
                    quarantined_slots: q,
                }));
            }
            self.used_pages += pages;
            self.used_slots += need_slot;
            Ok(MockLease {
                tpp: tpp as u32,
                capacity_pages: pages,
                shared_pages: 0,
                filled_len: 0,
                has_slot: self.info.has_per_seq,
            })
        }

        fn hydrate_prefix(
            &mut self,
            prompt_tokens: &[u32],
            media_spans: &[veriengine_pool::MediaSpan],
            max_hydrate_tokens: usize,
            capacity_tokens: usize,
        ) -> Result<(Self::Lease, usize), PoolError> {
            self.hydrate_calls += 1;
            if self.fail_hydrate_and_fill_cache {
                // Simulate a DRAM->GPU hydration promotion that filled GPU VRAM with cold pages
                // before reserve_atomic failed with Denied::Busy.
                self.cached_pages = self.total_pages.saturating_sub(self.used_pages);
                let tpp = self.info.primary_tpp.unwrap_or(1);
                let pages = capacity_tokens.div_ceil(tpp);
                return Err(PoolError::Denied(Denied::Busy {
                    needed_pages: pages,
                    free_pages: self.free_pages(),
                    needed_slots: usize::from(self.info.has_per_seq),
                    free_slots: self.total_slots.saturating_sub(self.used_slots),
                    quarantined_slots: 0,
                }));
            }
            let probe = self.probe_prefix(prompt_tokens, media_spans, max_hydrate_tokens);
            let tpp = self.info.primary_tpp.unwrap_or(1);
            let total_pages = capacity_tokens.div_ceil(tpp);
            // Hot-resident cached pages are pinned zero-copy; only unshared writable pages need
            // free capacity (matching real Pool::hydrate_from_cache).
            let shared_pages = probe.hit_pages.min(self.cached_pages).min(total_pages);
            let writable_pages = total_pages.saturating_sub(shared_pages);
            let need_slot = usize::from(self.info.has_per_seq);
            let q = usize::from(self.quarantined_slots_polls_remaining > 0);
            let free_slots = self
                .total_slots
                .saturating_sub(self.used_slots.saturating_add(q));
            if writable_pages > self.free_pages() || need_slot > free_slots {
                return Err(PoolError::Denied(Denied::Busy {
                    needed_pages: writable_pages,
                    free_pages: self.free_pages(),
                    needed_slots: need_slot,
                    free_slots,
                    quarantined_slots: q,
                }));
            }
            self.cached_pages = self.cached_pages.saturating_sub(shared_pages);
            self.used_pages += total_pages;
            self.used_slots += need_slot;
            Ok((
                MockLease {
                    tpp: tpp as u32,
                    capacity_pages: total_pages,
                    shared_pages,
                    filled_len: shared_pages * tpp,
                    has_slot: self.info.has_per_seq,
                },
                shared_pages * tpp,
            ))
        }

        fn grow_lease(
            &mut self,
            lease: &mut Self::Lease,
            new_capacity_tokens: usize,
        ) -> Result<(), PoolError> {
            let target_pages = new_capacity_tokens.div_ceil(lease.tpp as usize);
            let extra = target_pages.saturating_sub(lease.capacity_pages);
            if extra > self.free_pages() {
                return Err(PoolError::Denied(Denied::Busy {
                    needed_pages: extra,
                    free_pages: self.free_pages(),
                    needed_slots: 0,
                    free_slots: 0,
                    quarantined_slots: 0,
                }));
            }
            self.used_pages += extra;
            lease.capacity_pages += extra;
            Ok(())
        }

        fn fork_lease(
            &mut self,
            src: &mut Self::Lease,
            prefix_tokens: usize,
            new_capacity_tokens: usize,
        ) -> Result<Self::Lease, PoolError> {
            let mut child = self.lease_cold(new_capacity_tokens)?;
            child.filled_len = prefix_tokens.min(src.filled_len);
            Ok(child)
        }

        fn seal_full_pages(&mut self, lease: &mut Self::Lease) -> Result<usize, FatalEngineError> {
            let full = lease.filled_len / lease.tpp as usize;
            let newly = full.saturating_sub(lease.shared_pages);
            lease.shared_pages = full;
            Ok(newly)
        }

        fn checkpoint_lease(
            &mut self,
            lease: &mut Self::Lease,
            token_len: usize,
        ) -> Result<Self::Checkpoint, PoolError> {
            if token_len != lease.filled_len {
                return Err(PoolError::InvalidLength {
                    detail: format!(
                        "checkpoint token_len {token_len} != filled_len {}",
                        lease.filled_len
                    ),
                });
            }
            self.checkpoint_lens.push(token_len);
            Ok(MockCheckpoint {
                token_len,
                full_pages: token_len / lease.tpp as usize,
                has_slot: lease.has_slot,
            })
        }

        fn release_lease(
            &mut self,
            lease: Self::Lease,
            _seal_before_release: bool,
        ) -> Result<(), FatalEngineError> {
            self.used_pages = self.used_pages.saturating_sub(lease.capacity_pages);
            if lease.has_slot {
                self.used_slots = self.used_slots.saturating_sub(1);
            }
            self.released_count += 1;
            Ok(())
        }

        fn execute_step(
            &mut self,
            items: &[StepItem<'_, Self::Lease>],
        ) -> Result<StepExecOutput, FatalEngineError> {
            let summary: Vec<(RequestId, usize, usize)> = items
                .iter()
                .map(|i| (i.id, i.start_pos, i.chunk_tokens.len()))
                .collect();
            self.executed_batches.push(summary);
            let emitted_tokens = items
                .iter()
                .map(|i| {
                    if i.produces_output {
                        vec![TokenOutput {
                            token_id: (i.id.0 as u32) + (i.generated_so_far as u32) + 10,
                            logprob: None,
                        }]
                    } else {
                        Vec::new()
                    }
                })
                .collect();
            let accepted_chunk_lens = items.iter().map(|i| i.chunk_tokens.len()).collect();
            let next_draft_tokens = vec![Vec::new(); items.len()];
            Ok(StepExecOutput {
                emitted_tokens,
                accepted_chunk_lens,
                next_draft_tokens,
                step_us: 125,
                program_name: "forward".to_owned(),
            })
        }

        fn poll_params_toml(&mut self) -> Option<String> {
            self.pending_toml.pop_front()
        }
    }

    fn make_req(
        id: u64,
        tenant: &str,
        prompt_len: usize,
        max_tokens: usize,
        history: History,
    ) -> QueuedRequest {
        QueuedRequest {
            id: RequestId(id),
            tenant_id: TenantId(tenant.to_owned()),
            prompt_tokens: (1..=prompt_len as u32).collect(),
            max_tokens,
            history,
            sampling: SamplingParams::greedy(),
            want_logprobs: false,
            logit_mask: None,
            media_spans: Vec::new(),
            custom_inputs: Arc::default(),
            abort: AbortFlag::new(),
        }
    }

    #[test]
    fn params_toml_parses_validates_and_rejects_invalid_values() {
        let toml_text = r#"
max_batch_tokens = 256
max_batch_seqs = 8
max_prompt_chunk_tokens = 64
max_queue_depth = 128
prioritize_generating = true
min_prefix_cache_tokens = 16
fetch_vs_recompute_ratio = 0.75
max_waiting_steps_before_boost = 32
per_tenant_max_active = 4
evict_batch_pages = 8
"#;
        let parsed = BaselineParams::from_toml_str(toml_text, "params.toml").expect("valid toml");
        assert_eq!(parsed.max_prompt_chunk_tokens, 64);
        assert_eq!(parsed.per_tenant_max_active, 4);

        let bad_toml = toml_text.replace("max_batch_tokens = 256", "max_batch_tokens = 0");
        assert!(BaselineParams::from_toml_str(&bad_toml, "bad.toml").is_err());

        let unknown_field = format!("{toml_text}\nunknown_knob = 1\n");
        assert!(BaselineParams::from_toml_str(&unknown_field, "unknown.toml").is_err());
    }

    #[test]
    fn plan_per_seq_snapshot_targets_honors_boundaries_and_skips_hydrated() {
        assert_eq!(
            plan_per_seq_snapshot_targets(&History::Flat, 200, 0, 64),
            BTreeSet::from([192])
        );
        let hist = History::Boundary {
            turn_end_tokens: vec![150, 320],
        };
        assert_eq!(
            plan_per_seq_snapshot_targets(&hist, 410, 128, 64),
            BTreeSet::from([320, 384])
        );
    }

    #[test]
    fn scheduler_chunks_prompts_prioritizes_generating_and_checkpoints_boundaries() {
        let backend = MockBackend::new(64, 8, 16);
        let params = BaselineParams {
            max_batch_tokens: 48,
            max_batch_seqs: 4,
            max_prompt_chunk_tokens: 40,
            max_queue_depth: 16,
            prioritize_generating: true,
            min_prefix_cache_tokens: 16,
            max_waiting_steps_before_boost: 8,
            per_tenant_max_active: 0,
            evict_batch_pages: 4,
            ..BaselineParams::default()
        };
        let sched = BaselineScheduler::new(backend, params).expect("build scheduler");
        let mut driver = SchedulerDriver::new(sched);

        // Request 1: short 16-token prompt -> finishes ingestion on step 1, generates on steps 2..3.
        driver
            .submit(make_req(1, "t1", 16, 3, History::Flat))
            .unwrap();
        // Request 2: 50-token prompt with History::Boundary at 32 -> must cap first chunk at 32
        // (even though chunk_cap=40) to capture exact PerSeq checkpoint at 32!
        driver
            .submit(make_req(
                2,
                "t2",
                50,
                2,
                History::Boundary {
                    turn_end_tokens: vec![32],
                },
            ))
            .unwrap();

        let out1 = driver.step().unwrap();
        assert_eq!(out1.updates.len(), 2);
        // Step 1 packed req 1 (16 tokens) + req 2 (32 tokens = 48 total, exact boundary hit!).
        assert_eq!(
            driver.scheduler().backend().executed_batches[0],
            vec![(RequestId(1), 0, 16), (RequestId(2), 0, 32)]
        );
        assert!(
            driver.scheduler().backend().checkpoint_lens.contains(&16),
            "req 1 must checkpoint final full page 16"
        );
        assert!(
            driver.scheduler().backend().checkpoint_lens.contains(&32),
            "req 2 must checkpoint aligned History::Boundary 32"
        );

        // Step 2: req 1 is now generating -> MUST be scheduled before req 2's prompt chunk,
        // and req 2 stops at final full-page PerSeq boundary 48 (32 + 16) before tail [48..50]!
        let _ = driver.step().unwrap();
        assert_eq!(
            driver.scheduler().backend().executed_batches[1],
            vec![(RequestId(1), 16, 1), (RequestId(2), 32, 16)]
        );
        assert!(
            driver.scheduler().backend().checkpoint_lens.contains(&48),
            "req 2 must checkpoint final full page 48 before ingesting partial tail"
        );

        // Step 3: req 1 generates its final token while req 2 finishes tail [48..50].
        let _ = driver.step().unwrap();
        assert_eq!(
            driver.scheduler().backend().executed_batches[2],
            vec![(RequestId(1), 17, 1), (RequestId(2), 48, 2)]
        );

        // Drain to completion -> zero leaked pages/slots.
        for _ in 0..8 {
            if driver.live_requests() == 0 {
                break;
            }
            let _ = driver.step().unwrap();
        }
        assert_eq!(driver.live_requests(), 0);
        assert_eq!(driver.scheduler().backend().used_pages, 0);
        assert_eq!(driver.scheduler().backend().used_slots, 0);
        assert_eq!(driver.scheduler().backend().released_count, 2);
    }

    #[test]
    fn scheduler_recovers_from_busy_via_eviction_handles_hot_reload_and_aborts() {
        let mut backend = MockBackend::new(16, 4, 16);
        backend.cached_pages = 12; // leaves only 4 free pages until evicted!
        backend.force_first_lease_busy = true;
        backend.pending_toml.push_back(
            r#"
max_batch_tokens = 128
max_batch_seqs = 4
max_prompt_chunk_tokens = 32
max_queue_depth = 16
prioritize_generating = true
min_prefix_cache_tokens = 16
fetch_vs_recompute_ratio = 0.85
max_waiting_steps_before_boost = 4
per_tenant_max_active = 1
evict_batch_pages = 8
"#
            .to_owned(),
        );
        // Second reload is invalid -> must be ignored atomically without crashing!
        backend
            .pending_toml
            .push_back("max_batch_tokens = 0\n".to_owned());
        // Third reload is valid -> must update max_prompt_chunk_tokens to 64!
        backend.pending_toml.push_back(
            r#"
max_batch_tokens = 128
max_batch_seqs = 4
max_prompt_chunk_tokens = 64
max_queue_depth = 16
prioritize_generating = true
min_prefix_cache_tokens = 16
fetch_vs_recompute_ratio = 0.85
max_waiting_steps_before_boost = 4
per_tenant_max_active = 1
evict_batch_pages = 8
"#
            .to_owned(),
        );

        let sched = BaselineScheduler::new(backend, BaselineParams::default())
            .expect("startup reload of valid initial TOML must succeed");
        assert_eq!(sched.params().max_prompt_chunk_tokens, 32);
        let mut driver = SchedulerDriver::new(sched);

        // Request 1 needs 6 pages (96 tokens > 4 free pages) -> forces poll + evict_cold + Busy retry!
        let abort1 = driver
            .submit(make_req(1, "tenant-a", 48, 48, History::Flat))
            .unwrap();
        // Request 2 same tenant -> held by per_tenant_max_active=1 until aborted while waiting.
        let abort2 = driver
            .submit(make_req(2, "tenant-a", 16, 8, History::Flat))
            .unwrap();

        // Step 1 sees invalid hot reload (ignored, preserves 32) and admits req 1 via eviction + retry!
        let out1 = driver.step().unwrap();
        assert_eq!(driver.scheduler().params().max_prompt_chunk_tokens, 32);
        assert!(driver.scheduler().last_reload_error().is_some());
        assert!(driver.scheduler().backend().evict_calls >= 1);
        assert!(
            out1.updates
                .iter()
                .any(|u| u.id == RequestId(1) && u.admitted),
            "req 1 must recover from Busy via evict_cold and admit"
        );

        // Abort both req 1 (active) and req 2 (waiting) before step 2.
        abort1.abort();
        abort2.abort();

        // Step 2 applies valid reload (64), cancels both req 1 and req 2, releases lease cleanly.
        let out2 = driver.step().unwrap();
        assert_eq!(driver.scheduler().params().max_prompt_chunk_tokens, 64);
        assert!(driver.scheduler().last_reload_error().is_none());
        assert_eq!(driver.live_requests(), 0);
        assert_eq!(driver.scheduler().backend().used_pages, 0);
        assert_eq!(driver.scheduler().backend().used_slots, 0);
        assert!(
            out2.updates
                .iter()
                .all(|u| u.terminal == Some(TerminalState::Aborted))
        );
    }

    #[test]
    fn startup_rejects_malformed_initial_params_toml_and_boosts_aged_waiting() {
        // Malformed initial TOML fails fast at construction.
        let mut bad_backend = MockBackend::new(16, 0, 16);
        bad_backend
            .pending_toml
            .push_back("max_batch_tokens = 0\n".to_owned());
        assert!(BaselineScheduler::new(bad_backend, BaselineParams::default()).is_err());

        // Anti-starvation aging boosts an older waiting request past soft per-tenant cap.
        let backend = MockBackend::new(64, 0, 16);
        let params = BaselineParams {
            max_batch_seqs: 2,
            max_waiting_steps_before_boost: 2,
            per_tenant_max_active: 1,
            ..BaselineParams::default()
        };
        let sched = BaselineScheduler::new(backend, params).unwrap();
        let mut driver = SchedulerDriver::new(sched);
        driver
            .submit(make_req(1, "t1", 16, 4, History::Flat))
            .unwrap();
        driver
            .submit(make_req(2, "t1", 16, 2, History::Flat))
            .unwrap();

        // Step 1: only req 1 admitted (req 2 held by per_tenant_max_active=1).
        let out1 = driver.step().unwrap();
        assert!(
            out1.updates
                .iter()
                .any(|u| u.id == RequestId(1) && u.admitted)
        );
        assert!(
            !out1
                .updates
                .iter()
                .any(|u| u.id == RequestId(2) && u.admitted)
        );

        // Step 2: age=1 < 2 -> still waiting.
        let out2 = driver.step().unwrap();
        assert!(
            !out2
                .updates
                .iter()
                .any(|u| u.id == RequestId(2) && u.admitted)
        );

        // Step 3: age=2 >= 2 -> boosted past soft per-tenant cap and admitted!
        let out3 = driver.step().unwrap();
        assert!(
            out3.updates
                .iter()
                .any(|u| u.id == RequestId(2) && u.admitted)
        );
    }

    #[test]
    fn hydration_probe_respects_tier_thresholds_and_skips_cold_probes() {
        let mut backend = MockBackend::new(32, 0, 16);
        backend.next_probe = PrefixProbe {
            hit_pages: 2,
            hit_tokens: 32,
            page_tiers: vec![PageTier::HostDram, PageTier::LocalNvme],
        };
        let params = BaselineParams {
            min_prefix_cache_tokens: 32,
            ..BaselineParams::default()
        };
        let sched = BaselineScheduler::new(backend, params).unwrap();
        // NVMe page requires 2 * min_prefix_cache_tokens = 64 tokens -> 32 tokens rejected!
        assert!(!sched.should_hydrate_probe(&sched.backend().next_probe));

        // Pure HostDram 32-token hit meets threshold -> accepted!
        let dram_probe = PrefixProbe {
            hit_pages: 2,
            hit_tokens: 32,
            page_tiers: vec![PageTier::HotGpu, PageTier::HostDram],
        };
        assert!(sched.should_hydrate_probe(&dram_probe));

        // `fetch_vs_recompute_ratio` actively gates slower tiers (DRAM / NVMe / Remote) while
        // always allowing zero-copy `HotGpu` hits once token threshold is met.
        let strict_backend = MockBackend::new(32, 0, 16);
        let strict_sched = BaselineScheduler::new(
            strict_backend,
            BaselineParams {
                min_prefix_cache_tokens: 16,
                fetch_vs_recompute_ratio: 0.10,
                ..BaselineParams::default()
            },
        )
        .unwrap();
        let all_gpu = PrefixProbe {
            hit_pages: 2,
            hit_tokens: 32,
            page_tiers: vec![PageTier::HotGpu, PageTier::HotGpu],
        };
        let all_dram = PrefixProbe {
            hit_pages: 2,
            hit_tokens: 32,
            page_tiers: vec![PageTier::HostDram, PageTier::HostDram],
        };
        let all_nvme = PrefixProbe {
            hit_pages: 4,
            hit_tokens: 64,
            page_tiers: vec![PageTier::LocalNvme; 4],
        };
        assert!(strict_sched.should_hydrate_probe(&all_gpu));
        assert!(
            !strict_sched.should_hydrate_probe(&all_dram),
            "fetch_vs_recompute_ratio=0.10 must reject HostDram (rel_cost=0.15)"
        );
        assert!(
            !strict_sched.should_hydrate_probe(&all_nvme),
            "fetch_vs_recompute_ratio=0.10 must reject LocalNvme (rel_cost=0.60)"
        );
        assert!(
            sched.should_hydrate_probe(&all_nvme),
            "default fetch_vs_recompute_ratio=0.85 must accept 64-token LocalNvme hit"
        );
    }

    #[test]
    fn admission_preserves_cached_prefix_without_premature_eviction_and_recovers_failed_hydration()
    {
        // 1. Pool has 10 pages: 7 cached (request's own prefix!) + 3 free.
        //    Request needs 9 total pages (7 shared + 2 writable <= 3 free).
        //    Scheduler MUST hydrate directly with 0 evictions instead of wiping cached pages first!
        let mut backend = MockBackend::new(10, 0, 16);
        backend.cached_pages = 7;
        backend.next_probe = PrefixProbe {
            hit_pages: 7,
            hit_tokens: 112,
            page_tiers: vec![PageTier::HotGpu; 7],
        };
        let sched = BaselineScheduler::new(
            backend,
            BaselineParams {
                min_prefix_cache_tokens: 16,
                evict_batch_pages: 16,
                ..BaselineParams::default()
            },
        )
        .unwrap();
        let mut driver = SchedulerDriver::new(sched);
        driver
            .submit(make_req(1, "t1", 128, 16, History::Flat))
            .unwrap();
        let out = driver.step().unwrap();
        assert!(
            out.updates
                .iter()
                .any(|u| u.id == RequestId(1) && u.admitted),
            "request must admit via zero-copy prefix hydration"
        );
        assert_eq!(
            driver.scheduler().backend().evict_calls,
            0,
            "must NOT evict cached prefix before trying hydrate_prefix"
        );
        assert_eq!(driver.scheduler().backend().hydrate_calls, 1);
        // First executed chunk starts right after the 112 hydrated tokens!
        assert_eq!(
            driver.scheduler().backend().executed_batches[0],
            vec![(RequestId(1), 112, 16)]
        );

        // 2. Idle pool where hydrate_prefix promotes cold pages filling VRAM then fails Busy:
        //    last-resort cold fallback MUST evict before calling lease_cold instead of falsely
        //    rejecting the request with RejectReason::ContextLength!
        let mut fb_backend = MockBackend::new(10, 2, 16);
        fb_backend.next_probe = PrefixProbe {
            hit_pages: 2,
            hit_tokens: 32,
            page_tiers: vec![PageTier::HostDram; 2],
        };
        fb_backend.fail_hydrate_and_fill_cache = true;
        let fb_sched = BaselineScheduler::new(
            fb_backend,
            BaselineParams {
                min_prefix_cache_tokens: 16,
                ..BaselineParams::default()
            },
        )
        .unwrap();
        let mut fb_driver = SchedulerDriver::new(fb_sched);
        fb_driver
            .submit(make_req(2, "t1", 48, 16, History::Flat))
            .unwrap();
        let fb_out = fb_driver.step().unwrap();
        assert!(
            fb_out
                .updates
                .iter()
                .any(|u| u.id == RequestId(2) && u.admitted),
            "idle-pool hydration Busy fallback must evict promoted cold blocks and admit via lease_cold: {:?}",
            fb_out.updates
        );
        assert!(fb_driver.scheduler().backend().evict_calls >= 1);
    }

    #[test]
    fn quarantined_slot_with_empty_active_wakes_threaded_scheduler_and_checkpoints_generated_page()
    {
        // 1. Single-slot hybrid backend whose only slot is quarantined for several poll_cache calls.
        //    Under threaded `spawn_scheduler`, `has_pending_backend_work()` must prevent deadlock
        //    when active == 0 and complete the request once quarantine drains!
        let mut backend = MockBackend::new(16, 1, 8);
        backend.quarantined_slots_polls_remaining = 8;
        let sched = BaselineScheduler::new(
            backend,
            BaselineParams {
                min_prefix_cache_tokens: 8,
                ..BaselineParams::default()
            },
        )
        .unwrap();
        let handle = spawn_scheduler(sched);
        handle
            .submit(make_req(10, "t1", 10, 8, History::Flat))
            .unwrap();
        let mut finished = false;
        let mut emitted = 0usize;
        while !finished {
            let step = handle
                .recv_step()
                .expect("threaded scheduler must wake from quarantined slot and finish request");
            for upd in step.updates {
                if upd.id == RequestId(10) {
                    emitted += upd.tokens.len();
                    if matches!(upd.terminal, Some(TerminalState::Finished(_))) {
                        finished = true;
                    }
                }
            }
        }
        handle.shutdown();
        assert_eq!(emitted, 8);

        // 2. Verify generated-page PerSeq checkpointing: 10-token prompt + 8 generated tokens
        //    with tpp=8 crosses full page boundary 16 during autoregressive decode -> must capture
        //    PerSeq checkpoints at BOTH 8 (prompt) and 16 (generated)!
        let gen_backend = MockBackend::new(16, 4, 8);
        let gen_sched = BaselineScheduler::new(
            gen_backend,
            BaselineParams {
                min_prefix_cache_tokens: 8,
                ..BaselineParams::default()
            },
        )
        .unwrap();
        let mut gen_driver = SchedulerDriver::new(gen_sched);
        gen_driver
            .submit(make_req(11, "t1", 10, 8, History::Flat))
            .unwrap();
        for _ in 0..20 {
            if gen_driver.live_requests() == 0 {
                break;
            }
            let _ = gen_driver.step().unwrap();
        }
        assert_eq!(gen_driver.live_requests(), 0);
        assert!(
            gen_driver
                .scheduler()
                .backend()
                .checkpoint_lens
                .contains(&8),
            "must checkpoint prompt full page 8"
        );
        assert!(
            gen_driver
                .scheduler()
                .backend()
                .checkpoint_lens
                .contains(&16),
            "must checkpoint generated full page 16: {:?}",
            gen_driver.scheduler().backend().checkpoint_lens
        );
    }

    #[test]
    fn steady_state_decode_caches_backend_info_and_scales_waiting_queue() {
        let backend = MockBackend::new(64, 8, 8);
        let sched = BaselineScheduler::new(backend, BaselineParams::default()).unwrap();
        assert_eq!(
            sched
                .backend()
                .info_calls
                .load(std::sync::atomic::Ordering::Relaxed),
            1,
            "BaselineScheduler::new should snapshot BackendInfo exactly once"
        );
        let mut driver = SchedulerDriver::new(sched);
        for id in 1..=4 {
            driver
                .submit(make_req(id, "t1", 8, 32, History::Flat))
                .unwrap();
        }
        for _ in 0..40 {
            if driver.live_requests() == 0 {
                break;
            }
            let _ = driver.step().unwrap();
        }
        assert_eq!(driver.live_requests(), 0);
        assert_eq!(
            driver
                .scheduler()
                .backend()
                .info_calls
                .load(std::sync::atomic::Ordering::Relaxed),
            1,
            "steady-state scheduler steps must use cached BackendInfo without re-querying backend.info()"
        );

        // Large waiting-queue admission regression (O(W log W) sort-once admission).
        let big_backend = MockBackend::new(64, 8, 8);
        let big_sched = BaselineScheduler::new(big_backend, BaselineParams::default()).unwrap();
        let mut big_driver = SchedulerDriver::new(big_sched);
        for id in 1..=256 {
            let tenant = if id % 2 == 0 { "t_even" } else { "t_odd" };
            big_driver
                .submit(make_req(id, tenant, 8, 2, History::Flat))
                .unwrap();
        }
        let mut completed = 0usize;
        for _ in 0..200 {
            if big_driver.live_requests() == 0 {
                break;
            }
            let out = big_driver.step().unwrap();
            completed += out
                .updates
                .iter()
                .filter(|u| matches!(u.terminal, Some(TerminalState::Finished(_))))
                .count();
        }
        assert_eq!(completed, 256);
        assert_eq!(big_driver.live_requests(), 0);
    }

    #[test]
    fn speculative_hybrid_per_seq_rollback_and_post_rollback_chunk_slicing() {
        struct SpecMockBackend {
            info: BackendInfo,
            savepoint_active: bool,
            begin_calls: usize,
            commit_calls: usize,
            rollback_calls: usize,
            step_idx: usize,
            observed_chunks: Vec<(usize, Vec<u32>, Vec<u32>)>,
        }
        impl ExecutionBackend for SpecMockBackend {
            type Lease = MockLease;
            type Checkpoint = MockCheckpoint;

            fn info(&self) -> &BackendInfo {
                &self.info
            }
            fn pool_stats(&self, _active_leases: &[&Self::Lease]) -> BackendPoolStats {
                BackendPoolStats {
                    total_pages: 32,
                    free_pages: 28,
                    cached_pages: 0,
                    total_slots: 4,
                    free_slots: 2,
                    quarantined_slots: 0,
                }
            }
            fn probe_prefix(
                &self,
                _prompt_tokens: &[u32],
                _media_spans: &[veriengine_pool::MediaSpan],
                _max_tokens: usize,
            ) -> PrefixProbe {
                PrefixProbe::default()
            }
            fn poll_cache(&mut self) -> Result<(), FatalEngineError> {
                Ok(())
            }
            fn evict_cold(&mut self, _: usize, _: usize) -> Result<usize, FatalEngineError> {
                Ok(0)
            }
            fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Self::Lease, PoolError> {
                Ok(MockLease {
                    tpp: 4,
                    capacity_pages: capacity_tokens.div_ceil(4),
                    shared_pages: 0,
                    filled_len: 0,
                    has_slot: true,
                })
            }
            fn hydrate_prefix(
                &mut self,
                _: &[u32],
                _: &[veriengine_pool::MediaSpan],
                _: usize,
                cap: usize,
            ) -> Result<(Self::Lease, usize), PoolError> {
                Ok((self.lease_cold(cap)?, 0))
            }
            fn grow_lease(&mut self, _: &mut Self::Lease, _: usize) -> Result<(), PoolError> {
                Ok(())
            }
            fn fork_lease(
                &mut self,
                _: &mut Self::Lease,
                _: usize,
                cap: usize,
            ) -> Result<Self::Lease, PoolError> {
                self.lease_cold(cap)
            }
            fn seal_full_pages(&mut self, _: &mut Self::Lease) -> Result<usize, FatalEngineError> {
                Ok(0)
            }
            fn checkpoint_lease(
                &mut self,
                _: &mut Self::Lease,
                token_len: usize,
            ) -> Result<Self::Checkpoint, PoolError> {
                Ok(MockCheckpoint {
                    token_len,
                    full_pages: token_len / 4,
                    has_slot: true,
                })
            }
            fn release_lease(&mut self, _: Self::Lease, _: bool) -> Result<(), FatalEngineError> {
                assert!(
                    !self.savepoint_active,
                    "savepoint must never leak on release"
                );
                Ok(())
            }
            fn begin_speculative_step(&mut self, _: &mut Self::Lease) -> Result<(), PoolError> {
                assert!(!self.savepoint_active);
                self.savepoint_active = true;
                self.begin_calls += 1;
                Ok(())
            }
            fn commit_speculative_step(
                &mut self,
                _: &mut Self::Lease,
            ) -> Result<(), FatalEngineError> {
                assert!(self.savepoint_active);
                self.savepoint_active = false;
                self.commit_calls += 1;
                Ok(())
            }
            fn rollback_speculative_step(
                &mut self,
                _: &mut Self::Lease,
            ) -> Result<(), FatalEngineError> {
                assert!(self.savepoint_active);
                self.savepoint_active = false;
                self.rollback_calls += 1;
                Ok(())
            }
            fn execute_step(
                &mut self,
                items: &[StepItem<'_, Self::Lease>],
            ) -> Result<StepExecOutput, FatalEngineError> {
                let it = &items[0];
                self.step_idx += 1;
                self.observed_chunks.push((
                    it.start_pos,
                    it.chunk_tokens.to_vec(),
                    it.draft_tokens.to_vec(),
                ));
                if !it.produces_output {
                    return Ok(StepExecOutput {
                        emitted_tokens: vec![Vec::new()],
                        accepted_chunk_lens: vec![it.chunk_tokens.len()],
                        next_draft_tokens: vec![Vec::new()],
                        step_us: 10,
                        program_name: "fwd".to_owned(),
                    });
                }
                match self.step_idx {
                    // Step 1: final prompt chunk -> emit token 100 and prime drafts [101, 102].
                    1 => Ok(StepExecOutput {
                        emitted_tokens: vec![vec![TokenOutput {
                            token_id: 100,
                            logprob: None,
                        }]],
                        accepted_chunk_lens: vec![it.chunk_tokens.len()],
                        next_draft_tokens: vec![vec![101, 102]],
                        step_us: 10,
                        program_name: "fwd".to_owned(),
                    }),
                    // Step 2: verify [100, 101, 102] -> accept 1 draft (101), reject 102, emit [101, 200] -> triggers PerSeq rollback!
                    2 => Ok(StepExecOutput {
                        emitted_tokens: vec![vec![
                            TokenOutput {
                                token_id: 101,
                                logprob: None,
                            },
                            TokenOutput {
                                token_id: 200,
                                logprob: None,
                            },
                        ]],
                        accepted_chunk_lens: vec![2], // [100, 101] accepted, 102 rejected
                        next_draft_tokens: vec![vec![201, 202]],
                        step_us: 10,
                        program_name: "fwd".to_owned(),
                    }),
                    // Step 3: post-rollback re-ingest [100, 101, 200] + drafts [201, 202] -> all accepted!
                    _ => Ok(StepExecOutput {
                        emitted_tokens: vec![vec![
                            TokenOutput {
                                token_id: 201,
                                logprob: None,
                            },
                            TokenOutput {
                                token_id: 202,
                                logprob: None,
                            },
                            TokenOutput {
                                token_id: 203,
                                logprob: None,
                            },
                        ]],
                        accepted_chunk_lens: vec![it.chunk_tokens.len()],
                        next_draft_tokens: vec![Vec::new()],
                        step_us: 10,
                        program_name: "fwd".to_owned(),
                    }),
                }
            }
        }

        let backend = SpecMockBackend {
            info: BackendInfo {
                capabilities: Capabilities {
                    supports_sampling: true,
                    supports_logprobs: false,
                    supports_logit_mask: false,
                    max_context_tokens: 64,
                    tool_parser_hint: None,
                    requires_turn_boundaries: true,
                    max_speculative_tokens: 2,
                    supported_modalities: Vec::new(),
                    batch_invariant: false,
                },
                state_specs: Vec::new(),
                primary_tpp: Some(4),
                has_per_seq: true,
                cache_enabled: false,
                cache_tenant_id: None,
                max_batch_tokens: 16,
                max_batch_seqs: 4,
                graph_buckets: Vec::new(),
                eos_token_ids: BTreeSet::new(),
            },
            savepoint_active: false,
            begin_calls: 0,
            commit_calls: 0,
            rollback_calls: 0,
            step_idx: 0,
            observed_chunks: Vec::new(),
        };
        let sched = BaselineScheduler::new(backend, BaselineParams::default()).unwrap();
        let mut driver = SchedulerDriver::new(sched);
        driver
            .submit(make_req(1, "t1", 4, 6, History::Flat))
            .unwrap();
        let mut emitted_all = Vec::new();
        for _ in 0..10 {
            if driver.live_requests() == 0 {
                break;
            }
            let out = driver.step().unwrap();
            for u in out.updates {
                emitted_all.extend(u.tokens.into_iter().map(|t| t.token_id));
            }
        }
        assert_eq!(emitted_all, vec![100, 101, 200, 201, 202, 203]);
        let b = driver.scheduler().backend();
        assert_eq!(b.begin_calls, 2);
        assert_eq!(b.rollback_calls, 1);
        assert_eq!(b.commit_calls, 1);
        // Step 3 must re-ingest [100, 101, 200] starting back at pos 4 alongside drafts [201, 202]!
        assert_eq!(
            b.observed_chunks[1],
            (4, vec![100, 101, 102], vec![101, 102])
        );
        assert_eq!(
            b.observed_chunks[2],
            (4, vec![100, 101, 200, 201, 202], vec![201, 202])
        );
        let m = driver.scheduler().metrics();
        assert_eq!(m.spec_drafted_tokens, 4);
        assert_eq!(m.spec_accepted_tokens, 3);
    }

    #[test]
    fn scheduler_loop_drain_and_idle_async_prepare_never_deadlock() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, mpsc};
        use std::time::Duration;

        #[derive(Default)]
        struct DrainState {
            draining: AtomicBool,
            pending_prepare_polls: AtomicUsize,
            commit_ready_on_zero_leases: AtomicBool,
            committed: AtomicBool,
            active_leases: AtomicUsize,
            admitted_ids: std::sync::Mutex<Vec<u64>>,
            step_gate_tx: std::sync::Mutex<Option<mpsc::SyncSender<()>>>,
            step_resume_rx: std::sync::Mutex<Option<mpsc::Receiver<()>>>,
        }

        struct DrainBackend {
            info: BackendInfo,
            state: Arc<DrainState>,
        }

        impl ExecutionBackend for DrainBackend {
            type Lease = MockLease;
            type Checkpoint = MockCheckpoint;

            fn info(&self) -> &BackendInfo {
                &self.info
            }
            fn pool_stats(&self, _: &[&Self::Lease]) -> BackendPoolStats {
                BackendPoolStats {
                    total_pages: 64,
                    free_pages: 64,
                    ..BackendPoolStats::default()
                }
            }
            fn probe_prefix(
                &self,
                _: &[u32],
                _: &[veriengine_pool::MediaSpan],
                _: usize,
            ) -> PrefixProbe {
                PrefixProbe::default()
            }
            fn poll_cache(&mut self) -> Result<(), FatalEngineError> {
                let rem = self.state.pending_prepare_polls.load(Ordering::Acquire);
                if rem > 0 {
                    self.state
                        .pending_prepare_polls
                        .fetch_sub(1, Ordering::AcqRel);
                }
                if self
                    .state
                    .commit_ready_on_zero_leases
                    .load(Ordering::Acquire)
                    && self.state.active_leases.load(Ordering::Acquire) == 0
                {
                    self.state.committed.store(true, Ordering::Release);
                    self.state.draining.store(false, Ordering::Release);
                    self.state
                        .commit_ready_on_zero_leases
                        .store(false, Ordering::Release);
                }
                Ok(())
            }
            fn evict_cold(&mut self, _: usize, _: usize) -> Result<usize, FatalEngineError> {
                Ok(0)
            }
            fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Self::Lease, PoolError> {
                self.state.active_leases.fetch_add(1, Ordering::AcqRel);
                Ok(MockLease {
                    tpp: 4,
                    capacity_pages: capacity_tokens.div_ceil(4),
                    shared_pages: 0,
                    filled_len: 0,
                    has_slot: false,
                })
            }
            fn hydrate_prefix(
                &mut self,
                _: &[u32],
                _: &[veriengine_pool::MediaSpan],
                _: usize,
                cap: usize,
            ) -> Result<(Self::Lease, usize), PoolError> {
                Ok((self.lease_cold(cap)?, 0))
            }
            fn grow_lease(&mut self, lease: &mut Self::Lease, cap: usize) -> Result<(), PoolError> {
                lease.capacity_pages = lease.capacity_pages.max(cap.div_ceil(4));
                Ok(())
            }
            fn fork_lease(
                &mut self,
                _: &mut Self::Lease,
                _: usize,
                cap: usize,
            ) -> Result<Self::Lease, PoolError> {
                self.lease_cold(cap)
            }
            fn seal_full_pages(&mut self, _: &mut Self::Lease) -> Result<usize, FatalEngineError> {
                Ok(0)
            }
            fn checkpoint_lease(
                &mut self,
                _: &mut Self::Lease,
                token_len: usize,
            ) -> Result<Self::Checkpoint, PoolError> {
                Ok(MockCheckpoint {
                    token_len,
                    full_pages: 0,
                    has_slot: false,
                })
            }
            fn release_lease(&mut self, _: Self::Lease, _: bool) -> Result<(), FatalEngineError> {
                self.state.active_leases.fetch_sub(1, Ordering::AcqRel);
                Ok(())
            }
            fn execute_step(
                &mut self,
                items: &[StepItem<'_, Self::Lease>],
            ) -> Result<StepExecOutput, FatalEngineError> {
                self.state
                    .admitted_ids
                    .lock()
                    .unwrap()
                    .extend(items.iter().map(|it| it.id.0));
                if let Some(tx) = self.state.step_gate_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.state.step_resume_rx.lock().unwrap().take() {
                    let _ = rx.recv_timeout(Duration::from_secs(3));
                }
                Ok(StepExecOutput {
                    emitted_tokens: items
                        .iter()
                        .map(|it| {
                            if it.produces_output {
                                vec![TokenOutput {
                                    token_id: 7,
                                    logprob: None,
                                }]
                            } else {
                                Vec::new()
                            }
                        })
                        .collect(),
                    accepted_chunk_lens: items.iter().map(|it| it.chunk_tokens.len()).collect(),
                    next_draft_tokens: vec![Vec::new(); items.len()],
                    step_us: 1,
                    program_name: "fwd".to_owned(),
                })
            }
            fn is_draining(&self) -> bool {
                self.state.draining.load(Ordering::Acquire)
            }
            fn has_pending_backend_work(&self) -> bool {
                self.state.draining.load(Ordering::Acquire)
                    || self
                        .state
                        .commit_ready_on_zero_leases
                        .load(Ordering::Acquire)
                    || self.state.pending_prepare_polls.load(Ordering::Acquire) > 0
            }
        }

        let recv_bounded = |h: &crate::scheduler::SchedulerHandle| -> crate::StepOutputs {
            for _ in 0..600 {
                if let Some(out) = h.try_recv_step() {
                    return out;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            panic!("scheduler loop timed out waiting for StepOutputs");
        };
        let make_info = || BackendInfo {
            capabilities: Capabilities {
                supports_sampling: true,
                supports_logprobs: false,
                supports_logit_mask: false,
                max_context_tokens: 64,
                tool_parser_hint: None,
                requires_turn_boundaries: false,
                max_speculative_tokens: 0,
                supported_modalities: Vec::new(),
                batch_invariant: false,
            },
            state_specs: Vec::new(),
            primary_tpp: Some(4),
            has_per_seq: false,
            cache_enabled: false,
            cache_tenant_id: None,
            max_batch_tokens: 16,
            max_batch_seqs: 4,
            graph_buckets: Vec::new(),
            eos_token_ids: BTreeSet::new(),
        };

        // Case A: active == 1, waiting == 0 -> commits immediately via poll_idle() when last active retires.
        {
            let state = Arc::new(DrainState::default());
            let (gate_tx, gate_rx) = mpsc::sync_channel(1);
            let (resume_tx, resume_rx) = mpsc::sync_channel(1);
            *state.step_gate_tx.lock().unwrap() = Some(gate_tx);
            *state.step_resume_rx.lock().unwrap() = Some(resume_rx);
            let sched = BaselineScheduler::new(
                DrainBackend {
                    info: make_info(),
                    state: Arc::clone(&state),
                },
                BaselineParams::default(),
            )
            .unwrap();
            let handle = spawn_scheduler(sched);
            handle
                .submit(make_req(1, "t", 4, 2, History::Flat))
                .unwrap();
            gate_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("step 1 started");
            state.draining.store(true, Ordering::Release);
            state
                .commit_ready_on_zero_leases
                .store(true, Ordering::Release);
            resume_tx.send(()).unwrap();
            while !recv_bounded(&handle)
                .updates
                .iter()
                .any(|u| u.id == RequestId(1) && u.terminal.is_some())
            {}
            for _ in 0..200 {
                if state.committed.load(Ordering::Acquire) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(
                state.committed.load(Ordering::Acquire),
                "Case A must commit when last active finishes"
            );
            handle.shutdown();
        }

        // Case B: active == 1, waiting == 2 -> waiting requests stay paused until commit completes.
        {
            let state = Arc::new(DrainState::default());
            let (gate_tx, gate_rx) = mpsc::sync_channel(1);
            let (resume_tx, resume_rx) = mpsc::sync_channel(1);
            *state.step_gate_tx.lock().unwrap() = Some(gate_tx);
            *state.step_resume_rx.lock().unwrap() = Some(resume_rx);
            let sched = BaselineScheduler::new(
                DrainBackend {
                    info: make_info(),
                    state: Arc::clone(&state),
                },
                BaselineParams {
                    max_batch_seqs: 4,
                    ..BaselineParams::default()
                },
            )
            .unwrap();
            let handle = spawn_scheduler(sched);
            handle
                .submit(make_req(10, "t", 4, 2, History::Flat))
                .unwrap();
            gate_rx
                .recv_timeout(Duration::from_secs(3))
                .expect("req 10 started");
            state.draining.store(true, Ordering::Release);
            state
                .commit_ready_on_zero_leases
                .store(true, Ordering::Release);
            handle
                .submit(make_req(11, "t", 4, 1, History::Flat))
                .unwrap();
            handle
                .submit(make_req(12, "t", 4, 1, History::Flat))
                .unwrap();
            resume_tx.send(()).unwrap();
            let mut finished = BTreeSet::new();
            while finished.len() < 3 {
                for u in recv_bounded(&handle).updates {
                    if u.terminal.is_some() {
                        finished.insert(u.id.0);
                    }
                }
            }
            assert!(state.committed.load(Ordering::Acquire));
            let order = state.admitted_ids.lock().unwrap().clone();
            assert_eq!(order[0], 10);
            assert_eq!(order[1], 10);
            assert!(order[2..].contains(&11) && order[2..].contains(&12));
            handle.shutdown();
        }

        // Case C: live_requests == 0, idle multi-tick async prepare via bounded poll_idle().
        {
            let state = Arc::new(DrainState::default());
            let sched = BaselineScheduler::new(
                DrainBackend {
                    info: make_info(),
                    state: Arc::clone(&state),
                },
                BaselineParams::default(),
            )
            .unwrap();
            let handle = spawn_scheduler(sched);
            state.pending_prepare_polls.store(3, Ordering::Release);
            handle.submitter().wake();
            for _ in 0..200 {
                if state.pending_prepare_polls.load(Ordering::Acquire) == 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(state.pending_prepare_polls.load(Ordering::Acquire), 0);
            handle.shutdown();
        }
    }
}
