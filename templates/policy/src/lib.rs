#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unreachable,
        clippy::fn_params_excessive_bools,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

//! Pure-CPU, zero-CUDA Sans-IO scheduling and `VeriCache` coordination template.
//!
//! [`StarterScheduler<B>`] owns the full request queue, active sequence map, prefix-hit scoring,
//! state-pool lease lifecycle, and its own hot-reloadable [`StarterParams`] schema directly over
//! [`veriengine::policy::ExecutionBackend`]. The exact same implementation executes identically in
//! live GPU serving (`veriengine::serve::run_serve_cli_with_scheduler`) and in pure-CPU calibrated
//! simulation (`veriengine_testing::sim`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use veriengine::model::Capabilities;
use veriengine::policy::{
    BackendPoolStats, Denied, ExecutionBackend, FatalEngineError, FinishReason, LedgerError,
    PageTier, PoolError, PrefixProbe, QueuedRequest, RejectReason, RequestId, RequestLedger,
    Scheduler, SchedulerFactory, SchedulerMetrics, StateLease, StepItem,
    plan_per_seq_snapshot_targets,
};
use veriengine::{Diagnostic, ErrorCategory};

/// Embedded starter `params.toml` loaded by [`StarterSchedulerFactory::default_starter`].
pub const STARTER_PARAMS_TOML: &str = include_str!("params.toml");

/// Custom step-boundary hot-reloadable configuration owned exclusively by [`StarterScheduler`].
///
/// Policy authors may freely add, rename, or restructure fields here without modifying shared
/// core crates; `ExecutionBackend::poll_params_toml` delivers raw TOML text directly to the
/// scheduler at step boundaries.
#[must_use]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StarterParams {
    pub max_batch_tokens: usize,
    pub max_batch_seqs: usize,
    pub max_prompt_chunk_tokens: usize,
    pub max_queue_depth: usize,
    pub prioritize_generating: bool,
    pub min_prefix_cache_tokens: usize,
    pub fetch_vs_recompute_ratio: f64,
    pub max_waiting_steps_before_boost: u64,
    pub per_tenant_max_active: usize,
    pub evict_batch_pages: usize,
    /// When `true`, prioritize non-boosted waiting requests with longer cached prefix hits
    /// (LPM admission ordering) while always letting aged requests bypass starvation.
    pub prefer_prefix_hit_admission: bool,
}

impl StarterParams {
    /// Parses `params.toml` strictly (rejecting unknown fields) and validates numeric bounds.
    pub fn from_toml_str(raw: &str, subject: &str) -> Result<Self, Diagnostic> {
        let params: Self = toml::from_str(raw).map_err(|err| {
            Diagnostic::verify(
                subject,
                "valid StarterParams TOML",
                err.to_string(),
                "failed to parse starter policy params.toml",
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

/// [`SchedulerFactory`] constructing [`StarterScheduler<B>`] for both live GPU serving and
/// pure-CPU simulation.
#[must_use]
#[derive(Clone, Debug)]
pub struct StarterSchedulerFactory {
    pub params: StarterParams,
}

impl StarterSchedulerFactory {
    /// Creates a factory from validated [`StarterParams`].
    pub fn new(params: StarterParams) -> Result<Self, Diagnostic> {
        params.validate("starter_scheduler.params")?;
        Ok(Self { params })
    }

    /// Parses raw `params.toml` text into a validated factory.
    pub fn from_toml_str(raw: &str) -> Result<Self, Diagnostic> {
        let params = StarterParams::from_toml_str(raw, "starter_scheduler.params")?;
        Ok(Self { params })
    }

    /// Loads the embedded starter `src/params.toml`.
    pub fn default_starter() -> Result<Self, Diagnostic> {
        Self::from_toml_str(STARTER_PARAMS_TOML)
    }
}

impl SchedulerFactory for StarterSchedulerFactory {
    type Scheduler<B: ExecutionBackend> = StarterScheduler<B>;

    fn build<B: ExecutionBackend>(self, backend: B) -> Result<Self::Scheduler<B>, Diagnostic> {
        StarterScheduler::new(backend, self.params)
    }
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

struct ActiveSeq<L> {
    req: QueuedRequest,
    lease: L,
    phase: SeqPhase,
    generated: usize,
    filled_len: usize,
    cache_eligible: bool,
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

/// Editable starter scheduler implementing chunked prompt ingestion, generating-first batching,
/// LPM prefix-hit admission ordering, anti-starvation aging, per-tenant fair caps, `PerSeq`
/// turn-boundary checkpointing, and step-boundary hot-reloadable [`StarterParams`].
#[must_use]
pub struct StarterScheduler<B: ExecutionBackend> {
    backend: B,
    params: StarterParams,
    intake: VecDeque<QueuedRequest>,
    waiting: VecDeque<WaitingEntry>,
    active: BTreeMap<RequestId, ActiveSeq<B::Lease>>,
    metrics: SchedulerMetrics,
    last_reload_error: Option<Diagnostic>,
}

impl<B: ExecutionBackend> StarterScheduler<B> {
    /// Constructs a [`StarterScheduler`] over `backend`, immediately loading any initial
    /// `params.toml` provided by `backend.poll_params_toml()`.
    pub fn new(mut backend: B, params: StarterParams) -> Result<Self, Diagnostic> {
        params.validate("starter_scheduler.params")?;
        let active_params = match backend.poll_params_toml() {
            Some(raw) => StarterParams::from_toml_str(&raw, "starter_scheduler.initial_params")?,
            None => params,
        };
        Ok(Self {
            backend,
            params: active_params,
            intake: VecDeque::new(),
            waiting: VecDeque::new(),
            active: BTreeMap::new(),
            metrics: SchedulerMetrics::default(),
            last_reload_error: None,
        })
    }

    /// Returns the active [`StarterParams`].
    pub fn params(&self) -> &StarterParams {
        &self.params
    }

    /// Atomically replaces active parameters from raw TOML text, preserving previous valid
    /// parameters on any parse or validation error.
    pub fn reload_params_toml(&mut self, raw: &str) -> Result<(), Diagnostic> {
        let parsed = StarterParams::from_toml_str(raw, "starter_scheduler.reload_params")?;
        self.params = parsed;
        self.last_reload_error = None;
        Ok(())
    }

    /// Returns the most recent hot-reload failure diagnostic, if any.
    pub fn last_reload_error(&self) -> Option<&Diagnostic> {
        self.last_reload_error.as_ref()
    }

    fn current_pool_stats(&self) -> BackendPoolStats {
        let refs: Vec<&B::Lease> = self.active.values().map(|s| &s.lease).collect();
        self.backend.pool_stats(&refs)
    }

    fn refresh_metrics(&mut self) {
        let stats = self.current_pool_stats();
        let active_pages: usize = self.active.values().map(|s| s.lease.capacity_pages()).sum();
        self.metrics.queued = self.waiting.len();
        self.metrics.active = self.active.len();
        self.metrics.active_pages = active_pages;
        self.metrics.cached_pages = stats.cached_pages;
    }

    fn remove_waiting_by_id(&mut self, id: RequestId) -> Option<WaitingEntry> {
        let pos = self.waiting.iter().position(|e| e.req.id == id)?;
        self.waiting.remove(pos)
    }

    fn should_hydrate(&self, probe: &PrefixProbe) -> bool {
        if probe.hit_pages == 0 || probe.hit_tokens == 0 {
            return false;
        }
        let all_hot_gpu =
            !probe.page_tiers.is_empty() && probe.page_tiers.iter().all(|&t| t == PageTier::HotGpu);
        if !all_hot_gpu {
            let has_slow_tier = probe
                .page_tiers
                .iter()
                .any(|&t| matches!(t, PageTier::LocalNvme | PageTier::Remote));
            let threshold = if has_slow_tier {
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
        mut initial_probe: Option<PrefixProbe>,
    ) -> Result<(B::Lease, usize), PoolError> {
        const MAX_ATTEMPTS: usize = 3;
        let max_hydrate = req.prompt_tokens.len().saturating_sub(1);
        let can_probe = cache_eligible && max_hydrate > 0;
        let info = self.backend.info().clone();
        let tpp = info.primary_tpp.unwrap_or(1).max(1);

        for attempt in 0..MAX_ATTEMPTS {
            // Reuse the fresh pre-eviction probe on attempt 0 if already computed during LPM
            // ordering; ALWAYS re-probe fresh after any eviction (`attempt > 0`).
            let try_hydrate = can_probe && {
                let probe = match initial_probe.take() {
                    Some(p) if attempt == 0 => p,
                    _ => {
                        self.backend
                            .probe_prefix(&req.prompt_tokens, &req.media_spans, max_hydrate)
                    }
                };
                self.should_hydrate(&probe)
            };
            let res = if try_hydrate {
                self.backend.hydrate_prefix(
                    &req.prompt_tokens,
                    &req.media_spans,
                    max_hydrate,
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
                Ok(pair) => return Ok(pair),
                Err(
                    err @ PoolError::Denied(Denied::Busy {
                        needed_pages,
                        free_pages,
                        needed_slots,
                        free_slots,
                        quarantined_slots,
                    }),
                ) if attempt + 1 < MAX_ATTEMPTS => {
                    let stats = self.current_pool_stats();
                    let cold_slots = if info.has_per_seq {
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
                        return Err(err);
                    }

                    let deficit_pages = needed_pages.saturating_sub(free_pages);
                    let deficit_slots = needed_slots.saturating_sub(free_slots);
                    let (mut evict_pages, mut evict_slots) = if try_hydrate && attempt == 0 {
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

                    self.backend
                        .poll_cache()
                        .map_err(|e| PoolError::CacheBridge {
                            detail: e.to_string(),
                        })?;
                    if evict_pages > 0 || evict_slots > 0 {
                        let _ = self
                            .backend
                            .evict_cold(evict_pages, evict_slots)
                            .map_err(|e| PoolError::CacheBridge {
                                detail: e.to_string(),
                            })?;
                        self.backend
                            .poll_cache()
                            .map_err(|e| PoolError::CacheBridge {
                                detail: e.to_string(),
                            })?;
                    }
                }
                Err(err @ PoolError::Denied(Denied::Busy { .. }))
                    if try_hydrate && self.active.is_empty() =>
                {
                    let stats = self.current_pool_stats();
                    let cold_pages = if stats.total_pages == 0 {
                        0
                    } else {
                        total_tokens.div_ceil(tpp).saturating_sub(stats.free_pages)
                    };
                    let cold_slots = if info.has_per_seq {
                        1usize.saturating_sub(stats.free_slots)
                    } else {
                        0
                    };
                    self.backend
                        .poll_cache()
                        .map_err(|e| PoolError::CacheBridge {
                            detail: e.to_string(),
                        })?;
                    if cold_pages > 0 || cold_slots > 0 {
                        let _ = self
                            .backend
                            .evict_cold(
                                if cold_pages > 0 {
                                    cold_pages.max(self.params.evict_batch_pages)
                                } else {
                                    0
                                },
                                cold_slots,
                            )
                            .map_err(|e| PoolError::CacheBridge {
                                detail: e.to_string(),
                            })?;
                        self.backend
                            .poll_cache()
                            .map_err(|e| PoolError::CacheBridge {
                                detail: e.to_string(),
                            })?;
                    }
                    return match self.backend.lease_cold(total_tokens) {
                        Ok(mut lease) => {
                            if !req.media_spans.is_empty() {
                                lease.set_media_spans(&req.media_spans);
                            }
                            Ok((lease, 0))
                        }
                        Err(_) => Err(err),
                    };
                }
                Err(err) => return Err(err),
            }
        }
        self.backend.lease_cold(total_tokens).map(|mut l| {
            if !req.media_spans.is_empty() {
                l.set_media_spans(&req.media_spans);
            }
            (l, 0)
        })
    }

    fn admit_waiting(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError> {
        let info = self.backend.info().clone();
        let effective_max_seqs = self.params.max_batch_seqs.min(info.max_batch_seqs).max(1);
        let tpp = info.primary_tpp.unwrap_or(1).max(1);
        let boost_age = self.params.max_waiting_steps_before_boost;
        let step = self.metrics.logical_step;

        if self.current_pool_stats().quarantined_slots > 0 || !self.waiting.is_empty() {
            self.backend.poll_cache()?;
        }

        // Order waiting candidates: aged requests first strictly oldest-first (anti-starvation so
        // younger prefix-hit requests can never overtake an older boosted request), then optional
        // LPM prefix-hit descending order for non-boosted requests, then FIFO `(enqueued_step, id)`.
        let mut candidates: Vec<(RequestId, bool, usize, u64, Option<PrefixProbe>)> = self
            .waiting
            .iter()
            .map(|e| {
                let age = step.saturating_sub(e.enqueued_step);
                let boosted = boost_age > 0 && age >= boost_age;
                let probe = if self.params.prefer_prefix_hit_admission
                    && info.is_cache_eligible(&e.req.tenant_id)
                {
                    let max_h = e.req.prompt_tokens.len().saturating_sub(1);
                    (max_h > 0).then(|| {
                        self.backend
                            .probe_prefix(&e.req.prompt_tokens, &e.req.media_spans, max_h)
                    })
                } else {
                    None
                };
                let hit_sort_key = if boosted {
                    0
                } else {
                    probe.as_ref().map_or(0, |p| p.hit_tokens)
                };
                (e.req.id, boosted, hit_sort_key, e.enqueued_step, probe)
            })
            .collect();
        candidates.sort_by_key(|&(id, boosted, hit_sort_key, enq, _)| {
            (!boosted, std::cmp::Reverse(hit_sort_key), enq, id)
        });

        let mut active_per_tenant: BTreeMap<String, usize> = BTreeMap::new();
        for seq in self.active.values() {
            *active_per_tenant
                .entry(seq.req.tenant_id.0.clone())
                .or_insert(0) += 1;
        }

        let mut cache_mutated = false;
        for (req_id, boosted, _, _, cached_probe) in candidates {
            let Some(entry) = self.remove_waiting_by_id(req_id) else {
                continue;
            };
            if entry.req.abort.is_aborted() {
                ledger.cancel(req_id).map_err(fatal_ledger)?;
                self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
                continue;
            }
            if entry.req.max_tokens == 0 {
                ledger.admit(req_id).map_err(fatal_ledger)?;
                ledger
                    .finish(req_id, FinishReason::Length)
                    .map_err(fatal_ledger)?;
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
            let slots_needed = usize::from(info.has_per_seq);

            if total_tokens > info.capabilities.max_context_tokens
                || (stats.total_pages > 0 && pages_needed > stats.total_pages)
                || (info.has_per_seq && slots_needed > stats.total_slots)
            {
                ledger
                    .reject(
                        req_id,
                        RejectReason::ContextLength {
                            requested_tokens: total_tokens,
                            max_context_tokens: info.capabilities.max_context_tokens,
                        },
                    )
                    .map_err(fatal_ledger)?;
                self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                continue;
            }

            if self.active.len() >= effective_max_seqs {
                self.waiting.push_front(entry);
                break;
            }

            if self.params.per_tenant_max_active > 0 && !boosted {
                let t_active = active_per_tenant
                    .get(&entry.req.tenant_id.0)
                    .copied()
                    .unwrap_or(0);
                if t_active >= self.params.per_tenant_max_active {
                    self.waiting.push_back(entry);
                    continue;
                }
            }

            let cache_eligible = info.is_cache_eligible(&entry.req.tenant_id);
            let initial_probe = if cache_mutated { None } else { cached_probe };
            let stats_before_alloc = stats;
            match self.allocate_for_request(&entry.req, total_tokens, cache_eligible, initial_probe)
            {
                Ok((lease, hydrated_tokens)) => {
                    if self.current_pool_stats().cached_pages != stats_before_alloc.cached_pages {
                        cache_mutated = true;
                    }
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
                        && info.has_per_seq
                        && let Some(primary_tpp) = info.primary_tpp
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
                    ledger.admit(req_id).map_err(fatal_ledger)?;
                    *active_per_tenant
                        .entry(entry.req.tenant_id.0.clone())
                        .or_insert(0) += 1;
                    self.active.insert(
                        req_id,
                        ActiveSeq {
                            req: entry.req,
                            lease,
                            phase: SeqPhase::Ingesting {
                                cursor: hydrated_tokens,
                            },
                            generated: 0,
                            filled_len: hydrated_tokens,
                            cache_eligible,
                            per_seq_snapshot_targets,
                        },
                    );
                }
                Err(PoolError::Denied(Denied::ExceedsPool { .. })) => {
                    ledger
                        .reject(
                            req_id,
                            RejectReason::ContextLength {
                                requested_tokens: total_tokens,
                                max_context_tokens: info.capabilities.max_context_tokens,
                            },
                        )
                        .map_err(fatal_ledger)?;
                    self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                }
                Err(PoolError::Denied(Denied::Busy {
                    quarantined_slots, ..
                })) => {
                    let post_stats = self.current_pool_stats();
                    if self.active.is_empty()
                        && quarantined_slots == 0
                        && post_stats.quarantined_slots == 0
                    {
                        ledger
                            .reject(
                                req_id,
                                RejectReason::ContextLength {
                                    requested_tokens: total_tokens,
                                    max_context_tokens: info.capabilities.max_context_tokens,
                                },
                            )
                            .map_err(fatal_ledger)?;
                        self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                    } else {
                        self.waiting.push_front(entry);
                        break;
                    }
                }
                Err(err) => {
                    return Err(FatalEngineError::new(
                        ErrorCategory::CudaDriver,
                        format!("state pool admission failed: {err}"),
                    ));
                }
            }
        }
        Ok(())
    }

    fn plan_batch(&self) -> Vec<ScheduledPlan> {
        let info = self.backend.info();
        let max_tokens = self
            .params
            .max_batch_tokens
            .min(info.max_batch_tokens)
            .max(1);
        let chunk_cap = self.params.max_prompt_chunk_tokens.min(max_tokens).max(1);

        let mut gen_ids = Vec::new();
        let mut ing_ids = Vec::new();
        for (&id, seq) in &self.active {
            match seq.phase {
                SeqPhase::Generating { .. } => gen_ids.push(id),
                SeqPhase::Ingesting { .. } => ing_ids.push(id),
            }
        }

        let mut rem = max_tokens;
        let mut plan = Vec::with_capacity(self.active.len());

        let pack_gen = |ids: &[RequestId], rem: &mut usize, out: &mut Vec<ScheduledPlan>| {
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

        let pack_ing = |ids: &[RequestId], rem: &mut usize, out: &mut Vec<ScheduledPlan>| {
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
            pack_gen(&gen_ids, &mut rem, &mut plan);
            pack_ing(&ing_ids, &mut rem, &mut plan);
        } else {
            pack_ing(&ing_ids, &mut rem, &mut plan);
            pack_gen(&gen_ids, &mut rem, &mut plan);
        }
        plan
    }
}

impl<B: ExecutionBackend> Drop for StarterScheduler<B> {
    fn drop(&mut self) {
        let remaining: Vec<ActiveSeq<B::Lease>> =
            std::mem::take(&mut self.active).into_values().collect();
        for seq in remaining {
            let _ = self.backend.release_lease(seq.lease, false);
        }
    }
}

impl<B: ExecutionBackend> Scheduler for StarterScheduler<B> {
    fn capabilities(&self) -> Capabilities {
        self.backend.info().capabilities.clone()
    }

    fn submit(&mut self, req: QueuedRequest) {
        self.intake.push_back(req);
    }

    fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError> {
        self.metrics.logical_step = self.metrics.logical_step.saturating_add(1);
        self.backend.poll_cache()?;

        // 0. Step-boundary atomic hot reload of custom `StarterParams`.
        if let Some(raw_toml) = self.backend.poll_params_toml()
            && let Err(err) = self.reload_params_toml(&raw_toml)
        {
            self.last_reload_error = Some(err);
        }

        // 1. Retire aborted active sequences immediately.
        let aborted_active: Vec<RequestId> = self
            .active
            .iter()
            .filter_map(|(&id, seq)| seq.req.abort.is_aborted().then_some(id))
            .collect();
        for id in aborted_active {
            if let Some(seq) = self.active.remove(&id) {
                self.backend.release_lease(seq.lease, false)?;
                ledger.cancel(id).map_err(fatal_ledger)?;
                self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
            }
        }

        // 2. Evict aborted waiting requests before checking queue depth.
        let waiting_len = self.waiting.len();
        for _ in 0..waiting_len {
            if let Some(entry) = self.waiting.pop_front() {
                if entry.req.abort.is_aborted() {
                    ledger.cancel(entry.req.id).map_err(fatal_ledger)?;
                    self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
                } else {
                    self.waiting.push_back(entry);
                }
            }
        }

        // 3. Drain intake and validate capabilities and queue bounds.
        let caps = self.backend.info().capabilities.clone();
        let max_q = self.params.max_queue_depth.max(1);
        while let Some(req) = self.intake.pop_front() {
            if req.abort.is_aborted() {
                ledger.cancel(req.id).map_err(fatal_ledger)?;
                self.metrics.aborted_total = self.metrics.aborted_total.saturating_add(1);
                continue;
            }
            if let Err(reason) = caps.validate_request(&req) {
                ledger.reject(req.id, reason).map_err(fatal_ledger)?;
                self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                continue;
            }
            if self.waiting.len() >= max_q {
                ledger
                    .reject(req.id, RejectReason::QueueFull)
                    .map_err(fatal_ledger)?;
                self.metrics.rejected_total = self.metrics.rejected_total.saturating_add(1);
                continue;
            }
            self.waiting.push_back(WaitingEntry {
                req,
                enqueued_step: self.metrics.logical_step,
            });
        }

        // 4. Admit eligible waiting requests (paused while backend drains) and build one batch.
        if !self.backend.is_draining() {
            self.admit_waiting(ledger)?;
        }
        if self.active.is_empty() {
            self.refresh_metrics();
            return Ok(());
        }

        let mut plan = self.plan_batch();
        if plan.is_empty() {
            self.refresh_metrics();
            return Ok(());
        }

        let has_per_seq = self.backend.info().has_per_seq;
        if has_per_seq {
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

        // 5. Advance leases (or rollback hybrid PerSeq savepoints), seal pages, emit tokens.
        let primary_tpp = self.backend.info().primary_tpp.unwrap_or(0);
        let eos_ids = self.backend.info().eos_token_ids.clone();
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
            if p.draft_k > 0 {
                let accepted_drafts = accepted_len.saturating_sub(base_len);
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
                    format!("execute_step omitted emitted tokens for {}", p.id),
                ));
            }
            if !p.is_generating && !seq.req.custom_inputs.is_empty() {
                seq.req.custom_inputs = Arc::default();
            }

            let mut finish_reason: Option<FinishReason> = None;
            let mut last_emitted_id = emitted[0].token_id;
            for tok_out in emitted {
                ledger.emit_token(p.id, tok_out).map_err(fatal_ledger)?;
                seq.generated = seq.generated.saturating_add(1);
                last_emitted_id = tok_out.token_id;
                if eos_ids.contains(&tok_out.token_id) {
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
                ledger.finish(p.id, reason).map_err(fatal_ledger)?;
                self.metrics.finished_total = self.metrics.finished_total.saturating_add(1);
                finished_ids.push(p.id);
                continue;
            }

            if p.speculative_savepoint && !all_accepted {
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

        // 6. Capture scheduled PerSeq boundary checkpoints (best-effort with eviction retry).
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
                    if let Some(seq_retry) = self.active.get_mut(&id)
                        && let Ok(ckpt) = self
                            .backend
                            .checkpoint_lease(&mut seq_retry.lease, target_len)
                    {
                        drop(ckpt);
                    }
                }
                Err(_) => {}
            }
        }

        // 7. Release finished leases (sealing completed full pages when cache-eligible).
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

fn fatal_ledger(err: LedgerError) -> FatalEngineError {
    FatalEngineError::new(ErrorCategory::CallerApi, err.to_string())
}
