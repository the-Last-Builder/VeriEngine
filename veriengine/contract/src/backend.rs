//! Inverted-dependency execution backend contract (`ExecutionBackend`, `SchedulerFactory`)
//! enabling generic pure-CPU `Scheduler<B>` implementations to execute identically across
//! live GPU runtimes and offline pure-CPU simulation without information loss.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use veriengine_pool::{Checkpoint, Lease, MediaSpan, PoolError, StateSpec};
use veriengine_step::Diagnostic;

use crate::scheduler::Scheduler;
use crate::types::{
    Capabilities, FatalEngineError, RequestId, SamplingParams, TenantId, TokenOutput,
};

/// Static model and execution-backend metadata exposed to a [`Scheduler`] from step 0.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendInfo {
    pub capabilities: Capabilities,
    pub state_specs: Vec<StateSpec>,
    pub primary_tpp: Option<usize>,
    pub has_per_seq: bool,
    pub cache_enabled: bool,
    /// Optional single-tenant cache namespace restriction.
    ///
    /// When `Some(tenant)`, only requests whose `tenant_id` matches `tenant` are eligible for
    /// prefix cache hydration and sealing on this backend's namespace. When `None`, all tenants
    /// are cache-eligible whenever `cache_enabled` is `true`.
    pub cache_tenant_id: Option<String>,
    pub max_batch_tokens: usize,
    pub max_batch_seqs: usize,
    /// Configured single-token CUDA Graph shape buckets (e.g., `[1, 2, 4, 8, 16]`).
    pub graph_buckets: Vec<usize>,
    pub eos_token_ids: BTreeSet<u32>,
}

impl BackendInfo {
    /// Returns `true` when `tenant_id` is eligible for prefix cache hydration and sealing.
    #[must_use]
    pub fn is_cache_eligible(&self, tenant_id: &TenantId) -> bool {
        self.cache_enabled
            && self
                .cache_tenant_id
                .as_deref()
                .is_none_or(|allowed| tenant_id.0 == allowed)
    }
}

/// Storage tier where a cached prefix page currently resides (ordered hottest-first).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PageTier {
    HotGpu,
    HostDram,
    LocalNvme,
    Remote,
}

/// Per-page prefix cache residency probe result preserving each page's hottest storage tier.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixProbe {
    pub hit_pages: usize,
    pub hit_tokens: usize,
    pub page_tiers: Vec<PageTier>,
}

/// State-pool capacity snapshot with permanently reserved padding leases and `NULL_SLOT_ID`
/// already excluded from `total_pages` and `total_slots`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendPoolStats {
    pub total_pages: usize,
    pub free_pages: usize,
    pub cached_pages: usize,
    pub total_slots: usize,
    pub free_slots: usize,
    pub quarantined_slots: usize,
}

/// Safe logical view and monotonic token cursor over a backend-owned active state lease.
///
/// Exposes token and page capacity invariants without leaking raw physical page IDs, stream
/// handles, or storage cache internals into scheduler logic.
pub trait StateLease: fmt::Debug {
    /// Logical token count already populated in this sequence.
    fn filled_len(&self) -> usize;

    /// Number of immutable prefix pages shared at the front of this lease.
    fn shared_pages(&self) -> usize;

    /// Number of tokens covered by immutable shared prefix pages.
    fn frozen_tokens(&self) -> usize;

    /// Total physical pages currently mapped by this lease (shared + writable).
    fn capacity_pages(&self) -> usize;

    /// Total logical token capacity currently leased.
    fn capacity_tokens(&self) -> usize;

    /// Returns `true` when this lease belongs to an unpaged per-sequence-only pool.
    fn is_unpaged(&self) -> bool;

    /// Tokens per physical page.
    fn tokens_per_page(&self) -> u32;

    /// Monotonically appends newly computed token IDs after a forward step completes.
    fn advance_filled_tokens(&mut self, tokens: &[u32]) -> Result<(), PoolError>;

    /// Attaches multimodal [`MediaSpan`] descriptors folded into prefix-cache key derivation.
    fn set_media_spans(&mut self, media_spans: &[MediaSpan]) {
        let _ = media_spans;
    }
}

impl StateLease for Lease {
    fn filled_len(&self) -> usize {
        Lease::filled_len(self)
    }

    fn shared_pages(&self) -> usize {
        Lease::shared_pages(self)
    }

    fn frozen_tokens(&self) -> usize {
        Lease::frozen_tokens(self)
    }

    fn capacity_pages(&self) -> usize {
        Lease::capacity_pages(self)
    }

    fn capacity_tokens(&self) -> usize {
        Lease::capacity_tokens(self)
    }

    fn is_unpaged(&self) -> bool {
        Lease::is_unpaged(self)
    }

    fn tokens_per_page(&self) -> u32 {
        Lease::tokens_per_page(self)
    }

    fn advance_filled_tokens(&mut self, tokens: &[u32]) -> Result<(), PoolError> {
        Lease::advance_filled_tokens(self, tokens)
    }

    fn set_media_spans(&mut self, media_spans: &[MediaSpan]) {
        Lease::set_media_spans(self, media_spans);
    }
}

/// Safe logical view over a backend-owned immutable frozen prefix checkpoint.
pub trait StateCheckpoint: Clone + fmt::Debug {
    /// Exact logical token length captured by this checkpoint.
    fn token_len(&self) -> usize;

    /// Number of completely filled frozen pages captured by this checkpoint.
    fn full_pages(&self) -> usize;

    /// Total number of frozen pages pinned by this checkpoint.
    fn total_pages(&self) -> usize;

    /// Returns `true` once every page and optional per-sequence slot in this checkpoint has
    /// retired its write fence and entered the published cache catalog.
    fn is_published(&self) -> bool;

    /// Returns `true` when this checkpoint captures a per-sequence recurrent state slot.
    fn has_slot(&self) -> bool;
}

impl StateCheckpoint for Checkpoint {
    fn token_len(&self) -> usize {
        Checkpoint::token_len(self)
    }

    fn full_pages(&self) -> usize {
        Checkpoint::full_pages(self)
    }

    fn total_pages(&self) -> usize {
        Checkpoint::total_pages(self)
    }

    fn is_published(&self) -> bool {
        Checkpoint::is_published(self)
    }

    fn has_slot(&self) -> bool {
        Checkpoint::has_slot(self)
    }
}

/// Single sequence chunk scheduled for one forward step, borrowing its active lease.
pub struct StepItem<'a, L> {
    pub id: RequestId,
    pub lease: &'a L,
    pub chunk_tokens: &'a [u32],
    pub start_pos: usize,
    pub produces_output: bool,
    pub sampling: SamplingParams,
    pub generated_so_far: usize,
    /// Trailing speculative draft tokens inside `chunk_tokens` (`&[]` for non-speculative steps).
    /// When non-empty (`K = draft_tokens.len()`), `chunk_tokens` ends with `draft_tokens` and has
    /// length `> K`.
    pub draft_tokens: &'a [u32],
    /// Multimodal spans aligned to this sequence's prompt positions (empty for text-only requests).
    pub media_spans: &'a [MediaSpan],
    /// Opaque custom step payloads forwarded to `ModelPackage::plan_step` during ingestion.
    pub custom_inputs: &'a Arc<BTreeMap<String, Vec<u8>>>,
}

/// Execution result of one forward + verification/sampling step.
#[derive(Clone, Debug, PartialEq)]
pub struct StepExecOutput {
    /// Emitted token sequence per scheduled item (empty when `!item.produces_output`; `1..=K+1`
    /// tokens when `item.produces_output` is `true`).
    pub emitted_tokens: Vec<Vec<TokenOutput>>,
    /// Exact accepted prefix length inside `item.chunk_tokens` (`chunk_tokens.len()` when
    /// non-speculative; `chunk_tokens.len() - K + accepted_drafts` for speculative verification).
    pub accepted_chunk_lens: Vec<usize>,
    /// Next-step speculative draft token proposals emitted per scheduled item (empty if none).
    pub next_draft_tokens: Vec<Vec<u32>>,
    /// Measured (GPU) or interpolated (simulation) step duration in microseconds.
    pub step_us: u64,
    /// Dispatched `StepGraph` program name.
    pub program_name: String,
}

/// Pure mechanism backend inverted beneath generic [`Scheduler`] implementations.
///
/// Encapsulates CUDA Graph execution, shape bucketing, async `CopyPlan` dispatch, stream fence
/// tracking, step/request trace recording, and `VeriCache` tier transfers while giving schedulers
/// lossless access to request queues, per-page prefix tier probes, and full state-pool primitives.
pub trait ExecutionBackend {
    /// Exclusive active-sequence state lease type managed by this backend.
    type Lease: StateLease;
    /// Immutable frozen prefix checkpoint type managed by this backend.
    type Checkpoint: StateCheckpoint;

    /// Static model, pool, and bucketing metadata.
    fn info(&self) -> &BackendInfo;

    /// Read-only snapshot of current pool occupancy, free capacity, and cached cold pages.
    fn pool_stats(&self, active_leases: &[&Self::Lease]) -> BackendPoolStats;

    /// Metadata-only local tier probe for the longest contiguous cached prefix of
    /// `prompt_tokens[..max_tokens.min(prompt_tokens.len())]` folding `media_spans`.
    fn probe_prefix(
        &self,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        max_tokens: usize,
    ) -> PrefixProbe;

    /// Advances retired stream fences and asynchronous cache completions.
    fn poll_cache(&mut self) -> Result<(), FatalEngineError>;

    /// Evicts cold unpinned cached pages/slots to reclaim capacity, returning the count freed.
    fn evict_cold(
        &mut self,
        target_pages: usize,
        target_slots: usize,
    ) -> Result<usize, FatalEngineError>;

    /// Allocates a fresh writable lease with capacity for `capacity_tokens` tokens.
    fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Self::Lease, PoolError>;

    /// Hydrates the longest cached prefix up to `max_hydrate_tokens` (folding `media_spans`) into
    /// a writable lease with total capacity `capacity_tokens`, returning `(lease, hydrated_tokens)`.
    fn hydrate_prefix(
        &mut self,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        max_hydrate_tokens: usize,
        capacity_tokens: usize,
    ) -> Result<(Self::Lease, usize), PoolError>;

    /// Extends an existing lease so it holds capacity for at least `new_capacity_tokens` tokens.
    fn grow_lease(
        &mut self,
        lease: &mut Self::Lease,
        new_capacity_tokens: usize,
    ) -> Result<(), PoolError>;

    /// Forks a writable child lease sharing `src`'s prefix up to `prefix_tokens` with capacity
    /// `new_capacity_tokens`.
    fn fork_lease(
        &mut self,
        src: &mut Self::Lease,
        prefix_tokens: usize,
        new_capacity_tokens: usize,
    ) -> Result<Self::Lease, PoolError>;

    /// Seals newly completed full pages on `lease` into the prefix cache, returning sealed count.
    fn seal_full_pages(&mut self, lease: &mut Self::Lease) -> Result<usize, FatalEngineError>;

    /// Captures an immutable checkpoint of `lease` at `token_len` (must match `lease.filled_len()`).
    fn checkpoint_lease(
        &mut self,
        lease: &mut Self::Lease,
        token_len: usize,
    ) -> Result<Self::Checkpoint, PoolError>;

    /// Releases an owned lease back to the backend, optionally sealing completed full pages first
    /// and recording all required compute-stream read fences before drop.
    fn release_lease(
        &mut self,
        lease: Self::Lease,
        seal_before_release: bool,
    ) -> Result<(), FatalEngineError>;

    /// Executes one forward + sampling step across `items` and records any configured step trace.
    fn execute_step(
        &mut self,
        items: &[StepItem<'_, Self::Lease>],
    ) -> Result<StepExecOutput, FatalEngineError>;

    /// Polls for updated raw `params.toml` text at a step boundary (schema owned by each scheduler).
    fn poll_params_toml(&mut self) -> Option<String> {
        None
    }

    /// Saves an ephemeral in-lease `PerSeq` recurrent-state savepoint prior to executing a
    /// speculative verification chunk without touching the persistent prefix-cache catalog.
    ///
    /// Pure-paged backends return `Ok(())` immediately; hybrid backends returning `PoolError::Denied`
    /// allow the scheduler to degrade that sequence to non-speculative (`K = 0`) for this step.
    fn begin_speculative_step(&mut self, lease: &mut Self::Lease) -> Result<(), PoolError> {
        let _ = lease;
        Ok(())
    }

    /// Commits a speculative step where all draft tokens were accepted, discarding the scratch
    /// savepoint with zero device copies.
    fn commit_speculative_step(&mut self, lease: &mut Self::Lease) -> Result<(), FatalEngineError> {
        let _ = lease;
        Ok(())
    }

    /// Restores the saved pre-speculation `PerSeq` recurrent slot via zero-copy swap when one or
    /// more draft tokens were rejected, preserving all `Paged` KV page reservations intact.
    fn rollback_speculative_step(
        &mut self,
        lease: &mut Self::Lease,
    ) -> Result<(), FatalEngineError> {
        let _ = lease;
        Ok(())
    }

    /// Returns `true` when `req_id` is marked for disaggregated P/D handoff export (in which case
    /// schedulers suppress speculative drafting so the exported prompt state stays unrolled).
    fn is_pd_export_active(&self, req_id: RequestId) -> bool {
        let _ = req_id;
        false
    }

    /// Returns `true` while the backend is draining active requests to zero before committing an
    /// online weight refresh or graph hot-swap. Schedulers MUST pause admitting new waiting
    /// requests while this returns `true` so in-flight requests drain without starvation.
    fn is_draining(&self) -> bool {
        false
    }

    /// Returns `true` when the backend has pending asynchronous maintenance work (for example an
    /// in-flight off-thread prepare, a pending drain/commit, or an explicit status refresh) that
    /// requires periodic `poll_cache()` progress even when no requests are active.
    fn has_pending_backend_work(&self) -> bool {
        self.is_draining()
    }
}

/// Lifetime-free generic scheduler factory utilizing GATs to construct any `S<B: ExecutionBackend>`
/// over stack-scoped live GPU backends or pure-CPU simulation backends.
pub trait SchedulerFactory: Send + 'static {
    type Scheduler<B: ExecutionBackend>: Scheduler;

    /// Builds a scheduler instance over `backend`, failing cleanly on invalid startup parameters.
    fn build<B: ExecutionBackend>(self, backend: B) -> Result<Self::Scheduler<B>, Diagnostic>;
}
