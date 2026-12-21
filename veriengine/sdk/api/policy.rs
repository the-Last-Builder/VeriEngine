// AUTO-GENERATED ROLE-SCOPED PUBLIC API HEADER for `veriengine` (`veriengine/sdk`) — DO NOT EDIT MANUALLY.
// Role: Scheduling & Persistent-Cache Policy Author (`veriengine::policy`).
// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.
//
// Default pure-CPU features (`veriengine` in `[dependencies]`, zero CUDA, zero wall-clock time).
// See `veriengine/sdk/api/INDEX.md` for all role headers and `veriengine/testing/api/sim.rs` for replay/property testing.

/// Pure-CPU Sans-IO scheduling and persistent-cache policy contract (`Scheduler<B: ExecutionBackend>`).
pub mod policy {
    // --- Contracts & Entrypoints ---

    /// Pure mechanism backend inverted beneath generic [`Scheduler`] implementations.
    pub trait ExecutionBackend {
        type Lease: StateLease;
        type Checkpoint: StateCheckpoint;
        /// Static model, pool, and bucketing metadata.
        fn info(&self) -> &BackendInfo;
        /// Read-only snapshot of current pool occupancy, free capacity, and cached cold pages.
        fn pool_stats(&self, active_leases: &[&Self::Lease]) -> BackendPoolStats;
        /// Metadata-only local tier probe for the longest contiguous cached prefix of
        /// `prompt_tokens[..max_tokens.min(prompt_tokens.len())]` folding `media_spans`.
        fn probe_prefix(&self, prompt_tokens: &[u32], media_spans: &[MediaSpan], max_tokens: usize) -> PrefixProbe;
        /// Advances retired stream fences and asynchronous cache completions.
        fn poll_cache(&mut self) -> Result<(), FatalEngineError>;
        /// Evicts cold unpinned cached pages/slots to reclaim capacity, returning the count freed.
        fn evict_cold(&mut self, target_pages: usize, target_slots: usize) -> Result<usize, FatalEngineError>;
        /// Allocates a fresh writable lease with capacity for `capacity_tokens` tokens.
        fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Self::Lease, PoolError>;
        /// Hydrates the longest cached prefix up to `max_hydrate_tokens` (folding `media_spans`) into
        /// a writable lease with total capacity `capacity_tokens`, returning `(lease, hydrated_tokens)`.
        fn hydrate_prefix(&mut self, prompt_tokens: &[u32], media_spans: &[MediaSpan], max_hydrate_tokens: usize, capacity_tokens: usize) -> Result<(Self::Lease, usize), PoolError>;
        /// Extends an existing lease so it holds capacity for at least `new_capacity_tokens` tokens.
        fn grow_lease(&mut self, lease: &mut Self::Lease, new_capacity_tokens: usize) -> Result<(), PoolError>;
        /// Forks a writable child lease sharing `src`'s prefix up to `prefix_tokens` with capacity
        /// `new_capacity_tokens`.
        fn fork_lease(&mut self, src: &mut Self::Lease, prefix_tokens: usize, new_capacity_tokens: usize) -> Result<Self::Lease, PoolError>;
        /// Seals newly completed full pages on `lease` into the prefix cache, returning sealed count.
        fn seal_full_pages(&mut self, lease: &mut Self::Lease) -> Result<usize, FatalEngineError>;
        /// Captures an immutable checkpoint of `lease` at `token_len` (must match `lease.filled_len()`).
        fn checkpoint_lease(&mut self, lease: &mut Self::Lease, token_len: usize) -> Result<Self::Checkpoint, PoolError>;
        /// Releases an owned lease back to the backend, optionally sealing completed full pages first
        /// and recording all required compute-stream read fences before drop.
        fn release_lease(&mut self, lease: Self::Lease, seal_before_release: bool) -> Result<(), FatalEngineError>;
        /// Executes one forward + sampling step across `items` and records any configured step trace.
        fn execute_step(&mut self, items: &[StepItem<'_, Self::Lease>]) -> Result<StepExecOutput, FatalEngineError>;
        /// Polls for updated raw `params.toml` text at a step boundary (schema owned by each scheduler).
        fn poll_params_toml(&mut self) -> Option<String>;
        /// Saves an ephemeral in-lease `PerSeq` recurrent-state savepoint prior to executing a
        /// speculative verification chunk without touching the persistent prefix-cache catalog.
        fn begin_speculative_step(&mut self, lease: &mut Self::Lease) -> Result<(), PoolError>;
        /// Commits a speculative step where all draft tokens were accepted, discarding the scratch
        /// savepoint with zero device copies.
        fn commit_speculative_step(&mut self, lease: &mut Self::Lease) -> Result<(), FatalEngineError>;
        /// Restores the saved pre-speculation `PerSeq` recurrent slot via zero-copy swap when one or
        /// more draft tokens were rejected, preserving all `Paged` KV page reservations intact.
        fn rollback_speculative_step(&mut self, lease: &mut Self::Lease) -> Result<(), FatalEngineError>;
        /// Returns `true` when `req_id` is marked for disaggregated P/D handoff export (in which case
        /// schedulers suppress speculative drafting so the exported prompt state stays unrolled).
        fn is_pd_export_active(&self, req_id: RequestId) -> bool;
        /// Returns `true` while the backend is draining active requests to zero before committing an
        /// online weight refresh or graph hot-swap. Schedulers MUST pause admitting new waiting
        /// requests while this returns `true` so in-flight requests drain without starvation.
        fn is_draining(&self) -> bool;
        /// Returns `true` when the backend has pending asynchronous maintenance work (for example an
        /// in-flight off-thread prepare, a pending drain/commit, or an explicit status refresh) that
        /// requires periodic `poll_cache()` progress even when no requests are active.
        fn has_pending_backend_work(&self) -> bool;
    }

    /// Single token-level scheduler interface exposed to frontends and CLIs (pure host, zero CUDA).
    pub trait Scheduler {
        /// Advertised engine capabilities for upfront request validation.
        fn capabilities(&self) -> Capabilities;
        /// Accepts ownership of a newly submitted request without performing blocking admission.
        fn submit(&mut self, req: QueuedRequest);
        /// Advances the engine by one logical step, recording all lifecycle transitions in `ledger`.
        fn step(&mut self, ledger: &mut RequestLedger) -> Result<(), FatalEngineError>;
        /// Reports current queue depth, active batch size, and cache counters.
        fn metrics(&self) -> SchedulerMetrics;
        /// Returns `true` when the scheduler has queued requests blocked solely on asynchronous
        /// backend work (such as draining GPU stream fences / quarantined state slots) while
        /// `metrics().active == 0`, signaling event-driven loops to re-poll rather than sleep forever.
        fn has_pending_backend_work(&self) -> bool;
        /// Polls asynchronous backend completion queues and out-of-band control channels while the
        /// scheduler has zero live requests (`live_requests() == 0`).
        fn poll_idle(&mut self) -> Result<(), FatalEngineError>;
    }

    /// Lifetime-free generic scheduler factory utilizing GATs to construct any `S<B: ExecutionBackend>`
    /// over stack-scoped live GPU backends or pure-CPU simulation backends.
    pub trait SchedulerFactory: Send + 'static {
        type Scheduler<B: ExecutionBackend>: Scheduler;
        /// Builds a scheduler instance over `backend`, failing cleanly on invalid startup parameters.
        fn build<B: ExecutionBackend>(self, backend: B) -> Result<Self::Scheduler<B>, Diagnostic>;
    }

    /// Safe logical view over a backend-owned immutable frozen prefix checkpoint.
    pub trait StateCheckpoint: Clone + Debug {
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

    /// Safe logical view and monotonic token cursor over a backend-owned active state lease.
    pub trait StateLease: Debug {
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
        fn set_media_spans(&mut self, media_spans: &[MediaSpan]);
    }

    /// Reference continuous-batching [`Scheduler`] generic over any [`ExecutionBackend`].
    // traits: Send, Sync
    pub struct BaselineScheduler<B: ExecutionBackend> { /* opaque */ }
    impl<B: ExecutionBackend> BaselineScheduler<B> {
        /// Constructs a [`BaselineScheduler`] over `backend` with validated `params`.
        pub fn new(backend: B, params: BaselineParams) -> Result<Self, Diagnostic>;
        /// Returns the currently active [`BaselineParams`].
        pub fn params(&self) -> &BaselineParams;
        /// Atomically parses, validates, and replaces active parameters from raw TOML text.
        pub fn reload_params_toml(&mut self, raw: &str) -> Result<(), Diagnostic>;
        /// Returns the most recent hot-reload diagnostic error, if a step-boundary reload failed.
        pub fn last_reload_error(&self) -> Option<&Diagnostic>;
        /// Measured or simulated duration of the previous forward step in microseconds.
        pub fn last_step_us(&self) -> u64;
        /// Borrows the underlying [`ExecutionBackend`].
        pub fn backend(&self) -> &B;
    }
    impl<B: ExecutionBackend> Scheduler for BaselineScheduler<B> {}

    /// [`SchedulerFactory`] constructing a [`BaselineScheduler`] configured with [`BaselineParams`].
    // traits: Clone, Debug, Default, Send, Sync
    pub struct BaselineSchedulerFactory {
        pub params: BaselineParams,
    }
    impl BaselineSchedulerFactory {
        /// Creates a factory with validated [`BaselineParams`].
        pub fn new(params: BaselineParams) -> Result<Self, Diagnostic>;
        /// Creates a factory with default conservative [`BaselineParams`].
        pub fn with_defaults() -> Self;
    }
    impl SchedulerFactory for BaselineSchedulerFactory { type Scheduler<B: ExecutionBackend> = BaselineScheduler<B>; }

    /// Single-writer lifecycle ledger guaranteeing every request follows:
    /// `Submitted -> (Admitted + 0..N tokens + Finished | Cancelled) | Rejected | Cancelled`.
    // traits: Clone, Debug, Default, Send, Sync
    pub struct RequestLedger { /* opaque */ }
    impl RequestLedger {
        /// Creates an empty ledger.
        pub fn new() -> Self;
        /// Number of currently non-terminal requests tracked by the ledger.
        pub fn live_count(&self) -> usize;
        /// Registers a newly submitted request before passing it to the scheduler.
        pub fn register(&mut self, id: RequestId) -> Result<(), LedgerError>;
        /// Transitions a `Submitted` request to `Admitted`.
        pub fn admit(&mut self, id: RequestId) -> Result<(), LedgerError>;
        /// Appends one emitted token to an `Admitted` request in the current step batch.
        pub fn emit_token(&mut self, id: RequestId, token: TokenOutput) -> Result<(), LedgerError>;
        /// Completes an `Admitted` request with `reason` and closes its lifecycle.
        pub fn finish(&mut self, id: RequestId, reason: FinishReason) -> Result<(), LedgerError>;
        /// Directly rejects a `Submitted` (not yet admitted) request with `reason`.
        pub fn reject(&mut self, id: RequestId, reason: RejectReason) -> Result<(), LedgerError>;
        /// Silently cancels a `Submitted` or `Admitted` request after client abort.
        pub fn cancel(&mut self, id: RequestId) -> Result<(), LedgerError>;
        /// Flushes all coalesced per-request updates for `step` into a batched [`StepOutputs`].
        pub fn flush_step(&mut self, step: u64, metrics: SchedulerMetrics) -> StepOutputs;
        /// Deterministically settles every remaining non-terminal request with an engine error so
        /// no client can ever hang if the scheduler thread terminates abnormally.
        pub fn settle_fatal(&mut self, step: u64, fatal: &FatalEngineError, metrics: SchedulerMetrics) -> StepOutputs;
    }

    // --- Core Types & Descriptors ---

    /// Shared atomic cancellation handle flipped by the frontend on client disconnect.
    // traits: Clone, Debug, Default, Send, Sync
    pub struct AbortFlag { /* opaque */ }
    impl AbortFlag {
        /// Creates an initially non-aborted flag.
        pub fn new() -> Self;
        /// Signals cancellation to the scheduler (safe from any thread) and triggers any
        /// attached scheduler wake callback immediately.
        pub fn abort(&self);
        /// Returns `true` if cancellation has been requested.
        pub fn is_aborted(&self) -> bool;
    }

    /// Static model and execution-backend metadata exposed to a [`Scheduler`] from step 0.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct BackendInfo {
        pub capabilities: Capabilities,
        pub state_specs: Vec<StateSpec>,
        pub primary_tpp: Option<usize>,
        pub has_per_seq: bool,
        pub cache_enabled: bool,
        pub cache_tenant_id: Option<String>,
        pub max_batch_tokens: usize,
        pub max_batch_seqs: usize,
        pub graph_buckets: Vec<usize>,
        pub eos_token_ids: BTreeSet<u32>,
    }
    impl BackendInfo {
        /// Returns `true` when `tenant_id` is eligible for prefix cache hydration and sealing.
        pub fn is_cache_eligible(&self, tenant_id: &TenantId) -> bool;
    }

    /// State-pool capacity snapshot with permanently reserved padding leases and `NULL_SLOT_ID`
    /// already excluded from `total_pages` and `total_slots`.
    // traits: Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BackendPoolStats {
        pub total_pages: usize,
        pub free_pages: usize,
        pub cached_pages: usize,
        pub total_slots: usize,
        pub free_slots: usize,
        pub quarantined_slots: usize,
    }

    /// Step-boundary hot-reloadable scheduling and cache tuning parameters for [`BaselineScheduler`].
    // traits: Clone, Debug, Default, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BaselineParams {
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
    }
    impl BaselineParams {
        /// Parses `params.toml` strictly (rejecting unknown fields) and validates all numeric bounds.
        pub fn from_toml_str(raw: &str, subject: &str) -> Result<Self, Diagnostic>;
        /// Validates parameter ranges so invalid hot-reloaded configs are rejected atomically.
        pub fn validate(&self, subject: &str) -> Result<(), Diagnostic>;
    }

    /// Per-page prefix cache residency probe result preserving each page's hottest storage tier.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PrefixProbe {
        pub hit_pages: usize,
        pub hit_tokens: usize,
        pub page_tiers: Vec<PageTier>,
    }

    /// Tokenized inference request submitted across the northbound contract boundary.
    // traits: Clone, Debug, Send, Sync
    pub struct QueuedRequest {
        pub id: RequestId,
        pub tenant_id: TenantId,
        pub prompt_tokens: Vec<u32>,
        pub max_tokens: usize,
        pub history: History,
        pub sampling: SamplingParams,
        pub want_logprobs: bool,
        pub logit_mask: Option<Vec<u8>>,
        pub media_spans: Vec<MediaSpan>,
        pub custom_inputs: Arc<BTreeMap<String, Vec<u8>>>,
        pub abort: AbortFlag,
    }

    /// Coalesced per-step delta for a single touched request.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct RequestUpdate {
        pub id: RequestId,
        pub admitted: bool,
        pub tokens: Vec<TokenOutput>,
        pub terminal: Option<TerminalState>,
    }

    /// Logical scheduler counters exported on every step for routing and graceful shutdown.
    // traits: Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct SchedulerMetrics {
        pub logical_step: u64,
        pub queued: usize,
        pub active: usize,
        pub finished_total: u64,
        pub rejected_total: u64,
        pub aborted_total: u64,
        pub active_pages: usize,
        pub cached_pages: usize,
        pub spec_drafted_tokens: u64,
        pub spec_accepted_tokens: u64,
    }

    /// Execution result of one forward + verification/sampling step.
    // traits: Clone, Debug, PartialEq, Send, Sync
    pub struct StepExecOutput {
        pub emitted_tokens: Vec<Vec<TokenOutput>>,
        pub accepted_chunk_lens: Vec<usize>,
        pub next_draft_tokens: Vec<Vec<u32>>,
        pub step_us: u64,
        pub program_name: String,
    }

    /// Single sequence chunk scheduled for one forward step, borrowing its active lease.
    // traits: Send, Sync
    pub struct StepItem<'a, L> {
        pub id: RequestId,
        pub lease: &'a L,
        pub chunk_tokens: &'a [u32],
        pub start_pos: usize,
        pub produces_output: bool,
        pub sampling: SamplingParams,
        pub generated_so_far: usize,
        pub draft_tokens: &'a [u32],
        pub media_spans: &'a [MediaSpan],
        pub custom_inputs: &'a Arc<BTreeMap<String, Vec<u8>>>,
    }

    /// Batched outputs emitted once per scheduler step toward the frontend demultiplexer.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct StepOutputs {
        pub step: u64,
        pub updates: Vec<RequestUpdate>,
        pub metrics: SchedulerMetrics,
    }

    /// Single emitted token and optional log-probability.
    // traits: Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct TokenOutput {
        pub token_id: u32,
        pub logprob: Option<f32>,
    }

    /// Storage tier where a cached prefix page currently resides (ordered hottest-first).
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum PageTier {
        HotGpu,
        HostDram,
        LocalNvme,
        Remote,
    }

    /// Opaque persistent state specification registered by a model package.
    // traits: Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum StateSpec {
        Paged {
            name: String,
            bytes_per_token: u64,
            tokens_per_page: u32,
        },
        PerSeq {
            name: String,
            bytes_per_seq: u64,
        },
    }
    impl StateSpec {
        /// Returns the declared state identifier.
        pub fn name(&self) -> &str;
        /// Validates that dimensions are non-zero and do not overflow 64-bit byte counts.
        pub fn validate(&self) -> Result<(), PoolError>;
        /// Returns bytes per page for [`StateSpec::Paged`], or `None` for non-paged states.
        pub fn bytes_per_page(&self) -> Result<Option<u64>, PoolError>;
        /// Returns the unit payload byte size (one page for `Paged`, or one slot for `PerSeq`).
        pub fn unit_bytes(&self) -> Result<u64, PoolError>;
    }

    /// Computes aligned full-page token lengths where a `PerSeq` recurrent-state checkpoint should be
    /// captured for a prompt, honoring explicit [`History::Boundary`] turn positions and skipping
    /// positions already covered by `hydrated_tokens`.
    pub fn plan_per_seq_snapshot_targets(history: &History, prompt_len: usize, hydrated_tokens: usize, tokens_per_page: usize) -> BTreeSet<usize>;

    // --- Typed IDs, Constants & Errors ---

    /// Monotonic unique request identifier assigned by the frontend or driver.
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub struct RequestId(pub u64);

    /// Multi-tenant isolation identifier forwarded to state-pool key derivation.
    // traits: Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub struct TenantId(pub String);

    /// Explicit capacity denial reasons returned by allocation primitives.
    // traits: Clone, Copy, Debug, Display, Error, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    #[non_exhaustive]
    pub enum Denied {
        Busy {
            needed_pages: usize,
            free_pages: usize,
            needed_slots: usize,
            free_slots: usize,
            quarantined_slots: usize,
        },
        ExceedsPool {
            requested_pages: usize,
            total_pages: usize,
            needed_slots: usize,
            usable_slots: usize,
        },
    }

    /// Unrecoverable engine error triggering deterministic settlement of all live requests.
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct FatalEngineError {
        pub category: ErrorCategory,
        pub message: String,
    }
    impl FatalEngineError {
        /// Creates a fatal engine error with explicit blame attribution.
        pub fn new(category: ErrorCategory, message: impl Into<String>) -> Self;
    }
    impl From<Diagnostic> for FatalEngineError {}
    impl From<LedgerError> for FatalEngineError {}

    /// Reason an admitted request reached completion.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    #[non_exhaustive]
    pub enum FinishReason {
        Stop,
        Length,
        EngineError(String),
    }

    /// Error raised when a scheduler attempts an out-of-order lifecycle transition on [`RequestLedger`].
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Send, Sync
    pub struct LedgerError {
        pub request_id: RequestId,
        pub expected: &'static str,
        pub actual: &'static str,
        pub detail: String,
    }

    /// Errors surfaced by persistent state pool allocation, lease operations, and key derivation.
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Send, Sync
    #[non_exhaustive]
    pub enum PoolError {
        InvalidConfig {
            detail: String,
        },
        InvalidSpec {
            name: String,
            detail: String,
        },
        InvalidShard {
            detail: String,
        },
        Denied(Denied),
        PoolMismatch {
            expected_pool: u64,
            actual_pool: u64,
        },
        FrozenPosition {
            pos: usize,
            frozen_tokens: usize,
        },
        OutOfBounds {
            pos: usize,
            capacity_tokens: usize,
        },
        InvalidLength {
            detail: String,
        },
        PerSeqTruncationForbidden {
            requested_len: usize,
            exact_len: usize,
        },
        CacheBridge {
            detail: String,
        },
    }
    impl From<Denied> for PoolError {}

    /// Explicit rejection reason returned before admission without blocking HTTP intake.
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    #[non_exhaustive]
    pub enum RejectReason {
        EmptyPrompt,
        ContextLength {
            requested_tokens: usize,
            max_context_tokens: usize,
        },
        QueueFull,
        UnsupportedSampling,
        InvalidSamplingParams {
            detail: String,
        },
        UnsupportedLogprobs,
        UnsupportedLogitMask,
        InvalidBoundary {
            boundary: usize,
            prompt_tokens: usize,
        },
        UnsupportedModality {
            modality: MediaModality,
        },
        InvalidMediaSpan {
            detail: String,
        },
    }

    /// Terminal disposition for a request inside a [`RequestUpdate`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    #[non_exhaustive]
    pub enum TerminalState {
        Finished(FinishReason),
        Rejected(RejectReason),
        Aborted,
    }
}
