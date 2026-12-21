// AUTO-GENERATED ROLE-SCOPED TESTING API HEADER for `veriengine-testing` (`veriengine/testing`) — DO NOT EDIT MANUALLY.
// Role: Policy Simulation, Replay & Weight-Plan Tester (`veriengine_testing::sim`).
// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.
//
// Dev-only pure-CPU facade (`[dev-dependencies]` only). Complements `veriengine/sdk/api/policy.rs`.
// See `veriengine/sdk/api/INDEX.md` for all role headers.

/// Pure-CPU scheduler trace-replay simulation, randomized property testing, anonymized
/// request-trace recording, calibration tables, and safetensors weight-binding verification helpers.
pub mod sim {
    // --- Contracts & Entrypoints ---

    /// Pure-CPU weight source abstraction for reading checkpoint tensor metadata and host slices.
    pub trait HostTensors: Send + Sync {
        /// Returns metadata for tensor `name`, or `WeightArtifact` if absent.
        fn meta(&self, name: &str) -> Result<TensorMeta, Diagnostic>;
        /// Reads exact `dst.len()` bytes starting at `byte_offset` from tensor `name` into host slice `dst`.
        fn read_into_host(&self, name: &str, byte_offset: u64, dst: &mut [u8]) -> Result<(), Diagnostic>;
        /// Cumulative bytes read from disk by this tensor source (`0` for memory-resident sources).
        fn bytes_read_from_disk(&self) -> u64;
    }

    /// Sink receiving anonymized request lifecycle events for offline deterministic policy replay.
    pub trait RequestTraceSink: Send {
        /// Records one anonymized request event (zero raw prompt text).
        fn record_request(&mut self, event: &AnonymizedRequestEvent) -> Result<(), Diagnostic>;
        /// Flushes and finalizes the underlying trace file (idempotent).
        fn finish(&mut self) -> Result<(), Diagnostic>;
    }

    /// Runs the seeded randomized property suite over `make_factory`, verifying zero deadlocks,
    /// zero page/slot leaks, bounded starvation (when configured), and bit-exact determinism,
    /// with automatic minimal counterexample shrinking on any failure.
    pub fn run_scheduler_property_suite<F, M>(make_factory: M, cfg: &PropertySuiteConfig) -> Result<PropertySuiteReport, PropertyFailure> where F: SchedulerFactory, M: Fn() -> Result<F, Diagnostic>;

    /// Replays `events` through any generic [`SchedulerFactory`] over the pure-CPU simulation backend
    /// and standard [`SchedulerDriver`], returning deterministic latency, throughput, cache-hit, and
    /// leak metrics.
    pub fn run_trace_replay<F: SchedulerFactory>(factory: F, events: &[AnonymizedRequestEvent], cfg: &SimRunConfig) -> Result<SimReport, Diagnostic>;

    // --- Core Types & Descriptors ---

    /// Single anonymized request arrival event recorded for deterministic offline policy replay.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct AnonymizedRequestEvent {
        pub request_id: u64,
        pub arrival_us: u64,
        pub tenant_id: String,
        pub prompt_tokens: usize,
        pub output_tokens: usize,
        pub shared_prefix_id: Option<u64>,
        pub shared_prefix_tokens: usize,
        pub turn_end_tokens: Vec<usize>,
        pub abort_after_tokens: Option<usize>,
        pub media_spans: Vec<MediaSpan>,
    }
    impl AnonymizedRequestEvent {
        /// Generates deterministic synthetic token IDs matching `prompt_tokens` and sharing identical
        /// leading tokens across all requests with the same `shared_prefix_id`.
        pub fn synthesize_prompt_tokens(&self, vocab_size: u32) -> Vec<u32>;
    }

    /// Buffered JSONL writer implementing [`RequestTraceSink`] for anonymized request traces.
    // traits: Send, Sync
    pub struct AnonymizedRequestTraceWriter { /* opaque */ }
    impl AnonymizedRequestTraceWriter {
        /// Creates an anonymized request-trace JSONL file at `path`.
        pub fn create(path: impl Into<PathBuf>) -> Result<Self, Diagnostic>;
        /// Creates `request_trace.jsonl` inside `dir`.
        pub fn create_in_dir(dir: &Path) -> Result<Self, Diagnostic>;
        /// Output file path.
        pub fn path(&self) -> &Path;
        /// Total anonymized request rows written.
        pub fn total_rows(&self) -> u64;
        /// Appends one anonymized request event as a JSONL line.
        pub fn record_request(&mut self, event: &AnonymizedRequestEvent) -> Result<(), Diagnostic>;
        /// Flushes buffered lines to disk.
        pub fn flush(&mut self) -> Result<(), Diagnostic>;
        /// Flushes remaining rows, closes the file, and returns total recorded rows.
        pub fn finish(self) -> Result<u64, Diagnostic>;
    }
    impl RequestTraceSink for AnonymizedRequestTraceWriter {}

    /// Single measured bucket row inside a GPU-calibrated [`BenchLatencyTable`].
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BenchLatencyEntry {
        pub program: String,
        pub is_single_token_step: bool,
        pub batch_seqs: usize,
        pub query_tokens: usize,
        pub context_tokens: usize,
        pub p50_us: f64,
    }

    /// GPU-measured step latency lookup table exported by `veriengine bench` and consumed directly by
    /// offline pure-CPU policy replay simulators (zero theoretical cost formulas).
    // traits: Clone, Debug, Default, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BenchLatencyTable {
        pub target_sm: String,
        pub profile_name: String,
        pub entries: Vec<BenchLatencyEntry>,
    }
    impl BenchLatencyTable {
        /// Estimates step latency in microseconds for `(is_single_token_step, batch_seqs, query_tokens,
        /// mean_context_tokens)` by distance-weighted inverse interpolation over measured GPU buckets.
        pub fn estimate_step_us(&self, is_single_token_step: bool, batch_seqs: usize, query_tokens: usize, mean_context_tokens: usize) -> f64;
        /// Parses a [`BenchLatencyTable`] from JSON text.
        pub fn from_json_str(raw: &str, subject: &str) -> Result<Self, Diagnostic>;
    }

    /// One contiguous byte range copy from a named checkpoint tensor into a destination buffer.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct CopySegment {
        pub source_name: String,
        pub src_offset: u64,
        pub dst_offset: usize,
        pub len: usize,
    }

    /// Failure report emitted by [`run_scheduler_property_suite`] with a delta-debugged minimal
    /// counterexample trace.
    // traits: Clone, Debug, Display, Error, Send, Sync
    pub struct PropertyFailure {
        pub seed: u64,
        pub reason: String,
        pub minimal_counterexample: Vec<AnonymizedRequestEvent>,
    }

    /// Configuration for [`run_scheduler_property_suite`].
    // traits: Clone, Debug, Send, Sync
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
        pub fn default_tight_hybrid() -> Self;
    }

    /// Summary emitted by [`run_scheduler_property_suite`] when every seed passes all invariants.
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct PropertySuiteReport {
        pub seeds_passed: usize,
        pub total_completed: usize,
        pub total_rejected: usize,
        pub total_aborted: usize,
        pub worst_wait_steps: u64,
    }

    /// Evaluated descriptor of a bound weight tensor after resolving `WeightBind` + `RankAssignment`.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct ResolvedWeightPlan {
        pub dtype: DType,
        pub shape: Vec<u64>,
        pub total_bytes: usize,
        pub segments: Vec<CopySegment>,
    }

    /// Zero-`mmap` HuggingFace `.safetensors` directory / single-file loader using lock-free POSIX
    /// `pread` (`FileExt::read_exact_at`) across shard file descriptors.
    // traits: Send, Sync
    pub struct SafetensorsDir { /* opaque */ }
    impl SafetensorsDir {
        /// Opens a single `.safetensors` file or a directory containing `model.safetensors`,
        /// `model.safetensors.index.json`, or sorted `*.safetensors` shard files.
        pub fn open(path: impl AsRef<Path>) -> Result<Self, Diagnostic>;
        /// Lists all tensor names discovered across shards in deterministic sorted order.
        pub fn tensor_names(&self) -> Vec<&str>;
        /// Cumulative bytes read from disk via `pread`.
        pub fn bytes_read_from_disk(&self) -> u64;
    }
    impl HostTensors for SafetensorsDir {}

    /// Synchronous deterministic driver pairing a [`Scheduler`] with its single-writer [`RequestLedger`].
    // traits: Send, Sync
    pub struct SchedulerDriver<S: Scheduler> { /* opaque */ }
    impl<S: Scheduler> SchedulerDriver<S> {
        /// Creates a new synchronous driver wrapping `scheduler`.
        pub fn new(scheduler: S) -> Self;
        /// Advertised engine capabilities.
        pub fn capabilities(&self) -> Capabilities;
        /// Submits a request, registers it in the ledger, and returns its shared [`AbortFlag`].
        pub fn submit(&mut self, req: QueuedRequest) -> Result<AbortFlag, LedgerError>;
        /// Executes one logical step and returns the coalesced [`StepOutputs`].
        pub fn step(&mut self) -> Option<StepOutputs>;
        /// Polls backend queues and out-of-band control channels while no requests are live.
        pub fn poll_idle(&mut self) -> Result<(), FatalEngineError>;
        /// Forces a fatal settlement of all live ledger requests plus any `extra_ids` drained
        /// from an intake channel after closing submission.
        pub fn force_fatal(&mut self, err: FatalEngineError, extra_ids: &[RequestId]) -> StepOutputs;
        /// Settles additional in-transit `extra_ids` using the already-recorded fatal error.
        pub fn settle_additional_fatal(&mut self, extra_ids: &[RequestId]) -> Option<StepOutputs>;
        /// Returns the fatal error if the engine terminated abnormally.
        pub fn fatal_error(&self) -> Option<&FatalEngineError>;
        /// Number of currently live (non-terminal) requests in the ledger.
        pub fn live_requests(&self) -> usize;
        /// Borrows the underlying scheduler.
        pub fn scheduler(&self) -> &S;
    }

    /// Handle to a dedicated background scheduler thread.
    // traits: Send
    pub struct SchedulerHandle { /* opaque */ }
    impl SchedulerHandle {
        /// Engine capabilities captured at startup.
        pub fn capabilities(&self) -> &Capabilities;
        /// Returns a cloneable `Send + Sync` [`SubmitHandle`] so producer threads can submit
        /// requests and wake the scheduler concurrently while another thread calls [`Self::recv_step`].
        pub fn submitter(&self) -> SubmitHandle;
        /// Submits a request over the unbounded intake channel and returns its shared [`AbortFlag`].
        pub fn submit(&self, req: QueuedRequest) -> Result<AbortFlag, FatalEngineError>;
        /// Explicitly wakes the background scheduler thread (for example, right after flipping an
        /// [`AbortFlag`] or completing an external asynchronous hydration transfer).
        pub fn wake(&self);
        /// Blocks until the next batched [`StepOutputs`] arrives or the scheduler exits.
        pub fn recv_step(&self) -> Option<StepOutputs>;
        /// Non-blocking poll for the next [`StepOutputs`].
        pub fn try_recv_step(&self) -> Option<StepOutputs>;
        /// Requests shutdown and joins the scheduler thread.
        pub fn shutdown(self);
    }

    /// Configuration for [`SimScheduler`].
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct SimConfig {
        pub capabilities: Capabilities,
        pub max_active_batch: usize,
        pub max_queue_depth: usize,
        pub vocab_size: u32,
        pub stop_token: Option<u32>,
        pub fail_at_step: Option<u64>,
    }

    /// Complete deterministic replay metrics emitted by [`run_trace_replay`].
    // traits: Clone, Debug, Default, PartialEq, Send, Sync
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

    /// Pure-CPU trace-replay simulator configuration consuming GPU-calibrated [`BenchLatencyTable`]
    /// and [`VeriCacheCurve`] measurements.
    // traits: Clone, Debug, Send, Sync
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
        pub cache_tenant_id: Option<String>,
        pub abort_after_tokens: BTreeMap<usize, usize>,
        pub scheduled_params_toml: BTreeMap<u64, String>,
    }
    impl SimRunConfig {
        /// Creates a simulation configuration with sensible batching defaults.
        pub fn new(specs: Vec<StateSpec>, paged_pool_pages: u32, per_seq_slots: u32, max_context_tokens: usize, latency_table: BenchLatencyTable, cache_curve: VeriCacheCurve) -> Self;
    }

    /// Pure-CPU deterministic scheduler emitting reproducible token sequences without a GPU.
    // traits: Send, Sync
    pub struct SimScheduler { /* opaque */ }
    impl SimScheduler {
        /// Creates a new deterministic [`SimScheduler`].
        pub fn new(config: SimConfig) -> Self;
        /// Number of currently active requests (useful for zero-leak assertions after aborts).
        pub fn active_count(&self) -> usize;
    }
    impl Scheduler for SimScheduler {}

    /// Cloneable, thread-safe (`Send + Sync`) submission handle for concurrent frontends.
    // traits: Clone, Send, Sync
    pub struct SubmitHandle { /* opaque */ }
    impl SubmitHandle {
        /// Engine capabilities captured at startup.
        pub fn capabilities(&self) -> &Capabilities;
        /// Submits a request over the unbounded intake channel and returns its shared [`AbortFlag`].
        pub fn submit(&self, req: QueuedRequest) -> Result<AbortFlag, FatalEngineError>;
        /// Explicitly wakes the background scheduler thread (for example, right after flipping an
        /// [`AbortFlag`] or completing an external asynchronous hydration transfer).
        pub fn wake(&self);
        /// Signals the scheduler thread to shut down promptly and settle any remaining live requests.
        pub fn request_shutdown(&self);
    }

    /// Metadata describing one checkpoint tensor inside a [`HostTensors`] store.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct TensorMeta {
        pub dtype: DType,
        pub shape: Vec<u64>,
        pub byte_len: u64,
    }

    /// Measured `VeriCache` tier transfer latency and bandwidth curves used by offline policy
    /// simulation and `fetch-vs-recompute` gating.
    // traits: Clone, Debug, Default, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct VeriCacheCurve {
        pub real_page_bytes: usize,
        pub dram_fetch_fixed_us: f64,
        pub dram_fetch_gbps: f64,
        pub dram_publish_fixed_us: f64,
        pub dram_publish_gbps: f64,
        pub nvme_fetch_fixed_us: f64,
        pub nvme_fetch_gbps: f64,
    }
    impl VeriCacheCurve {
        /// Estimates microseconds to hydrate `pages` from Host DRAM into GPU VRAM.
        pub fn estimate_dram_fetch_us(&self, pages: usize) -> f64;
        /// Estimates microseconds to publish/demote `pages` from GPU VRAM to Host DRAM.
        pub fn estimate_dram_publish_us(&self, pages: usize) -> f64;
        /// Estimates microseconds to hydrate `pages` from Local NVMe into GPU VRAM.
        pub fn estimate_nvme_fetch_us(&self, pages: usize) -> f64;
    }

    /// Parses newline-delimited JSON ([`AnonymizedRequestEvent`] per non-empty line).
    pub fn parse_request_trace_jsonl(raw: &str, subject: &str) -> Result<Vec<AnonymizedRequestEvent>, Diagnostic>;

    /// Resolves a recursive [`WeightBind`] against `tensors` and `ranks` into validated metadata
    /// and exact contiguous byte copy segments, checking expected `dtype` and `expected_bytes`.
    pub fn resolve_weight_bind(buffer_name: &str, bind: &WeightBind, expected_dtype: DType, expected_bytes: u64, tensors: &dyn HostTensors, ranks: &RankAssignment) -> Result<ResolvedWeightPlan, Diagnostic>;
}
