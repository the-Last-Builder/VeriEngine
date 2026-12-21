// AUTO-GENERATED ROLE-SCOPED TESTING API HEADER for `veriengine-testing` (`veriengine/testing`) — DO NOT EDIT MANUALLY.
// Role: GPU Integration, Whitebox CUDA & HTTP/SSE Serve Tester (`veriengine_testing::{gpu, whitebox, serve}`).
// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.
//
// Dev-only opt-in facade (`[dev-dependencies]` only; `feature = "gpu"` and `feature = "serve"`).
// See `veriengine/sdk/api/INDEX.md` for all role headers.

/// GPU end-to-end runners, scheduler harness, isolated op sandboxing, and VeriCache cascade
/// helpers (`feature = "gpu"`).
#[cfg(feature = "gpu")]
pub mod gpu {
    // --- Contracts & Entrypoints ---

    /// Model-agnostic GPU execution runtime owning the loaded CUDA [`Engine`], pure-CPU [`Pool`],
    /// indexed [`StateRuntimeLayout`], and hot-path handle caches.
    // traits: Send
    pub struct GpuModelRunner<'a> { /* opaque */ }
    impl<'a> GpuModelRunner<'a> {
        /// Loads `verified_override` (or the model package's default reference graph) onto CUDA
        /// device `bundle.device_ordinal`, projects buffer/state roles purely from `StepGraph`,
        /// allocates permanent VMM state pools, and streams bound weights via `SafetensorsDir`.
        pub fn load(bundle: &'a ModelRuntimeBundle, verified_override: Option<VerifiedStepGraph>, eager_mode: bool) -> Result<Self, Diagnostic>;
        /// Loads `verified_override` (or the model package's default reference graph) onto CUDA
        /// device `bundle.device_ordinal` with explicit `eager_mode` and `batch_invariant` controls.
        pub fn load_with_opts(bundle: &'a ModelRuntimeBundle, verified_override: Option<VerifiedStepGraph>, eager_mode: bool, batch_invariant: bool) -> Result<Self, Diagnostic>;
        /// Borrows the runtime bundle configuration.
        pub fn bundle(&self) -> &'a ModelRuntimeBundle;
        /// Borrows the underlying CUDA [`Engine`].
        pub fn cuda_engine(&self) -> &Engine;
        /// Mutably borrows the underlying CUDA [`Engine`].
        pub fn cuda_engine_mut(&mut self) -> &mut Engine;
        /// Borrows the pure-CPU [`Pool`] backing this runner.
        pub fn pool(&self) -> &Pool;
        /// Borrows the pre-indexed [`StateRuntimeLayout`].
        pub fn state_layout(&self) -> &StateRuntimeLayout;
        /// Canonical SHA-256 digest of the active `StepGraph` JSON manifest.
        pub fn manifest_sha256(&self) -> &str;
        /// Name of the `Step` program dispatched on the most recent execution call.
        pub fn last_program_name(&self) -> &str;
        /// Returns `true` when at least one `Step` program in the active graph writes an
        /// `OutputRole::SampledTokens` (`u32`/`i32`) buffer, enabling compact 4-byte-per-sequence
        /// greedy token readback instead of full logits D2H copies on those programs.
        pub fn supports_in_graph_sampled_tokens(&self) -> bool;
        /// Runs a single prompt through chunked prompt ingestion + autoregressive generation
        /// (without persistent `VeriCache`), returning the generated tokens and step-0 raw logits.
        pub fn run_single_turn(&mut self, prompt: &[u32], max_output_tokens: usize, sampling: &SamplingParams) -> Result<RunTurnOutput, Diagnostic>;
        /// Ingests `prompt[start_pos..]` in chunks up to `bundle.max_batch_tokens`, returning the
        /// logits produced for the final prompt token.
        pub fn ingest_prompt_chunks(&mut self, lease: &mut Lease, prompt: &[u32], start_pos: usize) -> Result<Vec<f32>, Diagnostic>;
        /// Builds a single-sequence [`StepBatch`] for `chunk` starting at `start_pos`.
        pub fn build_single_prompt_batch(&self, lease: &Lease, chunk: &[u32], start_pos: usize) -> StepBatch;
        /// Builds a multi-sequence [`StepBatch`] packing `(chunk, start_pos)` slices across `leases`.
        pub fn build_multi_prompt_batch(&self, leases: &[&Lease], chunks: &[(&[u32], usize)]) -> StepBatch;
        /// Builds a single-token-per-sequence [`StepBatch`] for autoregressive step execution.
        pub fn build_single_token_batch(&self, leases: &[&Lease], tokens: &[u32], positions: &[u32]) -> StepBatch;
        /// Executes `batch` using cached flat handles and reusable host scratch buffers, returning
        /// per-sequence logits slices borrowed directly from the internal scratch buffer (zero
        /// per-step heap allocations for logits on steady-state generation).
        pub fn exec_batch_logits_slices(&mut self, batch: &StepBatch) -> Result<Vec<&[f32]>, Diagnostic>;
        /// Executes `batch` and reads compact `u32` token IDs from `OutputRole::SampledTokens`
        /// without transferring full vocabulary logits over PCIe.
        pub fn exec_batch_sampled_tokens(&mut self, batch: &StepBatch) -> Result<Vec<u32>, Diagnostic>;
        /// Executes `batch` once and returns greedy argmax token IDs for every sequence, reading
        /// compact `OutputRole::SampledTokens` whenever the dispatched `Step` program writes it and
        /// falling back seamlessly to `OutputRole::Logits` argmax on heterogeneous programs that only
        /// write logits (for example, chunked prompt ingestion).
        pub fn exec_batch_greedy_tokens(&mut self, batch: &StepBatch) -> Result<Vec<u32>, Diagnostic>;
        /// Executes `batch` with optional uniform-query CUDA Graph shape bucketing and returns greedy
        /// token IDs truncated to real sequences (using in-graph `OutputRole::SampledTokens` when
        /// written by the dispatched `Step` program, otherwise falling back to logits argmax).
        pub fn exec_batch_greedy_tokens_bucketed(&mut self, batch: &StepBatch, pad_lease: Option<&Lease>, bucketing: &ShapeBucketingConfig) -> Result<Vec<u32>, Diagnostic>;
        /// Executes `batch` with optional uniform-query CUDA Graph shape bucketing and reads compact
        /// `OutputRole::SampledTokens` outputs truncated to real sequences.
        pub fn exec_batch_sampled_tokens_bucketed(&mut self, batch: &StepBatch, pad_lease: Option<&Lease>, bucketing: &ShapeBucketingConfig) -> Result<Vec<u32>, Diagnostic>;
        /// Executes `batch` with optional uniform-query CUDA Graph shape bucketing.
        pub fn exec_batch_logits_slices_bucketed(&mut self, batch: &StepBatch, pad_lease: Option<&Lease>, bucketing: &ShapeBucketingConfig) -> Result<Vec<&[f32]>, Diagnostic>;
        /// Executes `batch` and returns owned `Vec<f32>` logits rows for each sequence.
        pub fn exec_batch_logits(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, Diagnostic>;
        /// Reads the active logits output buffer for an already-executed `batch` and variable map.
        pub fn read_logits_for_batch(&mut self, batch: &StepBatch, vars: &BTreeMap<String, u64>) -> Result<Vec<Vec<f32>>, Diagnostic>;
        /// Computes the largest contiguous window `start..end` of `required_lens` that fits in the
        /// currently free GPU state pool pages/slots and `desired_bs`.
        pub fn plan_window_end(&self, cache: &VeriCache, start: usize, required_lens: &[usize], desired_bs: usize) -> Result<usize, Diagnostic>;
        /// Ingests `prompts` into `leases` from position 0, greedily packing consecutive prompts
        /// whose combined token length fits in `max_batch_tokens` into multi-sequence prompt steps
        /// when `batch_size > 1`, while keeping `batch_size <= 1` strictly single-sequence.
        pub fn prefill_window_packed(&mut self, leases: &mut [Lease], prompts: &[&[u32]], batch_size: usize) -> Result<Vec<Vec<f32>>, Diagnostic>;
    }
    impl GpuModelRunner<'_> {
        /// Executes a sequence of multi-turn prompts backed directly by a resident multi-arena
        /// `VeriCache` session (`PAGED_ARENA` + `PER_SEQ_ARENA`, GPU HBM -> Host DRAM -> Local NVMe).
        pub fn run_multi_turn_with_vericache(&mut self, turns: &[Vec<u32>], max_output_tokens: usize, sampling: &SamplingParams, vc_cfg: &VeriCacheRunConfig) -> Result<MultiTurnVeriCacheReport, Diagnostic>;
    }

    /// Runs a prompt eagerly call-by-call on `runner`, dumping requested intermediate output/workspace
    /// tensors (converted to little-endian `f32` `.bin` files + `manifest.json`) alongside final
    /// logits.
    pub fn dump_prompt_call_tensors(runner: &mut GpuModelRunner<'_>, prompt: &[u32], dump_dir: &Path, call_indices: &[usize]) -> Result<(Vec<f32>, Vec<CallTensorDump>), Diagnostic>;

    /// Cascades all cold GPU VRAM blocks across both [`PAGED_ARENA`] and [`PER_SEQ_ARENA`] to
    /// Host DRAM / Local NVMe and delegates to [`CacheSession::wipe_vmm_when_gpu_empty`] to
    /// enforce the mandatory all-empty safety interlock and zero the requested VMM pages/slots.
    pub fn evict_all_cold_pages_and_wipe_vmm(session: &mut CacheSession, wipe_pages: &[u32], wipe_slots: &[u32]) -> Result<usize, Diagnostic>;

    /// Spawns `worker_exe` (or `std::env::current_exe()` when `None`) in `sandbox-worker` mode to
    /// screen `candidate_path` against `base_graph` without loading full model weights.
    pub fn run_candidate_sandbox_subprocess(base_graph: &StepGraph, candidate_path: &Path, artifact_roots: &[PathBuf], device_ordinal: i32, timeout_secs: u64, worker_exe: Option<&Path>) -> Result<SandboxReport, Diagnostic>;

    /// Spawns a dedicated GPU scheduler thread using the default [`BaselineSchedulerFactory`]
    /// (configured from `bundle` and `config`, with optional step-boundary `params.toml` hot reload).
    pub fn spawn_gpu_scheduler(bundle: ModelRuntimeBundle, verified_override: Option<VerifiedStepGraph>, config: GpuSchedulerConfig, trace_sink: Option<Box<dyn StepTraceSink>>) -> Result<SchedulerHandle, Diagnostic>;

    /// Spawns a dedicated GPU scheduler thread driving an arbitrary generic [`SchedulerFactory`]
    /// over [`GpuBackend`], with optional step-boundary `params.toml` hot reload and trace sinks.
    pub fn spawn_gpu_scheduler_with<F: SchedulerFactory>(bundle: ModelRuntimeBundle, verified_override: Option<VerifiedStepGraph>, config: GpuSchedulerConfig, factory: F, trace_sink: Option<Box<dyn StepTraceSink>>, request_trace_sink: Option<Box<dyn RequestTraceSink>>) -> Result<SchedulerHandle, Diagnostic>;

    // --- Core Types & Descriptors ---

    /// Metadata entry written alongside each dumped intermediate call tensor.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct CallTensorDump {
        pub call_index: usize,
        pub op: String,
        pub buffer: String,
        pub dtype: String,
        pub num_elements: usize,
        pub file_name: String,
    }

    /// Logical state lease owned by the pure-CPU parent scheduler, tracking synchronized per-rank
    /// physical mappings across all `W` worker OS processes.
    // traits: Debug, Send, Sync
    pub struct ClusterLease { /* opaque */ }
    impl StateLease for ClusterLease {}

    /// Offline verification adapter implementing [`LogitsRunner`] over a multi-GPU [`ClusterRunner`]
    /// driving `W` isolated 1-GPU worker OS processes.
    // traits: Send, Sync
    pub struct ClusterLogitsRunner<'r, 'b> { /* opaque */ }
    impl<'r, 'b> ClusterLogitsRunner<'r, 'b> {
        /// Wraps `cluster` for distributed `.logits` recording, evaluation, or batch-invariance checks.
        pub fn new(cluster: &'r mut ClusterRunner<'b>) -> Self;
    }
    impl LogitsRunner for ClusterLogitsRunner<'_, '_> {}

    /// Pure-CPU multi-GPU cluster runner owning `W` isolated 1-GPU worker OS processes and zero CUDA
    /// handles, usable directly by offline CLI drivers (`logits`, `run`, `bench`) and beneath
    /// `ClusterBackend` for online continuous-batching schedulers.
    // traits: Send, Sync
    pub struct ClusterRunner<'a> { /* opaque */ }
    impl<'a> ClusterRunner<'a> {
        /// Spawns `W` isolated 1-GPU NUMA-affine worker OS processes for `bundle`'s configured
        /// [`DistributedTopology`] (using ephemeral cache settings for offline CLI / testing).
        pub fn load(bundle: &'a ModelRuntimeBundle, verified_override: Option<VerifiedStepGraph>, eager_mode: bool) -> Result<Self, Diagnostic>;
        /// Spawns `W` isolated 1-GPU NUMA-affine worker OS processes using `topology_override` when
        /// provided (falling back to `bundle.topology`).
        pub fn load_with_topology(bundle: &'a ModelRuntimeBundle, topology_override: Option<DistributedTopology>, verified_override: Option<VerifiedStepGraph>, eager_mode: bool) -> Result<Self, Diagnostic>;
        /// Borrows the model runtime bundle used to spawn this cluster.
        pub fn bundle(&self) -> &ModelRuntimeBundle;
        /// Number of 1-GPU worker OS processes managed by this cluster.
        pub fn world_size(&self) -> usize;
        /// OS process IDs of the `W` 1-GPU worker subprocesses in rank order `0..world_size`.
        pub fn worker_pids(&self) -> Vec<u32>;
        /// Discovered Linux NUMA node per worker rank (reported after pre-context pinning).
        pub fn worker_numa_nodes(&self) -> Vec<Option<u32>>;
        /// Canonical SHA-256 digest of rank 0's `StepGraph` manifest.
        pub fn manifest_sha256(&self) -> &str;
        /// Bound P/D discovery TCP address when `PdEndpointConfig` is enabled.
        pub fn pd_bound_addr(&self) -> Option<SocketAddr>;
        /// Immediately terminates all `W` worker OS processes (`SIGKILL` + `wait`) and cleans up IPC
        /// sockets without touching any CUDA Driver API.
        pub fn abort_all_workers(&mut self);
        /// Runs a single prompt through chunked ingestion + autoregressive generation across all `W`
        /// worker GPUs, matching `GpuModelRunner::run_single_turn`.
        pub fn run_single_turn(&mut self, prompt: &[u32], max_output_tokens: usize, sampling: &SamplingParams) -> Result<RunTurnOutput, Diagnostic>;
        /// Allocates a cold distributed [`ClusterLease`] across all `W` worker GPUs.
        pub fn lease_cold(&mut self, capacity_tokens: usize) -> Result<ClusterLease, Diagnostic>;
        /// Advances `lease`'s filled token cursor in lockstep across all `W` worker GPUs.
        pub fn advance_lease(&mut self, lease: &mut ClusterLease, tokens: &[u32]) -> Result<(), Diagnostic>;
        /// Releases `lease` across all `W` worker GPUs without sealing.
        pub fn release_lease(&mut self, lease: ClusterLease) -> Result<(), Diagnostic>;
        /// Executes a batch of prompts in lockstep across all `W` workers and returns per-sequence
        /// logits rows (`Vec<Vec<f32>>`) for offline `.logits` verification and benchmarking.
        pub fn exec_multi_prompt_logits(&mut self, leases: &[&ClusterLease], chunks: &[(&[u32], usize)]) -> Result<Vec<Vec<f32>>, Diagnostic>;
        /// Gracefully shuts down all `W` worker OS processes and cleans up temporary sockets.
        pub fn shutdown(self);
    }

    /// Live GPU [`ExecutionBackend`] backed by an owned `CacheSession` and `GpuModelRunner`.
    // traits: Send
    pub struct GpuBackend<'s, 'b> { /* opaque */ }
    impl ExecutionBackend for GpuBackend<'_, '_> { type Lease = Lease; type Checkpoint = Checkpoint; }

    /// Live GPU implementation of [`BenchSide`] over [`GpuModelRunner`], switching graphs in-place
    /// via `swap_graph` (zero weight disk reads), preparing independent physical KV prefixes per
    /// sequence, flushing 8x L2 before every timed iteration, and capturing runtime CUPTI timestamps.
    // traits: Send
    pub struct GpuBenchSide<'r, 'b> { /* opaque */ }
    impl<'r, 'b> GpuBenchSide<'r, 'b> {
        /// Wraps an initialized [`GpuModelRunner`] for in-situ benchmarking.
        pub fn new(runner: &'r mut GpuModelRunner<'b>, base_graph: VerifiedStepGraph, target_sm: String, profile_name: String, warmup: usize, samples: usize) -> Self;
        /// Bytes flushed during the most recent 8x L2 flush call.
        pub const fn last_l2_flush_bytes(&self) -> usize;
        /// Timestamp source reported by the most recent CUPTI capture (`hw_event_system`,
        /// `activity_software`, or `none`).
        pub fn cupti_source(&self) -> &str;
    }
    impl BenchSide for GpuBenchSide<'_, '_> {}

    /// Thin offline verification adapter implementing [`LogitsRunner`] over a borrowed
    /// [`GpuModelRunner`], keeping `veriengine-runtime` strictly free of `veriengine-verify` dependencies.
    // traits: Send
    pub struct GpuLogitsRunner<'r, 'b> { /* opaque */ }
    impl<'r, 'b> GpuLogitsRunner<'r, 'b> {
        /// Wraps `runner` for `e2e-logits` recording, evaluation, or batch-invariance replay.
        pub fn new(runner: &'r mut GpuModelRunner<'b>) -> Self;
    }
    impl LogitsRunner for GpuLogitsRunner<'_, '_> {}

    /// Configuration for [`spawn_gpu_scheduler`] and [`spawn_gpu_scheduler_with`].
    // traits: Clone, Debug, Default, Send, Sync
    pub struct GpuSchedulerConfig {
        pub max_queue_depth: usize,
        pub eager_mode: bool,
        pub supports_sampling: bool,
        pub vericache_dram_frames: u32,
        pub vericache_per_seq_dram_frames: Option<u32>,
        pub vericache_nvme_dir: Option<PathBuf>,
        pub vericache_nvme_frames: u32,
        pub vericache_per_seq_nvme_frames: Option<u32>,
        pub vericache_tenant_id: String,
        pub policy_params_path: Option<PathBuf>,
        pub single_token_batch_buckets: Vec<usize>,
        pub pd_endpoint: Option<PdEndpointConfig>,
        pub pd_controller: Option<PdController>,
        pub batch_invariant: bool,
        pub runtime_controller: Option<RuntimeController>,
    }
    impl GpuSchedulerConfig {
        /// Enables single-channel RDMA disaggregated P/D handoff and binds `controller` to this
        /// scheduler's backend upon startup.
        pub fn with_pd(self, endpoint: PdEndpointConfig, controller: PdController) -> Self;
        /// Enables or disables bitwise batch-invariant execution mode.
        pub fn with_batch_invariant(self, enabled: bool) -> Self;
        /// Binds a thread-safe [`RuntimeController`] to the live scheduler backend upon startup.
        pub fn with_runtime_controller(self, controller: RuntimeController) -> Self;
    }

    /// GPU implementation of [`SpanDiffRunner`] ensuring graphs A and B are never loaded
    /// simultaneously (`swap_graph` reuses 100% of resident weights with 0 disk reads).
    // traits: Send
    pub struct GpuSpanDiffRunner<'a> { /* opaque */ }
    impl<'a> GpuSpanDiffRunner<'a> {
        /// Initializes a differential replay session on `bundle` comparing `graph_a` vs `graph_b`
        /// on a concrete target step:
        /// - When `step_index == 0`: replays the prompt step (`prompt_tokens`) from zeroed state;
        /// - When `step_index > 0`: runs `prompt_tokens` + `output_prefix[..step_index - 1]` on
        /// reference graph A first, snapshots the exact pre-step state, and diffs the single-token
        /// step feeding `output_prefix[step_index - 1]`!
        pub fn new(bundle: &'a ModelRuntimeBundle, graph_a: VerifiedStepGraph, graph_b: VerifiedStepGraph, prompt_tokens: &[u32], output_prefix: &[u32]) -> Result<Self, Diagnostic>;
        /// Returns the program name dispatched by `ModelPackage::plan_step` for the target step.
        pub fn dispatched_program(&self) -> &str;
        /// Returns verified zero-weight-copy `swap_graph` statistics after differential replay.
        pub fn load_stats(&self) -> &SpanDiffLoadStats;
    }
    impl SpanDiffRunner for GpuSpanDiffRunner<'_> {}

    /// Aggregate report returned by [`GpuModelRunner::run_multi_turn_with_vericache`].
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct MultiTurnVeriCacheReport {
        pub frame_size_bytes: usize,
        pub dram_frames: u32,
        pub nvme_frames: u32,
        pub total_dram_hits: usize,
        pub total_nvme_hits: usize,
        pub total_published_chunks: usize,
        pub turns: Vec<RunTurnOutput>,
    }

    /// Output of one turn executed via [`GpuModelRunner::run_single_turn`] or
    /// [`GpuModelRunner::run_multi_turn_with_vericache`].
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct RunTurnOutput {
        pub turn_index: usize,
        pub prompt_len: usize,
        pub hydrated_tokens: usize,
        pub dram_hit_pages: usize,
        pub nvme_hit_pages: usize,
        pub published_pages: usize,
        pub output_tokens: Vec<u32>,
        pub first_step_top5_ids: Vec<u32>,
        pub first_step_top5_logprobs: Vec<f32>,
        pub first_step_logits: Vec<f32>,
    }

    /// Complete structured report produced by a sandbox screening run.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct SandboxReport {
        pub mode: String,
        pub target_op: Option<String>,
        pub outcome: SandboxOutcome,
        pub duration_ms: u64,
    }

    /// Optional CUDA Graph shape bucketing configuration for pure single-token autoregressive steps.
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct ShapeBucketingConfig {
        pub single_token_batch_buckets: Vec<usize>,
    }
    impl ShapeBucketingConfig {
        /// Selects the smallest configured bucket `B` satisfying `actual_seqs <= B <= max_batch_seqs`.
        pub fn select_bucket(&self, actual_seqs: usize, max_batch_seqs: usize) -> Option<usize>;
    }

    /// Load-over resource reuse invariants verified during A→B swap.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct SpanDiffLoadStats {
        pub disk_bytes_after_load_a: u64,
        pub disk_bytes_read_during_swap: u64,
        pub weight_ptrs_preserved: bool,
        pub state_ptrs_preserved: bool,
    }

    /// Pre-indexed persistent state layout derived once from `StepGraph::states`.
    // traits: Clone, Debug, Send, Sync
    pub struct StateRuntimeLayout {
        pub specs: Vec<StateSpec>,
        pub paged_states: Vec<(String, u32)>,
        pub per_seq_states: Vec<String>,
        pub primary_tpp: Option<usize>,
        pub max_pages_per_seq: usize,
    }
    impl StateRuntimeLayout {
        /// Indexes `specs` and validates that all `Paged` states share a uniform `tokens_per_page`.
        pub fn from_specs(specs: Vec<StateSpec>, max_context_tokens: usize) -> Result<Self, Diagnostic>;
        /// Constructs a validated pure-CPU [`Pool`] and [`KeyNamespace`] for `tenant_id`.
        pub fn build_pool(&self, kv_pool_pages: u32, per_seq_slots: u32, layout_tag: &str, tenant_id: &str) -> Result<(Pool, KeyNamespace), Diagnostic>;
        /// Builds a [`CacheSessionConfig`] (ephemeral when `dram_frames == 0`), creating the NVMe
        /// directory on demand when configured.
        pub fn build_cache_config(dram_frames: u32, nvme_dir: Option<&Path>, nvme_frames: u32) -> Result<CacheSessionConfig, Diagnostic>;
        /// Builds a [`CacheSessionConfig`] with optional per-sequence arena DRAM and NVMe frame
        /// overrides (ephemeral when `dram_frames == 0`).
        pub fn build_cache_config_with_per_seq(dram_frames: u32, per_seq_dram_frames: Option<u32>, nvme_dir: Option<&Path>, nvme_frames: u32, per_seq_nvme_frames: Option<u32>) -> Result<CacheSessionConfig, Diagnostic>;
        /// Packs flattened page tables and per-sequence slot IDs for `leases`.
        pub fn pack_batch_states(&self, leases: &[&Lease]) -> (BTreeMap<String, Vec<u32>>, BTreeMap<String, Vec<u32>>);
        /// Builds a single-sequence [`StepBatch`] for `chunk` starting at `start_pos`.
        pub fn build_single_prompt_batch(&self, lease: &Lease, chunk: &[u32], start_pos: usize) -> StepBatch;
    }

    /// Configuration for optional `VeriCache` Host DRAM + Local NVMe prefix caching during `run`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct VeriCacheRunConfig {
        pub dram_frames: u32,
        pub per_seq_dram_frames: Option<u32>,
        pub nvme_dir: Option<PathBuf>,
        pub nvme_frames: u32,
        pub per_seq_nvme_frames: Option<u32>,
        pub tenant_id: String,
        pub evict_gpu_between_turns: bool,
    }

    /// Result classification returned by the sandbox supervisor after executing a worker subprocess.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum SandboxOutcome {
        Passed {
            shapes_tested: usize,
        },
        Timeout {
            timeout_secs: u64,
        },
        Crashed {
            signal: i32,
        },
        Rejected {
            category: String,
            subject: String,
            detail: String,
        },
    }
}

/// Whitebox CUDA engine and VMM inspection primitives for low-level reference-model GPU tests
/// (`feature = "gpu"`).
#[cfg(feature = "gpu")]
pub mod whitebox {
    // --- Contracts & Entrypoints ---

    /// Model-agnostic GPU weight source accepted by `Engine` load and weight refresh APIs.
    pub trait Tensors: HostTensors {
        /// Returns `Some(self)` when this tensor source is GPU-resident ([`DeviceTensors`]), enabling
        /// direct device-to-device weight copies without host staging.
        fn as_device_tensors(&self) -> Option<&DeviceTensors>;
    }

    /// Owned RAII multi-arena `VeriCache` session bound directly over [`StatePools`]'s permanent
    /// VMM paged (`PAGED_ARENA`) and per-sequence (`PER_SEQ_ARENA`) pools.
    // traits: Send
    pub struct CacheSession { /* opaque */ }
    impl CacheSession {
        /// Opens a multi-arena `VeriCache` session over `state_pools` with deterministic 2-band LRU
        /// cascading tiering and verified transfer-stream fence registration.
        pub fn open(state_pools: Arc<StatePools>, cfg: CacheSessionConfig) -> Result<Self, CudaError>;
        /// Gracefully drains pending `VeriCache` transfers, shuts down the session, and releases the
        /// exclusive session lock on [`StatePools`].
        pub fn shutdown(self) -> Result<(), CudaError>;
        /// Shared pass-through reference to the underlying `VeriCache` for `Pool` queries.
        pub fn cache(&self) -> &VeriCache;
        /// Mutable pass-through reference to the underlying `VeriCache` for `Pool` operations.
        pub fn cache_mut(&mut self) -> &mut VeriCache;
        /// Advances `VeriCache` hardware completions, cascading demotions, `StageDag`, and reclamation.
        pub fn poll(&mut self) -> Result<PollReport, CudaError>;
        /// Attempts a single non-blocking `ensure_capacity` step for `(arena, tier, needed)`.
        pub fn try_ensure_capacity(&mut self, arena: ArenaId, tier: TierKind, needed: usize) -> Result<CapacityOutcome, CudaError>;
        /// Reclaims up to `max_blocks` retired (unlinked and unpinned) blocks on `(arena, tier)`.
        pub fn reclaim_retired_blocks(&mut self, arena: ArenaId, tier: TierKind, max_blocks: usize) -> Result<usize, CudaError>;
        /// Frame byte size of `arena`, if configured on this session.
        pub fn arena_frame_size(&self, arena: ArenaId) -> Option<usize>;
        /// Frame byte size of the primary paged arena (or per-seq arena for unpaged models).
        pub fn frame_size(&self) -> usize;
        /// Metadata-only local tier probe for `keys` in `arena` across GPU / DRAM / NVMe.
        pub fn probe_local(&self, arena: ArenaId, keys: &[ObjectKey]) -> Vec<Option<TierKind>>;
        /// Registers an `Engine`'s primary compute lane (`lane 0`) with this session.
        pub fn register_compute_stream(&mut self, compute_stream: ComputeStreamRef<'_>) -> Result<StreamId, CudaError>;
        /// Records a compute-lane completion watermark token on `stream` for read-retirement fencing.
        pub fn record_compute_sync(&mut self, stream: StreamId) -> Result<SyncToken, CudaError>;
        /// Records a compute-stream read watermark on every source `BlockRef` pinned inside `plan`.
        pub fn record_copy_plan_reads(&mut self, plan: &CopyPlan, sync: SyncToken) -> Result<(), CudaError>;
        /// Executes `plan` on the dedicated transfer stream, routing any `wait_events` through
        /// verified `VeriCache::stream_wait_fences`, and synchronizes the transfer stream.
        pub fn apply_copy_plan(&self, plan: &CopyPlan) -> Result<(), CudaError>;
        /// Executes `plan` asynchronously on the dedicated transfer stream fenced against
        /// `compute_stream`, routing any `wait_events` through verified `VeriCache::stream_wait_fences`.
        pub fn apply_copy_plan_async(&self, plan: &CopyPlan, compute_stream: ComputeStreamRef<'_>) -> Result<(), CudaError>;
        /// Zeroes specified VMM pages and per-sequence slots on the dedicated transfer stream after
        /// enforcing the mandatory safety interlock that EVERY configured GPU arena is 100% free.
        pub fn wipe_vmm_when_gpu_empty(&mut self, wipe_pages: &[u32], wipe_slots: &[u32]) -> Result<(), CudaError>;
    }

    /// Online CUDA execution engine (single-GPU and multi-process distributed).
    // traits: Send
    pub struct Engine { /* opaque */ }
    impl Engine {
        /// Allocates permanent [`StatePools`] and loads a [`VerifiedStepGraph`] onto `ctx`.
        pub fn load(ctx: Arc<CudaContext>, verified: VerifiedStepGraph, state_caps: &StatePoolCapacity, tensors: &dyn Tensors, config: EngineConfig) -> Result<Self, CudaError>;
        /// Loads a [`VerifiedStepGraph`] bound to pre-allocated shared [`StatePools`].
        pub fn from_state_pools(state_pools: Arc<StatePools>, verified: VerifiedStepGraph, tensors: &dyn Tensors, config: EngineConfig) -> Result<Self, CudaError>;
        /// Hot-reloads a new [`VerifiedStepGraph`] at a step boundary while reusing 100% of resident
        /// weights, carry buffers, distributed VMM/Peer/Multicast/NCCL state, permanent
        /// [`StatePools`], existing `workspace_arena` when capacity suffices (zero 2x workspace VRAM
        /// spike), and compute streams.
        pub fn swap_graph(&mut self, new_verified: VerifiedStepGraph, artifact_roots: &[PathBuf]) -> Result<(), CudaError>;
        /// Overwrites all bound resident weights in place from `tensors` and re-executes all
        /// staging/weight-dependent `ProgramKind::Init` programs at identical permanent device
        /// addresses without invalidating captured CUDA Graphs.
        pub fn refresh_weights_in_place(&mut self, tensors: &dyn Tensors, ranks: &RankAssignment) -> Result<(), CudaError>;
        /// Owning CUDA context.
        pub fn context(&self) -> &Arc<CudaContext>;
        /// Shared permanent fixed-address VMM state pools.
        pub fn state_pools(&self) -> &StatePools;
        /// Clones a shared `Arc<StatePools>` handle for `CacheSession` and concurrent transfer ops.
        pub fn state_pools_arc(&self) -> Arc<StatePools>;
        /// Snapshot of all permanent resident weight device addresses (for `swap_graph` invariants).
        pub fn weight_device_ptrs(&self) -> BTreeMap<String, u64>;
        /// Snapshot of all permanent NVLS multicast virtual addresses (for `swap_graph` invariants).
        pub fn multicast_device_ptrs(&self) -> BTreeMap<String, u64>;
        /// Immediately aborts all initialized NCCL communicators without calling CUDA Driver APIs.
        pub fn abort_comms(&self);
        /// Borrows the verified [`StepGraph`] metadata for the currently active graph.
        pub fn active_graph(&self) -> &StepGraph;
        /// Monotonic generation counter incremented on every [`Self::swap_graph`] hot swap.
        pub fn active_graph_generation(&self) -> u64;
        /// Opaque reference to this engine's primary compute stream (`lane 0`) for
        /// `CacheSession::register_compute_stream` and [`StatePools::apply_copy_plan_async`].
        pub fn compute_stream_ref(&self) -> ComputeStreamRef<'_>;
        /// Synchronizes the primary compute stream (`lane 0`) at coarse-grained boundaries.
        pub fn synchronize_compute(&self) -> Result<(), CudaError>;
        /// Synchronizes every active compute lane (used by profiling/debugging session boundaries).
        pub fn synchronize_all_lanes(&self) -> Result<(), CudaError>;
        /// Executes a [`CopyPlan`] asynchronously on the dedicated transfer stream fenced against `lane 0`.
        pub fn apply_copy_plan_async(&self, plan: &CopyPlan) -> Result<(), CudaError>;
        /// Returns `(workspace_allocated_bytes, workspace_unshared_bytes)` for the active graph.
        pub fn workspace_memory_stats(&self) -> (usize, usize);
        /// Enables or disables eager execution mode (bypassing CUDA Graph capture).
        pub fn set_eager_mode(&mut self, eager: bool);
        /// Returns `true` when eager mode is enabled.
        pub fn is_eager_mode(&self) -> bool;
        /// Resolves a `Step` program name to a flat [`ProgramHandle`].
        pub fn program_handle(&self, name: &str) -> Result<ProgramHandle, CudaError>;
        /// Resolves a graph-local buffer name (`Input` / `Output` / `InOut` / `Workspace`) to a flat [`BufferHandle`].
        pub fn buffer_handle(&self, name: &str) -> Result<BufferHandle, CudaError>;
        /// Resolves a dynamic variable name to a flat [`VarHandle`].
        pub fn var_handle(&self, name: &str) -> Result<VarHandle, CudaError>;
        /// Asynchronously stages host input bytes into an `Input` or `InOut` buffer by flat
        /// [`BufferHandle`] via the double-buffered pinned host staging ring (zero host stream sync).
        pub fn stage_input_handle(&mut self, handle: BufferHandle, bytes: &[u8]) -> Result<(), CudaError>;
        /// Asynchronously stages host input bytes into an `Input` or `InOut` buffer by name.
        pub fn stage_input(&mut self, name: &str, bytes: &[u8]) -> Result<(), CudaError>;
        /// Reads device bytes back from an `Output` or `InOut` buffer by flat [`BufferHandle`].
        pub fn read_output_handle(&self, handle: BufferHandle, dst: &mut [u8]) -> Result<(), CudaError>;
        /// Reads device bytes back from an `Output` or `InOut` buffer by name.
        pub fn read_output(&self, name: &str, dst: &mut [u8]) -> Result<(), CudaError>;
        /// Enqueues a single GPU step asynchronously using pre-resolved flat [`VarHandle`]s.
        pub fn enqueue_handles(&mut self, program: ProgramHandle, vars: &[(VarHandle, u64)]) -> Result<PendingStep, CudaError>;
        /// Enqueues a single GPU step asynchronously without blocking the host thread.
        pub fn enqueue(&mut self, program: ProgramHandle, vars: &BTreeMap<String, u64>) -> Result<PendingStep, CudaError>;
        /// Waits for a previously enqueued [`PendingStep`] to complete on the GPU.
        pub fn synchronize(&self, pending: PendingStep) -> Result<(), CudaError>;
    }

    // --- Core Types & Descriptors ---

    /// Resolved flat buffer handle valid for the active compiled graph.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Send, Sync
    pub struct BufferHandle { /* opaque */ }

    /// Configuration for opening a [`CacheSession`] backed by a multi-arena `VeriCache`
    /// over [`StatePools`]'s permanent fixed-address VMM state pools.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct CacheSessionConfig {
        pub dram_frames: u32,
        pub per_seq_dram_frames: Option<u32>,
        pub nvme_dir: Option<PathBuf>,
        pub nvme_frames: u32,
        pub per_seq_nvme_frames: Option<u32>,
        pub version_quota: u64,
        // ... private fields
    }
    impl CacheSessionConfig {
        /// Default minimal ephemeral session for single-turn, batched, or span-diff execution.
        pub fn ephemeral() -> Self;
        /// Creates a multi-tier session configuration with `dram_frames` Host DRAM frames.
        pub fn new(dram_frames: u32) -> Self;
        /// Sets an explicit Host DRAM frame capacity for `PER_SEQ_ARENA`.
        pub fn with_per_seq_dram_frames(self, frames: u32) -> Self;
        /// Attaches a local NVMe tier (`nvme_frames` frames under `nvme_dir`).
        pub fn with_nvme(self, nvme_dir: impl Into<PathBuf>, nvme_frames: u32) -> Self;
        /// Sets an explicit local NVMe frame capacity for `PER_SEQ_ARENA`.
        pub fn with_per_seq_nvme_frames(self, frames: u32) -> Self;
        /// Overrides the per-session `VeriCache` version quota.
        pub fn with_version_quota(self, version_quota: u64) -> Self;
        /// Sets the logical cluster node ID and optional RDMA HCA settings for cross-node P/D delivery.
        pub fn with_rdma(self, node_id: u64, device_name: Option<String>, port: u8, gid_index: u32) -> Self;
    }

    /// Opaque borrowed reference to an `Engine`'s primary compute stream (`lane 0`) bound
    /// to a specific [`StatePools`] instance, keeping raw `CUstream` handles strictly private.
    // traits: Clone, Copy
    pub struct ComputeStreamRef<'a> { /* opaque */ }

    /// Retained primary CUDA context for one NVIDIA GPU device.
    // traits: Send, Sync
    pub struct CudaContext { /* opaque */ }
    impl CudaContext {
        /// Retains the primary CUDA context for `device_ordinal` and queries hardware capabilities.
        pub fn new(device_ordinal: i32) -> Result<Arc<Self>, CudaError>;
        /// Binds this device's primary context as current on the calling OS thread.
        pub fn bind_current(&self) -> Result<(), CudaError>;
        /// CUDA device ordinal (`0..device_count`).
        pub fn device_ordinal(&self) -> i32;
        /// Human-readable GPU product name.
        pub fn device_name(&self) -> &str;
        /// Compute capability `(major, minor)`.
        pub fn compute_capability(&self) -> (u32, u32);
        /// Exact SM architecture tag for this device (for example, `"sm_120"` or `"sm_90"`).
        pub fn sm_tag(&self) -> String;
        /// Whether CUDA Virtual Memory Management (`cuMemAddressReserve`/`cuMemCreate`) is supported.
        pub fn vmm_supported(&self) -> bool;
        /// Whether GPUDirect RDMA is supported for CUDA VMM allocations (`gpuDirectRDMACapable`).
        pub fn gdr_vmm_supported(&self) -> bool;
        /// Whether hardware NVLS / switch multicast (`cuMulticast*`) is supported on this device.
        pub fn multicast_supported(&self) -> bool;
        /// Maximum opt-in dynamic shared memory per block in bytes.
        pub fn max_optin_shared_mem(&self) -> u32;
        /// Device L2 cache capacity in bytes (`CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE`).
        pub fn l2_cache_size_bytes(&self) -> usize;
        /// Linux NUMA node local to this GPU's PCIe root complex, if discoverable.
        pub fn numa_node(&self) -> Option<i32>;
        /// Queries `(free_bytes, total_bytes)` of device VRAM via `cuMemGetInfo_v2`.
        pub fn memory_info(&self) -> Result<(u64, u64), CudaError>;
    }

    /// Device-memory [`Tensors`] source supporting zero-disk direct D2D copies into resident weights.
    // traits: Send, Sync
    pub struct DeviceTensors { /* opaque */ }
    impl DeviceTensors {
        /// Creates an empty device tensor store on `ctx`.
        pub fn new(ctx: Arc<CudaContext>) -> Self;
        /// Uploads a host tensor payload into this device tensor store.
        pub fn insert_from_host(&mut self, name: impl Into<String>, dtype: DType, shape: Vec<u64>, bytes: &[u8]) -> Result<(), CudaError>;
        /// Cumulative bytes read from disk (`0` for device-resident tensor stores).
        pub fn bytes_read_from_disk(&self) -> u64;
    }
    impl HostTensors for DeviceTensors {}
    impl Tensors for DeviceTensors {}

    /// Runtime options for [`Engine`].
    // traits: Debug, Default, Send, Sync
    pub struct EngineConfig {
        pub artifact_roots: Vec<PathBuf>,
        pub ranks: RankAssignment,
        pub weight_bindings: WeightBindings,
        pub eager_mode: bool,
        pub disable_workspace_reuse: bool,
        pub batch_invariant: bool,
        pub bootstrap: BTreeMap<String, UnixGroupBootstrap>,
    }

    /// Offline debug & inspection view borrowing an [`Engine`].
    pub struct EngineDebug<'a> { /* opaque */ }
    impl<'a> EngineDebug<'a> {
        /// Creates an offline debug view over `engine`.
        pub fn new(engine: &'a Engine) -> Self;
        /// Returns allocated device capacity in bytes for a mutable buffer or resident `Carry` buffer.
        pub fn buffer_size_bytes(&self, name: &str) -> Result<usize, CudaError>;
        /// Synchronously reads `[byte_offset..byte_offset + dst.len())` from any readable buffer.
        pub fn read_buffer(&self, name: &str, byte_offset: usize, dst: &mut [u8]) -> Result<(), CudaError>;
        /// Synchronously writes `src` into `[byte_offset..byte_offset + src.len())` of any mutable buffer.
        pub fn write_buffer(&self, name: &str, byte_offset: usize, src: &[u8]) -> Result<(), CudaError>;
        /// Zero-fills all `Workspace` and `Output` buffers in the active graph and synchronizes.
        pub fn zero_workspaces(&self) -> Result<(), CudaError>;
        /// Returns `(freed_derive_source_count, peak_live_derive_source_bytes)`.
        pub fn derive_stats(&self) -> (usize, usize);
        /// Returns `(workspace_allocated_bytes, workspace_unshared_bytes)`.
        pub fn workspace_memory_stats(&self) -> (usize, usize);
        /// Number of captured CUDA Graph buckets currently cached on the active graph.
        pub fn captured_graph_count(&self) -> usize;
        /// Permanent device address and byte capacity of the shared `workspace_arena`, if allocated.
        pub fn workspace_arena_ptr(&self) -> Option<(u64, usize)>;
    }
    impl EngineDebug<'_> {
        /// Executes a contiguous call sub-range `call_range` (`start..end`) of `program` eagerly and
        /// synchronizes `lane 0` before returning (used by Span differential replay and layer dumps).
        pub fn run_call_range_eager(engine: &mut Engine, program: ProgramHandle, vars: &BTreeMap<String, u64>, call_range: Range<usize>) -> Result<(), CudaError>;
    }

    /// Static byte offset and logical size of one `StateSpec::Paged` plane inside a merged frame.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PagedPlaneLayout {
        pub name: String,
        pub byte_offset: u64,
        pub logical_bytes: u64,
        pub bytes_per_token: u64,
    }

    /// In-flight GPU step handle returned by [`Engine`] `enqueue` / `enqueue_handles`
    /// and consumed by `synchronize`.
    // traits: Send, Sync
    pub struct PendingStep { /* opaque */ }

    /// Static byte offset and logical size of one `StateSpec::PerSeq` plane inside a merged slot frame.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PerSeqPlaneLayout {
        pub name: String,
        pub byte_offset: u64,
        pub logical_bytes: u64,
    }

    /// Resolved flat program handle valid for the active compiled graph.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Send, Sync
    pub struct ProgramHandle { /* opaque */ }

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

    /// Physical capacity sizing for persistent VMM state pools.
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct StatePoolCapacity {
        pub total_pages: u32,
        pub total_slots: u32,
    }
    impl StatePoolCapacity {
        /// Creates a state pool capacity specification.
        pub const fn new(total_pages: u32, total_slots: u32) -> Self;
    }

    /// Offline synchronous host read/write helpers over a [`VmmStatePool`].
    // traits: Send, Sync
    pub struct StatePoolDebug<'a> { /* opaque */ }
    impl<'a> StatePoolDebug<'a> {
        /// Creates an offline host I/O view over `pool`.
        pub fn new(pool: &'a VmmStatePool) -> Self;
        /// Synchronously downloads the full byte extent of `span` into host memory.
        pub fn read_span(&self, span: StateSpan<'_>) -> Result<Vec<u8>, CudaError>;
        /// Synchronously uploads `src` at `byte_offset` inside `span`.
        pub fn write_span_slice(&self, span: StateSpan<'_>, byte_offset: usize, src: &[u8]) -> Result<(), CudaError>;
    }

    /// Shared permanent fixed-address CUDA VMM state pools (merged `Paged` and merged `PerSeq`)
    /// together with a dedicated transfer stream for [`CopyPlan`] execution.
    // traits: Send, Sync
    pub struct StatePools { /* opaque */ }
    impl StatePools {
        /// Allocates permanent fixed-address CUDA VMM state pools matching every state declared in
        /// `verified` with capacities given by `caps`.
        pub fn allocate(ctx: Arc<CudaContext>, verified: &VerifiedStepGraph, caps: &StatePoolCapacity) -> Result<Arc<Self>, CudaError>;
        /// Context owning these permanent VMM allocations.
        pub fn context(&self) -> &Arc<CudaContext>;
        /// Merged Page-First VMM pool backing all declared `StateKind::Paged` planes.
        pub fn paged_pool(&self) -> Option<&VmmStatePool>;
        /// Merged VMM pool backing all declared `StateKind::PerSeq` planes (slot 0 reserved).
        pub fn per_seq_pool(&self) -> Option<&VmmStatePool>;
        /// Looks up the permanent VMM state pool backing declared state `name`.
        pub fn state(&self, name: &str) -> Option<&VmmStatePool>;
        /// Returns the permanent fixed GPU base pointer for declared state `name`.
        pub fn state_base_ptr(&self, name: &str) -> Result<u64, CudaError>;
        /// Snapshot of all permanent state device base pointers (for `swap_graph` stability checks).
        pub fn state_device_ptrs(&self) -> BTreeMap<String, u64>;
        /// Executes a pure-CPU [`CopyPlan`] (with empty `wait_events`) on the dedicated transfer
        /// stream and synchronizes it.
        pub fn apply_copy_plan(&self, plan: &CopyPlan) -> Result<(), CudaError>;
        /// Executes a pure-CPU [`CopyPlan`] (with empty `wait_events`) asynchronously on the
        /// dedicated transfer stream using a non-blocking bidirectional CUDA event fence against
        /// `compute_stream`.
        pub fn apply_copy_plan_async(&self, plan: &CopyPlan, compute_stream: ComputeStreamRef<'_>) -> Result<(), CudaError>;
    }

    /// Star-topology Unix domain socket group bootstrap shared across multi-process GPU workers.
    // traits: Debug, Send, Sync
    pub struct UnixGroupBootstrap { /* opaque */ }
    impl UnixGroupBootstrap {
        /// Connects a multi-process group in star topology via `<socket_dir>/veriengine-bootstrap-<group>.sock`.
        pub fn bind_or_connect(socket_dir: &Path, group_name: impl Into<String>, rank: u32, world_size: u32, timeout: Duration) -> Result<Self, CudaError>;
        /// Creates a [`UnixGroupBootstrap`] directly from pre-connected star-topology `UnixStream`s.
        pub fn from_streams_root(group_name: impl Into<String>, peers: Vec<UnixStream>) -> Result<Self, CudaError>;
        /// Creates a non-root [`UnixGroupBootstrap`] from a pre-connected `UnixStream` to rank 0.
        pub fn from_stream_peer(group_name: impl Into<String>, rank: u32, world_size: u32, root: UnixStream) -> Result<Self, CudaError>;
        /// Rank of this worker within the group (`0..world_size`).
        pub fn rank(&self) -> u32;
        /// Number of workers in this topology group.
        pub fn world_size(&self) -> u32;
        /// Gathers variable-length byte slices from all ranks in rank order `0..world_size`.
        pub fn all_gather_bytes(&mut self, local: &[u8]) -> Result<Vec<Vec<u8>>, CudaError>;
        /// Host-side group synchronization barrier across all ranks.
        pub fn barrier(&mut self) -> Result<(), CudaError>;
        /// Exchanges one POSIX file descriptor per rank across the group via `SCM_RIGHTS`.
        pub fn exchange_fds(&mut self, local_fd: BorrowedFd<'_>) -> Result<Vec<Option<OwnedFd>>, CudaError>;
        /// Broadcasts a single POSIX file descriptor from rank `0` to all non-root ranks via `SCM_RIGHTS`.
        pub fn broadcast_fd_from_root(&mut self, root_fd: Option<BorrowedFd<'_>>) -> Result<Option<OwnedFd>, CudaError>;
    }

    /// Resolved flat dynamic-variable handle valid for the active compiled graph.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Send, Sync
    pub struct VarHandle { /* opaque */ }

    /// Persistent GPU state pool backed by a permanent fixed-address CUDA VMM region.
    // traits: Send, Sync
    pub struct VmmStatePool { /* opaque */ }
    impl VmmStatePool {
        /// Declared state or merged pool name.
        pub fn name(&self) -> &str;
        /// Declared state specification kind.
        pub fn kind(&self) -> &StateKind;
        /// Concrete VMM layout metadata.
        pub fn layout(&self) -> &VmmStateLayout;
        /// Permanent fixed GPU virtual base address (never changes for the lifetime of this pool).
        pub fn base_ptr(&self) -> u64;
        /// Reserved VMM byte size (rounded up to hardware granularity).
        pub fn reserved_bytes(&self) -> usize;
        /// Logical state capacity in bytes.
        pub fn logical_bytes(&self) -> usize;
        /// Permanent fixed GPU base pointer for one named plane inside a merged `Paged` or `PerSeq` pool.
        pub fn plane_base_ptr(&self, plane_name: &str) -> Result<u64, CudaError>;
        /// Resolves `(device_ptr, byte_len)` for `span`.
        pub fn span(&self, span: StateSpan<'_>) -> Result<(u64, usize), CudaError>;
    }

    /// Outcome of one non-blocking [`CacheSession::try_ensure_capacity`] call on a single `(arena, tier)`.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Send, Sync
    pub enum CapacityOutcome {
        Ready,
        TierFull,
    }

    /// Logical address selector within a [`VmmStatePool`].
    // traits: Clone, Copy, Debug, Eq, PartialEq, Send, Sync
    pub enum StateSpan<'a> {
        PagedFrame(u32),
        PagedPlane {
            plane: &'a str,
            page: u32,
        },
        PerSeqSlot(u32),
        PerSeqPlane {
            plane: &'a str,
            slot: u32,
        },
    }

    /// Layout metadata for one fixed-address persistent state pool allocated with CUDA VMM.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub enum VmmStateLayout {
        Paged {
            tokens_per_page: u32,
            frame_size: usize,
            total_pages: u32,
            planes: BTreeMap<String, PagedPlaneLayout>,
        },
        PerSeq {
            frame_size: usize,
            total_slots: u32,
            planes: BTreeMap<String, PerSeqPlaneLayout>,
        },
    }

    // --- Typed IDs, Constants & Errors ---

    /// Runtime error classified into one of the five explicit blame categories
    /// (`Verify`, `KernelArtifact`, `WeightArtifact`, `CallerApi`, `CudaDriver`).
    pub type CudaError = Diagnostic;
}

/// Optional HTTP/SSE serving test harness (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod serve {
    // --- Contracts & Entrypoints ---

    /// Handle to a running HTTP/SSE server bound to a local TCP socket.
    // traits: Send, Sync
    pub struct RunningServer { /* opaque */ }
    impl RunningServer {
        /// Bound socket address of the HTTP server.
        pub fn addr(&self) -> SocketAddr;
        /// Most recently observed scheduler metrics snapshot.
        pub fn metrics(&self) -> SchedulerMetrics;
        /// Triggers graceful shutdown and awaits clean termination of the server task.
        pub async fn shutdown(self) -> Result<(), ServeError>;
        /// Waits for the server to exit on its own (for example after a fatal engine error).
        pub async fn wait(self) -> Result<(), ServeError>;
    }

    /// Configuration for the HTTP/SSE inference server.
    // traits: Clone, Debug, Send, Sync
    pub struct ServeConfig {
        pub model_id: String,
        pub reasoning_parser: Option<String>,
        pub tool_parser: Option<String>,
        pub default_max_tokens: usize,
        pub max_body_bytes: usize,
        pub created_timestamp: u64,
        pub enable_admin: bool,
        pub runtime_controller: Option<RuntimeController>,
        pub pd_controller: Option<PdController>,
    }
    impl ServeConfig {
        /// Creates a minimal configuration with the given public model identifier.
        pub fn new(model_id: impl Into<String>) -> Self;
        /// Enables or disables optional `/admin/*` runtime control endpoints (default `false`).
        pub fn with_enable_admin(self, enable: bool) -> Self;
        /// Attaches a [`RuntimeController`] backing `/health`, `/metrics`, `system_fingerprint`, and
        /// optional `/admin/*` endpoints.
        pub fn with_runtime_controller(self, controller: RuntimeController) -> Self;
        /// Attaches a [`PdController`] enabling the 4 `/pd/*` endpoints and inline P/D handoff decode
        /// imports.
        pub fn with_pd_controller(self, controller: PdController) -> Self;
    }

    /// Binds a TCP listener on `addr` and starts an OpenAI-compatible HTTP/SSE server in the
    /// background backed by any [`Scheduler`].
    pub async fn start_server_on_addr<S: Scheduler + Send + 'static>(addr: SocketAddr, scheduler: S, frontend: Arc<TextFrontend>, config: ServeConfig) -> Result<RunningServer, ServeError>;
}
