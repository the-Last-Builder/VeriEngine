// AUTO-GENERATED ROLE-SCOPED PUBLIC API HEADER for `veriengine` (`veriengine/sdk`) — DO NOT EDIT MANUALLY.
// Role: Edge CLI & OpenAI HTTP/SSE Serving Integrator (`veriengine::{app, serve}`).
// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.
//
// Optional opt-in features: `feature = "cli"` (`app`) and `feature = "serve"` (`serve`).
// See `veriengine/sdk/api/INDEX.md` for all role headers.

/// Standalone CLI runner entrypoints and runtime bundle configuration (`feature = "cli"`).
#[cfg(feature = "cli")]
pub mod app {
    // --- Contracts & Entrypoints ---

    /// Complete standalone model runtime configuration shared across online serving and CLI drivers.
    // traits: Send, Sync
    #[non_exhaustive]
    pub struct ModelRuntimeBundle {
        pub package: Box<dyn ModelPackage>,
        pub vocab_size: usize,
        pub eos_token_ids: Vec<u32>,
        pub weights_path: PathBuf,
        pub artifact_roots: Vec<PathBuf>,
        pub layout_tag: String,
        pub max_batch_tokens: usize,
        pub max_batch_seqs: usize,
        pub kv_pool_pages: u32,
        pub per_seq_slots: u32,
        pub state_dtypes: BTreeMap<String, DType>,
        pub device_ordinal: i32,
        pub topology: Option<DistributedTopology>,
    }
    impl ModelRuntimeBundle {
        /// Creates a runtime bundle with conservative defaults for `package`, `weights_path`, and
        /// `vocab_size`.
        pub fn new(package: Box<dyn ModelPackage>, weights_path: impl Into<PathBuf>, vocab_size: usize) -> Self;
        /// Configures natural end-of-sequence token IDs stopping generation.
        pub fn with_eos_token_ids(self, eos_token_ids: Vec<u32>) -> Self;
        /// Configures search roots for `.cubin` / `.nv_fatbin` kernel binaries.
        pub fn with_artifact_roots(self, artifact_roots: Vec<PathBuf>) -> Self;
        /// Sets the cache layout fingerprint tag isolating keys across model precisions.
        pub fn with_layout_tag(self, layout_tag: impl Into<String>) -> Self;
        /// Configures per-step batch limits `(max_batch_tokens, max_batch_seqs)`.
        pub fn with_batch_limits(self, max_batch_tokens: usize, max_batch_seqs: usize) -> Self;
        /// Configures physical pool capacities `(kv_pool_pages, per_seq_slots)`.
        pub fn with_state_capacity(self, kv_pool_pages: u32, per_seq_slots: u32) -> Self;
        /// Sets optional dtype hints for opaque persistent state pools during differential reporting.
        pub fn with_state_dtypes(self, state_dtypes: BTreeMap<String, DType>) -> Self;
        /// Selects the target CUDA device ordinal.
        pub fn with_device(self, device_ordinal: i32) -> Self;
        /// Configures a multi-GPU 1-GPU-per-process distributed topology (`TP` / `EP` / `CP` / `PP`).
        pub fn with_topology(self, topology: DistributedTopology) -> Self;
    }

    /// Executes pre-parsed [`ParsedCli`] against `bundle` and `tokenizer`, emits the formatted report
    /// to `stdout` (plus optional `--report-out`), and returns exit code `0` (`PASS`), `1` (`FAIL`),
    /// or `2` (`INCONCLUSIVE`).
    pub fn run_cli_args(bundle: &ModelRuntimeBundle, tokenizer: &dyn ModelTokenizer, cli: &ParsedCli) -> i32;

    /// Parses OS command-line arguments and executes the selected subcommand against `bundle`
    /// and `tokenizer`, printing the unified report to `stdout` and returning the contract exit code
    /// (`0`/`1`/`2`).
    pub fn run_cli_with_bundle(bundle: &ModelRuntimeBundle, tokenizer: &dyn ModelTokenizer) -> i32;

    /// Executes any weightless subcommand (`verify`, `workload`, `sandbox`, or hidden
    /// `sandbox-worker`) without opening or materializing model safetensors weights.
    pub fn run_weightless_with_package(package: &dyn ModelPackage, artifact_roots: &[PathBuf], cli: &ParsedCli) -> i32;

    /// Convenience wrapper calling [`try_parse_cli_from`] on `std::env::args_os()`.
    pub fn try_parse_cli_env() -> Result<ParsedCli, i32>;

    /// Parses CLI arguments from an explicit argv iterator without requiring model packages
    /// to depend directly on `clap`.
    pub fn try_parse_cli_from<I, T>(args: I) -> Result<ParsedCli, i32> where I: IntoIterator<Item = T>, T: Into<OsString> + Clone;

    // --- Core Types & Descriptors ---

    /// Multi-GPU 1-GPU-per-process topology configuration attached to [`ModelRuntimeBundle`].
    // traits: Clone, Debug, Send, Sync
    pub struct DistributedTopology { /* opaque */ }
    impl DistributedTopology {
        /// Creates a validated homogeneous SPMD multi-GPU topology mapping worker `r` to
        /// `(devices[r], rank_assignments[r])`.
        pub fn spmd(devices: Vec<i32>, rank_assignments: Vec<RankAssignment>) -> Result<Self, Diagnostic>;
        /// Parses repeated `<name>=<size>[@<stride>]` topology group specifications (default `stride=1`)
        /// into a validated multi-dimensional SPMD [`DistributedTopology`] over `devices`.
        pub fn from_group_specs(devices: Vec<i32>, group_specs: &[String]) -> Result<Self, Diagnostic>;
        /// Sets the worker rank responsible for producing and returning output logits / sampled tokens
        /// (default `0`; typically `world_size - 1` for heterogeneous pipeline stages).
        pub fn with_logits_rank(self, rank: u32) -> Result<Self, Diagnostic>;
        /// Sets the whole-group per-step fault watchdog timeout (default `1500 ms`, must be non-zero).
        pub fn with_step_timeout(self, timeout: Duration) -> Result<Self, Diagnostic>;
        /// Configures per-rank heterogeneous pipeline stages (length must equal `world_size`).
        pub fn with_rank_stages(self, stages: Vec<RankStageSpec>) -> Result<Self, Diagnostic>;
        /// Overrides the worker binary path spawned by the pure-CPU parent supervisor.
        pub fn with_worker_executable(self, executable: impl Into<PathBuf>) -> Self;
        /// Overrides the temporary directory used for Unix domain bootstrap and control sockets.
        pub fn with_socket_dir(self, dir: impl Into<PathBuf>) -> Self;
        /// Sets optional per-rank RDMA HCA overrides (length must equal `world_size`; `None` entries
        /// auto-select the active HCA local to each worker GPU's NUMA node).
        pub fn with_rdma_devices(self, devices: Vec<Option<String>>) -> Result<Self, Diagnostic>;
        /// Number of 1-GPU worker OS processes in this topology.
        pub fn world_size(&self) -> usize;
        /// Target CUDA device ordinal per worker rank.
        pub fn devices(&self) -> &[i32];
        /// Per-worker topology group rank assignments.
        pub fn rank_assignments(&self) -> &[RankAssignment];
        /// Worker rank owning `OutputRole::Logits` / `OutputRole::SampledTokens`.
        pub const fn logits_rank(&self) -> u32;
        /// Per-step watchdog timeout before the supervisor kills all workers and fails closed.
        pub const fn step_timeout(&self) -> Duration;
        /// Optional per-rank heterogeneous pipeline stage overrides.
        pub fn rank_stages(&self) -> Option<&[RankStageSpec]>;
        /// Optional explicit worker executable path.
        pub fn worker_executable(&self) -> Option<&Path>;
        /// Optional explicit socket directory override.
        pub fn socket_dir(&self) -> Option<&Path>;
        /// Optional per-rank RDMA HCA name overrides.
        pub fn rdma_devices(&self) -> &[Option<String>];
    }

    /// Opaque parsed CLI invocation returned by [`try_parse_cli_env`] and [`try_parse_cli_from`].
    // traits: Clone, Debug, Send, Sync
    pub struct ParsedCli(/* private */);
    impl ParsedCli {
        /// Returns `true` for subcommands that execute without loading model safetensors weights
        /// (`verify`, `workload`, `sandbox`, `sandbox-worker`).
        pub const fn is_weightless(&self) -> bool;
    }

    /// Thread-safe (`Clone + Send + Sync`) control handle coordinating RDMA peer links,
    /// producer handoff exports, unilateral revocations, and consumer handoff imports alongside
    /// any continuous-batching scheduler.
    // traits: Clone, Debug, Default, Send, Sync
    pub struct PdController { /* opaque */ }
    impl PdController {
        /// Creates an unbound P/D controller ready to attach to a scheduler configuration.
        pub fn new() -> Self;
        /// Returns the actual bound TCP discovery address once the backend has initialized.
        pub fn bound_addr(&self) -> Option<SocketAddr>;
        /// Returns this node's configured logical P/D node ID once initialized.
        pub fn node_id(&self) -> Option<u64>;
        /// Connects every local worker rank (`0..world_size`) to the remote peer listening at
        /// `peer_addr`, completing the 2-sided RC QP handshake (`INIT -> RTR -> RTS`) internally and
        /// returning the remote peer's logical `node_id`.
        pub fn connect_peer(&self, peer_addr: SocketAddr) -> Result<u64, Diagnostic>;
        /// Marks `req_id` on a producer cluster so its published state is exported to `peer_node_id`
        /// upon completion of prompt processing.
        pub fn register_export(&self, req_id: RequestId, peer_node_id: u64);
        /// Retrieves and removes the exported [`PdHandoffToken`] produced for `req_id`, if ready.
        pub fn take_exported_handoff(&self, req_id: RequestId) -> Option<PdHandoffToken>;
        /// Initiates unilateral hardware `LOCAL_INV` revocation on the producer cluster for all
        /// memory window grants associated with `req_id`, waiting until hardware CQEs retire.
        pub fn revoke_export(&self, req_id: RequestId) -> Result<(), Diagnostic>;
        /// Registers `token` on a consumer cluster so the matching request submitted to the scheduler
        /// hydrates its remote persistent state through the verified RDMA channel, returning the
        /// extended `[prompt_tokens..., first_token]` slice for submission.
        pub fn register_import(&self, token: PdHandoffToken) -> Vec<u32>;
        /// Registers `token` tagged with `req_id` on a consumer cluster so queued cancellations via
        /// [`Self::cancel_pending_import`] can remove unconsumed imports deterministically without leaks.
        pub fn register_import_for_request(&self, req_id: RequestId, token: PdHandoffToken) -> Vec<u32>;
        /// Removes any unconsumed pending import tagged with `req_id`, returning `true` if removed.
        pub fn cancel_pending_import(&self, req_id: RequestId) -> bool;
        /// Removes any pending or completed export state for `req_id`, returning the completed
        /// [`PdHandoffToken`] if export had already finished before cancellation.
        pub fn cancel_pending_export(&self, req_id: RequestId) -> Option<PdHandoffToken>;
    }

    /// Transport-opaque RDMA P/D endpoint configuration attached to a scheduler backend.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct PdEndpointConfig {
        pub node_id: u64,
        pub bind_addr: SocketAddr,
        pub rdma_device: Option<String>,
        pub rdma_port: u8,
        pub rdma_gid_index: u32,
    }
    impl PdEndpointConfig {
        /// Creates an RDMA P/D endpoint configuration with NUMA-local HCA auto-selection.
        pub fn new(node_id: u64, bind_addr: SocketAddr) -> Self;
        /// Sets an explicit InfiniBand/RoCE HCA device name (for example, `"mlx5_1"`).
        pub fn with_rdma_device(self, device: impl Into<String>) -> Self;
        /// Overrides the 1-based InfiniBand/RoCE HCA port number.
        pub const fn with_rdma_port(self, port: u8) -> Self;
        /// Overrides the RoCE v2 GID table index.
        pub const fn with_rdma_gid_index(self, gid_index: u32) -> Self;
    }

    /// Transport-opaque serializable handoff token transferring persistent KV and recurrent state
    /// ownership from a producing cluster to a consuming cluster over a single verified RDMA channel.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PdHandoffToken { /* opaque */ }
    impl PdHandoffToken {
        /// Logical node identifier of the producing cluster.
        pub const fn source_node_id(&self) -> u64;
        /// Exact prompt token slice captured by the transferred state.
        pub fn prompt_tokens(&self) -> &[u32];
        /// Multimodal [`MediaSpan`] descriptors folded into the transferred state's cache key.
        pub fn media_spans(&self) -> &[MediaSpan];
        /// First token sampled at the end of prompt processing on the producer cluster.
        pub const fn first_token(&self) -> TokenOutput;
        /// Number of parallel worker ranks represented in this handoff token.
        pub fn rank_count(&self) -> usize;
        /// Builds the extended prompt `[prompt_tokens..., first_token]` (`len = P + 1`) expected by a
        /// standard continuous-batching scheduler on the consumer cluster.
        pub fn consumer_prompt_tokens(&self) -> Vec<u32>;
        /// Builds the conversation [`History`] alignment required on the consumer cluster (`Boundary`
        /// at `prompt_tokens.len()` when `has_per_seq` is true, `Flat` otherwise).
        pub fn consumer_history(&self, has_per_seq: bool) -> History;
        /// Serializes this handoff token to compact JSON for transmission between serving nodes.
        pub fn to_json(&self) -> Result<String, Diagnostic>;
        /// Deserializes a handoff token from JSON emitted by [`Self::to_json`].
        pub fn from_json(raw: &str) -> Result<Self, Diagnostic>;
    }

    /// Per-rank stage override for heterogeneous pipeline parallelism (PP).
    // traits: Clone, Debug, Send, Sync
    pub struct RankStageSpec {
        pub graph: StepGraph,
        pub weight_bindings: WeightBindings,
        pub serving_bindings: ServingBindings,
    }
    impl RankStageSpec {
        /// Creates a heterogeneous pipeline stage specification for one worker rank.
        pub fn new(graph: StepGraph, weight_bindings: WeightBindings, serving_bindings: ServingBindings) -> Self;
    }

    /// Thread-safe (`Clone + Send + Sync`) runtime control handle attached to a live single-GPU or
    /// distributed cluster scheduler via `GpuSchedulerConfig::with_runtime_controller`.
    // traits: Clone, Debug, Default, Send, Sync
    pub struct RuntimeController { /* opaque */ }
    impl RuntimeController {
        /// Creates a detached [`RuntimeController`] ready to bind to a scheduler configuration.
        pub fn new() -> Self;
        /// Returns `true` while a live GPU or distributed cluster backend is attached.
        pub fn is_attached(&self) -> bool;
        /// Returns the latest cached [`RuntimeStatusSnapshot`] immediately (zero CUDA Driver calls;
        /// safe on high-QPS HTTP `/health` and `/metrics` handlers).
        pub fn status(&self) -> RuntimeStatusSnapshot;
        /// Triggers an immediate telemetry sample on the CUDA-owning scheduler/worker thread and
        /// returns the freshly captured [`RuntimeStatusSnapshot`].
        pub fn refresh_status(&self) -> Result<RuntimeStatusSnapshot, Diagnostic>;
        /// Validates all external `Weight` and refreshable `Staging` checkpoint bindings in
        /// `weights_dir` off the execution loop (zero stall), pauses new request admissions until
        /// in-flight requests drain to zero, commits the updated weights in place at identical
        /// permanent device addresses, advances `weight_epoch`, and unlinks stale `VeriCache` entries.
        pub fn refresh_weights_from_dir(&self, weights_dir: &Path) -> Result<RuntimeStatusSnapshot, Diagnostic>;
        /// Pre-verifies swap compatibility, capability invariance, SM tags, SHA-256 digests, and
        /// multicast provenance off the execution loop (zero stall), pauses new request admissions
        /// until in-flight requests drain to zero, and atomically hot-swaps the active `StepGraph`
        /// while reusing permanent weights, `StatePools`, and `workspace_arena`.
        pub fn swap_graph(&self, new_verified: VerifiedStepGraph, extra_artifact_roots: Vec<PathBuf>) -> Result<RuntimeStatusSnapshot, Diagnostic>;
        /// Resolves a static `profiles/*.toml` manifest against the attached model package, enforces
        /// `batch_invariant` monotonicity, and delegates to [`Self::swap_graph`].
        pub fn swap_graph_from_profile(&self, profile_path: &Path) -> Result<RuntimeStatusSnapshot, Diagnostic>;
        /// Reads, statically verifies, and atomically hot-swaps a serialized `StepGraph` JSON file.
        pub fn swap_graph_from_json_file(&self, graph_path: &Path, extra_artifact_roots: Vec<PathBuf>) -> Result<RuntimeStatusSnapshot, Diagnostic>;
    }

    /// Non-blocking snapshot of active runtime identity, drain status, memory telemetry, and
    /// `VeriCache` tier occupancy sampled strictly on the CUDA-owning scheduler or worker thread.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct RuntimeStatusSnapshot {
        pub system_fingerprint: String,
        pub manifest_sha256: String,
        pub weight_epoch: u64,
        pub graph_generation: u64,
        pub batch_invariant: bool,
        pub draining: bool,
        pub vram_used_bytes: u64,
        pub vram_total_bytes: u64,
        pub rss_bytes: u64,
        pub free_pages: usize,
        pub active_slots: usize,
        pub free_slots: usize,
        pub dram_cached_blocks: usize,
        pub nvme_cached_blocks: usize,
    }
}

/// Optional OpenAI-compatible HTTP/SSE serving CLI and text frontend (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod serve {
    // --- Contracts & Entrypoints ---

    /// Pluggable multimodal preprocessor translating OpenAI media content items into placeholder
    /// tokens, cache-isolating content digests, and custom step input buffers.
    pub trait MediaPreprocessor: Send + Sync {
        /// Decodes and preprocesses a single multimodal content item prior to scheduling.
        fn preprocess(&self, item: &MediaContentItem) -> Result<PreprocessedMedia, ServeError>;
    }

    /// Model-agnostic text frontend owning the tokenizer, optional Jinja chat template, and optional
    /// multimodal preprocessor.
    // traits: Send, Sync
    pub struct TextFrontend { /* opaque */ }
    impl TextFrontend {
        /// Loads `tokenizer.json` and optional `tokenizer_config.json` / `chat_template.jinja` /
        /// `config.json` from `dir`.
        pub fn from_dir(dir: &Path) -> Result<Self, ServeError>;
        /// Constructs a [`TextFrontend`] directly from a HuggingFace `tokenizer.json` payload and
        /// template config without exposing `tokenizers::Tokenizer` across the public SDK boundary.
        pub fn from_tokenizer_json(tokenizer_json: &str, config: ChatTemplateConfig) -> Result<Self, ServeError>;
        /// Attaches a model-supplied [`MediaPreprocessor`] enabling multimodal OpenAI chat parts.
        pub fn with_media_preprocessor(self, preprocessor: Arc<dyn MediaPreprocessor>) -> Self;
        /// Returns `true` when a [`MediaPreprocessor`] is attached to this frontend.
        pub fn has_media_preprocessor(&self) -> bool;
        /// Default sampling hyperparameters loaded from `generation_config.json` (if any).
        pub fn default_sampling(&self) -> DefaultSampling;
        /// Looks up the numeric token ID for `token`, if present in the tokenizer vocabulary.
        pub fn token_to_id(&self, token: &str) -> Option<u32>;
        /// Returns the set of recognized natural EOS token IDs.
        pub fn eos_token_ids(&self) -> &BTreeSet<u32>;
        /// Returns the set of special token strings declared by the loaded tokenizer.
        pub fn special_tokens(&self) -> &BTreeSet<String>;
        /// Returns `true` if a Jinja chat template is configured.
        pub fn has_chat_template(&self) -> bool;
        /// Encodes `text` into token IDs.
        pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, ServeError>;
        /// Detokenizes a token sequence into UTF-8 text.
        pub fn detokenize(&self, tokens: &[u32], skip_special_tokens: bool) -> Result<String, ServeError>;
        /// Creates a stateful UTF-8 safe incremental detokenizer.
        pub fn incremental_detokenizer(&self, skip_special_tokens: bool) -> IncrementalDetokenizer;
        /// Renders a model-agnostic `ChatMessage` conversation through the loaded chat template
        /// and tokenizer.
        pub fn render_contract_chat(&self, messages: &[ChatMessage], add_generation_prompt: bool, compute_turn_boundaries: bool) -> Result<RenderedChat, ServeError>;
    }
    impl ModelTokenizer for TextFrontend {}

    /// Spawns the GPU scheduler thread, starts the multi-threaded Tokio runtime, binds the HTTP
    /// listener, and runs the OpenAI-compatible HTTP/SSE server until `SIGINT`/`SIGTERM` or fatal
    /// engine error.
    pub fn run_serve_cli(bundle: ModelRuntimeBundle, frontend: Arc<TextFrontend>, args: &ServeCliArgs, defaults: &ServeCliDefaults) -> i32;

    /// Spawns the GPU scheduler thread using a custom generic [`SchedulerFactory`], automatically
    /// writes `step_trace.jsonl` and `request_trace.jsonl` when `--trace-dir` is passed, and runs
    /// the OpenAI-compatible HTTP/SSE server until `SIGINT`/`SIGTERM` or fatal engine error.
    pub fn run_serve_cli_with_scheduler<F: SchedulerFactory>(bundle: ModelRuntimeBundle, frontend: Arc<TextFrontend>, args: &ServeCliArgs, defaults: &ServeCliDefaults, scheduler_factory: F) -> i32;

    /// Parses `serve` CLI arguments from an explicit argv iterator (with argv[0] as the command name,
    /// e.g. `&["serve", "--port", "8080"]`) without requiring model packages to depend on `clap`.
    pub fn try_parse_serve_cli_from<I, T>(args: I) -> Result<ServeCliArgs, i32> where I: IntoIterator<Item = T>, T: Into<OsString> + Clone;

    // --- Core Types & Descriptors ---

    /// Configuration for chat-template rendering and special EOS tokens.
    // traits: Clone, Debug, Default, Send, Sync
    pub struct ChatTemplateConfig {
        pub template: Option<String>,
        pub bos_token: Option<String>,
        pub eos_token: Option<String>,
        pub eos_token_ids: Vec<u32>,
        pub default_enable_thinking: Option<bool>,
        pub default_sampling: DefaultSampling,
    }

    /// Default sampling hyperparameters optionally loaded from `generation_config.json`.
    // traits: Clone, Copy, Debug, Default, PartialEq, Send, Sync
    pub struct DefaultSampling {
        pub temperature: Option<f32>,
        pub top_p: Option<f32>,
        pub top_k: Option<u32>,
    }

    /// Sliding-window incremental detokenizer that preserves tokenizer spacing context and holds
    /// incomplete multi-byte UTF-8 replacement sequences until subsequent tokens complete them.
    // traits: Send, Sync
    pub struct IncrementalDetokenizer { /* opaque */ }
    impl IncrementalDetokenizer {
        /// Appends one generated token and returns any newly completed UTF-8 text chunk.
        pub fn push(&mut self, token_id: u32) -> Result<String, ServeError>;
        /// Flushes any trailing buffered tokens at end of generation.
        pub fn finish(&mut self) -> Result<String, ServeError>;
        /// Returns all tokens accumulated so far.
        pub fn tokens(&self) -> &[u32];
    }

    /// Preprocessed multimodal payload returned by a model-supplied [`MediaPreprocessor`].
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct PreprocessedMedia {
        pub placeholder_tokens: Vec<u32>,
        pub modality: MediaModality,
        pub content_sha256: [u8; 32],
        pub custom_inputs: BTreeMap<String, Vec<u8>>,
    }

    /// Output of rendering and tokenizing a chat conversation.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct RenderedChat {
        pub prompt_text: String,
        pub prompt_tokens: Vec<u32>,
        pub history: History,
        pub prompt_starts_reasoning: bool,
        pub media_spans: Vec<MediaSpan>,
        pub custom_inputs: BTreeMap<String, Vec<u8>>,
    }

    /// Shared CLI flags for `veriengine ... serve [OPTIONS]`.
    // traits: Clone, Debug, Send, Sync
    pub struct ServeCliArgs {
        pub host: String,
        pub port: u16,
        pub model_id: Option<String>,
        pub reasoning_parser: Option<String>,
        pub tool_parser: Option<String>,
        pub default_max_tokens: Option<usize>,
        pub max_body_bytes: usize,
        pub profile: Option<PathBuf>,
        pub graph: Option<PathBuf>,
        pub eager: bool,
        pub disable_sampling: bool,
        pub vericache_dram_frames: u32,
        pub vericache_per_seq_dram_frames: Option<u32>,
        pub vericache_nvme_dir: Option<PathBuf>,
        pub vericache_nvme_frames: u32,
        pub vericache_per_seq_nvme_frames: Option<u32>,
        pub trace_dir: Option<PathBuf>,
        pub policy_params: Option<PathBuf>,
        pub single_token_buckets: Vec<usize>,
        pub batch_invariant: bool,
        pub enable_admin: bool,
        pub devices: Vec<i32>,
        pub groups: Vec<String>,
        pub pd_bind: Option<SocketAddr>,
        pub pd_node_id: Option<u64>,
        pub pd_hca: Vec<String>,
        pub pd_gid_index: Option<u32>,
    }

    /// Model-package defaults applied when corresponding `serve` CLI flags are omitted.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct ServeCliDefaults {
        pub model_id: String,
        pub reasoning_parser: Option<String>,
        pub tool_parser: Option<String>,
        pub default_max_tokens: usize,
    }
    impl ServeCliDefaults {
        /// Creates defaults for the given public model identifier with a 2048-token default budget.
        pub fn new(model_id: impl Into<String>) -> Self;
    }

    /// One multimodal content item extracted from an OpenAI chat message content array.
    // traits: Clone, Debug, PartialEq, Send, Sync
    pub enum MediaContentItem {
        ImageUrl {
            url: String,
            detail: Option<String>,
        },
        AudioUrl {
            url: String,
        },
        InputAudio {
            data: String,
            format: String,
        },
        VideoUrl {
            url: String,
            fps: Option<f64>,
        },
    }

    // --- Typed IDs, Constants & Errors ---

    /// Error surfaced by configuration loading, request validation, or backend execution.
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Send, Sync
    #[non_exhaustive]
    pub enum ServeError {
        BadRequest {
            param: Option<String>,
            code: &'static str,
            message: String,
        },
        TooManyRequests {
            message: String,
        },
        ServiceUnavailable {
            message: String,
        },
        Internal {
            message: String,
        },
        Config(String),
    }
    impl ServeError {
        /// Builds a client validation error (HTTP 400).
        pub fn bad_request(param: Option<&str>, code: &'static str, message: impl Into<String>) -> Self;
        /// Builds a startup configuration error.
        pub fn config(message: impl Into<String>) -> Self;
        /// Maps a northbound contract [`RejectReason`] into the corresponding HTTP error.
        pub fn from_reject(reason: RejectReason) -> Self;
    }
}
