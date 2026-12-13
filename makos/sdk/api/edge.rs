// AUTO-GENERATED ROLE-SCOPED PUBLIC API HEADER for `makos` (`makos/sdk`) — DO NOT EDIT MANUALLY.
// Role: Edge CLI & OpenAI HTTP/SSE Serving Integrator (`makos::{app, serve}`).
// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.
//
// Optional opt-in features: `feature = "cli"` (`app`) and `feature = "serve"` (`serve`).
// See `makos/sdk/api/INDEX.md` for all role headers.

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

    /// Opaque parsed CLI invocation returned by [`try_parse_cli_env`] and [`try_parse_cli_from`].
    // traits: Clone, Debug, Send, Sync
    pub struct ParsedCli(/* private */);
    impl ParsedCli {
        /// Returns `true` for subcommands that execute without loading model safetensors weights
        /// (`verify`, `workload`, `sandbox`, `sandbox-worker`).
        pub const fn is_weightless(&self) -> bool;
    }
}

/// Optional OpenAI-compatible HTTP/SSE serving CLI and text frontend (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod serve {
    // --- Contracts & Entrypoints ---

    /// Model-agnostic text frontend owning the tokenizer and optional Jinja chat template.
    // traits: Send, Sync
    pub struct TextFrontend { /* opaque */ }
    impl TextFrontend {
        /// Loads `tokenizer.json` and optional `tokenizer_config.json` / `chat_template.jinja` /
        /// `config.json` from `dir`.
        pub fn from_dir(dir: &Path) -> Result<Self, ServeError>;
        /// Constructs a [`TextFrontend`] directly from a HuggingFace `tokenizer.json` payload and
        /// template config without exposing `tokenizers::Tokenizer` across the public SDK boundary.
        pub fn from_tokenizer_json(tokenizer_json: &str, config: ChatTemplateConfig) -> Result<Self, ServeError>;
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

    /// Output of rendering and tokenizing a chat conversation.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct RenderedChat {
        pub prompt_text: String,
        pub prompt_tokens: Vec<u32>,
        pub history: History,
        pub prompt_starts_reasoning: bool,
    }

    /// Shared CLI flags for `makos ... serve [OPTIONS]`.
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
