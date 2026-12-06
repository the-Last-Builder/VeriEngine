#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

//! Frontend-free, model-agnostic CLI framework (`verify`, `run`, `record`, `test`, `diff`) for
//! standalone `makos` model package binaries.
//!
//! All buffer bindings, state pools, and compute programs are discovered purely from
//! [`makos_contract::GraphRoleBindings`] and [`makos_contract::ModelPackage`], with zero
//! hardcoded model names, buffer names, or HTTP/text frontend dependencies.

pub mod commands;
pub mod debug_driver;
pub mod driver;
pub mod gpu_scheduler;
pub mod span_driver;

use std::collections::BTreeMap;
use std::path::PathBuf;

use makos_contract::ModelPackage;
use makos_step::DType;
use makos_verify::{ChatMessage, VerifyError};

pub use commands::{
    CliArgs, CliCommand, DiffArgs, RecordArgs, RunArgs, TestArgs, VerifyArgs, run_cli_args,
    run_cli_with_bundle, run_verify_with_package, try_parse_cli_env, try_parse_cli_from,
};
pub use driver::{
    CallTensorDump, GpuModelRunner, MultiTurnVeriCacheReport, RunTurnOutput, VeriCacheRunConfig,
    pack_page_tables,
};
pub use gpu_scheduler::{GpuSchedulerConfig, spawn_gpu_scheduler};
pub use span_driver::{GpuSpanDiffRunner, SpanDiffLoadStats};

/// Minimal model-supplied tokenizer hook bridging corpus chat messages and raw token IDs
/// while keeping `makos-cli` 100% model-agnostic and frontend-free.
pub trait ModelTokenizer: Send + Sync {
    /// Encodes a structured chat conversation into rendered model prompt tokens.
    fn encode_conversation(&self, messages: &[ChatMessage]) -> Result<Vec<u32>, VerifyError>;

    /// Encodes a plain user text string into rendered prompt tokens (for `run --prompt`).
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, VerifyError>;

    /// Decodes generated token IDs back into human-readable text.
    fn decode_tokens(&self, tokens: &[u32]) -> Result<String, VerifyError>;

    /// End-of-sequence token IDs stopping generation.
    fn eos_token_ids(&self) -> &[u32];

    /// Vocabulary size matching the model's logits output dimension.
    fn vocab_size(&self) -> usize;
}

/// Complete standalone model runtime configuration handed to [`run_cli_with_bundle`].
pub struct ModelRuntimeBundle {
    pub package: Box<dyn ModelPackage>,
    pub tokenizer: Box<dyn ModelTokenizer>,
    /// Key inside `package.build_reference_graphs()` selecting the default reference graph.
    pub default_graph_name: String,
    /// Path to safetensors checkpoint file or directory.
    pub weights_path: PathBuf,
    /// Search roots for `.cubin` / `.nv_fatbin` kernel binaries.
    pub artifact_roots: Vec<PathBuf>,
    /// Layout fingerprint tag isolating `VeriCache` keys across precisions/models.
    pub layout_tag: String,
    /// Maximum tokens per GPU step (chunk boundary for long prompts).
    pub max_batch_tokens: usize,
    /// Maximum concurrent sequences per GPU step.
    pub max_batch_seqs: usize,
    /// Physical pages allocated for every declared `Paged` state pool.
    pub kv_pool_pages: u32,
    /// Physical slots allocated for every declared `PerSeq` state pool.
    pub per_seq_slots: u32,
    /// Optional dtype hints for opaque `State` pools during `diff` reporting.
    pub state_dtypes: BTreeMap<String, DType>,
    /// CUDA device ordinal (default `0`).
    pub device_ordinal: i32,
}
