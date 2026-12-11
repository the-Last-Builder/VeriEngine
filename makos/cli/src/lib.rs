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
    )
)]

//! Frontend-free, model-agnostic CLI framework (`verify`, `run`, `record`, `test`, `diff`) and
//! offline verification/debug adapters ([`GpuLogitsRunner`], [`GpuSpanDiffRunner`],
//! [`dump_prompt_call_tensors`]) for standalone `makos` model package binaries.
//!
//! All buffer bindings, state pools, and compute programs are discovered purely from
//! [`makos_contract::GraphRoleBindings`] and [`makos_contract::ModelPackage`], with zero
//! hardcoded model names, buffer names, or HTTP/text frontend dependencies.

pub mod commands;
pub mod debug_driver;
pub mod logits_runner;
pub mod sandbox;
pub mod span_driver;

use makos_contract::ChatMessage;
use makos_step::Diagnostic;

pub use commands::{
    BenchArgs, CliArgs, CliCommand, DiffArgs, GpuBenchSide, RecipeArgs, RecordArgs, RunArgs,
    SandboxArgs, SandboxWorkerArgs, TestArgs, VerifyArgs, WorkloadArgs, is_weightless_command,
    run_cli_args, run_cli_with_bundle, run_verify_with_package, run_weightless_with_package,
    try_parse_cli_env, try_parse_cli_from,
};
pub use debug_driver::dump_prompt_call_tensors;
pub use logits_runner::{CallTensorDump, GpuLogitsRunner};
pub use sandbox::{
    SANDBOX_OUTCOME_PREFIX, run_candidate_sandbox_subprocess, run_isolated_op_sandbox_in_process,
    run_sandbox_subprocess, run_sandbox_subprocess_ms,
};
pub use span_driver::{GpuSpanDiffRunner, SpanDiffLoadStats};

/// Minimal model-supplied offline tokenizer hook bridging CLI text/corpus inputs and token IDs
/// while keeping `makos-cli` 100% model-agnostic and frontend-free.
pub trait ModelTokenizer: Send + Sync {
    /// Encodes a structured chat conversation into rendered model prompt tokens.
    fn encode_conversation(&self, messages: &[ChatMessage]) -> Result<Vec<u32>, Diagnostic>;

    /// Encodes a plain user text string into rendered prompt tokens (for `run --prompt`).
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, Diagnostic>;

    /// Decodes generated token IDs back into human-readable text.
    fn decode_tokens(&self, tokens: &[u32]) -> Result<String, Diagnostic>;
}
