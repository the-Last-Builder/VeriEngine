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

//! Frontend-free, model-agnostic CLI framework (`verify`, `logits`, `diff`, `sandbox`, `workload`,
//! `bench`, `run`) and offline verification/debug adapters ([`GpuLogitsRunner`],
//! [`GpuSpanDiffRunner`], [`GpuBenchSide`], [`dump_prompt_call_tensors`]) for standalone `veriengine`
//! model package binaries.
//!
//! All buffer bindings, state pools, and compute programs are discovered purely from
//! [`veriengine_contract::GraphRoleBindings`] and [`veriengine_contract::ModelPackage`], with zero
//! hardcoded model names, buffer names, or HTTP/text frontend dependencies.

pub mod commands;
pub mod debug_driver;
pub mod logits_runner;
pub mod sandbox;
pub mod span_driver;

pub use commands::{
    GpuBenchSide, ParsedCli, run_cli_args, run_cli_with_bundle, run_weightless_with_package,
    try_parse_cli_env, try_parse_cli_from,
};
pub use debug_driver::dump_prompt_call_tensors;
pub use logits_runner::{CallTensorDump, ClusterLogitsRunner, GpuLogitsRunner};
pub use sandbox::{
    SANDBOX_OUTCOME_PREFIX, run_candidate_sandbox_subprocess, run_isolated_op_sandbox_in_process,
    run_sandbox_subprocess, run_sandbox_subprocess_ms,
};
pub use span_driver::{GpuSpanDiffRunner, SpanDiffLoadStats};
pub use veriengine_contract::ModelTokenizer;
