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

//! Curated public SDK facade for standalone `veriengine` model packages and pure-CPU scheduling
//! policies.
//!
//! Default features are 100% pure-CPU and zero-CUDA (`step`, `weights`, `model`, `policy`).
//! Opt into `feature = "cli"` for standalone `veriengine` CLI binaries (`app`) and `feature = "serve"`
//! for OpenAI-compatible HTTP/SSE serving (`serve`).
//!
//! For compiler-verified role-scoped interface references, see `veriengine/sdk/api/INDEX.md`
//! (`model.rs`, `policy.rs`, `edge.rs`, and `schemas.md`).

#[doc(inline)]
pub use veriengine_step::{Diagnostic, ErrorCategory, VerifyErrors};

/// Minimal orthogonal single-step GPU command buffer IR, typed-ID builders, and static verification.
pub mod step {
    #[doc(inline)]
    pub use veriengine_step::verify::verify;
    #[doc(inline)]
    pub use veriengine_step::{
        Access, BufId, CallBuilder, CallId, CollectiveLaunchBuilder, CollectiveOp, DType, DimExpr,
        GemmLaunchBuilder, GroupId, KernelArg, KernelLaunchBuilder, LocalIdx, ModuleId, ModuleKind,
        OpBuilder, OpId, OpResource, PackField, PackStruct, ParamIdx, ProgramBuilder, ProgramId,
        ResourceSlice, ScalarConst, StateId, StateKind, StateShardDecl, StepBuilder, StepGraph,
        SwizzleMode, TensorMapDecl, VarId, VerifiedStepGraph, sha256_hex,
        verify_swap_graph_compatible,
    };
}

/// Declarative checkpoint weight bindings, SPMD rank sharding, and safetensors utilities.
pub mod weights {
    #[doc(inline)]
    pub use veriengine_weights::{RankAssignment, WeightBind, WeightBindings, write_safetensors};
}

/// Model-package contract, serving-role bindings, step batch I/O, and tokenizer hooks.
pub mod model {
    #[doc(inline)]
    pub use veriengine_contract::{
        BatchRole, Capabilities, ChatMessage, ChatRole, History, InputRole, MediaModality,
        MediaSpan, ModelPackage, ModelTokenizer, OutputRole, SamplingParams, ServingBindings,
        SpeculativeVerifyResult, StepBatch, StepDispatch, StepInputs, pack_page_tables,
        verify_speculative_tokens,
    };
    #[doc(inline)]
    pub use veriengine_pool::NULL_SLOT_ID;
}

/// Pure-CPU Sans-IO scheduling and persistent-cache policy contract (`Scheduler<B: ExecutionBackend>`).
pub mod policy {
    #[doc(inline)]
    pub use veriengine_contract::{
        AbortFlag, BackendInfo, BackendPoolStats, BaselineParams, BaselineScheduler,
        BaselineSchedulerFactory, ExecutionBackend, FatalEngineError, FinishReason, LedgerError,
        PageTier, PrefixProbe, QueuedRequest, RejectReason, RequestId, RequestLedger,
        RequestUpdate, Scheduler, SchedulerFactory, SchedulerMetrics, StateCheckpoint, StateLease,
        StepExecOutput, StepItem, StepOutputs, TenantId, TerminalState, TokenOutput,
        plan_per_seq_snapshot_targets,
    };
    #[doc(inline)]
    pub use veriengine_pool::{Denied, PoolError, StateSpec};
}

/// Standalone CLI runner entrypoints and runtime bundle configuration (`feature = "cli"`).
#[cfg(feature = "cli")]
pub mod app {
    #[doc(inline)]
    pub use veriengine_cli::{
        ParsedCli, run_cli_args, run_cli_with_bundle, run_weightless_with_package,
        try_parse_cli_env, try_parse_cli_from,
    };
    #[doc(inline)]
    pub use veriengine_runtime::{
        DistributedTopology, ModelRuntimeBundle, PdController, PdEndpointConfig, PdHandoffToken,
        RankStageSpec, RuntimeController, RuntimeStatusSnapshot,
    };
}

/// Optional OpenAI-compatible HTTP/SSE serving CLI and text frontend (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod serve {
    #[doc(inline)]
    pub use veriengine_serve::{
        ChatTemplateConfig, DefaultSampling, IncrementalDetokenizer, MediaContentItem,
        MediaPreprocessor, PreprocessedMedia, RenderedChat, ServeCliArgs, ServeCliDefaults,
        ServeError, TextFrontend, run_serve_cli, run_serve_cli_with_scheduler,
        try_parse_serve_cli_from,
    };
}
