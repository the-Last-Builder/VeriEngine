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

//! Curated public SDK facade for standalone `makos` model packages and pure-CPU scheduling
//! policies.
//!
//! Default features are 100% pure-CPU and zero-CUDA (`step`, `weights`, `model`, `policy`).
//! Opt into `feature = "cli"` for standalone `makos` CLI binaries (`app`) and `feature = "serve"`
//! for OpenAI-compatible HTTP/SSE serving (`serve`).
//!
//! For compiler-verified single-file interface references, see `makos/sdk/PUBLIC_API.rs` and
//! `makos/sdk/SCHEMAS.md`.

/// Minimal orthogonal single-step GPU command buffer IR, typed-ID builders, and static verification.
pub mod step {
    #[doc(inline)]
    pub use makos_step::{
        Access, BufId, BufferDecl, BufferKind, CallArg, CallBuilder, CallDecl, CallId,
        CollectiveLaunchBuilder, CollectiveOp, DType, Diagnostic, DimExpr, DimExprError,
        ErrorCategory, GemmLaunchBuilder, GroupDecl, GroupId, KernelArg, KernelLaunchBuilder,
        LaunchAction, LaunchSpec, LocalIdx, LocalTempDecl, ModuleDecl, ModuleId, ModuleKind,
        OpBuilder, OpDecl, OpId, OpParam, OpResource, PackField, PackStruct, ParamIdx, ParamKind,
        ProgramBuilder, ProgramDecl, ProgramId, ProgramKind, ResourceSlice,
        STATE_FRAME_ALIGNMENT_BYTES, STATE_PLANE_ALIGNMENT_BYTES, ScalarConst, StateDecl, StateId,
        StateKind, StateShardDecl, StepBuilder, StepGraph, SwizzleMode, TensorMapDecl, VarDecl,
        VarId, VerifiedStepGraph, VerifyErrors, WeightOrigin, WhenRange, sha256_hex, verify,
        verify_swap_graph_compatible,
    };
}

/// Declarative checkpoint weight bindings, SPMD rank sharding, and safetensors utilities.
pub mod weights {
    #[doc(inline)]
    pub use makos_weights::{
        RankAssignment, ShardAxis, WeightBind, WeightBindings, WeightShard, write_safetensors,
    };
}

/// Model-package contract, serving-role bindings, step batch I/O, and tokenizer hooks.
pub mod model {
    #[doc(inline)]
    pub use makos_contract::{
        BatchRole, Capabilities, ChatMessage, ChatRole, History, InputRole, ModelPackage,
        ModelTokenizer, OutputRole, SamplingParams, ServingBindings, StepBatch, StepDispatch,
        StepInputs, pack_page_tables,
    };
    #[doc(inline)]
    pub use makos_pool::NULL_SLOT_ID;
}

/// Pure-CPU Sans-IO scheduling and persistent-cache policy contract (`Scheduler<B: ExecutionBackend>`).
pub mod policy {
    #[doc(inline)]
    pub use makos_contract::{
        AbortFlag, BackendInfo, BackendPoolStats, BaselineParams, BaselineScheduler,
        BaselineSchedulerFactory, ExecutionBackend, FatalEngineError, FinishReason, LedgerError,
        PageTier, PrefixProbe, QueuedRequest, RejectReason, RequestId, RequestLedger,
        RequestUpdate, Scheduler, SchedulerFactory, SchedulerMetrics, StateCheckpoint, StateLease,
        StepExecOutput, StepItem, StepOutputs, TenantId, TerminalState, TokenOutput,
        plan_per_seq_snapshot_targets,
    };
    #[doc(inline)]
    pub use makos_pool::{Denied, PoolError, StateSpec};
}

/// Standalone CLI runner entrypoints and runtime bundle configuration (`feature = "cli"`).
#[cfg(feature = "cli")]
pub mod app {
    #[doc(inline)]
    pub use makos_cli::{
        ParsedCli, run_cli_args, run_cli_with_bundle, run_weightless_with_package,
        try_parse_cli_env, try_parse_cli_from,
    };
    #[doc(inline)]
    pub use makos_runtime::ModelRuntimeBundle;
}

/// Optional OpenAI-compatible HTTP/SSE serving CLI and text frontend (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod serve {
    #[doc(inline)]
    pub use makos_serve::{
        ChatTemplateConfig, DefaultSampling, IncrementalDetokenizer, RenderedChat, ServeCliArgs,
        ServeCliDefaults, ServeError, TextFrontend, run_serve_cli, run_serve_cli_with_scheduler,
        try_parse_serve_cli_from,
    };
}
