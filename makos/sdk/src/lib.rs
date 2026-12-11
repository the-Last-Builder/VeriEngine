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

//! Curated public SDK facade for standalone `makos` model packages.
//!
//! Model-package production code (`src/`) depends exclusively on this crate (`makos`) rather than
//! internal `makos-*` workspace crates, keeping runtime internals (`VeriCache`, `Pool`, `Engine`,
//! `VmmStatePool`, `GpuModelRunner`) physically inaccessible at compile time.
//!
//! For a single-file, compiler-verified signature overview (analogous to a C/C++ public header),
//! see `makos/sdk/PUBLIC_API.rs`.

/// Minimal orthogonal single-step GPU command buffer IR, typed-ID builders, static verification,
/// dependency scheduling, and workspace arena planning.
pub mod step {
    #[doc(inline)]
    pub use makos_step::{
        Access, BufId, BufferDecl, BufferKind, CallArg, CallBuilder, CallDecl, CallId,
        CallLocalKey, CollectiveOp, DType, Diagnostic, DimExpr, DimExprError, ErrorCategory,
        GroupDecl, GroupId, KernelArg, LaunchAction, LaunchSpec, LocalIdx, LocalTempDecl,
        ModuleDecl, ModuleId, ModuleKind, OpBuilder, OpDecl, OpId, OpParam, OpResource, PackField,
        PackStruct, ParamIdx, ParamKind, ProgramBuilder, ProgramDecl, ProgramId, ProgramKind,
        ResourceSlice, ScalarConst, ScheduleAnalysis, StateDecl, StateId, StateKind,
        StateShardDecl, StepBuilder, StepGraph, SwizzleMode, TensorMapDecl, VarDecl, VarId,
        VectorClock, VerifiedStepGraph, VerifyErrors, WORKSPACE_ALIGNMENT_BYTES, WeightOrigin,
        WhenRange, WorkspacePlan, WorkspaceSlot, derive_minimal_after, plan_workspace_reuse,
        sha256_hex, verify, verify_swap_graph_compatible_cpu,
    };
}

/// Declarative checkpoint weight bindings, SPMD rank sharding, and safetensors utilities.
pub mod weights {
    #[doc(inline)]
    pub use makos_weights::{
        RankAssignment, ShardAxis, WeightBind, WeightBindings, WeightShard, write_safetensors,
    };
}

/// Composable `StepGraph` optimization passes (`OpPatch`, `GraphPass`, `OptRecipe`), static
/// `profiles/*.toml` inheritance resolution, and `kernel_index/<family>.toml` validation.
pub mod opt {
    #[doc(inline)]
    pub use makos_opt::{
        BaselineSpec, BaselineTier, CallSelector, FusePatternSpec, GraphPass, KernelIndexFamily,
        KernelIndexManifest, KernelPickEntry, KernelVariantEntry, LaneRule, OpCandidate, OpPatch,
        OptRecipe, PatchProvenance, PatchSource, PatternArgBinding, ProfileGates, ProfileHeader,
        ProfileKind, ProfileManifest, ProvenanceKind, ResolvedBaseline, ResolvedGraphSource,
        ResolvedProfile, WhenTile, apply_passes, apply_patch, baseline_patch_for_op,
        compile_recipe, format_kernel_index_toml, load_recipe_file, parse_kernel_index_toml,
        parse_profile_str, parse_recipe_json, parse_recipe_toml, resolve_profile, tile_op,
        validate_kernel_index,
    };
}

/// Model-package trait contract, serving-role bindings, step batch I/O types, role projection,
/// and persistent state pool specifications.
pub mod model {
    #[doc(inline)]
    pub use makos_contract::{
        AbortFlag, AnonymizedRequestEvent, BackendInfo, BackendPoolStats, BaselineParams,
        BaselineScheduler, BaselineSchedulerFactory, BatchRole, BenchLatencyEntry,
        BenchLatencyTable, Capabilities, ChatMessage, ChatRole, ExecutionBackend, FatalEngineError,
        FinishReason, GraphRoleBindings, History, InputRole, LedgerError, ModelPackage, OutputRole,
        PageTier, PrefixProbe, ProgramRoleBindings, QueuedRequest, RejectReason, RequestId,
        RequestLedger, RequestTraceSink, RequestUpdate, RoleBindingError, RoleBindingErrors,
        SamplingParams, Scheduler, SchedulerFactory, SchedulerMetrics, ServingBindings,
        StateCheckpoint, StateLease, StepBatch, StepDispatch, StepExecOutput, StepInputs, StepItem,
        StepOutputs, StepTraceSink, TenantId, TerminalState, TokenOutput, VeriCacheCurve,
        WeightPlan, WeightSpec, format_request_trace_jsonl, pack_page_tables,
        parse_request_trace_jsonl, plan_per_seq_snapshot_targets, state_spec_to_decl,
        state_spec_to_kind, state_specs_from_graph,
    };
    #[doc(inline)]
    pub use makos_pool::{
        Denied, NULL_SLOT_ID, PoolError, StateShard, StateSpec, recommended_frame_size,
        recommended_per_seq_frame_size,
    };
}

/// Standalone CLI runner entrypoints, runtime bundle configuration, offline tokenizer hook, and
/// JSONL trace recording.
#[cfg(feature = "cli")]
pub mod app {
    #[doc(inline)]
    pub use makos_bench::StepTraceWriter;
    #[doc(inline)]
    pub use makos_cli::{
        ModelTokenizer, ParsedCli, run_cli_args, run_cli_with_bundle, run_weightless_with_package,
        try_parse_cli_env, try_parse_cli_from,
    };
    #[doc(inline)]
    pub use makos_runtime::{GpuSchedulerConfig, ModelRuntimeBundle, ShapeBucketingConfig};
    #[doc(inline)]
    pub use makos_sim::AnonymizedRequestTraceWriter;
}

/// Optional OpenAI-compatible HTTP/SSE serving CLI and text frontend (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod serve {
    #[doc(inline)]
    pub use makos_serve::{
        ChatTemplateConfig, DefaultSampling, IncrementalDetokenizer, RenderedChat,
        RequestTraceSinkFactory, ServeCliArgs, ServeCliDefaults, ServeConfig, ServeError,
        StepTraceSinkFactory, TextFrontend, run_serve_cli, run_serve_cli_with_scheduler,
        try_parse_serve_cli_from,
    };
}
