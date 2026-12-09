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

/// Declarative single-step GPU command buffer IR, builders, op manifests, profiles, and static
/// verification.
pub mod ir {
    #[doc(inline)]
    pub use makos_step::{
        BaselineSpec, BaselineTier, BatchRole, BufferDecl, BufferKind, CallArg, CallBuilder,
        CallDecl, Candidate, CandidateProvenance, CandidateSource, CandidateTarget,
        CompoundExprSpec, DType, Diagnostic, ErrorCategory, ExprSpec, ExternOp, ExternSpec,
        FusePatternSpec, InputRole, LaunchArg, LaunchArgSpec, LaunchDecl, LaunchSpec, LaunchTarget,
        ManifestBindings, MaterializedManifest, ModuleDecl, ModuleKind, ModuleManifestEntry,
        OffsetResourceArgSpec, OpDecl, OpImpl, OpManifest, OpManifestEntry, OpParam, OpParamSpec,
        OutputRole, PackArgSpec, PackField, PackFieldSpec, PackStruct, ParamAccess, ParamKind,
        PatternArgBinding, ProfileGates, ProfileHeader, ProfileKind, ProfileManifest,
        ProgramBuilder, ProgramDecl, ProgramKind, ProvenanceKind, RankAssignment, RecipeTransform,
        ResolvedBaseline, ResolvedGraphSource, ResolvedProfile, ScalarArgSpec, ScalarExpr,
        ScratchDecl, ScratchSpec, ShardAxis, StateDecl, StateKind, StateShardDecl, StepBuilder,
        StepGraph, StepRecipe, StructuredLaunchArgSpec, SwizzleMode, TensorMapArgSpec,
        TensorMapBase, TensorMapDecl, TopologyDecl, U64Spec, VarDecl, VerifiedStepGraph,
        VerifyErrors, WORKSPACE_ALIGNMENT_BYTES, WeightBind, WeightShard, WhenRange, WhenSpec,
        WhenTileEntry, WorkspacePlan, WorkspaceSlot, baseline_candidate_for_op, compile_recipe,
        load_op_manifest, load_recipe_file, parse_op_manifest_json, parse_op_manifest_toml,
        parse_profile_str, parse_recipe_json, parse_recipe_toml, plan_workspace_reuse,
        resolve_profile, sha256_hex, splice_and_verify, splice_candidate, tile_and_verify,
        tile_op_when, verify, verify_swap_graph_compatible_cpu, write_safetensors,
    };
}

/// Model-package trait contract, step batch I/O types, role projection, and state pool
/// layout specifications.
pub mod model {
    #[doc(inline)]
    pub use makos_contract::{
        AbortFlag, AnonymizedRequestEvent, BackendInfo, BackendPoolStats, BaselineParams,
        BaselineScheduler, BaselineSchedulerFactory, BenchLatencyEntry, BenchLatencyTable,
        Capabilities, ChatMessage, ChatRole, ExecutionBackend, FatalEngineError, FinishReason,
        GraphRoleBindings, History, LedgerError, ModelPackage, PageTier, PrefixProbe,
        ProgramRoleBindings, QueuedRequest, RejectReason, RequestId, RequestLedger,
        RequestTraceSink, RequestUpdate, RoleBindingError, RoleBindingErrors, SamplingParams,
        Scheduler, SchedulerFactory, SchedulerMetrics, StateCheckpoint, StateLease, StepBatch,
        StepDispatch, StepExecOutput, StepInputs, StepItem, StepOutputs, StepTraceSink, TenantId,
        TerminalState, TokenOutput, VeriCacheCurve, WeightPlan, WeightSpec,
        format_request_trace_jsonl, pack_page_tables, parse_request_trace_jsonl,
        plan_per_seq_snapshot_targets, state_spec_to_decl, state_spec_to_kind,
        state_specs_from_graph,
    };
    #[doc(inline)]
    pub use makos_pool::{
        Denied, NULL_SLOT_ID, PoolError, StateShard, StateSpec, recommended_frame_size,
        recommended_per_seq_frame_size,
    };
}

/// Standalone CLI runner entrypoints, runtime bundle configuration, offline tokenizer hook, and
/// step-trace recording.
#[cfg(feature = "cli")]
pub mod app {
    #[doc(inline)]
    pub use makos_cli::{
        BenchArgs, CliArgs, CliCommand, DiffArgs, ModelTokenizer, RecipeArgs, RecordArgs, RunArgs,
        SandboxArgs, SandboxWorkerArgs, TestArgs, VerifyArgs, WorkloadArgs, is_weightless_command,
        run_cli_args, run_cli_with_bundle, run_verify_with_package, run_weightless_with_package,
        try_parse_cli_env, try_parse_cli_from,
    };
    #[doc(inline)]
    pub use makos_runtime::{GpuSchedulerConfig, ModelRuntimeBundle, ShapeBucketingConfig};
    #[doc(inline)]
    pub use makos_verify::{AnonymizedRequestTraceWriter, StepTraceWriter, VerifyError};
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
