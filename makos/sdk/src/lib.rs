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
        CallDecl, Candidate, CandidateProvenance, CandidateTarget, CompoundExprSpec, DType,
        Diagnostic, ErrorCategory, ExprSpec, ExternOp, ExternSpec, InputRole, LaunchArg,
        LaunchArgSpec, LaunchDecl, LaunchSpec, LaunchTarget, ManifestBindings,
        MaterializedManifest, ModuleDecl, ModuleKind, ModuleManifestEntry, OffsetResourceArgSpec,
        OpDecl, OpImpl, OpManifest, OpManifestEntry, OpParam, OpParamSpec, OutputRole, PackArgSpec,
        PackField, PackFieldSpec, PackStruct, ParamAccess, ParamKind, ProfileGates, ProfileHeader,
        ProfileKind, ProfileManifest, ProgramBuilder, ProgramDecl, ProgramKind, ProvenanceKind,
        RankAssignment, ResolvedBaseline, ResolvedGraphSource, ResolvedProfile, ScalarArgSpec,
        ScalarExpr, ScratchDecl, ScratchSpec, ShardAxis, StateDecl, StateKind, StateShardDecl,
        StepBuilder, StepGraph, StructuredLaunchArgSpec, SwizzleMode, TensorMapArgSpec,
        TensorMapBase, TensorMapDecl, TopologyDecl, U64Spec, VarDecl, VerifiedStepGraph,
        VerifyErrors, WeightBind, WeightShard, WhenRange, WhenSpec, load_op_manifest,
        parse_op_manifest_json, parse_op_manifest_toml, parse_profile_str, resolve_profile,
        sha256_hex, splice_and_verify, splice_candidate, tile_and_verify, tile_op_when, verify,
        write_safetensors,
    };
}

/// Model-package trait contract, step batch I/O types, role projection, and state pool
/// layout specifications.
pub mod model {
    #[doc(inline)]
    pub use makos_contract::{
        AbortFlag, Capabilities, ChatMessage, ChatRole, GraphRoleBindings, History, ModelPackage,
        ProgramRoleBindings, QueuedRequest, RejectReason, RequestId, RoleBindingError,
        RoleBindingErrors, SamplingParams, StepBatch, StepDispatch, StepInputs, StepTraceSink,
        TenantId, WeightPlan, WeightSpec, pack_page_tables, state_spec_to_decl, state_spec_to_kind,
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
        CliArgs, CliCommand, DiffArgs, ModelTokenizer, RecordArgs, RunArgs, TestArgs, VerifyArgs,
        run_cli_args, run_cli_with_bundle, run_verify_with_package, try_parse_cli_env,
        try_parse_cli_from,
    };
    #[doc(inline)]
    pub use makos_runtime::{GpuSchedulerConfig, ModelRuntimeBundle};
    #[doc(inline)]
    pub use makos_verify::{StepTraceWriter, VerifyError};
}

/// Optional OpenAI-compatible HTTP/SSE serving CLI and text frontend (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod serve {
    #[doc(inline)]
    pub use makos_serve::{
        ChatTemplateConfig, DefaultSampling, IncrementalDetokenizer, RenderedChat, ServeCliArgs,
        ServeCliDefaults, ServeConfig, ServeError, StepTraceSinkFactory, TextFrontend,
        run_serve_cli, try_parse_serve_cli_from,
    };
}
