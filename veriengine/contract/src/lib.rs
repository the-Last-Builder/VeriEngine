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

//! Token-level northbound serving contract (`Scheduler`, `RequestLedger`, `StepOutputs`,
//! `Capabilities`, `History::Boundary`), model-agnostic driver projection, and zero-GPU
//! deterministic [`SimScheduler`].

pub mod backend;
pub mod baseline_scheduler;
pub mod bindings;
pub mod ledger;
pub mod model;
pub mod sampling;
pub mod scheduler;
pub mod sim;
pub mod trace;
pub mod types;

pub use backend::{
    BackendInfo, BackendPoolStats, ExecutionBackend, PageTier, PrefixProbe, SchedulerFactory,
    StateCheckpoint, StateLease, StepExecOutput, StepItem,
};
pub use baseline_scheduler::{
    BaselineParams, BaselineScheduler, BaselineSchedulerFactory, plan_per_seq_snapshot_targets,
};
pub use bindings::{
    BatchRole, DraftLayout, GraphRoleBindings, InputRole, OutputRole, ProgramRoleBindings,
    SampledTokensLayout, ServingBindings, StageRoleRequirements, resolve_draft_tokens_layout,
    resolve_sampled_tokens_layout, validate_draft_logits_layout,
};
pub use ledger::{LedgerError, RequestLedger};
pub use model::{
    ModelPackage, StepBatch, StepDispatch, StepInputs, WeightPlan, WeightSpec, pack_page_tables,
    state_specs_from_graph,
};
pub use sampling::{
    SpeculativeVerifyResult, TopKStep, log_softmax_top_k, sample_from_logits,
    sample_from_logits_with_params, verify_speculative_tokens,
};
pub use scheduler::{
    Scheduler, SchedulerDriver, SchedulerHandle, SchedulerLoop, SubmitHandle, spawn_scheduler,
    spawn_scheduler_with,
};
pub use sim::{SimConfig, SimScheduler};
pub use trace::{
    AnonymizedRequestEvent, AnonymizedRequestTraceWriter, BenchLatencyEntry, BenchLatencyTable,
    StepTraceRow, StepTraceWriter, VeriCacheCurve, format_request_trace_jsonl,
    parse_request_trace_jsonl, read_step_trace,
};
pub use types::{
    AbortFlag, Capabilities, ChatMessage, ChatRole, FatalEngineError, FinishReason, History,
    ModelTokenizer, QueuedRequest, RejectReason, RequestId, RequestTraceSink, RequestUpdate,
    SamplingParams, SchedulerMetrics, StepOutputs, StepTraceSink, TenantId, TerminalState,
    TokenOutput, compute_system_fingerprint,
};
pub use veriengine_pool::{MediaModality, MediaSpan};
pub use veriengine_step::{Diagnostic, ErrorCategory};
pub use veriengine_weights::WeightBindings;
