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

//! Token-level northbound serving contract (`Scheduler`, `RequestLedger`, `StepOutputs`,
//! `Capabilities`, `History::Boundary`), model-agnostic driver projection, and zero-GPU
//! deterministic [`SimScheduler`].

pub mod bindings;
pub mod ledger;
pub mod model;
pub mod sampling;
pub mod scheduler;
pub mod sim;
pub mod types;

pub use bindings::{GraphRoleBindings, ProgramRoleBindings, RoleBindingError, RoleBindingErrors};
pub use ledger::{LedgerError, RequestLedger};
pub use makos_step::{Diagnostic, ErrorCategory};
pub use model::{
    ModelPackage, StepBatch, StepDispatch, StepInputs, WeightPlan, WeightSpec, pack_page_tables,
    state_spec_to_decl, state_spec_to_kind, state_specs_from_graph,
};
pub use sampling::{
    TopKStep, log_softmax_top_k, sample_from_logits, sample_from_logits_with_params,
};
pub use scheduler::{
    Scheduler, SchedulerDriver, SchedulerHandle, SchedulerLoop, SubmitHandle, spawn_scheduler,
    spawn_scheduler_with,
};
pub use sim::{SimConfig, SimScheduler};
pub use types::{
    AbortFlag, Capabilities, ChatMessage, ChatRole, FatalEngineError, FinishReason, History,
    QueuedRequest, RejectReason, RequestId, RequestUpdate, SamplingParams, SchedulerMetrics,
    StepOutputs, StepTraceSink, TenantId, TerminalState, TokenOutput,
};
