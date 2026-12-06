#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

//! Token-level northbound serving contract (`Scheduler`, `RequestLedger`, `StepOutputs`,
//! `Capabilities`, `History::Boundary`), model-agnostic driver projection, and zero-GPU
//! deterministic [`SimScheduler`].

pub mod bindings;
pub mod ledger;
pub mod model;
pub mod scheduler;
pub mod sim;
pub mod types;

pub use bindings::{GraphRoleBindings, ProgramRoleBindings, RoleBindingError, RoleBindingErrors};
pub use ledger::{LedgerError, RequestLedger};
pub use makos_step::ErrorCategory;
pub use model::{
    ModelPackage, StepBatch, StepDispatch, StepInputs, WeightPlan, WeightSpec, state_spec_to_decl,
    state_spec_to_kind, state_specs_from_graph,
};
pub use scheduler::{
    Scheduler, SchedulerDriver, SchedulerHandle, SchedulerLoop, SubmitHandle, spawn_scheduler,
    spawn_scheduler_with,
};
pub use sim::{SimConfig, SimScheduler};
pub use types::{
    AbortFlag, Capabilities, FatalEngineError, FinishReason, History, QueuedRequest, RejectReason,
    RequestId, RequestUpdate, SamplingParams, SchedulerMetrics, StepOutputs, TenantId,
    TerminalState, TokenOutput,
};
