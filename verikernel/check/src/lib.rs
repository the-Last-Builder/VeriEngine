//! Checked scalar kernels over canonical inputs and lower-level proof algorithms.
//! `verify` can authorize PTX bytes for its supported domain, not assembly or deployment.
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(verus_only),
    allow(
        unused_variables,
        unused_imports,
        unused_mut,
        non_shorthand_field_patterns,
        clippy::assign_op_pattern,
        clippy::vec_init_then_push,
        clippy::ptr_arg,
        clippy::manual_is_multiple_of,
        clippy::manual_div_ceil,
        clippy::manual_map,
        clippy::too_many_arguments,
        clippy::collapsible_if,
        clippy::question_mark,
    )
)]

pub mod access;
pub mod advice;
pub mod collective;
pub mod concurrency;
#[cfg(verus_only)]
mod effects_tests;
pub mod farkas;
pub mod index;
mod indexed;
mod ir_aux;
pub mod lifting;
pub mod linear;
pub mod model_proofs;
pub mod operands;
pub mod partition;
pub mod partition_nd;
pub mod profile;
pub mod reduction;
pub mod scalar;
pub mod spans;
pub mod spec_laws;
pub mod step_cert;
pub mod swizzle;
pub mod sym_int;
pub mod tiled;

pub mod graph_bind;

pub use access::{bind_ptx, BoundPtx};
pub use graph_bind::GraphBindError;
pub use scalar::guidance::Work;
pub use scalar::truth::Violation;
pub use scalar::verdict::{verify, CheckedKernel, Pending, Report, Verdict};
pub use tiled::paged_split::graph_dispatch::{verify_certified_graph, CheckedGraph};
