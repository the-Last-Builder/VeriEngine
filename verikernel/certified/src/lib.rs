//! Verified proof engine for structured kernel programs and canonical PTX emission.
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

pub mod algebra;
pub mod attn_num;
pub mod checker;
pub mod concurrency;
#[cfg(verus_only)]
mod effects_tests;
pub mod emit;
pub mod func_dag;
pub mod general;
pub mod general_num;
mod ir_aux;
pub mod lifting;
pub mod linear;
pub mod mma_num;
pub mod numerics;
#[cfg(verus_only)]
mod opspec_proof_tests;
pub mod partition;
pub mod partition_nd;
pub mod profile;
pub mod protocol;
pub mod spec_sem;
pub mod swizzle;
pub mod sym_int;
pub mod types;

#[cfg(verus_only)]
pub use checker::spec_certified_kernel_sound;
pub use checker::{check_and_emit_certified_ptx, check_certified_kernel};
pub use emit::{emit_verified_ptx_ast, emit_verified_ptx_bytes, EmitError};
pub use types::*;
