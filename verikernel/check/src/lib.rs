//! Verified physical program and launch checks. No operation here authorizes assembly.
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
pub mod attention;
pub mod concurrency;
#[cfg(verus_only)]
mod effects_tests;
pub mod farkas;
pub mod index;
mod ir_aux;
pub mod lifting;
pub mod linear;
pub mod operands;
pub mod partition;
pub mod partition_nd;
pub mod profile;
pub mod reduction;
pub mod scalar;
pub mod spans;
pub mod swizzle;
pub mod sym_int;

pub use access::{bind_ptx, BoundPtx};
