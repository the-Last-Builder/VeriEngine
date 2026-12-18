//! Verified proof components and structural PTX encoding. No operation here authorizes assembly.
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
pub mod algebra;
pub mod attention;
pub mod concurrency;
#[cfg(verus_only)]
mod effects_tests;
pub mod emit;
pub mod farkas;
pub mod index;
mod ir_aux;
pub mod lifting;
pub mod linear;
pub mod numerics;
pub mod operands;
#[cfg(verus_only)]
mod opspec_proof_tests;
pub mod partition;
pub mod partition_nd;
pub mod profile;
pub mod reduction;
pub mod spans;
pub mod swizzle;
pub mod sym_int;

pub use access::{bind_ptx, BoundPtx};
pub use emit::{encode_ptx, lower_ptx, EmitError};
