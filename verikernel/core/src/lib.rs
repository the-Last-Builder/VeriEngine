//! Verus-verified canonical structured `sm_120`/`sm_120a` PTX IR, certified verification-condition
//! generator, and algebraic/concurrency soundness theorems.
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
pub mod checker;
pub mod concurrency;
pub mod fast_prove;
pub mod ir;
pub mod lifting;
pub mod linear;
pub mod numerics;
pub mod swizzle;
