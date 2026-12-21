//! Verified frozen math, program and launch formats, structural lowering and PTX byte encoding.
//! Decoding establishes identity, not validity, approval or a kernel verdict.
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

pub mod emit;
pub mod encoding_lemmas;
pub mod hint;
pub mod launch;
pub mod operator;
pub mod program;
mod wire;

pub use emit::{encode_ptx, lower_ptx, EmitError};
pub use hint::{freeze_hints, read_hints, OwnedHints, OwnedTrack};
pub use launch::{freeze_launch, read_launch};
pub use operator::{freeze_spec, read_spec};
pub use program::{freeze_program, read_program};
pub use wire::WireError;
