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

//! Untrusted input conversion only. Inspection is not a certification or emission capability.

mod dyadic;
mod inspect;
pub mod math_frontend;
mod ptx;

pub use inspect::{Inspection, inspect};
