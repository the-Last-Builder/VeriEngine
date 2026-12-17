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

//! Certified verification and compilation of VKIR or lifted PTX.

pub mod certified;
mod certified_backend;
mod ptxas;
mod veriengine_adapter;
