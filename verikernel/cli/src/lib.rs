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

//! Certified verification and compilation of VKIR or lifted PTX, plus the untrusted Rust
//! math frontend that freezes the generic `OpSpec` data for inspection.

pub mod certified;
mod certified_backend;
mod dyadic;
pub mod math_frontend;
mod ptxas;
mod veriengine_adapter;
