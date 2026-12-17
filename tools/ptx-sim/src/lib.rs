//! Pure-CPU PTX simulation and operator reference evaluation for Hopper and Blackwell.
//! Simulation is a diagnostic tool, not a proof of correctness.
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

pub mod hw_numerics;
pub mod sim;
pub mod spec;

pub use verikernel_synth::ptx;
