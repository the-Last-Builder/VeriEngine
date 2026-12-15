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

//! Library backing the `verikernel` CLI (`verify`, `compile`, and `fuse-spec`) and the sole
//! `makos` `OpCandidate` / `FusePatternSpec` adapter.

pub mod fusion;
pub mod makos_adapter;
pub(crate) mod ptxas;
pub mod runner;
