//! Pure-CPU canonical `sm_120`/`sm_120a` PTX verification library.
//!
//! Modules:
//! - [`ptx`]: Canonical PTX parser, pretty-printer, reducible-CFG & affine lifter to `verikernel-core`.
//! - [`spec`]: Immutable compositional-DAG `OpSpec`, optimizer-owned `LaunchBinding`, untrusted
//!   `ProofHints`, and exact mathematical reference evaluator.
//! - [`sim`]: Bit-accurate `sm_120a` CTA/Cluster reference simulator for counterexample witness
//!   replay and real-silicon differential calibration.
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

pub mod ptx;
pub mod sim;
pub mod spec;
