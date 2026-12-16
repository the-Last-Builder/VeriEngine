//! Pure-CPU canonical Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120`/`sm_120a`) PTX
//! verification library.
//!
//! Modules:
//! - [`graph`]: VeriGraph decomposition of a mathematical DAG into kernel specifications.
//! - [`hw_numerics`]: Hardware-accurate Hopper and Blackwell dyadic arithmetic, floating-point
//!   formats, BFMA error bounds, SFU accuracy envelopes, and bit-exact codecs.
//! - [`ptx`]: Canonical PTX parser, pretty-printer, reducible-CFG & affine lifter to `verikernel-core`.
//! - [`spec`]: Immutable compositional-DAG `OpSpec`, optimizer-owned `LaunchBinding`, and pure
//!   `f64` mathematical reference evaluator.
//! - [`sim`]: Bit-accurate Hopper/Blackwell CTA/Cluster reference simulator calibrated against real
//!   silicon.
//! - [`smt`]: Zero-FFI dual-SMT (`Z3 ∧ CVC5`) incremental `QF_LIA` / ground `QF_UFNRA` engine.
//! - [`verify`]: End-to-end verification pipeline producing structured domain verdicts and concrete
//!   counterexample witnesses.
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

pub mod graph;
pub mod hw_numerics;
pub mod ptx;
pub mod sim;
pub mod smt;
pub mod spec;
pub mod verify;
