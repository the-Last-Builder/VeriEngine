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
//!
//! Read `verikernel/cli/src/inspect.rs` first: `inspect::inspect` is the single entry point
//! used by the `verikernel` binary (`main.rs`). It freezes the Rust math source and manifest
//! through `math_frontend::freeze_op_spec_json` into `FrozenOpSpec` (a canonical
//! `verikernel_spec_model::opspec::OpSpec` plus declaration names), decodes the launch JSON
//! into a `CoreLaunch` with ordered `CoreParamDecl` pointer bindings, and asks `ptx::parse`
//! for a `KernelProgram`. The result is `Inspection`, whose getters expose those three
//! parsed products for reporting; no behaviour is asserted and no obligation is discharged.
//!
//! Trust boundary and reading paths:
//! - `math_frontend.rs` is the `syn` plus `serde_json` frontend. It accepts only the pure
//!   Rust subset and manifest schema described in `verikernel/docs/opspec-semantics.md`;
//!   malformed or ambiguous input is rejected with collected diagnostics. `syn` does not
//!   prove Rust type inference, constant meaning or helper inlining, so this conversion is
//!   trusted only as input preparation, not as proof or authorization
//!   (`verikernel/docs/tcb-and-audit.md`).
//! - `dyadic.rs` converts binary64 manifest values into exact `CoreDy` (`m * 2^e`) values.
//!   Range bounds round outward, tolerances round inward, and Rust source literals decode
//!   exactly; `math_frontend::resolve_range` and `resolve_policy` call these helpers.
//! - `ptx.rs` parses the canonical straight-line PTX text subset into
//!   `verikernel_ptx_semantics::KernelProgram`. It compares exact framing and spellings,
//!   produces only `KernelStmt::Inst` entries, and leaves the final `ret` implicit in the
//!   canonical program representation.
//! - `main.rs` owns file I/O and stdout/stderr. It prints `INSPECT ONLY · not verified`,
//!   never prints a `PASS`/`FAIL` verdict token, writes no files, and exits 2 on input errors.
//!   The library denies `print_stdout` outside tests; the binary is the reporting edge.
//! - Integration tests `tests/inspect.rs` and `tests/math_frontend.rs`, plus the shared
//!   fixture in `tests/copy/mod.rs`, pin public API behaviour and rejection boundaries;
//!   they are tests of this untrusted conversion layer, not proof or verification gates.

mod dyadic;
mod inspect;
pub mod math_frontend;
mod ptx;

pub use inspect::{Inspection, inspect};
