//! Declarative operator semantics, exact numbers, completed reals and rounding.
//!
//! Start at `opspec::OpSpec` for the data, then read `opspec::semantics::spec_valid`
//! backwards: is the contract well formed, can a caller meet it, and does it give
//! an answer everywhere it promises one? Follow `input_valid` through the declaration
//! tables and `tensor` shapes. For one output coordinate, compare `expr::expr_sort`
//! with `expr::eval_expr` and follow the storage and real operations into `value`.
//! Finally, `semantics::run_obligations` compares an observation against the original
//! input, checking writes, accumulator precision and numeric results separately.
//!
//! These are mathematical predicates, not a runtime checker. A `spec fn` defines
//! meaning; a `proof fn` establishes its `ensures` under its `requires`. Neither
//! establishes that the supplied data matches a source file. `number` gives exact
//! meanings to bounds; `rounding` interprets storage codes and rounding cells.
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(verus_only),
    allow(unused_variables, unused_imports, unused_mut, dead_code,)
)]

pub mod analysis;
pub mod graph;
pub mod number;
pub mod opspec;
pub mod rounding;

pub use number::*;
