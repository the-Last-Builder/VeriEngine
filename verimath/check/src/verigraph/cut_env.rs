//! Completed-real (`Cut`) dual-scale error-envelope algebra for `VeriGraph`.
//!
//! Tracks sound ideal intervals, ideal magnitude bounds, concrete magnitude bounds,
//! and concrete-vs-ideal distance bounds across `+`, `-`, `*`, `/`, `neg`, `abs`,
//! `rsqrt`, repeated `Reduce(Sum)`, and per-kernel `Bounded` / `ExactBits` policies.
mod lemmas;
mod ops;

pub(crate) use lemmas::*;
pub(crate) use ops::*;
