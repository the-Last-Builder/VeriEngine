//! Human-audited, declarative OpSpec semantics, canonical specialization, launch contract and
//! exact numbers. The wire decoder is not part of the mathematical definition; executable helper
//! constructors and their verified refinement live in `verikernel-certified`.
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(verus_only),
    allow(unused_variables, unused_imports, unused_mut, dead_code,)
)]

pub mod number;
pub mod opspec;
pub mod spec;

pub use number::*;
pub use spec::*;
