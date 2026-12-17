//! Canonical PTX IR, execution semantics, structural lowering and PTX 8.7 byte syntax.
#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(verus_only),
    allow(unused_variables, unused_imports, unused_mut, dead_code)
)]

#[cfg(verus_only)]
pub mod effects;
pub mod encoding;
pub mod fragments;
pub mod ir;
pub mod machine;
pub mod operational;
#[cfg(verus_only)]
pub mod satisfaction;
pub mod theorems;

pub use encoding::*;
pub use ir::*;
pub use machine::*;
pub use operational::*;
pub use theorems::*;
