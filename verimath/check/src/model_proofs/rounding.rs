//! Proof laws over `verimath_model::rounding` IEEE-754 F32 and completed-real cells.
pub mod codes;
pub mod completed;
pub mod f32;
pub mod f32_layout;
pub mod interval;

pub use f32::*;
