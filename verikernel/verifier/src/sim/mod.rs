//! Bit-accurate `sm_120a` CTA/Cluster PTX reference simulator and numerical codecs.

pub mod exec;
pub mod numerics;

pub use exec::{SimConfig, SimError, SimOutput, simulate_grid};
