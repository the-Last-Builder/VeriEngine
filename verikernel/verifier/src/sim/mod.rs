//! Bit-accurate `sm_120a` CTA/Cluster PTX reference simulator and numerical codecs.

mod alu;
pub mod exec;
mod memory;
pub mod numerics;
mod tma;
mod warp;

pub use exec::{simulate_grid, simulate_grid_with_spec, simulate_grid_with_tensor_maps};
pub use memory::{
    SimConfig, SimError, SimErrorKind, SimOutput, SimTensorMap, build_sim_tensor_maps,
};
