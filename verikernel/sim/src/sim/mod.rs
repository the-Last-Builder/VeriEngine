//! Bit-accurate Hopper (`sm_90`/`sm_90a`) and Blackwell (`sm_120`/`sm_120a`) CTA/Cluster PTX reference simulator and numerical codecs.

mod alu;
mod exec;
mod memory;
mod mma;
mod tma;
mod warp;

pub use exec::{
    SimGlobalAccess, SimSharedAccess, SimTrace, simulate_grid, simulate_grid_traced,
    simulate_grid_with_spec, simulate_grid_with_spec_traced, simulate_grid_with_tensor_maps,
    simulate_grid_with_tensor_maps_traced, simulate_multigpu_with_spec,
};
pub use memory::{
    ExternTransportContract, MultiGpuSimConfig, MultiGpuSimState, SimConfig, SimError,
    SimErrorKind, SimOutput, SimTensorMap, build_sim_tensor_maps,
};
pub use mma::{MmaDotInput, eval_mma_dot, eval_sm90_fp8_warp_mma_dot};
