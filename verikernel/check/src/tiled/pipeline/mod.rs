//! Multi-stage TMA + `MbarrierRing` + `Swizzle` + tensor-core contraction pipeline
//! verifier (`sm_90a` WGMMA and `sm_120a`/`sm_90a` warp MMA).
pub mod cta_common;
pub mod cta_inv;
pub mod cta_store;
pub mod cta_sync_init;
pub mod cta_sync_ring;
pub mod cta_terminal;
pub mod cta_wf;
pub mod cta_wgmma;
pub mod cta_wgmma_issue;
pub mod cta_wgmma_model;
pub mod cta_wgmma_progress;
pub mod cta_wgmma_sync;
pub mod plan;
pub mod plan_extract;
pub mod plan_extract_compute;
pub mod plan_extract_mma;
pub mod plan_extract_walk;
pub mod plan_geo;
pub mod plan_lemmas;
pub mod pure_step_cta;
pub mod ring_complete;
pub mod ring_layout;
pub mod ring_service;
pub mod ring_state;
pub mod ring_steps;
pub mod ring_swizzle;
pub mod ring_tma;
pub mod sym_arith;
pub mod sym_step;
pub mod sym_step_u32;
pub mod sym_val;
pub mod verify;

pub use verify::verify_contraction_pipeline;
