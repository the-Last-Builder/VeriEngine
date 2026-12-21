//! Generalized multi-stage tensor-core pipeline and online rescaled-monoid
//! verifiers proving `verikernel_model::satisfaction::kernel_satisfies_spec`.
//!
//! All modules are operator-agnostic algebraic mechanisms (contraction reduction,
//! `Bf16Dot` affine error envelopes, N-stage TMA + `MbarrierRing` + swizzle
//! pipelines, and online rescaled-monoid reductions).
pub mod contraction;
pub mod contraction_eval;
pub mod cta_family;
pub mod ctx;
pub mod dot_error;
pub mod online;
pub mod paged_split;
pub mod pipeline;
pub mod pipeline_ring;
pub mod prelude;
pub mod tail_gemm;
pub mod tc_online;
pub mod tc_step;
pub mod warpgroup;

pub use tail_gemm::dispatch::try_verify;
