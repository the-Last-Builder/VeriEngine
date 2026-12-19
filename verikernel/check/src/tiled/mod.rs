//! Generalized multi-stage tensor-core pipeline and online rescaled-monoid
//! verifiers proving `verikernel_model::satisfaction::general::kernel_satisfies_spec`
//! (and `bridge::lemma_general_kernel_satisfies_spec`).
//!
//! All modules are operator-agnostic algebraic mechanisms (contraction reduction,
//! `Bf16Dot` affine error envelopes, N-stage TMA + `MbarrierRing` + swizzle
//! pipelines, and online rescaled-monoid reductions).

pub mod contraction;
pub mod contraction_eval;
pub mod cta_family;
pub mod dot_error;
pub mod online;
pub mod pipeline;
pub mod pipeline_ring;
pub mod prelude;

use crate::scalar::guidance::Work;
use crate::scalar::verdict::*;
use verikernel_format::hint::{Guidance, Hints};
use vstd::prelude::*;

verus! {

/// Attempt generalized verification with legacy `Hints` (strictly erasable).
pub fn try_verify_hints(
    s: &[u8],
    p: &[u8],
    l: &[u8],
    _hints: Option<&Hints>,
) -> (out: Option<(Vec<u8>, Work)>)
    ensures
        out is Some ==> certified(s@, p@, l@, out->Some_0.0@),
{
    None
}

/// Attempt generalized verification with 3-primitive `Guidance` (strictly erasable).
pub fn try_verify_guided(
    s: &[u8],
    p: &[u8],
    l: &[u8],
    _guidance: Option<&Guidance>,
) -> (out: Option<(Vec<u8>, Work)>)
    ensures
        out is Some ==> certified(s@, p@, l@, out->Some_0.0@),
{
    None
}

} // verus!
