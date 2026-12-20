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
pub mod pipeline;
pub mod pipeline_ring;
pub mod prelude;
pub mod tc_online;
pub mod tc_step;
pub mod warpgroup;

use crate::scalar::verdict::*;
use verikernel_format::emit::lower_and_encode_ptx;
use verikernel_format::hint::Hints;
use verikernel_format::launch::read_launch;
use verikernel_format::operator::read_spec;
use verikernel_format::program::read_program;
use verikernel_model::satisfaction::*;
use vstd::prelude::*;

verus! {

/// Attempt generalized tiled/online-reduce/warpgroup verification on the three
/// canonical frames `(s, p, l)` with optional advisory `hints`. Strictly
/// hint-erased: hints never alter `(s, p, l)`, obligations, or emitted PTX bytes.
pub fn try_verify(s: &[u8], p: &[u8], l: &[u8], hints: Option<&Hints>) -> (out: Option<Vec<u8>>)
    ensures
        out is Some ==> certified(s@, p@, l@, out->Some_0@),
{
    let Ok(spec) = read_spec(s) else {
        return None;
    };
    let Ok(prog) = read_program(p) else {
        return None;
    };
    let Ok(launch) = read_launch(l) else {
        return None;
    };
    let Ok((ast, ptx)) = lower_and_encode_ptx(&launch, &prog) else {
        return None;
    };
    proof {
        assert(ast.lines@ == kernel_lines(&prog));
    }
    let advice_plan = crate::advice::plan(s, p, l, hints, &spec, &prog);
    if pipeline::verify_contraction_pipeline(&spec, &prog, &launch, &ast)
        || online::verify_online_reduce(&spec, &prog, &launch, &ast.lines)
        || warpgroup::verify_warpgroup_pipeline(&spec, &prog, &launch, &ast, &advice_plan)
        || tc_online::verify_prefetched_contraction(&spec, &prog, &launch, &ast)
        || tc_online::verify::verify_tc_online(&spec, &prog, &launch, &ast) {
        return Some(ptx);
    }
    None
}

} // verus!
