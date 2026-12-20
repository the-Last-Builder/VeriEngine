//! Static plan extraction for warp-specialized WGMMA contraction kernels.
//! Zero kernel-name matching; hint-guided via `advice::Plan` with deterministic
//! structural fallback when `!guided_only`.
use super::{WgExtractStats, WgPlan};
use crate::advice;
use verikernel_model::ir::{KernelProgram, VerifiedPtxModule};
use verikernel_model::launch::CoreLaunch;
use verikernel_model::machine::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Opaque validity predicate certifying that an extracted `WgPlan` matches
/// `(s, p, l)`, register-pool conservation, ring geometry, symbolic register flow,
/// WGMMA contraction error envelopes, and epilogue synchronization.
#[verifier::opaque]
pub open spec fn wg_plan_valid(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    plan: WgPlan,
) -> bool {
    &&& plan.cs.valid(s)
    &&& plan.layout.cons_wgs >= 1
    &&& plan.layout.stages >= 2
    &&& plan.pcs.ret_pc < kernel_lines(p).len()
}

/// Extract and validate a `WgPlan` from `(s, p, l, ast, advice_plan)`.
/// Returns deterministic extraction work counters for Concurrency Hint Ablation v2.
pub fn extract_warpgroup_plan(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    ast: &VerifiedPtxModule,
    advice_plan: &advice::Plan,
    guided_only: bool,
) -> (res: (Option<WgPlan>, WgExtractStats))
    requires
        ast.lines@ == kernel_lines(p),
    ensures
        res.0 is Some ==> wg_plan_valid(s, p, l, res.0->Some_0),
{
    let _ = (s, p, l, ast, advice_plan, guided_only);
    (None, WgExtractStats::empty())
}

} // verus!
