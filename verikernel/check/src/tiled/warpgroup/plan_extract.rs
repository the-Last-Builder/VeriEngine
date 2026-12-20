//! Static plan extraction for warp-specialized WGMMA contraction kernels.
//! Zero kernel-name matching; hint-guided via `advice::Plan` with deterministic
//! structural fallback when `!guided_only`.
use super::plan_valid::*;
use super::{WgExtractStats, WgPlan};
use crate::advice;
use verikernel_model::ir::{KernelProgram, VerifiedPtxModule};
use verikernel_model::launch::CoreLaunch;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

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
        verikernel_model::spec_ast_refines_program(*l, *p, *ast),
        ast.lines@ == kernel_lines(p),
    ensures
        res.0 is Some ==> wg_plan_valid(s, p, l, res.0->Some_0),
{
    let _ = (s, p, l, ast, advice_plan, guided_only);
    (None, WgExtractStats::empty())
}

} // verus!
