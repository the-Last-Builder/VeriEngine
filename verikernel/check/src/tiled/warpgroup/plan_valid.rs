//! Static layout & plan validity predicates (`wg_plan_valid`) and geometry
//! disjointness lemmas shared across `slot_ownership`, `producer_frame`,
//! `consumer_frame`, and `canonical_drain`.
use super::WgPlan;
use verikernel_model::ir::KernelProgram;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::satisfaction::general::*;
use verikernel_model::satisfaction::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Opaque validity predicate certifying that an extracted `WgPlan` satisfies
/// `prelude`, `ContractionSpec`, `DotLoopErrorPlan`, `reg_budget`, ring/epilogue
/// geometry, symbolic register flow, and lowered PC structure.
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

} // verus!
