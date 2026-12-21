//! One-dimensional scalar grids. Coordinates and streams vary by thread; the launch,
//! pointer maps and initial bytes do not. This layer imposes no inter-thread access policy.
use crate::effects::element::ownership as cells;
use crate::effects::*;
use crate::hardware::*;
use crate::ir::*;
use crate::launch::{CoreLaunch, DimExpr};
use crate::machine::*;
use crate::operational::*;
use crate::satisfaction::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::arithmetic::div_mod::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

pub mod index;

verus! {

/// Zero excludes symbolic extents. Keep the entire u64 constant until after validation.
pub open spec fn grid_ctas(l: &CoreLaunch) -> nat {
    match l.grid[0] {
        DimExpr::Const { val } => val as nat,
        _ => 0,
    }
}

pub open spec fn grid_geometry(l: &CoreLaunch) -> bool {
    &&& 1 <= grid_ctas(l) <= 2_147_483_647
    &&& l.grid[1] == (DimExpr::Const { val: 1 }) && l.grid[2] == (DimExpr::Const { val: 1 })
    &&& 1 <= l.block[0] <= 1024
    &&& l.block[0] <= spec_hw_profile(l.target_arch).caps.max_threads_per_cta
    &&& l.block[1] == 1 && l.block[2] == 1
}

pub open spec fn grid_threads(l: &CoreLaunch) -> nat {
    grid_ctas(l) * l.block[0] as nat
}

/// Only indices in the launch have coordinates. The sentinel has zero CTAs.
pub open spec fn thread_coords(l: &CoreLaunch, t: nat) -> ThreadCoords {
    let b = l.block[0] as nat;
    let (cta, tid, count) = if grid_geometry(l) && t < grid_threads(l) {
        (t / b, t % b, grid_ctas(l))
    } else {
        (0nat, 0nat, 0nat)
    };
    ThreadCoords {
        tid_x: tid as u32,
        tid_y: 0,
        tid_z: 0,
        lane_id: (tid % 32) as u32,
        cta_x: cta as u32,
        cta_y: 0,
        cta_z: 0,
        ncta_x: count as u32,
        ncta_y: 1,
        ncta_z: 1,
    }
}

/// Logical warp within this CTA, not a physical warp slot.
pub open spec fn thread_warp(l: &CoreLaunch, t: nat) -> nat {
    thread_coords(l, t).tid_x as nat / 32
}

pub open spec fn grid_context(
    l: &CoreLaunch,
    base: ThreadContext,
    t: nat,
    choices: spec_fn(nat, nat) -> int,
) -> ThreadContext {
    ThreadContext {
        target_arch: l.target_arch,
        coords: thread_coords(l, t),
        scalar_choices: |ordinal: nat| choices(t, ordinal),
        params_u32: base.params_u32,
        params_u64: base.params_u64,
    }
}

/// Materialize every launched coordinate from one physical binding. Only
/// the choice stream and coordinates vary with the linear thread index.
pub open spec fn grid_contexts(
    l: &CoreLaunch,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
) -> Seq<ThreadContext> {
    Seq::new(grid_threads(l), |i: int| grid_context(l, base, i as nat, choices))
}

/// Additional CTA charge for a one-dimensional grid. The per-thread and maxnreg
/// constraints remain in kernel_program_valid.
pub open spec fn grid_register_budget(p: &KernelProgram, l: &CoreLaunch) -> bool {
    virtual_register_words(p) * l.block[0] as nat <= spec_hw_profile(
        l.target_arch,
    ).caps.max_regs_per_cta as nat
}

} // verus!
