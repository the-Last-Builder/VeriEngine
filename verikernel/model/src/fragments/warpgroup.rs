//! BF16 `wgmma.mma_async.m64nNk16` register fragments, PTX ISA §9.7.17.5.1.1.1,
//! [figures 151 and 152](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-register-fragment-wgmma-64n16).
//! Threads are ranks within four consecutive, aligned warps. Operand ordinals
//! refer to positions in the instruction, not to the register IDs at those positions.
use crate::hardware::*;
use crate::ir::*;
use crate::launch::CoreLaunch;
use vstd::prelude::*;

verus! {

/// A full group in CTA-linear thread order. This does not require that other
/// threads in the CTA form complete groups, or that any thread has issued.
pub open spec fn group_fits(l: &CoreLaunch, group: int) -> bool {
    let threads = l.block[0] as int * l.block[1] as int * l.block[2] as int;
    &&& 0 <= group
    &&& 128 * (group + 1) <= threads <= spec_hw_profile(l.target_arch).caps.max_threads_per_cta
}

/// Each warp owns 16 rows. Every successive eight columns append four
/// positions in the same lane order, not another contiguous run of rows.
pub open spec fn d_coord(thread: int, slot: int) -> (int, int) {
    let (row, col) = super::cd_coord(thread % 32, slot % 4);
    (16 * (thread / 32) + row, 8 * (slot / 4) + col)
}

pub open spec fn d_slot(row: int, col: int) -> (int, int) {
    let (lane, slot) = super::cd_slot(row % 16, col % 8);
    (32 * (row / 16) + lane, 4 * (col / 8) + slot)
}

/// A uses the same four packed BF16 pairs in each warp. The high half is
/// the odd k, independent of the row, warp and destination column.
pub open spec fn a_slot(row: int, k: int) -> (int, int, int) {
    let (lane, slot, half) = super::a_slot(row % 16, k);
    (32 * (row / 16) + lane, slot, half)
}

pub open spec fn a_coord(thread: int, slot: int, half: int) -> (int, int) {
    let (row, k) = super::a_coord(thread % 32, slot, half);
    (16 * (thread / 32) + row, k)
}

} // verus!
