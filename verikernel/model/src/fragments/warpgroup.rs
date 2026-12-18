//! BF16 `wgmma.mma_async.m64nNk16` register fragments, PTX ISA §9.7.17.5.1.1.1,
//! [figures 151 and 152](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-register-fragment-wgmma-64n16).
//! Threads are ranks within four consecutive, aligned warps. Operand ordinals
//! refer to positions in the instruction, not to the register IDs at those positions.
use crate::hardware::*;
use crate::launch::CoreLaunch;
use vstd::prelude::*;

verus! {

pub open spec fn valid_width(n: int) -> bool {
    8 <= n <= 256 && n % 8 == 0
}

/// A full group in CTA-linear thread order. This does not require that other
/// threads in the CTA form complete groups, or that any thread has issued.
pub open spec fn group_fits(l: &CoreLaunch, group: int) -> bool {
    let threads = l.block[0] as int * l.block[1] as int * l.block[2] as int;
    &&& 0 <= group
    &&& 128 * (group + 1) <= threads <= spec_hw_profile(l.target_arch).caps.max_threads_per_cta
}

pub proof fn lemma_group_thread(l: &CoreLaunch, group: int, thread: int)
    requires
        group_fits(l, group),
        0 <= thread < 128,
    ensures
        ({
            let tid = 128 * group + thread;
            &&& 0 <= tid < l.block[0] as int * l.block[1] as int * l.block[2] as int
            &&& tid / 128 == group && tid % 128 == thread
            &&& tid / 32 == 4 * group + thread / 32 && tid % 32 == thread % 32
        }),
{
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

// The two round trips for each operand prove both injectivity and coverage.
pub proof fn lemma_d_coord(n: int, thread: int, slot: int)
    requires
        valid_width(n),
        0 <= thread < 128,
        0 <= slot < n / 2,
    ensures
        ({
            let (row, col) = d_coord(thread, slot);
            &&& 0 <= row < 64 && 0 <= col < n
            &&& row / 16 == thread / 32 && col / 8 == slot / 4
            &&& d_slot(row, col) == (thread, slot)
        }),
{
    super::lemma_lane_coverage(thread % 32, slot % 4, 0);
}

pub proof fn lemma_d_slot(n: int, row: int, col: int)
    requires
        valid_width(n),
        0 <= row < 64,
        0 <= col < n,
    ensures
        ({
            let (thread, slot) = d_slot(row, col);
            &&& 0 <= thread < 128 && 0 <= slot < n / 2
            &&& thread / 32 == row / 16 && slot / 4 == col / 8
            &&& d_coord(thread, slot) == (row, col)
        }),
{
    super::lemma_fragment_coverage(row % 16, col % 8, 0);
}

pub proof fn lemma_a_slot(row: int, k: int)
    requires
        0 <= row < 64,
        0 <= k < 16,
    ensures
        ({
            let (thread, slot, half) = a_slot(row, k);
            &&& 0 <= thread < 128 && 0 <= slot < 4 && 0 <= half < 2
            &&& thread / 32 == row / 16 && half == k % 2
            &&& a_coord(thread, slot, half) == (row, k)
        }),
{
    super::lemma_fragment_coverage(row % 16, 0, k);
}

pub proof fn lemma_a_coord(thread: int, slot: int, half: int)
    requires
        0 <= thread < 128,
        0 <= slot < 4,
        0 <= half < 2,
    ensures
        ({
            let (row, k) = a_coord(thread, slot, half);
            &&& 0 <= row < 64 && 0 <= k < 16
            &&& row / 16 == thread / 32 && k % 2 == half
            &&& a_slot(row, k) == (thread, slot, half)
        }),
{
    super::lemma_lane_coverage(thread % 32, slot, half);
}

} // verus!
