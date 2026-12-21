//! Named barrier partitions and transaction-barrier phase progress.
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

pub mod epilogue;
pub mod epilogue_trace;
pub mod reads_from;
pub mod reads_from_trace;
pub mod reg_budget;
pub mod ring;
pub mod transaction;

pub use epilogue::{
    check_epilogue_config, check_epilogue_instructions, check_stmatrix_tma_epilogue_trace,
    EpilogueError, EpilogueSlotState, EpilogueStep, StMatrixTmaEpilogueConfig,
    VerifiedEpilogueSummary,
};
pub use reads_from::{
    check_asymmetric_ring_trace, check_reads_from_hint, AsymmetricRingConfig, ReadsFromError,
    RingEvent, SlotEpochState, VerifiedRingSummary,
};
pub use reg_budget::{
    check_specialized_program_reg_budget, check_warpgroup_reg_split,
    check_warpgroup_reg_split_with_insts, extract_warpgroup_specialize_setmaxnreg, CheckedRegSplit,
    RegBudgetError, WarpgroupRegSplit,
};
pub use ring::{
    check_pipeline_trace, check_tma_launch_descriptors, check_tma_store_epilogue, DrainPolicy,
    PipelineRing, RingConfig, RingError, RingStep, SlotLifecycle, TmaStoreEpilogue,
};

verus! {

/// Named warpgroup/warp barrier epoch obligation (`bar.sync id, count` / `bar.arrive id, count`).
#[derive(PartialEq, Eq, Debug)]
pub struct NamedBarrierEpoch {
    pub bar_id: u32,
    pub block_threads: u32,
    pub expected_threads: u32,
    pub partition_counts: Vec<u32>,
    pub all_warp_uniform: bool,
}

/// Pure specification sum of a sequence of `u32` partition thread counts.
pub open spec fn spec_sum_u32(s: Seq<u32>) -> int
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        spec_sum_u32(s.subrange(0, s.len() - 1)) + (s[s.len() - 1] as int)
    }
}

/// Well-formedness and progress condition for a named warpgroup/warp barrier (`1 <= bar_id < 16`).
pub open spec fn spec_named_barrier_progress(
    bar_id: u32,
    block_threads: u32,
    expected_threads: u32,
    partition_counts: Seq<u32>,
    all_warp_uniform: bool,
) -> bool {
    1 <= bar_id && bar_id < 16 && block_threads > 0 && block_threads <= 1024 && block_threads % 32
        == 0 && expected_threads > 0 && expected_threads <= block_threads && expected_threads % 32
        == 0 && all_warp_uniform && (forall|k: int|
        0 <= k < partition_counts.len() ==> (#[trigger] partition_counts[k]) > 0
            && partition_counts[k] % 32 == 0) && spec_sum_u32(partition_counts) == (
    expected_threads as int)
}

/// Executable verified checker for named warpgroup/warp barrier partition exactness.
pub fn check_named_barrier_partition(
    bar_id: u32,
    block_threads: u32,
    expected_threads: u32,
    partition_counts: &Vec<u32>,
    all_warp_uniform: bool,
) -> (res: bool)
    ensures
        res == spec_named_barrier_progress(
            bar_id,
            block_threads,
            expected_threads,
            partition_counts@,
            all_warp_uniform,
        ),
{
    if bar_id == 0 || bar_id >= 16 || block_threads == 0 || block_threads > 1024 || block_threads
        % 32 != 0 || expected_threads == 0 || expected_threads > block_threads || expected_threads
        % 32 != 0 || !all_warp_uniform {
        return false;
    }
    let mut sum: u64 = 0;
    let mut i: usize = 0;
    while i < partition_counts.len()
        invariant
            0 <= i <= partition_counts@.len(),
            sum as int == spec_sum_u32(partition_counts@.subrange(0, i as int)),
            sum <= expected_threads as u64,
            expected_threads <= 1024,
            forall|k: int|
                0 <= k < i ==> (#[trigger] partition_counts@[k]) > 0 && partition_counts@[k] % 32
                    == 0,
        decreases partition_counts@.len() - i,
    {
        let c = partition_counts[i];
        if c == 0 || c % 32 != 0 {
            return false;
        }
        let ghost prev_prefix = partition_counts@.subrange(0, i as int);
        let ghost next_prefix = partition_counts@.subrange(0, (i + 1) as int);
        assert(next_prefix.subrange(0, i as int) =~= prev_prefix);
        if (expected_threads as u64) - sum < (c as u64) {
            proof {
                lemma_sum_exceeds_with_remaining(
                    partition_counts@,
                    i as int,
                    sum as int,
                    expected_threads as int,
                );
            }
            return false;
        }
        sum = sum + (c as u64);
        i = i + 1;
    }
    assert(partition_counts@.subrange(0, partition_counts@.len() as int) =~= partition_counts@);
    sum == (expected_threads as u64)
}

proof fn lemma_sum_exceeds_with_remaining(s: Seq<u32>, idx: int, partial_sum: int, target: int)
    requires
        0 <= idx < s.len(),
        partial_sum == spec_sum_u32(s.subrange(0, idx)),
        partial_sum + (s[idx] as int) > target,
    ensures
        !(forall|k: int| 0 <= k < s.len() ==> (#[trigger] s[k]) > 0 && s[k] % 32 == 0)
            || spec_sum_u32(s) > target,
{
    lemma_sum_monotone_suffix(s, idx + 1);
    assert(s.subrange(0, idx + 1).subrange(0, idx) =~= s.subrange(0, idx));
    assert(spec_sum_u32(s.subrange(0, idx + 1)) == partial_sum + (s[idx] as int));
}

proof fn lemma_sum_monotone_suffix(s: Seq<u32>, k: int)
    requires
        0 <= k <= s.len(),
    ensures
        spec_sum_u32(s) >= spec_sum_u32(s.subrange(0, k)),
    decreases s.len() - k,
{
    if k < s.len() {
        lemma_sum_monotone_suffix(s, k + 1);
        assert(s.subrange(0, k + 1).subrange(0, k) =~= s.subrange(0, k));
        assert(spec_sum_u32(s.subrange(0, k + 1)) == spec_sum_u32(s.subrange(0, k)) + (
        s[k] as int));
    } else {
        assert(s.subrange(0, k) =~= s);
    }
}

/// Computes the circular stage index `iter % stages` for an N-stage `mbarrier` pipeline ring.
pub open spec fn mbarrier_ring_slot(iter: nat, stages: nat) -> nat {
    iter % stages
}

/// Computes the phase parity `(iter / stages) % 2` for an N-stage `mbarrier` pipeline ring.
pub open spec fn mbarrier_ring_phase(iter: nat, stages: nat) -> nat {
    (iter / stages) % 2
}

/// Consecutive uses invert parity. Two wraps can still alias; parity is not an identity.
pub proof fn lemma_mbarrier_ring_slot_phase_alternates(iter: nat, stages: nat)
    requires
        stages >= 1,
    ensures
        mbarrier_ring_slot(iter + stages, stages) == mbarrier_ring_slot(iter, stages),
        mbarrier_ring_phase(iter + stages, stages) != mbarrier_ring_phase(iter, stages),
        (iter + stages) / stages == iter / stages + 1,
{
    let q: int = (iter as int) / (stages as int);
    let r: int = (iter as int) % (stages as int);
    lemma_fundamental_div_mod(iter as int, stages as int);
    assert((iter + stages) as int == (q + 1) * (stages as int) + r) by (nonlinear_arith)
        requires
            (iter as int) == (stages as int) * q + r,
    ;
    lemma_fundamental_div_mod_converse((iter + stages) as int, stages as int, q + 1, r);
    assert(mbarrier_ring_slot(iter + stages, stages) == mbarrier_ring_slot(iter, stages));
    assert(((iter + stages) / stages) == (iter / stages) + 1);
}

/// The third visit to a slot must not consume the first visit's receipt.
pub proof fn lemma_ring_reuses_bit(iter: nat, stages: nat)
    requires
        stages >= 1,
    ensures
        mbarrier_ring_slot(iter + stages + stages, stages) == mbarrier_ring_slot(iter, stages),
        mbarrier_ring_phase(iter + stages + stages, stages) == mbarrier_ring_phase(iter, stages),
        (iter + stages + stages) / stages == iter / stages + 2,
{
    lemma_mbarrier_ring_slot_phase_alternates(iter, stages);
    lemma_mbarrier_ring_slot_phase_alternates(iter + stages, stages);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_warpgroup_barrier_partitions() {
        // 3 warpgroups = 384 threads: 1 TMA producer warpgroup (128) + 2 consumer warpgroups (256).
        assert!(check_named_barrier_partition(
            1,
            384,
            256,
            &vec![128, 128],
            true
        ));
        assert!(check_named_barrier_partition(1, 384, 256, &vec![256], true));
        // bar_id == 0 is reserved for full-CTA BarSync; bar_id >= 16 is out of range.
        assert!(!check_named_barrier_partition(
            0,
            384,
            256,
            &vec![128, 128],
            true
        ));
        assert!(!check_named_barrier_partition(
            16,
            384,
            256,
            &vec![128, 128],
            true
        ));
        // Under-arrival (128 != 256), over-arrival (384 != 256), and non-uniformity must fail.
        assert!(!check_named_barrier_partition(
            1,
            384,
            256,
            &vec![128],
            true
        ));
        assert!(!check_named_barrier_partition(
            1,
            384,
            256,
            &vec![128, 128, 128],
            true
        ));
        assert!(!check_named_barrier_partition(
            1,
            384,
            256,
            &vec![128, 128],
            false
        ));
    }
}
