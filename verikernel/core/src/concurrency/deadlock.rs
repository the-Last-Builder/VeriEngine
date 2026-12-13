//! Verus-verified deadlock-freedom meta-theorem covering CTA barriers, named warpgroup barriers,
//! cluster barriers, N-stage `mbarrier` phase-parity rings, and acyclic cross-rank flag spins.
use crate::ir::AtomicScope;
use vstd::prelude::*;

verus! {

/// Full-CTA barrier epoch obligation (`bar.sync 0`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct CtaBarrierEpoch {
    pub block_threads: u32,
    pub arrived_threads: u32,
    pub uniform_ctx: bool,
    pub divergent_exit: bool,
}

/// Named warpgroup/warp barrier epoch obligation (`bar.sync id, count` / `bar.arrive id, count`).
#[derive(PartialEq, Eq, Debug)]
pub struct NamedBarrierEpoch {
    pub bar_id: u32,
    pub block_threads: u32,
    pub expected_threads: u32,
    pub partition_counts: Vec<u32>,
    pub all_warp_uniform: bool,
}

/// Cluster barrier epoch obligation (`barrier.cluster.arrive` + `barrier.cluster.wait`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct ClusterBarrierEpoch {
    pub cluster_ctas: u32,
    pub arrived_ctas: u32,
    pub uniform_ctx: bool,
}

/// Single `mbarrier` phase-parity and transaction-byte completion obligation.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct MbarrierEpoch {
    pub mb_id: u32,
    pub initialized: bool,
    pub fenced: bool,
    pub active_parity: u8,
    pub waited_parity: u8,
    pub expected_arrivals: u32,
    pub submitted_arrivals: u32,
    pub expected_tx_bytes: u32,
    pub submitted_tx_bytes: u32,
}

/// Cross-rank or intra-rank flag-spin wait edge (`ld.acquire.<scope>` spinning for `st.release.<scope>`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct RankWaitEdge {
    pub waiter_rank: u32,
    pub signaler_rank: u32,
    pub flag_slot: u32,
    pub epoch: u32,
    pub scope: AtomicScope,
    pub has_unconditional_release: bool,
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

/// Well-formedness and progress condition for a full-CTA barrier epoch.
pub open spec fn spec_cta_barrier_progress(ep: CtaBarrierEpoch) -> bool {
    ep.block_threads > 0 && ep.block_threads <= 1024 && ep.block_threads % 32 == 0 && ep.uniform_ctx
        && !ep.divergent_exit && ep.arrived_threads == ep.block_threads
}

/// Well-formedness and progress condition for a named warpgroup barrier (`bar_id < 16`).
pub open spec fn spec_named_barrier_progress(
    bar_id: u32,
    block_threads: u32,
    expected_threads: u32,
    partition_counts: Seq<u32>,
    all_warp_uniform: bool,
) -> bool {
    bar_id < 16 && block_threads > 0 && block_threads <= 1024 && block_threads % 32 == 0
        && expected_threads > 0 && expected_threads <= block_threads && expected_threads % 32 == 0
        && all_warp_uniform && (forall|k: int|
        0 <= k < partition_counts.len() ==> (#[trigger] partition_counts[k]) > 0
            && partition_counts[k] % 32 == 0) && spec_sum_u32(partition_counts) == (
    expected_threads as int)
}

/// Well-formedness and progress condition for a cluster barrier epoch.
pub open spec fn spec_cluster_barrier_progress(ep: ClusterBarrierEpoch) -> bool {
    ep.cluster_ctas >= 1 && ep.uniform_ctx && ep.arrived_ctas == ep.cluster_ctas
}

/// Well-formedness and progress condition for an `mbarrier.try_wait.parity` epoch.
pub open spec fn spec_mbarrier_progress(ep: MbarrierEpoch) -> bool {
    ep.initialized && ep.fenced && (ep.active_parity == 0 || ep.active_parity == 1)
        && ep.active_parity == ep.waited_parity && ep.submitted_arrivals == ep.expected_arrivals
        && ep.submitted_tx_bytes == ep.expected_tx_bytes
}

/// Well-formedness condition for a single rank wait edge against an acyclic potential `level`.
pub open spec fn spec_rank_wait_edge_ok(
    edge: RankWaitEdge,
    world_size: u32,
    level: spec_fn(int) -> int,
) -> bool {
    edge.waiter_rank < world_size && edge.signaler_rank < world_size
        && edge.has_unconditional_release && (edge.waiter_rank == edge.signaler_rank || edge.scope
        == AtomicScope::Sys) && level(edge.signaler_rank as int) < level(edge.waiter_rank as int)
}

/// Returns `true` iff `edges` contains a directed wait edge from `waiter` to `signaler`.
pub open spec fn has_wait_edge(edges: Seq<RankWaitEdge>, waiter: int, signaler: int) -> bool {
    exists|idx: int|
        0 <= idx < edges.len() && (#[trigger] edges[idx]).waiter_rank as int == waiter
            && edges[idx].signaler_rank as int == signaler
}

/// Returns `true` iff step `k -> k + 1` of `path` is a wait edge in `edges`.
pub open spec fn wait_step(edges: Seq<RankWaitEdge>, path: Seq<int>, k: int) -> bool {
    has_wait_edge(edges, path[k], path[k + 1])
}

/// Returns `true` iff `path` (length >= 2) is a valid wait-for cycle (`path[0] == path[last]`,
/// every consecutive step `(path[k], path[k+1])` is an edge in `edges`).
pub open spec fn is_wait_cycle(edges: Seq<RankWaitEdge>, path: Seq<int>) -> bool {
    path.len() >= 2 && path[0] == path[path.len() - 1] && (forall|k: int|
        0 <= k < path.len() - 1 ==> #[trigger] wait_step(edges, path, k))
}

/// Executable verified checker for full-CTA barrier progress.
pub fn check_cta_barrier_progress(ep: &CtaBarrierEpoch) -> (res: bool)
    ensures
        res == spec_cta_barrier_progress(*ep),
{
    ep.block_threads > 0 && ep.block_threads <= 1024 && ep.block_threads % 32 == 0 && ep.uniform_ctx
        && !ep.divergent_exit && ep.arrived_threads == ep.block_threads
}

/// Executable verified checker for named warpgroup barrier partition exactness.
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
    if bar_id >= 16 || block_threads == 0 || block_threads > 1024 || block_threads % 32 != 0
        || expected_threads == 0 || expected_threads > block_threads || expected_threads % 32 != 0
        || !all_warp_uniform {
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
        // Prevent u64 overflow even for arbitrarily long input vectors by bounding sum against expected_threads.
        if (expected_threads as u64) - sum < (c as u64) {
            // Remaining items are >= 0; if all remaining items are valid (>0), sum will strictly exceed expected_threads.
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

/// Executable verified checker for cluster barrier progress.
pub fn check_cluster_barrier_progress(ep: &ClusterBarrierEpoch) -> (res: bool)
    ensures
        res == spec_cluster_barrier_progress(*ep),
{
    ep.cluster_ctas >= 1 && ep.uniform_ctx && ep.arrived_ctas == ep.cluster_ctas
}

/// Executable verified checker for `mbarrier` phase-parity and tx-byte progress.
pub fn check_mbarrier_epoch_progress(ep: &MbarrierEpoch) -> (res: bool)
    ensures
        res == spec_mbarrier_progress(*ep),
{
    ep.initialized && ep.fenced && (ep.active_parity == 0 || ep.active_parity == 1)
        && ep.active_parity == ep.waited_parity && ep.submitted_arrivals == ep.expected_arrivals
        && ep.submitted_tx_bytes == ep.expected_tx_bytes
}

/// Proves that along any valid wait-for walk in an acyclic potential graph, `level` strictly
/// decreases from start to end (`level(path[last]) < level(path[0])`).
proof fn lemma_wait_walk_strictly_decreases(
    edges: Seq<RankWaitEdge>,
    world_size: u32,
    level: spec_fn(int) -> int,
    path: Seq<int>,
)
    requires
        forall|e: int|
            0 <= e < edges.len() ==> #[trigger] spec_rank_wait_edge_ok(edges[e], world_size, level),
        path.len() >= 2,
        forall|k: int| 0 <= k < path.len() - 1 ==> #[trigger] wait_step(edges, path, k),
    ensures
        level(path[path.len() - 1]) < level(path[0]),
    decreases path.len(),
{
    assert(wait_step(edges, path, 0));
    let step_idx = choose|idx: int|
        0 <= idx < edges.len() && (#[trigger] edges[idx]).waiter_rank as int == path[0]
            && edges[idx].signaler_rank as int == path[1];
    assert(spec_rank_wait_edge_ok(edges[step_idx], world_size, level));
    assert(level(path[1]) < level(path[0]));
    if path.len() > 2 {
        let tail = path.subrange(1, path.len() as int);
        assert forall|k: int| 0 <= k < tail.len() - 1 implies #[trigger] wait_step(
            edges,
            tail,
            k,
        ) by {
            assert(wait_step(edges, path, k + 1));
            assert(tail[k] == path[k + 1]);
            assert(tail[k + 1] == path[k + 2]);
        };
        lemma_wait_walk_strictly_decreases(edges, world_size, level, tail);
    }
}

/// Proves that an acyclic potential ordering over cross-rank wait edges admits zero wait cycles.
pub proof fn lemma_acyclic_wait_graph_has_no_cycle(
    edges: Seq<RankWaitEdge>,
    world_size: u32,
    level: spec_fn(int) -> int,
    path: Seq<int>,
)
    requires
        forall|e: int|
            0 <= e < edges.len() ==> #[trigger] spec_rank_wait_edge_ok(edges[e], world_size, level),
    ensures
        !is_wait_cycle(edges, path),
{
    if is_wait_cycle(edges, path) {
        lemma_wait_walk_strictly_decreases(edges, world_size, level, path);
        assert(level(path[path.len() - 1]) < level(path[0]));
        assert(path[0] == path[path.len() - 1]);
    }
}

/// Complete Wait-Graph Deadlock-Freedom predicate combining CTA, named warpgroup, cluster,
/// `mbarrier`, and cross-rank flag-spin progress.
pub open spec fn all_waits_deadlock_free(
    cta_epochs: Seq<CtaBarrierEpoch>,
    named_epochs: Seq<NamedBarrierEpoch>,
    cluster_epochs: Seq<ClusterBarrierEpoch>,
    mb_epochs: Seq<MbarrierEpoch>,
    rank_edges: Seq<RankWaitEdge>,
    world_size: u32,
) -> bool {
    (forall|i: int|
        0 <= i < cta_epochs.len() ==> #[trigger] spec_cta_barrier_progress(cta_epochs[i])) && (
    forall|i: int|
        0 <= i < named_epochs.len() ==> #[trigger] spec_named_barrier_progress(
            named_epochs[i].bar_id,
            named_epochs[i].block_threads,
            named_epochs[i].expected_threads,
            named_epochs[i].partition_counts@,
            named_epochs[i].all_warp_uniform,
        )) && (forall|i: int|
        0 <= i < cluster_epochs.len() ==> #[trigger] spec_cluster_barrier_progress(
            cluster_epochs[i],
        )) && (forall|i: int|
        0 <= i < mb_epochs.len() ==> #[trigger] spec_mbarrier_progress(mb_epochs[i])) && (forall|
        e: int,
    |
        0 <= e < rank_edges.len() ==> (#[trigger] rank_edges[e]).has_unconditional_release && (
        rank_edges[e].waiter_rank == rank_edges[e].signaler_rank || rank_edges[e].scope
            == AtomicScope::Sys)) && (forall|path: Seq<int>|
        !#[trigger] is_wait_cycle(rank_edges, path))
}

/// Main Deadlock-Freedom Meta-Theorem:
/// Whenever every CTA barrier, named warpgroup barrier partition, cluster barrier, `mbarrier`
/// epoch, and cross-rank flag-spin wait edge satisfies its well-formedness & acyclic-potential
/// obligation, every wait in the program is deadlock-free with zero cyclic wait dependencies.
pub proof fn lemma_well_formed_waits_imply_deadlock_free(
    cta_epochs: Seq<CtaBarrierEpoch>,
    named_epochs: Seq<NamedBarrierEpoch>,
    cluster_epochs: Seq<ClusterBarrierEpoch>,
    mb_epochs: Seq<MbarrierEpoch>,
    rank_edges: Seq<RankWaitEdge>,
    world_size: u32,
    level: spec_fn(int) -> int,
)
    requires
        forall|i: int|
            0 <= i < cta_epochs.len() ==> #[trigger] spec_cta_barrier_progress(cta_epochs[i]),
        forall|i: int|
            0 <= i < named_epochs.len() ==> #[trigger] spec_named_barrier_progress(
                named_epochs[i].bar_id,
                named_epochs[i].block_threads,
                named_epochs[i].expected_threads,
                named_epochs[i].partition_counts@,
                named_epochs[i].all_warp_uniform,
            ),
        forall|i: int|
            0 <= i < cluster_epochs.len() ==> #[trigger] spec_cluster_barrier_progress(
                cluster_epochs[i],
            ),
        forall|i: int| 0 <= i < mb_epochs.len() ==> #[trigger] spec_mbarrier_progress(mb_epochs[i]),
        forall|e: int|
            0 <= e < rank_edges.len() ==> #[trigger] spec_rank_wait_edge_ok(
                rank_edges[e],
                world_size,
                level,
            ),
    ensures
        all_waits_deadlock_free(
            cta_epochs,
            named_epochs,
            cluster_epochs,
            mb_epochs,
            rank_edges,
            world_size,
        ),
{
    assert forall|e: int| 0 <= e < rank_edges.len() implies (
    #[trigger] rank_edges[e]).has_unconditional_release && (rank_edges[e].waiter_rank
        == rank_edges[e].signaler_rank || rank_edges[e].scope == AtomicScope::Sys) by {
        assert(spec_rank_wait_edge_ok(rank_edges[e], world_size, level));
    };
    assert forall|path: Seq<int>| !#[trigger] is_wait_cycle(rank_edges, path) by {
        lemma_acyclic_wait_graph_has_no_cycle(rank_edges, world_size, level, path);
    };
}

} // verus!
