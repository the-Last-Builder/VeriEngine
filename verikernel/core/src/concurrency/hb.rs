//! Verus-verified scoped multi-proxy happens-before memory model and Data-Race-Freedom (DRF)
//! meta-theorem for `verikernel-core`.
use crate::ir::{AtomicOp, AtomicScope};
#[cfg(verus_only)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse};
use vstd::prelude::*;

verus! {

/// Logical execution actor across multi-GPU ranks, CTAs, and threads.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct ActorId {
    pub rank: u32,
    pub cta: u32,
    pub thread: u32,
}

/// Hardware memory proxy executing an access (generic thread, async shared, TMA bulk, or warpgroup MMA).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ProxyKind {
    Generic,
    AsyncShared,
    TensorMapBulk,
    WarpgroupMma,
}

/// Memory address space distinguishing global memory, CTA-local shared memory, and cluster shared memory.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum MemSpace {
    Global,
    SharedCta(u32),
    SharedCluster(u32),
}

/// Concrete byte-range memory event in an execution trace.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct MemEvent {
    pub actor: ActorId,
    pub proxy: ProxyKind,
    pub space: MemSpace,
    pub byte_start: i64,
    pub byte_end: i64,
    pub is_write: bool,
    pub atomic: Option<(AtomicOp, AtomicScope)>,
}

/// Returns `true` iff synchronization scope `scope` covers communication between `a` and `b`.
///
/// Crucially, `AtomicScope::Gpu` only orders actors within the same rank (`a.rank == b.rank`);
/// cross-rank communication (`a.rank != b.rank`) strictly requires `AtomicScope::Sys`.
pub open spec fn scope_covers_actors(scope: AtomicScope, a: ActorId, b: ActorId) -> bool {
    match scope {
        AtomicScope::Cta => a.rank == b.rank && a.cta == b.cta,
        AtomicScope::Cluster => a.rank == b.rank,
        AtomicScope::Gpu => a.rank == b.rank,
        AtomicScope::Sys => true,
    }
}

/// Executable mirror of [`scope_covers_actors`].
pub fn exec_scope_covers_actors(scope: AtomicScope, a: ActorId, b: ActorId) -> (res: bool)
    ensures
        res == scope_covers_actors(scope, a, b),
{
    match scope {
        AtomicScope::Cta => a.rank == b.rank && a.cta == b.cta,
        AtomicScope::Cluster => a.rank == b.rank,
        AtomicScope::Gpu => a.rank == b.rank,
        AtomicScope::Sys => true,
    }
}

/// Half-open byte-interval overlap `[s1, e1) ∩ [s2, e2) != ∅`.
pub open spec fn ranges_overlap(s1: int, e1: int, s2: int, e2: int) -> bool {
    s1 < e2 && s2 < e1
}

/// Half-open byte-interval disjointness `[s1, e1) ∩ [s2, e2) == ∅`.
pub open spec fn ranges_disjoint(s1: int, e1: int, s2: int, e2: int) -> bool {
    e1 <= s2 || e2 <= s1
}

/// Returns `true` when both events are identical-width commutative atomics on the exact same
/// byte range whose minimum synchronization scope covers both actors.
pub open spec fn compatible_commutative_atomics(e1: MemEvent, e2: MemEvent) -> bool {
    e1.byte_start == e2.byte_start && e1.byte_end == e2.byte_end && match (e1.atomic, e2.atomic) {
        (Some((op1, sc1)), Some((op2, sc2))) => {
            op1.spec_is_commutative() && op1 == op2 && scope_covers_actors(
                spec_min_scope(sc1, sc2),
                e1.actor,
                e2.actor,
            )
        },
        _ => false,
    }
}

/// Pure specification minimum of two memory synchronization scopes.
pub open spec fn spec_min_scope(a: AtomicScope, b: AtomicScope) -> AtomicScope {
    match (a, b) {
        (AtomicScope::Cta, _) | (_, AtomicScope::Cta) => AtomicScope::Cta,
        (AtomicScope::Cluster, _) | (_, AtomicScope::Cluster) => AtomicScope::Cluster,
        (AtomicScope::Gpu, _) | (_, AtomicScope::Gpu) => AtomicScope::Gpu,
        (AtomicScope::Sys, AtomicScope::Sys) => AtomicScope::Sys,
    }
}

/// Conflict relation: two memory events conflict iff they target the same space with overlapping
/// byte intervals, at least one is a write, and they are not compatible scoped commutative atomics.
pub open spec fn events_conflict(e1: MemEvent, e2: MemEvent) -> bool {
    e1.space == e2.space && ranges_overlap(
        e1.byte_start as int,
        e1.byte_end as int,
        e2.byte_start as int,
        e2.byte_end as int,
    ) && (e1.is_write || e2.is_write) && !compatible_commutative_atomics(e1, e2)
}

/// Executable exact equality on [`MemSpace`].
fn exec_mem_space_eq(a: MemSpace, b: MemSpace) -> (res: bool)
    ensures
        res == (a == b),
{
    match (a, b) {
        (MemSpace::Global, MemSpace::Global) => true,
        (MemSpace::SharedCta(x), MemSpace::SharedCta(y)) => x == y,
        (MemSpace::SharedCluster(x), MemSpace::SharedCluster(y)) => x == y,
        _ => false,
    }
}

/// Executable exact equality on [`AtomicOp`].
fn exec_atomic_op_eq(a: AtomicOp, b: AtomicOp) -> (res: bool)
    ensures
        res == (a == b),
{
    matches!(
        (a, b),
        (AtomicOp::Add, AtomicOp::Add)
            | (AtomicOp::Min, AtomicOp::Min)
            | (AtomicOp::Max, AtomicOp::Max)
            | (AtomicOp::And, AtomicOp::And)
            | (AtomicOp::Or, AtomicOp::Or)
            | (AtomicOp::Xor, AtomicOp::Xor)
            | (AtomicOp::Exch, AtomicOp::Exch)
            | (AtomicOp::Cas, AtomicOp::Cas)
            | (AtomicOp::Inc, AtomicOp::Inc)
            | (AtomicOp::Dec, AtomicOp::Dec)
    )
}

/// Executable exact mirror of [`spec_min_scope`].
fn exec_min_scope(a: AtomicScope, b: AtomicScope) -> (res: AtomicScope)
    ensures
        res == spec_min_scope(a, b),
{
    match (a, b) {
        (AtomicScope::Cta, _) | (_, AtomicScope::Cta) => AtomicScope::Cta,
        (AtomicScope::Cluster, _) | (_, AtomicScope::Cluster) => AtomicScope::Cluster,
        (AtomicScope::Gpu, _) | (_, AtomicScope::Gpu) => AtomicScope::Gpu,
        (AtomicScope::Sys, AtomicScope::Sys) => AtomicScope::Sys,
    }
}

/// Executable mirror of [`events_conflict`].
pub fn exec_events_conflict(e1: MemEvent, e2: MemEvent) -> (res: bool)
    ensures
        res == events_conflict(e1, e2),
{
    if !exec_mem_space_eq(e1.space, e2.space) {
        return false;
    }
    if !(e1.byte_start < e2.byte_end && e2.byte_start < e1.byte_end) {
        return false;
    }
    if !e1.is_write && !e2.is_write {
        return false;
    }
    if e1.byte_start == e2.byte_start && e1.byte_end == e2.byte_end {
        if let (Some((op1, sc1)), Some((op2, sc2))) = (e1.atomic, e2.atomic) {
            let min_sc = exec_min_scope(sc1, sc2);
            if op1.is_commutative() && exec_atomic_op_eq(op1, op2) && exec_scope_covers_actors(
                min_sc,
                e1.actor,
                e2.actor,
            ) {
                return false;
            }
        }
    }
    true
}

/// Strict partial order predicate over event indices `0..n`.
pub open spec fn is_strict_partial_order(n: int, hb: spec_fn(int, int) -> bool) -> bool {
    (forall|i: int| 0 <= i < n ==> !#[trigger] hb(i, i)) && (forall|i: int, j: int, k: int|
        0 <= i < n && 0 <= j < n && 0 <= k < n && #[trigger] hb(i, j) && #[trigger] hb(j, k) ==> hb(
            i,
            k,
        ))
}

/// Pairwise discharge condition corresponding directly to `verikernel-core`'s VC obligations:
/// every distinct event pair in the same space is either ordered by happens-before, spatially
/// byte-disjoint (`SharedAccessDisjoint` / `GlobalAccessDisjoint`), read-only, or compatible
/// scoped commutative atomics.
pub open spec fn pair_discharged(
    events: Seq<MemEvent>,
    hb: spec_fn(int, int) -> bool,
    i: int,
    j: int,
) -> bool {
    events[i].space != events[j].space || hb(i, j) || hb(j, i) || ranges_disjoint(
        events[i].byte_start as int,
        events[i].byte_end as int,
        events[j].byte_start as int,
        events[j].byte_end as int,
    ) || (!events[i].is_write && !events[j].is_write) || compatible_commutative_atomics(
        events[i],
        events[j],
    )
}

/// Data-Race-Freedom (`DRF`): every distinct pair of conflicting events in `events` is totally
/// ordered by `hb`.
pub open spec fn trace_is_drf(events: Seq<MemEvent>, hb: spec_fn(int, int) -> bool) -> bool {
    forall|i: int, j: int|
        0 <= i < events.len() && 0 <= j < events.len() && i != j && #[trigger] events_conflict(
            events[i],
            events[j],
        ) ==> hb(i, j) || hb(j, i)
}

/// Proves that `.gpu` scope never covers cross-rank actors (`r1 != r2`), while `.sys` does.
pub proof fn lemma_gpu_scope_insufficient_cross_rank(a: ActorId, b: ActorId)
    requires
        a.rank != b.rank,
    ensures
        !scope_covers_actors(AtomicScope::Gpu, a, b),
        scope_covers_actors(AtomicScope::Sys, a, b),
{
}

/// Proves that a strict partial order is asymmetric (`hb(i, j) ==> !hb(j, i)`).
pub proof fn lemma_strict_partial_order_asymmetric(
    n: int,
    hb: spec_fn(int, int) -> bool,
    i: int,
    j: int,
)
    requires
        is_strict_partial_order(n, hb),
        0 <= i < n,
        0 <= j < n,
        hb(i, j),
    ensures
        !hb(j, i),
{
    if hb(j, i) {
        assert(hb(i, i));
    }
}

/// Proves 3-hop happens-before composition across CTA, named warpgroup, or cluster barrier epochs.
pub proof fn lemma_barrier_orders_phases(
    n: int,
    hb: spec_fn(int, int) -> bool,
    access_before: int,
    bar_arrive: int,
    bar_wait: int,
    access_after: int,
)
    requires
        is_strict_partial_order(n, hb),
        0 <= access_before < n,
        0 <= bar_arrive < n,
        0 <= bar_wait < n,
        0 <= access_after < n,
        hb(access_before, bar_arrive),
        hb(bar_arrive, bar_wait),
        hb(bar_wait, access_after),
    ensures
        hb(access_before, access_after),
{
    assert(hb(access_before, bar_wait));
    assert(hb(access_before, access_after));
}

/// Proves `cp.async` FIFO wait-group ordering: when `group_idx + max_pending < total_committed`,
/// the committed group has retired at `wait_evt`, ordering its async shared write before any
/// post-barrier reader `read_evt`.
pub proof fn lemma_cp_async_group_ordered(
    n: int,
    hb: spec_fn(int, int) -> bool,
    group_idx: nat,
    total_committed: nat,
    max_pending: nat,
    async_write: int,
    wait_evt: int,
    bar_evt: int,
    read_evt: int,
)
    requires
        is_strict_partial_order(n, hb),
        0 <= async_write < n,
        0 <= wait_evt < n,
        0 <= bar_evt < n,
        0 <= read_evt < n,
        group_idx + max_pending < total_committed,
        group_idx + max_pending < total_committed ==> hb(async_write, wait_evt),
        hb(wait_evt, bar_evt),
        hb(bar_evt, read_evt),
    ensures
        hb(async_write, read_evt),
{
    assert(hb(async_write, wait_evt));
    assert(hb(async_write, bar_evt));
    assert(hb(async_write, read_evt));
}

/// Proves async-proxy fence + FIFO wait-group ordering for Hopper `wgmma.mma_async` and TMA S2G:
/// 1. `generic_write -> proxy_fence -> async_read` orders generic writes before proxy reads.
/// 2. `async_read (group g) -> wait_group(max_pending) -> next_write` prevents WAR hazards when
///    `g + max_pending < total_committed`.
pub proof fn lemma_async_proxy_fence_and_wait_group_orders(
    n: int,
    hb: spec_fn(int, int) -> bool,
    group_idx: nat,
    total_committed: nat,
    max_pending: nat,
    generic_write: int,
    proxy_fence: int,
    async_read: int,
    wait_group: int,
    next_write: int,
)
    requires
        is_strict_partial_order(n, hb),
        0 <= generic_write < n,
        0 <= proxy_fence < n,
        0 <= async_read < n,
        0 <= wait_group < n,
        0 <= next_write < n,
        group_idx + max_pending < total_committed,
        hb(generic_write, proxy_fence),
        hb(proxy_fence, async_read),
        group_idx + max_pending < total_committed ==> hb(async_read, wait_group),
        hb(wait_group, next_write),
    ensures
        hb(generic_write, async_read),
        hb(async_read, next_write),
        hb(generic_write, next_write),
{
    assert(hb(generic_write, async_read));
    assert(hb(async_read, wait_group));
    assert(hb(async_read, next_write));
    assert(hb(generic_write, next_write));
}

/// Computes the circular stage index `iter % stages` for an N-stage `mbarrier` pipeline ring.
pub open spec fn mbarrier_ring_slot(iter: nat, stages: nat) -> nat {
    iter % stages
}

/// Computes the phase parity `(iter / stages) % 2` for an N-stage `mbarrier` pipeline ring.
pub open spec fn mbarrier_ring_phase(iter: nat, stages: nat) -> nat {
    (iter / stages) % 2
}

/// Proves that consecutive wraps onto the same `mbarrier` ring slot (`iter` and `iter + stages`)
/// land on the exact same slot with strictly opposite phase parities (preventing premature
/// consumer reuse across ring wraps).
pub proof fn lemma_mbarrier_ring_slot_phase_alternates(iter: nat, stages: nat)
    requires
        stages >= 1,
    ensures
        mbarrier_ring_slot(iter + stages, stages) == mbarrier_ring_slot(iter, stages),
        mbarrier_ring_phase(iter + stages, stages) != mbarrier_ring_phase(iter, stages),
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

/// Proves scoped cross-actor release-acquire ordering: when `scope` covers `(writer, reader)`,
/// `write -> release -> acquire -> read` implies `hb(write, read)`.
pub proof fn lemma_release_acquire_orders_when_scope_covers(
    n: int,
    hb: spec_fn(int, int) -> bool,
    scope: AtomicScope,
    writer: ActorId,
    reader: ActorId,
    write_evt: int,
    rel_evt: int,
    acq_evt: int,
    read_evt: int,
)
    requires
        is_strict_partial_order(n, hb),
        0 <= write_evt < n,
        0 <= rel_evt < n,
        0 <= acq_evt < n,
        0 <= read_evt < n,
        scope_covers_actors(scope, writer, reader),
        hb(write_evt, rel_evt),
        scope_covers_actors(scope, writer, reader) ==> hb(rel_evt, acq_evt),
        hb(acq_evt, read_evt),
    ensures
        hb(write_evt, read_evt),
{
    assert(hb(rel_evt, acq_evt));
    assert(hb(write_evt, acq_evt));
    assert(hb(write_evt, read_evt));
}

/// Main Data-Race-Freedom (DRF) Meta-Theorem:
/// If `hb` is a strict partial order over `events` and every distinct pair `(i, j)` satisfies
/// [`pair_discharged`] (established by `verikernel-core`'s synchronization protocol rules +
/// dual-SMT spatial disjointness discharge), then the execution trace is Data-Race-Free.
pub proof fn lemma_protocol_and_disjointness_imply_drf(
    events: Seq<MemEvent>,
    hb: spec_fn(int, int) -> bool,
)
    requires
        is_strict_partial_order(events.len() as int, hb),
        forall|i: int, j: int|
            0 <= i < events.len() && 0 <= j < events.len() && i != j ==> #[trigger] pair_discharged(
                events,
                hb,
                i,
                j,
            ),
    ensures
        trace_is_drf(events, hb),
{
    assert forall|i: int, j: int|
        0 <= i < events.len() && 0 <= j < events.len() && i != j && #[trigger] events_conflict(
            events[i],
            events[j],
        ) implies hb(i, j) || hb(j, i) by {
        assert(pair_discharged(events, hb, i, j));
        assert(events[i].space == events[j].space);
        assert(!ranges_disjoint(
            events[i].byte_start as int,
            events[i].byte_end as int,
            events[j].byte_start as int,
            events[j].byte_end as int,
        ));
        assert(events[i].is_write || events[j].is_write);
        assert(!compatible_commutative_atomics(events[i], events[j]));
    };
}

} // verus!
