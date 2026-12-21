//! Hint-guided `ReadsFrom` affine generation-lag happens-before, data-visibility
//! (`full[slot]`), anti-dependency safe slot reuse (`empty[slot]` across arbitrary
//! generation wraparounds), and deadlock-free phase parity progression across
//! asymmetric `MbarrierRing::{producer_loop, consumer_loop}` warpgroups.
use crate::concurrency::*;
use verikernel_format::hint::ReadsFrom;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase::{self, *};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

pub use super::reads_from_trace::check_asymmetric_ring_trace;

verus! {

/// Configuration of an asymmetric producer/consumer `MbarrierRing` guided by a
/// `ReadsFrom` hint (`consumer_gen = stride * producer_gen + offset`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct AsymmetricRingConfig {
    pub stages: u32,
    pub producer_wgs: u32,
    pub consumer_wgs: u32,
    pub full_expected_arrivals: u32,
    pub empty_expected_arrivals: u32,
    pub tx_bytes: u32,
    pub producer_trips: u64,
    pub consumer_trips: u64,
    pub reads_from: ReadsFrom,
}

/// Explicit rejection reasons for malformed `ReadsFrom` hints or unsafe ring traces.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ReadsFromError {
    NonPositiveStride { stride: i32 },
    NegativeOffset { offset: i32 },
    SelfReferentialSite,
    InvalidTripCounts,
    ConsumerGenOutOfBounds { producer_gen: u64 },
    InvalidStages { stages: u32 },
    EmptyWarpgroupPartition,
    InvalidBarrierCounts,
    InvalidTxBytes,
    MissingBarrierInit,
    InvalidSlot { slot: usize },
    WrongSlot { iter: u64, expected_slot: usize, actual_slot: usize },
    WrongEmptyWaitParity { iter: u64, expected: u32, actual: u32 },
    WrongFullWaitParity { iter: u64, expected: u32, actual: u32 },
    SlotNotReadyForProducer { slot: usize, expected_gen: u64 },
    EmptyNotAcquired { slot: usize },
    SlotNotFilledForConsumer { slot: usize, expected_gen: u64 },
    ConsumerReadNotAllowed { slot: usize },
    ConsumerReadNotCompleted { slot: usize },
    AffineGenMismatch { producer_iter: u64, expected_consumer_gen: u64, actual_consumer_gen: u64 },
    CursorOrderViolation { expected_cursor: u64, actual_cursor: u64 },
    BarrierPhaseFailed { slot: usize },
    UnfinishedRing { produced: u64, released: u64, expected_trips: u64 },
}

/// Per-slot monotonic lifecycle across asymmetric `producer_loop` and `consumer_loop`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SlotEpochState {
    /// Free for producer wrap generation `next_gen`; every prior generation `< next_gen`
    /// on this slot has completed consumer read and `empty[slot]` arrival.
    Idle { next_gen: u64 },
    /// Producer `mbarrier.try_wait.parity` on `empty[slot]` succeeded for `epoch`.
    EmptyAcquired { epoch: u64 },
    /// Producer funded `full[slot]` with `tx_bytes` for `epoch`.
    FullReady { epoch: u64, tx_bytes: u32 },
    /// Consumer observed `full[slot]` for `(epoch, consumer_gen)`; awaiting read and `empty[slot]` release.
    Consuming { epoch: u64, consumer_gen: u64, read_done: bool },
}

/// Observable producer/consumer event in an asymmetric `MbarrierRing` trace.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum RingEvent {
    /// Producer waits on `empty[slot]` with parity `((iter / stages) + 1) % 2`
    /// (matching `MbarrierRing::producer_loop` initial `parity = 1`).
    ProducerWaitEmpty { iter: u64, slot: usize, parity: u32 },
    /// Producer issues async transfer and arrives on `full[slot]` with `tx_bytes`.
    ProducerFill { iter: u64, slot: usize, arrivals: u32, tx_bytes: u32 },
    /// Consumer waits on `full[slot]` with parity `(iter / stages) % 2`
    /// (matching `MbarrierRing::consumer_loop` initial `parity = 0`).
    ConsumerWaitFull { producer_iter: u64, consumer_gen: u64, slot: usize, parity: u32 },
    /// Consumer reads shared slot after `full[slot]` observation.
    ConsumerRead { producer_iter: u64, consumer_gen: u64, slot: usize },
    /// Consumers arrive on `empty[slot]` after completing reads of `slot`.
    ConsumerReleaseEmpty { producer_iter: u64, consumer_gen: u64, slot: usize, arrivals: u32 },
}

/// Verified summary returned once all producer and consumer trips drain cleanly.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct VerifiedRingSummary {
    pub producer_trips: u64,
    pub consumer_reads: u64,
    pub max_slot_wraps: u64,
    pub stages: u32,
}

/// Ghost happens-before timestamp table recording trace indices per producer generation.
pub ghost struct RingHappensBefore {
    pub wait_empty_at: Map<nat, nat>,
    pub fill_at: Map<nat, nat>,
    pub wait_full_at: Map<nat, nat>,
    pub read_at: Map<nat, nat>,
    pub release_empty_at: Map<nat, nat>,
}

/// Affine consumer generation mapped by a `ReadsFrom` hint: `stride * producer_gen + offset`.
pub open spec fn spec_affine_consumer_gen(producer_gen: int, stride: int, offset: int) -> int {
    stride * producer_gen + offset
}

/// Producer `empty[slot]` wait parity matching `MbarrierRing::producer_loop` (starts at `1`).
pub open spec fn spec_producer_empty_wait_parity(iter: nat, stages: nat) -> nat {
    (iter / stages + 1) % 2
}

/// Consumer `full[slot]` wait parity matching `MbarrierRing::consumer_loop` (starts at `0`).
pub open spec fn spec_consumer_full_wait_parity(iter: nat, stages: nat) -> nat {
    mbarrier_ring_phase(iter, stages)
}

/// Well-formedness of an affine `ReadsFrom` hint over `producer_trips` and `consumer_trips`.
pub open spec fn spec_reads_from_well_formed(
    hint: ReadsFrom,
    producer_trips: nat,
    consumer_trips: nat,
) -> bool {
    &&& hint.generation_stride > 0
    &&& hint.generation_offset >= 0
    &&& (hint.producer_statement != hint.consumer_statement || hint.producer_scope
        != hint.consumer_scope)
    &&& producer_trips >= 1
    &&& consumer_trips >= 1
    &&& forall|p: int|
        0 <= p < (producer_trips as int) ==> 0 <= #[trigger] spec_affine_consumer_gen(
            p,
            hint.generation_stride as int,
            hint.generation_offset as int,
        ) < (consumer_trips as int)
}

/// Static legality of an asymmetric producer/consumer `MbarrierRing` configuration.
pub open spec fn spec_asymmetric_ring_config_valid(cfg: &AsymmetricRingConfig) -> bool {
    &&& cfg.stages >= 2
    &&& cfg.producer_wgs >= 1 && cfg.consumer_wgs >= 1
    &&& 0 < cfg.full_expected_arrivals <= 1048575
    &&& 0 < cfg.empty_expected_arrivals <= 1048575
    &&& 0 < cfg.tx_bytes <= 1048575
    &&& cfg.producer_trips < u64::MAX
    &&& spec_reads_from_well_formed(
        cfg.reads_from,
        cfg.producer_trips as nat,
        cfg.consumer_trips as nat,
    )
}

/// Complete happens-before, data-visibility (`full[slot]`), and anti-dependency slot-reuse
/// (`empty[slot]`) soundness predicate across all `producer_trips` generations, binding every
/// witness index directly to its concrete `RingEvent` in `trace`.
pub open spec fn spec_ring_happens_before_complete(
    cfg: &AsymmetricRingConfig,
    trace: Seq<RingEvent>,
    hb: RingHappensBefore,
) -> bool {
    let n = cfg.stages as nat;
    let trips = cfg.producer_trips as nat;
    &&& forall|p: nat|
        p < trips ==> {
            let slot = mbarrier_ring_slot(p, n) as usize;
            let cgen = spec_affine_consumer_gen(
                p as int,
                cfg.reads_from.generation_stride as int,
                cfg.reads_from.generation_offset as int,
            ) as u64;
            &&& #[trigger] hb.wait_empty_at.contains_key(p)
            &&& hb.fill_at.contains_key(p)
            &&& hb.wait_full_at.contains_key(p)
            &&& hb.read_at.contains_key(p)
            &&& hb.release_empty_at.contains_key(p)
            &&& hb.wait_empty_at[p] < hb.fill_at[p]
            &&& hb.fill_at[p] < hb.wait_full_at[p]
            &&& hb.wait_full_at[p] < hb.read_at[p]
            &&& hb.read_at[p] < hb.release_empty_at[p]
            &&& hb.release_empty_at[p] < trace.len()
            &&& trace[hb.wait_empty_at[p] as int] == (RingEvent::ProducerWaitEmpty {
                iter: p as u64,
                slot,
                parity: spec_producer_empty_wait_parity(p, n) as u32,
            })
            &&& trace[hb.fill_at[p] as int] == (RingEvent::ProducerFill {
                iter: p as u64,
                slot,
                arrivals: cfg.full_expected_arrivals,
                tx_bytes: cfg.tx_bytes,
            })
            &&& trace[hb.wait_full_at[p] as int] == (RingEvent::ConsumerWaitFull {
                producer_iter: p as u64,
                consumer_gen: cgen,
                slot,
                parity: spec_consumer_full_wait_parity(p, n) as u32,
            })
            &&& trace[hb.read_at[p] as int] == (RingEvent::ConsumerRead {
                producer_iter: p as u64,
                consumer_gen: cgen,
                slot,
            })
            &&& trace[hb.release_empty_at[p] as int] == (RingEvent::ConsumerReleaseEmpty {
                producer_iter: p as u64,
                consumer_gen: cgen,
                slot,
                arrivals: cfg.empty_expected_arrivals,
            })
        }
    &&& forall|p: nat|
        n <= p < trips ==> {
            let prev = (p - n) as nat;
            &&& #[trigger] hb.wait_empty_at[p] < hb.fill_at[p]
            &&& hb.read_at[prev] < hb.release_empty_at[prev]
            &&& hb.release_empty_at[prev] < hb.wait_empty_at[p]
        }
}

#[verifier::opaque]
pub(crate) open spec fn ev_is_wait_empty(
    cfg: &AsymmetricRingConfig,
    ev: RingEvent,
    p: nat,
) -> bool {
    ev == (RingEvent::ProducerWaitEmpty {
        iter: p as u64,
        slot: mbarrier_ring_slot(p, cfg.stages as nat) as usize,
        parity: spec_producer_empty_wait_parity(p, cfg.stages as nat) as u32,
    })
}

#[verifier::opaque]
pub(crate) open spec fn ev_is_fill(cfg: &AsymmetricRingConfig, ev: RingEvent, p: nat) -> bool {
    ev == (RingEvent::ProducerFill {
        iter: p as u64,
        slot: mbarrier_ring_slot(p, cfg.stages as nat) as usize,
        arrivals: cfg.full_expected_arrivals,
        tx_bytes: cfg.tx_bytes,
    })
}

#[verifier::opaque]
pub(crate) open spec fn ev_is_wait_full(cfg: &AsymmetricRingConfig, ev: RingEvent, p: nat) -> bool {
    ev == (RingEvent::ConsumerWaitFull {
        producer_iter: p as u64,
        consumer_gen: spec_affine_consumer_gen(
            p as int,
            cfg.reads_from.generation_stride as int,
            cfg.reads_from.generation_offset as int,
        ) as u64,
        slot: mbarrier_ring_slot(p, cfg.stages as nat) as usize,
        parity: spec_consumer_full_wait_parity(p, cfg.stages as nat) as u32,
    })
}

#[verifier::opaque]
pub(crate) open spec fn ev_is_read(cfg: &AsymmetricRingConfig, ev: RingEvent, p: nat) -> bool {
    ev == (RingEvent::ConsumerRead {
        producer_iter: p as u64,
        consumer_gen: spec_affine_consumer_gen(
            p as int,
            cfg.reads_from.generation_stride as int,
            cfg.reads_from.generation_offset as int,
        ) as u64,
        slot: mbarrier_ring_slot(p, cfg.stages as nat) as usize,
    })
}

#[verifier::opaque]
pub(crate) open spec fn ev_is_release_empty(
    cfg: &AsymmetricRingConfig,
    ev: RingEvent,
    p: nat,
) -> bool {
    ev == (RingEvent::ConsumerReleaseEmpty {
        producer_iter: p as u64,
        consumer_gen: spec_affine_consumer_gen(
            p as int,
            cfg.reads_from.generation_stride as int,
            cfg.reads_from.generation_offset as int,
        ) as u64,
        slot: mbarrier_ring_slot(p, cfg.stages as nat) as usize,
        arrivals: cfg.empty_expected_arrivals,
    })
}

/// Positive affine stride makes the `ReadsFrom` generation map strictly monotone.
pub proof fn lemma_affine_reads_from_monotone(p1: int, p2: int, stride: int, offset: int)
    requires
        stride > 0,
        p1 < p2,
    ensures
        spec_affine_consumer_gen(p1, stride, offset) < spec_affine_consumer_gen(p2, stride, offset),
{
    assert(stride * p1 < stride * p2) by (nonlinear_arith)
        requires
            stride > 0,
            p1 < p2,
    ;
}

/// Positive affine stride guarantees no two distinct producer generations alias to the
/// same consumer generation.
pub proof fn lemma_affine_reads_from_injective(p1: int, p2: int, stride: int, offset: int)
    requires
        stride > 0,
        spec_affine_consumer_gen(p1, stride, offset) == spec_affine_consumer_gen(
            p2,
            stride,
            offset,
        ),
    ensures
        p1 == p2,
{
    if p1 < p2 {
        lemma_affine_reads_from_monotone(p1, p2, stride, offset);
    } else if p2 < p1 {
        lemma_affine_reads_from_monotone(p2, p1, stride, offset);
    }
}

/// Producer `empty[slot]` and consumer `full[slot]` wait parities are exact duals on every
/// iteration, invert on every wrap `iter + stages`, and return on `iter + 2 * stages` while
/// the monotonic slot generation strictly advances.
pub proof fn lemma_producer_consumer_parities_dual(iter: nat, stages: nat)
    requires
        stages >= 1,
    ensures
        spec_producer_empty_wait_parity(iter, stages) != spec_consumer_full_wait_parity(
            iter,
            stages,
        ),
        spec_producer_empty_wait_parity(iter + stages, stages) != spec_producer_empty_wait_parity(
            iter,
            stages,
        ),
        spec_consumer_full_wait_parity(iter + stages, stages) != spec_consumer_full_wait_parity(
            iter,
            stages,
        ),
        spec_producer_empty_wait_parity(iter + stages + stages, stages)
            == spec_producer_empty_wait_parity(iter, stages),
        (iter + stages + stages) / stages == iter / stages + 2,
{
    lemma_mbarrier_ring_slot_phase_alternates(iter, stages);
    lemma_ring_reuses_bit(iter, stages);
}

/// On the initial ring pass (`iter < stages`, slot generation `0`), `MbarrierRing::producer_loop`
/// waits on `empty[slot]` with parity `1`; because initialized `empty[slot]` starts at
/// `generation == 0`, `phase::parity_passes` succeeds immediately without blocking.
pub proof fn lemma_initial_empty_wait_nonblocking(b: Phase, iter: nat, stages: nat)
    requires
        stages >= 2,
        iter < stages,
        b.generation == 0,
    ensures
        iter / stages == 0,
        spec_producer_empty_wait_parity(iter, stages) == 1,
        phase::parity_passes(b, spec_producer_empty_wait_parity(iter, stages) as int),
{
    lemma_small_mod(iter, stages);
    lemma_basic_div(iter as int, stages as int);
}

/// On every wraparound pass `g = iter / stages >= 1` (including arbitrarily many wraps `> 4`):
/// - Before consumers finish epoch `g - 1` (`empty.generation == g - 1`), `parity_passes` is
///   FALSE, blocking premature producer overwrite;
/// - Once consumers complete epoch `g - 1` (`empty.generation == g`), `parity_passes` and
///   `waiting_for(..., g - 1, parity)` BOTH hold, while 2-wrap aliasing (`g + 1`) is rejected.
pub proof fn lemma_wraparound_empty_wait_anti_dep(
    before_release: Phase,
    after_release: Phase,
    iter: nat,
    stages: nat,
)
    requires
        stages >= 2,
        iter >= stages,
        before_release.generation == (iter / stages - 1) as nat,
        after_release.generation == iter / stages,
    ensures
        ({
            let g = iter / stages;
            let p = spec_producer_empty_wait_parity(iter, stages) as int;
            &&& g >= 1
            &&& !phase::parity_passes(before_release, p)
            &&& phase::parity_passes(after_release, p)
            &&& phase::waiting_for(after_release, (g - 1) as nat, p)
            &&& !phase::waiting_for(after_release, g + 1, p)
        }),
{
    let g = iter / stages;
    lemma_div_is_ordered(stages as int, iter as int, stages as int);
    lemma_div_by_self(stages as int);
    assert(g >= 1);
    assert(((g + 1) % 2) == (((g - 1) as nat) % 2));
}

/// Consumer `full[slot]` observation on epoch `g = iter / stages`: blocked before
/// `ProducerFill` (`full.generation == g`), unblocked once funded (`full.generation == g + 1`),
/// and immune to 2-wrap parity aliasing (`g + 2` or `g - 2`).
pub proof fn lemma_full_wait_data_visibility(
    before_fill: Phase,
    after_fill: Phase,
    iter: nat,
    stages: nat,
)
    requires
        stages >= 2,
        before_fill.generation == iter / stages,
        after_fill.generation == iter / stages + 1,
    ensures
        ({
            let g = iter / stages;
            let p = spec_consumer_full_wait_parity(iter, stages) as int;
            &&& !phase::parity_passes(before_fill, p)
            &&& phase::parity_passes(after_fill, p)
            &&& phase::waiting_for(after_fill, g, p)
            &&& !phase::waiting_for(after_fill, g + 2, p)
            &&& (g >= 2 ==> !phase::waiting_for(after_fill, (g - 2) as nat, p))
        }),
{
}

/// Helper relating previous slot occupant `p - stages` to `p`: same slot, prior wrap generation.
pub(crate) proof fn lemma_prev_slot_occupant(p: nat, stages: nat)
    requires
        stages >= 2,
        p >= stages,
    ensures
        mbarrier_ring_slot((p - stages) as nat, stages) == mbarrier_ring_slot(p, stages),
        ((p - stages) as nat) / stages + 1 == p / stages,
{
    lemma_mbarrier_ring_slot_phase_alternates((p - stages) as nat, stages);
}

/// Helper proving uniqueness of the iteration `p` for a fixed `(slot, wrap_gen)`.
pub(crate) proof fn lemma_iter_from_slot_and_gen(p: nat, stages: nat)
    requires
        stages >= 1,
    ensures
        p == (p / stages) * stages + (p % stages),
{
    lemma_fundamental_div_mod(p as int, stages as int);
}

/// Deadlock-freedom progress theorem for an asymmetric `MbarrierRing`:
/// From any reachable non-terminal cursor state (`0 <= released <= read <= waited <= produced
/// <= acquired <= trips`, in-flight window `acquired - released <= stages`, and
/// `released < trips`), at least one legal `RingEvent` is strictly enabled without cyclic wait.
pub proof fn lemma_asymmetric_ring_deadlock_free(
    stages: nat,
    trips: nat,
    acquired: nat,
    produced: nat,
    waited: nat,
    read: nat,
    released: nat,
)
    requires
        stages >= 2,
        trips >= 1,
        released <= read <= waited <= produced <= acquired <= trips,
        acquired - released <= stages,
        released < trips,
    ensures
// Either consumer can advance (wait/read/release), producer can fill an acquired slot,
// or producer can acquire the next idle slot because `acquired - released < stages`.

        (produced < acquired) || (waited < produced) || (read < waited) || (released < read) || (
        acquired < trips && acquired - released < stages),
{
    if !(produced < acquired) && !(waited < produced) && !(read < waited) && !(released < read) {
        assert(acquired == produced && produced == waited && waited == read && read == released);
        assert(acquired < trips);
        assert(acquired - released == 0 < stages);
    }
}

fn hint_scope_eq(
    a: verikernel_format::hint::HintScope,
    b: verikernel_format::hint::HintScope,
) -> (eq: bool)
    ensures
        eq == (a == b),
{
    match (a, b) {
        (
            verikernel_format::hint::HintScope::TopLevel,
            verikernel_format::hint::HintScope::TopLevel,
        ) => true,
        (
            verikernel_format::hint::HintScope::LoopHeader { loop_statement: la },
            verikernel_format::hint::HintScope::LoopHeader { loop_statement: lb },
        ) => la == lb,
        (
            verikernel_format::hint::HintScope::LoopBody { loop_statement: la, body_statement: ba },
            verikernel_format::hint::HintScope::LoopBody { loop_statement: lb, body_statement: bb },
        ) => la == lb && ba == bb,
        _ => false,
    }
}

/// Verified executable checker for `ReadsFrom` affine hint well-formedness.
pub fn check_reads_from_hint(hint: &ReadsFrom, producer_trips: u64, consumer_trips: u64) -> (res:
    Result<(), ReadsFromError>)
    ensures
        res is Ok <==> spec_reads_from_well_formed(
            *hint,
            producer_trips as nat,
            consumer_trips as nat,
        ),
{
    if hint.generation_stride <= 0 {
        return Err(ReadsFromError::NonPositiveStride { stride: hint.generation_stride });
    }
    if hint.generation_offset < 0 {
        return Err(ReadsFromError::NegativeOffset { offset: hint.generation_offset });
    }
    if hint.producer_statement == hint.consumer_statement && hint_scope_eq(
        hint.producer_scope,
        hint.consumer_scope,
    ) {
        return Err(ReadsFromError::SelfReferentialSite);
    }
    if producer_trips == 0 || consumer_trips == 0 {
        return Err(ReadsFromError::InvalidTripCounts);
    }
    let last_p: u64 = producer_trips - 1;
    let stride_u128: u128 = hint.generation_stride as u128;
    let offset_u128: u128 = hint.generation_offset as u128;
    proof {
        assert((last_p as int) * (stride_u128 as int) + (offset_u128 as int) <= (u128::MAX as int))
            by (nonlinear_arith)
            requires
                0 <= (last_p as int) <= (u64::MAX as int),
                0 <= (stride_u128 as int) <= (i32::MAX as int),
                0 <= (offset_u128 as int) <= (i32::MAX as int),
        ;
    }
    let last_c_u128: u128 = (last_p as u128) * stride_u128 + offset_u128;
    if last_c_u128 >= (consumer_trips as u128) {
        proof {
            assert(spec_affine_consumer_gen(
                last_p as int,
                hint.generation_stride as int,
                hint.generation_offset as int,
            ) == (last_c_u128 as int)) by (nonlinear_arith)
                requires
                    (last_c_u128 as int) == (last_p as int) * (stride_u128 as int) + (
                    offset_u128 as int),
                    (stride_u128 as int) == (hint.generation_stride as int),
                    (offset_u128 as int) == (hint.generation_offset as int),
            ;
            assert(0 <= (last_p as int) < (producer_trips as int));
        }
        return Err(ReadsFromError::ConsumerGenOutOfBounds { producer_gen: last_p });
    }
    proof {
        assert forall|p: int| 0 <= p < (producer_trips as int) implies 0
            <= #[trigger] spec_affine_consumer_gen(
            p,
            hint.generation_stride as int,
            hint.generation_offset as int,
        ) < (consumer_trips as int) by {
            let st = hint.generation_stride as int;
            let off = hint.generation_offset as int;
            assert(0 <= st * p) by (nonlinear_arith)
                requires
                    st > 0,
                    p >= 0,
            ;
            assert(st * p <= st * (last_p as int)) by (nonlinear_arith)
                requires
                    st > 0,
                    p <= (last_p as int),
            ;
            assert((last_p as int) * st + off == (last_c_u128 as int)) by (nonlinear_arith)
                requires
                    (last_c_u128 as int) == (last_p as int) * (stride_u128 as int) + (
                    offset_u128 as int),
                    (stride_u128 as int) == st,
                    (offset_u128 as int) == off,
            ;
        }
    }
    Ok(())
}

pub(crate) fn compute_affine_consumer_gen(
    hint: &ReadsFrom,
    producer_trips: u64,
    consumer_trips: u64,
    producer_iter: u64,
) -> (c: u64)
    requires
        spec_reads_from_well_formed(*hint, producer_trips as nat, consumer_trips as nat),
        producer_iter < producer_trips,
    ensures
        (c as int) == spec_affine_consumer_gen(
            producer_iter as int,
            hint.generation_stride as int,
            hint.generation_offset as int,
        ),
        c < consumer_trips,
{
    let p128: u128 = producer_iter as u128;
    let s128: u128 = hint.generation_stride as u128;
    let o128: u128 = hint.generation_offset as u128;
    proof {
        assert(0 <= spec_affine_consumer_gen(
            producer_iter as int,
            hint.generation_stride as int,
            hint.generation_offset as int,
        ) < (consumer_trips as int));
        assert((p128 as int) * (s128 as int) <= (consumer_trips as int)) by (nonlinear_arith)
            requires
                (p128 as int) == (producer_iter as int),
                (s128 as int) == (hint.generation_stride as int),
                (o128 as int) == (hint.generation_offset as int),
                (o128 as int) >= 0,
                (s128 as int) * (p128 as int) + (o128 as int) < (consumer_trips as int),
        ;
        assert((p128 as int) * (s128 as int) + (o128 as int) == (s128 as int) * (p128 as int) + (
        o128 as int)) by (nonlinear_arith);
    }
    let prod: u128 = p128 * s128;
    let sum: u128 = prod + o128;
    sum as u64
}

} // verus!
