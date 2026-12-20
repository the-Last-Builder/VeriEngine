//! Verified executable trace checker and unit tests for hint-guided `ReadsFrom`
//! asymmetric `MbarrierRing::{producer_loop, consumer_loop}` pipelines.
use crate::concurrency::reads_from::*;
use crate::concurrency::transaction::Barrier;
use crate::concurrency::*;
use verikernel_model::ir::KernelInst;
use verikernel_model::satisfaction::grouped::barrier::transaction::phase::{self, *};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

spec fn slot_prior_released(
    cfg: &AsymmetricRingConfig,
    hb: RingHappensBefore,
    s: int,
    bound_gen: nat,
    idx: nat,
) -> bool {
    forall|p: nat|
        p < (cfg.producer_trips as nat) && #[trigger] mbarrier_ring_slot(p, cfg.stages as nat) == (
        s as nat) && p / (cfg.stages as nat) < bound_gen ==> hb.release_empty_at.contains_key(p)
            && hb.read_at.contains_key(p) && hb.read_at[p] < hb.release_empty_at[p]
            && hb.release_empty_at[p] < idx
}

/// Verified executable checker for a complete asymmetric `MbarrierRing::{producer_loop, consumer_loop}`
/// trace guided by a `ReadsFrom` hint. Proves affine generation-lag happens-before, data
/// visibility through `full[slot]`, anti-dependency safe slot reuse through `empty[slot]`
/// across arbitrary wraparounds, and full drain of all stages.
pub fn check_asymmetric_ring_trace(
    cfg: &AsymmetricRingConfig,
    full_init: &KernelInst,
    empty_init: &KernelInst,
    pub_fence: &KernelInst,
    trace: &[RingEvent],
) -> (res: Result<VerifiedRingSummary, ReadsFromError>)
    ensures
        res is Ok ==> {
            let out = res->Ok_0;
            &&& spec_asymmetric_ring_config_valid(cfg)
            &&& out.producer_trips == cfg.producer_trips
            &&& out.consumer_reads == cfg.producer_trips
            &&& out.stages == cfg.stages
            &&& out.max_slot_wraps == cfg.producer_trips / (cfg.stages as u64)
            &&& exists|hb: RingHappensBefore| spec_ring_happens_before_complete(cfg, trace@, hb)
        },
{
    if cfg.stages < 2 {
        return Err(ReadsFromError::InvalidStages { stages: cfg.stages });
    }
    if cfg.producer_wgs == 0 || cfg.consumer_wgs == 0 {
        return Err(ReadsFromError::EmptyWarpgroupPartition);
    }
    if cfg.full_expected_arrivals == 0 || cfg.full_expected_arrivals > 1048575
        || cfg.empty_expected_arrivals == 0 || cfg.empty_expected_arrivals > 1048575 {
        return Err(ReadsFromError::InvalidBarrierCounts);
    }
    if cfg.tx_bytes == 0 || cfg.tx_bytes > 1048575 {
        return Err(ReadsFromError::InvalidTxBytes);
    }
    if cfg.producer_trips == u64::MAX {
        return Err(ReadsFromError::InvalidTripCounts);
    }
    check_reads_from_hint(&cfg.reads_from, cfg.producer_trips, cfg.consumer_trips)?;

    let stages_usize: usize = cfg.stages as usize;
    let stages_u64: u64 = cfg.stages as u64;
    let mut full: Vec<Barrier> = Vec::new();
    let mut empty: Vec<Barrier> = Vec::new();
    let mut slots: Vec<SlotEpochState> = Vec::new();

    let mut s_idx: usize = 0;
    while s_idx < stages_usize
        invariant
            0 <= s_idx <= stages_usize,
            stages_usize == cfg.stages as usize,
            cfg.stages >= 2,
            full@.len() == s_idx,
            empty@.len() == s_idx,
            slots@.len() == s_idx,
            forall|k: int|
                0 <= k < s_idx ==> {
                    &&& #[trigger] slots@[k] == (SlotEpochState::Idle { next_gen: 0 })
                    &&& full@[k].begins(phase::start(k * 8, cfg.full_expected_arrivals as nat))
                    &&& empty@[k].begins(
                        phase::start(1024 + k * 8, cfg.empty_expected_arrivals as nat),
                    )
                },
        decreases stages_usize - s_idx,
    {
        let Some(fb) = Barrier::published_any_fence(full_init, pub_fence) else {
            return Err(ReadsFromError::MissingBarrierInit);
        };
        let Some(eb) = Barrier::published_any_fence(empty_init, pub_fence) else {
            return Err(ReadsFromError::MissingBarrierInit);
        };
        let full_arrivals_ok = match full_init {
            KernelInst::MbarrierInit { expected_arrivals, .. } => *expected_arrivals
                == cfg.full_expected_arrivals,
            _ => false,
        };
        let empty_arrivals_ok = match empty_init {
            KernelInst::MbarrierInit { expected_arrivals, .. } => *expected_arrivals
                == cfg.empty_expected_arrivals,
            _ => false,
        };
        if !full_arrivals_ok || !empty_arrivals_ok {
            return Err(ReadsFromError::MissingBarrierInit);
        }
        full.push(fb);
        empty.push(eb);
        slots.push(SlotEpochState::Idle { next_gen: 0 });
        s_idx += 1;
    }

    let mut acquired: u64 = 0;
    let mut produced: u64 = 0;
    let mut waited: u64 = 0;
    let mut read_done_count: u64 = 0;
    let mut released: u64 = 0;

    let ghost mut hb = RingHappensBefore {
        wait_empty_at: Map::empty(),
        fill_at: Map::empty(),
        wait_full_at: Map::empty(),
        read_at: Map::empty(),
        release_empty_at: Map::empty(),
    };

    let mut idx: usize = 0;
    while idx < trace.len()
        invariant
            0 <= idx <= trace@.len(),
            spec_asymmetric_ring_config_valid(cfg),
            stages_usize == cfg.stages as usize,
            stages_u64 == cfg.stages as u64,
            full@.len() == stages_usize,
            empty@.len() == stages_usize,
            slots@.len() == stages_usize,
            released <= read_done_count <= waited <= produced <= acquired <= cfg.producer_trips,
            forall|p: nat|
                #![trigger hb.wait_empty_at.contains_key(p)]
                #![trigger hb.wait_empty_at[p]]
                (hb.wait_empty_at.contains_key(p) <==> p < (acquired as nat)) && (p < (
                acquired as nat) ==> hb.wait_empty_at[p] < (idx as nat) && ev_is_wait_empty(
                    cfg,
                    trace@[hb.wait_empty_at[p] as int],
                    p,
                )),
            forall|p: nat|
                #![trigger hb.fill_at.contains_key(p)]
                #![trigger hb.fill_at[p]]
                (hb.fill_at.contains_key(p) <==> p < (produced as nat)) && (p < (produced as nat)
                    ==> hb.wait_empty_at[p] < hb.fill_at[p] && hb.fill_at[p] < (idx as nat)
                    && ev_is_fill(cfg, trace@[hb.fill_at[p] as int], p)),
            forall|p: nat|
                #![trigger hb.wait_full_at.contains_key(p)]
                #![trigger hb.wait_full_at[p]]
                (hb.wait_full_at.contains_key(p) <==> p < (waited as nat)) && (p < (waited as nat)
                    ==> hb.fill_at[p] < hb.wait_full_at[p] && hb.wait_full_at[p] < (idx as nat)
                    && ev_is_wait_full(cfg, trace@[hb.wait_full_at[p] as int], p)),
            forall|p: nat|
                #![trigger hb.read_at.contains_key(p)]
                #![trigger hb.read_at[p]]
                (hb.read_at.contains_key(p) <==> p < (read_done_count as nat)) && (p < (
                read_done_count as nat) ==> hb.wait_full_at[p] < hb.read_at[p] && hb.read_at[p] < (
                idx as nat) && ev_is_read(cfg, trace@[hb.read_at[p] as int], p)),
            forall|p: nat|
                #![trigger hb.release_empty_at.contains_key(p)]
                #![trigger hb.release_empty_at[p]]
                (hb.release_empty_at.contains_key(p) <==> p < (released as nat)) && (p < (
                released as nat) ==> hb.read_at[p] < hb.release_empty_at[p]
                    && hb.release_empty_at[p] < (idx as nat) && ev_is_release_empty(
                    cfg,
                    trace@[hb.release_empty_at[p] as int],
                    p,
                )),
            forall|p: nat|
                (cfg.stages as nat) <= p < (acquired as nat) ==> {
                    let prev = (p - (cfg.stages as nat)) as nat;
                    &&& hb.release_empty_at.contains_key(prev)
                    &&& hb.read_at.contains_key(prev)
                    &&& hb.read_at[prev] < hb.release_empty_at[prev]
                    &&& hb.release_empty_at[prev] < #[trigger] hb.wait_empty_at[p]
                },
            forall|s: int|
                0 <= s < stages_usize ==> {
                    let fa = s * 8;
                    let ea = 1024 + s * 8;
                    let fe = cfg.full_expected_arrivals as nat;
                    let ee = cfg.empty_expected_arrivals as nat;
                    match #[trigger] slots@[s] {
                        SlotEpochState::Idle { next_gen } => {
                            &&& full@[s].begins(
                                Phase {
                                    address: fa,
                                    generation: next_gen as nat,
                                    expected: fe,
                                    pending: fe,
                                    debt: 0,
                                    observed: true,
                                },
                            )
                            &&& empty@[s].begins(
                                Phase {
                                    address: ea,
                                    generation: next_gen as nat,
                                    expected: ee,
                                    pending: ee,
                                    debt: 0,
                                    observed: true,
                                },
                            )
                            &&& slot_prior_released(cfg, hb, s, next_gen as nat, idx as nat)
                        },
                        SlotEpochState::EmptyAcquired { epoch } => {
                            &&& full@[s].begins(
                                Phase {
                                    address: fa,
                                    generation: epoch as nat,
                                    expected: fe,
                                    pending: fe,
                                    debt: 0,
                                    observed: true,
                                },
                            )
                            &&& empty@[s].begins(
                                Phase {
                                    address: ea,
                                    generation: epoch as nat,
                                    expected: ee,
                                    pending: ee,
                                    debt: 0,
                                    observed: true,
                                },
                            )
                            &&& slot_prior_released(cfg, hb, s, epoch as nat, idx as nat)
                        },
                        SlotEpochState::FullReady { epoch, tx_bytes } => {
                            &&& tx_bytes == cfg.tx_bytes
                            &&& full@[s].begins(
                                Phase {
                                    address: fa,
                                    generation: (epoch as nat) + 1,
                                    expected: fe,
                                    pending: fe,
                                    debt: 0,
                                    observed: true,
                                },
                            )
                            &&& empty@[s].begins(
                                Phase {
                                    address: ea,
                                    generation: epoch as nat,
                                    expected: ee,
                                    pending: ee,
                                    debt: 0,
                                    observed: true,
                                },
                            )
                            &&& slot_prior_released(cfg, hb, s, epoch as nat, idx as nat)
                        },
                        SlotEpochState::Consuming { epoch, .. } => {
                            &&& full@[s].begins(
                                Phase {
                                    address: fa,
                                    generation: (epoch as nat) + 1,
                                    expected: fe,
                                    pending: fe,
                                    debt: 0,
                                    observed: true,
                                },
                            )
                            &&& empty@[s].begins(
                                Phase {
                                    address: ea,
                                    generation: epoch as nat,
                                    expected: ee,
                                    pending: ee,
                                    debt: 0,
                                    observed: true,
                                },
                            )
                            &&& slot_prior_released(cfg, hb, s, epoch as nat, idx as nat)
                        },
                    }
                },
        decreases trace@.len() - idx,
    {
        let ev = trace[idx];
        match ev {
            RingEvent::ProducerWaitEmpty { iter, slot, parity } => {
                if iter != acquired || acquired >= cfg.producer_trips {
                    return Err(
                        ReadsFromError::CursorOrderViolation {
                            expected_cursor: acquired,
                            actual_cursor: iter,
                        },
                    );
                }
                if slot >= stages_usize {
                    return Err(ReadsFromError::InvalidSlot { slot });
                }
                let expected_slot: usize = (iter % stages_u64) as usize;
                if slot != expected_slot {
                    return Err(
                        ReadsFromError::WrongSlot { iter, expected_slot, actual_slot: slot },
                    );
                }
                let g: u64 = iter / stages_u64;
                let expected_parity: u32 = if g % 2 == 0 {
                    1
                } else {
                    0
                };
                if parity != expected_parity {
                    return Err(
                        ReadsFromError::WrongEmptyWaitParity {
                            iter,
                            expected: expected_parity,
                            actual: parity,
                        },
                    );
                }
                match slots[slot] {
                    SlotEpochState::Idle { next_gen } if next_gen == g => {},
                    _ => {
                        return Err(
                            ReadsFromError::SlotNotReadyForProducer { slot, expected_gen: g },
                        );
                    },
                }
                proof {
                    assert(expected_parity as nat == spec_producer_empty_wait_parity(
                        iter as nat,
                        cfg.stages as nat,
                    ));
                    let eb = Phase {
                        address: (slot as int) * 8 + 1024,
                        generation: g as nat,
                        expected: cfg.empty_expected_arrivals as nat,
                        pending: cfg.empty_expected_arrivals as nat,
                        debt: 0,
                        observed: true,
                    };
                    if iter < stages_u64 {
                        lemma_basic_div(iter as int, stages_u64 as int);
                        lemma_initial_empty_wait_nonblocking(eb, iter as nat, cfg.stages as nat);
                    } else {
                        let prev_iter = (iter - stages_u64) as nat;
                        lemma_prev_slot_occupant(iter as nat, cfg.stages as nat);
                        let before_eb = Phase { generation: (g as nat - 1) as nat, ..eb };
                        lemma_wraparound_empty_wait_anti_dep(
                            before_eb,
                            eb,
                            iter as nat,
                            cfg.stages as nat,
                        );
                        assert(mbarrier_ring_slot(prev_iter, cfg.stages as nat) == (slot as nat));
                        assert(prev_iter / (cfg.stages as nat) < (g as nat));
                        assert(hb.release_empty_at.contains_key(prev_iter));
                    }
                    assert(ev_is_wait_empty(cfg, ev, iter as nat)) by {
                        reveal(ev_is_wait_empty);
                    }
                    hb =
                    RingHappensBefore {
                        wait_empty_at: hb.wait_empty_at.insert(iter as nat, idx as nat),
                        ..hb
                    };
                }
                slots.set(slot, SlotEpochState::EmptyAcquired { epoch: g });
                acquired = acquired + 1;
            },
            RingEvent::ProducerFill { iter, slot, arrivals, tx_bytes } => {
                if iter != produced || produced >= acquired {
                    return Err(
                        ReadsFromError::CursorOrderViolation {
                            expected_cursor: produced,
                            actual_cursor: iter,
                        },
                    );
                }
                if slot >= stages_usize {
                    return Err(ReadsFromError::InvalidSlot { slot });
                }
                let expected_slot: usize = (iter % stages_u64) as usize;
                if slot != expected_slot {
                    return Err(
                        ReadsFromError::WrongSlot { iter, expected_slot, actual_slot: slot },
                    );
                }
                let g: u64 = iter / stages_u64;
                match slots[slot] {
                    SlotEpochState::EmptyAcquired { epoch } if epoch == g => {},
                    _ => return Err(ReadsFromError::EmptyNotAcquired { slot }),
                }
                if tx_bytes != cfg.tx_bytes {
                    return Err(ReadsFromError::InvalidTxBytes);
                }
                if arrivals != cfg.full_expected_arrivals {
                    return Err(ReadsFromError::BarrierPhaseFailed { slot });
                }
                let bit: u32 = (g % 2) as u32;
                let ok = full[slot].check_tx_phase(g, bit, arrivals, tx_bytes, tx_bytes);
                if !ok {
                    return Err(ReadsFromError::BarrierPhaseFailed { slot });
                }
                slots.set(slot, SlotEpochState::FullReady { epoch: g, tx_bytes });
                proof {
                    assert(ev_is_fill(cfg, ev, iter as nat)) by {
                        reveal(ev_is_fill);
                    }
                    hb =
                    RingHappensBefore { fill_at: hb.fill_at.insert(iter as nat, idx as nat), ..hb };
                }
                produced = produced + 1;
            },
            RingEvent::ConsumerWaitFull { producer_iter, consumer_gen, slot, parity } => {
                if producer_iter != waited || waited >= produced {
                    return Err(
                        ReadsFromError::CursorOrderViolation {
                            expected_cursor: waited,
                            actual_cursor: producer_iter,
                        },
                    );
                }
                let expected_c: u64 = compute_affine_consumer_gen(
                    &cfg.reads_from,
                    cfg.producer_trips,
                    cfg.consumer_trips,
                    producer_iter,
                );
                if consumer_gen != expected_c {
                    return Err(
                        ReadsFromError::AffineGenMismatch {
                            producer_iter,
                            expected_consumer_gen: expected_c,
                            actual_consumer_gen: consumer_gen,
                        },
                    );
                }
                if slot >= stages_usize {
                    return Err(ReadsFromError::InvalidSlot { slot });
                }
                let expected_slot: usize = (producer_iter % stages_u64) as usize;
                if slot != expected_slot {
                    return Err(
                        ReadsFromError::WrongSlot {
                            iter: producer_iter,
                            expected_slot,
                            actual_slot: slot,
                        },
                    );
                }
                let g: u64 = producer_iter / stages_u64;
                let expected_parity: u32 = (g % 2) as u32;
                if parity != expected_parity {
                    return Err(
                        ReadsFromError::WrongFullWaitParity {
                            iter: producer_iter,
                            expected: expected_parity,
                            actual: parity,
                        },
                    );
                }
                match slots[slot] {
                    SlotEpochState::FullReady { epoch, tx_bytes } if epoch == g && tx_bytes
                        == cfg.tx_bytes => {},
                    _ => {
                        return Err(
                            ReadsFromError::SlotNotFilledForConsumer { slot, expected_gen: g },
                        );
                    },
                }
                proof {
                    let fb_before = Phase {
                        address: (slot as int) * 8,
                        generation: g as nat,
                        expected: cfg.full_expected_arrivals as nat,
                        pending: cfg.full_expected_arrivals as nat,
                        debt: 0,
                        observed: true,
                    };
                    let fb_after = Phase { generation: (g as nat) + 1, ..fb_before };
                    lemma_full_wait_data_visibility(
                        fb_before,
                        fb_after,
                        producer_iter as nat,
                        cfg.stages as nat,
                    );
                    assert(ev_is_wait_full(cfg, ev, producer_iter as nat)) by {
                        reveal(ev_is_wait_full);
                    }
                    hb =
                    RingHappensBefore {
                        wait_full_at: hb.wait_full_at.insert(producer_iter as nat, idx as nat),
                        ..hb
                    };
                }
                slots.set(
                    slot,
                    SlotEpochState::Consuming { epoch: g, consumer_gen, read_done: false },
                );
                waited = waited + 1;
            },
            RingEvent::ConsumerRead { producer_iter, consumer_gen, slot } => {
                if producer_iter != read_done_count || read_done_count >= waited {
                    return Err(
                        ReadsFromError::CursorOrderViolation {
                            expected_cursor: read_done_count,
                            actual_cursor: producer_iter,
                        },
                    );
                }
                let expected_c: u64 = compute_affine_consumer_gen(
                    &cfg.reads_from,
                    cfg.producer_trips,
                    cfg.consumer_trips,
                    producer_iter,
                );
                if consumer_gen != expected_c {
                    return Err(
                        ReadsFromError::AffineGenMismatch {
                            producer_iter,
                            expected_consumer_gen: expected_c,
                            actual_consumer_gen: consumer_gen,
                        },
                    );
                }
                if slot >= stages_usize {
                    return Err(ReadsFromError::InvalidSlot { slot });
                }
                let expected_slot: usize = (producer_iter % stages_u64) as usize;
                if slot != expected_slot {
                    return Err(
                        ReadsFromError::WrongSlot {
                            iter: producer_iter,
                            expected_slot,
                            actual_slot: slot,
                        },
                    );
                }
                let g: u64 = producer_iter / stages_u64;
                match slots[slot] {
                    SlotEpochState::Consuming { epoch, consumer_gen: cg, read_done: false } if epoch
                        == g && cg == consumer_gen => {},
                    _ => return Err(ReadsFromError::ConsumerReadNotAllowed { slot }),
                }
                slots.set(
                    slot,
                    SlotEpochState::Consuming { epoch: g, consumer_gen, read_done: true },
                );
                proof {
                    assert(ev_is_read(cfg, ev, producer_iter as nat)) by {
                        reveal(ev_is_read);
                    }
                    hb =
                    RingHappensBefore {
                        read_at: hb.read_at.insert(producer_iter as nat, idx as nat),
                        ..hb
                    };
                }
                read_done_count = read_done_count + 1;
            },
            RingEvent::ConsumerReleaseEmpty { producer_iter, consumer_gen, slot, arrivals } => {
                if producer_iter != released || released >= read_done_count {
                    return Err(
                        ReadsFromError::CursorOrderViolation {
                            expected_cursor: released,
                            actual_cursor: producer_iter,
                        },
                    );
                }
                let expected_c: u64 = compute_affine_consumer_gen(
                    &cfg.reads_from,
                    cfg.producer_trips,
                    cfg.consumer_trips,
                    producer_iter,
                );
                if consumer_gen != expected_c {
                    return Err(
                        ReadsFromError::AffineGenMismatch {
                            producer_iter,
                            expected_consumer_gen: expected_c,
                            actual_consumer_gen: consumer_gen,
                        },
                    );
                }
                if slot >= stages_usize {
                    return Err(ReadsFromError::InvalidSlot { slot });
                }
                let expected_slot: usize = (producer_iter % stages_u64) as usize;
                if slot != expected_slot {
                    return Err(
                        ReadsFromError::WrongSlot {
                            iter: producer_iter,
                            expected_slot,
                            actual_slot: slot,
                        },
                    );
                }
                let g: u64 = producer_iter / stages_u64;
                match slots[slot] {
                    SlotEpochState::Consuming { epoch, consumer_gen: cg, read_done: true } if epoch
                        == g && cg == consumer_gen => {},
                    _ => return Err(ReadsFromError::ConsumerReadNotCompleted { slot }),
                }
                if arrivals != cfg.empty_expected_arrivals {
                    return Err(ReadsFromError::BarrierPhaseFailed { slot });
                }
                let bit: u32 = (g % 2) as u32;
                let ok = empty[slot].check_tx_phase(g, bit, arrivals, 0, 0);
                if !ok {
                    return Err(ReadsFromError::BarrierPhaseFailed { slot });
                }
                proof {
                    lemma_fundamental_div_mod(producer_iter as int, stages_u64 as int);
                    assert((g as int) <= (producer_iter as int)) by (nonlinear_arith)
                        requires
                            (producer_iter as int) == (stages_u64 as int) * (g as int) + (
                            producer_iter as int) % (stages_u64 as int),
                            (producer_iter as int) % (stages_u64 as int) >= 0,
                            (g as int) >= 0,
                            (stages_u64 as int) >= 2,
                    ;
                }
                slots.set(slot, SlotEpochState::Idle { next_gen: g + 1 });
                proof {
                    assert(ev_is_release_empty(cfg, ev, producer_iter as nat)) by {
                        reveal(ev_is_release_empty);
                    }
                    let old_hb = hb;
                    hb =
                    RingHappensBefore {
                        release_empty_at: hb.release_empty_at.insert(
                            producer_iter as nat,
                            idx as nat,
                        ),
                        ..hb
                    };
                    assert forall|p: nat|
                        p < (cfg.producer_trips as nat) && #[trigger] mbarrier_ring_slot(
                            p,
                            cfg.stages as nat,
                        ) == (slot as nat) && p / (cfg.stages as nat) < ((g
                            + 1) as nat) implies hb.release_empty_at.contains_key(p)
                        && hb.read_at.contains_key(p) && hb.read_at[p] < hb.release_empty_at[p]
                        && hb.release_empty_at[p] < ((idx + 1) as nat) by {
                        if p / (cfg.stages as nat) == (g as nat) {
                            lemma_iter_from_slot_and_gen(p, cfg.stages as nat);
                            lemma_iter_from_slot_and_gen(producer_iter as nat, cfg.stages as nat);
                            assert(p == (producer_iter as nat));
                        } else {
                            assert(p / (cfg.stages as nat) < (g as nat));
                            assert(old_hb.release_empty_at.contains_key(p));
                        }
                    }
                }
                released = released + 1;
            },
        }
        idx += 1;
    }

    if acquired != cfg.producer_trips || produced != cfg.producer_trips || waited
        != cfg.producer_trips || read_done_count != cfg.producer_trips || released
        != cfg.producer_trips {
        return Err(
            ReadsFromError::UnfinishedRing {
                produced,
                released,
                expected_trips: cfg.producer_trips,
            },
        );
    }
    proof {
        reveal(ev_is_wait_empty);
        reveal(ev_is_fill);
        reveal(ev_is_wait_full);
        reveal(ev_is_read);
        reveal(ev_is_release_empty);
        assert(spec_ring_happens_before_complete(cfg, trace@, hb));
    }

    Ok(
        VerifiedRingSummary {
            producer_trips: cfg.producer_trips,
            consumer_reads: read_done_count,
            max_slot_wraps: cfg.producer_trips / stages_u64,
            stages: cfg.stages,
        },
    )
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_format::hint::{HintScope, ReadsFrom};
    use verikernel_model::ir::MbarTarget;

    fn ring_cfg(stages: u32, trips: u64, stride: i32, offset: i32) -> AsymmetricRingConfig {
        let consumer_trips = (trips - 1) * (stride as u64) + (offset as u64) + 1;
        AsymmetricRingConfig {
            stages,
            producer_wgs: 1,
            consumer_wgs: 2,
            full_expected_arrivals: 1,
            empty_expected_arrivals: 256,
            tx_bytes: 4096,
            producer_trips: trips,
            consumer_trips,
            reads_from: ReadsFrom {
                consumer_statement: 20,
                consumer_scope: HintScope::LoopBody {
                    loop_statement: 15,
                    body_statement: 20,
                },
                producer_statement: 10,
                producer_scope: HintScope::LoopBody {
                    loop_statement: 5,
                    body_statement: 10,
                },
                generation_stride: stride,
                generation_offset: offset,
            },
        }
    }

    fn init_mbar(arrivals: u32) -> KernelInst {
        KernelInst::MbarrierInit {
            target: MbarTarget::StaticRegion { region_id: 0 },
            expected_arrivals: arrivals,
        }
    }

    fn run_trace(
        spec: &AsymmetricRingConfig,
        fence: &KernelInst,
        tr: &[RingEvent],
    ) -> Result<VerifiedRingSummary, ReadsFromError> {
        check_asymmetric_ring_trace(spec, &init_mbar(1), &init_mbar(256), fence, tr)
    }

    fn push_producer_fill(trace: &mut Vec<RingEvent>, spec: &AsymmetricRingConfig, p: u64) {
        let stages = spec.stages as u64;
        let slot = (p % stages) as usize;
        let parity = (((p / stages) % 2) ^ 1) as u32;
        trace.push(RingEvent::ProducerWaitEmpty {
            iter: p,
            slot,
            parity,
        });
        trace.push(RingEvent::ProducerFill {
            iter: p,
            slot,
            arrivals: spec.full_expected_arrivals,
            tx_bytes: spec.tx_bytes,
        });
    }

    fn build_pipelined_trace(spec: &AsymmetricRingConfig) -> Vec<RingEvent> {
        let stages = spec.stages as u64;
        let stride = spec.reads_from.generation_stride as u64;
        let offset = spec.reads_from.generation_offset as u64;
        let mut trace = Vec::new();
        for p in 0..stages.min(spec.producer_trips) {
            push_producer_fill(&mut trace, spec, p);
        }
        for p in 0..spec.producer_trips {
            let slot = (p % stages) as usize;
            let consumer_gen = stride * p + offset;
            let parity = ((p / stages) % 2) as u32;
            trace.push(RingEvent::ConsumerWaitFull {
                producer_iter: p,
                consumer_gen,
                slot,
                parity,
            });
            trace.push(RingEvent::ConsumerRead {
                producer_iter: p,
                consumer_gen,
                slot,
            });
            trace.push(RingEvent::ConsumerReleaseEmpty {
                producer_iter: p,
                consumer_gen,
                slot,
                arrivals: spec.empty_expected_arrivals,
            });
            if p + stages < spec.producer_trips {
                push_producer_fill(&mut trace, spec, p + stages);
            }
        }
        trace
    }

    #[test]
    fn asymmetric_ring_passes_across_more_than_four_wraparounds_and_affine_lags() {
        let spec_1to1 = ring_cfg(3, 18, 1, 0);
        let summary = run_trace(
            &spec_1to1,
            &KernelInst::FenceMbarrierInitReleaseCluster,
            &build_pipelined_trace(&spec_1to1),
        )
        .expect("6-wrap 3-stage asymmetric ring must pass");
        assert_eq!(summary.producer_trips, 18);
        assert_eq!(summary.consumer_reads, 18);
        assert_eq!(summary.max_slot_wraps, 6);
        assert!(summary.max_slot_wraps > 4);

        let spec_aff = ring_cfg(2, 12, 2, 1);
        let aff_summary = run_trace(
            &spec_aff,
            &KernelInst::FenceProxyAsyncSharedCta,
            &build_pipelined_trace(&spec_aff),
        )
        .expect("affine stride=2 offset=1 6-wrap ring must pass");
        assert_eq!(aff_summary.producer_trips, 12);
        assert_eq!(aff_summary.max_slot_wraps, 6);
    }

    #[test]
    fn rejects_invalid_reads_from_hints_and_unsafe_ring_schedules() {
        let mut bad_stride = ring_cfg(3, 6, 1, 0).reads_from;
        bad_stride.generation_stride = 0;
        assert_eq!(
            check_reads_from_hint(&bad_stride, 6, 6),
            Err(ReadsFromError::NonPositiveStride { stride: 0 })
        );
        bad_stride.generation_stride = -1;
        assert_eq!(
            check_reads_from_hint(&bad_stride, 6, 6),
            Err(ReadsFromError::NonPositiveStride { stride: -1 })
        );
        let mut bad_offset = ring_cfg(3, 6, 1, 0).reads_from;
        bad_offset.generation_offset = -2;
        assert_eq!(
            check_reads_from_hint(&bad_offset, 6, 6),
            Err(ReadsFromError::NegativeOffset { offset: -2 })
        );
        let ok_hint = ring_cfg(3, 6, 2, 1).reads_from;
        assert_eq!(
            check_reads_from_hint(&ok_hint, 6, 10),
            Err(ReadsFromError::ConsumerGenOutOfBounds { producer_gen: 5 })
        );
        let mut self_hint = ring_cfg(3, 6, 1, 0).reads_from;
        self_hint.consumer_statement = self_hint.producer_statement;
        self_hint.consumer_scope = self_hint.producer_scope;
        assert_eq!(
            check_reads_from_hint(&self_hint, 6, 6),
            Err(ReadsFromError::SelfReferentialSite)
        );

        let ring_spec = ring_cfg(2, 10, 1, 0);
        let fence = KernelInst::FenceMbarrierInitReleaseCluster;

        // 1. Producer overwriting slot before consumer releases empty[slot].
        let mut premature_reuse = build_pipelined_trace(&ring_spec);
        let rel_pos = premature_reuse
            .iter()
            .position(|e| {
                matches!(
                    e,
                    RingEvent::ConsumerReleaseEmpty {
                        producer_iter: 0,
                        ..
                    }
                )
            })
            .expect("release 0 present");
        premature_reuse.remove(rel_pos);
        assert_eq!(
            run_trace(&ring_spec, &fence, &premature_reuse),
            Err(ReadsFromError::SlotNotReadyForProducer {
                slot: 0,
                expected_gen: 1
            })
        );

        // 2. Consumer reading before waiting on full[slot].
        let mut missing_full_wait = build_pipelined_trace(&ring_spec);
        let wait_pos = missing_full_wait
            .iter()
            .position(|e| {
                matches!(
                    e,
                    RingEvent::ConsumerWaitFull {
                        producer_iter: 0,
                        ..
                    }
                )
            })
            .expect("wait full 0 present");
        missing_full_wait.remove(wait_pos);
        assert_eq!(
            run_trace(&ring_spec, &fence, &missing_full_wait),
            Err(ReadsFromError::CursorOrderViolation {
                expected_cursor: 0,
                actual_cursor: 0
            })
        );

        // 3. Producer starting with wrong parity (0 instead of 1).
        let mut bad_prod_parity = build_pipelined_trace(&ring_spec);
        if let RingEvent::ProducerWaitEmpty { parity, .. } = &mut bad_prod_parity[0] {
            *parity = 0;
        }
        assert_eq!(
            run_trace(&ring_spec, &fence, &bad_prod_parity),
            Err(ReadsFromError::WrongEmptyWaitParity {
                iter: 0,
                expected: 1,
                actual: 0
            })
        );

        // 4. Wrong consumer parity on wraparound 5.
        let spec_6wrap = ring_cfg(2, 12, 1, 0);
        let mut bad_wrap5_parity = build_pipelined_trace(&spec_6wrap);
        for ev in &mut bad_wrap5_parity {
            if let RingEvent::ConsumerWaitFull {
                producer_iter: 10,
                parity,
                ..
            } = ev
            {
                *parity ^= 1;
            }
        }
        assert_eq!(
            run_trace(&spec_6wrap, &fence, &bad_wrap5_parity),
            Err(ReadsFromError::WrongFullWaitParity {
                iter: 10,
                expected: 1,
                actual: 0
            })
        );

        // 5. Affine generation mismatch in ConsumerWaitFull.
        let spec_aff = ring_cfg(2, 10, 2, 1);
        let mut bad_aff = build_pipelined_trace(&spec_aff);
        for ev in &mut bad_aff {
            if let RingEvent::ConsumerWaitFull {
                producer_iter: 3,
                consumer_gen,
                ..
            } = ev
            {
                *consumer_gen = 99;
            }
        }
        assert_eq!(
            run_trace(&spec_aff, &fence, &bad_aff),
            Err(ReadsFromError::AffineGenMismatch {
                producer_iter: 3,
                expected_consumer_gen: 7,
                actual_consumer_gen: 99,
            })
        );

        // 6. Consumer releasing empty[slot] with insufficient arrivals.
        let mut under_arrive = build_pipelined_trace(&ring_spec);
        for ev in &mut under_arrive {
            if let RingEvent::ConsumerReleaseEmpty {
                producer_iter: 2,
                arrivals,
                ..
            } = ev
            {
                *arrivals = 128;
            }
        }
        assert_eq!(
            run_trace(&ring_spec, &fence, &under_arrive),
            Err(ReadsFromError::BarrierPhaseFailed { slot: 0 })
        );
    }
}
