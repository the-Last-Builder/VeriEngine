//! Verified single-stage and N-stage (`stages >= 2`) TMA + multi-generation `mbarrier`
//! pipeline ring, consumer drain, TMA S2G store epilogue, and launch tensor-map checkers.
use crate::concurrency::check_named_barrier_partition;
use crate::concurrency::transaction::Barrier;
use crate::swizzle::{check_tma_ldmatrix_correspondence, tma_required_base_align, TmaTileLayout};
use verikernel_model::ir::KernelInst;
use verikernel_model::launch::{CoreLaunch, CoreParamKind, CoreTensorMapDecl, SwizzleKind};
use verikernel_model::satisfaction::grouped::barrier::transaction::phase::{self, balance::*, *};
use vstd::prelude::*;

verus! {

/// Consumer drain discipline guaranteeing all shared readers finish before slot reuse.
#[derive(PartialEq, Eq, Debug)]
pub enum DrainPolicy {
    /// Full-CTA `bar.sync 0` drains all readers before the slot may be overwritten.
    CtaBarSync,
    /// Warp-specialized `empty[slot]` mbarrier with exact consumer arrival count and
    /// optional named-barrier warpgroup partition check.
    EmptyBarrier {
        expected_arrivals: u32,
        bar_id: Option<u32>,
        block_threads: u32,
        partition_counts: Vec<u32>,
        all_warp_uniform: bool,
    },
}

/// Physical layout and synchronization contract of a single-stage or N-stage TMA ring.
#[derive(PartialEq, Eq, Debug)]
pub struct RingConfig {
    pub stages: u32,
    pub full_expected_arrivals: u32,
    pub drain: DrainPolicy,
    pub slot_bytes: u32,
    pub swizzle: SwizzleKind,
    pub tile_bases: Vec<u32>,
    pub full_bar_addrs: Vec<u32>,
    pub empty_bar_addrs: Vec<u32>,
    pub smem_region_base: u32,
    pub smem_region_bytes: u32,
    pub has_proxy_fence: bool,
}

/// Explicit rejection reasons for malformed or unsafe TMA + `mbarrier` pipelines.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum RingError {
    InvalidStages,
    InvalidArrivalCount,
    MissingInit,
    MissingProxyFence,
    InvalidDrainConfig,
    UnalignedSharedBase { slot: usize },
    UnalignedBarrier { slot: usize },
    SharedOutOfBounds { slot: usize },
    OverlappingSharedStorage,
    SlotOutOfRange { slot: usize },
    WrongSlotForIteration { iter: u64, expected_slot: usize, actual_slot: usize },
    PrematureSlotOverwrite { slot: usize, active_gen: u64 },
    NonElectedTmaIssue { issuers: u32 },
    ByteCountMismatch { expected: u32, actual: u32 },
    BarrierFundingFailed { slot: usize },
    MissingWait { slot: usize },
    WrongParity { slot: usize, expected: u32, actual: u32 },
    ParityAliasing { slot: usize, expected_gen: u64, observed_gen: u64, parity: u32 },
    UnexpectedDrain { slot: usize },
    IncompleteDrain { slot: usize },
    UnfinishedPipeline { slot: usize },
    InvalidTensorMap { index: usize },
    MissingTensorMapParam { map_id: u32 },
    MissingBulkCommit,
    InvalidBulkWait,
}

/// Per-slot monotonic lifecycle preventing missing waits, premature reuse, and 2-wrap aliasing.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum SlotLifecycle {
    /// Free for producer generation `next_gen`; all prior generations `< next_gen` are drained.
    Empty { next_gen: u64 },
    /// Funded by producer for `generation`; awaiting consumer `mbarrier.try_wait.parity`.
    Filled { generation: u64, tx_bytes: u32 },
    /// Observed by consumer for `generation`; readers are active until drain completes.
    Reading { generation: u64 },
}

/// One observable synchronization/transfer step in a single-stage or N-stage TMA pipeline.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum RingStep {
    /// Elected TMA G2S issue plus `mbarrier.arrive.expect_tx` funding on `full[slot]`.
    ProduceG2S {
        iter: u64,
        slot: usize,
        elected_issuers: u32,
        expect_tx_bytes: u32,
        tma_transfer_bytes: u32,
        extra_arrivals: u32,
    },
    /// Consumer `mbarrier.try_wait.parity` on `full[slot]` for `claimed_gen` and `parity`.
    WaitFull { iter: u64, slot: usize, claimed_gen: u64, parity: u32 },
    /// Consumer drain via `empty[slot]` arrivals or full-CTA `bar.sync 0`.
    DrainSlot { iter: u64, slot: usize, arrived_consumers: u32, used_bar_sync: bool },
}

pub open spec fn intervals_disjoint(a: int, alen: int, b: int, blen: int) -> bool {
    a + alen <= b || b + blen <= a
}

pub open spec fn interval_in_region(a: int, len: int, region_base: int, region_bytes: int) -> bool {
    region_base <= a && a + len <= region_base + region_bytes
}

pub open spec fn spec_drain_config_valid(cfg: &RingConfig) -> bool {
    match cfg.drain {
        DrainPolicy::CtaBarSync => cfg.empty_bar_addrs@.len() == 0,
        DrainPolicy::EmptyBarrier {
            expected_arrivals,
            bar_id,
            block_threads,
            partition_counts,
            all_warp_uniform,
        } => {
            &&& 0 < expected_arrivals <= 1048575
            &&& cfg.empty_bar_addrs@.len() == cfg.stages as nat
            &&& match bar_id {
                Some(id) => super::spec_named_barrier_progress(
                    id,
                    block_threads,
                    expected_arrivals,
                    partition_counts@,
                    all_warp_uniform,
                ),
                None => true,
            }
        },
    }
}

pub open spec fn spec_ring_layout_valid(cfg: &RingConfig) -> bool {
    let n = cfg.stages as nat;
    let align = crate::swizzle::tma_base_align(cfg.swizzle);
    let rb = cfg.smem_region_base as int;
    let rlen = cfg.smem_region_bytes as int;
    let sb = cfg.slot_bytes as int;
    &&& cfg.stages >= 1
    &&& 0 < cfg.full_expected_arrivals <= 1048575
    &&& 0 < cfg.slot_bytes <= 1048575
    &&& cfg.has_proxy_fence
    &&& rb + rlen <= 4294967296
    &&& cfg.tile_bases@.len() == n
    &&& cfg.full_bar_addrs@.len() == n
    &&& spec_drain_config_valid(cfg)
    &&& forall|s: int|
        0 <= s < n ==> {
            let t = #[trigger] cfg.tile_bases@[s] as int;
            let f = cfg.full_bar_addrs@[s] as int;
            &&& t % align == 0 && interval_in_region(t, sb, rb, rlen)
            &&& f % 8 == 0 && interval_in_region(f, 8, rb, rlen)
        }
    &&& forall|s: int|
        0 <= s < cfg.empty_bar_addrs@.len() ==> {
            let e = #[trigger] cfg.empty_bar_addrs@[s] as int;
            e % 8 == 0 && interval_in_region(e, 8, rb, rlen)
        }
    &&& forall|i: int, j: int|
        0 <= i < j < n ==> intervals_disjoint(
            #[trigger] cfg.tile_bases@[i] as int,
            sb,
            #[trigger] cfg.tile_bases@[j] as int,
            sb,
        )
    &&& forall|i: int, j: int|
        0 <= i < j < n ==> intervals_disjoint(
            #[trigger] cfg.full_bar_addrs@[i] as int,
            8,
            #[trigger] cfg.full_bar_addrs@[j] as int,
            8,
        )
    &&& forall|i: int, j: int|
        0 <= i < j < cfg.empty_bar_addrs@.len() ==> intervals_disjoint(
            #[trigger] cfg.empty_bar_addrs@[i] as int,
            8,
            #[trigger] cfg.empty_bar_addrs@[j] as int,
            8,
        )
    &&& forall|i: int, j: int|
        0 <= i < n && 0 <= j < n ==> intervals_disjoint(
            #[trigger] cfg.tile_bases@[i] as int,
            sb,
            #[trigger] cfg.full_bar_addrs@[j] as int,
            8,
        )
    &&& forall|i: int, j: int|
        0 <= i < n && 0 <= j < cfg.empty_bar_addrs@.len() ==> intervals_disjoint(
            #[trigger] cfg.tile_bases@[i] as int,
            sb,
            #[trigger] cfg.empty_bar_addrs@[j] as int,
            8,
        )
    &&& forall|i: int, j: int|
        0 <= i < n && 0 <= j < cfg.empty_bar_addrs@.len() ==> intervals_disjoint(
            #[trigger] cfg.full_bar_addrs@[i] as int,
            8,
            #[trigger] cfg.empty_bar_addrs@[j] as int,
            8,
        )
}

fn disjoint_u32(a: u32, alen: u32, b: u32, blen: u32) -> (ok: bool)
    ensures
        ok == intervals_disjoint(a as int, alen as int, b as int, blen as int),
{
    (a as u64) + (alen as u64) <= (b as u64) || (b as u64) + (blen as u64) <= (a as u64)
}

fn in_region_u32(a: u32, len: u32, rb: u32, rlen: u32) -> (ok: bool)
    ensures
        ok == interval_in_region(a as int, len as int, rb as int, rlen as int),
{
    a >= rb && (a as u64) + (len as u64) <= (rb as u64) + (rlen as u64)
}

fn check_ring_layout(cfg: &RingConfig) -> (res: Result<(), RingError>)
    ensures
        res is Ok <==> spec_ring_layout_valid(cfg),
{
    if cfg.stages == 0 {
        return Err(RingError::InvalidStages);
    }
    if cfg.full_expected_arrivals == 0 || cfg.full_expected_arrivals > 1048575 {
        return Err(RingError::InvalidArrivalCount);
    }
    if cfg.slot_bytes == 0 || cfg.slot_bytes > 1048575 {
        return Err(RingError::ByteCountMismatch { expected: 1, actual: cfg.slot_bytes });
    }
    if !cfg.has_proxy_fence {
        return Err(RingError::MissingProxyFence);
    }
    let region_end = (cfg.smem_region_base as u64) + (cfg.smem_region_bytes as u64);
    if region_end > 4294967296 {
        return Err(RingError::SharedOutOfBounds { slot: 0 });
    }
    let n = cfg.stages as usize;
    if cfg.tile_bases.len() != n || cfg.full_bar_addrs.len() != n {
        return Err(RingError::InvalidStages);
    }
    match &cfg.drain {
        DrainPolicy::CtaBarSync => {
            if !cfg.empty_bar_addrs.is_empty() {
                return Err(RingError::InvalidDrainConfig);
            }
        },
        DrainPolicy::EmptyBarrier {
            expected_arrivals,
            bar_id,
            block_threads,
            partition_counts,
            all_warp_uniform,
        } => {
            if *expected_arrivals == 0 || *expected_arrivals > 1048575 || cfg.empty_bar_addrs.len()
                != n {
                return Err(RingError::InvalidDrainConfig);
            }
            if let Some(id) = *bar_id {
                if !check_named_barrier_partition(
                    id,
                    *block_threads,
                    *expected_arrivals,
                    partition_counts,
                    *all_warp_uniform,
                ) {
                    return Err(RingError::InvalidDrainConfig);
                }
            }
        },
    }
    let align = tma_required_base_align(cfg.swizzle);
    let mut s: usize = 0;
    while s < n
        invariant
            s <= n == cfg.stages as usize,
            n == cfg.tile_bases@.len() && n == cfg.full_bar_addrs@.len(),
            align as int == crate::swizzle::tma_base_align(cfg.swizzle),
            forall|k: int|
                0 <= k < s ==> {
                    let t = #[trigger] cfg.tile_bases@[k] as int;
                    let f = cfg.full_bar_addrs@[k] as int;
                    &&& t % (align as int) == 0 && interval_in_region(
                        t,
                        cfg.slot_bytes as int,
                        cfg.smem_region_base as int,
                        cfg.smem_region_bytes as int,
                    )
                    &&& f % 8 == 0 && interval_in_region(
                        f,
                        8,
                        cfg.smem_region_base as int,
                        cfg.smem_region_bytes as int,
                    )
                },
        decreases n - s,
    {
        let t = cfg.tile_bases[s];
        if t % align != 0 {
            return Err(RingError::UnalignedSharedBase { slot: s });
        }
        if !in_region_u32(t, cfg.slot_bytes, cfg.smem_region_base, cfg.smem_region_bytes) {
            return Err(RingError::SharedOutOfBounds { slot: s });
        }
        let f = cfg.full_bar_addrs[s];
        if f % 8 != 0 {
            return Err(RingError::UnalignedBarrier { slot: s });
        }
        if !in_region_u32(f, 8, cfg.smem_region_base, cfg.smem_region_bytes) {
            return Err(RingError::SharedOutOfBounds { slot: s });
        }
        s += 1;
    }
    let mut e_idx: usize = 0;
    while e_idx < cfg.empty_bar_addrs.len()
        invariant
            e_idx <= cfg.empty_bar_addrs@.len(),
            forall|k: int|
                0 <= k < e_idx ==> {
                    let e = #[trigger] cfg.empty_bar_addrs@[k] as int;
                    e % 8 == 0 && interval_in_region(
                        e,
                        8,
                        cfg.smem_region_base as int,
                        cfg.smem_region_bytes as int,
                    )
                },
        decreases cfg.empty_bar_addrs@.len() - e_idx,
    {
        let e = cfg.empty_bar_addrs[e_idx];
        if e % 8 != 0 {
            return Err(RingError::UnalignedBarrier { slot: e_idx });
        }
        if !in_region_u32(e, 8, cfg.smem_region_base, cfg.smem_region_bytes) {
            return Err(RingError::SharedOutOfBounds { slot: e_idx });
        }
        e_idx += 1;
    }

    // Check pairwise disjointness: tiles vs tiles, full vs full, empty vs empty, and cross pairs.
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n == cfg.tile_bases@.len() && n == cfg.full_bar_addrs@.len(),
            forall|a: int, b: int|
                0 <= a < i && a < b < n ==> intervals_disjoint(
                    #[trigger] cfg.tile_bases@[a] as int,
                    cfg.slot_bytes as int,
                    #[trigger] cfg.tile_bases@[b] as int,
                    cfg.slot_bytes as int,
                ),
            forall|a: int, b: int|
                0 <= a < i && a < b < n ==> intervals_disjoint(
                    #[trigger] cfg.full_bar_addrs@[a] as int,
                    8,
                    #[trigger] cfg.full_bar_addrs@[b] as int,
                    8,
                ),
            forall|a: int, b: int|
                0 <= a < i && 0 <= b < n ==> intervals_disjoint(
                    #[trigger] cfg.tile_bases@[a] as int,
                    cfg.slot_bytes as int,
                    #[trigger] cfg.full_bar_addrs@[b] as int,
                    8,
                ),
            forall|a: int, b: int|
                0 <= a < i && 0 <= b < cfg.empty_bar_addrs@.len() ==> intervals_disjoint(
                    #[trigger] cfg.tile_bases@[a] as int,
                    cfg.slot_bytes as int,
                    #[trigger] cfg.empty_bar_addrs@[b] as int,
                    8,
                ),
            forall|a: int, b: int|
                0 <= a < i && 0 <= b < cfg.empty_bar_addrs@.len() ==> intervals_disjoint(
                    #[trigger] cfg.full_bar_addrs@[a] as int,
                    8,
                    #[trigger] cfg.empty_bar_addrs@[b] as int,
                    8,
                ),
        decreases n - i,
    {
        let mut j: usize = i + 1;
        while j < n
            invariant
                i < j <= n == cfg.tile_bases@.len() && n == cfg.full_bar_addrs@.len(),
                forall|b: int|
                    i < b < j ==> intervals_disjoint(
                        cfg.tile_bases@[i as int] as int,
                        cfg.slot_bytes as int,
                        #[trigger] cfg.tile_bases@[b] as int,
                        cfg.slot_bytes as int,
                    ),
                forall|b: int|
                    i < b < j ==> intervals_disjoint(
                        cfg.full_bar_addrs@[i as int] as int,
                        8,
                        #[trigger] cfg.full_bar_addrs@[b] as int,
                        8,
                    ),
            decreases n - j,
        {
            if !disjoint_u32(cfg.tile_bases[i], cfg.slot_bytes, cfg.tile_bases[j], cfg.slot_bytes)
                || !disjoint_u32(cfg.full_bar_addrs[i], 8, cfg.full_bar_addrs[j], 8) {
                return Err(RingError::OverlappingSharedStorage);
            }
            j += 1;
        }
        let mut k: usize = 0;
        while k < n
            invariant
                i < n == cfg.tile_bases@.len() && n == cfg.full_bar_addrs@.len(),
                k <= n,
                forall|b: int|
                    0 <= b < k ==> intervals_disjoint(
                        cfg.tile_bases@[i as int] as int,
                        cfg.slot_bytes as int,
                        #[trigger] cfg.full_bar_addrs@[b] as int,
                        8,
                    ),
            decreases n - k,
        {
            if !disjoint_u32(cfg.tile_bases[i], cfg.slot_bytes, cfg.full_bar_addrs[k], 8) {
                return Err(RingError::OverlappingSharedStorage);
            }
            k += 1;
        }
        let mut m: usize = 0;
        while m < cfg.empty_bar_addrs.len()
            invariant
                i < n == cfg.tile_bases@.len() && n == cfg.full_bar_addrs@.len(),
                m <= cfg.empty_bar_addrs@.len(),
                forall|b: int|
                    0 <= b < m ==> intervals_disjoint(
                        cfg.tile_bases@[i as int] as int,
                        cfg.slot_bytes as int,
                        #[trigger] cfg.empty_bar_addrs@[b] as int,
                        8,
                    ),
                forall|b: int|
                    0 <= b < m ==> intervals_disjoint(
                        cfg.full_bar_addrs@[i as int] as int,
                        8,
                        #[trigger] cfg.empty_bar_addrs@[b] as int,
                        8,
                    ),
            decreases cfg.empty_bar_addrs@.len() - m,
        {
            if !disjoint_u32(cfg.tile_bases[i], cfg.slot_bytes, cfg.empty_bar_addrs[m], 8)
                || !disjoint_u32(cfg.full_bar_addrs[i], 8, cfg.empty_bar_addrs[m], 8) {
                return Err(RingError::OverlappingSharedStorage);
            }
            m += 1;
        }
        i += 1;
    }
    let mut ei: usize = 0;
    while ei < cfg.empty_bar_addrs.len()
        invariant
            ei <= cfg.empty_bar_addrs@.len(),
            forall|a: int, b: int|
                0 <= a < ei && a < b < cfg.empty_bar_addrs@.len() ==> intervals_disjoint(
                    #[trigger] cfg.empty_bar_addrs@[a] as int,
                    8,
                    #[trigger] cfg.empty_bar_addrs@[b] as int,
                    8,
                ),
        decreases cfg.empty_bar_addrs@.len() - ei,
    {
        let mut ej: usize = ei + 1;
        while ej < cfg.empty_bar_addrs.len()
            invariant
                ei < ej <= cfg.empty_bar_addrs@.len(),
                forall|b: int|
                    ei < b < ej ==> intervals_disjoint(
                        cfg.empty_bar_addrs@[ei as int] as int,
                        8,
                        #[trigger] cfg.empty_bar_addrs@[b] as int,
                        8,
                    ),
            decreases cfg.empty_bar_addrs@.len() - ej,
        {
            if !disjoint_u32(cfg.empty_bar_addrs[ei], 8, cfg.empty_bar_addrs[ej], 8) {
                return Err(RingError::OverlappingSharedStorage);
            }
            ej += 1;
        }
        ei += 1;
    }
    Ok(())
}

/// Explicitly proves why parity equality across two ring wraps (`iter + 2 * stages`)
/// is NOT a valid generation identity: `parity_passes` succeeds on hardware, yet
/// `phase::waiting_for` rejects the lagging consumer generation `iter / stages`.
pub proof fn lemma_two_wrap_parity_alias_rejected(b: Phase, iter: nat, stages: nat)
    requires
        stages >= 1,
        b.generation == (iter / stages) + 3,
    ensures
        super::mbarrier_ring_slot(iter + stages + stages, stages) == super::mbarrier_ring_slot(
            iter,
            stages,
        ),
        super::mbarrier_ring_phase(iter + stages + stages, stages) == super::mbarrier_ring_phase(
            iter,
            stages,
        ),
        phase::parity_passes(b, super::mbarrier_ring_phase(iter, stages) as int),
        !phase::waiting_for(b, iter / stages, super::mbarrier_ring_phase(iter, stages) as int),
        phase::waiting_for(
            b,
            (iter + stages + stages) / stages,
            super::mbarrier_ring_phase(iter + stages + stages, stages) as int,
        ),
{
    super::lemma_ring_reuses_bit(iter, stages);
}

/// Verified stateful checker for single-stage and N-stage TMA + `mbarrier` rings.
#[derive(Debug)]
pub struct PipelineRing {
    cfg: RingConfig,
    full: Vec<Barrier>,
    empty: Vec<Barrier>,
    lifecycle: Vec<SlotLifecycle>,
    completed_iters: u64,
}

impl PipelineRing {
    pub closed spec fn invariant_holds(&self) -> bool {
        let n = self.cfg.stages as nat;
        &&& spec_ring_layout_valid(&self.cfg)
        &&& self.full@.len() == n
        &&& self.lifecycle@.len() == n
        &&& self.empty@.len() == match self.cfg.drain {
            DrainPolicy::CtaBarSync => 0nat,
            DrainPolicy::EmptyBarrier { .. } => n,
        }
        &&& forall|s: int|
            0 <= s < n ==> {
                let fa = self.cfg.full_bar_addrs@[s] as int;
                let fe = self.cfg.full_expected_arrivals as nat;
                match #[trigger] self.lifecycle@[s] {
                    SlotLifecycle::Empty { next_gen } => {
                        &&& self.full@[s].begins(
                            Phase {
                                address: fa,
                                generation: next_gen as nat,
                                expected: fe,
                                pending: fe,
                                debt: 0,
                                observed: true,
                            },
                        )
                        &&& match self.cfg.drain {
                            DrainPolicy::CtaBarSync => true,
                            DrainPolicy::EmptyBarrier { expected_arrivals, .. } => {
                                let ea = self.cfg.empty_bar_addrs@[s] as int;
                                let ee = expected_arrivals as nat;
                                self.empty@[s].begins(
                                    Phase {
                                        address: ea,
                                        generation: next_gen as nat,
                                        expected: ee,
                                        pending: ee,
                                        debt: 0,
                                        observed: true,
                                    },
                                )
                            },
                        }
                    },
                    SlotLifecycle::Filled { generation, tx_bytes } => {
                        &&& tx_bytes == self.cfg.slot_bytes
                        &&& self.full@[s].begins(
                            Phase {
                                address: fa,
                                generation: (generation as nat) + 1,
                                expected: fe,
                                pending: fe,
                                debt: 0,
                                observed: true,
                            },
                        )
                        &&& match self.cfg.drain {
                            DrainPolicy::CtaBarSync => true,
                            DrainPolicy::EmptyBarrier { expected_arrivals, .. } => {
                                let ea = self.cfg.empty_bar_addrs@[s] as int;
                                let ee = expected_arrivals as nat;
                                self.empty@[s].begins(
                                    Phase {
                                        address: ea,
                                        generation: generation as nat,
                                        expected: ee,
                                        pending: ee,
                                        debt: 0,
                                        observed: true,
                                    },
                                )
                            },
                        }
                    },
                    SlotLifecycle::Reading { generation } => {
                        &&& self.full@[s].begins(
                            Phase {
                                address: fa,
                                generation: (generation as nat) + 1,
                                expected: fe,
                                pending: fe,
                                debt: 0,
                                observed: true,
                            },
                        )
                        &&& match self.cfg.drain {
                            DrainPolicy::CtaBarSync => true,
                            DrainPolicy::EmptyBarrier { expected_arrivals, .. } => {
                                let ea = self.cfg.empty_bar_addrs@[s] as int;
                                let ee = expected_arrivals as nat;
                                self.empty@[s].begins(
                                    Phase {
                                        address: ea,
                                        generation: generation as nat,
                                        expected: ee,
                                        pending: ee,
                                        debt: 0,
                                        observed: true,
                                    },
                                )
                            },
                        }
                    },
                }
            }
    }

    pub closed spec fn config(&self) -> RingConfig {
        self.cfg
    }

    pub closed spec fn lifecycles(&self) -> Seq<SlotLifecycle> {
        self.lifecycle@
    }

    pub closed spec fn completed_count(&self) -> nat {
        self.completed_iters as nat
    }

    pub open spec fn all_slots_empty(&self) -> bool {
        forall|s: int|
            0 <= s < self.lifecycles().len() ==> (#[trigger] self.lifecycles()[s]) is Empty
    }

    /// Initialize a verified pipeline ring from explicit `MbarrierInit` and publication fence
    /// instructions. No caller proof precondition is required.
    pub fn init(
        cfg: RingConfig,
        full_init: &KernelInst,
        empty_init: Option<&KernelInst>,
        pub_fence: &KernelInst,
    ) -> (res: Result<Self, RingError>)
        ensures
            res is Ok ==> {
                let r = res->Ok_0;
                &&& r.invariant_holds()
                &&& r.all_slots_empty()
                &&& r.config() == cfg
                &&& r.completed_count() == 0
                &&& r.lifecycles() =~= Seq::new(
                    cfg.stages as nat,
                    |_s: int| SlotLifecycle::Empty { next_gen: 0 },
                )
            },
    {
        check_ring_layout(&cfg)?;
        let KernelInst::MbarrierInit { expected_arrivals: f_exp, .. } = *full_init else {
            return Err(RingError::MissingInit);
        };
        if f_exp != cfg.full_expected_arrivals {
            return Err(RingError::InvalidArrivalCount);
        }
        if Barrier::published_any_fence(full_init, pub_fence).is_none() {
            return Err(RingError::MissingProxyFence);
        }
        let mut full: Vec<Barrier> = Vec::new();
        let mut empty: Vec<Barrier> = Vec::new();
        let mut lifecycle: Vec<SlotLifecycle> = Vec::new();
        let n = cfg.stages as usize;
        let mut s: usize = 0;
        while s < n
            invariant
                s <= n == cfg.stages as usize,
                spec_ring_layout_valid(&cfg),
                *full_init is MbarrierInit,
                (*full_init)->MbarrierInit_expected_arrivals == cfg.full_expected_arrivals,
                (*pub_fence) is FenceProxyAsyncSharedCta || (
                *pub_fence) is FenceMbarrierInitReleaseCluster,
                full@.len() == s && lifecycle@.len() == s,
                empty@.len() == match cfg.drain {
                    DrainPolicy::CtaBarSync => 0nat,
                    DrainPolicy::EmptyBarrier { .. } => s as nat,
                },
                forall|k: int|
                    0 <= k < s ==> {
                        let fa = cfg.full_bar_addrs@[k] as int;
                        let fe = cfg.full_expected_arrivals as nat;
                        &&& (#[trigger] lifecycle@[k]) == (SlotLifecycle::Empty { next_gen: 0 })
                        &&& full@[k].begins(phase::start(fa, fe))
                        &&& match cfg.drain {
                            DrainPolicy::CtaBarSync => true,
                            DrainPolicy::EmptyBarrier { expected_arrivals, .. } => {
                                let ea = cfg.empty_bar_addrs@[k] as int;
                                empty@[k].begins(phase::start(ea, expected_arrivals as nat))
                            },
                        }
                    },
            decreases n - s,
        {
            let Some(fb) = Barrier::published_any_fence(full_init, pub_fence) else {
                return Err(RingError::MissingInit);
            };
            full.push(fb);
            if let DrainPolicy::EmptyBarrier { expected_arrivals, .. } = &cfg.drain {
                let Some(e_inst) = empty_init else {
                    return Err(RingError::MissingInit);
                };
                let KernelInst::MbarrierInit { expected_arrivals: e_exp, .. } = *e_inst else {
                    return Err(RingError::MissingInit);
                };
                if e_exp != *expected_arrivals {
                    return Err(RingError::InvalidArrivalCount);
                }
                let Some(eb) = Barrier::published_any_fence(e_inst, pub_fence) else {
                    return Err(RingError::MissingProxyFence);
                };
                empty.push(eb);
            }
            lifecycle.push(SlotLifecycle::Empty { next_gen: 0 });
            s += 1;
        }
        Ok(Self { cfg, full, empty, lifecycle, completed_iters: 0 })
    }

    /// Check one pipeline step (`ProduceG2S`, `WaitFull`, or `DrainSlot`), maintaining
    /// exact per-slot phase generations and rejecting `NoWait`, `WrongBytes`, stale parity,
    /// 2-wrap parity aliasing, and premature slot overwrite.
    pub fn step(&mut self, op: &RingStep) -> (res: Result<(), RingError>)
        ensures
            old(self).invariant_holds() ==> final(self).invariant_holds(),
            old(self).invariant_holds() ==> final(self).config() == old(self).config(),
            res is Ok && old(self).invariant_holds() ==> spec_ring_step_valid(
                &old(self).config(),
                old(self).lifecycles(),
                old(self).completed_count(),
                *op,
            ) == Some((final(self).lifecycles(), final(self).completed_count())),
            res is Ok && old(self).invariant_holds() ==> match *op {
                RingStep::ProduceG2S {
                    iter,
                    slot,
                    elected_issuers,
                    expect_tx_bytes,
                    tma_transfer_bytes,
                    extra_arrivals,
                } => {
                    let stages = old(self).config().stages as nat;
                    let g = (iter as nat) / stages;
                    let b = Phase {
                        address: old(self).config().full_bar_addrs@[slot as int] as int,
                        generation: g,
                        expected: old(self).config().full_expected_arrivals as nat,
                        pending: old(self).config().full_expected_arrivals as nat,
                        debt: 0,
                        observed: true,
                    };
                    let r = Remaining {
                        arrivals: (1 + extra_arrivals as nat),
                        expect: expect_tx_bytes as nat,
                        credit: tma_transfer_bytes as nat,
                    };
                    &&& elected_issuers == 1
                    &&& slot as nat == super::mbarrier_ring_slot(iter as nat, stages)
                    &&& expect_tx_bytes == tma_transfer_bytes
                    &&& tma_transfer_bytes == old(self).config().slot_bytes
                    &&& balanced(b, r)
                    &&& exists|steps: Seq<Change>| #[trigger] schedule(r, steps)
                },
                RingStep::WaitFull { iter, slot, claimed_gen, parity } => {
                    let stages = old(self).config().stages as nat;
                    let g = (iter as nat) / stages;
                    let filled = Phase {
                        address: old(self).config().full_bar_addrs@[slot as int] as int,
                        generation: g + 1,
                        expected: old(self).config().full_expected_arrivals as nat,
                        pending: old(self).config().full_expected_arrivals as nat,
                        debt: 0,
                        observed: false,
                    };
                    &&& slot as nat == super::mbarrier_ring_slot(iter as nat, stages)
                    &&& claimed_gen as nat == g
                    &&& parity as nat == super::mbarrier_ring_phase(iter as nat, stages)
                    &&& phase::waiting_for(filled, g, parity as int)
                    &&& phase::parity_passes(filled, parity as int)
                    &&& !phase::waiting_for(filled, g + 2, parity as int)
                    &&& (g >= 2 ==> !phase::waiting_for(filled, (g - 2) as nat, parity as int))
                },
                RingStep::DrainSlot { iter, slot, arrived_consumers, used_bar_sync } => {
                    let stages = old(self).config().stages as nat;
                    let g = (iter as nat) / stages;
                    &&& slot as nat == super::mbarrier_ring_slot(iter as nat, stages)
                    &&& match old(self).config().drain {
                        DrainPolicy::CtaBarSync => used_bar_sync,
                        DrainPolicy::EmptyBarrier { expected_arrivals, .. } => {
                            let eb = Phase {
                                address: old(self).config().empty_bar_addrs@[slot as int] as int,
                                generation: g,
                                expected: expected_arrivals as nat,
                                pending: expected_arrivals as nat,
                                debt: 0,
                                observed: true,
                            };
                            let r = Remaining {
                                arrivals: arrived_consumers as nat,
                                expect: 0,
                                credit: 0,
                            };
                            &&& arrived_consumers == expected_arrivals
                            &&& balanced(eb, r)
                            &&& exists|steps: Seq<Change>| #[trigger] schedule(r, steps)
                        },
                    }
                },
            },
    {
        if self.cfg.stages == 0 || self.lifecycle.len() != self.cfg.stages as usize
            || self.full.len() != self.cfg.stages as usize {
            return Err(RingError::InvalidStages);
        }
        let stages_u64 = self.cfg.stages as u64;
        match *op {
            RingStep::ProduceG2S {
                iter,
                slot,
                elected_issuers,
                expect_tx_bytes,
                tma_transfer_bytes,
                extra_arrivals,
            } => {
                if slot >= self.lifecycle.len() {
                    return Err(RingError::SlotOutOfRange { slot });
                }
                let expected_slot = (iter % stages_u64) as usize;
                if slot != expected_slot {
                    return Err(
                        RingError::WrongSlotForIteration { iter, expected_slot, actual_slot: slot },
                    );
                }
                if elected_issuers != 1 {
                    return Err(RingError::NonElectedTmaIssue { issuers: elected_issuers });
                }
                let next_gen = match self.lifecycle[slot] {
                    SlotLifecycle::Empty { next_gen } => next_gen,
                    SlotLifecycle::Filled { generation, .. }
                    | SlotLifecycle::Reading { generation } => {
                        return Err(
                            RingError::PrematureSlotOverwrite { slot, active_gen: generation },
                        );
                    },
                };
                let iter_gen = iter / stages_u64;
                if iter_gen != next_gen {
                    return Err(
                        RingError::ParityAliasing {
                            slot,
                            expected_gen: next_gen,
                            observed_gen: iter_gen,
                            parity: (iter_gen % 2) as u32,
                        },
                    );
                }
                if expect_tx_bytes != tma_transfer_bytes {
                    return Err(
                        RingError::ByteCountMismatch {
                            expected: expect_tx_bytes,
                            actual: tma_transfer_bytes,
                        },
                    );
                }
                if tma_transfer_bytes != self.cfg.slot_bytes {
                    return Err(
                        RingError::ByteCountMismatch {
                            expected: self.cfg.slot_bytes,
                            actual: tma_transfer_bytes,
                        },
                    );
                }
                if next_gen == u64::MAX || extra_arrivals == u32::MAX {
                    return Err(RingError::BarrierFundingFailed { slot });
                }
                let total_arrivals = extra_arrivals + 1;
                let parity = (next_gen % 2) as u32;
                let ok = self.full[slot].check_tx_phase(
                    next_gen,
                    parity,
                    total_arrivals,
                    expect_tx_bytes,
                    tma_transfer_bytes,
                );
                if !ok {
                    return Err(RingError::BarrierFundingFailed { slot });
                }
                self.lifecycle.set(
                    slot,
                    SlotLifecycle::Filled { generation: next_gen, tx_bytes: tma_transfer_bytes },
                );
                proof {
                    assert(self.lifecycle@ =~= old(self).lifecycle@.update(
                        slot as int,
                        SlotLifecycle::Filled {
                            generation: next_gen,
                            tx_bytes: tma_transfer_bytes,
                        },
                    ));
                }
                Ok(())
            },
            RingStep::WaitFull { iter, slot, claimed_gen, parity } => {
                if slot >= self.lifecycle.len() {
                    return Err(RingError::SlotOutOfRange { slot });
                }
                let expected_slot = (iter % stages_u64) as usize;
                if slot != expected_slot {
                    return Err(
                        RingError::WrongSlotForIteration { iter, expected_slot, actual_slot: slot },
                    );
                }
                let generation = match self.lifecycle[slot] {
                    SlotLifecycle::Filled { generation, .. } => generation,
                    SlotLifecycle::Empty { .. } => return Err(RingError::MissingWait { slot }),
                    SlotLifecycle::Reading { generation } => {
                        return Err(
                            RingError::ParityAliasing {
                                slot,
                                expected_gen: generation,
                                observed_gen: claimed_gen,
                                parity,
                            },
                        );
                    },
                };
                let expected_parity = (generation % 2) as u32;
                if parity > 1 {
                    return Err(
                        RingError::WrongParity { slot, expected: expected_parity, actual: parity },
                    );
                }
                let iter_gen = iter / stages_u64;
                if claimed_gen != generation || iter_gen != generation {
                    let observed = if claimed_gen != generation {
                        claimed_gen
                    } else {
                        iter_gen
                    };
                    if parity == expected_parity {
                        return Err(
                            RingError::ParityAliasing {
                                slot,
                                expected_gen: generation,
                                observed_gen: observed,
                                parity,
                            },
                        );
                    }
                    return Err(
                        RingError::WrongParity { slot, expected: expected_parity, actual: parity },
                    );
                }
                if parity != expected_parity {
                    return Err(
                        RingError::WrongParity { slot, expected: expected_parity, actual: parity },
                    );
                }
                self.lifecycle.set(slot, SlotLifecycle::Reading { generation });
                proof {
                    assert(self.lifecycle@ =~= old(self).lifecycle@.update(
                        slot as int,
                        SlotLifecycle::Reading { generation },
                    ));
                }
                Ok(())
            },
            RingStep::DrainSlot { iter, slot, arrived_consumers, used_bar_sync } => {
                if slot >= self.lifecycle.len() {
                    return Err(RingError::SlotOutOfRange { slot });
                }
                let expected_slot = (iter % stages_u64) as usize;
                if slot != expected_slot {
                    return Err(
                        RingError::WrongSlotForIteration { iter, expected_slot, actual_slot: slot },
                    );
                }
                let generation = match self.lifecycle[slot] {
                    SlotLifecycle::Reading { generation } => generation,
                    SlotLifecycle::Filled { .. } => return Err(RingError::MissingWait { slot }),
                    SlotLifecycle::Empty { .. } => return Err(RingError::UnexpectedDrain { slot }),
                };
                if iter / stages_u64 != generation {
                    return Err(
                        RingError::ParityAliasing {
                            slot,
                            expected_gen: generation,
                            observed_gen: iter / stages_u64,
                            parity: ((iter / stages_u64) % 2) as u32,
                        },
                    );
                }
                if generation == u64::MAX || self.completed_iters == u64::MAX {
                    return Err(RingError::IncompleteDrain { slot });
                }
                match &self.cfg.drain {
                    DrainPolicy::CtaBarSync => {
                        if !used_bar_sync {
                            return Err(RingError::IncompleteDrain { slot });
                        }
                    },
                    DrainPolicy::EmptyBarrier { expected_arrivals, .. } => {
                        if slot >= self.empty.len() || arrived_consumers != *expected_arrivals {
                            return Err(RingError::IncompleteDrain { slot });
                        }
                        let ok = self.empty[slot].check_tx_phase(
                            generation,
                            (generation % 2) as u32,
                            arrived_consumers,
                            0,
                            0,
                        );
                        if !ok {
                            return Err(RingError::IncompleteDrain { slot });
                        }
                    },
                }
                self.lifecycle.set(slot, SlotLifecycle::Empty { next_gen: generation + 1 });
                self.completed_iters += 1;
                proof {
                    assert(self.lifecycle@ =~= old(self).lifecycle@.update(
                        slot as int,
                        SlotLifecycle::Empty { next_gen: (generation + 1) as u64 },
                    ));
                }
                Ok(())
            },
        }
    }

    /// Ensure no slot has an unwaited TMA transfer (`NoWait`) or undrained consumer readers.
    pub fn finish(&self) -> (res: Result<u64, RingError>)
        ensures
            res is Ok ==> self.all_slots_empty() && res->Ok_0 as nat == self.completed_count(),
    {
        let mut s: usize = 0;
        while s < self.lifecycle.len()
            invariant
                s <= self.lifecycle@.len(),
                forall|k: int| 0 <= k < s ==> (#[trigger] self.lifecycle@[k]) is Empty,
            decreases self.lifecycle@.len() - s,
        {
            match self.lifecycle[s] {
                SlotLifecycle::Empty { .. } => {},
                SlotLifecycle::Filled { .. } => return Err(RingError::MissingWait { slot: s }),
                SlotLifecycle::Reading { .. } => {
                    return Err(RingError::UnfinishedPipeline { slot: s });
                },
            }
            s += 1;
        }
        Ok(self.completed_iters)
    }
}

/// Declarative validity and monotonic state transition for one TMA + `mbarrier` pipeline step.
pub open spec fn spec_ring_step_valid(
    cfg: &RingConfig,
    lifecycles: Seq<SlotLifecycle>,
    completed: nat,
    op: RingStep,
) -> Option<(Seq<SlotLifecycle>, nat)> {
    let stages = cfg.stages as nat;
    if stages == 0 || lifecycles.len() != stages {
        None
    } else {
        match op {
            RingStep::ProduceG2S {
                iter,
                slot,
                elected_issuers,
                expect_tx_bytes,
                tma_transfer_bytes,
                extra_arrivals,
            } => {
                let g = (iter as nat) / stages;
                let b = Phase {
                    address: cfg.full_bar_addrs@[slot as int] as int,
                    generation: g,
                    expected: cfg.full_expected_arrivals as nat,
                    pending: cfg.full_expected_arrivals as nat,
                    debt: 0,
                    observed: true,
                };
                let r = Remaining {
                    arrivals: (1 + extra_arrivals as nat),
                    expect: expect_tx_bytes as nat,
                    credit: tma_transfer_bytes as nat,
                };
                if slot < stages && slot as nat == super::mbarrier_ring_slot(iter as nat, stages)
                    && elected_issuers == 1 && lifecycles[slot as int] == (SlotLifecycle::Empty {
                    next_gen: g as u64,
                }) && g < u64::MAX && expect_tx_bytes == tma_transfer_bytes && tma_transfer_bytes
                    == cfg.slot_bytes && 1 + extra_arrivals as nat
                    == cfg.full_expected_arrivals as nat && balanced(b, r) && (exists|
                    steps: Seq<Change>,
                | #[trigger]
                    schedule(r, steps)) {
                    Some(
                        (
                            lifecycles.update(
                                slot as int,
                                SlotLifecycle::Filled {
                                    generation: g as u64,
                                    tx_bytes: tma_transfer_bytes,
                                },
                            ),
                            completed,
                        ),
                    )
                } else {
                    None
                }
            },
            RingStep::WaitFull { iter, slot, claimed_gen, parity } => {
                let g = (iter as nat) / stages;
                let filled = Phase {
                    address: cfg.full_bar_addrs@[slot as int] as int,
                    generation: g + 1,
                    expected: cfg.full_expected_arrivals as nat,
                    pending: cfg.full_expected_arrivals as nat,
                    debt: 0,
                    observed: false,
                };
                if slot < stages && slot as nat == super::mbarrier_ring_slot(iter as nat, stages)
                    && lifecycles[slot as int] == (SlotLifecycle::Filled {
                    generation: g as u64,
                    tx_bytes: cfg.slot_bytes,
                }) && claimed_gen as nat == g && parity as nat == super::mbarrier_ring_phase(
                    iter as nat,
                    stages,
                ) && phase::waiting_for(filled, g, parity as int) && phase::parity_passes(
                    filled,
                    parity as int,
                ) && !phase::waiting_for(filled, g + 2, parity as int) && (g >= 2
                    ==> !phase::waiting_for(filled, (g - 2) as nat, parity as int)) {
                    Some(
                        (
                            lifecycles.update(
                                slot as int,
                                SlotLifecycle::Reading { generation: g as u64 },
                            ),
                            completed,
                        ),
                    )
                } else {
                    None
                }
            },
            RingStep::DrainSlot { iter, slot, arrived_consumers, used_bar_sync } => {
                let g = (iter as nat) / stages;
                let drain_ok = match cfg.drain {
                    DrainPolicy::CtaBarSync => used_bar_sync,
                    DrainPolicy::EmptyBarrier { expected_arrivals, .. } => {
                        let eb = Phase {
                            address: cfg.empty_bar_addrs@[slot as int] as int,
                            generation: g,
                            expected: expected_arrivals as nat,
                            pending: expected_arrivals as nat,
                            debt: 0,
                            observed: true,
                        };
                        let r = Remaining {
                            arrivals: arrived_consumers as nat,
                            expect: 0,
                            credit: 0,
                        };
                        &&& arrived_consumers == expected_arrivals
                        &&& balanced(eb, r)
                        &&& exists|steps: Seq<Change>| #[trigger] schedule(r, steps)
                    },
                };
                if slot < stages && slot as nat == super::mbarrier_ring_slot(iter as nat, stages)
                    && lifecycles[slot as int] == (SlotLifecycle::Reading { generation: g as u64 })
                    && g < u64::MAX && completed < u64::MAX && drain_ok {
                    Some(
                        (
                            lifecycles.update(
                                slot as int,
                                SlotLifecycle::Empty { next_gen: (g + 1) as u64 },
                            ),
                            completed + 1,
                        ),
                    )
                } else {
                    None
                }
            },
        }
    }
}

/// Forward trace semantics for a sequence of `RingStep`s from `(lifecycles, completed)`.
pub open spec fn spec_pipeline_trace_run(
    cfg: &RingConfig,
    lifecycles: Seq<SlotLifecycle>,
    completed: nat,
    trace: Seq<RingStep>,
) -> Option<(Seq<SlotLifecycle>, nat)>
    decreases trace.len(),
{
    if trace.len() == 0 {
        Some((lifecycles, completed))
    } else {
        match spec_pipeline_trace_run(cfg, lifecycles, completed, trace.drop_last()) {
            Some((lc, done)) => spec_ring_step_valid(cfg, lc, done, trace.last()),
            None => None,
        }
    }
}

/// End-to-end declarative soundness predicate for `check_pipeline_trace`: valid layout,
/// every trace step valid/balanced/generation-and-parity-matched/drained, all slots
/// finishing `Empty`, and `completed` matching the exact count of drained iterations.
pub open spec fn spec_pipeline_trace_complete(
    cfg: &RingConfig,
    trace: Seq<RingStep>,
    completed: nat,
) -> bool {
    let init_lc = Seq::new(cfg.stages as nat, |_s: int| SlotLifecycle::Empty { next_gen: 0 });
    &&& spec_ring_layout_valid(cfg)
    &&& match spec_pipeline_trace_run(cfg, init_lc, 0, trace) {
        Some((final_lc, done)) => {
            &&& done == completed
            &&& forall|s: int| 0 <= s < final_lc.len() ==> (#[trigger] final_lc[s]) is Empty
        },
        None => false,
    }
}

/// Verified end-to-end checker over a full single-stage or N-stage TMA pipeline trace
/// (prologue, steady-state across arbitrary generation wraparounds, and final drain).
pub fn check_pipeline_trace(
    cfg: RingConfig,
    full_init: &KernelInst,
    empty_init: Option<&KernelInst>,
    pub_fence: &KernelInst,
    trace: &[RingStep],
) -> (res: Result<u64, RingError>)
    ensures
        res is Ok ==> spec_ring_layout_valid(&cfg),
        res is Ok ==> spec_pipeline_trace_complete(&cfg, trace@, res->Ok_0 as nat),
{
    let ghost orig_cfg = cfg;
    let ghost init_lc = Seq::new(
        orig_cfg.stages as nat,
        |_s: int| SlotLifecycle::Empty { next_gen: 0 },
    );
    let mut ring = PipelineRing::init(cfg, full_init, empty_init, pub_fence)?;
    proof {
        assert(trace@.take(0).len() == 0);
        assert(spec_pipeline_trace_run(&orig_cfg, init_lc, 0, trace@.take(0)) == Some(
            (ring.lifecycles(), ring.completed_count()),
        ));
    }
    let mut i: usize = 0;
    while i < trace.len()
        invariant
            i <= trace@.len(),
            ring.invariant_holds(),
            ring.config() == orig_cfg,
            spec_ring_layout_valid(&orig_cfg),
            spec_pipeline_trace_run(&orig_cfg, init_lc, 0, trace@.take(i as int)) == Some(
                (ring.lifecycles(), ring.completed_count()),
            ),
        decreases trace@.len() - i,
    {
        ring.step(&trace[i])?;
        proof {
            assert(trace@.take((i + 1) as int).drop_last() =~= trace@.take(i as int));
            assert(trace@.take((i + 1) as int).last() == trace@[i as int]);
        }
        i += 1;
    }
    proof {
        assert(trace@.take(trace@.len() as int) =~= trace@);
    }
    ring.finish()
}

/// TMA S2G store epilogue contract (proxy fence, aligned shared source, commit & wait).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct TmaStoreEpilogue {
    pub has_proxy_fence: bool,
    pub elected_issuers: u32,
    pub tile: TmaTileLayout,
    pub has_bulk_commit: bool,
    pub wait_max_pending: Option<u32>,
    pub wait_read_only: bool,
    pub require_global_visible: bool,
}

pub open spec fn spec_tma_store_epilogue_valid(e: TmaStoreEpilogue) -> bool {
    &&& e.has_proxy_fence
    &&& e.elected_issuers == 1
    &&& crate::swizzle::spec_tma_tile_valid(e.tile)
    &&& e.has_bulk_commit
    &&& match e.wait_max_pending {
        Some(n) => n <= 7 && (!e.require_global_visible || (n == 0 && !e.wait_read_only)),
        None => false,
    }
}

/// Verified executable checker for TMA S2G store epilogues (`fence.proxy.async.shared::cta`,
/// aligned shared source, elected issue, `cp.async.bulk.commit_group`, `wait_group`).
pub fn check_tma_store_epilogue(epilogue: &TmaStoreEpilogue) -> (res: Result<u32, RingError>)
    ensures
        res is Ok <==> spec_tma_store_epilogue_valid(*epilogue),
{
    if !epilogue.has_proxy_fence {
        return Err(RingError::MissingProxyFence);
    }
    if epilogue.elected_issuers != 1 {
        return Err(RingError::NonElectedTmaIssue { issuers: epilogue.elected_issuers });
    }
    let total_bytes = match check_tma_ldmatrix_correspondence(&epilogue.tile) {
        Ok(b) => b,
        Err(crate::swizzle::SwizzleError::UnalignedBase) => {
            return Err(RingError::UnalignedSharedBase { slot: 0 });
        },
        Err(_) => return Err(RingError::SharedOutOfBounds { slot: 0 }),
    };
    if !epilogue.has_bulk_commit {
        return Err(RingError::MissingBulkCommit);
    }
    let Some(max_pending) = epilogue.wait_max_pending else {
        return Err(RingError::InvalidBulkWait);
    };
    if max_pending > 7 {
        return Err(RingError::InvalidBulkWait);
    }
    if epilogue.require_global_visible && (max_pending != 0 || epilogue.wait_read_only) {
        return Err(RingError::InvalidBulkWait);
    }
    Ok(total_bytes)
}

pub open spec fn spec_box_product(dims: Seq<u32>) -> int
    decreases dims.len(),
{
    if dims.len() == 0 {
        1
    } else {
        spec_box_product(dims.drop_last()) * (dims.last() as int)
    }
}

pub open spec fn spec_tensor_map_decl_valid(
    m: &CoreTensorMapDecl,
    buf_elem_bytes: Seq<u32>,
) -> bool {
    let rank = m.box_dims@.len();
    &&& 1 <= rank <= 5
    &&& m.elem_strides@.len() == rank
    &&& (m.buf_id as int) < buf_elem_bytes.len()
    &&& ({
        let eb = buf_elem_bytes[m.buf_id as int];
        &&& (eb == 1 || eb == 2 || eb == 4)
        &&& crate::swizzle::tma_box_row_bytes_valid(
            m.swizzle,
            (m.box_dims@[0] as int) * (eb as int),
        )
        &&& spec_box_product(m.box_dims@) * (eb as int) <= u32::MAX
    })
    &&& forall|d: int|
        0 <= d < rank ==> 1 <= #[trigger] m.box_dims@[d] <= 256 && 1 <= m.elem_strides@[d] <= 8
}

pub open spec fn spec_launch_has_tmap_param(l: &CoreLaunch, map_id: u32) -> bool {
    exists|k: int|
        0 <= k < l.params@.len() && (#[trigger] l.params@[k]).kind == (CoreParamKind::TensorMap {
            map_id,
        })
}

fn check_single_tensor_map(m: &CoreTensorMapDecl, buf_elem_bytes: &[u32], index: usize) -> (res:
    Result<u32, RingError>)
    ensures
        res is Ok <==> spec_tensor_map_decl_valid(m, buf_elem_bytes@),
        res is Ok ==> res->Ok_0 as int == spec_box_product(m.box_dims@) * (
        buf_elem_bytes@[m.buf_id as int] as int),
{
    let rank = m.box_dims.len();
    if rank == 0 || rank > 5 || m.elem_strides.len() != rank {
        return Err(RingError::InvalidTensorMap { index });
    }
    if (m.buf_id as usize) >= buf_elem_bytes.len() {
        return Err(RingError::InvalidTensorMap { index });
    }
    let eb = buf_elem_bytes[m.buf_id as usize];
    if eb != 1 && eb != 2 && eb != 4 {
        return Err(RingError::InvalidTensorMap { index });
    }
    let mut d: usize = 0;
    let mut prod: u64 = 1;
    while d < rank
        invariant
            d <= rank <= 5,
            rank == m.box_dims@.len() == m.elem_strides@.len(),
            prod as int == spec_box_product(m.box_dims@.take(d as int)),
            1 <= prod <= if d == 0 {
                1u64
            } else if d == 1 {
                256u64
            } else if d == 2 {
                65_536u64
            } else if d == 3 {
                16_777_216u64
            } else if d == 4 {
                4_294_967_296u64
            } else {
                1_099_511_627_776u64
            },
            forall|k: int|
                0 <= k < d ==> 1 <= #[trigger] m.box_dims@[k] <= 256 && 1 <= m.elem_strides@[k]
                    <= 8,
        decreases rank - d,
    {
        let dim = m.box_dims[d];
        let stride = m.elem_strides[d];
        if dim == 0 || dim > 256 || stride == 0 || stride > 8 {
            return Err(RingError::InvalidTensorMap { index });
        }
        proof {
            let cap: u64 = if d == 0 {
                1u64
            } else if d == 1 {
                256u64
            } else if d == 2 {
                65_536u64
            } else if d == 3 {
                16_777_216u64
            } else {
                4_294_967_296u64
            };
            assert(1 <= (prod as int) * (dim as int) <= (cap as int) * 256) by (nonlinear_arith)
                requires
                    1 <= prod <= cap,
                    1 <= dim <= 256,
            ;
        }
        let next = prod * (dim as u64);
        proof {
            assert(m.box_dims@.take((d + 1) as int).drop_last() =~= m.box_dims@.take(d as int));
            assert(m.box_dims@.take((d + 1) as int).last() == dim);
        }
        prod = next;
        d += 1;
    }
    assert(m.box_dims@.take(rank as int) =~= m.box_dims@);
    proof {
        assert(1 <= m.box_dims@[0] <= 256);
        assert((m.box_dims@[0] as int) * (eb as int) <= 1024) by (nonlinear_arith)
            requires
                1 <= m.box_dims@[0] <= 256,
                eb == 1 || eb == 2 || eb == 4,
        ;
        assert((prod as int) * (eb as int) <= 4_398_046_511_104) by (nonlinear_arith)
            requires
                1 <= prod <= 1_099_511_627_776u64,
                eb == 1 || eb == 2 || eb == 4,
        ;
    }
    let inner_bytes = (m.box_dims[0] as u64) * (eb as u64);
    let swz_ok = match m.swizzle {
        SwizzleKind::Linear => inner_bytes > 0 && inner_bytes % 16 == 0,
        SwizzleKind::Xor32B => inner_bytes == 32,
        SwizzleKind::Xor64B => inner_bytes == 64,
        SwizzleKind::Xor128B => inner_bytes == 128,
        SwizzleKind::Pad16B => false,
    };
    if !swz_ok {
        return Err(RingError::InvalidTensorMap { index });
    }
    let total_u64 = prod * (eb as u64);
    if total_u64 > u32::MAX as u64 {
        return Err(RingError::InvalidTensorMap { index });
    }
    Ok(total_u64 as u32)
}

fn has_tmap_param(l: &CoreLaunch, map_id: u32) -> (found: bool)
    ensures
        found == spec_launch_has_tmap_param(l, map_id),
{
    let mut k: usize = 0;
    while k < l.params.len()
        invariant
            k <= l.params@.len(),
            forall|j: int|
                0 <= j < k ==> (#[trigger] l.params@[j]).kind != (CoreParamKind::TensorMap {
                    map_id,
                }),
        decreases l.params@.len() - k,
    {
        if matches!(l.params[k].kind, CoreParamKind::TensorMap { map_id: id } if id == map_id) {
            return true;
        }
        k += 1;
    }
    false
}

/// Verified launch-level TMA descriptor validator ready for `scalar/verdict.rs` integration:
/// validates every `CoreTensorMapDecl` (rank, extents, strides, swizzle pitch, buffer binding,
/// matching ABI `.param` entry, pairwise unique `map_id`) and returns the exact tile byte payload
/// per tensor map.
pub fn check_tma_launch_descriptors(launch: &CoreLaunch, buf_elem_bytes: &[u32]) -> (res: Result<
    Vec<u32>,
    RingError,
>)
    ensures
        res is Ok ==> {
            let bytes = res->Ok_0@;
            &&& bytes.len() == launch.tensor_maps@.len()
            &&& forall|i: int, j: int|
                0 <= i < j < launch.tensor_maps@.len() ==> (
                #[trigger] launch.tensor_maps@[i]).map_id != (
                #[trigger] launch.tensor_maps@[j]).map_id
            &&& forall|i: int|
                0 <= i < launch.tensor_maps@.len() ==> {
                    let m = #[trigger] launch.tensor_maps@[i];
                    &&& spec_tensor_map_decl_valid(&m, buf_elem_bytes@)
                    &&& spec_launch_has_tmap_param(launch, m.map_id)
                    &&& bytes[i] as int == spec_box_product(m.box_dims@) * (
                    buf_elem_bytes@[m.buf_id as int] as int)
                }
        },
{
    let mut out: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < launch.tensor_maps.len()
        invariant
            i <= launch.tensor_maps@.len(),
            out@.len() == i,
            forall|a: int, b: int|
                0 <= a < b < i ==> (#[trigger] launch.tensor_maps@[a]).map_id != (
                #[trigger] launch.tensor_maps@[b]).map_id,
            forall|j: int|
                0 <= j < i ==> {
                    let m = #[trigger] launch.tensor_maps@[j];
                    &&& spec_tensor_map_decl_valid(&m, buf_elem_bytes@)
                    &&& spec_launch_has_tmap_param(launch, m.map_id)
                    &&& out@[j] as int == spec_box_product(m.box_dims@) * (
                    buf_elem_bytes@[m.buf_id as int] as int)
                },
        decreases launch.tensor_maps@.len() - i,
    {
        let m = &launch.tensor_maps[i];
        let mid = m.map_id;
        let mut prev: usize = 0;
        while prev < i
            invariant
                prev <= i < launch.tensor_maps@.len(),
                mid == launch.tensor_maps@[i as int].map_id,
                forall|a: int| 0 <= a < prev ==> (#[trigger] launch.tensor_maps@[a]).map_id != mid,
            decreases i - prev,
        {
            if launch.tensor_maps[prev].map_id == mid {
                return Err(RingError::InvalidTensorMap { index: i });
            }
            prev += 1;
        }
        let tile_bytes = check_single_tensor_map(m, buf_elem_bytes, i)?;
        if !has_tmap_param(launch, m.map_id) {
            return Err(RingError::MissingTensorMapParam { map_id: m.map_id });
        }
        out.push(tile_bytes);
        i += 1;
    }
    Ok(out)
}

/// Lift any checked `ProduceG2S` balance summary to an arbitrary hardware completion interleaving
/// (including split TMA byte completions) via `transaction::lemma_order`.
pub proof fn lemma_ring_produce_interleaving_sound(
    b: Phase,
    r: Remaining,
    canonical_steps: Seq<Change>,
    actual_interleaving: Seq<Change>,
)
    requires
        balanced(b, r),
        schedule(r, canonical_steps),
        schedule(r, actual_interleaving),
    ensures
        execute(b, actual_interleaving) == Some(
            Phase {
                generation: b.generation + 1,
                pending: b.expected,
                debt: 0,
                observed: false,
                ..b
            },
        ),
        forall|i: int|
            0 <= i < actual_interleaving.len() ==> {
                let pre = #[trigger] execute(b, actual_interleaving.take(i));
                &&& pre is Some && pre->Some_0.generation == b.generation && phase::valid(
                    pre->Some_0,
                )
            },
{
    super::transaction::lemma_order(b, r, canonical_steps, actual_interleaving);
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_model::ir::{KernelInst::*, MbarTarget};
    use verikernel_model::launch::{CoreParamDecl, DimExpr, TargetArch};

    fn init_inst(expected_arrivals: u32) -> KernelInst {
        MbarrierInit {
            target: MbarTarget::StaticRegion { region_id: 0 },
            expected_arrivals,
        }
    }

    fn single_stage_transfer_cfg() -> RingConfig {
        RingConfig {
            stages: 1,
            full_expected_arrivals: 1,
            drain: DrainPolicy::CtaBarSync,
            slot_bytes: 512,
            swizzle: SwizzleKind::Linear,
            tile_bases: vec![128],
            full_bar_addrs: vec![640],
            empty_bar_addrs: vec![],
            smem_region_base: 0,
            smem_region_bytes: 1024,
            has_proxy_fence: true,
        }
    }

    fn multi_stage_cfg(stages: u32, tile_bytes: u32, consumers: u32) -> RingConfig {
        let mut tile_bases = Vec::new();
        let mut full_bar_addrs = Vec::new();
        let mut empty_bar_addrs = Vec::new();
        let mut cursor = 0u32;
        for _ in 0..stages {
            tile_bases.push(cursor);
            cursor += tile_bytes;
        }
        for _ in 0..stages {
            full_bar_addrs.push(cursor);
            cursor += 8;
        }
        for _ in 0..stages {
            empty_bar_addrs.push(cursor);
            cursor += 8;
        }
        RingConfig {
            stages,
            full_expected_arrivals: 1,
            drain: DrainPolicy::EmptyBarrier {
                expected_arrivals: consumers,
                bar_id: Some(1),
                block_threads: 384,
                partition_counts: vec![128, 128],
                all_warp_uniform: true,
            },
            slot_bytes: tile_bytes,
            swizzle: SwizzleKind::Xor128B,
            tile_bases,
            full_bar_addrs,
            empty_bar_addrs,
            smem_region_base: 0,
            smem_region_bytes: cursor + 64,
            has_proxy_fence: true,
        }
    }

    #[test]
    fn single_stage_transfer_passes_and_rejects_no_wait_wrong_bytes_and_bad_alignment() {
        let init = init_inst(1);
        let fence = FenceProxyAsyncSharedCta;

        let good_trace = [
            RingStep::ProduceG2S {
                iter: 0,
                slot: 0,
                elected_issuers: 1,
                expect_tx_bytes: 512,
                tma_transfer_bytes: 512,
                extra_arrivals: 0,
            },
            RingStep::WaitFull {
                iter: 0,
                slot: 0,
                claimed_gen: 0,
                parity: 0,
            },
            RingStep::DrainSlot {
                iter: 0,
                slot: 0,
                arrived_consumers: 0,
                used_bar_sync: true,
            },
        ];
        assert_eq!(
            check_pipeline_trace(
                single_stage_transfer_cfg(),
                &init,
                None,
                &fence,
                &good_trace
            ),
            Ok(1)
        );

        // NoWait control (missing mbarrier_wait_parity before drain or exit).
        let no_wait_drain = [good_trace[0], good_trace[2]];
        assert_eq!(
            check_pipeline_trace(
                single_stage_transfer_cfg(),
                &init,
                None,
                &fence,
                &no_wait_drain
            ),
            Err(RingError::MissingWait { slot: 0 })
        );
        assert_eq!(
            check_pipeline_trace(
                single_stage_transfer_cfg(),
                &init,
                None,
                &fence,
                &good_trace[..1]
            ),
            Err(RingError::MissingWait { slot: 0 })
        );

        // WrongBytes control (528 expected vs 512 transferred, matching consumer/transfer.rs).
        let wrong_bytes = [
            RingStep::ProduceG2S {
                iter: 0,
                slot: 0,
                elected_issuers: 1,
                expect_tx_bytes: 528,
                tma_transfer_bytes: 512,
                extra_arrivals: 0,
            },
            good_trace[1],
            good_trace[2],
        ];
        assert_eq!(
            check_pipeline_trace(
                single_stage_transfer_cfg(),
                &init,
                None,
                &fence,
                &wrong_bytes
            ),
            Err(RingError::ByteCountMismatch {
                expected: 528,
                actual: 512,
            })
        );

        // Non-elected TMA issue (e.g. whole warp issuing TMA G2S without leader guard).
        let non_elected = [RingStep::ProduceG2S {
            iter: 0,
            slot: 0,
            elected_issuers: 32,
            expect_tx_bytes: 512,
            tma_transfer_bytes: 512,
            extra_arrivals: 0,
        }];
        assert_eq!(
            check_pipeline_trace(
                single_stage_transfer_cfg(),
                &init,
                None,
                &fence,
                &non_elected
            ),
            Err(RingError::NonElectedTmaIssue { issuers: 32 })
        );

        // Unaligned shared base (64 is not 128B-aligned for Linear TMA).
        let mut unaligned = single_stage_transfer_cfg();
        unaligned.tile_bases = vec![64];
        assert_eq!(
            check_pipeline_trace(unaligned, &init, None, &fence, &good_trace),
            Err(RingError::UnalignedSharedBase { slot: 0 })
        );

        // Missing proxy fence.
        let mut no_fence = single_stage_transfer_cfg();
        no_fence.has_proxy_fence = false;
        assert_eq!(
            check_pipeline_trace(no_fence, &init, None, &fence, &good_trace),
            Err(RingError::MissingProxyFence)
        );
        assert_eq!(
            check_pipeline_trace(
                single_stage_transfer_cfg(),
                &BarSync,
                None,
                &fence,
                &good_trace
            ),
            Err(RingError::MissingInit)
        );
        assert_eq!(
            check_pipeline_trace(
                single_stage_transfer_cfg(),
                &init,
                None,
                &BarSync,
                &good_trace
            ),
            Err(RingError::MissingProxyFence)
        );

        // Overlapping barrier and tile storage.
        let mut overlap = single_stage_transfer_cfg();
        overlap.full_bar_addrs = vec![256];
        assert_eq!(
            check_pipeline_trace(overlap, &init, None, &fence, &good_trace),
            Err(RingError::OverlappingSharedStorage)
        );
    }

    #[test]
    fn multi_stage_ring_wraparound_accepts_pipelined_schedules_and_rejects_two_wrap_aliasing() {
        for (stages, iters) in [(2u32, 8u64), (3u32, 9u64)] {
            let f_init = init_inst(1);
            let e_init = init_inst(256);
            let fence = FenceMbarrierInitReleaseCluster;

            // Pipelined prologue (fill all `stages` slots) + steady-state wraparound across 3+ wraps + drain!
            let mut trace = Vec::new();
            for iter in 0..stages as u64 {
                trace.push(RingStep::ProduceG2S {
                    iter,
                    slot: (iter % stages as u64) as usize,
                    elected_issuers: 1,
                    expect_tx_bytes: 8192,
                    tma_transfer_bytes: 8192,
                    extra_arrivals: 0,
                });
            }
            for iter in 0..iters {
                let slot = (iter % stages as u64) as usize;
                let generation = iter / stages as u64;
                let parity = (generation % 2) as u32;
                trace.push(RingStep::WaitFull {
                    iter,
                    slot,
                    claimed_gen: generation,
                    parity,
                });
                trace.push(RingStep::DrainSlot {
                    iter,
                    slot,
                    arrived_consumers: 256,
                    used_bar_sync: false,
                });
                let next_iter = iter + stages as u64;
                if next_iter < iters {
                    trace.push(RingStep::ProduceG2S {
                        iter: next_iter,
                        slot,
                        elected_issuers: 1,
                        expect_tx_bytes: 8192,
                        tma_transfer_bytes: 8192,
                        extra_arrivals: 0,
                    });
                }
            }
            assert_eq!(
                check_pipeline_trace(
                    multi_stage_cfg(stages, 8192, 256),
                    &f_init,
                    Some(&e_init),
                    &fence,
                    &trace
                ),
                Ok(iters)
            );

            // Negative 1: 2-wrap parity aliasing (`iter + 2*stages` shares parity bit 0 with `iter = 0`,
            // yet claiming `claimed_gen = 0` at `iter = 2*stages` MUST be rejected as ParityAliasing!).
            let alias_iter = 2 * stages as u64;
            let mut ring = PipelineRing::init(
                multi_stage_cfg(stages, 8192, 256),
                &f_init,
                Some(&e_init),
                &fence,
            )
            .unwrap();
            for iter in 0..alias_iter {
                let slot = (iter % stages as u64) as usize;
                let generation = iter / stages as u64;
                ring.step(&RingStep::ProduceG2S {
                    iter,
                    slot,
                    elected_issuers: 1,
                    expect_tx_bytes: 8192,
                    tma_transfer_bytes: 8192,
                    extra_arrivals: 0,
                })
                .unwrap();
                ring.step(&RingStep::WaitFull {
                    iter,
                    slot,
                    claimed_gen: generation,
                    parity: (generation % 2) as u32,
                })
                .unwrap();
                ring.step(&RingStep::DrainSlot {
                    iter,
                    slot,
                    arrived_consumers: 256,
                    used_bar_sync: false,
                })
                .unwrap();
            }
            ring.step(&RingStep::ProduceG2S {
                iter: alias_iter,
                slot: 0,
                elected_issuers: 1,
                expect_tx_bytes: 8192,
                tma_transfer_bytes: 8192,
                extra_arrivals: 0,
            })
            .unwrap();
            // Same parity (0 == 2 % 2) but stale generation 0 vs actual generation 2!
            assert_eq!(
                ring.step(&RingStep::WaitFull {
                    iter: alias_iter,
                    slot: 0,
                    claimed_gen: 0,
                    parity: 0,
                }),
                Err(RingError::ParityAliasing {
                    slot: 0,
                    expected_gen: 2,
                    observed_gen: 0,
                    parity: 0,
                })
            );
            // Wrong parity bit (1 instead of 0 for gen 2).
            assert_eq!(
                ring.step(&RingStep::WaitFull {
                    iter: alias_iter,
                    slot: 0,
                    claimed_gen: 2,
                    parity: 1,
                }),
                Err(RingError::WrongParity {
                    slot: 0,
                    expected: 0,
                    actual: 1,
                })
            );

            // Negative 2: premature slot overwrite (producer writes `iter = stages` into slot 0
            // while consumer is still Reading `iter = 0` without completing `DrainSlot`!).
            let mut ring2 = PipelineRing::init(
                multi_stage_cfg(stages, 8192, 256),
                &f_init,
                Some(&e_init),
                &fence,
            )
            .unwrap();
            ring2
                .step(&RingStep::ProduceG2S {
                    iter: 0,
                    slot: 0,
                    elected_issuers: 1,
                    expect_tx_bytes: 8192,
                    tma_transfer_bytes: 8192,
                    extra_arrivals: 0,
                })
                .unwrap();
            ring2
                .step(&RingStep::WaitFull {
                    iter: 0,
                    slot: 0,
                    claimed_gen: 0,
                    parity: 0,
                })
                .unwrap();
            assert_eq!(
                ring2.step(&RingStep::ProduceG2S {
                    iter: stages as u64,
                    slot: 0,
                    elected_issuers: 1,
                    expect_tx_bytes: 8192,
                    tma_transfer_bytes: 8192,
                    extra_arrivals: 0,
                }),
                Err(RingError::PrematureSlotOverwrite {
                    slot: 0,
                    active_gen: 0,
                })
            );
            // Incomplete consumer drain (128 != 256).
            assert_eq!(
                ring2.step(&RingStep::DrainSlot {
                    iter: 0,
                    slot: 0,
                    arrived_consumers: 128,
                    used_bar_sync: false,
                }),
                Err(RingError::IncompleteDrain { slot: 0 })
            );
            // Exiting while still reading is rejected.
            assert_eq!(
                ring2.finish(),
                Err(RingError::UnfinishedPipeline { slot: 0 })
            );
        }
    }

    #[test]
    fn tma_store_epilogue_and_launch_descriptors_enforce_contracts() {
        let epilogue = TmaStoreEpilogue {
            has_proxy_fence: true,
            elected_issuers: 1,
            tile: TmaTileLayout {
                swizzle: SwizzleKind::Xor128B,
                box_cols: 64,
                box_rows: 64,
                elem_bytes: 2,
                smem_base: 1024,
                region_base: 0,
                region_bytes: 16_384,
            },
            has_bulk_commit: true,
            wait_max_pending: Some(0),
            wait_read_only: false,
            require_global_visible: true,
        };
        assert_eq!(check_tma_store_epilogue(&epilogue), Ok(8192));
        let mut read_only = epilogue;
        read_only.wait_read_only = true;
        assert_eq!(
            check_tma_store_epilogue(&read_only),
            Err(RingError::InvalidBulkWait)
        );
        read_only.require_global_visible = false;
        assert_eq!(check_tma_store_epilogue(&read_only), Ok(8192));
        let mut no_fence = epilogue;
        no_fence.has_proxy_fence = false;
        assert_eq!(
            check_tma_store_epilogue(&no_fence),
            Err(RingError::MissingProxyFence)
        );
        let mut unaligned = epilogue;
        unaligned.tile.smem_base = 128;
        assert_eq!(
            check_tma_store_epilogue(&unaligned),
            Err(RingError::UnalignedSharedBase { slot: 0 })
        );

        let mut launch = CoreLaunch {
            entry_name: b"gemm".to_vec(),
            target_arch: TargetArch::Sm90a,
            block: [384, 1, 1],
            grid: [DimExpr::Const { val: 1 }; 3],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 0,
            maxnreg: None,
            params: vec![
                CoreParamDecl {
                    param_id: 0,
                    name: b"a".to_vec(),
                    kind: CoreParamKind::Ptr { buf_id: 0 },
                },
                CoreParamDecl {
                    param_id: 1,
                    name: b"tm_a".to_vec(),
                    kind: CoreParamKind::TensorMap { map_id: 0 },
                },
                CoreParamDecl {
                    param_id: 2,
                    name: b"tm_b".to_vec(),
                    kind: CoreParamKind::TensorMap { map_id: 1 },
                },
            ],
            tensor_maps: vec![
                CoreTensorMapDecl {
                    map_id: 0,
                    buf_id: 0,
                    box_dims: vec![256],
                    elem_strides: vec![1],
                    swizzle: SwizzleKind::Linear,
                    oob_zero: false,
                },
                CoreTensorMapDecl {
                    map_id: 1,
                    buf_id: 0,
                    box_dims: vec![64, 64, 1, 1],
                    elem_strides: vec![1, 1, 1, 1],
                    swizzle: SwizzleKind::Xor128B,
                    oob_zero: false,
                },
            ],
            shared_regions: vec![],
        };
        assert_eq!(
            check_tma_launch_descriptors(&launch, &[2]),
            Ok(vec![512, 8192])
        );
        launch.tensor_maps[1].box_dims[0] = 32; // 64 bytes invalid for Xor128B
        assert_eq!(
            check_tma_launch_descriptors(&launch, &[2]),
            Err(RingError::InvalidTensorMap { index: 1 })
        );
        launch.tensor_maps[1].box_dims[0] = 64;
        launch.tensor_maps[1].map_id = 0; // duplicate map_id rejected
        assert_eq!(
            check_tma_launch_descriptors(&launch, &[2]),
            Err(RingError::InvalidTensorMap { index: 1 })
        );
        launch.tensor_maps[1].map_id = 1;
        launch.params.pop();
        assert_eq!(
            check_tma_launch_descriptors(&launch, &[2]),
            Err(RingError::MissingTensorMapParam { map_id: 1 })
        );
    }
}
