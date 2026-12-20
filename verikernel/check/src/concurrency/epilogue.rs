//! Verified `stmatrix` + `tma_store_s2g` (`bulk_commit_group` / `bulk_wait_group`)
//! epilogue safety specifications, layout checker, and core lemmas.
//!
//! Enforces:
//! - Aligned, swizzled, pairwise-disjoint shared staging tiles (`TmaTileLayout`),
//! - 16-byte aligned `StMatrixX4B16` shared writes followed by both writer-group
//!   synchronization (requiring full CTA arrival for `bar.sync 0` and valid partition
//!   progress for named barriers) and `FenceProxyAsyncSharedCta` before async-proxy TMA reads,
//! - Single-thread elected `TmaStoreS2G` issue and `BulkCommitGroup` sealing,
//! - `BulkWaitGroup { read_only: true }` slot-reuse safety (`smem_read_done`) without
//!   falsely claiming global visibility, and mandatory `BulkWaitGroup { max_pending: 0,
//!   read_only: false }` global retirement before kernel exit.
use crate::concurrency::ring::*;
use crate::concurrency::*;
use crate::swizzle::*;
use verikernel_model::ir::KernelInst;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::satisfaction::general::*;
use vstd::prelude::*;

pub use super::epilogue_trace::{check_epilogue_instructions, check_stmatrix_tma_epilogue_trace};

verus! {

/// Shared-memory row alignment required by `stmatrix.sync.aligned.x4.m8n8.shared.b16`.
pub const STMATRIX_ROW_ALIGN: u32 = 16;

/// Architectural ceiling on `cp.async.bulk.wait_group` pending group parameter.
pub const BULK_WAIT_MAX_PENDING: u32 = 7;

/// Static configuration of a single-buffered or multi-buffered `stmatrix` -> TMA S2G epilogue.
#[derive(PartialEq, Eq, Debug)]
pub struct StMatrixTmaEpilogueConfig {
    pub writer_threads: u32,
    pub block_threads: u32,
    pub tiles: Vec<TmaTileLayout>,
    pub stmatrix_trans: bool,
}

/// Explicit rejection reasons for malformed or invalid `stmatrix` + TMA S2G epilogues.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum EpilogueError {
    EmptyStagingSlots,
    InvalidWriterThreads,
    InvalidStagingTile { slot: usize },
    OverlappingStagingTiles { slot_a: usize, slot_b: usize },
    SlotOutOfRange { slot: usize },
    UnalignedStMatrixRow { slot: usize, row_offset: u32 },
    StMatrixOutOfBounds { slot: usize, row_offset: u32 },
    PrematureSlotReuse { slot: usize, pending_group: u64 },
    WrongWriterCount { expected: u32, actual: u32 },
    InvalidWriterBarrier,
    MissingStMatrixWrite { slot: usize },
    MissingWriterSync { slot: usize },
    MissingProxyFence { slot: usize },
    NonElectedTmaStore { issuers: u32 },
    MissingBulkCommit,
    InvalidBulkWait { max_pending: u32 },
    UncommittedStoresAtExit { count: u64 },
    UnretiredStoresAtExit { pending_groups: u64 },
    InstructionMismatch,
}

/// Monotonic lifecycle of one shared staging tile in an `stmatrix` -> TMA S2G epilogue.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum EpilogueSlotState {
    /// Free for generic-proxy `StMatrixX4B16` writes; zero unread TMA S2G stores reference it.
    Free,
    /// Written by `StMatrixX4B16`; requires both writer synchronization and CTA async-proxy fence.
    Written { synced: bool, fenced: bool },
    /// Elected `TmaStoreS2G` issued; awaiting `BulkCommitGroup` sealing into a group id.
    StoreUncommitted,
    /// Committed into `group_id`; reusable for `StMatrixWrite` only once `smem_read_done` holds.
    StoreInFlight { group_id: u64, smem_read_done: bool },
}

/// One observable step in an `stmatrix` + `tma_store_s2g` epilogue trace.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum EpilogueStep {
    /// Warp/warpgroup `StMatrixX4B16` writing `write_bytes` at `row_offset` inside `slot`.
    StMatrixWrite { slot: usize, row_offset: u32, write_bytes: u32, writer_threads: u32 },
    /// CTA `bar.sync 0` (`bar_id: None`) or named warpgroup barrier (`bar_id: Some(id)`).
    WriterBarrier { arrived_threads: u32, bar_id: Option<u32>, all_warp_uniform: bool },
    /// `fence.proxy.async.shared::cta` ordering generic `stmatrix` writes before TMA S2G reads.
    ProxyFenceAsyncShared,
    /// Single elected thread issuing `cp.async.bulk.tensor` S2G from `slot`.
    TmaStoreIssue { slot: usize, elected_issuers: u32, map_id: u32 },
    /// `cp.async.bulk.commit_group` assigning all uncommitted stores to monotonic `next_group`.
    BulkCommit,
    /// `cp.async.bulk.wait_group{.read} max_pending`.
    BulkWait { max_pending: u32, read_only: bool },
}

/// Verified summary of a complete `stmatrix` + TMA S2G epilogue trace.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct VerifiedEpilogueSummary {
    pub committed_groups: u64,
    pub retired_stores: u64,
    pub staging_slots: usize,
}

/// Ghost state-machine snapshot across a validated epilogue trace prefix.
pub ghost struct EpilogueTraceState {
    pub slots: Seq<EpilogueSlotState>,
    pub next_group: nat,
    pub global_retired_groups: nat,
    pub uncommitted_stores: nat,
    pub total_stores: nat,
}

/// Exact byte footprint of one validated `TmaTileLayout`.
pub open spec fn spec_tile_total_bytes(tile: TmaTileLayout) -> int {
    (tile.box_rows as int) * ((tile.box_cols as int) * (tile.elem_bytes as int))
}

/// Whether `BulkWaitGroup { max_pending }` drains committed `group_id` when `next_group`
/// groups have been committed so far (matches `general::bulk_wait_ready`).
pub open spec fn spec_bulk_wait_drains_group(
    next_group: nat,
    group_id: nat,
    max_pending: nat,
) -> bool {
    group_id + max_pending < next_group
}

/// Static layout validity of `StMatrixTmaEpilogueConfig`: valid writer count, valid
/// swizzled tiles, and pairwise disjoint shared-memory staging slots.
pub open spec fn spec_epilogue_config_valid(cfg: &StMatrixTmaEpilogueConfig) -> bool {
    &&& cfg.tiles@.len() >= 1
    &&& cfg.block_threads > 0 && cfg.block_threads <= 1024 && cfg.block_threads % 32 == 0
    &&& cfg.writer_threads > 0 && cfg.writer_threads <= cfg.block_threads && cfg.writer_threads % 32
        == 0
    &&& forall|i: int| 0 <= i < cfg.tiles@.len() ==> spec_tma_tile_valid(#[trigger] cfg.tiles@[i])
    &&& forall|i: int, j: int|
        0 <= i < j < cfg.tiles@.len() ==> intervals_disjoint(
            (#[trigger] cfg.tiles@[i]).smem_base as int,
            spec_tile_total_bytes(cfg.tiles@[i]),
            (#[trigger] cfg.tiles@[j]).smem_base as int,
            spec_tile_total_bytes(cfg.tiles@[j]),
        )
}

/// Initial state of an `n_slots`-tile epilogue state machine.
pub open spec fn spec_epilogue_init(n_slots: nat) -> EpilogueTraceState {
    EpilogueTraceState {
        slots: Seq::new(n_slots, |_k: int| EpilogueSlotState::Free),
        next_group: 0,
        global_retired_groups: 0,
        uncommitted_stores: 0,
        total_stores: 0,
    }
}

/// Per-slot transition for `WriterBarrier`.
pub open spec fn spec_slot_after_barrier(s: EpilogueSlotState) -> EpilogueSlotState {
    match s {
        EpilogueSlotState::Written { fenced, .. } => EpilogueSlotState::Written {
            synced: true,
            fenced,
        },
        other => other,
    }
}

/// Per-slot transition for `ProxyFenceAsyncShared`.
pub open spec fn spec_slot_after_fence(s: EpilogueSlotState) -> EpilogueSlotState {
    match s {
        EpilogueSlotState::Written { synced, .. } => EpilogueSlotState::Written {
            synced,
            fenced: true,
        },
        other => other,
    }
}

/// Per-slot transition for `BulkCommit` assigning group id `gid`.
pub open spec fn spec_slot_after_commit(s: EpilogueSlotState, gid: u64) -> EpilogueSlotState {
    match s {
        EpilogueSlotState::StoreUncommitted => EpilogueSlotState::StoreInFlight {
            group_id: gid,
            smem_read_done: false,
        },
        other => other,
    }
}

/// Per-slot transition for `BulkWait { max_pending, .. }` under committed `next_group`.
pub open spec fn spec_slot_after_wait(
    s: EpilogueSlotState,
    next_group: nat,
    max_pending: nat,
) -> EpilogueSlotState {
    match s {
        EpilogueSlotState::StoreInFlight { group_id, smem_read_done } => if !smem_read_done
            && spec_bulk_wait_drains_group(next_group, group_id as nat, max_pending) {
            EpilogueSlotState::StoreInFlight { group_id, smem_read_done: true }
        } else {
            EpilogueSlotState::StoreInFlight { group_id, smem_read_done }
        },
        other => other,
    }
}

/// Declarative single-step transition semantics for an `stmatrix` + `tma_store_s2g` epilogue.
pub open spec fn spec_epilogue_step(
    cfg: &StMatrixTmaEpilogueConfig,
    st: EpilogueTraceState,
    step: EpilogueStep,
) -> Option<EpilogueTraceState> {
    let n_slots = cfg.tiles@.len();
    if st.slots.len() != n_slots {
        None
    } else {
        match step {
            EpilogueStep::StMatrixWrite { slot, row_offset, write_bytes, writer_threads } => {
                if (slot as nat) >= n_slots || writer_threads != cfg.writer_threads || row_offset
                    % STMATRIX_ROW_ALIGN != 0 || write_bytes == 0 || (row_offset as int) + (
                write_bytes as int) > spec_tile_total_bytes(cfg.tiles@[slot as int]) {
                    None
                } else {
                    match st.slots[slot as int] {
                        EpilogueSlotState::Free
                        | EpilogueSlotState::Written { .. }
                        | EpilogueSlotState::StoreInFlight { smem_read_done: true, .. } => Some(
                            EpilogueTraceState {
                                slots: st.slots.update(
                                    slot as int,
                                    EpilogueSlotState::Written { synced: false, fenced: false },
                                ),
                                ..st
                            },
                        ),
                        EpilogueSlotState::StoreUncommitted
                        | EpilogueSlotState::StoreInFlight { smem_read_done: false, .. } => None,
                    }
                }
            },
            EpilogueStep::WriterBarrier { arrived_threads, bar_id, all_warp_uniform } => {
                let barrier_ok = arrived_threads == cfg.writer_threads && all_warp_uniform
                    && match bar_id {
                    None => arrived_threads == cfg.block_threads,
                    Some(id) => spec_named_barrier_progress(
                        id,
                        cfg.block_threads,
                        arrived_threads,
                        seq![arrived_threads],
                        all_warp_uniform,
                    ),
                };
                if !barrier_ok {
                    None
                } else {
                    Some(
                        EpilogueTraceState {
                            slots: Seq::new(n_slots, |k: int| spec_slot_after_barrier(st.slots[k])),
                            ..st
                        },
                    )
                }
            },
            EpilogueStep::ProxyFenceAsyncShared => Some(
                EpilogueTraceState {
                    slots: Seq::new(n_slots, |k: int| spec_slot_after_fence(st.slots[k])),
                    ..st
                },
            ),
            EpilogueStep::TmaStoreIssue { slot, elected_issuers, .. } => {
                if (slot as nat) >= n_slots || elected_issuers != 1 {
                    None
                } else {
                    match st.slots[slot as int] {
                        EpilogueSlotState::Written { synced: true, fenced: true } => Some(
                            EpilogueTraceState {
                                slots: st.slots.update(
                                    slot as int,
                                    EpilogueSlotState::StoreUncommitted,
                                ),
                                uncommitted_stores: st.uncommitted_stores + 1,
                                total_stores: st.total_stores + 1,
                                ..st
                            },
                        ),
                        _ => None,
                    }
                }
            },
            EpilogueStep::BulkCommit => {
                if st.uncommitted_stores == 0 || st.next_group >= (u64::MAX as nat) {
                    None
                } else {
                    let gid = st.next_group as u64;
                    Some(
                        EpilogueTraceState {
                            slots: Seq::new(
                                n_slots,
                                |k: int| spec_slot_after_commit(st.slots[k], gid),
                            ),
                            next_group: st.next_group + 1,
                            uncommitted_stores: 0,
                            ..st
                        },
                    )
                }
            },
            EpilogueStep::BulkWait { max_pending, read_only } => {
                if max_pending > BULK_WAIT_MAX_PENDING {
                    None
                } else {
                    let drained_upto: nat = if st.next_group > (max_pending as nat) {
                        (st.next_group - (max_pending as nat)) as nat
                    } else {
                        0
                    };
                    let new_retired: nat = if !read_only && drained_upto
                        > st.global_retired_groups {
                        drained_upto
                    } else {
                        st.global_retired_groups
                    };
                    Some(
                        EpilogueTraceState {
                            slots: Seq::new(
                                n_slots,
                                |k: int|
                                    spec_slot_after_wait(
                                        st.slots[k],
                                        st.next_group,
                                        max_pending as nat,
                                    ),
                            ),
                            global_retired_groups: new_retired,
                            ..st
                        },
                    )
                }
            },
        }
    }
}

/// Declarative execution of an `stmatrix` + `tma_store_s2g` epilogue trace prefix.
pub open spec fn spec_epilogue_run(
    cfg: &StMatrixTmaEpilogueConfig,
    trace: Seq<EpilogueStep>,
) -> Option<EpilogueTraceState>
    decreases trace.len(),
{
    if trace.len() == 0 {
        Some(spec_epilogue_init(cfg.tiles@.len()))
    } else {
        match spec_epilogue_run(cfg, trace.drop_last()) {
            Some(st) => spec_epilogue_step(cfg, st, trace.last()),
            None => None,
        }
    }
}

/// End-to-end soundness contract for an `stmatrix` + `tma_store_s2g` epilogue trace:
/// valid disjoint staging layout, every trace step legal under `spec_epilogue_step`
/// (including full-CTA arrival for `bar.sync 0`), zero uncommitted stores at exit,
/// full global retirement (`!read_only` drain) of every committed group, and exact
/// `VerifiedEpilogueSummary` accounting.
pub open spec fn spec_epilogue_trace_safe(
    cfg: &StMatrixTmaEpilogueConfig,
    trace: Seq<EpilogueStep>,
    summary: VerifiedEpilogueSummary,
) -> bool {
    &&& spec_epilogue_config_valid(cfg)
    &&& match spec_epilogue_run(cfg, trace) {
        Some(final_st) => {
            &&& final_st.uncommitted_stores == 0
            &&& final_st.global_retired_groups == final_st.next_group
            &&& (summary.committed_groups as nat) == final_st.next_group
            &&& (summary.retired_stores as nat) == final_st.total_stores
            &&& (summary.staging_slots as nat) == cfg.tiles@.len()
        },
        None => false,
    }
}

/// Concrete PTX IR instruction tuple validity against `launch` for one epilogue.
pub open spec fn spec_epilogue_instructions_valid(
    launch: &CoreLaunch,
    stmatrix: KernelInst,
    fence: KernelInst,
    store: KernelInst,
    commit: KernelInst,
    wait: KernelInst,
) -> bool {
    &&& stmatrix is StMatrixX4B16
    &&& fence is FenceProxyAsyncSharedCta
    &&& store is TmaStoreS2G
    &&& commit is BulkCommitGroup
    &&& wait matches KernelInst::BulkWaitGroup { max_pending, read_only } && max_pending == 0
        && !read_only
    &&& inst_launch_bound(launch, stmatrix)
    &&& inst_launch_bound(launch, fence)
    &&& inst_launch_bound(launch, store)
    &&& inst_launch_bound(launch, commit)
    &&& inst_launch_bound(launch, wait)
}

/// `BulkWaitGroup { max_pending: 0 }` drains every previously committed group `< next_group`.
pub proof fn lemma_bulk_wait_zero_drains_all(next_group: nat, group_id: nat)
    requires
        group_id < next_group,
    ensures
        spec_bulk_wait_drains_group(next_group, group_id, 0),
{
}

/// Tightening `max_pending` (`m1 <= m2`) drains a superset of committed bulk groups.
pub proof fn lemma_bulk_wait_monotone(next_group: nat, group_id: nat, m1: nat, m2: nat)
    requires
        m1 <= m2,
        spec_bulk_wait_drains_group(next_group, group_id, m2),
    ensures
        spec_bulk_wait_drains_group(next_group, group_id, m1),
{
}

/// Any `read_only` wait drains shared-memory reads (`smem_read_done`) for groups with
/// `group_id + max_pending < next_group`, permitting safe staging-tile overwrite, while
/// leaving global-memory retirement pending until a non-read-only wait drains `group_id`.
pub proof fn lemma_read_only_wait_distinguishes_smem_reuse_from_global_retire(
    next_group: nat,
    group_id: nat,
    max_pending: nat,
)
    requires
        group_id < next_group,
        spec_bulk_wait_drains_group(next_group, group_id, max_pending),
    ensures
        spec_bulk_wait_drains_group(next_group, group_id, 0),
        max_pending >= 1 ==> !spec_bulk_wait_drains_group(
            next_group,
            (next_group - 1) as nat,
            max_pending,
        ),
{
}

/// Disjoint staging tiles guarantee that an `StMatrixX4B16` write to `slot_a` never overlaps
/// any byte of an in-flight sibling `slot_b` (`slot_a != slot_b`).
pub proof fn lemma_epilogue_disjoint_slots_preserve_siblings(
    cfg: &StMatrixTmaEpilogueConfig,
    slot_a: int,
    slot_b: int,
)
    requires
        spec_epilogue_config_valid(cfg),
        0 <= slot_a < cfg.tiles@.len(),
        0 <= slot_b < cfg.tiles@.len(),
        slot_a != slot_b,
    ensures
        intervals_disjoint(
            cfg.tiles@[slot_a].smem_base as int,
            spec_tile_total_bytes(cfg.tiles@[slot_a]),
            cfg.tiles@[slot_b].smem_base as int,
            spec_tile_total_bytes(cfg.tiles@[slot_b]),
        ),
{
    if slot_a < slot_b {
        assert(intervals_disjoint(
            cfg.tiles@[slot_a].smem_base as int,
            spec_tile_total_bytes(cfg.tiles@[slot_a]),
            cfg.tiles@[slot_b].smem_base as int,
            spec_tile_total_bytes(cfg.tiles@[slot_b]),
        ));
    } else {
        assert(intervals_disjoint(
            cfg.tiles@[slot_b].smem_base as int,
            spec_tile_total_bytes(cfg.tiles@[slot_b]),
            cfg.tiles@[slot_a].smem_base as int,
            spec_tile_total_bytes(cfg.tiles@[slot_a]),
        ));
    }
}

fn intervals_disjoint_u32(a: u32, alen: u32, b: u32, blen: u32) -> (ok: bool)
    ensures
        ok == intervals_disjoint(a as int, alen as int, b as int, blen as int),
{
    (a as u64) + (alen as u64) <= (b as u64) || (b as u64) + (blen as u64) <= (a as u64)
}

/// Verified static layout checker for `StMatrixTmaEpilogueConfig`.
pub fn check_epilogue_config(cfg: &StMatrixTmaEpilogueConfig) -> (res: Result<
    Vec<u32>,
    EpilogueError,
>)
    ensures
        res is Ok <==> spec_epilogue_config_valid(cfg),
        res is Ok ==> {
            let sizes = res->Ok_0@;
            &&& sizes.len() == cfg.tiles@.len()
            &&& forall|i: int|
                0 <= i < sizes.len() ==> (sizes[i] as int) == spec_tile_total_bytes(
                    #[trigger] cfg.tiles@[i],
                )
        },
{
    if cfg.tiles.is_empty() {
        return Err(EpilogueError::EmptyStagingSlots);
    }
    if cfg.block_threads == 0 || cfg.block_threads > 1024 || cfg.block_threads % 32 != 0
        || cfg.writer_threads == 0 || cfg.writer_threads > cfg.block_threads || cfg.writer_threads
        % 32 != 0 {
        return Err(EpilogueError::InvalidWriterThreads);
    }
    let mut sizes: Vec<u32> = Vec::new();
    let mut i: usize = 0;
    while i < cfg.tiles.len()
        invariant
            0 <= i <= cfg.tiles@.len(),
            sizes@.len() == i,
            forall|k: int|
                0 <= k < i ==> spec_tma_tile_valid(#[trigger] cfg.tiles@[k]) && (sizes@[k] as int)
                    == spec_tile_total_bytes(cfg.tiles@[k]),
        decreases cfg.tiles@.len() - i,
    {
        let Ok(total_bytes) = check_tma_ldmatrix_correspondence(&cfg.tiles[i]) else {
            return Err(EpilogueError::InvalidStagingTile { slot: i });
        };
        sizes.push(total_bytes);
        i += 1;
    }

    let mut a: usize = 0;
    while a < cfg.tiles.len()
        invariant
            0 <= a <= cfg.tiles@.len(),
            sizes@.len() == cfg.tiles@.len(),
            forall|k: int|
                0 <= k < cfg.tiles@.len() ==> spec_tma_tile_valid(#[trigger] cfg.tiles@[k]) && (
                sizes@[k] as int) == spec_tile_total_bytes(cfg.tiles@[k]),
            forall|p: int, q: int|
                0 <= p < (a as int) && p < q < cfg.tiles@.len() ==> intervals_disjoint(
                    (#[trigger] cfg.tiles@[p]).smem_base as int,
                    spec_tile_total_bytes(cfg.tiles@[p]),
                    (#[trigger] cfg.tiles@[q]).smem_base as int,
                    spec_tile_total_bytes(cfg.tiles@[q]),
                ),
        decreases cfg.tiles@.len() - a,
    {
        let mut b: usize = a + 1;
        while b < cfg.tiles.len()
            invariant
                0 <= a < cfg.tiles@.len(),
                a + 1 <= b <= cfg.tiles@.len(),
                sizes@.len() == cfg.tiles@.len(),
                forall|k: int|
                    0 <= k < cfg.tiles@.len() ==> spec_tma_tile_valid(#[trigger] cfg.tiles@[k]) && (
                    sizes@[k] as int) == spec_tile_total_bytes(cfg.tiles@[k]),
                forall|p: int, q: int|
                    0 <= p < (a as int) && p < q < cfg.tiles@.len() ==> intervals_disjoint(
                        (#[trigger] cfg.tiles@[p]).smem_base as int,
                        spec_tile_total_bytes(cfg.tiles@[p]),
                        (#[trigger] cfg.tiles@[q]).smem_base as int,
                        spec_tile_total_bytes(cfg.tiles@[q]),
                    ),
                forall|q: int|
                    (a as int) < q < (b as int) ==> intervals_disjoint(
                        cfg.tiles@[a as int].smem_base as int,
                        spec_tile_total_bytes(cfg.tiles@[a as int]),
                        (#[trigger] cfg.tiles@[q]).smem_base as int,
                        spec_tile_total_bytes(cfg.tiles@[q]),
                    ),
            decreases cfg.tiles@.len() - b,
        {
            if !intervals_disjoint_u32(
                cfg.tiles[a].smem_base,
                sizes[a],
                cfg.tiles[b].smem_base,
                sizes[b],
            ) {
                return Err(EpilogueError::OverlappingStagingTiles { slot_a: a, slot_b: b });
            }
            b += 1;
        }
        a += 1;
    }

    Ok(sizes)
}

} // verus!
