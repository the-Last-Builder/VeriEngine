//! Verified executable trace checker, PTX instruction binder, and unit tests for
//! `stmatrix` + `tma_store_s2g` (`bulk_commit_group` / `bulk_wait_group`) epilogues.
use crate::concurrency::epilogue::*;
use crate::concurrency::*;
use verikernel_model::ir::KernelInst;
use verikernel_model::launch::CoreLaunch;
use vstd::prelude::*;

verus! {

/// Verified end-to-end checker over an `stmatrix` + `tma_store_s2g` epilogue trace.
///
/// Proves `spec_epilogue_trace_safe(cfg, trace@, out)`, establishing that:
/// 1. Every `StMatrixWrite` targets a validated, pairwise-disjoint staging tile at a
///    16-byte aligned in-bounds offset only when no unread TMA S2G store owns that tile;
/// 2. Full-CTA `WriterBarrier { bar_id: None }` requires all `cfg.block_threads` threads
///    to arrive (preventing warp-specialized CTA deadlock), while named barriers satisfy
///    `spec_named_barrier_progress`;
/// 3. Every `TmaStoreIssue` is single-thread elected (`elected_issuers == 1`) and preceded
///    by both writer-group synchronization and `FenceProxyAsyncSharedCta`;
/// 4. Every issued store is sealed by `BulkCommit`;
/// 5. Every committed group is globally retired (`!read_only` drain) before kernel exit,
///    and `VerifiedEpilogueSummary` matches the exact final state.
pub fn check_stmatrix_tma_epilogue_trace(
    cfg: &StMatrixTmaEpilogueConfig,
    trace: &[EpilogueStep],
) -> (res: Result<VerifiedEpilogueSummary, EpilogueError>)
    ensures
        res is Ok ==> spec_epilogue_trace_safe(cfg, trace@, res->Ok_0),
{
    let tile_sizes = check_epilogue_config(cfg)?;
    let n_slots: usize = cfg.tiles.len();
    let mut slots: Vec<EpilogueSlotState> = Vec::new();
    let mut s_i: usize = 0;
    while s_i < n_slots
        invariant
            0 <= s_i <= n_slots,
            slots@.len() == s_i,
            forall|k: int| 0 <= k < s_i ==> slots@[k] == EpilogueSlotState::Free,
        decreases n_slots - s_i,
    {
        slots.push(EpilogueSlotState::Free);
        s_i += 1;
    }

    let mut next_group: u64 = 0;
    let mut global_retired_groups: u64 = 0;
    let mut uncommitted_stores: u64 = 0;
    let mut total_stores: u64 = 0;

    proof {
        assert(trace@.take(0) =~= Seq::empty());
        assert(slots@ =~= spec_epilogue_init(n_slots as nat).slots);
    }

    let mut idx: usize = 0;
    while idx < trace.len()
        invariant
            0 <= idx <= trace@.len(),
            spec_epilogue_config_valid(cfg),
            n_slots == cfg.tiles@.len(),
            tile_sizes@.len() == n_slots,
            slots@.len() == n_slots,
            global_retired_groups <= next_group,
            forall|k: int|
                0 <= k < n_slots ==> (tile_sizes@[k] as int) == spec_tile_total_bytes(
                    #[trigger] cfg.tiles@[k],
                ),
            forall|k: int|
                0 <= k < n_slots ==> match #[trigger] slots@[k] {
                    EpilogueSlotState::StoreInFlight { group_id, .. } => group_id < next_group,
                    _ => true,
                },
            spec_epilogue_run(cfg, trace@.take(idx as int)) == Some(
                EpilogueTraceState {
                    slots: slots@,
                    next_group: next_group as nat,
                    global_retired_groups: global_retired_groups as nat,
                    uncommitted_stores: uncommitted_stores as nat,
                    total_stores: total_stores as nat,
                },
            ),
        decreases trace@.len() - idx,
    {
        let ghost prev_st = EpilogueTraceState {
            slots: slots@,
            next_group: next_group as nat,
            global_retired_groups: global_retired_groups as nat,
            uncommitted_stores: uncommitted_stores as nat,
            total_stores: total_stores as nat,
        };
        let step = trace[idx];
        match step {
            EpilogueStep::StMatrixWrite { slot, row_offset, write_bytes, writer_threads } => {
                if slot >= n_slots {
                    return Err(EpilogueError::SlotOutOfRange { slot });
                }
                if writer_threads != cfg.writer_threads {
                    return Err(
                        EpilogueError::WrongWriterCount {
                            expected: cfg.writer_threads,
                            actual: writer_threads,
                        },
                    );
                }
                if row_offset % STMATRIX_ROW_ALIGN != 0 || write_bytes == 0 {
                    return Err(EpilogueError::UnalignedStMatrixRow { slot, row_offset });
                }
                if (row_offset as u64) + (write_bytes as u64) > (tile_sizes[slot] as u64) {
                    return Err(EpilogueError::StMatrixOutOfBounds { slot, row_offset });
                }
                match slots[slot] {
                    EpilogueSlotState::Free
                    | EpilogueSlotState::Written { .. }
                    | EpilogueSlotState::StoreInFlight { smem_read_done: true, .. } => {
                        slots.set(
                            slot,
                            EpilogueSlotState::Written { synced: false, fenced: false },
                        );
                    },
                    EpilogueSlotState::StoreUncommitted => {
                        return Err(
                            EpilogueError::PrematureSlotReuse { slot, pending_group: next_group },
                        );
                    },
                    EpilogueSlotState::StoreInFlight { group_id, smem_read_done: false } => {
                        return Err(
                            EpilogueError::PrematureSlotReuse { slot, pending_group: group_id },
                        );
                    },
                }
            },
            EpilogueStep::WriterBarrier { arrived_threads, bar_id, all_warp_uniform } => {
                if arrived_threads != cfg.writer_threads || !all_warp_uniform {
                    return Err(EpilogueError::InvalidWriterBarrier);
                }
                match bar_id {
                    None => {
                        if arrived_threads != cfg.block_threads {
                            return Err(EpilogueError::InvalidWriterBarrier);
                        }
                    },
                    Some(id) => {
                        let mut parts: Vec<u32> = Vec::new();
                        parts.push(arrived_threads);
                        if !check_named_barrier_partition(
                            id,
                            cfg.block_threads,
                            arrived_threads,
                            &parts,
                            all_warp_uniform,
                        ) {
                            return Err(EpilogueError::InvalidWriterBarrier);
                        }
                        proof {
                            assert(parts@ =~= seq![arrived_threads]);
                            assert(spec_named_barrier_progress(
                                id,
                                cfg.block_threads,
                                arrived_threads,
                                seq![arrived_threads],
                                all_warp_uniform,
                            ));
                        }
                    },
                }
                let ghost old_slots = slots@;
                let mut k: usize = 0;
                while k < n_slots
                    invariant
                        0 <= k <= n_slots,
                        slots@.len() == n_slots,
                        old_slots.len() == n_slots,
                        forall|j: int|
                            0 <= j < k ==> (#[trigger] slots@[j]) == spec_slot_after_barrier(
                                old_slots[j],
                            ),
                        forall|j: int| k <= j < n_slots ==> (#[trigger] slots@[j]) == old_slots[j],
                        forall|j: int|
                            0 <= j < n_slots ==> match #[trigger] slots@[j] {
                                EpilogueSlotState::StoreInFlight { group_id, .. } => group_id
                                    < next_group,
                                _ => true,
                            },
                    decreases n_slots - k,
                {
                    let ghost cur = slots@[k as int];
                    proof {
                        assert(cur == old_slots[k as int]);
                    }
                    if let EpilogueSlotState::Written { fenced, .. } = slots[k] {
                        slots.set(k, EpilogueSlotState::Written { synced: true, fenced });
                    }
                    proof {
                        assert(slots@[k as int] == spec_slot_after_barrier(old_slots[k as int]));
                    }
                    k += 1;
                }
                proof {
                    assert(slots@ =~= Seq::new(
                        n_slots as nat,
                        |j: int| spec_slot_after_barrier(old_slots[j]),
                    ));
                }
            },
            EpilogueStep::ProxyFenceAsyncShared => {
                let ghost old_slots = slots@;
                let mut k: usize = 0;
                while k < n_slots
                    invariant
                        0 <= k <= n_slots,
                        slots@.len() == n_slots,
                        old_slots.len() == n_slots,
                        forall|j: int|
                            0 <= j < k ==> (#[trigger] slots@[j]) == spec_slot_after_fence(
                                old_slots[j],
                            ),
                        forall|j: int| k <= j < n_slots ==> (#[trigger] slots@[j]) == old_slots[j],
                        forall|j: int|
                            0 <= j < n_slots ==> match #[trigger] slots@[j] {
                                EpilogueSlotState::StoreInFlight { group_id, .. } => group_id
                                    < next_group,
                                _ => true,
                            },
                    decreases n_slots - k,
                {
                    let ghost cur = slots@[k as int];
                    proof {
                        assert(cur == old_slots[k as int]);
                    }
                    if let EpilogueSlotState::Written { synced, .. } = slots[k] {
                        slots.set(k, EpilogueSlotState::Written { synced, fenced: true });
                    }
                    proof {
                        assert(slots@[k as int] == spec_slot_after_fence(old_slots[k as int]));
                    }
                    k += 1;
                }
                proof {
                    assert(slots@ =~= Seq::new(
                        n_slots as nat,
                        |j: int| spec_slot_after_fence(old_slots[j]),
                    ));
                }
            },
            EpilogueStep::TmaStoreIssue { slot, elected_issuers, .. } => {
                if slot >= n_slots {
                    return Err(EpilogueError::SlotOutOfRange { slot });
                }
                if elected_issuers != 1 {
                    return Err(EpilogueError::NonElectedTmaStore { issuers: elected_issuers });
                }
                match slots[slot] {
                    EpilogueSlotState::Written { synced: true, fenced: true } => {
                        if uncommitted_stores == u64::MAX || total_stores == u64::MAX {
                            return Err(EpilogueError::MissingBulkCommit);
                        }
                        slots.set(slot, EpilogueSlotState::StoreUncommitted);
                        uncommitted_stores = uncommitted_stores + 1;
                        total_stores = total_stores + 1;
                    },
                    EpilogueSlotState::Written { synced: false, .. } => {
                        return Err(EpilogueError::MissingWriterSync { slot });
                    },
                    EpilogueSlotState::Written { synced: true, fenced: false } => {
                        return Err(EpilogueError::MissingProxyFence { slot });
                    },
                    _ => return Err(EpilogueError::MissingStMatrixWrite { slot }),
                }
            },
            EpilogueStep::BulkCommit => {
                if uncommitted_stores == 0 || next_group == u64::MAX {
                    return Err(EpilogueError::MissingBulkCommit);
                }
                let gid: u64 = next_group;
                let new_next: u64 = next_group + 1;
                let ghost old_slots = slots@;
                let mut k: usize = 0;
                while k < n_slots
                    invariant
                        0 <= k <= n_slots,
                        slots@.len() == n_slots,
                        old_slots.len() == n_slots,
                        gid == next_group,
                        new_next == next_group + 1,
                        forall|j: int|
                            0 <= j < k ==> (#[trigger] slots@[j]) == spec_slot_after_commit(
                                old_slots[j],
                                gid,
                            ),
                        forall|j: int| k <= j < n_slots ==> (#[trigger] slots@[j]) == old_slots[j],
                        forall|j: int|
                            0 <= j < n_slots ==> match #[trigger] slots@[j] {
                                EpilogueSlotState::StoreInFlight { group_id, .. } => group_id
                                    < new_next,
                                _ => true,
                            },
                    decreases n_slots - k,
                {
                    let ghost cur = slots@[k as int];
                    proof {
                        assert(cur == old_slots[k as int]);
                    }
                    if matches!(slots[k], EpilogueSlotState::StoreUncommitted) {
                        slots.set(
                            k,
                            EpilogueSlotState::StoreInFlight {
                                group_id: gid,
                                smem_read_done: false,
                            },
                        );
                    }
                    proof {
                        assert(slots@[k as int] == spec_slot_after_commit(
                            old_slots[k as int],
                            gid,
                        ));
                    }
                    k += 1;
                }
                proof {
                    assert(slots@ =~= Seq::new(
                        n_slots as nat,
                        |j: int| spec_slot_after_commit(old_slots[j], gid),
                    ));
                }
                next_group = new_next;
                uncommitted_stores = 0;
            },
            EpilogueStep::BulkWait { max_pending, read_only } => {
                if max_pending > BULK_WAIT_MAX_PENDING {
                    return Err(EpilogueError::InvalidBulkWait { max_pending });
                }
                let max_p_u64: u64 = max_pending as u64;
                let mut drained_upto: u64 = 0;
                if next_group > max_p_u64 {
                    drained_upto = next_group - max_p_u64;
                }
                proof {
                    assert((drained_upto as nat) == if (next_group as nat) > (max_pending as nat) {
                        ((next_group as nat) - (max_pending as nat)) as nat
                    } else {
                        0
                    });
                }
                let ghost old_slots = slots@;
                let mut k: usize = 0;
                while k < n_slots
                    invariant
                        0 <= k <= n_slots,
                        slots@.len() == n_slots,
                        old_slots.len() == n_slots,
                        (drained_upto as nat) == if (next_group as nat) > (max_pending as nat) {
                            ((next_group as nat) - (max_pending as nat)) as nat
                        } else {
                            0
                        },
                        forall|j: int|
                            0 <= j < k ==> (#[trigger] slots@[j]) == spec_slot_after_wait(
                                old_slots[j],
                                next_group as nat,
                                max_pending as nat,
                            ),
                        forall|j: int| k <= j < n_slots ==> (#[trigger] slots@[j]) == old_slots[j],
                        forall|j: int|
                            0 <= j < n_slots ==> match #[trigger] slots@[j] {
                                EpilogueSlotState::StoreInFlight { group_id, .. } => group_id
                                    < next_group,
                                _ => true,
                            },
                    decreases n_slots - k,
                {
                    let ghost cur = slots@[k as int];
                    proof {
                        assert(cur == old_slots[k as int]);
                    }
                    if let EpilogueSlotState::StoreInFlight { group_id, smem_read_done } =
                        slots[k] {
                        if !smem_read_done && group_id < drained_upto {
                            proof {
                                assert(spec_bulk_wait_drains_group(
                                    next_group as nat,
                                    group_id as nat,
                                    max_pending as nat,
                                ));
                            }
                            slots.set(
                                k,
                                EpilogueSlotState::StoreInFlight { group_id, smem_read_done: true },
                            );
                        }
                    }
                    proof {
                        assert(slots@[k as int] == spec_slot_after_wait(
                            old_slots[k as int],
                            next_group as nat,
                            max_pending as nat,
                        ));
                    }
                    k += 1;
                }
                proof {
                    assert(slots@ =~= Seq::new(
                        n_slots as nat,
                        |j: int|
                            spec_slot_after_wait(
                                old_slots[j],
                                next_group as nat,
                                max_pending as nat,
                            ),
                    ));
                }
                if !read_only && drained_upto > global_retired_groups {
                    global_retired_groups = drained_upto;
                }
            },
        }
        proof {
            let next_prefix = trace@.take((idx + 1) as int);
            assert(next_prefix.drop_last() =~= trace@.take(idx as int));
            assert(next_prefix.last() == step);
            assert(spec_epilogue_step(cfg, prev_st, step) == Some(
                EpilogueTraceState {
                    slots: slots@,
                    next_group: next_group as nat,
                    global_retired_groups: global_retired_groups as nat,
                    uncommitted_stores: uncommitted_stores as nat,
                    total_stores: total_stores as nat,
                },
            ));
        }
        idx += 1;
    }

    if uncommitted_stores > 0 {
        return Err(EpilogueError::UncommittedStoresAtExit { count: uncommitted_stores });
    }
    if global_retired_groups < next_group {
        return Err(
            EpilogueError::UnretiredStoresAtExit {
                pending_groups: next_group - global_retired_groups,
            },
        );
    }
    proof {
        assert(trace@.take(trace@.len() as int) =~= trace@);
    }
    Ok(
        VerifiedEpilogueSummary {
            committed_groups: next_group,
            retired_stores: total_stores,
            staging_slots: n_slots,
        },
    )
}

/// Verified checker binding concrete PTX IR instructions (`StMatrixX4B16`,
/// `FenceProxyAsyncSharedCta`, `TmaStoreS2G`, `BulkCommitGroup`, and final global-draining
/// `BulkWaitGroup { max_pending: 0, read_only: false }`) to `launch`.
pub fn check_epilogue_instructions(
    launch: &CoreLaunch,
    stmatrix: &KernelInst,
    fence: &KernelInst,
    store: &KernelInst,
    commit: &KernelInst,
    wait: &KernelInst,
) -> (res: Result<(), EpilogueError>)
    ensures
        res is Ok <==> spec_epilogue_instructions_valid(
            launch,
            *stmatrix,
            *fence,
            *store,
            *commit,
            *wait,
        ),
{
    if !matches!(stmatrix, KernelInst::StMatrixX4B16 { .. }) {
        return Err(EpilogueError::InstructionMismatch);
    }
    if !matches!(fence, KernelInst::FenceProxyAsyncSharedCta) {
        return Err(EpilogueError::InstructionMismatch);
    }
    let KernelInst::TmaStoreS2G { map_id, coords, .. } = store else {
        return Err(EpilogueError::InstructionMismatch);
    };
    let mid: usize = *map_id as usize;
    if mid >= launch.tensor_maps.len() {
        return Err(EpilogueError::InstructionMismatch);
    }
    let tm = &launch.tensor_maps[mid];
    if coords.is_empty() || coords.len() > 5 || tm.map_id != *map_id || tm.box_dims.len()
        != coords.len() || tm.elem_strides.len() != coords.len() {
        return Err(EpilogueError::InstructionMismatch);
    }
    if !matches!(commit, KernelInst::BulkCommitGroup) {
        return Err(EpilogueError::InstructionMismatch);
    }
    match wait {
        KernelInst::BulkWaitGroup { max_pending, read_only } if *max_pending == 0
            && !*read_only => {},
        _ => return Err(EpilogueError::InstructionMismatch),
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::swizzle::TmaTileLayout;
    use verikernel_model::ir::{Reg32, Reg64};
    use verikernel_model::launch::{CoreTensorMapDecl, DimExpr, SwizzleKind, TargetArch};

    fn tile(smem_base: u32) -> TmaTileLayout {
        TmaTileLayout {
            swizzle: SwizzleKind::Xor128B,
            box_cols: 64,
            box_rows: 16,
            elem_bytes: 2,
            smem_base,
            region_base: 0,
            region_bytes: 16384,
        }
    }

    fn double_buf_cfg() -> StMatrixTmaEpilogueConfig {
        StMatrixTmaEpilogueConfig {
            writer_threads: 128,
            block_threads: 384,
            tiles: vec![tile(0), tile(4096)],
            stmatrix_trans: false,
        }
    }

    fn w_step(slot: usize) -> EpilogueStep {
        EpilogueStep::StMatrixWrite {
            slot,
            row_offset: 0,
            write_bytes: 2048,
            writer_threads: 128,
        }
    }

    fn bar_step(bar_id: Option<u32>) -> EpilogueStep {
        EpilogueStep::WriterBarrier {
            arrived_threads: 128,
            bar_id,
            all_warp_uniform: true,
        }
    }

    fn store_step(slot: usize, elected_issuers: u32) -> EpilogueStep {
        EpilogueStep::TmaStoreIssue {
            slot,
            elected_issuers,
            map_id: 0,
        }
    }

    fn wait_step(max_pending: u32, read_only: bool) -> EpilogueStep {
        EpilogueStep::BulkWait {
            max_pending,
            read_only,
        }
    }

    #[test]
    fn single_and_double_buffered_stmatrix_tma_store_epilogues_pass() {
        let single_cfg = StMatrixTmaEpilogueConfig {
            writer_threads: 128,
            block_threads: 128,
            tiles: vec![tile(0)],
            stmatrix_trans: false,
        };
        let single_trace = vec![
            w_step(0),
            bar_step(None),
            EpilogueStep::ProxyFenceAsyncShared,
            store_step(0, 1),
            EpilogueStep::BulkCommit,
            wait_step(0, false),
        ];
        let s = check_stmatrix_tma_epilogue_trace(&single_cfg, &single_trace)
            .expect("single-buffered epilogue passes");
        assert_eq!(s.committed_groups, 1);
        assert_eq!(s.retired_stores, 1);

        // Double-buffered pipelined epilogue (4 tiles across 2 staging slots using named barrier
        // and intermediate read_only wait_group(1) for overlap + final global wait_group(0)).
        let ep = double_buf_cfg();
        let mut trace = Vec::new();
        for t in 0..4usize {
            let slot = t % 2;
            if t >= 2 {
                trace.push(wait_step(1, true));
            }
            trace.push(w_step(slot));
            trace.push(bar_step(Some(2)));
            trace.push(EpilogueStep::ProxyFenceAsyncShared);
            trace.push(store_step(slot, 1));
            trace.push(EpilogueStep::BulkCommit);
        }
        trace.push(wait_step(0, false));
        let summary = check_stmatrix_tma_epilogue_trace(&ep, &trace)
            .expect("4-tile double-buffered epilogue passes");
        assert_eq!(summary.committed_groups, 4);
        assert_eq!(summary.retired_stores, 4);
        assert_eq!(summary.staging_slots, 2);
    }

    #[test]
    fn rejects_missing_fence_sync_commit_premature_reuse_deadlock_bar_and_read_only_exit() {
        let ep = double_buf_cfg();

        // 1. Missing ProxyFenceAsyncShared before TmaStoreIssue.
        let no_fence = vec![
            w_step(0),
            bar_step(Some(1)),
            store_step(0, 1),
            EpilogueStep::BulkCommit,
            wait_step(0, false),
        ];
        assert_eq!(
            check_stmatrix_tma_epilogue_trace(&ep, &no_fence),
            Err(EpilogueError::MissingProxyFence { slot: 0 })
        );

        // 2. Missing WriterBarrier before TmaStoreIssue.
        let no_sync = vec![
            w_step(0),
            EpilogueStep::ProxyFenceAsyncShared,
            store_step(0, 1),
            EpilogueStep::BulkCommit,
            wait_step(0, false),
        ];
        assert_eq!(
            check_stmatrix_tma_epilogue_trace(&ep, &no_sync),
            Err(EpilogueError::MissingWriterSync { slot: 0 })
        );

        // 3. Non-elected TMA store (32 issuers instead of 1).
        let multi_issuer = vec![
            w_step(0),
            bar_step(Some(1)),
            EpilogueStep::ProxyFenceAsyncShared,
            store_step(0, 32),
        ];
        assert_eq!(
            check_stmatrix_tma_epilogue_trace(&ep, &multi_issuer),
            Err(EpilogueError::NonElectedTmaStore { issuers: 32 })
        );

        // 4. Premature slot reuse without BulkWait draining smem reads.
        let premature_reuse = vec![
            w_step(0),
            bar_step(Some(1)),
            EpilogueStep::ProxyFenceAsyncShared,
            store_step(0, 1),
            EpilogueStep::BulkCommit,
            w_step(0),
        ];
        assert_eq!(
            check_stmatrix_tma_epilogue_trace(&ep, &premature_reuse),
            Err(EpilogueError::PrematureSlotReuse {
                slot: 0,
                pending_group: 0,
            })
        );

        // 5. Exiting after read_only wait_group(0) fails global retirement check.
        let read_only_exit = vec![
            w_step(0),
            bar_step(Some(1)),
            EpilogueStep::ProxyFenceAsyncShared,
            store_step(0, 1),
            EpilogueStep::BulkCommit,
            wait_step(0, true),
        ];
        assert_eq!(
            check_stmatrix_tma_epilogue_trace(&ep, &read_only_exit),
            Err(EpilogueError::UnretiredStoresAtExit { pending_groups: 1 })
        );

        // 6. Missing BulkCommit at exit.
        let no_commit = vec![
            w_step(0),
            bar_step(Some(1)),
            EpilogueStep::ProxyFenceAsyncShared,
            store_step(0, 1),
        ];
        assert_eq!(
            check_stmatrix_tma_epilogue_trace(&ep, &no_commit),
            Err(EpilogueError::UncommittedStoresAtExit { count: 1 })
        );

        // 7. Overlapping staging tiles rejected statically.
        let overlap_ep = StMatrixTmaEpilogueConfig {
            writer_threads: 128,
            block_threads: 384,
            tiles: vec![tile(0), tile(1024)],
            stmatrix_trans: false,
        };
        assert_eq!(
            check_epilogue_config(&overlap_ep),
            Err(EpilogueError::OverlappingStagingTiles {
                slot_a: 0,
                slot_b: 1,
            })
        );

        // 8. Unaligned StMatrix row offset (8 not multiple of 16) rejected.
        let bad_row = vec![EpilogueStep::StMatrixWrite {
            slot: 0,
            row_offset: 8,
            write_bytes: 2048,
            writer_threads: 128,
        }];
        assert_eq!(
            check_stmatrix_tma_epilogue_trace(&ep, &bad_row),
            Err(EpilogueError::UnalignedStMatrixRow {
                slot: 0,
                row_offset: 8,
            })
        );

        // 9. Partial-CTA bar.sync 0 (bar_id: None with 128 writers < 384 CTA threads) rejected.
        let partial_cta_bar = vec![
            w_step(0),
            bar_step(None),
            EpilogueStep::ProxyFenceAsyncShared,
            store_step(0, 1),
            EpilogueStep::BulkCommit,
            wait_step(0, false),
        ];
        assert_eq!(
            check_stmatrix_tma_epilogue_trace(&ep, &partial_cta_bar),
            Err(EpilogueError::InvalidWriterBarrier)
        );
    }

    #[test]
    fn checks_concrete_epilogue_ptx_instructions_against_launch() {
        let launch = CoreLaunch {
            entry_name: b"epilogue_test".to_vec(),
            target_arch: TargetArch::Sm90a,
            grid: [
                DimExpr::Const { val: 1 },
                DimExpr::Const { val: 1 },
                DimExpr::Const { val: 1 },
            ],
            block: [128, 1, 1],
            maxnreg: None,
            static_smem_bytes: 0,
            dynamic_smem_bytes: 4096,
            max_smem_limit: 4096,
            params: vec![],
            tensor_maps: vec![CoreTensorMapDecl {
                map_id: 0,
                buf_id: 0,
                box_dims: vec![64, 16],
                elem_strides: vec![1, 1],
                swizzle: SwizzleKind::Xor128B,
                oob_zero: false,
            }],
            shared_regions: vec![],
        };
        let stmatrix = KernelInst::StMatrixX4B16 {
            addr_r: Reg32 { id: 0 },
            vals_r4: [
                Reg32 { id: 1 },
                Reg32 { id: 2 },
                Reg32 { id: 3 },
                Reg32 { id: 4 },
            ],
            trans: false,
        };
        let fence = KernelInst::FenceProxyAsyncSharedCta;
        let store = KernelInst::TmaStoreS2G {
            map_id: 0,
            desc_rd: Reg64 { id: 0 },
            coords: std::sync::Arc::new(vec![Reg32 { id: 5 }, Reg32 { id: 6 }]),
            src_smem: Reg32 { id: 7 },
        };
        let commit = KernelInst::BulkCommitGroup;
        let wait_ok = KernelInst::BulkWaitGroup {
            max_pending: 0,
            read_only: false,
        };
        assert_eq!(
            check_epilogue_instructions(&launch, &stmatrix, &fence, &store, &commit, &wait_ok),
            Ok(())
        );

        // read_only wait or nonzero max_pending rejected as final epilogue wait.
        let wait_ro = KernelInst::BulkWaitGroup {
            max_pending: 0,
            read_only: true,
        };
        assert_eq!(
            check_epilogue_instructions(&launch, &stmatrix, &fence, &store, &commit, &wait_ro),
            Err(EpilogueError::InstructionMismatch)
        );
        let wait_1 = KernelInst::BulkWaitGroup {
            max_pending: 1,
            read_only: false,
        };
        assert_eq!(
            check_epilogue_instructions(&launch, &stmatrix, &fence, &store, &commit, &wait_1),
            Err(EpilogueError::InstructionMismatch)
        );
        // Wrong TMA coordinate rank (1 != 2) rejected.
        let bad_rank_store = KernelInst::TmaStoreS2G {
            map_id: 0,
            desc_rd: Reg64 { id: 0 },
            coords: std::sync::Arc::new(vec![Reg32 { id: 5 }]),
            src_smem: Reg32 { id: 7 },
        };
        assert_eq!(
            check_epilogue_instructions(
                &launch,
                &stmatrix,
                &fence,
                &bad_rank_store,
                &commit,
                &wait_ok
            ),
            Err(EpilogueError::InstructionMismatch)
        );
    }
}
