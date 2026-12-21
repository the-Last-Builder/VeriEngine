//! Policy-driven `VeriCache` capacity reclamation, staging-slot preparation, and GPU VMM
//! eviction/wipe orchestration over [`veriengine_cuda::CacheSession`].
//!
//! Separated from the CUDA device mechanism layer (`veriengine-cuda`) so eviction/reclamation loops
//! live in the runtime/policy plane and expose a non-blocking single-step primitive
//! ([`step_reclaim_capacity`]) alongside bounded synchronous helpers.

use std::time::Duration;

use veriengine_cuda::{CacheSession, CapacityOutcome, ComputeStreamRef};
use veriengine_pool::{
    ArenaId, CopyPlan, PAGED_ARENA, PER_SEQ_ARENA, PollReport, Pool, StreamId, TierKind, VeriCache,
};
use veriengine_step::Diagnostic;

/// Called after draining user leases. Retire completed seals before unlinking all local tiers;
/// the new namespace also keeps any outstanding pinned exports out of future prefix probes.
pub(crate) fn reset_prefix_cache(
    pool: &mut Pool,
    cache: &mut VeriCache,
    new_epoch: u64,
) -> Result<usize, Diagnostic> {
    pool.poll(cache).map_err(crate::runner::map_pool_err)?;
    pool.set_weight_epoch(cache, new_epoch)
        .map_err(crate::runner::map_pool_err)
}

/// Enqueues `plan` asynchronously onto `stream_ref` and, whenever `plan` references pinned source
/// blocks, records a compute stream watermark and attaches it to all pinned source reads.
pub(crate) fn apply_and_fence_copy_plan(
    session: &mut CacheSession,
    compute_stream: StreamId,
    stream_ref: ComputeStreamRef<'_>,
    plan: &CopyPlan,
) -> Result<(), Diagnostic> {
    session.apply_copy_plan_async(plan, stream_ref)?;
    if !plan.pinned_sources.is_empty() {
        let sync = session.record_compute_sync(compute_stream)?;
        session.record_copy_plan_reads(plan, sync)?;
    }
    Ok(())
}

const MAX_RECLAIM_WAIT_ITERS: usize = 100_000;
const YIELD_SPIN_ITERS: usize = 64;
const BACKOFF_SLEEP: Duration = Duration::from_micros(50);

/// Outcome of one non-blocking [`step_reclaim_capacity`] pass on a single `(arena, tier)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimStepOutcome {
    /// Requested free-block count (`needed`) is already available on `(arena, tier)`.
    Satisfied,
    /// Reclamation made forward progress or async transfers/fences remain in flight;
    /// callers should re-poll on a later scheduler tick without blocking.
    InProgress,
    /// No forward progress occurred and no reclaimable work is in flight (for example,
    /// all resident blocks on the target tier are currently pinned).
    Stalled,
}

#[derive(Clone, Debug)]
struct StepDelta {
    target_free_before: u32,
    target_free_after: u32,
    needed: usize,
    downstream_free_before: u32,
    downstream_free_after: u32,
    poll_report: PollReport,
    in_flight: bool,
}

fn classify_reclaim_step(delta: StepDelta) -> ReclaimStepOutcome {
    if delta.target_free_after as usize >= delta.needed {
        return ReclaimStepOutcome::Satisfied;
    }
    let progressed = delta.target_free_after > delta.target_free_before
        || delta.downstream_free_after > delta.downstream_free_before
        || delta.poll_report.blocks_published > 0
        || delta.poll_report.blocks_reclaimed > 0
        || delta.poll_report.nvme_cqes > 0
        || delta.poll_report.gpu_fences_completed > 0;
    if !progressed && !delta.in_flight {
        ReclaimStepOutcome::Stalled
    } else {
        ReclaimStepOutcome::InProgress
    }
}

fn downstream_tier(tier: TierKind) -> Option<TierKind> {
    match tier {
        TierKind::Gpu => Some(TierKind::Dram),
        TierKind::Dram => Some(TierKind::Nvme),
        TierKind::Nvme => None,
    }
}

fn in_flight_tiers(tier: TierKind) -> &'static [TierKind] {
    match tier {
        TierKind::Gpu => &[TierKind::Gpu, TierKind::Dram, TierKind::Nvme],
        TierKind::Dram => &[TierKind::Dram, TierKind::Nvme],
        TierKind::Nvme => &[TierKind::Nvme],
    }
}

/// Executes a single non-blocking capacity reclamation step on `(arena, tier)` toward `needed`
/// free blocks (zero spinning, zero sleeping).
///
/// Designed for direct invocation inside continuous-batching scheduler ticks so async demotions
/// advance incrementally without blocking active decode latencies.
pub fn step_reclaim_capacity(
    session: &mut CacheSession,
    arena: ArenaId,
    tier: TierKind,
    needed: usize,
) -> Result<ReclaimStepOutcome, Diagnostic> {
    if needed == 0 {
        return Ok(ReclaimStepOutcome::Satisfied);
    }

    let _ = session.poll()?;
    let Some(before) = session.cache().tier_stats(arena, tier) else {
        return Ok(ReclaimStepOutcome::Satisfied);
    };
    if before.free_blocks as usize >= needed {
        return Ok(ReclaimStepOutcome::Satisfied);
    }

    let downstream = downstream_tier(tier);
    let downstream_free_before = downstream
        .and_then(|t| session.cache().tier_stats(arena, t))
        .map_or(0, |s| s.free_blocks);

    match session.try_ensure_capacity(arena, tier, needed)? {
        CapacityOutcome::Ready => Ok(ReclaimStepOutcome::Satisfied),
        CapacityOutcome::TierFull => {
            let poll_report = session.poll()?;
            let core = session.cache();
            let target_free_after = core
                .tier_stats(arena, tier)
                .map_or(before.free_blocks, |s| s.free_blocks);
            let downstream_free_after = downstream
                .and_then(|t| core.tier_stats(arena, t))
                .map_or(0, |s| s.free_blocks);
            let in_flight = in_flight_tiers(tier)
                .iter()
                .any(|&t| core.has_reclaimable_in_flight(arena, t));
            Ok(classify_reclaim_step(StepDelta {
                target_free_before: before.free_blocks,
                target_free_after,
                needed,
                downstream_free_before,
                downstream_free_after,
                poll_report,
                in_flight,
            }))
        }
    }
}

fn drive_reclaim_bounded(
    session: &mut CacheSession,
    arena: ArenaId,
    tier: TierKind,
    needed: usize,
) -> Result<ReclaimStepOutcome, Diagnostic> {
    let mut last = ReclaimStepOutcome::InProgress;
    for iter in 0..MAX_RECLAIM_WAIT_ITERS {
        last = step_reclaim_capacity(session, arena, tier, needed)?;
        if last != ReclaimStepOutcome::InProgress {
            return Ok(last);
        }
        if iter < YIELD_SPIN_ITERS {
            std::thread::yield_now();
        } else {
            std::thread::sleep(BACKOFF_SLEEP);
        }
    }
    Ok(last)
}

/// When `arena` has resident `Nvme` blocks and `Dram` has zero free blocks, spills the coldest
/// unpinned `Dram` block to `Nvme` (evicting coldest NVMe if needed) and frees its `Dram` slot
/// so 2-hop `Nvme -> Dram -> Gpu` hydration always has at least one staging block even under
/// tight `dram_frames == 1` budgets.
pub fn ensure_nvme_staging_slot(
    session: &mut CacheSession,
    arena: ArenaId,
) -> Result<(), Diagnostic> {
    let nvme_has_resident = session
        .cache()
        .tier_stats(arena, TierKind::Nvme)
        .is_some_and(|s| s.published_blocks > 0 || s.sealing_blocks > 0);
    let dram_full = session
        .cache()
        .tier_stats(arena, TierKind::Dram)
        .is_some_and(|s| s.free_blocks == 0 && s.total_blocks >= 1);
    if !nvme_has_resident || !dram_full {
        return Ok(());
    }
    let _ = drive_reclaim_bounded(session, arena, TierKind::Dram, 1)?;
    Ok(())
}

/// Reclaims or demotes unpinned cold GPU blocks on [`PAGED_ARENA`] and [`PER_SEQ_ARENA`]
/// until at least `needed_pages` / `needed_slots` are free, or no reclaimable blocks remain.
pub fn prepare_gpu_capacity(
    session: &mut CacheSession,
    needed_pages: usize,
    needed_slots: usize,
) -> Result<(), Diagnostic> {
    for (arena, needed) in [(PAGED_ARENA, needed_pages), (PER_SEQ_ARENA, needed_slots)] {
        if needed == 0 {
            continue;
        }
        let _ = drive_reclaim_bounded(session, arena, TierKind::Gpu, needed)?;
    }
    Ok(())
}

/// Cascades all unpinned cold GPU blocks on `arena` to Host DRAM / Local NVMe and reclaims
/// retired GPU blocks, returning the number of freed GPU blocks.
pub fn cascade_evict_gpu_arena(
    session: &mut CacheSession,
    arena: ArenaId,
) -> Result<usize, Diagnostic> {
    let Some(stats_before) = session.cache().tier_stats(arena, TierKind::Gpu) else {
        return Ok(0);
    };
    let usable = stats_before
        .total_blocks
        .saturating_sub(stats_before.reserved_prefix_blocks) as usize;

    let _ = drive_reclaim_bounded(session, arena, TierKind::Gpu, usable)?;
    let _ = session.poll()?;
    let _ =
        session.reclaim_retired_blocks(arena, TierKind::Gpu, stats_before.total_blocks as usize)?;

    let free_end = session
        .cache()
        .tier_stats(arena, TierKind::Gpu)
        .map_or(0, |s| s.free_blocks as usize);
    Ok(free_end.saturating_sub(stats_before.free_blocks as usize))
}

/// Cascades all cold GPU VRAM blocks across both [`PAGED_ARENA`] and [`PER_SEQ_ARENA`] to
/// Host DRAM / Local NVMe and delegates to [`CacheSession::wipe_vmm_when_gpu_empty`] to
/// enforce the mandatory all-empty safety interlock and zero the requested VMM pages/slots.
pub fn evict_all_cold_pages_and_wipe_vmm(
    session: &mut CacheSession,
    wipe_pages: &[u32],
    wipe_slots: &[u32],
) -> Result<usize, Diagnostic> {
    let mut evicted = 0usize;
    evicted += cascade_evict_gpu_arena(session, PAGED_ARENA)?;
    evicted += cascade_evict_gpu_arena(session, PER_SEQ_ARENA)?;
    let _ = session.poll()?;
    session.wipe_vmm_when_gpu_empty(wipe_pages, wipe_slots)?;
    Ok(evicted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_prefix_cache_invalidates_hybrid_completion_checkpoints() {
        use crate::StateRuntimeLayout;
        use veriengine_contract::{History, plan_per_seq_snapshot_targets};
        use veriengine_pool::{
            CpuSimCacheConfig, StateSpec, close_cpu_sim_cache, open_cpu_sim_cache,
        };

        let layout = StateRuntimeLayout::from_specs(
            vec![
                StateSpec::Paged {
                    name: "pages".to_owned(),
                    bytes_per_token: 32,
                    tokens_per_page: 128,
                },
                StateSpec::PerSeq {
                    name: "recurrent".to_owned(),
                    bytes_per_seq: 1024,
                },
            ],
            2048,
        )
        .unwrap();
        let (mut pool, _) = layout.build_pool(16, 8, "hybrid", "default").unwrap();
        let mut cache = open_cpu_sim_cache(&layout.specs, &CpuSimCacheConfig::new(16, 8)).unwrap();
        let mut prompt: Vec<u32> = (0..1280).collect();
        let history = History::Boundary {
            turn_end_tokens: vec![512, 1024],
        };
        let (mut lease, _) = pool.lease(&mut cache, prompt.len()).unwrap();
        for end in plan_per_seq_snapshot_targets(&history, prompt.len(), 0, 128) {
            let start = lease.filled_len();
            lease.advance_filled_tokens(&prompt[start..end]).unwrap();
            pool.seal_full_pages(&mut cache, &mut lease, None).unwrap();
            let (checkpoint, _) = pool.checkpoint(&mut cache, &mut lease, None).unwrap();
            assert!(checkpoint.has_slot());
        }
        pool.abort(&mut cache, lease, None).unwrap();
        pool.poll(&mut cache).unwrap();

        // The last full page differs; only an intermediate recurrent snapshot can hit.
        prompt[1024..].fill(7);
        let max_hydrate = prompt.len() - 1;
        assert_eq!(pool.probe_prefix(&cache, &prompt, max_hydrate).len(), 8);
        let hit = pool
            .hydrate_from_cache(&mut cache, None, &prompt, max_hydrate, prompt.len(), None)
            .unwrap();
        assert_eq!(hit.hydrated_tokens, 1024);
        assert_eq!(hit.per_seq_hit_tier, Some(TierKind::Dram));
        drop(hit);

        // Ten paged blocks + three recurrent snapshots, not just the final checkpoint.
        assert_eq!(reset_prefix_cache(&mut pool, &mut cache, 1).unwrap(), 13);
        assert_eq!(pool.weight_epoch(), 1);
        assert_eq!(pool.cached_tier_blocks(&cache, TierKind::Dram), 0);
        assert!(pool.probe_prefix(&cache, &prompt, max_hydrate).is_empty());
        assert_eq!(reset_prefix_cache(&mut pool, &mut cache, 2).unwrap(), 0);
        close_cpu_sim_cache(cache).unwrap();
    }

    fn empty_poll() -> PollReport {
        PollReport::default()
    }

    #[test]
    fn classify_reclaim_step_distinguishes_satisfied_progress_and_stall() {
        // Already meets target -> Satisfied.
        assert_eq!(
            classify_reclaim_step(StepDelta {
                target_free_before: 1,
                target_free_after: 4,
                needed: 4,
                downstream_free_before: 0,
                downstream_free_after: 0,
                poll_report: empty_poll(),
                in_flight: false,
            }),
            ReclaimStepOutcome::Satisfied
        );

        // No progress and nothing in flight (e.g. all victims pinned) -> Stalled immediately.
        assert_eq!(
            classify_reclaim_step(StepDelta {
                target_free_before: 0,
                target_free_after: 0,
                needed: 2,
                downstream_free_before: 0,
                downstream_free_after: 0,
                poll_report: empty_poll(),
                in_flight: false,
            }),
            ReclaimStepOutcome::Stalled
        );

        // Target unchanged, but async transfer/fence is in flight -> InProgress.
        assert_eq!(
            classify_reclaim_step(StepDelta {
                target_free_before: 0,
                target_free_after: 0,
                needed: 2,
                downstream_free_before: 0,
                downstream_free_after: 0,
                poll_report: empty_poll(),
                in_flight: true,
            }),
            ReclaimStepOutcome::InProgress
        );

        // Downstream tier freed up (e.g. DRAM slot freed for GPU demotion) -> InProgress.
        assert_eq!(
            classify_reclaim_step(StepDelta {
                target_free_before: 0,
                target_free_after: 0,
                needed: 2,
                downstream_free_before: 0,
                downstream_free_after: 1,
                poll_report: empty_poll(),
                in_flight: false,
            }),
            ReclaimStepOutcome::InProgress
        );

        // Poll reported newly reclaimed/published/NVMe/GPU completion -> InProgress.
        let mut rep = empty_poll();
        rep.gpu_fences_completed = 1;
        assert_eq!(
            classify_reclaim_step(StepDelta {
                target_free_before: 0,
                target_free_after: 0,
                needed: 2,
                downstream_free_before: 0,
                downstream_free_after: 0,
                poll_report: rep,
                in_flight: false,
            }),
            ReclaimStepOutcome::InProgress
        );
    }

    #[test]
    fn tier_cascade_helpers_match_hierarchy() {
        assert_eq!(downstream_tier(TierKind::Gpu), Some(TierKind::Dram));
        assert_eq!(downstream_tier(TierKind::Dram), Some(TierKind::Nvme));
        assert_eq!(downstream_tier(TierKind::Nvme), None);
        assert_eq!(
            in_flight_tiers(TierKind::Gpu),
            &[TierKind::Gpu, TierKind::Dram, TierKind::Nvme]
        );
        assert_eq!(
            in_flight_tiers(TierKind::Dram),
            &[TierKind::Dram, TierKind::Nvme]
        );
        assert_eq!(in_flight_tiers(TierKind::Nvme), &[TierKind::Nvme]);
    }
}
