//! Long-lived resident GPU assets (`ResidentResources`): bound/derived weights,
//! permanent fixed-address CUDA VMM state pools (merged `Paged` + merged `PerSeq` + `Fixed`),
//! persistent carry buffers, and monomorphic multi-arena `VeriCache` sessions.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use makos_pool::{
    ArenaId, CopyPlan, ObjectKey, PAGED_ARENA, PER_SEQ_ARENA, PagedFrameLayout, PerSeqFrameLayout,
    PollReport, StateSpec, StreamId, SyncToken, TierKind, VeriCache,
    probe_local as pool_probe_local,
};
use makos_step::{
    BufferKind, CallArg, DType, LaunchTarget, ProgramKind, StateDecl, StateKind, StepGraph,
    TopologyDecl, VerifiedStepGraph, WeightBind,
};
use sha2::{Digest, Sha256};
use vericache::{
    ArenaConfig, CacheConfig, CascadeTiering, DefaultInboundPolicy, DefaultManagedCache,
    DeviceAddr, DramTierConfig, ExternalDeviceSlab, ExternalStream, GpuBacking, GpuDeviceConfig,
    GpuTierConfig, HostBacking, HostPinning, LruEviction, ManagedCache, NvmeBacking, NvmeHubConfig,
    NvmeTierConfig, ProbeAllPeers,
};

use crate::error::{CudaError, cache_error};
use crate::memory::{CudaEvent, CudaStream, DeviceBuffer, VmmStateLayout, VmmStatePool};
use crate::sys::CudaContext;
use crate::tensors::{
    RankAssignment, Tensors, WeightStagingPool, load_weight_bind_to_device_with_staging,
};

/// Physical capacity sizing for persistent VMM state pools.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StatePoolCapacity {
    /// Total pages for every `StateKind::Paged` state (shared page index space).
    pub total_pages: u32,
    /// Total per-sequence slots for every `StateKind::PerSeq` state (slot 0 permanently reserved).
    pub total_slots: u32,
}

impl StatePoolCapacity {
    /// Creates a state pool capacity specification.
    pub const fn new(total_pages: u32, total_slots: u32) -> Self {
        Self {
            total_pages,
            total_slots,
        }
    }
}

/// Resident GPU weight buffer together with its static declaration for `swap_graph` checks.
pub struct ResidentWeight {
    pub buffer: DeviceBuffer,
    pub dtype: DType,
    pub size_bytes: u64,
    pub bind: Option<WeightBind>,
    pub export: bool,
}

struct TransferLane {
    pre_copy_event: CudaEvent,
    post_copy_event: CudaEvent,
    stream: CudaStream,
}

struct CacheSessionGuard<'a>(&'a AtomicBool);

impl Drop for CacheSessionGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Configuration for opening a [`ResidentCacheSession`] backed by a monomorphic multi-arena
/// `VeriCache` directly over [`ResidentResources`]'s permanent fixed-address VMM state pools.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentCacheConfig {
    /// Host DRAM frame capacity per arena (must be `>= 1`).
    pub dram_frames: u32,
    /// Optional local NVMe directory for `O_DIRECT` spill/promotion.
    pub nvme_dir: Option<PathBuf>,
    /// Local NVMe frame capacity per arena (used when `nvme_dir` is `Some`).
    pub nvme_frames: u32,
    /// Per-session `VeriCache` version quota carved from the process shard allocator.
    pub version_quota: u64,
}

impl ResidentCacheConfig {
    /// Default minimal ephemeral session for single-turn, batched, or span-diff execution.
    pub fn ephemeral() -> Self {
        Self {
            dram_frames: 2,
            nvme_dir: None,
            nvme_frames: 0,
            version_quota: 1 << 24,
        }
    }

    /// Creates a multi-tier session configuration with `dram_frames` Host DRAM frames per arena.
    pub fn new(dram_frames: u32) -> Self {
        Self {
            dram_frames: dram_frames.max(1),
            nvme_dir: None,
            nvme_frames: 0,
            version_quota: 1 << 24,
        }
    }

    /// Attaches a local NVMe tier (`nvme_frames` frames per arena under `nvme_dir`).
    pub fn with_nvme(mut self, nvme_dir: impl Into<PathBuf>, nvme_frames: u32) -> Self {
        self.nvme_dir = Some(nvme_dir.into());
        self.nvme_frames = nvme_frames;
        self
    }

    /// Overrides the per-session `VeriCache` version quota.
    pub fn with_version_quota(mut self, version_quota: u64) -> Self {
        self.version_quota = version_quota.max(1);
        self
    }
}

/// Non-generic scoped `VeriCache` session bound directly to [`ResidentResources`]'s permanent
/// VMM paged and per-sequence pools (single lifetime `'r`, zero generics).
///
/// Wraps [`DefaultManagedCache`] for policy-driven maintenance (`poll`, `ensure_capacity`) while
/// exposing [`Self::cache`] / [`Self::cache_mut`] strictly as a pass-through to `makos_pool::Pool`.
pub struct ResidentCacheSession<'r> {
    resident: &'r ResidentResources,
    managed: Option<DefaultManagedCache>,
}

impl<'r> ResidentCacheSession<'r> {
    fn managed_ref(&self) -> Result<&DefaultManagedCache, CudaError> {
        self.managed.as_ref().ok_or_else(|| {
            CudaError::caller_api(
                "ResidentCacheSession",
                "active ResidentCacheSession",
                "shut down",
                "ResidentCacheSession has already been shut down",
            )
        })
    }

    fn managed_mut_inner(&mut self) -> Result<&mut DefaultManagedCache, CudaError> {
        self.managed.as_mut().ok_or_else(|| {
            CudaError::caller_api(
                "ResidentCacheSession",
                "active ResidentCacheSession",
                "shut down",
                "ResidentCacheSession has already been shut down",
            )
        })
    }

    /// Shared pass-through reference to the underlying [`VeriCache`] for `makos_pool::Pool` queries.
    pub fn cache(&self) -> &VeriCache {
        match self.managed.as_ref() {
            Some(m) => m.core(),
            None => unreachable!("ResidentCacheSession is active for the duration of the closure"),
        }
    }

    /// Mutable pass-through reference to the underlying [`VeriCache`] for `makos_pool::Pool`
    /// operations (keeps policy event state coherent via [`ManagedCache::core_mut`]).
    pub fn cache_mut(&mut self) -> &mut VeriCache {
        match self.managed.as_mut() {
            Some(m) => m.core_mut(),
            None => unreachable!("ResidentCacheSession is active for the duration of the closure"),
        }
    }

    /// Shared reference to the policy-managed [`DefaultManagedCache`] wrapper.
    pub fn managed(&self) -> &DefaultManagedCache {
        match self.managed.as_ref() {
            Some(m) => m,
            None => unreachable!("ResidentCacheSession is active for the duration of the closure"),
        }
    }

    /// Mutable reference to the policy-managed [`DefaultManagedCache`] wrapper.
    pub fn managed_mut(&mut self) -> &mut DefaultManagedCache {
        match self.managed.as_mut() {
            Some(m) => m,
            None => unreachable!("ResidentCacheSession is active for the duration of the closure"),
        }
    }

    /// Advances `VeriCache` hardware completions, policy demotions, and reclamation.
    pub fn poll(&mut self) -> Result<PollReport, CudaError> {
        self.managed_mut_inner()?.poll().map_err(cache_error)
    }

    /// Reclaims or starts async demotion to make at least `needed` blocks available in `(arena, tier)`.
    pub fn ensure_capacity(
        &mut self,
        arena: ArenaId,
        tier: TierKind,
        needed: usize,
    ) -> Result<(), CudaError> {
        self.managed_mut_inner()?
            .ensure_capacity(arena, tier, needed)
            .map_err(cache_error)
    }

    /// Frame byte size of `arena`, if configured on this session.
    pub fn arena_frame_size(&self, arena: ArenaId) -> Option<usize> {
        let c = self.managed.as_ref()?.core();
        c.tier_stats(arena, TierKind::Gpu)
            .or_else(|| c.tier_stats(arena, TierKind::Dram))
            .map(|s| s.block_size)
    }

    /// Frame byte size of the primary paged arena (or per-seq arena for unpaged models).
    pub fn frame_size(&self) -> usize {
        self.arena_frame_size(PAGED_ARENA)
            .or_else(|| self.arena_frame_size(PER_SEQ_ARENA))
            .unwrap_or(4096)
    }

    /// Metadata-only local tier probe for `keys` in `arena` across GPU / DRAM / NVMe.
    pub fn probe_local(&self, arena: ArenaId, keys: &[ObjectKey]) -> Vec<Option<TierKind>> {
        pool_probe_local(self.cache(), arena, keys)
    }

    /// Registers `engine`'s primary compute lane (`lane 0`) with this session without exposing
    /// raw `CUstream` handles outside `makos-cuda`.
    pub fn register_engine_compute_stream(
        &mut self,
        engine: &crate::Engine,
    ) -> Result<StreamId, CudaError> {
        if !std::ptr::eq(engine.resident(), self.resident) {
            return Err(CudaError::caller_api(
                "ResidentCacheSession::register_engine_compute_stream",
                "Engine sharing this session's ResidentResources",
                "Engine bound to a different ResidentResources instance",
                "cannot register a compute stream from an unrelated Engine onto this cache session",
            ));
        }
        let raw_stream = engine.primary_compute_stream_raw();
        let ext = ExternalStream::new(raw_stream).ok_or_else(|| {
            CudaError::cuda_driver(
                "ResidentCacheSession::register_engine_compute_stream",
                "non-null CUstream handle",
                "0",
                "primary compute stream handle was null",
            )
        })?;
        self.managed_mut_inner()?
            .core_mut()
            .register_stream(ext)
            .map_err(cache_error)
    }

    /// Records a compute-lane completion watermark token on `stream` for read-retirement fencing.
    pub fn record_engine_compute_sync(&mut self, stream: StreamId) -> Result<SyncToken, CudaError> {
        self.managed_mut_inner()?
            .core_mut()
            .record_sync(stream)
            .map_err(cache_error)
    }

    /// Records a compute-stream read watermark on every source [`makos_pool::BlockRef`] pinned
    /// inside `plan` so D2D copy sources remain protected under Observed Reclamation.
    pub fn record_copy_plan_reads(
        &mut self,
        plan: &CopyPlan,
        sync: SyncToken,
    ) -> Result<(), CudaError> {
        let cache = self.managed_mut_inner()?.core_mut();
        for src in &plan.pinned_sources {
            cache.record_read(src, sync);
        }
        Ok(())
    }

    /// When `arena` has resident `Nvme` blocks and `Dram` has zero free blocks, spills the coldest
    /// LRU unpinned `Dram` block to `Nvme` (evicting coldest NVMe if needed) and frees its `Dram`
    /// slot so 2-hop `Nvme -> Dram -> Gpu` hydration always has at least one staging block even
    /// under tight `dram_frames == 1` budgets.
    pub fn ensure_nvme_staging_slot(&mut self, arena: ArenaId) -> Result<(), CudaError> {
        let nvme_has_resident = self
            .managed_ref()?
            .core()
            .tier_stats(arena, TierKind::Nvme)
            .is_some_and(|s| s.published_blocks > 0 || s.sealing_blocks > 0);
        let dram_full = self
            .managed_ref()?
            .core()
            .tier_stats(arena, TierKind::Dram)
            .is_some_and(|s| s.free_blocks == 0 && s.total_blocks >= 1);
        if !nvme_has_resident || !dram_full {
            return Ok(());
        }
        for iter in 0..100_000usize {
            let _ = self.poll()?;
            let core_before = self.managed_ref()?.core();
            if core_before
                .tier_stats(arena, TierKind::Dram)
                .is_some_and(|s| s.free_blocks > 0)
            {
                return Ok(());
            }
            let nvme_free_before = core_before
                .tier_stats(arena, TierKind::Nvme)
                .map_or(0, |s| s.free_blocks);
            match self
                .managed_mut_inner()?
                .ensure_capacity(arena, TierKind::Dram, 1)
            {
                Ok(()) => return Ok(()),
                Err(vericache::CacheError::TierFull { .. }) => {
                    let poll_rep = self.poll()?;
                    let core = self.managed_ref()?.core();
                    let progressed = core
                        .tier_stats(arena, TierKind::Dram)
                        .is_some_and(|s| s.free_blocks > 0)
                        || core
                            .tier_stats(arena, TierKind::Nvme)
                            .is_some_and(|s| s.free_blocks > nvme_free_before)
                        || poll_rep.blocks_published > 0
                        || poll_rep.blocks_reclaimed > 0
                        || poll_rep.nvme_cqes > 0;
                    let in_flight = [TierKind::Dram, TierKind::Nvme]
                        .into_iter()
                        .any(|t| core.has_reclaimable_in_flight(arena, t));
                    if !progressed && !in_flight {
                        break;
                    }
                    if iter < 64 {
                        std::thread::yield_now();
                    } else {
                        std::thread::sleep(std::time::Duration::from_micros(50));
                    }
                }
                Err(err) => return Err(cache_error(err)),
            }
        }
        Ok(())
    }

    /// Reclaims or demotes unpinned cold GPU blocks on [`PAGED_ARENA`] and [`PER_SEQ_ARENA`]
    /// until at least `needed_pages` / `needed_slots` are free, or no reclaimable blocks remain.
    pub fn prepare_gpu_capacity(
        &mut self,
        needed_pages: usize,
        needed_slots: usize,
    ) -> Result<(), CudaError> {
        for (arena, needed) in [(PAGED_ARENA, needed_pages), (PER_SEQ_ARENA, needed_slots)] {
            if needed == 0 {
                continue;
            }
            for iter in 0..100_000usize {
                let _ = self.poll()?;
                let core_before = self.managed_ref()?.core();
                let Some(before) = core_before.tier_stats(arena, TierKind::Gpu) else {
                    break;
                };
                if before.free_blocks as usize >= needed {
                    break;
                }
                let dram_free_before = core_before
                    .tier_stats(arena, TierKind::Dram)
                    .map_or(0, |s| s.free_blocks);
                match self
                    .managed_mut_inner()?
                    .ensure_capacity(arena, TierKind::Gpu, needed)
                {
                    Ok(()) => break,
                    Err(vericache::CacheError::TierFull { .. }) => {
                        let poll_rep = self.poll()?;
                        let core = self.managed_ref()?.core();
                        let after = core.tier_stats(arena, TierKind::Gpu);
                        let dram_free_after = core
                            .tier_stats(arena, TierKind::Dram)
                            .map_or(0, |s| s.free_blocks);
                        let progressed = after.is_some_and(|s| s.free_blocks > before.free_blocks)
                            || dram_free_after > dram_free_before
                            || poll_rep.blocks_published > 0
                            || poll_rep.blocks_reclaimed > 0
                            || poll_rep.nvme_cqes > 0
                            || poll_rep.gpu_fences_completed > 0;
                        let in_flight = [TierKind::Gpu, TierKind::Dram, TierKind::Nvme]
                            .into_iter()
                            .any(|t| core.has_reclaimable_in_flight(arena, t));
                        if !progressed && !in_flight {
                            break;
                        }
                        if iter < 64 {
                            std::thread::yield_now();
                        } else {
                            std::thread::sleep(std::time::Duration::from_micros(50));
                        }
                    }
                    Err(err) => return Err(cache_error(err)),
                }
            }
        }
        Ok(())
    }

    /// Cascades all cold GPU VRAM blocks across both [`PAGED_ARENA`] and [`PER_SEQ_ARENA`] to
    /// Host DRAM / Local NVMe and zeroes specified VMM pages and per-sequence slots on the
    /// dedicated transfer stream.
    ///
    /// Enforces a mandatory safety interlock: if any GPU block remains pinned or un-evicted on
    /// either arena after cascade-evict + `poll` (`free_blocks != usable_blocks`), returns a
    /// `CudaDriver` error and refuses to zero any GPU VMM memory.
    pub fn evict_all_cold_pages_and_wipe_vmm(
        &mut self,
        wipe_pages: &[u32],
        wipe_slots: &[u32],
    ) -> Result<usize, CudaError> {
        let mut evicted = 0usize;
        {
            let managed = self.managed_mut_inner()?;
            evicted += cascade_evict_gpu_arena(managed, PAGED_ARENA)?;
            evicted += cascade_evict_gpu_arena(managed, PER_SEQ_ARENA)?;
        }
        let _ = self.poll()?;

        // Mandatory safety interlock: verify EVERY GPU arena is 100% free before zeroing VMM!
        for (arena, label) in [
            (PAGED_ARENA, "PAGED_ARENA"),
            (PER_SEQ_ARENA, "PER_SEQ_ARENA"),
        ] {
            if let Some(stats) = self.managed_ref()?.core().tier_stats(arena, TierKind::Gpu) {
                let usable = stats
                    .total_blocks
                    .saturating_sub(stats.reserved_prefix_blocks);
                if stats.free_blocks != usable {
                    return Err(CudaError::cuda_driver(
                        "ResidentCacheSession::evict_all_cold_pages_and_wipe_vmm",
                        format!("all {usable} GPU blocks evicted in {label} before VMM wipe"),
                        format!(
                            "{} free blocks ({} still resident/pinned)",
                            stats.free_blocks,
                            usable.saturating_sub(stats.free_blocks)
                        ),
                        "refusing to zero GPU VMM memory while VeriCache frames remain pinned or un-evicted",
                    ));
                }
            }
        }

        if !wipe_pages.is_empty() && self.resident.paged_pool().is_none() {
            return Err(CudaError::caller_api(
                "ResidentCacheSession::evict_all_cold_pages_and_wipe_vmm",
                "empty wipe_pages for unpaged ResidentResources",
                format!("{} page ids", wipe_pages.len()),
                "cannot wipe paged VMM pages when ResidentResources has no paged pool",
            ));
        }
        if !wipe_slots.is_empty() && self.resident.per_seq_pool().is_none() {
            return Err(CudaError::caller_api(
                "ResidentCacheSession::evict_all_cold_pages_and_wipe_vmm",
                "empty wipe_slots for ResidentResources without PerSeq state",
                format!("{} slot ids", wipe_slots.len()),
                "cannot wipe PerSeq VMM slots when ResidentResources has no per-seq pool",
            ));
        }

        self.resident.with_transfer_stream(|stream| {
            if let Some(paged) = self.resident.paged_pool() {
                for &pid in wipe_pages {
                    paged.zero_page_async(pid, stream)?;
                }
            }
            if let Some(per_seq) = self.resident.per_seq_pool() {
                for &sid in wipe_slots {
                    per_seq.zero_slot_async(sid, stream)?;
                }
            }
            stream.synchronize()
        })?;
        Ok(evicted)
    }

    fn shutdown(mut self) -> Result<(), CudaError> {
        if let Some(managed) = self.managed.take() {
            managed.shutdown().map_err(cache_error)?;
        }
        Ok(())
    }
}

fn cascade_evict_gpu_arena(
    managed: &mut DefaultManagedCache,
    arena: ArenaId,
) -> Result<usize, CudaError> {
    let Some(stats_before) = managed.core().tier_stats(arena, TierKind::Gpu) else {
        return Ok(0);
    };
    let usable = stats_before
        .total_blocks
        .saturating_sub(stats_before.reserved_prefix_blocks) as usize;
    let mut evicted = 0usize;

    for iter in 0..100_000usize {
        let _ = managed.poll().map_err(cache_error)?;
        let cur = managed.core().tier_stats(arena, TierKind::Gpu);
        let free_now = cur.map_or(0, |s| s.free_blocks as usize);
        if free_now >= usable {
            break;
        }
        let dram_free_before = managed
            .core()
            .tier_stats(arena, TierKind::Dram)
            .map_or(0, |s| s.free_blocks);
        match managed.ensure_capacity(arena, TierKind::Gpu, usable) {
            Ok(()) => break,
            Err(vericache::CacheError::TierFull { .. }) => {
                let poll_rep = managed.poll().map_err(cache_error)?;
                let after = managed.core().tier_stats(arena, TierKind::Gpu);
                let free_after = after.map_or(0, |s| s.free_blocks as usize);
                if free_after > free_now {
                    evicted += free_after - free_now;
                }
                let dram_free_after = managed
                    .core()
                    .tier_stats(arena, TierKind::Dram)
                    .map_or(0, |s| s.free_blocks);
                let progressed = free_after > free_now
                    || dram_free_after > dram_free_before
                    || poll_rep.blocks_published > 0
                    || poll_rep.blocks_reclaimed > 0
                    || poll_rep.nvme_cqes > 0
                    || poll_rep.gpu_fences_completed > 0;
                let in_flight = [TierKind::Gpu, TierKind::Dram, TierKind::Nvme]
                    .into_iter()
                    .any(|t| managed.core().has_reclaimable_in_flight(arena, t));
                if !progressed && !in_flight {
                    break;
                }
                if iter < 64 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
            }
            Err(err) => return Err(cache_error(err)),
        }
    }

    let _ = managed.poll().map_err(cache_error)?;
    let _ = managed
        .core_mut()
        .reclaim(arena, TierKind::Gpu, stats_before.total_blocks as usize);
    let free_end = managed
        .core()
        .tier_stats(arena, TierKind::Gpu)
        .map_or(0, |s| s.free_blocks as usize);
    let delta = free_end.saturating_sub(stats_before.free_blocks as usize);
    Ok(evicted.max(delta))
}

/// Long-lived resident GPU assets preserved untouched across `swap_graph` profile hot swaps.
///
/// `ResidentResources` is `Send + Sync` (synchronizing transfer-stream operations internally)
/// so callers holding an `Arc<ResidentResources>` can overlap `VeriCache` hydration / `CopyPlan`
/// transfers on the dedicated transfer stream with concurrent compute submission on `Engine`.
pub struct ResidentResources {
    // Drop order matters: drain and destroy `transfer` streams/events BEFORE freeing weights,
    // carry buffers, or unmapping fixed-address VMM state pools, and release `ctx` last.
    transfer: Mutex<TransferLane>,
    cache_session_active: AtomicBool,
    weights: BTreeMap<String, ResidentWeight>,
    paged_pool: Option<VmmStatePool>,
    paged_plane_names: BTreeSet<String>,
    per_seq_pool: Option<VmmStatePool>,
    per_seq_plane_names: BTreeSet<String>,
    states: BTreeMap<String, VmmStatePool>,
    state_decls: BTreeMap<String, StateDecl>,
    topology: TopologyDecl,
    carry: BTreeMap<String, (DeviceBuffer, DType, u64, bool)>,
    derive_once_digest: [u8; 32],
    has_derive_programs: bool,
    has_weight_dependent_once: bool,
    ctx: Arc<CudaContext>,
}

impl Drop for ResidentResources {
    fn drop(&mut self) {
        if let Ok(lane) = self.transfer.lock() {
            let _ = lane.stream.synchronize();
        }
    }
}

impl ResidentResources {
    /// Allocates permanent VMM state pools, resident weight buffers, and carry buffers, and
    /// streams all directly bound weights (`BufferKind::Weight { bind: Some(..) }`) via
    /// multi-threaded `pread` + reusable NUMA-pinned double-buffered H2D.
    ///
    /// Derived weights (`bind: None`) and `Once` initializations are populated right after by
    /// [`crate::Engine::load`].
    pub(crate) fn allocate_and_load_bound_weights(
        ctx: Arc<CudaContext>,
        verified: &VerifiedStepGraph,
        state_caps: &StatePoolCapacity,
        tensors: &dyn Tensors,
        ranks: &RankAssignment,
    ) -> Result<Self, CudaError> {
        let graph = verified.graph();
        let effective_ranks = ranks.for_topology(&graph.topology)?;
        let transfer_stream = CudaStream::new(Arc::clone(&ctx))?;
        let pre_copy_event = CudaEvent::new(Arc::clone(&ctx))?;
        let post_copy_event = CudaEvent::new(Arc::clone(&ctx))?;

        // 1. Allocate permanent fixed-address CUDA VMM state pools (never remapped at runtime):
        //    all Paged states pack into one Page-First merged frame pool (`PAGED_ARENA`),
        //    all PerSeq states pack into one merged slot frame pool (`PER_SEQ_ARENA`, slot 0
        //    permanently reserved & zeroed), and Fixed states retain dedicated VMM pools.
        let mut states = BTreeMap::new();
        let mut state_decls = BTreeMap::new();
        let mut paged_specs = Vec::new();
        let mut paged_plane_names = BTreeSet::new();
        let mut per_seq_specs = Vec::new();
        let mut per_seq_plane_names = BTreeSet::new();
        for (name, decl) in &graph.states {
            state_decls.insert(name.clone(), decl.clone());
            match decl.kind {
                StateKind::Paged {
                    bytes_per_token,
                    tokens_per_page,
                } => {
                    paged_plane_names.insert(name.clone());
                    paged_specs.push(StateSpec::Paged {
                        name: name.clone(),
                        bytes_per_token,
                        tokens_per_page,
                    });
                }
                StateKind::PerSeq { bytes_per_seq } => {
                    per_seq_plane_names.insert(name.clone());
                    per_seq_specs.push(StateSpec::PerSeq {
                        name: name.clone(),
                        bytes_per_seq,
                    });
                }
                StateKind::Fixed { .. } => {
                    let pool = VmmStatePool::allocate(
                        Arc::clone(&ctx),
                        name.clone(),
                        decl.kind.clone(),
                        state_caps.total_pages,
                        state_caps.total_slots,
                    )?;
                    states.insert(name.clone(), pool);
                }
            }
        }
        let paged_pool = if paged_specs.is_empty() {
            None
        } else {
            let layout = PagedFrameLayout::from_specs(&paged_specs)
                .map_err(|err| {
                    CudaError::verify(
                        "states.paged",
                        "valid merged Page-First state layout",
                        err.to_string(),
                        "failed to compute merged Page-First layout for Paged states",
                    )
                })?
                .ok_or_else(|| {
                    CudaError::verify(
                        "states.paged",
                        "non-empty PagedFrameLayout",
                        "None",
                        "missing PagedFrameLayout for non-empty Paged state set",
                    )
                })?;
            Some(VmmStatePool::allocate_paged_merged(
                Arc::clone(&ctx),
                "paged_frames",
                layout,
                state_caps.total_pages,
            )?)
        };
        let per_seq_pool = if per_seq_specs.is_empty() {
            None
        } else {
            let layout = PerSeqFrameLayout::from_specs(&per_seq_specs)
                .map_err(|err| {
                    CudaError::verify(
                        "states.per_seq",
                        "valid merged PerSeq state layout",
                        err.to_string(),
                        "failed to compute merged layout for PerSeq states",
                    )
                })?
                .ok_or_else(|| {
                    CudaError::verify(
                        "states.per_seq",
                        "non-empty PerSeqFrameLayout",
                        "None",
                        "missing PerSeqFrameLayout for non-empty PerSeq state set",
                    )
                })?;
            Some(VmmStatePool::allocate_per_seq_merged(
                Arc::clone(&ctx),
                "per_seq_frames",
                layout,
                state_caps.total_slots,
            )?)
        };

        // 2. Allocate resident Weight and Carry buffers and stream bound weights using one
        //    shared pinned staging pool across the entire checkpoint.
        let mut staging_pool = WeightStagingPool::new(Arc::clone(&ctx))?;
        let mut weights = BTreeMap::new();
        let mut carry = BTreeMap::new();
        for (name, decl) in &graph.buffers {
            let max_bytes = decl.size_bytes.max_bound(&graph.vars).map_err(|err| {
                CudaError::verify(
                    format!("buffers.{name}.size_bytes"),
                    "evaluatable upper bound",
                    err.clone(),
                    err,
                )
            })?;
            let size_usize = usize::try_from(max_bytes).map_err(|_| {
                CudaError::verify(
                    format!("buffers.{name}.size_bytes"),
                    "size fitting in usize",
                    max_bytes.to_string(),
                    "buffer byte size exceeds usize",
                )
            })?;

            match &decl.kind {
                BufferKind::Weight { bind } => {
                    let buffer = DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), size_usize)?;
                    if let Some(wb) = bind {
                        load_weight_bind_to_device_with_staging(
                            &ctx,
                            &transfer_stream,
                            &mut staging_pool,
                            name,
                            wb,
                            decl.dtype,
                            &buffer,
                            tensors,
                            &effective_ranks,
                        )?;
                    }
                    weights.insert(
                        name.clone(),
                        ResidentWeight {
                            buffer,
                            dtype: decl.dtype,
                            size_bytes: max_bytes,
                            bind: bind.clone(),
                            export: decl.export,
                        },
                    );
                }
                BufferKind::Carry => {
                    let buffer = DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), size_usize)?;
                    carry.insert(name.clone(), (buffer, decl.dtype, max_bytes, decl.export));
                }
                _ => {}
            }
        }

        let derive_once_digest = compute_derive_once_digest(graph)?;
        let has_derive_programs = graph
            .programs
            .values()
            .any(|p| matches!(p.kind, ProgramKind::Derive));
        let has_weight_dependent_once = graph_has_weight_dependent_once(graph);

        Ok(Self {
            transfer: Mutex::new(TransferLane {
                pre_copy_event,
                post_copy_event,
                stream: transfer_stream,
            }),
            cache_session_active: AtomicBool::new(false),
            weights,
            paged_pool,
            paged_plane_names,
            per_seq_pool,
            per_seq_plane_names,
            states,
            state_decls,
            topology: graph.topology.clone(),
            carry,
            derive_once_digest,
            has_derive_programs,
            has_weight_dependent_once,
            ctx,
        })
    }

    /// Context owning these resident allocations.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// Executes `f` with exclusive access to the dedicated non-blocking transfer stream.
    pub(crate) fn with_transfer_stream<F, Out>(&self, f: F) -> Result<Out, CudaError>
    where
        F: FnOnce(&CudaStream) -> Result<Out, CudaError>,
    {
        let lane = self
            .transfer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        f(&lane.stream)
    }

    /// Whether the loaded graph declares any load-time `ProgramKind::Derive` programs.
    pub fn has_derive_programs(&self) -> bool {
        self.has_derive_programs
    }

    /// Whether the loaded graph declares any `ProgramKind::Once` program that reads a resident
    /// `Weight` buffer (requiring re-execution during in-place weight refresh).
    pub fn has_weight_dependent_once(&self) -> bool {
        self.has_weight_dependent_once
    }

    /// Declared SPMD topology groups captured when these resident resources were loaded.
    pub fn topology(&self) -> &TopologyDecl {
        &self.topology
    }

    /// Looks up a resident weight buffer by name.
    pub fn weight(&self, name: &str) -> Option<&ResidentWeight> {
        self.weights.get(name)
    }

    /// Returns a deterministic map of resident weight names to their permanent GPU virtual addresses.
    pub fn weight_device_ptrs(&self) -> BTreeMap<String, u64> {
        self.weights
            .iter()
            .map(|(name, w)| (name.clone(), w.buffer.device_ptr()))
            .collect()
    }

    /// Returns the unified Page-First merged VMM pool covering all declared `StateKind::Paged`
    /// planes, if the graph declares at least one paged state.
    pub fn paged_pool(&self) -> Option<&VmmStatePool> {
        self.paged_pool.as_ref()
    }

    /// Returns the unified merged VMM pool covering all declared `StateKind::PerSeq` planes,
    /// if the graph declares at least one per-sequence state.
    pub fn per_seq_pool(&self) -> Option<&VmmStatePool> {
        self.per_seq_pool.as_ref()
    }

    /// Looks up a permanent fixed-address VMM state pool by name.
    ///
    /// For `StateKind::Paged` states returns the shared paged VMM pool; for `StateKind::PerSeq`
    /// states returns the shared per-sequence VMM pool.
    pub fn state(&self, name: &str) -> Option<&VmmStatePool> {
        if let Some(pool) = self.states.get(name) {
            return Some(pool);
        }
        if self.paged_plane_names.contains(name) {
            return self.paged_pool.as_ref();
        }
        if self.per_seq_plane_names.contains(name) {
            return self.per_seq_pool.as_ref();
        }
        None
    }

    /// Resolves the permanent fixed GPU virtual base address for state `name`
    /// (`pool.base_ptr() + plane_byte_offset` for merged `Paged`/`PerSeq` planes, or
    /// `pool.base_ptr()` for `Fixed` pools).
    pub fn state_base_ptr(&self, name: &str) -> Result<u64, CudaError> {
        if let Some(pool) = self.states.get(name) {
            return Ok(pool.base_ptr());
        }
        if self.paged_plane_names.contains(name)
            && let Some(ref paged) = self.paged_pool
        {
            return paged.plane_base_ptr(name);
        }
        if self.per_seq_plane_names.contains(name)
            && let Some(ref per_seq) = self.per_seq_pool
        {
            return per_seq.plane_base_ptr(name);
        }
        Err(CudaError::verify(
            format!("states.{name}"),
            "present resident VMM state pool",
            "missing",
            "state pool missing from ResidentResources",
        ))
    }

    /// Returns a deterministic map of state names to their permanent VMM base addresses
    /// (including per-plane byte offsets within merged paged/per-seq VMM pools).
    pub fn state_device_ptrs(&self) -> BTreeMap<String, u64> {
        let mut ptrs = BTreeMap::new();
        for (name, s) in &self.states {
            ptrs.insert(name.clone(), s.base_ptr());
        }
        if let Some(ref paged) = self.paged_pool {
            for name in &self.paged_plane_names {
                if let Ok(ptr) = paged.plane_base_ptr(name) {
                    ptrs.insert(name.clone(), ptr);
                }
            }
        }
        if let Some(ref per_seq) = self.per_seq_pool {
            for name in &self.per_seq_plane_names {
                if let Ok(ptr) = per_seq.plane_base_ptr(name) {
                    ptrs.insert(name.clone(), ptr);
                }
            }
        }
        ptrs
    }

    /// Looks up a persistent carry buffer by name.
    pub fn carry_buffer(&self, name: &str) -> Option<&DeviceBuffer> {
        self.carry.get(name).map(|(b, _, _, _)| b)
    }

    /// Verifies that `new_verified` is structurally compatible for zero-copy `swap_graph` reuse
    /// of resident weights, persistent carry buffers, permanent VMM state pools, and load-time
    /// `Derive`/`Once` initialization semantics.
    pub fn verify_swap_graph_compatible(
        &self,
        new_verified: &VerifiedStepGraph,
    ) -> Result<(), CudaError> {
        let graph = new_verified.graph();

        if graph.topology != self.topology {
            return Err(CudaError::verify(
                "swap_graph.topology",
                format!("{:?}", self.topology),
                format!("{:?}", graph.topology),
                "topology group layout changed; structural changes require rolling restart instead of swap_graph",
            ));
        }

        if graph.states.len() != self.state_decls.len() {
            return Err(CudaError::verify(
                "swap_graph.states",
                format!("{} states matching resident layout", self.state_decls.len()),
                format!("{} states", graph.states.len()),
                "state layout changed; structural changes require rolling restart instead of swap_graph",
            ));
        }
        for (name, new_decl) in &graph.states {
            match self.state_decls.get(name) {
                None => {
                    return Err(CudaError::verify(
                        format!("swap_graph.states.{name}"),
                        "existing resident state name",
                        name,
                        "new StepGraph declares a state absent from ResidentResources",
                    ));
                }
                Some(old_decl) if old_decl != new_decl => {
                    return Err(CudaError::verify(
                        format!("swap_graph.states.{name}"),
                        format!("{old_decl:?}"),
                        format!("{new_decl:?}"),
                        "state declaration (kind/export/shard) changed; swap_graph cannot remap VMM state pools",
                    ));
                }
                Some(_) => {}
            }
        }

        let new_derive_once_digest = compute_derive_once_digest(graph)?;
        if new_derive_once_digest != self.derive_once_digest {
            return Err(CudaError::verify(
                "swap_graph.derive_once",
                "identical Derive/Once programs, ops, modules, and Source bindings",
                "modified load-time Derive/Once initialization",
                "load-time Derive or Once initialization changed; structural reload required instead of swap_graph",
            ));
        }

        for (name, decl) in &graph.buffers {
            let max_bytes = decl.size_bytes.max_bound(&graph.vars).map_err(|err| {
                CudaError::verify(
                    format!("swap_graph.buffers.{name}.size_bytes"),
                    "evaluatable upper bound",
                    err.clone(),
                    err,
                )
            })?;
            match &decl.kind {
                BufferKind::Weight { bind } => match self.weights.get(name) {
                    None => {
                        return Err(CudaError::verify(
                            format!("swap_graph.weights.{name}"),
                            "existing resident weight buffer",
                            name,
                            "new StepGraph introduces a weight buffer not present in ResidentResources",
                        ));
                    }
                    Some(existing) => {
                        if existing.dtype != decl.dtype
                            || existing.size_bytes != max_bytes
                            || &existing.bind != bind
                            || existing.export != decl.export
                        {
                            return Err(CudaError::verify(
                                format!("swap_graph.weights.{name}"),
                                format!(
                                    "dtype={:?}, size_bytes={}, export={}, bind={:?}",
                                    existing.dtype,
                                    existing.size_bytes,
                                    existing.export,
                                    existing.bind
                                ),
                                format!(
                                    "dtype={:?}, size_bytes={max_bytes}, export={}, bind={bind:?}",
                                    decl.dtype, decl.export
                                ),
                                "weight buffer layout, export flag, or binding changed; swap_graph requires identical resident weight layout",
                            ));
                        }
                    }
                },
                BufferKind::Carry => match self.carry.get(name) {
                    None => {
                        return Err(CudaError::verify(
                            format!("swap_graph.carry.{name}"),
                            "existing resident carry buffer",
                            name,
                            "new StepGraph introduces a carry buffer not present in ResidentResources",
                        ));
                    }
                    Some((_, old_dt, old_bytes, old_export)) => {
                        if *old_dt != decl.dtype
                            || *old_bytes != max_bytes
                            || *old_export != decl.export
                        {
                            return Err(CudaError::verify(
                                format!("swap_graph.carry.{name}"),
                                format!(
                                    "dtype={old_dt:?}, size_bytes={old_bytes}, export={old_export}"
                                ),
                                format!(
                                    "dtype={:?}, size_bytes={max_bytes}, export={}",
                                    decl.dtype, decl.export
                                ),
                                "carry buffer layout or export flag changed; swap_graph requires identical carry layout",
                            ));
                        }
                    }
                },
                _ => {}
            }
        }

        Ok(())
    }

    /// Overwrites bound resident weights in place from `tensors` (for example, `DeviceTensors`
    /// during RL policy updates) without changing any device virtual address or invalidating
    /// captured CUDA Graphs.
    pub fn refresh_weights_in_place(
        &self,
        tensors: &dyn Tensors,
        ranks: &RankAssignment,
    ) -> Result<(), CudaError> {
        if self.has_derive_programs || self.has_weight_dependent_once {
            return Err(CudaError::caller_api(
                "ResidentResources::refresh_weights_in_place",
                "graph without Derive or weight-dependent Once programs (or use Engine::refresh_weights_in_place)",
                "graph declares Derive or weight-dependent Once initialization",
                "refreshing bound weights directly would leave derived or Once-initialized buffers stale; call Engine::refresh_weights_in_place",
            ));
        }
        self.refresh_bound_weights_internal(tensors, ranks)
    }

    pub(crate) fn refresh_bound_weights_internal(
        &self,
        tensors: &dyn Tensors,
        ranks: &RankAssignment,
    ) -> Result<(), CudaError> {
        let effective_ranks = ranks.for_topology(&self.topology)?;
        let mut staging_pool = WeightStagingPool::new(Arc::clone(&self.ctx))?;
        let lane = self
            .transfer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (name, entry) in &self.weights {
            if let Some(ref wb) = entry.bind {
                load_weight_bind_to_device_with_staging(
                    &self.ctx,
                    &lane.stream,
                    &mut staging_pool,
                    name,
                    wb,
                    entry.dtype,
                    &entry.buffer,
                    tensors,
                    &effective_ranks,
                )?;
            }
        }
        Ok(())
    }

    /// Executes `f` inside a scoped monomorphic multi-arena `VeriCache` session bound directly
    /// over this instance's permanent fixed-address VMM paged ([`PAGED_ARENA`]) and per-sequence
    /// ([`PER_SEQ_ARENA`], `reserved_prefix_blocks = 1`) pools.
    pub fn with_cache_session<F, Out>(
        &self,
        cfg: ResidentCacheConfig,
        f: F,
    ) -> Result<Out, CudaError>
    where
        F: FnOnce(&mut ResidentCacheSession<'_>) -> Result<Out, CudaError>,
    {
        if self
            .cache_session_active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(CudaError::caller_api(
                "ResidentResources::with_cache_session",
                "at most one active VeriCache session per ResidentResources",
                "concurrent or re-entrant with_cache_session call",
                "the permanent external VMM state slabs cannot be simultaneously borrowed by two VeriCache sessions",
            ));
        }
        let _session_guard = CacheSessionGuard(&self.cache_session_active);
        self.ctx.bind_current()?;

        let mut arenas = Vec::new();
        let mut uses_gpu = false;
        let dram_blocks = cfg.dram_frames.max(1);

        if let Some(ref paged) = self.paged_pool
            && let VmmStateLayout::Paged {
                frame_size,
                total_pages,
                ..
            } = paged.layout()
        {
            let base_addr = DeviceAddr::new(paged.base_ptr()).ok_or_else(|| {
                CudaError::cuda_driver(
                    "ResidentResources::with_cache_session",
                    "non-null VMM paged base pointer",
                    "0",
                    "paged VMM pool base pointer was null",
                )
            })?;
            let byte_len = frame_size.saturating_mul(*total_pages as usize);
            // SAFETY: `self.paged_pool` owns the permanent fixed-address CUDA VMM mapping at
            // `[base_addr, base_addr + byte_len)` for the entire lifetime of `&self`, which
            // strictly outlives the scoped `VeriCache` session shut down before this method returns.
            let slab = unsafe { ExternalDeviceSlab::from_raw_parts(base_addr, byte_len, None) }
                .map_err(|e| {
                    CudaError::cuda_driver(
                        "ExternalDeviceSlab::from_raw_parts(paged)",
                        "valid external device slab",
                        format!("CudaError({})", e.0),
                        "failed to construct ExternalDeviceSlab over paged VMM pool",
                    )
                })?;
            let nvme = cfg.nvme_dir.as_ref().map(|dir| NvmeTierConfig {
                num_blocks: cfg.nvme_frames.max(1),
                backing: NvmeBacking::TempDir(dir.clone()),
            });
            arenas.push(ArenaConfig {
                id: PAGED_ARENA,
                name: "paged".to_owned(),
                block_size: *frame_size,
                reserved_prefix_blocks: 0,
                gpu: Some(GpuTierConfig {
                    num_blocks: *total_pages,
                    backing: GpuBacking::External(slab),
                    rdma_capable: false,
                }),
                dram: Some(DramTierConfig {
                    num_blocks: dram_blocks,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::CudaRegister,
                    rdma_capable: false,
                }),
                nvme,
            });
            uses_gpu = true;
        }

        if let Some(ref per_seq) = self.per_seq_pool
            && let VmmStateLayout::PerSeq {
                frame_size,
                total_slots,
                ..
            } = per_seq.layout()
        {
            let base_addr = DeviceAddr::new(per_seq.base_ptr()).ok_or_else(|| {
                CudaError::cuda_driver(
                    "ResidentResources::with_cache_session",
                    "non-null VMM per-seq base pointer",
                    "0",
                    "per-seq VMM pool base pointer was null",
                )
            })?;
            let byte_len = frame_size.saturating_mul(*total_slots as usize);
            // SAFETY: `self.per_seq_pool` owns the permanent fixed-address CUDA VMM mapping at
            // `[base_addr, base_addr + byte_len)` for the entire lifetime of `&self`, which
            // strictly outlives the scoped `VeriCache` session shut down before this method returns.
            let slab = unsafe { ExternalDeviceSlab::from_raw_parts(base_addr, byte_len, None) }
                .map_err(|e| {
                    CudaError::cuda_driver(
                        "ExternalDeviceSlab::from_raw_parts(per_seq)",
                        "valid external device slab",
                        format!("CudaError({})", e.0),
                        "failed to construct ExternalDeviceSlab over per-seq VMM pool",
                    )
                })?;
            let nvme = cfg.nvme_dir.as_ref().map(|dir| NvmeTierConfig {
                num_blocks: cfg.nvme_frames.max(1),
                backing: NvmeBacking::TempDir(dir.clone()),
            });
            arenas.push(ArenaConfig {
                id: PER_SEQ_ARENA,
                name: "per_seq".to_owned(),
                block_size: *frame_size,
                reserved_prefix_blocks: 1,
                gpu: Some(GpuTierConfig {
                    num_blocks: *total_slots,
                    backing: GpuBacking::External(slab),
                    rdma_capable: false,
                }),
                dram: Some(DramTierConfig {
                    num_blocks: dram_blocks,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::CudaRegister,
                    rdma_capable: false,
                }),
                nvme,
            });
            uses_gpu = true;
        }

        if arenas.is_empty() {
            let nvme = cfg.nvme_dir.as_ref().map(|dir| NvmeTierConfig {
                num_blocks: cfg.nvme_frames.max(1),
                backing: NvmeBacking::TempDir(dir.clone()),
            });
            arenas.push(ArenaConfig {
                id: PAGED_ARENA,
                name: "dram_only".to_owned(),
                block_size: 4096,
                reserved_prefix_blocks: 0,
                gpu: None,
                dram: Some(DramTierConfig {
                    num_blocks: dram_blocks,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::None,
                    rdma_capable: false,
                }),
                nvme,
            });
        }

        let mut cache_cfg =
            CacheConfig::multi_arena(0, arenas).with_version_quota(cfg.version_quota);
        if uses_gpu {
            cache_cfg = cache_cfg.with_gpu_device(GpuDeviceConfig {
                device_id: self.ctx.device_ordinal() as u32,
                internal_event_ring: 64,
            });
        }
        if cfg.nvme_dir.is_some() {
            cache_cfg = cache_cfg.with_nvme_hub(NvmeHubConfig { queue_depth: 64 });
        }

        let core = VeriCache::open(cache_cfg).map_err(cache_error)?;
        let mut tiering = CascadeTiering::new();
        tiering.demote_gpu_to_dram = uses_gpu;
        tiering.demote_dram_to_nvme = cfg.nvme_dir.is_some();
        let managed = ManagedCache::new(
            core,
            LruEviction::new(),
            tiering,
            ProbeAllPeers,
            DefaultInboundPolicy::default(),
        );
        let mut session = ResidentCacheSession {
            resident: self,
            managed: Some(managed),
        };
        let result = f(&mut session);
        let shutdown_res = session.shutdown();
        match result {
            Ok(val) => {
                shutdown_res?;
                Ok(val)
            }
            Err(err) => Err(err),
        }
    }

    /// Executes a pure-CPU [`CopyPlan`] on the dedicated transfer stream across all matching
    /// resident VMM state pools and synchronizes the transfer stream (including on partial error).
    pub fn apply_copy_plan(&self, plan: &CopyPlan) -> Result<(), CudaError> {
        if plan.is_empty() {
            return Ok(());
        }
        let lane = self
            .transfer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut res = Ok(());
        for fence in &plan.wait_events {
            if let Some(raw_ev) = fence.raw_handle()
                && let Err(err) = lane.stream.wait_raw_event(raw_ev.get())
            {
                res = Err(err);
                break;
            }
        }
        if res.is_ok()
            && let Some(ref paged) = self.paged_pool
        {
            res = paged.enqueue_copy_plan(plan, &lane.stream);
        }
        if res.is_ok()
            && let Some(ref per_seq) = self.per_seq_pool
        {
            res = per_seq.enqueue_copy_plan(plan, &lane.stream);
        }
        if res.is_ok() {
            for pool in self.states.values() {
                if let Err(err) = pool.enqueue_copy_plan(plan, &lane.stream) {
                    res = Err(err);
                    break;
                }
            }
        }
        let sync_res = lane.stream.synchronize();
        res?;
        sync_res
    }

    /// Executes a pure-CPU [`CopyPlan`] asynchronously on the dedicated transfer stream using a
    /// non-blocking bidirectional CUDA event fence against `compute_stream` (zero host stream sync).
    pub(crate) fn apply_copy_plan_async(
        &self,
        plan: &CopyPlan,
        compute_stream: &CudaStream,
    ) -> Result<(), CudaError> {
        if plan.is_empty() {
            return Ok(());
        }
        let lane = self
            .transfer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        lane.pre_copy_event.record(compute_stream)?;
        lane.stream.wait_event(&lane.pre_copy_event)?;
        let res = (|| -> Result<(), CudaError> {
            for fence in &plan.wait_events {
                if let Some(raw_ev) = fence.raw_handle() {
                    lane.stream.wait_raw_event(raw_ev.get())?;
                }
            }
            if let Some(ref paged) = self.paged_pool {
                paged.enqueue_copy_plan(plan, &lane.stream)?;
            }
            if let Some(ref per_seq) = self.per_seq_pool {
                per_seq.enqueue_copy_plan(plan, &lane.stream)?;
            }
            for pool in self.states.values() {
                pool.enqueue_copy_plan(plan, &lane.stream)?;
            }
            lane.post_copy_event.record(&lane.stream)?;
            compute_stream.wait_event(&lane.post_copy_event)?;
            Ok(())
        })();
        if res.is_err() {
            let _ = lane.stream.synchronize();
        }
        res
    }
}

/// Computes a deterministic SHA-256 digest over all load-time `Derive`/`Once` programs, their
/// referenced ops, module content identities (`(sha256, kind, target_sm)` — independent of
/// filesystem path), and all referenced `Source` / `Workspace` / `Carry` / `Weight` declarations.
fn compute_derive_once_digest(graph: &StepGraph) -> Result<[u8; 32], CudaError> {
    let mut source_buffers = BTreeMap::new();
    for (name, decl) in &graph.buffers {
        if matches!(decl.kind, BufferKind::Source { .. }) {
            source_buffers.insert(name, decl);
        }
    }

    let mut init_programs = BTreeMap::new();
    let mut used_op_names = BTreeSet::new();
    let mut used_buf_names = BTreeSet::new();
    for (name, prog) in &graph.programs {
        if matches!(prog.kind, ProgramKind::Derive | ProgramKind::Once) {
            init_programs.insert(name, prog);
            for call in &prog.calls {
                used_op_names.insert(call.op.as_str());
                for arg in call.args.values() {
                    if let CallArg::Buffer { name: bname, .. } = arg {
                        used_buf_names.insert(bname.as_str());
                    }
                }
            }
        }
    }

    let mut used_buffers = BTreeMap::new();
    for bname in used_buf_names {
        if let Some(bdecl) = graph.buffers.get(bname) {
            used_buffers.insert(bname, bdecl);
        }
    }

    let mut used_ops = BTreeMap::new();
    let mut used_mod_names = BTreeSet::new();
    for op_name in used_op_names {
        if let Some(op_decl) = graph.ops.get(op_name) {
            used_ops.insert(op_name, op_decl);
            for launch in &op_decl.implementation.launches {
                if let LaunchTarget::Kernel { module, .. } = &launch.target {
                    used_mod_names.insert(module.as_str());
                }
            }
        }
    }

    let mut used_module_identities = BTreeMap::new();
    for mod_name in used_mod_names {
        if let Some(mod_decl) = graph.modules.get(mod_name) {
            used_module_identities.insert(
                mod_name,
                (&mod_decl.sha256, mod_decl.kind, &mod_decl.target_sm),
            );
        }
    }

    let payload = serde_json::to_vec(&(
        &source_buffers,
        &used_buffers,
        &init_programs,
        &used_ops,
        &used_module_identities,
    ))
    .map_err(|err| {
        CudaError::verify(
            "swap_graph.derive_once",
            "serializable Derive/Once graph subset",
            err.to_string(),
            "failed to serialize load-time Derive/Once subset for compatibility digest",
        )
    })?;
    Ok(Sha256::digest(&payload).into())
}

/// Returns `true` if `graph` declares any `ProgramKind::Once` program that reads a resident
/// `BufferKind::Weight` buffer.
pub(crate) fn program_reads_weight(graph: &StepGraph, prog_name: &str) -> bool {
    let Some(prog) = graph.programs.get(prog_name) else {
        return false;
    };
    for call in &prog.calls {
        let Some(op_decl) = graph.ops.get(&call.op) else {
            continue;
        };
        for param in &op_decl.params {
            if !param.access.is_read() {
                continue;
            }
            if let Some(CallArg::Buffer { name, .. }) = call.args.get(&param.name)
                && matches!(
                    graph.buffers.get(name).map(|b| &b.kind),
                    Some(BufferKind::Weight { .. })
                )
            {
                return true;
            }
        }
    }
    false
}

fn graph_has_weight_dependent_once(graph: &StepGraph) -> bool {
    graph.programs.iter().any(|(name, prog)| {
        matches!(prog.kind, ProgramKind::Once) && program_reads_weight(graph, name)
    })
}
