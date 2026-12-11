//! Sole `VeriCache` GPU bridge in `makos-cuda`: RAII [`CacheSession`] bound directly over
//! [`StatePools`]'s permanent fixed-address VMM slabs.
//!
//! This file is the ONLY source file under `makos/cuda/src/` permitted to construct or mutate
//! `VeriCache` / `ManagedCache` or bridge raw `EventFence::raw_handle` handles.

use std::any::Any;
use std::path::PathBuf;
use std::sync::Arc;

use makos_pool::{
    ArenaId, CopyPlan, ObjectKey, PAGED_ARENA, PER_SEQ_ARENA, PollReport, StreamId, SyncToken,
    TierKind, VeriCache, probe_local as pool_probe_local,
};
use vericache::{
    ArenaConfig, CacheConfig, CascadeTiering, DefaultInboundPolicy, DeviceAddr, DramTierConfig,
    EventFence, EvictionPolicy, ExternalDeviceSlab, ExternalStream, GpuBacking, GpuDeviceConfig,
    GpuTierConfig, HostBacking, HostPinning, InboundPeerPolicy, LruEviction, ManagedCache,
    NvmeBacking, NvmeHubConfig, NvmeTierConfig, PeerLocator, ProbeAllPeers, TieringPolicy,
};

use crate::error::{CudaError, cache_error};
use crate::state_pool::{ComputeStreamRef, StatePools, VmmStateLayout};
use crate::sys::CudaStream;

/// Configuration for opening a [`CacheSession`] backed by a monomorphic multi-arena `VeriCache`
/// over [`StatePools`]'s permanent fixed-address VMM state pools.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheSessionConfig {
    /// Host DRAM frame capacity for the primary paged arena (and fallback for per-seq arena; must be `>= 1`).
    pub dram_frames: u32,
    /// Optional Host DRAM frame capacity override for `PER_SEQ_ARENA` (defaults to `dram_frames`).
    pub per_seq_dram_frames: Option<u32>,
    /// Optional local NVMe directory for `O_DIRECT` spill/promotion.
    pub nvme_dir: Option<PathBuf>,
    /// Local NVMe frame capacity for the primary paged arena (used when `nvme_dir` is `Some`).
    pub nvme_frames: u32,
    /// Optional local NVMe frame capacity override for `PER_SEQ_ARENA` (defaults to `nvme_frames`).
    pub per_seq_nvme_frames: Option<u32>,
    /// Per-session `VeriCache` version quota carved from the process shard allocator.
    pub version_quota: u64,
}

impl CacheSessionConfig {
    /// Default minimal ephemeral session for single-turn, batched, or span-diff execution.
    pub fn ephemeral() -> Self {
        Self {
            dram_frames: 2,
            per_seq_dram_frames: None,
            nvme_dir: None,
            nvme_frames: 0,
            per_seq_nvme_frames: None,
            version_quota: 1 << 24,
        }
    }

    /// Creates a multi-tier session configuration with `dram_frames` Host DRAM frames.
    pub fn new(dram_frames: u32) -> Self {
        Self {
            dram_frames: dram_frames.max(1),
            per_seq_dram_frames: None,
            nvme_dir: None,
            nvme_frames: 0,
            per_seq_nvme_frames: None,
            version_quota: 1 << 24,
        }
    }

    /// Sets an explicit Host DRAM frame capacity for `PER_SEQ_ARENA`.
    pub fn with_per_seq_dram_frames(mut self, frames: u32) -> Self {
        self.per_seq_dram_frames = Some(frames.max(1));
        self
    }

    /// Attaches a local NVMe tier (`nvme_frames` frames under `nvme_dir`).
    pub fn with_nvme(mut self, nvme_dir: impl Into<PathBuf>, nvme_frames: u32) -> Self {
        self.nvme_dir = Some(nvme_dir.into());
        self.nvme_frames = nvme_frames;
        self
    }

    /// Sets an explicit local NVMe frame capacity for `PER_SEQ_ARENA`.
    pub fn with_per_seq_nvme_frames(mut self, frames: u32) -> Self {
        self.per_seq_nvme_frames = Some(frames.max(1));
        self
    }

    /// Overrides the per-session `VeriCache` version quota.
    pub fn with_version_quota(mut self, version_quota: u64) -> Self {
        self.version_quota = version_quota.max(1);
        self
    }
}

/// Outcome of one non-blocking [`CacheSession::try_ensure_capacity`] call on a single `(arena, tier)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapacityOutcome {
    /// Requested free-block count is immediately available.
    Ready,
    /// Tier is currently full; async demotion or retirement must progress before retry.
    TierFull,
}

struct SessionLockGuard {
    state_pools: Arc<StatePools>,
}

impl Drop for SessionLockGuard {
    fn drop(&mut self) {
        self.state_pools.release_cache_session_lock();
    }
}

/// Owned RAII multi-arena `VeriCache` session bound directly over [`StatePools`]'s permanent
/// VMM paged (`PAGED_ARENA`) and per-sequence (`PER_SEQ_ARENA`) pools.
///
/// Field drop order guarantees `managed` tears down all `VeriCache` CUDA handles and external
/// device slabs strictly BEFORE the exclusive session lock and `Arc<StatePools>` VMM mappings are
/// released (even during unwind). Call [`CacheSession::shutdown`] for graceful blocking teardown
/// with explicit error propagation.
pub struct CacheSession<
    E: EvictionPolicy = LruEviction,
    T: TieringPolicy = CascadeTiering,
    L: PeerLocator = ProbeAllPeers,
    I: InboundPeerPolicy = DefaultInboundPolicy,
> {
    // Drop order is critical: `managed` drops strictly BEFORE `lock_guard` (which releases
    // `cache_session_active` and the `Arc<StatePools>` keeping permanent VMM slabs mapped).
    managed: ManagedCache<E, T, L, I>,
    lock_guard: SessionLockGuard,
}

impl CacheSession<LruEviction, CascadeTiering, ProbeAllPeers, DefaultInboundPolicy> {
    /// Opens a multi-arena `VeriCache` session over `state_pools` using default LRU eviction,
    /// cascading tiering, full-peer probing, and default inbound admission policies.
    pub fn open(state_pools: Arc<StatePools>, cfg: CacheSessionConfig) -> Result<Self, CudaError> {
        let uses_gpu = state_pools.paged_pool().is_some() || state_pools.per_seq_pool().is_some();
        let mut tiering = CascadeTiering::new();
        tiering.demote_gpu_to_dram = uses_gpu;
        tiering.demote_dram_to_nvme = cfg.nvme_dir.is_some();
        Self::open_managed(
            state_pools,
            cfg,
            LruEviction::new(),
            tiering,
            ProbeAllPeers,
            DefaultInboundPolicy::default(),
        )
    }
}

impl<E, T, L, I> CacheSession<E, T, L, I>
where
    E: EvictionPolicy,
    T: TieringPolicy,
    L: PeerLocator,
    I: InboundPeerPolicy,
{
    /// Opens a multi-arena `VeriCache` session over `state_pools` with caller-supplied eviction,
    /// tiering, peer-locator, and inbound admission policies.
    pub fn open_managed(
        state_pools: Arc<StatePools>,
        cfg: CacheSessionConfig,
        eviction: E,
        tiering: T,
        peers: L,
        inbound: I,
    ) -> Result<Self, CudaError> {
        state_pools.try_acquire_cache_session_lock()?;
        let lock_guard = SessionLockGuard {
            state_pools: Arc::clone(&state_pools),
        };
        state_pools.context().bind_current()?;

        let mut arenas = Vec::new();
        let mut uses_gpu = false;
        let dram_blocks = cfg.dram_frames.max(1);

        if let Some(paged) = state_pools.paged_pool()
            && let VmmStateLayout::Paged {
                frame_size,
                total_pages,
                ..
            } = paged.layout()
        {
            let base_addr = DeviceAddr::new(paged.base_ptr()).ok_or_else(|| {
                CudaError::cuda_driver(
                    "CacheSession::open_managed",
                    "non-null VMM paged base pointer",
                    "0",
                    "paged VMM pool base pointer was null",
                )
            })?;
            let byte_len = frame_size.saturating_mul(*total_pages as usize);
            let keep_alive: Arc<dyn Any + Send + Sync> =
                Arc::clone(&state_pools) as Arc<dyn Any + Send + Sync>;
            // SAFETY: `state_pools.paged_pool()` owns the permanent fixed-address CUDA VMM mapping
            // at `[base_addr, base_addr + byte_len)` for as long as `keep_alive` (`Arc<StatePools>`)
            // remains alive, which strictly outlives every slab reference inside `VeriCache`.
            let slab = unsafe {
                ExternalDeviceSlab::from_raw_parts(base_addr, byte_len, Some(keep_alive))
            }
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

        if let Some(per_seq) = state_pools.per_seq_pool()
            && let VmmStateLayout::PerSeq {
                frame_size,
                total_slots,
                ..
            } = per_seq.layout()
        {
            let base_addr = DeviceAddr::new(per_seq.base_ptr()).ok_or_else(|| {
                CudaError::cuda_driver(
                    "CacheSession::open_managed",
                    "non-null VMM per-seq base pointer",
                    "0",
                    "per-seq VMM pool base pointer was null",
                )
            })?;
            let byte_len = frame_size.saturating_mul(*total_slots as usize);
            let keep_alive: Arc<dyn Any + Send + Sync> =
                Arc::clone(&state_pools) as Arc<dyn Any + Send + Sync>;
            // SAFETY: `state_pools.per_seq_pool()` owns the permanent fixed-address CUDA VMM
            // mapping at `[base_addr, base_addr + byte_len)` for as long as `keep_alive`
            // (`Arc<StatePools>`) remains alive, strictly outliving all `VeriCache` slab refs.
            let slab = unsafe {
                ExternalDeviceSlab::from_raw_parts(base_addr, byte_len, Some(keep_alive))
            }
            .map_err(|e| {
                CudaError::cuda_driver(
                    "ExternalDeviceSlab::from_raw_parts(per_seq)",
                    "valid external device slab",
                    format!("CudaError({})", e.0),
                    "failed to construct ExternalDeviceSlab over per-seq VMM pool",
                )
            })?;
            let per_seq_dram_blocks = cfg.per_seq_dram_frames.unwrap_or(dram_blocks).max(1);
            let nvme = cfg.nvme_dir.as_ref().map(|dir| NvmeTierConfig {
                num_blocks: cfg.per_seq_nvme_frames.unwrap_or(cfg.nvme_frames).max(1),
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
                    num_blocks: per_seq_dram_blocks,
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
            let device_id =
                u32::try_from(state_pools.context().device_ordinal()).map_err(|_| {
                    CudaError::cuda_driver(
                        "CacheSession::open_managed",
                        "non-negative CUDA device ordinal",
                        state_pools.context().device_ordinal().to_string(),
                        "CUDA device ordinal must be non-negative",
                    )
                })?;
            cache_cfg = cache_cfg.with_gpu_device(GpuDeviceConfig {
                device_id,
                internal_event_ring: 64,
            });
        }
        if cfg.nvme_dir.is_some() {
            cache_cfg = cache_cfg.with_nvme_hub(NvmeHubConfig { queue_depth: 64 });
        }

        let core = VeriCache::open(cache_cfg).map_err(cache_error)?;
        let managed = ManagedCache::new(core, eviction, tiering, peers, inbound);
        Ok(Self {
            managed,
            lock_guard,
        })
    }

    /// Gracefully drains pending `VeriCache` transfers, shuts down the session, and releases the
    /// exclusive session lock on [`StatePools`].
    pub fn shutdown(self) -> Result<(), CudaError> {
        let Self {
            managed,
            lock_guard,
        } = self;
        let res = managed.shutdown().map_err(cache_error);
        drop(lock_guard);
        res
    }

    /// Shared pass-through reference to the underlying [`VeriCache`] for `makos_pool::Pool` queries.
    pub fn cache(&self) -> &VeriCache {
        self.managed.core()
    }

    /// Mutable pass-through reference to the underlying [`VeriCache`] for `makos_pool::Pool`
    /// operations (keeps policy event state coherent via [`ManagedCache::core_mut`]).
    pub fn cache_mut(&mut self) -> &mut VeriCache {
        self.managed.core_mut()
    }

    /// Shared reference to the policy-managed [`ManagedCache`] wrapper.
    pub fn managed(&self) -> &ManagedCache<E, T, L, I> {
        &self.managed
    }

    /// Mutable reference to the policy-managed [`ManagedCache`] wrapper.
    pub fn managed_mut(&mut self) -> &mut ManagedCache<E, T, L, I> {
        &mut self.managed
    }

    /// Advances `VeriCache` hardware completions, policy demotions, and reclamation.
    pub fn poll(&mut self) -> Result<PollReport, CudaError> {
        self.managed.poll().map_err(cache_error)
    }

    /// Attempts a single O(1) non-blocking `ensure_capacity` step for `(arena, tier, needed)`.
    pub fn try_ensure_capacity(
        &mut self,
        arena: ArenaId,
        tier: TierKind,
        needed: usize,
    ) -> Result<CapacityOutcome, CudaError> {
        match self.managed.ensure_capacity(arena, tier, needed) {
            Ok(()) => Ok(CapacityOutcome::Ready),
            Err(vericache::CacheError::TierFull { .. }) => Ok(CapacityOutcome::TierFull),
            Err(err) => Err(cache_error(err)),
        }
    }

    /// Reclaims up to `max_blocks` retired (unlinked and unpinned) blocks on `(arena, tier)`
    /// in a single non-blocking step.
    pub fn reclaim_retired_blocks(
        &mut self,
        arena: ArenaId,
        tier: TierKind,
        max_blocks: usize,
    ) -> Result<usize, CudaError> {
        Ok(self.managed.core_mut().reclaim(arena, tier, max_blocks))
    }

    /// Frame byte size of `arena`, if configured on this session.
    pub fn arena_frame_size(&self, arena: ArenaId) -> Option<usize> {
        let c = self.managed.core();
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

    /// Registers an [`crate::Engine`]'s primary compute lane (`lane 0`) with this session without
    /// exposing raw `CUstream` handles outside `makos-cuda`.
    pub fn register_compute_stream(
        &mut self,
        compute_stream: ComputeStreamRef<'_>,
    ) -> Result<StreamId, CudaError> {
        if !std::ptr::eq(
            compute_stream.state_pools,
            Arc::as_ptr(&self.lock_guard.state_pools),
        ) {
            return Err(CudaError::caller_api(
                "CacheSession::register_compute_stream",
                "ComputeStreamRef sharing this session's StatePools",
                "ComputeStreamRef bound to a different StatePools instance",
                "cannot register a compute stream from an unrelated Engine onto this cache session",
            ));
        }
        let raw_stream = compute_stream.stream.raw_addr();
        let ext = ExternalStream::new(raw_stream).ok_or_else(|| {
            CudaError::cuda_driver(
                "CacheSession::register_compute_stream",
                "non-null CUstream handle",
                "0",
                "primary compute stream handle was null",
            )
        })?;
        self.managed
            .core_mut()
            .register_stream(ext)
            .map_err(cache_error)
    }

    /// Records a compute-lane completion watermark token on `stream` for read-retirement fencing.
    pub fn record_compute_sync(&mut self, stream: StreamId) -> Result<SyncToken, CudaError> {
        self.managed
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
        let cache = self.managed.core_mut();
        for src in &plan.pinned_sources {
            cache.record_read(src, sync);
        }
        Ok(())
    }

    /// Zeroes specified VMM pages and per-sequence slots on the dedicated transfer stream after
    /// enforcing the mandatory safety interlock that EVERY configured GPU arena is 100% free.
    pub fn wipe_vmm_when_gpu_empty(
        &mut self,
        wipe_pages: &[u32],
        wipe_slots: &[u32],
    ) -> Result<(), CudaError> {
        for (arena, label) in [
            (PAGED_ARENA, "PAGED_ARENA"),
            (PER_SEQ_ARENA, "PER_SEQ_ARENA"),
        ] {
            if let Some(stats) = self.managed.core().tier_stats(arena, TierKind::Gpu) {
                let usable = stats
                    .total_blocks
                    .saturating_sub(stats.reserved_prefix_blocks);
                if stats.free_blocks != usable {
                    return Err(CudaError::cuda_driver(
                        "CacheSession::wipe_vmm_when_gpu_empty",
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

        let pools = &self.lock_guard.state_pools;
        if !wipe_pages.is_empty() && pools.paged_pool().is_none() {
            return Err(CudaError::caller_api(
                "CacheSession::wipe_vmm_when_gpu_empty",
                "empty wipe_pages for unpaged StatePools",
                format!("{} page ids", wipe_pages.len()),
                "cannot wipe paged VMM pages when StatePools has no paged pool",
            ));
        }
        if !wipe_slots.is_empty() && pools.per_seq_pool().is_none() {
            return Err(CudaError::caller_api(
                "CacheSession::wipe_vmm_when_gpu_empty",
                "empty wipe_slots for StatePools without PerSeq state",
                format!("{} slot ids", wipe_slots.len()),
                "cannot wipe PerSeq VMM slots when StatePools has no per-seq pool",
            ));
        }

        pools.with_transfer_stream(|stream| {
            if let Some(paged) = pools.paged_pool() {
                for &pid in wipe_pages {
                    paged.zero_page_async(pid, stream)?;
                }
            }
            if let Some(per_seq) = pools.per_seq_pool() {
                for &sid in wipe_slots {
                    per_seq.zero_slot_async(sid, stream)?;
                }
            }
            stream.synchronize()
        })
    }
}

/// Enqueues stream-side waits for every `VeriCache` `EventFence` carried inside a [`CopyPlan`].
pub(crate) fn wait_plan_fences(
    stream: &CudaStream,
    fences: &[EventFence],
) -> Result<(), CudaError> {
    for fence in fences {
        if let Some(raw_ev) = fence.raw_handle() {
            stream.wait_raw_event(raw_ev.get())?;
        }
    }
    Ok(())
}
