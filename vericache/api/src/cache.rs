//! Pure-mechanism, zero-generic, `'static + Send` [`VeriCache`] core and [`ArenaView`].

use std::collections::{BTreeMap, BTreeSet, VecDeque};
#[cfg(feature = "cuda")]
use std::sync::Weak;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[cfg(feature = "rdma")]
use transfer::context::EventSourceToken;
use transfer::context::ShareCap;
#[cfg(feature = "cuda")]
use transfer::cuda::{self, CudaEvent, CudaStream};
use transfer::host::HostContext;
#[cfg(feature = "rdma")]
use transfer::rdma::{
    AccessFlags, CompletionQueue, DeviceContext, ProtectionDomain, RdmaError, UnconnectedQueuePair,
    alloc_window, connect_rc, dealloc_window,
};
#[cfg(feature = "rdma")]
use transfer::transport::Channel;
#[cfg(feature = "cuda")]
use vericache_core::backends::cuda::{CudaArenaInit, CudaBackend};
#[cfg(feature = "rdma")]
use vericache_core::backends::rdma::peer::{FetchGrantOutcome, FetchOutcome, PeerSession};
#[cfg(feature = "rdma")]
use vericache_core::backends::rdma::protocol::VeriCacheAttachment;
#[cfg(feature = "rdma")]
use vericache_core::backends::rdma::pull::PullTarget;
#[cfg(feature = "rdma")]
use vericache_core::backends::rdma::{RdmaBackend, RegisteredSlab};
use vericache_core::backends::{DeviceSlice, NoDevice};
use vericache_core::catalog::Catalog;
#[cfg(feature = "nvme")]
use vericache_core::engine::NvmeArenaSpec;
use vericache_core::engine::{CacheEngine, HostArenaBacking, HostWriteReservation, SealOutcome};
#[cfg(feature = "cuda")]
use vericache_core::engine::{ExternalWritePoll, PendingExternalDeviceWrite};
use vericache_core::frame::{
    FLAG_RESERVED, STATE_DRAINING, STATE_EMPTY, STATE_MUTABLE, STATE_PUBLISHED, STATE_SEALING,
};
use vericache_core::kernel::ReadLeaseHandle;
#[cfg(feature = "cuda")]
use vericache_core::spec::TimelineId;
use vericache_core::spec::{ArenaId, CoreError, FrameId, ObjectKey, Ticket, TierId, VersionId};
#[cfg(any(feature = "cuda", feature = "rdma"))]
use vericache_core::timeline::TimelineKind;
use vstd::prelude::Tracked;

#[cfg(feature = "nvme")]
use crate::config::NvmeBacking;
use crate::config::{
    ArenaConfig, CacheConfig, HostBacking, NodeRuntime, NvmeHubConfig, PeerInfo, PeerLink,
    ShardCaps,
};
#[cfg(feature = "cuda")]
use crate::config::{GpuBacking, GpuDeviceConfig, HostPinning};
#[cfg(feature = "rdma")]
use crate::config::{PeerState, RdmaHubConfig};
use crate::error::{CacheError, Subsystem};
#[cfg(feature = "nvme")]
use crate::handles::SubmitMode;
use crate::handles::{
    BlockCell, BlockCellState, BlockRef, BlockRefInner, CacheCounters, CacheEvent, CopyOutcome,
    EventCursor, EventReadResult, EvictMode, EvictOutcome, FetchSource, FinishMutError, FreeFence,
    FreezeOutcome, HostSlabRegion, InFlightMut, InboundFetch, MutBlock, PollReport, PullHandle,
    PullPoll, ReadinessCell, ResidentEntry, ReturnOp, ReturnQueue, TierStats, TransferOpts,
};
use crate::transport::BoxedPeerTransport;
use crate::types::{
    BlockPresence, BlockState, DeviceAddr, EventFence, EventFenceInner, ExternalStream, HostAddr,
    PeerId, Readiness, SealMode, StreamId, SyncToken, TierKind, TierMask, TransferId,
};

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(feature = "rdma")]
const MAX_FETCH_BATCH: usize = 64;

enum EngineInner {
    Cpu(Box<CacheEngine<BoxedPeerTransport, NoDevice>>),
    #[cfg(feature = "cuda")]
    Cuda(Box<CacheEngine<BoxedPeerTransport, CudaBackend>>),
}

macro_rules! with_engine {
    ($inner:expr, |$eng:ident| $body:expr) => {
        match $inner {
            EngineInner::Cpu($eng) => $body,
            #[cfg(feature = "cuda")]
            EngineInner::Cuda($eng) => $body,
        }
    };
}

macro_rules! with_engine_mut {
    ($inner:expr, |$eng:ident| $body:expr) => {
        match $inner {
            EngineInner::Cpu($eng) => $body,
            #[cfg(feature = "cuda")]
            EngineInner::Cuda($eng) => $body,
        }
    };
}

#[cfg(feature = "rdma")]
struct RdmaHub {
    config: RdmaHubConfig,
    device: DeviceContext,
    pd: ProtectionDomain,
    host_slabs: Vec<RegisteredSlab>,
    gpu_slabs: Vec<RegisteredSlab>,
}

#[allow(dead_code)]
struct ArenaRecord {
    id: ArenaId,
    name: String,
    block_size: usize,
    reserved_prefix_blocks: u32,
    gpu_tier: Option<TierId>,
    gpu_first_frame: u32,
    gpu_num_blocks: u32,
    dram_tier: Option<TierId>,
    dram_first_frame: u32,
    dram_num_blocks: u32,
    nvme_tier: Option<TierId>,
    nvme_first_frame: u32,
    nvme_num_blocks: u32,
    gpu_rdma_capable: bool,
    dram_rdma_capable: bool,
}

impl ArenaRecord {
    fn tier_id(&self, kind: TierKind) -> Option<TierId> {
        match kind {
            TierKind::Gpu => self.gpu_tier,
            TierKind::Dram => self.dram_tier,
            TierKind::Nvme => self.nvme_tier,
        }
    }

    fn tier_range(&self, kind: TierKind) -> Option<(TierId, u32, u32)> {
        match kind {
            TierKind::Gpu => self
                .gpu_tier
                .map(|t| (t, self.gpu_first_frame, self.gpu_num_blocks)),
            TierKind::Dram => self
                .dram_tier
                .map(|t| (t, self.dram_first_frame, self.dram_num_blocks)),
            TierKind::Nvme => self
                .nvme_tier
                .map(|t| (t, self.nvme_first_frame, self.nvme_num_blocks)),
        }
    }
}

#[allow(dead_code)]
struct VirtualStreamState {
    next_seq: u64,
    retired_seq: u64,
    external_raw: usize,
}

#[cfg(feature = "cuda")]
struct CudaStreamRecord {
    stream: CudaStream,
    timeline: TimelineId,
}

#[cfg(feature = "cuda")]
struct PendingCudaSync {
    timeline: TimelineId,
    ticket: Ticket,
    event: CudaEvent,
    fence: Option<Arc<EventFenceInner>>,
}

#[cfg(feature = "cuda")]
struct PendingGpuFreeze {
    pending: PendingExternalDeviceWrite<CudaEvent>,
    arena: ArenaId,
    key: ObjectKey,
    mode: SealMode,
    cold_hint: bool,
    fence: Arc<EventFenceInner>,
    cell: BlockCell,
}

#[allow(dead_code)]
struct PendingHostFreeze {
    reservation: HostWriteReservation,
    arena: ArenaId,
    key: ObjectKey,
    mode: SealMode,
    cold_hint: bool,
    stream_id: StreamId,
    seq: u64,
    cell: BlockCell,
    cancelled: bool,
}

struct ActiveFrameLease {
    handle: ReadLeaseHandle,
    cap: Tracked<ShareCap>,
    arena: ArenaId,
    tier: TierKind,
    key: ObjectKey,
    lease_ids: BTreeSet<u64>,
    cell: BlockCell,
}

struct PendingCopyOp {
    transfer_id: TransferId,
    arena: ArenaId,
    key: ObjectKey,
    dst_tier: TierKind,
    dst_frame: FrameId,
    ticket: Ticket,
    cold_hint: bool,
    cell: BlockCell,
    fence: Option<Arc<EventFenceInner>>,
    #[cfg(feature = "cuda")]
    event: Option<CudaEvent>,
    cancelled: bool,
}

enum TransientKind {
    ImmediateReady,
    #[cfg(feature = "cuda")]
    CudaDevice {
        src_frame: FrameId,
        stream_id: StreamId,
        timeline: TimelineId,
        ticket: Ticket,
        event: CudaEvent,
        fence: Option<Arc<EventFenceInner>>,
    },
    #[cfg(feature = "nvme")]
    NvmeToDram {
        staging_frame: FrameId,
        ticket: Ticket,
        key: Option<ObjectKey>,
        had_preexisting: bool,
    },
    #[cfg(feature = "rdma")]
    RemotePull {
        peer_id: PeerId,
        request_id: u64,
        arena: ArenaId,
        key: ObjectKey,
        dst_tier: TierKind,
        pull_started: bool,
        staging_tier: Option<TierKind>,
        had_preexisting: bool,
        #[cfg(feature = "cuda")]
        stream: Option<StreamId>,
        #[cfg(feature = "cuda")]
        wait_fences: Vec<EventFence>,
    },
}

#[allow(dead_code)]
struct PendingTransientMut {
    transfer_id: TransferId,
    arena: ArenaId,
    tier: TierKind,
    slot_index: u32,
    frame: FrameId,
    device_addr: Option<DeviceAddr>,
    host_addr: Option<HostAddr>,
    byte_len: usize,
    readiness: ReadinessCell,
    freed: bool,
    failed_error: Option<CacheError>,
    kind: TransientKind,
}

#[cfg(feature = "rdma")]
enum PullState {
    AwaitingGrant {
        peer_id: PeerId,
        request_id: u64,
        arena: ArenaId,
        key: ObjectKey,
        dst_tier: TierKind,
        cold_hint: bool,
    },
    InFlight {
        peer_id: PeerId,
        request_id: u64,
        dst_tier: TierKind,
        cold_hint: bool,
    },
    Resolved(PullPoll),
}

struct EventRing {
    cap: usize,
    next_seq: u64,
    entries: VecDeque<(u64, CacheEvent)>,
}

impl EventRing {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            next_seq: 0,
            entries: VecDeque::with_capacity(cap.min(1024)),
        }
    }

    fn push(&mut self, ev: CacheEvent) {
        if self.cap == 0 {
            self.next_seq = self.next_seq.saturating_add(1);
            return;
        }
        if self.entries.len() == self.cap {
            self.entries.pop_front();
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.entries.push_back((seq, ev));
    }

    fn cursor(&self) -> EventCursor {
        EventCursor {
            next_seq: self.next_seq,
        }
    }

    fn read(&self, cursor: &mut EventCursor, out: &mut Vec<CacheEvent>) -> EventReadResult {
        let oldest = self
            .entries
            .front()
            .map(|(s, _)| *s)
            .unwrap_or(self.next_seq);
        if cursor.next_seq < oldest {
            let missed = oldest - cursor.next_seq;
            let count = self.entries.len();
            out.reserve(count);
            for (_, ev) in &self.entries {
                out.push(*ev);
            }
            cursor.next_seq = self.next_seq;
            return EventReadResult::Lagged { missed, count };
        }
        if cursor.next_seq >= self.next_seq {
            return EventReadResult::Ok { count: 0 };
        }
        let start = (cursor.next_seq - oldest) as usize;
        let count = self.entries.len().saturating_sub(start);
        out.reserve(count);
        for (_, ev) in self.entries.iter().skip(start) {
            out.push(*ev);
        }
        cursor.next_seq = self.next_seq;
        EventReadResult::Ok { count }
    }
}

/// Pure-mechanism, `'static + Send` (`!Sync`), zero-generic multi-arena 4-tier verified cache.
///
/// Every allocation, submission, and eviction call is strictly O(1) non-blocking: zero hidden
/// eviction, zero hidden demotion, zero hidden NVMe warm for remote peers, and zero hidden
/// blocking synchronizations.
pub struct VeriCache {
    // Drop order is critical:
    // 1. CUDA streams, events, and pending GPU operations drop first.
    #[cfg(feature = "cuda")]
    pending_gpu_freezes: Vec<PendingGpuFreeze>,
    #[cfg(feature = "cuda")]
    pending_cuda_syncs: VecDeque<PendingCudaSync>,
    #[cfg(feature = "cuda")]
    quarantined_events: Vec<(Weak<EventFenceInner>, CudaEvent)>,
    #[cfg(feature = "cuda")]
    free_cuda_events: Vec<CudaEvent>,
    #[cfg(feature = "cuda")]
    cuda_streams: BTreeMap<StreamId, CudaStreamRecord>,
    #[cfg(feature = "cuda")]
    internal_cuda_stream: Option<StreamId>,
    #[cfg(feature = "cuda")]
    gpu_device: Option<GpuDeviceConfig>,

    // 2. Host/virtual stream & handle tracking.
    cache_id: u64,
    node_id: u64,
    next_stream_id: u32,
    next_lease_id: u64,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    next_fence_id: u64,
    next_transfer_id: u64,
    #[cfg_attr(not(feature = "nvme"), allow(dead_code))]
    nvme_hub: Option<NvmeHubConfig>,
    virtual_streams: BTreeMap<StreamId, VirtualStreamState>,
    external_stream_map: BTreeMap<usize, StreamId>,
    virtual_watermarks: BTreeMap<u32, BTreeMap<StreamId, u64>>,
    pending_virtual_frees: Vec<FrameId>,
    pending_host_freezes: Vec<PendingHostFreeze>,
    pending_copies: Vec<PendingCopyOp>,
    pending_transients: BTreeMap<TransferId, PendingTransientMut>,
    #[cfg(feature = "rdma")]
    pending_pulls: BTreeMap<TransferId, PullState>,
    #[cfg(feature = "rdma")]
    peer_infos: BTreeMap<PeerId, PeerInfo>,
    #[cfg(feature = "rdma")]
    inbound_fetches: VecDeque<InboundFetch>,
    active_frame_leases: BTreeMap<u32, ActiveFrameLease>,
    deferred_pin_leases: BTreeMap<u32, BTreeSet<u64>>,
    lease_id_to_frame: BTreeMap<u64, FrameId>,
    frame_cells: BTreeMap<u32, BlockCell>,
    arenas: BTreeMap<ArenaId, ArenaRecord>,
    return_queue: ReturnQueue,
    event_ring: EventRing,
    counters: CacheCounters,
    caps: ShardCaps,

    // 3. Monomorphic verified CacheEngine (peers are explicitly shut down in `Drop` BEFORE
    //    `rdma_hub` shared MRs and engine host/device slabs drop).
    engine: EngineInner,

    // 4. Shared RDMA PD/DeviceContext drops after `engine` peers & shared MRs are torn down.
    #[cfg(feature = "rdma")]
    rdma_hub: Option<RdmaHub>,
}

impl Drop for VeriCache {
    fn drop(&mut self) {
        self.drain_return_queue();
        let active: Vec<(u32, ActiveFrameLease)> = std::mem::take(&mut self.active_frame_leases)
            .into_iter()
            .collect();
        for (_, lease) in active {
            let instance = self.caps.instance_ref();
            let _ = with_engine_mut!(&mut self.engine, |eng| {
                eng.release_lease(instance, lease.handle, lease.cap, Ticket::NONE)
            });
        }
        self.deferred_pin_leases.clear();
        self.lease_id_to_frame.clear();

        #[cfg(feature = "cuda")]
        {
            self.pending_gpu_freezes.clear();
            self.pending_cuda_syncs.clear();
            for op in self.pending_copies.drain(..) {
                if let Some(ev) = op.event {
                    let _ = ev.destroy();
                }
            }
            for (_, ev) in self.quarantined_events.drain(..) {
                let _ = ev.destroy();
            }
            for ev in self.free_cuda_events.drain(..) {
                let _ = ev.destroy();
            }
            let streams = std::mem::take(&mut self.cuda_streams);
            for (_, rec) in streams {
                let _ = rec.stream.destroy();
            }
        }

        // Deregister all peer sessions and shared MRs BEFORE `self.engine` drops
        // host/device slabs (and any `External*Slab::keep_alive`).
        #[cfg(feature = "rdma")]
        {
            let instance = self.caps.instance_ref();
            let _ = with_engine_mut!(&mut self.engine, |eng| { eng.shutdown_all_peers(instance) });
            if let Some(ref mut hub) = self.rdma_hub {
                hub.host_slabs.clear();
                hub.gpu_slabs.clear();
            }
        }
    }
}

impl VeriCache {
    // -------------------------------------------------------------------------
    // 1. Lifecycle, Arenas & Dynamic Peers
    // -------------------------------------------------------------------------

    /// Open a new `'static + Send` `VeriCache` instance using the process [`NodeRuntime`].
    pub fn open(config: CacheConfig) -> Result<Self, CacheError> {
        let runtime = NodeRuntime::get_or_init(config.node_id)?;
        Self::open_with_runtime(&runtime, config)
    }

    pub(crate) fn open_with_runtime(
        runtime: &NodeRuntime,
        config: CacheConfig,
    ) -> Result<Self, CacheError> {
        if config.arenas.is_empty() {
            return Err(CacheError::InvalidArgument {
                detail: "CacheConfig::arenas must contain at least one arena".to_owned(),
            });
        }
        #[cfg(not(feature = "cuda"))]
        if config.gpu.is_some() || config.arenas.iter().any(|a| a.gpu.is_some()) {
            return Err(CacheError::Unsupported {
                detail:
                    "GPU tier requested, but `vericache` was compiled without the `cuda` feature"
                        .to_owned(),
            });
        }
        #[cfg(not(feature = "nvme"))]
        if config.nvme.is_some() || config.arenas.iter().any(|a| a.nvme.is_some()) {
            return Err(CacheError::Unsupported {
                detail:
                    "NVMe tier requested, but `vericache` was compiled without the `nvme` feature"
                        .to_owned(),
            });
        }
        #[cfg(not(feature = "rdma"))]
        if config.rdma.is_some() {
            return Err(CacheError::Unsupported {
                detail:
                    "RDMA hub requested, but `vericache` was compiled without the `rdma` feature"
                        .to_owned(),
            });
        }

        let quota = if config.version_quota == 0 {
            crate::config::DEFAULT_VERSION_QUOTA
        } else {
            config.version_quota
        };
        let shard = runtime.split_shard(quota)?;
        let mut caps = ShardCaps::from_sources(shard);

        let initial_block_size = config.arenas[0].block_size;
        if initial_block_size == 0 {
            return Err(CacheError::InvalidArgument {
                detail: "arena block_size must be > 0".to_owned(),
            });
        }

        let total_blocks: usize = config
            .arenas
            .iter()
            .map(|a| {
                a.gpu.as_ref().map_or(0, |g| g.num_blocks as usize)
                    + a.dram.as_ref().map_or(0, |d| d.num_blocks as usize)
                    + a.nvme.as_ref().map_or(0, |n| n.num_blocks as usize)
            })
            .sum();
        let max_leases = if config.max_leases == 0 {
            total_blocks.saturating_mul(2).max(256)
        } else {
            config.max_leases
        };
        let catalog_buckets = Catalog::recommended_buckets(total_blocks.max(64));
        let core = caps.make_versioned_core(initial_block_size, max_leases, catalog_buckets)?;
        let host_ctx = HostContext::new(caps.mint_host());

        let use_cuda = config.gpu.is_some();
        let engine = if use_cuda {
            #[cfg(feature = "cuda")]
            {
                let eng = CacheEngine::<BoxedPeerTransport, CudaBackend>::new_empty(core, host_ctx)
                    .map_err(|e| CacheError::from_core(e, "CacheEngine::new_empty(cuda)"))?;
                EngineInner::Cuda(Box::new(eng))
            }
            #[cfg(not(feature = "cuda"))]
            {
                return Err(CacheError::Unsupported {
                    detail: "GPU device config requires the `cuda` feature".to_owned(),
                });
            }
        } else {
            let eng = CacheEngine::<BoxedPeerTransport, NoDevice>::new_empty(core, host_ctx)
                .map_err(|e| CacheError::from_core(e, "CacheEngine::new_empty(cpu)"))?;
            EngineInner::Cpu(Box::new(eng))
        };

        #[cfg(feature = "rdma")]
        let rdma_hub = if let Some(rcfg) = config.rdma {
            Some(init_rdma_hub(&mut caps, rcfg)?)
        } else {
            None
        };

        let cache_id = NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed);
        let mut cache = Self {
            #[cfg(feature = "cuda")]
            pending_gpu_freezes: Vec::new(),
            #[cfg(feature = "cuda")]
            pending_cuda_syncs: VecDeque::new(),
            #[cfg(feature = "cuda")]
            quarantined_events: Vec::new(),
            #[cfg(feature = "cuda")]
            free_cuda_events: Vec::new(),
            #[cfg(feature = "cuda")]
            cuda_streams: BTreeMap::new(),
            #[cfg(feature = "cuda")]
            internal_cuda_stream: None,
            #[cfg(feature = "cuda")]
            gpu_device: config.gpu,
            cache_id,
            node_id: config.node_id,
            next_stream_id: 1,
            next_lease_id: 1,
            next_fence_id: 1,
            next_transfer_id: 1,
            nvme_hub: config.nvme,
            virtual_streams: BTreeMap::new(),
            external_stream_map: BTreeMap::new(),
            virtual_watermarks: BTreeMap::new(),
            pending_virtual_frees: Vec::new(),
            pending_host_freezes: Vec::new(),
            pending_copies: Vec::new(),
            pending_transients: BTreeMap::new(),
            #[cfg(feature = "rdma")]
            pending_pulls: BTreeMap::new(),
            #[cfg(feature = "rdma")]
            peer_infos: BTreeMap::new(),
            #[cfg(feature = "rdma")]
            inbound_fetches: VecDeque::new(),
            active_frame_leases: BTreeMap::new(),
            deferred_pin_leases: BTreeMap::new(),
            lease_id_to_frame: BTreeMap::new(),
            frame_cells: BTreeMap::new(),
            arenas: BTreeMap::new(),
            return_queue: Arc::new(Mutex::new(Vec::new())),
            event_ring: EventRing::new(config.event_ring_cap),
            counters: CacheCounters::default(),
            caps,
            engine,
            #[cfg(feature = "rdma")]
            rdma_hub,
        };

        #[cfg(feature = "cuda")]
        if let Some(gcfg) = config.gpu {
            cache.init_internal_cuda_stream(gcfg)?;
        }

        for arena_cfg in config.arenas {
            cache.add_arena(arena_cfg)?;
        }

        Ok(cache)
    }

    #[cfg(feature = "cuda")]
    fn init_internal_cuda_stream(&mut self, gcfg: GpuDeviceConfig) -> Result<(), CacheError> {
        let stream_src = self.caps.mint_cuda_stream();
        let stream = CudaStream::new(gcfg.device_id, stream_src).map_err(|e| CacheError::Init {
            detail: format!(
                "failed to create internal CUDA stream on device {}: {e:?}",
                gcfg.device_id
            ),
        })?;
        let timeline = with_engine_mut!(&mut self.engine, |eng| {
            eng.register_timeline(TimelineKind::CudaStream {
                device: gcfg.device_id,
            })
        })
        .map_err(|e| CacheError::from_core(e, "register internal CUDA timeline"))?;
        let sid = StreamId(self.next_stream_id);
        self.next_stream_id = self.next_stream_id.saturating_add(1);
        self.cuda_streams
            .insert(sid, CudaStreamRecord { stream, timeline });
        self.internal_cuda_stream = Some(sid);
        Ok(())
    }

    /// Dynamically register a new logical arena sharing this cache's hardware hubs.
    pub fn add_arena(&mut self, config: ArenaConfig) -> Result<ArenaId, CacheError> {
        if self.arenas.contains_key(&config.id) {
            return Err(CacheError::InvalidArgument {
                detail: format!("arena {} is already registered", config.id.0),
            });
        }
        if config.block_size == 0 {
            return Err(CacheError::InvalidArgument {
                detail: format!("arena {} block_size must be > 0", config.id.0),
            });
        }
        if config.gpu.is_none() && config.dram.is_none() && config.nvme.is_none() {
            return Err(CacheError::InvalidArgument {
                detail: format!("arena {} must configure at least one tier", config.id.0),
            });
        }

        // Apply `reserved_prefix_blocks` to GPU when configured, otherwise to DRAM (CPU-only mode).
        let gpu_reserved = if config.gpu.is_some() {
            config.reserved_prefix_blocks
        } else {
            0
        };
        let dram_reserved = if config.gpu.is_none() && config.dram.is_some() {
            config.reserved_prefix_blocks
        } else {
            0
        };

        if let Some(ref g) = config.gpu
            && g.num_blocks <= gpu_reserved
        {
            return Err(CacheError::InvalidArgument {
                detail: format!(
                    "arena {} gpu.num_blocks ({}) must exceed reserved_prefix_blocks ({})",
                    config.id.0, g.num_blocks, gpu_reserved
                ),
            });
        }
        if let Some(ref d) = config.dram
            && d.num_blocks <= dram_reserved
        {
            return Err(CacheError::InvalidArgument {
                detail: format!(
                    "arena {} dram.num_blocks ({}) must exceed reserved_prefix_blocks ({})",
                    config.id.0, d.num_blocks, dram_reserved
                ),
            });
        }

        let mut rec = ArenaRecord {
            id: config.id,
            name: config.name,
            block_size: config.block_size,
            reserved_prefix_blocks: config.reserved_prefix_blocks,
            gpu_tier: None,
            gpu_first_frame: 0,
            gpu_num_blocks: 0,
            dram_tier: None,
            dram_first_frame: 0,
            dram_num_blocks: 0,
            nvme_tier: None,
            nvme_first_frame: 0,
            nvme_num_blocks: 0,
            gpu_rdma_capable: false,
            dram_rdma_capable: false,
        };

        // 1. Attach Host DRAM tier (if configured).
        #[cfg(feature = "cuda")]
        let mut dram_pinning = HostPinning::None;
        if let Some(dram_cfg) = config.dram {
            #[cfg(feature = "cuda")]
            {
                dram_pinning = dram_cfg.pinning;
            }
            let backing = match dram_cfg.backing {
                HostBacking::Owned { alignment } => {
                    let align = if alignment == 0 { 4096 } else { alignment };
                    HostArenaBacking::Owned {
                        num_frames: dram_cfg.num_blocks,
                        align,
                    }
                }
                HostBacking::External(slab) => HostArenaBacking::External {
                    slab,
                    num_frames: dram_cfg.num_blocks,
                },
            };
            let host_src = self.caps.mint_host();
            let (instance, alloc) = self.caps.instance_and_alloc();
            let first_frame = with_engine!(&self.engine, |eng| eng.core().frame_count() as u32);
            let tier = with_engine_mut!(&mut self.engine, |eng| {
                eng.add_host_arena(
                    config.id,
                    config.block_size,
                    dram_reserved,
                    backing,
                    instance,
                    alloc,
                    host_src,
                )
            })
            .map_err(|e| CacheError::from_core(e, "add_host_arena"))?;
            rec.dram_tier = Some(tier);
            rec.dram_first_frame = first_frame;
            rec.dram_num_blocks = dram_cfg.num_blocks;
            rec.dram_rdma_capable = dram_cfg.rdma_capable;
        }

        // 2. Attach GPU VRAM tier (if configured).
        if let Some(gpu_cfg) = config.gpu {
            #[cfg(feature = "cuda")]
            {
                let gdev = self.gpu_device.ok_or_else(|| CacheError::InvalidArgument {
                    detail: format!(
                        "arena {} declares gpu tier without CacheConfig::gpu device config",
                        config.id.0
                    ),
                })?;
                let ring_len = gdev.internal_event_ring.max(8);
                let init = match gpu_cfg.backing {
                    GpuBacking::Owned => CudaArenaInit::Owned {
                        device: gdev.device_id,
                        num_frames: gpu_cfg.num_blocks,
                        event_ring_len: ring_len,
                        rdma_capable: gpu_cfg.rdma_capable,
                    },
                    GpuBacking::External(slab) => CudaArenaInit::External {
                        device: gdev.device_id,
                        slab,
                        num_frames: gpu_cfg.num_blocks,
                        event_ring_len: ring_len,
                        rdma_capable: gpu_cfg.rdma_capable,
                    },
                };
                let stream_src = self.caps.mint_cuda_stream();
                let (instance, alloc) = self.caps.instance_and_alloc();
                let first_frame = with_engine!(&self.engine, |eng| eng.core().frame_count() as u32);
                let tier = match &mut self.engine {
                    EngineInner::Cuda(eng) => eng
                        .add_device_arena(
                            config.id,
                            config.block_size,
                            gpu_reserved,
                            init,
                            instance,
                            alloc,
                            stream_src,
                        )
                        .map_err(|e| CacheError::from_core(e, "add_device_arena"))?,
                    EngineInner::Cpu(_) => {
                        return Err(CacheError::InvalidArgument {
                            detail: "GPU arena requires CacheConfig::gpu device configuration"
                                .to_owned(),
                        });
                    }
                };
                rec.gpu_tier = Some(tier);
                rec.gpu_first_frame = first_frame;
                rec.gpu_num_blocks = gpu_cfg.num_blocks;
                rec.gpu_rdma_capable = gpu_cfg.rdma_capable;

                // Attach pinned host DRAM to this arena's CUDA backend for async H2D/D2H.
                if rec.dram_tier.is_some()
                    && let EngineInner::Cuda(eng) = &mut self.engine
                {
                    match dram_pinning {
                        HostPinning::CudaRegister => {
                            eng.attach_pinned_host_for_arena(config.id).map_err(|e| {
                                CacheError::from_core(e, "attach_pinned_host_for_arena")
                            })?;
                        }
                        HostPinning::ExternalPinned => {
                            eng.attach_external_pinned_host_for_arena(config.id)
                                .map_err(|e| {
                                    CacheError::from_core(
                                        e,
                                        "attach_external_pinned_host_for_arena",
                                    )
                                })?;
                        }
                        HostPinning::None => {}
                    }
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = gpu_cfg;
                return Err(CacheError::Unsupported {
                    detail: "GPU tier requires the `cuda` Cargo feature".to_owned(),
                });
            }
        }

        // 3. Attach Local NVMe tier (if configured).
        if let Some(nvme_cfg) = config.nvme {
            #[cfg(feature = "nvme")]
            {
                if nvme_cfg.num_blocks == 0 {
                    return Err(CacheError::InvalidArgument {
                        detail: format!("arena {} nvme.num_blocks must be > 0", config.id.0),
                    });
                }
                let qd = self.nvme_hub.map(|h| h.queue_depth.max(8)).unwrap_or(64);
                let (path_str, base_offset, create_if_missing, unlink_after_open) =
                    match nvme_cfg.backing {
                        NvmeBacking::TempDir(dir) => {
                            let fname = format!(
                                "vericache-nvme-{}-{}-a{}.slab",
                                std::process::id(),
                                self.cache_id,
                                config.id.0
                            );
                            let full = dir.join(fname);
                            let s = full.to_str().ok_or_else(|| CacheError::InvalidArgument {
                                detail: "non-UTF8 NVMe TempDir path".to_owned(),
                            })?;
                            (s.to_owned(), 0u64, true, Some(full))
                        }
                        NvmeBacking::PathOrBlockDevice {
                            path,
                            create_if_missing,
                            byte_offset,
                        } => {
                            let s = path.to_str().ok_or_else(|| CacheError::InvalidArgument {
                                detail: "non-UTF8 NVMe path".to_owned(),
                            })?;
                            (s.to_owned(), byte_offset, create_if_missing, None)
                        }
                    };
                let spec = NvmeArenaSpec {
                    path: &path_str,
                    base_offset,
                    num_frames: nvme_cfg.num_blocks,
                    ring_entries: qd,
                    create_if_missing,
                };
                let ring_src = self.caps.mint_nvme();
                let (instance, alloc) = self.caps.instance_and_alloc();
                let first_frame = with_engine!(&self.engine, |eng| eng.core().frame_count() as u32);
                let res = with_engine_mut!(&mut self.engine, |eng| {
                    eng.add_nvme_arena(
                        config.id,
                        config.block_size,
                        spec,
                        instance,
                        alloc,
                        ring_src,
                    )
                });
                if let Some(tmp_path) = unlink_after_open {
                    let _ = std::fs::remove_file(tmp_path);
                }
                let tier = res.map_err(|e| CacheError::from_core(e, "add_nvme_arena"))?;
                rec.nvme_tier = Some(tier);
                rec.nvme_first_frame = first_frame;
                rec.nvme_num_blocks = nvme_cfg.num_blocks;
            }
            #[cfg(not(feature = "nvme"))]
            {
                let _ = nvme_cfg;
                return Err(CacheError::Unsupported {
                    detail: "NVMe tier requires the `nvme` Cargo feature".to_owned(),
                });
            }
        }

        // 4. Register shared RDMA MemoryRegions once on the shared ProtectionDomain (if RDMA hub active)
        //    and attach them to every already-connected peer session.
        #[cfg(feature = "rdma")]
        let mut new_host_slab: Option<RegisteredSlab> = None;
        #[cfg(all(feature = "rdma", feature = "cuda"))]
        let mut new_gpu_slab: Option<RegisteredSlab> = None;
        #[cfg(feature = "rdma")]
        if let Some(ref mut hub) = self.rdma_hub {
            let flags = AccessFlags {
                local_write: true,
                mw_bind: true,
            };
            if rec.dram_rdma_capable && rec.dram_tier.is_some() {
                let slab = with_engine!(&self.engine, |eng| {
                    let host = eng
                        .host_for_arena(config.id)
                        .ok_or_else(|| CacheError::Init {
                            detail: "missing host backend after add_host_arena".to_owned(),
                        })?;
                    RegisteredSlab::register_slab(
                        eng.core(),
                        &hub.pd,
                        host.buffer(),
                        host.tier_id(),
                        host.first_frame(),
                        host.num_frames(),
                        flags,
                    )
                    .map_err(|e| CacheError::from_core(e, "register_slab(host)"))
                })?;
                new_host_slab = Some(slab.clone_ref());
                hub.host_slabs.push(slab);
            }
            #[cfg(feature = "cuda")]
            if rec.gpu_rdma_capable
                && rec.gpu_tier.is_some()
                && let EngineInner::Cuda(eng) = &self.engine
            {
                let dev = eng
                    .device_for_arena(config.id)
                    .ok_or_else(|| CacheError::Init {
                        detail: "missing CUDA backend after add_device_arena".to_owned(),
                    })?;
                let slab = RegisteredSlab::register_slab(
                    eng.core(),
                    &hub.pd,
                    dev.gpu_buffer(),
                    dev.gpu_tier_id(),
                    dev.gpu_first_frame(),
                    dev.gpu_num_frames(),
                    flags,
                )
                .map_err(|e| CacheError::from_core(e, "register_slab(gpu)"))?;
                new_gpu_slab = Some(slab.clone_ref());
                hub.gpu_slabs.push(slab);
            }
        }
        #[cfg(feature = "rdma")]
        if let Some(ref slab) = new_host_slab {
            with_engine_mut!(&mut self.engine, |eng| {
                eng.attach_registered_host_slab_to_peers(slab)
            })
            .map_err(|e| CacheError::from_core(e, "attach_registered_host_slab_to_peers"))?;
            for info in self.peer_infos.values_mut() {
                info.supports_host_rdma = true;
            }
        }
        #[cfg(all(feature = "rdma", feature = "cuda"))]
        if let Some(ref slab) = new_gpu_slab {
            with_engine_mut!(&mut self.engine, |eng| {
                eng.attach_registered_gpu_slab_to_peers(slab)
            })
            .map_err(|e| CacheError::from_core(e, "attach_registered_gpu_slab_to_peers"))?;
            for info in self.peer_infos.values_mut() {
                info.supports_gdr = true;
            }
        }

        self.arenas.insert(config.id, rec);
        Ok(config.id)
    }

    /// Connect and attach a remote RDMA peer dynamically at runtime.
    pub fn add_peer(&mut self, link: PeerLink) -> Result<PeerInfo, CacheError> {
        #[cfg(not(feature = "rdma"))]
        {
            let _ = link;
            Err(CacheError::Unsupported {
                detail: "add_peer requires the `rdma` Cargo feature".to_owned(),
            })
        }

        #[cfg(feature = "rdma")]
        {
            if link.peer.0 == self.node_id {
                return Err(CacheError::InvalidArgument {
                    detail: "cannot add self as a remote peer".to_owned(),
                });
            }
            if self.peer_infos.contains_key(&link.peer) {
                return Err(CacheError::InvalidArgument {
                    detail: format!("peer {} is already connected", link.peer.0),
                });
            }
            let hub = self
                .rdma_hub
                .as_ref()
                .ok_or_else(|| CacheError::Unsupported {
                    detail: "add_peer requires CacheConfig::rdma hub configuration".to_owned(),
                })?;

            let cq = CompletionQueue::new(
                &hub.device,
                hub.config.cq_depth as i32,
                self.caps.mint_rdma(),
            )
            .map_err(|e| CacheError::Backend {
                subsystem: Subsystem::Rdma,
                code: e.0,
                detail: format!("CompletionQueue::new failed ({})", e.0),
            })?;

            let peer_idx_hint = self.peer_infos.len() as u32;
            let psn = link
                .psn_hint
                .wrapping_add(((self.node_id as u32) << 8) + peer_idx_hint);
            let reset = UnconnectedQueuePair::new(
                &hub.pd,
                &cq,
                hub.config.qp_depth as u32,
                1,
                hub.config.gid_index,
                psn,
                self.caps.mint_rdma(),
            )
            .map_err(|e| CacheError::Backend {
                subsystem: Subsystem::Rdma,
                code: e.0,
                detail: format!("UnconnectedQueuePair::new failed ({})", e.0),
            })?;

            let instance = self.caps.instance_ref();
            let mut channel: Channel<BoxedPeerTransport, VeriCacheAttachment> =
                Channel::new_with_protocol(
                    BoxedPeerTransport(link.transport),
                    self.node_id,
                    link.peer.0,
                    instance,
                );
            let peer_ep = channel
                .exchange_queue_pair_endpoint(&reset.endpoint(), self.caps.instance_ref())
                .map_err(|_| CacheError::PeerFault {
                    peer: link.peer,
                    detail: "RDMA queue-pair endpoint exchange failed".to_owned(),
                })?;
            let qp =
                connect_rc(reset, peer_ep, link.peer.0).map_err(|e| CacheError::PeerFault {
                    peer: link.peer,
                    detail: format!("connect_rc failed ({})", e.0),
                })?;

            let mut windows = Vec::with_capacity(hub.config.windows_per_peer);
            for _ in 0..hub.config.windows_per_peer {
                windows.push(alloc_window(&hub.pd, self.caps.mint_rdma()).map_err(|e| {
                    CacheError::Backend {
                        subsystem: Subsystem::Rdma,
                        code: e.0,
                        detail: format!("alloc_window failed ({})", e.0),
                    }
                })?);
            }

            let supports_host_rdma = !hub.host_slabs.is_empty();
            let supports_gdr = !hub.gpu_slabs.is_empty();

            with_engine_mut!(&mut self.engine, |eng| {
                let timeline_id = eng
                    .register_timeline(TimelineKind::RdmaQueuePair {
                        peer_node: link.peer.0,
                    })
                    .map_err(|e| CacheError::from_core(e, "register_timeline(rdma)"))?;
                let mut rdma = RdmaBackend::new_with_timeline(
                    eng.core(),
                    timeline_id,
                    link.peer.0,
                    qp,
                    cq,
                    windows,
                )
                .map_err(|(e, _, _, _)| {
                    CacheError::from_core(e, "RdmaBackend::new_with_timeline")
                })?;
                for slab in &hub.host_slabs {
                    rdma.attach_registered_host_slab(eng.core(), slab.clone_ref())
                        .map_err(|e| CacheError::from_core(e, "attach_registered_host_slab"))?;
                }
                for slab in &hub.gpu_slabs {
                    rdma.attach_registered_gpu_slab(eng.core(), slab.clone_ref())
                        .map_err(|e| CacheError::from_core(e, "attach_registered_gpu_slab"))?;
                }
                let session = PeerSession::new(rdma, channel, eng.core());
                eng.add_peer(session)
                    .map_err(|e| CacheError::from_core(e, "CacheEngine::add_peer"))
            })?;

            let info = PeerInfo {
                peer: link.peer,
                supports_gdr,
                supports_host_rdma,
                state: PeerState::Connected,
            };
            self.peer_infos.insert(link.peer, info);
            self.event_ring.push(CacheEvent::PeerStateChanged {
                peer: link.peer,
                state: PeerState::Connected,
            });
            Ok(info)
        }
    }

    /// Detach a remote peer (`force = false` refuses if active remote leases remain).
    pub fn remove_peer(&mut self, peer: PeerId, force: bool) -> Result<(), CacheError> {
        #[cfg(not(feature = "rdma"))]
        {
            let _ = (peer, force);
            Err(CacheError::Unsupported {
                detail: "remove_peer requires the `rdma` Cargo feature".to_owned(),
            })
        }

        #[cfg(feature = "rdma")]
        {
            let Some(peer_idx) = with_engine!(&self.engine, |eng| eng.find_peer_index(peer.0))
            else {
                return Err(CacheError::InvalidArgument {
                    detail: format!("peer {} not found", peer.0),
                });
            };
            let active_leases = with_engine!(&self.engine, |eng| eng
                .peer_active_lease_count(peer_idx))
            .unwrap_or(0);
            if active_leases > 0 && !force {
                return Err(CacheError::Busy {
                    detail: format!(
                        "peer {} still holds {active_leases} active remote leases",
                        peer.0
                    ),
                });
            }
            if active_leases > 0 && force {
                let mut tokens = Vec::new();
                let instance = self.caps.instance_ref();
                let _ = with_engine_mut!(&mut self.engine, |eng| {
                    eng.enter_peer_qp_error(peer_idx)
                });
                let _ = with_engine_mut!(&mut self.engine, |eng| {
                    eng.pump_all_peers_nonblocking(false, &mut tokens, instance)
                });
            }
            with_engine_mut!(&mut self.engine, |eng| eng.remove_peer(peer_idx))
                .map_err(|e| CacheError::from_core(e, "CacheEngine::remove_peer"))?;
            self.peer_infos.remove(&peer);
            self.inbound_fetches.retain(|f| f.peer != peer);
            self.event_ring.push(CacheEvent::PeerStateChanged {
                peer,
                state: PeerState::Faulted,
            });
            Ok(())
        }
    }

    /// Snapshot of currently attached peers and their capabilities.
    pub fn peers(&self) -> Vec<PeerInfo> {
        #[cfg(feature = "rdma")]
        {
            self.peer_infos.values().copied().collect()
        }
        #[cfg(not(feature = "rdma"))]
        {
            Vec::new()
        }
    }

    /// Graceful blocking teardown: drains pending transfers/peers, deregisters MRs, and destroys
    /// streams/events before dropping any external slab keep-alives.
    pub fn shutdown(mut self) -> Result<(), CacheError> {
        let _ = self.poll();
        #[cfg(feature = "cuda")]
        if let EngineInner::Cuda(ref mut eng) = self.engine {
            let instance = self.caps.instance_ref();
            let _ = eng.synchronize_cuda(instance);
        }
        let _ = self.poll();
        // `Drop` performs ordered cleanup of leases, CUDA events/streams, RDMA peers/MRs, and engine.
        drop(self);
        Ok(())
    }

    // -------------------------------------------------------------------------
    // 2. Streams, EventFences & Observed Reclamation Watermarks
    // -------------------------------------------------------------------------

    /// Register an externally owned CUDA stream (or virtual ordered stream in CPU-only mode).
    pub fn register_stream(&mut self, stream: ExternalStream) -> Result<StreamId, CacheError> {
        let raw = stream.get();
        if let Some(&existing) = self.external_stream_map.get(&raw) {
            return Ok(existing);
        }

        #[cfg(feature = "cuda")]
        if let Some(gdev) = self.gpu_device {
            let stream_src = self.caps.mint_cuda_stream();
            let cuda_stream =
                CudaStream::adopt_raw(gdev.device_id, raw, stream_src).map_err(|e| {
                    CacheError::Backend {
                        subsystem: Subsystem::Cuda,
                        code: e.0,
                        detail: format!("adopt external CUDA stream 0x{raw:x} failed ({})", e.0),
                    }
                })?;
            let timeline = with_engine_mut!(&mut self.engine, |eng| {
                eng.register_timeline(TimelineKind::CudaStream {
                    device: gdev.device_id,
                })
            })
            .map_err(|e| CacheError::from_core(e, "register_timeline(external_stream)"))?;
            let sid = StreamId(self.next_stream_id);
            self.next_stream_id = self.next_stream_id.saturating_add(1);
            self.cuda_streams.insert(
                sid,
                CudaStreamRecord {
                    stream: cuda_stream,
                    timeline,
                },
            );
            self.external_stream_map.insert(raw, sid);
            return Ok(sid);
        }

        // Pure-CPU virtual stream.
        let sid = StreamId(self.next_stream_id);
        self.next_stream_id = self.next_stream_id.saturating_add(1);
        self.virtual_streams.insert(
            sid,
            VirtualStreamState {
                next_seq: 0,
                retired_seq: 0,
                external_raw: raw,
            },
        );
        self.external_stream_map.insert(raw, sid);
        Ok(sid)
    }

    /// Record a monotonic ordering watermark on `stream` (Observed Reclamation).
    pub fn record_sync(&mut self, stream: StreamId) -> Result<SyncToken, CacheError> {
        #[cfg(feature = "cuda")]
        if self.cuda_streams.contains_key(&stream) {
            let (ticket, _fence) = self.record_cuda_stream_fence_inner(stream, false)?;
            return Ok(SyncToken {
                stream,
                sequence: ticket.seq(),
            });
        }

        let Some(vs) = self.virtual_streams.get_mut(&stream) else {
            return Err(CacheError::InvalidArgument {
                detail: format!("unregistered StreamId({})", stream.0),
            });
        };
        vs.next_seq = vs.next_seq.saturating_add(1);
        Ok(SyncToken {
            stream,
            sequence: vs.next_seq,
        })
    }

    /// Record a GPU stream event fence on `stream` (returns `Ok(None)` in CPU-only virtual mode).
    pub fn record_fence(&mut self, stream: StreamId) -> Result<Option<EventFence>, CacheError> {
        #[cfg(feature = "cuda")]
        if self.cuda_streams.contains_key(&stream) {
            let (_ticket, fence) = self.record_cuda_stream_fence_inner(stream, true)?;
            return Ok(fence);
        }

        if self.virtual_streams.contains_key(&stream) {
            let _ = self.record_sync(stream)?;
            return Ok(None);
        }

        Err(CacheError::InvalidArgument {
            detail: format!("unregistered StreamId({})", stream.0),
        })
    }

    /// Returns `true` once `sync` has been observed complete by `poll()`.
    pub fn is_sync_retired(&self, sync: SyncToken) -> bool {
        if sync.is_none() {
            return true;
        }
        #[cfg(feature = "cuda")]
        if let Some(rec) = self.cuda_streams.get(&sync.stream) {
            let ticket = Ticket::pack(rec.timeline, sync.sequence);
            return with_engine!(&self.engine, |eng| eng.core().is_ticket_retired(ticket));
        }
        if let Some(vs) = self.virtual_streams.get(&sync.stream) {
            return sync.sequence <= vs.retired_seq;
        }
        false
    }

    /// Attach a read watermark to a pinned [`BlockRef`] so it cannot be reused before `sync` retires.
    pub fn record_read(&mut self, block: &BlockRef, sync: SyncToken) {
        if block.0.cache_id != self.cache_id || sync.is_none() {
            return;
        }
        self.record_frame_ticket(block.0.frame, sync);
    }

    /// Attach an access watermark to a writable [`MutBlock`] (enforced by Observed Reclamation).
    pub fn record_mut_access(&mut self, block: &MutBlock, sync: SyncToken) {
        if block.cache_id != self.cache_id || sync.is_none() {
            return;
        }
        self.record_frame_ticket(block.frame, sync);
    }

    /// Attach an access watermark to an [`InFlightMut`] (e.g. consumer kernel reading it).
    pub fn record_in_flight_access(&mut self, block: &InFlightMut, sync: SyncToken) {
        if block.cache_id != self.cache_id || sync.is_none() {
            return;
        }
        self.record_frame_ticket(block.frame, sync);
    }

    fn record_frame_ticket(&mut self, frame: FrameId, sync: SyncToken) {
        #[cfg(feature = "cuda")]
        if let Some(rec) = self.cuda_streams.get(&sync.stream) {
            let ticket = Ticket::pack(rec.timeline, sync.sequence);
            let _ = with_engine_mut!(&mut self.engine, |eng| {
                eng.record_read_ticket(frame, ticket)
            });
            return;
        }
        if self.virtual_streams.contains_key(&sync.stream) {
            let entry = self
                .virtual_watermarks
                .entry(frame.0)
                .or_default()
                .entry(sync.stream)
                .or_insert(0);
            if sync.sequence > *entry {
                *entry = sync.sequence;
            }
        }
    }

    fn resolve_free_fence_ticket(
        &mut self,
        frame: FrameId,
        fence: FreeFence,
    ) -> Result<Ticket, CacheError> {
        match fence {
            FreeFence::None => Ok(Ticket::NONE),
            FreeFence::OnStream(stream_id) => {
                let sync = self.record_sync(stream_id)?;
                self.resolve_free_fence_ticket(frame, FreeFence::AfterSync(sync))
            }
            FreeFence::AfterSync(sync) => {
                if sync.is_none() {
                    return Ok(Ticket::NONE);
                }
                #[cfg(feature = "cuda")]
                if let Some(rec) = self.cuda_streams.get(&sync.stream) {
                    return Ok(Ticket::pack(rec.timeline, sync.sequence));
                }
                if self.virtual_streams.contains_key(&sync.stream) {
                    self.record_frame_ticket(frame, sync);
                    return Ok(Ticket::NONE);
                }
                Err(CacheError::InvalidArgument {
                    detail: format!("unregistered StreamId({}) in FreeFence", sync.stream.0),
                })
            }
        }
    }

    fn has_unretired_virtual_watermarks(&self, frame: FrameId) -> bool {
        let Some(marks) = self.virtual_watermarks.get(&frame.0) else {
            return false;
        };
        for (&sid, &seq) in marks {
            if let Some(vs) = self.virtual_streams.get(&sid)
                && seq > vs.retired_seq
            {
                return true;
            }
        }
        false
    }

    #[cfg(feature = "cuda")]
    fn pop_or_create_cuda_event(&mut self) -> Result<CudaEvent, CacheError> {
        if let Some(ev) = self.free_cuda_events.pop() {
            return Ok(ev);
        }
        let gdev = self.gpu_device.ok_or_else(|| CacheError::Unsupported {
            detail: "CUDA event requested without GPU device".to_owned(),
        })?;
        CudaEvent::new(
            gdev.device_id,
            self.caps.node_ghost(),
            self.caps.instance_ref(),
        )
        .map_err(|e| CacheError::Backend {
            subsystem: Subsystem::Cuda,
            code: e.0,
            detail: format!("CudaEvent::new failed ({})", e.0),
        })
    }

    #[cfg(feature = "cuda")]
    fn record_cuda_stream_fence_inner(
        &mut self,
        stream_id: StreamId,
        make_fence: bool,
    ) -> Result<(Ticket, Option<EventFence>), CacheError> {
        let mut event = self.pop_or_create_cuda_event()?;
        let Some(mut rec) = self.cuda_streams.remove(&stream_id) else {
            self.free_cuda_events.push(event);
            return Err(CacheError::InvalidArgument {
                detail: format!("unregistered CUDA StreamId({})", stream_id.0),
            });
        };
        let instance = self.caps.instance_ref();
        let res = match &mut self.engine {
            EngineInner::Cuda(eng) => {
                eng.record_caller_stream_fence(&mut rec.stream, rec.timeline, &mut event, instance)
            }
            EngineInner::Cpu(_) => Err(CoreError::UnsupportedTier),
        };
        let timeline = rec.timeline;
        self.cuda_streams.insert(stream_id, rec);
        let ticket = match res {
            Ok(t) => t,
            Err(e) => {
                self.free_cuda_events.push(event);
                return Err(CacheError::from_core(e, "record_caller_stream_fence"));
            }
        };
        let fence_arc = if make_fence {
            let fid = self.next_fence_id;
            self.next_fence_id = self.next_fence_id.saturating_add(1);
            let raw = std::num::NonZeroUsize::new(event.raw_handle());
            Some(EventFence::new(self.cache_id, fid, raw).0)
        } else {
            None
        };
        let out_fence = fence_arc
            .as_ref()
            .map(|a| EventFence::from_inner(Arc::clone(a)));
        self.pending_cuda_syncs.push_back(PendingCudaSync {
            timeline,
            ticket,
            event,
            fence: fence_arc,
        });
        Ok((ticket, out_fence))
    }

    #[cfg(feature = "cuda")]
    fn lookup_event_for_fence<'a>(
        pending_cuda_syncs: &'a VecDeque<PendingCudaSync>,
        pending_gpu_freezes: &'a [PendingGpuFreeze],
        pending_copies: &'a [PendingCopyOp],
        pending_transients: &'a BTreeMap<TransferId, PendingTransientMut>,
        quarantined_events: &'a [(Weak<EventFenceInner>, CudaEvent)],
        fid: u64,
    ) -> Option<&'a CudaEvent> {
        pending_cuda_syncs
            .iter()
            .find(|s| s.fence.as_ref().is_some_and(|f| f.fence_id == fid))
            .map(|s| &s.event)
            .or_else(|| {
                pending_gpu_freezes
                    .iter()
                    .find(|p| p.fence.fence_id == fid)
                    .map(|p| p.pending.event())
            })
            .or_else(|| {
                pending_copies
                    .iter()
                    .find(|p| p.fence.as_ref().is_some_and(|f| f.fence_id == fid))
                    .and_then(|p| p.event.as_ref())
            })
            .or_else(|| {
                pending_transients.values().find_map(|t| match &t.kind {
                    TransientKind::CudaDevice {
                        event,
                        fence: Some(f),
                        ..
                    } if f.fence_id == fid => Some(event),
                    _ => None,
                })
            })
            .or_else(|| {
                quarantined_events
                    .iter()
                    .find(|(w, _)| w.upgrade().is_some_and(|f| f.fence_id == fid))
                    .map(|(_, e)| e)
            })
    }

    #[cfg(feature = "cuda")]
    fn stream_wait_fences(
        &mut self,
        stream_id: StreamId,
        fences: &[EventFence],
    ) -> Result<(), CacheError> {
        if fences.is_empty() {
            return Ok(());
        }
        for fence in fences {
            if fence.cache_id() != self.cache_id {
                return Err(CacheError::InvalidArgument {
                    detail: "EventFence belongs to a different VeriCache instance".to_owned(),
                });
            }
        }
        let Some(mut rec) = self.cuda_streams.remove(&stream_id) else {
            return Err(CacheError::InvalidArgument {
                detail: format!("unregistered CUDA StreamId({})", stream_id.0),
            });
        };
        let mut wait_err: Option<CacheError> = None;
        for fence in fences {
            if fence.is_completed() {
                continue;
            }
            let fid = fence.fence_id();
            let ev_opt = Self::lookup_event_for_fence(
                &self.pending_cuda_syncs,
                &self.pending_gpu_freezes,
                &self.pending_copies,
                &self.pending_transients,
                &self.quarantined_events,
                fid,
            );
            if let Some(ev) = ev_opt
                && let Err(e) = cuda::stream_wait_event(&mut rec.stream, ev)
            {
                wait_err = Some(CacheError::Backend {
                    subsystem: Subsystem::Cuda,
                    code: e.0,
                    detail: format!("stream_wait_event failed ({})", e.0),
                });
                break;
            }
        }
        self.cuda_streams.insert(stream_id, rec);
        if let Some(err) = wait_err {
            return Err(err);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn arena_stream_wait_fences(
        &mut self,
        arena: ArenaId,
        fences: &[EventFence],
    ) -> Result<(), CacheError> {
        if fences.is_empty() {
            return Ok(());
        }
        for fence in fences {
            if fence.cache_id() != self.cache_id {
                return Err(CacheError::InvalidArgument {
                    detail: "EventFence belongs to a different VeriCache instance".to_owned(),
                });
            }
        }
        let EngineInner::Cuda(eng) = &mut self.engine else {
            return Ok(());
        };
        for fence in fences {
            if fence.is_completed() {
                continue;
            }
            let fid = fence.fence_id();
            if let Some(ev) = Self::lookup_event_for_fence(
                &self.pending_cuda_syncs,
                &self.pending_gpu_freezes,
                &self.pending_copies,
                &self.pending_transients,
                &self.quarantined_events,
                fid,
            ) {
                eng.wait_event_on_arena_stream(arena, ev)
                    .map_err(|e| CacheError::from_core(e, "wait_event_on_arena_stream"))?;
            }
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // 3. Anonymous Writable Blocks (`MutBlock`)
    // -------------------------------------------------------------------------

    /// Allocate an anonymous `STATE_MUTABLE` block in `(arena, tier)`.
    ///
    /// Strictly O(1) non-blocking; returns `Err(CacheError::TierFull { .. })` when empty.
    pub fn alloc_mut(&mut self, arena: ArenaId, tier: TierKind) -> Result<MutBlock, CacheError> {
        self.drain_return_queue();
        if !self.arenas.contains_key(&arena) {
            return Err(CacheError::InvalidArgument {
                detail: format!("unknown ArenaId({})", arena.0),
            });
        }
        let alloc_res = match tier {
            TierKind::Dram => with_engine_mut!(&mut self.engine, |eng| eng.alloc_mut_host(arena)),
            TierKind::Gpu => with_engine_mut!(&mut self.engine, |eng| eng.alloc_mut_gpu(arena)),
            TierKind::Nvme => {
                return Err(CacheError::InvalidArgument {
                    detail: "NVMe tier does not support direct MutBlock allocation".to_owned(),
                });
            }
        };
        let m = match alloc_res {
            Ok(m) => m,
            Err(CoreError::CapacityExhausted) => {
                self.counters.alloc_mut_tier_full =
                    self.counters.alloc_mut_tier_full.saturating_add(1);
                return Err(self.make_tier_full(arena, tier));
            }
            Err(e) => return Err(CacheError::from_core(e, "alloc_mut")),
        };
        self.counters.alloc_mut_ok = self.counters.alloc_mut_ok.saturating_add(1);
        self.virtual_watermarks.remove(&m.frame.0);
        self.frame_cells.remove(&m.frame.0);
        let (device_addr, host_addr) = match tier {
            TierKind::Gpu => (DeviceAddr::new(m.addr as u64), None),
            TierKind::Dram => (None, HostAddr::new(m.addr)),
            TierKind::Nvme => (None, None),
        };
        Ok(MutBlock {
            cache_id: self.cache_id,
            arena: m.arena,
            tier,
            slot_index: m.slot_index,
            frame: m.frame,
            device_addr,
            host_addr,
            byte_len: m.frame_size,
            drop_fence: None,
            armed: true,
            return_queue: Arc::clone(&self.return_queue),
        })
    }

    /// Release an anonymous [`MutBlock`] behind `fence` (Observed Reclamation).
    pub fn free_mut(&mut self, mut block: MutBlock, fence: FreeFence) -> Result<(), CacheError> {
        if block.cache_id != self.cache_id {
            block.disarm();
            return Err(CacheError::InvalidArgument {
                detail: "MutBlock belongs to a different VeriCache instance".to_owned(),
            });
        }
        let frame = block.frame;
        block.disarm();
        let ticket = self.resolve_free_fence_ticket(frame, fence)?;
        if self.has_unretired_virtual_watermarks(frame) {
            // Defer reclaim until `poll()` retires virtual stream watermarks without
            // burning a VersionId or inflating `blocks_aborted`.
            self.pending_virtual_frees.push(frame);
            return Ok(());
        }
        with_engine_mut!(&mut self.engine, |eng| eng.free_mut(frame, ticket))
            .map(|_| ())
            .map_err(|e| CacheError::from_core(e, "free_mut"))
    }

    /// Immediately release an [`InFlightMut`] behind BOTH its in-flight transfer AND `fence`.
    pub fn free_in_flight(
        &mut self,
        mut in_flight: InFlightMut,
        fence: FreeFence,
    ) -> Result<(), CacheError> {
        if in_flight.cache_id != self.cache_id {
            in_flight.disarm();
            return Err(CacheError::InvalidArgument {
                detail: "InFlightMut belongs to a different VeriCache instance".to_owned(),
            });
        }
        let tid = in_flight.transfer_id;
        let frame = in_flight.frame;
        in_flight.disarm();
        let ticket = self.resolve_free_fence_ticket(frame, fence)?;

        #[cfg_attr(
            not(any(feature = "cuda", feature = "nvme", feature = "rdma")),
            allow(unused_mut)
        )]
        let Some(mut entry) = self.pending_transients.remove(&tid) else {
            // Transfer already completed or cleaned up; free the underlying mutable frame.
            let _ = with_engine_mut!(&mut self.engine, |eng| eng.free_mut(frame, ticket));
            return Ok(());
        };

        match entry.kind {
            TransientKind::ImmediateReady => {
                let _ = with_engine_mut!(&mut self.engine, |eng| eng.free_mut(frame, ticket));
                Ok(())
            }
            #[cfg(feature = "cuda")]
            TransientKind::CudaDevice { .. } => {
                // Parked-token SEALING: `abort_sealing` transitions SEALING -> DRAINING
                // immediately while retaining BOTH the DMA write ticket and caller `fence` ticket.
                let _ =
                    with_engine_mut!(&mut self.engine, |eng| { eng.abort_sealing(frame, ticket) });
                entry.freed = true;
                self.pending_transients.insert(tid, entry);
                Ok(())
            }
            #[cfg(feature = "nvme")]
            TransientKind::NvmeToDram { .. } => {
                entry.freed = true;
                let _ = with_engine_mut!(&mut self.engine, |eng| eng.free_mut(frame, ticket));
                self.pending_transients.insert(tid, entry);
                Ok(())
            }
            #[cfg(feature = "rdma")]
            TransientKind::RemotePull { .. } => {
                entry.freed = true;
                let _ = with_engine_mut!(&mut self.engine, |eng| eng.free_mut(frame, ticket));
                self.pending_transients.insert(tid, entry);
                Ok(())
            }
        }
    }

    /// Verified host write into a `TierKind::Dram` [`MutBlock`].
    pub fn write_mut_host(&mut self, block: &mut MutBlock, src: &[u8]) -> Result<(), CacheError> {
        if block.cache_id != self.cache_id {
            return Err(CacheError::InvalidArgument {
                detail: "MutBlock belongs to a different VeriCache instance".to_owned(),
            });
        }
        if block.tier != TierKind::Dram {
            return Err(CacheError::InvalidArgument {
                detail: "write_mut_host is only valid for TierKind::Dram blocks".to_owned(),
            });
        }
        if src.len() != block.byte_len {
            return Err(CacheError::InvalidArgument {
                detail: format!(
                    "write_mut_host length mismatch: expected {}, got {}",
                    block.byte_len,
                    src.len()
                ),
            });
        }
        let instance = self.caps.instance_ref();
        with_engine_mut!(&mut self.engine, |eng| {
            eng.write_mut_host(instance, block.frame, src)
        })
        .map_err(|e| CacheError::from_core(e, "write_mut_host"))
    }

    /// Verified host read from a `TierKind::Dram` [`MutBlock`].
    pub fn read_mut_host(&mut self, block: &MutBlock, dst: &mut [u8]) -> Result<(), CacheError> {
        if block.cache_id != self.cache_id {
            return Err(CacheError::InvalidArgument {
                detail: "MutBlock belongs to a different VeriCache instance".to_owned(),
            });
        }
        if block.tier != TierKind::Dram {
            return Err(CacheError::InvalidArgument {
                detail: "read_mut_host is only valid for TierKind::Dram blocks".to_owned(),
            });
        }
        if dst.len() != block.byte_len {
            return Err(CacheError::InvalidArgument {
                detail: format!(
                    "read_mut_host length mismatch: expected {}, got {}",
                    block.byte_len,
                    dst.len()
                ),
            });
        }
        let instance = self.caps.instance_ref();
        with_engine_mut!(&mut self.engine, |eng| {
            eng.read_mut_host(instance, block.frame, dst)
        })
        .map_err(|e| CacheError::from_core(e, "read_mut_host"))
    }

    // -------------------------------------------------------------------------
    // 4. Freeze / Publish (`MutBlock` -> `BlockRef`)
    // -------------------------------------------------------------------------

    /// Asynchronously freeze a `Gpu` or `Dram` [`MutBlock`] written on `stream` under `final_key`.
    pub fn freeze_async(
        &mut self,
        mut block: MutBlock,
        final_key: ObjectKey,
        stream: StreamId,
        mode: SealMode,
    ) -> Result<FreezeOutcome, (CacheError, MutBlock)> {
        if block.cache_id != self.cache_id {
            return Err((
                CacheError::InvalidArgument {
                    detail: "MutBlock belongs to a different VeriCache instance".to_owned(),
                },
                block,
            ));
        }

        // First-writer-wins fast-path deduplication before parking if already Published/Sealing.
        if mode == SealMode::InsertIfAbsent
            && let Some(canonical) = self.try_pin_existing(block.arena, final_key, block.tier)
        {
            let frame = block.frame;
            block.disarm();
            if let Ok(ticket) = self.resolve_free_fence_ticket(frame, FreeFence::OnStream(stream)) {
                let _ = with_engine_mut!(&mut self.engine, |eng| eng.free_mut(frame, ticket));
            }
            self.counters.freeze_deduplicated = self.counters.freeze_deduplicated.saturating_add(1);
            return Ok(FreezeOutcome {
                block: canonical,
                deduplicated: true,
            });
        }

        match block.tier {
            TierKind::Gpu => {
                #[cfg(feature = "cuda")]
                {
                    let event = match self.pop_or_create_cuda_event() {
                        Ok(ev) => ev,
                        Err(e) => return Err((e, block)),
                    };
                    let Some(mut rec) = self.cuda_streams.remove(&stream) else {
                        self.free_cuda_events.push(event);
                        return Err((
                            CacheError::InvalidArgument {
                                detail: format!("unregistered CUDA StreamId({})", stream.0),
                            },
                            block,
                        ));
                    };
                    let instance = self.caps.instance_ref();
                    let park_res = match &mut self.engine {
                        EngineInner::Cuda(eng) => eng.park_mut_gpu_write(
                            block.frame,
                            final_key,
                            &mut rec.stream,
                            rec.timeline,
                            event,
                            true,
                            instance,
                        ),
                        EngineInner::Cpu(_) => Err((CoreError::UnsupportedTier, event)),
                    };
                    self.cuda_streams.insert(stream, rec);
                    let pending = match park_res {
                        Ok(p) => p,
                        Err((e, ev)) => {
                            self.free_cuda_events.push(ev);
                            return Err((CacheError::from_core(e, "park_mut_gpu_write"), block));
                        }
                    };
                    let fid = self.next_fence_id;
                    self.next_fence_id = self.next_fence_id.saturating_add(1);
                    let raw = std::num::NonZeroUsize::new(pending.event_raw_handle());
                    let fence = EventFence::new(self.cache_id, fid, raw);
                    let cell = Arc::new(Mutex::new(BlockCellState {
                        state: BlockState::Sealing,
                        version: Some(pending.version()),
                        readiness: Readiness::GpuInFlight(fence.clone()),
                    }));
                    self.frame_cells.insert(block.frame.0, Arc::clone(&cell));
                    let frame = block.frame;
                    let arena = block.arena;
                    let slot_index = block.slot_index;
                    let device_addr = block.device_addr;
                    let byte_len = block.byte_len;
                    block.disarm();
                    self.pending_gpu_freezes.push(PendingGpuFreeze {
                        pending,
                        arena,
                        key: final_key,
                        mode,
                        cold_hint: false,
                        fence: Arc::clone(&fence.0),
                        cell: Arc::clone(&cell),
                    });
                    let bref = match self.make_sealing_or_pinned_ref(
                        frame,
                        arena,
                        TierKind::Gpu,
                        final_key,
                        byte_len,
                        cell,
                    ) {
                        Ok(b) => b,
                        Err(e) => {
                            if let Some(last) = self.pending_gpu_freezes.last_mut()
                                && last.pending.frame() == frame
                            {
                                last.pending.cancel_to_abort();
                            }
                            return Err((
                                e,
                                MutBlock {
                                    cache_id: self.cache_id,
                                    arena,
                                    tier: TierKind::Gpu,
                                    slot_index,
                                    frame,
                                    device_addr,
                                    host_addr: None,
                                    byte_len,
                                    drop_fence: None,
                                    armed: false,
                                    return_queue: Arc::clone(&self.return_queue),
                                },
                            ));
                        }
                    };
                    Ok(FreezeOutcome {
                        block: bref,
                        deduplicated: false,
                    })
                }
                #[cfg(not(feature = "cuda"))]
                {
                    Err((
                        CacheError::Unsupported {
                            detail: "GPU freeze_async requires the `cuda` feature".to_owned(),
                        },
                        block,
                    ))
                }
            }
            TierKind::Dram => {
                // On virtual streams, keep in Sealing until `poll()`; if CUDA stream, promote immediately.
                let virtual_seq = self.virtual_streams.get_mut(&stream).map(|vs| {
                    vs.next_seq = vs.next_seq.saturating_add(1);
                    vs.next_seq
                });
                if let Some(seq) = virtual_seq {
                    let res = with_engine_mut!(&mut self.engine, |eng| {
                        eng.promote_mut_to_host_write(block.frame, final_key)
                    });
                    let reservation = match res {
                        Ok(r) => r,
                        Err(e) => {
                            return Err((
                                CacheError::from_core(e, "promote_mut_to_host_write"),
                                block,
                            ));
                        }
                    };
                    let version = reservation.version();
                    let cell = Arc::new(Mutex::new(BlockCellState {
                        state: BlockState::Sealing,
                        version: Some(version),
                        readiness: Readiness::Ready,
                    }));
                    self.frame_cells.insert(block.frame.0, Arc::clone(&cell));
                    let frame = block.frame;
                    let arena = block.arena;
                    let slot_index = block.slot_index;
                    let host_addr = block.host_addr;
                    let byte_len = block.byte_len;
                    block.disarm();
                    let lease_id = self.next_lease_id;
                    self.next_lease_id = self.next_lease_id.saturating_add(1);
                    self.pending_host_freezes.push(PendingHostFreeze {
                        reservation,
                        arena,
                        key: final_key,
                        mode,
                        cold_hint: false,
                        stream_id: stream,
                        seq,
                        cell: Arc::clone(&cell),
                        cancelled: false,
                    });
                    // Virtual-stream Sealing BlockRef pins logically until commit on `poll()`.
                    self.deferred_pin_leases
                        .entry(frame.0)
                        .or_default()
                        .insert(lease_id);
                    self.lease_id_to_frame.insert(lease_id, frame);
                    let bref = BlockRef(Arc::new(BlockRefInner {
                        cache_id: self.cache_id,
                        arena,
                        tier: TierKind::Dram,
                        key: final_key,
                        slot_index,
                        frame,
                        device_addr: None,
                        host_addr,
                        byte_len,
                        lease_id,
                        cell,
                        return_queue: Arc::clone(&self.return_queue),
                    }));
                    Ok(FreezeOutcome {
                        block: bref,
                        deduplicated: false,
                    })
                } else {
                    self.freeze_sync(block, final_key, mode)
                }
            }
            TierKind::Nvme => Err((
                CacheError::InvalidArgument {
                    detail: "NVMe tier does not support MutBlock freeze".to_owned(),
                },
                block,
            )),
        }
    }

    /// Synchronously publish a host-written `Dram` (or already host-synced `Gpu`) [`MutBlock`].
    pub fn freeze_sync(
        &mut self,
        mut block: MutBlock,
        final_key: ObjectKey,
        mode: SealMode,
    ) -> Result<FreezeOutcome, (CacheError, MutBlock)> {
        if block.cache_id != self.cache_id {
            return Err((
                CacheError::InvalidArgument {
                    detail: "MutBlock belongs to a different VeriCache instance".to_owned(),
                },
                block,
            ));
        }

        if mode == SealMode::InsertIfAbsent
            && let Some(canonical) = self.try_pin_existing(block.arena, final_key, block.tier)
        {
            let frame = block.frame;
            block.disarm();
            let _ = with_engine_mut!(&mut self.engine, |eng| {
                eng.free_mut(frame, Ticket::NONE)
            });
            self.counters.freeze_deduplicated = self.counters.freeze_deduplicated.saturating_add(1);
            return Ok(FreezeOutcome {
                block: canonical,
                deduplicated: true,
            });
        }

        match block.tier {
            TierKind::Dram => {
                let reservation = match with_engine_mut!(&mut self.engine, |eng| {
                    eng.promote_mut_to_host_write(block.frame, final_key)
                }) {
                    Ok(r) => r,
                    Err(e) => {
                        return Err((CacheError::from_core(e, "promote_mut_to_host_write"), block));
                    }
                };
                let arena = block.arena;
                let frame = block.frame;
                let slot_index = block.slot_index;
                let host_addr = block.host_addr;
                let byte_len = block.byte_len;
                block.disarm();

                let instance = self.caps.instance_ref();
                let outcome = match with_engine_mut!(&mut self.engine, |eng| {
                    eng.commit_host_write_with_mode(instance, reservation, mode)
                }) {
                    Ok(o) => o,
                    Err(e) => {
                        return Err((
                            CacheError::from_core(e, "commit_host_write_with_mode"),
                            MutBlock {
                                cache_id: self.cache_id,
                                arena,
                                tier: TierKind::Dram,
                                slot_index,
                                frame,
                                device_addr: None,
                                host_addr,
                                byte_len,
                                drop_fence: None,
                                armed: false,
                                return_queue: Arc::clone(&self.return_queue),
                            },
                        ));
                    }
                };

                match outcome {
                    SealOutcome::Published { version, .. } => {
                        self.counters.freeze_published =
                            self.counters.freeze_published.saturating_add(1);
                        self.event_ring.push(CacheEvent::Published {
                            arena,
                            tier: TierKind::Dram,
                            key: final_key,
                            version,
                            cold_hint: false,
                        });
                        let cell = Arc::new(Mutex::new(BlockCellState {
                            state: BlockState::Published,
                            version: Some(version),
                            readiness: Readiness::Ready,
                        }));
                        self.frame_cells.insert(frame.0, Arc::clone(&cell));
                        let bref = self
                            .pin_frame_internal(
                                frame,
                                arena,
                                TierKind::Dram,
                                final_key,
                                slot_index,
                                None,
                                host_addr,
                                byte_len,
                                cell,
                            )
                            .map_err(|e| {
                                (
                                    e,
                                    MutBlock {
                                        cache_id: self.cache_id,
                                        arena,
                                        tier: TierKind::Dram,
                                        slot_index,
                                        frame,
                                        device_addr: None,
                                        host_addr,
                                        byte_len,
                                        drop_fence: None,
                                        armed: false,
                                        return_queue: Arc::clone(&self.return_queue),
                                    },
                                )
                            })?;
                        Ok(FreezeOutcome {
                            block: bref,
                            deduplicated: false,
                        })
                    }
                    SealOutcome::Duplicate { existing_frame } => {
                        let _ =
                            with_engine_mut!(&mut self.engine, |eng| eng.reclaim_all_draining());
                        self.counters.freeze_deduplicated =
                            self.counters.freeze_deduplicated.saturating_add(1);
                        let bref = self
                            .pin_existing_frame(arena, TierKind::Dram, final_key, existing_frame)
                            .map_err(|e| {
                                (
                                    e,
                                    MutBlock {
                                        cache_id: self.cache_id,
                                        arena,
                                        tier: TierKind::Dram,
                                        slot_index,
                                        frame,
                                        device_addr: None,
                                        host_addr,
                                        byte_len,
                                        drop_fence: None,
                                        armed: false,
                                        return_queue: Arc::clone(&self.return_queue),
                                    },
                                )
                            })?;
                        Ok(FreezeOutcome {
                            block: bref,
                            deduplicated: true,
                        })
                    }
                }
            }
            TierKind::Gpu => {
                #[cfg(feature = "cuda")]
                {
                    let Some(sid) = self.internal_cuda_stream else {
                        return Err((
                            CacheError::Unsupported {
                                detail: "GPU freeze_sync requires CUDA device configuration"
                                    .to_owned(),
                            },
                            block,
                        ));
                    };
                    let outcome = self.freeze_async(block, final_key, sid, mode)?;
                    // Wait for the empty synchronization event on internal stream to publish.
                    for _ in 0..1_000_000 {
                        if outcome.block.is_published() {
                            break;
                        }
                        let _ = self.poll();
                        std::thread::yield_now();
                    }
                    Ok(outcome)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    Err((
                        CacheError::Unsupported {
                            detail: "GPU freeze_sync requires the `cuda` feature".to_owned(),
                        },
                        block,
                    ))
                }
            }
            TierKind::Nvme => Err((
                CacheError::InvalidArgument {
                    detail: "NVMe tier does not support MutBlock freeze".to_owned(),
                },
                block,
            )),
        }
    }

    /// O(1) non-blocking shorthand for `alloc_mut(arena, Dram)` + `write_mut_host` + `freeze_sync`.
    pub fn put_host(
        &mut self,
        arena: ArenaId,
        key: ObjectKey,
        data: &[u8],
        mode: SealMode,
    ) -> Result<FreezeOutcome, CacheError> {
        if mode == SealMode::InsertIfAbsent
            && let Some(canonical) = self.try_pin_existing(arena, key, TierKind::Dram)
        {
            self.counters.freeze_deduplicated = self.counters.freeze_deduplicated.saturating_add(1);
            return Ok(FreezeOutcome {
                block: canonical,
                deduplicated: true,
            });
        }
        let mut block = self.alloc_mut(arena, TierKind::Dram)?;
        if let Err(err) = self.write_mut_host(&mut block, data) {
            let _ = self.free_mut(block, FreeFence::None);
            return Err(err);
        }
        match self.freeze_sync(block, key, mode) {
            Ok(out) => Ok(out),
            Err((err, blk)) => {
                let _ = self.free_mut(blk, FreeFence::None);
                Err(err)
            }
        }
    }

    // -------------------------------------------------------------------------
    // 5. O(1) Local Metadata Probe, Zero-Copy Pinning & Host Reads
    // -------------------------------------------------------------------------

    /// O(1) residency snapshot across local tiers of `arena`.
    pub fn locate(&self, arena: ArenaId, key: ObjectKey) -> BlockPresence {
        let probe = with_engine!(&self.engine, |eng| eng.probe(arena, key));
        let map_state = |opt: Option<(FrameId, u8, VersionId)>| -> Option<BlockState> {
            match opt {
                Some((_, s, _)) if s == STATE_PUBLISHED => Some(BlockState::Published),
                Some((_, s, _)) if s == STATE_SEALING => Some(BlockState::Sealing),
                _ => None,
            }
        };
        let mut gpu = map_state(probe.gpu);
        let mut dram = map_state(probe.dram);
        let mut nvme = map_state(probe.nvme);

        // Also surface parked Sealing writes and in-flight copies not yet linked into Catalog.
        #[cfg(feature = "cuda")]
        if gpu.is_none()
            && self
                .pending_gpu_freezes
                .iter()
                .any(|p| p.arena == arena && p.key == key && p.pending.will_publish())
        {
            gpu = Some(BlockState::Sealing);
        }
        if dram.is_none()
            && self
                .pending_host_freezes
                .iter()
                .any(|p| !p.cancelled && p.arena == arena && p.key == key)
        {
            dram = Some(BlockState::Sealing);
        }
        if gpu.is_none()
            && self.pending_copies.iter().any(|p| {
                !p.cancelled && p.arena == arena && p.key == key && p.dst_tier == TierKind::Gpu
            })
        {
            gpu = Some(BlockState::Sealing);
        }
        if dram.is_none()
            && self.pending_copies.iter().any(|p| {
                !p.cancelled && p.arena == arena && p.key == key && p.dst_tier == TierKind::Dram
            })
        {
            dram = Some(BlockState::Sealing);
        }
        if nvme.is_none()
            && self.pending_copies.iter().any(|p| {
                !p.cancelled && p.arena == arena && p.key == key && p.dst_tier == TierKind::Nvme
            })
        {
            nvme = Some(BlockState::Sealing);
        }

        BlockPresence {
            gpu,
            dram,
            nvme,
            version: probe.published_version,
        }
    }

    /// Batched local metadata probe appending one [`BlockPresence`] per key.
    pub fn locate_batch(&self, arena: ArenaId, keys: &[ObjectKey], out: &mut Vec<BlockPresence>) {
        out.reserve(keys.len());
        for &key in keys {
            out.push(self.locate(arena, key));
        }
    }

    /// Compact [`TierMask`] of `Published` local tiers for `(arena, key)`.
    pub fn resident_tiers(&self, arena: ArenaId, key: ObjectKey) -> TierMask {
        self.locate(arena, key).published_mask()
    }

    /// Pin an existing `Published` or parked-token `Sealing` replica on `(arena, tier)`.
    pub fn pin(
        &mut self,
        arena: ArenaId,
        key: ObjectKey,
        tier: TierKind,
    ) -> Result<Option<BlockRef>, CacheError> {
        self.drain_return_queue();
        if !self.arenas.contains_key(&arena) {
            return Err(CacheError::InvalidArgument {
                detail: format!("unknown ArenaId({})", arena.0),
            });
        }
        if let Some(bref) = self.try_pin_existing(arena, key, tier) {
            match tier {
                TierKind::Gpu => {
                    self.counters.pin_hits_gpu = self.counters.pin_hits_gpu.saturating_add(1)
                }
                TierKind::Dram => {
                    self.counters.pin_hits_dram = self.counters.pin_hits_dram.saturating_add(1)
                }
                TierKind::Nvme => {
                    self.counters.pin_hits_nvme = self.counters.pin_hits_nvme.saturating_add(1)
                }
            }
            self.event_ring.push(CacheEvent::Hit { arena, tier, key });
            return Ok(Some(bref));
        }
        self.counters.pin_misses = self.counters.pin_misses.saturating_add(1);
        Ok(None)
    }

    /// Pin the hottest available local replica (`Gpu` -> `Dram` -> `Nvme`).
    pub fn pin_hottest(
        &mut self,
        arena: ArenaId,
        key: ObjectKey,
    ) -> Result<Option<BlockRef>, CacheError> {
        for tier in TierKind::ALL {
            if let Some(bref) = self.pin(arena, key, tier)? {
                return Ok(Some(bref));
            }
        }
        Ok(None)
    }

    /// Verified host read from a pinned `TierKind::Dram` [`BlockRef`].
    pub fn read_host(&mut self, block: &BlockRef, dst: &mut [u8]) -> Result<(), CacheError> {
        if block.0.cache_id != self.cache_id {
            return Err(CacheError::InvalidArgument {
                detail: "BlockRef belongs to a different VeriCache instance".to_owned(),
            });
        }
        if block.0.tier != TierKind::Dram {
            return Err(CacheError::InvalidArgument {
                detail: "read_host is only valid for TierKind::Dram blocks".to_owned(),
            });
        }
        if dst.len() != block.0.byte_len {
            return Err(CacheError::InvalidArgument {
                detail: format!(
                    "read_host length mismatch: expected {}, got {}",
                    block.0.byte_len,
                    dst.len()
                ),
            });
        }
        if block.state() != BlockState::Published {
            return Err(CacheError::Busy {
                detail: "BlockRef is not yet Published".to_owned(),
            });
        }
        let (instance, shares) = self.caps.instance_and_shares();
        with_engine_mut!(&mut self.engine, |eng| {
            eng.read_host_frame(instance, shares, block.0.frame, dst)
        })
        .map(|_| ())
        .map_err(|e| CacheError::from_core(e, "read_host_frame"))
    }

    // -------------------------------------------------------------------------
    // 6. Imperative 1-Hop Async Data Movement (Cached & Transient)
    // -------------------------------------------------------------------------

    /// 1-hop cached cross-tier copy (`Dram <-> Gpu` via CUDA DMA; `Dram <-> Nvme` via `io_uring`).
    pub fn copy_to_tier_async(
        &mut self,
        arena: ArenaId,
        key: ObjectKey,
        src_tier: TierKind,
        dst_tier: TierKind,
        opts: &TransferOpts,
    ) -> Result<CopyOutcome, CacheError> {
        self.drain_return_queue();
        if src_tier == dst_tier {
            return Err(CacheError::InvalidArgument {
                detail: "copy_to_tier_async requires distinct src_tier and dst_tier".to_owned(),
            });
        }
        let Some(arena_rec) = self.arenas.get(&arena) else {
            return Err(CacheError::InvalidArgument {
                detail: format!("unknown ArenaId({})", arena.0),
            });
        };
        let Some(src_tid) = arena_rec.tier_id(src_tier) else {
            return Err(CacheError::Unsupported {
                detail: format!("tier {src_tier:?} not configured on arena {}", arena.0),
            });
        };
        let Some(dst_tid) = arena_rec.tier_id(dst_tier) else {
            return Err(CacheError::Unsupported {
                detail: format!("tier {dst_tier:?} not configured on arena {}", arena.0),
            });
        };
        let block_size = arena_rec.block_size;

        // Deduplicate if `dst_tier` already holds a Published or Sealing replica.
        if let Some(existing) = self.try_pin_existing(arena, key, dst_tier) {
            return Ok(CopyOutcome {
                block: existing,
                deduplicated: true,
            });
        }

        let Some((src_frame, version)) =
            with_engine!(&self.engine, |eng| eng.lookup_tier(key, src_tid))
        else {
            return Err(CacheError::NotFound { arena, key });
        };

        let tid = TransferId(self.next_transfer_id);
        self.next_transfer_id = self.next_transfer_id.saturating_add(1);

        match (src_tier, dst_tier) {
            (TierKind::Dram, TierKind::Gpu) | (TierKind::Gpu, TierKind::Dram) => {
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (src_frame, version, dst_tid, block_size, opts, tid);
                    Err(CacheError::Unsupported {
                        detail: "Dram <-> Gpu copy requires the `cuda` feature".to_owned(),
                    })
                }
                #[cfg(feature = "cuda")]
                {
                    let wait_fences: Vec<EventFence> = opts.wait_fences().cloned().collect();
                    self.arena_stream_wait_fences(arena, &wait_fences)?;
                    let copy_event = if dst_tier == TierKind::Gpu {
                        Some(self.pop_or_create_cuda_event()?)
                    } else {
                        None
                    };
                    let (instance, shares) = self.caps.instance_and_shares();
                    let copy_res = match &mut self.engine {
                        EngineInner::Cuda(eng) => {
                            eng.copy_hop_device(instance, shares, src_frame, dst_tid)
                        }
                        EngineInner::Cpu(_) => Err(CoreError::UnsupportedTier),
                    };
                    let (dst_frame, ticket, _sync_point) = match copy_res {
                        Ok(tuple) => tuple,
                        Err(e) => {
                            if let Some(ev) = copy_event {
                                self.free_cuda_events.push(ev);
                            }
                            return Err(match e {
                                CoreError::CapacityExhausted => {
                                    self.make_tier_full(arena, dst_tier)
                                }
                                CoreError::UnsupportedTier => CacheError::Unsupported {
                                    detail: "Dram <-> Gpu copy requires GPU device config"
                                        .to_owned(),
                                },
                                other => CacheError::from_core(other, "copy_hop_device"),
                            });
                        }
                    };
                    self.counters.copies_issued = self.counters.copies_issued.saturating_add(1);
                    let (readiness, fence_arc, owned_event) = if let Some(mut ev) = copy_event {
                        let recorded = match &self.engine {
                            EngineInner::Cuda(eng) => {
                                eng.device_for_arena(arena).is_some_and(|dev| {
                                    cuda::event_record(&mut ev, dev.stream()).is_ok()
                                })
                            }
                            EngineInner::Cpu(_) => false,
                        };
                        if recorded {
                            let fid = self.next_fence_id;
                            self.next_fence_id = self.next_fence_id.saturating_add(1);
                            let raw = std::num::NonZeroUsize::new(ev.raw_handle());
                            let fence = EventFence::new(self.cache_id, fid, raw);
                            (
                                Readiness::GpuInFlight(fence.clone()),
                                Some(fence.0),
                                Some(ev),
                            )
                        } else {
                            self.free_cuda_events.push(ev);
                            (Readiness::HostPolled(tid), None, None)
                        }
                    } else {
                        (Readiness::HostPolled(tid), None, None)
                    };
                    let cell = Arc::new(Mutex::new(BlockCellState {
                        state: BlockState::Sealing,
                        version: Some(version),
                        readiness,
                    }));
                    self.frame_cells.insert(dst_frame.0, Arc::clone(&cell));
                    self.pending_copies.push(PendingCopyOp {
                        transfer_id: tid,
                        arena,
                        key,
                        dst_tier,
                        dst_frame,
                        ticket,
                        cold_hint: opts.cold_hint,
                        cell: Arc::clone(&cell),
                        fence: fence_arc,
                        event: owned_event,
                        cancelled: false,
                    });
                    let bref = self.make_sealing_or_pinned_ref(
                        dst_frame, arena, dst_tier, key, block_size, cell,
                    )?;
                    Ok(CopyOutcome {
                        block: bref,
                        deduplicated: false,
                    })
                }
            }
            (TierKind::Dram, TierKind::Nvme) | (TierKind::Nvme, TierKind::Dram) => {
                #[cfg(not(feature = "nvme"))]
                {
                    let _ = (src_frame, version, dst_tid, block_size, opts, tid);
                    Err(CacheError::Unsupported {
                        detail: "Dram <-> Nvme copy requires the `nvme` feature".to_owned(),
                    })
                }
                #[cfg(feature = "nvme")]
                {
                    let (instance, shares) = self.caps.instance_and_shares();
                    let (dst_frame, ticket) = with_engine_mut!(&mut self.engine, |eng| {
                        if src_tier == TierKind::Dram {
                            eng.stage_dram_to_nvme(instance, shares, src_frame)
                        } else {
                            eng.stage_nvme_to_dram(instance, shares, src_frame)
                        }
                    })
                    .map_err(|e| match e {
                        CoreError::CapacityExhausted => self.make_tier_full(arena, dst_tier),
                        other => CacheError::from_core(other, "stage_nvme_copy"),
                    })?;

                    if opts.submit == SubmitMode::Immediate {
                        let _ = with_engine_mut!(&mut self.engine, |eng| eng.submit_staged_nvme())
                            .map_err(|e| CacheError::from_core(e, "submit_staged_nvme"))?;
                    }
                    self.counters.copies_issued = self.counters.copies_issued.saturating_add(1);
                    let cell = Arc::new(Mutex::new(BlockCellState {
                        state: BlockState::Sealing,
                        version: Some(version),
                        readiness: Readiness::HostPolled(tid),
                    }));
                    self.frame_cells.insert(dst_frame.0, Arc::clone(&cell));
                    self.pending_copies.push(PendingCopyOp {
                        transfer_id: tid,
                        arena,
                        key,
                        dst_tier,
                        dst_frame,
                        ticket,
                        cold_hint: opts.cold_hint,
                        cell: Arc::clone(&cell),
                        fence: None,
                        #[cfg(feature = "cuda")]
                        event: None,
                        cancelled: false,
                    });
                    let bref = self.make_sealing_or_pinned_ref(
                        dst_frame, arena, dst_tier, key, block_size, cell,
                    )?;
                    Ok(CopyOutcome {
                        block: bref,
                        deduplicated: false,
                    })
                }
            }
            _ => Err(CacheError::InvalidArgument {
                detail: format!(
                    "unsupported 1-hop tier pair {src_tier:?} -> {dst_tier:?} (use StagePipeline for 2-hop Nvme <-> Gpu)"
                ),
            }),
        }
    }

    /// 1-hop transient read directly into an anonymous [`MutBlock`] without touching `Catalog`.
    pub fn fetch_into_async(
        &mut self,
        source: FetchSource<'_>,
        #[cfg_attr(not(feature = "rdma"), allow(unused_mut))] mut dst: MutBlock,
        opts: &TransferOpts,
    ) -> Result<InFlightMut, (CacheError, MutBlock)> {
        self.drain_return_queue();
        if dst.cache_id != self.cache_id {
            return Err((
                CacheError::InvalidArgument {
                    detail: "destination MutBlock belongs to a different VeriCache instance"
                        .to_owned(),
                },
                dst,
            ));
        }

        let tid = TransferId(self.next_transfer_id);
        self.next_transfer_id = self.next_transfer_id.saturating_add(1);

        match source {
            FetchSource::Local { arena, key, tier } => {
                if arena != dst.arena {
                    return Err((
                        CacheError::InvalidArgument {
                            detail: format!(
                                "cross-arena fetch_into_async forbidden (src arena {}, dst arena {})",
                                arena.0, dst.arena.0
                            ),
                        },
                        dst,
                    ));
                }
                let Some(src_tid) = self.arenas.get(&arena).and_then(|a| a.tier_id(tier)) else {
                    return Err((
                        CacheError::Unsupported {
                            detail: format!("tier {tier:?} not configured on arena {}", arena.0),
                        },
                        dst,
                    ));
                };
                let found_src: Option<(FrameId, Option<EventFence>)> = if let Some((f, _)) =
                    with_engine!(&self.engine, |eng| eng.lookup_tier(key, src_tid))
                {
                    Some((f, None))
                } else {
                    #[cfg(feature = "cuda")]
                    let gpu_sealing = if tier == TierKind::Gpu {
                        self.pending_gpu_freezes
                            .iter()
                            .find(|p| p.arena == arena && p.key == key && p.pending.will_publish())
                            .map(|p| {
                                (
                                    p.pending.frame(),
                                    Some(EventFence::from_inner(Arc::clone(&p.fence))),
                                )
                            })
                    } else {
                        None
                    };
                    #[cfg(not(feature = "cuda"))]
                    let gpu_sealing: Option<(FrameId, Option<EventFence>)> = None;

                    gpu_sealing.or_else(|| {
                        self.pending_copies
                            .iter()
                            .find(|p| {
                                !p.cancelled
                                    && p.arena == arena
                                    && p.key == key
                                    && p.dst_tier == tier
                            })
                            .map(|p| {
                                (
                                    p.dst_frame,
                                    p.fence
                                        .as_ref()
                                        .map(|f| EventFence::from_inner(Arc::clone(f))),
                                )
                            })
                    })
                };
                let Some((src_frame, src_fence)) = found_src else {
                    return Err((CacheError::NotFound { arena, key }, dst));
                };
                self.fetch_local_frame_into_mut(tid, src_frame, tier, src_fence, dst, opts)
            }
            FetchSource::LocalRef(bref) => {
                if bref.0.cache_id != self.cache_id {
                    return Err((
                        CacheError::InvalidArgument {
                            detail: "source BlockRef belongs to a different VeriCache instance"
                                .to_owned(),
                        },
                        dst,
                    ));
                }
                if bref.0.arena != dst.arena {
                    return Err((
                        CacheError::InvalidArgument {
                            detail: "cross-arena fetch_into_async forbidden".to_owned(),
                        },
                        dst,
                    ));
                }
                self.fetch_local_frame_into_mut(
                    tid,
                    bref.0.frame,
                    bref.0.tier,
                    bref.ready_fence(),
                    dst,
                    opts,
                )
            }
            FetchSource::LocalMut(src_mut) => {
                if src_mut.cache_id != self.cache_id {
                    return Err((
                        CacheError::InvalidArgument {
                            detail: "source MutBlock belongs to a different VeriCache instance"
                                .to_owned(),
                        },
                        dst,
                    ));
                }
                if src_mut.arena != dst.arena {
                    return Err((
                        CacheError::InvalidArgument {
                            detail: "cross-arena fetch_into_async forbidden".to_owned(),
                        },
                        dst,
                    ));
                }
                if src_mut.frame == dst.frame {
                    return Err((
                        CacheError::InvalidArgument {
                            detail: "cannot fetch_into_async from a MutBlock into itself"
                                .to_owned(),
                        },
                        dst,
                    ));
                }
                self.fetch_local_frame_into_mut(tid, src_mut.frame, src_mut.tier, None, dst, opts)
            }
            FetchSource::Remote { peer, arena, key } => {
                #[cfg(not(feature = "rdma"))]
                {
                    let _ = (peer, arena, key, opts);
                    Err((
                        CacheError::Unsupported {
                            detail: "Remote fetch_into_async requires the `rdma` feature"
                                .to_owned(),
                        },
                        dst,
                    ))
                }
                #[cfg(feature = "rdma")]
                {
                    if arena != dst.arena {
                        return Err((
                            CacheError::InvalidArgument {
                                detail: "cross-arena remote fetch_into_async forbidden".to_owned(),
                            },
                            dst,
                        ));
                    }
                    let has_rdma_target = match dst.tier {
                        TierKind::Gpu => {
                            self.tier_rdma_capable(arena, TierKind::Gpu)
                                || self.tier_rdma_capable(arena, TierKind::Dram)
                        }
                        TierKind::Dram => self.tier_rdma_capable(arena, TierKind::Dram),
                        TierKind::Nvme => false,
                    };
                    if !has_rdma_target {
                        return Err((
                            CacheError::Unsupported {
                                detail: format!(
                                    "tier {:?} has no RDMA-capable target on arena {}",
                                    dst.tier, arena.0
                                ),
                            },
                            dst,
                        ));
                    }
                    #[cfg(feature = "cuda")]
                    if dst.tier == TierKind::Gpu {
                        let Some(sid) = opts.stream.or(self.internal_cuda_stream) else {
                            return Err((
                                CacheError::Unsupported {
                                    detail:
                                        "GPU remote fetch_into_async requires GPU device config"
                                            .to_owned(),
                                },
                                dst,
                            ));
                        };
                        if !self.cuda_streams.contains_key(&sid) {
                            return Err((
                                CacheError::InvalidArgument {
                                    detail: format!("unregistered CUDA StreamId({})", sid.0),
                                },
                                dst,
                            ));
                        }
                        for fence in opts.wait_fences() {
                            if fence.cache_id() != self.cache_id {
                                return Err((
                                    CacheError::InvalidArgument {
                                        detail:
                                            "EventFence belongs to a different VeriCache instance"
                                                .to_owned(),
                                    },
                                    dst,
                                ));
                            }
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    if dst.tier == TierKind::Gpu {
                        return Err((
                            CacheError::Unsupported {
                                detail: "GPU remote fetch_into_async requires the `cuda` feature"
                                    .to_owned(),
                            },
                            dst,
                        ));
                    }
                    let Some(peer_idx) =
                        with_engine!(&self.engine, |eng| eng.find_peer_index(peer.0))
                    else {
                        return Err((
                            CacheError::InvalidArgument {
                                detail: format!("unknown PeerId({})", peer.0),
                            },
                            dst,
                        ));
                    };
                    let instance = self.caps.instance_ref();
                    let req_id = match with_engine_mut!(&mut self.engine, |eng| {
                        eng.send_fetch_request_to(peer_idx, arena, key, instance)
                    }) {
                        Ok(id) => id,
                        Err(e) => {
                            return Err((CacheError::from_core(e, "send_fetch_request_to"), dst));
                        }
                    };
                    self.counters.fetches_issued = self.counters.fetches_issued.saturating_add(1);
                    let readiness = Arc::new(Mutex::new(Readiness::HostPolled(tid)));
                    let in_flight = InFlightMut {
                        cache_id: self.cache_id,
                        transfer_id: tid,
                        arena: dst.arena,
                        tier: dst.tier,
                        slot_index: dst.slot_index,
                        frame: dst.frame,
                        device_addr: dst.device_addr,
                        host_addr: dst.host_addr,
                        byte_len: dst.byte_len,
                        readiness: Arc::clone(&readiness),
                        drop_fence: dst.drop_fence,
                        armed: true,
                        return_queue: Arc::clone(&self.return_queue),
                    };
                    let dst_tier = dst.tier;
                    dst.disarm();
                    self.pending_transients.insert(
                        tid,
                        PendingTransientMut {
                            transfer_id: tid,
                            arena: in_flight.arena,
                            tier: in_flight.tier,
                            slot_index: in_flight.slot_index,
                            frame: in_flight.frame,
                            device_addr: in_flight.device_addr,
                            host_addr: in_flight.host_addr,
                            byte_len: in_flight.byte_len,
                            readiness,
                            freed: false,
                            failed_error: None,
                            kind: TransientKind::RemotePull {
                                peer_id: peer,
                                request_id: req_id,
                                arena,
                                key,
                                dst_tier,
                                pull_started: false,
                                staging_tier: None,
                                had_preexisting: false,
                                #[cfg(feature = "cuda")]
                                stream: opts.stream,
                                #[cfg(feature = "cuda")]
                                wait_fences: opts.wait_fences().cloned().collect(),
                            },
                        },
                    );
                    Ok(in_flight)
                }
            }
        }
    }

    fn fetch_local_frame_into_mut(
        &mut self,
        tid: TransferId,
        src_frame: FrameId,
        src_tier: TierKind,
        src_fence: Option<EventFence>,
        mut dst: MutBlock,
        opts: &TransferOpts,
    ) -> Result<InFlightMut, (CacheError, MutBlock)> {
        match (src_tier, dst.tier) {
            (TierKind::Dram, TierKind::Dram) => {
                // Synchronous host-to-host copy into `dst`.
                let mut tmp = vec![0u8; dst.byte_len];
                let (instance, shares) = self.caps.instance_and_shares();
                let src_state = with_engine!(&self.engine, |eng| eng.frame_state(src_frame));
                let read_res = if src_state == Some(STATE_MUTABLE) {
                    with_engine_mut!(&mut self.engine, |eng| {
                        eng.read_mut_host(instance, src_frame, &mut tmp)
                    })
                } else {
                    with_engine_mut!(&mut self.engine, |eng| {
                        eng.read_host_frame(instance, shares, src_frame, &mut tmp)
                    })
                    .map(|_| ())
                };
                if let Err(e) = read_res {
                    return Err((
                        CacheError::from_core(e, "fetch_into_async(dram->dram)"),
                        dst,
                    ));
                }
                let instance2 = self.caps.instance_ref();
                if let Err(e) = with_engine_mut!(&mut self.engine, |eng| {
                    eng.write_mut_host(instance2, dst.frame, &tmp)
                }) {
                    return Err((CacheError::from_core(e, "fetch_into_async(write_mut)"), dst));
                }
                self.counters.fetches_issued = self.counters.fetches_issued.saturating_add(1);
                let readiness = Arc::new(Mutex::new(Readiness::Ready));
                let in_flight = InFlightMut {
                    cache_id: self.cache_id,
                    transfer_id: tid,
                    arena: dst.arena,
                    tier: dst.tier,
                    slot_index: dst.slot_index,
                    frame: dst.frame,
                    device_addr: dst.device_addr,
                    host_addr: dst.host_addr,
                    byte_len: dst.byte_len,
                    readiness: Arc::clone(&readiness),
                    drop_fence: dst.drop_fence,
                    armed: true,
                    return_queue: Arc::clone(&self.return_queue),
                };
                dst.disarm();
                self.pending_transients.insert(
                    tid,
                    PendingTransientMut {
                        transfer_id: tid,
                        arena: in_flight.arena,
                        tier: in_flight.tier,
                        slot_index: in_flight.slot_index,
                        frame: in_flight.frame,
                        device_addr: in_flight.device_addr,
                        host_addr: in_flight.host_addr,
                        byte_len: in_flight.byte_len,
                        readiness,
                        freed: false,
                        failed_error: None,
                        kind: TransientKind::ImmediateReady,
                    },
                );
                Ok(in_flight)
            }
            (TierKind::Dram, TierKind::Gpu)
            | (TierKind::Gpu, TierKind::Dram)
            | (TierKind::Gpu, TierKind::Gpu) => {
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (src_frame, src_fence, opts);
                    Err((
                        CacheError::Unsupported {
                            detail: "GPU DMA fetch_into_async requires the `cuda` feature"
                                .to_owned(),
                        },
                        dst,
                    ))
                }
                #[cfg(feature = "cuda")]
                {
                    let Some(stream_id) = opts.stream.or(self.internal_cuda_stream) else {
                        return Err((
                            CacheError::Unsupported {
                                detail: "GPU DMA fetch_into_async requires GPU device config"
                                    .to_owned(),
                            },
                            dst,
                        ));
                    };
                    let mut wait_fences: Vec<EventFence> = opts.wait_fences().cloned().collect();
                    if let Some(sf) = src_fence {
                        wait_fences.push(sf);
                    }
                    if let Err(e) = self.stream_wait_fences(stream_id, &wait_fences) {
                        return Err((e, dst));
                    }
                    let mut event = match self.pop_or_create_cuda_event() {
                        Ok(ev) => ev,
                        Err(e) => return Err((e, dst)),
                    };
                    let Some(mut rec) = self.cuda_streams.remove(&stream_id) else {
                        self.free_cuda_events.push(event);
                        return Err((
                            CacheError::InvalidArgument {
                                detail: format!("unregistered CUDA StreamId({})", stream_id.0),
                            },
                            dst,
                        ));
                    };
                    let (instance, shares) = self.caps.instance_and_shares();
                    let copy_res = match &mut self.engine {
                        EngineInner::Cuda(eng) => eng.copy_into_mut_device(
                            instance,
                            shares,
                            src_frame,
                            dst.frame,
                            &mut rec.stream,
                            rec.timeline,
                        ),
                        EngineInner::Cpu(_) => Err(CoreError::UnsupportedTier),
                    };
                    let copy_ticket = match copy_res {
                        Ok((t, _)) => t,
                        Err(e) => {
                            self.cuda_streams.insert(stream_id, rec);
                            self.free_cuda_events.push(event);
                            return Err((CacheError::from_core(e, "copy_into_mut_device"), dst));
                        }
                    };
                    // Record a quarantined CUDA event right after the DMA copy on `rec.stream`.
                    let fence_res = match &mut self.engine {
                        EngineInner::Cuda(eng) => eng.record_caller_stream_fence(
                            &mut rec.stream,
                            rec.timeline,
                            &mut event,
                            instance,
                        ),
                        EngineInner::Cpu(_) => Err(CoreError::UnsupportedTier),
                    };
                    let timeline = rec.timeline;
                    self.cuda_streams.insert(stream_id, rec);
                    let event_ticket = match fence_res {
                        Ok(t) => t,
                        Err(e) => {
                            self.free_cuda_events.push(event);
                            let _ = with_engine_mut!(&mut self.engine, |eng| {
                                eng.abort_sealing(dst.frame, copy_ticket)
                            });
                            return Err((
                                CacheError::from_core(e, "record_caller_stream_fence(fetch)"),
                                dst,
                            ));
                        }
                    };
                    self.counters.fetches_issued = self.counters.fetches_issued.saturating_add(1);
                    let (readiness_val, fence_arc) = if dst.tier == TierKind::Gpu {
                        let fid = self.next_fence_id;
                        self.next_fence_id = self.next_fence_id.saturating_add(1);
                        let raw = std::num::NonZeroUsize::new(event.raw_handle());
                        let f = EventFence::new(self.cache_id, fid, raw);
                        (Readiness::GpuInFlight(f.clone()), Some(f.0))
                    } else {
                        (Readiness::HostPolled(tid), None)
                    };
                    let readiness = Arc::new(Mutex::new(readiness_val));
                    let in_flight = InFlightMut {
                        cache_id: self.cache_id,
                        transfer_id: tid,
                        arena: dst.arena,
                        tier: dst.tier,
                        slot_index: dst.slot_index,
                        frame: dst.frame,
                        device_addr: dst.device_addr,
                        host_addr: dst.host_addr,
                        byte_len: dst.byte_len,
                        readiness: Arc::clone(&readiness),
                        drop_fence: dst.drop_fence,
                        armed: true,
                        return_queue: Arc::clone(&self.return_queue),
                    };
                    dst.disarm();
                    self.pending_transients.insert(
                        tid,
                        PendingTransientMut {
                            transfer_id: tid,
                            arena: in_flight.arena,
                            tier: in_flight.tier,
                            slot_index: in_flight.slot_index,
                            frame: in_flight.frame,
                            device_addr: in_flight.device_addr,
                            host_addr: in_flight.host_addr,
                            byte_len: in_flight.byte_len,
                            readiness,
                            freed: false,
                            failed_error: None,
                            kind: TransientKind::CudaDevice {
                                src_frame,
                                stream_id,
                                timeline,
                                ticket: event_ticket,
                                event,
                                fence: fence_arc,
                            },
                        },
                    );
                    Ok(in_flight)
                }
            }
            (TierKind::Nvme, TierKind::Dram) => {
                #[cfg(not(feature = "nvme"))]
                {
                    let _ = (src_frame, src_fence, opts);
                    Err((
                        CacheError::Unsupported {
                            detail: "NVMe fetch_into_async requires the `nvme` feature".to_owned(),
                        },
                        dst,
                    ))
                }
                #[cfg(feature = "nvme")]
                {
                    let src_key =
                        with_engine!(&self.engine, |eng| eng.core().frame_bound_key(src_frame));
                    let had_preexisting = src_key.is_some_and(|k| {
                        self.arenas
                            .get(&dst.arena)
                            .and_then(|a| a.tier_id(TierKind::Dram))
                            .is_some_and(|dram_tid| {
                                with_engine!(&self.engine, |eng| eng
                                    .lookup_tier(k, dram_tid)
                                    .is_some())
                            })
                    });
                    let (instance, shares) = self.caps.instance_and_shares();
                    let (staging_frame, ticket) = match with_engine_mut!(&mut self.engine, |eng| {
                        eng.stage_nvme_to_dram(instance, shares, src_frame)
                    }) {
                        Ok(pair) => pair,
                        Err(CoreError::CapacityExhausted) => {
                            return Err((self.make_tier_full(dst.arena, TierKind::Dram), dst));
                        }
                        Err(e) => {
                            return Err((CacheError::from_core(e, "stage_nvme_to_dram"), dst));
                        }
                    };
                    if opts.submit == SubmitMode::Immediate
                        && let Err(e) =
                            with_engine_mut!(&mut self.engine, |eng| eng.submit_staged_nvme())
                    {
                        return Err((CacheError::from_core(e, "submit_staged_nvme"), dst));
                    }
                    self.counters.fetches_issued = self.counters.fetches_issued.saturating_add(1);
                    let readiness = Arc::new(Mutex::new(Readiness::HostPolled(tid)));
                    let in_flight = InFlightMut {
                        cache_id: self.cache_id,
                        transfer_id: tid,
                        arena: dst.arena,
                        tier: dst.tier,
                        slot_index: dst.slot_index,
                        frame: dst.frame,
                        device_addr: dst.device_addr,
                        host_addr: dst.host_addr,
                        byte_len: dst.byte_len,
                        readiness: Arc::clone(&readiness),
                        drop_fence: dst.drop_fence,
                        armed: true,
                        return_queue: Arc::clone(&self.return_queue),
                    };
                    dst.disarm();
                    self.pending_transients.insert(
                        tid,
                        PendingTransientMut {
                            transfer_id: tid,
                            arena: in_flight.arena,
                            tier: in_flight.tier,
                            slot_index: in_flight.slot_index,
                            frame: in_flight.frame,
                            device_addr: in_flight.device_addr,
                            host_addr: in_flight.host_addr,
                            byte_len: in_flight.byte_len,
                            readiness,
                            freed: false,
                            failed_error: None,
                            kind: TransientKind::NvmeToDram {
                                staging_frame,
                                ticket,
                                key: src_key,
                                had_preexisting,
                            },
                        },
                    );
                    Ok(in_flight)
                }
            }
            _ => Err((
                CacheError::InvalidArgument {
                    detail: format!(
                        "unsupported 1-hop fetch_into_async pair {src_tier:?} -> {:?}",
                        dst.tier
                    ),
                },
                dst,
            )),
        }
    }

    /// Reclaim the underlying [`MutBlock`] once an [`InFlightMut`] transfer has completed.
    pub fn finish_mut(&mut self, mut in_flight: InFlightMut) -> Result<MutBlock, FinishMutError> {
        let tid = in_flight.transfer_id;
        let readiness = in_flight.readiness();
        match readiness {
            Readiness::Ready => {
                let Some(entry) = self.pending_transients.remove(&tid) else {
                    in_flight.disarm();
                    return Ok(MutBlock {
                        cache_id: in_flight.cache_id,
                        arena: in_flight.arena,
                        tier: in_flight.tier,
                        slot_index: in_flight.slot_index,
                        frame: in_flight.frame,
                        device_addr: in_flight.device_addr,
                        host_addr: in_flight.host_addr,
                        byte_len: in_flight.byte_len,
                        drop_fence: in_flight.drop_fence,
                        armed: true,
                        return_queue: Arc::clone(&self.return_queue),
                    });
                };
                in_flight.disarm();
                Ok(MutBlock {
                    cache_id: self.cache_id,
                    arena: entry.arena,
                    tier: entry.tier,
                    slot_index: entry.slot_index,
                    frame: entry.frame,
                    device_addr: entry.device_addr,
                    host_addr: entry.host_addr,
                    byte_len: entry.byte_len,
                    drop_fence: in_flight.drop_fence,
                    armed: true,
                    return_queue: Arc::clone(&self.return_queue),
                })
            }
            Readiness::Failed => {
                let err = self
                    .pending_transients
                    .remove(&tid)
                    .and_then(|e| e.failed_error)
                    .unwrap_or_else(|| CacheError::Backend {
                        subsystem: Subsystem::Host,
                        code: -1,
                        detail: format!("transient transfer {:?} failed", tid),
                    });
                in_flight.disarm();
                Err(FinishMutError::Failed {
                    error: err,
                    block: MutBlock {
                        cache_id: in_flight.cache_id,
                        arena: in_flight.arena,
                        tier: in_flight.tier,
                        slot_index: in_flight.slot_index,
                        frame: in_flight.frame,
                        device_addr: in_flight.device_addr,
                        host_addr: in_flight.host_addr,
                        byte_len: in_flight.byte_len,
                        drop_fence: in_flight.drop_fence,
                        armed: true,
                        return_queue: Arc::clone(&self.return_queue),
                    },
                })
            }
            Readiness::GpuInFlight(_) | Readiness::HostPolled(_) => {
                Err(FinishMutError::InFlight(in_flight))
            }
        }
    }

    /// Targeted non-blocking cached pull from `peer` into `(arena, dst_tier)` (`Dram` or `Gpu`).
    pub fn pull_from_peer_async(
        &mut self,
        peer: PeerId,
        arena: ArenaId,
        key: ObjectKey,
        dst_tier: TierKind,
        opts: &TransferOpts,
    ) -> Result<PullHandle, CacheError> {
        #[cfg(not(feature = "rdma"))]
        {
            let _ = (peer, arena, key, dst_tier, opts);
            Err(CacheError::Unsupported {
                detail: "pull_from_peer_async requires the `rdma` feature".to_owned(),
            })
        }

        #[cfg(feature = "rdma")]
        {
            if !matches!(dst_tier, TierKind::Dram | TierKind::Gpu) {
                return Err(CacheError::InvalidArgument {
                    detail: "pull_from_peer_async dst_tier must be Dram or Gpu".to_owned(),
                });
            }
            let Some(arena_rec) = self.arenas.get(&arena) else {
                return Err(CacheError::InvalidArgument {
                    detail: format!("unknown ArenaId({})", arena.0),
                });
            };
            if arena_rec.tier_id(dst_tier).is_none() {
                return Err(CacheError::Unsupported {
                    detail: format!("tier {dst_tier:?} not configured on arena {}", arena.0),
                });
            }
            if !self.tier_rdma_capable(arena, dst_tier) {
                return Err(CacheError::Unsupported {
                    detail: format!("tier {dst_tier:?} on arena {} is not RDMA-capable", arena.0),
                });
            }
            let Some(peer_idx) = with_engine!(&self.engine, |eng| eng.find_peer_index(peer.0))
            else {
                return Err(CacheError::InvalidArgument {
                    detail: format!("unknown PeerId({})", peer.0),
                });
            };
            let instance = self.caps.instance_ref();
            let req_id = with_engine_mut!(&mut self.engine, |eng| {
                eng.send_fetch_request_to(peer_idx, arena, key, instance)
            })
            .map_err(|e| CacheError::from_core(e, "send_fetch_request_to"))?;

            let tid = TransferId(self.next_transfer_id);
            self.next_transfer_id = self.next_transfer_id.saturating_add(1);
            self.counters.remote_pulls_issued = self.counters.remote_pulls_issued.saturating_add(1);
            self.pending_pulls.insert(
                tid,
                PullState::AwaitingGrant {
                    peer_id: peer,
                    request_id: req_id,
                    arena,
                    key,
                    dst_tier,
                    cold_hint: opts.cold_hint,
                },
            );
            Ok(PullHandle {
                id: tid,
                peer,
                arena,
                key,
                dst_tier,
            })
        }
    }

    /// Pipelined batch pull using wire `FetchBatch` (chunked at `MAX_FETCH_BATCH = 64`).
    pub fn pull_batch_from_peer_async(
        &mut self,
        peer: PeerId,
        arena: ArenaId,
        keys: &[ObjectKey],
        dst_tier: TierKind,
        opts: &TransferOpts,
    ) -> Result<Vec<PullHandle>, CacheError> {
        #[cfg(not(feature = "rdma"))]
        {
            let _ = (peer, arena, keys, dst_tier, opts);
            Err(CacheError::Unsupported {
                detail: "pull_batch_from_peer_async requires the `rdma` feature".to_owned(),
            })
        }

        #[cfg(feature = "rdma")]
        {
            if !matches!(dst_tier, TierKind::Dram | TierKind::Gpu) {
                return Err(CacheError::InvalidArgument {
                    detail: "pull_batch_from_peer_async dst_tier must be Dram or Gpu".to_owned(),
                });
            }
            let Some(arena_rec) = self.arenas.get(&arena) else {
                return Err(CacheError::InvalidArgument {
                    detail: format!("unknown ArenaId({})", arena.0),
                });
            };
            if arena_rec.tier_id(dst_tier).is_none() {
                return Err(CacheError::Unsupported {
                    detail: format!("tier {dst_tier:?} not configured on arena {}", arena.0),
                });
            }
            if !self.tier_rdma_capable(arena, dst_tier) {
                return Err(CacheError::Unsupported {
                    detail: format!("tier {dst_tier:?} on arena {} is not RDMA-capable", arena.0),
                });
            }
            let Some(peer_idx) = with_engine!(&self.engine, |eng| eng.find_peer_index(peer.0))
            else {
                return Err(CacheError::InvalidArgument {
                    detail: format!("unknown PeerId({})", peer.0),
                });
            };
            let mut handles = Vec::with_capacity(keys.len());
            for chunk in keys.chunks(MAX_FETCH_BATCH) {
                let reqs: Vec<(ArenaId, ObjectKey)> = chunk.iter().map(|&k| (arena, k)).collect();
                let instance = self.caps.instance_ref();
                let base_req_id = with_engine_mut!(&mut self.engine, |eng| {
                    eng.send_fetch_batch_to(peer_idx, &reqs, instance)
                })
                .map_err(|e| CacheError::from_core(e, "send_fetch_batch_to"))?;

                for (offset, &key) in chunk.iter().enumerate() {
                    let req_id = base_req_id.wrapping_add(offset as u64);
                    let tid = TransferId(self.next_transfer_id);
                    self.next_transfer_id = self.next_transfer_id.saturating_add(1);
                    self.counters.remote_pulls_issued =
                        self.counters.remote_pulls_issued.saturating_add(1);
                    self.pending_pulls.insert(
                        tid,
                        PullState::AwaitingGrant {
                            peer_id: peer,
                            request_id: req_id,
                            arena,
                            key,
                            dst_tier,
                            cold_hint: opts.cold_hint,
                        },
                    );
                    handles.push(PullHandle {
                        id: tid,
                        peer,
                        arena,
                        key,
                        dst_tier,
                    });
                }
            }
            Ok(handles)
        }
    }

    /// Inspect or consume the completion status of an async remote [`PullHandle`].
    pub fn poll_pull(&mut self, handle: PullHandle) -> PullPoll {
        #[cfg(not(feature = "rdma"))]
        {
            let _ = handle;
            PullPoll::Failed(CacheError::Unsupported {
                detail: "poll_pull requires the `rdma` feature".to_owned(),
            })
        }

        #[cfg(feature = "rdma")]
        {
            let is_resolved = matches!(
                self.pending_pulls.get(&handle.id),
                Some(PullState::Resolved(_))
            );
            if is_resolved
                && let Some(PullState::Resolved(outcome)) = self.pending_pulls.remove(&handle.id)
            {
                return outcome;
            }
            if self.pending_pulls.contains_key(&handle.id) {
                PullPoll::Pending
            } else {
                PullPoll::Failed(CacheError::InvalidArgument {
                    detail: format!("unknown or already consumed PullHandle {:?}", handle.id),
                })
            }
        }
    }

    /// Flush all staged `io_uring` SQEs (single batched `io_uring_enter` syscall).
    pub fn flush_staged(&mut self) -> Result<usize, CacheError> {
        #[cfg(feature = "nvme")]
        {
            with_engine_mut!(&mut self.engine, |eng| eng.flush_staged())
                .map_err(|e| CacheError::from_core(e, "flush_staged"))
        }
        #[cfg(not(feature = "nvme"))]
        {
            Ok(0)
        }
    }

    // -------------------------------------------------------------------------
    // 7. Pure-Mechanism Inbound Peer Admission
    // -------------------------------------------------------------------------

    /// Drain queued inbound remote fetch requests buffered during `poll()`.
    pub fn take_inbound_fetches(&mut self) -> Vec<InboundFetch> {
        #[cfg(feature = "rdma")]
        {
            self.inbound_fetches.drain(..).collect()
        }
        #[cfg(not(feature = "rdma"))]
        {
            Vec::new()
        }
    }

    /// Remaining Type-2B Memory Window bind budget for `peer`.
    pub fn peer_bind_budget(&self, peer: PeerId) -> Result<usize, CacheError> {
        #[cfg(not(feature = "rdma"))]
        {
            let _ = peer;
            Err(CacheError::Unsupported {
                detail: "peer_bind_budget requires the `rdma` feature".to_owned(),
            })
        }
        #[cfg(feature = "rdma")]
        {
            let Some(peer_idx) = with_engine!(&self.engine, |eng| eng.find_peer_index(peer.0))
            else {
                return Err(CacheError::InvalidArgument {
                    detail: format!("unknown PeerId({})", peer.0),
                });
            };
            with_engine!(&self.engine, |eng| eng.peer_bind_budget(peer_idx))
                .map_err(|e| CacheError::from_core(e, "peer_bind_budget"))
        }
    }

    /// Serve an inbound fetch from an already-resident `Gpu` or `Dram` replica.
    pub fn grant_inbound_fetch(
        &mut self,
        req: InboundFetch,
        source_tier: TierKind,
    ) -> Result<(), CacheError> {
        #[cfg(not(feature = "rdma"))]
        {
            let _ = (req, source_tier);
            Err(CacheError::Unsupported {
                detail: "grant_inbound_fetch requires the `rdma` feature".to_owned(),
            })
        }
        #[cfg(feature = "rdma")]
        {
            if !matches!(source_tier, TierKind::Gpu | TierKind::Dram) {
                return Err(CacheError::InvalidArgument {
                    detail: "inbound RDMA grants must serve from Gpu or Dram".to_owned(),
                });
            }
            let Some(peer_idx) = with_engine!(&self.engine, |eng| eng.find_peer_index(req.peer.0))
            else {
                return Err(CacheError::InvalidArgument {
                    detail: format!("unknown PeerId({})", req.peer.0),
                });
            };
            let Some(src_tid) = self
                .arenas
                .get(&req.arena)
                .and_then(|a| a.tier_id(source_tier))
            else {
                return Err(CacheError::Unsupported {
                    detail: format!(
                        "tier {source_tier:?} not configured on arena {}",
                        req.arena.0
                    ),
                });
            };
            if !self.tier_rdma_capable(req.arena, source_tier) {
                return Err(CacheError::Unsupported {
                    detail: format!(
                        "tier {source_tier:?} on arena {} is not RDMA-capable",
                        req.arena.0
                    ),
                });
            }
            let Some((frame, _)) =
                with_engine!(&self.engine, |eng| eng.lookup_tier(req.key, src_tid))
            else {
                return Err(CacheError::NotFound {
                    arena: req.arena,
                    key: req.key,
                });
            };
            let (instance, shares) = self.caps.instance_and_shares();
            with_engine_mut!(&mut self.engine, |eng| {
                eng.grant_fetch_from_frame(
                    peer_idx,
                    req.request_id,
                    req.key,
                    frame,
                    shares,
                    instance,
                )
            })
            .map_err(|e| match e {
                CoreError::CapacityExhausted => CacheError::QueueFull {
                    subsystem: Subsystem::Rdma,
                    detail: format!("peer {} MW bind budget exhausted", req.peer.0),
                },
                other => CacheError::from_core(other, "grant_fetch_from_frame"),
            })
        }
    }

    /// Batched 1-doorbell-per-peer MW bind across mixed `(arena, Gpu|Dram)` MRs without auto-rejecting.
    pub fn grant_inbound_fetch_batch(
        &mut self,
        grants: &[(InboundFetch, TierKind)],
    ) -> Vec<Result<(), CacheError>> {
        #[cfg(not(feature = "rdma"))]
        {
            grants
                .iter()
                .map(|_| {
                    Err(CacheError::Unsupported {
                        detail: "grant_inbound_fetch_batch requires the `rdma` feature".to_owned(),
                    })
                })
                .collect()
        }
        #[cfg(feature = "rdma")]
        {
            let mut results: Vec<Result<(), CacheError>> = Vec::with_capacity(grants.len());
            for _ in 0..grants.len() {
                results.push(Ok(()));
            }
            // Group by `(peer, arena, source_tier)` so each homogeneous group posts in one doorbell.
            let mut groups: BTreeMap<(PeerId, ArenaId, TierKind), Vec<usize>> = BTreeMap::new();
            for (idx, &(req, tier)) in grants.iter().enumerate() {
                if !matches!(tier, TierKind::Gpu | TierKind::Dram) {
                    results[idx] = Err(CacheError::InvalidArgument {
                        detail: "inbound RDMA grants must serve from Gpu or Dram".to_owned(),
                    });
                    continue;
                }
                groups
                    .entry((req.peer, req.arena, tier))
                    .or_default()
                    .push(idx);
            }
            for ((peer, arena, tier), indices) in groups {
                let Some(peer_idx) = with_engine!(&self.engine, |eng| eng.find_peer_index(peer.0))
                else {
                    for idx in indices {
                        results[idx] = Err(CacheError::InvalidArgument {
                            detail: format!("unknown PeerId({})", peer.0),
                        });
                    }
                    continue;
                };
                let Some(tid) = self.arenas.get(&arena).and_then(|a| a.tier_id(tier)) else {
                    for idx in indices {
                        results[idx] = Err(CacheError::Unsupported {
                            detail: format!("tier {tier:?} not configured on arena {}", arena.0),
                        });
                    }
                    continue;
                };
                if !self.tier_rdma_capable(arena, tier) {
                    for idx in indices {
                        results[idx] = Err(CacheError::Unsupported {
                            detail: format!(
                                "tier {tier:?} on arena {} is not RDMA-capable",
                                arena.0
                            ),
                        });
                    }
                    continue;
                }
                let entries: Vec<(u64, ArenaId, ObjectKey)> = indices
                    .iter()
                    .map(|&i| (grants[i].0.request_id, grants[i].0.arena, grants[i].0.key))
                    .collect();
                let (instance, shares) = self.caps.instance_and_shares();
                match with_engine_mut!(&mut self.engine, |eng| {
                    eng.grant_fetch_batch_explicit(peer_idx, tid, &entries, shares, instance)
                }) {
                    Ok(outcomes) => {
                        for (pos, outcome) in outcomes.into_iter().enumerate() {
                            let idx = indices[pos];
                            results[idx] = match outcome {
                                FetchGrantOutcome::Granted => Ok(()),
                                FetchGrantOutcome::Miss => Err(CacheError::NotFound {
                                    arena,
                                    key: grants[idx].0.key,
                                }),
                                FetchGrantOutcome::Busy => Err(CacheError::QueueFull {
                                    subsystem: Subsystem::Rdma,
                                    detail: format!("peer {} MW bind budget exhausted", peer.0),
                                }),
                            };
                        }
                    }
                    Err(e) => {
                        let mapped = CacheError::from_core(e, "grant_fetch_batch_explicit");
                        for idx in indices {
                            results[idx] = Err(mapped.clone());
                        }
                    }
                }
            }
            results
        }
    }

    /// Explicitly reply `FetchMiss` for an inbound remote fetch request.
    pub fn reject_inbound_fetch(&mut self, req: InboundFetch) -> Result<(), CacheError> {
        #[cfg(not(feature = "rdma"))]
        {
            let _ = req;
            Err(CacheError::Unsupported {
                detail: "reject_inbound_fetch requires the `rdma` feature".to_owned(),
            })
        }
        #[cfg(feature = "rdma")]
        {
            let Some(peer_idx) = with_engine!(&self.engine, |eng| eng.find_peer_index(req.peer.0))
            else {
                return Err(CacheError::InvalidArgument {
                    detail: format!("unknown PeerId({})", req.peer.0),
                });
            };
            let instance = self.caps.instance_ref();
            with_engine_mut!(&mut self.engine, |eng| {
                eng.reject_fetch_request(peer_idx, req.request_id, req.arena, instance)
            })
            .map_err(|e| CacheError::from_core(e, "reject_fetch_request"))
        }
    }

    // -------------------------------------------------------------------------
    // 8. Non-Blocking Eviction, Unified Progress Pump & Event Log
    // -------------------------------------------------------------------------

    /// Non-blocking eviction of `(arena, key)` from `tier`.
    pub fn evict(
        &mut self,
        arena: ArenaId,
        key: ObjectKey,
        tier: TierKind,
        mode: EvictMode,
    ) -> Result<EvictOutcome, CacheError> {
        self.drain_return_queue();
        let Some(tid) = self.arenas.get(&arena).and_then(|a| a.tier_id(tier)) else {
            return Err(CacheError::Unsupported {
                detail: format!("tier {tier:?} not configured on arena {}", arena.0),
            });
        };

        // Handle Sealing blocks under EvictMode::Unlink / IfUnpinned.
        if let Some(sealing_outcome) = self.try_evict_sealing(arena, key, tier, mode) {
            return Ok(sealing_outcome);
        }

        let Some((frame, version)) = with_engine!(&self.engine, |eng| eng.lookup_tier(key, tid))
        else {
            return Ok(EvictOutcome::NotFound);
        };

        let meta = with_engine!(&self.engine, |eng| eng.core().frame_meta(frame));
        let local_pins = meta.map_or(0, |m| m.active_local_reads as usize);
        #[cfg_attr(not(feature = "rdma"), allow(unused_variables))]
        let remote_leases = meta.map_or(0, |m| m.active_fenced_leases as usize);

        if mode == EvictMode::IfUnpinned && local_pins > 0 {
            self.counters.evictions_pinned_rejected =
                self.counters.evictions_pinned_rejected.saturating_add(1);
            return Ok(EvictOutcome::Pinned);
        }

        // Initiate non-blocking RDMA revocation if remote leases exist.
        #[cfg(feature = "rdma")]
        if remote_leases > 0 {
            let instance = self.caps.instance_ref();
            let _ = with_engine_mut!(&mut self.engine, |eng| {
                eng.drain_and_evict_frame_across_peers(frame, 0, instance)
            });
        }

        let _ = with_engine_mut!(&mut self.engine, |eng| eng.evict(frame));
        self.event_ring.push(CacheEvent::Evicted {
            arena,
            tier,
            key,
            version,
        });

        let virtual_pending = self.has_unretired_virtual_watermarks(frame);
        let reclaimed = if !virtual_pending {
            with_engine_mut!(&mut self.engine, |eng| eng.reclaim_draining(tid, 1)).unwrap_or(0)
        } else {
            0
        };
        if reclaimed > 0 {
            self.counters.blocks_reclaimed = self
                .counters
                .blocks_reclaimed
                .saturating_add(reclaimed as u64);
        }
        let frame_reclaimed = with_engine!(&self.engine, |eng| eng.frame_state(frame)
            == Some(STATE_EMPTY));
        if frame_reclaimed {
            self.frame_cells.remove(&frame.0);
            self.counters.evictions_reclaimed = self.counters.evictions_reclaimed.saturating_add(1);
            Ok(EvictOutcome::Reclaimed)
        } else {
            self.counters.evictions_draining = self.counters.evictions_draining.saturating_add(1);
            let after_meta = with_engine!(&self.engine, |eng| eng.core().frame_meta(frame));
            let pending_local = after_meta.map_or(0, |m| m.active_local_reads as usize)
                + usize::from(virtual_pending);
            let pending_remote = after_meta.map_or(0, |m| m.active_fenced_leases as usize);
            Ok(EvictOutcome::Draining {
                pending_local_fences: pending_local,
                pending_remote_leases: pending_remote,
            })
        }
    }

    fn try_evict_sealing(
        &mut self,
        arena: ArenaId,
        key: ObjectKey,
        tier: TierKind,
        mode: EvictMode,
    ) -> Option<EvictOutcome> {
        #[cfg(feature = "cuda")]
        if tier == TierKind::Gpu
            && let Some(pos) = self
                .pending_gpu_freezes
                .iter()
                .position(|p| p.arena == arena && p.key == key && p.pending.will_publish())
        {
            if mode == EvictMode::IfUnpinned {
                return Some(EvictOutcome::Pinned);
            }
            self.pending_gpu_freezes[pos].pending.cancel_to_abort();
            if let Ok(mut g) = self.pending_gpu_freezes[pos].cell.lock() {
                g.state = BlockState::Aborted;
                g.readiness = Readiness::Failed;
            }
            return Some(EvictOutcome::Draining {
                pending_local_fences: 1,
                pending_remote_leases: 0,
            });
        }
        if tier == TierKind::Dram
            && let Some(pos) = self
                .pending_host_freezes
                .iter()
                .position(|p| !p.cancelled && p.arena == arena && p.key == key)
        {
            if mode == EvictMode::IfUnpinned {
                return Some(EvictOutcome::Pinned);
            }
            self.pending_host_freezes[pos].cancelled = true;
            if let Ok(mut g) = self.pending_host_freezes[pos].cell.lock() {
                g.state = BlockState::Aborted;
                g.readiness = Readiness::Failed;
            }
            return Some(EvictOutcome::Draining {
                pending_local_fences: 1,
                pending_remote_leases: 0,
            });
        }
        if let Some(pos) = self
            .pending_copies
            .iter()
            .position(|p| !p.cancelled && p.arena == arena && p.key == key && p.dst_tier == tier)
        {
            if mode == EvictMode::IfUnpinned {
                return Some(EvictOutcome::Pinned);
            }
            let dst_frame = self.pending_copies[pos].dst_frame;
            self.pending_copies[pos].cancelled = true;
            if let Ok(mut g) = self.pending_copies[pos].cell.lock() {
                g.state = BlockState::Aborted;
                g.readiness = Readiness::Failed;
            }
            self.deferred_pin_leases.remove(&dst_frame.0);
            self.frame_cells.remove(&dst_frame.0);
            let _ = with_engine_mut!(&mut self.engine, |eng| {
                eng.abort_sealing(dst_frame, Ticket::NONE)
            });
            return Some(EvictOutcome::Draining {
                pending_local_fences: 1,
                pending_remote_leases: 0,
            });
        }
        None
    }

    /// Reclaim up to `budget` retired draining blocks in `(arena, tier)`.
    pub fn reclaim(&mut self, arena: ArenaId, tier: TierKind, budget: usize) -> usize {
        self.drain_return_queue();
        let Some((tid, first, count)) = self.arenas.get(&arena).and_then(|a| a.tier_range(tier))
        else {
            return 0;
        };
        for offset in 0..count {
            let frame = FrameId(first + offset);
            if self.has_unretired_virtual_watermarks(frame)
                && with_engine!(&self.engine, |eng| eng.frame_state(frame)
                    == Some(STATE_DRAINING))
            {
                return 0;
            }
        }
        let n = with_engine_mut!(&mut self.engine, |eng| eng.reclaim_draining(tid, budget))
            .unwrap_or(0);
        self.counters.blocks_reclaimed = self.counters.blocks_reclaimed.saturating_add(n as u64);
        n
    }

    /// Sole non-blocking progress entrypoint across all arenas and hubs.
    pub fn poll(&mut self) -> Result<PollReport, CacheError> {
        let start_events = self.event_ring.next_seq;
        let mut report = PollReport::default();

        // 1. Recycle quarantined CUDA events once all external `EventFence` clones drop.
        #[cfg(feature = "cuda")]
        {
            let mut idx = 0;
            while idx < self.quarantined_events.len() {
                if self.quarantined_events[idx].0.strong_count() == 0 {
                    let (_, ev) = self.quarantined_events.swap_remove(idx);
                    self.free_cuda_events.push(ev);
                } else {
                    idx += 1;
                }
            }
        }

        // 1b. Drain pure-host ReturnQueue before retiring virtual streams so dropped handles
        //     with stream drop fences record and retire cleanly without stale watermarks.
        self.drain_return_queue();

        // 2. Advance GPU fences & virtual streams (per-timeline FIFO so independent streams
        //    never head-of-line block each other).
        #[cfg(feature = "cuda")]
        {
            let mut blocked_timelines: BTreeSet<TimelineId> = BTreeSet::new();
            let mut remaining = VecDeque::with_capacity(self.pending_cuda_syncs.len());
            while let Some(item) = self.pending_cuda_syncs.pop_front() {
                if blocked_timelines.contains(&item.timeline) {
                    remaining.push_back(item);
                    continue;
                }
                let instance = self.caps.instance_ref();
                let ready = match &mut self.engine {
                    EngineInner::Cuda(eng) => eng
                        .advance_caller_timeline_event(
                            &item.event,
                            item.timeline,
                            item.ticket,
                            instance,
                        )
                        .map_err(|e| CacheError::from_core(e, "advance_caller_timeline_event"))?,
                    EngineInner::Cpu(_) => true,
                };
                if !ready {
                    blocked_timelines.insert(item.timeline);
                    remaining.push_back(item);
                    continue;
                }
                report.gpu_fences_completed += 1;
                if let Some(fence_arc) = item.fence {
                    fence_arc.completed.store(true, Ordering::Release);
                    let weak = Arc::downgrade(&fence_arc);
                    drop(fence_arc);
                    if weak.strong_count() == 0 {
                        self.free_cuda_events.push(item.event);
                    } else {
                        self.quarantined_events.push((weak, item.event));
                    }
                } else {
                    self.free_cuda_events.push(item.event);
                }
            }
            self.pending_cuda_syncs = remaining;
        }

        for vs in self.virtual_streams.values_mut() {
            vs.retired_seq = vs.next_seq;
        }
        // Prune retired virtual watermarks.
        self.virtual_watermarks.retain(|_, marks| {
            marks.retain(|sid, seq| {
                self.virtual_streams
                    .get(sid)
                    .is_some_and(|vs| *seq > vs.retired_seq)
            });
            !marks.is_empty()
        });

        // Reclaim deferred virtual-watermark mutable frees now that virtual streams retired.
        let mut vf_idx = 0;
        while vf_idx < self.pending_virtual_frees.len() {
            let frame = self.pending_virtual_frees[vf_idx];
            if self.has_unretired_virtual_watermarks(frame) {
                vf_idx += 1;
                continue;
            }
            self.pending_virtual_frees.swap_remove(vf_idx);
            let _ = with_engine_mut!(&mut self.engine, |eng| eng.free_mut(frame, Ticket::NONE));
            self.frame_cells.remove(&frame.0);
            report.blocks_reclaimed += 1;
            self.counters.blocks_reclaimed = self.counters.blocks_reclaimed.saturating_add(1);
        }

        // 3. Drain pure-host ReturnQueue (handles dropped on any thread).
        self.drain_return_queue();

        // 4a. Complete pending virtual-stream host freezes.
        while !self.pending_host_freezes.is_empty() {
            let item = self.pending_host_freezes.remove(0);
            if item.cancelled {
                let frame = item.reservation.frame();
                with_engine_mut!(&mut self.engine, |eng| {
                    eng.abort_host_write(item.reservation)
                });
                self.deferred_pin_leases.remove(&frame.0);
                if let Ok(mut g) = item.cell.lock() {
                    g.state = BlockState::Aborted;
                    g.readiness = Readiness::Failed;
                }
                report.blocks_aborted += 1;
                continue;
            }
            let frame = item.reservation.frame();
            let instance = self.caps.instance_ref();
            match with_engine_mut!(&mut self.engine, |eng| {
                eng.commit_host_write_with_mode(instance, item.reservation, item.mode)
            }) {
                Ok(SealOutcome::Published { version, .. }) => {
                    if let Ok(mut g) = item.cell.lock() {
                        g.state = BlockState::Published;
                        g.version = Some(version);
                        g.readiness = Readiness::Ready;
                    }
                    self.counters.freeze_published =
                        self.counters.freeze_published.saturating_add(1);
                    self.event_ring.push(CacheEvent::Published {
                        arena: item.arena,
                        tier: TierKind::Dram,
                        key: item.key,
                        version,
                        cold_hint: item.cold_hint,
                    });
                    self.promote_deferred_pins(
                        frame,
                        item.arena,
                        TierKind::Dram,
                        item.key,
                        Arc::clone(&item.cell),
                    );
                    report.blocks_published += 1;
                }
                Ok(SealOutcome::Duplicate { .. }) => {
                    self.deferred_pin_leases.remove(&frame.0);
                    if let Ok(mut g) = item.cell.lock() {
                        g.state = BlockState::Aborted;
                        g.readiness = Readiness::Failed;
                    }
                    self.frame_cells.remove(&frame.0);
                    self.counters.freeze_deduplicated =
                        self.counters.freeze_deduplicated.saturating_add(1);
                    report.blocks_aborted += 1;
                }
                Err(_) => {
                    self.deferred_pin_leases.remove(&frame.0);
                    if let Ok(mut g) = item.cell.lock() {
                        g.state = BlockState::Aborted;
                        g.readiness = Readiness::Failed;
                    }
                    self.frame_cells.remove(&frame.0);
                    report.blocks_aborted += 1;
                }
            }
        }

        // 4b. Complete parked external GPU freezes.
        #[cfg(feature = "cuda")]
        {
            let mut i = 0;
            while i < self.pending_gpu_freezes.len() {
                let item = self.pending_gpu_freezes.swap_remove(i);
                let frame = item.pending.frame();
                let instance = self.caps.instance_ref();
                let poll_res = match &mut self.engine {
                    EngineInner::Cuda(eng) => {
                        eng.poll_external_gpu_write_with_mode(item.pending, item.mode, instance)
                    }
                    EngineInner::Cpu(_) => {
                        self.pending_gpu_freezes.push(item);
                        break;
                    }
                };
                match poll_res {
                    Ok(ExternalWritePoll::Pending(p)) => {
                        self.pending_gpu_freezes
                            .push(PendingGpuFreeze { pending: p, ..item });
                        // Move pushed item back to `i` and advance `i`.
                        let last = self.pending_gpu_freezes.len() - 1;
                        self.pending_gpu_freezes.swap(i, last);
                        i += 1;
                    }
                    Ok(ExternalWritePoll::Published { version, event, .. }) => {
                        if let Ok(mut g) = item.cell.lock() {
                            g.state = BlockState::Published;
                            g.version = Some(version);
                            g.readiness = Readiness::Ready;
                        }
                        item.fence.completed.store(true, Ordering::Release);
                        let weak = Arc::downgrade(&item.fence);
                        drop(item.fence);
                        if weak.strong_count() == 0 {
                            self.free_cuda_events.push(event);
                        } else {
                            self.quarantined_events.push((weak, event));
                        }
                        self.counters.freeze_published =
                            self.counters.freeze_published.saturating_add(1);
                        self.event_ring.push(CacheEvent::Published {
                            arena: item.arena,
                            tier: TierKind::Gpu,
                            key: item.key,
                            version,
                            cold_hint: item.cold_hint,
                        });
                        self.promote_deferred_pins(
                            frame,
                            item.arena,
                            TierKind::Gpu,
                            item.key,
                            Arc::clone(&item.cell),
                        );
                        report.gpu_fences_completed += 1;
                        report.blocks_published += 1;
                    }
                    Ok(ExternalWritePoll::Duplicate { event, .. }) => {
                        self.deferred_pin_leases.remove(&frame.0);
                        if let Ok(mut g) = item.cell.lock() {
                            g.state = BlockState::Aborted;
                            g.readiness = Readiness::Failed;
                        }
                        self.frame_cells.remove(&frame.0);
                        item.fence.completed.store(true, Ordering::Release);
                        let weak = Arc::downgrade(&item.fence);
                        drop(item.fence);
                        if weak.strong_count() == 0 {
                            self.free_cuda_events.push(event);
                        } else {
                            self.quarantined_events.push((weak, event));
                        }
                        self.counters.freeze_deduplicated =
                            self.counters.freeze_deduplicated.saturating_add(1);
                        report.gpu_fences_completed += 1;
                        report.blocks_aborted += 1;
                    }
                    Ok(ExternalWritePoll::Aborted { event, .. }) => {
                        self.deferred_pin_leases.remove(&frame.0);
                        if let Ok(mut g) = item.cell.lock() {
                            g.state = BlockState::Aborted;
                            g.readiness = Readiness::Failed;
                        }
                        self.frame_cells.remove(&frame.0);
                        item.fence.completed.store(true, Ordering::Release);
                        let weak = Arc::downgrade(&item.fence);
                        drop(item.fence);
                        if weak.strong_count() == 0 {
                            self.free_cuda_events.push(event);
                        } else {
                            self.quarantined_events.push((weak, event));
                        }
                        report.gpu_fences_completed += 1;
                        report.blocks_aborted += 1;
                    }
                    Err((e, p)) => {
                        self.pending_gpu_freezes
                            .push(PendingGpuFreeze { pending: p, ..item });
                        return Err(CacheError::from_core(
                            e,
                            "poll_external_gpu_write_with_mode",
                        ));
                    }
                }
            }
        }

        // 4c. Poll device backend (`copy_hop_device`) and NVMe `io_uring` completions.
        {
            let instance = self.caps.instance_ref();
            let gpu_done = with_engine_mut!(&mut self.engine, |eng| {
                eng.poll_gpu_completions(instance)
            })
            .map_err(|(e, _)| CacheError::from_core(e, "poll_gpu_completions"))?;
            report.gpu_fences_completed += gpu_done.events_completed;
        }

        #[cfg(feature = "nvme")]
        {
            // Snapshot whether any in-flight transient NVMe->DRAM fetch already has a
            // cached DRAM replica BEFORE `poll_nvme` publishes the staging frame.
            for entry in self.pending_transients.values_mut() {
                if let TransientKind::NvmeToDram {
                    key: Some(k),
                    had_preexisting,
                    ..
                } = &mut entry.kind
                    && !*had_preexisting
                    && let Some(dram_tid) = self
                        .arenas
                        .get(&entry.arena)
                        .and_then(|a| a.tier_id(TierKind::Dram))
                    && with_engine!(&self.engine, |eng| eng.lookup_tier(*k, dram_tid).is_some())
                {
                    *had_preexisting = true;
                }
            }
            let instance = self.caps.instance_ref();
            let nvme_prog = with_engine_mut!(&mut self.engine, |eng| { eng.poll_nvme(instance) })
                .map_err(|(e, _)| CacheError::from_core(e, "poll_nvme"))?;
            report.nvme_cqes += nvme_prog.completed + nvme_prog.failed;
        }

        // Resolve completed `copy_to_tier_async` entries.
        let mut copy_idx = 0;
        while copy_idx < self.pending_copies.len() {
            let retired = with_engine!(&self.engine, |eng| {
                eng.is_ticket_confirmed(self.pending_copies[copy_idx].ticket)
            });
            if !retired {
                copy_idx += 1;
                continue;
            }
            let op = self.pending_copies.swap_remove(copy_idx);
            let fstate = with_engine!(&self.engine, |eng| eng.frame_state(op.dst_frame));
            let ok = !op.cancelled && fstate == Some(STATE_PUBLISHED);
            if ok {
                let version = op.cell.lock().ok().and_then(|g| g.version);
                if let Ok(mut g) = op.cell.lock() {
                    g.state = BlockState::Published;
                    g.readiness = Readiness::Ready;
                }
                if let Some(v) = version {
                    self.event_ring.push(CacheEvent::Published {
                        arena: op.arena,
                        tier: op.dst_tier,
                        key: op.key,
                        version: v,
                        cold_hint: op.cold_hint,
                    });
                }
                self.promote_deferred_pins(
                    op.dst_frame,
                    op.arena,
                    op.dst_tier,
                    op.key,
                    Arc::clone(&op.cell),
                );
                report.blocks_published += 1;
            } else {
                self.deferred_pin_leases.remove(&op.dst_frame.0);
                if let Ok(mut g) = op.cell.lock() {
                    g.state = BlockState::Aborted;
                    g.readiness = Readiness::Failed;
                }
                self.frame_cells.remove(&op.dst_frame.0);
                if op.cancelled && fstate == Some(STATE_PUBLISHED) {
                    let _ = with_engine_mut!(&mut self.engine, |eng| eng.evict(op.dst_frame));
                }
                report.blocks_aborted += 1;
            }
            if let Some(fence_arc) = op.fence {
                fence_arc.completed.store(true, Ordering::Release);
                #[cfg(feature = "cuda")]
                if let Some(ev) = op.event {
                    let weak = Arc::downgrade(&fence_arc);
                    drop(fence_arc);
                    if weak.strong_count() == 0 {
                        self.free_cuda_events.push(ev);
                    } else {
                        self.quarantined_events.push((weak, ev));
                    }
                }
            } else {
                #[cfg(feature = "cuda")]
                if let Some(ev) = op.event {
                    self.free_cuda_events.push(ev);
                }
            }
            self.event_ring.push(CacheEvent::TransferCompleted {
                id: op.transfer_id,
                arena: op.arena,
                key: Some(op.key),
                dst_tier: op.dst_tier,
                ok,
            });
            report.transfers_completed += 1;
        }

        // 4d. Poll pending transient `fetch_into_async` operations.
        self.poll_pending_transients(&mut report)?;

        // 5. Pump RDMA peers non-blockingly, transmit bound READ_GRANTs, buffer inbound fetches,
        //    and advance async `pull_from_peer_async` handles.
        #[cfg(feature = "rdma")]
        self.poll_rdma_peers(&mut report)?;

        // 6. Reclaim retired `STATE_DRAINING` frames across all tiers.
        let reclaimed = with_engine_mut!(&mut self.engine, |eng| eng.reclaim_all_draining());
        report.blocks_reclaimed += reclaimed;
        self.counters.blocks_reclaimed = self
            .counters
            .blocks_reclaimed
            .saturating_add(reclaimed as u64);

        // 7. Count emitted events.
        report.events_emitted = self.event_ring.next_seq.saturating_sub(start_events) as usize;
        Ok(report)
    }

    fn poll_pending_transients(
        &mut self,
        #[cfg_attr(not(any(feature = "cuda", feature = "nvme")), allow(unused_variables))]
        report: &mut PollReport,
    ) -> Result<(), CacheError> {
        let tids: Vec<TransferId> = self.pending_transients.keys().copied().collect();
        for tid in tids {
            #[cfg_attr(
                not(any(feature = "cuda", feature = "nvme", feature = "rdma")),
                allow(unused_mut)
            )]
            let Some(mut entry) = self.pending_transients.remove(&tid) else {
                continue;
            };
            match entry.kind {
                TransientKind::ImmediateReady => {
                    if !entry.freed {
                        self.pending_transients.insert(tid, entry);
                    }
                }
                #[cfg(feature = "cuda")]
                TransientKind::CudaDevice {
                    src_frame,
                    stream_id,
                    timeline,
                    ticket,
                    event,
                    fence,
                } => {
                    let instance = self.caps.instance_ref();
                    let ready = match &mut self.engine {
                        EngineInner::Cuda(eng) => eng
                            .advance_caller_timeline_event(&event, timeline, ticket, instance)
                            .map_err(|e| {
                                CacheError::from_core(e, "advance_caller_timeline_event")
                            })?,
                        EngineInner::Cpu(_) => true,
                    };
                    if !ready {
                        entry.kind = TransientKind::CudaDevice {
                            src_frame,
                            stream_id,
                            timeline,
                            ticket,
                            event,
                            fence,
                        };
                        self.pending_transients.insert(tid, entry);
                        continue;
                    }
                    report.gpu_fences_completed += 1;
                    report.transfers_completed += 1;
                    if let Some(fence_arc) = fence {
                        fence_arc.completed.store(true, Ordering::Release);
                        let weak = Arc::downgrade(&fence_arc);
                        drop(fence_arc);
                        if weak.strong_count() == 0 {
                            self.free_cuda_events.push(event);
                        } else {
                            self.quarantined_events.push((weak, event));
                        }
                    } else {
                        self.free_cuda_events.push(event);
                    }
                    if !entry.freed {
                        let ok = with_engine_mut!(&mut self.engine, |eng| {
                            eng.unseal_transient_to_mut(entry.frame)
                        })
                        .is_ok();
                        if let Ok(mut g) = entry.readiness.lock() {
                            *g = if ok {
                                Readiness::Ready
                            } else {
                                Readiness::Failed
                            };
                        }
                        self.event_ring.push(CacheEvent::TransferCompleted {
                            id: tid,
                            arena: entry.arena,
                            key: None,
                            dst_tier: entry.tier,
                            ok,
                        });
                        entry.kind = TransientKind::ImmediateReady;
                        self.pending_transients.insert(tid, entry);
                    }
                }
                #[cfg(feature = "nvme")]
                TransientKind::NvmeToDram {
                    staging_frame,
                    ticket,
                    key,
                    had_preexisting,
                } => {
                    let confirmed =
                        with_engine!(&self.engine, |eng| eng.is_ticket_confirmed(ticket));
                    if !confirmed {
                        entry.kind = TransientKind::NvmeToDram {
                            staging_frame,
                            ticket,
                            key,
                            had_preexisting,
                        };
                        self.pending_transients.insert(tid, entry);
                        continue;
                    }
                    report.transfers_completed += 1;
                    let mut ok = false;
                    if !entry.freed {
                        let mut buf = vec![0u8; entry.byte_len];
                        let (instance, shares) = self.caps.instance_and_shares();
                        let read_ok = with_engine_mut!(&mut self.engine, |eng| {
                            eng.read_host_frame(instance, shares, staging_frame, &mut buf)
                        })
                        .is_ok();
                        if read_ok {
                            let instance2 = self.caps.instance_ref();
                            ok = with_engine_mut!(&mut self.engine, |eng| {
                                eng.write_mut_host(instance2, entry.frame, &buf)
                            })
                            .is_ok();
                        }
                        if let Ok(mut g) = entry.readiness.lock() {
                            *g = if ok {
                                Readiness::Ready
                            } else {
                                Readiness::Failed
                            };
                        }
                        self.event_ring.push(CacheEvent::TransferCompleted {
                            id: tid,
                            arena: entry.arena,
                            key: None,
                            dst_tier: entry.tier,
                            ok,
                        });
                    }
                    // Evict temporary NVMe->DRAM staging frame ONLY if it did not replace a
                    // pre-existing cached DRAM replica of the same key.
                    if !had_preexisting {
                        let _ = with_engine_mut!(&mut self.engine, |eng| eng.evict(staging_frame));
                    }
                    if !entry.freed {
                        entry.kind = TransientKind::ImmediateReady;
                        self.pending_transients.insert(tid, entry);
                    }
                }
                #[cfg(feature = "rdma")]
                TransientKind::RemotePull {
                    peer_id,
                    request_id,
                    arena,
                    key,
                    dst_tier,
                    mut pull_started,
                    mut staging_tier,
                    mut had_preexisting,
                    #[cfg(feature = "cuda")]
                    stream,
                    #[cfg(feature = "cuda")]
                    wait_fences,
                } => {
                    let Some(peer_idx) =
                        with_engine!(&self.engine, |eng| eng.find_peer_index(peer_id.0))
                    else {
                        if let Ok(mut g) = entry.readiness.lock() {
                            *g = Readiness::Failed;
                        }
                        entry.failed_error = Some(CacheError::PeerFault {
                            peer: peer_id,
                            detail: "peer disconnected during transient remote pull".to_owned(),
                        });
                        self.event_ring.push(CacheEvent::TransferCompleted {
                            id: tid,
                            arena,
                            key: None,
                            dst_tier,
                            ok: false,
                        });
                        if !entry.freed {
                            entry.kind = TransientKind::ImmediateReady;
                            self.pending_transients.insert(tid, entry);
                        }
                        continue;
                    };
                    if !pull_started {
                        if with_engine_mut!(&mut self.engine, |eng| {
                            eng.take_inbound_miss(peer_idx, request_id, arena)
                        })
                        .unwrap_or(false)
                        {
                            if let Ok(mut g) = entry.readiness.lock() {
                                *g = Readiness::Failed;
                            }
                            entry.failed_error = Some(CacheError::NotFound { arena, key });
                            self.event_ring.push(CacheEvent::TransferCompleted {
                                id: tid,
                                arena,
                                key: None,
                                dst_tier,
                                ok: false,
                            });
                            if !entry.freed {
                                entry.kind = TransientKind::ImmediateReady;
                                self.pending_transients.insert(tid, entry);
                            }
                            continue;
                        }
                        if let Ok(Some(grant)) = with_engine_mut!(&mut self.engine, |eng| {
                            eng.take_inbound_grant(peer_idx, request_id)
                        }) {
                            if entry.freed {
                                let instance = self.caps.instance_ref();
                                let _ = with_engine_mut!(&mut self.engine, |eng| {
                                    eng.discard_peer_grant(peer_idx, grant, instance)
                                });
                                continue;
                            }
                            let arena_rec = self.arenas.get(&arena);
                            let pull_plan = match dst_tier {
                                TierKind::Gpu => {
                                    if arena_rec
                                        .is_some_and(|a| a.gpu_rdma_capable && a.gpu_tier.is_some())
                                    {
                                        arena_rec
                                            .and_then(|a| a.gpu_tier)
                                            .map(|tid| (tid, PullTarget::GpuGdr, TierKind::Gpu))
                                    } else if arena_rec.is_some_and(|a| {
                                        a.dram_rdma_capable && a.dram_tier.is_some()
                                    }) {
                                        arena_rec
                                            .and_then(|a| a.dram_tier)
                                            .map(|tid| (tid, PullTarget::Host, TierKind::Dram))
                                    } else {
                                        None
                                    }
                                }
                                TierKind::Dram => {
                                    if arena_rec.is_some_and(|a| {
                                        a.dram_rdma_capable && a.dram_tier.is_some()
                                    }) {
                                        arena_rec
                                            .and_then(|a| a.dram_tier)
                                            .map(|tid| (tid, PullTarget::Host, TierKind::Dram))
                                    } else {
                                        None
                                    }
                                }
                                TierKind::Nvme => None,
                            };
                            let Some((dst_tid, target, st_tier)) = pull_plan else {
                                let instance = self.caps.instance_ref();
                                let _ = with_engine_mut!(&mut self.engine, |eng| {
                                    eng.discard_peer_grant(peer_idx, grant, instance)
                                });
                                if let Ok(mut g) = entry.readiness.lock() {
                                    *g = Readiness::Failed;
                                }
                                entry.failed_error = Some(CacheError::Unsupported {
                                    detail: format!(
                                        "tier {dst_tier:?} has no RDMA-capable target on arena {}",
                                        arena.0
                                    ),
                                });
                                self.event_ring.push(CacheEvent::TransferCompleted {
                                    id: tid,
                                    arena,
                                    key: None,
                                    dst_tier,
                                    ok: false,
                                });
                                entry.kind = TransientKind::ImmediateReady;
                                self.pending_transients.insert(tid, entry);
                                continue;
                            };
                            had_preexisting = with_engine!(&self.engine, |eng| {
                                eng.lookup_tier(key, dst_tid).is_some()
                            });
                            let instance = self.caps.instance_ref();
                            match with_engine_mut!(&mut self.engine, |eng| {
                                eng.start_pull_from_grant(
                                    peer_idx, request_id, arena, key, dst_tid, target, grant,
                                    instance,
                                )
                            }) {
                                Ok(()) => {
                                    pull_started = true;
                                    staging_tier = Some(st_tier);
                                }
                                Err(e) => {
                                    if let Ok(mut g) = entry.readiness.lock() {
                                        *g = Readiness::Failed;
                                    }
                                    entry.failed_error = Some(CacheError::from_core(
                                        e,
                                        "start_pull_from_grant(transient)",
                                    ));
                                    self.event_ring.push(CacheEvent::TransferCompleted {
                                        id: tid,
                                        arena,
                                        key: None,
                                        dst_tier,
                                        ok: false,
                                    });
                                    entry.kind = TransientKind::ImmediateReady;
                                    self.pending_transients.insert(tid, entry);
                                    continue;
                                }
                            }
                        }
                    }
                    entry.kind = TransientKind::RemotePull {
                        peer_id,
                        request_id,
                        arena,
                        key,
                        dst_tier,
                        pull_started,
                        staging_tier,
                        had_preexisting,
                        #[cfg(feature = "cuda")]
                        stream,
                        #[cfg(feature = "cuda")]
                        wait_fences,
                    };
                    self.pending_transients.insert(tid, entry);
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "rdma")]
    fn poll_rdma_peers(&mut self, report: &mut PollReport) -> Result<(), CacheError> {
        let peer_count = with_engine!(&self.engine, |eng| eng.peer_count());
        if peer_count == 0 {
            return Ok(());
        }
        let mut replenish_tokens: Vec<Tracked<EventSourceToken>> = Vec::new();
        for _ in 0..peer_count * 4 {
            replenish_tokens.push(self.caps.mint_rdma());
        }
        let instance = self.caps.instance_ref();
        let progress = with_engine_mut!(&mut self.engine, |eng| {
            eng.pump_all_peers_nonblocking(true, &mut replenish_tokens, instance)
        })
        .map_err(|e| CacheError::from_core(e, "pump_all_peers_nonblocking"))?;
        report.rdma_cqes += progress.cq_processed;

        // Buffer inbound remote fetches without auto-serving or auto-rejecting.
        for p_idx in 0..peer_count {
            let Some(peer_node) = with_engine!(&self.engine, |eng| eng.peer_node(p_idx)) else {
                continue;
            };
            let peer_id = PeerId(peer_node);
            if let Ok(reqs) =
                with_engine_mut!(&mut self.engine, |eng| eng.take_inbound_fetches(p_idx))
            {
                for (request_id, arena, key) in reqs {
                    self.inbound_fetches.push_back(InboundFetch {
                        peer: peer_id,
                        request_id,
                        arena,
                        key,
                    });
                    report.inbound_fetches_queued += 1;
                }
            }
        }

        // Advance `AwaitingGrant` cached pulls into `InFlight` RDMA READs (or Miss/TierFull).
        let pull_ids: Vec<TransferId> = self.pending_pulls.keys().copied().collect();
        for tid in pull_ids {
            let Some(state) = self.pending_pulls.remove(&tid) else {
                continue;
            };
            match state {
                PullState::AwaitingGrant {
                    peer_id,
                    request_id,
                    arena,
                    key,
                    dst_tier,
                    cold_hint,
                } => {
                    let Some(peer_idx) =
                        with_engine!(&self.engine, |eng| eng.find_peer_index(peer_id.0))
                    else {
                        self.pending_pulls.insert(
                            tid,
                            PullState::Resolved(PullPoll::Failed(CacheError::PeerFault {
                                peer: peer_id,
                                detail: "peer disconnected while awaiting READ_GRANT".to_owned(),
                            })),
                        );
                        continue;
                    };
                    if with_engine_mut!(&mut self.engine, |eng| {
                        eng.take_inbound_miss(peer_idx, request_id, arena)
                    })
                    .unwrap_or(false)
                    {
                        self.counters.remote_pull_misses =
                            self.counters.remote_pull_misses.saturating_add(1);
                        self.pending_pulls
                            .insert(tid, PullState::Resolved(PullPoll::Miss));
                        self.event_ring.push(CacheEvent::TransferCompleted {
                            id: tid,
                            arena,
                            key: Some(key),
                            dst_tier,
                            ok: false,
                        });
                        continue;
                    }
                    if let Ok(Some(grant)) = with_engine_mut!(&mut self.engine, |eng| {
                        eng.take_inbound_grant(peer_idx, request_id)
                    }) {
                        let dst_tid_opt = if self.tier_rdma_capable(arena, dst_tier) {
                            self.arenas.get(&arena).and_then(|a| a.tier_id(dst_tier))
                        } else {
                            None
                        };
                        let Some(dst_tid) = dst_tid_opt else {
                            let instance = self.caps.instance_ref();
                            let _ = with_engine_mut!(&mut self.engine, |eng| {
                                eng.discard_peer_grant(peer_idx, grant, instance)
                            });
                            self.pending_pulls.insert(
                                tid,
                                PullState::Resolved(PullPoll::Failed(CacheError::Unsupported {
                                    detail: format!(
                                        "tier {dst_tier:?} on arena {} is not RDMA-capable",
                                        arena.0
                                    ),
                                })),
                            );
                            continue;
                        };
                        let target = match dst_tier {
                            TierKind::Gpu => PullTarget::GpuGdr,
                            _ => PullTarget::Host,
                        };
                        let instance = self.caps.instance_ref();
                        match with_engine_mut!(&mut self.engine, |eng| {
                            eng.start_pull_from_grant(
                                peer_idx, request_id, arena, key, dst_tid, target, grant, instance,
                            )
                        }) {
                            Ok(()) => {
                                self.pending_pulls.insert(
                                    tid,
                                    PullState::InFlight {
                                        peer_id,
                                        request_id,
                                        dst_tier,
                                        cold_hint,
                                    },
                                );
                            }
                            Err(CoreError::CapacityExhausted) => {
                                let err = self.make_tier_full(arena, dst_tier);
                                self.pending_pulls
                                    .insert(tid, PullState::Resolved(PullPoll::Failed(err)));
                                self.event_ring.push(CacheEvent::TransferCompleted {
                                    id: tid,
                                    arena,
                                    key: Some(key),
                                    dst_tier,
                                    ok: false,
                                });
                            }
                            Err(e) => {
                                self.pending_pulls.insert(
                                    tid,
                                    PullState::Resolved(PullPoll::Failed(CacheError::from_core(
                                        e,
                                        "start_pull_from_grant",
                                    ))),
                                );
                            }
                        }
                    } else {
                        self.pending_pulls.insert(
                            tid,
                            PullState::AwaitingGrant {
                                peer_id,
                                request_id,
                                arena,
                                key,
                                dst_tier,
                                cold_hint,
                            },
                        );
                    }
                }
                other => {
                    self.pending_pulls.insert(tid, other);
                }
            }
        }

        // Complete ready RDMA READs (includes mandatory GDR BAR1 visibility flush inside `CacheEngine`).
        for p_idx in 0..peer_count {
            let Some(peer_node) = with_engine!(&self.engine, |eng| eng.peer_node(p_idx)) else {
                continue;
            };
            let peer_id = PeerId(peer_node);
            // Refresh pre-existing residency BEFORE `try_complete_ready_pulls` publishes pulled frames
            // so transient remote fetches never destroy a pre-existing cached replica of the same key.
            for entry in self.pending_transients.values_mut() {
                if let TransientKind::RemotePull {
                    peer_id: p,
                    arena: a,
                    key: k,
                    staging_tier: Some(st_tier),
                    had_preexisting,
                    ..
                } = &mut entry.kind
                    && *p == peer_id
                    && !*had_preexisting
                    && let Some(st_tid) = self.arenas.get(a).and_then(|rec| rec.tier_id(*st_tier))
                    && with_engine!(&self.engine, |eng| eng.lookup_tier(*k, st_tid).is_some())
                {
                    *had_preexisting = true;
                }
            }
            let instance = self.caps.instance_ref();
            let completed = with_engine_mut!(&mut self.engine, |eng| {
                eng.try_complete_ready_pulls(p_idx, instance)
            })
            .map_err(|e| CacheError::from_core(e, "try_complete_ready_pulls"))?;

            for (req_id, arena, key, outcome) in completed {
                report.transfers_completed += 1;
                // Match cached pull handle if present.
                let matched_tid = self.pending_pulls.iter().find_map(|(&tid, st)| match st {
                    PullState::InFlight {
                        peer_id: p,
                        request_id: r,
                        ..
                    } if *p == peer_id && *r == req_id => Some(tid),
                    _ => None,
                });
                if let Some(tid) = matched_tid {
                    if let Some(PullState::InFlight {
                        dst_tier,
                        cold_hint,
                        ..
                    }) = self.pending_pulls.remove(&tid)
                    {
                        match outcome {
                            FetchOutcome::Hit { frame, version, .. } => {
                                self.counters.remote_pull_hits =
                                    self.counters.remote_pull_hits.saturating_add(1);
                                self.event_ring.push(CacheEvent::Published {
                                    arena,
                                    tier: dst_tier,
                                    key,
                                    version,
                                    cold_hint,
                                });
                                self.event_ring.push(CacheEvent::TransferCompleted {
                                    id: tid,
                                    arena,
                                    key: Some(key),
                                    dst_tier,
                                    ok: true,
                                });
                                report.blocks_published += 1;
                                let resolved =
                                    match self.pin_existing_frame(arena, dst_tier, key, frame) {
                                        Ok(bref) => PullPoll::Hit(bref),
                                        Err(e) => PullPoll::Failed(e),
                                    };
                                self.pending_pulls
                                    .insert(tid, PullState::Resolved(resolved));
                            }
                            FetchOutcome::Miss => {
                                self.counters.remote_pull_misses =
                                    self.counters.remote_pull_misses.saturating_add(1);
                                self.event_ring.push(CacheEvent::TransferCompleted {
                                    id: tid,
                                    arena,
                                    key: Some(key),
                                    dst_tier,
                                    ok: false,
                                });
                                self.pending_pulls
                                    .insert(tid, PullState::Resolved(PullPoll::Miss));
                            }
                        }
                    }
                    continue;
                }

                // Otherwise match transient `RemotePull` targeting a `MutBlock`.
                let matched_trans =
                    self.pending_transients
                        .iter()
                        .find_map(|(&tid, t)| match &t.kind {
                            TransientKind::RemotePull {
                                peer_id: p,
                                request_id: r,
                                ..
                            } if *p == peer_id && *r == req_id => Some(tid),
                            _ => None,
                        });
                if let Some(tid) = matched_trans
                    && let Some(mut entry) = self.pending_transients.remove(&tid)
                {
                    let (had_preexisting, remote_stream, remote_fences) =
                        match std::mem::replace(&mut entry.kind, TransientKind::ImmediateReady) {
                            TransientKind::RemotePull {
                                had_preexisting,
                                #[cfg(feature = "cuda")]
                                stream,
                                #[cfg(feature = "cuda")]
                                wait_fences,
                                ..
                            } => {
                                #[cfg(feature = "cuda")]
                                let cuda_opts = (stream, wait_fences);
                                #[cfg(not(feature = "cuda"))]
                                let cuda_opts: (
                                    Option<StreamId>,
                                    Vec<EventFence>,
                                ) = (None, Vec::new());
                                (had_preexisting, cuda_opts.0, cuda_opts.1)
                            }
                            _ => (false, None, Vec::new()),
                        };
                    #[cfg(not(feature = "cuda"))]
                    let _ = (&remote_stream, &remote_fences);
                    match outcome {
                        FetchOutcome::Hit { frame, .. } => {
                            if entry.freed {
                                if !had_preexisting {
                                    let _ =
                                        with_engine_mut!(&mut self.engine, |eng| eng.evict(frame));
                                }
                                continue;
                            }
                            if entry.tier == TierKind::Dram {
                                let mut copied = false;
                                let mut buf = vec![0u8; entry.byte_len];
                                let (instance, shares) = self.caps.instance_and_shares();
                                if with_engine_mut!(&mut self.engine, |eng| {
                                    eng.read_host_frame(instance, shares, frame, &mut buf)
                                })
                                .is_ok()
                                {
                                    let instance2 = self.caps.instance_ref();
                                    copied = with_engine_mut!(&mut self.engine, |eng| {
                                        eng.write_mut_host(instance2, entry.frame, &buf)
                                    })
                                    .is_ok();
                                }
                                if !had_preexisting {
                                    let _ =
                                        with_engine_mut!(&mut self.engine, |eng| eng.evict(frame));
                                }
                                if let Ok(mut g) = entry.readiness.lock() {
                                    *g = if copied {
                                        Readiness::Ready
                                    } else {
                                        Readiness::Failed
                                    };
                                }
                                self.event_ring.push(CacheEvent::TransferCompleted {
                                    id: tid,
                                    arena,
                                    key: None,
                                    dst_tier: entry.tier,
                                    ok: copied,
                                });
                                entry.kind = TransientKind::ImmediateReady;
                                self.pending_transients.insert(tid, entry);
                            } else if entry.tier == TierKind::Gpu {
                                #[cfg(feature = "cuda")]
                                {
                                    let target_stream = remote_stream.or(self.internal_cuda_stream);
                                    let wait_res = match target_stream {
                                        Some(sid) => self.stream_wait_fences(sid, &remote_fences),
                                        None => Ok(()),
                                    };
                                    let copy_launched = match (wait_res, target_stream) {
                                        (Err(e), _) => Some(Err(e)),
                                        (Ok(()), Some(stream_id)) => {
                                            let ev_res = self.pop_or_create_cuda_event();
                                            Some(ev_res.and_then(|mut event| {
                                                let Some(mut rec) =
                                                    self.cuda_streams.remove(&stream_id)
                                                else {
                                                    self.free_cuda_events.push(event);
                                                    return Err(CacheError::InvalidArgument {
                                                        detail: format!(
                                                            "unregistered CUDA StreamId({})",
                                                            stream_id.0
                                                        ),
                                                    });
                                                };
                                                let (instance, shares) =
                                                    self.caps.instance_and_shares();
                                                let copy_res = match &mut self.engine {
                                                    EngineInner::Cuda(eng) => eng
                                                        .copy_into_mut_device(
                                                            instance,
                                                            shares,
                                                            frame,
                                                            entry.frame,
                                                            &mut rec.stream,
                                                            rec.timeline,
                                                        ),
                                                    EngineInner::Cpu(_) => {
                                                        Err(CoreError::UnsupportedTier)
                                                    }
                                                };
                                                let copy_ticket = match copy_res {
                                                    Ok((t, _)) => t,
                                                    Err(e) => {
                                                        self.cuda_streams.insert(stream_id, rec);
                                                        self.free_cuda_events.push(event);
                                                        return Err(CacheError::from_core(
                                                            e,
                                                            "copy_into_mut_device(remote->gpu)",
                                                        ));
                                                    }
                                                };
                                                let fence_res = match &mut self.engine {
                                                    EngineInner::Cuda(eng) => eng
                                                        .record_caller_stream_fence(
                                                            &mut rec.stream,
                                                            rec.timeline,
                                                            &mut event,
                                                            instance,
                                                        ),
                                                    EngineInner::Cpu(_) => {
                                                        Err(CoreError::UnsupportedTier)
                                                    }
                                                };
                                                let timeline = rec.timeline;
                                                self.cuda_streams.insert(stream_id, rec);
                                                let event_ticket = match fence_res {
                                                    Ok(t) => t,
                                                    Err(e) => {
                                                        self.free_cuda_events.push(event);
                                                        let _ = with_engine_mut!(
                                                            &mut self.engine,
                                                            |eng| {
                                                                eng.abort_sealing(
                                                                    entry.frame,
                                                                    copy_ticket,
                                                                )
                                                            }
                                                        );
                                                        return Err(CacheError::from_core(
                                                            e,
                                                            "record_caller_stream_fence(remote->gpu)",
                                                        ));
                                                    }
                                                };
                                                let fid = self.next_fence_id;
                                                self.next_fence_id =
                                                    self.next_fence_id.saturating_add(1);
                                                let raw = std::num::NonZeroUsize::new(
                                                    event.raw_handle(),
                                                );
                                                let fence = EventFence::new(self.cache_id, fid, raw);
                                                if let Ok(mut g) = entry.readiness.lock() {
                                                    *g = Readiness::GpuInFlight(fence.clone());
                                                }
                                                entry.kind = TransientKind::CudaDevice {
                                                    src_frame: frame,
                                                    stream_id,
                                                    timeline,
                                                    ticket: event_ticket,
                                                    event,
                                                    fence: Some(fence.0),
                                                };
                                                Ok(())
                                            }))
                                        }
                                        (Ok(()), None) => None,
                                    };
                                    // Unlink the temporary pulled frame ONLY when it did not
                                    // replace a pre-existing cached replica; Observed Reclamation
                                    // keeps it alive until `copy_into_mut_device`'s read ticket retires.
                                    if !had_preexisting {
                                        let _ = with_engine_mut!(&mut self.engine, |eng| {
                                            eng.evict(frame)
                                        });
                                    }
                                    match copy_launched {
                                        Some(Ok(())) => {
                                            self.pending_transients.insert(tid, entry);
                                        }
                                        Some(Err(err)) => {
                                            entry.failed_error = Some(err);
                                            if let Ok(mut g) = entry.readiness.lock() {
                                                *g = Readiness::Failed;
                                            }
                                            self.event_ring.push(CacheEvent::TransferCompleted {
                                                id: tid,
                                                arena,
                                                key: None,
                                                dst_tier: entry.tier,
                                                ok: false,
                                            });
                                            entry.kind = TransientKind::ImmediateReady;
                                            self.pending_transients.insert(tid, entry);
                                        }
                                        None => {
                                            entry.failed_error = Some(CacheError::Unsupported {
                                                detail: "GPU remote transient pull requires CUDA device config".to_owned(),
                                            });
                                            if let Ok(mut g) = entry.readiness.lock() {
                                                *g = Readiness::Failed;
                                            }
                                            self.event_ring.push(CacheEvent::TransferCompleted {
                                                id: tid,
                                                arena,
                                                key: None,
                                                dst_tier: entry.tier,
                                                ok: false,
                                            });
                                            entry.kind = TransientKind::ImmediateReady;
                                            self.pending_transients.insert(tid, entry);
                                        }
                                    }
                                }
                                #[cfg(not(feature = "cuda"))]
                                {
                                    if !had_preexisting {
                                        let _ = with_engine_mut!(&mut self.engine, |eng| {
                                            eng.evict(frame)
                                        });
                                    }
                                    entry.failed_error = Some(CacheError::Unsupported {
                                        detail:
                                            "GPU remote transient pull requires the `cuda` feature"
                                                .to_owned(),
                                    });
                                    if let Ok(mut g) = entry.readiness.lock() {
                                        *g = Readiness::Failed;
                                    }
                                    self.event_ring.push(CacheEvent::TransferCompleted {
                                        id: tid,
                                        arena,
                                        key: None,
                                        dst_tier: entry.tier,
                                        ok: false,
                                    });
                                    entry.kind = TransientKind::ImmediateReady;
                                    self.pending_transients.insert(tid, entry);
                                }
                            } else {
                                if !had_preexisting {
                                    let _ =
                                        with_engine_mut!(&mut self.engine, |eng| eng.evict(frame));
                                }
                                if let Ok(mut g) = entry.readiness.lock() {
                                    *g = Readiness::Failed;
                                }
                                self.event_ring.push(CacheEvent::TransferCompleted {
                                    id: tid,
                                    arena,
                                    key: None,
                                    dst_tier: entry.tier,
                                    ok: false,
                                });
                                entry.kind = TransientKind::ImmediateReady;
                                self.pending_transients.insert(tid, entry);
                            }
                        }
                        FetchOutcome::Miss => {
                            entry.failed_error = Some(CacheError::NotFound { arena, key });
                            if let Ok(mut g) = entry.readiness.lock() {
                                *g = Readiness::Failed;
                            }
                            self.event_ring.push(CacheEvent::TransferCompleted {
                                id: tid,
                                arena,
                                key: None,
                                dst_tier: entry.tier,
                                ok: false,
                            });
                            if !entry.freed {
                                entry.kind = TransientKind::ImmediateReady;
                                self.pending_transients.insert(tid, entry);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Create a fresh independent consumer cursor positioned at the current head of the event ring.
    pub fn event_cursor(&self) -> EventCursor {
        self.event_ring.cursor()
    }

    /// Non-destructively read events emitted since `cursor`, advancing `cursor` in place.
    pub fn read_events(
        &self,
        cursor: &mut EventCursor,
        out: &mut Vec<CacheEvent>,
    ) -> EventReadResult {
        self.event_ring.read(cursor, out)
    }

    /// Full deterministic key + pinned-state snapshot for lag recovery (zero `FrameId` exposure).
    pub fn snapshot_resident(&self, arena: ArenaId, tier: TierKind, out: &mut Vec<ResidentEntry>) {
        let Some((_, first, count)) = self.arenas.get(&arena).and_then(|a| a.tier_range(tier))
        else {
            return;
        };
        with_engine!(&self.engine, |eng| {
            let core = eng.core();
            for offset in 0..count {
                let frame = FrameId(first + offset);
                if let Some(meta) = core.frame_meta(frame)
                    && meta.state == STATE_PUBLISHED
                    && let Some(key) = core.frame_bound_key(frame)
                {
                    let pinned = meta.active_local_reads > 0
                        || meta.active_fenced_leases > 0
                        || self.active_frame_leases.contains_key(&frame.0);
                    out.push(ResidentEntry { key, pinned });
                }
            }
        });
    }

    // -------------------------------------------------------------------------
    // 9. Introspection & Single-Arena View
    // -------------------------------------------------------------------------

    #[inline]
    pub fn node_id(&self) -> u64 {
        self.node_id
    }

    /// Instantaneous per-`(arena, tier)` occupancy statistics.
    pub fn tier_stats(&self, arena: ArenaId, tier: TierKind) -> Option<TierStats> {
        let rec = self.arenas.get(&arena)?;
        let (_, first, count) = rec.tier_range(tier)?;
        let mut stats = TierStats {
            total_blocks: count,
            reserved_prefix_blocks: 0,
            block_size: rec.block_size,
            ..TierStats::default()
        };
        let queued_free_mut: BTreeMap<u32, bool> = self
            .return_queue
            .lock()
            .map(|ops| {
                let mut m = BTreeMap::new();
                for op in ops.iter() {
                    if let ReturnOp::FreeMut { frame, drop_stream } = *op {
                        let fenced =
                            drop_stream.is_some() || self.has_unretired_virtual_watermarks(frame);
                        m.insert(frame.0, fenced);
                    }
                }
                m
            })
            .unwrap_or_default();
        with_engine!(&self.engine, |eng| {
            let core = eng.core();
            for offset in 0..count {
                let frame = FrameId(first + offset);
                if let Some(meta) = core.frame_meta(frame) {
                    if (meta.flags & FLAG_RESERVED) != 0 {
                        stats.reserved_prefix_blocks += 1;
                        continue;
                    }
                    let deferred_virtual_free = self.pending_virtual_frees.contains(&frame);
                    let cancelled_virtual = self
                        .pending_host_freezes
                        .iter()
                        .any(|p| p.cancelled && p.reservation.frame() == frame);
                    match meta.state {
                        STATE_EMPTY => stats.free_blocks += 1,
                        STATE_MUTABLE if deferred_virtual_free => stats.draining_blocks += 1,
                        STATE_MUTABLE => match queued_free_mut.get(&frame.0).copied() {
                            Some(true) => stats.draining_blocks += 1,
                            Some(false) => stats.free_blocks += 1,
                            None => stats.mutable_blocks += 1,
                        },
                        STATE_SEALING if cancelled_virtual => stats.draining_blocks += 1,
                        STATE_SEALING => stats.sealing_blocks += 1,
                        STATE_PUBLISHED => stats.published_blocks += 1,
                        STATE_DRAINING => stats.draining_blocks += 1,
                        _ => {}
                    }
                    if meta.active_local_reads > 0
                        || meta.active_fenced_leases > 0
                        || self.active_frame_leases.contains_key(&frame.0)
                        || self.deferred_pin_leases.contains_key(&frame.0)
                    {
                        stats.pinned_blocks += 1;
                    }
                }
            }
        });
        Some(stats)
    }

    /// Returns registered `(ArenaId, TierKind)` pairs configured on this cache.
    pub fn configured_arena_tiers(&self) -> Vec<(ArenaId, TierKind)> {
        let mut out = Vec::new();
        for rec in self.arenas.values() {
            if rec.gpu_tier.is_some() {
                out.push((rec.id, TierKind::Gpu));
            }
            if rec.dram_tier.is_some() {
                out.push((rec.id, TierKind::Dram));
            }
            if rec.nvme_tier.is_some() {
                out.push((rec.id, TierKind::Nvme));
            }
        }
        out
    }

    /// Returns the arena's Host DRAM slab descriptor, if configured.
    pub fn host_slab_region(&self, arena: ArenaId) -> Option<HostSlabRegion> {
        let rec = self.arenas.get(&arena)?;
        rec.dram_tier?;
        with_engine!(&self.engine, |eng| {
            let host = eng.host_for_arena(arena)?;
            let slice = host.frame_slice(host.first_frame());
            let base_addr = HostAddr::new(slice.addr())?;
            let byte_len = rec.block_size.checked_mul(rec.dram_num_blocks as usize)?;
            Some(HostSlabRegion {
                arena,
                base_addr,
                byte_len,
                block_size: rec.block_size,
                num_blocks: rec.dram_num_blocks,
            })
        })
    }

    /// Returns whether `(arena, tier)` has an active RDMA MemoryRegion registered on the hub.
    pub fn tier_rdma_capable(&self, arena: ArenaId, tier: TierKind) -> bool {
        #[cfg(feature = "rdma")]
        if self.rdma_hub.is_some()
            && let Some(rec) = self.arenas.get(&arena)
        {
            return match tier {
                TierKind::Gpu => rec.gpu_rdma_capable && rec.gpu_tier.is_some(),
                TierKind::Dram => rec.dram_rdma_capable && rec.dram_tier.is_some(),
                TierKind::Nvme => false,
            };
        }
        let _ = (arena, tier);
        false
    }

    /// Returns `true` if `(arena, tier)` currently has hardware-in-flight `Sealing` work,
    /// deferred virtual frees, queued handle drops, or unpinned `Draining` frames (waiting
    /// only on hardware fence retirement or remote lease revocation) that `poll()` can advance.
    ///
    /// Returns `false` for `Draining` frames that remain locally pinned by live `BlockRef`s so
    /// polling loops never spin indefinitely waiting on caller-held pins.
    pub fn has_reclaimable_in_flight(&self, arena: ArenaId, tier: TierKind) -> bool {
        if self.return_queue.lock().is_ok_and(|ops| !ops.is_empty()) {
            return true;
        }
        let Some((_, first, count)) = self.arenas.get(&arena).and_then(|a| a.tier_range(tier))
        else {
            return false;
        };
        with_engine!(&self.engine, |eng| {
            let core = eng.core();
            for offset in 0..count {
                let frame = FrameId(first + offset);
                let Some(meta) = core.frame_meta(frame) else {
                    continue;
                };
                if (meta.flags & FLAG_RESERVED) != 0 {
                    continue;
                }
                match meta.state {
                    STATE_SEALING => return true,
                    STATE_DRAINING
                        if meta.active_local_reads == 0
                            && !self.active_frame_leases.contains_key(&frame.0) =>
                    {
                        return true;
                    }
                    STATE_MUTABLE if self.pending_virtual_frees.contains(&frame) => return true,
                    _ => {}
                }
            }
            false
        })
    }

    #[inline]
    pub fn counters(&self) -> CacheCounters {
        self.counters
    }

    /// Single-arena ergonomic view eliminating repeated `ArenaId` arguments.
    pub fn arena(&mut self, id: ArenaId) -> ArenaView<'_> {
        ArenaView { cache: self, id }
    }

    /// Ergonomic view over [`ArenaId::DEFAULT`].
    pub fn default_arena(&mut self) -> ArenaView<'_> {
        self.arena(ArenaId::DEFAULT)
    }

    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    fn drain_return_queue(&mut self) {
        let ops: Vec<ReturnOp> = match self.return_queue.lock() {
            Ok(mut guard) if !guard.is_empty() => std::mem::take(&mut *guard),
            _ => return,
        };
        for op in ops {
            match op {
                ReturnOp::FreeMut { frame, drop_stream } => {
                    let fence = match drop_stream {
                        Some(s) => FreeFence::OnStream(s),
                        None => FreeFence::None,
                    };
                    let ticket = self
                        .resolve_free_fence_ticket(frame, fence)
                        .unwrap_or(Ticket::NONE);
                    if self.has_unretired_virtual_watermarks(frame) {
                        if !self.pending_virtual_frees.contains(&frame) {
                            self.pending_virtual_frees.push(frame);
                        }
                    } else {
                        let _ = with_engine_mut!(&mut self.engine, |eng| {
                            eng.free_mut(frame, ticket)
                        });
                    }
                }
                ReturnOp::FreeInFlight {
                    frame,
                    transfer_id,
                    drop_stream,
                } => {
                    let fence = match drop_stream {
                        Some(s) => FreeFence::OnStream(s),
                        None => FreeFence::None,
                    };
                    let ticket = self
                        .resolve_free_fence_ticket(frame, fence)
                        .unwrap_or(Ticket::NONE);
                    if let Some(entry) = self.pending_transients.get_mut(&transfer_id) {
                        entry.freed = true;
                    }
                    let state = with_engine!(&self.engine, |eng| eng.frame_state(frame));
                    if state == Some(STATE_SEALING) {
                        let _ = with_engine_mut!(&mut self.engine, |eng| {
                            eng.abort_sealing(frame, ticket)
                        });
                    } else if state == Some(STATE_MUTABLE) {
                        let _ = with_engine_mut!(&mut self.engine, |eng| {
                            eng.free_mut(frame, ticket)
                        });
                    }
                }
                ReturnOp::ReleaseBlockRef { frame, lease_id } => {
                    self.lease_id_to_frame.remove(&lease_id);
                    let mut remove_deferred = false;
                    if let Some(set) = self.deferred_pin_leases.get_mut(&frame.0) {
                        set.remove(&lease_id);
                        if set.is_empty() {
                            remove_deferred = true;
                        }
                    }
                    if remove_deferred {
                        self.deferred_pin_leases.remove(&frame.0);
                    }
                    let mut remove_frame_lease = false;
                    if let Some(active) = self.active_frame_leases.get_mut(&frame.0) {
                        active.lease_ids.remove(&lease_id);
                        if active.lease_ids.is_empty() {
                            remove_frame_lease = true;
                        }
                    }
                    if remove_frame_lease
                        && let Some(active) = self.active_frame_leases.remove(&frame.0)
                    {
                        let instance = self.caps.instance_ref();
                        let _ = with_engine_mut!(&mut self.engine, |eng| {
                            eng.release_lease(instance, active.handle, active.cap, Ticket::NONE)
                        });
                        self.event_ring.push(CacheEvent::Unpinned {
                            arena: active.arena,
                            tier: active.tier,
                            key: active.key,
                        });
                    }
                }
            }
        }
    }

    fn make_tier_full(&self, arena: ArenaId, tier: TierKind) -> CacheError {
        let stats = self.tier_stats(arena, tier).unwrap_or_default();
        CacheError::TierFull {
            arena,
            tier,
            free: stats.free_blocks,
            draining: stats.draining_blocks,
            pinned: stats.pinned_blocks,
            sealing: stats.sealing_blocks,
        }
    }

    fn try_pin_existing(
        &mut self,
        arena: ArenaId,
        key: ObjectKey,
        tier: TierKind,
    ) -> Option<BlockRef> {
        let rec = self.arenas.get(&arena)?;
        let tid = rec.tier_id(tier)?;
        let block_size = rec.block_size;

        // 1. Check Published entry in `Catalog`.
        if let Some((frame, _version)) = with_engine!(&self.engine, |eng| eng.lookup_tier(key, tid))
        {
            return self.pin_existing_frame(arena, tier, key, frame).ok();
        }

        // 2. Check parked GPU Sealing write (`pending_gpu_freezes`).
        #[cfg(feature = "cuda")]
        if tier == TierKind::Gpu
            && let Some(p) = self
                .pending_gpu_freezes
                .iter()
                .find(|p| p.arena == arena && p.key == key && p.pending.will_publish())
        {
            let frame = p.pending.frame();
            let cell = Arc::clone(&p.cell);
            return self
                .make_sealing_or_pinned_ref(frame, arena, tier, key, block_size, cell)
                .ok();
        }

        // 3. Check virtual-stream Sealing host write (`pending_host_freezes`).
        if tier == TierKind::Dram
            && let Some(p) = self
                .pending_host_freezes
                .iter()
                .find(|p| !p.cancelled && p.arena == arena && p.key == key)
        {
            let frame = p.reservation.frame();
            let cell = Arc::clone(&p.cell);
            return self
                .make_sealing_or_pinned_ref(frame, arena, tier, key, block_size, cell)
                .ok();
        }

        // 4. Check pending cross-tier copy (`pending_copies`).
        if let Some(p) = self
            .pending_copies
            .iter()
            .find(|p| !p.cancelled && p.arena == arena && p.key == key && p.dst_tier == tier)
        {
            let frame = p.dst_frame;
            let cell = Arc::clone(&p.cell);
            return self
                .make_sealing_or_pinned_ref(frame, arena, tier, key, block_size, cell)
                .ok();
        }

        None
    }

    fn frame_slot_and_addrs(
        &self,
        arena: ArenaId,
        tier: TierKind,
        frame: FrameId,
    ) -> Result<(u32, Option<DeviceAddr>, Option<HostAddr>, usize), CacheError> {
        let Some(rec) = self.arenas.get(&arena) else {
            return Err(CacheError::InvalidArgument {
                detail: format!("unknown ArenaId({})", arena.0),
            });
        };
        let Some((_, first, count)) = rec.tier_range(tier) else {
            return Err(CacheError::Unsupported {
                detail: format!("tier {tier:?} not configured on arena {}", arena.0),
            });
        };
        if frame.0 < first || frame.0 - first >= count {
            return Err(CacheError::InvalidArgument {
                detail: format!(
                    "frame {} out of bounds for arena {} {tier:?}",
                    frame.0, arena.0
                ),
            });
        }
        let slot_index = frame.0 - first;
        let (device_addr, host_addr) = match tier {
            TierKind::Gpu => {
                let daddr = with_engine!(&self.engine, |eng| {
                    eng.device_frame_slice(frame)
                        .and_then(|s| DeviceAddr::new(s.device_addr() as u64))
                });
                (daddr, None)
            }
            TierKind::Dram => {
                let haddr = with_engine!(&self.engine, |eng| {
                    eng.host_for_arena(arena)
                        .and_then(|h| HostAddr::new(h.frame_slice(frame).addr()))
                });
                (None, haddr)
            }
            TierKind::Nvme => (None, None),
        };
        Ok((slot_index, device_addr, host_addr, rec.block_size))
    }

    fn pin_existing_frame(
        &mut self,
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
        frame: FrameId,
    ) -> Result<BlockRef, CacheError> {
        let (slot_index, device_addr, host_addr, byte_len) =
            self.frame_slot_and_addrs(arena, tier, frame)?;
        let version = self
            .arenas
            .get(&arena)
            .and_then(|a| a.tier_id(tier))
            .and_then(|tid| with_engine!(&self.engine, |eng| eng.lookup_tier(key, tid)))
            .map(|(_, v)| v);
        let reuse_existing = self.frame_cells.get(&frame.0).and_then(|existing| {
            let g = existing.lock().ok()?;
            if g.state == BlockState::Published && (version.is_none() || g.version == version) {
                Some(Arc::clone(existing))
            } else {
                None
            }
        });
        let cell = if let Some(existing) = reuse_existing {
            existing
        } else {
            let c = Arc::new(Mutex::new(BlockCellState {
                state: BlockState::Published,
                version,
                readiness: Readiness::Ready,
            }));
            self.frame_cells.insert(frame.0, Arc::clone(&c));
            c
        };
        self.pin_frame_internal(
            frame,
            arena,
            tier,
            key,
            slot_index,
            device_addr,
            host_addr,
            byte_len,
            cell,
        )
    }

    fn make_sealing_or_pinned_ref(
        &mut self,
        frame: FrameId,
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
        byte_len: usize,
        cell: BlockCell,
    ) -> Result<BlockRef, CacheError> {
        let (slot_index, device_addr, host_addr, _) =
            self.frame_slot_and_addrs(arena, tier, frame)?;
        // Try acquiring a verified CacheCore read lease (works for Published and parked GPU Sealing).
        if let Ok(bref) = self.pin_frame_internal(
            frame,
            arena,
            tier,
            key,
            slot_index,
            device_addr,
            host_addr,
            byte_len,
            Arc::clone(&cell),
        ) {
            return Ok(bref);
        }
        // Checked-out Sealing (NVMe/RDMA/virtual-host): return handle tracked by `BlockCell` until Published.
        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        self.deferred_pin_leases
            .entry(frame.0)
            .or_default()
            .insert(lease_id);
        self.lease_id_to_frame.insert(lease_id, frame);
        Ok(BlockRef(Arc::new(BlockRefInner {
            cache_id: self.cache_id,
            arena,
            tier,
            key,
            slot_index,
            frame,
            device_addr,
            host_addr,
            byte_len,
            lease_id,
            cell,
            return_queue: Arc::clone(&self.return_queue),
        })))
    }

    #[allow(clippy::too_many_arguments)]
    fn pin_frame_internal(
        &mut self,
        frame: FrameId,
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
        slot_index: u32,
        device_addr: Option<DeviceAddr>,
        host_addr: Option<HostAddr>,
        byte_len: usize,
        cell: BlockCell,
    ) -> Result<BlockRef, CacheError> {
        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1);

        // Coalesce onto an already-held CacheCore ReadLeaseHandle for `frame` if present.
        if let Some(active) = self.active_frame_leases.get_mut(&frame.0) {
            active.lease_ids.insert(lease_id);
            self.lease_id_to_frame.insert(lease_id, frame);
            let shared_cell = Arc::clone(&active.cell);
            return Ok(BlockRef(Arc::new(BlockRefInner {
                cache_id: self.cache_id,
                arena,
                tier,
                key,
                slot_index,
                frame,
                device_addr,
                host_addr,
                byte_len,
                lease_id,
                cell: shared_cell,
                return_queue: Arc::clone(&self.return_queue),
            })));
        }

        let (instance, shares) = self.caps.instance_and_shares();
        let acquired: Option<(ReadLeaseHandle, Tracked<ShareCap>)> = match tier {
            TierKind::Gpu => with_engine_mut!(&mut self.engine, |eng| {
                eng.pin_gpu_by_frame(instance, shares, frame)
            })
            .map_err(|e| CacheError::from_core(e, "pin_gpu_by_frame"))?
            .map(|l| (l.handle, l.cap)),
            TierKind::Dram => with_engine_mut!(&mut self.engine, |eng| {
                eng.pin_host_by_frame(instance, shares, frame)
            })
            .map_err(|e| CacheError::from_core(e, "pin_host_by_frame"))?
            .map(|l| (l.handle, l.cap)),
            TierKind::Nvme => with_engine_mut!(&mut self.engine, |eng| {
                eng.pin_published_by_frame(instance, shares, frame)
            })
            .map_err(|e| CacheError::from_core(e, "pin_published_by_frame"))?
            .map(|(h, _, c)| (h, c)),
        };

        let Some((handle, cap)) = acquired else {
            return Err(CacheError::Busy {
                detail: format!("frame {} is not pinnable in current state", frame.0),
            });
        };

        let mut lease_ids = BTreeSet::new();
        lease_ids.insert(lease_id);
        self.active_frame_leases.insert(
            frame.0,
            ActiveFrameLease {
                handle,
                cap,
                arena,
                tier,
                key,
                lease_ids,
                cell: Arc::clone(&cell),
            },
        );
        self.lease_id_to_frame.insert(lease_id, frame);
        let is_published = with_engine!(&self.engine, |eng| eng.frame_state(frame)
            == Some(STATE_PUBLISHED));
        if is_published {
            self.event_ring
                .push(CacheEvent::Pinned { arena, tier, key });
        }

        Ok(BlockRef(Arc::new(BlockRefInner {
            cache_id: self.cache_id,
            arena,
            tier,
            key,
            slot_index,
            frame,
            device_addr,
            host_addr,
            byte_len,
            lease_id,
            cell,
            return_queue: Arc::clone(&self.return_queue),
        })))
    }

    fn promote_deferred_pins(
        &mut self,
        frame: FrameId,
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
        cell: BlockCell,
    ) {
        if let Some(lease_ids) = self.deferred_pin_leases.remove(&frame.0)
            && !lease_ids.is_empty()
        {
            if let Some(active) = self.active_frame_leases.get_mut(&frame.0) {
                active.lease_ids.extend(lease_ids);
            } else {
                let (instance, shares) = self.caps.instance_and_shares();
                let acquired: Option<(ReadLeaseHandle, Tracked<ShareCap>)> = match tier {
                    TierKind::Gpu => with_engine_mut!(&mut self.engine, |eng| {
                        eng.pin_gpu_by_frame(instance, shares, frame)
                    })
                    .ok()
                    .flatten()
                    .map(|l| (l.handle, l.cap)),
                    TierKind::Dram => with_engine_mut!(&mut self.engine, |eng| {
                        eng.pin_host_by_frame(instance, shares, frame)
                    })
                    .ok()
                    .flatten()
                    .map(|l| (l.handle, l.cap)),
                    TierKind::Nvme => with_engine_mut!(&mut self.engine, |eng| {
                        eng.pin_published_by_frame(instance, shares, frame)
                    })
                    .ok()
                    .flatten()
                    .map(|(h, _, c)| (h, c)),
                };
                if let Some((handle, cap)) = acquired {
                    self.active_frame_leases.insert(
                        frame.0,
                        ActiveFrameLease {
                            handle,
                            cap,
                            arena,
                            tier,
                            key,
                            lease_ids,
                            cell,
                        },
                    );
                }
            }
        }
        // Emit `Pinned` strictly AFTER `Published` for BOTH newly promoted deferred pins and
        // parked-token Sealing GPU frames pinned prior to publish (e.g., `freeze_async`).
        if self.active_frame_leases.contains_key(&frame.0) {
            self.event_ring
                .push(CacheEvent::Pinned { arena, tier, key });
        }
    }
}

/// Borrowed single-arena view over [`VeriCache`], eliminating repeated [`ArenaId`] arguments.
pub struct ArenaView<'a> {
    cache: &'a mut VeriCache,
    id: ArenaId,
}

impl<'a> ArenaView<'a> {
    #[inline]
    pub fn id(&self) -> ArenaId {
        self.id
    }

    pub fn alloc_mut(&mut self, tier: TierKind) -> Result<MutBlock, CacheError> {
        self.cache.alloc_mut(self.id, tier)
    }

    pub fn put_host(
        &mut self,
        key: ObjectKey,
        data: &[u8],
        mode: SealMode,
    ) -> Result<FreezeOutcome, CacheError> {
        self.cache.put_host(self.id, key, data, mode)
    }

    pub fn locate(&self, key: ObjectKey) -> BlockPresence {
        self.cache.locate(self.id, key)
    }

    pub fn locate_batch(&self, keys: &[ObjectKey], out: &mut Vec<BlockPresence>) {
        self.cache.locate_batch(self.id, keys, out)
    }

    pub fn resident_tiers(&self, key: ObjectKey) -> TierMask {
        self.cache.resident_tiers(self.id, key)
    }

    pub fn pin(&mut self, key: ObjectKey, tier: TierKind) -> Result<Option<BlockRef>, CacheError> {
        self.cache.pin(self.id, key, tier)
    }

    pub fn pin_hottest(&mut self, key: ObjectKey) -> Result<Option<BlockRef>, CacheError> {
        self.cache.pin_hottest(self.id, key)
    }

    pub fn copy_to_tier_async(
        &mut self,
        key: ObjectKey,
        src_tier: TierKind,
        dst_tier: TierKind,
        opts: &TransferOpts,
    ) -> Result<CopyOutcome, CacheError> {
        self.cache
            .copy_to_tier_async(self.id, key, src_tier, dst_tier, opts)
    }

    pub fn pull_from_peer_async(
        &mut self,
        peer: PeerId,
        key: ObjectKey,
        dst_tier: TierKind,
        opts: &TransferOpts,
    ) -> Result<PullHandle, CacheError> {
        self.cache
            .pull_from_peer_async(peer, self.id, key, dst_tier, opts)
    }

    pub fn evict(
        &mut self,
        key: ObjectKey,
        tier: TierKind,
        mode: EvictMode,
    ) -> Result<EvictOutcome, CacheError> {
        self.cache.evict(self.id, key, tier, mode)
    }

    pub fn reclaim(&mut self, tier: TierKind, budget: usize) -> usize {
        self.cache.reclaim(self.id, tier, budget)
    }

    pub fn tier_stats(&self, tier: TierKind) -> Option<TierStats> {
        self.cache.tier_stats(self.id, tier)
    }

    pub fn host_slab_region(&self) -> Option<HostSlabRegion> {
        self.cache.host_slab_region(self.id)
    }
}

#[cfg(feature = "rdma")]
fn init_rdma_hub(caps: &mut ShardCaps, config: RdmaHubConfig) -> Result<RdmaHub, CacheError> {
    let count = DeviceContext::count().map_err(|e| CacheError::Init {
        detail: format!("ibv_get_device_list failed ({})", e.0),
    })?;
    let mut selected: Option<DeviceContext> = None;
    for index in 0..count {
        let dev = DeviceContext::open(index, caps.node).map_err(|e| CacheError::Init {
            detail: format!("open RDMA verbs device {index} failed ({})", e.0),
        })?;
        if config
            .device_name
            .as_deref()
            .is_some_and(|n| n != dev.name())
        {
            let _ = dev.close();
            continue;
        }
        let type2 = dev.supports_type_2().map_err(|e| CacheError::Init {
            detail: format!("query Type-2 MW capability failed ({})", e.0),
        })?;
        if type2 {
            let pd =
                ProtectionDomain::new(&dev, caps.mint_rdma()).map_err(|e| CacheError::Init {
                    detail: format!("probe PD creation failed ({})", e.0),
                })?;
            let supported = match alloc_window(&pd, caps.mint_rdma()) {
                Ok(w) => {
                    let _ = dealloc_window(w);
                    true
                }
                Err(RdmaError(38)) | Err(RdmaError(95)) => false,
                Err(e) => {
                    let _ = pd.destroy();
                    let _ = dev.close();
                    return Err(CacheError::Init {
                        detail: format!("probe ibv_alloc_mw(TYPE_2) failed ({})", e.0),
                    });
                }
            };
            let _ = pd.destroy();
            if supported {
                selected = Some(dev);
                break;
            }
        }
        let _ = dev.close();
    }

    let device = selected.ok_or_else(|| CacheError::Init {
        detail: format!(
            "no usable Type-2B RDMA device matching {}",
            config.device_name.as_deref().unwrap_or("any")
        ),
    })?;
    let pd = ProtectionDomain::new(&device, caps.mint_rdma()).map_err(|e| CacheError::Init {
        detail: format!("ProtectionDomain::new failed ({})", e.0),
    })?;
    Ok(RdmaHub {
        config,
        device,
        pd,
        host_slabs: Vec::new(),
        gpu_slabs: Vec::new(),
    })
}
