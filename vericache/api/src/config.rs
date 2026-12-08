//! Process-level [`NodeRuntime`], external slab descriptors, arena & hub configuration, and peers.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

#[cfg_attr(not(verus_only), allow(unused_imports))]
use transfer::context::{
    AllocSource, EventSourceAllocator, EventSourceKind, EventSourceToken, NodeContext,
    ShardAllocator, ShardSources, ShareSource, TransferInstance, VersionInstance, VersionSource,
};
#[cfg(feature = "cuda")]
pub use transfer::cuda::ExternalDeviceSlab;
pub use transfer::host::ExternalHostSlab;
use vericache_core::kernel::CacheCore;
#[cfg_attr(not(verus_only), allow(unused_imports))]
use vstd::prelude::{Ghost, Tracked, verus};

use crate::cache::VeriCache;
use crate::error::CacheError;
use crate::transport::PeerTransport;
use crate::types::{ArenaId, PeerId};

/// Default per-instance monotonic version sequence quota (`1 << 32` versions per open).
pub const DEFAULT_VERSION_QUOTA: u64 = 1u64 << 32;

/// Default bounded capacity of the per-instance `CacheEvent` ring buffer.
pub const DEFAULT_EVENT_RING_CAP: usize = 65_536;

/// Opaque placeholder for `ExternalDeviceSlab` when the `cuda` Cargo feature is not enabled.
#[cfg(not(feature = "cuda"))]
pub struct ExternalDeviceSlab {
    _private: (),
}

struct NodeRuntimeInner {
    node_id: u64,
    allocator: Mutex<ShardAllocator>,
}

static PROCESS_RUNTIME: Mutex<Option<Arc<NodeRuntimeInner>>> = Mutex::new(None);

/// Explicit process-level VeriCache runtime owning the unique `NodeContext` / `ShardAllocator`.
#[derive(Clone)]
pub struct NodeRuntime(Arc<NodeRuntimeInner>);

impl NodeRuntime {
    /// Initialize the process runtime for `node_id`. Fails if already initialized with a different
    /// `node_id` or if bootstrap fails.
    pub fn init(node_id: u64) -> Result<Self, CacheError> {
        Self::get_or_init(node_id)
    }

    /// Returns the process runtime, initializing it for `node_id` on first call.
    pub fn get_or_init(node_id: u64) -> Result<Self, CacheError> {
        let mut guard = PROCESS_RUNTIME.lock().map_err(|_| CacheError::Init {
            detail: "process runtime mutex poisoned".to_owned(),
        })?;
        if let Some(ref existing) = *guard {
            if existing.node_id != node_id {
                return Err(CacheError::Init {
                    detail: format!(
                        "process runtime already initialized for node_id {}, cannot switch to {}",
                        existing.node_id, node_id
                    ),
                });
            }
            return Ok(Self(Arc::clone(existing)));
        }
        let ctx = NodeContext::try_bootstrap(node_id).ok_or_else(|| CacheError::Init {
            detail: format!("failed to bootstrap NodeContext for node_id {node_id}"),
        })?;
        let inner = Arc::new(NodeRuntimeInner {
            node_id,
            allocator: Mutex::new(ShardAllocator::from_node_context(ctx)),
        });
        *guard = Some(Arc::clone(&inner));
        Ok(Self(inner))
    }

    #[inline]
    pub fn node_id(&self) -> u64 {
        self.0.node_id
    }

    pub fn remaining_version_quota(&self) -> u64 {
        match self.0.allocator.lock() {
            Ok(guard) => guard.remaining_version_budget(),
            Err(_) => 0,
        }
    }

    pub(crate) fn split_shard(&self, version_quota: u64) -> Result<ShardSources, CacheError> {
        if version_quota == 0 {
            return Err(CacheError::InvalidArgument {
                detail: "version_quota must be >= 1".to_owned(),
            });
        }
        let mut guard = self.0.allocator.lock().map_err(|_| CacheError::Init {
            detail: "NodeRuntime ShardAllocator mutex poisoned".to_owned(),
        })?;
        guard
            .split_shard(version_quota)
            .ok_or(CacheError::SequenceExhausted)
    }

    /// Open a new `'static + Send` [`VeriCache`] instance carved from this runtime's shard allocator.
    pub fn open(&self, config: CacheConfig) -> Result<VeriCache, CacheError> {
        if config.node_id != self.node_id() {
            return Err(CacheError::InvalidArgument {
                detail: format!(
                    "CacheConfig::node_id ({}) does not match NodeRuntime::node_id ({})",
                    config.node_id,
                    self.node_id()
                ),
            });
        }
        VeriCache::open_with_runtime(self, config)
    }
}

verus! {

#[cfg_attr(not(verus_only), allow(dead_code))]
pub(crate) struct ShardCaps {
    pub(crate) node: u64,
    pub(crate) instance: Tracked<TransferInstance>,
    pub(crate) alloc: Tracked<AllocSource>,
    pub(crate) events: Tracked<EventSourceAllocator>,
    pub(crate) shares: Tracked<ShareSource>,
    pub(crate) version_instance: Tracked<VersionInstance>,
    pub(crate) versions: Option<Tracked<VersionSource>>,
    pub(crate) version_start: u64,
    pub(crate) version_limit: u64,
}

impl ShardCaps {
    pub(crate) fn from_sources(shard: ShardSources) -> Self {
        Self {
            node: shard.node,
            instance: shard.instance,
            alloc: shard.alloc,
            events: shard.events,
            shares: shard.shares,
            version_instance: shard.version_instance,
            versions: Some(shard.versions),
            version_start: shard.version_start,
            version_limit: shard.version_limit,
        }
    }

    pub(crate) fn mint_event(
        &mut self,
        Ghost(kind): Ghost<EventSourceKind>,
    ) -> Tracked<EventSourceToken> {
        Tracked(self.events.borrow_mut().mint(kind))
    }

    pub(crate) fn mint_host(&mut self) -> Tracked<EventSourceToken> {
        self.mint_event(Ghost(EventSourceKind::host()))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn mint_cuda_stream(&mut self) -> Tracked<EventSourceToken> {
        self.mint_event(Ghost(EventSourceKind::cuda_stream()))
    }

    #[cfg(feature = "nvme")]
    pub(crate) fn mint_nvme(&mut self) -> Tracked<EventSourceToken> {
        self.mint_event(Ghost(EventSourceKind::io_uring()))
    }

    #[cfg(feature = "rdma")]
    pub(crate) fn mint_rdma(&mut self) -> Tracked<EventSourceToken> {
        self.mint_event(Ghost(EventSourceKind::rdma_qp()))
    }

    pub(crate) fn instance_ref(&self) -> Tracked<&TransferInstance> {
        Tracked(self.instance.borrow())
    }

    pub(crate) fn instance_and_alloc(
        &mut self,
    ) -> (Tracked<&TransferInstance>, Tracked<&mut AllocSource>) {
        (Tracked(self.instance.borrow()), Tracked(self.alloc.borrow_mut()))
    }

    pub(crate) fn instance_and_shares(
        &mut self,
    ) -> (Tracked<&TransferInstance>, Tracked<&mut ShareSource>) {
        (Tracked(self.instance.borrow()), Tracked(self.shares.borrow_mut()))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn node_ghost(&self) -> Ghost<u64> {
        Ghost(self.node)
    }

    pub(crate) fn make_versioned_core(
        &mut self,
        frame_size: usize,
        max_leases: usize,
        catalog_buckets: usize,
    ) -> Result<CacheCore, CacheError> {
        let ver_src = self.versions.take().ok_or_else(|| CacheError::Init {
            detail: "shard VersionSource already consumed".to_owned(),
        })?;
        Ok(CacheCore::from_shard_versions_with_buckets(
            self.node as u16,
            frame_size,
            Vec::new(),
            max_leases,
            self.version_start,
            self.version_limit,
            catalog_buckets,
            Tracked(self.instance.borrow()),
            Tracked(self.version_instance.borrow()),
            ver_src,
        ))
    }
}

} // verus!

/// Backing allocation source for a GPU VRAM tier.
pub enum GpuBacking {
    /// `VeriCache` allocates and frees GPU memory (`cuMemAlloc_v2` / `cuMemFree_v2`).
    Owned,
    /// Adopt caller-owned permanent fixed-address GPU memory (e.g., CUDA VMM state pool).
    External(ExternalDeviceSlab),
}

/// Backing allocation source for a Host DRAM tier.
pub enum HostBacking {
    /// `VeriCache` allocates page-aligned zeroed host memory (default `alignment = 4096`).
    Owned { alignment: usize },
    /// Adopt caller-owned host memory (NUMA / Hugepage / SHM / CXL).
    External(ExternalHostSlab),
}

impl Default for HostBacking {
    fn default() -> Self {
        Self::Owned { alignment: 4096 }
    }
}

/// Host DRAM pinning policy for CUDA DMA / GPUDirect interop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HostPinning {
    #[default]
    None,
    /// Pin via `cuMemHostRegister` inside `VeriCache`.
    CudaRegister,
    /// Already pinned externally (`cuMemHostAlloc` or external `cuMemHostRegister`).
    ExternalPinned,
}

/// Backing storage specification for an NVMe tier.
#[derive(Clone, Debug)]
pub enum NvmeBacking {
    /// Unlinked `O_DIRECT` temporary slab file created inside `dir`.
    TempDir(PathBuf),
    /// Regular file or raw block device (`/dev/nvme0n1p1`). Multiple arenas may partition one
    /// block device using disjoint 4096-byte aligned `byte_offset` ranges.
    PathOrBlockDevice {
        path: PathBuf,
        create_if_missing: bool,
        byte_offset: u64,
    },
}

/// Per-arena GPU VRAM tier configuration.
pub struct GpuTierConfig {
    pub num_blocks: u32,
    pub backing: GpuBacking,
    pub rdma_capable: bool,
}

/// Per-arena Host DRAM tier configuration.
pub struct DramTierConfig {
    pub num_blocks: u32,
    pub backing: HostBacking,
    pub pinning: HostPinning,
    pub rdma_capable: bool,
}

/// Per-arena NVMe tier configuration.
#[derive(Clone, Debug)]
pub struct NvmeTierConfig {
    pub num_blocks: u32,
    pub backing: NvmeBacking,
}

/// Configuration for one logical arena inside a [`VeriCache`] instance.
pub struct ArenaConfig {
    pub id: ArenaId,
    pub name: String,
    /// Fixed block size in bytes across all configured tiers in this arena.
    pub block_size: usize,
    /// Leading physical slot indices (`0..reserved_prefix_blocks`) permanently excluded from
    /// allocation on the primary tier (`Gpu` when configured, otherwise `Dram` in CPU-only mode).
    pub reserved_prefix_blocks: u32,
    pub gpu: Option<GpuTierConfig>,
    pub dram: Option<DramTierConfig>,
    pub nvme: Option<NvmeTierConfig>,
}

/// Process-wide CUDA device hub configuration for a [`VeriCache`] instance.
#[derive(Clone, Copy, Debug)]
pub struct GpuDeviceConfig {
    pub device_id: u32,
    pub internal_event_ring: usize,
}

impl Default for GpuDeviceConfig {
    fn default() -> Self {
        Self {
            device_id: 0,
            internal_event_ring: 64,
        }
    }
}

/// NVMe `io_uring` hub configuration.
#[derive(Clone, Copy, Debug)]
pub struct NvmeHubConfig {
    pub queue_depth: u32,
}

impl Default for NvmeHubConfig {
    fn default() -> Self {
        Self { queue_depth: 64 }
    }
}

/// RDMA verbs hub configuration shared across all arenas and peers of a [`VeriCache`] instance.
#[derive(Clone, Debug)]
pub struct RdmaHubConfig {
    pub device_name: Option<String>,
    pub gid_index: u8,
    pub windows_per_peer: usize,
    pub cq_depth: usize,
    pub qp_depth: usize,
}

impl Default for RdmaHubConfig {
    fn default() -> Self {
        Self {
            device_name: None,
            gid_index: 0,
            windows_per_peer: 16,
            cq_depth: 256,
            qp_depth: 128,
        }
    }
}

/// Full configuration for opening a [`VeriCache`] instance.
pub struct CacheConfig {
    pub node_id: u64,
    pub version_quota: u64,
    pub max_leases: usize,
    pub event_ring_cap: usize,
    pub gpu: Option<GpuDeviceConfig>,
    pub nvme: Option<NvmeHubConfig>,
    pub rdma: Option<RdmaHubConfig>,
    pub arenas: Vec<ArenaConfig>,
}

impl CacheConfig {
    /// Construct a single-arena Host DRAM configuration on [`ArenaId::DEFAULT`].
    pub fn single_arena(node_id: u64, block_size: usize, dram_blocks: u32) -> Self {
        Self {
            node_id,
            version_quota: DEFAULT_VERSION_QUOTA,
            max_leases: 0,
            event_ring_cap: DEFAULT_EVENT_RING_CAP,
            gpu: None,
            nvme: None,
            rdma: None,
            arenas: vec![ArenaConfig {
                id: ArenaId::DEFAULT,
                name: "default".to_owned(),
                block_size,
                reserved_prefix_blocks: 0,
                gpu: None,
                dram: Some(DramTierConfig {
                    num_blocks: dram_blocks,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::None,
                    rdma_capable: false,
                }),
                nvme: None,
            }],
        }
    }

    /// Construct a multi-arena configuration with explicit per-arena descriptors.
    pub fn multi_arena(node_id: u64, arenas: Vec<ArenaConfig>) -> Self {
        Self {
            node_id,
            version_quota: DEFAULT_VERSION_QUOTA,
            max_leases: 0,
            event_ring_cap: DEFAULT_EVENT_RING_CAP,
            gpu: None,
            nvme: None,
            rdma: None,
            arenas,
        }
    }

    pub fn with_gpu_device(mut self, cfg: GpuDeviceConfig) -> Self {
        self.gpu = Some(cfg);
        self
    }

    pub fn with_nvme_hub(mut self, cfg: NvmeHubConfig) -> Self {
        self.nvme = Some(cfg);
        self
    }

    pub fn with_rdma_hub(mut self, cfg: RdmaHubConfig) -> Self {
        self.rdma = Some(cfg);
        self
    }

    pub fn with_version_quota(mut self, quota: u64) -> Self {
        self.version_quota = quota;
        self
    }

    pub fn with_max_leases(mut self, max_leases: usize) -> Self {
        self.max_leases = max_leases;
        self
    }

    pub fn with_event_ring_cap(mut self, cap: usize) -> Self {
        self.event_ring_cap = cap;
        self
    }
}

/// Connection descriptor passed to [`VeriCache::add_peer`].
pub struct PeerLink {
    pub peer: PeerId,
    pub transport: Box<dyn PeerTransport>,
    pub psn_hint: u32,
}

/// Peer health state visible to upper layers and [`crate::PeerLocator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PeerState {
    Connected,
    Faulted,
    Reconnecting,
}

/// Static + dynamic capabilities of a registered cluster peer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerInfo {
    pub peer: PeerId,
    pub supports_gdr: bool,
    pub supports_host_rdma: bool,
    pub state: PeerState,
}
