//! Multi-arena, multi-tier, quota, RDMA, and read-only slab configuration types.

use std::path::PathBuf;

use vericache_drivers::{ExternalDeviceSlab, ExternalHostSlab};

use crate::types::ArenaId;

/// Backing storage for a GPU VRAM tier.
pub enum GpuBacking {
    /// Owned CUDA device allocation sized `num_blocks * block_size`.
    Owned,
    /// Permanent fixed-address CUDA VMM slab adopted from an external owner (`makos-cuda`).
    External(ExternalDeviceSlab),
}

/// GPU VRAM tier configuration for one arena.
pub struct GpuTierConfig {
    pub num_blocks: u32,
    pub backing: GpuBacking,
    pub rdma_capable: bool,
}

/// Backing storage for a Host DRAM tier.
pub enum HostBacking {
    /// Owned 4 KiB-aligned host slab.
    Owned { alignment: usize },
    /// Externally owned 4 KiB-aligned host slab.
    External(ExternalHostSlab),
}

/// Host DRAM pinning mode for CUDA transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HostPinning {
    /// Plain pageable host memory (pure-CPU simulation).
    #[default]
    None,
    /// Register with CUDA for asynchronous DMA transfers when a GPU device is present.
    CudaRegister,
}

/// Host DRAM tier configuration for one arena.
pub struct DramTierConfig {
    pub num_blocks: u32,
    pub backing: HostBacking,
    pub pinning: HostPinning,
    pub rdma_capable: bool,
}

/// Backing storage for a local NVMe `O_DIRECT` tier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NvmeBacking {
    /// Ephemeral unlinked `O_TMPFILE` / temp file inside a directory.
    TempDir(PathBuf),
    /// Persistent regular file or raw block device path with explicit byte offset.
    Path {
        path: PathBuf,
        base_offset: u64,
        read_only: bool,
        create_if_missing: bool,
    },
}

/// Local NVMe `O_DIRECT` tier configuration for one arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvmeTierConfig {
    pub num_blocks: u32,
    pub backing: NvmeBacking,
}

/// Per-arena configuration spanning optional GPU, Host DRAM, and Local NVMe tiers.
pub struct ArenaConfig {
    pub id: ArenaId,
    pub name: String,
    pub block_size: usize,
    /// Number of leading physical frame indices permanently reserved (for example `1` for `NULL_SLOT_ID`).
    pub reserved_prefix_blocks: u32,
    pub gpu: Option<GpuTierConfig>,
    pub dram: Option<DramTierConfig>,
    pub nvme: Option<NvmeTierConfig>,
}

/// CUDA device selection for a [`crate::VeriCache`] instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuDeviceConfig {
    pub device_id: u32,
    pub internal_event_ring: u32,
}

/// Local NVMe `io_uring` queue configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvmeHubConfig {
    pub queue_depth: u32,
}

/// RDMA HCA configuration for cross-node P/D state delivery.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RdmaHubConfig {
    /// Optional explicit IB/RoCE HCA name (e.g., `"mlx5_1"`). `None` selects the first active HCA.
    pub device_name: Option<String>,
    /// 1-based HCA port number (default `1`).
    pub port: u8,
    /// RoCE v2 GID table index (default `3` on standard dual-NUMA hosts).
    pub gid_index: u32,
}

impl Default for RdmaHubConfig {
    fn default() -> Self {
        Self {
            device_name: None,
            port: 1,
            gid_index: 3,
        }
    }
}

/// Per-`(TenantId, ArenaId, TierKind)` storage quota policy enforced by the Sans-IO controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TenantQuota {
    /// Guaranteed floor protected from cross-tenant eviction pressure.
    pub min_guaranteed: u32,
    /// Soft target triggering background demotion / preferred victimization.
    pub soft_limit: u32,
    /// Hard ceiling rejecting new allocations for this tenant until evicted.
    pub hard_limit: u32,
}

/// Deterministic tiering and eviction policy knobs for [`crate::VeriCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PolicyConfig {
    /// Cascade unpinned GPU victims down to Host DRAM before dropping them.
    pub demote_gpu_to_dram: bool,
    /// Cascade unpinned Host DRAM victims down to Local NVMe before dropping them.
    pub demote_dram_to_nvme: bool,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            demote_gpu_to_dram: true,
            demote_dram_to_nvme: true,
        }
    }
}

/// Backing storage descriptor for registering an immutable `ReadOnlySlab` lookup table.
pub enum RoSlabBacking {
    /// Owned pinned Host DRAM table initialized from `bytes` (`bytes.len() == num_rows * row_bytes`).
    HostOwned(Vec<u8>),
    /// Externally owned read-only Host DRAM slab.
    HostExternal(ExternalHostSlab),
    /// Persistent `O_DIRECT` NVMe file or block device (`row_bytes % 4096 == 0`).
    NvmePath { path: PathBuf, base_offset: u64 },
}

/// Registration configuration for an immutable fixed-row `ReadOnlySlab`.
pub struct RoSlabConfig {
    pub num_rows: u64,
    pub row_bytes: u64,
    pub backing: RoSlabBacking,
}

/// Top-level configuration for opening a [`crate::VeriCache`] instance.
pub struct CacheConfig {
    pub node_id: u64,
    pub version_quota: u64,
    pub arenas: Vec<ArenaConfig>,
    pub gpu_device: Option<GpuDeviceConfig>,
    pub nvme_hub: Option<NvmeHubConfig>,
    pub rdma: Option<RdmaHubConfig>,
    pub policy: PolicyConfig,
}

impl CacheConfig {
    /// Constructs a multi-arena configuration with conservative defaults.
    pub fn multi_arena(node_id: u64, arenas: Vec<ArenaConfig>) -> Self {
        Self {
            node_id,
            version_quota: 1 << 24,
            arenas,
            gpu_device: None,
            nvme_hub: None,
            rdma: None,
            policy: PolicyConfig::default(),
        }
    }

    pub fn with_version_quota(mut self, version_quota: u64) -> Self {
        self.version_quota = version_quota.max(1);
        self
    }

    pub fn with_gpu_device(mut self, gpu_device: GpuDeviceConfig) -> Self {
        self.gpu_device = Some(gpu_device);
        self
    }

    pub fn with_nvme_hub(mut self, nvme_hub: NvmeHubConfig) -> Self {
        self.nvme_hub = Some(nvme_hub);
        self
    }

    pub fn with_rdma(mut self, rdma: RdmaHubConfig) -> Self {
        self.rdma = Some(rdma);
        self
    }

    pub fn with_policy(mut self, policy: PolicyConfig) -> Self {
        self.policy = policy;
        self
    }
}
