//! Public identifiers, presence masks, stats, transfer options, and error taxonomy.

use std::fmt;

use vericache_drivers::DriverError;
use vericache_kernel::types as ktypes;

pub use vericache_drivers::StreamId;
pub use vericache_kernel::types::{ObjectKey, SlabId, SubRange, TenantId, TierKind, VersionId};

/// Logical storage arena identifier (for example, paged KV vs per-sequence state).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArenaId(pub u16);

impl ArenaId {
    /// Returns the raw numeric arena identifier.
    pub const fn as_u16(self) -> u16 {
        self.0
    }
}

/// Logical remote peer node identifier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PeerId(pub u64);

/// Remote RDMA peer endpoint descriptor for control-plane handshake and QP setup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerEndpoint {
    /// Unique remote node identifier.
    pub peer_id: PeerId,
    /// Optional pre-exchanged RC QP endpoint parameters.
    pub qp_endpoint: Option<vericache_drivers::QpEndpointFrame>,
}

/// Stream-ordered completion watermark token returned by [`crate::VeriCache::record_sync`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyncToken {
    pub(crate) timeline: u16,
    pub(crate) seq: u64,
    pub(crate) virtual_stream: bool,
}

impl SyncToken {
    /// Returns `true` when this token represents a pure-CPU virtual stream watermark.
    pub const fn is_virtual(self) -> bool {
        self.virtual_stream
    }
}

/// Lifecycle state of a storage slot mirrored lock-free from verified `DriverGate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockState {
    Empty,
    Mutable,
    Sealing,
    Published,
    Draining,
}

impl BlockState {
    pub(crate) const fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Empty,
            1 => Self::Mutable,
            2 => Self::Sealing,
            3 => Self::Published,
            _ => Self::Draining,
        }
    }

    pub(crate) const fn from_kernel(s: ktypes::SlotState) -> Self {
        match s {
            ktypes::SlotState::Empty => Self::Empty,
            ktypes::SlotState::Mutable => Self::Mutable,
            ktypes::SlotState::Sealing => Self::Sealing,
            ktypes::SlotState::Published => Self::Published,
            ktypes::SlotState::Draining => Self::Draining,
        }
    }
}

/// Bitmask of local storage tiers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierMask(u8);

impl TierMask {
    pub const EMPTY: Self = Self(0);
    pub const GPU: Self = Self(1 << 0);
    pub const DRAM: Self = Self(1 << 1);
    pub const NVME: Self = Self(1 << 2);

    pub const fn from_tier(tier: TierKind) -> Self {
        match tier {
            TierKind::Gpu => Self::GPU,
            TierKind::Dram => Self::DRAM,
            TierKind::Nvme => Self::NVME,
        }
    }

    pub const fn insert(self, tier: TierKind) -> Self {
        Self(self.0 | Self::from_tier(tier).0)
    }

    pub const fn contains(self, tier: TierKind) -> bool {
        (self.0 & Self::from_tier(tier).0) != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Residency summary of an `ObjectKey` across local tiers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockPresence {
    /// Tiers where the key is currently `Published`.
    pub published: TierMask,
    /// Tiers where the key is currently `Sealing` (in-flight write).
    pub sealing: TierMask,
}

impl BlockPresence {
    /// Returns `true` if the key is `Published` on `tier`.
    pub const fn has_published_on(self, tier: TierKind) -> bool {
        self.published.contains(tier)
    }

    /// Returns `true` if the key is `Published` or `Sealing` on `tier`.
    pub const fn has_live_on(self, tier: TierKind) -> bool {
        self.published.contains(tier) || self.sealing.contains(tier)
    }

    /// Returns the hottest local tier holding a live (`Published` or `Sealing`) replica.
    pub const fn hottest_live(self) -> Option<TierKind> {
        if self.has_live_on(TierKind::Gpu) {
            Some(TierKind::Gpu)
        } else if self.has_live_on(TierKind::Dram) {
            Some(TierKind::Dram)
        } else if self.has_live_on(TierKind::Nvme) {
            Some(TierKind::Nvme)
        } else {
            None
        }
    }

    /// Alias for [`Self::hottest_live`], returning the hottest local tier holding a live replica.
    pub const fn hottest_local(self) -> Option<TierKind> {
        self.hottest_live()
    }

    /// Returns the hottest local tier holding a `Published` replica.
    pub const fn hottest_published(self) -> Option<TierKind> {
        if self.has_published_on(TierKind::Gpu) {
            Some(TierKind::Gpu)
        } else if self.has_published_on(TierKind::Dram) {
            Some(TierKind::Dram)
        } else if self.has_published_on(TierKind::Nvme) {
            Some(TierKind::Nvme)
        } else {
            None
        }
    }
}

/// Capacity and occupancy snapshot for one `(ArenaId, TierKind)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierStats {
    pub block_size: usize,
    pub total_blocks: u32,
    pub reserved_prefix_blocks: u32,
    pub free_blocks: u32,
    pub mutable_blocks: u32,
    pub sealing_blocks: u32,
    pub published_blocks: u32,
    pub draining_blocks: u32,
}

/// Snapshot entry describing one resident key in a `(ArenaId, TierKind)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentEntry {
    pub tenant: TenantId,
    pub arena: ArenaId,
    pub tier: TierKind,
    pub key: ObjectKey,
    pub slot_index: u32,
    pub state: BlockState,
    pub version: VersionId,
}

/// Mode controlling duplicate-key behavior when sealing a mutable block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SealMode {
    /// Keep an existing live replica if present and deduplicate cleanly.
    #[default]
    InsertIfAbsent,
    /// Evict an existing unpinned replica and publish the new write.
    Overwrite,
}

/// Mode controlling eviction when a block still has active pins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvictMode {
    /// Reject with [`CacheError::Pinned`] if any active pin or remote grant exists.
    #[default]
    IfUnpinned,
    /// Unlink from catalog immediately; physical reclamation waits for active pins and fences.
    Unlink,
}

/// Fence requirement when releasing an unsealed [`crate::MutBlock`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FreeFence {
    /// No asynchronous device access is in flight on this block.
    #[default]
    Immediate,
    /// Block may have in-flight operations ordered on `stream`.
    OnStream(StreamId),
}

/// Readiness state of an asynchronous handle or block.
#[derive(Clone, Debug)]
pub enum Readiness {
    /// Data is completely published and visible.
    Ready,
    /// GPU DMA/compute is in flight behind `EventFence`.
    GpuInFlight(crate::EventFence),
    /// Host-polled asynchronous I/O (`io_uring` or RDMA) is still in flight.
    HostPolled,
}

/// Options governing single-hop or multi-hop tier transfers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransferOpts {
    /// Optional CUDA stream to execute device transfers on.
    pub stream: Option<StreamId>,
    /// Optional byte sub-range inside the source slot.
    pub sub_range: Option<SubRange>,
    /// Optional peer to pull from when staging a remote key.
    pub remote_peer: Option<PeerId>,
}

impl TransferOpts {
    pub const fn new() -> Self {
        Self {
            stream: None,
            sub_range: None,
            remote_peer: None,
        }
    }

    pub const fn on_stream(stream: StreamId) -> Self {
        Self {
            stream: Some(stream),
            sub_range: None,
            remote_peer: None,
        }
    }

    pub const fn with_sub_range(mut self, sub_range: SubRange) -> Self {
        self.sub_range = Some(sub_range);
        self
    }

    pub const fn with_remote_peer(mut self, peer: PeerId) -> Self {
        self.remote_peer = Some(peer);
        self
    }
}

/// Outcome of freezing a [`crate::MutBlock`].
#[derive(Clone, Debug)]
pub struct FreezeOutcome {
    pub block: crate::BlockRef,
    pub deduplicated: bool,
    pub ready_fence: Option<crate::EventFence>,
}

/// Outcome of copying a published block to another tier.
#[derive(Clone, Debug)]
pub struct CopyOutcome {
    pub block: crate::BlockRef,
    pub deduplicated: bool,
    pub ready_fence: Option<crate::EventFence>,
}

/// Status of an asynchronous multi-hop [`crate::StageHandle`].
#[derive(Debug)]
pub enum StageStatus {
    /// One or more asynchronous hops remain in flight; call `poll()` and check again.
    Pending,
    /// Staging completed; returns the pinned hot block and its origin tier.
    Ready {
        block: crate::BlockRef,
        origin_tier: TierKind,
    },
    /// Staging failed cleanly with zero leaked frames.
    Failed(CacheError),
}

/// Summary of completions observed during one non-blocking [`crate::VeriCache::poll`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PollReport {
    pub blocks_published: usize,
    pub blocks_failed: usize,
    pub blocks_reclaimed: usize,
    pub gpu_fences_completed: usize,
    pub nvme_cqes: usize,
    pub rdma_binds_completed: usize,
    pub rdma_revokes_completed: usize,
    pub rdma_pulls_completed: usize,
    pub inbound_grants: usize,
    pub inbound_revokes: usize,
    pub stages_advanced: usize,
}

/// Structured error taxonomy surfaced by [`crate::VeriCache`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheError {
    InvalidConfig {
        detail: String,
    },
    InvalidArgument {
        detail: String,
    },
    NotFound {
        detail: String,
    },
    TierFull {
        arena: ArenaId,
        tier: TierKind,
    },
    QuotaExceeded {
        tenant: TenantId,
        arena: ArenaId,
        tier: TierKind,
    },
    Pinned {
        detail: String,
    },
    Busy {
        detail: String,
    },
    FeatureDisabled {
        detail: String,
    },
    Driver {
        detail: String,
    },
    Protocol {
        detail: String,
    },
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { detail } => write!(f, "invalid cache config: {detail}"),
            Self::InvalidArgument { detail } => write!(f, "invalid cache argument: {detail}"),
            Self::NotFound { detail } => write!(f, "cache entry not found: {detail}"),
            Self::TierFull { arena, tier } => {
                write!(f, "tier full: arena={} tier={tier:?}", arena.0)
            }
            Self::QuotaExceeded {
                tenant,
                arena,
                tier,
            } => write!(
                f,
                "tenant quota exceeded: tenant={} arena={} tier={tier:?}",
                tenant.0, arena.0
            ),
            Self::Pinned { detail } => write!(f, "block pinned: {detail}"),
            Self::Busy { detail } => write!(f, "cache busy: {detail}"),
            Self::FeatureDisabled { detail } => write!(f, "feature disabled: {detail}"),
            Self::Driver { detail } => write!(f, "storage driver error: {detail}"),
            Self::Protocol { detail } => write!(f, "storage protocol error: {detail}"),
        }
    }
}

impl std::error::Error for CacheError {}

pub(crate) fn map_driver_err(err: DriverError, ctx: &str) -> CacheError {
    match err {
        DriverError::InvalidArgument => CacheError::InvalidArgument {
            detail: format!("{ctx}: invalid argument"),
        },
        DriverError::NotFound => CacheError::NotFound {
            detail: format!("{ctx}: not found"),
        },
        DriverError::Busy => CacheError::Busy {
            detail: format!("{ctx}: busy or capacity exhausted"),
        },
        DriverError::FeatureDisabled => CacheError::FeatureDisabled {
            detail: format!("{ctx}: driver feature disabled at compile time"),
        },
        DriverError::Protocol => CacheError::Protocol {
            detail: format!("{ctx}: wire protocol error"),
        },
        other => CacheError::Driver {
            detail: format!("{ctx}: {other:?}"),
        },
    }
}
