//! Core identifiers, strongly-typed addresses, stream watermarks, and readiness types.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub use transfer::memory::{DeviceAddr, HostAddr};
pub use vericache_core::engine::SealMode;
pub use vericache_core::spec::{ArenaId, ObjectKey, VersionId};

/// Remote cluster peer identifier (matches `NodeId = u64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PeerId(pub u64);

/// Local storage tier within an arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum TierKind {
    Gpu = 0,
    Dram = 1,
    Nvme = 2,
}

impl TierKind {
    pub const ALL: [TierKind; 3] = [TierKind::Gpu, TierKind::Dram, TierKind::Nvme];

    #[inline]
    pub const fn as_bit(self) -> u8 {
        1u8 << (self as u8)
    }
}

/// Compact local residency bitmask across `Gpu | Dram | Nvme`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TierMask(u8);

impl TierMask {
    pub const EMPTY: Self = Self(0);
    pub const GPU: Self = Self(1 << 0);
    pub const DRAM: Self = Self(1 << 1);
    pub const NVME: Self = Self(1 << 2);

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, tier: TierKind) -> bool {
        (self.0 & tier.as_bit()) != 0
    }

    #[inline]
    pub const fn with(self, tier: TierKind) -> Self {
        Self(self.0 | tier.as_bit())
    }

    #[inline]
    pub const fn without(self, tier: TierKind) -> Self {
        Self(self.0 & !tier.as_bit())
    }

    #[inline]
    pub const fn hottest(self) -> Option<TierKind> {
        if self.contains(TierKind::Gpu) {
            Some(TierKind::Gpu)
        } else if self.contains(TierKind::Dram) {
            Some(TierKind::Dram)
        } else if self.contains(TierKind::Nvme) {
            Some(TierKind::Nvme)
        } else {
            None
        }
    }

    #[inline]
    pub const fn has_colder_than(self, tier: TierKind) -> bool {
        match tier {
            TierKind::Gpu => self.contains(TierKind::Dram) || self.contains(TierKind::Nvme),
            TierKind::Dram => self.contains(TierKind::Nvme),
            TierKind::Nvme => false,
        }
    }
}

/// Consumer or producer memory domain at the API boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DataDomain {
    Host,
    Gpu,
}

/// Diagnostic provenance describing where a read or promotion was satisfied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HitSource {
    Local(TierKind),
    Remote { peer: PeerId, gdr: bool },
}

/// Externally owned CUDA stream handle (`CUstream` cast to `usize`) registered without taking
/// ownership. On CPU-only runtimes, any distinct non-zero integer registers an independent
/// virtual ordered stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExternalStream(pub NonZeroUsize);

impl ExternalStream {
    #[inline]
    pub const fn new(raw: usize) -> Option<Self> {
        match NonZeroUsize::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    #[inline]
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

/// Opaque identifier of a stream registered with a [`crate::VeriCache`] instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StreamId(pub u32);

/// Opaque monotonic ordering watermark on a registered [`StreamId`] (Observed Reclamation).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SyncToken {
    pub stream: StreamId,
    pub sequence: u64,
}

impl SyncToken {
    pub const NONE: Self = Self {
        stream: StreamId(0),
        sequence: 0,
    };

    #[inline]
    pub const fn is_none(self) -> bool {
        self.sequence == 0
    }
}

/// Opaque identifier for an asynchronous transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TransferId(pub u64);

#[derive(Debug)]
pub(crate) struct EventFenceInner {
    pub(crate) cache_id: u64,
    pub(crate) fence_id: u64,
    pub(crate) raw_handle: Option<NonZeroUsize>,
    pub(crate) completed: AtomicBool,
}

/// Lifetime-pinned GPU stream-event fence exported from [`crate::VeriCache`] (`'static + Clone + Send + Sync`).
///
/// While any clone is alive, `VeriCache` quarantines the underlying `CudaEvent` out of its recycle
/// pool so cross-stream `cuStreamWaitEvent` callers never observe a reused or destroyed `CUevent`,
/// and `VeriCache` can resolve `fence_id` internally into verified `stream_wait_event`.
#[derive(Clone, Debug)]
pub struct EventFence(pub(crate) Arc<EventFenceInner>);

impl PartialEq for EventFence {
    fn eq(&self, other: &Self) -> bool {
        self.0.cache_id == other.0.cache_id && self.0.fence_id == other.0.fence_id
    }
}

impl Eq for EventFence {}

impl EventFence {
    #[cfg(feature = "cuda")]
    pub(crate) fn new(cache_id: u64, fence_id: u64, raw_handle: Option<NonZeroUsize>) -> Self {
        Self(Arc::new(EventFenceInner {
            cache_id,
            fence_id,
            raw_handle,
            completed: AtomicBool::new(false),
        }))
    }

    pub(crate) fn from_inner(inner: Arc<EventFenceInner>) -> Self {
        Self(inner)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn cache_id(&self) -> u64 {
        self.0.cache_id
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn fence_id(&self) -> u64 {
        self.0.fence_id
    }

    /// Returns `true` once `VeriCache::poll()` has observed this GPU event complete.
    #[inline]
    pub fn is_completed(&self) -> bool {
        self.0.completed.load(Ordering::Acquire)
    }

    /// Returns the live `CUevent` handle if still in flight, or `None` once observed complete.
    /// Callers MUST keep `self` alive until `cuStreamWaitEvent` returns.
    #[inline]
    pub fn raw_handle(&self) -> Option<NonZeroUsize> {
        if self.is_completed() {
            None
        } else {
            self.0.raw_handle
        }
    }
}

/// Exact synchronization contract before reading a [`crate::BlockRef`] or [`crate::InFlightMut`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Readiness {
    /// Confirmed complete on host (including GDR BAR1 flush when applicable); immediately readable.
    Ready,
    /// GPU compute write or CUDA H2D/D2D DMA is in flight on a CUDA stream. Another CUDA stream
    /// may read immediately after `cuStreamWaitEvent(fence)` (zero CPU stall); host reads wait for `poll()`.
    GpuInFlight(EventFence),
    /// Host-polled I/O (CUDA D2H, `io_uring` NVMe, or RDMA/GDR pull) is in flight.
    /// Caller MUST wait until `poll()` advances readiness to `Readiness::Ready` before reading.
    HostPolled(TransferId),
    /// Write or transfer aborted, missed remotely, or failed I/O; memory MUST NOT be read.
    Failed,
}

/// Lifecycle state of a content-addressed block ([`crate::BlockRef`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum BlockState {
    Sealing = 0,
    Published = 1,
    Aborted = 2,
}

/// Local residency snapshot for one `(ArenaId, ObjectKey)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockPresence {
    pub gpu: Option<BlockState>,
    pub dram: Option<BlockState>,
    pub nvme: Option<BlockState>,
    /// Published [`VersionId`] if any local tier currently holds a `Published` replica.
    pub version: Option<VersionId>,
}

impl BlockPresence {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.gpu.is_none() && self.dram.is_none() && self.nvme.is_none()
    }

    #[inline]
    pub fn state_on(&self, tier: TierKind) -> Option<BlockState> {
        match tier {
            TierKind::Gpu => self.gpu,
            TierKind::Dram => self.dram,
            TierKind::Nvme => self.nvme,
        }
    }

    #[inline]
    pub fn has_published_on(&self, tier: TierKind) -> bool {
        self.state_on(tier) == Some(BlockState::Published)
    }

    #[inline]
    pub fn has_live_on(&self, tier: TierKind) -> bool {
        matches!(
            self.state_on(tier),
            Some(BlockState::Published | BlockState::Sealing)
        )
    }

    #[inline]
    pub fn hottest_local(&self) -> Option<TierKind> {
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

    #[inline]
    pub fn published_mask(&self) -> TierMask {
        let mut mask = TierMask::EMPTY;
        if self.has_published_on(TierKind::Gpu) {
            mask = mask.with(TierKind::Gpu);
        }
        if self.has_published_on(TierKind::Dram) {
            mask = mask.with(TierKind::Dram);
        }
        if self.has_published_on(TierKind::Nvme) {
            mask = mask.with(TierKind::Nvme);
        }
        mask
    }
}
