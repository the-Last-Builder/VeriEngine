//! Handle types (`MutBlock`, `BlockRef`, `InFlightMut`), transfer options, event cursors,
//! introspection summaries, and change-feed events.

use std::fmt;
use std::sync::{Arc, Mutex};

use vericache_core::spec::{ArenaId, FrameId, ObjectKey, VersionId};

use crate::config::PeerState;
use crate::error::CacheError;
use crate::types::{
    BlockState, DeviceAddr, EventFence, HostAddr, PeerId, Readiness, StreamId, SyncToken, TierKind,
    TransferId,
};

pub(crate) enum ReturnOp {
    FreeMut {
        frame: FrameId,
        drop_stream: Option<StreamId>,
    },
    FreeInFlight {
        frame: FrameId,
        transfer_id: TransferId,
        drop_stream: Option<StreamId>,
    },
    ReleaseBlockRef {
        frame: FrameId,
        lease_id: u64,
    },
}

pub(crate) type ReturnQueue = Arc<Mutex<Vec<ReturnOp>>>;

pub(crate) fn push_return_op(queue: &ReturnQueue, op: ReturnOp) {
    if let Ok(mut guard) = queue.lock() {
        guard.push(op);
    }
}

/// Exclusive, anonymous writable block (`STATE_MUTABLE`, `'static + Send + Sync`, NOT `Clone`).
///
/// Carries no `ObjectKey` and consumes no `VersionId`. Dropping pushes to a pure-host
/// `ReturnQueue` (zero CUDA Driver API calls in `Drop` — safe on ahead-of-time monitoring threads).
#[must_use]
pub struct MutBlock {
    pub(crate) cache_id: u64,
    pub(crate) arena: ArenaId,
    pub(crate) tier: TierKind,
    pub(crate) slot_index: u32,
    pub(crate) frame: FrameId,
    pub(crate) device_addr: Option<DeviceAddr>,
    pub(crate) host_addr: Option<HostAddr>,
    pub(crate) byte_len: usize,
    pub(crate) drop_fence: Option<StreamId>,
    pub(crate) armed: bool,
    pub(crate) return_queue: ReturnQueue,
}

impl fmt::Debug for MutBlock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MutBlock")
            .field("arena", &self.arena)
            .field("tier", &self.tier)
            .field("slot_index", &self.slot_index)
            .field("byte_len", &self.byte_len)
            .field("drop_fence", &self.drop_fence)
            .finish()
    }
}

impl MutBlock {
    #[inline]
    pub fn arena(&self) -> ArenaId {
        self.arena
    }

    #[inline]
    pub fn tier(&self) -> TierKind {
        self.tier
    }

    /// Physical block/page/slot index within `(arena, tier)`.
    #[inline]
    pub fn slot_index(&self) -> u32 {
        self.slot_index
    }

    #[inline]
    pub fn device_addr(&self) -> Option<DeviceAddr> {
        self.device_addr
    }

    #[inline]
    pub fn host_addr(&self) -> Option<HostAddr> {
        self.host_addr
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Fence stream applied automatically if dropped without explicit `free_mut` (zero CUDA calls in `Drop`).
    #[inline]
    pub fn set_drop_fence(&mut self, stream: Option<StreamId>) {
        self.drop_fence = stream;
    }

    #[inline]
    pub fn drop_fence(&self) -> Option<StreamId> {
        self.drop_fence
    }

    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for MutBlock {
    fn drop(&mut self) {
        if self.armed {
            push_return_op(
                &self.return_queue,
                ReturnOp::FreeMut {
                    frame: self.frame,
                    drop_stream: self.drop_fence,
                },
            );
        }
    }
}

/// Additional fence attached when freeing a [`MutBlock`] or [`InFlightMut`].
///
/// Prior `record_mut_access` watermarks and active `LocalMut` read pins are always enforced by
/// Observed Reclamation regardless of `FreeFence`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreeFence {
    /// No new fence recorded now; returns to `ready_queue` immediately iff all prior watermarks
    /// and in-flight transfers are already retired (else enters draining).
    None,
    /// Record a new hardware or virtual fence on `stream` now; reclaim once retired.
    OnStream(StreamId),
    /// Reclaim once an existing [`SyncToken`] watermark retires.
    AfterSync(SyncToken),
}

#[derive(Clone, Debug)]
pub(crate) struct BlockCellState {
    pub(crate) state: BlockState,
    pub(crate) version: Option<VersionId>,
    pub(crate) readiness: Readiness,
}

pub(crate) type BlockCell = Arc<Mutex<BlockCellState>>;

pub(crate) struct BlockRefInner {
    pub(crate) cache_id: u64,
    pub(crate) arena: ArenaId,
    pub(crate) tier: TierKind,
    pub(crate) key: ObjectKey,
    pub(crate) slot_index: u32,
    pub(crate) frame: FrameId,
    pub(crate) device_addr: Option<DeviceAddr>,
    pub(crate) host_addr: Option<HostAddr>,
    pub(crate) byte_len: usize,
    pub(crate) lease_id: u64,
    pub(crate) cell: BlockCell,
    pub(crate) return_queue: ReturnQueue,
}

impl Drop for BlockRefInner {
    fn drop(&mut self) {
        push_return_op(
            &self.return_queue,
            ReturnOp::ReleaseBlockRef {
                frame: self.frame,
                lease_id: self.lease_id,
            },
        );
    }
}

/// Shared, cheaply cloneable RAII pin on a content-addressed block (`'static + Clone + Send + Sync`).
///
/// Multiple clones coalesce onto a single underlying read lease. Zero CUDA calls in `Drop`.
#[derive(Clone)]
pub struct BlockRef(pub(crate) Arc<BlockRefInner>);

impl fmt::Debug for BlockRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockRef")
            .field("arena", &self.0.arena)
            .field("tier", &self.0.tier)
            .field("slot_index", &self.0.slot_index)
            .field("state", &self.state())
            .field("version", &self.version())
            .finish()
    }
}

impl BlockRef {
    #[inline]
    pub fn arena(&self) -> ArenaId {
        self.0.arena
    }

    #[inline]
    pub fn tier(&self) -> TierKind {
        self.0.tier
    }

    #[inline]
    pub fn key(&self) -> ObjectKey {
        self.0.key
    }

    #[inline]
    pub fn slot_index(&self) -> u32 {
        self.0.slot_index
    }

    #[inline]
    pub fn device_addr(&self) -> Option<DeviceAddr> {
        self.0.device_addr
    }

    #[inline]
    pub fn host_addr(&self) -> Option<HostAddr> {
        self.0.host_addr
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.0.byte_len
    }

    pub fn version(&self) -> Option<VersionId> {
        self.0.cell.lock().ok().and_then(|g| g.version)
    }

    pub fn state(&self) -> BlockState {
        self.0
            .cell
            .lock()
            .map(|g| g.state)
            .unwrap_or(BlockState::Aborted)
    }

    #[inline]
    pub fn is_published(&self) -> bool {
        self.state() == BlockState::Published
    }

    pub fn readiness(&self) -> Readiness {
        self.0
            .cell
            .lock()
            .map(|g| g.readiness.clone())
            .unwrap_or(Readiness::Failed)
    }

    pub fn ready_fence(&self) -> Option<EventFence> {
        match self.readiness() {
            Readiness::GpuInFlight(fence) if !fence.is_completed() => Some(fence),
            _ => None,
        }
    }
}

/// Outcome returned by [`crate::VeriCache::freeze_async`], [`crate::VeriCache::freeze_sync`],
/// and [`crate::VeriCache::put_host`].
#[derive(Clone, Debug)]
pub struct FreezeOutcome {
    pub block: BlockRef,
    /// `true` under `SealMode::InsertIfAbsent` when an existing canonical `Published`/`Sealing`
    /// replica was reused instead of publishing a duplicate.
    pub deduplicated: bool,
}

/// Outcome returned by [`crate::VeriCache::copy_to_tier_async`].
#[derive(Clone, Debug)]
pub struct CopyOutcome {
    pub block: BlockRef,
    /// `true` if `dst_tier` already held a `Published` or `Sealing` replica (no transfer issued).
    pub deduplicated: bool,
}

pub(crate) type ReadinessCell = Arc<Mutex<Readiness>>;

/// Linear handle to an anonymous [`MutBlock`] currently being populated by
/// [`crate::VeriCache::fetch_into_async`] (`'static + Send + Sync`, NOT `Clone`).
#[must_use]
pub struct InFlightMut {
    pub(crate) cache_id: u64,
    pub(crate) transfer_id: TransferId,
    pub(crate) arena: ArenaId,
    pub(crate) tier: TierKind,
    pub(crate) slot_index: u32,
    pub(crate) frame: FrameId,
    pub(crate) device_addr: Option<DeviceAddr>,
    pub(crate) host_addr: Option<HostAddr>,
    pub(crate) byte_len: usize,
    pub(crate) readiness: ReadinessCell,
    pub(crate) drop_fence: Option<StreamId>,
    pub(crate) armed: bool,
    pub(crate) return_queue: ReturnQueue,
}

impl fmt::Debug for InFlightMut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InFlightMut")
            .field("transfer_id", &self.transfer_id)
            .field("arena", &self.arena)
            .field("tier", &self.tier)
            .field("slot_index", &self.slot_index)
            .field("readiness", &self.readiness())
            .finish()
    }
}

impl InFlightMut {
    #[inline]
    pub fn transfer_id(&self) -> TransferId {
        self.transfer_id
    }

    #[inline]
    pub fn arena(&self) -> ArenaId {
        self.arena
    }

    #[inline]
    pub fn tier(&self) -> TierKind {
        self.tier
    }

    #[inline]
    pub fn slot_index(&self) -> u32 {
        self.slot_index
    }

    #[inline]
    pub fn device_addr(&self) -> Option<DeviceAddr> {
        self.device_addr
    }

    #[inline]
    pub fn host_addr(&self) -> Option<HostAddr> {
        self.host_addr
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    pub fn readiness(&self) -> Readiness {
        self.readiness
            .lock()
            .map(|g| g.clone())
            .unwrap_or(Readiness::Failed)
    }

    pub fn ready_fence(&self) -> Option<EventFence> {
        match self.readiness() {
            Readiness::GpuInFlight(fence) if !fence.is_completed() => Some(fence),
            _ => None,
        }
    }

    #[inline]
    pub fn set_drop_fence(&mut self, stream: Option<StreamId>) {
        self.drop_fence = stream;
    }

    #[inline]
    pub fn drop_fence(&self) -> Option<StreamId> {
        self.drop_fence
    }

    pub(crate) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for InFlightMut {
    fn drop(&mut self) {
        if self.armed {
            push_return_op(
                &self.return_queue,
                ReturnOp::FreeInFlight {
                    frame: self.frame,
                    transfer_id: self.transfer_id,
                    drop_stream: self.drop_fence,
                },
            );
        }
    }
}

/// Error returned by [`crate::VeriCache::finish_mut`].
#[derive(Debug)]
pub enum FinishMutError {
    /// Transfer still in flight; returns `InFlightMut` back.
    InFlight(InFlightMut),
    /// Transfer failed or missed remotely; recovers the reusable underlying [`MutBlock`].
    Failed { error: CacheError, block: MutBlock },
}

/// Non-blocking handle for an async cached remote pull (`pull_from_peer_async`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PullHandle {
    pub id: TransferId,
    pub peer: PeerId,
    pub arena: ArenaId,
    pub key: ObjectKey,
    pub dst_tier: TierKind,
}

/// Resolution status returned by [`crate::VeriCache::poll_pull`].
#[derive(Clone, Debug)]
pub enum PullPoll {
    Pending,
    Hit(BlockRef),
    Miss,
    Failed(CacheError),
}

/// Source descriptor for 1-hop transient [`crate::VeriCache::fetch_into_async`].
pub enum FetchSource<'a> {
    /// Local `Published` (or parked-token `Sealing` GPU) replica in `(arena, tier)`.
    Local {
        arena: ArenaId,
        key: ObjectKey,
        tier: TierKind,
    },
    /// Already-pinned local [`BlockRef`] (skips catalog lookup; chains `EventFence` if GPU `Sealing`).
    LocalRef(&'a BlockRef),
    /// Another live [`MutBlock`] (pins an internal read guard until transfer retirement).
    LocalMut(&'a MutBlock),
    /// Targeted remote pull (Host RDMA or GPUDirect RDMA) directly into `dst`.
    Remote {
        peer: PeerId,
        arena: ArenaId,
        key: ObjectKey,
    },
}

/// Submission mode for hardware-queued transfers (`io_uring`, RDMA).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SubmitMode {
    #[default]
    Immediate,
    /// Stage into submission queue until [`crate::VeriCache::flush_staged`].
    Staged,
}

/// Zero-allocation transfer options (inline up to 2 fences; spills only if > 2).
#[derive(Clone, Debug, Default)]
pub struct TransferOpts {
    pub stream: Option<StreamId>,
    pub submit: SubmitMode,
    /// Hint passed through [`CacheEvent::Published`] for transient or demoted blocks.
    pub cold_hint: bool,
    inline_fences: [Option<EventFence>; 2],
    #[allow(clippy::box_collection)]
    extra_fences: Option<Box<Vec<EventFence>>>,
}

impl TransferOpts {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn on_stream(stream: StreamId) -> Self {
        Self {
            stream: Some(stream),
            ..Self::default()
        }
    }

    pub fn after_fence(mut self, fence: EventFence) -> Self {
        if self.inline_fences[0].is_none() {
            self.inline_fences[0] = Some(fence);
        } else if self.inline_fences[1].is_none() {
            self.inline_fences[1] = Some(fence);
        } else {
            self.extra_fences
                .get_or_insert_with(|| Box::new(Vec::new()))
                .push(fence);
        }
        self
    }

    pub fn staged(mut self) -> Self {
        self.submit = SubmitMode::Staged;
        self
    }

    pub fn cold(mut self) -> Self {
        self.cold_hint = true;
        self
    }

    pub fn wait_fences(&self) -> impl Iterator<Item = &EventFence> {
        self.inline_fences
            .iter()
            .flatten()
            .chain(self.extra_fences.iter().flat_map(|v| v.iter()))
    }
}

/// Non-blocking eviction mode for [`crate::VeriCache::evict`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictMode {
    /// Refuse if any local `BlockRef` is pinned or block is `Sealing`; initiate non-blocking
    /// cooperative/fenced RDMA MW revocation if only remote leases exist.
    IfUnpinned,
    /// Unlink from `Catalog` immediately (or cancel parked/checked-out `Sealing`); active
    /// `BlockRef`s and remote leases drain safely via Observed Reclamation.
    Unlink,
}

/// Outcome returned by [`crate::VeriCache::evict`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictOutcome {
    NotFound,
    Pinned,
    Draining {
        pending_local_fences: usize,
        pending_remote_leases: usize,
    },
    Reclaimed,
}

/// Inbound remote fetch request queued during [`crate::VeriCache::poll`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InboundFetch {
    pub peer: PeerId,
    pub request_id: u64,
    pub arena: ArenaId,
    pub key: ObjectKey,
}

/// Non-destructive multi-consumer cursor into [`crate::VeriCache`]'s bounded [`CacheEvent`] ring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EventCursor {
    pub(crate) next_seq: u64,
}

/// Result returned by [`crate::VeriCache::read_events`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventReadResult {
    /// All events since `cursor` were appended to `out`.
    Ok { count: usize },
    /// Ring wrapped before this consumer caught up; `missed` oldest events were overwritten.
    /// Remaining available events were appended; consumer resyncs via `snapshot_resident`.
    Lagged { missed: u64, count: usize },
}

/// Entry returned by [`crate::VeriCache::snapshot_resident`] for deterministic lag recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentEntry {
    pub key: ObjectKey,
    pub pinned: bool,
}

/// Per-`(ArenaId, TierKind)` instantaneous occupancy statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TierStats {
    pub total_blocks: u32,
    pub reserved_prefix_blocks: u32,
    pub free_blocks: u32,
    pub mutable_blocks: u32,
    pub sealing_blocks: u32,
    pub published_blocks: u32,
    pub draining_blocks: u32,
    pub pinned_blocks: u32,
    pub block_size: usize,
}

/// Descriptor of an arena's Host DRAM slab region (for zero-copy DMA registration/inspection).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostSlabRegion {
    pub arena: ArenaId,
    pub base_addr: HostAddr,
    pub byte_len: usize,
    pub block_size: usize,
    pub num_blocks: u32,
}

/// Monotonic observable counters for diagnostics and policy telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheCounters {
    pub alloc_mut_ok: u64,
    pub alloc_mut_tier_full: u64,
    pub freeze_published: u64,
    pub freeze_deduplicated: u64,
    pub pin_hits_gpu: u64,
    pub pin_hits_dram: u64,
    pub pin_hits_nvme: u64,
    pub pin_misses: u64,
    pub copies_issued: u64,
    pub fetches_issued: u64,
    pub remote_pulls_issued: u64,
    pub remote_pull_hits: u64,
    pub remote_pull_misses: u64,
    pub evictions_reclaimed: u64,
    pub evictions_draining: u64,
    pub evictions_pinned_rejected: u64,
    pub blocks_reclaimed: u64,
}

/// Summary of progress performed during a single [`crate::VeriCache::poll`] invocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PollReport {
    pub gpu_fences_completed: usize,
    pub blocks_published: usize,
    pub blocks_aborted: usize,
    pub transfers_completed: usize,
    pub nvme_cqes: usize,
    pub rdma_cqes: usize,
    pub inbound_fetches_queued: usize,
    pub blocks_reclaimed: usize,
    pub events_emitted: usize,
}

/// State-change event emitted into the bounded per-instance change feed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheEvent {
    Published {
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
        version: VersionId,
        cold_hint: bool,
    },
    Hit {
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
    },
    Pinned {
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
    },
    Unpinned {
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
    },
    Evicted {
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
        version: VersionId,
    },
    TransferCompleted {
        id: TransferId,
        arena: ArenaId,
        key: Option<ObjectKey>,
        dst_tier: TierKind,
        ok: bool,
    },
    PeerStateChanged {
        peer: PeerId,
        state: PeerState,
    },
}
