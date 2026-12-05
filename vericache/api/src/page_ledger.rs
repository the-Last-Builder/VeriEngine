//! Object-safe page-frame ledger facade (`PageLedger`) over `VeriCache`.
//!
//! Exposes a non-generic, zero-CUDA trait implemented by [`VeriCache`] so pure-CPU
//! callers (such as inference pool schedulers) can reserve, seal, pin, promote,
//! evict, and asynchronously reap merged KV-cache page frames without touching
//! verified engine internals or build-time CUDA types.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, Weak};

use transfer::context::ShareCap;
use transfer::transport::ByteTransport;
use vericache_core::backends::{DeviceBackend, DeviceEvent, DeviceSlice};
use vericache_core::engine::{
    ExternalWritePoll, GpuWriteReservation, HostWriteReservation, PendingExternalDeviceWrite,
};
use vericache_core::frame::STATE_EMPTY;
use vericache_core::kernel::ReadLeaseHandle;
use vericache_core::spec::{CoreError, FrameId, ObjectKey, Ticket, TierId, TierKind, TimelineId};
#[cfg_attr(not(verus_only), allow(unused_imports))]
use vstd::prelude::{Tracked, verus};

use crate::CacheError;
use crate::cache::VeriCache;
use crate::device::DeviceRuntime;
use crate::policy::{DataDomain, EvictionPolicy, HitLocation, PeerRoutingPolicy, TieringPolicy};

/// Deterministic domain tag for temporary placeholder `ObjectKey`s assigned to
/// reserved pages before their final content key is known.
pub const PLACEHOLDER_KEY_DOMAIN: u64 = 0x5643_504c_4143_4548;

/// Construct a unique placeholder `ObjectKey` for reservation sequence `seq`.
#[inline]
pub fn placeholder_key(seq: u64) -> ObjectKey {
    ObjectKey([PLACEHOLDER_KEY_DOMAIN, seq, 0, 0])
}

/// Opaque identifier of an externally registered compute stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComputeStreamId(pub u32);

/// Opaque ordering watermark on a registered compute stream (used for
/// Observed Reclamation of pages and recurrent state slots read by kernels).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComputeSyncToken {
    pub stream: ComputeStreamId,
    pub sequence: u64,
}

impl ComputeSyncToken {
    pub const NONE: Self = Self {
        stream: ComputeStreamId(0),
        sequence: 0,
    };

    #[inline]
    pub fn is_none(&self) -> bool {
        self.sequence == 0
    }
}

/// Observable lifecycle state of a [`PageLease`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PageState {
    /// Asynchronous write is still in flight on a compute stream; wait on
    /// `writer_event_handle()` before reading on a different stream.
    Sealing = 0,
    /// Write completed and the page is published in the cache catalog.
    Published = 1,
    /// Write was aborted; the page must not be read.
    Aborted = 2,
}

impl PageState {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Sealing,
            1 => Self::Published,
            _ => Self::Aborted,
        }
    }
}

#[derive(Debug)]
struct EventFenceInner {
    fence_id: u64,
    raw_handle: usize,
    completed: Arc<AtomicBool>,
}

/// Opaque, lifetime-pinned GPU stream-event fence exported from `VeriCache`.
///
/// While any clone of `EventFence` is alive, `VeriCache` keeps the underlying
/// `CUevent` handle out of its recycle pool so cross-stream `cuStreamWaitEvent`
/// callers never observe a reused or destroyed event handle.
#[derive(Clone, Debug)]
pub struct EventFence(Arc<EventFenceInner>);

impl EventFence {
    /// Raw `CUevent` handle (cast to `usize`) if the guarded GPU operation is still
    /// in flight, or `0` once `VeriCache` has observed its completion.
    #[inline]
    pub fn raw_handle(&self) -> usize {
        if self.0.completed.load(Ordering::Acquire) {
            0
        } else {
            self.0.raw_handle
        }
    }

    /// Returns `true` once `VeriCache` has observed this fence complete on the GPU.
    #[inline]
    pub fn is_completed(&self) -> bool {
        self.0.completed.load(Ordering::Acquire)
    }
}

impl PartialEq for EventFence {
    fn eq(&self, other: &Self) -> bool {
        self.0.fence_id == other.0.fence_id
    }
}

impl Eq for EventFence {}

#[derive(Debug)]
pub(crate) enum ReturnItem {
    Reserved {
        id: u64,
        abort_stream: Option<ComputeStreamId>,
    },
    Lease(u64),
}

pub(crate) type ReturnQueue = Arc<Mutex<Vec<ReturnItem>>>;

fn enqueue_return(queue: &ReturnQueue, item: ReturnItem) {
    if let Ok(mut guard) = queue.lock() {
        guard.push(item);
    }
}

/// Exclusive handle to a freshly reserved, unsealed primary-tier page frame.
///
/// Dropping a `ReservedPage` without calling [`PageLedger::seal_reserved`] or
/// [`PageLedger::abort_reserved`] enqueues a lock-free return notification without
/// making any CUDA Driver API call (safe from monitoring or cancellation threads).
#[derive(Debug)]
pub struct ReservedPage {
    reservation_id: u64,
    page_id: u32,
    key: ObjectKey,
    device_addr: Option<usize>,
    host_addr: Option<usize>,
    frame_size: usize,
    return_queue: ReturnQueue,
    abort_stream: Option<ComputeStreamId>,
    disarmed: bool,
}

impl ReservedPage {
    #[inline]
    pub fn page_id(&self) -> u32 {
        self.page_id
    }

    #[inline]
    pub fn key(&self) -> ObjectKey {
        self.key
    }

    #[inline]
    pub fn device_addr(&self) -> Option<usize> {
        self.device_addr
    }

    #[inline]
    pub fn host_addr(&self) -> Option<usize> {
        self.host_addr
    }

    #[inline]
    pub fn frame_size(&self) -> usize {
        self.frame_size
    }

    /// Associates a compute stream with this reserved page so that if it is dropped
    /// without an explicit `seal_reserved` or `abort_reserved`, the ledger reclaims it
    /// via a stream-fenced abort on the execution thread (with zero CUDA calls in `Drop`).
    #[inline]
    pub fn set_abort_stream(&mut self, stream: Option<ComputeStreamId>) {
        self.abort_stream = stream;
    }

    /// Currently configured fenced-abort compute stream, if any.
    #[inline]
    pub fn abort_stream(&self) -> Option<ComputeStreamId> {
        self.abort_stream
    }

    #[inline]
    fn disarm(mut self) -> u64 {
        self.disarmed = true;
        self.reservation_id
    }
}

impl Drop for ReservedPage {
    fn drop(&mut self) {
        if !self.disarmed {
            enqueue_return(
                &self.return_queue,
                ReturnItem::Reserved {
                    id: self.reservation_id,
                    abort_stream: self.abort_stream,
                },
            );
        }
    }
}

type FenceSlot = Arc<Mutex<Option<EventFence>>>;

#[derive(Debug)]
struct PageLeaseInner {
    lease_id: u64,
    page_id: u32,
    key: ObjectKey,
    device_addr: Option<usize>,
    host_addr: Option<usize>,
    frame_size: usize,
    state: Arc<AtomicU8>,
    writer_fence: Option<FenceSlot>,
    return_queue: ReturnQueue,
}

impl Drop for PageLeaseInner {
    fn drop(&mut self) {
        enqueue_return(&self.return_queue, ReturnItem::Lease(self.lease_id));
    }
}

/// Shared, cheaply cloneable RAII pin on a primary-tier page frame (either
/// currently `Sealing` in flight or `Published` in the catalog).
///
/// Dropping the final clone enqueues a pure-host return entry with zero CUDA API
/// calls, preserving ahead-of-time launch thread isolation.
#[derive(Clone, Debug)]
pub struct PageLease(Arc<PageLeaseInner>);

impl PageLease {
    #[inline]
    pub fn page_id(&self) -> u32 {
        self.0.page_id
    }

    #[inline]
    pub fn key(&self) -> ObjectKey {
        self.0.key
    }

    #[inline]
    pub fn device_addr(&self) -> Option<usize> {
        self.0.device_addr
    }

    #[inline]
    pub fn host_addr(&self) -> Option<usize> {
        self.0.host_addr
    }

    #[inline]
    pub fn frame_size(&self) -> usize {
        self.0.frame_size
    }

    #[inline]
    pub fn state(&self) -> PageState {
        PageState::from_u8(self.0.state.load(Ordering::Acquire))
    }

    #[inline]
    pub fn is_sealing(&self) -> bool {
        self.state() == PageState::Sealing
    }

    #[inline]
    pub fn is_published(&self) -> bool {
        self.state() == PageState::Published
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.state() == PageState::Aborted
    }

    /// Returns a lifetime-pinned [`EventFence`] guarding reads from this page while
    /// it is `Sealing`, or `None` once `Published` / `Aborted` (or on CPU-only runtimes).
    pub fn writer_fence(&self) -> Option<EventFence> {
        if !self.is_sealing() {
            return None;
        }
        let slot = self.0.writer_fence.as_ref()?;
        let guard = slot.lock().ok()?;
        guard.clone()
    }

    /// Raw `CUevent` handle (cast to `usize`) that signals completion of the
    /// asynchronous write into this page while it is `Sealing`, or `0` once
    /// `Published` / `Aborted` (or on CPU-only runtimes).
    #[inline]
    pub fn writer_event_handle(&self) -> usize {
        self.writer_fence().map_or(0, |f| f.raw_handle())
    }
}

/// Result of sealing a [`ReservedPage`] under its finalized content `ObjectKey`.
#[derive(Clone, Debug)]
pub struct SealOutcome {
    pub lease: PageLease,
    /// `true` when another resident or sealing page already held `final_key`
    /// and this seal deduplicated onto that canonical page.
    pub superseded_existing: bool,
}

/// Summary of asynchronous state transitions reaped by [`PageLedger::poll_and_reap`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReapSummary {
    pub published: usize,
    pub aborted: usize,
    pub reclaimed: usize,
    pub completed_fences: usize,
}

/// Non-generic, object-safe page-frame ledger implemented by [`VeriCache`].
pub trait PageLedger {
    fn total_pages(&self) -> u32;
    fn frame_size(&self) -> usize;
    fn free_pages(&self) -> u32;
    fn probe_local(&self, keys: &[ObjectKey]) -> Vec<Option<HitLocation>>;

    fn register_compute_stream(&mut self, raw_stream: usize)
    -> Result<ComputeStreamId, CacheError>;
    fn record_compute_sync(
        &mut self,
        stream: ComputeStreamId,
    ) -> Result<ComputeSyncToken, CacheError>;
    /// Records a stream completion fence on `stream` and returns a lifetime-pinned
    /// [`EventFence`] on GPU runtimes (or `None` on CPU-only runtimes) so another
    /// stream (e.g. a transfer stream) can wait on prior work on `stream` safely.
    fn record_stream_fence(
        &mut self,
        stream: ComputeStreamId,
    ) -> Result<Option<EventFence>, CacheError>;
    fn is_sync_retired(&self, sync: ComputeSyncToken) -> bool;

    fn reserve_page(&mut self) -> Result<ReservedPage, CacheError>;
    fn abort_reserved(
        &mut self,
        page: ReservedPage,
        in_flight: Option<ComputeStreamId>,
    ) -> Result<(), CacheError>;
    fn seal_reserved(
        &mut self,
        page: ReservedPage,
        final_key: ObjectKey,
        stream: Option<ComputeStreamId>,
    ) -> Result<SealOutcome, CacheError>;

    fn lookup_and_pin(&mut self, key: ObjectKey) -> Result<Option<PageLease>, CacheError>;
    fn promote_to_hot(
        &mut self,
        key: ObjectKey,
        stream: Option<ComputeStreamId>,
    ) -> Result<Option<PageLease>, CacheError>;

    fn record_page_read(&mut self, page_id: u32, sync: ComputeSyncToken);
    fn evict_cold(&mut self, count: usize) -> Result<usize, CacheError>;
    fn poll_and_reap(&mut self) -> Result<ReapSummary, CacheError>;
}

// ============================================================================
// Internal PageLedgerState owned by VeriCache
// ============================================================================

enum ActiveReservation {
    Gpu {
        res: GpuWriteReservation,
        page_id: u32,
    },
    Host {
        res: HostWriteReservation,
        key: ObjectKey,
        page_id: u32,
    },
}

struct PendingGpuSeal<E: DeviceEvent> {
    pending: PendingExternalDeviceWrite<E>,
    key: ObjectKey,
    page_id: u32,
    device_addr: Option<usize>,
    state: Arc<AtomicU8>,
    fence_completed: Arc<AtomicBool>,
    fence_slot: Option<FenceSlot>,
    fence_weak: Option<Weak<EventFenceInner>>,
    live_lease_ids: Vec<u64>,
}

struct PendingHostSeal {
    res: HostWriteReservation,
    key: ObjectKey,
    page_id: u32,
    host_addr: Option<usize>,
    publish: bool,
    state: Arc<AtomicU8>,
    live_lease_ids: Vec<u64>,
}

struct ActiveLease {
    handle: ReadLeaseHandle,
    cap: Tracked<ShareCap>,
    page_id: u32,
    frame: FrameId,
}

struct ActiveFrameLease {
    lease: ActiveLease,
    lease_ids: BTreeSet<u64>,
}

struct PendingGpuFence<E: DeviceEvent> {
    event: E,
    timeline: TimelineId,
    fence_ticket: Ticket,
    completed: Arc<AtomicBool>,
    fence_weak: Option<Weak<EventFenceInner>>,
}

pub(crate) struct PageLedgerState<RT: DeviceRuntime> {
    return_queue: ReturnQueue,
    next_placeholder_seq: u64,
    next_reservation_id: u64,
    next_lease_id: u64,
    next_fence_id: u64,
    gpu_streams: Vec<RT::Stream>,
    gpu_stream_timelines: Vec<TimelineId>,
    gpu_stream_raw_map: BTreeMap<usize, ComputeStreamId>,
    host_stream_next_seq: Vec<u64>,
    host_stream_retired_seq: Vec<u64>,
    host_stream_raw_map: BTreeMap<usize, ComputeStreamId>,
    free_events: Vec<RT::Event>,
    quarantined_events: Vec<(Weak<EventFenceInner>, RT::Event)>,
    active_reservations: BTreeMap<u64, ActiveReservation>,
    pending_gpu_seals: Vec<PendingGpuSeal<RT::Event>>,
    pending_host_seals: Vec<PendingHostSeal>,
    active_frame_leases: BTreeMap<u32, ActiveFrameLease>,
    lease_id_to_frame: BTreeMap<u64, FrameId>,
    deferred_frame_leases: BTreeMap<u32, ActiveLease>,
    transient_pinned_frames: BTreeMap<u32, usize>,
    pending_gpu_fences: Vec<PendingGpuFence<RT::Event>>,
    page_read_watermarks: BTreeMap<u32, BTreeMap<ComputeStreamId, u64>>,
}

impl<RT: DeviceRuntime> PageLedgerState<RT> {
    pub(crate) fn new() -> Self {
        Self {
            return_queue: Arc::new(Mutex::new(Vec::new())),
            next_placeholder_seq: 1,
            next_reservation_id: 1,
            next_lease_id: 1,
            next_fence_id: 1,
            gpu_streams: Vec::new(),
            gpu_stream_timelines: Vec::new(),
            gpu_stream_raw_map: BTreeMap::new(),
            host_stream_next_seq: Vec::new(),
            host_stream_retired_seq: Vec::new(),
            host_stream_raw_map: BTreeMap::new(),
            free_events: Vec::new(),
            quarantined_events: Vec::new(),
            active_reservations: BTreeMap::new(),
            pending_gpu_seals: Vec::new(),
            pending_host_seals: Vec::new(),
            active_frame_leases: BTreeMap::new(),
            lease_id_to_frame: BTreeMap::new(),
            deferred_frame_leases: BTreeMap::new(),
            transient_pinned_frames: BTreeMap::new(),
            pending_gpu_fences: Vec::new(),
            page_read_watermarks: BTreeMap::new(),
        }
    }

    pub(crate) fn is_frame_pinned(&self, frame: FrameId) -> bool {
        self.active_frame_leases.contains_key(&frame.0)
            || self.deferred_frame_leases.contains_key(&frame.0)
            || self.transient_pinned_frames.contains_key(&frame.0)
    }

    pub(crate) fn pin_transient_frame(&mut self, frame: FrameId) {
        *self.transient_pinned_frames.entry(frame.0).or_insert(0) += 1;
    }

    pub(crate) fn unpin_transient_frame(&mut self, frame: FrameId) {
        if let Some(cnt) = self.transient_pinned_frames.get_mut(&frame.0) {
            if *cnt <= 1 {
                self.transient_pinned_frames.remove(&frame.0);
            } else {
                *cnt -= 1;
            }
        }
    }

    fn alloc_placeholder_key(&mut self) -> ObjectKey {
        let seq = self.next_placeholder_seq;
        self.next_placeholder_seq = self.next_placeholder_seq.wrapping_add(1).max(1);
        placeholder_key(seq)
    }

    fn alloc_reservation_id(&mut self) -> u64 {
        let id = self.next_reservation_id;
        self.next_reservation_id = self.next_reservation_id.wrapping_add(1).max(1);
        id
    }

    fn alloc_lease_id(&mut self) -> u64 {
        let id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.wrapping_add(1).max(1);
        id
    }

    fn alloc_fence_id(&mut self) -> u64 {
        let id = self.next_fence_id;
        self.next_fence_id = self.next_fence_id.wrapping_add(1).max(1);
        id
    }

    fn reclaim_quarantined_events(&mut self) {
        let mut i = 0;
        while i < self.quarantined_events.len() {
            if self.quarantined_events[i].0.strong_count() == 0 {
                let (_, ev) = self.quarantined_events.swap_remove(i);
                self.free_events.push(ev);
            } else {
                i += 1;
            }
        }
    }

    fn recycle_or_quarantine_event(
        &mut self,
        weak: Option<Weak<EventFenceInner>>,
        event: RT::Event,
    ) {
        if let Some(w) = weak {
            if w.strong_count() > 0 {
                self.quarantined_events.push((w, event));
                return;
            }
        }
        self.free_events.push(event);
    }
}

verus! {

impl<'a, T, E, P, R, RT: DeviceRuntime> VeriCache<'a, T, E, P, R, RT>
where
    T: ByteTransport,
    E: EvictionPolicy,
    P: TieringPolicy,
    R: PeerRoutingPolicy,
{
    #[inline]
    fn primary_tier_kind(&self) -> TierKind {
        if self.engine.device().is_some() {
            TierKind::GpuVram
        } else {
            TierKind::HostDram
        }
    }

    #[inline]
    fn primary_tier_id(&self) -> TierId {
        self.engine
            .device_tier()
            .unwrap_or_else(|| self.engine.host_tier())
    }

    #[inline]
    fn primary_slab_bounds(&self) -> (FrameId, u32) {
        if let Some(dev) = self.engine.device() {
            (dev.device_first_frame(), dev.device_num_frames())
        } else {
            (self.engine.host().first_frame(), self.engine.host().num_frames())
        }
    }

    #[inline]
    fn page_id_of_frame(&self, frame: FrameId) -> u32 {
        let (first, _) = self.primary_slab_bounds();
        frame.0.saturating_sub(first.0)
    }

    fn alloc_or_pop_event(&mut self) -> Result<RT::Event, CacheError> {
        self.ledger.reclaim_quarantined_events();
        if let Some(ev) = self.ledger.free_events.pop() {
            return Ok(ev);
        }
        let dev_id = self
            .engine
            .device()
            .ok_or(CacheError::Core(CoreError::UnsupportedTier))?
            .device();
        RT::alloc_event(&mut self.caps, dev_id)
    }

    fn acquire_primary_frame_lease(
        &mut self,
        frame: FrameId,
        page_id: u32,
    ) -> Result<Option<(ActiveLease, Option<usize>, Option<usize>)>, CacheError> {
        if self.engine.device().is_some() {
            let Some(gpu_lease) = self
                .engine
                .acquire_lease_gpu_by_frame(
                    Tracked(self.caps.instance.borrow()),
                    Tracked(self.caps.shares.borrow_mut()),
                    frame,
                )
                .map_err(CacheError::Core)?
            else {
                return Ok(None);
            };
            let dev_addr = self
                .engine
                .device_frame_slice(frame)
                .map(|s| s.device_addr());
            Ok(Some((
                ActiveLease {
                    handle: gpu_lease.handle,
                    cap: gpu_lease.cap,
                    page_id,
                    frame,
                },
                dev_addr,
                None,
            )))
        } else {
            let Some(host_lease) = self
                .engine
                .acquire_lease_host_by_frame(
                    Tracked(self.caps.instance.borrow()),
                    Tracked(self.caps.shares.borrow_mut()),
                    frame,
                )
                .map_err(CacheError::Core)?
            else {
                return Ok(None);
            };
            let h_addr = Some(host_lease.slice.addr());
            Ok(Some((
                ActiveLease {
                    handle: host_lease.handle,
                    cap: host_lease.cap,
                    page_id,
                    frame,
                },
                None,
                h_addr,
            )))
        }
    }

    fn primary_frame_addrs(&self, frame: FrameId) -> (Option<usize>, Option<usize>) {
        if self.engine.device().is_some() {
            let dev_addr = self
                .engine
                .device_frame_slice(frame)
                .map(|s| s.device_addr());
            (dev_addr, None)
        } else {
            let first = self.engine.host().first_frame();
            let slot_idx = frame.0.saturating_sub(first.0) as usize;
            let h_addr = if slot_idx < self.engine.host().num_frames() as usize {
                Some(self.engine.host().buffer().slot_slice(slot_idx).addr())
            } else {
                None
            };
            (None, h_addr)
        }
    }

    fn pin_frame_for_lease_ids(
        &mut self,
        frame: FrameId,
        page_id: u32,
        lease_ids: &[u64],
    ) -> Result<bool, CacheError> {
        if lease_ids.is_empty() {
            return Ok(true);
        }
        if let Some(existing) = self.ledger.active_frame_leases.get_mut(&frame.0) {
            for &id in lease_ids {
                existing.lease_ids.insert(id);
                self.ledger.lease_id_to_frame.insert(id, frame);
            }
            return Ok(true);
        }
        let active_lease = if let Some(reused) = self.ledger.deferred_frame_leases.remove(&frame.0) {
            reused
        } else {
            let Some((acquired, _, _)) = self.acquire_primary_frame_lease(frame, page_id)? else {
                return Ok(false);
            };
            acquired
        };
        let mut set = BTreeSet::new();
        for &id in lease_ids {
            set.insert(id);
            self.ledger.lease_id_to_frame.insert(id, frame);
        }
        self.ledger.active_frame_leases.insert(
            frame.0,
            ActiveFrameLease {
                lease: active_lease,
                lease_ids: set,
            },
        );
        Ok(true)
    }

    fn make_published_lease_for_frame(
        &mut self,
        key: ObjectKey,
        frame: FrameId,
    ) -> Result<Option<PageLease>, CacheError> {
        let page_id = self.page_id_of_frame(frame);
        let (device_addr, host_addr) = if self.ledger.active_frame_leases.contains_key(&frame.0) {
            self.primary_frame_addrs(frame)
        } else if let Some(reused) = self.ledger.deferred_frame_leases.remove(&frame.0) {
            self.ledger.active_frame_leases.insert(
                frame.0,
                ActiveFrameLease {
                    lease: reused,
                    lease_ids: BTreeSet::new(),
                },
            );
            self.primary_frame_addrs(frame)
        } else {
            let Some((active_lease, dev_addr, h_addr)) =
                self.acquire_primary_frame_lease(frame, page_id)?
            else {
                return Ok(None);
            };
            self.ledger.active_frame_leases.insert(
                frame.0,
                ActiveFrameLease {
                    lease: active_lease,
                    lease_ids: BTreeSet::new(),
                },
            );
            (dev_addr, h_addr)
        };

        let lease_id = self.ledger.alloc_lease_id();
        if let Some(entry) = self.ledger.active_frame_leases.get_mut(&frame.0) {
            entry.lease_ids.insert(lease_id);
        }
        self.ledger.lease_id_to_frame.insert(lease_id, frame);
        let lease = PageLease(Arc::new(PageLeaseInner {
            lease_id,
            page_id,
            key,
            device_addr,
            host_addr,
            frame_size: self.frame_size,
            state: Arc::new(AtomicU8::new(PageState::Published as u8)),
            writer_fence: None,
            return_queue: Arc::clone(&self.ledger.return_queue),
        }));
        Ok(Some(lease))
    }

    fn compute_release_ticket_for_page(&mut self, page_id: u32) -> Option<Ticket> {
        let entries: Vec<(ComputeStreamId, u64)> = match self.ledger.page_read_watermarks.get(&page_id)
        {
            Some(marks) => marks.iter().map(|(&sid, &seq)| (sid, seq)).collect(),
            None => return Some(Ticket::NONE),
        };
        let is_gpu = self.engine.device().is_some();
        let mut unretired: Vec<(ComputeStreamId, u64)> = Vec::new();
        let mut stale_streams: Vec<ComputeStreamId> = Vec::new();

        for (sid, seq) in entries {
            let token = ComputeSyncToken {
                stream: sid,
                sequence: seq,
            };
            if self.is_sync_retired(token) {
                stale_streams.push(sid);
            } else {
                unretired.push((sid, seq));
            }
        }
        if let Some(marks) = self.ledger.page_read_watermarks.get_mut(&page_id) {
            for sid in stale_streams {
                marks.remove(&sid);
            }
            if marks.is_empty() {
                self.ledger.page_read_watermarks.remove(&page_id);
            }
        }

        if unretired.is_empty() {
            return Some(Ticket::NONE);
        }
        if unretired.len() > 1 {
            // Multiple streams still have unretired reads on this page: defer releasing
            // the ReadLeaseHandle until <= 1 stream remains unretired.
            return None;
        }
        let (sid, seq) = unretired[0];
        if !is_gpu {
            // On CPU-only runtime, hold the ReadLeaseHandle until the virtual host
            // stream watermark retires in `poll_and_reap()`.
            return None;
        }
        let idx = sid.0 as usize;
        let Some(&timeline) = self.ledger.gpu_stream_timelines.get(idx) else {
            return Some(Ticket::NONE);
        };
        let t = Ticket::pack(timeline, seq);
        if self.engine.core().timelines().contains_ticket(t) {
            Some(t)
        } else {
            Some(Ticket::NONE)
        }
    }

    fn release_active_lease_or_defer(&mut self, lease: ActiveLease) {
        if let Some(release_t) = self.compute_release_ticket_for_page(lease.page_id) {
            let _ = self.engine.release_lease(
                Tracked(self.caps.instance.borrow()),
                lease.handle,
                lease.cap,
                release_t,
            );
        } else if let Some(prev) = self.ledger.deferred_frame_leases.insert(lease.frame.0, lease) {
            let _ = self.engine.release_lease(
                Tracked(self.caps.instance.borrow()),
                prev.handle,
                prev.cap,
                Ticket::NONE,
            );
        }
    }

    /// Protects a newly published frame whose `PageLease`s all dropped while `Sealing`
    /// if any compute stream still holds an unretired read watermark `T_read > T_write`.
    fn protect_early_dropped_published_frame(
        &mut self,
        frame: FrameId,
        page_id: u32,
    ) -> Result<(), CacheError> {
        if self.ledger.active_frame_leases.contains_key(&frame.0)
            || self.ledger.deferred_frame_leases.contains_key(&frame.0)
        {
            return Ok(());
        }
        let release_opt = self.compute_release_ticket_for_page(page_id);
        let needs_fence = match release_opt {
            None => true,
            Some(t) => t != Ticket::NONE,
        };
        if !needs_fence {
            return Ok(());
        }
        if let Some((active_lease, _, _)) = self.acquire_primary_frame_lease(frame, page_id)? {
            self.release_active_lease_or_defer(active_lease);
        }
        Ok(())
    }

    pub(crate) fn drain_ledger_returns(&mut self) {
        self.ledger.reclaim_quarantined_events();
        let items: Vec<ReturnItem> = {
            let Ok(mut guard) = self.ledger.return_queue.lock() else {
                return;
            };
            std::mem::take(&mut *guard)
        };
        for item in items {
            match item {
                ReturnItem::Reserved {
                    id: res_id,
                    abort_stream,
                } => {
                    if let Some(active) = self.ledger.active_reservations.remove(&res_id) {
                        match active {
                            ActiveReservation::Gpu { res, page_id } => {
                                if let Some(stream_id) = abort_stream {
                                    let key = res.key();
                                    let dev_addr = Some(res.device_addr());
                                    if let Ok(pending) = self.park_gpu_write_internal(
                                        res, page_id, key, stream_id, false,
                                    ) {
                                        self.ledger.pending_gpu_seals.push(PendingGpuSeal {
                                            pending,
                                            key,
                                            page_id,
                                            device_addr: dev_addr,
                                            state: Arc::new(AtomicU8::new(
                                                PageState::Aborted as u8,
                                            )),
                                            fence_completed: Arc::new(AtomicBool::new(false)),
                                            fence_slot: None,
                                            fence_weak: None,
                                            live_lease_ids: Vec::new(),
                                        });
                                    }
                                } else {
                                    self.engine.abort_gpu_write(res);
                                }
                            }
                            ActiveReservation::Host { res, key, page_id } => {
                                if abort_stream.is_some() {
                                    let host_addr = Some(res.host_addr());
                                    self.ledger.pending_host_seals.push(PendingHostSeal {
                                        res,
                                        key,
                                        page_id,
                                        host_addr,
                                        publish: false,
                                        state: Arc::new(AtomicU8::new(PageState::Aborted as u8)),
                                        live_lease_ids: Vec::new(),
                                    });
                                } else {
                                    self.engine.abort_host_write(res);
                                }
                            }
                        }
                    }
                }
                ReturnItem::Lease(lease_id) => {
                    if let Some(frame) = self.ledger.lease_id_to_frame.remove(&lease_id) {
                        let release_frame = if let Some(entry) =
                            self.ledger.active_frame_leases.get_mut(&frame.0)
                        {
                            entry.lease_ids.remove(&lease_id);
                            entry.lease_ids.is_empty()
                        } else {
                            false
                        };
                        if release_frame {
                            if let Some(entry) = self.ledger.active_frame_leases.remove(&frame.0) {
                                self.release_active_lease_or_defer(entry.lease);
                            }
                        }
                        continue;
                    }
                    // Otherwise the lease was dropped while its page was still `Sealing`.
                    // Remove its ID from `live_lease_ids` so publication will not acquire
                    // an orphaned read lease (any unretired `page_read_watermarks` are still
                    // protected upon publication by `protect_early_dropped_published_frame`).
                    for seal in &mut self.ledger.pending_gpu_seals {
                        if let Some(pos) = seal.live_lease_ids.iter().position(|&id| id == lease_id) {
                            seal.live_lease_ids.swap_remove(pos);
                            break;
                        }
                    }
                    for seal in &mut self.ledger.pending_host_seals {
                        if let Some(pos) = seal.live_lease_ids.iter().position(|&id| id == lease_id) {
                            seal.live_lease_ids.swap_remove(pos);
                            break;
                        }
                    }
                }
            }
        }
        // Retry any deferred multi-stream / CPU-fenced lease releases whose watermarks retired.
        let deferred_keys: Vec<u32> = self.ledger.deferred_frame_leases.keys().copied().collect();
        for fk in deferred_keys {
            let Some(page_id) = self.ledger.deferred_frame_leases.get(&fk).map(|l| l.page_id) else {
                continue;
            };
            if let Some(release_t) = self.compute_release_ticket_for_page(page_id) {
                if let Some(lease) = self.ledger.deferred_frame_leases.remove(&fk) {
                    let _ = self.engine.release_lease(
                        Tracked(self.caps.instance.borrow()),
                        lease.handle,
                        lease.cap,
                        release_t,
                    );
                }
            }
        }
    }

    pub(crate) fn shutdown_page_ledger(&mut self) {
        // Synchronize registered GPU compute streams before aborting reservations or
        // force-releasing leases so no in-flight GPU work can touch reclaimed frames.
        if self.engine.device().is_some() {
            for idx in 0..self.ledger.gpu_streams.len() {
                if let Ok((stream, timeline)) = RT::stream_parts(&mut self.ledger.gpu_streams[idx]) {
                    let next_seq = self.engine.core().timelines().next_sequences()[timeline as usize];
                    if next_seq > 1 {
                        let last_t = Ticket::pack(timeline, next_seq - 1);
                        let _ = self.engine.synchronize_caller_stream(
                            stream,
                            timeline,
                            last_t,
                            Tracked(self.caps.instance.borrow()),
                        );
                    }
                }
            }
        }

        self.drain_ledger_returns();

        // Abort all unparked reservations immediately now that streams are synced.
        let res_ids: Vec<u64> = self.ledger.active_reservations.keys().copied().collect();
        for id in res_ids {
            if let Some(active) = self.ledger.active_reservations.remove(&id) {
                match active {
                    ActiveReservation::Gpu { res, .. } => self.engine.abort_gpu_write(res),
                    ActiveReservation::Host { res, .. } => self.engine.abort_host_write(res),
                }
            }
        }

        // Synchronize once more in case `drain_ledger_returns` parked a fenced abort.
        if self.engine.device().is_some() {
            for idx in 0..self.ledger.gpu_streams.len() {
                if let Ok((stream, timeline)) = RT::stream_parts(&mut self.ledger.gpu_streams[idx]) {
                    let next_seq = self.engine.core().timelines().next_sequences()[timeline as usize];
                    if next_seq > 1 {
                        let last_t = Ticket::pack(timeline, next_seq - 1);
                        let _ = self.engine.synchronize_caller_stream(
                            stream,
                            timeline,
                            last_t,
                            Tracked(self.caps.instance.borrow()),
                        );
                    }
                }
            }
        }

        // Advance virtual host streams and reap all pending seals/fences.
        for idx in 0..self.ledger.host_stream_next_seq.len() {
            self.ledger.host_stream_retired_seq[idx] = self.ledger.host_stream_next_seq[idx];
        }
        let _ = self.poll_and_reap();

        // Mark any remaining fences completed and drop quarantined events before teardown.
        for fence in &self.ledger.pending_gpu_fences {
            fence.completed.store(true, Ordering::Release);
        }
        for seal in &self.ledger.pending_gpu_seals {
            seal.fence_completed.store(true, Ordering::Release);
            if let Some(ref slot) = seal.fence_slot {
                if let Ok(mut g) = slot.lock() {
                    *g = None;
                }
            }
        }
        self.ledger.quarantined_events.clear();

        // Force-release any remaining active or deferred read leases now that streams are synced.
        self.ledger.lease_id_to_frame.clear();
        let frame_keys: Vec<u32> = self.ledger.active_frame_leases.keys().copied().collect();
        for fk in frame_keys {
            if let Some(entry) = self.ledger.active_frame_leases.remove(&fk) {
                let _ = self.engine.release_lease(
                    Tracked(self.caps.instance.borrow()),
                    entry.lease.handle,
                    entry.lease.cap,
                    Ticket::NONE,
                );
            }
        }
        let deferred = std::mem::take(&mut self.ledger.deferred_frame_leases);
        for (_, lease) in deferred {
            let _ = self.engine.release_lease(
                Tracked(self.caps.instance.borrow()),
                lease.handle,
                lease.cap,
                Ticket::NONE,
            );
        }
        self.ledger.transient_pinned_frames.clear();
        let _ = self.engine.reclaim_all_draining();
    }

    fn pin_existing_sealing_or_published(
        &mut self,
        key: ObjectKey,
    ) -> Result<Option<PageLease>, CacheError> {
        let primary_kind = self.primary_tier_kind();
        let primary_tier = self.primary_tier_id();

        // 1. Check already-published frames on the primary tier.
        if let Some(frame) = self.lookup_tier_fast(key, primary_kind, primary_tier) {
            if let Some(lease) = self.make_published_lease_for_frame(key, frame)? {
                self.policy.eviction.on_access(primary_kind, key, frame);
                return Ok(Some(lease));
            }
        }

        // 2. Check in-flight `Sealing` GPU writes targeting `key`.
        if let Some(idx) = self
            .ledger
            .pending_gpu_seals
            .iter()
            .position(|s| s.key == key && s.pending.will_publish())
        {
            let lease_id = self.ledger.alloc_lease_id();
            let seal = &mut self.ledger.pending_gpu_seals[idx];
            seal.live_lease_ids.push(lease_id);
            let lease = PageLease(Arc::new(PageLeaseInner {
                lease_id,
                page_id: seal.page_id,
                key,
                device_addr: seal.device_addr,
                host_addr: None,
                frame_size: self.frame_size,
                state: Arc::clone(&seal.state),
                writer_fence: seal.fence_slot.as_ref().map(Arc::clone),
                return_queue: Arc::clone(&self.ledger.return_queue),
            }));
            return Ok(Some(lease));
        }

        // 3. Check in-flight `Sealing` Host writes targeting `key` (CPU-only parity).
        if let Some(idx) = self
            .ledger
            .pending_host_seals
            .iter()
            .position(|s| s.key == key && s.publish)
        {
            let lease_id = self.ledger.alloc_lease_id();
            let seal = &mut self.ledger.pending_host_seals[idx];
            seal.live_lease_ids.push(lease_id);
            let lease = PageLease(Arc::new(PageLeaseInner {
                lease_id,
                page_id: seal.page_id,
                key,
                device_addr: None,
                host_addr: seal.host_addr,
                frame_size: self.frame_size,
                state: Arc::clone(&seal.state),
                writer_fence: None,
                return_queue: Arc::clone(&self.ledger.return_queue),
            }));
            return Ok(Some(lease));
        }

        Ok(None)
    }

    fn park_gpu_write_internal(
        &mut self,
        res: GpuWriteReservation,
        page_id: u32,
        final_key: ObjectKey,
        stream_id: ComputeStreamId,
        publish: bool,
    ) -> Result<PendingExternalDeviceWrite<RT::Event>, CacheError> {
        let idx = stream_id.0 as usize;
        if idx >= self.ledger.gpu_streams.len() {
            self.engine.abort_gpu_write(res);
            return Err(CacheError::Core(CoreError::InvalidArgument));
        }
        let mut res = res;
        if res.key() != final_key {
            if let Err(e) = self.engine.rebind_gpu_write_key(&mut res, final_key) {
                self.engine.abort_gpu_write(res);
                return Err(CacheError::Core(e));
            }
        }
        let event = match self.alloc_or_pop_event() {
            Ok(ev) => ev,
            Err(e) => {
                self.engine.abort_gpu_write(res);
                return Err(e);
            }
        };
        let (stream, timeline) = match RT::stream_parts(&mut self.ledger.gpu_streams[idx]) {
            Ok(parts) => parts,
            Err(e) => {
                self.ledger.free_events.push(event);
                self.engine.abort_gpu_write(res);
                return Err(e);
            }
        };
        let _ = page_id;
        match self.engine.park_external_gpu_write(
            res,
            stream,
            timeline,
            event,
            publish,
            Tracked(self.caps.instance.borrow()),
        ) {
            Ok(pending) => Ok(pending),
            Err((e, res, ev)) => {
                self.ledger.free_events.push(ev);
                self.engine.abort_gpu_write(res);
                Err(CacheError::Core(e))
            }
        }
    }
    fn promote_pinned_dram_frame_to_gpu(
        &mut self,
        key: ObjectKey,
        dram_frame: FrameId,
        host_tier: TierId,
        gpu_tier: TierId,
    ) -> Result<Option<FrameId>, CacheError> {
        if self.engine.core().tier_ready_count(gpu_tier).unwrap_or(0) == 0 {
            let _ = self.poll_and_reap();
        }
        self.ensure_tier_space(TierKind::GpuVram)?;
        if !self.frame_matches_key_tier(key, dram_frame, host_tier) {
            return Ok(None);
        }
        let (_ver, gpu_frame) = self.copy_hop_internal(dram_frame, gpu_tier)?;
        Ok(Some(gpu_frame))
    }

    #[cfg(test)]
    fn test_publish_first_host_seal_without_retiring_streams(&mut self) -> Result<(), CacheError> {
        let seal = self.ledger.pending_host_seals.remove(0);
        let (_ver, frame) = self
            .engine
            .commit_host_write(Tracked(self.caps.instance.borrow()), seal.res)
            .map_err(CacheError::Core)?;
        self.index_insert(TierKind::HostDram, seal.key, frame);
        self.policy
            .eviction
            .on_insert(TierKind::HostDram, seal.key, frame);
        if seal.live_lease_ids.is_empty() {
            self.protect_early_dropped_published_frame(frame, seal.page_id)?;
        }
        Ok(())
    }
}

impl<'a, T, E, P, R, RT: DeviceRuntime> PageLedger for VeriCache<'a, T, E, P, R, RT>
where
    T: ByteTransport,
    E: EvictionPolicy,
    P: TieringPolicy,
    R: PeerRoutingPolicy,
{
    fn total_pages(&self) -> u32 {
        self.primary_slab_bounds().1
    }

    fn frame_size(&self) -> usize {
        self.frame_size
    }

    fn free_pages(&self) -> u32 {
        let tier = self.primary_tier_id();
        self.engine
            .core()
            .tier_ready_count(tier)
            .unwrap_or(0)
            .min(u32::MAX as usize) as u32
    }

    fn probe_local(&self, keys: &[ObjectKey]) -> Vec<Option<HitLocation>> {
        self.contains_batch_local(keys)
    }

    fn register_compute_stream(&mut self, raw_stream: usize) -> Result<ComputeStreamId, CacheError> {
        if self.engine.device().is_some() {
            if let Some(&existing) = self.ledger.gpu_stream_raw_map.get(&raw_stream) {
                return Ok(existing);
            }
            let mut adopted =
                RT::adopt_external_stream(&mut self.engine, &mut self.caps, raw_stream)?;
            let (_, timeline) = RT::stream_parts(&mut adopted)?;
            let id = ComputeStreamId(self.ledger.gpu_streams.len() as u32);
            self.ledger.gpu_streams.push(adopted);
            self.ledger.gpu_stream_timelines.push(timeline);
            self.ledger.gpu_stream_raw_map.insert(raw_stream, id);
            Ok(id)
        } else {
            if let Some(&existing) = self.ledger.host_stream_raw_map.get(&raw_stream) {
                return Ok(existing);
            }
            let id = ComputeStreamId(self.ledger.host_stream_next_seq.len() as u32);
            self.ledger.host_stream_next_seq.push(0);
            self.ledger.host_stream_retired_seq.push(0);
            self.ledger.host_stream_raw_map.insert(raw_stream, id);
            Ok(id)
        }
    }

    fn record_compute_sync(&mut self, stream: ComputeStreamId) -> Result<ComputeSyncToken, CacheError> {
        let idx = stream.0 as usize;
        if self.engine.device().is_some() {
            if idx >= self.ledger.gpu_streams.len() {
                return Err(CacheError::Core(CoreError::InvalidArgument));
            }
            let mut event = self.alloc_or_pop_event()?;
            let (raw_s, timeline) = RT::stream_parts(&mut self.ledger.gpu_streams[idx])?;
            let fence_ticket = match self.engine.record_caller_stream_fence(
                raw_s,
                timeline,
                &mut event,
                Tracked(self.caps.instance.borrow()),
            ) {
                Ok(t) => t,
                Err(e) => {
                    self.ledger.free_events.push(event);
                    return Err(CacheError::Core(e));
                }
            };
            let seq = fence_ticket.seq();
            self.ledger.pending_gpu_fences.push(PendingGpuFence {
                event,
                timeline,
                fence_ticket,
                completed: Arc::new(AtomicBool::new(false)),
                fence_weak: None,
            });
            Ok(ComputeSyncToken {
                stream,
                sequence: seq,
            })
        } else {
            if idx >= self.ledger.host_stream_next_seq.len() {
                return Err(CacheError::Core(CoreError::InvalidArgument));
            }
            self.ledger.host_stream_next_seq[idx] += 1;
            let seq = self.ledger.host_stream_next_seq[idx];
            Ok(ComputeSyncToken {
                stream,
                sequence: seq,
            })
        }
    }

    fn record_stream_fence(
        &mut self,
        stream: ComputeStreamId,
    ) -> Result<Option<EventFence>, CacheError> {
        let idx = stream.0 as usize;
        if self.engine.device().is_some() {
            if idx >= self.ledger.gpu_streams.len() {
                return Err(CacheError::Core(CoreError::InvalidArgument));
            }
            let mut event = self.alloc_or_pop_event()?;
            let (raw_s, timeline) = RT::stream_parts(&mut self.ledger.gpu_streams[idx])?;
            let fence_ticket = match self.engine.record_caller_stream_fence(
                raw_s,
                timeline,
                &mut event,
                Tracked(self.caps.instance.borrow()),
            ) {
                Ok(t) => t,
                Err(e) => {
                    self.ledger.free_events.push(event);
                    return Err(CacheError::Core(e));
                }
            };
            let raw_handle = event.raw_handle();
            let completed = Arc::new(AtomicBool::new(false));
            let fence_id = self.ledger.alloc_fence_id();
            let inner = Arc::new(EventFenceInner {
                fence_id,
                raw_handle,
                completed: Arc::clone(&completed),
            });
            let weak = Arc::downgrade(&inner);
            self.ledger.pending_gpu_fences.push(PendingGpuFence {
                event,
                timeline,
                fence_ticket,
                completed,
                fence_weak: Some(weak),
            });
            Ok(Some(EventFence(inner)))
        } else {
            if idx >= self.ledger.host_stream_next_seq.len() {
                return Err(CacheError::Core(CoreError::InvalidArgument));
            }
            self.ledger.host_stream_next_seq[idx] += 1;
            Ok(None)
        }
    }

    fn is_sync_retired(&self, sync: ComputeSyncToken) -> bool {
        if sync.is_none() {
            return true;
        }
        let idx = sync.stream.0 as usize;
        if self.engine.device().is_some() {
            let Some(&timeline) = self.ledger.gpu_stream_timelines.get(idx) else {
                return true;
            };
            let t = Ticket::pack(timeline, sync.sequence);
            !self.engine.core().timelines().contains_ticket(t)
                || self.engine.core().timelines().is_retired(t)
        } else {
            self.ledger
                .host_stream_retired_seq
                .get(idx)
                .is_none_or(|&retired| sync.sequence <= retired)
        }
    }

    fn reserve_page(&mut self) -> Result<ReservedPage, CacheError> {
        self.drain_ledger_returns();
        let primary_kind = self.primary_tier_kind();
        let primary_tier = self.primary_tier_id();
        if self.engine.core().tier_ready_count(primary_tier).unwrap_or(0) == 0 {
            let _ = self.poll_and_reap();
        }
        if self.engine.core().tier_ready_count(primary_tier).unwrap_or(0) == 0 {
            self.ensure_tier_space(primary_kind)?;
        }

        let key = self.ledger.alloc_placeholder_key();
        let res_id = self.ledger.alloc_reservation_id();
        if self.engine.device().is_some() {
            let res = self.engine.begin_gpu_write(key).map_err(CacheError::Core)?;
            let page_id = self.page_id_of_frame(res.frame());
            let dev_addr = Some(res.device_addr());
            let frame_size = res.frame_size();
            self.ledger
                .active_reservations
                .insert(res_id, ActiveReservation::Gpu { res, page_id });
            Ok(ReservedPage {
                reservation_id: res_id,
                page_id,
                key,
                device_addr: dev_addr,
                host_addr: None,
                frame_size,
                return_queue: Arc::clone(&self.ledger.return_queue),
                abort_stream: None,
                disarmed: false,
            })
        } else {
            let res = self.engine.begin_host_write(key).map_err(CacheError::Core)?;
            let page_id = self.page_id_of_frame(res.frame());
            let host_addr = Some(res.host_addr());
            let frame_size = res.frame_size();
            self.ledger
                .active_reservations
                .insert(res_id, ActiveReservation::Host { res, key, page_id });
            Ok(ReservedPage {
                reservation_id: res_id,
                page_id,
                key,
                device_addr: None,
                host_addr,
                frame_size,
                return_queue: Arc::clone(&self.ledger.return_queue),
                abort_stream: None,
                disarmed: false,
            })
        }
    }

    fn abort_reserved(
        &mut self,
        page: ReservedPage,
        in_flight: Option<ComputeStreamId>,
    ) -> Result<(), CacheError> {
        let page_key = page.key();
        let res_id = page.disarm();
        let Some(active) = self.ledger.active_reservations.remove(&res_id) else {
            return Err(CacheError::Core(CoreError::InvalidArgument));
        };
        match active {
            ActiveReservation::Gpu { res, page_id } => {
                if let Some(stream_id) = in_flight {
                    let key = res.key();
                    let dev_addr = Some(res.device_addr());
                    let pending = self.park_gpu_write_internal(res, page_id, key, stream_id, false)?;
                    self.ledger.pending_gpu_seals.push(PendingGpuSeal {
                        pending,
                        key,
                        page_id,
                        device_addr: dev_addr,
                        state: Arc::new(AtomicU8::new(PageState::Aborted as u8)),
                        fence_completed: Arc::new(AtomicBool::new(false)),
                        fence_slot: None,
                        fence_weak: None,
                        live_lease_ids: Vec::new(),
                    });
                } else {
                    self.engine.abort_gpu_write(res);
                }
            }
            ActiveReservation::Host { res, page_id, .. } => {
                if in_flight.is_some() {
                    let host_addr = Some(res.host_addr());
                    self.ledger.pending_host_seals.push(PendingHostSeal {
                        res,
                        key: page_key,
                        page_id,
                        host_addr,
                        publish: false,
                        state: Arc::new(AtomicU8::new(PageState::Aborted as u8)),
                        live_lease_ids: Vec::new(),
                    });
                } else {
                    self.engine.abort_host_write(res);
                }
            }
        }
        Ok(())
    }

    fn seal_reserved(
        &mut self,
        page: ReservedPage,
        final_key: ObjectKey,
        stream: Option<ComputeStreamId>,
    ) -> Result<SealOutcome, CacheError> {
        if final_key.0[0] == PLACEHOLDER_KEY_DOMAIN {
            return Err(CacheError::Core(CoreError::InvalidArgument));
        }
        self.drain_ledger_returns();
        let page_key = page.key();
        let res_id = page.disarm();
        let Some(active) = self.ledger.active_reservations.remove(&res_id) else {
            return Err(CacheError::Core(CoreError::InvalidArgument));
        };

        // Check if `final_key` is already resident or currently sealing on the primary tier.
        if let Some(existing_lease) = self.pin_existing_sealing_or_published(final_key)? {
            match active {
                ActiveReservation::Gpu { res, page_id } => {
                    if let Some(stream_id) = stream {
                        let key = res.key();
                        let dev_addr = Some(res.device_addr());
                        let pending =
                            self.park_gpu_write_internal(res, page_id, key, stream_id, false)?;
                        self.ledger.pending_gpu_seals.push(PendingGpuSeal {
                            pending,
                            key,
                            page_id,
                            device_addr: dev_addr,
                            state: Arc::new(AtomicU8::new(PageState::Aborted as u8)),
                            fence_completed: Arc::new(AtomicBool::new(false)),
                            fence_slot: None,
                            fence_weak: None,
                            live_lease_ids: Vec::new(),
                        });
                    } else {
                        self.engine.abort_gpu_write(res);
                    }
                }
                ActiveReservation::Host { res, page_id, .. } => {
                    if stream.is_some() {
                        let host_addr = Some(res.host_addr());
                        self.ledger.pending_host_seals.push(PendingHostSeal {
                            res,
                            key: page_key,
                            page_id,
                            host_addr,
                            publish: false,
                            state: Arc::new(AtomicU8::new(PageState::Aborted as u8)),
                            live_lease_ids: Vec::new(),
                        });
                    } else {
                        self.engine.abort_host_write(res);
                    }
                }
            }
            return Ok(SealOutcome {
                lease: existing_lease,
                superseded_existing: true,
            });
        }

        match active {
            ActiveReservation::Gpu { res, page_id } => {
                let Some(stream_id) = stream else {
                    self.engine.abort_gpu_write(res);
                    return Err(CacheError::Core(CoreError::InvalidArgument));
                };
                let dev_addr = Some(res.device_addr());
                let pending =
                    self.park_gpu_write_internal(res, page_id, final_key, stream_id, true)?;
                let ev_handle = pending.event_raw_handle();
                let fence_completed = Arc::new(AtomicBool::new(false));
                let (fence_slot, fence_weak) = if ev_handle != 0 {
                    let fence_id = self.ledger.alloc_fence_id();
                    let inner = Arc::new(EventFenceInner {
                        fence_id,
                        raw_handle: ev_handle,
                        completed: Arc::clone(&fence_completed),
                    });
                    let weak = Arc::downgrade(&inner);
                    let slot = Arc::new(Mutex::new(Some(EventFence(inner))));
                    (Some(slot), Some(weak))
                } else {
                    (None, None)
                };
                let state = Arc::new(AtomicU8::new(PageState::Sealing as u8));
                let lease_id = self.ledger.alloc_lease_id();
                let lease = PageLease(Arc::new(PageLeaseInner {
                    lease_id,
                    page_id,
                    key: final_key,
                    device_addr: dev_addr,
                    host_addr: None,
                    frame_size: self.frame_size,
                    state: Arc::clone(&state),
                    writer_fence: fence_slot.as_ref().map(Arc::clone),
                    return_queue: Arc::clone(&self.ledger.return_queue),
                }));
                self.ledger.pending_gpu_seals.push(PendingGpuSeal {
                    pending,
                    key: final_key,
                    page_id,
                    device_addr: dev_addr,
                    state,
                    fence_completed,
                    fence_slot,
                    fence_weak,
                    live_lease_ids: vec![lease_id],
                });
                Ok(SealOutcome {
                    lease,
                    superseded_existing: false,
                })
            }
            ActiveReservation::Host { mut res, page_id, .. } => {
                let host_addr = Some(res.host_addr());
                if let Err(e) = self.engine.rebind_host_write_key(&mut res, final_key) {
                    self.engine.abort_host_write(res);
                    return Err(CacheError::Core(e));
                }
                if stream.is_some() {
                    // Asynchronous `Sealing` parity on CPU-only runtime: keep the frame in
                    // `STATE_INITIALIZING` until `poll_and_reap()` promotes it to `Published`.
                    let state = Arc::new(AtomicU8::new(PageState::Sealing as u8));
                    let lease_id = self.ledger.alloc_lease_id();
                    let lease = PageLease(Arc::new(PageLeaseInner {
                        lease_id,
                        page_id,
                        key: final_key,
                        device_addr: None,
                        host_addr,
                        frame_size: self.frame_size,
                        state: Arc::clone(&state),
                        writer_fence: None,
                        return_queue: Arc::clone(&self.ledger.return_queue),
                    }));
                    self.ledger.pending_host_seals.push(PendingHostSeal {
                        res,
                        key: final_key,
                        page_id,
                        host_addr,
                        publish: true,
                        state,
                        live_lease_ids: vec![lease_id],
                    });
                    Ok(SealOutcome {
                        lease,
                        superseded_existing: false,
                    })
                } else {
                    let (_ver, frame) = self
                        .engine
                        .commit_host_write(Tracked(self.caps.instance.borrow()), res)
                        .map_err(CacheError::Core)?;
                    self.index_insert(TierKind::HostDram, final_key, frame);
                    self.policy
                        .eviction
                        .on_insert(TierKind::HostDram, final_key, frame);
                    let lease = self
                        .make_published_lease_for_frame(final_key, frame)?
                        .ok_or(CacheError::Core(CoreError::StaleReplica))?;
                    Ok(SealOutcome {
                        lease,
                        superseded_existing: false,
                    })
                }
            }
        }
    }

    fn lookup_and_pin(&mut self, key: ObjectKey) -> Result<Option<PageLease>, CacheError> {
        self.drain_ledger_returns();
        self.pin_existing_sealing_or_published(key)
    }

    fn promote_to_hot(
        &mut self,
        key: ObjectKey,
        _stream: Option<ComputeStreamId>,
    ) -> Result<Option<PageLease>, CacheError> {
        self.drain_ledger_returns();
        if let Some(lease) = self.pin_existing_sealing_or_published(key)? {
            return Ok(Some(lease));
        }

        if let Some(gpu_tier) = self.engine.device_tier() {
            let host_tier = self.engine.host_tier();
            let dram_frame = if let Some(df) =
                self.lookup_tier_fast(key, TierKind::HostDram, host_tier)
            {
                self.policy.eviction.on_access(TierKind::HostDram, key, df);
                Some(df)
            } else if let Some(df) = self.warm_host_from_nvme(key)? {
                Some(df)
            } else if !self.peer_metas.is_empty() {
                if let Some((df, _node)) = self.fetch_from_peers(key, DataDomain::Gpu)? {
                    Some(df)
                } else {
                    None
                }
            } else {
                None
            };

            let Some(dram_frame) = dram_frame else {
                return Ok(None);
            };
            // Pin `dram_frame` transiently while freeing GPU space so cascading GPU -> DRAM
            // demotion cannot evict or overwrite our source DRAM frame before `copy_hop_internal`.
            self.ledger.pin_transient_frame(dram_frame);
            let hop_res = self.promote_pinned_dram_frame_to_gpu(key, dram_frame, host_tier, gpu_tier);
            self.ledger.unpin_transient_frame(dram_frame);
            let Some(gpu_frame) = hop_res? else {
                return Ok(None);
            };
            self.index_insert(TierKind::GpuVram, key, gpu_frame);
            self.policy
                .eviction
                .on_insert(TierKind::GpuVram, key, gpu_frame);
            self.make_published_lease_for_frame(key, gpu_frame)
        } else {
            let dram_frame = if let Some(df) = self.warm_host_from_nvme(key)? {
                Some(df)
            } else if !self.peer_metas.is_empty() {
                if let Some((df, _node)) = self.fetch_from_peers(key, DataDomain::Host)? {
                    Some(df)
                } else {
                    None
                }
            } else {
                None
            };
            let Some(dram_frame) = dram_frame else {
                return Ok(None);
            };
            self.make_published_lease_for_frame(key, dram_frame)
        }
    }

    fn record_page_read(&mut self, page_id: u32, sync: ComputeSyncToken) {
        if sync.is_none() {
            return;
        }
        let entry = self
            .ledger
            .page_read_watermarks
            .entry(page_id)
            .or_default()
            .entry(sync.stream)
            .or_insert(0);
        if sync.sequence > *entry {
            *entry = sync.sequence;
        }
    }

    fn evict_cold(&mut self, count: usize) -> Result<usize, CacheError> {
        self.drain_ledger_returns();
        let primary_kind = self.primary_tier_kind();
        let primary_tier = self.primary_tier_id();
        let mut evicted = self
            .engine
            .reclaim_draining(primary_tier, count.max(16))
            .unwrap_or(0);
        let mut skipped_pinned: Vec<(ObjectKey, FrameId)> = Vec::new();
        let max_scan = self.engine.core().frame_count().saturating_mul(2) + 16;
        let mut scans = 0usize;

        while evicted < count && scans < max_scan {
            scans += 1;
            let Some((vkey, vframe)) = self.policy.eviction.select_victim(primary_kind) else {
                break;
            };
            if !self.frame_valid_published_on_tier(vkey, vframe, primary_tier) {
                self.stats.policy_victims_rejected += 1;
                continue;
            }
            if self.ledger.is_frame_pinned(vframe) {
                skipped_pinned.push((vkey, vframe));
                continue;
            }
            self.demote_victim_if_configured(primary_kind, vkey, vframe);
            let _ = self.engine.drain_and_evict_frame_across_peers(
                vframe,
                self.cooperative_revoke_spin_budget,
                Tracked(self.caps.instance.borrow()),
            );
            let _ = self.poll_peers_nonblocking_inner(false);
            let reclaimed_now = self.engine.reclaim_draining(primary_tier, 16).unwrap_or(0);
            self.index_remove(primary_kind, vkey, vframe);
            self.policy.eviction.on_remove(primary_kind, vkey, vframe);
            if self.engine.core().frame_state(vframe) == Some(STATE_EMPTY) || reclaimed_now > 0 {
                evicted += reclaimed_now.max(1);
            } else {
                self.stats.policy_victims_pinned += 1;
            }
        }

        for (k, f) in skipped_pinned {
            self.policy.eviction.on_insert_cold(primary_kind, k, f);
        }
        Ok(evicted)
    }

    fn poll_and_reap(&mut self) -> Result<ReapSummary, CacheError> {
        let mut summary = ReapSummary::default();
        self.ledger.reclaim_quarantined_events();

        // 1. Advance GPU fence events before draining returns so retired watermarks
        //    unblock deferred or freshly returned read leases immediately.
        let mut fi = 0;
        while fi < self.ledger.pending_gpu_fences.len() {
            let completed = self
                .engine
                .advance_caller_timeline_event(
                    &self.ledger.pending_gpu_fences[fi].event,
                    self.ledger.pending_gpu_fences[fi].timeline,
                    self.ledger.pending_gpu_fences[fi].fence_ticket,
                    Tracked(self.caps.instance.borrow()),
                )
                .map_err(CacheError::Core)?;
            if completed {
                let fence = self.ledger.pending_gpu_fences.swap_remove(fi);
                fence.completed.store(true, Ordering::Release);
                self.ledger
                    .recycle_or_quarantine_event(fence.fence_weak, fence.event);
                summary.completed_fences += 1;
            } else {
                fi += 1;
            }
        }

        // Advance virtual host compute stream fences on CPU-only runtimes.
        if self.engine.device().is_none() {
            for idx in 0..self.ledger.host_stream_next_seq.len() {
                let next = self.ledger.host_stream_next_seq[idx];
                let retired = self.ledger.host_stream_retired_seq[idx];
                if next > retired {
                    summary.completed_fences += (next - retired) as usize;
                    self.ledger.host_stream_retired_seq[idx] = next;
                }
            }
        }

        // 2. Drain RAII drops from ReservedPage and PageLease handles.
        self.drain_ledger_returns();

        // 3. Poll in-flight GPU external writes (Sealing -> Published / Aborted).
        let gpu_seals = std::mem::take(&mut self.ledger.pending_gpu_seals);
        let mut still_pending_gpu = Vec::with_capacity(gpu_seals.len());
        let mut gpu_iter = gpu_seals.into_iter();
        while let Some(seal) = gpu_iter.next() {
            match self
                .engine
                .poll_external_gpu_write(seal.pending, Tracked(self.caps.instance.borrow()))
            {
                Ok(ExternalWritePoll::Pending(pending)) => {
                    still_pending_gpu.push(PendingGpuSeal { pending, ..seal });
                }
                Ok(ExternalWritePoll::Published {
                    frame,
                    version: _,
                    event,
                }) => {
                    seal.fence_completed.store(true, Ordering::Release);
                    if let Some(ref slot) = seal.fence_slot {
                        if let Ok(mut g) = slot.lock() {
                            *g = None;
                        }
                    }
                    self.ledger
                        .recycle_or_quarantine_event(seal.fence_weak, event);
                    self.index_insert(TierKind::GpuVram, seal.key, frame);
                    self.policy
                        .eviction
                        .on_insert(TierKind::GpuVram, seal.key, frame);
                    if !seal.live_lease_ids.is_empty() {
                        match self.pin_frame_for_lease_ids(
                            frame,
                            seal.page_id,
                            &seal.live_lease_ids,
                        ) {
                            Ok(true) => {
                                seal.state
                                    .store(PageState::Published as u8, Ordering::Release);
                            }
                            Ok(false) => {
                                seal.state
                                    .store(PageState::Aborted as u8, Ordering::Release);
                                still_pending_gpu.extend(gpu_iter);
                                self.ledger.pending_gpu_seals = still_pending_gpu;
                                return Err(CacheError::Core(CoreError::StaleReplica));
                            }
                            Err(err) => {
                                seal.state
                                    .store(PageState::Aborted as u8, Ordering::Release);
                                still_pending_gpu.extend(gpu_iter);
                                self.ledger.pending_gpu_seals = still_pending_gpu;
                                return Err(err);
                            }
                        }
                    } else {
                        // Every PageLease dropped while `Sealing`, but an ahead-of-time reader
                        // may still hold an unretired read watermark `T_read > T_write`.
                        if let Err(err) =
                            self.protect_early_dropped_published_frame(frame, seal.page_id)
                        {
                            still_pending_gpu.extend(gpu_iter);
                            self.ledger.pending_gpu_seals = still_pending_gpu;
                            return Err(err);
                        }
                        seal.state
                            .store(PageState::Published as u8, Ordering::Release);
                    }
                    summary.published += 1;
                }
                Ok(ExternalWritePoll::Aborted { frame: _, event }) => {
                    seal.fence_completed.store(true, Ordering::Release);
                    if let Some(ref slot) = seal.fence_slot {
                        if let Ok(mut g) = slot.lock() {
                            *g = None;
                        }
                    }
                    self.ledger
                        .recycle_or_quarantine_event(seal.fence_weak, event);
                    seal.state
                        .store(PageState::Aborted as u8, Ordering::Release);
                    summary.aborted += 1;
                }
                Err((e, pending)) => {
                    still_pending_gpu.push(PendingGpuSeal { pending, ..seal });
                    still_pending_gpu.extend(gpu_iter);
                    self.ledger.pending_gpu_seals = still_pending_gpu;
                    return Err(CacheError::Core(e));
                }
            }
        }
        self.ledger.pending_gpu_seals = still_pending_gpu;

        // 4. Complete in-flight Host seals on CPU-only runtimes.
        let host_seals = std::mem::take(&mut self.ledger.pending_host_seals);
        let mut host_iter = host_seals.into_iter();
        while let Some(seal) = host_iter.next() {
            if seal.publish {
                let (_ver, frame) = match self
                    .engine
                    .commit_host_write(Tracked(self.caps.instance.borrow()), seal.res)
                {
                    Ok(pair) => pair,
                    Err(e) => {
                        self.ledger.pending_host_seals.extend(host_iter);
                        return Err(CacheError::Core(e));
                    }
                };
                self.index_insert(TierKind::HostDram, seal.key, frame);
                self.policy
                    .eviction
                    .on_insert(TierKind::HostDram, seal.key, frame);
                if !seal.live_lease_ids.is_empty() {
                    match self.pin_frame_for_lease_ids(frame, seal.page_id, &seal.live_lease_ids) {
                        Ok(true) => {
                            seal.state
                                .store(PageState::Published as u8, Ordering::Release);
                        }
                        Ok(false) => {
                            seal.state
                                .store(PageState::Aborted as u8, Ordering::Release);
                            self.ledger.pending_host_seals.extend(host_iter);
                            return Err(CacheError::Core(CoreError::StaleReplica));
                        }
                        Err(err) => {
                            seal.state
                                .store(PageState::Aborted as u8, Ordering::Release);
                            self.ledger.pending_host_seals.extend(host_iter);
                            return Err(err);
                        }
                    }
                } else {
                    if let Err(err) =
                        self.protect_early_dropped_published_frame(frame, seal.page_id)
                    {
                        self.ledger.pending_host_seals.extend(host_iter);
                        return Err(err);
                    }
                    seal.state
                        .store(PageState::Published as u8, Ordering::Release);
                }
                summary.published += 1;
            } else {
                self.engine.abort_host_write(seal.res);
                seal.state
                    .store(PageState::Aborted as u8, Ordering::Release);
                summary.aborted += 1;
            }
        }

        // 5. Reap NVMe spills, RDMA peers, and draining frames across all tiers.
        let poll_summary = self.poll()?;
        summary.reclaimed += poll_summary.reclaimed_frames;
        Ok(summary)
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::CpuOnlyRuntime;
    use crate::policy::DefaultPolicy;
    use crate::resources::StorageConfig;
    use crate::transport::NoTransport;

    fn test_key(id: u64) -> ObjectKey {
        ObjectKey([id, 0xCAFE, 0, 0])
    }

    #[test]
    fn cpu_page_ledger_sealing_dedup_fenced_reclaim_and_eviction() {
        let cfg = StorageConfig::new(0, 4096, 4).with_version_quota(1024);
        VeriCache::<NoTransport, _, _, _, CpuOnlyRuntime>::with_runtime_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let ledger: &mut dyn PageLedger = cache;
                assert_eq!(ledger.total_pages(), 4);
                assert_eq!(ledger.free_pages(), 4);
                assert_eq!(ledger.frame_size(), 4096);

                let s0 = ledger.register_compute_stream(0x1000)?;
                let s1 = ledger.register_compute_stream(0x2000)?;
                // Idempotent stream registration returns same id.
                assert_eq!(ledger.register_compute_stream(0x1000)?, s0);

                // 1. Reserve -> async seal -> Sealing state -> poll_and_reap -> Published.
                let r1 = ledger.reserve_page()?;
                assert_eq!(ledger.free_pages(), 3);
                let p1 = r1.page_id();
                let out1 = ledger.seal_reserved(r1, test_key(1), Some(s0))?;
                assert!(!out1.superseded_existing);
                assert_eq!(out1.lease.page_id(), p1);
                assert!(out1.lease.is_sealing());
                assert!(!out1.lease.is_published());

                // 2. Duplicate seal while k1 is still Sealing deduplicates onto p1.
                let r1_dup = ledger.reserve_page()?;
                assert_ne!(r1_dup.page_id(), p1);
                let out1_dup = ledger.seal_reserved(r1_dup, test_key(1), Some(s0))?;
                assert!(out1_dup.superseded_existing);
                assert_eq!(out1_dup.lease.page_id(), p1);
                assert!(out1_dup.lease.is_sealing());

                // 3. Early drop during Sealing still publishes key(2) cleanly unpinned.
                let r2 = ledger.reserve_page()?;
                let out2 = ledger.seal_reserved(r2, test_key(2), Some(s0))?;
                assert!(out2.lease.is_sealing());
                drop(out2.lease);

                let reap1 = ledger.poll_and_reap()?;
                assert_eq!(reap1.published, 2);
                assert_eq!(reap1.aborted, 1);
                assert!(out1.lease.is_published());
                assert!(out1_dup.lease.is_published());
                // 2 pages resident (k1 pinned, k2 unpinned) -> 2 free pages.
                assert_eq!(ledger.free_pages(), 2);

                // 4. Multi-stream fenced read watermark delays lease release until poll_and_reap.
                let sync0 = ledger.record_compute_sync(s0)?;
                let sync1 = ledger.record_compute_sync(s1)?;
                assert!(!ledger.is_sync_retired(sync0));
                assert!(!ledger.is_sync_retired(sync1));
                ledger.record_page_read(p1, sync0);
                ledger.record_page_read(p1, sync1);
                drop(out1.lease);
                drop(out1_dup.lease);

                // Eviction must NOT evict p1 while its read fences are unretired,
                // but CAN evict unpinned k2.
                let evicted = ledger.evict_cold(4)?;
                assert_eq!(evicted, 1);
                assert!(ledger.lookup_and_pin(test_key(2))?.is_none());
                assert!(ledger.lookup_and_pin(test_key(1))?.is_some());

                // Now retire fences and evict k1.
                let reap2 = ledger.poll_and_reap()?;
                assert_eq!(reap2.completed_fences, 2);
                assert!(ledger.is_sync_retired(sync0));
                assert!(ledger.is_sync_retired(sync1));
                let evicted2 = ledger.evict_cold(4)?;
                assert_eq!(evicted2, 1);
                assert_eq!(ledger.free_pages(), 4);

                // 5. Reject sealing with a placeholder key (never enters catalog).
                let r_bad = ledger.reserve_page()?;
                let bad_key = placeholder_key(999);
                assert!(ledger.seal_reserved(r_bad, bad_key, None).is_err());
                let _ = ledger.poll_and_reap()?;
                assert_eq!(ledger.free_pages(), 4);

                // 6. RAII drop of ReservedPage without explicit abort returns the frame cleanly.
                let r_drop = ledger.reserve_page()?;
                assert_eq!(ledger.free_pages(), 3);
                drop(r_drop);
                let _ = ledger.poll_and_reap()?;
                assert_eq!(ledger.free_pages(), 4);
                Ok(())
            },
        )
        .expect("cpu page ledger lifecycle");
    }

    #[test]
    fn cpu_page_ledger_fenced_abort_on_drop_and_stream_fence() {
        let cfg = StorageConfig::new(0, 4096, 4).with_version_quota(1024);
        VeriCache::<NoTransport, _, _, _, CpuOnlyRuntime>::with_runtime_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let ledger: &mut dyn PageLedger = cache;
                let s0 = ledger.register_compute_stream(0x1111)?;

                // CPU runtime returns `Ok(None)` for `record_stream_fence` and advances virtual seq.
                assert!(ledger.record_stream_fence(s0)?.is_none());

                // Dropping a ReservedPage with `abort_stream = Some(s0)` defers reclaim until `poll_and_reap`.
                let mut r = ledger.reserve_page()?;
                r.set_abort_stream(Some(s0));
                assert_eq!(r.abort_stream(), Some(s0));
                assert_eq!(ledger.free_pages(), 3);
                drop(r);

                // Draining returns via lookup_and_pin parks the fenced abort without reclaiming yet.
                assert!(ledger.lookup_and_pin(test_key(99))?.is_none());
                assert_eq!(ledger.free_pages(), 3);

                // Reaping retires the virtual stream and frees the aborted reservation.
                let reap = ledger.poll_and_reap()?;
                assert_eq!(reap.aborted, 1);
                assert_eq!(ledger.free_pages(), 4);
                Ok(())
            },
        )
        .expect("fenced drop abort on CPU");
    }

    #[test]
    fn cpu_page_ledger_shared_prefix_reuses_single_core_lease() {
        // 4-frame cache has a small CacheCore lease table; 100 concurrent clones must share
        // a single underlying ReadLeaseHandle per frame without exhausting max_leases.
        let cfg = StorageConfig::new(0, 4096, 4).with_version_quota(1024);
        VeriCache::<NoTransport, _, _, _, CpuOnlyRuntime>::with_runtime_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let ledger: &mut dyn PageLedger = cache;
                let r = ledger.reserve_page()?;
                let out = ledger.seal_reserved(r, test_key(42), None)?;
                assert!(out.lease.is_published());

                let mut pins = Vec::new();
                for _ in 0..100 {
                    let lease = ledger
                        .lookup_and_pin(test_key(42))?
                        .expect("shared prefix page must stay pinned");
                    assert_eq!(lease.page_id(), out.lease.page_id());
                    pins.push(lease);
                }
                // Eviction must refuse to evict while any lease is held.
                assert_eq!(ledger.evict_cold(4)?, 0);

                drop(out.lease);
                assert_eq!(ledger.evict_cold(4)?, 0);
                pins.clear();
                // Once all 101 leases drop, the single core lease releases and eviction succeeds.
                assert_eq!(ledger.evict_cold(4)?, 1);
                assert_eq!(ledger.free_pages(), 4);
                Ok(())
            },
        )
        .expect("shared prefix single core lease");
    }

    #[test]
    fn cpu_page_ledger_early_drop_sealing_protects_unretired_read_watermark() {
        let cfg = StorageConfig::new(0, 4096, 4).with_version_quota(1024);
        VeriCache::<NoTransport, _, _, _, CpuOnlyRuntime>::with_runtime_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let s0 = cache.register_compute_stream(0x10)?;
                let s1 = cache.register_compute_stream(0x20)?;

                let r = cache.reserve_page()?;
                let page_id = r.page_id();
                let out = cache.seal_reserved(r, test_key(7), Some(s0))?;
                // Reader on s1 records a read watermark and then drops the lease before publish.
                let read_sync = cache.record_compute_sync(s1)?;
                cache.record_page_read(page_id, read_sync);
                drop(out.lease);
                cache.drain_ledger_returns();

                // Simulate writer completing while reader s1 has NOT retired yet.
                assert_eq!(cache.ledger.pending_host_seals.len(), 1);
                assert!(cache.ledger.pending_host_seals[0].live_lease_ids.is_empty());
                cache.test_publish_first_host_seal_without_retiring_streams()?;

                // Frame must remain protected from eviction while s1's read watermark is live.
                assert_eq!(cache.evict_cold(4)?, 0);
                assert_eq!(cache.free_pages(), 3);

                // Retiring s1 via poll_and_reap unblocks deferred lease release and eviction.
                let reap = cache.poll_and_reap()?;
                assert_eq!(reap.completed_fences, 1);
                assert_eq!(cache.evict_cold(4)?, 1);
                assert_eq!(cache.free_pages(), 4);
                Ok(())
            },
        )
        .expect("early-drop sealing read watermark protection");
    }

    #[test]
    fn cpu_page_ledger_repeated_deferred_pin_drop_reuses_single_lease() {
        // With max_leases=4, 100 repeated pin/drop cycles under unretired multi-stream
        // watermarks must reuse the frame's single deferred ReadLeaseHandle without exhaustion.
        let cfg = StorageConfig::new(0, 4096, 2)
            .with_max_leases(4)
            .with_version_quota(1024);
        VeriCache::<NoTransport, _, _, _, CpuOnlyRuntime>::with_runtime_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                let ledger: &mut dyn PageLedger = cache;
                let s0 = ledger.register_compute_stream(0x10)?;
                let s1 = ledger.register_compute_stream(0x20)?;

                let r = ledger.reserve_page()?;
                let out = ledger.seal_reserved(r, test_key(77), None)?;
                let pid = out.lease.page_id();
                let sync0 = ledger.record_compute_sync(s0)?;
                let sync1 = ledger.record_compute_sync(s1)?;
                ledger.record_page_read(pid, sync0);
                ledger.record_page_read(pid, sync1);
                drop(out.lease);

                for _ in 0..100 {
                    let pin = ledger
                        .lookup_and_pin(test_key(77))?
                        .expect("frame remains published while deferred lease is held");
                    assert_eq!(pin.page_id(), pid);
                    drop(pin);
                }

                // Frame cannot be evicted until both stream watermarks retire.
                assert_eq!(ledger.evict_cold(2)?, 0);
                let reap = ledger.poll_and_reap()?;
                assert_eq!(reap.completed_fences, 2);
                assert_eq!(ledger.evict_cold(2)?, 1);
                assert_eq!(ledger.free_pages(), 2);
                Ok(())
            },
        )
        .expect("deferred lease reuse without exhausting max_leases");
    }
}
