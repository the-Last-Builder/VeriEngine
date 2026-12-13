//! Unforgeable move-only ticket RAII handles with pure-host `DropInbox` return and zero CUDA calls in `Drop`.

use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, Weak};

use vericache_drivers::{SlotStateView, StreamId};
use vericache_kernel::slot::{MutTicket, PinTicket};
use vericache_kernel::timeline::FenceId;
use vericache_kernel::types::SlotId;

use crate::types::{ArenaId, BlockState, ObjectKey, TenantId, TierKind};

/// Move-only linear return notices pushed from RAII `Drop` into the pure-host `DropInbox`.
pub(crate) enum DropNotice {
    Unpin(PinTicket),
    FreeMut {
        ticket: MutTicket,
        arena: ArenaId,
        tier: TierKind,
        stream: Option<StreamId>,
    },
    ReleaseFence(FenceId),
}

/// Pure-host lock-protected inbox collecting returned move-only tickets with zero CUDA calls in `Drop`.
#[derive(Default)]
pub(crate) struct DropInbox {
    queue: Mutex<Vec<DropNotice>>,
}

impl DropInbox {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            queue: Mutex::new(Vec::new()),
        })
    }

    pub(crate) fn push(&self, notice: DropNotice) {
        let mut guard = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(notice);
    }

    pub(crate) fn drain_into(&self, out: &mut Vec<DropNotice>) {
        let mut guard = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        out.append(&mut guard);
    }

    pub(crate) fn pending_free_mut_count(&self, arena: ArenaId, tier: TierKind) -> u32 {
        let guard = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        let mut count = 0u32;
        for notice in guard.iter() {
            if let DropNotice::FreeMut {
                arena: a, tier: t, ..
            } = notice
                && *a == arena
                && *t == tier
            {
                count = count.saturating_add(1);
            }
        }
        count
    }
}

struct EventFenceInner {
    fence_id: FenceId,
    drop_inbox: Arc<DropInbox>,
}

impl Drop for EventFenceInner {
    fn drop(&mut self) {
        self.drop_inbox
            .push(DropNotice::ReleaseFence(self.fence_id));
    }
}

/// Lifetime-pinned opaque completion fence verified against `EventFenceTable`.
///
/// Raw CUDA event handles are never exposed; streams wait on fences strictly through
/// [`crate::VeriCache::stream_wait_fences`].
#[derive(Clone)]
pub struct EventFence {
    inner: Arc<EventFenceInner>,
}

impl fmt::Debug for EventFence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EventFence")
            .field("index", &self.inner.fence_id.index)
            .field("generation", &self.inner.fence_id.generation)
            .finish()
    }
}

impl EventFence {
    pub(crate) fn new(fence_id: FenceId, drop_inbox: Arc<DropInbox>) -> Self {
        Self {
            inner: Arc::new(EventFenceInner {
                fence_id,
                drop_inbox,
            }),
        }
    }

    pub(crate) fn fence_id(&self) -> FenceId {
        self.inner.fence_id
    }
}

pub(crate) struct BlockRefInner {
    ticket: Mutex<Option<PinTicket>>,
    arena: ArenaId,
    tier: TierKind,
    slot_id: SlotId,
    slot_index: u32,
    key: ObjectKey,
    tenant: TenantId,
    state_view: SlotStateView,
    virtual_state: Option<Arc<AtomicU8>>,
    ready_fence: Option<EventFence>,
    drop_inbox: Arc<DropInbox>,
}

impl Drop for BlockRefInner {
    fn drop(&mut self) {
        let ticket = self.ticket.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(ticket) = ticket {
            self.drop_inbox.push(DropNotice::Unpin(ticket));
        }
    }
}

/// Immutable, reference-counted handle pinning a `Sealing` or `Published` storage block.
///
/// Wraps a move-only verified `PinTicket` inside `Arc`. Final drop pushes the linear ticket
/// back into `DropInbox` with zero CUDA Driver calls, making double-unpin or forged release
/// impossible by construction.
#[derive(Clone)]
pub struct BlockRef {
    inner: Arc<BlockRefInner>,
}

impl fmt::Debug for BlockRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockRef")
            .field("arena", &self.inner.arena.0)
            .field("tier", &self.inner.tier)
            .field("slot_index", &self.inner.slot_index)
            .field("state", &self.state())
            .finish()
    }
}

impl BlockRef {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        ticket: PinTicket,
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
        tenant: TenantId,
        state_view: SlotStateView,
        ready_fence: Option<EventFence>,
        drop_inbox: Arc<DropInbox>,
    ) -> Self {
        let slot_id = ticket.slot();
        let slot_index = ticket.frame_index();
        Self {
            inner: Arc::new(BlockRefInner {
                ticket: Mutex::new(Some(ticket)),
                arena,
                tier,
                slot_id,
                slot_index,
                key,
                tenant,
                state_view,
                virtual_state: None,
                ready_fence,
                drop_inbox,
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_virtual_sealing(
        slot_id: SlotId,
        slot_index: u32,
        arena: ArenaId,
        tier: TierKind,
        key: ObjectKey,
        tenant: TenantId,
        state_view: SlotStateView,
        drop_inbox: Arc<DropInbox>,
    ) -> (Self, Weak<BlockRefInner>, Arc<AtomicU8>) {
        let vstate = Arc::new(AtomicU8::new(vericache_kernel::types::STATE_SEALING));
        let inner = Arc::new(BlockRefInner {
            ticket: Mutex::new(None),
            arena,
            tier,
            slot_id,
            slot_index,
            key,
            tenant,
            state_view,
            virtual_state: Some(Arc::clone(&vstate)),
            ready_fence: None,
            drop_inbox,
        });
        let weak = Arc::downgrade(&inner);
        (Self { inner }, weak, vstate)
    }

    pub(crate) fn from_inner(inner: Arc<BlockRefInner>) -> Self {
        Self { inner }
    }

    /// Arena owning this pinned block.
    pub fn arena(&self) -> ArenaId {
        self.inner.arena
    }

    /// Storage tier currently holding this replica.
    pub fn tier(&self) -> TierKind {
        self.inner.tier
    }

    /// Physical frame index (`0..num_blocks`) within its `(arena, tier)` slab.
    pub fn slot_index(&self) -> u32 {
        self.inner.slot_index
    }

    /// Content-addressed key associated with this block.
    pub fn key(&self) -> ObjectKey {
        self.inner.key
    }

    /// Tenant owning this block.
    pub fn tenant(&self) -> TenantId {
        self.inner.tenant
    }

    /// Lock-free current lifecycle state mirrored directly from verified `DriverGate`.
    pub fn state(&self) -> BlockState {
        if let Some(ref vstate) = self.inner.virtual_state {
            let v = vstate.load(Ordering::Acquire);
            if v == vericache_kernel::types::STATE_SEALING {
                return BlockState::Sealing;
            }
        }
        let raw = self
            .inner
            .state_view
            .load(self.inner.slot_id.0 as usize)
            .unwrap_or(0);
        BlockState::from_raw(raw)
    }

    /// Returns `true` once this block's write has retired and entered the published catalog.
    pub fn is_published(&self) -> bool {
        self.state() == BlockState::Published
    }

    /// Optional completion fence guarding reads while `Sealing`, or `None` once `Published`.
    pub fn ready_fence(&self) -> Option<EventFence> {
        if self.is_published() {
            None
        } else {
            self.inner.ready_fence.clone()
        }
    }

    pub(crate) fn slot_id(&self) -> SlotId {
        self.inner.slot_id
    }

    pub(crate) fn with_ticket<R>(&self, f: impl FnOnce(Option<&PinTicket>) -> R) -> R {
        let guard = self.inner.ticket.lock().unwrap_or_else(|e| e.into_inner());
        f(guard.as_ref())
    }

    pub(crate) fn attach_pin_ticket(inner: &BlockRefInner, ticket: PinTicket) -> Option<PinTicket> {
        let mut guard = inner.ticket.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(ticket);
            None
        } else {
            Some(ticket)
        }
    }

    pub(crate) fn strong_count(&self) -> usize {
        Arc::strong_count(&self.inner)
    }
}

/// Exclusively owned handle to a writable `Mutable` block backed by a move-only `MutTicket`.
///
/// Dropping a `MutBlock` without calling `freeze_*` or `free_mut` safely returns its `MutTicket`
/// through `DropInbox` with zero CUDA calls.
pub struct MutBlock {
    ticket: Option<MutTicket>,
    arena: ArenaId,
    tier: TierKind,
    slot_id: SlotId,
    slot_index: u32,
    tenant: TenantId,
    drop_stream: Option<StreamId>,
    drop_inbox: Arc<DropInbox>,
}

impl fmt::Debug for MutBlock {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MutBlock")
            .field("arena", &self.arena.0)
            .field("tier", &self.tier)
            .field("slot_index", &self.slot_index)
            .finish()
    }
}

impl Drop for MutBlock {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket.take() {
            self.drop_inbox.push(DropNotice::FreeMut {
                ticket,
                arena: self.arena,
                tier: self.tier,
                stream: self.drop_stream,
            });
        }
    }
}

impl MutBlock {
    pub(crate) fn new(
        ticket: MutTicket,
        arena: ArenaId,
        tier: TierKind,
        tenant: TenantId,
        drop_inbox: Arc<DropInbox>,
    ) -> Self {
        let slot_id = ticket.slot();
        let slot_index = ticket.frame_index();
        Self {
            ticket: Some(ticket),
            arena,
            tier,
            slot_id,
            slot_index,
            tenant,
            drop_stream: None,
            drop_inbox,
        }
    }

    /// Associates an in-flight CUDA stream with this writable block so dropping it without
    /// explicitly calling `free_mut` orders slot reclamation behind `stream`.
    pub fn set_drop_fence(&mut self, stream: Option<StreamId>) {
        self.drop_stream = stream;
    }

    /// Arena owning this writable block.
    pub fn arena(&self) -> ArenaId {
        self.arena
    }

    /// Storage tier holding this writable block.
    pub fn tier(&self) -> TierKind {
        self.tier
    }

    /// Physical frame index (`0..num_blocks`) within its `(arena, tier)` slab.
    pub fn slot_index(&self) -> u32 {
        self.slot_index
    }

    /// Tenant owning this writable block.
    pub fn tenant(&self) -> TenantId {
        self.tenant
    }

    pub(crate) fn slot_id(&self) -> SlotId {
        self.slot_id
    }

    pub(crate) fn ticket(&self) -> Option<&MutTicket> {
        self.ticket.as_ref()
    }

    pub(crate) fn take_ticket(mut self) -> Option<MutTicket> {
        self.ticket.take()
    }

    pub(crate) fn drop_stream(&self) -> Option<StreamId> {
        self.drop_stream
    }

    pub(crate) fn empty_consumed(
        arena: ArenaId,
        tier: TierKind,
        slot_id: SlotId,
        slot_index: u32,
        tenant: TenantId,
        drop_inbox: Arc<DropInbox>,
    ) -> Self {
        Self {
            ticket: None,
            arena,
            tier,
            slot_id,
            slot_index,
            tenant,
            drop_stream: None,
            drop_inbox,
        }
    }
}

/// Opaque handle to an in-flight asynchronous multi-hop staging operation in `StageDag`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StageHandle(pub(crate) u64);

/// Opaque handle to an in-flight asynchronous RDMA peer pull.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PullHandle(pub(crate) u64);

const _: fn() = || {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    assert_send::<BlockRef>();
    assert_sync::<BlockRef>();
    assert_send::<MutBlock>();
    assert_send::<EventFence>();
    assert_sync::<EventFence>();
    assert_send::<StageHandle>();
    assert_sync::<StageHandle>();
    assert_send::<PullHandle>();
    assert_sync::<PullHandle>();
};
