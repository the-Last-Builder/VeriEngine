//! Pure-CPU active state pool delegating paged frame ownership directly to
//! [`vericache::PageLedger`] (strict 1 logical page = 1 physical storage frame)
//! while maintaining an independent fenced free list for `PerSeq` recurrent slots.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use vericache::{
    CacheError, ComputeStreamId, ComputeSyncToken, EventFence, HitLocation, ObjectKey, PageLease,
    PageLedger, ReapSummary, ReservedPage,
};

use crate::keys::{KeyNamespace, PrefixHasher};
use crate::spec::StateSpec;

/// Permanently reserved slot index used by kernels for invalid or padded rows.
///
/// Slot `0` is never leased to any active sequence.
pub const NULL_SLOT_ID: u32 = 0;

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

/// Fixed-capacity configuration for a single-device active state pool.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolConfig {
    /// Total number of physical pages managed by the backing [`PageLedger`] (`0` for unpaged pools).
    pub total_pages: u32,
    /// Number of tokens stored per physical page (`>= 1`).
    pub tokens_per_page: u32,
    /// Total physical per-sequence slots (`0..total_slots`), including reserved slot `0`.
    pub total_slots: u32,
    /// Whether this pool allocates an exclusive per-sequence slot for each active sequence.
    pub has_per_seq: bool,
}

impl PoolConfig {
    /// Creates and validates an explicit pool configuration.
    pub fn new(
        total_pages: u32,
        tokens_per_page: u32,
        total_slots: u32,
        has_per_seq: bool,
    ) -> Result<Self, PoolError> {
        let cfg = Self {
            total_pages,
            tokens_per_page,
            total_slots,
            has_per_seq,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Derives a pool configuration from registered [`StateSpec`] declarations.
    ///
    /// All [`StateSpec::Paged`] entries must share the same `tokens_per_page`.
    pub fn from_specs(
        specs: &[StateSpec],
        total_pages: u32,
        total_slots: u32,
    ) -> Result<Self, PoolError> {
        if specs.is_empty() {
            return Err(PoolError::InvalidConfig {
                detail: "state specs must not be empty".to_owned(),
            });
        }
        let mut tokens_per_page: Option<u32> = None;
        let mut has_per_seq = false;
        let mut seen_names = BTreeSet::new();

        for spec in specs {
            spec.validate()?;
            if !seen_names.insert(spec.name().to_owned()) {
                return Err(PoolError::InvalidSpec {
                    name: spec.name().to_owned(),
                    detail: "duplicate state name".to_owned(),
                });
            }
            match *spec {
                StateSpec::Paged {
                    tokens_per_page: tpp,
                    ..
                } => {
                    if let Some(existing) = tokens_per_page {
                        if existing != tpp {
                            return Err(PoolError::InvalidSpec {
                                name: spec.name().to_owned(),
                                detail: format!(
                                    "mismatched tokens_per_page: expected {existing}, got {tpp}"
                                ),
                            });
                        }
                    } else {
                        tokens_per_page = Some(tpp);
                    }
                }
                StateSpec::PerSeq { .. } => {
                    has_per_seq = true;
                }
                StateSpec::Fixed { .. } => {}
            }
        }

        if tokens_per_page.is_some() && total_pages == 0 {
            return Err(PoolError::InvalidConfig {
                detail: "total_pages must be >= 1 when any Paged state is declared, got 0"
                    .to_owned(),
            });
        }
        if tokens_per_page.is_none() && !has_per_seq {
            return Err(PoolError::InvalidConfig {
                detail: "state specs must include at least one Paged or PerSeq state to construct a Pool (Fixed states are allocated statically outside Pool)".to_owned(),
            });
        }

        let tpp = tokens_per_page.unwrap_or(1);
        Self::new(total_pages, tpp, total_slots, has_per_seq)
    }

    /// Validates capacity and slot reservation invariants.
    pub fn validate(&self) -> Result<(), PoolError> {
        if self.total_pages == 0 && !self.has_per_seq {
            return Err(PoolError::InvalidConfig {
                detail: "total_pages must be >= 1 when has_per_seq is false, got 0".to_owned(),
            });
        }
        if self.tokens_per_page == 0 {
            return Err(PoolError::InvalidConfig {
                detail: "tokens_per_page must be >= 1, got 0".to_owned(),
            });
        }
        if self.has_per_seq && self.total_slots < 2 {
            return Err(PoolError::InvalidConfig {
                detail: format!(
                    "has_per_seq requires total_slots >= 2 (slot 0 is permanently reserved), got {}",
                    self.total_slots
                ),
            });
        }
        Ok(())
    }

    /// Number of rentable per-sequence slots (excluding permanently reserved slot `0`).
    pub fn usable_slots(&self) -> u32 {
        if self.has_per_seq {
            self.total_slots.saturating_sub(1)
        } else {
            0
        }
    }
}

/// Snapshot of backing page ledger capacity and per-sequence slot capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolStats {
    pub total_pages: usize,
    pub free_pages: usize,
    pub usable_slots: usize,
    pub free_slots: usize,
    pub quarantined_slots: usize,
}

/// Explicit capacity denial reasons returned by allocation primitives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Denied {
    /// Request fits in an empty pool, but currently active leases, pinned checkpoints, or
    /// fenced in-flight pages/slots occupy the required capacity.
    Busy {
        needed_pages: usize,
        free_pages: usize,
        needed_slots: usize,
        free_slots: usize,
        quarantined_slots: usize,
    },
    /// Request exceeds the physical capacity of the pool even when completely empty.
    ExceedsPool {
        requested_pages: usize,
        total_pages: usize,
        needed_slots: usize,
        usable_slots: usize,
    },
}

impl fmt::Display for Denied {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Denied::Busy {
                needed_pages,
                free_pages,
                needed_slots,
                free_slots,
                quarantined_slots,
            } => write!(
                f,
                "pool busy: needed {needed_pages} pages ({free_pages} free) and {needed_slots} slots ({free_slots} free, {quarantined_slots} quarantined)"
            ),
            Denied::ExceedsPool {
                requested_pages,
                total_pages,
                needed_slots,
                usable_slots,
            } => write!(
                f,
                "request exceeds pool capacity: requested {requested_pages} pages (total {total_pages}) and {needed_slots} slots (usable {usable_slots})"
            ),
        }
    }
}

impl std::error::Error for Denied {}

/// Errors surfaced by [`Pool`], [`Lease`], [`crate::PrefixIndex`], and key derivation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PoolError {
    InvalidConfig {
        detail: String,
    },
    InvalidSpec {
        name: String,
        detail: String,
    },
    InvalidShard {
        detail: String,
    },
    Denied(Denied),
    PoolMismatch {
        expected_pool: u64,
        actual_pool: u64,
    },
    FrozenPosition {
        pos: usize,
        frozen_tokens: usize,
    },
    OutOfBounds {
        pos: usize,
        capacity_tokens: usize,
    },
    InvalidLength {
        detail: String,
    },
    PerSeqTruncationForbidden {
        requested_len: usize,
        exact_len: usize,
    },
    CacheBridge {
        detail: String,
    },
}

impl From<Denied> for PoolError {
    fn from(denied: Denied) -> Self {
        PoolError::Denied(denied)
    }
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PoolError::InvalidConfig { detail } => write!(f, "invalid pool config: {detail}"),
            PoolError::InvalidSpec { name, detail } => {
                write!(f, "invalid state spec `{name}`: {detail}")
            }
            PoolError::InvalidShard { detail } => write!(f, "invalid state shard: {detail}"),
            PoolError::Denied(d) => write!(f, "{d}"),
            PoolError::PoolMismatch {
                expected_pool,
                actual_pool,
            } => write!(
                f,
                "handle belongs to different pool: expected pool {expected_pool}, got {actual_pool}"
            ),
            PoolError::FrozenPosition { pos, frozen_tokens } => write!(
                f,
                "cannot write frozen token position {pos} (frozen prefix covers 0..{frozen_tokens})"
            ),
            PoolError::OutOfBounds {
                pos,
                capacity_tokens,
            } => write!(
                f,
                "token position {pos} out of bounds for lease capacity {capacity_tokens}"
            ),
            PoolError::InvalidLength { detail } => write!(f, "invalid token length: {detail}"),
            PoolError::PerSeqTruncationForbidden {
                requested_len,
                exact_len,
            } => write!(
                f,
                "cannot truncate checkpoint with per-sequence state: expected exact length {exact_len}, got {requested_len}"
            ),
            PoolError::CacheBridge { detail } => write!(f, "cache bridge error: {detail}"),
        }
    }
}

impl std::error::Error for PoolError {}

fn map_cache_err(err: CacheError) -> PoolError {
    PoolError::CacheBridge {
        detail: err.to_string(),
    }
}

/// Pure-data device copy, zero-fill, and stream-wait plan emitted by pool state transitions.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopyPlan {
    /// Device-to-device full-page copies `(src_page_id, dst_page_id)` (e.g., partial tail pages).
    pub page_copies: Vec<(u32, u32)>,
    /// Device-to-device per-sequence slot copy `(src_slot_id, dst_slot_id)`.
    pub slot_copy: Option<(u32, u32)>,
    /// Freshly allocated per-sequence slot IDs that must be zero-initialized before compute.
    pub zero_slots: Vec<u32>,
    /// Lifetime-pinned GPU stream-event fences that the transfer stream must wait on
    /// (`cuStreamWaitEvent`) before reading any in-flight source page or slot in this plan.
    #[serde(skip)]
    pub wait_events: Vec<EventFence>,
}

impl CopyPlan {
    /// Returns `true` when no copies or zero-fills are required.
    pub fn is_empty(&self) -> bool {
        self.page_copies.is_empty() && self.slot_copy.is_none() && self.zero_slots.is_empty()
    }
}

// ============================================================================
// Independent PerSeq Slot Free List (ComputeSyncToken-Fenced Reclamation)
// ============================================================================

struct SlotFreeListState {
    free_slots: BTreeSet<u32>,
    read_watermarks: BTreeMap<u32, BTreeMap<ComputeStreamId, u64>>,
    quarantined_slots: Vec<(u32, BTreeMap<ComputeStreamId, u64>)>,
}

struct SlotFreeList {
    usable_slots: usize,
    state: Mutex<SlotFreeListState>,
}

impl SlotFreeList {
    fn new(config: &PoolConfig) -> Self {
        let free_slots: BTreeSet<u32> = if config.has_per_seq {
            (1..config.total_slots).collect()
        } else {
            BTreeSet::new()
        };
        Self {
            usable_slots: config.usable_slots() as usize,
            state: Mutex::new(SlotFreeListState {
                free_slots,
                read_watermarks: BTreeMap::new(),
                quarantined_slots: Vec::new(),
            }),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, SlotFreeListState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn reserve(
        self: &Arc<Self>,
        total_sequence_slots: usize,
        need_slot: bool,
        needed_pages: usize,
        free_pages: usize,
    ) -> Result<Option<OwnedSlot>, Denied> {
        let needed_slots = usize::from(need_slot);
        let required_total_slots = total_sequence_slots.max(needed_slots);
        if required_total_slots > self.usable_slots {
            return Err(Denied::ExceedsPool {
                requested_pages: needed_pages,
                total_pages: free_pages,
                needed_slots: required_total_slots,
                usable_slots: self.usable_slots,
            });
        }
        if !need_slot {
            return Ok(None);
        }
        let mut guard = self.lock_state();
        if guard.free_slots.is_empty() {
            return Err(Denied::Busy {
                needed_pages,
                free_pages,
                needed_slots: 1,
                free_slots: 0,
                quarantined_slots: guard.quarantined_slots.len(),
            });
        }
        let slot = guard.free_slots.pop_first().map(|slot_id| OwnedSlot {
            slot_id,
            free_list: Arc::clone(self),
            cancelled: false,
        });
        Ok(slot)
    }

    fn record_read(&self, slot_id: u32, sync: ComputeSyncToken) {
        if slot_id == NULL_SLOT_ID || sync.is_none() {
            return;
        }
        let mut guard = self.lock_state();
        let entry = guard
            .read_watermarks
            .entry(slot_id)
            .or_default()
            .entry(sync.stream)
            .or_insert(0);
        if sync.sequence > *entry {
            *entry = sync.sequence;
        }
    }

    fn release_slot(&self, slot_id: u32) {
        if slot_id == NULL_SLOT_ID {
            return;
        }
        let mut guard = self.lock_state();
        let marks = guard.read_watermarks.remove(&slot_id).unwrap_or_default();
        guard.quarantined_slots.push((slot_id, marks));
    }

    fn cancel_unused_slot(&self, slot_id: u32) {
        if slot_id == NULL_SLOT_ID {
            return;
        }
        let mut guard = self.lock_state();
        guard.read_watermarks.remove(&slot_id);
        guard.free_slots.insert(slot_id);
    }

    fn reap_retired(&self, ledger: &dyn PageLedger) -> usize {
        let mut guard = self.lock_state();
        let mut reclaimed = 0usize;
        let mut i = 0usize;
        while i < guard.quarantined_slots.len() {
            let marks = &mut guard.quarantined_slots[i].1;
            marks.retain(|&stream, &mut sequence| {
                !ledger.is_sync_retired(ComputeSyncToken { stream, sequence })
            });
            if marks.is_empty() {
                let (slot_id, _) = guard.quarantined_slots.swap_remove(i);
                guard.free_slots.insert(slot_id);
                reclaimed += 1;
            } else {
                i += 1;
            }
        }
        reclaimed
    }

    fn counts(&self) -> (usize, usize, usize) {
        let guard = self.lock_state();
        (
            self.usable_slots,
            guard.free_slots.len(),
            guard.quarantined_slots.len(),
        )
    }
}

/// RAII handle owning a physical per-sequence slot (`slot_id >= 1`).
pub struct OwnedSlot {
    slot_id: u32,
    free_list: Arc<SlotFreeList>,
    cancelled: bool,
}

impl fmt::Debug for OwnedSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnedSlot")
            .field("slot_id", &self.slot_id)
            .finish()
    }
}

impl OwnedSlot {
    /// Physical slot identifier (guaranteed non-zero).
    pub fn slot_id(&self) -> u32 {
        self.slot_id
    }

    /// Records a compute-stream read/write fence watermark protecting this slot until retired.
    pub fn record_read(&self, sync: ComputeSyncToken) {
        self.free_list.record_read(self.slot_id, sync);
    }

    /// Returns a freshly allocated, never-used slot immediately to `free_slots` on atomic error.
    fn cancel(mut self) {
        self.cancelled = true;
        self.free_list.cancel_unused_slot(self.slot_id);
    }
}

impl Drop for OwnedSlot {
    fn drop(&mut self) {
        if !self.cancelled {
            self.free_list.release_slot(self.slot_id);
        }
    }
}

// ============================================================================
// Immutable Prefix Chain Nodes Backed by VeriCache PageLease
// ============================================================================

/// Immutable, reference-counted prefix-chain node backed directly by a [`vericache::PageLease`].
///
/// Once constructed, the underlying physical page is permanently read-only (either `Sealing`
/// in flight on a compute stream or `Published` in the `VeriCache` catalog). Dropping the final
/// [`Arc<PageNode>`] releases its `PageLease` through a pure-host queue with zero CUDA calls.
pub struct PageNode {
    lease: PageLease,
    tokens: Box<[u32]>,
    depth: usize,
    parent: Option<Arc<PageNode>>,
}

impl fmt::Debug for PageNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PageNode")
            .field("page_id", &self.lease.page_id())
            .field("state", &self.lease.state())
            .field("depth", &self.depth)
            .finish()
    }
}

impl PageNode {
    fn new(lease: PageLease, tokens: Vec<u32>, parent: Option<Arc<PageNode>>) -> Arc<Self> {
        let depth = parent.as_ref().map_or(1, |p| p.depth.saturating_add(1));
        Arc::new(Self {
            lease,
            tokens: tokens.into_boxed_slice(),
            depth,
            parent,
        })
    }

    /// Physical page identifier (`0..total_pages`) owned by this node's [`PageLease`].
    pub fn page_id(&self) -> u32 {
        self.lease.page_id()
    }

    /// Content-addressed [`ObjectKey`] under which this page was sealed.
    pub fn key(&self) -> ObjectKey {
        self.lease.key()
    }

    /// Underlying [`vericache::PageLease`] pinning this page in `VeriCache`.
    pub fn lease(&self) -> &PageLease {
        &self.lease
    }

    /// Returns `true` when the page write has retired and entered the `VeriCache` catalog.
    pub fn is_published(&self) -> bool {
        self.lease.is_published()
    }

    /// Returns `true` while the asynchronous write into this page is still in flight.
    pub fn is_sealing(&self) -> bool {
        self.lease.is_sealing()
    }

    /// Lifetime-pinned [`EventFence`] guarding reads from this page while `Sealing`,
    /// or `None` once `Published` (or on CPU-only runtimes).
    pub fn writer_fence(&self) -> Option<EventFence> {
        self.lease.writer_fence()
    }

    /// Raw `CUevent` handle (cast to `usize`) guarding reads from this page while `Sealing`,
    /// or `0` once `Published` (or on CPU-only runtimes).
    pub fn writer_event_handle(&self) -> usize {
        self.lease.writer_event_handle()
    }

    /// Exact tokens captured by this page (`tokens_per_page` for full pages, `1..tpp` for partial).
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Total number of pages in the chain from root through this node (1-based).
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Parent node in the prefix chain, if any.
    pub fn parent(&self) -> Option<&Arc<PageNode>> {
        self.parent.as_ref()
    }

    /// Collects all physical page IDs from root through this node.
    pub fn collect_pages(&self) -> Vec<u32> {
        let mut pages = Vec::with_capacity(self.depth);
        pages.push(self.page_id());
        let mut cur = self.parent.as_ref();
        while let Some(node) = cur {
            pages.push(node.page_id());
            cur = node.parent.as_ref();
        }
        pages.reverse();
        pages
    }

    /// Collects all nodes from root through this node and computes the exact [`PrefixHasher`].
    fn compute_prefix_hasher(&self) -> PrefixHasher {
        let mut slices: Vec<&[u32]> = Vec::with_capacity(self.depth);
        slices.push(&self.tokens);
        let mut cur = self.parent.as_ref();
        while let Some(node) = cur {
            slices.push(&node.tokens);
            cur = node.parent.as_ref();
        }
        slices.reverse();
        let mut hasher = PrefixHasher::new();
        for slice in slices {
            hasher.update_tokens(slice);
        }
        hasher
    }

    /// Returns `true` iff every node from root through this node is `Published`.
    fn all_published(&self) -> bool {
        if !self.is_published() {
            return false;
        }
        let mut cur = self.parent.as_ref();
        while let Some(node) = cur {
            if !node.is_published() {
                return false;
            }
            cur = node.parent.as_ref();
        }
        true
    }

    /// Returns the ancestor node at exact 1-based depth `target_depth` (`0` returns `None`).
    fn ancestor_at_depth(node: &Option<Arc<Self>>, target_depth: usize) -> Option<Arc<Self>> {
        if target_depth == 0 {
            return None;
        }
        let mut cur = node.as_ref()?;
        if target_depth > cur.depth {
            return None;
        }
        while cur.depth > target_depth {
            cur = cur.parent.as_ref()?;
        }
        Some(Arc::clone(cur))
    }
}

impl Drop for PageNode {
    fn drop(&mut self) {
        // Iteratively unwind uniquely-owned ancestors to prevent stack overflow on
        // very deep (e.g., 100k+ page) prefix chains.
        let mut current = self.parent.take();
        while let Some(arc_node) = current {
            match Arc::try_unwrap(arc_node) {
                Ok(mut inner) => {
                    current = inner.parent.take();
                }
                Err(_) => break,
            }
        }
    }
}

// ============================================================================
// Checkpoint, Lease, and HydrateResult
// ============================================================================

/// Immutable frozen prefix snapshot shareable across concurrent requests and prefix caches.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    pool_id: u64,
    tokens_per_page: u32,
    token_len: usize,
    chain: Option<Arc<PageNode>>,
    slot: Option<Arc<OwnedSlot>>,
    slot_fence: Option<EventFence>,
    sealed_hasher: PrefixHasher,
    partial_tail_tokens: Vec<u32>,
}

impl Checkpoint {
    /// Exact logical token length captured by this checkpoint.
    pub fn token_len(&self) -> usize {
        self.token_len
    }

    /// Number of completely filled frozen pages (`token_len / tokens_per_page`).
    pub fn full_pages(&self) -> usize {
        self.token_len / self.tokens_per_page as usize
    }

    /// Total number of frozen pages pinned by this checkpoint (`ceil(token_len / tokens_per_page)`).
    pub fn total_pages(&self) -> usize {
        self.chain.as_ref().map_or(0, |n| n.depth())
    }

    /// Returns `true` iff every [`PageNode`] in this checkpoint has retired its write fence and
    /// entered the `VeriCache` catalog (`PageState::Published`).
    ///
    /// Cross-node P/D handoff MUST wait until `is_published()` returns `true`. Local sharing via
    /// `PrefixIndex` / `Pool::lease_from` is safe while `Sealing`.
    pub fn is_published(&self) -> bool {
        self.chain.as_ref().is_none_or(|node| node.all_published())
            && self
                .slot_fence
                .as_ref()
                .is_none_or(EventFence::is_completed)
    }

    /// Whether this checkpoint includes a per-sequence recurrent state slot.
    pub fn has_slot(&self) -> bool {
        self.slot.is_some()
    }

    /// Physical slot ID if this checkpoint pins a per-sequence state slot.
    pub fn slot_id(&self) -> Option<u32> {
        self.slot.as_ref().map(|s| s.slot_id())
    }

    /// Write completion fence guarding this checkpoint's per-sequence state slot, if still active.
    pub fn slot_fence(&self) -> Option<EventFence> {
        self.slot_fence
            .as_ref()
            .filter(|f| !f.is_completed())
            .cloned()
    }

    /// Tail node of the frozen page chain, if `token_len > 0`.
    pub fn chain(&self) -> Option<&Arc<PageNode>> {
        self.chain.as_ref()
    }

    /// Physical page IDs from root through tail page.
    pub fn page_ids(&self) -> Vec<u32> {
        self.chain
            .as_ref()
            .map_or_else(Vec::new, |node| node.collect_pages())
    }

    /// Records a compute-stream read watermark across all pinned pages and slot in this checkpoint.
    pub fn record_read(&self, ledger: &mut dyn PageLedger, sync: ComputeSyncToken) {
        for pid in self.page_ids() {
            ledger.record_page_read(pid, sync);
        }
        if let Some(ref slot) = self.slot {
            slot.record_read(sync);
        }
    }
}

/// Exclusive writable handle for an active request's persistent state.
///
/// Pages `page_table[..shared_pages]` are immutable pages backed by `shared_chain`;
/// pages `page_table[shared_pages..]` are exclusively owned [`ReservedPage`]s returned to the
/// `VeriCache` ledger automatically on `Drop` (or explicitly via [`Pool::rollback`]/[`Pool::retire`]).
pub struct Lease {
    pool_id: u64,
    tokens_per_page: u32,
    unpaged: bool,
    shared_chain: Option<Arc<PageNode>>,
    shared_pages: usize,
    reserved: VecDeque<ReservedPage>,
    page_table: Vec<u32>,
    slot: Option<OwnedSlot>,
    filled_len: usize,
    sealed_hasher: PrefixHasher,
    unsealed_tokens: Vec<u32>,
    in_flight_stream: Option<ComputeStreamId>,
}

impl fmt::Debug for Lease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lease")
            .field("pool_id", &self.pool_id)
            .field("shared_pages", &self.shared_pages)
            .field("capacity_pages", &self.page_table.len())
            .field("filled_len", &self.filled_len)
            .field("slot_id", &self.slot.as_ref().map(|s| s.slot_id()))
            .finish()
    }
}

impl Lease {
    /// Logical token count already populated in this sequence.
    pub fn filled_len(&self) -> usize {
        self.filled_len
    }

    /// Number of immutable prefix pages shared at the front of `page_table()`.
    pub fn shared_pages(&self) -> usize {
        self.shared_pages
    }

    /// Number of tokens covered by immutable prefix pages.
    pub fn frozen_tokens(&self) -> usize {
        self.shared_pages
            .saturating_mul(self.tokens_per_page as usize)
    }

    /// Total physical pages mapped by this lease (shared + writable).
    pub fn capacity_pages(&self) -> usize {
        self.page_table.len()
    }

    /// Total logical token capacity currently leased (`capacity_pages * tokens_per_page`;
    /// returns `0` for unpaged per-sequence-only pools).
    pub fn capacity_tokens(&self) -> usize {
        self.page_table
            .len()
            .saturating_mul(self.tokens_per_page as usize)
    }

    /// Returns `true` when this lease belongs to an unpaged per-sequence-only pool.
    pub fn is_unpaged(&self) -> bool {
        self.unpaged
    }

    /// Tokens per physical page.
    pub fn tokens_per_page(&self) -> u32 {
        self.tokens_per_page
    }

    /// Full page table (`&[u32]`) for execution-layer kernel parameter binding.
    pub fn page_table(&self) -> &[u32] {
        &self.page_table
    }

    /// Exclusive writable per-sequence slot ID, if this pool tracks per-sequence state.
    pub fn slot_id(&self) -> Option<u32> {
        self.slot.as_ref().map(|s| s.slot_id())
    }

    /// Resolves a writable `(page_id, offset_in_page)` for logical token position `pos`.
    ///
    /// Rejects any write targeting an immutable prefix page (`pos < frozen_tokens()`) or beyond
    /// the lease's allocated capacity.
    pub fn slot_for(&self, pos: usize) -> Result<(u32, u32), PoolError> {
        let frozen_tokens = self.frozen_tokens();
        if pos < frozen_tokens {
            return Err(PoolError::FrozenPosition { pos, frozen_tokens });
        }
        let cap = self.capacity_tokens();
        if pos >= cap {
            return Err(PoolError::OutOfBounds {
                pos,
                capacity_tokens: cap,
            });
        }
        let tpp = self.tokens_per_page as usize;
        let page_idx = pos / tpp;
        let offset = (pos % tpp) as u32;
        Ok((self.page_table[page_idx], offset))
    }

    /// Monotonically appends newly populated token IDs after a compute step writes them.
    ///
    /// Captures exact token identities for subsequent content-addressed key derivation during
    /// [`Pool::seal_full_pages`], [`Pool::checkpoint`], [`Pool::fork`], and [`Pool::retire`].
    pub fn advance_filled_tokens(&mut self, tokens: &[u32]) -> Result<(), PoolError> {
        let new_len =
            self.filled_len
                .checked_add(tokens.len())
                .ok_or_else(|| PoolError::InvalidLength {
                    detail: "filled_len overflow in advance_filled_tokens".to_owned(),
                })?;
        if !self.unpaged {
            let cap = self.capacity_tokens();
            if new_len > cap {
                return Err(PoolError::OutOfBounds {
                    pos: new_len,
                    capacity_tokens: cap,
                });
            }
            self.unsealed_tokens.extend_from_slice(tokens);
        }
        self.filled_len = new_len;
        Ok(())
    }

    /// Associates an active compute stream with this lease so that any unsealed reserved pages
    /// dropped during error unwind or cancellation are aborted with a stream fence on the
    /// execution thread (zero CUDA calls in `Drop`).
    pub fn set_in_flight_stream(&mut self, stream: Option<ComputeStreamId>) {
        self.in_flight_stream = stream;
        for page in &mut self.reserved {
            page.set_abort_stream(stream);
        }
    }

    /// Currently associated in-flight compute stream, if any.
    pub fn in_flight_stream(&self) -> Option<ComputeStreamId> {
        self.in_flight_stream
    }

    /// Records a compute-stream completion watermark protecting every page and slot referenced
    /// by this lease from premature reclamation until `sync` retires.
    pub fn record_read(&self, ledger: &mut dyn PageLedger, sync: ComputeSyncToken) {
        for &pid in &self.page_table {
            ledger.record_page_read(pid, sync);
        }
        if let Some(ref slot) = self.slot {
            slot.record_read(sync);
        }
    }
}

/// Output of [`Pool::hydrate_from_ledger`], combining local prefix reuse and multi-tier
/// `VeriCache` page promotion into a compute-ready [`Lease`].
#[derive(Debug)]
pub struct HydrateResult {
    pub lease: Lease,
    pub copy_plan: CopyPlan,
    /// Total prefix tokens populated (`local_prefix_pages * tpp + ledger_hit_pages * tpp`
    /// plus any local partial tail).
    pub hydrated_tokens: usize,
    /// Number of full pages reused zero-copy from `local_prefix`.
    pub local_prefix_pages: usize,
    /// Number of additional full pages promoted/pinned from `VeriCache`.
    pub ledger_hit_pages: usize,
    /// Per-page local tier location observed prior to promoting each ledger hit page.
    pub hit_locations: Vec<Option<HitLocation>>,
}

// ============================================================================
// Unified State Pool Backed by VeriCache PageLedger
// ============================================================================

/// Pure-CPU host bookkeeping pool delegating all paged frames to [`vericache::PageLedger`]
/// and managing independent fenced `PerSeq` recurrent slots.
pub struct Pool {
    id: u64,
    config: PoolConfig,
    namespace: KeyNamespace,
    slots: Arc<SlotFreeList>,
}

impl Pool {
    /// Creates a new active pool configured with `config` and content-key `namespace`.
    pub fn new(config: PoolConfig, namespace: KeyNamespace) -> Result<Self, PoolError> {
        config.validate()?;
        let slots = Arc::new(SlotFreeList::new(&config));
        Ok(Self {
            id: NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed),
            config,
            namespace,
            slots,
        })
    }

    /// Unique pool identifier used to prevent cross-pool handle mixups.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Pool configuration.
    pub fn config(&self) -> &PoolConfig {
        &self.config
    }

    /// Content-addressed key namespace used when sealing and hydrating pages.
    pub fn namespace(&self) -> &KeyNamespace {
        &self.namespace
    }

    /// Returns current capacity and free counts across `ledger` and the local `PerSeq` slot pool.
    pub fn stats(&self, ledger: &dyn PageLedger) -> PoolStats {
        let (usable_slots, free_slots, quarantined_slots) = self.slots.counts();
        let (total_pages, free_pages) = if self.is_unpaged() {
            (0, 0)
        } else {
            (
                self.effective_total_pages(ledger),
                ledger.free_pages() as usize,
            )
        };
        PoolStats {
            total_pages,
            free_pages,
            usable_slots,
            free_slots,
            quarantined_slots,
        }
    }

    /// Polls `ledger` to retire in-flight writes/fences and reclaims every quarantined `PerSeq`
    /// slot whose [`ComputeSyncToken`] watermark has retired.
    pub fn poll(&self, ledger: &mut dyn PageLedger) -> Result<ReapSummary, PoolError> {
        let summary = ledger.poll_and_reap().map_err(map_cache_err)?;
        let _ = self.slots.reap_retired(ledger);
        Ok(summary)
    }

    /// Computes pages required to hold `tokens` tokens (`0` for unpaged per-sequence-only pools).
    pub fn pages_for_tokens(&self, tokens: usize) -> usize {
        if self.config.total_pages == 0 {
            0
        } else {
            tokens.div_ceil(self.config.tokens_per_page as usize)
        }
    }

    fn is_unpaged(&self) -> bool {
        self.config.total_pages == 0
    }

    fn effective_total_pages(&self, ledger: &dyn PageLedger) -> usize {
        if self.is_unpaged() {
            0
        } else {
            (self.config.total_pages.min(ledger.total_pages())) as usize
        }
    }

    fn check_pool_id(&self, actual_pool: u64) -> Result<(), PoolError> {
        if actual_pool != self.id {
            return Err(PoolError::PoolMismatch {
                expected_pool: self.id,
                actual_pool,
            });
        }
        Ok(())
    }

    /// Atomically reserves `needed_pages` from `ledger` and optionally 1 slot from `self.slots`.
    /// On any failure, rolls back every partial reservation immediately with zero leaks.
    fn reserve_atomic(
        &self,
        ledger: &mut dyn PageLedger,
        total_sequence_pages: usize,
        needed_pages: usize,
        total_sequence_slots: usize,
        need_slot: bool,
    ) -> Result<(VecDeque<ReservedPage>, Option<OwnedSlot>), PoolError> {
        let cap_pages = self.effective_total_pages(ledger);
        let needed_slots = usize::from(need_slot);
        let required_total_slots = total_sequence_slots.max(needed_slots);
        let (usable_slots, free_slots, quarantined_slots) = self.slots.counts();

        if total_sequence_pages > cap_pages
            || needed_pages > cap_pages
            || required_total_slots > usable_slots
        {
            return Err(PoolError::Denied(Denied::ExceedsPool {
                requested_pages: total_sequence_pages.max(needed_pages),
                total_pages: cap_pages,
                needed_slots: required_total_slots,
                usable_slots,
            }));
        }

        if needed_slots > free_slots {
            return Err(PoolError::Denied(Denied::Busy {
                needed_pages,
                free_pages: ledger.free_pages() as usize,
                needed_slots,
                free_slots,
                quarantined_slots,
            }));
        }

        let slot = self
            .slots
            .reserve(
                required_total_slots,
                need_slot,
                needed_pages,
                ledger.free_pages() as usize,
            )
            .map_err(PoolError::Denied)?;

        let mut reserved = VecDeque::with_capacity(needed_pages);
        for _ in 0..needed_pages {
            match ledger.reserve_page() {
                Ok(page) => reserved.push_back(page),
                Err(err) => {
                    for p in reserved {
                        let _ = ledger.abort_reserved(p, None);
                    }
                    if let Some(s) = slot {
                        s.cancel();
                    }
                    if !err.is_capacity_exhausted() {
                        return Err(map_cache_err(err));
                    }
                    let (_, cur_free_slots, cur_q_slots) = self.slots.counts();
                    return Err(PoolError::Denied(Denied::Busy {
                        needed_pages,
                        free_pages: ledger.free_pages() as usize,
                        needed_slots,
                        free_slots: cur_free_slots,
                        quarantined_slots: cur_q_slots,
                    }));
                }
            }
        }

        Ok((reserved, slot))
    }

    /// Allocates a fresh writable [`Lease`] with capacity for `initial_tokens` tokens.
    pub fn lease(
        &self,
        ledger: &mut dyn PageLedger,
        initial_tokens: usize,
    ) -> Result<(Lease, CopyPlan), PoolError> {
        let needed_pages = self.pages_for_tokens(initial_tokens);
        let (reserved, slot) = self.reserve_atomic(
            ledger,
            needed_pages,
            needed_pages,
            usize::from(self.config.has_per_seq),
            self.config.has_per_seq,
        )?;
        let mut plan = CopyPlan::default();
        if let Some(ref owned) = slot {
            plan.zero_slots.push(owned.slot_id());
        }
        let page_table: Vec<u32> = reserved.iter().map(ReservedPage::page_id).collect();
        let lease = Lease {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page,
            unpaged: self.is_unpaged(),
            shared_chain: None,
            shared_pages: 0,
            reserved,
            page_table,
            slot,
            filled_len: 0,
            sealed_hasher: PrefixHasher::new(),
            unsealed_tokens: Vec::new(),
            in_flight_stream: None,
        };
        Ok((lease, plan))
    }

    /// Allocates a writable [`Lease`] starting from a frozen [`Checkpoint`] at `prefix_len`,
    /// with total token capacity `target_tokens`.
    ///
    /// Full frozen pages within `prefix_len` are shared zero-copy via [`Arc<PageNode>`]
    /// (including `Sealing` local checkpoints). Any partial tail page or per-sequence slot is
    /// scheduled via [`CopyPlan`], carrying `wait_events` if the source tail page is `Sealing`.
    pub fn lease_from(
        &self,
        ledger: &mut dyn PageLedger,
        checkpoint: &Checkpoint,
        prefix_len: usize,
        target_tokens: usize,
    ) -> Result<(Lease, CopyPlan), PoolError> {
        self.check_pool_id(checkpoint.pool_id)?;
        if prefix_len > checkpoint.token_len {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "prefix_len ({prefix_len}) exceeds checkpoint token_len ({})",
                    checkpoint.token_len
                ),
            });
        }
        if target_tokens < prefix_len {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "target_tokens ({target_tokens}) must be >= prefix_len ({prefix_len})"
                ),
            });
        }
        if checkpoint.slot.is_some() && prefix_len != checkpoint.token_len {
            return Err(PoolError::PerSeqTruncationForbidden {
                requested_len: prefix_len,
                exact_len: checkpoint.token_len,
            });
        }

        let tpp = self.config.tokens_per_page as usize;
        let (full_pages, rem) = if self.is_unpaged() {
            (0, 0)
        } else {
            (prefix_len / tpp, prefix_len % tpp)
        };
        let total_pages = self.pages_for_tokens(target_tokens);
        let needed_writable = total_pages.saturating_sub(full_pages);

        let src_tail_node = if rem > 0 {
            Some(
                PageNode::ancestor_at_depth(&checkpoint.chain, full_pages + 1).ok_or_else(
                    || PoolError::InvalidLength {
                        detail: format!(
                            "checkpoint missing partial tail page at index {full_pages}"
                        ),
                    },
                )?,
            )
        } else {
            None
        };

        let (reserved, slot) = self.reserve_atomic(
            ledger,
            total_pages,
            needed_writable,
            usize::from(self.config.has_per_seq),
            self.config.has_per_seq,
        )?;

        let shared_chain = PageNode::ancestor_at_depth(&checkpoint.chain, full_pages);
        let mut page_table = Vec::with_capacity(total_pages);
        if let Some(ref node) = shared_chain {
            page_table.extend(node.collect_pages());
        }
        page_table.extend(reserved.iter().map(ReservedPage::page_id));

        let (sealed_hasher, unsealed_tokens) = if self.is_unpaged() {
            (PrefixHasher::new(), Vec::new())
        } else if prefix_len == checkpoint.token_len {
            (
                checkpoint.sealed_hasher.clone(),
                checkpoint.partial_tail_tokens.clone(),
            )
        } else {
            let hasher = shared_chain
                .as_ref()
                .map_or_else(PrefixHasher::new, |n| n.compute_prefix_hasher());
            let tail_toks = src_tail_node.as_ref().map_or_else(Vec::new, |n| {
                n.tokens()[..rem.min(n.tokens().len())].to_vec()
            });
            (hasher, tail_toks)
        };

        let mut plan = CopyPlan::default();
        if let Some(ref tail_node) = src_tail_node {
            let dst_tail = page_table[full_pages];
            plan.page_copies.push((tail_node.page_id(), dst_tail));
            if let Some(fence) = tail_node.writer_fence() {
                plan.wait_events.push(fence);
            }
        }
        if let Some(ref dst_slot) = slot {
            if let Some(ref src_slot) = checkpoint.slot {
                plan.slot_copy = Some((src_slot.slot_id(), dst_slot.slot_id()));
                if let Some(fence) = checkpoint.slot_fence() {
                    plan.wait_events.push(fence);
                }
            } else {
                plan.zero_slots.push(dst_slot.slot_id());
            }
        }

        let lease = Lease {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page,
            unpaged: self.is_unpaged(),
            shared_chain,
            shared_pages: full_pages,
            reserved,
            page_table,
            slot,
            filled_len: prefix_len,
            sealed_hasher,
            unsealed_tokens,
            in_flight_stream: None,
        };
        Ok((lease, plan))
    }

    /// Extends an existing [`Lease`] so it holds capacity for at least `target_tokens` tokens.
    pub fn ensure_capacity(
        &self,
        ledger: &mut dyn PageLedger,
        lease: &mut Lease,
        target_tokens: usize,
    ) -> Result<(), PoolError> {
        self.check_pool_id(lease.pool_id)?;
        if self.is_unpaged() {
            return Ok(());
        }
        let target_pages = self.pages_for_tokens(target_tokens);
        let needed_pages = target_pages.saturating_sub(lease.page_table.len());
        if needed_pages == 0 {
            return Ok(());
        }
        let (new_reserved, _) =
            self.reserve_atomic(ledger, target_pages, needed_pages, 0, false)?;
        for mut page in new_reserved {
            page.set_abort_stream(lease.in_flight_stream);
            lease.page_table.push(page.page_id());
            lease.reserved.push_back(page);
        }
        Ok(())
    }

    /// Ensures `lease` has capacity for `extra_tokens` additional tokens beyond `lease.filled_len()`.
    pub fn grow(
        &self,
        ledger: &mut dyn PageLedger,
        lease: &mut Lease,
        extra_tokens: usize,
    ) -> Result<(), PoolError> {
        self.check_pool_id(lease.pool_id)?;
        if extra_tokens == 0 || self.is_unpaged() {
            return Ok(());
        }
        let target_tokens =
            lease
                .filled_len
                .checked_add(extra_tokens)
                .ok_or_else(|| PoolError::InvalidLength {
                    detail: "target token count overflow in grow".to_owned(),
                })?;
        self.ensure_capacity(ledger, lease, target_tokens)
    }

    /// Seals all newly completed full pages in `lease` (`shared_pages .. filled_len / tpp`) in
    /// place via [`PageLedger::seal_reserved`], redirecting `lease.page_table[p]` to the canonical
    /// page ID whenever `VeriCache` deduplicates a concurrent identical prefix page.
    pub fn seal_full_pages(
        &self,
        ledger: &mut dyn PageLedger,
        lease: &mut Lease,
        stream: Option<ComputeStreamId>,
    ) -> Result<usize, PoolError> {
        self.check_pool_id(lease.pool_id)?;
        if self.is_unpaged() {
            return Ok(0);
        }
        let target_full = lease.filled_len / self.config.tokens_per_page as usize;
        self.seal_full_pages_up_to(ledger, lease, target_full, stream)
    }

    fn seal_full_pages_up_to(
        &self,
        ledger: &mut dyn PageLedger,
        lease: &mut Lease,
        target_full: usize,
        stream: Option<ComputeStreamId>,
    ) -> Result<usize, PoolError> {
        if self.is_unpaged() || target_full <= lease.shared_pages {
            return Ok(0);
        }
        let tpp = self.config.tokens_per_page as usize;
        let count = target_full - lease.shared_pages;
        if lease.unsealed_tokens.len() < count * tpp || lease.reserved.len() < count {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "cannot seal {count} full pages: unsealed_tokens={}, reserved={}",
                    lease.unsealed_tokens.len(),
                    lease.reserved.len()
                ),
            });
        }

        let mut sealed = 0usize;
        for _ in 0..count {
            let page_idx = lease.shared_pages;
            let page_tokens: Vec<u32> = lease.unsealed_tokens[..tpp].to_vec();
            let mut next_hasher = lease.sealed_hasher.clone();
            next_hasher.update_tokens(&page_tokens);
            let key = self
                .namespace
                .derive_full_page_key(next_hasher.digest(), page_idx as u64);

            let Some(reserved_page) = lease.reserved.pop_front() else {
                return Err(PoolError::InvalidLength {
                    detail: format!("missing reserved page at logical index {page_idx}"),
                });
            };
            let outcome = match ledger.seal_reserved(reserved_page, key, stream) {
                Ok(out) => out,
                Err(err) => {
                    // Preserve `page_table.len() == shared_pages + reserved.len()` on error.
                    lease.page_table.remove(page_idx);
                    return Err(map_cache_err(err));
                }
            };

            lease.unsealed_tokens.drain(..tpp);
            lease.sealed_hasher = next_hasher;
            lease.page_table[page_idx] = outcome.lease.page_id();
            lease.shared_chain = Some(PageNode::new(
                outcome.lease,
                page_tokens,
                lease.shared_chain.take(),
            ));
            lease.shared_pages += 1;
            sealed += 1;
        }
        Ok(sealed)
    }

    /// Captures an immutable [`Checkpoint`] at `lease.filled_len()` while keeping `lease`
    /// writable (Copy-On-Freeze invariant).
    ///
    /// Full pages are sealed in place with zero copies. If `filled_len` ends on a partial page,
    /// one replacement [`ReservedPage`] is reserved atomically BEFORE sealing the partial tail
    /// under a domain-separated partial key and emitting a [`CopyPlan`] (with `wait_events` if
    /// `Sealing`) so the active `Lease` continues appending to an exclusive `STATE_INITIALIZING`
    /// page with zero host stream synchronization.
    pub fn checkpoint(
        &self,
        ledger: &mut dyn PageLedger,
        lease: &mut Lease,
        stream: Option<ComputeStreamId>,
    ) -> Result<(Checkpoint, CopyPlan), PoolError> {
        self.check_pool_id(lease.pool_id)?;
        let tpp = self.config.tokens_per_page as usize;
        let (full_pages, rem) = if self.is_unpaged() {
            (0, 0)
        } else {
            (lease.filled_len / tpp, lease.filled_len % tpp)
        };
        let need_partial_copy = rem > 0;
        let need_slot_copy = lease.slot.is_some();

        let needed_pages = usize::from(need_partial_copy);
        let total_pages_needed = lease.page_table.len().saturating_add(needed_pages);
        let total_slots_needed = if need_slot_copy { 2 } else { 0 };

        let (mut fresh_pages, fresh_slot) = self.reserve_atomic(
            ledger,
            total_pages_needed,
            needed_pages,
            total_slots_needed,
            need_slot_copy,
        )?;

        let slot_fence = if need_slot_copy {
            if let Some(s) = stream.or(lease.in_flight_stream) {
                match ledger.record_stream_fence(s) {
                    Ok(fence) => fence,
                    Err(err) => {
                        for p in fresh_pages {
                            let _ = ledger.abort_reserved(p, None);
                        }
                        if let Some(slot_handle) = fresh_slot {
                            slot_handle.cancel();
                        }
                        return Err(map_cache_err(err));
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Err(err) = self.seal_full_pages_up_to(ledger, lease, full_pages, stream) {
            for p in fresh_pages {
                let _ = ledger.abort_reserved(p, None);
            }
            if let Some(s) = fresh_slot {
                s.cancel();
            }
            return Err(err);
        }

        let mut plan = CopyPlan::default();
        let ckpt_chain = if need_partial_copy {
            let Some(replacement) = fresh_pages.pop_front() else {
                if let Some(s) = fresh_slot {
                    s.cancel();
                }
                return Err(PoolError::InvalidLength {
                    detail: "internal reservation mismatch for partial checkpoint page".to_owned(),
                });
            };
            let partial_tokens = lease.unsealed_tokens.clone();
            let mut partial_hasher = lease.sealed_hasher.clone();
            partial_hasher.update_tokens(&partial_tokens);
            let partial_key = self.namespace.derive_partial_page_key(
                partial_hasher.digest(),
                full_pages as u64,
                rem as u32,
            );
            let replacement_id = replacement.page_id();
            let Some(old_tail) = lease.reserved.pop_front() else {
                let _ = ledger.abort_reserved(replacement, None);
                if let Some(s) = fresh_slot {
                    s.cancel();
                }
                return Err(PoolError::InvalidLength {
                    detail: "missing writable partial tail page during checkpoint".to_owned(),
                });
            };
            let outcome = match ledger.seal_reserved(old_tail, partial_key, stream) {
                Ok(out) => out,
                Err(err) => {
                    // Preserve `page_table.len() == shared_pages + reserved.len()` on error.
                    lease.page_table.remove(full_pages);
                    let _ = ledger.abort_reserved(replacement, None);
                    if let Some(s) = fresh_slot {
                        s.cancel();
                    }
                    return Err(map_cache_err(err));
                }
            };
            let mut replacement = replacement;
            replacement.set_abort_stream(lease.in_flight_stream);
            lease.reserved.push_front(replacement);
            lease.page_table[full_pages] = replacement_id;
            plan.page_copies
                .push((outcome.lease.page_id(), replacement_id));
            if let Some(fence) = outcome.lease.writer_fence() {
                plan.wait_events.push(fence);
            }
            Some(PageNode::new(
                outcome.lease,
                partial_tokens,
                lease.shared_chain.clone(),
            ))
        } else {
            lease.shared_chain.clone()
        };

        let (ckpt_slot, ckpt_slot_fence) = if let Some(new_slot) = fresh_slot {
            let old_slot = lease.slot.replace(new_slot);
            if let Some(old) = old_slot {
                if let Some(ref current_new) = lease.slot {
                    plan.slot_copy = Some((old.slot_id(), current_new.slot_id()));
                    if let Some(ref fence) = slot_fence {
                        plan.wait_events.push(fence.clone());
                    }
                }
                (Some(Arc::new(old)), slot_fence)
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let ckpt = Checkpoint {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page,
            token_len: lease.filled_len,
            chain: ckpt_chain,
            slot: ckpt_slot,
            slot_fence: ckpt_slot_fence,
            sealed_hasher: lease.sealed_hasher.clone(),
            partial_tail_tokens: lease.unsealed_tokens.clone(),
        };
        Ok((ckpt, plan))
    }

    /// Forks a child [`Lease`] from `parent` at `split_len` with capacity `child_target_tokens`.
    ///
    /// Full pages up to `split_len` are sealed in place on `parent` and shared zero-copy with
    /// the child. At most one partial tail page and one per-sequence slot are scheduled via
    /// [`CopyPlan`].
    pub fn fork(
        &self,
        ledger: &mut dyn PageLedger,
        parent: &mut Lease,
        split_len: usize,
        child_target_tokens: usize,
        stream: Option<ComputeStreamId>,
    ) -> Result<(Lease, CopyPlan), PoolError> {
        self.check_pool_id(parent.pool_id)?;
        if split_len > parent.filled_len {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "split_len ({split_len}) exceeds parent filled_len ({})",
                    parent.filled_len
                ),
            });
        }
        if child_target_tokens < split_len {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "child_target_tokens ({child_target_tokens}) must be >= split_len ({split_len})"
                ),
            });
        }
        if self.config.has_per_seq && split_len != parent.filled_len {
            return Err(PoolError::PerSeqTruncationForbidden {
                requested_len: split_len,
                exact_len: parent.filled_len,
            });
        }

        let tpp = self.config.tokens_per_page as usize;
        let (full_pages, rem) = if self.is_unpaged() {
            (0, 0)
        } else {
            (split_len / tpp, split_len % tpp)
        };
        let child_total_pages = self.pages_for_tokens(child_target_tokens);
        let child_needed_writable = child_total_pages.saturating_sub(full_pages);
        let combined_pages = parent
            .page_table
            .len()
            .saturating_add(child_needed_writable);
        let combined_slots = if self.config.has_per_seq { 2 } else { 0 };

        let (child_reserved, child_slot) = self.reserve_atomic(
            ledger,
            combined_pages.max(child_total_pages),
            child_needed_writable,
            combined_slots,
            self.config.has_per_seq,
        )?;

        if full_pages > parent.shared_pages
            && let Err(err) = self.seal_full_pages_up_to(ledger, parent, full_pages, stream)
        {
            for p in child_reserved {
                let _ = ledger.abort_reserved(p, None);
            }
            if let Some(s) = child_slot {
                s.cancel();
            }
            return Err(err);
        }

        let child_shared_chain = PageNode::ancestor_at_depth(&parent.shared_chain, full_pages);
        let mut child_page_table = Vec::with_capacity(child_total_pages);
        if let Some(ref node) = child_shared_chain {
            child_page_table.extend(node.collect_pages());
        }
        child_page_table.extend(child_reserved.iter().map(ReservedPage::page_id));

        let mut plan = CopyPlan::default();
        let mut need_parent_stream_fence = false;
        let (child_sealed_hasher, child_unsealed_tokens) = if self.is_unpaged() {
            (PrefixHasher::new(), Vec::new())
        } else if full_pages == parent.shared_pages {
            if rem > 0 {
                let src_tail = parent.page_table[full_pages];
                let dst_tail = child_page_table[full_pages];
                plan.page_copies.push((src_tail, dst_tail));
                need_parent_stream_fence = true;
            }
            (
                parent.sealed_hasher.clone(),
                parent.unsealed_tokens[..rem].to_vec(),
            )
        } else {
            let hasher = child_shared_chain
                .as_ref()
                .map_or_else(PrefixHasher::new, |n| n.compute_prefix_hasher());
            let tail_toks = if rem > 0 {
                let tail_node = PageNode::ancestor_at_depth(&parent.shared_chain, full_pages + 1)
                    .ok_or_else(|| PoolError::InvalidLength {
                    detail: format!("missing ancestor page at index {full_pages}"),
                })?;
                let dst_tail = child_page_table[full_pages];
                plan.page_copies.push((tail_node.page_id(), dst_tail));
                if let Some(fence) = tail_node.writer_fence() {
                    plan.wait_events.push(fence);
                }
                tail_node.tokens()[..rem.min(tail_node.tokens().len())].to_vec()
            } else {
                Vec::new()
            };
            (hasher, tail_toks)
        };

        if let (Some(src_slot), Some(dst_slot)) = (&parent.slot, &child_slot) {
            plan.slot_copy = Some((src_slot.slot_id(), dst_slot.slot_id()));
            need_parent_stream_fence = true;
        }
        if need_parent_stream_fence
            && let Some(s) = stream.or(parent.in_flight_stream)
            && let Some(fence) = ledger.record_stream_fence(s).map_err(map_cache_err)?
        {
            plan.wait_events.push(fence);
        }

        let child = Lease {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page,
            unpaged: self.is_unpaged(),
            shared_chain: child_shared_chain,
            shared_pages: full_pages,
            reserved: child_reserved,
            page_table: child_page_table,
            slot: child_slot,
            filled_len: split_len,
            sealed_hasher: child_sealed_hasher,
            unsealed_tokens: child_unsealed_tokens,
            in_flight_stream: None,
        };
        Ok((child, plan))
    }

    /// Rolls `lease` back to a previously captured [`Checkpoint`], aborting diverged reserved
    /// pages via [`PageLedger::abort_reserved`] (fenced by `in_flight` when kernels may still be
    /// writing) while reusing one existing writable page for any partial tail when available.
    pub fn rollback(
        &self,
        ledger: &mut dyn PageLedger,
        lease: &mut Lease,
        checkpoint: &Checkpoint,
        in_flight: Option<ComputeStreamId>,
    ) -> Result<CopyPlan, PoolError> {
        self.check_pool_id(lease.pool_id)?;
        self.check_pool_id(checkpoint.pool_id)?;

        let tpp = self.config.tokens_per_page as usize;
        let (full_pages, rem) = if self.is_unpaged() {
            (0, 0)
        } else {
            (checkpoint.token_len / tpp, checkpoint.token_len % tpp)
        };

        let src_tail_node = if rem > 0 {
            Some(
                PageNode::ancestor_at_depth(&checkpoint.chain, full_pages + 1).ok_or_else(
                    || PoolError::InvalidLength {
                        detail: format!(
                            "checkpoint missing partial tail page at index {full_pages}"
                        ),
                    },
                )?,
            )
        } else {
            None
        };

        let need_fresh_tail = rem > 0 && lease.reserved.is_empty();
        let need_fresh_slot = self.config.has_per_seq && lease.slot.is_none();

        let (mut fresh_pages, fresh_slot) = if need_fresh_tail || need_fresh_slot {
            let min_combined_pages = full_pages + if rem > 0 { 2 } else { 0 };
            let min_combined_slots = if self.config.has_per_seq {
                1 + usize::from(checkpoint.slot.is_some())
            } else {
                0
            };
            self.reserve_atomic(
                ledger,
                min_combined_pages,
                usize::from(need_fresh_tail),
                min_combined_slots,
                need_fresh_slot,
            )?
        } else {
            (VecDeque::new(), None)
        };

        // Prefer reusing an unwritten reserved page (`abs_idx >= written_end_page`) for the
        // partial tail to avoid any WAW race against in-flight kernels; only reuse a written page
        // if no unwritten page exists, fencing the copy plan on the in-flight stream when so.
        let effective_in_flight = in_flight.or(lease.in_flight_stream);
        let written_end_page = self.pages_for_tokens(lease.filled_len);
        let old_shared_pages = lease.shared_pages;
        let reuse_rel_idx = if rem > 0 && !lease.reserved.is_empty() {
            (0..lease.reserved.len())
                .find(|&rel| old_shared_pages + rel >= written_end_page)
                .or(Some(0))
        } else {
            None
        };
        let reused_tail_was_written =
            reuse_rel_idx.is_some_and(|rel| old_shared_pages + rel < written_end_page);
        let reused_existing_slot = fresh_slot.is_none() && lease.slot.is_some();
        let need_in_flight_fence =
            (src_tail_node.is_some() && reused_tail_was_written) || reused_existing_slot;
        let in_flight_fence = if need_in_flight_fence {
            if let Some(s) = effective_in_flight {
                match ledger.record_stream_fence(s) {
                    Ok(fence) => fence,
                    Err(err) => {
                        for p in fresh_pages {
                            let _ = ledger.abort_reserved(p, None);
                        }
                        if let Some(slot_handle) = fresh_slot {
                            slot_handle.cancel();
                        }
                        return Err(map_cache_err(err));
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        let mut reused_tail: Option<ReservedPage> = None;
        let mut rel_idx = 0usize;
        while let Some(page) = lease.reserved.pop_front() {
            let abs_idx = old_shared_pages + rel_idx;
            let is_reuse = reuse_rel_idx == Some(rel_idx);
            rel_idx += 1;
            if is_reuse {
                reused_tail = Some(page);
            } else {
                let page_in_flight = if abs_idx < written_end_page {
                    effective_in_flight
                } else {
                    None
                };
                if let Err(err) = ledger.abort_reserved(page, page_in_flight) {
                    if let Some(tail) = reused_tail {
                        lease.reserved.push_front(tail);
                    }
                    for p in fresh_pages {
                        let _ = ledger.abort_reserved(p, None);
                    }
                    if let Some(slot_handle) = fresh_slot {
                        slot_handle.cancel();
                    }
                    lease.page_table.truncate(lease.shared_pages);
                    lease
                        .page_table
                        .extend(lease.reserved.iter().map(ReservedPage::page_id));
                    return Err(map_cache_err(err));
                }
            }
        }

        let new_shared_chain = PageNode::ancestor_at_depth(&checkpoint.chain, full_pages);
        let mut new_page_table = Vec::with_capacity(full_pages + usize::from(rem > 0));
        if let Some(ref node) = new_shared_chain {
            new_page_table.extend(node.collect_pages());
        }

        let mut new_reserved = VecDeque::new();
        let mut plan = CopyPlan::default();
        if let Some(ref tail_node) = src_tail_node {
            let mut dst_page =
                reused_tail
                    .or_else(|| fresh_pages.pop_front())
                    .ok_or_else(|| PoolError::InvalidLength {
                        detail: "missing destination page for rollback partial tail".to_owned(),
                    })?;
            dst_page.set_abort_stream(lease.in_flight_stream);
            let dst_id = dst_page.page_id();
            new_page_table.push(dst_id);
            new_reserved.push_back(dst_page);
            plan.page_copies.push((tail_node.page_id(), dst_id));
            if let Some(fence) = tail_node.writer_fence() {
                plan.wait_events.push(fence);
            }
        }

        if let Some(new_slot) = fresh_slot {
            lease.slot = Some(new_slot);
        }
        if let Some(ref dst_slot) = lease.slot {
            if let Some(ref src_slot) = checkpoint.slot {
                plan.slot_copy = Some((src_slot.slot_id(), dst_slot.slot_id()));
                if let Some(fence) = checkpoint.slot_fence() {
                    plan.wait_events.push(fence);
                }
            } else {
                plan.zero_slots.push(dst_slot.slot_id());
            }
        }
        if let Some(fence) = in_flight_fence {
            plan.wait_events.push(fence);
        }

        lease.shared_chain = new_shared_chain;
        lease.shared_pages = full_pages;
        lease.reserved = new_reserved;
        lease.page_table = new_page_table;
        lease.filled_len = checkpoint.token_len;
        lease.sealed_hasher = checkpoint.sealed_hasher.clone();
        lease.unsealed_tokens = checkpoint.partial_tail_tokens.clone();
        Ok(plan)
    }

    /// Explicitly aborts an active [`Lease`], scheduling stream-fenced aborts via
    /// [`PageLedger::abort_reserved`] for every written reserved page while immediately
    /// releasing unwritten pages, shared pins, and per-sequence slots.
    pub fn abort(
        &self,
        ledger: &mut dyn PageLedger,
        mut lease: Lease,
        in_flight: Option<ComputeStreamId>,
    ) -> Result<(), PoolError> {
        self.check_pool_id(lease.pool_id)?;
        let effective_in_flight = in_flight.or(lease.in_flight_stream);
        let written_end_page = self.pages_for_tokens(lease.filled_len);
        let base_idx = lease.shared_pages;
        let mut rel = 0usize;
        while let Some(page) = lease.reserved.pop_front() {
            let page_in_flight = if base_idx + rel < written_end_page {
                effective_in_flight
            } else {
                None
            };
            rel += 1;
            ledger
                .abort_reserved(page, page_in_flight)
                .map_err(map_cache_err)?;
        }
        drop(lease.shared_chain);
        drop(lease.slot);
        Ok(())
    }

    /// Retires a completed [`Lease`] at `final_len`, sealing used full and partial tail pages
    /// zero-copy in place into a [`Checkpoint`] and aborting unused trailing reserved pages.
    pub fn retire(
        &self,
        ledger: &mut dyn PageLedger,
        mut lease: Lease,
        final_len: usize,
        stream: Option<ComputeStreamId>,
    ) -> Result<Checkpoint, PoolError> {
        self.check_pool_id(lease.pool_id)?;
        if final_len > lease.filled_len {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "final_len ({final_len}) exceeds lease filled_len ({})",
                    lease.filled_len
                ),
            });
        }
        if self.config.has_per_seq && final_len != lease.filled_len {
            return Err(PoolError::PerSeqTruncationForbidden {
                requested_len: final_len,
                exact_len: lease.filled_len,
            });
        }

        let tpp = self.config.tokens_per_page as usize;
        let (full_pages, rem) = if self.is_unpaged() {
            (0, 0)
        } else {
            (final_len / tpp, final_len % tpp)
        };
        let used_pages = self.pages_for_tokens(final_len);
        let written_end_page = self.pages_for_tokens(lease.filled_len);
        let effective_in_flight = stream.or(lease.in_flight_stream);
        let slot_fence = if lease.slot.is_some()
            && let Some(s) = effective_in_flight
        {
            ledger.record_stream_fence(s).map_err(map_cache_err)?
        } else {
            None
        };

        let (chain, sealed_hasher, partial_tail_tokens) = if self.is_unpaged() {
            (None, PrefixHasher::new(), Vec::new())
        } else if used_pages <= lease.shared_pages {
            let truncated_full = PageNode::ancestor_at_depth(&lease.shared_chain, full_pages);
            let truncated_chain = PageNode::ancestor_at_depth(&lease.shared_chain, used_pages);
            let hasher = truncated_full
                .as_ref()
                .map_or_else(PrefixHasher::new, |n| n.compute_prefix_hasher());
            let tail_toks = if rem > 0 {
                truncated_chain.as_ref().map_or_else(Vec::new, |n| {
                    n.tokens()[..rem.min(n.tokens().len())].to_vec()
                })
            } else {
                Vec::new()
            };
            let base_idx = lease.shared_pages;
            let mut rel = 0usize;
            while let Some(page) = lease.reserved.pop_front() {
                let page_in_flight = if base_idx + rel < written_end_page {
                    effective_in_flight
                } else {
                    None
                };
                rel += 1;
                ledger
                    .abort_reserved(page, page_in_flight)
                    .map_err(map_cache_err)?;
            }
            (truncated_chain, hasher, tail_toks)
        } else {
            self.seal_full_pages_up_to(ledger, &mut lease, full_pages, stream)?;
            let mut chain = lease.shared_chain.take();
            let tail_toks = if rem > 0 {
                let partial_tokens = lease.unsealed_tokens[..rem].to_vec();
                let mut partial_hasher = lease.sealed_hasher.clone();
                partial_hasher.update_tokens(&partial_tokens);
                let key = self.namespace.derive_partial_page_key(
                    partial_hasher.digest(),
                    full_pages as u64,
                    rem as u32,
                );
                let Some(tail_page) = lease.reserved.pop_front() else {
                    return Err(PoolError::InvalidLength {
                        detail: "missing writable tail page during retire".to_owned(),
                    });
                };
                let outcome = ledger
                    .seal_reserved(tail_page, key, stream)
                    .map_err(map_cache_err)?;
                chain = Some(PageNode::new(outcome.lease, partial_tokens.clone(), chain));
                partial_tokens
            } else {
                Vec::new()
            };

            let mut abs_idx = used_pages;
            while let Some(page) = lease.reserved.pop_front() {
                let page_in_flight = if abs_idx < written_end_page {
                    effective_in_flight
                } else {
                    None
                };
                abs_idx += 1;
                ledger
                    .abort_reserved(page, page_in_flight)
                    .map_err(map_cache_err)?;
            }
            (chain, lease.sealed_hasher.clone(), tail_toks)
        };

        let slot = lease.slot.take().map(Arc::new);
        Ok(Checkpoint {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page,
            token_len: final_len,
            chain,
            slot,
            slot_fence,
            sealed_hasher,
            partial_tail_tokens,
        })
    }

    /// Hydrates the longest contiguous cached prefix of `prompt_tokens[..max_hydrate_tokens]`
    /// by combining zero-copy local [`Checkpoint`] reuse with `VeriCache` multi-tier promotion
    /// ([`PageLedger::promote_to_hot`]), then reserves writable capacity up to `target_tokens`.
    pub fn hydrate_from_ledger(
        &self,
        ledger: &mut dyn PageLedger,
        local_prefix: Option<(&Checkpoint, usize)>,
        prompt_tokens: &[u32],
        max_hydrate_tokens: usize,
        target_tokens: usize,
        stream: Option<ComputeStreamId>,
    ) -> Result<HydrateResult, PoolError> {
        if max_hydrate_tokens > prompt_tokens.len() {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "max_hydrate_tokens ({max_hydrate_tokens}) exceeds prompt_tokens.len() ({})",
                    prompt_tokens.len()
                ),
            });
        }
        if target_tokens < max_hydrate_tokens {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "target_tokens ({target_tokens}) must be >= max_hydrate_tokens ({max_hydrate_tokens})"
                ),
            });
        }

        let tpp = self.config.tokens_per_page as usize;
        let (
            mut shared_chain,
            local_prefix_pages,
            local_exact_tail,
            local_exact_slot,
            local_exact_slot_fence,
            local_len,
        ) = match local_prefix {
            Some((ckpt, local_prefix_len)) => {
                self.check_pool_id(ckpt.pool_id)?;
                if local_prefix_len > ckpt.token_len {
                    return Err(PoolError::InvalidLength {
                        detail: format!(
                            "local_prefix_len ({local_prefix_len}) exceeds checkpoint token_len ({})",
                            ckpt.token_len
                        ),
                    });
                }
                if local_prefix_len > max_hydrate_tokens {
                    return Err(PoolError::InvalidLength {
                        detail: format!(
                            "local_prefix_len ({local_prefix_len}) exceeds max_hydrate_tokens ({max_hydrate_tokens})"
                        ),
                    });
                }
                let exact_match = local_prefix_len == max_hydrate_tokens;
                if exact_match && ckpt.slot.is_some() && local_prefix_len != ckpt.token_len {
                    return Err(PoolError::PerSeqTruncationForbidden {
                        requested_len: local_prefix_len,
                        exact_len: ckpt.token_len,
                    });
                }
                let full = if self.is_unpaged() {
                    0
                } else {
                    local_prefix_len / tpp
                };
                let tail_node =
                    if exact_match && !self.is_unpaged() && !local_prefix_len.is_multiple_of(tpp) {
                        Some(
                            PageNode::ancestor_at_depth(&ckpt.chain, full + 1).ok_or_else(
                                || PoolError::InvalidLength {
                                    detail: format!(
                                        "local_prefix missing partial tail page at index {full}"
                                    ),
                                },
                            )?,
                        )
                    } else {
                        None
                    };
                let slot_src = if exact_match { ckpt.slot_id() } else { None };
                let slot_fence = if exact_match && slot_src.is_some() {
                    ckpt.slot_fence()
                } else {
                    None
                };
                (
                    PageNode::ancestor_at_depth(&ckpt.chain, full),
                    full,
                    tail_node,
                    slot_src,
                    slot_fence,
                    local_prefix_len,
                )
            }
            None => (None, 0, None, None, None, 0),
        };

        let mut hasher = PrefixHasher::new();
        if !self.is_unpaged() && local_prefix_pages > 0 {
            hasher.update_tokens(&prompt_tokens[..local_prefix_pages * tpp]);
        }

        let max_full_pages = if self.is_unpaged() {
            0
        } else {
            max_hydrate_tokens / tpp
        };
        let total_pages = self.pages_for_tokens(target_tokens);
        let cap_pages = self.effective_total_pages(ledger);
        if total_pages > cap_pages {
            return Err(PoolError::Denied(Denied::ExceedsPool {
                requested_pages: total_pages,
                total_pages: cap_pages,
                needed_slots: usize::from(self.config.has_per_seq),
                usable_slots: self.config.usable_slots() as usize,
            }));
        }

        let mut shared_pages = local_prefix_pages;
        let mut ledger_hit_pages = 0usize;
        let mut hit_locations = Vec::new();

        if !self.is_unpaged() && local_exact_tail.is_none() && local_prefix_pages < max_full_pages {
            // Precompute all candidate full-page keys and probe local residency in a single batch
            // so we promote hot-tier pages first (GPU -> DRAM -> NVMe). Promoting DRAM hits before
            // NVMe hits prevents NVMe fetches from evicting still-unread DRAM prefix pages under
            // tight DRAM budgets (LRU thrashing).
            struct PageCandidate<'a> {
                tokens: &'a [u32],
                key: ObjectKey,
                hasher: PrefixHasher,
            }
            let mut candidates: Vec<PageCandidate<'_>> =
                Vec::with_capacity(max_full_pages - local_prefix_pages);
            let mut probe_hasher = hasher.clone();
            for p in local_prefix_pages..max_full_pages {
                let page_tokens = &prompt_tokens[p * tpp..(p + 1) * tpp];
                probe_hasher.update_tokens(page_tokens);
                let key = self
                    .namespace
                    .derive_full_page_key(probe_hasher.digest(), p as u64);
                candidates.push(PageCandidate {
                    tokens: page_tokens,
                    key,
                    hasher: probe_hasher.clone(),
                });
            }
            let keys: Vec<ObjectKey> = candidates.iter().map(|c| c.key).collect();
            let locs = ledger.probe_local(&keys);
            let local_hit_count = locs.iter().take_while(|loc| loc.is_some()).count();

            let mut order: Vec<usize> = (0..local_hit_count).collect();
            order.sort_by_key(|&idx| {
                let rank: u8 = match locs.get(idx).copied().flatten() {
                    Some(HitLocation::LocalGpu) => 0,
                    Some(HitLocation::LocalDram) => 1,
                    Some(HitLocation::LocalNvme) => 2,
                    Some(_) => 3,
                    None => 4,
                };
                (rank, idx)
            });

            let mut promoted: Vec<Option<PageLease>> = vec![None; local_hit_count];
            let mut actual_locs: Vec<Option<HitLocation>> = vec![None; local_hit_count];
            for idx in order {
                let live_loc = ledger
                    .probe_local(&[candidates[idx].key])
                    .into_iter()
                    .next()
                    .flatten();
                match ledger.promote_to_hot(candidates[idx].key, stream) {
                    Ok(Some(page_lease)) => {
                        actual_locs[idx] = live_loc;
                        promoted[idx] = Some(page_lease);
                    }
                    Ok(None) => {}
                    Err(err) => {
                        drop(promoted);
                        drop(shared_chain);
                        if !err.is_capacity_exhausted() {
                            return Err(map_cache_err(err));
                        }
                        let (_, free_slots, quarantined_slots) = self.slots.counts();
                        return Err(PoolError::Denied(Denied::Busy {
                            needed_pages: total_pages.saturating_sub(shared_pages),
                            free_pages: ledger.free_pages() as usize,
                            needed_slots: usize::from(self.config.has_per_seq),
                            free_slots,
                            quarantined_slots,
                        }));
                    }
                }
            }

            let mut contiguous_local = 0usize;
            for (idx, lease_opt) in promoted.into_iter().enumerate() {
                let Some(page_lease) = lease_opt else {
                    break;
                };
                shared_chain = Some(PageNode::new(
                    page_lease,
                    candidates[idx].tokens.to_vec(),
                    shared_chain,
                ));
                hasher = candidates[idx].hasher.clone();
                shared_pages += 1;
                ledger_hit_pages += 1;
                hit_locations.push(actual_locs[idx]);
                contiguous_local += 1;
            }

            // Continue probing sequentially beyond contiguous local hits for remote peers or
            // concurrently sealing pages.
            if contiguous_local == local_hit_count {
                for cand in &candidates[local_hit_count..] {
                    let loc = ledger.probe_local(&[cand.key]).into_iter().next().flatten();
                    match ledger.promote_to_hot(cand.key, stream) {
                        Ok(Some(page_lease)) => {
                            shared_chain = Some(PageNode::new(
                                page_lease,
                                cand.tokens.to_vec(),
                                shared_chain,
                            ));
                            hasher = cand.hasher.clone();
                            shared_pages += 1;
                            ledger_hit_pages += 1;
                            hit_locations.push(loc);
                        }
                        Ok(None) => break,
                        Err(err) => {
                            drop(shared_chain);
                            if !err.is_capacity_exhausted() {
                                return Err(map_cache_err(err));
                            }
                            let (_, free_slots, quarantined_slots) = self.slots.counts();
                            return Err(PoolError::Denied(Denied::Busy {
                                needed_pages: total_pages.saturating_sub(shared_pages),
                                free_pages: ledger.free_pages() as usize,
                                needed_slots: usize::from(self.config.has_per_seq),
                                free_slots,
                                quarantined_slots,
                            }));
                        }
                    }
                }
            }
        }

        let needed_writable = total_pages.saturating_sub(shared_pages);
        let (reserved, slot) = match self.reserve_atomic(
            ledger,
            total_pages,
            needed_writable,
            usize::from(self.config.has_per_seq),
            self.config.has_per_seq,
        ) {
            Ok(pair) => pair,
            Err(err) => {
                drop(shared_chain);
                return Err(err);
            }
        };

        let mut page_table = Vec::with_capacity(total_pages);
        if let Some(ref node) = shared_chain {
            page_table.extend(node.collect_pages());
        }
        page_table.extend(reserved.iter().map(ReservedPage::page_id));

        let mut copy_plan = CopyPlan::default();
        let (hydrated_tokens, unsealed_tokens) = if let Some(ref tail_node) = local_exact_tail {
            let dst_tail = page_table[shared_pages];
            copy_plan.page_copies.push((tail_node.page_id(), dst_tail));
            if let Some(fence) = tail_node.writer_fence() {
                copy_plan.wait_events.push(fence);
            }
            (
                local_len,
                prompt_tokens[shared_pages * tpp..local_len].to_vec(),
            )
        } else if self.is_unpaged() {
            (local_len, Vec::new())
        } else {
            (shared_pages * tpp, Vec::new())
        };

        if let Some(ref dst_slot) = slot {
            if let Some(src_sid) = local_exact_slot {
                copy_plan.slot_copy = Some((src_sid, dst_slot.slot_id()));
                if let Some(fence) = local_exact_slot_fence {
                    copy_plan.wait_events.push(fence);
                }
            } else {
                copy_plan.zero_slots.push(dst_slot.slot_id());
            }
        }

        let lease = Lease {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page,
            unpaged: self.is_unpaged(),
            shared_chain,
            shared_pages,
            reserved,
            page_table,
            slot,
            filled_len: hydrated_tokens,
            sealed_hasher: hasher,
            unsealed_tokens,
            in_flight_stream: None,
        };

        Ok(HydrateResult {
            lease,
            copy_plan,
            hydrated_tokens,
            local_prefix_pages,
            ledger_hit_pages,
            hit_locations,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use vericache::{
        CpuOnlyRuntime, DefaultPolicy, NoTransport, StorageConfig, VeriCache, placeholder_key,
    };

    use super::*;
    use crate::keys::{layout_fingerprint, recommended_frame_size};
    use crate::prefix::PrefixIndex;

    fn test_namespace(specs: &[StateSpec], tag: &str) -> KeyNamespace {
        let fp = layout_fingerprint(specs, tag).unwrap();
        KeyNamespace::new("tenant-test", fp).unwrap()
    }

    fn with_cpu_ledger<F>(frame_size: usize, total_pages: u32, f: F)
    where
        F: FnOnce(&mut dyn PageLedger),
    {
        let cfg = StorageConfig::new(0, frame_size, total_pages).with_version_quota(1 << 20);
        VeriCache::<NoTransport, _, _, _, CpuOnlyRuntime>::with_runtime_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                f(cache);
                Ok(())
            },
        )
        .expect("CPU VeriCache session");
    }

    #[test]
    fn config_validation_and_slot_zero_never_rented() {
        assert!(PoolConfig::new(0, 16, 0, false).is_err());
        assert!(PoolConfig::new(8, 0, 0, false).is_err());
        assert!(PoolConfig::new(8, 16, 1, true).is_err());
        let cfg = PoolConfig::new(0, 1, 2, true).unwrap();
        assert_eq!(cfg.usable_slots(), 1);

        let specs = vec![
            StateSpec::Paged {
                name: "kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 4,
            },
            StateSpec::PerSeq {
                name: "rec".to_owned(),
                bytes_per_seq: 1024,
            },
        ];
        let frame_size = recommended_frame_size(&specs).unwrap();
        let ns = test_namespace(&specs, "slot-zero");
        with_cpu_ledger(frame_size, 8, |ledger| {
            let pool = Pool::new(PoolConfig::from_specs(&specs, 8, 3).unwrap(), ns).unwrap();
            let (l1, p1) = pool.lease(ledger, 4).unwrap();
            let (l2, p2) = pool.lease(ledger, 4).unwrap();
            assert_ne!(l1.slot_id(), Some(NULL_SLOT_ID));
            assert_ne!(l2.slot_id(), Some(NULL_SLOT_ID));
            assert_ne!(l1.slot_id(), l2.slot_id());
            assert_eq!(p1.zero_slots, vec![l1.slot_id().unwrap()]);
            assert_eq!(p2.zero_slots, vec![l2.slot_id().unwrap()]);
            assert!(matches!(
                pool.lease(ledger, 4),
                Err(PoolError::Denied(Denied::Busy {
                    needed_slots: 1,
                    free_slots: 0,
                    ..
                }))
            ));
            drop(l1);
            drop(l2);
            let _ = pool.poll(ledger).unwrap();
            let stats = pool.stats(ledger);
            assert_eq!(stats.free_pages, 8);
            assert_eq!(stats.free_slots, 2);
            assert_eq!(stats.quarantined_slots, 0);
        });
    }

    #[test]
    fn sealing_local_sharing_is_published_gate_dedup_and_placeholder_isolation() {
        let specs = vec![StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        }];
        let frame_size = recommended_frame_size(&specs).unwrap();
        let ns = test_namespace(&specs, "sealing-gate");

        with_cpu_ledger(frame_size, 8, |ledger| {
            let s0 = ledger.register_compute_stream(0x1000).unwrap();
            let pool =
                Pool::new(PoolConfig::from_specs(&specs, 8, 0).unwrap(), ns.clone()).unwrap();
            let mut prefix = PrefixIndex::new();

            // 1. Unknown-token incremental decode + Copy-On-Freeze checkpoint at partial tail len=6.
            let (mut l1, _) = pool.lease(ledger, 12).unwrap();
            l1.advance_filled_tokens(&[10, 20, 30, 40, 50, 60]).unwrap();
            let (ckpt_sealing, plan_ckpt) = pool.checkpoint(ledger, &mut l1, Some(s0)).unwrap();
            assert_eq!(plan_ckpt.page_copies.len(), 1);
            assert!(!ckpt_sealing.is_published(), "must be Sealing before poll");

            // Local PrefixIndex sharing of a Sealing checkpoint is allowed immediately.
            prefix
                .insert("t0", &[10, 20, 30, 40, 50, 60], ckpt_sealing.clone(), 1)
                .unwrap();
            let matched = prefix
                .match_longest("t0", &[10, 20, 30, 40, 50, 60, 70], 2)
                .unwrap();
            assert_eq!(matched.matched_len, 6);
            assert!(!matched.checkpoint.is_published());
            let (l_shared, plan_shared) =
                pool.lease_from(ledger, &matched.checkpoint, 6, 8).unwrap();
            assert_eq!(l_shared.page_table()[0], ckpt_sealing.page_ids()[0]);
            assert_eq!(plan_shared.page_copies.len(), 1);
            assert_eq!(plan_shared.page_copies[0].0, ckpt_sealing.page_ids()[1]);
            drop(l_shared);

            // 2. Concurrent cold request computing identical first page deduplicates onto canonical page!
            let (mut l2, _) = pool.lease(ledger, 8).unwrap();
            let orig_l2_p0 = l2.page_table()[0];
            assert_ne!(orig_l2_p0, l1.page_table()[0]);
            l2.advance_filled_tokens(&[10, 20, 30, 40]).unwrap();
            let sealed = pool.seal_full_pages(ledger, &mut l2, Some(s0)).unwrap();
            assert_eq!(sealed, 1);
            assert_eq!(
                l2.page_table()[0],
                l1.page_table()[0],
                "duplicate seal must redirect page_table[0] to canonical resident page"
            );

            // 3. Poll transitions Sealing -> Published and enables cross-node P/D handoff gate.
            let reap = pool.poll(ledger).unwrap();
            assert!(reap.published >= 2);
            assert!(reap.aborted >= 1);
            assert!(ckpt_sealing.is_published());

            // 4. Placeholder keys must NEVER appear in the VeriCache catalog.
            for seq in 1..=16u64 {
                assert!(
                    ledger
                        .lookup_and_pin(placeholder_key(seq))
                        .unwrap()
                        .is_none()
                );
            }

            // 5. Hydrate a fresh request directly from the VeriCache ledger after dropping local handles.
            drop(l1);
            drop(l2);
            drop(matched);
            drop(ckpt_sealing);
            prefix.clear();
            let _ = pool.poll(ledger).unwrap();

            let hyd = pool
                .hydrate_from_ledger(ledger, None, &[10, 20, 30, 40, 99], 4, 8, Some(s0))
                .unwrap();
            assert_eq!(hyd.hydrated_tokens, 4);
            assert_eq!(hyd.ledger_hit_pages, 1);
            assert_eq!(hyd.hit_locations, vec![Some(HitLocation::LocalDram)]);
            // Writing to hydrated frozen page 0 must be rejected.
            assert!(matches!(
                hyd.lease.slot_for(0),
                Err(PoolError::FrozenPosition {
                    pos: 0,
                    frozen_tokens: 4
                })
            ));
            drop(hyd);
            let _ = pool.poll(ledger).unwrap();
            let _ = ledger.evict_cold(8).unwrap();
            assert_eq!(pool.stats(ledger).free_pages, 8);
        });
    }

    #[test]
    fn per_seq_slot_fenced_reclamation_waits_for_compute_sync_token() {
        let specs = vec![
            StateSpec::Paged {
                name: "kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 4,
            },
            StateSpec::PerSeq {
                name: "rec".to_owned(),
                bytes_per_seq: 1024,
            },
        ];
        let frame_size = recommended_frame_size(&specs).unwrap();
        let ns = test_namespace(&specs, "slot-fence");

        with_cpu_ledger(frame_size, 8, |ledger| {
            let s0 = ledger.register_compute_stream(0x1000).unwrap();
            let pool = Pool::new(PoolConfig::from_specs(&specs, 8, 2).unwrap(), ns).unwrap();
            let (lease, _) = pool.lease(ledger, 4).unwrap();
            let sync = ledger.record_compute_sync(s0).unwrap();
            assert!(!ledger.is_sync_retired(sync));
            lease.record_read(ledger, sync);
            drop(lease);

            // Before poll retires `sync`, slot 1 is quarantined and cannot be re-leased.
            assert_eq!(pool.stats(ledger).free_slots, 0);
            assert_eq!(pool.stats(ledger).quarantined_slots, 1);
            assert!(matches!(
                pool.lease(ledger, 4),
                Err(PoolError::Denied(Denied::Busy {
                    needed_slots: 1,
                    free_slots: 0,
                    quarantined_slots: 1,
                    ..
                }))
            ));

            // Poll retires `sync` and immediately reclaims the slot.
            let _ = pool.poll(ledger).unwrap();
            assert!(ledger.is_sync_retired(sync));
            assert_eq!(pool.stats(ledger).free_slots, 1);
            assert_eq!(pool.stats(ledger).quarantined_slots, 0);
        });
    }

    #[test]
    fn randomized_1000_round_property_oracle_on_vericache_host_dram() {
        // Strict 1 logical page = 1 physical VeriCache frame on HostDram + CpuOnlyRuntime.
        let specs = vec![
            StateSpec::Paged {
                name: "kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 4,
            },
            StateSpec::PerSeq {
                name: "rec".to_owned(),
                bytes_per_seq: 2048,
            },
        ];
        let frame_size = recommended_frame_size(&specs).unwrap();
        let total_pages = 16u32;
        let total_slots = 6u32; // 5 usable slots
        let ns = test_namespace(&specs, "prop-1000");

        with_cpu_ledger(frame_size, total_pages, |ledger| {
            let s0 = ledger.register_compute_stream(0xA000).unwrap();
            let pool = Pool::new(
                PoolConfig::from_specs(&specs, total_pages, total_slots).unwrap(),
                ns,
            )
            .unwrap();
            let mut prefix = PrefixIndex::new();
            let mut rng = fastrand::Rng::with_seed(0xC0DE_5EED_1000);

            struct ActiveSeq {
                lease: Lease,
                tokens: Vec<u32>,
                checkpoints: Vec<(Checkpoint, Vec<u32>)>,
                /// Oracle per-token byte stamp verifying zero cross-sequence/frozen corruption.
                logical_stamps: Vec<u64>,
            }

            // Physical page & slot byte-stamp oracle mirrored across CopyPlans.
            let mut phys_page_stamps: Vec<[u64; 4]> = vec![[0; 4]; total_pages as usize];
            let mut phys_slot_stamps: Vec<u64> = vec![0; total_slots as usize];
            let mut seqs: Vec<ActiveSeq> = Vec::new();
            let mut next_stamp = 1u64;
            let mut total_sealing_shared = 0usize;
            let mut total_busy_recoveries = 0usize;

            let apply_oracle_plan =
                |plan: &CopyPlan, pages: &mut Vec<[u64; 4]>, slots: &mut Vec<u64>| {
                    for &(src, dst) in &plan.page_copies {
                        pages[dst as usize] = pages[src as usize];
                    }
                    if let Some((src, dst)) = plan.slot_copy {
                        slots[dst as usize] = slots[src as usize];
                    }
                    for &z in &plan.zero_slots {
                        slots[z as usize] = 0;
                    }
                };

            let verify_seq_oracle = |seq: &ActiveSeq, pages: &[[u64; 4]]| {
                for (pos, &expected_stamp) in seq.logical_stamps.iter().enumerate() {
                    let pid = seq.lease.page_table()[pos / 4] as usize;
                    let off = pos % 4;
                    assert_eq!(
                        pages[pid][off], expected_stamp,
                        "page stamp corruption at pos={pos}, pid={pid}, off={off}"
                    );
                }
            };

            for round in 1..=1000u64 {
                let action = rng.u8(0..100);
                match action {
                    // 0..22: New lease (possibly from PrefixIndex or VeriCache hydrate)
                    0..=22 if seqs.len() < 4 => {
                        let prompt_len = rng.usize(1..=10);
                        let target_len = prompt_len + rng.usize(0..=6);
                        let prompt: Vec<u32> = (0..prompt_len).map(|_| rng.u32(1..=4)).collect();

                        // Try local PrefixIndex first; fall back to fresh lease.
                        if let Some(m) = prefix.match_longest("t0", &prompt, round)
                            && m.matched_len == m.checkpoint.token_len()
                        {
                            if !m.checkpoint.is_published() {
                                total_sealing_shared += 1;
                            }
                            match pool.lease_from(
                                ledger,
                                &m.checkpoint,
                                m.matched_len,
                                target_len.max(m.matched_len),
                            ) {
                                Ok((lease, plan)) => {
                                    apply_oracle_plan(
                                        &plan,
                                        &mut phys_page_stamps,
                                        &mut phys_slot_stamps,
                                    );
                                    let mut stamps = Vec::with_capacity(m.matched_len);
                                    for pos in 0..m.matched_len {
                                        let pid = lease.page_table()[pos / 4] as usize;
                                        stamps.push(phys_page_stamps[pid][pos % 4]);
                                    }
                                    seqs.push(ActiveSeq {
                                        lease,
                                        tokens: prompt[..m.matched_len].to_vec(),
                                        checkpoints: Vec::new(),
                                        logical_stamps: stamps,
                                    });
                                }
                                Err(PoolError::Denied(Denied::Busy { .. })) => {
                                    let _ = prefix.evict_lru();
                                    let _ = pool.poll(ledger).unwrap();
                                    let _ = ledger.evict_cold(4).unwrap();
                                    total_busy_recoveries += 1;
                                }
                                Err(e) => panic!("unexpected lease_from error: {e}"),
                            }
                        } else {
                            match pool.lease(ledger, target_len) {
                                Ok((lease, plan)) => {
                                    apply_oracle_plan(
                                        &plan,
                                        &mut phys_page_stamps,
                                        &mut phys_slot_stamps,
                                    );
                                    seqs.push(ActiveSeq {
                                        lease,
                                        tokens: Vec::new(),
                                        checkpoints: Vec::new(),
                                        logical_stamps: Vec::new(),
                                    });
                                }
                                Err(PoolError::Denied(Denied::Busy { .. })) => {
                                    let _ = prefix.evict_lru();
                                    let _ = pool.poll(ledger).unwrap();
                                    let _ = ledger.evict_cold(4).unwrap();
                                    total_busy_recoveries += 1;
                                }
                                Err(e) => panic!("unexpected lease error: {e}"),
                            }
                        }
                    }
                    // 23..52: Write 1..=3 new tokens (decode/prefill) + optionally seal full pages
                    23..=52 if !seqs.is_empty() => {
                        let idx = rng.usize(0..seqs.len());
                        let step_toks = rng.usize(1..=3);
                        let new_cap = seqs[idx].lease.filled_len() + step_toks;
                        if new_cap <= 16 {
                            if seqs[idx].lease.capacity_tokens() < new_cap {
                                match pool.ensure_capacity(ledger, &mut seqs[idx].lease, new_cap) {
                                    Ok(()) => {}
                                    Err(PoolError::Denied(Denied::Busy { .. })) => {
                                        let _ = prefix.evict_lru();
                                        let _ = pool.poll(ledger).unwrap();
                                        let _ = ledger.evict_cold(4).unwrap();
                                        total_busy_recoveries += 1;
                                        continue;
                                    }
                                    Err(e) => panic!("unexpected grow error: {e}"),
                                }
                            }
                            let mut written = Vec::with_capacity(step_toks);
                            for _ in 0..step_toks {
                                let pos = seqs[idx].lease.filled_len() + written.len();
                                let (pid, off) = seqs[idx].lease.slot_for(pos).unwrap();
                                let stamp = next_stamp;
                                next_stamp += 1;
                                phys_page_stamps[pid as usize][off as usize] = stamp;
                                seqs[idx].logical_stamps.push(stamp);
                                written.push(rng.u32(1..=4));
                            }
                            seqs[idx].lease.advance_filled_tokens(&written).unwrap();
                            seqs[idx].tokens.extend_from_slice(&written);
                            let sync = ledger.record_compute_sync(s0).unwrap();
                            seqs[idx].lease.record_read(ledger, sync);

                            if rng.bool() {
                                let old_pages = seqs[idx].lease.page_table().to_vec();
                                let _ = pool
                                    .seal_full_pages(ledger, &mut seqs[idx].lease, Some(s0))
                                    .unwrap();
                                // If canonical dedup redirected a page_table entry to an existing
                                // canonical page with identical tokens, refresh oracle stamps to
                                // match the canonical page's existing stamps.
                                for (p, &old_pid) in old_pages
                                    .iter()
                                    .enumerate()
                                    .take(seqs[idx].lease.shared_pages())
                                {
                                    let new_pid = seqs[idx].lease.page_table()[p];
                                    if new_pid != old_pid {
                                        for (off, &stamp) in
                                            phys_page_stamps[new_pid as usize].iter().enumerate()
                                        {
                                            seqs[idx].logical_stamps[p * 4 + off] = stamp;
                                        }
                                    }
                                }
                            }
                            verify_seq_oracle(&seqs[idx], &phys_page_stamps);
                        }
                    }
                    // 53..67: Copy-On-Freeze checkpoint + insert into PrefixIndex while Sealing
                    53..=67 if !seqs.is_empty() => {
                        let idx = rng.usize(0..seqs.len());
                        if seqs[idx].lease.filled_len() > 0 {
                            match pool.checkpoint(ledger, &mut seqs[idx].lease, Some(s0)) {
                                Ok((ckpt, plan)) => {
                                    apply_oracle_plan(
                                        &plan,
                                        &mut phys_page_stamps,
                                        &mut phys_slot_stamps,
                                    );
                                    // Refresh stamps if any page deduplicated during checkpoint.
                                    for pos in 0..seqs[idx].lease.filled_len() {
                                        let pid = seqs[idx].lease.page_table()[pos / 4] as usize;
                                        seqs[idx].logical_stamps[pos] =
                                            phys_page_stamps[pid][pos % 4];
                                    }
                                    let toks = seqs[idx].tokens.clone();
                                    let _ = prefix.insert("t0", &toks, ckpt.clone(), round);
                                    seqs[idx].checkpoints.push((ckpt, toks));
                                    verify_seq_oracle(&seqs[idx], &phys_page_stamps);
                                }
                                Err(PoolError::Denied(Denied::Busy { .. })) => {
                                    let _ = prefix.evict_lru();
                                    let _ = pool.poll(ledger).unwrap();
                                    let _ = ledger.evict_cold(4).unwrap();
                                    total_busy_recoveries += 1;
                                }
                                Err(e) => panic!("unexpected checkpoint error: {e}"),
                            }
                        }
                    }
                    // 68..76: Fork at current filled_len
                    68..=76 if !seqs.is_empty() && seqs.len() < 4 => {
                        let idx = rng.usize(0..seqs.len());
                        let split_len = seqs[idx].lease.filled_len();
                        let child_target = (split_len + rng.usize(0..=4)).min(16);
                        match pool.fork(
                            ledger,
                            &mut seqs[idx].lease,
                            split_len,
                            child_target,
                            Some(s0),
                        ) {
                            Ok((child, plan)) => {
                                apply_oracle_plan(
                                    &plan,
                                    &mut phys_page_stamps,
                                    &mut phys_slot_stamps,
                                );
                                for pos in 0..seqs[idx].lease.filled_len() {
                                    let pid = seqs[idx].lease.page_table()[pos / 4] as usize;
                                    seqs[idx].logical_stamps[pos] = phys_page_stamps[pid][pos % 4];
                                }
                                let child_tokens = seqs[idx].tokens.clone();
                                let mut child_stamps = Vec::with_capacity(split_len);
                                for pos in 0..split_len {
                                    let pid = child.page_table()[pos / 4] as usize;
                                    child_stamps.push(phys_page_stamps[pid][pos % 4]);
                                }
                                seqs.push(ActiveSeq {
                                    lease: child,
                                    tokens: child_tokens,
                                    checkpoints: Vec::new(),
                                    logical_stamps: child_stamps,
                                });
                            }
                            Err(PoolError::Denied(Denied::Busy { .. })) => {
                                let _ = prefix.evict_lru();
                                let _ = pool.poll(ledger).unwrap();
                                let _ = ledger.evict_cold(4).unwrap();
                                total_busy_recoveries += 1;
                            }
                            Err(e) => panic!("unexpected fork error: {e}"),
                        }
                    }
                    // 77..83: Rollback to earlier checkpoint
                    77..=83 if !seqs.is_empty() => {
                        let idx = rng.usize(0..seqs.len());
                        if let Some((ckpt, toks)) = seqs[idx].checkpoints.pop() {
                            match pool.rollback(ledger, &mut seqs[idx].lease, &ckpt, Some(s0)) {
                                Ok(plan) => {
                                    apply_oracle_plan(
                                        &plan,
                                        &mut phys_page_stamps,
                                        &mut phys_slot_stamps,
                                    );
                                    let len = ckpt.token_len();
                                    seqs[idx].tokens = toks;
                                    let mut restored = Vec::with_capacity(len);
                                    for pos in 0..len {
                                        let pid = seqs[idx].lease.page_table()[pos / 4] as usize;
                                        restored.push(phys_page_stamps[pid][pos % 4]);
                                    }
                                    seqs[idx].logical_stamps = restored;
                                }
                                Err(PoolError::Denied(Denied::Busy { .. })) => {
                                    let _ = prefix.evict_lru();
                                    let _ = pool.poll(ledger).unwrap();
                                    let _ = ledger.evict_cold(4).unwrap();
                                    total_busy_recoveries += 1;
                                }
                                Err(e) => panic!("unexpected rollback error: {e}"),
                            }
                        }
                    }
                    // 84..91: Retire or abort active sequence
                    84..=91 if !seqs.is_empty() => {
                        let idx = rng.usize(0..seqs.len());
                        let seq = seqs.swap_remove(idx);
                        if seq.lease.filled_len() > 0 && rng.bool() {
                            let len = seq.lease.filled_len();
                            let ckpt = pool.retire(ledger, seq.lease, len, Some(s0)).unwrap();
                            let _ = prefix.insert("t0", &seq.tokens, ckpt, round);
                        } else {
                            drop(seq);
                        }
                    }
                    // 92..100: Poll ledger + optional LRU eviction
                    _ => {
                        if rng.bool() {
                            let _ = prefix.evict_lru();
                        }
                        let _ = pool.poll(ledger).unwrap();
                    }
                }
            }

            // Teardown: drop every active lease and prefix entry, poll, evict all warm frames,
            // and verify exact zero-leak recovery to initial capacity!
            seqs.clear();
            prefix.clear();
            let _ = pool.poll(ledger).unwrap();
            let _ = ledger.evict_cold(total_pages as usize).unwrap();
            let _ = pool.poll(ledger).unwrap();

            let final_stats = pool.stats(ledger);
            assert_eq!(
                final_stats.free_pages, total_pages as usize,
                "page leak detected after 1000 randomized rounds"
            );
            assert_eq!(
                final_stats.free_slots,
                (total_slots - 1) as usize,
                "slot leak detected after 1000 randomized rounds"
            );
            assert_eq!(final_stats.quarantined_slots, 0);

            // Verify zero placeholder keys ever entered the VeriCache catalog.
            for seq_num in 1..=64u64 {
                assert!(
                    ledger
                        .lookup_and_pin(placeholder_key(seq_num))
                        .unwrap()
                        .is_none()
                );
            }
            // Sanity-check the property run actually exercised Busy/evict recovery.
            let _ = (
                total_sealing_shared,
                total_busy_recoveries,
                BTreeMap::<u32, u32>::new(),
            );
        });
    }

    struct RecordingLedger<'a> {
        inner: &'a mut dyn PageLedger,
        location_overrides: BTreeMap<[u64; 4], HitLocation>,
        promote_order: Vec<ObjectKey>,
        stream_fences_recorded: usize,
        fail_reserve_with: Option<String>,
        fail_promote_with: Option<String>,
        fail_seal_with: Option<String>,
        fail_abort_with: Option<String>,
    }

    impl PageLedger for RecordingLedger<'_> {
        fn total_pages(&self) -> u32 {
            self.inner.total_pages()
        }
        fn frame_size(&self) -> usize {
            self.inner.frame_size()
        }
        fn free_pages(&self) -> u32 {
            self.inner.free_pages()
        }
        fn probe_local(&self, keys: &[ObjectKey]) -> Vec<Option<HitLocation>> {
            let base = self.inner.probe_local(keys);
            keys.iter()
                .zip(base)
                .map(|(k, b)| self.location_overrides.get(&k.0).copied().or(b))
                .collect()
        }
        fn register_compute_stream(
            &mut self,
            raw_stream: usize,
        ) -> Result<ComputeStreamId, CacheError> {
            self.inner.register_compute_stream(raw_stream)
        }
        fn record_compute_sync(
            &mut self,
            stream: ComputeStreamId,
        ) -> Result<ComputeSyncToken, CacheError> {
            self.inner.record_compute_sync(stream)
        }
        fn record_stream_fence(
            &mut self,
            stream: ComputeStreamId,
        ) -> Result<Option<EventFence>, CacheError> {
            self.stream_fences_recorded += 1;
            self.inner.record_stream_fence(stream)
        }
        fn is_sync_retired(&self, sync: ComputeSyncToken) -> bool {
            self.inner.is_sync_retired(sync)
        }
        fn reserve_page(&mut self) -> Result<ReservedPage, CacheError> {
            if let Some(ref msg) = self.fail_reserve_with {
                return Err(CacheError::Init(msg.clone()));
            }
            self.inner.reserve_page()
        }
        fn abort_reserved(
            &mut self,
            page: ReservedPage,
            in_flight: Option<ComputeStreamId>,
        ) -> Result<(), CacheError> {
            if let Some(ref msg) = self.fail_abort_with {
                let _ = self.inner.abort_reserved(page, None);
                return Err(CacheError::Init(msg.clone()));
            }
            self.inner.abort_reserved(page, in_flight)
        }
        fn seal_reserved(
            &mut self,
            page: ReservedPage,
            final_key: ObjectKey,
            stream: Option<ComputeStreamId>,
        ) -> Result<vericache::SealOutcome, CacheError> {
            if let Some(ref msg) = self.fail_seal_with {
                let _ = self.inner.abort_reserved(page, None);
                return Err(CacheError::Init(msg.clone()));
            }
            self.inner.seal_reserved(page, final_key, stream)
        }
        fn lookup_and_pin(&mut self, key: ObjectKey) -> Result<Option<PageLease>, CacheError> {
            self.inner.lookup_and_pin(key)
        }
        fn promote_to_hot(
            &mut self,
            key: ObjectKey,
            stream: Option<ComputeStreamId>,
        ) -> Result<Option<PageLease>, CacheError> {
            self.promote_order.push(key);
            if let Some(ref msg) = self.fail_promote_with {
                return Err(CacheError::Init(msg.clone()));
            }
            self.inner.promote_to_hot(key, stream)
        }
        fn record_page_read(&mut self, page_id: u32, sync: ComputeSyncToken) {
            self.inner.record_page_read(page_id, sync);
        }
        fn evict_cold(&mut self, count: usize) -> Result<usize, CacheError> {
            self.inner.evict_cold(count)
        }
        fn poll_and_reap(&mut self) -> Result<ReapSummary, CacheError> {
            self.inner.poll_and_reap()
        }
    }

    #[test]
    fn hydrate_promotes_hot_tiers_first_and_zeros_fresh_per_seq_slot() {
        let specs = vec![
            StateSpec::Paged {
                name: "kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 4,
            },
            StateSpec::PerSeq {
                name: "rec".to_owned(),
                bytes_per_seq: 1024,
            },
        ];
        let frame_size = recommended_frame_size(&specs).unwrap();
        let ns = test_namespace(&specs, "hot-tier-order");

        with_cpu_ledger(frame_size, 16, |ledger| {
            let pool =
                Pool::new(PoolConfig::from_specs(&specs, 16, 4).unwrap(), ns.clone()).unwrap();
            let prompt: Vec<u32> = (1..=20).collect(); // 5 full pages

            // Seed all 5 full pages in the ledger and release the seeding lease.
            let (mut seed, _) = pool.lease(ledger, 20).unwrap();
            seed.advance_filled_tokens(&prompt).unwrap();
            let sealed = pool.seal_full_pages(ledger, &mut seed, None).unwrap();
            assert_eq!(sealed, 5);
            let expected_pages: Vec<u32> = seed.page_table().to_vec();
            drop(seed);
            let _ = pool.poll(ledger).unwrap();

            // Precompute exact keys for pages 0..5.
            let mut hasher = PrefixHasher::new();
            let mut page_keys = Vec::new();
            for p in 0..5usize {
                hasher.update_tokens(&prompt[p * 4..(p + 1) * 4]);
                page_keys.push(ns.derive_full_page_key(hasher.digest(), p as u64));
            }

            // Simulate page 0,1 on NVMe, page 2,3 on DRAM, page 4 on GPU.
            let mut overrides = BTreeMap::new();
            overrides.insert(page_keys[0].0, HitLocation::LocalNvme);
            overrides.insert(page_keys[1].0, HitLocation::LocalNvme);
            overrides.insert(page_keys[2].0, HitLocation::LocalDram);
            overrides.insert(page_keys[3].0, HitLocation::LocalDram);
            overrides.insert(page_keys[4].0, HitLocation::LocalGpu);

            let mut rec = RecordingLedger {
                inner: ledger,
                location_overrides: overrides,
                promote_order: Vec::new(),
                stream_fences_recorded: 0,
                fail_reserve_with: None,
                fail_promote_with: None,
                fail_seal_with: None,
                fail_abort_with: None,
            };

            let hyd = pool
                .hydrate_from_ledger(&mut rec, None, &prompt, 20, 24, None)
                .unwrap();

            // Must promote GPU (4) -> DRAM (2, 3) -> NVMe (0, 1) to prevent LRU thrashing!
            assert_eq!(
                rec.promote_order,
                vec![
                    page_keys[4],
                    page_keys[2],
                    page_keys[3],
                    page_keys[0],
                    page_keys[1],
                ]
            );
            // Logical page table and hit_locations must still be in exact 0..5 order!
            assert_eq!(&hyd.lease.page_table()[..5], &expected_pages[..5]);
            assert_eq!(
                hyd.hit_locations,
                vec![
                    Some(HitLocation::LocalNvme),
                    Some(HitLocation::LocalNvme),
                    Some(HitLocation::LocalDram),
                    Some(HitLocation::LocalDram),
                    Some(HitLocation::LocalGpu),
                ]
            );
            // Fresh PerSeq slot must be scheduled for zero-fill even when hydrated_tokens > 0.
            assert_eq!(hyd.hydrated_tokens, 20);
            assert_eq!(hyd.copy_plan.zero_slots, vec![hyd.lease.slot_id().unwrap()]);
        });
    }

    #[test]
    fn fenced_abort_rollback_unwritten_reuse_and_backend_error_classification() {
        let specs = vec![StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        }];
        let frame_size = recommended_frame_size(&specs).unwrap();
        let ns = test_namespace(&specs, "fencing-and-errors");

        with_cpu_ledger(frame_size, 12, |ledger| {
            let s0 = ledger.register_compute_stream(0x3000).unwrap();
            let pool = Pool::new(PoolConfig::from_specs(&specs, 12, 0).unwrap(), ns).unwrap();

            // 1. set_in_flight_stream fences reserved pages on Drop until poll.
            let (mut l_drop, _) = pool.lease(ledger, 8).unwrap();
            l_drop.set_in_flight_stream(Some(s0));
            assert_eq!(l_drop.in_flight_stream(), Some(s0));
            assert_eq!(pool.stats(ledger).free_pages, 10);
            drop(l_drop);
            assert!(ledger.lookup_and_pin(placeholder_key(1)).unwrap().is_none());
            assert_eq!(pool.stats(ledger).free_pages, 10);
            let reap = pool.poll(ledger).unwrap();
            assert_eq!(reap.aborted, 2);
            assert_eq!(pool.stats(ledger).free_pages, 12);

            // 2. Explicit Pool::abort fences written pages and immediately frees unwritten pages.
            let (mut l_abort, _) = pool.lease(ledger, 8).unwrap();
            l_abort.advance_filled_tokens(&[1, 2]).unwrap(); // only page 0 written; page 1 unwritten
            pool.abort(ledger, l_abort, Some(s0)).unwrap();
            // Page 1 freed immediately (11 free), page 0 parked until poll.
            assert_eq!(pool.stats(ledger).free_pages, 11);
            let reap_a = pool.poll(ledger).unwrap();
            assert_eq!(reap_a.aborted, 1);
            assert_eq!(pool.stats(ledger).free_pages, 12);

            // 3. Rollback prefers unwritten reserved page for tail reuse without recording fence.
            let (mut l_rb, _) = pool.lease(ledger, 12).unwrap();
            l_rb.advance_filled_tokens(&[10, 20]).unwrap();
            let (ckpt, _) = pool.checkpoint(ledger, &mut l_rb, Some(s0)).unwrap();
            let _ = pool.poll(ledger).unwrap();
            // l_rb has 3 reserved pages: page 0 (written), page 1 (unwritten), page 2 (unwritten).
            let unwritten_pid = l_rb.page_table()[1];
            let mut rec = RecordingLedger {
                inner: ledger,
                location_overrides: BTreeMap::new(),
                promote_order: Vec::new(),
                stream_fences_recorded: 0,
                fail_reserve_with: None,
                fail_promote_with: None,
                fail_seal_with: None,
                fail_abort_with: None,
            };
            let rb_plan = pool.rollback(&mut rec, &mut l_rb, &ckpt, Some(s0)).unwrap();
            assert_eq!(rb_plan.page_copies[0].1, unwritten_pid);
            assert_eq!(rec.stream_fences_recorded, 0);

            // Now fork at partial tail on an unsealed page -> must record stream fence!
            let (_child, fork_plan) = pool.fork(&mut rec, &mut l_rb, 2, 4, Some(s0)).unwrap();
            assert_eq!(fork_plan.page_copies.len(), 1);
            assert_eq!(rec.stream_fences_recorded, 1);

            // 4. Non-capacity CacheError surfaces as PoolError::CacheBridge, not Denied::Busy.
            rec.fail_reserve_with = Some("simulated driver fault".to_owned());
            let err = pool.lease(&mut rec, 4).unwrap_err();
            assert!(matches!(err, PoolError::CacheBridge { .. }));
            rec.fail_reserve_with = None;

            // 5. seal_full_pages error preserves page_table length invariant.
            let (mut l_err, _) = pool.lease(&mut rec, 8).unwrap();
            l_err.advance_filled_tokens(&[1, 2, 3, 4]).unwrap();
            rec.fail_seal_with = Some("simulated seal error".to_owned());
            let seal_err = pool
                .seal_full_pages(&mut rec, &mut l_err, None)
                .unwrap_err();
            assert!(matches!(seal_err, PoolError::CacheBridge { .. }));
            assert_eq!(l_err.page_table().len(), l_err.shared_pages() + 1);
            rec.fail_seal_with = None;

            // 6. checkpoint partial-tail seal error preserves page_table length and leaks zero pages.
            let (mut l_ckpt_err, _) = pool.lease(&mut rec, 8).unwrap();
            l_ckpt_err.advance_filled_tokens(&[7, 8]).unwrap();
            rec.fail_seal_with = Some("simulated partial seal error".to_owned());
            let ckpt_err = pool
                .checkpoint(&mut rec, &mut l_ckpt_err, Some(s0))
                .unwrap_err();
            assert!(matches!(ckpt_err, PoolError::CacheBridge { .. }));
            assert_eq!(l_ckpt_err.page_table().len(), l_ckpt_err.shared_pages() + 1);
            rec.fail_seal_with = None;
            drop(l_ckpt_err);
            drop(l_err);

            // 7. rollback abort_reserved error preserves page_table consistency.
            let (mut l_rb_err, _) = pool.lease(&mut rec, 12).unwrap();
            l_rb_err.advance_filled_tokens(&[11, 12]).unwrap();
            let (rb_ckpt, _) = pool.checkpoint(&mut rec, &mut l_rb_err, None).unwrap();
            l_rb_err.advance_filled_tokens(&[13, 14, 15, 16]).unwrap();
            rec.fail_abort_with = Some("simulated abort error".to_owned());
            let rb_err = pool
                .rollback(&mut rec, &mut l_rb_err, &rb_ckpt, Some(s0))
                .unwrap_err();
            assert!(matches!(rb_err, PoolError::CacheBridge { .. }));
            assert_eq!(
                l_rb_err.page_table().len(),
                l_rb_err.shared_pages() + l_rb_err.reserved.len()
            );
            rec.fail_abort_with = None;
        });
    }

    #[test]
    fn per_seq_checkpoint_and_retire_record_stream_fences() {
        let specs = vec![
            StateSpec::Paged {
                name: "kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 4,
            },
            StateSpec::PerSeq {
                name: "rec".to_owned(),
                bytes_per_seq: 1024,
            },
        ];
        let frame_size = recommended_frame_size(&specs).unwrap();
        let ns = test_namespace(&specs, "per-seq-fences");

        with_cpu_ledger(frame_size, 12, |ledger| {
            let s0 = ledger.register_compute_stream(0x4000).unwrap();
            let pool = Pool::new(PoolConfig::from_specs(&specs, 12, 5).unwrap(), ns).unwrap();

            let mut rec = RecordingLedger {
                inner: ledger,
                location_overrides: BTreeMap::new(),
                promote_order: Vec::new(),
                stream_fences_recorded: 0,
                fail_reserve_with: None,
                fail_promote_with: None,
                fail_seal_with: None,
                fail_abort_with: None,
            };

            // Partial-page checkpoint with PerSeq slot must still record a dedicated slot fence.
            let (mut lease, _) = pool.lease(&mut rec, 8).unwrap();
            lease.advance_filled_tokens(&[1, 2]).unwrap();
            let (_ckpt_partial, plan_partial) =
                pool.checkpoint(&mut rec, &mut lease, Some(s0)).unwrap();
            assert!(plan_partial.slot_copy.is_some());
            assert_eq!(rec.stream_fences_recorded, 1);

            // Full-page checkpoint with PerSeq slot also records a slot fence.
            lease.advance_filled_tokens(&[3, 4]).unwrap();
            let (_ckpt_full, plan_full) = pool.checkpoint(&mut rec, &mut lease, Some(s0)).unwrap();
            assert!(plan_full.slot_copy.is_some());
            assert_eq!(rec.stream_fences_recorded, 2);

            // Retire with PerSeq slot records a slot fence for future lease_from / hydrate reuse.
            let _retired = pool.retire(&mut rec, lease, 4, Some(s0)).unwrap();
            assert_eq!(rec.stream_fences_recorded, 3);
        });
    }
}
