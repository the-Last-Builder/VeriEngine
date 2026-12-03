//! Pure-CPU active state pool with ownership-enforced page/slot immutability.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::spec::StateSpec;

/// Permanently reserved slot index used by kernels for invalid or padded rows.
///
/// Slot `0` is never leased to any active sequence.
pub const NULL_SLOT_ID: u32 = 0;

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

/// Fixed-capacity configuration for a single-device active state pool.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolConfig {
    /// Total number of physical pages in the pool (`0..total_pages`).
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

/// Snapshot of pool capacity and free counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolStats {
    pub total_pages: usize,
    pub free_pages: usize,
    pub usable_slots: usize,
    pub free_slots: usize,
}

/// Explicit capacity denial reasons returned by allocation primitives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Denied {
    /// Request fits in an empty pool, but currently active leases or cached prefixes occupy
    /// the required capacity. Caller should evict cold prefixes (and re-query prefix hits)
    /// or wait before retrying.
    Busy {
        needed_pages: usize,
        free_pages: usize,
        needed_slots: usize,
        free_slots: usize,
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
            } => write!(
                f,
                "pool busy: needed {needed_pages} pages ({free_pages} free) and {needed_slots} slots ({free_slots} free)"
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

/// Errors surfaced by [`Pool`], [`Lease`], [`crate::PrefixIndex`], and the VeriCache bridge.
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

/// Pure-data device copy and zero-fill plan emitted by pool state transitions.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopyPlan {
    /// Device-to-device full-page copies `(src_page_id, dst_page_id)` (e.g., partial tail pages).
    pub page_copies: Vec<(u32, u32)>,
    /// Device-to-device per-sequence slot copy `(src_slot_id, dst_slot_id)`.
    pub slot_copy: Option<(u32, u32)>,
    /// Freshly allocated per-sequence slot IDs that must be zero-initialized before compute.
    pub zero_slots: Vec<u32>,
}

impl CopyPlan {
    /// Returns `true` when no copies or zero-fills are required.
    pub fn is_empty(&self) -> bool {
        self.page_copies.is_empty() && self.slot_copy.is_none() && self.zero_slots.is_empty()
    }
}

struct FreeListState {
    free_pages: BTreeSet<u32>,
    free_slots: BTreeSet<u32>,
}

struct PoolFreeList {
    total_pages: usize,
    usable_slots: usize,
    state: Mutex<FreeListState>,
}

impl PoolFreeList {
    fn new(config: &PoolConfig) -> Self {
        let free_pages: BTreeSet<u32> = (0..config.total_pages).collect();
        let free_slots: BTreeSet<u32> = if config.has_per_seq {
            (1..config.total_slots).collect()
        } else {
            BTreeSet::new()
        };
        Self {
            total_pages: config.total_pages as usize,
            usable_slots: config.usable_slots() as usize,
            state: Mutex::new(FreeListState {
                free_pages,
                free_slots,
            }),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, FreeListState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Atomically checks total capacity (`ExceedsPool`) and free capacity (`Busy`), then
    /// reserves `needed_pages` and optionally one slot under a single lock acquisition.
    fn reserve(
        self: &Arc<Self>,
        total_sequence_pages: usize,
        needed_pages: usize,
        total_sequence_slots: usize,
        need_slot: bool,
    ) -> Result<(Vec<u32>, Option<OwnedSlot>), Denied> {
        let needed_slots = usize::from(need_slot);
        let required_total_slots = total_sequence_slots.max(needed_slots);
        if total_sequence_pages > self.total_pages
            || needed_pages > self.total_pages
            || required_total_slots > self.usable_slots
        {
            return Err(Denied::ExceedsPool {
                requested_pages: total_sequence_pages.max(needed_pages),
                total_pages: self.total_pages,
                needed_slots: required_total_slots,
                usable_slots: self.usable_slots,
            });
        }

        let mut guard = self.lock_state();
        if guard.free_pages.len() < needed_pages || guard.free_slots.len() < needed_slots {
            return Err(Denied::Busy {
                needed_pages,
                free_pages: guard.free_pages.len(),
                needed_slots,
                free_slots: guard.free_slots.len(),
            });
        }

        let mut pages = Vec::with_capacity(needed_pages);
        for _ in 0..needed_pages {
            if let Some(id) = guard.free_pages.pop_first() {
                pages.push(id);
            }
        }
        let slot = if need_slot {
            guard.free_slots.pop_first().map(|slot_id| OwnedSlot {
                slot_id,
                free_list: Arc::clone(self),
            })
        } else {
            None
        };
        Ok((pages, slot))
    }

    fn release_page(&self, page_id: u32) {
        let mut guard = self.lock_state();
        guard.free_pages.insert(page_id);
    }

    fn release_pages(&self, page_ids: &[u32]) {
        if page_ids.is_empty() {
            return;
        }
        let mut guard = self.lock_state();
        for &id in page_ids {
            guard.free_pages.insert(id);
        }
    }

    fn release_slot(&self, slot_id: u32) {
        if slot_id == NULL_SLOT_ID {
            return;
        }
        let mut guard = self.lock_state();
        guard.free_slots.insert(slot_id);
    }

    fn stats(&self) -> PoolStats {
        let guard = self.lock_state();
        PoolStats {
            total_pages: self.total_pages,
            free_pages: guard.free_pages.len(),
            usable_slots: self.usable_slots,
            free_slots: guard.free_slots.len(),
        }
    }
}

/// An immutable, reference-counted frozen physical page linked to its parent prefix chain.
///
/// Once constructed, `page_id` is permanently read-only until the last [`Arc<FrozenNode>`]
/// drops and returns the page to the pool free list.
pub struct FrozenNode {
    page_id: u32,
    depth: usize,
    parent: Option<Arc<FrozenNode>>,
    free_list: Arc<PoolFreeList>,
    skip_release_on_drop: bool,
}

impl fmt::Debug for FrozenNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FrozenNode")
            .field("page_id", &self.page_id)
            .field("depth", &self.depth)
            .finish()
    }
}

impl FrozenNode {
    fn new(
        page_id: u32,
        parent: Option<Arc<FrozenNode>>,
        free_list: Arc<PoolFreeList>,
    ) -> Arc<Self> {
        let depth = parent.as_ref().map_or(1, |p| p.depth.saturating_add(1));
        Arc::new(Self {
            page_id,
            depth,
            parent,
            free_list,
            skip_release_on_drop: false,
        })
    }

    /// Returns `true` if the chain head is uniquely owned (`Arc::strong_count == 1`).
    fn has_unique_head(node: &Option<Arc<Self>>) -> bool {
        node.as_ref().is_some_and(|arc| Arc::strong_count(arc) == 1)
    }

    /// Reclaims the physical page of a uniquely owned head node without releasing it to the
    /// free list, returning `(page_id, remaining_parent)`.
    fn try_reclaim_head(node: Arc<Self>) -> Result<(u32, Option<Arc<Self>>), Arc<Self>> {
        let mut inner = Arc::try_unwrap(node)?;
        inner.skip_release_on_drop = true;
        let page_id = inner.page_id;
        let parent = inner.parent.take();
        Ok((page_id, parent))
    }

    /// Physical page identifier owned by this frozen node.
    pub fn page_id(&self) -> u32 {
        self.page_id
    }

    /// Total number of pages in the chain from root through this node (1-based).
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Parent frozen node in the prefix chain, if any.
    pub fn parent(&self) -> Option<&Arc<FrozenNode>> {
        self.parent.as_ref()
    }

    /// Collects all physical page IDs from root to this node.
    pub fn collect_pages(&self) -> Vec<u32> {
        let mut pages = Vec::with_capacity(self.depth);
        pages.push(self.page_id);
        let mut cur = self.parent.as_ref();
        while let Some(node) = cur {
            pages.push(node.page_id);
            cur = node.parent.as_ref();
        }
        pages.reverse();
        pages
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

impl Drop for FrozenNode {
    fn drop(&mut self) {
        if !self.skip_release_on_drop {
            self.free_list.release_page(self.page_id);
        }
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

/// RAII handle owning a physical per-sequence slot (`slot_id >= 1`).
pub struct OwnedSlot {
    slot_id: u32,
    free_list: Arc<PoolFreeList>,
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
}

impl Drop for OwnedSlot {
    fn drop(&mut self) {
        self.free_list.release_slot(self.slot_id);
    }
}

/// Immutable frozen prefix snapshot shareable across concurrent requests and prefix caches.
#[derive(Clone, Debug)]
pub struct Checkpoint {
    pool_id: u64,
    tokens_per_page: u32,
    token_len: usize,
    chain: Option<Arc<FrozenNode>>,
    slot: Option<Arc<OwnedSlot>>,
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

    /// Whether this checkpoint includes a per-sequence recurrent state slot.
    pub fn has_slot(&self) -> bool {
        self.slot.is_some()
    }

    /// Physical slot ID if this checkpoint pins a per-sequence state slot.
    pub fn slot_id(&self) -> Option<u32> {
        self.slot.as_ref().map(|s| s.slot_id())
    }

    /// Tail node of the frozen page chain, if `token_len > 0`.
    pub fn chain(&self) -> Option<&Arc<FrozenNode>> {
        self.chain.as_ref()
    }

    /// Physical page IDs from root through tail page.
    pub fn page_ids(&self) -> Vec<u32> {
        self.chain
            .as_ref()
            .map_or_else(Vec::new, |node| node.collect_pages())
    }
}

/// Exclusive writable handle for an active request's persistent state.
///
/// Pages `all_pages[..shared_pages]` are immutable frozen pages backed by `shared_chain`;
/// pages `all_pages[shared_pages..]` and `slot` are exclusively owned by this `Lease` and
/// automatically returned to the pool on `Drop`.
pub struct Lease {
    pool_id: u64,
    tokens_per_page: u32,
    unpaged: bool,
    free_list: Arc<PoolFreeList>,
    shared_chain: Option<Arc<FrozenNode>>,
    shared_pages: usize,
    all_pages: Vec<u32>,
    slot: Option<OwnedSlot>,
    filled_len: usize,
}

impl fmt::Debug for Lease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lease")
            .field("pool_id", &self.pool_id)
            .field("shared_pages", &self.shared_pages)
            .field("capacity_pages", &self.all_pages.len())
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

    /// Number of frozen read-only prefix pages shared at the front of `page_table()`.
    pub fn shared_pages(&self) -> usize {
        self.shared_pages
    }

    /// Number of tokens covered by immutable frozen prefix pages.
    pub fn frozen_tokens(&self) -> usize {
        self.shared_pages
            .saturating_mul(self.tokens_per_page as usize)
    }

    /// Total physical pages mapped by this lease (shared + writable).
    pub fn capacity_pages(&self) -> usize {
        self.all_pages.len()
    }

    /// Total logical token capacity currently leased (`capacity_pages * tokens_per_page`;
    /// returns `0` for unpaged per-sequence-only pools).
    pub fn capacity_tokens(&self) -> usize {
        self.all_pages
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
        &self.all_pages
    }

    /// Exclusive writable per-sequence slot ID, if this pool tracks per-sequence state.
    pub fn slot_id(&self) -> Option<u32> {
        self.slot.as_ref().map(|s| s.slot_id())
    }

    /// Resolves a writable `(page_id, offset_in_page)` for logical token position `pos`.
    ///
    /// Rejects any write targeting a frozen prefix page (`pos < frozen_tokens()`) or beyond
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
        Ok((self.all_pages[page_idx], offset))
    }

    /// Monotonically advances `filled_len` after tokens up to `new_len` have been written.
    pub fn advance_filled(&mut self, new_len: usize) -> Result<(), PoolError> {
        if new_len < self.filled_len {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "new_len ({new_len}) cannot be less than current filled_len ({})",
                    self.filled_len
                ),
            });
        }
        if !self.unpaged {
            let cap = self.capacity_tokens();
            if new_len > cap {
                return Err(PoolError::OutOfBounds {
                    pos: new_len,
                    capacity_tokens: cap,
                });
            }
        }
        self.filled_len = new_len;
        Ok(())
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if self.shared_pages < self.all_pages.len() {
            self.free_list
                .release_pages(&self.all_pages[self.shared_pages..]);
        }
        // `shared_chain` and `slot` return their own resources when dropped.
    }
}

/// Typestate handle for pages/slots atomically reserved for asynchronous external hydration
/// (for example, `VeriCache` DRAM / NVMe / RDMA backfill).
///
/// Compute paths cannot obtain a writable [`Lease`] until transfer completion is confirmed
/// via [`Hydrating::finish`]. Dropping or cancelling a [`Hydrating`] handle immediately
/// returns all reserved pages and slots to the pool.
pub struct Hydrating {
    pool_id: u64,
    tokens_per_page: u32,
    unpaged: bool,
    free_list: Arc<PoolFreeList>,
    shared_chain: Option<Arc<FrozenNode>>,
    shared_pages: usize,
    all_pages: Vec<u32>,
    hydrate_page_end: usize,
    hydrated_tokens: usize,
    slot: Option<OwnedSlot>,
    needs_external_slot: bool,
}

impl fmt::Debug for Hydrating {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Hydrating")
            .field("pool_id", &self.pool_id)
            .field("shared_pages", &self.shared_pages)
            .field("hydrate_page_end", &self.hydrate_page_end)
            .field("hydrated_tokens", &self.hydrated_tokens)
            .field("capacity_pages", &self.all_pages.len())
            .field("slot_id", &self.slot.as_ref().map(|s| s.slot_id()))
            .finish()
    }
}

impl Hydrating {
    /// Number of full frozen prefix pages already shared locally before [`Self::destination_pages`].
    ///
    /// This equals the starting logical page index of `destination_pages()[0]` when deriving
    /// external `VeriCache` page keys.
    pub fn shared_pages(&self) -> usize {
        self.shared_pages
    }

    /// Physical page IDs that must be populated by the external transfer stream before
    /// calling [`Hydrating::finish`].
    pub fn destination_pages(&self) -> &[u32] {
        &self.all_pages[self.shared_pages..self.hydrate_page_end]
    }

    /// Physical per-sequence slot ID that must be populated by the external transfer stream
    /// before calling [`Hydrating::finish`].
    ///
    /// Returns `None` when the pool has no per-sequence state, when `hydrated_tokens == 0`
    /// (zero-filled locally via [`CopyPlan::zero_slots`]), or when `local_prefix` already
    /// covers `hydrated_tokens` (copied locally via [`CopyPlan::slot_copy`]).
    pub fn destination_slot(&self) -> Option<u32> {
        if self.needs_external_slot {
            self.slot.as_ref().map(|s| s.slot_id())
        } else {
            None
        }
    }

    /// Logical token count that will be populated once hydration completes.
    pub fn hydrated_tokens(&self) -> usize {
        self.hydrated_tokens
    }

    /// Total logical token capacity reserved by this handle.
    pub fn capacity_tokens(&self) -> usize {
        self.all_pages
            .len()
            .saturating_mul(self.tokens_per_page as usize)
    }

    /// Converts the completed transfer reservation into a compute-ready [`Lease`].
    ///
    /// Full hydrated pages are frozen in place into immutable [`FrozenNode`]s so they are
    /// immediately protected against accidental overwrite and ready for zero-copy sharing.
    pub fn finish(mut self) -> Lease {
        let full_hydrated_pages = if self.unpaged {
            0
        } else {
            self.hydrated_tokens / self.tokens_per_page as usize
        };
        let mut chain = self.shared_chain.take();
        for &page_id in &self.all_pages[self.shared_pages..full_hydrated_pages] {
            chain = Some(FrozenNode::new(page_id, chain, Arc::clone(&self.free_list)));
        }
        let all_pages = std::mem::take(&mut self.all_pages);
        let slot = self.slot.take();
        // Prevent `Drop` on `self` from releasing pages transferred to `Lease`.
        self.shared_pages = 0;

        Lease {
            pool_id: self.pool_id,
            tokens_per_page: self.tokens_per_page,
            unpaged: self.unpaged,
            free_list: Arc::clone(&self.free_list),
            shared_chain: chain,
            shared_pages: full_hydrated_pages,
            all_pages,
            slot,
            filled_len: self.hydrated_tokens,
        }
    }

    /// Explicitly cancels an in-flight hydration and returns all reserved resources.
    pub fn cancel(self) {
        drop(self);
    }
}

impl Drop for Hydrating {
    fn drop(&mut self) {
        if self.shared_pages < self.all_pages.len() {
            self.free_list
                .release_pages(&self.all_pages[self.shared_pages..]);
        }
    }
}

/// Pure-CPU host bookkeeping pool owning fixed-capacity page and slot free lists.
pub struct Pool {
    id: u64,
    config: PoolConfig,
    free_list: Arc<PoolFreeList>,
}

impl Pool {
    /// Creates a new active pool with the given fixed-capacity configuration.
    pub fn new(config: PoolConfig) -> Result<Self, PoolError> {
        config.validate()?;
        let free_list = Arc::new(PoolFreeList::new(&config));
        Ok(Self {
            id: NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed),
            config,
            free_list,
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

    /// Returns current capacity and free page/slot counts.
    pub fn stats(&self) -> PoolStats {
        self.free_list.stats()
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

    /// Allocates a fresh writable [`Lease`] with capacity for `initial_tokens` tokens.
    pub fn lease(&self, initial_tokens: usize) -> Result<(Lease, CopyPlan), Denied> {
        let needed_pages = self.pages_for_tokens(initial_tokens);
        let (pages, slot) = self.free_list.reserve(
            needed_pages,
            needed_pages,
            usize::from(self.config.has_per_seq),
            self.config.has_per_seq,
        )?;
        let mut plan = CopyPlan::default();
        if let Some(ref owned) = slot {
            plan.zero_slots.push(owned.slot_id());
        }
        let lease = Lease {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page,
            unpaged: self.is_unpaged(),
            free_list: Arc::clone(&self.free_list),
            shared_chain: None,
            shared_pages: 0,
            all_pages: pages,
            slot,
            filled_len: 0,
        };
        Ok((lease, plan))
    }

    /// Allocates a writable [`Lease`] starting from a frozen [`Checkpoint`] at `prefix_len`,
    /// with total token capacity `target_tokens`.
    ///
    /// Full frozen pages within `prefix_len` are shared zero-copy via [`Arc<FrozenNode>`].
    /// Any partial tail page or per-sequence slot is copied into freshly allocated exclusive
    /// storage via the returned [`CopyPlan`].
    pub fn lease_from(
        &self,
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

        let src_tail = if rem > 0 {
            Some(
                FrozenNode::ancestor_at_depth(&checkpoint.chain, full_pages + 1)
                    .ok_or_else(|| PoolError::InvalidLength {
                        detail: format!(
                            "checkpoint missing partial tail page at index {full_pages}"
                        ),
                    })?
                    .page_id(),
            )
        } else {
            None
        };

        let (writable_pages, slot) = self.free_list.reserve(
            total_pages,
            needed_writable,
            usize::from(self.config.has_per_seq),
            self.config.has_per_seq,
        )?;

        let shared_chain = FrozenNode::ancestor_at_depth(&checkpoint.chain, full_pages);
        let mut all_pages = Vec::with_capacity(total_pages);
        if let Some(ref node) = shared_chain {
            all_pages.extend(node.collect_pages());
        }
        all_pages.extend(writable_pages);

        let mut plan = CopyPlan::default();
        if let Some(src_tail_id) = src_tail {
            let dst_tail = all_pages[full_pages];
            plan.page_copies.push((src_tail_id, dst_tail));
        }

        if let Some(ref dst_slot) = slot {
            if let Some(ref src_slot) = checkpoint.slot {
                plan.slot_copy = Some((src_slot.slot_id(), dst_slot.slot_id()));
            } else {
                plan.zero_slots.push(dst_slot.slot_id());
            }
        }

        let lease = Lease {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page,
            unpaged: self.is_unpaged(),
            free_list: Arc::clone(&self.free_list),
            shared_chain,
            shared_pages: full_pages,
            all_pages,
            slot,
            filled_len: prefix_len,
        };
        Ok((lease, plan))
    }

    /// Atomically extends an existing [`Lease`] so it can hold at least `target_tokens`
    /// total logical tokens without allocating redundant pages when current capacity suffices.
    pub fn ensure_capacity(
        &self,
        lease: &mut Lease,
        target_tokens: usize,
    ) -> Result<(), PoolError> {
        self.check_pool_id(lease.pool_id)?;
        if self.is_unpaged() {
            return Ok(());
        }
        let target_pages = self.pages_for_tokens(target_tokens);
        let needed_pages = target_pages.saturating_sub(lease.all_pages.len());
        if needed_pages == 0 {
            return Ok(());
        }
        let (new_pages, _) = self
            .free_list
            .reserve(target_pages, needed_pages, 0, false)?;
        lease.all_pages.extend(new_pages);
        Ok(())
    }

    /// Atomically ensures an existing [`Lease`] has capacity for `extra_tokens` additional
    /// tokens beyond `lease.filled_len()`, allocating new pages only when existing tail-page
    /// headroom is insufficient.
    pub fn grow(&self, lease: &mut Lease, extra_tokens: usize) -> Result<(), PoolError> {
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
        self.ensure_capacity(lease, target_tokens)
    }

    /// Captures an immutable [`Checkpoint`] at `lease.filled_len()` while keeping `lease`
    /// writable for continued generation.
    ///
    /// Full pages are frozen in place with zero copies. If `filled_len` ends on a partial
    /// page or the pool tracks per-sequence slots, replacement writable storage is reserved
    /// atomically before mutating `lease`.
    pub fn checkpoint(&self, lease: &mut Lease) -> Result<(Checkpoint, CopyPlan), PoolError> {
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
        let total_pages_needed = lease.all_pages.len().saturating_add(needed_pages);
        // Holding both the active lease slot and the frozen checkpoint slot requires 2 slots.
        let total_slots_needed = if need_slot_copy { 2 } else { 0 };
        let (mut fresh_pages, fresh_slot) = self.free_list.reserve(
            total_pages_needed,
            needed_pages,
            total_slots_needed,
            need_slot_copy,
        )?;

        // Freeze newly completed full pages in place on `lease`.
        if full_pages > lease.shared_pages {
            let mut chain = lease.shared_chain.take();
            for &page_id in &lease.all_pages[lease.shared_pages..full_pages] {
                chain = Some(FrozenNode::new(page_id, chain, Arc::clone(&self.free_list)));
            }
            lease.shared_chain = chain;
            lease.shared_pages = full_pages;
        }

        let mut plan = CopyPlan::default();
        let ckpt_chain = if need_partial_copy {
            let frozen_tail_id = lease.all_pages[full_pages];
            let replacement_page_id =
                fresh_pages.pop().ok_or_else(|| PoolError::InvalidLength {
                    detail: "internal reservation mismatch for partial checkpoint page".to_owned(),
                })?;
            lease.all_pages[full_pages] = replacement_page_id;
            plan.page_copies.push((frozen_tail_id, replacement_page_id));
            Some(FrozenNode::new(
                frozen_tail_id,
                lease.shared_chain.clone(),
                Arc::clone(&self.free_list),
            ))
        } else {
            lease.shared_chain.clone()
        };

        let ckpt_slot = if let Some(new_slot) = fresh_slot {
            let old_slot = lease.slot.replace(new_slot);
            if let Some(old) = old_slot {
                if let Some(ref current_new) = lease.slot {
                    plan.slot_copy = Some((old.slot_id(), current_new.slot_id()));
                }
                Some(Arc::new(old))
            } else {
                None
            }
        } else {
            None
        };

        let ckpt = Checkpoint {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page,
            token_len: lease.filled_len,
            chain: ckpt_chain,
            slot: ckpt_slot,
        };
        Ok((ckpt, plan))
    }

    /// Forks a child [`Lease`] from `parent` at `split_len` with capacity `child_target_tokens`.
    ///
    /// Full pages up to `split_len` are frozen in place on `parent` and shared zero-copy
    /// with the child. At most one partial tail page and one per-sequence slot are copied.
    pub fn fork(
        &self,
        parent: &mut Lease,
        split_len: usize,
        child_target_tokens: usize,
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
        // Holding both parent and child simultaneously requires parent's pages plus child's new pages,
        // and 2 per-sequence slots when per-sequence state is enabled.
        let combined_pages = parent.all_pages.len().saturating_add(child_needed_writable);
        let combined_slots = if self.config.has_per_seq { 2 } else { 0 };

        // Atomic capacity check and reservation BEFORE mutating `parent`.
        let (child_writable_pages, child_slot) = self.free_list.reserve(
            combined_pages.max(child_total_pages),
            child_needed_writable,
            combined_slots,
            self.config.has_per_seq,
        )?;

        // Freeze newly completed full pages up to `full_pages` in place on `parent`.
        if full_pages > parent.shared_pages {
            let mut chain = parent.shared_chain.take();
            for &page_id in &parent.all_pages[parent.shared_pages..full_pages] {
                chain = Some(FrozenNode::new(page_id, chain, Arc::clone(&self.free_list)));
            }
            parent.shared_chain = chain;
            parent.shared_pages = full_pages;
        }

        let child_shared_chain = FrozenNode::ancestor_at_depth(&parent.shared_chain, full_pages);
        let mut child_all_pages = Vec::with_capacity(child_total_pages);
        if let Some(ref node) = child_shared_chain {
            child_all_pages.extend(node.collect_pages());
        }
        child_all_pages.extend(child_writable_pages);

        let mut plan = CopyPlan::default();
        if rem > 0 {
            let src_tail = parent.all_pages[full_pages];
            let dst_tail = child_all_pages[full_pages];
            plan.page_copies.push((src_tail, dst_tail));
        }
        if let (Some(src_slot), Some(dst_slot)) = (&parent.slot, &child_slot) {
            plan.slot_copy = Some((src_slot.slot_id(), dst_slot.slot_id()));
        }

        let child = Lease {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page,
            unpaged: self.is_unpaged(),
            free_list: Arc::clone(&self.free_list),
            shared_chain: child_shared_chain,
            shared_pages: full_pages,
            all_pages: child_all_pages,
            slot: child_slot,
            filled_len: split_len,
        };
        Ok((child, plan))
    }

    /// Rolls `lease` back to a previously captured [`Checkpoint`], releasing diverged
    /// private pages beyond `checkpoint.token_len()` while preserving shared ancestor pages
    /// and reusing `lease`'s own writable or uniquely-owned frozen pages whenever possible.
    ///
    /// Call [`Pool::grow`] afterward if additional writable headroom beyond `checkpoint.token_len()`
    /// is needed.
    pub fn rollback(
        &self,
        lease: &mut Lease,
        checkpoint: &Checkpoint,
    ) -> Result<CopyPlan, PoolError> {
        self.check_pool_id(lease.pool_id)?;
        self.check_pool_id(checkpoint.pool_id)?;

        let tpp = self.config.tokens_per_page as usize;
        let (full_pages, rem) = if self.is_unpaged() {
            (0, 0)
        } else {
            (checkpoint.token_len / tpp, checkpoint.token_len % tpp)
        };

        // Validate checkpoint tail page upfront before releasing or mutating any lease resources.
        let src_tail = if rem > 0 {
            Some(
                FrozenNode::ancestor_at_depth(&checkpoint.chain, full_pages + 1)
                    .ok_or_else(|| PoolError::InvalidLength {
                        detail: format!(
                            "checkpoint missing partial tail page at index {full_pages}"
                        ),
                    })?
                    .page_id(),
            )
        } else {
            None
        };

        let existing_private_count = lease.all_pages.len().saturating_sub(lease.shared_pages);
        let need_fresh_tail = rem > 0 && existing_private_count == 0;
        let need_fresh_slot = self.config.has_per_seq && lease.slot.is_none();

        let (mut fresh_pages, fresh_slot, reclaim_unique_frozen_tail) =
            if need_fresh_tail || need_fresh_slot {
                // Holding `&checkpoint` alongside the rolled-back `lease` requires both the
                // checkpoint's frozen partial tail page and the lease's writable copy (2 tail
                // pages), plus 2 slots when both hold per-sequence state.
                let min_combined_pages = full_pages + if rem > 0 { 2 } else { 0 };
                let min_combined_slots = if self.config.has_per_seq {
                    1 + usize::from(checkpoint.slot.is_some())
                } else {
                    0
                };
                match self.free_list.reserve(
                    min_combined_pages,
                    usize::from(need_fresh_tail),
                    min_combined_slots,
                    need_fresh_slot,
                ) {
                    Ok((pages, slot)) => (pages, slot, false),
                    Err(Denied::Busy { .. })
                        if need_fresh_tail
                            && !need_fresh_slot
                            && FrozenNode::has_unique_head(&lease.shared_chain) =>
                    {
                        // The head of `lease.shared_chain` is uniquely owned (disjoint from
                        // `&checkpoint`) and will be reclaimed directly as the writable tail page.
                        (Vec::new(), None, true)
                    }
                    Err(denied) => return Err(PoolError::Denied(denied)),
                }
            } else {
                (Vec::new(), None, false)
            };

        // Reclaim uniquely-owned frozen head if needed before dropping the old shared chain.
        let mut reclaimed_tail: Option<u32> = None;
        if reclaim_unique_frozen_tail && let Some(old_head) = lease.shared_chain.take() {
            match FrozenNode::try_reclaim_head(old_head) {
                Ok((page_id, parent)) => {
                    reclaimed_tail = Some(page_id);
                    drop(parent);
                }
                Err(restored) => {
                    lease.shared_chain = Some(restored);
                    return Err(PoolError::Denied(Denied::Busy {
                        needed_pages: 1,
                        free_pages: self.free_list.stats().free_pages,
                        needed_slots: 0,
                        free_slots: self.free_list.stats().free_slots,
                    }));
                }
            }
        }

        // Determine writable tail page (reusing one of lease's private pages if available).
        let mut reused_tail: Option<u32> = reclaimed_tail;
        let mut pages_to_release: Vec<u32> = Vec::new();
        for &page_id in &lease.all_pages[lease.shared_pages..] {
            if rem > 0 && reused_tail.is_none() {
                reused_tail = Some(page_id);
            } else {
                pages_to_release.push(page_id);
            }
        }
        self.free_list.release_pages(&pages_to_release);

        let new_shared_chain = FrozenNode::ancestor_at_depth(&checkpoint.chain, full_pages);
        let mut new_all_pages = Vec::with_capacity(full_pages + usize::from(rem > 0));
        if let Some(ref node) = new_shared_chain {
            new_all_pages.extend(node.collect_pages());
        }

        let mut plan = CopyPlan::default();
        if let Some(src_tail_id) = src_tail {
            let dst_tail = match reused_tail.or_else(|| fresh_pages.pop()) {
                Some(id) => id,
                None => {
                    return Err(PoolError::InvalidLength {
                        detail: "missing destination page for rollback partial tail".to_owned(),
                    });
                }
            };
            new_all_pages.push(dst_tail);
            plan.page_copies.push((src_tail_id, dst_tail));
        }

        if let Some(new_slot) = fresh_slot {
            lease.slot = Some(new_slot);
        }
        if let Some(ref dst_slot) = lease.slot {
            if let Some(ref src_slot) = checkpoint.slot {
                plan.slot_copy = Some((src_slot.slot_id(), dst_slot.slot_id()));
            } else {
                plan.zero_slots.push(dst_slot.slot_id());
            }
        }

        lease.shared_chain = new_shared_chain;
        lease.shared_pages = full_pages;
        lease.all_pages = new_all_pages;
        lease.filled_len = checkpoint.token_len;
        Ok(plan)
    }

    /// Retires a completed [`Lease`] at `final_len`, converting its used pages and slot
    /// zero-copy into an immutable [`Checkpoint`] and returning unused trailing pages.
    ///
    /// Pure-paged leases may retire at any `final_len <= lease.filled_len()`, including
    /// truncating inside previously frozen pages. Leases carrying per-sequence recurrent
    /// state must retire at exact `final_len == lease.filled_len()`.
    pub fn retire(&self, mut lease: Lease, final_len: usize) -> Result<Checkpoint, PoolError> {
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

        let used_pages = self.pages_for_tokens(final_len);
        let chain = if used_pages <= lease.shared_pages {
            let truncated = FrozenNode::ancestor_at_depth(&lease.shared_chain, used_pages);
            lease.shared_chain = None;
            if lease.shared_pages < lease.all_pages.len() {
                self.free_list
                    .release_pages(&lease.all_pages[lease.shared_pages..]);
            }
            truncated
        } else {
            let mut chain = lease.shared_chain.take();
            for &page_id in &lease.all_pages[lease.shared_pages..used_pages] {
                chain = Some(FrozenNode::new(page_id, chain, Arc::clone(&self.free_list)));
            }
            if used_pages < lease.all_pages.len() {
                self.free_list.release_pages(&lease.all_pages[used_pages..]);
            }
            chain
        };

        let slot = lease.slot.take().map(Arc::new);
        // Prevent `Lease::drop` from releasing pages we just froze or returned.
        lease.all_pages.clear();
        lease.shared_pages = 0;

        Ok(Checkpoint {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page,
            token_len: final_len,
            chain,
            slot,
        })
    }

    /// Atomically reserves pages and slot for asynchronous external hydration (e.g., from
    /// `VeriCache`), optionally extending a local frozen prefix checkpoint at `local_prefix_len`.
    ///
    /// Pass `local_prefix = Some((&matched.checkpoint, matched.matched_len))` when reusing a
    /// [`crate::PrefixMatch`] so only full pages within `local_prefix_len` are shared and
    /// diverged trailing pages in `checkpoint` are never silently reused.
    ///
    /// Returns a [`Hydrating`] handle that must be finalized via [`Hydrating::finish`] once
    /// the transfer stream completes, plus any local [`CopyPlan`] needed (e.g., zeroing a
    /// fresh slot when `hydrated_tokens == 0`, or local tail/slot copy when `local_prefix`
    /// already covers `hydrated_tokens`).
    pub fn begin_hydrate(
        &self,
        local_prefix: Option<(&Checkpoint, usize)>,
        hydrated_tokens: usize,
        target_tokens: usize,
    ) -> Result<(Hydrating, CopyPlan), PoolError> {
        if target_tokens < hydrated_tokens {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "target_tokens ({target_tokens}) must be >= hydrated_tokens ({hydrated_tokens})"
                ),
            });
        }

        let tpp = self.config.tokens_per_page as usize;
        let (shared_chain, shared_pages, local_exact_tail, local_exact_slot) = match local_prefix {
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
                if local_prefix_len > hydrated_tokens {
                    return Err(PoolError::InvalidLength {
                        detail: format!(
                            "local_prefix_len ({local_prefix_len}) exceeds hydrated_tokens ({hydrated_tokens})"
                        ),
                    });
                }
                let exact_match = local_prefix_len == hydrated_tokens;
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
                let tail_src =
                    if exact_match && !self.is_unpaged() && !local_prefix_len.is_multiple_of(tpp) {
                        Some(
                            FrozenNode::ancestor_at_depth(&ckpt.chain, full + 1)
                                .ok_or_else(|| PoolError::InvalidLength {
                                    detail: format!(
                                        "local_prefix missing partial tail page at index {full}"
                                    ),
                                })?
                                .page_id(),
                        )
                    } else {
                        None
                    };
                let slot_src = if exact_match { ckpt.slot_id() } else { None };
                (
                    FrozenNode::ancestor_at_depth(&ckpt.chain, full),
                    full,
                    tail_src,
                    slot_src,
                )
            }
            None => (None, 0, None, None),
        };

        let local_covers_all = local_prefix.is_some_and(|(_, len)| len == hydrated_tokens);
        let hydrate_page_end = if local_covers_all {
            shared_pages
        } else {
            self.pages_for_tokens(hydrated_tokens)
        };
        let total_pages = self.pages_for_tokens(target_tokens);
        let needed_writable = total_pages.saturating_sub(shared_pages);

        let (writable_pages, slot) = self.free_list.reserve(
            total_pages,
            needed_writable,
            usize::from(self.config.has_per_seq),
            self.config.has_per_seq,
        )?;

        let mut all_pages = Vec::with_capacity(total_pages);
        if let Some(ref node) = shared_chain {
            all_pages.extend(node.collect_pages());
        }
        all_pages.extend(writable_pages);

        let mut plan = CopyPlan::default();
        if let Some(src_tail) = local_exact_tail {
            plan.page_copies.push((src_tail, all_pages[shared_pages]));
        }
        if let Some(ref dst_slot) = slot {
            if let Some(src_slot) = local_exact_slot {
                plan.slot_copy = Some((src_slot, dst_slot.slot_id()));
            } else if hydrated_tokens == 0 {
                plan.zero_slots.push(dst_slot.slot_id());
            }
        }

        let needs_external_slot = slot.is_some() && hydrated_tokens > 0 && !local_covers_all;
        let hydrating = Hydrating {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page,
            unpaged: self.is_unpaged(),
            free_list: Arc::clone(&self.free_list),
            shared_chain,
            shared_pages,
            all_pages,
            hydrate_page_end,
            hydrated_tokens,
            slot,
            needs_external_slot,
        };
        Ok((hydrating, plan))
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix::PrefixIndex;
    use std::collections::BTreeMap;

    /// Byte-stamp reference oracle validating every Pool invariant under random actions.
    struct PoolOracle {
        tpp: usize,
        pages: Vec<Vec<u64>>,
        slots: Vec<u64>,
        frozen_pages: BTreeSet<u32>,
    }

    impl PoolOracle {
        fn new(cfg: &PoolConfig) -> Self {
            Self {
                tpp: cfg.tokens_per_page as usize,
                pages: vec![vec![0; cfg.tokens_per_page as usize]; cfg.total_pages as usize],
                slots: vec![0; cfg.total_slots.max(1) as usize],
                frozen_pages: BTreeSet::new(),
            }
        }

        fn apply_copy_plan(&mut self, plan: &CopyPlan) {
            for &(src, dst) in &plan.page_copies {
                assert!(
                    !self.frozen_pages.contains(&dst),
                    "CopyPlan wrote into frozen page {dst}"
                );
                let data = self.pages[src as usize].clone();
                self.pages[dst as usize] = data;
            }
            if let Some((src_s, dst_s)) = plan.slot_copy {
                assert_ne!(dst_s, NULL_SLOT_ID, "slot 0 must never be copied into");
                self.slots[dst_s as usize] = self.slots[src_s as usize];
            }
            for &z in &plan.zero_slots {
                assert_ne!(z, NULL_SLOT_ID, "slot 0 must never be leased or zeroed");
                self.slots[z as usize] = 0;
            }
        }

        fn record_frozen_chain(&mut self, chain: &Option<Arc<FrozenNode>>) {
            if let Some(node) = chain {
                for p in node.collect_pages() {
                    self.frozen_pages.insert(p);
                }
            }
        }

        fn write_token(&mut self, lease: &Lease, pos: usize, stamp: u64) {
            let (page_id, offset) = lease.slot_for(pos).expect("writable slot");
            assert!(
                !self.frozen_pages.contains(&page_id),
                "dirty write into frozen page {page_id} at pos {pos}"
            );
            self.pages[page_id as usize][offset as usize] = stamp;
        }

        fn verify_lease(&self, lease: &Lease, expected_stamps: &[u64], expected_slot: Option<u64>) {
            assert_eq!(lease.filled_len(), expected_stamps.len());
            for (pos, &exp) in expected_stamps.iter().enumerate() {
                let page_id = lease.page_table()[pos / self.tpp];
                let actual = self.pages[page_id as usize][pos % self.tpp];
                assert_eq!(
                    actual, exp,
                    "token stamp mismatch at pos {pos} (page {page_id})"
                );
            }
            if let (Some(slot_id), Some(exp_slot)) = (lease.slot_id(), expected_slot) {
                assert_ne!(slot_id, NULL_SLOT_ID);
                assert_eq!(self.slots[slot_id as usize], exp_slot);
            }
        }
    }

    #[derive(Clone)]
    struct SavedSimCheckpoint {
        checkpoint: Checkpoint,
        tokens: Vec<u32>,
        stamps: Vec<u64>,
        slot_stamp: Option<u64>,
    }

    struct ActiveSimSeq {
        lease: Lease,
        tokens: Vec<u32>,
        stamps: Vec<u64>,
        slot_stamp: Option<u64>,
        saved_ckpt: Option<SavedSimCheckpoint>,
    }

    fn recompute_live_frozen_pages(
        oracle: &mut PoolOracle,
        active: &BTreeMap<u64, ActiveSimSeq>,
        prefix: &PrefixIndex,
    ) {
        oracle.frozen_pages.clear();
        for seq in active.values() {
            oracle.record_frozen_chain(&seq.lease.shared_chain);
            if let Some(ref saved) = seq.saved_ckpt {
                oracle.record_frozen_chain(&saved.checkpoint.chain);
            }
        }
        for ckpt in prefix.checkpoints() {
            oracle.record_frozen_chain(&ckpt.chain);
        }
    }

    fn snapshot_live_frozen_contents(oracle: &PoolOracle) -> BTreeMap<u32, Vec<u64>> {
        oracle
            .frozen_pages
            .iter()
            .map(|&pid| (pid, oracle.pages[pid as usize].clone()))
            .collect()
    }

    fn canonical_token_stamp(tokens: &[u32], pos: usize) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (pos as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for &tok in &tokens[..=pos] {
            h ^= u64::from(tok);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h | 1
    }

    fn canonical_slot_stamp(tokens: &[u32]) -> u64 {
        let mut h = 0x517c_c1b7_2722_0a95u64 ^ (tokens.len() as u64);
        for &tok in tokens {
            h ^= u64::from(tok);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h | 1
    }

    fn run_randomized_pool_property_suite(
        has_per_seq: bool,
        total_pages: u32,
        total_slots: u32,
        seed: u64,
        require_busy_evict: bool,
    ) {
        let cfg = PoolConfig::new(total_pages, 4, total_slots, has_per_seq).unwrap();
        let pool = Pool::new(cfg.clone()).unwrap();
        let mut oracle = PoolOracle::new(&cfg);
        let mut prefix = PrefixIndex::new();
        let mut rng = fastrand::Rng::with_seed(seed);

        let mut active: BTreeMap<u64, ActiveSimSeq> = BTreeMap::new();
        let mut recent_prefixes: Vec<Vec<u32>> = Vec::new();
        let mut next_seq_id = 1u64;
        let mut busy_events = 0usize;
        let mut evict_retries = 0usize;
        let mut prefix_hits = 0usize;

        for step in 1..=1200u64 {
            recompute_live_frozen_pages(&mut oracle, &active, &prefix);
            let frozen_before = snapshot_live_frozen_contents(&oracle);

            let action = rng.u8(0..10);
            match action {
                // 0..2: Admit new sequence (possibly continuing a prior turn prefix, with Busy -> evict -> re-query -> retry)
                0..=1 => {
                    let prompt = if !recent_prefixes.is_empty() && rng.u8(0..10) < 4 {
                        let base = &recent_prefixes[rng.usize(0..recent_prefixes.len())];
                        let mut p = base.clone();
                        let suffix_len = rng.usize(0..=3);
                        for _ in 0..suffix_len {
                            if p.len() < 12 {
                                p.push(rng.u32(1..=6));
                            }
                        }
                        p
                    } else {
                        let prompt_len = rng.usize(1..=10);
                        let mut p = Vec::with_capacity(prompt_len);
                        for _ in 0..prompt_len {
                            p.push(rng.u32(1..=6));
                        }
                        p
                    };
                    let prompt_len = prompt.len();
                    let extra = rng.usize(0..=4);
                    let target = prompt_len + extra;

                    let mut attempts = 0;
                    loop {
                        attempts += 1;
                        assert!(attempts <= 64, "livelock in Busy -> evict -> retry loop");
                        let matched = prefix.match_longest("t0", &prompt, step);
                        let res = if let Some(m) = matched {
                            pool.lease_from(&m.checkpoint, m.matched_len, target)
                                .map(|(l, p)| (l, p, m.matched_len))
                        } else {
                            pool.lease(target)
                                .map(|(l, p)| (l, p, 0))
                                .map_err(PoolError::Denied)
                        };
                        match res {
                            Ok((mut lease, plan, matched_len)) => {
                                oracle.apply_copy_plan(&plan);
                                if matched_len > 0 {
                                    prefix_hits += 1;
                                }
                                // Independently compute canonical expected stamps from logical prompt
                                // tokens rather than reading physical memory back as ground truth.
                                let mut stamps = Vec::with_capacity(prompt_len);
                                for pos in 0..matched_len {
                                    stamps.push(canonical_token_stamp(&prompt, pos));
                                }
                                let mut slot_stamp = if has_per_seq {
                                    if matched_len > 0 {
                                        Some(canonical_slot_stamp(&prompt[..matched_len]))
                                    } else {
                                        Some(0)
                                    }
                                } else {
                                    None
                                };
                                // Immediately verify matched prefix pages & slot before writing suffix!
                                oracle.verify_lease(&lease, &stamps, slot_stamp);

                                // Write remaining prompt tokens
                                for pos in matched_len..prompt_len {
                                    let st = canonical_token_stamp(&prompt, pos);
                                    oracle.write_token(&lease, pos, st);
                                    stamps.push(st);
                                    if let Some(sid) = lease.slot_id() {
                                        let slot_val = canonical_slot_stamp(&prompt[..=pos]);
                                        oracle.slots[sid as usize] = slot_val;
                                        slot_stamp = Some(slot_val);
                                    }
                                }
                                lease.advance_filled(prompt_len).unwrap();
                                oracle.verify_lease(&lease, &stamps, slot_stamp);
                                active.insert(
                                    next_seq_id,
                                    ActiveSimSeq {
                                        lease,
                                        tokens: prompt,
                                        stamps,
                                        slot_stamp,
                                        saved_ckpt: None,
                                    },
                                );
                                next_seq_id += 1;
                                break;
                            }
                            Err(PoolError::Denied(Denied::Busy { .. })) => {
                                busy_events += 1;
                                if prefix.evict_lru().is_none() {
                                    break;
                                }
                                evict_retries += 1;
                                recompute_live_frozen_pages(&mut oracle, &active, &prefix);
                            }
                            Err(PoolError::Denied(Denied::ExceedsPool { .. })) => break,
                            Err(other) => panic!("unexpected lease error: {other}"),
                        }
                    }
                }
                // 2..3: Append a token (growing if necessary)
                2..=3 => {
                    if let Some(&id) = active.keys().nth(rng.usize(0..active.len().max(1))) {
                        let seq = active.get_mut(&id).unwrap();
                        let pos = seq.lease.filled_len();
                        if pool.grow(&mut seq.lease, 1).is_err() {
                            continue;
                        }
                        let tok = rng.u32(1..=6);
                        seq.tokens.push(tok);
                        let st = canonical_token_stamp(&seq.tokens, pos);
                        oracle.write_token(&seq.lease, pos, st);
                        seq.lease.advance_filled(pos + 1).unwrap();
                        seq.stamps.push(st);
                        if let Some(sid) = seq.lease.slot_id() {
                            let slot_val = canonical_slot_stamp(&seq.tokens);
                            oracle.slots[sid as usize] = slot_val;
                            seq.slot_stamp = Some(slot_val);
                        }
                        oracle.verify_lease(&seq.lease, &seq.stamps, seq.slot_stamp);
                    }
                }
                // 4: Checkpoint active sequence
                4 => {
                    if let Some(&id) = active.keys().nth(rng.usize(0..active.len().max(1))) {
                        let seq = active.get_mut(&id).unwrap();
                        if let Ok((ckpt, plan)) = pool.checkpoint(&mut seq.lease) {
                            oracle.apply_copy_plan(&plan);
                            oracle.record_frozen_chain(&ckpt.chain);
                            oracle.verify_lease(&seq.lease, &seq.stamps, seq.slot_stamp);
                            seq.saved_ckpt = Some(SavedSimCheckpoint {
                                checkpoint: ckpt,
                                tokens: seq.tokens.clone(),
                                stamps: seq.stamps.clone(),
                                slot_stamp: seq.slot_stamp,
                            });
                        }
                    }
                }
                // 5: Fork active sequence and verify zero shared-full-page copies + write isolation
                5 => {
                    if let Some(&id) = active.keys().nth(rng.usize(0..active.len().max(1))) {
                        let seq = active.get_mut(&id).unwrap();
                        if seq.lease.filled_len() == 0 {
                            continue;
                        }
                        let split_len = if has_per_seq {
                            seq.lease.filled_len()
                        } else {
                            rng.usize(1..=seq.lease.filled_len())
                        };
                        let child_target = split_len + rng.usize(1..=4);
                        if let Ok((mut child_lease, plan)) =
                            pool.fork(&mut seq.lease, split_len, child_target)
                        {
                            // Shared full pages must incur ZERO page copies; at most 1 partial tail copy.
                            assert!(
                                plan.page_copies.len()
                                    <= usize::from(!split_len.is_multiple_of(oracle.tpp)),
                                "fork copied more than partial tail page: {:?}",
                                plan.page_copies
                            );
                            oracle.apply_copy_plan(&plan);
                            oracle.record_frozen_chain(&seq.lease.shared_chain);

                            let mut child_tokens = seq.tokens[..split_len].to_vec();
                            let mut child_stamps = seq.stamps[..split_len].to_vec();
                            let mut child_slot_stamp = seq.slot_stamp;

                            // Mutate child with a canonical token and assert parent is unaffected.
                            let child_tok = rng.u32(1..=6);
                            child_tokens.push(child_tok);
                            let st = canonical_token_stamp(&child_tokens, split_len);
                            oracle.write_token(&child_lease, split_len, st);
                            child_lease.advance_filled(split_len + 1).unwrap();
                            child_stamps.push(st);
                            if let Some(sid) = child_lease.slot_id() {
                                let slot_val = canonical_slot_stamp(&child_tokens);
                                oracle.slots[sid as usize] = slot_val;
                                child_slot_stamp = Some(slot_val);
                            }

                            oracle.verify_lease(&seq.lease, &seq.stamps, seq.slot_stamp);
                            oracle.verify_lease(&child_lease, &child_stamps, child_slot_stamp);

                            active.insert(
                                next_seq_id,
                                ActiveSimSeq {
                                    lease: child_lease,
                                    tokens: child_tokens,
                                    stamps: child_stamps,
                                    slot_stamp: child_slot_stamp,
                                    saved_ckpt: None,
                                },
                            );
                            next_seq_id += 1;
                        }
                    }
                }
                // 6: Rollback active sequence to its saved checkpoint
                6 => {
                    if let Some(&id) = active.keys().nth(rng.usize(0..active.len().max(1))) {
                        let seq = active.get_mut(&id).unwrap();
                        if let Some(saved) = seq.saved_ckpt.clone()
                            && let Ok(plan) = pool.rollback(&mut seq.lease, &saved.checkpoint)
                        {
                            oracle.apply_copy_plan(&plan);
                            seq.tokens = saved.tokens;
                            seq.stamps = saved.stamps;
                            seq.slot_stamp = saved.slot_stamp;
                            oracle.verify_lease(&seq.lease, &seq.stamps, seq.slot_stamp);
                        }
                    }
                }
                // 7: Retire active sequence, publish into PrefixIndex, and assert immediate hit!
                7 => {
                    if let Some(&id) = active.keys().nth(rng.usize(0..active.len().max(1))) {
                        let seq = active.remove(&id).unwrap();
                        let len = seq.lease.filled_len();
                        let ckpt = pool.retire(seq.lease, len).unwrap();
                        prefix.insert("t0", &seq.tokens, ckpt, step).unwrap();
                        let verify_hit = prefix
                            .match_longest("t0", &seq.tokens, step)
                            .expect("freshly inserted prefix must be immediately findable");
                        assert_eq!(verify_hit.matched_len, seq.tokens.len());
                        if recent_prefixes.len() >= 16 {
                            recent_prefixes.remove(0);
                        }
                        recent_prefixes.push(seq.tokens);
                    }
                }
                // 8: Cancel / drop active sequence or exercise Hydrating (with & without local_prefix)
                8 => {
                    if rng.bool() {
                        if let Some(&id) = active.keys().nth(rng.usize(0..active.len().max(1))) {
                            active.remove(&id);
                        }
                    } else {
                        // Exercise full Hydrating lifecycle: populate external pages/slot into
                        // PoolOracle, finish into a live Lease, and insert into `active` so it
                        // participates in subsequent writes, forks, rollbacks, and retires.
                        let hyd_tokens: Vec<u32> = if !recent_prefixes.is_empty() && rng.bool() {
                            let mut p =
                                recent_prefixes[rng.usize(0..recent_prefixes.len())].clone();
                            let extra = rng.usize(0..=3);
                            for _ in 0..extra {
                                if p.len() < 10 {
                                    p.push(rng.u32(1..=6));
                                }
                            }
                            p
                        } else {
                            let len = rng.usize(1..=6);
                            (0..len).map(|_| rng.u32(1..=6)).collect()
                        };
                        let hyd_len = hyd_tokens.len();
                        let matched = prefix.match_longest("t0", &hyd_tokens, step);
                        let (base_ref, local_exact) = match matched {
                            Some(ref m) => (
                                Some((&m.checkpoint, m.matched_len)),
                                m.matched_len == hyd_len,
                            ),
                            None => (None, false),
                        };
                        let target = hyd_len + 2;
                        if let Ok((hyd, plan)) = pool.begin_hydrate(base_ref, hyd_len, target) {
                            let expect_ext_slot = has_per_seq && hyd_len > 0 && !local_exact;
                            assert_eq!(
                                hyd.destination_slot().is_some(),
                                expect_ext_slot,
                                "destination_slot mismatch for hyd_len={hyd_len}, local_exact={local_exact}"
                            );
                            if local_exact {
                                assert!(hyd.destination_pages().is_empty());
                            }
                            oracle.apply_copy_plan(&plan);
                            // Simulate external transfer filling `destination_pages` and `destination_slot`.
                            let start_page = hyd.shared_pages();
                            for (rel_idx, &dst_page) in hyd.destination_pages().iter().enumerate() {
                                assert!(
                                    !oracle.frozen_pages.contains(&dst_page),
                                    "hydration wrote into live frozen page {dst_page}"
                                );
                                let logical_page = start_page + rel_idx;
                                for off in 0..oracle.tpp {
                                    let pos = logical_page * oracle.tpp + off;
                                    if pos < hyd_len {
                                        oracle.pages[dst_page as usize][off] =
                                            canonical_token_stamp(&hyd_tokens, pos);
                                    }
                                }
                            }
                            if let Some(dst_slot) = hyd.destination_slot() {
                                assert_ne!(dst_slot, NULL_SLOT_ID);
                                oracle.slots[dst_slot as usize] = canonical_slot_stamp(&hyd_tokens);
                            }

                            if rng.bool() {
                                let lease = hyd.finish();
                                assert_eq!(lease.filled_len(), hyd_len);
                                let stamps: Vec<u64> = (0..hyd_len)
                                    .map(|p| canonical_token_stamp(&hyd_tokens, p))
                                    .collect();
                                let slot_stamp = if has_per_seq {
                                    Some(canonical_slot_stamp(&hyd_tokens))
                                } else {
                                    None
                                };
                                oracle.verify_lease(&lease, &stamps, slot_stamp);
                                if hyd_len >= oracle.tpp {
                                    assert!(matches!(
                                        lease.slot_for(0),
                                        Err(PoolError::FrozenPosition { .. })
                                    ));
                                }
                                active.insert(
                                    next_seq_id,
                                    ActiveSimSeq {
                                        lease,
                                        tokens: hyd_tokens,
                                        stamps,
                                        slot_stamp,
                                        saved_ckpt: None,
                                    },
                                );
                                next_seq_id += 1;
                            } else {
                                hyd.cancel();
                            }
                        }
                    }
                }
                // 9: Evict LRU prefix entry
                _ => {
                    let _ = prefix.evict_lru();
                }
            }

            // Verify every page that remained frozen across this step was never modified.
            recompute_live_frozen_pages(&mut oracle, &active, &prefix);
            for (pid, before_bytes) in &frozen_before {
                if oracle.frozen_pages.contains(pid) {
                    assert_eq!(
                        &oracle.pages[*pid as usize], before_bytes,
                        "live frozen page {pid} mutated during step {step}"
                    );
                }
            }

            // Verify every active sequence still matches oracle after every step
            for seq in active.values() {
                oracle.verify_lease(&seq.lease, &seq.stamps, seq.slot_stamp);
            }
        }

        if require_busy_evict {
            assert!(
                busy_events > 0 && evict_retries > 0,
                "tight-capacity suite must exercise Busy -> evict -> retry (busy={busy_events}, retries={evict_retries})"
            );
        }
        assert!(prefix_hits > 0, "suite must exercise prefix cache hits");

        // Quiesce everything and assert ZERO page or slot leaks.
        active.clear();
        prefix.clear();
        let stats = pool.stats();
        assert_eq!(stats.free_pages, stats.total_pages, "page leak detected");
        assert_eq!(stats.free_slots, stats.usable_slots, "slot leak detected");
    }

    #[test]
    fn property_paged_pool_normal_and_tight_capacity() {
        run_randomized_pool_property_suite(false, 24, 0, 0x5EED_0001, false);
        run_randomized_pool_property_suite(false, 6, 0, 0x5EED_0002, true);
    }

    #[test]
    fn property_hybrid_per_seq_pool_normal_and_tight_capacity() {
        run_randomized_pool_property_suite(true, 24, 8, 0x5EED_0003, false);
        run_randomized_pool_property_suite(true, 6, 4, 0x5EED_0004, true);
    }

    #[test]
    fn fork_and_checkpoint_return_exceeds_pool_when_combined_capacity_impossible() {
        // Pool with 1 usable slot (total_slots = 2): cannot hold parent+child or lease+checkpoint.
        let cfg = PoolConfig::new(8, 4, 2, true).unwrap();
        let pool = Pool::new(cfg).unwrap();
        let (mut lease, _) = pool.lease(8).unwrap();
        lease.advance_filled(6).unwrap();

        assert!(matches!(
            pool.checkpoint(&mut lease),
            Err(PoolError::Denied(Denied::ExceedsPool {
                needed_slots: 2,
                usable_slots: 1,
                ..
            }))
        ));
        assert!(matches!(
            pool.fork(&mut lease, 6, 8),
            Err(PoolError::Denied(Denied::ExceedsPool {
                needed_slots: 2,
                usable_slots: 1,
                ..
            }))
        ));
        drop(lease);

        // Paged-only pool of 5 pages: parent holds 4 pages (1 shared + 3 private), child needs 2 new pages -> 6 > 5.
        let cfg_pages = PoolConfig::new(5, 4, 0, false).unwrap();
        let pool_pages = Pool::new(cfg_pages).unwrap();
        let (mut parent, _) = pool_pages.lease(16).unwrap();
        parent.advance_filled(6).unwrap();
        assert!(matches!(
            pool_pages.fork(&mut parent, 6, 12),
            Err(PoolError::Denied(Denied::ExceedsPool {
                requested_pages: 6,
                total_pages: 5,
                ..
            }))
        ));
    }

    #[test]
    fn rollback_reclaims_uniquely_owned_frozen_page_without_spurious_busy() {
        // Tight 3-page pool:
        // ckpt_partial holds page 0 (partial, 2 tokens).
        // lease grows to 2 full pages (pages 1 & 2), frozen on checkpoint -> lease has 0 private pages,
        // and page 2 is uniquely owned by lease after ckpt_full is dropped.
        let cfg = PoolConfig::new(3, 4, 0, false).unwrap();
        let pool = Pool::new(cfg).unwrap();

        let (mut l0, _) = pool.lease(4).unwrap();
        l0.advance_filled(2).unwrap();
        let ckpt_partial = pool.retire(l0, 2).unwrap(); // pins 1 page

        let (mut lease, _) = pool.lease(8).unwrap(); // takes remaining 2 pages (0 free!)
        lease.advance_filled(8).unwrap();
        let (ckpt_full, _) = pool.checkpoint(&mut lease).unwrap(); // freezes both pages; 0 private pages
        drop(ckpt_full); // lease now uniquely owns both frozen pages; pool still has 0 free pages!
        assert_eq!(pool.stats().free_pages, 0);

        // Rolling back to ckpt_partial (rem = 2) must succeed by reclaiming lease's unique frozen head.
        let plan = pool.rollback(&mut lease, &ckpt_partial).unwrap();
        assert_eq!(plan.page_copies.len(), 1);
        assert_eq!(lease.filled_len(), 2);

        drop(lease);
        drop(ckpt_partial);
        assert_eq!(pool.stats().free_pages, 3);
    }

    #[test]
    fn pure_paged_retire_can_truncate_into_frozen_prefix_and_unpaged_per_seq_works() {
        // Pure-paged retire truncation below frozen_tokens.
        let pool = Pool::new(PoolConfig::new(8, 4, 0, false).unwrap()).unwrap();
        let (mut parent, _) = pool.lease(12).unwrap();
        parent.advance_filled(10).unwrap();
        let (child, _) = pool.fork(&mut parent, 8, 12).unwrap();
        drop(child);
        assert_eq!(parent.frozen_tokens(), 8);
        let ckpt = pool.retire(parent, 3).unwrap();
        assert_eq!(ckpt.token_len(), 3);
        assert_eq!(ckpt.total_pages(), 1);
        drop(ckpt);
        assert_eq!(pool.stats().free_pages, 8);

        // Pure PerSeq (unpaged, total_pages == 0) pool lifecycle.
        let specs = vec![StateSpec::PerSeq {
            name: "recurrent".to_owned(),
            bytes_per_seq: 4096,
        }];
        let unpaged_cfg = PoolConfig::from_specs(&specs, 0, 4).unwrap();
        let unpaged_pool = Pool::new(unpaged_cfg).unwrap();
        let (mut lease, plan) = unpaged_pool.lease(1024).unwrap();
        assert_eq!(lease.capacity_pages(), 0);
        assert_eq!(plan.zero_slots.len(), 1);
        lease.advance_filled(512).unwrap();
        let ckpt = unpaged_pool.retire(lease, 512).unwrap();
        assert_eq!(ckpt.token_len(), 512);
        assert!(ckpt.has_slot());
        drop(ckpt);
        assert_eq!(unpaged_pool.stats().free_slots, 3);
    }

    #[test]
    fn begin_hydrate_handles_zero_tokens_and_local_prefix_copy_plans() {
        let pool = Pool::new(PoolConfig::new(8, 4, 4, true).unwrap()).unwrap();

        // Zero hydrated tokens must zero-initialize the newly leased slot and need no external slot transfer.
        let (hyd0, plan0) = pool.begin_hydrate(None, 0, 8).unwrap();
        assert_eq!(plan0.zero_slots.len(), 1);
        assert!(hyd0.destination_pages().is_empty());
        assert!(hyd0.destination_slot().is_none());
        hyd0.cancel();

        // Local exact prefix with partial tail + slot copies locally without redundant external pages or slot.
        let (mut l1, _) = pool.lease(8).unwrap();
        l1.advance_filled(6).unwrap();
        let ckpt = pool.retire(l1, 6).unwrap();

        let (hyd_exact, plan_exact) = pool.begin_hydrate(Some((&ckpt, 6)), 6, 12).unwrap();
        assert!(hyd_exact.destination_pages().is_empty());
        assert!(hyd_exact.destination_slot().is_none());
        assert_eq!(plan_exact.page_copies.len(), 1);
        assert!(plan_exact.slot_copy.is_some());
        let resumed = hyd_exact.finish();
        assert_eq!(resumed.filled_len(), 6);
        assert_eq!(resumed.shared_pages(), 1);
        drop(resumed);

        // Extending past local prefix leaves pages[shared_pages..hydrate_page_end] and slot for external fill.
        let (hyd_ext, plan_ext) = pool.begin_hydrate(Some((&ckpt, 6)), 12, 16).unwrap();
        assert_eq!(hyd_ext.destination_pages().len(), 2); // pages 1 and 2
        assert!(hyd_ext.destination_slot().is_some());
        assert!(plan_ext.is_empty());
        let extended = hyd_ext.finish();
        assert_eq!(extended.filled_len(), 12);
        assert_eq!(extended.shared_pages(), 3);
        drop(extended);

        // Truncating a PerSeq checkpoint at exact match in begin_hydrate must be rejected.
        assert!(matches!(
            pool.begin_hydrate(Some((&ckpt, 4)), 4, 8),
            Err(PoolError::PerSeqTruncationForbidden {
                requested_len: 4,
                exact_len: 6
            })
        ));
        // Extending past a truncated PerSeq prefix is valid: shares full KV pages 0..1 and hydrates pages 1..3 + slot.
        let (hyd_trunc_ext, plan_trunc_ext) = pool.begin_hydrate(Some((&ckpt, 4)), 12, 16).unwrap();
        assert_eq!(hyd_trunc_ext.destination_pages().len(), 2);
        assert!(hyd_trunc_ext.destination_slot().is_some());
        assert!(plan_trunc_ext.is_empty());
        hyd_trunc_ext.cancel();

        drop(ckpt);
        assert_eq!(pool.stats().free_pages, 8);
        assert_eq!(pool.stats().free_slots, 3);
    }

    #[test]
    fn begin_hydrate_truncated_prefix_match_never_reuses_diverged_pages() {
        let pool = Pool::new(PoolConfig::new(8, 4, 0, false).unwrap()).unwrap();
        let mut prefix = PrefixIndex::new();

        // Store a 12-token checkpoint occupying 3 pages [p0, p1, p2].
        let (mut l1, _) = pool.lease(12).unwrap();
        l1.advance_filled(12).unwrap();
        let ckpt = pool.retire(l1, 12).unwrap();
        let ckpt_pages = ckpt.page_ids();
        assert_eq!(ckpt_pages.len(), 3);
        prefix
            .insert(
                "t0",
                &[1, 2, 3, 4, 5, 6, 70, 80, 90, 100, 110, 120],
                ckpt,
                1,
            )
            .unwrap();

        // Prompt matches only 6 leading tokens locally (1 full page p0), diverging at token 6.
        let prompt = [1, 2, 3, 4, 5, 6, 999, 998];
        let matched = prefix.match_longest("t0", &prompt, 2).unwrap();
        assert_eq!(matched.matched_len, 6);
        assert_eq!(matched.checkpoint.token_len(), 12);

        // Case 1: External cache holds 8 tokens (shorter than checkpoint.token_len() = 12).
        let (hyd8, plan8) = pool
            .begin_hydrate(Some((&matched.checkpoint, matched.matched_len)), 8, 12)
            .unwrap();
        assert!(plan8.is_empty());
        assert_eq!(hyd8.shared_pages(), 1);
        assert_eq!(hyd8.destination_pages().len(), 1); // page 1 must be hydrated, NOT copied from ckpt[1]!
        let lease8 = hyd8.finish();
        assert_eq!(lease8.page_table()[0], ckpt_pages[0]);
        assert_ne!(lease8.page_table()[1], ckpt_pages[1]);
        drop(lease8);

        // Case 2: External cache holds 16 tokens (longer than checkpoint.token_len() = 12).
        // Must ONLY share page 0 from ckpt, and hydrate pages 1, 2, 3 externally.
        let (hyd16, plan16) = pool
            .begin_hydrate(Some((&matched.checkpoint, matched.matched_len)), 16, 16)
            .unwrap();
        assert!(plan16.is_empty());
        assert_eq!(hyd16.destination_pages().len(), 3); // pages 1, 2, 3
        let lease16 = hyd16.finish();
        assert_eq!(lease16.page_table()[0], ckpt_pages[0]);
        assert_ne!(lease16.page_table()[1], ckpt_pages[1]);
        assert_ne!(lease16.page_table()[2], ckpt_pages[2]);
        drop(lease16);
        drop(matched);
        prefix.clear();
        assert_eq!(pool.stats().free_pages, 8);
    }

    #[test]
    fn from_specs_rejects_empty_and_zero_pages_with_paged_state_and_rollback_exceeds_pool() {
        assert!(PoolConfig::from_specs(&[], 8, 0).is_err());

        let hybrid_specs = vec![
            StateSpec::Paged {
                name: "kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 16,
            },
            StateSpec::PerSeq {
                name: "rec".to_owned(),
                bytes_per_seq: 4096,
            },
        ];
        assert!(PoolConfig::from_specs(&hybrid_specs, 0, 4).is_err());

        // Rollback to a partial checkpoint in a 2-page pool needs 3 distinct pages (shared full +
        // checkpoint's frozen partial tail + lease's writable copy) -> ExceedsPool, not Busy.
        let tiny = Pool::new(PoolConfig::new(2, 4, 0, false).unwrap()).unwrap();
        let (mut l1, _) = tiny.lease(8).unwrap();
        l1.advance_filled(6).unwrap();
        let ckpt = tiny.retire(l1, 6).unwrap();
        let (mut l2, _) = tiny.lease(0).unwrap();
        assert!(matches!(
            tiny.rollback(&mut l2, &ckpt),
            Err(PoolError::Denied(Denied::ExceedsPool {
                requested_pages: 3,
                total_pages: 2,
                ..
            }))
        ));
    }

    #[test]
    fn per_seq_truncation_is_rejected_for_lease_from_fork_and_retire() {
        let cfg = PoolConfig::new(8, 4, 4, true).unwrap();
        let pool = Pool::new(cfg).unwrap();

        let (mut lease, _) = pool.lease(8).unwrap();
        lease.advance_filled(6).unwrap();

        // Forking at split_len != filled_len must fail for PerSeq pools.
        assert!(matches!(
            pool.fork(&mut lease, 4, 8),
            Err(PoolError::PerSeqTruncationForbidden {
                requested_len: 4,
                exact_len: 6
            })
        ));

        // Retiring at final_len != filled_len must fail for PerSeq pools.
        let (mut lease2, _) = pool.lease(8).unwrap();
        lease2.advance_filled(6).unwrap();
        assert!(matches!(
            pool.retire(lease2, 4),
            Err(PoolError::PerSeqTruncationForbidden {
                requested_len: 4,
                exact_len: 6
            })
        ));

        // Truncating a PerSeq checkpoint in lease_from must fail.
        let ckpt = pool.retire(lease, 6).unwrap();
        assert!(matches!(
            pool.lease_from(&ckpt, 4, 8),
            Err(PoolError::PerSeqTruncationForbidden {
                requested_len: 4,
                exact_len: 6
            })
        ));

        // Exact length succeeds.
        let (resumed, plan) = pool.lease_from(&ckpt, 6, 8).unwrap();
        assert!(plan.slot_copy.is_some());
        assert_eq!(plan.page_copies.len(), 1);
        drop(resumed);
        drop(ckpt);
        assert_eq!(pool.stats().free_pages, 8);
        assert_eq!(pool.stats().free_slots, 3);
    }

    #[test]
    fn denied_distinguishes_busy_from_exceeds_pool() {
        let cfg = PoolConfig::new(4, 4, 2, true).unwrap();
        let pool = Pool::new(cfg).unwrap();

        // Requesting 20 tokens (5 pages) exceeds pool total of 4 pages.
        assert!(matches!(
            pool.lease(20),
            Err(Denied::ExceedsPool {
                requested_pages: 5,
                total_pages: 4,
                ..
            })
        ));

        // Reserve the single usable slot (slot 1; slot 0 is reserved).
        let (lease, plan) = pool.lease(4).unwrap();
        assert_eq!(lease.slot_id(), Some(1));
        assert_eq!(plan.zero_slots, vec![1]);

        // Second lease fits in an empty pool but slot 1 is currently occupied -> Busy.
        assert!(matches!(
            pool.lease(4),
            Err(Denied::Busy {
                needed_slots: 1,
                free_slots: 0,
                ..
            })
        ));

        drop(lease);
        assert_eq!(pool.stats().free_pages, 4);
        assert_eq!(pool.stats().free_slots, 1);
    }

    #[test]
    fn frozen_position_rejects_writes_after_fork() {
        let cfg = PoolConfig::new(8, 4, 0, false).unwrap();
        let pool = Pool::new(cfg).unwrap();

        let (mut parent, _) = pool.lease(12).unwrap();
        parent.advance_filled(6).unwrap();

        let (child, plan) = pool.fork(&mut parent, 6, 12).unwrap();
        // Page 0 (tokens 0..4) is now frozen on both parent and child.
        assert_eq!(plan.page_copies.len(), 1);
        assert!(matches!(
            parent.slot_for(0),
            Err(PoolError::FrozenPosition {
                pos: 0,
                frozen_tokens: 4
            })
        ));
        assert!(matches!(
            child.slot_for(3),
            Err(PoolError::FrozenPosition {
                pos: 3,
                frozen_tokens: 4
            })
        ));
        // Token 4..6 live in each lease's exclusive partial tail page.
        let (p_tail, _) = parent.slot_for(4).unwrap();
        let (c_tail, _) = child.slot_for(4).unwrap();
        assert_ne!(p_tail, c_tail);
    }

    #[test]
    fn deep_frozen_chain_drops_iteratively_without_stack_overflow() {
        let count = 100_000u32;
        let cfg = PoolConfig::new(count, 1, 0, false).unwrap();
        let pool = Pool::new(cfg).unwrap();

        let (mut lease, _) = pool.lease(count as usize).unwrap();
        lease.advance_filled(count as usize).unwrap();
        let ckpt = pool.retire(lease, count as usize).unwrap();
        assert_eq!(ckpt.total_pages(), count as usize);
        drop(ckpt);
        assert_eq!(pool.stats().free_pages, count as usize);
    }

    #[test]
    fn grow_uses_existing_tail_headroom_without_overallocating_pages() {
        // Tight 2-page pool (tpp = 4 -> 8 tokens max).
        let pool = Pool::new(PoolConfig::new(2, 4, 0, false).unwrap()).unwrap();
        let (mut lease, _) = pool.lease(1).unwrap();
        assert_eq!(lease.capacity_pages(), 1);
        assert_eq!(pool.stats().free_pages, 1);

        // Appending tokens 0..4 with `grow(&mut lease, 1)` on every step must reuse page 0!
        for pos in 0..4 {
            pool.grow(&mut lease, 1).unwrap();
            assert_eq!(lease.capacity_pages(), 1);
            lease.advance_filled(pos + 1).unwrap();
        }
        // Token 4 crosses page boundary -> allocates page 1 (2 pages total).
        for pos in 4..8 {
            pool.grow(&mut lease, 1).unwrap();
            assert_eq!(lease.capacity_pages(), 2);
            lease.advance_filled(pos + 1).unwrap();
        }
        assert_eq!(pool.stats().free_pages, 0);

        // Exceeding physical capacity (token 8 -> 3rd page) returns ExceedsPool.
        assert!(matches!(
            pool.grow(&mut lease, 1),
            Err(PoolError::Denied(Denied::ExceedsPool {
                requested_pages: 3,
                total_pages: 2,
                ..
            }))
        ));
    }
}
