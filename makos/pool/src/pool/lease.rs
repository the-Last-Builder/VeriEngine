//! Immutable prefix-chain nodes ([`PageNode`]), frozen snapshots ([`Checkpoint`]),
//! and exclusive active handles ([`Lease`]).

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use vericache::{
    ComputeStreamId, ComputeSyncToken, EventFence, ObjectKey, PageLease, PageLedger, ReservedPage,
};

use crate::keys::PrefixHasher;

use super::slot::OwnedSlot;
use super::types::PoolError;

// ============================================================================
// Immutable Prefix Chain Nodes Backed by VeriCache PageLease
// ============================================================================

/// Immutable, reference-counted prefix-chain node backed directly by a [`vericache::PageLease`].
///
/// Once constructed, the underlying physical page is permanently read-only (either `Sealing`
/// in flight on a compute stream or `Published` in the `VeriCache` catalog). Dropping the final
/// [`Arc<PageNode>`] releases its `PageLease` through a pure-host queue with zero CUDA calls.
pub struct PageNode {
    pub(super) lease: PageLease,
    pub(super) tokens: Box<[u32]>,
    pub(super) depth: usize,
    pub(super) parent: Option<Arc<PageNode>>,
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
    pub(super) fn new(
        lease: PageLease,
        tokens: Vec<u32>,
        parent: Option<Arc<PageNode>>,
    ) -> Arc<Self> {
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
    pub(super) fn compute_prefix_hasher(&self) -> PrefixHasher {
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
    pub(super) fn all_published(&self) -> bool {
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
    pub(super) fn ancestor_at_depth(
        node: &Option<Arc<Self>>,
        target_depth: usize,
    ) -> Option<Arc<Self>> {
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
#[must_use]
#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub(super) pool_id: u64,
    pub(super) tokens_per_page: u32,
    pub(super) token_len: usize,
    pub(super) chain: Option<Arc<PageNode>>,
    pub(super) slot: Option<Arc<OwnedSlot>>,
    pub(super) slot_fence: Option<EventFence>,
    pub(super) sealed_hasher: PrefixHasher,
    pub(super) partial_tail_tokens: Vec<u32>,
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
#[must_use]
pub struct Lease {
    pub(super) pool_id: u64,
    pub(super) tokens_per_page: u32,
    pub(super) unpaged: bool,
    pub(super) shared_chain: Option<Arc<PageNode>>,
    pub(super) shared_pages: usize,
    pub(super) reserved: VecDeque<ReservedPage>,
    pub(super) page_table: Vec<u32>,
    pub(super) slot: Option<OwnedSlot>,
    pub(super) filled_len: usize,
    pub(super) sealed_hasher: PrefixHasher,
    pub(super) unsealed_tokens: Vec<u32>,
    pub(super) in_flight_stream: Option<ComputeStreamId>,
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
