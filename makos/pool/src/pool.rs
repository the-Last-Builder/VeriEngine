//! Pure-CPU active state pool delegating paged frame ownership directly to
//! [`vericache::PageLedger`] (strict 1 logical page = 1 physical storage frame)
//! while maintaining an independent fenced free list for `PerSeq` recurrent slots.

mod hydrate;
mod lease;
mod lifecycle;
mod slot;
#[cfg(test)]
mod tests;
mod types;

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use vericache::{ComputeStreamId, PageLedger, ReapSummary, ReservedPage};

use crate::keys::{KeyNamespace, PrefixHasher};

pub use lease::{Checkpoint, Lease, PageNode};
pub use slot::OwnedSlot;
pub use types::{CopyPlan, Denied, HydrateResult, NULL_SLOT_ID, PoolConfig, PoolError, PoolStats};

use slot::SlotFreeList;
use types::map_cache_err;

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Unified State Pool Backed by VeriCache PageLedger
// ============================================================================

/// Pure-CPU host bookkeeping pool delegating all paged frames to [`vericache::PageLedger`]
/// and managing independent fenced `PerSeq` recurrent slots.
#[must_use]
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
    #[must_use]
    pub fn pages_for_tokens(&self, tokens: usize) -> usize {
        if self.config.total_pages == 0 {
            0
        } else {
            tokens.div_ceil(self.config.tokens_per_page as usize)
        }
    }

    pub(super) fn is_unpaged(&self) -> bool {
        self.config.total_pages == 0
    }

    fn effective_total_pages(&self, ledger: &dyn PageLedger) -> usize {
        if self.is_unpaged() {
            0
        } else {
            (self.config.total_pages.min(ledger.total_pages())) as usize
        }
    }

    pub(super) fn check_pool_id(&self, actual_pool: u64) -> Result<(), PoolError> {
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
    pub(super) fn reserve_atomic(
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

    pub(super) fn seal_full_pages_up_to(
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
}
