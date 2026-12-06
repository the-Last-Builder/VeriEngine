//! Active-lease lifecycle transitions: `checkpoint`, `fork`, `rollback`, `abort`, and `retire`.

use std::collections::VecDeque;
use std::sync::Arc;

use vericache::{ComputeStreamId, PageLedger, ReservedPage};

use crate::keys::PrefixHasher;

use super::Pool;
use super::lease::{Checkpoint, Lease, PageNode};
use super::types::{CopyPlan, PoolError, map_cache_err};

impl Pool {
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
}
