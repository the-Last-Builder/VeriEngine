//! Active-lease lifecycle transitions: `checkpoint`, `fork`, `rollback`, `abort`, and `retire`.

use std::collections::VecDeque;

use vericache::{EventFence, FreeFence, MutBlock, StreamId, TenantId, VeriCache};

use crate::keys::PrefixHasher;
use crate::spec::PER_SEQ_ARENA;

use super::lease::{Checkpoint, Lease, PageNode};
use super::types::{CopyPlan, PoolError, is_tier_full, map_cache_err};
use super::{Pool, freeze_block, hot_tier};

impl Pool {
    /// Captures an immutable [`Checkpoint`] at `lease.filled_len()` while keeping `lease`
    /// writable (Copy-On-Freeze invariant).
    ///
    /// Full pages are frozen in place with zero copies. If `filled_len` ends on a partial page,
    /// one replacement [`MutBlock`] is allocated atomically BEFORE freezing the partial tail
    /// under a domain-separated partial key. Any `PerSeq` recurrent slot is likewise frozen
    /// directly in [`crate::PER_SEQ_ARENA`] under [`crate::KeyNamespace::derive_per_seq_key`],
    /// emitting a [`CopyPlan`] (with `wait_events` if `Sealing`) so the active `Lease` continues
    /// appending with zero host stream synchronization.
    pub fn checkpoint(
        &self,
        cache: &mut VeriCache,
        lease: &mut Lease,
        stream: Option<StreamId>,
    ) -> Result<(Checkpoint, CopyPlan), PoolError> {
        self.checkpoint_for_tenant_impl(cache, TenantId::DEFAULT, lease, stream)
    }

    pub(super) fn checkpoint_for_tenant_impl(
        &self,
        cache: &mut VeriCache,
        tenant: TenantId,
        lease: &mut Lease,
        stream: Option<StreamId>,
    ) -> Result<(Checkpoint, CopyPlan), PoolError> {
        self.check_pool_id(lease.pool_id)?;
        let tpp = self.config.tokens_per_page() as usize;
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

        let (mut fresh_pages, fresh_slot) = self.reserve_atomic_for_tenant(
            cache,
            tenant,
            total_pages_needed,
            needed_pages,
            total_slots_needed,
            need_slot_copy,
        )?;

        let effective_stream = stream.or(lease.in_flight_stream);
        let per_seq_digest = lease.current_prefix_digest();

        if let Err(err) = self.seal_full_pages_up_to(cache, lease, full_pages, stream) {
            for p in fresh_pages {
                let _ = cache.free_mut(p, FreeFence::Immediate);
            }
            if let Some(s) = fresh_slot {
                let _ = cache.free_mut(s, FreeFence::Immediate);
            }
            return Err(err);
        }

        let mut plan = CopyPlan::default();
        let ckpt_chain = if need_partial_copy {
            let Some(mut replacement) = fresh_pages.pop_front() else {
                if let Some(s) = fresh_slot {
                    let _ = cache.free_mut(s, FreeFence::Immediate);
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
            let replacement_id = replacement.slot_index();
            let Some(old_tail) = lease.reserved.pop_front() else {
                let _ = cache.free_mut(replacement, FreeFence::Immediate);
                if let Some(s) = fresh_slot {
                    let _ = cache.free_mut(s, FreeFence::Immediate);
                }
                return Err(PoolError::InvalidLength {
                    detail: "missing writable partial tail page during checkpoint".to_owned(),
                });
            };
            let outcome = match freeze_block(cache, old_tail, partial_key, stream) {
                Ok(out) => out,
                Err((err, returned_tail)) => {
                    lease.reserved.push_front(returned_tail);
                    let _ = cache.free_mut(replacement, FreeFence::Immediate);
                    if let Some(s) = fresh_slot {
                        let _ = cache.free_mut(s, FreeFence::Immediate);
                    }
                    return Err(map_cache_err(err));
                }
            };
            replacement.set_drop_fence(lease.in_flight_stream);
            lease.reserved.push_front(replacement);
            lease.page_table[full_pages] = replacement_id;
            plan.page_copies
                .push((outcome.block.slot_index(), replacement_id));
            plan.pinned_sources.push(outcome.block.clone());
            if let Some(fence) = outcome.block.ready_fence() {
                plan.wait_events.push(fence);
            }
            Some(PageNode::new(
                outcome.block,
                partial_tokens,
                lease.shared_chain.clone(),
            ))
        } else {
            lease.shared_chain.clone()
        };

        let ckpt_slot = if let Some(mut new_slot) = fresh_slot {
            new_slot.set_drop_fence(lease.in_flight_stream);
            let new_slot_id = new_slot.slot_index();
            if let Some(old_slot) = lease.slot.take() {
                let per_seq_key = self
                    .namespace
                    .derive_per_seq_key(per_seq_digest, lease.filled_len as u64);
                match freeze_block(cache, old_slot, per_seq_key, effective_stream) {
                    Ok(outcome) => {
                        lease.slot = Some(new_slot);
                        plan.slot_copy = Some((outcome.block.slot_index(), new_slot_id));
                        plan.pinned_sources.push(outcome.block.clone());
                        if let Some(fence) = outcome.block.ready_fence() {
                            plan.wait_events.push(fence);
                        }
                        Some(outcome.block)
                    }
                    Err((err, returned_old)) => {
                        lease.slot = Some(returned_old);
                        let _ = cache.free_mut(new_slot, FreeFence::Immediate);
                        return Err(map_cache_err(err));
                    }
                }
            } else {
                let _ = cache.free_mut(new_slot, FreeFence::Immediate);
                None
            }
        } else {
            None
        };

        let ckpt = Checkpoint {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page(),
            token_len: lease.filled_len,
            chain: ckpt_chain,
            slot: ckpt_slot,
            sealed_hasher: lease.sealed_hasher.clone(),
            partial_tail_tokens: lease.unsealed_tokens.clone(),
        };
        Ok((ckpt, plan))
    }

    /// Forks a child [`Lease`] from `parent` at `split_len` with capacity `child_target_tokens`.
    ///
    /// Full pages up to `split_len` are frozen in place on `parent` and shared zero-copy with
    /// the child. At most one partial tail page and one per-sequence slot are scheduled via
    /// [`CopyPlan`].
    pub fn fork(
        &self,
        cache: &mut VeriCache,
        parent: &mut Lease,
        split_len: usize,
        child_target_tokens: usize,
        stream: Option<StreamId>,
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
        if self.config.has_per_seq() && split_len != parent.filled_len {
            return Err(PoolError::PerSeqTruncationForbidden {
                requested_len: split_len,
                exact_len: parent.filled_len,
            });
        }

        let tpp = self.config.tokens_per_page() as usize;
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
        let combined_slots = if self.config.has_per_seq() { 2 } else { 0 };

        let (child_reserved, child_slot) = self.reserve_atomic(
            cache,
            combined_pages.max(child_total_pages),
            child_needed_writable,
            combined_slots,
            self.config.has_per_seq(),
        )?;

        if full_pages > parent.shared_pages
            && let Err(err) = self.seal_full_pages_up_to(cache, parent, full_pages, stream)
        {
            for p in child_reserved {
                let _ = cache.free_mut(p, FreeFence::Immediate);
            }
            if let Some(s) = child_slot {
                let _ = cache.free_mut(s, FreeFence::Immediate);
            }
            return Err(err);
        }

        let child_shared_chain = PageNode::ancestor_at_depth(&parent.shared_chain, full_pages);
        let mut child_page_table = Vec::with_capacity(child_total_pages);
        if let Some(ref node) = child_shared_chain {
            child_page_table.extend(node.collect_pages());
        }
        child_page_table.extend(child_reserved.iter().map(MutBlock::slot_index));

        let mut plan = CopyPlan::default();
        let mut need_parent_stream_fence = false;
        let (child_sealed_hasher, child_unsealed_tokens) = if self.is_unpaged() {
            (parent.sealed_hasher.clone(), Vec::new())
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
                plan.pinned_sources.push(tail_node.block.clone());
                if let Some(fence) = tail_node.ready_fence() {
                    plan.wait_events.push(fence);
                }
                tail_node.tokens()[..rem.min(tail_node.tokens().len())].to_vec()
            } else {
                Vec::new()
            };
            (hasher, tail_toks)
        };

        if let (Some(src_slot), Some(dst_slot)) = (&parent.slot, &child_slot) {
            plan.slot_copy = Some((src_slot.slot_index(), dst_slot.slot_index()));
            need_parent_stream_fence = true;
        }
        if need_parent_stream_fence
            && let Some(s) = stream.or(parent.in_flight_stream)
            && let Some(fence) = cache.record_fence(s).map_err(map_cache_err)?
        {
            plan.wait_events.push(fence);
        }

        let child = Lease {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page(),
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

    /// Rolls `lease` back to a previously captured [`Checkpoint`], releasing diverged mutable
    /// pages via `VeriCache::free_mut` (fenced by `in_flight` when kernels may still be
    /// writing) while reusing one existing writable page for any partial tail when available.
    pub fn rollback(
        &self,
        cache: &mut VeriCache,
        lease: &mut Lease,
        checkpoint: &Checkpoint,
        in_flight: Option<StreamId>,
    ) -> Result<CopyPlan, PoolError> {
        self.check_pool_id(lease.pool_id)?;
        self.check_pool_id(checkpoint.pool_id)?;

        let tpp = self.config.tokens_per_page() as usize;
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
        let need_fresh_slot = self.config.has_per_seq() && lease.slot.is_none();

        let (mut fresh_pages, fresh_slot) = if need_fresh_tail || need_fresh_slot {
            let min_combined_pages = full_pages + if rem > 0 { 2 } else { 0 };
            let min_combined_slots = if self.config.has_per_seq() {
                1 + usize::from(checkpoint.slot.is_some())
            } else {
                0
            };
            self.reserve_atomic(
                cache,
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
        // Validate partial-tail destination availability BEFORE draining `lease.reserved` so an
        // invariant error can never leave `lease.reserved` empty while `lease.page_table` still
        // references the old pages.
        if src_tail_node.is_some() && reuse_rel_idx.is_none() && fresh_pages.is_empty() {
            for p in fresh_pages {
                let _ = cache.free_mut(p, FreeFence::Immediate);
            }
            if let Some(slot_handle) = fresh_slot {
                let _ = cache.free_mut(slot_handle, FreeFence::Immediate);
            }
            return Err(PoolError::InvalidLength {
                detail: "missing destination page for rollback partial tail".to_owned(),
            });
        }
        let reused_tail_was_written =
            reuse_rel_idx.is_some_and(|rel| old_shared_pages + rel < written_end_page);
        let reused_existing_slot = fresh_slot.is_none() && lease.slot.is_some();
        let need_in_flight_fence =
            (src_tail_node.is_some() && reused_tail_was_written) || reused_existing_slot;
        let in_flight_fence = if need_in_flight_fence {
            if let Some(s) = effective_in_flight {
                match cache.record_fence(s) {
                    Ok(fence) => fence,
                    Err(err) => {
                        for p in fresh_pages {
                            let _ = cache.free_mut(p, FreeFence::Immediate);
                        }
                        if let Some(slot_handle) = fresh_slot {
                            let _ = cache.free_mut(slot_handle, FreeFence::Immediate);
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

        let mut reused_tail: Option<MutBlock> = None;
        let mut rel_idx = 0usize;
        while let Some(page) = lease.reserved.pop_front() {
            let abs_idx = old_shared_pages + rel_idx;
            let is_reuse = reuse_rel_idx == Some(rel_idx);
            rel_idx += 1;
            if is_reuse {
                reused_tail = Some(page);
            } else {
                let page_fence = if abs_idx < written_end_page {
                    effective_in_flight.map_or(FreeFence::Immediate, FreeFence::OnStream)
                } else {
                    FreeFence::Immediate
                };
                if let Err(err) = cache.free_mut(page, page_fence) {
                    if let Some(tail) = reused_tail {
                        lease.reserved.push_front(tail);
                    }
                    for p in fresh_pages {
                        let _ = cache.free_mut(p, FreeFence::Immediate);
                    }
                    if let Some(slot_handle) = fresh_slot {
                        let _ = cache.free_mut(slot_handle, FreeFence::Immediate);
                    }
                    lease.page_table.truncate(lease.shared_pages);
                    lease
                        .page_table
                        .extend(lease.reserved.iter().map(MutBlock::slot_index));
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
            dst_page.set_drop_fence(lease.in_flight_stream);
            let dst_id = dst_page.slot_index();
            new_page_table.push(dst_id);
            new_reserved.push_back(dst_page);
            plan.page_copies.push((tail_node.page_id(), dst_id));
            plan.pinned_sources.push(tail_node.block.clone());
            if let Some(fence) = tail_node.ready_fence() {
                plan.wait_events.push(fence);
            }
        }

        if let Some(mut new_slot) = fresh_slot {
            new_slot.set_drop_fence(lease.in_flight_stream);
            lease.slot = Some(new_slot);
        }
        if let Some(ref dst_slot) = lease.slot {
            if let Some(ref src_slot) = checkpoint.slot {
                plan.slot_copy = Some((src_slot.slot_index(), dst_slot.slot_index()));
                plan.pinned_sources.push(src_slot.clone());
                if let Some(fence) = src_slot.ready_fence() {
                    plan.wait_events.push(fence);
                }
            } else {
                plan.zero_slots.push(dst_slot.slot_index());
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

    /// Explicitly aborts an active [`Lease`], scheduling stream-fenced releases via
    /// `VeriCache::free_mut` for every written mutable block while immediately releasing
    /// unwritten blocks and shared pins.
    pub fn abort(
        &self,
        cache: &mut VeriCache,
        mut lease: Lease,
        in_flight: Option<StreamId>,
    ) -> Result<(), PoolError> {
        self.check_pool_id(lease.pool_id)?;
        let effective_in_flight = in_flight.or(lease.in_flight_stream);
        let written_end_page = self.pages_for_tokens(lease.filled_len);
        let base_idx = lease.shared_pages;
        let mut rel = 0usize;
        while let Some(page) = lease.reserved.pop_front() {
            let page_fence = if base_idx + rel < written_end_page {
                effective_in_flight.map_or(FreeFence::Immediate, FreeFence::OnStream)
            } else {
                FreeFence::Immediate
            };
            rel += 1;
            cache.free_mut(page, page_fence).map_err(map_cache_err)?;
        }
        if let Some(slot) = lease.slot.take() {
            let slot_fence = effective_in_flight.map_or(FreeFence::Immediate, FreeFence::OnStream);
            cache.free_mut(slot, slot_fence).map_err(map_cache_err)?;
        }
        drop(lease.shared_chain);
        Ok(())
    }

    /// Retires a completed [`Lease`] at `final_len`, freezing used full pages, partial tail page,
    /// and any per-sequence slot zero-copy in place into a [`Checkpoint`] and freeing unused
    /// trailing mutable pages.
    pub fn retire(
        &self,
        cache: &mut VeriCache,
        mut lease: Lease,
        final_len: usize,
        stream: Option<StreamId>,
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
        if self.config.has_per_seq() && final_len != lease.filled_len {
            return Err(PoolError::PerSeqTruncationForbidden {
                requested_len: final_len,
                exact_len: lease.filled_len,
            });
        }

        let tpp = self.config.tokens_per_page() as usize;
        let (full_pages, rem) = if self.is_unpaged() {
            (0, 0)
        } else {
            (final_len / tpp, final_len % tpp)
        };
        let used_pages = self.pages_for_tokens(final_len);
        let written_end_page = self.pages_for_tokens(lease.filled_len);
        let effective_in_flight = stream.or(lease.in_flight_stream);
        let per_seq_digest = lease.current_prefix_digest();

        let (chain, sealed_hasher, partial_tail_tokens) = if self.is_unpaged() {
            (None, lease.sealed_hasher.clone(), Vec::new())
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
                let page_fence = if base_idx + rel < written_end_page {
                    effective_in_flight.map_or(FreeFence::Immediate, FreeFence::OnStream)
                } else {
                    FreeFence::Immediate
                };
                rel += 1;
                cache.free_mut(page, page_fence).map_err(map_cache_err)?;
            }
            (truncated_chain, hasher, tail_toks)
        } else {
            self.seal_full_pages_up_to(cache, &mut lease, full_pages, stream)?;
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
                let outcome = match freeze_block(cache, tail_page, key, stream) {
                    Ok(out) => out,
                    Err((err, returned)) => {
                        let _ = cache.free_mut(
                            returned,
                            effective_in_flight.map_or(FreeFence::Immediate, FreeFence::OnStream),
                        );
                        return Err(map_cache_err(err));
                    }
                };
                chain = Some(PageNode::new(outcome.block, partial_tokens.clone(), chain));
                partial_tokens
            } else {
                Vec::new()
            };

            let mut abs_idx = used_pages;
            while let Some(page) = lease.reserved.pop_front() {
                let page_fence = if abs_idx < written_end_page {
                    effective_in_flight.map_or(FreeFence::Immediate, FreeFence::OnStream)
                } else {
                    FreeFence::Immediate
                };
                abs_idx += 1;
                cache.free_mut(page, page_fence).map_err(map_cache_err)?;
            }
            (chain, lease.sealed_hasher.clone(), tail_toks)
        };

        let slot = if let Some(old_slot) = lease.slot.take() {
            let per_seq_key = self
                .namespace
                .derive_per_seq_key(per_seq_digest, final_len as u64);
            match freeze_block(cache, old_slot, per_seq_key, effective_in_flight) {
                Ok(outcome) => Some(outcome.block),
                Err((err, returned)) => {
                    let _ = cache.free_mut(
                        returned,
                        effective_in_flight.map_or(FreeFence::Immediate, FreeFence::OnStream),
                    );
                    return Err(map_cache_err(err));
                }
            }
        } else {
            None
        };

        Ok(Checkpoint {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page(),
            token_len: final_len,
            chain,
            slot,
            sealed_hasher,
            partial_tail_tokens,
        })
    }
}

/// Captures a tenant-scoped immutable [`Checkpoint`] at `lease.filled_len()`.
pub fn checkpoint_for_tenant(
    pool: &Pool,
    cache: &mut VeriCache,
    tenant: TenantId,
    lease: &mut Lease,
    stream: Option<StreamId>,
) -> Result<(Checkpoint, CopyPlan), PoolError> {
    pool.checkpoint_for_tenant_impl(cache, tenant, lease, stream)
}

/// Retires a completed [`Lease`] at `final_len` (preserving each mutable block's owning `TenantId`).
pub fn retire_for_tenant(
    pool: &Pool,
    cache: &mut VeriCache,
    lease: Lease,
    final_len: usize,
    stream: Option<StreamId>,
) -> Result<Checkpoint, PoolError> {
    pool.retire(cache, lease, final_len, stream)
}

/// Zero-copy O(1) speculative rewind of unsealed paged tokens back to `target_len`
/// (`lease.frozen_tokens() <= target_len <= lease.filled_len()`).
///
/// Rejects truncating into already-frozen prefix pages or unpaged `PerSeq`-only leases
/// (use [`snapshot_per_seq_scratch`] / [`restore_per_seq_scratch`] for recurrent scratch rollback).
pub fn rewind_unsealed(lease: &mut Lease, target_len: usize) -> Result<(), PoolError> {
    if lease.unpaged {
        return Err(PoolError::PerSeqTruncationForbidden {
            requested_len: target_len,
            exact_len: lease.filled_len,
        });
    }
    let frozen = lease.frozen_tokens();
    if target_len < frozen {
        return Err(PoolError::FrozenPosition {
            pos: target_len,
            frozen_tokens: frozen,
        });
    }
    if target_len > lease.filled_len {
        return Err(PoolError::InvalidLength {
            detail: format!(
                "rewind target_len ({target_len}) exceeds lease filled_len ({})",
                lease.filled_len
            ),
        });
    }
    let keep_unsealed = target_len.saturating_sub(frozen);
    lease.unsealed_tokens.truncate(keep_unsealed);
    lease.filled_len = target_len;
    Ok(())
}

/// Anonymous uncataloged `PerSeq` scratch snapshot for O(1) speculative MTP rollback with
/// zero `VeriCache` catalog churn.
#[must_use]
#[derive(Debug)]
pub struct ScratchSnapshot {
    pool_id: u64,
    saved_slot: MutBlock,
    saved_filled_len: usize,
    saved_hasher: PrefixHasher,
    saved_unsealed_tokens: Vec<u32>,
    copy_fence: Option<EventFence>,
}

impl ScratchSnapshot {
    /// Logical token length captured by this scratch snapshot.
    pub fn filled_len(&self) -> usize {
        self.saved_filled_len
    }

    /// Physical `PER_SEQ_ARENA` slot ID holding the scratch backup.
    pub fn slot_index(&self) -> u32 {
        self.saved_slot.slot_index()
    }

    /// Optional completion fence guarding the async scratch backup copy.
    pub fn copy_fence(&self) -> Option<EventFence> {
        self.copy_fence.clone()
    }
}

/// Allocates one anonymous `PER_SEQ_ARENA` scratch slot and copies `lease`'s active `PerSeq`
/// state into it via `VeriCache::copy_mut_to_mut_async` (zero catalog insertion).
pub fn snapshot_per_seq_scratch(
    pool: &Pool,
    cache: &mut VeriCache,
    lease: &Lease,
    stream: Option<StreamId>,
) -> Result<ScratchSnapshot, PoolError> {
    pool.check_pool_id(lease.pool_id)?;
    let Some(ref active_slot) = lease.slot else {
        return Err(PoolError::InvalidConfig {
            detail: "cannot snapshot PerSeq scratch on a lease without a PerSeq slot".to_owned(),
        });
    };
    let tier = hot_tier(cache, PER_SEQ_ARENA);
    let mut backup = cache
        .alloc_mut_for_tenant(active_slot.tenant(), PER_SEQ_ARENA, tier)
        .map_err(|err| {
            if is_tier_full(&err) {
                pool.make_busy(cache, 0, 1)
            } else {
                map_cache_err(err)
            }
        })?;
    let effective_stream = stream.or(lease.in_flight_stream);
    backup.set_drop_fence(effective_stream);
    let copy_fence = match cache.copy_mut_to_mut_async(active_slot, &backup, effective_stream) {
        Ok(f) => f,
        Err(err) => {
            let _ = cache.free_mut(backup, FreeFence::Immediate);
            return Err(map_cache_err(err));
        }
    };
    Ok(ScratchSnapshot {
        pool_id: pool.id(),
        saved_slot: backup,
        saved_filled_len: lease.filled_len,
        saved_hasher: lease.sealed_hasher.clone(),
        saved_unsealed_tokens: lease.unsealed_tokens.clone(),
        copy_fence,
    })
}

/// Restores `lease` to `snapshot` via O(1) `MutBlock` slot swap (zero D2D copy on rollback!),
/// freeing the discarded speculative slot behind `in_flight` and rewinding unsealed paged tokens.
pub fn restore_per_seq_scratch(
    pool: &Pool,
    cache: &mut VeriCache,
    lease: &mut Lease,
    snapshot: ScratchSnapshot,
    in_flight: Option<StreamId>,
) -> Result<Option<EventFence>, PoolError> {
    pool.check_pool_id(lease.pool_id)?;
    pool.check_pool_id(snapshot.pool_id)?;
    let frozen = lease.frozen_tokens();
    if !lease.unpaged && snapshot.saved_filled_len < frozen {
        let _ = cache.free_mut(snapshot.saved_slot, FreeFence::Immediate);
        return Err(PoolError::FrozenPosition {
            pos: snapshot.saved_filled_len,
            frozen_tokens: frozen,
        });
    }
    let effective_stream = in_flight.or(lease.in_flight_stream);
    let mut restored_slot = snapshot.saved_slot;
    restored_slot.set_drop_fence(effective_stream);
    if let Some(old_slot) = lease.slot.replace(restored_slot) {
        let fence = effective_stream.map_or(FreeFence::Immediate, FreeFence::OnStream);
        cache.free_mut(old_slot, fence).map_err(map_cache_err)?;
    }
    lease.filled_len = snapshot.saved_filled_len;
    lease.sealed_hasher = snapshot.saved_hasher;
    lease.unsealed_tokens = snapshot.saved_unsealed_tokens;
    Ok(snapshot.copy_fence)
}

/// Discards an unneeded [`ScratchSnapshot`] (when all speculative tokens are accepted).
pub fn discard_per_seq_scratch(
    cache: &mut VeriCache,
    snapshot: ScratchSnapshot,
    in_flight: Option<StreamId>,
) -> Result<(), PoolError> {
    let fence = in_flight.map_or(FreeFence::Immediate, FreeFence::OnStream);
    cache
        .free_mut(snapshot.saved_slot, fence)
        .map_err(map_cache_err)
}
