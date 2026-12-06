//! Multi-tier prefix hydration combining local [`Checkpoint`] reuse with `VeriCache` promotion.

use vericache::{ComputeStreamId, HitLocation, ObjectKey, PageLease, PageLedger, ReservedPage};

use crate::keys::PrefixHasher;

use super::Pool;
use super::lease::{Checkpoint, Lease, PageNode};
use super::types::{CopyPlan, Denied, HydrateResult, PoolError, map_cache_err};

impl Pool {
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
