//! Multi-tier prefix hydration combining local [`Checkpoint`] reuse with `VeriCache` promotion
//! across [`PAGED_ARENA`] and [`PER_SEQ_ARENA`].

use vericache::{
    ArenaId, BlockRef, BlockState, CacheError, EvictMode, MutBlock, ObjectKey, StreamId, TierKind,
    TransferOpts, VeriCache,
};

use crate::keys::{PrefixHasher, prefix_hash};
use crate::spec::{PAGED_ARENA, PER_SEQ_ARENA};

use super::lease::{Checkpoint, Lease, PageNode};
use super::types::{CopyPlan, Denied, HydrateResult, PoolError, is_tier_full, map_cache_err};
use super::{Pool, hot_tier};

/// Promotes a single locally resident `key` in `arena` onto the arena's hot tier (`Gpu` when
/// configured, else `Dram`), returning `(BlockRef, origin_tier)`.
///
/// Never performs hidden eviction of pre-existing entries. For 2-hop `Nvme -> Dram -> Gpu`
/// staging, unlinks ONLY the transient `Dram` block staged by this call once H2D DMA has
/// been enqueued (mirroring `StagePipeline::drop_dram_after_h2d`), so tight DRAM staging
/// budgets can stream arbitrary numbers of NVMe pages without LRU thrashing.
fn promote_key_to_hot(
    cache: &mut VeriCache,
    arena: ArenaId,
    key: ObjectKey,
    stream: Option<StreamId>,
) -> Result<Option<(BlockRef, TierKind)>, CacheError> {
    let hot = hot_tier(cache, arena);
    let presence = cache.locate(arena, key);

    // 1. Already resident (Published or Sealing) on hot tier: O(1) zero-copy pin.
    if presence.has_live_on(hot)
        && let Some(block) = cache.pin(arena, key, hot)?
    {
        return Ok(Some((block, hot)));
    }

    let opts = stream.map(TransferOpts::on_stream).unwrap_or_default();

    // 2. 1-hop Dram -> Gpu promotion.
    if hot == TierKind::Gpu && presence.has_published_on(TierKind::Dram) {
        let out = cache.copy_to_tier_async(arena, key, TierKind::Dram, TierKind::Gpu, &opts)?;
        return Ok(Some((out.block, TierKind::Dram)));
    }

    // 3. NVMe -> Dram (1-hop on CPU) or NVMe -> Dram -> Gpu (2-hop on GPU).
    if presence.has_published_on(TierKind::Nvme) {
        let dram_out = loop {
            match cache.copy_to_tier_async(
                arena,
                key,
                TierKind::Nvme,
                TierKind::Dram,
                &TransferOpts::new(),
            ) {
                Ok(out) => break out,
                Err(err @ CacheError::TierFull { .. }) => {
                    // Only wait if previously staged DRAM blocks are sealing or unpinned-draining
                    // (waiting on hardware retirement, not pinned by a caller-held BlockRef).
                    if !cache.has_reclaimable_in_flight(arena, TierKind::Dram) {
                        return Err(err);
                    }
                    cache.poll()?;
                    std::hint::spin_loop();
                }
                Err(err) => return Err(err),
            }
        };

        while dram_out.block.state() == BlockState::Sealing {
            cache.poll()?;
            std::hint::spin_loop();
        }
        if dram_out.block.state() != BlockState::Published {
            return Err(CacheError::Busy {
                detail: format!(
                    "NVMe -> DRAM staging failed for arena {} key {:?}",
                    arena.0, key
                ),
            });
        }

        if hot == TierKind::Dram {
            return Ok(Some((dram_out.block, TierKind::Nvme)));
        }

        let staged_by_us = !dram_out.deduplicated;
        match cache.copy_to_tier_async(arena, key, TierKind::Dram, TierKind::Gpu, &opts) {
            Ok(gpu_out) => {
                // Drop our pin on a transient DRAM staging block we allocated and unlink it so
                // H2D read tickets reclaim it automatically once DMA finishes without disturbing
                // any pre-existing DRAM resident.
                drop(dram_out.block);
                if staged_by_us {
                    let _ = cache.evict(arena, key, TierKind::Dram, EvictMode::Unlink);
                }
                return Ok(Some((gpu_out.block, TierKind::Nvme)));
            }
            Err(err) => {
                drop(dram_out.block);
                if staged_by_us {
                    let _ = cache.evict(arena, key, TierKind::Dram, EvictMode::IfUnpinned);
                }
                return Err(err);
            }
        }
    }

    Ok(None)
}

impl Pool {
    /// Hydrates the longest contiguous cached prefix of `prompt_tokens[..max_hydrate_tokens]`
    /// by combining zero-copy local [`Checkpoint`] reuse with `VeriCache` multi-tier promotion
    /// across [`PAGED_ARENA`] and [`PER_SEQ_ARENA`], then allocates writable capacity up to
    /// `target_tokens`.
    pub fn hydrate_from_cache(
        &self,
        cache: &mut VeriCache,
        local_prefix: Option<(&Checkpoint, usize)>,
        prompt_tokens: &[u32],
        max_hydrate_tokens: usize,
        target_tokens: usize,
        stream: Option<StreamId>,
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

        let tpp = self.config.tokens_per_page() as usize;
        let (mut shared_chain, local_prefix_pages, local_exact_tail, local_exact_slot, local_len) =
            match local_prefix {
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
                    let tail_node = if exact_match
                        && !self.is_unpaged()
                        && !local_prefix_len.is_multiple_of(tpp)
                    {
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
                    let slot_block = if exact_match { ckpt.slot.clone() } else { None };
                    (
                        PageNode::ancestor_at_depth(&ckpt.chain, full),
                        full,
                        tail_node,
                        slot_block,
                        local_prefix_len,
                    )
                }
                None => (None, 0, None, None, 0),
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
        let cap_pages = self.effective_total_pages(cache);
        let usable_slots = self.effective_usable_slots(cache);
        if total_pages > cap_pages || usize::from(self.config.has_per_seq()) > usable_slots {
            return Err(PoolError::Denied(Denied::ExceedsPool {
                requested_pages: total_pages,
                total_pages: cap_pages,
                needed_slots: usize::from(self.config.has_per_seq()),
                usable_slots,
            }));
        }

        let mut shared_pages = local_prefix_pages;
        let mut cache_hit_pages = 0usize;
        let mut hit_tiers = Vec::new();
        let mut copy_plan = CopyPlan::default();

        if !self.is_unpaged() && local_exact_tail.is_none() && local_prefix_pages < max_full_pages {
            // Precompute all candidate full-page keys and probe local residency in a single batch
            // so we promote hot-tier pages first (GPU -> DRAM -> NVMe). Promoting DRAM hits before
            // NVMe hits prevents NVMe staging from competing with unread DRAM prefix pages under
            // tight DRAM budgets.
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
            let mut presences = Vec::with_capacity(keys.len());
            cache.locate_batch(PAGED_ARENA, &keys, &mut presences);
            let local_hit_count = presences
                .iter()
                .take_while(|p| p.hottest_local().is_some())
                .count();

            let mut order: Vec<usize> = (0..local_hit_count).collect();
            order.sort_by_key(|&idx| {
                let rank: u8 = match presences[idx].hottest_local() {
                    Some(TierKind::Gpu) => 0,
                    Some(TierKind::Dram) => 1,
                    Some(TierKind::Nvme) => 2,
                    None => 3,
                };
                (rank, idx)
            });

            let mut promoted: Vec<Option<(BlockRef, TierKind)>> = vec![None; local_hit_count];
            for idx in order {
                match promote_key_to_hot(cache, PAGED_ARENA, candidates[idx].key, stream) {
                    Ok(Some(hit)) => {
                        promoted[idx] = Some(hit);
                    }
                    Ok(None) => {}
                    Err(err) => {
                        drop(promoted);
                        drop(shared_chain);
                        if is_tier_full(&err) {
                            let need_slots = if self.config.has_per_seq() {
                                usable_slots.min(2)
                            } else {
                                0
                            };
                            return Err(self.make_busy(
                                cache,
                                total_pages.saturating_sub(shared_pages),
                                need_slots,
                            ));
                        }
                        return Err(map_cache_err(err));
                    }
                }
            }

            for (idx, hit_opt) in promoted.into_iter().enumerate() {
                let Some((block, origin_tier)) = hit_opt else {
                    break;
                };
                if let Some(fence) = block.ready_fence() {
                    copy_plan.wait_events.push(fence);
                }
                shared_chain = Some(PageNode::new(
                    block,
                    candidates[idx].tokens.to_vec(),
                    shared_chain,
                ));
                hasher = candidates[idx].hasher.clone();
                shared_pages += 1;
                cache_hit_pages += 1;
                hit_tiers.push(Some(origin_tier));
            }
        }

        // Hydrate PerSeq state natively on PER_SEQ_ARENA when configured.
        let mut resolved_per_seq_block: Option<BlockRef> = None;
        let mut per_seq_hit_tier: Option<TierKind> = None;
        let mut effective_local_prefix_pages = local_prefix_pages;
        let mut hydrated_tokens = if local_exact_tail.is_some() || self.is_unpaged() {
            local_len
        } else {
            shared_pages * tpp
        };

        if self.config.has_per_seq() {
            if let Some(local_slot) = local_exact_slot {
                per_seq_hit_tier = Some(hot_tier(cache, PER_SEQ_ARENA));
                resolved_per_seq_block = Some(local_slot);
                if self.is_unpaged() && local_len > 0 {
                    hasher = PrefixHasher::new();
                    hasher.update_tokens(&prompt_tokens[..local_len]);
                }
            } else if self.is_unpaged() {
                // Hydrating a cached PerSeq snapshot requires 2 usable slots simultaneously
                // (1 pinned source snapshot + 1 mutable destination slot for D2D copy).
                if max_hydrate_tokens > 0 && usable_slots >= 2 {
                    let digest = prefix_hash(&prompt_tokens[..max_hydrate_tokens]);
                    let key = self
                        .namespace
                        .derive_per_seq_key(digest, max_hydrate_tokens as u64);
                    match promote_key_to_hot(cache, PER_SEQ_ARENA, key, stream) {
                        Ok(Some((blk, tier))) => {
                            resolved_per_seq_block = Some(blk);
                            per_seq_hit_tier = Some(tier);
                            hydrated_tokens = max_hydrate_tokens;
                            hasher = PrefixHasher::new();
                            hasher.update_tokens(&prompt_tokens[..max_hydrate_tokens]);
                        }
                        Ok(None) => {
                            hydrated_tokens = 0;
                        }
                        Err(err) => {
                            drop(shared_chain);
                            if is_tier_full(&err) {
                                return Err(self.make_busy(cache, 0, 2));
                            }
                            return Err(map_cache_err(err));
                        }
                    }
                }
            } else if shared_pages > 0 {
                // Hybrid Paged + PerSeq: compute every page-boundary digest once in O(N) via a
                // streaming `PrefixHasher` and probe `PER_SEQ_ARENA` in a single batch so KV and
                // recurrent state stay at the exact same token boundary without O(P^2) re-hashing.
                let mut matched_k: Option<(usize, PrefixHasher)> = None;
                if usable_slots >= 2 {
                    let mut boundary_hashers = Vec::with_capacity(shared_pages);
                    let mut boundary_keys = Vec::with_capacity(shared_pages);
                    let mut stream_hasher = PrefixHasher::new();
                    for k in 1..=shared_pages {
                        let start = (k - 1) * tpp;
                        let end = k * tpp;
                        stream_hasher.update_tokens(&prompt_tokens[start..end]);
                        let key = self
                            .namespace
                            .derive_per_seq_key(stream_hasher.digest(), end as u64);
                        boundary_keys.push(key);
                        boundary_hashers.push(stream_hasher.clone());
                    }
                    let mut per_seq_presences = Vec::with_capacity(boundary_keys.len());
                    cache.locate_batch(PER_SEQ_ARENA, &boundary_keys, &mut per_seq_presences);

                    for idx in (0..shared_pages).rev() {
                        if per_seq_presences[idx].hottest_local().is_some() {
                            match promote_key_to_hot(
                                cache,
                                PER_SEQ_ARENA,
                                boundary_keys[idx],
                                stream,
                            ) {
                                Ok(Some((blk, tier))) => {
                                    resolved_per_seq_block = Some(blk);
                                    per_seq_hit_tier = Some(tier);
                                    matched_k = Some((idx + 1, boundary_hashers[idx].clone()));
                                    break;
                                }
                                Ok(None) => {}
                                Err(err) => {
                                    drop(shared_chain);
                                    if is_tier_full(&err) {
                                        return Err(self.make_busy(
                                            cache,
                                            total_pages.saturating_sub(shared_pages),
                                            2,
                                        ));
                                    }
                                    return Err(map_cache_err(err));
                                }
                            }
                        }
                    }
                }

                if let Some((k, matched_hasher)) = matched_k {
                    if k < shared_pages {
                        shared_chain = PageNode::ancestor_at_depth(&shared_chain, k);
                        effective_local_prefix_pages = effective_local_prefix_pages.min(k);
                        cache_hit_pages = k.saturating_sub(effective_local_prefix_pages);
                        hit_tiers.truncate(cache_hit_pages);
                        shared_pages = k;
                        hasher = matched_hasher;
                    }
                    hydrated_tokens = k * tpp;
                } else {
                    // No matching PerSeq checkpoint exists: fall back cleanly to fresh token 0
                    // so hybrid recurrent models never run with mismatched KV + zeroed recurrent state.
                    shared_chain = None;
                    shared_pages = 0;
                    effective_local_prefix_pages = 0;
                    cache_hit_pages = 0;
                    hit_tiers.clear();
                    copy_plan.wait_events.clear();
                    hasher = PrefixHasher::new();
                    hydrated_tokens = 0;
                }
            }
        }

        let needed_writable = total_pages.saturating_sub(shared_pages);
        let (reserved, slot) = match self.reserve_atomic(
            cache,
            total_pages,
            needed_writable,
            usize::from(self.config.has_per_seq()),
            self.config.has_per_seq(),
        ) {
            Ok(pair) => pair,
            Err(err) => {
                drop(resolved_per_seq_block);
                drop(shared_chain);
                return Err(err);
            }
        };

        let mut page_table = Vec::with_capacity(total_pages);
        if let Some(ref node) = shared_chain {
            page_table.extend(node.collect_pages());
        }
        page_table.extend(reserved.iter().map(MutBlock::slot_index));

        let unsealed_tokens = if let Some(ref tail_node) = local_exact_tail
            && hydrated_tokens == local_len
        {
            let dst_tail = page_table[shared_pages];
            copy_plan.page_copies.push((tail_node.page_id(), dst_tail));
            copy_plan.pinned_sources.push(tail_node.block.clone());
            if let Some(fence) = tail_node.ready_fence() {
                copy_plan.wait_events.push(fence);
            }
            prompt_tokens[shared_pages * tpp..local_len].to_vec()
        } else {
            Vec::new()
        };

        if let Some(ref dst_slot) = slot {
            if let Some(src_block) = resolved_per_seq_block {
                copy_plan.slot_copy = Some((src_block.slot_index(), dst_slot.slot_index()));
                if let Some(fence) = src_block.ready_fence() {
                    copy_plan.wait_events.push(fence);
                }
                copy_plan.pinned_sources.push(src_block);
            } else {
                copy_plan.zero_slots.push(dst_slot.slot_index());
            }
        }

        let lease = Lease {
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page(),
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
            local_prefix_pages: effective_local_prefix_pages,
            cache_hit_pages,
            hit_tiers,
            per_seq_hit_tier,
        })
    }
}
