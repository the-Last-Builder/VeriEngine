//! Pure-CPU active state pool delegating both paged frames ([`PAGED_ARENA`]) and per-sequence
//! recurrent slots ([`PER_SEQ_ARENA`]) directly to [`vericache::VeriCache`] (strict 1 logical
//! block = 1 physical storage frame, zero hidden eviction).

pub(crate) mod hydrate;
mod lease;
mod lifecycle;
#[cfg(test)]
mod tests;
pub(crate) mod types;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use vericache::{
    ArenaId, CacheError, EvictMode, FreeFence, MutBlock, ObjectKey, PollReport, PublishOutcome,
    SealMode, StreamId, TenantId, TierKind, VeriCache,
};

use crate::keys::{KeyNamespace, MediaSpan, PrefixHasher};
use crate::pd::{PdPoolState, PendingRevoke};
use crate::spec::{PAGED_ARENA, PER_SEQ_ARENA};

#[cfg(test)]
pub(crate) use hydrate::{HydrateRequest, HydrateStep, begin_hydrate, poll_hydrate};
pub use lease::{Checkpoint, Lease, PageNode};
pub use types::{CopyPlan, Denied, HydrateResult, NULL_SLOT_ID, PoolConfig, PoolError, PoolStats};

use types::{is_tier_full, map_cache_err};

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

// ============================================================================
// Unified Multi-Arena State Pool Backed Directly by VeriCache
// ============================================================================

/// Pure-CPU host bookkeeping pool delegating both paged frames and per-sequence slots directly
/// to `VeriCache` without hidden eviction or wall-clock dependencies.
#[must_use]
pub struct Pool {
    id: u64,
    config: PoolConfig,
    namespace: KeyNamespace,
    pub(crate) pd_state: Mutex<PdPoolState>,
    pub(crate) deferred_revokes: Arc<Mutex<Vec<PendingRevoke>>>,
}

pub(super) fn hot_tier(cache: &VeriCache, arena: ArenaId) -> TierKind {
    if cache.tier_stats(arena, TierKind::Gpu).is_some() {
        TierKind::Gpu
    } else {
        TierKind::Dram
    }
}

pub(super) fn freeze_block(
    cache: &mut VeriCache,
    block: MutBlock,
    key: ObjectKey,
    stream: Option<StreamId>,
) -> Result<PublishOutcome, (CacheError, Option<MutBlock>)> {
    match stream {
        Some(s) => cache.freeze_async(block, key, s, SealMode::InsertIfAbsent),
        None => cache.freeze_sync(block, key, SealMode::InsertIfAbsent),
    }
}

impl Pool {
    /// Creates a new active pool configured with `config` and content-key `namespace`.
    pub fn new(config: PoolConfig, namespace: KeyNamespace) -> Result<Self, PoolError> {
        config.validate()?;
        Ok(Self {
            id: NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed),
            config,
            namespace,
            pd_state: Mutex::new(PdPoolState::default()),
            deferred_revokes: Arc::new(Mutex::new(Vec::new())),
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

    /// Content-addressed key namespace used when freezing and hydrating pages and slots.
    pub fn namespace(&self) -> &KeyNamespace {
        &self.namespace
    }

    /// Monotonic weight epoch scoping all content-addressed keys derived by this pool.
    #[must_use]
    pub const fn weight_epoch(&self) -> u64 {
        self.namespace.weight_epoch()
    }

    /// Advances the pool's monotonic weight epoch to `new_epoch` (`new_epoch > current`),
    /// unlinking all resident blocks across [`PAGED_ARENA`] and [`PER_SEQ_ARENA`] on every local
    /// tier (`Gpu`, `Dram`, `Nvme`) for every tenant and reclaiming newly retired slots.
    ///
    /// Pinned blocks (for example active RDMA P/D exports) are unlinked safely without aborting
    /// the epoch transition and reclaim automatically once unpinned.
    pub fn set_weight_epoch(
        &mut self,
        cache: &mut VeriCache,
        new_epoch: u64,
    ) -> Result<usize, PoolError> {
        let current = self.namespace.weight_epoch();
        if new_epoch <= current {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "weight_epoch must advance monotonically: requested {new_epoch}, current {current}"
                ),
            });
        }
        let arenas = [PAGED_ARENA, PER_SEQ_ARENA];
        let tiers = [TierKind::Gpu, TierKind::Dram, TierKind::Nvme];
        let mut unlinked = 0usize;
        let mut entries = Vec::new();
        for arena in arenas {
            for tier in tiers {
                if cache.tier_stats(arena, tier).is_none() {
                    continue;
                }
                entries.clear();
                cache.snapshot_resident(arena, tier, &mut entries);
                for entry in &entries {
                    match cache.evict_for_tenant(
                        entry.tenant,
                        arena,
                        entry.key,
                        tier,
                        EvictMode::Unlink,
                    ) {
                        Ok(()) => unlinked = unlinked.saturating_add(1),
                        Err(CacheError::Pinned { .. } | CacheError::NotFound { .. }) => {}
                        Err(err) => return Err(map_cache_err(err)),
                    }
                }
            }
        }
        let _ = self.poll(cache)?;
        for arena in arenas {
            for tier in tiers {
                if cache.tier_stats(arena, tier).is_some() {
                    let _ = cache.reclaim(arena, tier, usize::MAX);
                }
            }
        }
        self.namespace = self.namespace.clone().with_weight_epoch(new_epoch);
        Ok(unlinked)
    }

    /// Total published and sealing cached blocks across [`PAGED_ARENA`] and [`PER_SEQ_ARENA`] on
    /// `tier`.
    #[must_use]
    pub fn cached_tier_blocks(&self, cache: &VeriCache, tier: TierKind) -> usize {
        let mut total = 0usize;
        for arena in [PAGED_ARENA, PER_SEQ_ARENA] {
            if let Some(stats) = cache.tier_stats(arena, tier) {
                total = total
                    .saturating_add(usize::try_from(stats.published_blocks).unwrap_or(usize::MAX))
                    .saturating_add(usize::try_from(stats.sealing_blocks).unwrap_or(usize::MAX));
            }
        }
        total
    }

    /// Returns current capacity and free counts across [`PAGED_ARENA`] and [`PER_SEQ_ARENA`].
    pub fn stats(&self, cache: &VeriCache) -> PoolStats {
        let (total_pages, free_pages) = if self.is_unpaged() {
            (0, 0)
        } else {
            let tier = hot_tier(cache, PAGED_ARENA);
            let stats = cache.tier_stats(PAGED_ARENA, tier);
            let total = stats.map_or(0, |s| {
                self.config
                    .total_pages()
                    .min(s.total_blocks.saturating_sub(s.reserved_prefix_blocks))
                    as usize
            });
            let free = stats.map_or(0, |s| s.free_blocks as usize);
            (total, free)
        };

        let (usable_slots, free_slots, quarantined_slots) = if !self.config.has_per_seq() {
            (0, 0, 0)
        } else {
            let tier = hot_tier(cache, PER_SEQ_ARENA);
            let stats = cache.tier_stats(PER_SEQ_ARENA, tier);
            let usable = stats.map_or(0, |s| {
                self.config
                    .usable_slots()
                    .min(s.total_blocks.saturating_sub(s.reserved_prefix_blocks))
                    as usize
            });
            let free = stats.map_or(0, |s| s.free_blocks as usize);
            let quarantined = stats.map_or(0, |s| s.draining_blocks as usize);
            (usable, free, quarantined)
        };

        PoolStats {
            total_pages,
            free_pages,
            usable_slots,
            free_slots,
            quarantined_slots,
        }
    }

    /// Polls `cache` to retire in-flight writes/fences, drain RDMA P/D capability grants and
    /// deferred `LOCAL_INV` revocations, and reclaim draining pages and slots.
    pub fn poll(&self, cache: &mut VeriCache) -> Result<PollReport, PoolError> {
        let rep = cache.poll().map_err(map_cache_err)?;
        self.drain_pd_state(cache);
        Ok(rep)
    }

    /// Computes pages required to hold `tokens` tokens (`0` for unpaged per-sequence-only pools).
    #[must_use]
    pub fn pages_for_tokens(&self, tokens: usize) -> usize {
        if self.config.total_pages() == 0 {
            0
        } else {
            tokens.div_ceil(self.config.tokens_per_page() as usize)
        }
    }

    /// Metadata-only local tier probe for the longest contiguous hydratable full-page prefix of
    /// `prompt_tokens[..max_tokens.min(prompt_tokens.len())]` across [`PAGED_ARENA`] (and aligned
    /// [`PER_SEQ_ARENA`] checkpoints when `has_per_seq` is enabled), triggering zero data movement.
    ///
    /// Returns one [`TierKind`] per contiguous full page that [`Pool::hydrate_from_cache`] can
    /// reuse from local storage tiers (`Gpu`, `Dram`, `Nvme`).
    #[must_use]
    pub fn probe_prefix(
        &self,
        cache: &VeriCache,
        prompt_tokens: &[u32],
        max_tokens: usize,
    ) -> Vec<TierKind> {
        self.probe_prefix_with_media(cache, prompt_tokens, &[], max_tokens)
    }

    /// Multimodal-aware variant of [`Self::probe_prefix`] folding `media_spans` into every token
    /// position's prefix hash so identical placeholder token IDs carrying distinct media payloads
    /// never collide in `VeriCache`.
    #[must_use]
    pub fn probe_prefix_with_media(
        &self,
        cache: &VeriCache,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        max_tokens: usize,
    ) -> Vec<TierKind> {
        if self.is_unpaged() {
            return Vec::new();
        }
        let tpp = usize::try_from(self.config.tokens_per_page()).unwrap_or(1);
        let effective_tokens = max_tokens.min(prompt_tokens.len());
        let full_pages = effective_tokens / tpp;
        if full_pages == 0 {
            return Vec::new();
        }

        let mut hasher = PrefixHasher::new();
        let mut page_keys = Vec::with_capacity(full_pages);
        let mut digests = if self.config.has_per_seq() {
            Vec::with_capacity(full_pages)
        } else {
            Vec::new()
        };
        for page_idx in 0..full_pages {
            let start = page_idx * tpp;
            hasher.update_tokens_with_media(start, &prompt_tokens[start..start + tpp], media_spans);
            let digest = hasher.digest();
            page_keys.push(
                self.namespace
                    .derive_full_page_key(digest, u64::try_from(page_idx).unwrap_or(u64::MAX)),
            );
            if self.config.has_per_seq() {
                digests.push(digest);
            }
        }

        let paged_hits = crate::keys::probe_local(cache, PAGED_ARENA, &page_keys);
        let mut tiers: Vec<TierKind> = paged_hits
            .into_iter()
            .take_while(Option::is_some)
            .flatten()
            .collect();
        if tiers.is_empty() || !self.config.has_per_seq() {
            return tiers;
        }

        // Hybrid Paged + PerSeq: hydrating requires `usable_slots >= 2` and a matching PerSeq
        // checkpoint at some full-page boundary `k` in `1..=tiers.len()`.
        if self.effective_usable_slots(cache) < 2 {
            return Vec::new();
        }
        let per_seq_keys: Vec<ObjectKey> = digests[..tiers.len()]
            .iter()
            .enumerate()
            .map(|(idx, &digest)| {
                let boundary_len = u64::try_from((idx + 1) * tpp).unwrap_or(u64::MAX);
                self.namespace.derive_per_seq_key(digest, boundary_len)
            })
            .collect();
        let per_seq_hits = crate::keys::probe_local(cache, PER_SEQ_ARENA, &per_seq_keys);
        let matched_k = per_seq_hits
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, hit)| hit.is_some().then_some(idx + 1))
            .unwrap_or(0);
        tiers.truncate(matched_k);
        tiers
    }

    /// Metadata-only local tier probe returning EVERY valid hydratable prefix length `<= max_tokens`
    /// paired with its per-page [`TierKind`] vector, in strictly ascending token-length order.
    ///
    /// Multi-rank lockstep schedulers intersect these boundary sets across all workers so hybrid
    /// `Paged + PerSeq` pools never diverge on prefix length when ranks hold different checkpoints.
    #[must_use]
    pub fn probe_hydratable_boundaries(
        &self,
        cache: &VeriCache,
        prompt_tokens: &[u32],
        max_tokens: usize,
    ) -> Vec<(usize, Vec<TierKind>)> {
        self.probe_hydratable_boundaries_with_media(cache, prompt_tokens, &[], max_tokens)
    }

    /// Multimodal-aware variant of [`Self::probe_hydratable_boundaries`] folding `media_spans`
    /// into every token position's prefix hash.
    #[must_use]
    pub fn probe_hydratable_boundaries_with_media(
        &self,
        cache: &VeriCache,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        max_tokens: usize,
    ) -> Vec<(usize, Vec<TierKind>)> {
        let effective_tokens = max_tokens.min(prompt_tokens.len());
        if effective_tokens == 0 {
            return Vec::new();
        }
        if self.is_unpaged() {
            if !self.config.has_per_seq() || self.effective_usable_slots(cache) < 2 {
                return Vec::new();
            }
            let mut hasher = PrefixHasher::new();
            let mut out = Vec::new();
            for (idx, &tok) in prompt_tokens[..effective_tokens].iter().enumerate() {
                let len = idx + 1;
                hasher.update_tokens_with_media(idx, &[tok], media_spans);
                let key = self
                    .namespace
                    .derive_per_seq_key(hasher.digest(), u64::try_from(len).unwrap_or(u64::MAX));
                if let Some(tier) = crate::keys::probe_local(cache, PER_SEQ_ARENA, &[key])[0] {
                    out.push((len, vec![tier]));
                }
            }
            return out;
        }

        let tpp = usize::try_from(self.config.tokens_per_page()).unwrap_or(1);
        let full_pages = effective_tokens / tpp;
        if full_pages == 0 {
            return Vec::new();
        }
        let mut hasher = PrefixHasher::new();
        let mut page_keys = Vec::with_capacity(full_pages);
        let mut digests = if self.config.has_per_seq() {
            Vec::with_capacity(full_pages)
        } else {
            Vec::new()
        };
        for page_idx in 0..full_pages {
            let start = page_idx * tpp;
            hasher.update_tokens_with_media(start, &prompt_tokens[start..start + tpp], media_spans);
            let digest = hasher.digest();
            page_keys.push(
                self.namespace
                    .derive_full_page_key(digest, u64::try_from(page_idx).unwrap_or(u64::MAX)),
            );
            if self.config.has_per_seq() {
                digests.push(digest);
            }
        }
        let paged_hits = crate::keys::probe_local(cache, PAGED_ARENA, &page_keys);
        let tiers: Vec<TierKind> = paged_hits
            .into_iter()
            .take_while(Option::is_some)
            .flatten()
            .collect();
        if tiers.is_empty() {
            return Vec::new();
        }

        if !self.config.has_per_seq() {
            return (1..=tiers.len())
                .map(|k| (k * tpp, tiers[..k].to_vec()))
                .collect();
        }

        if self.effective_usable_slots(cache) < 2 {
            return Vec::new();
        }
        let per_seq_keys: Vec<ObjectKey> = digests[..tiers.len()]
            .iter()
            .enumerate()
            .map(|(idx, &digest)| {
                let boundary_len = u64::try_from((idx + 1) * tpp).unwrap_or(u64::MAX);
                self.namespace.derive_per_seq_key(digest, boundary_len)
            })
            .collect();
        let per_seq_hits = crate::keys::probe_local(cache, PER_SEQ_ARENA, &per_seq_keys);
        let mut boundaries = Vec::new();
        for (idx, hit) in per_seq_hits.iter().enumerate() {
            if hit.is_some() {
                let k = idx + 1;
                boundaries.push((k * tpp, tiers[..k].to_vec()));
            }
        }
        boundaries
    }

    pub(super) fn is_unpaged(&self) -> bool {
        self.config.total_pages() == 0
    }

    pub(super) fn effective_total_pages(&self, cache: &VeriCache) -> usize {
        if self.is_unpaged() {
            return 0;
        }
        let tier = hot_tier(cache, PAGED_ARENA);
        cache.tier_stats(PAGED_ARENA, tier).map_or(0, |s| {
            self.config
                .total_pages()
                .min(s.total_blocks.saturating_sub(s.reserved_prefix_blocks)) as usize
        })
    }

    pub(super) fn effective_usable_slots(&self, cache: &VeriCache) -> usize {
        if !self.config.has_per_seq() {
            return 0;
        }
        let tier = hot_tier(cache, PER_SEQ_ARENA);
        cache.tier_stats(PER_SEQ_ARENA, tier).map_or(0, |s| {
            self.config
                .usable_slots()
                .min(s.total_blocks.saturating_sub(s.reserved_prefix_blocks)) as usize
        })
    }

    pub(super) fn make_busy(
        &self,
        cache: &VeriCache,
        needed_pages: usize,
        needed_slots: usize,
    ) -> PoolError {
        let stats = self.stats(cache);
        PoolError::Denied(Denied::Busy {
            needed_pages,
            free_pages: stats.free_pages,
            needed_slots,
            free_slots: stats.free_slots,
            quarantined_slots: stats.quarantined_slots,
        })
    }

    pub(crate) fn check_pool_id(&self, actual_pool: u64) -> Result<(), PoolError> {
        if actual_pool != self.id {
            return Err(PoolError::PoolMismatch {
                expected_pool: self.id,
                actual_pool,
            });
        }
        Ok(())
    }

    /// Atomically allocates `needed_pages` from [`PAGED_ARENA`] and optionally 1 slot from
    /// [`PER_SEQ_ARENA`]. On any failure, rolls back every partial allocation immediately with
    /// zero leaks and maps `CacheError::TierFull` to [`Denied::Busy`] without hidden eviction.
    pub(super) fn reserve_atomic(
        &self,
        cache: &mut VeriCache,
        total_sequence_pages: usize,
        needed_pages: usize,
        total_sequence_slots: usize,
        need_slot: bool,
    ) -> Result<(VecDeque<MutBlock>, Option<MutBlock>), PoolError> {
        self.reserve_atomic_for_tenant(
            cache,
            TenantId::DEFAULT,
            total_sequence_pages,
            needed_pages,
            total_sequence_slots,
            need_slot,
        )
    }

    pub(super) fn reserve_atomic_for_tenant(
        &self,
        cache: &mut VeriCache,
        tenant: TenantId,
        total_sequence_pages: usize,
        needed_pages: usize,
        total_sequence_slots: usize,
        need_slot: bool,
    ) -> Result<(VecDeque<MutBlock>, Option<MutBlock>), PoolError> {
        let cap_pages = self.effective_total_pages(cache);
        let usable_slots = self.effective_usable_slots(cache);
        let needed_slots = usize::from(need_slot);
        let required_total_slots = total_sequence_slots.max(needed_slots);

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

        let slot = if need_slot {
            let slot_tier = hot_tier(cache, PER_SEQ_ARENA);
            match cache.alloc_mut_for_tenant(tenant, PER_SEQ_ARENA, slot_tier) {
                Ok(blk) => {
                    if blk.slot_index() == NULL_SLOT_ID {
                        let _ = cache.free_mut(blk, FreeFence::Immediate);
                        return Err(PoolError::CacheBridge {
                            detail: format!(
                                "PER_SEQ_ARENA returned reserved NULL_SLOT_ID ({NULL_SLOT_ID}); ensure reserved_prefix_blocks = 1"
                            ),
                        });
                    }
                    Some(blk)
                }
                Err(err) => {
                    if is_tier_full(&err) {
                        return Err(self.make_busy(cache, needed_pages, needed_slots));
                    }
                    return Err(map_cache_err(err));
                }
            }
        } else {
            None
        };

        let page_tier = hot_tier(cache, PAGED_ARENA);
        let mut reserved = VecDeque::with_capacity(needed_pages);
        for _ in 0..needed_pages {
            match cache.alloc_mut_for_tenant(tenant, PAGED_ARENA, page_tier) {
                Ok(page) => reserved.push_back(page),
                Err(err) => {
                    for p in reserved {
                        let _ = cache.free_mut(p, FreeFence::Immediate);
                    }
                    if let Some(s) = slot {
                        let _ = cache.free_mut(s, FreeFence::Immediate);
                    }
                    if is_tier_full(&err) {
                        return Err(self.make_busy(cache, needed_pages, needed_slots));
                    }
                    return Err(map_cache_err(err));
                }
            }
        }

        Ok((reserved, slot))
    }

    /// Allocates a fresh writable [`Lease`] with capacity for `initial_tokens` tokens.
    pub fn lease(
        &self,
        cache: &mut VeriCache,
        initial_tokens: usize,
    ) -> Result<(Lease, CopyPlan), PoolError> {
        let needed_pages = self.pages_for_tokens(initial_tokens);
        let (reserved, slot) = self.reserve_atomic(
            cache,
            needed_pages,
            needed_pages,
            usize::from(self.config.has_per_seq()),
            self.config.has_per_seq(),
        )?;
        let mut plan = CopyPlan::default();
        if let Some(ref owned) = slot {
            plan.zero_slots.push(owned.slot_index());
        }
        let page_table: Vec<u32> = reserved.iter().map(MutBlock::slot_index).collect();
        let lease = Lease {
            lease_id: lease::alloc_lease_id(),
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page(),
            unpaged: self.is_unpaged(),
            shared_chain: None,
            shared_pages: 0,
            reserved,
            page_table,
            slot,
            speculative_slot: None,
            filled_len: 0,
            sealed_hasher: PrefixHasher::new(),
            unsealed_tokens: Vec::new(),
            media_spans: Arc::from([]),
            in_flight_stream: None,
        };
        Ok((lease, plan))
    }

    /// Allocates a paged-only writable [`Lease`] with capacity for `initial_tokens` tokens
    /// without reserving a [`PER_SEQ_ARENA`] slot (intended for isolated CUDA Graph shape-bucketing
    /// padding leases whose padded rows pass `NULL_SLOT_ID = 0`).
    pub fn lease_paged_only(
        &self,
        cache: &mut VeriCache,
        initial_tokens: usize,
    ) -> Result<Lease, PoolError> {
        let needed_pages = self.pages_for_tokens(initial_tokens);
        let (reserved, slot) = self.reserve_atomic(cache, needed_pages, needed_pages, 0, false)?;
        let page_table: Vec<u32> = reserved.iter().map(MutBlock::slot_index).collect();
        Ok(Lease {
            lease_id: lease::alloc_lease_id(),
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page(),
            unpaged: self.is_unpaged(),
            shared_chain: None,
            shared_pages: 0,
            reserved,
            page_table,
            slot,
            speculative_slot: None,
            filled_len: 0,
            sealed_hasher: PrefixHasher::new(),
            unsealed_tokens: Vec::new(),
            media_spans: Arc::from([]),
            in_flight_stream: None,
        })
    }

    /// Allocates a writable [`Lease`] starting from a frozen [`Checkpoint`] at `prefix_len`,
    /// with total token capacity `target_tokens`.
    ///
    /// Full frozen pages within `prefix_len` are shared zero-copy via [`Arc<PageNode>`]
    /// (including `Sealing` local checkpoints). Any partial tail page or per-sequence slot is
    /// scheduled via [`CopyPlan`], carrying `wait_events` if the source block is `Sealing`.
    pub fn lease_from(
        &self,
        cache: &mut VeriCache,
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

        let tpp = self.config.tokens_per_page() as usize;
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
            cache,
            total_pages,
            needed_writable,
            usize::from(self.config.has_per_seq()),
            self.config.has_per_seq(),
        )?;

        let shared_chain = PageNode::ancestor_at_depth(&checkpoint.chain, full_pages);
        let mut page_table = Vec::with_capacity(total_pages);
        if let Some(ref node) = shared_chain {
            page_table.extend(node.collect_pages());
        }
        page_table.extend(reserved.iter().map(MutBlock::slot_index));

        let (sealed_hasher, unsealed_tokens) = if self.is_unpaged() {
            (checkpoint.sealed_hasher.clone(), Vec::new())
        } else if prefix_len == checkpoint.token_len {
            (
                checkpoint.sealed_hasher.clone(),
                checkpoint.partial_tail_tokens.clone(),
            )
        } else {
            let hasher = shared_chain.as_ref().map_or_else(PrefixHasher::new, |n| {
                n.compute_prefix_hasher_with_media(&checkpoint.media_spans)
            });
            let tail_toks = src_tail_node.as_ref().map_or_else(Vec::new, |n| {
                n.tokens()[..rem.min(n.tokens().len())].to_vec()
            });
            (hasher, tail_toks)
        };

        let mut plan = CopyPlan::default();
        if let Some(ref tail_node) = src_tail_node {
            let dst_tail = page_table[full_pages];
            plan.page_copies.push((tail_node.page_id(), dst_tail));
            plan.pinned_sources.push(tail_node.block.clone());
            if let Some(fence) = tail_node.ready_fence() {
                plan.wait_events.push(fence);
            }
        }
        if let Some(ref dst_slot) = slot {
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

        let lease = Lease {
            lease_id: lease::alloc_lease_id(),
            pool_id: self.id,
            tokens_per_page: self.config.tokens_per_page(),
            unpaged: self.is_unpaged(),
            shared_chain,
            shared_pages: full_pages,
            reserved,
            page_table,
            slot,
            speculative_slot: None,
            filled_len: prefix_len,
            sealed_hasher,
            unsealed_tokens,
            media_spans: Arc::clone(&checkpoint.media_spans),
            in_flight_stream: None,
        };
        Ok((lease, plan))
    }

    /// Extends an existing [`Lease`] so it holds capacity for at least `target_tokens` tokens.
    pub fn ensure_capacity(
        &self,
        cache: &mut VeriCache,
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
        let (new_reserved, _) = self.reserve_atomic(cache, target_pages, needed_pages, 0, false)?;
        for mut page in new_reserved {
            page.set_drop_fence(lease.in_flight_stream);
            lease.page_table.push(page.slot_index());
            lease.reserved.push_back(page);
        }
        Ok(())
    }

    /// Ensures `lease` has capacity for `extra_tokens` additional tokens beyond `lease.filled_len()`.
    pub fn grow(
        &self,
        cache: &mut VeriCache,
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
        self.ensure_capacity(cache, lease, target_tokens)
    }

    /// Non-destructively shrinks trailing untouched writable pages on `lease` back down to
    /// `target_capacity_pages`, immediately returning those blocks to `VeriCache`.
    ///
    /// Used for atomic cross-rank rollback when `grow_lease` / `ensure_capacity` fails with
    /// `Denied` on a sibling worker without discarding a live active request.
    pub fn shrink_reserved_to(
        &self,
        cache: &mut VeriCache,
        lease: &mut Lease,
        target_capacity_pages: usize,
    ) -> Result<(), PoolError> {
        self.check_pool_id(lease.pool_id)?;
        if self.is_unpaged() {
            return Ok(());
        }
        let min_required_pages = lease
            .shared_pages
            .max(self.pages_for_tokens(lease.filled_len));
        if target_capacity_pages < min_required_pages {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "target_capacity_pages ({target_capacity_pages}) is below active filled pages ({min_required_pages})"
                ),
            });
        }
        while lease.page_table.len() > target_capacity_pages {
            let Some(mut blk) = lease.reserved.pop_back() else {
                return Err(PoolError::InvalidLength {
                    detail: "internal reserved deque underflow during shrink_reserved_to"
                        .to_owned(),
                });
            };
            blk.set_drop_fence(None);
            let _ = lease.page_table.pop();
            cache
                .free_mut(blk, FreeFence::Immediate)
                .map_err(map_cache_err)?;
        }
        Ok(())
    }

    /// Freezes all newly completed full pages in `lease` (`shared_pages .. filled_len / tpp`) in
    /// place via `VeriCache`, redirecting `lease.page_table[p]` to the canonical page ID whenever
    /// `VeriCache` deduplicates a concurrent identical prefix page (`SealMode::InsertIfAbsent`).
    pub fn seal_full_pages(
        &self,
        cache: &mut VeriCache,
        lease: &mut Lease,
        stream: Option<StreamId>,
    ) -> Result<usize, PoolError> {
        self.check_pool_id(lease.pool_id)?;
        if self.is_unpaged() {
            return Ok(0);
        }
        let target_full = lease.filled_len / self.config.tokens_per_page() as usize;
        self.seal_full_pages_up_to(cache, lease, target_full, stream)
    }

    pub(super) fn seal_full_pages_up_to(
        &self,
        cache: &mut VeriCache,
        lease: &mut Lease,
        target_full: usize,
        stream: Option<StreamId>,
    ) -> Result<usize, PoolError> {
        if self.is_unpaged() || target_full <= lease.shared_pages {
            return Ok(0);
        }
        let tpp = self.config.tokens_per_page() as usize;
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
            next_hasher.update_tokens_with_media(
                page_idx.saturating_mul(tpp),
                &page_tokens,
                &lease.media_spans,
            );
            let key = self
                .namespace
                .derive_full_page_key(next_hasher.digest(), page_idx as u64);

            let Some(reserved_page) = lease.reserved.pop_front() else {
                return Err(PoolError::InvalidLength {
                    detail: format!("missing reserved page at logical index {page_idx}"),
                });
            };
            let outcome = match freeze_block(cache, reserved_page, key, stream) {
                Ok(out) => out,
                Err((err, maybe_block)) => {
                    if let Some(returned_block) = maybe_block {
                        // Restore `returned_block` at front so `page_table` stays consistent.
                        lease.reserved.push_front(returned_block);
                    } else if page_idx < lease.page_table.len() {
                        lease.page_table.remove(page_idx);
                    }
                    return Err(map_cache_err(err));
                }
            };

            lease.unsealed_tokens.drain(..tpp);
            lease.sealed_hasher = next_hasher;
            lease.page_table[page_idx] = outcome.block.slot_index();
            lease.shared_chain = Some(PageNode::new(
                outcome.block,
                page_tokens,
                lease.shared_chain.take(),
            ));
            lease.shared_pages += 1;
            sealed += 1;
        }
        Ok(sealed)
    }
}
