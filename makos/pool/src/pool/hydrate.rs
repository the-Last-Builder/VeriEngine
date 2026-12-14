//! Non-blocking multi-tier prefix hydration combining local [`Checkpoint`] reuse with
//! `VeriCache` `StageDag` promotion across [`PAGED_ARENA`] and [`PER_SEQ_ARENA`].
//!
//! Supports full-page prefix hydration, exact unaligned turn-boundary `(Paged partial tail + PerSeq)`
//! co-snapshot hydration, and multi-tenant isolation with zero spin loops.

use std::collections::BTreeMap;
use std::sync::Arc;

use vericache::{
    ArenaId, BlockRef, GrantCapFrame, MutBlock, ObjectKey, PeerId, StageHandle, StageOrigin,
    StageStatus, StreamId, TenantId, TierKind, TransferOpts, VeriCache,
};

use crate::keys::{MediaSpan, PrefixHasher};
use crate::spec::{PAGED_ARENA, PER_SEQ_ARENA};

use super::lease::{Checkpoint, Lease, PageNode};
use super::types::{CopyPlan, Denied, HydrateResult, PoolError, is_tier_full, map_cache_err};
use super::{Pool, hot_tier};

const MAX_SYNC_HYDRATE_POLLS: usize = 200_000;

/// Inputs specifying a multi-tier prefix hydration request.
#[derive(Clone, Copy)]
pub(crate) struct HydrateRequest<'a> {
    /// Tenant namespace isolating cached keys and capacity quotas.
    pub(crate) tenant: TenantId,
    /// Optional local [`Checkpoint`] and exact prefix length to reuse zero-copy.
    pub(crate) local_prefix: Option<(&'a Checkpoint, usize)>,
    /// Prompt token sequence whose prefix up to `max_hydrate_tokens` is probed.
    pub(crate) prompt_tokens: &'a [u32],
    /// Optional multimodal spans folded into prefix key derivation at matching token positions.
    pub(crate) media_spans: &'a [MediaSpan],
    /// Maximum number of prefix tokens eligible for hydration.
    pub(crate) max_hydrate_tokens: usize,
    /// Total token capacity to reserve on the returned [`Lease`].
    pub(crate) target_tokens: usize,
    /// Optional compute/transfer stream used to fence asynchronous promotions.
    pub(crate) stream: Option<StreamId>,
    /// Optional remote P/D peer grants `(peer_id, key_bytes -> GrantCapFrame)` fed directly into
    /// `VeriCache::stage_to_tier_for_tenant_async` for blocks not already locally resident.
    pub(crate) remote_grants: Option<(PeerId, &'a BTreeMap<[u8; 32], GrantCapFrame>)>,
}

struct StagedPage {
    tokens: Vec<u32>,
    hasher: PrefixHasher,
    handle: Option<StageHandle>,
    resolved: Option<(BlockRef, TierKind)>,
}

struct StagedSpecial {
    handle: Option<StageHandle>,
    resolved: Option<(BlockRef, TierKind)>,
}

struct LocalPrefixResolution {
    shared_chain: Option<Arc<PageNode>>,
    local_prefix_pages: usize,
    local_exact_tail: Option<Arc<PageNode>>,
    local_exact_slot: Option<BlockRef>,
    local_len: usize,
}

struct PerSeqStagePlan {
    unaligned_tail: Option<(usize, Vec<u32>, StagedSpecial)>,
    unaligned_per_seq: Option<(usize, PrefixHasher, StagedSpecial)>,
    aligned_per_seq: Option<(usize, PrefixHasher, StagedSpecial)>,
}

/// Non-blocking in-flight multi-tier hydration state machine driven by [`poll_hydrate`].
///
/// Uses `VeriCache::stage_to_tier_for_tenant_async` so 2-hop `Nvme -> Dram -> Gpu` and remote
/// RDMA promotions advance incrementally inside scheduler ticks with zero spinning.
#[must_use]
pub(crate) struct HydrateJob {
    pool_id: u64,
    tenant: TenantId,
    tokens_per_page: u32,
    unpaged: bool,
    has_per_seq: bool,
    prompt_tokens: Vec<u32>,
    media_spans: Vec<MediaSpan>,
    total_pages: usize,
    usable_slots: usize,
    shared_chain: Option<Arc<PageNode>>,
    local_prefix_pages: usize,
    local_exact_tail: Option<Arc<PageNode>>,
    local_exact_slot: Option<BlockRef>,
    local_len: usize,
    base_hasher: PrefixHasher,
    staged_pages: Vec<StagedPage>,
    /// Optional unaligned turn-boundary `(partial_tail, per_seq)` co-snapshot staged from VeriCache.
    unaligned_tail: Option<(usize, Vec<u32>, StagedSpecial)>,
    unaligned_per_seq: Option<(usize, PrefixHasher, StagedSpecial)>,
    /// Aligned full-page or unpaged `PerSeq` candidate staged from VeriCache.
    aligned_per_seq: Option<(usize, PrefixHasher, StagedSpecial)>,
}

/// Progress outcome of one non-blocking [`poll_hydrate`] call.
#[must_use]
pub(crate) enum HydrateStep {
    /// One or more asynchronous `VeriCache` staging hops remain in flight; call `cache.poll()`
    /// and re-invoke `poll_hydrate` on a later tick.
    Pending(HydrateJob),
    /// Hydration completed and returned a compute-ready [`HydrateResult`].
    Ready(HydrateResult),
}

fn usize_from_u32(v: u32) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

fn u64_from_usize(v: usize) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

fn u32_from_usize(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

pub(crate) fn cancel_hydrate_job(cache: &mut VeriCache, job: &mut HydrateJob) {
    cancel_all_stages(cache, job);
}

fn cancel_all_stages(cache: &mut VeriCache, job: &mut HydrateJob) {
    for p in &mut job.staged_pages {
        if let Some(h) = p.handle.take() {
            cache.cancel_stage(h);
        }
    }
    if let Some((_, _, ref mut st)) = job.unaligned_tail
        && let Some(h) = st.handle.take()
    {
        cache.cancel_stage(h);
    }
    if let Some((_, _, ref mut st)) = job.unaligned_per_seq
        && let Some(h) = st.handle.take()
    {
        cache.cancel_stage(h);
    }
    if let Some((_, _, ref mut st)) = job.aligned_per_seq
        && let Some(h) = st.handle.take()
    {
        cache.cancel_stage(h);
    }
}

fn poll_special(
    cache: &mut VeriCache,
    st: &mut StagedSpecial,
) -> Result<bool, vericache::CacheError> {
    if st.resolved.is_some() {
        return Ok(true);
    }
    let Some(h) = st.handle else {
        return Ok(true);
    };
    match cache.poll_stage(h) {
        StageStatus::Pending => Ok(false),
        StageStatus::Ready { block, origin } => {
            let origin_tier = match origin {
                StageOrigin::Local(t) => t,
                StageOrigin::Remote(_) => block.tier(),
            };
            st.handle = None;
            st.resolved = Some((block, origin_tier));
            Ok(true)
        }
        StageStatus::Failed(err) => {
            st.handle = None;
            Err(err)
        }
    }
}

fn lookup_remote_grant(
    req: &HydrateRequest<'_>,
    key: ObjectKey,
) -> Option<(PeerId, GrantCapFrame)> {
    req.remote_grants
        .and_then(|(peer, map)| map.get(&key.0).copied().map(|g| (peer, g)))
}

fn stage_key(
    cache: &mut VeriCache,
    tenant: TenantId,
    arena: ArenaId,
    key: ObjectKey,
    stream: Option<StreamId>,
    remote: Option<(PeerId, GrantCapFrame)>,
) -> StageHandle {
    let hot = hot_tier(cache, arena);
    let mut opts = stream.map(TransferOpts::on_stream).unwrap_or_default();
    let grant = match remote {
        Some((peer, g)) => {
            opts = opts.with_remote_peer(peer);
            Some(g)
        }
        None => None,
    };
    cache.stage_to_tier_for_tenant_async(tenant, arena, key, hot, &opts, grant)
}

fn resolve_local_prefix(
    pool: &Pool,
    local_prefix: Option<(&Checkpoint, usize)>,
    max_hydrate_tokens: usize,
    tpp: usize,
    unpaged: bool,
) -> Result<LocalPrefixResolution, PoolError> {
    let Some((ckpt, local_prefix_len)) = local_prefix else {
        return Ok(LocalPrefixResolution {
            shared_chain: None,
            local_prefix_pages: 0,
            local_exact_tail: None,
            local_exact_slot: None,
            local_len: 0,
        });
    };
    pool.check_pool_id(ckpt.pool_id)?;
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
    let full = if unpaged { 0 } else { local_prefix_len / tpp };
    let tail_node = if exact_match && !unpaged && !local_prefix_len.is_multiple_of(tpp) {
        Some(
            PageNode::ancestor_at_depth(&ckpt.chain, full + 1).ok_or_else(|| {
                PoolError::InvalidLength {
                    detail: format!("local_prefix missing partial tail page at index {full}"),
                }
            })?,
        )
    } else {
        None
    };
    Ok(LocalPrefixResolution {
        shared_chain: PageNode::ancestor_at_depth(&ckpt.chain, full),
        local_prefix_pages: full,
        local_exact_tail: tail_node,
        local_exact_slot: if exact_match { ckpt.slot.clone() } else { None },
        local_len: local_prefix_len,
    })
}

fn stage_full_pages(
    pool: &Pool,
    cache: &mut VeriCache,
    req: &HydrateRequest<'_>,
    base_hasher: &PrefixHasher,
    local_prefix_pages: usize,
    max_full_pages: usize,
    tpp: usize,
) -> Vec<StagedPage> {
    if local_prefix_pages >= max_full_pages {
        return Vec::new();
    }
    let span = max_full_pages - local_prefix_pages;
    let mut keys = Vec::with_capacity(span);
    let mut hashers = Vec::with_capacity(span);
    let mut probe_hasher = base_hasher.clone();
    for p in local_prefix_pages..max_full_pages {
        let start = p * tpp;
        let page_tokens = &req.prompt_tokens[start..(p + 1) * tpp];
        probe_hasher.update_tokens_with_media(start, page_tokens, req.media_spans);
        keys.push(
            pool.namespace()
                .derive_full_page_key(probe_hasher.digest(), u64_from_usize(p)),
        );
        hashers.push(probe_hasher.clone());
    }
    let mut presences = Vec::with_capacity(keys.len());
    cache.locate_batch_for_tenant(req.tenant, PAGED_ARENA, &keys, &mut presences);
    let hit_count = presences
        .iter()
        .enumerate()
        .take_while(|(idx, p)| {
            p.hottest_live().is_some() || lookup_remote_grant(req, keys[*idx]).is_some()
        })
        .count();

    let mut order: Vec<usize> = (0..hit_count).collect();
    order.sort_by_key(|&idx| {
        let rank: u8 = match presences[idx].hottest_live() {
            Some(TierKind::Gpu) => 0,
            Some(TierKind::Dram) => 1,
            Some(TierKind::Nvme) => 2,
            None => 3,
        };
        (rank, idx)
    });

    let mut handles: Vec<Option<StageHandle>> = vec![None; hit_count];
    for idx in order {
        let remote = lookup_remote_grant(req, keys[idx]);
        handles[idx] = Some(stage_key(
            cache,
            req.tenant,
            PAGED_ARENA,
            keys[idx],
            req.stream,
            remote,
        ));
    }
    let mut staged = Vec::with_capacity(hit_count);
    for idx in 0..hit_count {
        let p = local_prefix_pages + idx;
        staged.push(StagedPage {
            tokens: req.prompt_tokens[p * tpp..(p + 1) * tpp].to_vec(),
            hasher: hashers[idx].clone(),
            handle: handles[idx],
            resolved: None,
        });
    }
    staged
}

fn stage_per_seq_candidates(
    pool: &Pool,
    cache: &mut VeriCache,
    req: &HydrateRequest<'_>,
    base_hasher: &PrefixHasher,
    staged_pages: &[StagedPage],
    local_prefix_pages: usize,
    has_local_tail: bool,
) -> PerSeqStagePlan {
    let mut plan = PerSeqStagePlan {
        unaligned_tail: None,
        unaligned_per_seq: None,
        aligned_per_seq: None,
    };
    let tpp = usize_from_u32(pool.config().tokens_per_page());
    let unpaged = pool.is_unpaged();

    if unpaged {
        if req.max_hydrate_tokens > 0 {
            let mut h = PrefixHasher::new();
            h.update_tokens_with_media(
                0,
                &req.prompt_tokens[..req.max_hydrate_tokens],
                req.media_spans,
            );
            let key = pool
                .namespace()
                .derive_per_seq_key(h.digest(), u64_from_usize(req.max_hydrate_tokens));
            let remote_ps = lookup_remote_grant(req, key);
            if cache
                .locate_for_tenant(req.tenant, PER_SEQ_ARENA, key)
                .hottest_live()
                .is_some()
                || remote_ps.is_some()
            {
                let handle =
                    stage_key(cache, req.tenant, PER_SEQ_ARENA, key, req.stream, remote_ps);
                plan.aligned_per_seq = Some((
                    req.max_hydrate_tokens,
                    h,
                    StagedSpecial {
                        handle: Some(handle),
                        resolved: None,
                    },
                ));
            }
        }
        return plan;
    }

    let max_full_pages = req.max_hydrate_tokens / tpp;
    let rem_tokens = req.max_hydrate_tokens % tpp;
    let projected_full_pages = local_prefix_pages + staged_pages.len();

    if rem_tokens > 0 && !has_local_tail && projected_full_pages == max_full_pages {
        let full_hasher = staged_pages
            .last()
            .map_or_else(|| base_hasher.clone(), |sp| sp.hasher.clone());
        let partial_tokens =
            req.prompt_tokens[max_full_pages * tpp..req.max_hydrate_tokens].to_vec();
        let mut exact_hasher = full_hasher.clone();
        exact_hasher.update_tokens_with_media(
            max_full_pages * tpp,
            &partial_tokens,
            req.media_spans,
        );
        let exact_digest = exact_hasher.digest();
        let partial_key = pool.namespace().derive_partial_page_key(
            exact_digest,
            u64_from_usize(max_full_pages),
            u32_from_usize(rem_tokens),
        );
        let per_seq_key = pool
            .namespace()
            .derive_per_seq_key(exact_digest, u64_from_usize(req.max_hydrate_tokens));
        let remote_partial = lookup_remote_grant(req, partial_key);
        let remote_ps = lookup_remote_grant(req, per_seq_key);
        let has_partial = cache
            .locate_for_tenant(req.tenant, PAGED_ARENA, partial_key)
            .hottest_live()
            .is_some()
            || remote_partial.is_some();
        let has_ps = cache
            .locate_for_tenant(req.tenant, PER_SEQ_ARENA, per_seq_key)
            .hottest_live()
            .is_some()
            || remote_ps.is_some();
        if has_partial && has_ps {
            let tail_h = stage_key(
                cache,
                req.tenant,
                PAGED_ARENA,
                partial_key,
                req.stream,
                remote_partial,
            );
            let ps_h = stage_key(
                cache,
                req.tenant,
                PER_SEQ_ARENA,
                per_seq_key,
                req.stream,
                remote_ps,
            );
            plan.unaligned_tail = Some((
                max_full_pages,
                partial_tokens,
                StagedSpecial {
                    handle: Some(tail_h),
                    resolved: None,
                },
            ));
            plan.unaligned_per_seq = Some((
                req.max_hydrate_tokens,
                full_hasher,
                StagedSpecial {
                    handle: Some(ps_h),
                    resolved: None,
                },
            ));
            return plan;
        }
    }

    if projected_full_pages > 0 {
        let mut boundary_hashers = Vec::with_capacity(projected_full_pages);
        let mut boundary_keys = Vec::with_capacity(projected_full_pages);
        let mut stream_hasher = PrefixHasher::new();
        for k in 1..=projected_full_pages {
            let start = (k - 1) * tpp;
            let end = k * tpp;
            stream_hasher.update_tokens_with_media(
                start,
                &req.prompt_tokens[start..end],
                req.media_spans,
            );
            boundary_keys.push(
                pool.namespace()
                    .derive_per_seq_key(stream_hasher.digest(), u64_from_usize(end)),
            );
            boundary_hashers.push(stream_hasher.clone());
        }
        let mut per_seq_presences = Vec::with_capacity(boundary_keys.len());
        cache.locate_batch_for_tenant(
            req.tenant,
            PER_SEQ_ARENA,
            &boundary_keys,
            &mut per_seq_presences,
        );
        for idx in (0..projected_full_pages).rev() {
            let remote_ps = lookup_remote_grant(req, boundary_keys[idx]);
            if per_seq_presences[idx].hottest_live().is_some() || remote_ps.is_some() {
                let handle = stage_key(
                    cache,
                    req.tenant,
                    PER_SEQ_ARENA,
                    boundary_keys[idx],
                    req.stream,
                    remote_ps,
                );
                plan.aligned_per_seq = Some((
                    idx + 1,
                    boundary_hashers[idx].clone(),
                    StagedSpecial {
                        handle: Some(handle),
                        resolved: None,
                    },
                ));
                break;
            }
        }
    }
    plan
}

/// Begins non-blocking multi-tier prefix hydration, launching `StageDag` handles for locally
/// resident full pages, exact unaligned `(Paged partial tail + PerSeq)` turn boundaries, and
/// aligned `PerSeq` checkpoints without spinning.
pub(crate) fn begin_hydrate(
    pool: &Pool,
    cache: &mut VeriCache,
    req: HydrateRequest<'_>,
) -> Result<HydrateJob, PoolError> {
    if req.max_hydrate_tokens > req.prompt_tokens.len() {
        return Err(PoolError::InvalidLength {
            detail: format!(
                "max_hydrate_tokens ({}) exceeds prompt_tokens.len() ({})",
                req.max_hydrate_tokens,
                req.prompt_tokens.len()
            ),
        });
    }
    if req.target_tokens < req.max_hydrate_tokens {
        return Err(PoolError::InvalidLength {
            detail: format!(
                "target_tokens ({}) must be >= max_hydrate_tokens ({})",
                req.target_tokens, req.max_hydrate_tokens
            ),
        });
    }

    let tpp = usize_from_u32(pool.config().tokens_per_page());
    let unpaged = pool.is_unpaged();
    let has_per_seq = pool.config().has_per_seq();
    let local = resolve_local_prefix(pool, req.local_prefix, req.max_hydrate_tokens, tpp, unpaged)?;

    let total_pages = pool.pages_for_tokens(req.target_tokens);
    let cap_pages = pool.effective_total_pages(cache);
    let usable_slots = pool.effective_usable_slots(cache);
    if total_pages > cap_pages || usize::from(has_per_seq) > usable_slots {
        return Err(PoolError::Denied(Denied::ExceedsPool {
            requested_pages: total_pages,
            total_pages: cap_pages,
            needed_slots: usize::from(has_per_seq),
            usable_slots,
        }));
    }

    let mut base_hasher = PrefixHasher::new();
    if !unpaged && local.local_prefix_pages > 0 {
        base_hasher.update_tokens_with_media(
            0,
            &req.prompt_tokens[..local.local_prefix_pages * tpp],
            req.media_spans,
        );
    }

    let max_full_pages = if unpaged {
        0
    } else {
        req.max_hydrate_tokens / tpp
    };
    let staged_pages = if !unpaged && local.local_exact_tail.is_none() {
        stage_full_pages(
            pool,
            cache,
            &req,
            &base_hasher,
            local.local_prefix_pages,
            max_full_pages,
            tpp,
        )
    } else {
        Vec::new()
    };

    let per_seq_plan = if has_per_seq && local.local_exact_slot.is_none() && usable_slots >= 2 {
        stage_per_seq_candidates(
            pool,
            cache,
            &req,
            &base_hasher,
            &staged_pages,
            local.local_prefix_pages,
            local.local_exact_tail.is_some(),
        )
    } else if !has_per_seq && !unpaged && local.local_exact_tail.is_none() {
        // Pure-Paged partial-tail Copy-On-Import (e.g., P/D disaggregation with unaligned prompt).
        let rem_tokens = req.max_hydrate_tokens % tpp;
        let projected_full_pages = local.local_prefix_pages + staged_pages.len();
        let unaligned_tail = if rem_tokens > 0 && projected_full_pages == max_full_pages {
            let full_hasher = staged_pages
                .last()
                .map_or_else(|| base_hasher.clone(), |sp| sp.hasher.clone());
            let partial_tokens =
                req.prompt_tokens[max_full_pages * tpp..req.max_hydrate_tokens].to_vec();
            let mut exact_hasher = full_hasher;
            exact_hasher.update_tokens_with_media(
                max_full_pages * tpp,
                &partial_tokens,
                req.media_spans,
            );
            let partial_key = pool.namespace().derive_partial_page_key(
                exact_hasher.digest(),
                u64_from_usize(max_full_pages),
                u32_from_usize(rem_tokens),
            );
            let remote_partial = lookup_remote_grant(&req, partial_key);
            let locally_live = cache
                .locate_for_tenant(req.tenant, PAGED_ARENA, partial_key)
                .hottest_live()
                .is_some();
            if locally_live || remote_partial.is_some() {
                let tail_h = stage_key(
                    cache,
                    req.tenant,
                    PAGED_ARENA,
                    partial_key,
                    req.stream,
                    remote_partial,
                );
                Some((
                    max_full_pages,
                    partial_tokens,
                    StagedSpecial {
                        handle: Some(tail_h),
                        resolved: None,
                    },
                ))
            } else {
                None
            }
        } else {
            None
        };
        PerSeqStagePlan {
            unaligned_tail,
            unaligned_per_seq: None,
            aligned_per_seq: None,
        }
    } else {
        PerSeqStagePlan {
            unaligned_tail: None,
            unaligned_per_seq: None,
            aligned_per_seq: None,
        }
    };

    Ok(HydrateJob {
        pool_id: pool.id(),
        tenant: req.tenant,
        tokens_per_page: pool.config().tokens_per_page(),
        unpaged,
        has_per_seq,
        prompt_tokens: req.prompt_tokens[..req.max_hydrate_tokens].to_vec(),
        media_spans: req.media_spans.to_vec(),
        total_pages,
        usable_slots,
        shared_chain: local.shared_chain,
        local_prefix_pages: local.local_prefix_pages,
        local_exact_tail: local.local_exact_tail,
        local_exact_slot: local.local_exact_slot,
        local_len: local.local_len,
        base_hasher,
        staged_pages,
        unaligned_tail: per_seq_plan.unaligned_tail,
        unaligned_per_seq: per_seq_plan.unaligned_per_seq,
        aligned_per_seq: per_seq_plan.aligned_per_seq,
    })
}

fn poll_in_flight_stages(
    pool: &Pool,
    cache: &mut VeriCache,
    job: &mut HydrateJob,
) -> Result<bool, PoolError> {
    let mut all_ready = true;
    for idx in 0..job.staged_pages.len() {
        if job.staged_pages[idx].resolved.is_some() {
            continue;
        }
        let Some(handle) = job.staged_pages[idx].handle else {
            continue;
        };
        match cache.poll_stage(handle) {
            StageStatus::Pending => all_ready = false,
            StageStatus::Ready { block, origin } => {
                let origin_tier = match origin {
                    StageOrigin::Local(t) => t,
                    StageOrigin::Remote(_) => block.tier(),
                };
                job.staged_pages[idx].handle = None;
                job.staged_pages[idx].resolved = Some((block, origin_tier));
            }
            StageStatus::Failed(err) => {
                job.staged_pages[idx].handle = None;
                cancel_all_stages(cache, job);
                if is_tier_full(&err) {
                    let need_slots = if job.has_per_seq {
                        job.usable_slots.min(2)
                    } else {
                        0
                    };
                    return Err(pool.make_busy(
                        cache,
                        job.total_pages.saturating_sub(job.local_prefix_pages),
                        need_slots,
                    ));
                }
                return Err(map_cache_err(err));
            }
        }
    }

    let mut special_err = None;
    for special in [
        job.unaligned_tail.as_mut().map(|(_, _, st)| st),
        job.unaligned_per_seq.as_mut().map(|(_, _, st)| st),
        job.aligned_per_seq.as_mut().map(|(_, _, st)| st),
    ]
    .into_iter()
    .flatten()
    {
        match poll_special(cache, special) {
            Ok(ready) => all_ready &= ready,
            Err(err) => {
                special_err = Some(err);
                break;
            }
        }
    }
    if let Some(err) = special_err {
        cancel_all_stages(cache, job);
        if is_tier_full(&err) {
            return Err(pool.make_busy(cache, job.total_pages, 2));
        }
        return Err(map_cache_err(err));
    }
    Ok(all_ready)
}

fn finalize_hydrated_lease(
    pool: &Pool,
    cache: &mut VeriCache,
    mut job: HydrateJob,
) -> Result<HydrateResult, PoolError> {
    let tpp = usize_from_u32(job.tokens_per_page);
    let mut shared_chain = job.shared_chain.take();
    let mut shared_pages = job.local_prefix_pages;
    let mut cache_hit_pages = 0usize;
    let mut hit_tiers = Vec::new();
    let mut copy_plan = CopyPlan::default();
    let mut hasher = job.base_hasher;

    for sp in job.staged_pages {
        let Some((block, origin_tier)) = sp.resolved else {
            break;
        };
        if let Some(fence) = block.ready_fence() {
            copy_plan.wait_events.push(fence);
        }
        shared_chain = Some(PageNode::new(block, sp.tokens, shared_chain));
        hasher = sp.hasher;
        shared_pages += 1;
        cache_hit_pages += 1;
        hit_tiers.push(Some(origin_tier));
    }

    let mut effective_local_prefix_pages = job.local_prefix_pages;
    let mut resolved_per_seq_block: Option<BlockRef> = None;
    let mut per_seq_hit_tier: Option<TierKind> = None;
    let mut remote_partial_tail: Option<(BlockRef, Vec<u32>)> = None;
    let mut hydrated_tokens = if job.local_exact_tail.is_some() || job.unpaged {
        job.local_len
    } else {
        shared_pages * tpp
    };

    if job.has_per_seq {
        if let Some(local_slot) = job.local_exact_slot {
            per_seq_hit_tier = Some(hot_tier(cache, PER_SEQ_ARENA));
            resolved_per_seq_block = Some(local_slot);
            if job.unpaged && job.local_len > 0 {
                hasher = PrefixHasher::new();
                hasher.update_tokens_with_media(
                    0,
                    &job.prompt_tokens[..job.local_len],
                    &job.media_spans,
                );
            }
        } else if job.unpaged {
            if let Some((tok_len, h, mut st)) = job.aligned_per_seq
                && let Some((blk, tier)) = st.resolved.take()
            {
                resolved_per_seq_block = Some(blk);
                per_seq_hit_tier = Some(tier);
                hydrated_tokens = tok_len;
                hasher = h;
            } else {
                hydrated_tokens = 0;
            }
        } else if let (
            Some((_page_idx, tail_toks, mut tail_st)),
            Some((exact_len, full_h, mut ps_st)),
        ) = (job.unaligned_tail, job.unaligned_per_seq)
            && let (Some((tail_blk, tail_tier)), Some((ps_blk, ps_tier))) =
                (tail_st.resolved.take(), ps_st.resolved.take())
        {
            remote_partial_tail = Some((tail_blk, tail_toks));
            hit_tiers.push(Some(tail_tier));
            resolved_per_seq_block = Some(ps_blk);
            per_seq_hit_tier = Some(ps_tier);
            hydrated_tokens = exact_len;
            hasher = full_h;
        } else if shared_pages > 0 {
            if let Some((k, matched_hasher, mut st)) = job.aligned_per_seq
                && let Some((blk, tier)) = st.resolved.take()
            {
                resolved_per_seq_block = Some(blk);
                per_seq_hit_tier = Some(tier);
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
    } else if let Some((_page_idx, tail_toks, mut tail_st)) = job.unaligned_tail
        && let Some((tail_blk, tail_tier)) = tail_st.resolved.take()
    {
        hydrated_tokens = shared_pages * tpp + tail_toks.len();
        remote_partial_tail = Some((tail_blk, tail_toks));
        hit_tiers.push(Some(tail_tier));
    }

    let needed_writable = job.total_pages.saturating_sub(shared_pages);
    let (reserved, slot) = match pool.reserve_atomic_for_tenant(
        cache,
        job.tenant,
        job.total_pages,
        needed_writable,
        usize::from(job.has_per_seq),
        job.has_per_seq,
    ) {
        Ok(pair) => pair,
        Err(err) => {
            drop(resolved_per_seq_block);
            drop(remote_partial_tail);
            drop(shared_chain);
            return Err(err);
        }
    };

    let mut page_table = Vec::with_capacity(job.total_pages);
    if let Some(ref node) = shared_chain {
        page_table.extend(node.collect_pages());
    }
    page_table.extend(reserved.iter().map(MutBlock::slot_index));

    let unsealed_tokens = if let Some(ref tail_node) = job.local_exact_tail
        && hydrated_tokens == job.local_len
    {
        let dst_tail = page_table[shared_pages];
        copy_plan.page_copies.push((tail_node.page_id(), dst_tail));
        copy_plan.pinned_sources.push(tail_node.block.clone());
        if let Some(fence) = tail_node.ready_fence() {
            copy_plan.wait_events.push(fence);
        }
        job.prompt_tokens[shared_pages * tpp..job.local_len].to_vec()
    } else if let Some((tail_blk, tail_toks)) = remote_partial_tail {
        let dst_tail = page_table[shared_pages];
        copy_plan
            .page_copies
            .push((tail_blk.slot_index(), dst_tail));
        if let Some(fence) = tail_blk.ready_fence() {
            copy_plan.wait_events.push(fence);
        }
        copy_plan.pinned_sources.push(tail_blk);
        tail_toks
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
        lease_id: super::lease::alloc_lease_id(),
        pool_id: job.pool_id,
        tokens_per_page: job.tokens_per_page,
        unpaged: job.unpaged,
        shared_chain,
        shared_pages,
        reserved,
        page_table,
        slot,
        speculative_slot: None,
        filled_len: hydrated_tokens,
        sealed_hasher: hasher,
        unsealed_tokens,
        media_spans: Arc::from(job.media_spans),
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

/// Advances a [`HydrateJob`] by one non-blocking tick, returning [`HydrateStep::Pending`] if
/// any asynchronous staging hop is still in flight or [`HydrateStep::Ready`] once complete.
pub(crate) fn poll_hydrate(
    pool: &Pool,
    cache: &mut VeriCache,
    mut job: HydrateJob,
) -> Result<HydrateStep, PoolError> {
    pool.check_pool_id(job.pool_id)?;
    if !poll_in_flight_stages(pool, cache, &mut job)? {
        return Ok(HydrateStep::Pending(job));
    }
    finalize_hydrated_lease(pool, cache, job).map(HydrateStep::Ready)
}

/// Drives [`begin_hydrate`] / [`poll_hydrate`] to completion with a bounded `cache.poll()` loop
/// for synchronous `Pool::hydrate_from_cache` callers.
fn hydrate_sync_bounded(
    pool: &Pool,
    cache: &mut VeriCache,
    req: HydrateRequest<'_>,
) -> Result<HydrateResult, PoolError> {
    let mut job = begin_hydrate(pool, cache, req)?;
    for _ in 0..MAX_SYNC_HYDRATE_POLLS {
        match poll_hydrate(pool, cache, job)? {
            HydrateStep::Ready(res) => return Ok(res),
            HydrateStep::Pending(next_job) => {
                job = next_job;
                let _ = cache.poll().map_err(map_cache_err)?;
            }
        }
    }
    cancel_all_stages(cache, &mut job);
    Err(pool.make_busy(cache, job.total_pages, usize::from(job.has_per_seq)))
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
        self.hydrate_from_cache_with_media(
            cache,
            local_prefix,
            (prompt_tokens, &[]),
            max_hydrate_tokens,
            target_tokens,
            stream,
        )
    }

    /// Multimodal-aware variant of [`Self::hydrate_from_cache`] folding `media_spans` into prefix
    /// lookup keys and attaching them onto the returned [`Lease`].
    pub fn hydrate_from_cache_with_media(
        &self,
        cache: &mut VeriCache,
        local_prefix: Option<(&Checkpoint, usize)>,
        prompt: (&[u32], &[MediaSpan]),
        max_hydrate_tokens: usize,
        target_tokens: usize,
        stream: Option<StreamId>,
    ) -> Result<HydrateResult, PoolError> {
        let (prompt_tokens, media_spans) = prompt;
        hydrate_sync_bounded(
            self,
            cache,
            HydrateRequest {
                tenant: TenantId::DEFAULT,
                local_prefix,
                prompt_tokens,
                media_spans,
                max_hydrate_tokens,
                target_tokens,
                stream,
                remote_grants: None,
            },
        )
    }
}
