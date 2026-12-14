//! Single-channel `VeriCache` RDMA Prefill/Decode (P/D) state handoff primitives.
//!
//! All cross-node persistent KV (`PAGED_ARENA`, including unaligned partial tail pages) and
//! recurrent (`PER_SEQ_ARENA`) transfers flow strictly through `VeriCache` Type-2B memory windows,
//! `GrantCapFrame` capability frames, `StageDag` RDMA pulls, and unilateral fenced `LOCAL_INV`
//! revocations. Pure CPU, zero `unsafe`, zero wall-clock time.

use std::collections::{BTreeMap, BTreeSet};
use std::net::TcpStream;
use std::sync::{Arc, Mutex, MutexGuard};

use serde::{Deserialize, Serialize};
use vericache::{
    ArenaId, BlockRef, EvictMode, GrantCapFrame, ObjectKey, PeerEndpoint, PeerId, QpEndpointFrame,
    StreamId, SubRange, TcpChannel, TenantId, TierKind, TransferOpts, VeriCache,
};

use crate::keys::MediaSpan;
use crate::pool::hydrate::{HydrateJob, HydrateRequest, HydrateStep, begin_hydrate, poll_hydrate};
use crate::pool::types::{HydrateResult, PoolError, map_cache_err};
use crate::pool::{Checkpoint, Pool};
use crate::spec::{PAGED_ARENA, PER_SEQ_ARENA};

pub(crate) fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Serializable wire frame carrying a per-peer `VeriCache` RC QP endpoint for out-of-band
/// P/D TCP handshake (`INIT -> RTR -> RTS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdPeerHandshakeFrame {
    pub node_id: u64,
    pub qpn: u32,
    pub psn: u32,
    pub lid: u16,
    pub mtu: u8,
    pub max_rd_atomic: u8,
    pub is_global: bool,
    pub gid: [u8; 16],
}

impl From<QpEndpointFrame> for PdPeerHandshakeFrame {
    fn from(ep: QpEndpointFrame) -> Self {
        Self {
            node_id: ep.node_id,
            qpn: ep.qpn,
            psn: ep.psn,
            lid: ep.lid,
            mtu: ep.mtu,
            max_rd_atomic: ep.max_rd_atomic,
            is_global: ep.is_global,
            gid: ep.gid,
        }
    }
}

impl From<PdPeerHandshakeFrame> for QpEndpointFrame {
    fn from(f: PdPeerHandshakeFrame) -> Self {
        Self {
            node_id: f.node_id,
            qpn: f.qpn,
            psn: f.psn,
            lid: f.lid,
            mtu: f.mtu,
            max_rd_atomic: f.max_rd_atomic,
            is_global: f.is_global,
            gid: f.gid,
        }
    }
}

/// Registers a peer's `VeriCache` TCP control socket and allocates its local RC QP, returning
/// the local [`PdPeerHandshakeFrame`] to exchange with the remote peer.
pub fn register_pd_peer_channel(
    cache: &mut VeriCache,
    peer_node_id: u64,
    stream: TcpStream,
) -> Result<PdPeerHandshakeFrame, PoolError> {
    let tcp = TcpChannel::new(stream).map_err(|err| PoolError::CacheBridge {
        detail: format!("TcpChannel::new for peer {peer_node_id}: {err:?}"),
    })?;
    let ep_opt = cache
        .add_peer(
            PeerEndpoint {
                peer_id: PeerId(peer_node_id),
                qp_endpoint: None,
            },
            tcp,
        )
        .map_err(map_cache_err)?;
    let ep = ep_opt.ok_or_else(|| PoolError::CacheBridge {
        detail: format!(
            "VeriCache::add_peer({peer_node_id}) returned no RC QP endpoint; ensure RDMA is enabled"
        ),
    })?;
    Ok(PdPeerHandshakeFrame::from(ep))
}

/// Completes the 2-sided RC QP handshake (`INIT -> RTR -> RTS`) for `peer_node_id` using the
/// remote peer's [`PdPeerHandshakeFrame`].
pub fn connect_pd_peer_qp(
    cache: &mut VeriCache,
    peer_node_id: u64,
    remote: PdPeerHandshakeFrame,
) -> Result<(), PoolError> {
    cache
        .connect_peer(PeerEndpoint {
            peer_id: PeerId(peer_node_id),
            qp_endpoint: Some(QpEndpointFrame::from(remote)),
        })
        .map_err(map_cache_err)
}

/// Single exported `VeriCache` block capability reference inside a [`PdRankManifest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdBlockGrant {
    /// Content-addressed 32-byte `ObjectKey`.
    pub key: [u8; 32],
    /// Unique `VeriCache` Type-2B memory window `grant_tag` delivered over the peer's TCP channel.
    pub grant_tag: u64,
}

/// Per-rank serializable P/D handoff metadata exported by Prefill and validated by Decode.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdRankManifest {
    /// Logical `VeriCache` node ID of the exporting Prefill rank.
    pub source_node_id: u64,
    /// 32-byte layout + sharding fingerprint (must match Decode rank identically).
    pub layout_fingerprint: [u8; 32],
    /// Weight epoch protecting against cross-refresh KV reuse.
    pub weight_epoch: u64,
    /// Tokens per physical page (`PAGED_ARENA`).
    pub tokens_per_page: u32,
    /// Exact logical token count captured in the exported checkpoint.
    pub token_len: usize,
    /// Ordered `PAGED_ARENA` block grants (full pages followed by optional partial tail page).
    pub page_grants: Vec<PdBlockGrant>,
    /// Optional `PER_SEQ_ARENA` recurrent state block grant at `token_len`.
    pub per_seq_grant: Option<PdBlockGrant>,
}

pub(crate) struct PendingRevoke {
    remaining_tags: BTreeSet<u64>,
    needs_submit: Vec<u64>,
    pinned_blocks: Vec<BlockRef>,
    transient_dram: Vec<(TenantId, ArenaId, ObjectKey)>,
}

#[derive(Default)]
pub(crate) struct PdPoolState {
    inbound_grants: BTreeMap<u64, GrantCapFrame>,
    completed_binds: BTreeSet<u64>,
    active_revokes: Vec<PendingRevoke>,
}

/// Move-only Prefill export handle keeping exported `BlockRef`s pinned until revoked or dropped.
///
/// Dropping a live `PdExportTicket` without calling [`revoke_pd_export`] pushes its grants
/// and pinned blocks into the owning [`Pool`]'s deferred-revoke inbox so the next [`Pool::poll`]
/// executes unilateral IBTA `LOCAL_INV` and reclaims 100% of frames once hardware CQEs retire.
#[must_use]
pub struct PdExportTicket {
    pool_id: u64,
    grant_tags: Vec<u64>,
    pinned_blocks: Vec<BlockRef>,
    transient_dram: Vec<(TenantId, ArenaId, ObjectKey)>,
    deferred_revokes: Arc<Mutex<Vec<PendingRevoke>>>,
    disarmed: bool,
}

impl PdExportTicket {
    /// Number of Type-2B memory window grants held by this export ticket.
    #[must_use]
    pub fn grant_count(&self) -> usize {
        self.grant_tags.len()
    }

    /// All Type-2B `grant_tag`s exported under this ticket.
    #[must_use]
    pub fn grant_tags(&self) -> &[u64] {
        &self.grant_tags
    }
}

impl Drop for PdExportTicket {
    fn drop(&mut self) {
        if self.disarmed || (self.grant_tags.is_empty() && self.transient_dram.is_empty()) {
            return;
        }
        let tags = std::mem::take(&mut self.grant_tags);
        let remaining_tags: BTreeSet<u64> = tags.iter().copied().collect();
        let entry = PendingRevoke {
            remaining_tags,
            needs_submit: tags,
            pinned_blocks: std::mem::take(&mut self.pinned_blocks),
            transient_dram: std::mem::take(&mut self.transient_dram),
        };
        lock_unpoisoned(&self.deferred_revokes).push(entry);
    }
}

struct ExportEntry {
    arena: ArenaId,
    is_per_seq: bool,
    key: ObjectKey,
    frame_bytes: u64,
    source_block: BlockRef,
    fallback_dram: Option<BlockRef>,
    grant_tag: Option<u64>,
}

/// Non-blocking P/D export state machine driven by [`poll_pd_export`].
///
/// Dropping an in-flight `PdExportJob` before it converts into a [`PdExportTicket`] queues
/// deferred revocation for every already-bound Type-2B memory window and transient DRAM copy so
/// partial bind failures or timeouts never leak hardware resources.
#[must_use]
pub struct PdExportJob {
    pool_id: u64,
    source_node_id: u64,
    peer_node_id: u64,
    token_len: usize,
    entries: Vec<ExportEntry>,
    transient_dram: Vec<(TenantId, ArenaId, ObjectKey)>,
    deferred_revokes: Arc<Mutex<Vec<PendingRevoke>>>,
    disarmed: bool,
}

impl Drop for PdExportJob {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        let entries = std::mem::take(&mut self.entries);
        let mut tags = Vec::with_capacity(entries.len());
        let mut pinned_blocks = Vec::with_capacity(entries.len().saturating_mul(2));
        for entry in entries {
            if let Some(tag) = entry.grant_tag {
                tags.push(tag);
            }
            pinned_blocks.push(entry.source_block);
            if let Some(dram_blk) = entry.fallback_dram {
                pinned_blocks.push(dram_blk);
            }
        }
        let transient_dram = std::mem::take(&mut self.transient_dram);
        if tags.is_empty() && transient_dram.is_empty() {
            return;
        }
        let remaining_tags: BTreeSet<u64> = tags.iter().copied().collect();
        let entry = PendingRevoke {
            remaining_tags,
            needs_submit: tags,
            pinned_blocks,
            transient_dram,
        };
        lock_unpoisoned(&self.deferred_revokes).push(entry);
    }
}

/// Progress outcome of one [`poll_pd_export`] tick.
#[must_use]
pub enum PdExportStep {
    /// DRAM fallback copies or Type-2B MW bind CQEs are still in flight.
    Pending(PdExportJob),
    /// Every exported Type-2B MW is hardware-bound and its `GrantCapFrame` has been dispatched.
    Ready {
        manifest: PdRankManifest,
        ticket: PdExportTicket,
    },
}

enum ImportPhase {
    WaitingGrants {
        expected_tags: Vec<(ObjectKey, u64)>,
        prompt_tokens: Vec<u32>,
        media_spans: Vec<MediaSpan>,
        target_tokens: usize,
        stream: Option<StreamId>,
    },
    Hydrating(Box<HydrateJob>),
}

/// Non-blocking Decode P/D import state machine driven by [`poll_pd_import`].
#[must_use]
pub struct PdImportJob {
    pool_id: u64,
    source_node_id: u64,
    token_len: usize,
    all_tags: Vec<u64>,
    phase: ImportPhase,
}

/// Progress outcome of one [`poll_pd_import`] tick.
#[must_use]
pub enum PdImportStep {
    /// Waiting for inbound `GrantCapFrame`s or in-flight `VeriCache::StageDag` RDMA/GPU hops.
    Pending(PdImportJob),
    /// Remote pages and optional `PerSeq` slot are hydrated into a compute-ready [`HydrateResult`].
    Ready(Box<HydrateResult>),
}

fn collect_chain_blocks(ckpt: &Checkpoint) -> Vec<BlockRef> {
    let mut blocks = Vec::new();
    let mut cur = ckpt.chain();
    while let Some(node) = cur {
        blocks.push(node.block().clone());
        cur = node.parent();
    }
    blocks.reverse();
    blocks
}

fn arena_frame_bytes(cache: &VeriCache, arena: ArenaId) -> Result<u64, PoolError> {
    let stats = cache
        .tier_stats(arena, TierKind::Gpu)
        .or_else(|| cache.tier_stats(arena, TierKind::Dram))
        .ok_or_else(|| PoolError::CacheBridge {
            detail: format!("arena {} is not configured in VeriCache", arena.0),
        })?;
    u64::try_from(stats.block_size).map_err(|_| PoolError::CacheBridge {
        detail: format!("arena {} block_size overflows u64", arena.0),
    })
}

impl Pool {
    pub(crate) fn drain_pd_state(&self, cache: &mut VeriCache) {
        let new_grants = cache.take_inbound_grants();
        let new_binds = cache.take_completed_rdma_binds();
        let new_revokes = cache.take_completed_rdma_revokes();
        let mut newly_deferred = {
            let mut guard = lock_unpoisoned(&self.deferred_revokes);
            std::mem::take(&mut *guard)
        };

        let mut state = lock_unpoisoned(&self.pd_state);
        for g in new_grants {
            state.inbound_grants.insert(g.grant_tag, g);
        }
        for tag in new_binds {
            state.completed_binds.insert(tag);
        }
        state.active_revokes.append(&mut newly_deferred);

        let PdPoolState {
            completed_binds,
            active_revokes,
            ..
        } = &mut *state;

        // Initiate unilateral LOCAL_INV for any newly queued revoke tags.
        for pending in active_revokes.iter_mut() {
            if !pending.needs_submit.is_empty() {
                let to_submit = std::mem::take(&mut pending.needs_submit);
                for tag in to_submit {
                    completed_binds.remove(&tag);
                    // If already cooperatively released by the peer, `revoke_remote_grant` returns
                    // NotFound/InvalidArgument; clear the tag so pinned blocks reclaim immediately.
                    if cache.revoke_remote_grant(tag).is_err() {
                        pending.remaining_tags.remove(&tag);
                    }
                }
            }
        }

        // Retire tags whose IBTA LOCAL_INV CQE has completed.
        if !new_revokes.is_empty() {
            for &tag in &new_revokes {
                completed_binds.remove(&tag);
            }
            for pending in active_revokes.iter_mut() {
                for &tag in &new_revokes {
                    pending.remaining_tags.remove(&tag);
                }
            }
        }

        // Release pinned blocks and unlink transient DRAM copies strictly after all tags retire.
        let mut finished = Vec::new();
        let mut i = 0usize;
        while i < active_revokes.len() {
            if active_revokes[i].remaining_tags.is_empty() {
                finished.push(active_revokes.swap_remove(i));
            } else {
                i += 1;
            }
        }
        drop(state);

        for done in finished {
            let PendingRevoke {
                pinned_blocks,
                transient_dram,
                ..
            } = done;
            drop(pinned_blocks);
            for (tenant, arena, key) in transient_dram {
                let _ =
                    cache.evict_for_tenant(tenant, arena, key, TierKind::Dram, EvictMode::Unlink);
            }
        }
    }
}

/// Discards cached inbound `GrantCapFrame` entries for cancelled or expired P/D imports.
pub fn discard_inbound_grants(pool: &Pool, grant_tags: &[u64]) {
    let mut state = lock_unpoisoned(&pool.pd_state);
    for &tag in grant_tags {
        state.inbound_grants.remove(&tag);
    }
}

/// Returns `true` while any unilateral RDMA `LOCAL_INV` revocation CQE is still in flight.
#[must_use]
pub fn has_pending_pd_revokes(pool: &Pool) -> bool {
    !lock_unpoisoned(&pool.deferred_revokes).is_empty()
        || !lock_unpoisoned(&pool.pd_state).active_revokes.is_empty()
}

/// Begins a non-blocking Prefill P/D export of a **Published** [`Checkpoint`] to
/// `peer_node_id`, binding Type-2B memory windows directly (or staging transient DRAM copies
/// automatically when GPUDirect RDMA VRAM MR is unavailable).
pub fn begin_pd_export(
    pool: &Pool,
    cache: &mut VeriCache,
    ckpt: &Checkpoint,
    source_node_id: u64,
    peer_node_id: u64,
) -> Result<PdExportJob, PoolError> {
    pool.check_pool_id(ckpt.pool_id)?;
    if !ckpt.is_published() {
        return Err(PoolError::CacheBridge {
            detail: "cannot export P/D checkpoint before all blocks reach Published state"
                .to_owned(),
        });
    }

    // Construct the RAII job upfront so any mid-loop bind/staging error automatically queues
    // deferred revocation for already-bound memory windows and transient DRAM copies.
    let mut job = PdExportJob {
        pool_id: pool.id(),
        source_node_id,
        peer_node_id,
        token_len: ckpt.token_len(),
        entries: Vec::new(),
        transient_dram: Vec::new(),
        deferred_revokes: Arc::clone(&pool.deferred_revokes),
        disarmed: false,
    };

    let page_blocks = collect_chain_blocks(ckpt);
    if !page_blocks.is_empty() {
        let paged_bytes = arena_frame_bytes(cache, PAGED_ARENA)?;
        for block in page_blocks {
            job.entries.push(ExportEntry {
                arena: PAGED_ARENA,
                is_per_seq: false,
                key: block.key(),
                frame_bytes: paged_bytes,
                source_block: block,
                fallback_dram: None,
                grant_tag: None,
            });
            if let Some(entry) = job.entries.last_mut() {
                try_bind_or_stage_dram(cache, peer_node_id, entry, &mut job.transient_dram)?;
            }
        }
    }

    if let Some(slot_block) = ckpt.slot_block() {
        let slot_bytes = arena_frame_bytes(cache, PER_SEQ_ARENA)?;
        job.entries.push(ExportEntry {
            arena: PER_SEQ_ARENA,
            is_per_seq: true,
            key: slot_block.key(),
            frame_bytes: slot_bytes,
            source_block: slot_block.clone(),
            fallback_dram: None,
            grant_tag: None,
        });
        if let Some(entry) = job.entries.last_mut() {
            try_bind_or_stage_dram(cache, peer_node_id, entry, &mut job.transient_dram)?;
        }
    }

    Ok(job)
}

/// Advances an in-flight [`PdExportJob`] by one non-blocking tick, returning
/// [`PdExportStep::Ready`] strictly after every Type-2B MW bind CQE has retired.
pub fn poll_pd_export(
    pool: &Pool,
    cache: &mut VeriCache,
    mut job: PdExportJob,
) -> Result<PdExportStep, PoolError> {
    pool.check_pool_id(job.pool_id)?;
    let _ = pool.poll(cache)?;

    let mut all_submitted = true;
    for entry in &mut job.entries {
        if entry.grant_tag.is_some() {
            continue;
        }
        if let Some(ref dram_blk) = entry.fallback_dram {
            if !dram_blk.is_published() {
                all_submitted = false;
                continue;
            }
            let tag = cache
                .grant_remote_read(
                    PeerId(job.peer_node_id),
                    dram_blk,
                    SubRange {
                        byte_offset: 0,
                        byte_len: entry.frame_bytes,
                    },
                )
                .map_err(map_cache_err)?;
            entry.grant_tag = Some(tag);
        } else {
            all_submitted = false;
        }
    }
    if !all_submitted {
        return Ok(PdExportStep::Pending(job));
    }

    let _ = pool.poll(cache)?;
    let all_bound = {
        let state = lock_unpoisoned(&pool.pd_state);
        job.entries.iter().all(|e| {
            e.grant_tag
                .is_some_and(|t| state.completed_binds.contains(&t))
        })
    };
    if !all_bound {
        return Ok(PdExportStep::Pending(job));
    }

    let mut state = lock_unpoisoned(&pool.pd_state);
    let mut page_grants = Vec::new();
    let mut per_seq_grant = None;
    let entries = std::mem::take(&mut job.entries);
    let transient_dram = std::mem::take(&mut job.transient_dram);
    job.disarmed = true;
    let mut grant_tags = Vec::with_capacity(entries.len());
    let mut pinned_blocks = Vec::with_capacity(entries.len() * 2);

    for entry in entries {
        let tag = entry.grant_tag.ok_or_else(|| PoolError::CacheBridge {
            detail: "internal PdExportJob missing bound grant_tag".to_owned(),
        })?;
        state.completed_binds.remove(&tag);
        grant_tags.push(tag);
        let bg = PdBlockGrant {
            key: entry.key.0,
            grant_tag: tag,
        };
        if entry.is_per_seq {
            per_seq_grant = Some(bg);
        } else {
            page_grants.push(bg);
        }
        pinned_blocks.push(entry.source_block);
        if let Some(dram_blk) = entry.fallback_dram {
            pinned_blocks.push(dram_blk);
        }
    }
    drop(state);

    let manifest = PdRankManifest {
        source_node_id: job.source_node_id,
        layout_fingerprint: pool.namespace().layout_fingerprint(),
        weight_epoch: pool.namespace().weight_epoch(),
        tokens_per_page: pool.config().tokens_per_page(),
        token_len: job.token_len,
        page_grants,
        per_seq_grant,
    };
    let ticket = PdExportTicket {
        pool_id: pool.id(),
        grant_tags,
        pinned_blocks,
        transient_dram,
        deferred_revokes: Arc::clone(&pool.deferred_revokes),
        disarmed: false,
    };
    Ok(PdExportStep::Ready { manifest, ticket })
}

/// Initiates unilateral IBTA fenced `LOCAL_INV` revocation for all grants held by `ticket`,
/// returning the number of `grant_tag`s still awaiting hardware revocation CQE retirement.
pub fn revoke_pd_export(
    pool: &Pool,
    cache: &mut VeriCache,
    mut ticket: PdExportTicket,
) -> Result<usize, PoolError> {
    pool.check_pool_id(ticket.pool_id)?;
    ticket.disarmed = true;
    let tags = std::mem::take(&mut ticket.grant_tags);
    let remaining_tags: BTreeSet<u64> = tags.iter().copied().collect();
    let entry = PendingRevoke {
        remaining_tags,
        needs_submit: tags,
        pinned_blocks: std::mem::take(&mut ticket.pinned_blocks),
        transient_dram: std::mem::take(&mut ticket.transient_dram),
    };
    lock_unpoisoned(&pool.deferred_revokes).push(entry);
    let _ = pool.poll(cache)?;
    let pending_count = lock_unpoisoned(&pool.pd_state)
        .active_revokes
        .iter()
        .map(|r| r.remaining_tags.len())
        .sum();
    Ok(pending_count)
}

/// Validates `manifest` against this consumer [`Pool`]'s namespace (`layout_fingerprint`,
/// `weight_epoch`, `tokens_per_page`) and begins non-blocking P/D hydration backed directly
/// by `VeriCache::StageDag`.
pub fn begin_pd_import(
    pool: &Pool,
    cache: &mut VeriCache,
    manifest: &PdRankManifest,
    prompt_tokens: &[u32],
    target_tokens: usize,
    stream: Option<StreamId>,
) -> Result<PdImportJob, PoolError> {
    begin_pd_import_with_media(
        pool,
        cache,
        manifest,
        prompt_tokens,
        &[],
        target_tokens,
        stream,
    )
}

/// Multimodal-aware variant of [`begin_pd_import`] folding `media_spans` into remote P/D key
/// lookup and attaching them onto the hydrated [`Lease`].
pub fn begin_pd_import_with_media(
    pool: &Pool,
    _cache: &mut VeriCache,
    manifest: &PdRankManifest,
    prompt_tokens: &[u32],
    media_spans: &[MediaSpan],
    target_tokens: usize,
    stream: Option<StreamId>,
) -> Result<PdImportJob, PoolError> {
    if manifest.layout_fingerprint != pool.namespace().layout_fingerprint() {
        return Err(PoolError::CacheBridge {
            detail: "P/D handoff layout_fingerprint mismatch between producer and consumer"
                .to_owned(),
        });
    }
    if manifest.weight_epoch != pool.namespace().weight_epoch() {
        return Err(PoolError::CacheBridge {
            detail: format!(
                "P/D handoff weight_epoch mismatch: manifest={}, local={}",
                manifest.weight_epoch,
                pool.namespace().weight_epoch()
            ),
        });
    }
    if manifest.tokens_per_page != pool.config().tokens_per_page() {
        return Err(PoolError::CacheBridge {
            detail: format!(
                "P/D handoff tokens_per_page mismatch: manifest={}, local={}",
                manifest.tokens_per_page,
                pool.config().tokens_per_page()
            ),
        });
    }
    if manifest.token_len > prompt_tokens.len() {
        return Err(PoolError::InvalidLength {
            detail: format!(
                "P/D manifest token_len ({}) exceeds prompt_tokens.len() ({})",
                manifest.token_len,
                prompt_tokens.len()
            ),
        });
    }
    if target_tokens < manifest.token_len {
        return Err(PoolError::InvalidLength {
            detail: format!(
                "P/D target_tokens ({target_tokens}) must be >= manifest.token_len ({})",
                manifest.token_len
            ),
        });
    }

    // Wait for every manifest grant unconditionally: the producer dispatches all GrantCapFrames
    // in FIFO order on the same TCP stream, so draining all of them eliminates both late-arrival
    // inbound_grants leaks on local hits and TOCTOU truncation if a local copy is evicted before
    // StageDag opens. StageDag still prefers 0-hop local hits over RDMA pulls automatically.
    let mut expected_tags = Vec::with_capacity(
        manifest
            .page_grants
            .len()
            .saturating_add(usize::from(manifest.per_seq_grant.is_some())),
    );
    let mut all_tags = Vec::with_capacity(expected_tags.capacity());
    for pg in &manifest.page_grants {
        expected_tags.push((ObjectKey(pg.key), pg.grant_tag));
        all_tags.push(pg.grant_tag);
    }
    if let Some(ps) = manifest.per_seq_grant {
        expected_tags.push((ObjectKey(ps.key), ps.grant_tag));
        all_tags.push(ps.grant_tag);
    }

    Ok(PdImportJob {
        pool_id: pool.id(),
        source_node_id: manifest.source_node_id,
        token_len: manifest.token_len,
        all_tags,
        phase: ImportPhase::WaitingGrants {
            expected_tags,
            prompt_tokens: prompt_tokens.to_vec(),
            media_spans: media_spans.to_vec(),
            target_tokens,
            stream,
        },
    })
}

fn finish_pd_import(
    pool: &Pool,
    cache: &mut VeriCache,
    expected_tokens: usize,
    res: HydrateResult,
) -> Result<PdImportStep, PoolError> {
    if res.hydrated_tokens != expected_tokens {
        let actual = res.hydrated_tokens;
        let _ = pool.abort(cache, res.lease, None);
        return Err(PoolError::CacheBridge {
            detail: format!(
                "P/D import hydrated {actual} tokens, expected exact manifest token_len {expected_tokens}"
            ),
        });
    }
    Ok(PdImportStep::Ready(Box::new(res)))
}

/// Advances an in-flight [`PdImportJob`] by one non-blocking tick.
pub fn poll_pd_import(
    pool: &Pool,
    cache: &mut VeriCache,
    mut job: PdImportJob,
) -> Result<PdImportStep, PoolError> {
    pool.check_pool_id(job.pool_id)?;
    let _ = pool.poll(cache)?;

    match job.phase {
        ImportPhase::WaitingGrants {
            expected_tags,
            prompt_tokens,
            media_spans,
            target_tokens,
            stream,
        } => {
            let all_present = {
                let state = lock_unpoisoned(&pool.pd_state);
                expected_tags
                    .iter()
                    .all(|(_, tag)| state.inbound_grants.contains_key(tag))
            };
            if !all_present {
                job.phase = ImportPhase::WaitingGrants {
                    expected_tags,
                    prompt_tokens,
                    media_spans,
                    target_tokens,
                    stream,
                };
                return Ok(PdImportStep::Pending(job));
            }

            let mut remote_map = BTreeMap::new();
            {
                let mut state = lock_unpoisoned(&pool.pd_state);
                for (key, tag) in &expected_tags {
                    if let Some(grant) = state.inbound_grants.remove(tag) {
                        remote_map.insert(key.0, grant);
                    }
                }
            }

            let h_job = begin_hydrate(
                pool,
                cache,
                HydrateRequest {
                    tenant: TenantId::DEFAULT,
                    local_prefix: None,
                    prompt_tokens: &prompt_tokens,
                    media_spans: &media_spans,
                    max_hydrate_tokens: job.token_len,
                    target_tokens,
                    stream,
                    remote_grants: Some((PeerId(job.source_node_id), &remote_map)),
                },
            )?;
            match poll_hydrate(pool, cache, h_job)? {
                HydrateStep::Ready(res) => finish_pd_import(pool, cache, job.token_len, res),
                HydrateStep::Pending(next_h) => {
                    job.phase = ImportPhase::Hydrating(Box::new(next_h));
                    Ok(PdImportStep::Pending(job))
                }
            }
        }
        ImportPhase::Hydrating(h_job) => match poll_hydrate(pool, cache, *h_job)? {
            HydrateStep::Ready(res) => finish_pd_import(pool, cache, job.token_len, res),
            HydrateStep::Pending(next_h) => {
                job.phase = ImportPhase::Hydrating(Box::new(next_h));
                Ok(PdImportStep::Pending(job))
            }
        },
    }
}

/// Cancels an in-flight [`PdImportJob`], aborting `StageDag` handles and discarding cached grants.
pub fn cancel_pd_import(pool: &Pool, cache: &mut VeriCache, job: PdImportJob) {
    discard_inbound_grants(pool, &job.all_tags);
    if let ImportPhase::Hydrating(mut h_job) = job.phase {
        crate::pool::hydrate::cancel_hydrate_job(cache, &mut h_job);
    }
}

fn try_bind_or_stage_dram(
    cache: &mut VeriCache,
    peer_node_id: u64,
    entry: &mut ExportEntry,
    transient_dram: &mut Vec<(TenantId, ArenaId, ObjectKey)>,
) -> Result<(), PoolError> {
    let sub = SubRange {
        byte_offset: 0,
        byte_len: entry.frame_bytes,
    };
    match cache.grant_remote_read(PeerId(peer_node_id), &entry.source_block, sub) {
        Ok(tag) => {
            entry.grant_tag = Some(tag);
            Ok(())
        }
        Err(_) if entry.source_block.tier() == TierKind::Gpu => {
            // GPUDirect VRAM MR unavailable: stage transient DRAM copy through VeriCache and
            // bind the Type-2B memory window once the DRAM frame reaches Published state.
            let copy_out = cache
                .copy_to_tier_for_tenant_async(
                    TenantId::DEFAULT,
                    entry.arena,
                    entry.key,
                    TierKind::Gpu,
                    TierKind::Dram,
                    &TransferOpts::new(),
                )
                .map_err(map_cache_err)?;
            if !copy_out.deduplicated {
                transient_dram.push((TenantId::DEFAULT, entry.arena, entry.key));
            }
            if copy_out.block.is_published() {
                let tag = cache
                    .grant_remote_read(PeerId(peer_node_id), &copy_out.block, sub)
                    .map_err(map_cache_err)?;
                entry.grant_tag = Some(tag);
            }
            entry.fallback_dram = Some(copy_out.block);
            Ok(())
        }
        Err(err) => Err(map_cache_err(err)),
    }
}

#[cfg(test)]
mod tests {
    use vericache::{ArenaConfig, CacheConfig, DramTierConfig, HostBacking, VersionId};

    use super::*;
    use crate::keys::{KeyNamespace, layout_fingerprint, recommended_frame_size};
    use crate::pool::PoolConfig;
    use crate::spec::StateSpec;

    fn open_paged_cpu_pool() -> (Pool, VeriCache, Vec<StateSpec>) {
        let specs = vec![StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        }];
        let frame_size = recommended_frame_size(&specs).expect("frame size");
        let fp = layout_fingerprint(&specs, "pd-unit").expect("fp");
        let ns = KeyNamespace::new("tenant-pd", fp).expect("ns");
        let cache = VeriCache::open(CacheConfig::multi_arena(
            0,
            vec![ArenaConfig {
                id: PAGED_ARENA,
                block_size: frame_size,
                reserved_prefix_blocks: 0,
                gpu: None,
                dram: Some(DramTierConfig {
                    num_blocks: 8,
                    backing: HostBacking::Owned,
                }),
                nvme: None,
            }],
        ))
        .expect("open cpu cache");
        let pool = Pool::new(PoolConfig::from_specs(&specs, 8, 0).expect("cfg"), ns).expect("pool");
        (pool, cache, specs)
    }

    #[test]
    fn pd_export_job_drop_enqueues_deferred_revoke_and_cleans_completed_binds() {
        let (pool, mut cache, _) = open_paged_cpu_pool();
        let (mut lease, _) = pool.lease(&mut cache, 4).expect("lease");
        lease.advance_filled_tokens(&[1, 2, 3, 4]).expect("advance");
        let (ckpt, _) = pool.checkpoint(&mut cache, &mut lease, None).expect("ckpt");
        let block = collect_chain_blocks(&ckpt).pop().expect("page block");
        let key = block.key();

        let tag = 4242u64;
        lock_unpoisoned(&pool.pd_state).completed_binds.insert(tag);
        let job = PdExportJob {
            pool_id: pool.id(),
            source_node_id: 1,
            peer_node_id: 2,
            token_len: 4,
            entries: vec![ExportEntry {
                arena: PAGED_ARENA,
                is_per_seq: false,
                key,
                frame_bytes: 1024,
                source_block: block,
                fallback_dram: None,
                grant_tag: Some(tag),
            }],
            transient_dram: Vec::new(),
            deferred_revokes: Arc::clone(&pool.deferred_revokes),
            disarmed: false,
        };
        drop(job);
        assert!(has_pending_pd_revokes(&pool));

        // Polling drains the deferred revoke (even when no RDMA peer exists, Err clears the tag
        // and scrubs stale completed_binds entries cleanly).
        let _ = pool.poll(&mut cache).expect("poll");
        assert!(!has_pending_pd_revokes(&pool));
        assert!(
            !lock_unpoisoned(&pool.pd_state)
                .completed_binds
                .contains(&tag)
        );
        drop(ckpt);
        drop(lease);
        let _ = pool.poll(&mut cache).expect("final poll");
        cache.shutdown().expect("shutdown");
    }

    #[test]
    fn pd_import_local_hit_waits_for_and_drains_all_inbound_grants() {
        let (pool, mut cache, _) = open_paged_cpu_pool();
        let prompt = [10u32, 20, 30, 40];
        let (mut lease, _) = pool.lease(&mut cache, 4).expect("lease");
        lease.advance_filled_tokens(&prompt).expect("advance");
        let (ckpt, _) = pool.checkpoint(&mut cache, &mut lease, None).expect("ckpt");
        let page_key = collect_chain_blocks(&ckpt)[0].key().0;
        drop(ckpt);
        drop(lease);
        let _ = pool.poll(&mut cache).expect("poll");

        // Even though `page_key` is already live locally, begin_pd_import must wait for the
        // manifest's GrantCapFrame to arrive and drain it so inbound_grants never leaks.
        let grant_tag = 777u64;
        let manifest = PdRankManifest {
            source_node_id: 9,
            layout_fingerprint: pool.namespace().layout_fingerprint(),
            weight_epoch: pool.namespace().weight_epoch(),
            tokens_per_page: 4,
            token_len: 4,
            page_grants: vec![PdBlockGrant {
                key: page_key,
                grant_tag,
            }],
            per_seq_grant: None,
        };
        let extended = [10u32, 20, 30, 40, 99];
        let job = begin_pd_import(&pool, &mut cache, &manifest, &extended, 8, None)
            .expect("begin_pd_import");
        let job = match poll_pd_import(&pool, &mut cache, job).expect("poll waiting") {
            PdImportStep::Pending(j) => j,
            PdImportStep::Ready(_) => panic!("must wait until manifest grant arrives"),
        };

        lock_unpoisoned(&pool.pd_state).inbound_grants.insert(
            grant_tag,
            GrantCapFrame {
                grant_tag,
                peer_node: 9,
                remote_addr: 0x1000,
                rkey: 1,
                range: SubRange {
                    byte_offset: 0,
                    byte_len: 1024,
                },
                version: VersionId(1),
            },
        );
        let res = match poll_pd_import(&pool, &mut cache, job).expect("poll ready") {
            PdImportStep::Ready(res) => res,
            PdImportStep::Pending(_) => panic!("local hit + grant arrived must finish"),
        };
        assert_eq!(res.hydrated_tokens, 4);
        assert!(
            lock_unpoisoned(&pool.pd_state).inbound_grants.is_empty(),
            "all manifest inbound grants must be drained with zero leak"
        );
        drop(res);
        let _ = pool.poll(&mut cache).expect("poll cleanup");
        cache.shutdown().expect("shutdown");
    }
}
