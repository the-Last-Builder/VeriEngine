//! Composable policy layer ([`ManagedCache`]), pluggable policy traits, and 2-hop [`StagePipeline`].
//!
//! Built strictly over [`VeriCache`]'s public primitives using a private [`EventCursor`] so policy
//! state stays isolated from external cluster-directory consumers with zero re-entrant eviction.

use std::collections::BTreeMap;

use vericache_core::spec::{ArenaId, ObjectKey};

use crate::cache::VeriCache;
use crate::config::PeerInfo;
use crate::error::CacheError;
use crate::handles::{
    BlockRef, CacheEvent, EventCursor, EventReadResult, EvictMode, EvictOutcome, FetchSource,
    FreeFence, FreezeOutcome, InFlightMut, InboundFetch, MutBlock, PollReport, ResidentEntry,
    TransferOpts,
};
use crate::types::{
    BlockState, DataDomain, EventFence, HitSource, PeerId, SealMode, TierKind, TierMask,
};

// ============================================================================
// Policy Traits & Default Implementations
// ============================================================================

/// Key-based eviction state machine (zero `FrameId` exposure; non-destructive `select_victims`).
pub trait EvictionPolicy {
    fn on_insert(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey);
    fn on_insert_cold(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey) {
        self.on_insert(arena, tier, key);
    }
    fn on_hit(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey);
    fn on_pin(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey);
    fn on_unpin(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey);
    fn on_remove(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey);
    fn select_victims(
        &self,
        arena: ArenaId,
        tier: TierKind,
        count: usize,
        out: &mut Vec<ObjectKey>,
    );
    fn on_lag_resync(&mut self, arena: ArenaId, tier: TierKind, resident: &[ResidentEntry]);
}

#[derive(Default)]
struct TierLru {
    key_to_stamp: BTreeMap<ObjectKey, (u8, u64)>,
    order: BTreeMap<(u8, u64), ObjectKey>,
    pinned: BTreeMap<ObjectKey, bool>,
}

impl TierLru {
    fn insert(&mut self, key: ObjectKey, priority: u8, tick: u64) {
        if let Some(old) = self.key_to_stamp.insert(key, (priority, tick)) {
            self.order.remove(&old);
        }
        self.order.insert((priority, tick), key);
        self.pinned.entry(key).or_insert(false);
    }

    fn touch(&mut self, key: ObjectKey, tick: u64) {
        if let Some(old) = self.key_to_stamp.insert(key, (1, tick)) {
            self.order.remove(&old);
        }
        self.order.insert((1, tick), key);
        self.pinned.entry(key).or_insert(false);
    }

    fn set_pinned(&mut self, key: ObjectKey, is_pinned: bool) {
        if self.key_to_stamp.contains_key(&key) {
            self.pinned.insert(key, is_pinned);
        }
    }

    fn remove(&mut self, key: ObjectKey) {
        if let Some(old) = self.key_to_stamp.remove(&key) {
            self.order.remove(&old);
        }
        self.pinned.remove(&key);
    }

    fn select(&self, count: usize, out: &mut Vec<ObjectKey>) {
        if count == 0 {
            return;
        }
        let mut emitted = 0usize;
        for &key in self.order.values() {
            if !self.pinned.get(&key).copied().unwrap_or(false) {
                out.push(key);
                emitted += 1;
                if emitted >= count {
                    break;
                }
            }
        }
    }
}

/// Deterministic two-band LRU eviction policy (cold/demoted band 0 evicted before hot band 1).
#[derive(Default)]
pub struct LruEviction {
    clock: u64,
    tiers: BTreeMap<(ArenaId, TierKind), TierLru>,
}

impl LruEviction {
    pub fn new() -> Self {
        Self::default()
    }

    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }
}

impl EvictionPolicy for LruEviction {
    fn on_insert(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey) {
        let tick = self.next_tick();
        self.tiers
            .entry((arena, tier))
            .or_default()
            .insert(key, 1, tick);
    }

    fn on_insert_cold(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey) {
        let tick = self.next_tick();
        self.tiers
            .entry((arena, tier))
            .or_default()
            .insert(key, 0, tick);
    }

    fn on_hit(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey) {
        let tick = self.next_tick();
        if let Some(t) = self.tiers.get_mut(&(arena, tier))
            && t.key_to_stamp.contains_key(&key)
        {
            t.touch(key, tick);
        }
    }

    fn on_pin(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey) {
        if let Some(t) = self.tiers.get_mut(&(arena, tier)) {
            t.set_pinned(key, true);
        }
    }

    fn on_unpin(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey) {
        if let Some(t) = self.tiers.get_mut(&(arena, tier)) {
            t.set_pinned(key, false);
        }
    }

    fn on_remove(&mut self, arena: ArenaId, tier: TierKind, key: ObjectKey) {
        if let Some(t) = self.tiers.get_mut(&(arena, tier)) {
            t.remove(key);
        }
    }

    fn select_victims(
        &self,
        arena: ArenaId,
        tier: TierKind,
        count: usize,
        out: &mut Vec<ObjectKey>,
    ) {
        if let Some(t) = self.tiers.get(&(arena, tier)) {
            t.select(count, out);
        }
    }

    fn on_lag_resync(&mut self, arena: ArenaId, tier: TierKind, resident: &[ResidentEntry]) {
        let mut rebuilt = TierLru::default();
        for entry in resident {
            let tick = self.next_tick();
            rebuilt.insert(entry.key, 1, tick);
            rebuilt.set_pinned(entry.key, entry.pinned);
        }
        self.tiers.insert((arena, tier), rebuilt);
    }
}

/// Demotion behavior when freeing capacity on a hotter tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DemoteMode {
    /// O(1) non-blocking drop if an identical replica already exists on `fallback_target` (or colder);
    /// otherwise kick async demotion to `fallback_target` and return `TierFull` until `poll()` completes.
    DropCleanOrKickAsync { fallback_target: TierKind },
    /// Always kick async demotion to `target` before evicting from `from_tier`.
    KickAsyncTo(TierKind),
    /// Discard immediately without copying.
    Drop,
}

/// Deterministic integer block watermarks for proactive background spills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpillWatermark {
    pub low_free_blocks: usize,
    pub target_free_blocks: usize,
    pub max_in_flight: usize,
}

/// Tiering, demotion, watermark, and promotion hint policy.
pub trait TieringPolicy {
    fn demote_action(
        &self,
        arena: ArenaId,
        from_tier: TierKind,
        key: ObjectKey,
        resident: TierMask,
    ) -> DemoteMode;

    fn watermark(&self, arena: ArenaId, tier: TierKind) -> Option<SpillWatermark>;

    fn promote_on_hit(
        &self,
        arena: ArenaId,
        from: HitSource,
        consumer: DataDomain,
        key: ObjectKey,
    ) -> Option<TierKind>;
}

/// Default cascading tiering policy (`Gpu -> Dram -> Nvme -> Drop`).
#[derive(Clone, Debug, Default)]
pub struct CascadeTiering {
    pub demote_gpu_to_dram: bool,
    pub demote_dram_to_nvme: bool,
    pub watermarks: BTreeMap<(ArenaId, TierKind), SpillWatermark>,
}

impl CascadeTiering {
    /// Default pure-cache tiering (drops clean/unbacked victims immediately; optional watermarks).
    pub fn new() -> Self {
        Self {
            demote_gpu_to_dram: false,
            demote_dram_to_nvme: false,
            watermarks: BTreeMap::new(),
        }
    }

    /// Enable cascading async demotion (`Gpu -> Dram`, `Dram -> Nvme`).
    pub fn cascading() -> Self {
        Self {
            demote_gpu_to_dram: true,
            demote_dram_to_nvme: true,
            watermarks: BTreeMap::new(),
        }
    }

    pub fn with_watermark(
        mut self,
        arena: ArenaId,
        tier: TierKind,
        watermark: SpillWatermark,
    ) -> Self {
        self.watermarks.insert((arena, tier), watermark);
        self
    }
}

impl TieringPolicy for CascadeTiering {
    fn demote_action(
        &self,
        _arena: ArenaId,
        from_tier: TierKind,
        _key: ObjectKey,
        _resident: TierMask,
    ) -> DemoteMode {
        match from_tier {
            TierKind::Gpu if self.demote_gpu_to_dram => DemoteMode::DropCleanOrKickAsync {
                fallback_target: TierKind::Dram,
            },
            TierKind::Dram if self.demote_dram_to_nvme => DemoteMode::DropCleanOrKickAsync {
                fallback_target: TierKind::Nvme,
            },
            _ => DemoteMode::Drop,
        }
    }

    fn watermark(&self, arena: ArenaId, tier: TierKind) -> Option<SpillWatermark> {
        self.watermarks.get(&(arena, tier)).copied()
    }

    fn promote_on_hit(
        &self,
        _arena: ArenaId,
        from: HitSource,
        consumer: DataDomain,
        _key: ObjectKey,
    ) -> Option<TierKind> {
        match (consumer, from) {
            (DataDomain::Gpu, HitSource::Local(TierKind::Dram | TierKind::Nvme)) => {
                Some(TierKind::Gpu)
            }
            (DataDomain::Host, HitSource::Local(TierKind::Nvme)) => Some(TierKind::Dram),
            (DataDomain::Gpu, HitSource::Remote { .. }) => Some(TierKind::Gpu),
            (DataDomain::Host, HitSource::Remote { .. }) => Some(TierKind::Dram),
            _ => None,
        }
    }
}

/// Pluggable peer routing locator (directory client, consistent hash, or broadcast probe).
pub trait PeerLocator {
    fn locate(&self, arena: ArenaId, key: ObjectKey, peers: &[PeerInfo], out: &mut Vec<PeerId>);
    fn prefer_gdr(&self, _arena: ArenaId, consumer: DataDomain, peer: &PeerInfo) -> bool {
        consumer == DataDomain::Gpu && peer.supports_gdr
    }
    fn on_peer_hit(&mut self, _peer: PeerId, _arena: ArenaId, _key: ObjectKey) {}
    fn on_peer_miss(&mut self, _peer: PeerId, _arena: ArenaId, _key: ObjectKey) {}
}

/// Default peer locator probing all connected peers in deterministic order.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProbeAllPeers;

impl PeerLocator for ProbeAllPeers {
    fn locate(&self, _arena: ArenaId, _key: ObjectKey, peers: &[PeerInfo], out: &mut Vec<PeerId>) {
        for p in peers {
            if p.state == crate::config::PeerState::Connected {
                out.push(p.peer);
            }
        }
    }
}

/// Admission decision for one inbound remote fetch request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InboundDecision {
    GrantFrom(TierKind),
    StageFromNvmeThenGrant,
    Defer,
    Reject,
}

/// Policy controlling how inbound remote RDMA fetch requests are admitted, deferred, or rejected.
pub trait InboundPeerPolicy {
    fn decide(
        &self,
        req: &InboundFetch,
        resident: TierMask,
        local_dram_free: usize,
        peer_bind_budget: usize,
        in_flight_nvme_warms: usize,
    ) -> InboundDecision;
}

/// Default noisy-neighbor-safe inbound admission policy.
#[derive(Clone, Copy, Debug)]
pub struct DefaultInboundPolicy {
    pub allow_nvme_warm: bool,
    pub max_in_flight_nvme_warms: usize,
    pub min_free_dram_for_nvme_warm: usize,
}

impl Default for DefaultInboundPolicy {
    fn default() -> Self {
        Self {
            allow_nvme_warm: false,
            max_in_flight_nvme_warms: 8,
            min_free_dram_for_nvme_warm: 4,
        }
    }
}

impl InboundPeerPolicy for DefaultInboundPolicy {
    fn decide(
        &self,
        _req: &InboundFetch,
        resident: TierMask,
        local_dram_free: usize,
        peer_bind_budget: usize,
        in_flight_nvme_warms: usize,
    ) -> InboundDecision {
        if resident.contains(TierKind::Gpu) {
            return if peer_bind_budget > 0 {
                InboundDecision::GrantFrom(TierKind::Gpu)
            } else {
                InboundDecision::Defer
            };
        }
        if resident.contains(TierKind::Dram) {
            return if peer_bind_budget > 0 {
                InboundDecision::GrantFrom(TierKind::Dram)
            } else {
                InboundDecision::Defer
            };
        }
        if self.allow_nvme_warm
            && resident.contains(TierKind::Nvme)
            && local_dram_free >= self.min_free_dram_for_nvme_warm
            && in_flight_nvme_warms < self.max_in_flight_nvme_warms
        {
            return InboundDecision::StageFromNvmeThenGrant;
        }
        InboundDecision::Reject
    }
}

// ============================================================================
// ManagedCache
// ============================================================================

/// Default [`ManagedCache`] alias combining LRU eviction, cascading tiering, full-peer probing,
/// and noisy-neighbor-safe inbound admission.
pub type DefaultManagedCache =
    ManagedCache<LruEviction, CascadeTiering, ProbeAllPeers, DefaultInboundPolicy>;

/// Composable policy wrapper over [`VeriCache`] using a private [`EventCursor`].
pub struct ManagedCache<E, T, L, I> {
    core: VeriCache,
    cursor: EventCursor,
    eviction: E,
    tiering: T,
    peers: L,
    inbound: I,
    pending_demotions: BTreeMap<(ArenaId, TierKind, ObjectKey), BlockRef>,
    pending_inbound_warms: Vec<(InboundFetch, BlockRef)>,
    deferred_inbound: Vec<InboundFetch>,
    scratch_events: Vec<CacheEvent>,
    scratch_victims: Vec<ObjectKey>,
}

impl ManagedCache<LruEviction, CascadeTiering, ProbeAllPeers, DefaultInboundPolicy> {
    /// Wrap `core` with default policies ([`LruEviction`], [`CascadeTiering::new`],
    /// [`ProbeAllPeers`], [`DefaultInboundPolicy`]).
    pub fn with_defaults(core: VeriCache) -> DefaultManagedCache {
        Self::new(
            core,
            LruEviction::new(),
            CascadeTiering::new(),
            ProbeAllPeers,
            DefaultInboundPolicy::default(),
        )
    }
}

impl<E: EvictionPolicy, T: TieringPolicy, L: PeerLocator, I: InboundPeerPolicy>
    ManagedCache<E, T, L, I>
{
    pub fn new(core: VeriCache, mut eviction: E, tiering: T, peers: L, inbound: I) -> Self {
        let cursor = core.event_cursor();
        let mut buf = Vec::new();
        for (arena, tier) in core.configured_arena_tiers() {
            buf.clear();
            core.snapshot_resident(arena, tier, &mut buf);
            if !buf.is_empty() {
                eviction.on_lag_resync(arena, tier, &buf);
            }
        }
        Self {
            core,
            cursor,
            eviction,
            tiering,
            peers,
            inbound,
            pending_demotions: BTreeMap::new(),
            pending_inbound_warms: Vec::new(),
            deferred_inbound: Vec::new(),
            scratch_events: Vec::new(),
            scratch_victims: Vec::new(),
        }
    }

    /// Synchronize policy eviction state from this instance's private [`EventCursor`].
    pub fn sync_events(&mut self) {
        self.scratch_events.clear();
        let res = self
            .core
            .read_events(&mut self.cursor, &mut self.scratch_events);
        if matches!(res, EventReadResult::Lagged { .. }) {
            let mut snap = Vec::new();
            for (arena, tier) in self.core.configured_arena_tiers() {
                snap.clear();
                self.core.snapshot_resident(arena, tier, &mut snap);
                self.eviction.on_lag_resync(arena, tier, &snap);
            }
            return;
        }
        for ev in self.scratch_events.drain(..) {
            match ev {
                CacheEvent::Published {
                    arena,
                    tier,
                    key,
                    cold_hint,
                    ..
                } => {
                    if cold_hint {
                        self.eviction.on_insert_cold(arena, tier, key);
                    } else {
                        self.eviction.on_insert(arena, tier, key);
                    }
                }
                CacheEvent::Hit { arena, tier, key } => {
                    self.eviction.on_hit(arena, tier, key);
                }
                CacheEvent::Pinned { arena, tier, key } => {
                    self.eviction.on_pin(arena, tier, key);
                }
                CacheEvent::Unpinned { arena, tier, key } => {
                    self.eviction.on_unpin(arena, tier, key);
                }
                CacheEvent::Evicted {
                    arena, tier, key, ..
                } => {
                    self.eviction.on_remove(arena, tier, key);
                }
                CacheEvent::TransferCompleted { .. } | CacheEvent::PeerStateChanged { .. } => {}
            }
        }
    }

    /// Non-reentrant maintenance cycle:
    /// (1) `core.poll()` -> (2) `sync_events()` -> (3) retire completed demotions ->
    /// (4) drive proactive watermark spills -> (5) admit inbound remote fetches ->
    /// (6) follow-up `core.poll()` if grants posted.
    pub fn poll(&mut self) -> Result<PollReport, CacheError> {
        let mut report = self.core.poll()?;
        self.sync_events();

        // 3. Retire completed demotions.
        let mut completed_demotions = Vec::new();
        for (&(arena, src_tier, key), dst_ref) in &self.pending_demotions {
            match dst_ref.state() {
                BlockState::Published => completed_demotions.push((arena, src_tier, key, true)),
                BlockState::Aborted => completed_demotions.push((arena, src_tier, key, false)),
                BlockState::Sealing => {}
            }
        }
        if !completed_demotions.is_empty() {
            for (arena, src_tier, key, ok) in completed_demotions {
                self.pending_demotions.remove(&(arena, src_tier, key));
                if ok {
                    let _ = self.core.evict(arena, key, src_tier, EvictMode::IfUnpinned);
                }
            }
            self.sync_events();
        }

        // 4. Drive proactive watermark spills.
        for (arena, tier) in self.core.configured_arena_tiers() {
            let Some(wm) = self.tiering.watermark(arena, tier) else {
                continue;
            };
            let Some(stats) = self.core.tier_stats(arena, tier) else {
                continue;
            };
            if (stats.free_blocks as usize) >= wm.low_free_blocks {
                continue;
            }
            let in_flight_here = self
                .pending_demotions
                .keys()
                .filter(|&&(a, t, _)| a == arena && t == tier)
                .count();
            let budget = wm.max_in_flight.saturating_sub(in_flight_here);
            let deficit = wm
                .target_free_blocks
                .saturating_sub(stats.free_blocks as usize);
            let want = budget.min(deficit);
            if want == 0 {
                continue;
            }
            self.scratch_victims.clear();
            self.eviction
                .select_victims(arena, tier, want * 2, &mut self.scratch_victims);
            let mut kicked = 0usize;
            for key in std::mem::take(&mut self.scratch_victims) {
                if kicked >= want {
                    break;
                }
                let resident = self.core.resident_tiers(arena, key);
                match self.tiering.demote_action(arena, tier, key, resident) {
                    DemoteMode::Drop => {
                        if let Ok(EvictOutcome::Reclaimed) =
                            self.core.evict(arena, key, tier, EvictMode::IfUnpinned)
                        {
                            kicked += 1;
                        }
                    }
                    DemoteMode::DropCleanOrKickAsync { fallback_target } => {
                        if resident.contains(fallback_target)
                            || resident.has_colder_than(tier)
                            || self.core.tier_stats(arena, fallback_target).is_none()
                        {
                            if let Ok(EvictOutcome::Reclaimed) =
                                self.core.evict(arena, key, tier, EvictMode::IfUnpinned)
                            {
                                kicked += 1;
                            }
                        } else if !self.pending_demotions.contains_key(&(arena, tier, key)) {
                            let opts = TransferOpts::new().cold();
                            match self.core.copy_to_tier_async(
                                arena,
                                key,
                                tier,
                                fallback_target,
                                &opts,
                            ) {
                                Ok(out) => {
                                    if out.block.is_published() {
                                        drop(out);
                                        if let Ok(EvictOutcome::Reclaimed) =
                                            self.core.evict(arena, key, tier, EvictMode::IfUnpinned)
                                        {
                                            kicked += 1;
                                        }
                                    } else {
                                        self.pending_demotions
                                            .insert((arena, tier, key), out.block);
                                        kicked += 1;
                                    }
                                }
                                Err(CacheError::TierFull { .. }) => {
                                    if self
                                        .ensure_capacity_inner(arena, fallback_target, 1, 1)
                                        .is_ok()
                                        && let Ok(out) = self.core.copy_to_tier_async(
                                            arena,
                                            key,
                                            tier,
                                            fallback_target,
                                            &opts,
                                        )
                                    {
                                        if out.block.is_published() {
                                            drop(out);
                                            if let Ok(EvictOutcome::Reclaimed) = self.core.evict(
                                                arena,
                                                key,
                                                tier,
                                                EvictMode::IfUnpinned,
                                            ) {
                                                kicked += 1;
                                            }
                                        } else {
                                            self.pending_demotions
                                                .insert((arena, tier, key), out.block);
                                            kicked += 1;
                                        }
                                    }
                                }
                                Err(_) => {}
                            }
                        }
                    }
                    DemoteMode::KickAsyncTo(target) => {
                        if self.core.tier_stats(arena, target).is_none() {
                            if let Ok(EvictOutcome::Reclaimed) =
                                self.core.evict(arena, key, tier, EvictMode::IfUnpinned)
                            {
                                kicked += 1;
                            }
                        } else if !self.pending_demotions.contains_key(&(arena, tier, key)) {
                            let opts = TransferOpts::new().cold();
                            match self
                                .core
                                .copy_to_tier_async(arena, key, tier, target, &opts)
                            {
                                Ok(out) => {
                                    if out.block.is_published() {
                                        drop(out);
                                        if let Ok(EvictOutcome::Reclaimed) =
                                            self.core.evict(arena, key, tier, EvictMode::IfUnpinned)
                                        {
                                            kicked += 1;
                                        }
                                    } else {
                                        self.pending_demotions
                                            .insert((arena, tier, key), out.block);
                                        kicked += 1;
                                    }
                                }
                                Err(CacheError::TierFull { .. }) => {
                                    if self.ensure_capacity_inner(arena, target, 1, 1).is_ok()
                                        && let Ok(out) = self
                                            .core
                                            .copy_to_tier_async(arena, key, tier, target, &opts)
                                    {
                                        if out.block.is_published() {
                                            drop(out);
                                            if let Ok(EvictOutcome::Reclaimed) = self.core.evict(
                                                arena,
                                                key,
                                                tier,
                                                EvictMode::IfUnpinned,
                                            ) {
                                                kicked += 1;
                                            }
                                        } else {
                                            self.pending_demotions
                                                .insert((arena, tier, key), out.block);
                                            kicked += 1;
                                        }
                                    }
                                }
                                Err(_) => {}
                            }
                        }
                    }
                }
            }
        }

        // 5. Admit inbound remote fetches & advance completed NVMe warms.
        let mut grants_to_post: Vec<(InboundFetch, TierKind)> = Vec::new();
        let mut i = 0;
        while i < self.pending_inbound_warms.len() {
            match self.pending_inbound_warms[i].1.state() {
                BlockState::Published => {
                    let (req, _blk) = self.pending_inbound_warms.swap_remove(i);
                    grants_to_post.push((req, TierKind::Dram));
                }
                BlockState::Aborted => {
                    let (req, _blk) = self.pending_inbound_warms.swap_remove(i);
                    let _ = self.core.reject_inbound_fetch(req);
                }
                BlockState::Sealing => {
                    i += 1;
                }
            }
        }

        let mut incoming = std::mem::take(&mut self.deferred_inbound);
        incoming.extend(self.core.take_inbound_fetches());
        let mut next_deferred = Vec::new();
        for req in incoming {
            let mut resident = self.core.resident_tiers(req.arena, req.key);
            if !self.core.tier_rdma_capable(req.arena, TierKind::Gpu) {
                resident = resident.without(TierKind::Gpu);
            }
            if !self.core.tier_rdma_capable(req.arena, TierKind::Dram) {
                resident = resident.without(TierKind::Dram).without(TierKind::Nvme);
            }
            let dram_free = self
                .core
                .tier_stats(req.arena, TierKind::Dram)
                .map_or(0, |s| s.free_blocks as usize);
            let bind_budget = self.core.peer_bind_budget(req.peer).unwrap_or(0);
            match self.inbound.decide(
                &req,
                resident,
                dram_free,
                bind_budget,
                self.pending_inbound_warms.len(),
            ) {
                InboundDecision::GrantFrom(tier) => {
                    grants_to_post.push((req, tier));
                }
                InboundDecision::StageFromNvmeThenGrant => {
                    let opts = TransferOpts::new().cold();
                    match self.core.copy_to_tier_async(
                        req.arena,
                        req.key,
                        TierKind::Nvme,
                        TierKind::Dram,
                        &opts,
                    ) {
                        Ok(out) => {
                            if out.block.is_published() {
                                grants_to_post.push((req, TierKind::Dram));
                            } else {
                                self.pending_inbound_warms.push((req, out.block));
                            }
                        }
                        Err(_) => {
                            let _ = self.core.reject_inbound_fetch(req);
                        }
                    }
                }
                InboundDecision::Defer => {
                    next_deferred.push(req);
                }
                InboundDecision::Reject => {
                    let _ = self.core.reject_inbound_fetch(req);
                }
            }
        }
        self.deferred_inbound = next_deferred;

        let mut posted_any = false;
        if !grants_to_post.is_empty() {
            let outcomes = self.core.grant_inbound_fetch_batch(&grants_to_post);
            for (idx, res) in outcomes.into_iter().enumerate() {
                match res {
                    Ok(()) => posted_any = true,
                    Err(CacheError::QueueFull { .. }) => {
                        self.deferred_inbound.push(grants_to_post[idx].0);
                    }
                    Err(_) => {
                        let _ = self.core.reject_inbound_fetch(grants_to_post[idx].0);
                    }
                }
            }
        }

        if posted_any {
            let follow = self.core.poll()?;
            report.rdma_cqes += follow.rdma_cqes;
            report.blocks_reclaimed += follow.blocks_reclaimed;
            report.events_emitted += follow.events_emitted;
        }
        self.sync_events();
        Ok(report)
    }

    /// Non-blocking space reclamation: drops clean/unbacked victims immediately; kicks async
    /// demotion for dirty victims (cascading down to colder tiers when full, returning `TierFull`
    /// rather than blocking when async transfers must complete first).
    pub fn ensure_capacity(
        &mut self,
        arena: ArenaId,
        tier: TierKind,
        needed: usize,
    ) -> Result<(), CacheError> {
        self.ensure_capacity_inner(arena, tier, needed, 0)
    }

    fn ensure_capacity_inner(
        &mut self,
        arena: ArenaId,
        tier: TierKind,
        needed: usize,
        depth: usize,
    ) -> Result<(), CacheError> {
        self.sync_events();
        let _ = self.core.reclaim(arena, tier, needed);
        let Some(initial) = self.core.tier_stats(arena, tier) else {
            return Err(CacheError::Unsupported {
                detail: format!("tier {tier:?} not configured on arena {}", arena.0),
            });
        };
        if (initial.free_blocks as usize) >= needed {
            return Ok(());
        }

        loop {
            let stats = self.core.tier_stats(arena, tier).unwrap_or_default();
            if (stats.free_blocks as usize) >= needed {
                return Ok(());
            }
            let deficit = needed.saturating_sub(stats.free_blocks as usize);
            let mut pending_async = self
                .pending_demotions
                .keys()
                .filter(|&&(a, t, _)| a == arena && t == tier)
                .count();
            self.scratch_victims.clear();
            self.eviction.select_victims(
                arena,
                tier,
                deficit
                    .saturating_mul(2)
                    .saturating_add(stats.pinned_blocks as usize)
                    .saturating_add(pending_async)
                    .max(8),
                &mut self.scratch_victims,
            );
            if self.scratch_victims.is_empty() {
                return Err(CacheError::TierFull {
                    arena,
                    tier,
                    free: stats.free_blocks,
                    draining: stats.draining_blocks,
                    pinned: stats.pinned_blocks,
                    sealing: stats.sealing_blocks,
                });
            }

            let mut freed_any = false;
            let victims = std::mem::take(&mut self.scratch_victims);
            for key in victims {
                let current_free = self
                    .core
                    .tier_stats(arena, tier)
                    .map_or(0, |s| s.free_blocks as usize);
                if current_free >= needed {
                    return Ok(());
                }
                let resident = self.core.resident_tiers(arena, key);
                match self.tiering.demote_action(arena, tier, key, resident) {
                    DemoteMode::Drop => {
                        if let Ok(EvictOutcome::Reclaimed) =
                            self.core.evict(arena, key, tier, EvictMode::IfUnpinned)
                        {
                            freed_any = true;
                        }
                    }
                    DemoteMode::DropCleanOrKickAsync { fallback_target } => {
                        if resident.contains(fallback_target) || resident.has_colder_than(tier) {
                            if let Ok(EvictOutcome::Reclaimed) =
                                self.core.evict(arena, key, tier, EvictMode::IfUnpinned)
                            {
                                freed_any = true;
                            }
                        } else if self.core.tier_stats(arena, fallback_target).is_none() {
                            // No colder tier configured on this arena; drop directly.
                            if let Ok(EvictOutcome::Reclaimed) =
                                self.core.evict(arena, key, tier, EvictMode::IfUnpinned)
                            {
                                freed_any = true;
                            }
                        } else if current_free.saturating_add(pending_async) < needed
                            && !self.pending_demotions.contains_key(&(arena, tier, key))
                        {
                            let opts = TransferOpts::new().cold();
                            match self.core.copy_to_tier_async(
                                arena,
                                key,
                                tier,
                                fallback_target,
                                &opts,
                            ) {
                                Ok(out) => {
                                    if out.block.is_published() {
                                        drop(out);
                                        if let Ok(EvictOutcome::Reclaimed) =
                                            self.core.evict(arena, key, tier, EvictMode::IfUnpinned)
                                        {
                                            freed_any = true;
                                        }
                                    } else {
                                        self.pending_demotions
                                            .insert((arena, tier, key), out.block);
                                        pending_async += 1;
                                    }
                                }
                                Err(CacheError::TierFull { .. }) if depth < 2 => {
                                    // Cascade reclamation down to `fallback_target` (e.g. evict
                                    // coldest NVMe victim) before retrying the demotion hop.
                                    if self
                                        .ensure_capacity_inner(arena, fallback_target, 1, depth + 1)
                                        .is_ok()
                                        && let Ok(out) = self.core.copy_to_tier_async(
                                            arena,
                                            key,
                                            tier,
                                            fallback_target,
                                            &opts,
                                        )
                                    {
                                        if out.block.is_published() {
                                            drop(out);
                                            if let Ok(EvictOutcome::Reclaimed) = self.core.evict(
                                                arena,
                                                key,
                                                tier,
                                                EvictMode::IfUnpinned,
                                            ) {
                                                freed_any = true;
                                            }
                                        } else {
                                            self.pending_demotions
                                                .insert((arena, tier, key), out.block);
                                            pending_async += 1;
                                        }
                                    }
                                }
                                Err(_) => {}
                            }
                        }
                    }
                    DemoteMode::KickAsyncTo(target) => {
                        if self.core.tier_stats(arena, target).is_none() {
                            if let Ok(EvictOutcome::Reclaimed) =
                                self.core.evict(arena, key, tier, EvictMode::IfUnpinned)
                            {
                                freed_any = true;
                            }
                        } else if current_free.saturating_add(pending_async) < needed
                            && !self.pending_demotions.contains_key(&(arena, tier, key))
                        {
                            let opts = TransferOpts::new().cold();
                            match self
                                .core
                                .copy_to_tier_async(arena, key, tier, target, &opts)
                            {
                                Ok(out) => {
                                    if out.block.is_published() {
                                        drop(out);
                                        if let Ok(EvictOutcome::Reclaimed) =
                                            self.core.evict(arena, key, tier, EvictMode::IfUnpinned)
                                        {
                                            freed_any = true;
                                        }
                                    } else {
                                        self.pending_demotions
                                            .insert((arena, tier, key), out.block);
                                        pending_async += 1;
                                    }
                                }
                                Err(CacheError::TierFull { .. }) if depth < 2 => {
                                    if self
                                        .ensure_capacity_inner(arena, target, 1, depth + 1)
                                        .is_ok()
                                        && let Ok(out) = self
                                            .core
                                            .copy_to_tier_async(arena, key, tier, target, &opts)
                                    {
                                        if out.block.is_published() {
                                            drop(out);
                                            if let Ok(EvictOutcome::Reclaimed) = self.core.evict(
                                                arena,
                                                key,
                                                tier,
                                                EvictMode::IfUnpinned,
                                            ) {
                                                freed_any = true;
                                            }
                                        } else {
                                            self.pending_demotions
                                                .insert((arena, tier, key), out.block);
                                            pending_async += 1;
                                        }
                                    }
                                }
                                Err(_) => {}
                            }
                        }
                    }
                }
            }
            self.sync_events();
            if !freed_any {
                let final_stats = self.core.tier_stats(arena, tier).unwrap_or_default();
                if (final_stats.free_blocks as usize) >= needed {
                    return Ok(());
                }
                return Err(CacheError::TierFull {
                    arena,
                    tier,
                    free: final_stats.free_blocks,
                    draining: final_stats.draining_blocks,
                    pinned: final_stats.pinned_blocks,
                    sealing: final_stats.sealing_blocks,
                });
            }
        }
    }

    /// Allocate a [`MutBlock`] on `(arena, tier)`, automatically reclaiming clean LRU victims if needed.
    pub fn alloc_mut(&mut self, arena: ArenaId, tier: TierKind) -> Result<MutBlock, CacheError> {
        self.ensure_capacity(arena, tier, 1)?;
        self.core.alloc_mut(arena, tier)
    }

    /// Insert host data into `(arena, TierKind::Dram)`, automatically evicting clean LRU victims if full.
    pub fn put_host(
        &mut self,
        arena: ArenaId,
        key: ObjectKey,
        data: &[u8],
    ) -> Result<FreezeOutcome, CacheError> {
        if let Some(existing) = self.core.pin(arena, key, TierKind::Dram)? {
            self.sync_events();
            return Ok(FreezeOutcome {
                block: existing,
                deduplicated: true,
            });
        }
        self.ensure_capacity(arena, TierKind::Dram, 1)?;
        let out = self
            .core
            .put_host(arena, key, data, SealMode::InsertIfAbsent)?;
        self.sync_events();
        Ok(out)
    }

    /// Pin `(arena, key)` on `dst_tier`, or kick 1-hop promotion from the hottest colder local tier.
    pub fn pin_or_promote_async(
        &mut self,
        arena: ArenaId,
        key: ObjectKey,
        dst_tier: TierKind,
        opts: &TransferOpts,
    ) -> Result<Option<BlockRef>, CacheError> {
        if let Some(hit) = self.core.pin(arena, key, dst_tier)? {
            self.sync_events();
            return Ok(Some(hit));
        }
        let presence = self.core.locate(arena, key);
        let src_tier = match dst_tier {
            TierKind::Gpu if presence.has_published_on(TierKind::Dram) => Some(TierKind::Dram),
            TierKind::Dram if presence.has_published_on(TierKind::Nvme) => Some(TierKind::Nvme),
            TierKind::Dram if presence.has_published_on(TierKind::Gpu) => Some(TierKind::Gpu),
            _ => None,
        };
        let Some(src) = src_tier else {
            return Ok(None);
        };
        // Pin source replica BEFORE reclaiming destination capacity so cascading eviction
        // cannot evict or clobber `(arena, key)` on `src` before the promotion hop starts.
        let Some(src_pin) = self.core.pin(arena, key, src)? else {
            self.sync_events();
            return Ok(None);
        };
        let copy_res = match self.ensure_capacity(arena, dst_tier, 1) {
            Ok(()) => self
                .core
                .copy_to_tier_async(arena, key, src, dst_tier, opts),
            Err(err) => Err(err),
        };
        drop(src_pin);
        let out = copy_res?;
        self.sync_events();
        Ok(Some(out.block))
    }

    #[inline]
    pub fn core(&self) -> &VeriCache {
        &self.core
    }

    /// Syncs the private cursor on entry so direct core operations remain coherent with policy state.
    pub fn core_mut(&mut self) -> &mut VeriCache {
        self.sync_events();
        &mut self.core
    }

    #[inline]
    pub fn eviction(&self) -> &E {
        &self.eviction
    }

    #[inline]
    pub fn tiering(&self) -> &T {
        &self.tiering
    }

    #[inline]
    pub fn peer_locator(&self) -> &L {
        &self.peers
    }

    #[inline]
    pub fn peer_locator_mut(&mut self) -> &mut L {
        &mut self.peers
    }

    #[inline]
    pub fn inbound_policy(&self) -> &I {
        &self.inbound
    }

    /// Graceful teardown delegating to [`VeriCache::shutdown`].
    pub fn shutdown(self) -> Result<(), CacheError> {
        self.core.shutdown()
    }
}

// ============================================================================
// 2-Hop SSD -> DRAM -> GPU StagePipeline
// ============================================================================

/// Configuration for the 2-hop `Nvme -> Dram -> Gpu` [`StagePipeline`].
#[derive(Clone, Copy, Debug)]
pub struct StageConfig {
    pub max_in_flight: usize,
    /// Evict intermediate `Dram` frame after H2D completes ONLY when this pipeline staged it from
    /// `Nvme`, never evicting pre-existing hot `Dram` hits.
    pub drop_dram_after_h2d: bool,
}

impl Default for StageConfig {
    fn default() -> Self {
        Self {
            max_in_flight: 128,
            drop_dram_after_h2d: true,
        }
    }
}

/// Opaque identifier for an in-flight 2-hop staging operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StageId(pub u64);

/// Destination mode for [`StagePipeline::launch`].
pub enum StageTarget {
    /// Populate caller-allocated anonymous GPU [`MutBlock`] (zero GPU catalog or LRU pollution).
    Transient(MutBlock),
    /// Promote into GPU `Catalog` as a shared [`BlockRef`].
    Cached,
}

/// Immediate launch outcome from [`StagePipeline::launch`].
pub enum StageLaunch {
    /// Already resident on GPU (0 hops) or directly enqueued cached GPU DMA.
    ReadyCached(BlockRef),
    /// Directly enqueued transient GPU DMA (`InFlightMut` exposes `ready_fence()` immediately).
    GpuInFlightTransient(InFlightMut),
    /// Hop 1 (`Nvme -> Dram`) managed by [`StagePipeline::advance`].
    InFlight(StageId),
}

/// Completion outcome emitted by [`StagePipeline::advance`].
pub enum StageCompletion {
    Cached(BlockRef),
    Transient(InFlightMut),
    Failed {
        error: CacheError,
        recovered_dst: Option<MutBlock>,
    },
}

enum StageHop {
    Hop1NvmeToDram {
        arena: ArenaId,
        key: ObjectKey,
        dram_block: BlockRef,
        target: StageTarget,
        opts: TransferOpts,
        staged_dram: bool,
    },
    CleanupDramAfterH2d {
        arena: ArenaId,
        key: ObjectKey,
        dram_block: BlockRef,
        gpu_fence: Option<EventFence>,
        gpu_block: Option<BlockRef>,
    },
}

/// Composable 2-hop `Nvme -> Dram -> Gpu` staging pipeline supporting both zero-catalog-pollution
/// transient GPU prefetch (`StageTarget::Transient`) and cached GPU promotion (`StageTarget::Cached`).
pub struct StagePipeline {
    config: StageConfig,
    in_flight: BTreeMap<StageId, StageHop>,
    cleanup: Vec<StageHop>,
    next_id: u64,
}

impl StagePipeline {
    pub fn new(config: StageConfig) -> Self {
        Self {
            config,
            in_flight: BTreeMap::new(),
            cleanup: Vec::new(),
            next_id: 1,
        }
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    pub fn launch(
        &mut self,
        cache: &mut VeriCache,
        arena: ArenaId,
        key: ObjectKey,
        target: StageTarget,
        opts: &TransferOpts,
    ) -> Result<StageLaunch, (CacheError, Option<MutBlock>)> {
        let recover = |t: StageTarget| match t {
            StageTarget::Transient(m) => Some(m),
            StageTarget::Cached => None,
        };
        if self.in_flight.len() >= self.config.max_in_flight {
            return Err((
                CacheError::Busy {
                    detail: format!(
                        "StagePipeline max_in_flight ({}) saturated",
                        self.config.max_in_flight
                    ),
                },
                recover(target),
            ));
        }

        let presence = cache.locate(arena, key);

        // 0-hop GPU hit (or D2D transient copy from GPU).
        if presence.has_live_on(TierKind::Gpu) {
            match target {
                StageTarget::Cached => match cache.pin(arena, key, TierKind::Gpu) {
                    Ok(Some(bref)) => return Ok(StageLaunch::ReadyCached(bref)),
                    Ok(None) => {}
                    Err(e) => return Err((e, None)),
                },
                StageTarget::Transient(dst) => {
                    return match cache.fetch_into_async(
                        FetchSource::Local {
                            arena,
                            key,
                            tier: TierKind::Gpu,
                        },
                        dst,
                        opts,
                    ) {
                        Ok(in_flight) => Ok(StageLaunch::GpuInFlightTransient(in_flight)),
                        Err((e, blk)) => Err((e, Some(blk))),
                    };
                }
            }
        }

        // 1-hop DRAM -> GPU hit.
        if presence.has_published_on(TierKind::Dram) {
            match target {
                StageTarget::Cached => {
                    return match cache.copy_to_tier_async(
                        arena,
                        key,
                        TierKind::Dram,
                        TierKind::Gpu,
                        opts,
                    ) {
                        Ok(out) => Ok(StageLaunch::ReadyCached(out.block)),
                        Err(e) => Err((e, None)),
                    };
                }
                StageTarget::Transient(dst) => {
                    return match cache.fetch_into_async(
                        FetchSource::Local {
                            arena,
                            key,
                            tier: TierKind::Dram,
                        },
                        dst,
                        opts,
                    ) {
                        Ok(in_flight) => Ok(StageLaunch::GpuInFlightTransient(in_flight)),
                        Err((e, blk)) => Err((e, Some(blk))),
                    };
                }
            }
        }

        // 2-hop NVMe -> DRAM -> GPU.
        if presence.has_published_on(TierKind::Nvme) {
            let hop1_opts = opts.clone().cold();
            let out = match cache.copy_to_tier_async(
                arena,
                key,
                TierKind::Nvme,
                TierKind::Dram,
                &hop1_opts,
            ) {
                Ok(o) => o,
                Err(e) => return Err((e, recover(target))),
            };
            let id = StageId(self.next_id);
            self.next_id = self.next_id.saturating_add(1);
            self.in_flight.insert(
                id,
                StageHop::Hop1NvmeToDram {
                    arena,
                    key,
                    dram_block: out.block,
                    target,
                    opts: opts.clone(),
                    staged_dram: !out.deduplicated,
                },
            );
            return Ok(StageLaunch::InFlight(id));
        }

        Err((CacheError::NotFound { arena, key }, recover(target)))
    }

    /// Advances Hop 1 -> Hop 2 (emitting [`StageCompletion::Transient`] immediately upon H2D
    /// enqueue so GPU kernels can `cuStreamWaitEvent(fence)` without stalling) and drops
    /// pipeline-staged intermediate DRAM frames once H2D completes.
    pub fn advance(&mut self, cache: &mut VeriCache) -> Vec<(StageId, StageCompletion)> {
        let mut completions = Vec::new();
        let ids: Vec<StageId> = self.in_flight.keys().copied().collect();
        for id in ids {
            let ready_or_failed = match self.in_flight.get(&id) {
                Some(StageHop::Hop1NvmeToDram { dram_block, .. }) => {
                    matches!(
                        dram_block.state(),
                        BlockState::Published | BlockState::Aborted
                    )
                }
                _ => false,
            };
            if !ready_or_failed {
                continue;
            }
            let Some(StageHop::Hop1NvmeToDram {
                arena,
                key,
                dram_block,
                target,
                opts,
                staged_dram,
            }) = self.in_flight.remove(&id)
            else {
                continue;
            };

            if dram_block.state() == BlockState::Aborted {
                let recovered = match target {
                    StageTarget::Transient(m) => Some(m),
                    StageTarget::Cached => None,
                };
                completions.push((
                    id,
                    StageCompletion::Failed {
                        error: CacheError::Backend {
                            subsystem: crate::error::Subsystem::Nvme,
                            code: -1,
                            detail: "NVMe -> DRAM staging hop aborted".to_owned(),
                        },
                        recovered_dst: recovered,
                    },
                ));
                continue;
            }

            // Launch Hop 2 (DRAM -> GPU).
            match target {
                StageTarget::Transient(dst) => {
                    match cache.fetch_into_async(FetchSource::LocalRef(&dram_block), dst, &opts) {
                        Ok(in_flight) => {
                            if self.config.drop_dram_after_h2d && staged_dram {
                                let fence = in_flight.ready_fence();
                                self.cleanup.push(StageHop::CleanupDramAfterH2d {
                                    arena,
                                    key,
                                    dram_block,
                                    gpu_fence: fence,
                                    gpu_block: None,
                                });
                            }
                            completions.push((id, StageCompletion::Transient(in_flight)));
                        }
                        Err((err, blk)) => {
                            if self.config.drop_dram_after_h2d && staged_dram {
                                drop(dram_block);
                                let _ =
                                    cache.evict(arena, key, TierKind::Dram, EvictMode::IfUnpinned);
                            }
                            completions.push((
                                id,
                                StageCompletion::Failed {
                                    error: err,
                                    recovered_dst: Some(blk),
                                },
                            ));
                        }
                    }
                }
                StageTarget::Cached => {
                    match cache.copy_to_tier_async(arena, key, TierKind::Dram, TierKind::Gpu, &opts)
                    {
                        Ok(out) => {
                            if self.config.drop_dram_after_h2d && staged_dram {
                                let fence = out.block.ready_fence();
                                self.cleanup.push(StageHop::CleanupDramAfterH2d {
                                    arena,
                                    key,
                                    dram_block,
                                    gpu_fence: fence,
                                    gpu_block: Some(out.block.clone()),
                                });
                            }
                            completions.push((id, StageCompletion::Cached(out.block)));
                        }
                        Err(err) => {
                            if self.config.drop_dram_after_h2d && staged_dram {
                                drop(dram_block);
                                let _ =
                                    cache.evict(arena, key, TierKind::Dram, EvictMode::IfUnpinned);
                            }
                            completions.push((
                                id,
                                StageCompletion::Failed {
                                    error: err,
                                    recovered_dst: None,
                                },
                            ));
                        }
                    }
                }
            }
        }

        // Sweep completed Hop-2 DRAM cleanup items.
        let mut idx = 0;
        while idx < self.cleanup.len() {
            let done = match &self.cleanup[idx] {
                StageHop::CleanupDramAfterH2d {
                    gpu_fence,
                    gpu_block,
                    ..
                } => {
                    let fence_done = gpu_fence.as_ref().is_none_or(EventFence::is_completed);
                    let block_done = gpu_block
                        .as_ref()
                        .is_none_or(|b| b.state() != BlockState::Sealing);
                    fence_done && block_done
                }
                _ => true,
            };
            if done {
                if let StageHop::CleanupDramAfterH2d {
                    arena,
                    key,
                    dram_block,
                    ..
                } = self.cleanup.swap_remove(idx)
                {
                    drop(dram_block);
                    let _ = cache.evict(arena, key, TierKind::Dram, EvictMode::IfUnpinned);
                }
            } else {
                idx += 1;
            }
        }

        completions
    }

    /// Cancel an in-flight staging operation cleanly, releasing any owned `MutBlock` behind `fence`.
    pub fn cancel(
        &mut self,
        cache: &mut VeriCache,
        id: StageId,
        fence: FreeFence,
    ) -> Result<(), CacheError> {
        let Some(hop) = self.in_flight.remove(&id) else {
            return Err(CacheError::InvalidArgument {
                detail: format!("unknown or completed StageId({})", id.0),
            });
        };
        if let StageHop::Hop1NvmeToDram {
            arena,
            key,
            dram_block,
            target,
            staged_dram,
            ..
        } = hop
        {
            if let StageTarget::Transient(dst) = target {
                cache.free_mut(dst, fence)?;
            }
            if self.config.drop_dram_after_h2d && staged_dram {
                drop(dram_block);
                let _ = cache.evict(arena, key, TierKind::Dram, EvictMode::Unlink);
            }
        }
        Ok(())
    }
}
