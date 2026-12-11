// AUTO-GENERATED TESTING INTERFACE HEADER for `makos-testing` (`makos/testing`) — DO NOT EDIT MANUALLY.
// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.
//
// Dev-only testing, verification, benchmarking, pure-CPU simulation, and whitebox GPU
// harness facade (`[dev-dependencies]` only). Complements `makos/sdk/PUBLIC_API.rs`.
//
// Default features are 100% pure-CPU (`pool`, `opt`, `verify`, `bench`, `sim`).
// Optional features: `gpu` (`gpu`, `whitebox`), `serve` (`serve`).

/// Pure-CPU `Pool` and `VeriCache` integration test helpers.
pub mod pool {
    /// Configuration for one logical arena inside a [`VeriCache`] instance.
    // traits: Send, Sync
    pub struct ArenaConfig {
        pub id: ArenaId,
        pub name: String,
        pub block_size: usize,
        pub reserved_prefix_blocks: u32,
        pub gpu: Option<GpuTierConfig>,
        pub dram: Option<DramTierConfig>,
        pub nvme: Option<NvmeTierConfig>,
    }

    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Send, Sync
    pub struct ArenaId(pub u16);
    impl ArenaId {
        pub const DEFAULT: Self = _;
    }

    /// Full configuration for opening a [`VeriCache`] instance.
    // traits: Send, Sync
    pub struct CacheConfig {
        pub node_id: u64,
        pub version_quota: u64,
        pub max_leases: usize,
        pub event_ring_cap: usize,
        pub gpu: Option<GpuDeviceConfig>,
        pub nvme: Option<NvmeHubConfig>,
        pub rdma: Option<RdmaHubConfig>,
        pub arenas: Vec<ArenaConfig>,
    }
    impl CacheConfig {
        /// Construct a single-arena Host DRAM configuration on [`ArenaId::DEFAULT`].
        pub fn single_arena(node_id: u64, block_size: usize, dram_blocks: u32) -> Self;
        /// Construct a multi-arena configuration with explicit per-arena descriptors.
        pub fn multi_arena(node_id: u64, arenas: Vec<ArenaConfig>) -> Self;
        pub fn with_gpu_device(self, cfg: GpuDeviceConfig) -> Self;
        pub fn with_nvme_hub(self, cfg: NvmeHubConfig) -> Self;
        pub fn with_rdma_hub(self, cfg: RdmaHubConfig) -> Self;
        pub fn with_version_quota(self, quota: u64) -> Self;
        pub fn with_max_leases(self, max_leases: usize) -> Self;
        pub fn with_event_ring_cap(self, cap: usize) -> Self;
    }

    /// Immutable frozen prefix snapshot shareable across concurrent requests and prefix caches.
    // traits: Clone, Debug, Send, Sync
    pub struct Checkpoint { /* opaque */ }
    impl Checkpoint {
        /// Exact logical token length captured by this checkpoint.
        pub fn token_len(&self) -> usize;
        /// Number of completely filled frozen pages (`token_len / tokens_per_page`).
        pub fn full_pages(&self) -> usize;
        /// Total number of frozen pages pinned by this checkpoint (`ceil(token_len / tokens_per_page)`).
        pub fn total_pages(&self) -> usize;
        /// Returns `true` iff every [`PageNode`] and optional per-sequence [`BlockRef`] in this
        /// checkpoint has retired its write fence and entered the `VeriCache` catalog (`Published`).
        pub fn is_published(&self) -> bool;
        /// Whether this checkpoint includes a per-sequence recurrent state slot.
        pub fn has_slot(&self) -> bool;
        /// Physical slot ID (`1..total_slots`) if this checkpoint pins a per-sequence state slot.
        pub fn slot_id(&self) -> Option<u32>;
        /// Underlying [`vericache::BlockRef`] pinning the per-sequence state slot, if any.
        pub fn slot_block(&self) -> Option<&BlockRef>;
        /// Write completion fence guarding this checkpoint's per-sequence state slot, if still active.
        pub fn slot_fence(&self) -> Option<EventFence>;
        /// Tail node of the frozen page chain, if `token_len > 0`.
        pub fn chain(&self) -> Option<&Arc<PageNode>>;
        /// Physical page IDs from root through tail page.
        pub fn page_ids(&self) -> Vec<u32>;
        /// Records a compute-stream read watermark across all pinned pages and slot in this checkpoint.
        pub fn record_read(&self, cache: &mut VeriCache, sync: SyncToken);
    }

    /// Pure-data device copy, zero-fill, and stream-wait plan emitted by pool state transitions.
    // traits: Clone, Debug, Default, Serialize, Deserialize, Send, Sync
    pub struct CopyPlan {
        pub page_copies: Vec<(u32, u32)>,
        pub slot_copy: Option<(u32, u32)>,
        pub zero_slots: Vec<u32>,
        pub wait_events: Vec<EventFence>,
        pub pinned_sources: Vec<BlockRef>,
    }
    impl CopyPlan {
        /// Returns `true` when no copies, zero-fills, or stream waits are required.
        pub fn is_empty(&self) -> bool;
    }

    /// Per-arena Host DRAM tier configuration.
    // traits: Send, Sync
    pub struct DramTierConfig {
        pub num_blocks: u32,
        pub backing: HostBacking,
        pub pinning: HostPinning,
        pub rdma_capable: bool,
    }

    /// Externally owned CUDA stream handle (`CUstream` cast to `usize`) registered without taking
    /// ownership. On CPU-only runtimes, any distinct non-zero integer registers an independent
    /// virtual ordered stream.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Send, Sync
    pub struct ExternalStream(pub NonZeroUsize);
    impl ExternalStream {
        pub const fn new(raw: usize) -> Option<Self>;
        pub const fn get(self) -> usize;
    }

    /// Output of [`super::Pool::hydrate_from_cache`], combining local prefix reuse and multi-tier
    /// `VeriCache` promotion across [`crate::PAGED_ARENA`] and [`crate::PER_SEQ_ARENA`] into a
    /// compute-ready [`Lease`].
    // traits: Debug, Send, Sync
    pub struct HydrateResult {
        pub lease: Lease,
        pub copy_plan: CopyPlan,
        pub hydrated_tokens: usize,
        pub local_prefix_pages: usize,
        pub cache_hit_pages: usize,
        pub hit_tiers: Vec<Option<TierKind>>,
        pub per_seq_hit_tier: Option<TierKind>,
    }

    /// Tenant and layout namespace preventing key collisions across tenants, models, ranks, or layouts.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct KeyNamespace { /* opaque */ }
    impl KeyNamespace {
        /// Creates a validated namespace for object key derivation.
        pub fn new(tenant_id: impl Into<String>, layout_fingerprint: [u8; 32]) -> Result<Self, PoolError>;
        /// Tenant identifier scoping this namespace.
        pub fn tenant_id(&self) -> &str;
        /// 32-byte layout + sharding fingerprint scoping this namespace.
        pub fn layout_fingerprint(&self) -> [u8; 32];
        /// Derives the 1:1 `ObjectKey` for a full merged Page-First logical page at `page_index`.
        pub fn derive_full_page_key(&self, prefix_digest: [u8; 32], page_index: u64) -> ObjectKey;
        /// Derives a domain-separated `ObjectKey` for a partial tail page snapshot at `page_index`
        /// covering `valid_tokens` (`1..tokens_per_page`), guaranteed disjoint from full-page keys.
        pub fn derive_partial_page_key(&self, prefix_digest: [u8; 32], page_index: u64, valid_tokens: u32) -> ObjectKey;
        /// Derives the 1:1 `ObjectKey` for a merged `PerSeq` recurrent state frame at exact `token_len`,
        /// guaranteed domain-separated from full and partial paged keys.
        pub fn derive_per_seq_key(&self, prefix_digest: [u8; 32], token_len: u64) -> ObjectKey;
    }

    /// Exclusive writable handle for an active request's persistent state.
    // traits: Debug, Send, Sync
    pub struct Lease { /* opaque */ }
    impl Lease {
        /// Logical token count already populated in this sequence.
        pub fn filled_len(&self) -> usize;
        /// Number of immutable prefix pages shared at the front of `page_table()`.
        pub fn shared_pages(&self) -> usize;
        /// Number of tokens covered by immutable prefix pages.
        pub fn frozen_tokens(&self) -> usize;
        /// Total physical pages mapped by this lease (shared + writable).
        pub fn capacity_pages(&self) -> usize;
        /// Total logical token capacity currently leased (`capacity_pages * tokens_per_page`;
        /// returns `0` for unpaged per-sequence-only pools).
        pub fn capacity_tokens(&self) -> usize;
        /// Returns `true` when this lease belongs to an unpaged per-sequence-only pool.
        pub fn is_unpaged(&self) -> bool;
        /// Tokens per physical page.
        pub fn tokens_per_page(&self) -> u32;
        /// Full page table (`&[u32]`) for execution-layer kernel parameter binding.
        pub fn page_table(&self) -> &[u32];
        /// Exclusive writable per-sequence slot ID (`1..total_slots`), if this pool tracks
        /// per-sequence state.
        pub fn slot_id(&self) -> Option<u32>;
        /// Resolves a writable `(page_id, offset_in_page)` for logical token position `pos`.
        pub fn slot_for(&self, pos: usize) -> Result<(u32, u32), PoolError>;
        /// Monotonically appends newly populated token IDs after a compute step writes them.
        pub fn advance_filled_tokens(&mut self, tokens: &[u32]) -> Result<(), PoolError>;
        /// Associates an active compute stream with this lease so that any unsealed mutable blocks
        /// dropped during error unwind or cancellation are freed behind a stream fence on the
        /// execution thread (zero CUDA calls in `Drop`).
        pub fn set_in_flight_stream(&mut self, stream: Option<StreamId>);
        /// Currently associated in-flight compute stream, if any.
        pub fn in_flight_stream(&self) -> Option<StreamId>;
        /// Records a compute-stream completion watermark protecting every page and slot referenced
        /// by this lease from premature reclamation until `sync` retires.
        pub fn record_read(&self, cache: &mut VeriCache, sync: SyncToken);
    }

    /// Immutable, reference-counted prefix-chain node backed directly by a [`vericache::BlockRef`].
    // traits: Debug, Send, Sync
    pub struct PageNode { /* opaque */ }
    impl PageNode {
        /// Physical page identifier (`0..total_pages`) owned by this node's [`BlockRef`].
        pub fn page_id(&self) -> u32;
        /// Content-addressed [`ObjectKey`] under which this page was frozen.
        pub fn key(&self) -> ObjectKey;
        /// Underlying [`vericache::BlockRef`] pinning this page in `VeriCache`.
        pub fn block(&self) -> &BlockRef;
        /// Returns `true` when the page write has retired and entered the `VeriCache` catalog.
        pub fn is_published(&self) -> bool;
        /// Returns `true` while the asynchronous write into this page is still in flight.
        pub fn is_sealing(&self) -> bool;
        /// Lifetime-pinned [`EventFence`] guarding reads from this page while `Sealing`,
        /// or `None` once `Published` (or on CPU-only runtimes).
        pub fn ready_fence(&self) -> Option<EventFence>;
        /// Exact tokens captured by this page (`tokens_per_page` for full pages, `1..tpp` for partial).
        pub fn tokens(&self) -> &[u32];
        /// Total number of pages in the chain from root through this node (1-based).
        pub fn depth(&self) -> usize;
        /// Parent node in the prefix chain, if any.
        pub fn parent(&self) -> Option<&Arc<PageNode>>;
        /// Collects all physical page IDs from root through this node.
        pub fn collect_pages(&self) -> Vec<u32>;
    }

    /// Pure-CPU host bookkeeping pool delegating both paged frames and per-sequence slots directly
    /// to [`vericache::VeriCache`] without hidden eviction or wall-clock dependencies.
    // traits: Send, Sync
    pub struct Pool { /* opaque */ }
    impl Pool {
        /// Hydrates the longest contiguous cached prefix of `prompt_tokens[..max_hydrate_tokens]`
        /// by combining zero-copy local [`Checkpoint`] reuse with `VeriCache` multi-tier promotion
        /// across [`PAGED_ARENA`] and [`PER_SEQ_ARENA`], then allocates writable capacity up to
        /// `target_tokens`.
        pub fn hydrate_from_cache(&self, cache: &mut VeriCache, local_prefix: Option<(&Checkpoint, usize)>, prompt_tokens: &[u32], max_hydrate_tokens: usize, target_tokens: usize, stream: Option<StreamId>) -> Result<HydrateResult, PoolError>;
        /// Captures an immutable [`Checkpoint`] at `lease.filled_len()` while keeping `lease`
        /// writable (Copy-On-Freeze invariant).
        pub fn checkpoint(&self, cache: &mut VeriCache, lease: &mut Lease, stream: Option<StreamId>) -> Result<(Checkpoint, CopyPlan), PoolError>;
        /// Forks a child [`Lease`] from `parent` at `split_len` with capacity `child_target_tokens`.
        pub fn fork(&self, cache: &mut VeriCache, parent: &mut Lease, split_len: usize, child_target_tokens: usize, stream: Option<StreamId>) -> Result<(Lease, CopyPlan), PoolError>;
        /// Rolls `lease` back to a previously captured [`Checkpoint`], releasing diverged mutable
        /// pages via [`VeriCache::free_mut`] (fenced by `in_flight` when kernels may still be
        /// writing) while reusing one existing writable page for any partial tail when available.
        pub fn rollback(&self, cache: &mut VeriCache, lease: &mut Lease, checkpoint: &Checkpoint, in_flight: Option<StreamId>) -> Result<CopyPlan, PoolError>;
        /// Explicitly aborts an active [`Lease`], scheduling stream-fenced releases via
        /// [`VeriCache::free_mut`] for every written mutable block while immediately releasing
        /// unwritten blocks and shared pins.
        pub fn abort(&self, cache: &mut VeriCache, lease: Lease, in_flight: Option<StreamId>) -> Result<(), PoolError>;
        /// Retires a completed [`Lease`] at `final_len`, freezing used full pages, partial tail page,
        /// and any per-sequence slot zero-copy in place into a [`Checkpoint`] and freeing unused
        /// trailing mutable pages.
        pub fn retire(&self, cache: &mut VeriCache, lease: Lease, final_len: usize, stream: Option<StreamId>) -> Result<Checkpoint, PoolError>;
        /// Creates a new active pool configured with `config` and content-key `namespace`.
        pub fn new(config: PoolConfig, namespace: KeyNamespace) -> Result<Self, PoolError>;
        /// Unique pool identifier used to prevent cross-pool handle mixups.
        pub fn id(&self) -> u64;
        /// Pool configuration.
        pub fn config(&self) -> &PoolConfig;
        /// Content-addressed key namespace used when freezing and hydrating pages and slots.
        pub fn namespace(&self) -> &KeyNamespace;
        /// Returns current capacity and free counts across [`PAGED_ARENA`] and [`PER_SEQ_ARENA`].
        pub fn stats(&self, cache: &VeriCache) -> PoolStats;
        /// Polls `cache` to retire in-flight writes/fences and reclaim draining pages and slots.
        pub fn poll(&self, cache: &mut VeriCache) -> Result<PollReport, PoolError>;
        /// Computes pages required to hold `tokens` tokens (`0` for unpaged per-sequence-only pools).
        pub fn pages_for_tokens(&self, tokens: usize) -> usize;
        /// Metadata-only local tier probe for the longest contiguous hydratable full-page prefix of
        /// `prompt_tokens[..max_tokens.min(prompt_tokens.len())]` across [`PAGED_ARENA`] (and aligned
        /// [`PER_SEQ_ARENA`] checkpoints when `has_per_seq` is enabled), triggering zero data movement.
        pub fn probe_prefix(&self, cache: &VeriCache, prompt_tokens: &[u32], max_tokens: usize) -> Vec<TierKind>;
        /// Allocates a fresh writable [`Lease`] with capacity for `initial_tokens` tokens.
        pub fn lease(&self, cache: &mut VeriCache, initial_tokens: usize) -> Result<(Lease, CopyPlan), PoolError>;
        /// Allocates a paged-only writable [`Lease`] with capacity for `initial_tokens` tokens
        /// without reserving a [`PER_SEQ_ARENA`] slot (intended for isolated CUDA Graph shape-bucketing
        /// padding leases whose padded rows pass `NULL_SLOT_ID = 0`).
        pub fn lease_paged_only(&self, cache: &mut VeriCache, initial_tokens: usize) -> Result<Lease, PoolError>;
        /// Allocates a writable [`Lease`] starting from a frozen [`Checkpoint`] at `prefix_len`,
        /// with total token capacity `target_tokens`.
        pub fn lease_from(&self, cache: &mut VeriCache, checkpoint: &Checkpoint, prefix_len: usize, target_tokens: usize) -> Result<(Lease, CopyPlan), PoolError>;
        /// Extends an existing [`Lease`] so it holds capacity for at least `target_tokens` tokens.
        pub fn ensure_capacity(&self, cache: &mut VeriCache, lease: &mut Lease, target_tokens: usize) -> Result<(), PoolError>;
        /// Ensures `lease` has capacity for `extra_tokens` additional tokens beyond `lease.filled_len()`.
        pub fn grow(&self, cache: &mut VeriCache, lease: &mut Lease, extra_tokens: usize) -> Result<(), PoolError>;
        /// Freezes all newly completed full pages in `lease` (`shared_pages .. filled_len / tpp`) in
        /// place via `VeriCache`, redirecting `lease.page_table[p]` to the canonical page ID whenever
        /// `VeriCache` deduplicates a concurrent identical prefix page (`SealMode::InsertIfAbsent`).
        pub fn seal_full_pages(&self, cache: &mut VeriCache, lease: &mut Lease, stream: Option<StreamId>) -> Result<usize, PoolError>;
    }

    /// Fixed-capacity configuration for a single-device active state pool.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PoolConfig { /* opaque */ }
    impl PoolConfig {
        /// Creates and validates an explicit pool configuration.
        pub fn new(total_pages: u32, tokens_per_page: u32, total_slots: u32, has_per_seq: bool) -> Result<Self, PoolError>;
        /// Derives a pool configuration from registered [`StateSpec`] declarations.
        pub fn from_specs(specs: &[StateSpec], total_pages: u32, total_slots: u32) -> Result<Self, PoolError>;
        /// Validates capacity and slot reservation invariants (always `Ok(())` for constructed configs).
        pub fn validate(&self) -> Result<(), PoolError>;
        /// Total number of physical pages managed in [`crate::PAGED_ARENA`] (`0` for unpaged pools).
        pub const fn total_pages(&self) -> u32;
        /// Number of tokens stored per physical page (guaranteed `>= 1`).
        pub const fn tokens_per_page(&self) -> u32;
        /// Total physical per-sequence slots (`0..total_slots`), including reserved slot `0`.
        pub const fn total_slots(&self) -> u32;
        /// Whether this pool allocates an exclusive per-sequence slot for each active sequence.
        pub const fn has_per_seq(&self) -> bool;
        /// Number of rentable per-sequence slots (excluding permanently reserved slot `0`).
        pub const fn usable_slots(&self) -> u32;
    }

    /// Snapshot of backing `VeriCache` paged and per-sequence arena capacities.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PoolStats {
        pub total_pages: usize,
        pub free_pages: usize,
        pub usable_slots: usize,
        pub free_slots: usize,
        pub quarantined_slots: usize,
    }

    /// Deterministic, clock-free, tenant-isolated compressed radix prefix cache index keyed by
    /// `(tenant_id, token_ids)`.
    // traits: Default, Send, Sync
    pub struct PrefixIndex { /* opaque */ }
    impl PrefixIndex {
        /// Creates an empty compressed radix prefix index.
        pub fn new() -> Self;
        /// Number of cached checkpoints currently stored across all tenants.
        pub fn len(&self) -> usize;
        /// Returns `true` when no checkpoints are cached.
        pub fn is_empty(&self) -> bool;
        /// Number of currently live radix nodes (including active tenant roots).
        pub fn live_node_count(&self) -> usize;
        /// Total arena slots currently allocated for radix nodes (live + free-list slots).
        pub fn node_arena_len(&self) -> usize;
        /// Iterates over all cached checkpoints in deterministic entry-ID order.
        pub fn checkpoints(&self) -> impl Iterator<Item = &Checkpoint>;
        /// Inserts a frozen `checkpoint` indexed by `(tenant_id, tokens)` at caller-supplied
        /// `logical_step`.
        pub fn insert(&mut self, tenant_id: &str, tokens: &[u32], checkpoint: Checkpoint, logical_step: u64) -> Result<(), PoolError>;
        /// Finds the longest valid cached prefix for `(tenant_id, tokens)` and refreshes its LRU
        /// timestamp. Never matches prefixes stored under another tenant.
        pub fn match_longest(&mut self, tenant_id: &str, tokens: &[u32], logical_step: u64) -> Option<PrefixMatch>;
        /// Evicts and returns the least-recently-used cached [`Checkpoint`].
        pub fn evict_lru(&mut self) -> Option<Checkpoint>;
        /// Drops all cached checkpoints and resets all tenant roots and the node arena.
        pub fn clear(&mut self);
    }

    /// Result of a longest-prefix lookup in [`PrefixIndex`].
    // traits: Clone, Debug, Send, Sync
    pub struct PrefixMatch {
        pub matched_len: usize,
        pub checkpoint: Checkpoint,
    }

    /// Pure-mechanism, `'static + Send` (`!Sync`), zero-generic multi-arena 4-tier verified cache.
    // traits: Send
    pub struct VeriCache { /* opaque */ }
    impl VeriCache {
        /// Open a new `'static + Send` `VeriCache` instance using the process [`NodeRuntime`].
        pub fn open(config: CacheConfig) -> Result<Self, CacheError>;
        /// Dynamically register a new logical arena sharing this cache's hardware hubs.
        pub fn add_arena(&mut self, config: ArenaConfig) -> Result<ArenaId, CacheError>;
        /// Connect and attach a remote RDMA peer dynamically at runtime.
        pub fn add_peer(&mut self, link: PeerLink) -> Result<PeerInfo, CacheError>;
        /// Detach a remote peer (`force = false` refuses if active remote leases remain).
        pub fn remove_peer(&mut self, peer: PeerId, force: bool) -> Result<(), CacheError>;
        /// Snapshot of currently attached peers and their capabilities.
        pub fn peers(&self) -> Vec<PeerInfo>;
        /// Graceful blocking teardown: drains pending transfers/peers, deregisters MRs, and destroys
        /// streams/events before dropping any external slab keep-alives.
        pub fn shutdown(self) -> Result<(), CacheError>;
        /// Register an externally owned CUDA stream (or virtual ordered stream in CPU-only mode).
        pub fn register_stream(&mut self, stream: ExternalStream) -> Result<StreamId, CacheError>;
        /// Record a monotonic ordering watermark on `stream` (Observed Reclamation).
        pub fn record_sync(&mut self, stream: StreamId) -> Result<SyncToken, CacheError>;
        /// Record a GPU stream event fence on `stream` (returns `Ok(None)` in CPU-only virtual mode).
        pub fn record_fence(&mut self, stream: StreamId) -> Result<Option<EventFence>, CacheError>;
        /// Returns `true` once `sync` has been observed complete by `poll()`.
        pub fn is_sync_retired(&self, sync: SyncToken) -> bool;
        /// Attach a read watermark to a pinned [`BlockRef`] so it cannot be reused before `sync` retires.
        pub fn record_read(&mut self, block: &BlockRef, sync: SyncToken);
        /// Attach an access watermark to a writable [`MutBlock`] (enforced by Observed Reclamation).
        pub fn record_mut_access(&mut self, block: &MutBlock, sync: SyncToken);
        /// Attach an access watermark to an [`InFlightMut`] (e.g. consumer kernel reading it).
        pub fn record_in_flight_access(&mut self, block: &InFlightMut, sync: SyncToken);
        /// Allocate an anonymous `STATE_MUTABLE` block in `(arena, tier)`.
        pub fn alloc_mut(&mut self, arena: ArenaId, tier: TierKind) -> Result<MutBlock, CacheError>;
        /// Release an anonymous [`MutBlock`] behind `fence` (Observed Reclamation).
        pub fn free_mut(&mut self, block: MutBlock, fence: FreeFence) -> Result<(), CacheError>;
        /// Immediately release an [`InFlightMut`] behind BOTH its in-flight transfer AND `fence`.
        pub fn free_in_flight(&mut self, in_flight: InFlightMut, fence: FreeFence) -> Result<(), CacheError>;
        /// Verified host write into a `TierKind::Dram` [`MutBlock`].
        pub fn write_mut_host(&mut self, block: &mut MutBlock, src: &[u8]) -> Result<(), CacheError>;
        /// Verified host read from a `TierKind::Dram` [`MutBlock`].
        pub fn read_mut_host(&mut self, block: &MutBlock, dst: &mut [u8]) -> Result<(), CacheError>;
        /// Asynchronously freeze a `Gpu` or `Dram` [`MutBlock`] written on `stream` under `final_key`.
        pub fn freeze_async(&mut self, block: MutBlock, final_key: ObjectKey, stream: StreamId, mode: SealMode) -> Result<FreezeOutcome, (CacheError, MutBlock)>;
        /// Synchronously publish a host-written `Dram` (or already host-synced `Gpu`) [`MutBlock`].
        pub fn freeze_sync(&mut self, block: MutBlock, final_key: ObjectKey, mode: SealMode) -> Result<FreezeOutcome, (CacheError, MutBlock)>;
        /// O(1) non-blocking shorthand for `alloc_mut(arena, Dram)` + `write_mut_host` + `freeze_sync`.
        pub fn put_host(&mut self, arena: ArenaId, key: ObjectKey, data: &[u8], mode: SealMode) -> Result<FreezeOutcome, CacheError>;
        /// O(1) residency snapshot across local tiers of `arena`.
        pub fn locate(&self, arena: ArenaId, key: ObjectKey) -> BlockPresence;
        /// Batched local metadata probe appending one [`BlockPresence`] per key.
        pub fn locate_batch(&self, arena: ArenaId, keys: &[ObjectKey], out: &mut Vec<BlockPresence>);
        /// Compact [`TierMask`] of `Published` local tiers for `(arena, key)`.
        pub fn resident_tiers(&self, arena: ArenaId, key: ObjectKey) -> TierMask;
        /// Pin an existing `Published` or parked-token `Sealing` replica on `(arena, tier)`.
        pub fn pin(&mut self, arena: ArenaId, key: ObjectKey, tier: TierKind) -> Result<Option<BlockRef>, CacheError>;
        /// Pin the hottest available local replica (`Gpu` -> `Dram` -> `Nvme`).
        pub fn pin_hottest(&mut self, arena: ArenaId, key: ObjectKey) -> Result<Option<BlockRef>, CacheError>;
        /// Verified host read from a pinned `TierKind::Dram` [`BlockRef`].
        pub fn read_host(&mut self, block: &BlockRef, dst: &mut [u8]) -> Result<(), CacheError>;
        /// 1-hop cached cross-tier copy (`Dram <-> Gpu` via CUDA DMA; `Dram <-> Nvme` via `io_uring`).
        pub fn copy_to_tier_async(&mut self, arena: ArenaId, key: ObjectKey, src_tier: TierKind, dst_tier: TierKind, opts: &TransferOpts) -> Result<CopyOutcome, CacheError>;
        /// 1-hop transient read directly into an anonymous [`MutBlock`] without touching `Catalog`.
        pub fn fetch_into_async(&mut self, source: FetchSource<'_>, dst: MutBlock, opts: &TransferOpts) -> Result<InFlightMut, (CacheError, MutBlock)>;
        /// Reclaim the underlying [`MutBlock`] once an [`InFlightMut`] transfer has completed.
        pub fn finish_mut(&mut self, in_flight: InFlightMut) -> Result<MutBlock, FinishMutError>;
        /// Targeted non-blocking cached pull from `peer` into `(arena, dst_tier)` (`Dram` or `Gpu`).
        pub fn pull_from_peer_async(&mut self, peer: PeerId, arena: ArenaId, key: ObjectKey, dst_tier: TierKind, opts: &TransferOpts) -> Result<PullHandle, CacheError>;
        /// Pipelined batch pull using wire `FetchBatch` (chunked at `MAX_FETCH_BATCH = 64`).
        pub fn pull_batch_from_peer_async(&mut self, peer: PeerId, arena: ArenaId, keys: &[ObjectKey], dst_tier: TierKind, opts: &TransferOpts) -> Result<Vec<PullHandle>, CacheError>;
        /// Inspect or consume the completion status of an async remote [`PullHandle`].
        pub fn poll_pull(&mut self, handle: PullHandle) -> PullPoll;
        /// Flush all staged `io_uring` SQEs (single batched `io_uring_enter` syscall).
        pub fn flush_staged(&mut self) -> Result<usize, CacheError>;
        /// Drain queued inbound remote fetch requests buffered during `poll()`.
        pub fn take_inbound_fetches(&mut self) -> Vec<InboundFetch>;
        /// Remaining Type-2B Memory Window bind budget for `peer`.
        pub fn peer_bind_budget(&self, peer: PeerId) -> Result<usize, CacheError>;
        /// Serve an inbound fetch from an already-resident `Gpu` or `Dram` replica.
        pub fn grant_inbound_fetch(&mut self, req: InboundFetch, source_tier: TierKind) -> Result<(), CacheError>;
        /// Batched 1-doorbell-per-peer MW bind across mixed `(arena, Gpu|Dram)` MRs without auto-rejecting.
        pub fn grant_inbound_fetch_batch(&mut self, grants: &[(InboundFetch, TierKind)]) -> Vec<Result<(), CacheError>>;
        /// Explicitly reply `FetchMiss` for an inbound remote fetch request.
        pub fn reject_inbound_fetch(&mut self, req: InboundFetch) -> Result<(), CacheError>;
        /// Non-blocking eviction of `(arena, key)` from `tier`.
        pub fn evict(&mut self, arena: ArenaId, key: ObjectKey, tier: TierKind, mode: EvictMode) -> Result<EvictOutcome, CacheError>;
        /// Reclaim up to `budget` retired draining blocks in `(arena, tier)`.
        pub fn reclaim(&mut self, arena: ArenaId, tier: TierKind, budget: usize) -> usize;
        /// Sole non-blocking progress entrypoint across all arenas and hubs.
        pub fn poll(&mut self) -> Result<PollReport, CacheError>;
        /// Create a fresh independent consumer cursor positioned at the current head of the event ring.
        pub fn event_cursor(&self) -> EventCursor;
        /// Non-destructively read events emitted since `cursor`, advancing `cursor` in place.
        pub fn read_events(&self, cursor: &mut EventCursor, out: &mut Vec<CacheEvent>) -> EventReadResult;
        /// Full deterministic key + pinned-state snapshot for lag recovery (zero `FrameId` exposure).
        pub fn snapshot_resident(&self, arena: ArenaId, tier: TierKind, out: &mut Vec<ResidentEntry>);
        pub fn node_id(&self) -> u64;
        /// Instantaneous per-`(arena, tier)` occupancy statistics.
        pub fn tier_stats(&self, arena: ArenaId, tier: TierKind) -> Option<TierStats>;
        /// Returns registered `(ArenaId, TierKind)` pairs configured on this cache.
        pub fn configured_arena_tiers(&self) -> Vec<(ArenaId, TierKind)>;
        /// Returns the arena's Host DRAM slab descriptor, if configured.
        pub fn host_slab_region(&self, arena: ArenaId) -> Option<HostSlabRegion>;
        /// Returns whether `(arena, tier)` has an active RDMA MemoryRegion registered on the hub.
        pub fn tier_rdma_capable(&self, arena: ArenaId, tier: TierKind) -> bool;
        /// Returns `true` if `(arena, tier)` currently has hardware-in-flight `Sealing` work,
        /// deferred virtual frees, queued handle drops, or unpinned `Draining` frames (waiting
        /// only on hardware fence retirement or remote lease revocation) that `poll()` can advance.
        pub fn has_reclaimable_in_flight(&self, arena: ArenaId, tier: TierKind) -> bool;
        pub fn counters(&self) -> CacheCounters;
        /// Single-arena ergonomic view eliminating repeated `ArenaId` arguments.
        pub fn arena(&mut self, id: ArenaId) -> ArenaView<'_>;
        /// Ergonomic view over [`ArenaId::DEFAULT`].
        pub fn default_arena(&mut self) -> ArenaView<'_>;
    }

    /// Unified, explicitly attributable error type returned by `VeriCache` and `ManagedCache`.
    // traits: Clone, Debug, Display, Error, Eq, PartialEq, Send, Sync
    #[non_exhaustive]
    pub enum CacheError {
        TierFull {
            arena: ArenaId,
            tier: TierKind,
            free: u32,
            draining: u32,
            pinned: u32,
            sealing: u32,
        },
        NotFound {
            arena: ArenaId,
            key: ObjectKey,
        },
        Busy {
            detail: String,
        },
        InvalidArgument {
            detail: String,
        },
        Unsupported {
            detail: String,
        },
        QueueFull {
            subsystem: Subsystem,
            detail: String,
        },
        SequenceExhausted,
        PeerFault {
            peer: PeerId,
            detail: String,
        },
        Backend {
            subsystem: Subsystem,
            code: i32,
            detail: String,
        },
        Init {
            detail: String,
        },
    }
    impl CacheError {
        pub fn is_tier_full(&self) -> bool;
        pub fn is_transient(&self) -> bool;
        pub fn is_peer_fault(&self) -> bool;
    }

    /// Non-blocking eviction mode for [`crate::VeriCache::evict`].
    // traits: Clone, Copy, Debug, Eq, PartialEq, Send, Sync
    pub enum EvictMode {
        IfUnpinned,
        Unlink,
    }

    /// Backing allocation source for a Host DRAM tier.
    // traits: Default, Send, Sync
    pub enum HostBacking {
        Owned {
            alignment: usize,
        },
        External(ExternalHostSlab),
    }

    /// Host DRAM pinning policy for CUDA DMA / GPUDirect interop.
    // traits: Clone, Copy, Debug, Default, Eq, PartialEq, Send, Sync
    pub enum HostPinning {
        None,
        CudaRegister,
        ExternalPinned,
    }

    /// Pure-CPU multi-rank sharding rule for distributed state pools.
    // traits: Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum StateShard {
        ByPosition {
            world_size: u32,
        },
        ByHeads {
            world_size: u32,
            segments: u32,
        },
    }
    impl StateShard {
        /// Validates shard parameters.
        pub fn validate(&self) -> Result<(), PoolError>;
        /// Maps a global token position to `(owner_rank, local_position)` for `ByPosition` sharding.
        pub fn position_owner_and_local(&self, global_pos: usize) -> Result<(u32, usize), PoolError>;
        /// Inverse mapping from `(rank, local_position)` back to global token position.
        pub fn local_to_global_position(&self, rank: u32, local_pos: usize) -> Result<usize, PoolError>;
        /// Returns the half-open segment range owned by `rank` for `ByHeads` sharding.
        pub fn head_segment_range(&self, rank: u32) -> Result<Range<u32>, PoolError>;
    }

    /// Local storage tier within an arena.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Send, Sync
    pub enum TierKind {
        Gpu,
        Dram,
        Nvme,
    }
    impl TierKind {
        pub const ALL: [TierKind; 3] = _;
        pub const fn as_bit(self) -> u8;
    }

    /// Canonical `VeriCache` arena identifier for merged Page-First `StateSpec::Paged` frames.
    pub const PAGED_ARENA: ArenaId = _;

    /// Canonical `VeriCache` arena identifier for merged `StateSpec::PerSeq` recurrent frames.
    pub const PER_SEQ_ARENA: ArenaId = _;

    /// Evicts and reclaims all unpinned resident blocks across the specified DRAM arenas.
    pub fn evict_and_reclaim_cpu_dram(cache: &mut VeriCache, arenas: &[ArenaId]);

    /// Computes a deterministic SHA-256 layout fingerprint over an ordered list of [`StateSpec`]s
    /// and a caller-supplied model/quantization layout tag (single-rank default).
    pub fn layout_fingerprint(specs: &[StateSpec], layout_tag: &str) -> Result<[u8; 32], PoolError>;

    /// Computes a deterministic SHA-256 layout fingerprint incorporating distributed topology groups,
    /// local rank assignments, and per-state sharding specs so distinct parallel ranks derive
    /// strictly disjoint `ObjectKey` namespaces.
    pub fn layout_fingerprint_with_sharding(specs: &[StateSpec], layout_tag: &str, distributed: &DistributedKeyContext) -> Result<[u8; 32], PoolError>;

    /// Opens an in-memory pure-CPU `VeriCache` configured for `paged` and optional `per_seq`
    /// arenas matching `PoolConfig::from_specs`.
    pub fn open_cpu_test_cache(paged_frame_bytes: usize, paged_blocks: u32, per_seq: Option<(usize, u32)>) -> Result<VeriCache, CacheError>;

    /// Computes the recommended `VeriCache` `frame_size` for a model's paged [`StateSpec`] set.
    pub fn recommended_frame_size(specs: &[StateSpec]) -> Result<usize, PoolError>;

    /// Computes the recommended `VeriCache` `frame_size` for a model's merged [`StateSpec::PerSeq`]
    /// arena, or `Ok(None)` when no per-sequence state is declared.
    pub fn recommended_per_seq_frame_size(specs: &[StateSpec]) -> Result<Option<usize>, PoolError>;

    /// Derives canonical [`StateSpec`] descriptors directly from a [`StepGraph`]'s `states`.
    pub fn state_specs_from_graph(graph: &StepGraph) -> Vec<StateSpec>;
}

/// Offline `StepGraph` optimization passes (`OpPatch`, `OptRecipe`), profile/kernel-index
/// validators, driver role projection, weight plan derivation, and workspace planning helpers.
pub mod opt {
    /// Raw `[baselines.<tier>]` entry requiring both a path and a pinned lowercase 64-hex SHA-256.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BaselineSpec {
        pub path: String,
        pub sha256: String,
    }

    /// Unique key identifying one call-scoped op-local temporary in the shared workspace arena.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub struct CallLocalKey {
        pub program: ProgramId,
        pub call: CallId,
        pub local: LocalIdx,
    }

    /// Specification for fusing contiguous occurrences of `op_sequence` inside `program`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct FusePatternSpec {
        pub program: String,
        pub op_sequence: Vec<String>,
        pub fused_op: String,
        pub params: Vec<OpParam>,
        pub arg_bindings: BTreeMap<String, PatternArgBinding>,
        pub patch: OpPatch,
        pub all_occurrences: bool,
    }

    /// Driver bindings, persistent state specs, and capabilities projected mechanically from a
    /// [`VerifiedStepGraph`] and [`ServingBindings`].
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct GraphRoleBindings {
        pub inputs: BTreeMap<InputRole, String>,
        pub outputs: BTreeMap<OutputRole, String>,
        pub states: BTreeMap<String, StateKind>,
        pub step_programs: Vec<ProgramRoleBindings>,
        pub capabilities: Capabilities,
    }
    impl GraphRoleBindings {
        /// Projects driver buffer bindings, persistent states, step programs, and [`Capabilities`]
        /// from `verified` and `serving`, collecting all projection diagnostics in a single pass.
        pub fn project(verified: &VerifiedStepGraph, serving: &ServingBindings, max_context_tokens: usize, tool_parser_hint: Option<String>) -> Result<Self, VerifyErrors>;
    }

    /// `[family]` provenance header inside `kernel_index/<family>.toml`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct KernelIndexFamily {
        pub name: String,
        pub upstream: String,
        pub version: String,
        pub license: String,
        pub abi_evidence_sha256: String,
    }

    /// Complete deserialized `kernel_index/<family>.toml` manifest.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct KernelIndexManifest {
        pub family: KernelIndexFamily,
        pub variants: Vec<KernelVariantEntry>,
        pub picks: Vec<KernelPickEntry>,
    }

    /// One `[[pick]]` shape selection entry inside `kernel_index/<family>.toml`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct KernelPickEntry {
        pub op: String,
        pub shape: String,
        pub variant: String,
        pub bench_report_sha256: String,
    }

    /// One `[[variant]]` kernel binary artifact inside `kernel_index/<family>.toml`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct KernelVariantEntry {
        pub name: String,
        pub sha256: String,
        pub entry: String,
        pub target_sm: String,
        pub block: [u32; 3],
        pub shared_mem: u32,
        pub cluster: Option<[u32; 3]>,
        pub tags: BTreeMap<String, String>,
    }

    /// One lane assignment rule inside [`GraphPass::ScheduleLanes`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LaneRule {
        pub selector: CallSelector,
        pub lane: u32,
    }

    /// Standalone target-bound [`OpPatch`] artifact (for example, `candidate.json` passed to CLI
    /// verification, sandboxing, diffing, or in-situ benchmarking).
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpCandidate {
        pub op: String,
        pub patch: OpPatch,
    }

    /// Self-contained operator implementation replacement package.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpPatch {
        pub provenance: PatchProvenance,
        pub modules: Vec<ModuleDecl>,
        pub locals: Vec<LocalTempDecl>,
        pub launches: Vec<LaunchSpec>,
    }

    /// Declarative optimization recipe compiled over a base [`StepGraph`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OptRecipe {
        pub name: String,
        pub description: String,
        pub passes: Vec<GraphPass>,
    }

    /// Reproducibility metadata attached to an [`OpPatch`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct PatchProvenance {
        pub kind: ProvenanceKind,
        pub target_sm: String,
        pub repro_cmd: String,
    }

    /// Raw `[gates]` verification policy overrides declared in a profile manifest.
    // traits: Clone, Debug, Default, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ProfileGates {
        pub batch_invariant: Option<bool>,
        pub kl_budget: Option<f64>,
    }

    /// Raw `[profile]` header table parsed from a `profiles/*.toml` manifest.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ProfileHeader {
        pub name: String,
        pub kind: ProfileKind,
        pub package: Option<String>,
        pub inherits: Option<String>,
        pub target_sm: Option<String>,
        pub graph: Option<String>,
        pub graph_digest: Option<String>,
    }

    /// Complete deserialized TOML profile manifest before inheritance resolution.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ProfileManifest {
        pub profile: ProfileHeader,
        pub baselines: BTreeMap<BaselineTier, BaselineSpec>,
        pub gates: ProfileGates,
        pub metadata: BTreeMap<String, String>,
    }

    /// Projected compute program discovered from a verified graph and [`ServingBindings`].
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct ProgramRoleBindings {
        pub name: String,
        pub graph_capture: bool,
        pub batch_role: BatchRole,
        pub reads_inputs: BTreeSet<InputRole>,
        pub writes_outputs: BTreeSet<OutputRole>,
        pub accesses_states: BTreeSet<String>,
        pub supports_sampling: bool,
        pub supports_logprobs: bool,
        pub supports_logit_mask: bool,
    }

    /// Frozen `.logits` baseline reference resolved relative to its declaring `reference` profile.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct ResolvedBaseline {
        pub path: PathBuf,
        pub sha256: String,
        pub declared_in: PathBuf,
    }

    /// Fully resolved, statically verified profile ready for pure-CPU or GPU CLI consumption.
    // traits: Clone, Debug, Send, Sync
    pub struct ResolvedProfile {
        pub name: String,
        pub kind: ProfileKind,
        pub package: String,
        pub target_sm: String,
        pub source_path: PathBuf,
        pub inheritance_chain: Vec<PathBuf>,
        pub graph_source: ResolvedGraphSource,
        pub verified_graph: VerifiedStepGraph,
        pub graph_digest: String,
        pub baselines: BTreeMap<BaselineTier, ResolvedBaseline>,
        pub batch_invariant: bool,
        pub kl_budget: Option<f64>,
        pub metadata: BTreeMap<String, String>,
    }
    impl ResolvedProfile {
        /// Verifies that every module declared in `verified` is binary-compatible with this profile's
        /// `target_sm`, collecting all incompatibilities in a single pass.
        pub fn check_graph_target_sm(&self, verified: &VerifiedStepGraph) -> Result<(), VerifyErrors>;
        /// Applies `patch` onto `op_name` in this profile's verified graph, re-runs full static
        /// verification, and verifies that all resulting modules remain compatible with `self.target_sm`.
        pub fn apply_patch(&self, op_name: &str, patch: &OpPatch) -> Result<VerifiedStepGraph, VerifyErrors>;
    }

    /// Complete weight and load-time staging plan derived from a [`VerifiedStepGraph`] paired with
    /// external [`WeightBindings`].
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WeightPlan {
        pub weights: BTreeMap<String, WeightSpec>,
        pub stagings: BTreeMap<String, WeightSpec>,
    }
    impl WeightPlan {
        /// Derives the canonical [`WeightPlan`] from `verified` and `bindings`.
        pub fn from_verified(verified: &VerifiedStepGraph, bindings: &WeightBindings) -> Self;
    }

    /// Declarative specification of one resident weight or load-time staging buffer.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WeightSpec {
        pub dtype: DType,
        pub size_bytes: u64,
        pub bind: Option<WeightBind>,
    }

    /// One inclusive shape tile entry for [`GraphPass::TileOp`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WhenTile {
        pub min: u64,
        pub max: u64,
        pub source: PatchSource,
    }

    /// Complete deterministic shared-arena layout for all `BufferKind::Workspace` buffers and
    /// call-scoped `OpDecl.locals` temporaries in a graph.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WorkspacePlan {
        pub total_arena_bytes: u64,
        pub unshared_total_bytes: u64,
        pub slots: BTreeMap<BufId, WorkspaceSlot>,
        pub local_slots: BTreeMap<CallLocalKey, WorkspaceSlot>,
    }
    impl WorkspacePlan {
        /// Bytes saved by lifetime-based workspace sharing compared to separate allocations.
        pub fn saved_bytes(&self) -> u64;
    }

    /// Packed byte range assigned to one temporary allocation inside the shared workspace arena.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WorkspaceSlot {
        pub offset_bytes: u64,
        pub size_bytes: u64,
    }

    /// Closed set of frozen verification baseline tiers aligned with built-in corpus tiers.
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum BaselineTier {
        Smoke,
        Standard,
        Custom,
    }
    impl BaselineTier {
        /// Canonical lowercase tier identifier.
        pub const fn as_str(self) -> &'static str;
        /// Parses a baseline tier string (`"smoke"`, `"standard"`, or `"custom"`).
        pub fn parse(raw: &str) -> Result<Self, Diagnostic>;
    }

    /// Stable call selector immune to index shifting across earlier fusion passes.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum CallSelector {
        Id {
            id: CallId,
        },
        OpOccurrence {
            op: String,
            occurrence: usize,
        },
    }

    /// Single composable `StepGraph` optimization pass.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum GraphPass {
        ReplaceOp {
            op: String,
            source: PatchSource,
        },
        TileOp {
            op: String,
            dim_param: String,
            tiles: Vec<WhenTile>,
        },
        FusePattern(Box<FusePatternSpec>),
        ScheduleLanes {
            program: String,
            rules: Vec<LaneRule>,
            auto_derive_after: bool,
        },
        SetPdl {
            op: Option<String>,
            launch_index: Option<usize>,
            enable: bool,
        },
    }

    /// Declarative source of an [`OpPatch`] inside a [`GraphPass`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum PatchSource {
        Inline(Box<OpPatch>),
        File {
            patch_path: String,
        },
        Baseline {
            use_baseline: bool,
        },
    }

    /// Argument binding rule for a fused call produced by [`GraphPass::FusePattern`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum PatternArgBinding {
        FromCall {
            step_offset: usize,
            param: String,
        },
        Literal {
            arg: CallArg,
        },
    }

    /// Role of a static profile manifest inside a model package's profile tree.
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum ProfileKind {
        Reference,
        Optimized,
        BatchInvariant,
    }
    impl ProfileKind {
        /// Canonical lowercase snake_case representation used in TOML and CLI reports.
        pub const fn as_str(self) -> &'static str;
    }

    /// Provenance metadata recording how a replacement kernel artifact was produced.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum ProvenanceKind {
        Authored,
        Mined {
            upstream: String,
            license: String,
            evidence_sha256: String,
        },
    }

    /// Provenance of the active [`VerifiedStepGraph`] selected by a resolved profile.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub enum ResolvedGraphSource {
        PackageDefault,
        File(PathBuf),
    }

    /// Byte alignment enforced for every packed workspace slice (satisfies TMA 16B and coalesced 256B loads).
    pub const WORKSPACE_ALIGNMENT_BYTES: u64 = 256u64;

    /// Applies an ordered list of [`GraphPass`] transforms to `base`, prunes orphaned entities,
    /// runs full static verification, and checks `swap_graph` compatibility against `base`.
    pub fn apply_passes(base: &StepGraph, passes: &[GraphPass], base_dir: Option<&Path>) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Applies a single [`OpPatch`] to `op_name` on `base`, prunes orphans, verifies static
    /// correctness, and verifies `swap_graph` compatibility.
    pub fn apply_patch(base: &StepGraph, op_name: &str, patch: &OpPatch) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Extracts an existing op's current implementation and referenced modules from `base` into a
    /// self-contained [`OpPatch`] (for example, as a baseline fallback tile in `TileOp`).
    pub fn baseline_patch_for_op(base: &StepGraph, op_name: &str) -> Option<OpPatch>;

    /// Compiles an [`OptRecipe`] over `base`, resolving relative external patch files against `base_dir`.
    pub fn compile_recipe(base: &StepGraph, recipe: &OptRecipe, base_dir: Option<&Path>) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Formats a [`KernelIndexManifest`] as canonical deterministic TOML.
    pub fn format_kernel_index_toml(manifest: &KernelIndexManifest) -> Result<String, Diagnostic>;

    /// Loads an [`OptRecipe`] from a `.toml` or `.json` file on disk.
    pub fn load_recipe_file(path: &Path) -> Result<OptRecipe, Diagnostic>;

    /// Parses a `kernel_index/<family>.toml` string strictly.
    pub fn parse_kernel_index_toml(raw: &str, subject: &str) -> Result<KernelIndexManifest, Diagnostic>;

    /// Parses a raw TOML profile string with strict unknown-field and closed-tier-key rejection.
    pub fn parse_profile_str(raw_toml: &str, subject: &str) -> Result<ProfileManifest, Diagnostic>;

    /// Parses an [`OptRecipe`] from JSON text.
    pub fn parse_recipe_json(raw: &str, subject: &str) -> Result<OptRecipe, Diagnostic>;

    /// Parses an [`OptRecipe`] from TOML text.
    pub fn parse_recipe_toml(raw: &str, subject: &str) -> Result<OptRecipe, Diagnostic>;

    /// Computes a deterministic, multi-lane-safe shared-arena [`WorkspacePlan`] for `verified`.
    pub fn plan_workspace_reuse(verified: &VerifiedStepGraph) -> WorkspacePlan;

    /// Resolves `profile_path` and its inheritance chain against `expected_package_id` and
    /// `default_graph`, collecting all static violations in a single pass.
    pub fn resolve_profile(profile_path: &Path, expected_package_id: &str, default_graph: &StepGraph) -> Result<ResolvedProfile, VerifyErrors>;

    /// Tiles `op_name` across disjoint inclusive `(min, max, OpPatch)` ranges on `dim_param`,
    /// verifying static correctness and `swap_graph` compatibility.
    pub fn tile_op(base: &StepGraph, op_name: &str, dim_param: &str, tiles: &[(u64, u64, OpPatch)]) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Runs single-pass exhaustive validation over `manifest`, optionally verifying on-disk blobs
    /// under `blobs_root` (`<blobs_root>/<sha256>`).
    pub fn validate_kernel_index(manifest: &KernelIndexManifest, subject: &str, blobs_root: Option<&Path>) -> Result<(), VerifyErrors>;
}

/// Correctness verification corpora, `.logits` baseline recording/evaluation, Span diffing, and
/// isolated op sandboxing.
pub mod verify {
    /// Pure-CPU execution backend abstraction for logits baseline recording, evaluation, and
    /// `batch_invariant` verification.
    pub trait LogitsRunner {
        /// Content digest (64-hex SHA-256) identifying the active execution graph / profile manifest.
        fn manifest_sha256(&self) -> &str;
        /// Vocabulary size of the model's logits output.
        fn vocab_size(&self) -> usize;
        /// End-of-sequence token IDs that stop autoregressive generation during `record`.
        fn eos_token_ids(&self) -> &[u32];
        /// Generates continuations for `prompts` (capped at `max_output_tokens[i]`) at concurrency
        /// `batch_size`, capturing pre-temperature `top_k` log-probabilities at every emitted step.
        fn generate_batch(&mut self, prompts: &[&[u32]], max_output_tokens: &[usize], sampling: &RecordSampling, batch_size: usize, top_k: usize) -> Result<Vec<GeneratedTrajectory>, Diagnostic>;
        /// Replays each `(prompt, output)` pair via teacher-forcing through the real prompt and
        /// autoregressive step paths at concurrency `batch_size`, returning candidate `top_k`
        /// distributions and exact log-probabilities at each baseline `reference_top_ids`.
        fn teacher_force_batch(&mut self, items: &[TeacherForceItem<'_>], batch_size: usize, top_k: usize) -> Result<Vec<TeacherForceResult>, Diagnostic>;
        /// Evaluates the next-token raw `f32` logits vector for each prompt at concurrency
        /// `batch_size` (used by the strict bit-identical `batch_invariant` verification gate).
        fn eval_raw_logits_batch(&mut self, prompts: &[&[u32]], batch_size: usize) -> Result<Vec<Vec<f32>>, Diagnostic>;
        /// Evaluates the next-token raw `f32` logits vector for each `(prefix, next_token)` single-token
        /// autoregressive step pair at concurrency `batch_size` (ingests `prefix`, then runs a
        /// single-token step feeding `next_token` at `pos = prefix.len()`).
        fn eval_step_raw_logits_batch(&mut self, items: &[(&[u32], u32)], batch_size: usize) -> Result<Vec<Vec<f32>>, Diagnostic>;
    }

    /// Pure-CPU execution backend abstraction for A/B 64-byte write-set Span differential replay.
    pub trait SpanDiffRunner {
        /// Reference verified graph A.
        fn graph_a(&self) -> &VerifiedStepGraph;
        /// Candidate verified graph B.
        fn graph_b(&self) -> &VerifiedStepGraph;
        /// Resets all mutable buffers and touched state pages/slots back to the exact initial state
        /// at the start of the target step (before call 0 executes).
        fn reset_to_step_start(&mut self) -> Result<(), Diagnostic>;
        /// Executes calls `call_range` (`start..end`) of `program` on the currently loaded graph
        /// (graph A before [`SpanDiffRunner::switch_to_candidate`], graph B after) in eager mode and
        /// synchronizes before returning.
        fn run_call_range(&mut self, program: &str, call_range: Range<usize>) -> Result<(), Diagnostic>;
        /// Reads the active byte view of mutable resource `res` for the target step.
        fn read_resource(&self, res: &ResourceId) -> Result<Vec<u8>, Diagnostic>;
        /// Writes `bytes` at `byte_offset` into the active byte view of mutable resource `res`.
        fn write_resource_slice(&mut self, res: &ResourceId, byte_offset: u64, bytes: &[u8]) -> Result<(), Diagnostic>;
        /// Unloads graph A's execution profile and loads graph B via `swap_graph` (reusing resident
        /// weights at identical addresses with zero disk reads).
        fn switch_to_candidate(&mut self) -> Result<(), Diagnostic>;
    }

    /// Configuration for the strict bit-identical `batch_invariant` verification gate.
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct BatchInvariantConfig {
        pub max_prompts: usize,
        pub mixed_batch_size: usize,
    }

    /// Report produced by [`evaluate_batch_invariant`].
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BatchInvariantReport {
        pub verdict: Verdict,
        pub prompts_checked: usize,
        pub mixed_batch_size: usize,
        pub mismatch_elements_mixed: usize,
        pub mismatch_elements_reversed: usize,
        pub max_abs_diff_mixed: f32,
        pub max_abs_diff_reversed: f32,
        pub step_mismatch_elements_mixed: usize,
        pub step_mismatch_elements_reversed: usize,
        pub step_max_abs_diff_mixed: f32,
        pub step_max_abs_diff_reversed: f32,
    }

    /// Aggregated statistics for one context-depth or generation-step bucket.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BucketStats {
        pub label: String,
        pub steps: usize,
        pub mean_kl: f64,
        pub p95_kl: f64,
        pub max_kl: f64,
        pub flips: usize,
        pub flip_rate: f64,
    }

    /// Complete structured report produced by a verification or CLI command.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct CommandReport {
        pub command: String,
        pub verdict: Verdict,
        pub summary: String,
        pub facts: Vec<FactLine>,
        pub total_duration_ms: Option<u64>,
        pub details: Value,
    }
    impl CommandReport {
        /// Formats the human/agent-readable stdout stream:
        /// one structured fact per line, ending with `<VERDICT> · <summary> [· <duration>]`.
        pub fn format_text(&self) -> String;
        /// Serializes the complete structured report as pretty-printed JSON (`--json` / `--out`).
        pub fn to_json_pretty(&self) -> Result<String, Error>;
    }

    /// Validated conversation corpus together with its deterministic SHA-256 content digest.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct Corpus {
        pub tier: CorpusTier,
        pub sha256: String,
        pub entries: Vec<CorpusEntry>,
    }

    /// Single conversation item inside a verification corpus.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct CorpusEntry {
        pub id: String,
        pub category: String,
        pub messages: Vec<ChatMessage>,
        pub max_output_tokens: usize,
    }

    /// Single modified 64-byte aligned line inside a [`DeltaSnapshot64`].
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct DeltaChunk64 {
        pub line_offset: u64,
        pub len: u8,
        pub data: [u8; 64],
    }

    /// Compact 64-byte write-set delta capturing only bytes modified across one span or call range.
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct DeltaSnapshot64 {
        pub resources: BTreeMap<ResourceId, Vec<DeltaChunk64>>,
        pub total_scanned_bytes: u64,
        pub total_changed_bytes: u64,
    }
    impl DeltaSnapshot64 {
        /// Computes the 64-byte aligned delta from `before` to `after` for `res` and appends any
        /// modified chunks into `self`.
        pub fn record_resource_diff(&mut self, res: ResourceId, before: &[u8], after: &[u8]) -> Result<(), Diagnostic>;
        /// Applies all stored 64-byte deltas for `res` onto host buffer `dst`.
        pub fn apply_to_host(&self, res: &ResourceId, dst: &mut [u8]) -> Result<(), Diagnostic>;
    }

    /// One structured fact line emitted to stdout (`<section> · <fields> · <duration>`).
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct FactLine {
        pub section: String,
        pub fields: BTreeMap<String, String>,
        pub duration_ms: Option<u64>,
    }
    impl FactLine {
        /// Creates a new fact line for `section` with optional caller-measured duration in milliseconds.
        pub fn new(section: impl Into<String>, duration_ms: Option<u64>) -> Self;
        /// Inserts a `key=value` field deterministically (ordered by `BTreeMap`).
        pub fn field(self, key: impl Into<String>, value: impl Display) -> Self;
        /// Formats this fact line according to `<section> · <fields> · <duration>`.
        pub fn format_line(&self) -> String;
    }

    /// Detailed record of one top-1 prediction flip ranked by flip regret (nats).
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct FlipRecord {
        pub source: String,
        pub step_index: usize,
        pub context_len: usize,
        pub baseline_top1: u32,
        pub candidate_top1: u32,
        pub baseline_top1_logprob: f32,
        pub candidate_top1_logprob: f32,
        pub regret_nats: f64,
        pub outside_baseline_topk: bool,
    }

    /// Summary of top-1 prediction flips and their severity in nats.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct FlipRegretSummary {
        pub total_steps: usize,
        pub total_flips: usize,
        pub flip_rate: f64,
        pub mean_regret_nats: f64,
        pub p95_regret_nats: f64,
        pub max_regret_nats: f64,
        pub worst_flips: Vec<FlipRecord>,
    }

    /// Complete trajectory recorded for one conversation during `record`.
    // traits: Clone, Debug, PartialEq, Send, Sync
    pub struct GeneratedTrajectory {
        pub output_tokens: Vec<u32>,
        pub steps: Vec<TopKStep>,
    }

    /// Static `StepGraph` diff plan providing aligned checkpoint boundaries `(bound_a, bound_b)`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct GraphDiffPlan {
        pub program: String,
        pub calls_a: usize,
        pub calls_b: usize,
        pub regions: Vec<AlignedRegion>,
        pub boundaries: Vec<(usize, usize)>,
        pub changed_region_count: usize,
    }

    /// Minimal isolated 1-call probe graph built from a base [`StepGraph`] + [`OpCandidate`] without
    /// carrying any bound `Weight` or `Staging` tensors (zero weight loading in sandbox worker).
    // traits: Clone, Debug, Send, Sync
    pub struct IsolatedOpProbe {
        pub op_name: String,
        pub program_name: String,
        pub verified_graph: VerifiedStepGraph,
        pub var_maxes: BTreeMap<String, u64>,
        pub input_buffers: BTreeMap<String, DType>,
        pub output_buffers: BTreeMap<String, DType>,
    }

    /// Complete frozen reference logits baseline across a corpus.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LogitsBaseline {
        pub meta: LogitsBaselineMeta,
        pub rows: Vec<LogitsConversationRow>,
    }
    impl LogitsBaseline {
        /// Validates all structural and numerical invariants of this baseline in a single pass,
        /// collecting all violations rather than stopping at the first error.
        pub fn validate(&self) -> Result<(), Diagnostic>;
    }

    /// Metadata embedded in every frozen `.logits` baseline file.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LogitsBaselineMeta {
        pub manifest_sha256: String,
        pub corpus_tier: CorpusTier,
        pub corpus_sha256: String,
        pub top_k: usize,
        pub vocab_size: usize,
        pub sampling: RecordSampling,
    }

    /// One recorded conversation row inside a frozen `.logits` baseline.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LogitsConversationRow {
        pub source: String,
        pub prompt: Vec<u32>,
        pub output: Vec<u32>,
        pub top_ids: Vec<Vec<u32>>,
        pub top_logprobs: Vec<Vec<f32>>,
        pub noise: Option<Vec<f32>>,
    }

    /// Configuration for [`evaluate_logits`].
    // traits: Clone, Debug, Default, PartialEq, Send, Sync
    pub struct LogitsEvalConfig {
        pub batch_size: usize,
        pub kl_budget: Option<f64>,
    }

    /// Complete numerical evaluation report returned by [`evaluate_logits`].
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LogitsEvalReport {
        pub verdict: Verdict,
        pub candidate_manifest_sha256: String,
        pub baseline_manifest_sha256: String,
        pub corpus_tier: CorpusTier,
        pub corpus_sha256: String,
        pub conversations: usize,
        pub total_steps: usize,
        pub non_finite_steps: usize,
        pub mean_kl: f64,
        pub candidate_se: f64,
        pub p95_kl: f64,
        pub max_kl: f64,
        pub baseline_noise_mean: Option<f64>,
        pub baseline_noise_se: Option<f64>,
        pub combined_se: f64,
        pub threshold_kl: f64,
        pub explicit_kl_budget: Option<f64>,
        pub by_context_depth: Vec<BucketStats>,
        pub by_step_index: Vec<BucketStats>,
        pub flip_regret: FlipRegretSummary,
    }
    impl LogitsEvalReport {
        /// Formats this evaluation report into the unified CLI [`CommandReport`].
        pub fn into_command_report(self, total_duration_ms: Option<u64>) -> CommandReport;
    }

    /// Configuration for [`record_baseline`].
    // traits: Clone, Debug, Default, PartialEq, Send, Sync
    pub struct RecordConfig {
        pub top_k: usize,
        pub sampling: RecordSampling,
        pub max_output_tokens_override: Option<usize>,
    }

    /// Result of recording a self-calibrated reference baseline.
    // traits: Clone, Debug, PartialEq, Send, Sync
    pub struct RecordOutcome {
        pub baseline: LogitsBaseline,
        pub total_steps: usize,
        pub noise_mean: f64,
        pub noise_se: f64,
        pub noise_max: f64,
    }

    /// Sampling and batching parameters recorded in a frozen `.logits` baseline.
    // traits: Clone, Debug, Default, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct RecordSampling {
        pub temperature: f32,
        pub seed: u64,
        pub record_batch_size: usize,
        pub noise_batch_size: usize,
    }

    /// Dtype-aware numerical difference metrics comparing two byte slices of one resource.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ResourceDiffMetrics {
        pub resource: String,
        pub dtype: String,
        pub total_bytes: usize,
        pub mismatch_bytes: usize,
        pub first_mismatch_offset: Option<usize>,
        pub nan_count_a: usize,
        pub nan_count_b: usize,
        pub max_abs_diff: f64,
        pub mean_abs_diff: f64,
        pub rmse: f64,
        pub cosine_sim: f64,
        pub exceeds_tolerance: bool,
    }

    /// Complete structured report produced by a sandbox screening run.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct SandboxReport {
        pub mode: String,
        pub target_op: Option<String>,
        pub outcome: SandboxOutcome,
        pub duration_ms: u64,
    }

    /// Configuration for [`run_span_diff`].
    // traits: Clone, Debug, PartialEq, Send, Sync
    pub struct SpanDiffConfig {
        pub program: String,
        pub atol: f64,
        pub rtol: f64,
        pub state_dtypes: BTreeMap<String, DType>,
        pub capture_failing_tensors: bool,
    }
    impl SpanDiffConfig {
        /// Creates a default span-diff configuration targeting `program`.
        pub fn new(program: impl Into<String>) -> Self;
    }

    /// Complete outcome of [`run_span_diff`], including optional exported raw bytes for the failing tensor.
    // traits: Clone, Debug, Send, Sync
    pub struct SpanDiffOutcome {
        pub report: SpanDiffReport,
        pub exported_tensors: Vec<(String, String, Vec<u8>, Vec<u8>)>,
    }

    /// Structured report emitted by [`run_span_diff`].
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct SpanDiffReport {
        pub verdict: Verdict,
        pub program: String,
        pub calls_a: usize,
        pub calls_b: usize,
        pub aligned_intervals: usize,
        pub changed_regions: usize,
        pub binary_search_probes: usize,
        pub delta64_scanned_bytes: u64,
        pub delta64_stored_bytes: u64,
        pub diverging_span: Option<DivergingSpanDetail>,
    }
    impl SpanDiffReport {
        /// Formats this span-diff report into the unified CLI [`CommandReport`].
        pub fn into_command_report(self, total_duration_ms: Option<u64>) -> CommandReport;
    }

    /// Input specification for teacher-forcing one conversation against baseline tokens.
    // traits: Clone, Copy, Debug, Send, Sync
    pub struct TeacherForceItem<'a> {
        pub prompt: &'a [u32],
        pub output: &'a [u32],
        pub reference_top_ids: &'a [Vec<u32>],
    }

    /// Per-conversation result of teacher-forcing replay.
    // traits: Clone, Debug, PartialEq, Send, Sync
    pub struct TeacherForceResult {
        pub steps: Vec<TeacherForceStep>,
    }

    /// Per-step candidate teacher-forcing output evaluated against baseline top-K support.
    // traits: Clone, Debug, PartialEq, Send, Sync
    pub struct TeacherForceStep {
        pub top_ids: Vec<u32>,
        pub top_logprobs: Vec<f32>,
        pub aligned_logprobs: Vec<f32>,
        pub aligned_mass: f64,
        pub non_finite_count: usize,
    }

    /// Top-K pre-temperature log-probability distribution captured for one generation step.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct TopKStep {
        pub top_ids: Vec<u32>,
        pub top_logprobs: Vec<f32>,
        pub non_finite_count: usize,
    }

    /// Static alignment region between reference program A and candidate program B.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum AlignedRegion {
        Equal {
            a_range: Range<usize>,
            b_range: Range<usize>,
        },
        Changed {
            a_range: Range<usize>,
            b_range: Range<usize>,
            summary: String,
        },
    }

    /// Built-in corpus tier selector.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum CorpusTier {
        Smoke,
        Standard,
        Custom,
    }
    impl CorpusTier {
        /// Canonical lowercase tier string stored in `.logits` metadata.
        pub const fn as_str(self) -> &'static str;
        /// Parses a corpus tier string (`"smoke"`, `"standard"`, or `"custom"`).
        pub fn parse(raw: &str) -> Result<Self, Diagnostic>;
    }

    /// Identifier of one mutable GPU/host resource tracked by 64-byte write-set snapshots.
    // traits: Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum ResourceId {
        Buffer(String),
        State(String),
    }
    impl ResourceId {
        /// Human-readable dotted resource label (`buffers.<name>` or `states.<name>`).
        pub fn label(&self) -> String;
    }

    /// Result classification returned by the sandbox supervisor after executing a worker subprocess.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum SandboxOutcome {
        Passed {
            shapes_tested: usize,
        },
        Timeout {
            timeout_secs: u64,
        },
        Crashed {
            signal: i32,
        },
        Rejected {
            category: String,
            subject: String,
            detail: String,
        },
    }

    /// Final verification/command verdict with fixed process exit codes.
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, Send, Sync
    pub enum Verdict {
        Pass,
        Fail,
        Inconclusive,
    }
    impl Verdict {
        /// Process exit code mandated by the CLI output contract.
        pub const fn exit_code(self) -> i32;
        /// Canonical leading token on the final output line.
        pub const fn token(self) -> &'static str;
    }

    /// Pinned SHA-256 digest of the built-in 16-entry `smoke` corpus.
    pub const SMOKE_CORPUS_SHA256: &str = "0dacb245844226ddaa029994b7ead5e0ffcd96b9d36203b92360908fe223eb37";

    /// Pinned SHA-256 digest of the built-in 96-entry `standard` corpus.
    pub const STANDARD_CORPUS_SHA256: &str = "f0b8f492b98a5baeeb6b440d16baf38048972fe5a1730d42fc578c9942b2b977";

    /// Converts IEEE-754 `bfloat16` bits to `f32`.
    pub fn bf16_to_f32(bits: u16) -> f32;

    /// Generates deterministic boundary variable assignments `(min=1, odd/mid, max)` covering a
    /// probe's declared dynamic variables for edge-case safety screening.
    pub fn boundary_var_assignments(var_maxes: &BTreeMap<String, u64>) -> Vec<BTreeMap<String, u64>>;

    /// Builds a minimal standalone 1-call [`IsolatedOpProbe`] graph targeting `candidate` without
    /// retaining any `Weight` or `Staging` buffers (all weight arguments are converted to standalone
    /// `Io` buffers sized identically to their original declarations).
    pub fn build_isolated_op_probe_graph(base: &StepGraph, candidate: &OpCandidate) -> Result<IsolatedOpProbe, VerifyErrors>;

    /// Verifies that every floating-point element in `raw` is finite (rejecting `NaN` and `±Inf`).
    pub fn check_buffer_bytes_finite(raw: &[u8], dtype: DType) -> Result<(), (usize, String)>;

    /// Computes the exact mutable `reads` and `writes` sets for `graph.programs[program].calls[range]`.
    /// Read-only `Weight`, `Staging`, and `Peer` buffers are excluded because they cannot mutate during a step.
    pub fn compute_range_io_sets(graph: &StepGraph, program: &str, range: Range<usize>) -> Result<RangeIoSets, Diagnostic>;

    /// Computes exact `(K + 1)`-bucket KL divergence `KL(baseline || candidate)` in `f64` and
    /// optional flip regret `(regret_nats, outside_baseline_topk)` when top-1 predictions differ.
    pub fn compute_step_kl_and_regret(baseline: &TopKStep, candidate: &TeacherForceStep) -> Result<(f64, Option<(f64, bool)>), Diagnostic>;

    /// Computes a deterministic static call alignment between `graph_a` and `graph_b` for `program`.
    pub fn diff_step_graphs(graph_a: &VerifiedStepGraph, graph_b: &VerifiedStepGraph, program: &str) -> Result<GraphDiffPlan, Diagnostic>;

    /// Computes dtype-aware numerical metrics comparing raw little-endian bytes `a` vs `b`.
    pub fn dtype_diff_metrics(resource: &ResourceId, dtype: Option<DType>, a: &[u8], b: &[u8], atol: f64, rtol: f64) -> Result<ResourceDiffMetrics, Diagnostic>;

    /// Verifies that raw `f32` logits are strictly bit-identical (`to_bits()` equality, `noise == 0`)
    /// across `bs = 1`, `bs = mixed_batch_size`, and reversed-order `bs = mixed_batch_size` on both
    /// multi-token prompt ingestion and single-token autoregressive step paths.
    pub fn evaluate_batch_invariant(side: &mut dyn LogitsRunner, prompts: &[&[u32]], config: &BatchInvariantConfig) -> Result<BatchInvariantReport, Diagnostic>;

    /// Evaluates candidate `side` via teacher-forcing against frozen `baseline`.
    pub fn evaluate_logits(side: &mut dyn LogitsRunner, baseline: &LogitsBaseline, config: &LogitsEvalConfig) -> Result<LogitsEvalReport, Diagnostic>;

    /// Converts IEEE-754 `float16` bits to `f32`.
    pub fn f16_to_f32(bits: u16) -> f32;

    /// Converts `f32` to IEEE-754 `bfloat16` bits using round-to-nearest-even.
    pub fn f32_to_bf16(val: f32) -> u16;

    /// Fills a host byte slice with deterministic finite small-magnitude values appropriate for `dtype`.
    pub fn fill_finite_sandbox_bytes(dtype: DType, byte_len: usize, seed: u32) -> Vec<u8>;

    /// Loads one of the two built-in fixed-SHA-256 standard corpora (`Smoke` = 16, `Standard` = 96).
    pub fn load_builtin_corpus(tier: CorpusTier) -> Result<Corpus, Diagnostic>;

    /// Loads a base built-in corpus (optional when `tier == Some(...)`) and appends zero or more
    /// extra domain JSONL corpus files, computing a canonical combined SHA-256 digest.
    pub fn load_corpus_with_extra(base_tier: Option<CorpusTier>, extra_paths: &[&Path]) -> Result<Corpus, Diagnostic>;

    /// Computes exact `f64` log-softmax over candidate `logits`, returning both candidate's own
    /// `top_k` distribution AND candidate's exact log-probabilities at every token in `reference_top_ids`.
    pub fn log_softmax_teacher_force(logits: &[f32], reference_top_ids: &[u32], top_k: usize) -> Result<TeacherForceStep, Diagnostic>;

    /// Computes exact `f64` log-softmax over `logits` and extracts the top `k` `(token_id, logprob)`
    /// pairs ordered by descending logprob (ties broken deterministically by ascending `token_id`).
    pub fn log_softmax_top_k(logits: &[f32], top_k: usize) -> Result<TopKStep, Diagnostic>;

    /// Parses and validates JSONL conversation entries from `raw`.
    pub fn parse_jsonl_entries(source_label: &str, raw: &str) -> Result<Vec<CorpusEntry>, Diagnostic>;

    /// Reads and fully validates a frozen `.logits` baseline from `path`, verifying its optional
    /// pinned `expected_sha256` digest and returning `(baseline, actual_file_sha256)`.
    pub fn read_logits_baseline(path: &Path, expected_sha256: Option<&str>) -> Result<(LogitsBaseline, String), Diagnostic>;

    /// Records a frozen reference logits baseline on `side` over pre-tokenized `prompts` matching
    /// `corpus.entries`, then replays the exact recorded `(prompt, output)` tokens at
    /// `noise_batch_size` to measure per-step self-calibrated rounding `noise`.
    pub fn record_baseline(side: &mut dyn LogitsRunner, corpus: &Corpus, prompts: &[Vec<u32>], config: &RecordConfig) -> Result<RecordOutcome, Diagnostic>;

    /// Executes full A→`swap_graph`→B 64-byte write-set Span differential localization:
    /// 1. Aligns calls of `graph_a` and `graph_b` statically;
    /// 2. Runs A once through aligned intervals, recording compact 64B write-set deltas;
    /// 3. Unloads A and hot-loads B via [`SpanDiffRunner::switch_to_candidate`] (zero double weight VRAM);
    /// 4. Verifies end-to-end equivalence; if divergent, binary-searches aligned boundaries in O(log M);
    /// 5. Performs isolated span replay at the narrowed span by restoring A's exact pre-span 64B
    /// state onto `read_set ∪ write_set` and running only that span on B.
    pub fn run_span_diff(side: &mut dyn SpanDiffRunner, config: &SpanDiffConfig) -> Result<SpanDiffOutcome, Diagnostic>;

    /// Deterministic token sampler from raw `f32` logits:
    /// - `temperature <= 0.0`: exact greedy argmax (ties broken by lowest token ID);
    /// - `temperature > 0.0`: deterministic SplitMix64 inverse-CDF sampling over exact softmax.
    pub fn sample_from_logits(logits: &[f32], temperature: f32, seed: u64, step_nonce: u64) -> Result<u32, Diagnostic>;

    /// Deterministic token sampler driven directly by [`SamplingParams`] (`temperature`, `top_k`
    /// where `0` = disabled, nucleus `top_p` where `1.0` = disabled, and `seed`).
    pub fn sample_from_logits_with_params(logits: &[f32], params: &SamplingParams, step_nonce: u64) -> Result<u32, Diagnostic>;

    /// Computes the SHA-256 hex digest of the file at `path` and optionally verifies it against
    /// `expected_sha256`.
    pub fn verify_file_sha256(path: &Path, expected_sha256: Option<&str>) -> Result<String, Diagnostic>;

    /// Serializes and writes a validated [`LogitsBaseline`] to `path` in `.logits` binary format,
    /// returning the lowercase 64-hex SHA-256 digest of the written file.
    pub fn write_logits_baseline(path: &Path, baseline: &LogitsBaseline) -> Result<String, Diagnostic>;
}

/// Benchmarking suite, JSONL step-trace I/O, workload synthesis, minimal `when` DP, and objective
/// CUPTI profiling.
pub mod bench {
    /// Abstract benchmark execution side implemented by GPU drivers in `makos-cli` and synthetic
    /// doubles in pure-CPU tests.
    pub trait BenchSide {
        /// Target SM architecture tag reported for exported [`BenchLatencyTable`]s.
        fn target_sm(&self) -> String;
        /// Active profile/graph label.
        fn profile_name(&self) -> String;
        /// Active base [`VerifiedStepGraph`].
        fn base_graph(&self) -> &VerifiedStepGraph;
        /// Maximum supported `(batch_seqs, batch_tokens, context_tokens)` for tail `guard` checks.
        fn model_bounds(&self) -> (usize, usize, usize);
        /// Switches the execution engine to `graph` via `swap_graph` (reusing resident weights with 0 disk reads).
        fn load_graph(&mut self, graph: &VerifiedStepGraph) -> Result<(), Diagnostic>;
        /// Measures all `buckets` on the currently active graph.
        fn measure_workload(&mut self, buckets: &[WorkloadBucket]) -> Result<Vec<BucketMeasurement>, Diagnostic>;
        /// Measures representative boundary shapes spanning the full allowed batch range (`guard`).
        fn measure_guard_shapes(&mut self, shapes: &[(usize, usize, usize)]) -> Result<Vec<GuardMeasurement>, Diagnostic>;
    }

    /// Sink receiving per-step scheduled sequence shapes `(step, program, q_lens, seq_lens, step_us)`
    /// for offline workload synthesis and fidelity self-checking.
    pub trait StepTraceSink: Send {
        /// Records one scheduled batch's logical step, dispatched program name, per-sequence
        /// `(query_len, seq_len)` vectors, and measured GPU step latency in microseconds.
        fn record_step(&mut self, step: u64, program: &str, q_lens: &[u32], seq_lens: &[u32], step_us: u64) -> Result<(), Diagnostic>;
        /// Flushes any buffered trace rows and finalizes the underlying sink (idempotent).
        fn finish(&mut self) -> Result<(), Diagnostic>;
    }

    /// Configuration controlling noise tolerances, correctness bounds, and tail guard checks.
    // traits: Clone, Debug, Default, PartialEq, Send, Sync
    pub struct BenchConfig {
        pub correctness_max_abs: f32,
        pub min_relative_noise: f64,
        pub guard_max_regression_ratio: f64,
        pub when_var: Option<String>,
        pub when_var_is_seqs: bool,
        pub when_var_max: Option<u64>,
    }

    /// Complete structured report produced by [`run_bench_suite`].
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BenchSuiteReport {
        pub passed: bool,
        pub baseline_gpu_seconds: f64,
        pub baseline_noise_gpu_seconds: f64,
        pub confirmed_gpu_seconds: f64,
        pub confirmed_speedup_pct: f64,
        pub candidates: Vec<CandidateBenchOutcome>,
        pub when_intervals: Vec<SolvedWhenInterval>,
        pub gap_warnings: Vec<ShapeGapWarning>,
        pub guard: GuardCheckSummary,
        pub latency_table: BenchLatencyTable,
        pub profile_summary: ProfileSummary,
    }

    /// Measured output of a single workload bucket on one graph configuration.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BucketMeasurement {
        pub bucket_id: String,
        pub p50_us: f64,
        pub sample_us: Vec<f64>,
        pub actual_shape: Option<(usize, usize, usize)>,
        pub output_logits: Vec<f32>,
        pub cupti_events: Vec<ProfileKernelEvent>,
    }

    /// Evaluation outcome of one candidate during screening and greedy whole-graph `confirm`.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct CandidateBenchOutcome {
        pub name: String,
        pub correctness_ok: bool,
        pub max_abs_diff: f32,
        pub gpu_seconds: f64,
        pub delta_gpu_seconds: f64,
        pub speedup_pct: f64,
        pub status: CandidateStatus,
    }

    /// Tail `guard` evaluation summary across the full declared batch range.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct GuardCheckSummary {
        pub passed: bool,
        pub shapes_checked: usize,
        pub worst_regression_ratio: f64,
        pub max_abs_diff: f32,
        pub failing_shape: Option<(usize, usize, usize)>,
    }

    /// Measured output of one full-range tail `guard` shape check.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct GuardMeasurement {
        pub batch_seqs: usize,
        pub query_tokens: usize,
        pub context_tokens: usize,
        pub p50_us: f64,
        pub output_logits: Vec<f32>,
    }

    /// Individual idle GPU gap observed between consecutive active execution intervals.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct KernelBubble {
        pub prev_call_idx: Option<usize>,
        pub prev_op: String,
        pub next_call_idx: Option<usize>,
        pub next_op: String,
        pub gap_ns: u64,
    }

    /// Aggregated execution time hotspot for one `StepGraph` op (or raw kernel name).
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpHotspotSummary {
        pub op_name: String,
        pub invocations: usize,
        pub total_ns: u64,
        pub mean_ns: f64,
        pub share_of_busy_pct: f64,
    }

    /// Pure-CPU kernel execution record (decoupled from `makos-cuda` so analysis runs on any host).
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ProfileKernelEvent {
        pub program_name: Option<String>,
        pub call_idx: Option<usize>,
        pub op_name: Option<String>,
        pub lane: Option<usize>,
        pub kernel_name: String,
        pub start_ns: u64,
        pub end_ns: u64,
    }
    impl ProfileKernelEvent {
        /// Duration of this kernel execution in nanoseconds.
        pub const fn duration_ns(&self) -> u64;
    }

    /// Structured objective CUPTI summary report (hotspots, idle bubbles, and multi-lane overlap).
    // traits: Clone, Debug, Default, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ProfileSummary {
        pub kernel_count: usize,
        pub total_gpu_span_ns: u64,
        pub active_union_ns: u64,
        pub sum_kernel_ns: u64,
        pub total_bubble_ns: u64,
        pub bubble_pct: f64,
        pub overlap_factor: f64,
        pub op_hotspots: Vec<OpHotspotSummary>,
        pub top_bubbles: Vec<KernelBubble>,
    }

    /// Warning emitted when adjacent sampled shape points jump by more than 2× (unsampled gap).
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ShapeGapWarning {
        pub var: String,
        pub low: u64,
        pub high: u64,
        pub ratio: f64,
    }

    /// One contiguous inclusive `when` shape tile produced by [`solve_minimal_when_intervals`].
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct SolvedWhenInterval {
        pub target_op: Option<String>,
        pub var: String,
        pub min: u64,
        pub max: u64,
        pub winner: String,
        pub weighted_cost_us: f64,
    }

    /// One scheduled execution step shape recorded for offline workload synthesis and fidelity checks.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct StepTraceRow {
        pub step: u64,
        pub program: String,
        pub q_lens: Vec<u32>,
        pub seq_lens: Vec<u32>,
        pub step_us: u64,
    }

    /// Buffered JSONL writer recording per-step `(step, program, q_lens, seq_lens, step_us)` shapes
    /// with minimal per-step CPU overhead.
    // traits: Send, Sync
    pub struct StepTraceWriter { /* opaque */ }
    impl StepTraceWriter {
        /// Creates a new step-trace JSONL file at `path` (creating parent directories if needed).
        pub fn create(path: impl Into<PathBuf>) -> Result<Self, Diagnostic>;
        /// Creates `step_trace.jsonl` inside `dir`.
        pub fn create_in_dir(dir: &Path) -> Result<Self, Diagnostic>;
        /// Output JSONL file path.
        pub fn path(&self) -> &Path;
        /// Total rows written so far.
        pub fn total_rows(&self) -> u64;
        /// Appends one scheduled step shape as a JSONL line.
        pub fn record_step(&mut self, step: u64, program: &str, q_lens: &[u32], seq_lens: &[u32], step_us: u64) -> Result<(), Diagnostic>;
        /// Flushes buffered lines to disk.
        pub fn flush(&mut self) -> Result<(), Diagnostic>;
        /// Flushes remaining rows, closes the file, and returns total recorded rows.
        pub fn finish(self) -> Result<u64, Diagnostic>;
    }
    impl StepTraceSink for StepTraceWriter {}

    /// One weighted execution scenario bucket inside `workload.toml` (`[[bucket]]`).
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WorkloadBucket {
        pub id: String,
        pub program: String,
        pub is_single_token_step: bool,
        pub batch_seqs: usize,
        pub query_tokens: usize,
        pub context_tokens: usize,
        pub weight: u64,
        pub observed_median_us: f64,
        pub observed_mean_us: f64,
    }

    /// Top-level `[workload]` header inside `workload.toml`.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WorkloadHeader {
        pub source_trace_sha256: String,
        pub total_steps: u64,
        pub total_observed_us: u64,
        pub fidelity_available: bool,
        pub fidelity_relative_error: f64,
        pub fidelity_wape: f64,
        pub fidelity_threshold: f64,
        pub fidelity_passed: bool,
    }

    /// Complete serializable `workload.toml` document pricing real traffic in weighted GPU seconds.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WorkloadSpec {
        pub workload: WorkloadHeader,
        pub buckets: Vec<WorkloadBucket>,
    }
    impl WorkloadSpec {
        /// Total weighted step count across all buckets.
        pub fn total_weight(&self) -> u64;
        /// Maximum single-sequence context length required across all buckets.
        pub fn max_context_tokens(&self) -> usize;
        /// Maximum sequence batch size across all buckets.
        pub fn max_batch_seqs(&self) -> usize;
        /// Synthesizes a compact representative default workload directly from model bounds when no
        /// online serving trace has been captured yet.
        pub fn default_synthetic(program: &str, max_batch_seqs: usize, max_batch_tokens: usize, max_context_tokens: usize) -> Self;
    }

    /// Configuration controlling trace-to-workload bucketing granularity and fidelity threshold.
    // traits: Clone, Debug, Default, PartialEq, Send, Sync
    pub struct WorkloadSynthConfig {
        pub max_fidelity_rel_error: f64,
        pub seq_bins: Vec<usize>,
        pub query_bins: Vec<usize>,
        pub context_bins: Vec<usize>,
    }

    /// Final disposition of a benchmarked candidate after screening, `confirm`, and `guard`.
    // traits: Clone, Copy, Debug, Display, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum CandidateStatus {
        Accepted,
        RejectedCorrectness,
        RejectedNoGain,
        RejectedOnConfirm,
        RejectedGuard,
    }
    impl CandidateStatus {
        /// Canonical snake_case status label matching the JSON wire representation.
        pub const fn as_str(self) -> &'static str;
    }

    /// Default maximum allowed relative total-time error (`5%`) for `workload.toml` fidelity checks.
    pub const DEFAULT_MAX_FIDELITY_REL_ERROR: f64 = 0.050000000000000003f64;

    /// Summarizes attributed kernel timing records from a single continuous segment.
    pub fn analyze_profile(events: &[ProfileKernelEvent]) -> ProfileSummary;

    /// Summarizes multiple independent CUPTI trace segments (for example, one per benchmark bucket)
    /// without counting idle wall-clock gaps *between* separate segments as intra-step GPU bubbles.
    pub fn analyze_profile_segments(segments: &[&[ProfileKernelEvent]]) -> ProfileSummary;

    /// Serializes a [`WorkloadSpec`] to deterministic TOML text.
    pub fn format_workload_toml(spec: &WorkloadSpec) -> Result<String, Diagnostic>;

    /// Computes the deterministic median (p50) of a non-empty `f64` slice.
    pub fn median_f64(values: &[f64]) -> f64;

    /// Parses a `workload.toml` string strictly.
    pub fn parse_workload_toml(raw: &str, subject: &str) -> Result<WorkloadSpec, Diagnostic>;

    /// Reads back all [`StepTraceRow`] records written to a JSONL step-trace file.
    pub fn read_step_trace(path: &Path) -> Result<Vec<StepTraceRow>, Diagnostic>;

    /// Runs the in-situ benchmark protocol for op-level `candidates` over `side`.
    pub fn run_bench_suite<S: BenchSide>(side: &mut S, workload: &WorkloadSpec, candidates: &[(String, OpCandidate)], config: &BenchConfig) -> Result<(BenchSuiteReport, VerifiedStepGraph), Diagnostic>;

    /// Runs the full in-situ benchmark protocol over `side`, evaluating optional whole-graph
    /// candidates (such as compiled `OptRecipe` graphs) against `side.base_graph()` before screening
    /// and composing any op-level `candidates` on top of the confirmed graph.
    pub fn run_bench_suite_with_graphs<S: BenchSide>(side: &mut S, workload: &WorkloadSpec, whole_graph_candidates: &[(String, VerifiedStepGraph)], candidates: &[(String, OpCandidate)], config: &BenchConfig) -> Result<(BenchSuiteReport, VerifiedStepGraph), Diagnostic>;

    /// Exact DP solver finding the **minimum number of contiguous `when` intervals** covering
    /// `1..=var_max` whose total weighted cost stays within `noise_budget_us` of the unconstrained
    /// pointwise optimum.
    pub fn solve_minimal_when_intervals(var: &str, var_max: u64, sample_points: &[u64], candidate_costs: &BTreeMap<String, Vec<f64>>, noise_budget_us: f64) -> (Vec<SolvedWhenInterval>, Vec<ShapeGapWarning>);

    /// Synthesizes a weighted [`WorkloadSpec`] from recorded [`StepTraceRow`] observations and
    /// computes its `fidelity` self-check directly from the trace's observed `step_us`.
    pub fn synthesize_workload(rows: &[StepTraceRow], source_trace_bytes: Option<&[u8]>, config: &WorkloadSynthConfig) -> Result<WorkloadSpec, Diagnostic>;

    /// Computes weighted total GPU seconds (`sum_i weight_i * p50_us_i / 1e6`).
    pub fn weighted_gpu_seconds(buckets: &[WorkloadBucket], meas: &[BucketMeasurement]) -> f64;
}

/// Pure-CPU scheduler trace-replay simulation, randomized property testing, anonymized
/// request-trace recording, calibration tables, and safetensors weight-binding verification helpers.
pub mod sim {
    /// Sink receiving anonymized request lifecycle events for offline deterministic policy replay.
    pub trait RequestTraceSink: Send {
        /// Records one anonymized request event (zero raw prompt text).
        fn record_request(&mut self, event: &AnonymizedRequestEvent) -> Result<(), Diagnostic>;
        /// Flushes and finalizes the underlying trace file (idempotent).
        fn finish(&mut self) -> Result<(), Diagnostic>;
    }

    /// Single anonymized request arrival event recorded for deterministic offline policy replay.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct AnonymizedRequestEvent {
        pub request_id: u64,
        pub arrival_us: u64,
        pub tenant_id: String,
        pub prompt_tokens: usize,
        pub output_tokens: usize,
        pub shared_prefix_id: Option<u64>,
        pub shared_prefix_tokens: usize,
        pub turn_end_tokens: Vec<usize>,
        pub abort_after_tokens: Option<usize>,
    }
    impl AnonymizedRequestEvent {
        /// Generates deterministic synthetic token IDs matching `prompt_tokens` and sharing identical
        /// leading tokens across all requests with the same `shared_prefix_id`.
        pub fn synthesize_prompt_tokens(&self, vocab_size: u32) -> Vec<u32>;
    }

    /// Buffered JSONL writer implementing [`RequestTraceSink`] for anonymized request traces.
    // traits: Send, Sync
    pub struct AnonymizedRequestTraceWriter { /* opaque */ }
    impl AnonymizedRequestTraceWriter {
        /// Creates an anonymized request-trace JSONL file at `path`.
        pub fn create(path: impl Into<PathBuf>) -> Result<Self, Diagnostic>;
        /// Creates `request_trace.jsonl` inside `dir`.
        pub fn create_in_dir(dir: &Path) -> Result<Self, Diagnostic>;
        /// Output file path.
        pub fn path(&self) -> &Path;
        /// Total anonymized request rows written.
        pub fn total_rows(&self) -> u64;
        /// Appends one anonymized request event as a JSONL line.
        pub fn record_request(&mut self, event: &AnonymizedRequestEvent) -> Result<(), Diagnostic>;
        /// Flushes buffered lines to disk.
        pub fn flush(&mut self) -> Result<(), Diagnostic>;
        /// Flushes remaining rows, closes the file, and returns total recorded rows.
        pub fn finish(self) -> Result<u64, Diagnostic>;
    }
    impl RequestTraceSink for AnonymizedRequestTraceWriter {}

    /// Single measured bucket row inside a GPU-calibrated [`BenchLatencyTable`].
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BenchLatencyEntry {
        pub program: String,
        pub is_single_token_step: bool,
        pub batch_seqs: usize,
        pub query_tokens: usize,
        pub context_tokens: usize,
        pub p50_us: f64,
    }

    /// GPU-measured step latency lookup table exported by `makos bench` and consumed directly by
    /// offline pure-CPU policy replay simulators (zero theoretical cost formulas).
    // traits: Clone, Debug, Default, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct BenchLatencyTable {
        pub target_sm: String,
        pub profile_name: String,
        pub entries: Vec<BenchLatencyEntry>,
    }
    impl BenchLatencyTable {
        /// Estimates step latency in microseconds for `(is_single_token_step, batch_seqs, query_tokens,
        /// mean_context_tokens)` by distance-weighted inverse interpolation over measured GPU buckets.
        pub fn estimate_step_us(&self, is_single_token_step: bool, batch_seqs: usize, query_tokens: usize, mean_context_tokens: usize) -> f64;
        /// Parses a [`BenchLatencyTable`] from JSON text.
        pub fn from_json_str(raw: &str, subject: &str) -> Result<Self, Diagnostic>;
    }

    /// Failure report emitted by [`run_scheduler_property_suite`] with a delta-debugged minimal
    /// counterexample trace.
    // traits: Clone, Debug, Display, Error, Send, Sync
    pub struct PropertyFailure {
        pub seed: u64,
        pub reason: String,
        pub minimal_counterexample: Vec<AnonymizedRequestEvent>,
    }

    /// Configuration for [`run_scheduler_property_suite`].
    // traits: Clone, Debug, Send, Sync
    pub struct PropertySuiteConfig {
        pub specs: Vec<StateSpec>,
        pub seeds: RangeInclusive<u64>,
        pub events_per_seed: usize,
        pub paged_pool_pages: u32,
        pub per_seq_slots: u32,
        pub max_context_tokens: usize,
        pub max_steps: u64,
        pub max_wait_steps_limit: Option<u64>,
    }
    impl PropertySuiteConfig {
        /// Tight hybrid `Paged + PerSeq` stress configuration (`12` pages, `4` per-sequence slots,
        /// `20` seeds × `16` events) exercising eviction, backpressure, multi-tenant contention,
        /// `History::Boundary` checkpoints, and mid-flight client aborts.
        pub fn default_tight_hybrid() -> Self;
    }

    /// Summary emitted by [`run_scheduler_property_suite`] when every seed passes all invariants.
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct PropertySuiteReport {
        pub seeds_passed: usize,
        pub total_completed: usize,
        pub total_rejected: usize,
        pub total_aborted: usize,
        pub worst_wait_steps: u64,
    }

    /// Zero-`mmap` HuggingFace `.safetensors` directory / single-file loader using lock-free POSIX
    /// `pread` (`FileExt::read_exact_at`) across shard file descriptors.
    // traits: Send, Sync
    pub struct SafetensorsDir { /* opaque */ }
    impl SafetensorsDir {
        /// Opens a single `.safetensors` file or a directory containing `model.safetensors`,
        /// `model.safetensors.index.json`, or sorted `*.safetensors` shard files.
        pub fn open(path: impl AsRef<Path>) -> Result<Self, Diagnostic>;
        /// Lists all tensor names discovered across shards in deterministic sorted order.
        pub fn tensor_names(&self) -> Vec<&str>;
        /// Cumulative bytes read from disk via `pread`.
        pub fn bytes_read_from_disk(&self) -> u64;
    }

    /// Synchronous deterministic driver pairing a [`Scheduler`] with its single-writer [`RequestLedger`].
    // traits: Send, Sync
    pub struct SchedulerDriver<S: Scheduler> { /* opaque */ }
    impl<S: Scheduler> SchedulerDriver<S> {
        /// Creates a new synchronous driver wrapping `scheduler`.
        pub fn new(scheduler: S) -> Self;
        /// Advertised engine capabilities.
        pub fn capabilities(&self) -> Capabilities;
        /// Submits a request, registers it in the ledger, and returns its shared [`AbortFlag`].
        pub fn submit(&mut self, req: QueuedRequest) -> Result<AbortFlag, LedgerError>;
        /// Executes one logical step and returns the coalesced [`StepOutputs`].
        pub fn step(&mut self) -> Option<StepOutputs>;
        /// Forces a fatal settlement of all live ledger requests plus any `extra_ids` drained
        /// from an intake channel after closing submission.
        pub fn force_fatal(&mut self, err: FatalEngineError, extra_ids: &[RequestId]) -> StepOutputs;
        /// Settles additional in-transit `extra_ids` using the already-recorded fatal error.
        pub fn settle_additional_fatal(&mut self, extra_ids: &[RequestId]) -> Option<StepOutputs>;
        /// Returns the fatal error if the engine terminated abnormally.
        pub fn fatal_error(&self) -> Option<&FatalEngineError>;
        /// Number of currently live (non-terminal) requests in the ledger.
        pub fn live_requests(&self) -> usize;
        /// Borrows the underlying scheduler.
        pub fn scheduler(&self) -> &S;
    }

    /// Handle to a dedicated background scheduler thread spawned by [`spawn_scheduler`].
    // traits: Send
    pub struct SchedulerHandle { /* opaque */ }
    impl SchedulerHandle {
        /// Engine capabilities captured at startup.
        pub fn capabilities(&self) -> &Capabilities;
        /// Returns a cloneable `Send + Sync` [`SubmitHandle`] so producer threads can submit
        /// requests and wake the scheduler concurrently while another thread calls [`Self::recv_step`].
        pub fn submitter(&self) -> SubmitHandle;
        /// Submits a request over the unbounded intake channel and returns its shared [`AbortFlag`].
        pub fn submit(&self, req: QueuedRequest) -> Result<AbortFlag, FatalEngineError>;
        /// Explicitly wakes the background scheduler thread (for example, right after flipping an
        /// [`AbortFlag`] or completing an external asynchronous hydration transfer).
        pub fn wake(&self);
        /// Blocks until the next batched [`StepOutputs`] arrives or the scheduler exits.
        pub fn recv_step(&self) -> Option<StepOutputs>;
        /// Non-blocking poll for the next [`StepOutputs`].
        pub fn try_recv_step(&self) -> Option<StepOutputs>;
        /// Requests shutdown and joins the scheduler thread.
        pub fn shutdown(self);
    }

    /// Pure-CPU [`ExecutionBackend`] backed by real [`makos_pool::Pool`], real HostDram `VeriCache`
    /// (`1 page = 1 frame`), calibrated [`BenchLatencyTable`] interpolation, and [`VeriCacheCurve`]
    /// transfer timing.
    // traits: Send, Sync
    pub struct SimBackend { /* opaque */ }

    /// Configuration for [`SimScheduler`].
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct SimConfig {
        pub capabilities: Capabilities,
        pub max_active_batch: usize,
        pub max_queue_depth: usize,
        pub vocab_size: u32,
        pub stop_token: Option<u32>,
        pub fail_at_step: Option<u64>,
    }

    /// Complete deterministic replay metrics emitted by [`run_trace_replay`].
    // traits: Clone, Debug, Default, PartialEq, Send, Sync
    pub struct SimReport {
        pub completed: usize,
        pub rejected: usize,
        pub aborted: usize,
        pub steps_executed: u64,
        pub total_sim_us: f64,
        pub total_generated_tokens: usize,
        pub throughput_tok_per_s: f64,
        pub ttft_p50_us: f64,
        pub ttft_p99_us: f64,
        pub tpot_p50_us: f64,
        pub tpot_p99_us: f64,
        pub max_wait_steps: u64,
        pub dram_hit_pages: usize,
        pub published_pages: usize,
        pub evicted_pages: usize,
        pub busy_retries: usize,
        pub leaked_pages: u32,
        pub leaked_slots: u32,
    }

    /// Pure-CPU trace-replay simulator configuration consuming GPU-calibrated [`BenchLatencyTable`]
    /// and [`VeriCacheCurve`] measurements.
    // traits: Clone, Debug, Send, Sync
    pub struct SimRunConfig {
        pub specs: Vec<StateSpec>,
        pub paged_pool_pages: u32,
        pub per_seq_slots: u32,
        pub max_context_tokens: usize,
        pub max_batch_tokens: usize,
        pub max_batch_seqs: usize,
        pub max_steps: u64,
        pub graph_buckets: Vec<usize>,
        pub latency_table: BenchLatencyTable,
        pub cache_curve: VeriCacheCurve,
        pub cache_tenant_id: Option<String>,
        pub abort_after_tokens: BTreeMap<usize, usize>,
        pub scheduled_params_toml: BTreeMap<u64, String>,
    }
    impl SimRunConfig {
        /// Creates a simulation configuration with sensible batching defaults.
        pub fn new(specs: Vec<StateSpec>, paged_pool_pages: u32, per_seq_slots: u32, max_context_tokens: usize, latency_table: BenchLatencyTable, cache_curve: VeriCacheCurve) -> Self;
    }

    /// Pure-CPU deterministic scheduler emitting reproducible token sequences without a GPU.
    // traits: Send, Sync
    pub struct SimScheduler { /* opaque */ }
    impl SimScheduler {
        /// Creates a new deterministic [`SimScheduler`].
        pub fn new(config: SimConfig) -> Self;
        /// Number of currently active requests (useful for zero-leak assertions after aborts).
        pub fn active_count(&self) -> usize;
    }

    /// Measured `VeriCache` tier transfer latency and bandwidth curves used by offline policy
    /// simulation and `fetch-vs-recompute` gating.
    // traits: Clone, Debug, Default, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct VeriCacheCurve {
        pub real_page_bytes: usize,
        pub dram_fetch_fixed_us: f64,
        pub dram_fetch_gbps: f64,
        pub dram_publish_fixed_us: f64,
        pub dram_publish_gbps: f64,
        pub nvme_fetch_fixed_us: f64,
        pub nvme_fetch_gbps: f64,
    }
    impl VeriCacheCurve {
        /// Estimates microseconds to hydrate `pages` from Host DRAM into GPU VRAM.
        pub fn estimate_dram_fetch_us(&self, pages: usize) -> f64;
        /// Estimates microseconds to publish/demote `pages` from GPU VRAM to Host DRAM.
        pub fn estimate_dram_publish_us(&self, pages: usize) -> f64;
        /// Estimates microseconds to hydrate `pages` from Local NVMe into GPU VRAM.
        pub fn estimate_nvme_fetch_us(&self, pages: usize) -> f64;
    }

    /// Formats anonymized request events as deterministic newline-delimited JSON.
    pub fn format_request_trace_jsonl(events: &[AnonymizedRequestEvent]) -> Result<String, Diagnostic>;

    /// Deterministically generates a randomized stress trace with shared prefixes, multi-tenant
    /// arrivals, `History::Boundary` turn points, and mid-flight aborts.
    pub fn generate_stress_trace(seed: u64, count: usize) -> Vec<AnonymizedRequestEvent>;

    /// Parses newline-delimited JSON ([`AnonymizedRequestEvent`] per non-empty line).
    pub fn parse_request_trace_jsonl(raw: &str, subject: &str) -> Result<Vec<AnonymizedRequestEvent>, Diagnostic>;

    /// Resolves a recursive [`WeightBind`] against `tensors` and `ranks` into validated metadata
    /// and exact contiguous byte copy segments, checking expected `dtype` and `expected_bytes`.
    pub fn resolve_weight_bind(buffer_name: &str, bind: &WeightBind, expected_dtype: DType, expected_bytes: u64, tensors: &dyn HostTensors, ranks: &RankAssignment) -> Result<ResolvedWeightPlan, Diagnostic>;

    /// Runs the seeded randomized property suite over `make_factory`, verifying zero deadlocks,
    /// zero page/slot leaks, bounded starvation (when configured), and bit-exact determinism,
    /// with automatic minimal counterexample shrinking on any failure.
    pub fn run_scheduler_property_suite<F, M>(make_factory: M, cfg: &PropertySuiteConfig) -> Result<PropertySuiteReport, PropertyFailure> where F: SchedulerFactory, M: Fn() -> Result<F, Diagnostic>;

    /// Replays `events` through any generic [`SchedulerFactory`] over [`SimBackend`] and standard
    /// [`SchedulerDriver`], returning deterministic latency, throughput, cache-hit, and leak metrics.
    pub fn run_trace_replay<F: SchedulerFactory>(factory: F, events: &[AnonymizedRequestEvent], cfg: &SimRunConfig) -> Result<SimReport, Diagnostic>;

    /// Deterministic delta-debugging shrinker isolating a minimal failing trace subset.
    pub fn shrink_counterexample<F, M>(make_factory: &M, events: &[AnonymizedRequestEvent], cfg: &PropertySuiteConfig) -> Vec<AnonymizedRequestEvent> where F: SchedulerFactory, M: Fn() -> Result<F, Diagnostic>;
}

/// GPU end-to-end runners, scheduler harness, and VeriCache cascade helpers (`feature = "gpu"`).
#[cfg(feature = "gpu")]
pub mod gpu {
    /// Metadata entry written alongside each dumped intermediate call tensor.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct CallTensorDump {
        pub call_index: usize,
        pub op: String,
        pub buffer: String,
        pub dtype: String,
        pub num_elements: usize,
        pub file_name: String,
    }

    /// Live GPU [`ExecutionBackend`] backed by an owned `CacheSession` and `GpuModelRunner`.
    // traits: Send
    pub struct GpuBackend<'s, 'b> { /* opaque */ }

    /// Live GPU implementation of [`BenchSide`] over [`GpuModelRunner`], switching graphs in-place
    /// via `swap_graph` (zero weight disk reads), preparing independent physical KV prefixes per
    /// sequence, flushing 8x L2 before every timed iteration, and capturing runtime CUPTI timestamps.
    // traits: Send
    pub struct GpuBenchSide<'r, 'b> { /* opaque */ }
    impl<'r, 'b> GpuBenchSide<'r, 'b> {
        /// Wraps an initialized [`GpuModelRunner`] for in-situ benchmarking.
        pub fn new(runner: &'r mut GpuModelRunner<'b>, base_graph: VerifiedStepGraph, target_sm: String, profile_name: String, warmup: usize, samples: usize) -> Self;
        /// Bytes flushed during the most recent 8x L2 flush call.
        pub const fn last_l2_flush_bytes(&self) -> usize;
        /// Timestamp source reported by the most recent CUPTI capture (`hw_event_system`,
        /// `activity_software`, or `none`).
        pub fn cupti_source(&self) -> &str;
    }
    impl BenchSide for GpuBenchSide<'_, '_> {}

    /// Thin offline verification adapter implementing [`LogitsRunner`] over a borrowed
    /// [`GpuModelRunner`], keeping `makos-runtime` strictly free of `makos-verify` dependencies.
    // traits: Send
    pub struct GpuLogitsRunner<'r, 'b> { /* opaque */ }
    impl<'r, 'b> GpuLogitsRunner<'r, 'b> {
        /// Wraps `runner` for `e2e-logits` recording, evaluation, or batch-invariance replay.
        pub fn new(runner: &'r mut GpuModelRunner<'b>) -> Self;
    }
    impl LogitsRunner for GpuLogitsRunner<'_, '_> {}

    /// Model-agnostic GPU execution runtime owning the loaded CUDA [`Engine`], pure-CPU [`Pool`],
    /// indexed [`StateRuntimeLayout`], and hot-path handle caches.
    // traits: Send
    pub struct GpuModelRunner<'a> { /* opaque */ }
    impl<'a> GpuModelRunner<'a> {
        /// Loads `verified_override` (or the model package's default reference graph) onto CUDA
        /// device `bundle.device_ordinal`, projects buffer/state roles purely from `StepGraph`,
        /// allocates permanent VMM state pools, and streams bound weights via `SafetensorsDir`.
        pub fn load(bundle: &'a ModelRuntimeBundle, verified_override: Option<VerifiedStepGraph>, eager_mode: bool) -> Result<Self, Diagnostic>;
        /// Borrows the runtime bundle configuration.
        pub fn bundle(&self) -> &'a ModelRuntimeBundle;
        /// Borrows the underlying CUDA [`Engine`].
        pub fn cuda_engine(&self) -> &Engine;
        /// Mutably borrows the underlying CUDA [`Engine`].
        pub fn cuda_engine_mut(&mut self) -> &mut Engine;
        /// Borrows the pure-CPU [`Pool`] backing this runner.
        pub fn pool(&self) -> &Pool;
        /// Borrows the pre-indexed [`StateRuntimeLayout`].
        pub fn state_layout(&self) -> &StateRuntimeLayout;
        /// Canonical SHA-256 digest of the active `StepGraph` JSON manifest.
        pub fn manifest_sha256(&self) -> &str;
        /// Name of the `Step` program dispatched on the most recent execution call.
        pub fn last_program_name(&self) -> &str;
        /// Returns `true` when at least one `Step` program in the active graph writes an
        /// `OutputRole::SampledTokens` (`u32`/`i32`) buffer, enabling compact 4-byte-per-sequence
        /// greedy token readback instead of full logits D2H copies on those programs.
        pub fn supports_in_graph_sampled_tokens(&self) -> bool;
        /// Runs a single prompt through chunked prompt ingestion + autoregressive generation
        /// (without persistent `VeriCache`), returning the generated tokens and step-0 raw logits.
        pub fn run_single_turn(&mut self, prompt: &[u32], max_output_tokens: usize, sampling: &SamplingParams) -> Result<RunTurnOutput, Diagnostic>;
        /// Ingests `prompt[start_pos..]` in chunks up to `bundle.max_batch_tokens`, returning the
        /// logits produced for the final prompt token.
        pub fn ingest_prompt_chunks(&mut self, lease: &mut Lease, prompt: &[u32], start_pos: usize) -> Result<Vec<f32>, Diagnostic>;
        /// Builds a single-sequence [`StepBatch`] for `chunk` starting at `start_pos`.
        pub fn build_single_prompt_batch(&self, lease: &Lease, chunk: &[u32], start_pos: usize) -> StepBatch;
        /// Builds a multi-sequence [`StepBatch`] packing `(chunk, start_pos)` slices across `leases`.
        pub fn build_multi_prompt_batch(&self, leases: &[&Lease], chunks: &[(&[u32], usize)]) -> StepBatch;
        /// Builds a single-token-per-sequence [`StepBatch`] for autoregressive step execution.
        pub fn build_single_token_batch(&self, leases: &[&Lease], tokens: &[u32], positions: &[u32]) -> StepBatch;
        /// Executes `batch` using cached flat handles and reusable host scratch buffers, returning
        /// per-sequence logits slices borrowed directly from the internal scratch buffer (zero
        /// per-step heap allocations for logits on steady-state generation).
        pub fn exec_batch_logits_slices(&mut self, batch: &StepBatch) -> Result<Vec<&[f32]>, Diagnostic>;
        /// Executes `batch` and reads compact `u32` token IDs from `OutputRole::SampledTokens`
        /// without transferring full vocabulary logits over PCIe.
        pub fn exec_batch_sampled_tokens(&mut self, batch: &StepBatch) -> Result<Vec<u32>, Diagnostic>;
        /// Executes `batch` once and returns greedy argmax token IDs for every sequence, reading
        /// compact `OutputRole::SampledTokens` whenever the dispatched `Step` program writes it and
        /// falling back seamlessly to `OutputRole::Logits` argmax on heterogeneous programs that only
        /// write logits (for example, chunked prompt ingestion).
        pub fn exec_batch_greedy_tokens(&mut self, batch: &StepBatch) -> Result<Vec<u32>, Diagnostic>;
        /// Executes `batch` with optional single-token CUDA Graph shape bucketing and returns greedy
        /// token IDs truncated to real sequences (using in-graph `OutputRole::SampledTokens` when
        /// written by the dispatched `Step` program, otherwise falling back to logits argmax).
        pub fn exec_batch_greedy_tokens_bucketed(&mut self, batch: &StepBatch, pad_lease: Option<&Lease>, bucketing: &ShapeBucketingConfig) -> Result<Vec<u32>, Diagnostic>;
        /// Executes `batch` with optional single-token CUDA Graph shape bucketing and reads compact
        /// `OutputRole::SampledTokens` outputs truncated to real sequences.
        pub fn exec_batch_sampled_tokens_bucketed(&mut self, batch: &StepBatch, pad_lease: Option<&Lease>, bucketing: &ShapeBucketingConfig) -> Result<Vec<u32>, Diagnostic>;
        /// Executes `batch` with optional single-token CUDA Graph shape bucketing.
        pub fn exec_batch_logits_slices_bucketed(&mut self, batch: &StepBatch, pad_lease: Option<&Lease>, bucketing: &ShapeBucketingConfig) -> Result<Vec<&[f32]>, Diagnostic>;
        /// Executes `batch` and returns owned `Vec<f32>` logits rows for each sequence.
        pub fn exec_batch_logits(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, Diagnostic>;
        /// Reads the active logits output buffer for an already-executed `batch` and variable map.
        pub fn read_logits_for_batch(&mut self, batch: &StepBatch, vars: &BTreeMap<String, u64>) -> Result<Vec<Vec<f32>>, Diagnostic>;
        /// Computes the largest contiguous window `start..end` of `required_lens` that fits in the
        /// currently free GPU state pool pages/slots and `desired_bs`.
        pub fn plan_window_end(&self, cache: &VeriCache, start: usize, required_lens: &[usize], desired_bs: usize) -> Result<usize, Diagnostic>;
        /// Ingests `prompts` into `leases` from position 0, greedily packing consecutive prompts
        /// whose combined token length fits in `max_batch_tokens` into multi-sequence prompt steps
        /// when `batch_size > 1`, while keeping `batch_size <= 1` strictly single-sequence.
        pub fn prefill_window_packed(&mut self, leases: &mut [Lease], prompts: &[&[u32]], batch_size: usize) -> Result<Vec<Vec<f32>>, Diagnostic>;
    }
    impl GpuModelRunner<'_> {
        /// Executes a sequence of multi-turn prompts backed directly by a resident multi-arena
        /// `VeriCache` session (`PAGED_ARENA` + `PER_SEQ_ARENA`, GPU HBM -> Host DRAM -> Local NVMe).
        pub fn run_multi_turn_with_vericache(&mut self, turns: &[Vec<u32>], max_output_tokens: usize, sampling: &SamplingParams, vc_cfg: &VeriCacheRunConfig) -> Result<MultiTurnVeriCacheReport, Diagnostic>;
    }

    /// Configuration for [`spawn_gpu_scheduler`] and [`spawn_gpu_scheduler_with`].
    // traits: Clone, Debug, Default, Send, Sync
    pub struct GpuSchedulerConfig {
        pub max_queue_depth: usize,
        pub eager_mode: bool,
        pub supports_sampling: bool,
        pub vericache_dram_frames: u32,
        pub vericache_per_seq_dram_frames: Option<u32>,
        pub vericache_nvme_dir: Option<PathBuf>,
        pub vericache_nvme_frames: u32,
        pub vericache_per_seq_nvme_frames: Option<u32>,
        pub vericache_tenant_id: String,
        pub policy_params_path: Option<PathBuf>,
        pub single_token_batch_buckets: Vec<usize>,
    }

    /// GPU implementation of [`SpanDiffRunner`] ensuring graphs A and B are never loaded
    /// simultaneously (`Engine::swap_graph` reuses 100% of resident weights with 0 disk reads).
    // traits: Send
    pub struct GpuSpanDiffRunner<'a> { /* opaque */ }
    impl<'a> GpuSpanDiffRunner<'a> {
        /// Initializes a differential replay session on `bundle` comparing `graph_a` vs `graph_b`
        /// on a concrete target step:
        /// - When `step_index == 0`: replays the prompt step (`prompt_tokens`) from zeroed state;
        /// - When `step_index > 0`: runs `prompt_tokens` + `output_prefix[..step_index - 1]` on
        /// reference graph A first, snapshots the exact pre-step state, and diffs the single-token
        /// step feeding `output_prefix[step_index - 1]`!
        pub fn new(bundle: &'a ModelRuntimeBundle, graph_a: VerifiedStepGraph, graph_b: VerifiedStepGraph, prompt_tokens: &[u32], output_prefix: &[u32]) -> Result<Self, Diagnostic>;
        /// Returns the program name dispatched by `ModelPackage::plan_step` for the target step.
        pub fn dispatched_program(&self) -> &str;
        /// Returns verified zero-weight-copy `swap_graph` statistics after differential replay.
        pub fn load_stats(&self) -> &SpanDiffLoadStats;
    }
    impl SpanDiffRunner for GpuSpanDiffRunner<'_> {}

    /// Aggregate report returned by [`GpuModelRunner::run_multi_turn_with_vericache`].
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct MultiTurnVeriCacheReport {
        pub frame_size_bytes: usize,
        pub dram_frames: u32,
        pub nvme_frames: u32,
        pub total_dram_hits: usize,
        pub total_nvme_hits: usize,
        pub total_published_chunks: usize,
        pub turns: Vec<RunTurnOutput>,
    }

    /// Output of one turn executed via [`GpuModelRunner::run_single_turn`] or
    /// [`GpuModelRunner::run_multi_turn_with_vericache`].
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct RunTurnOutput {
        pub turn_index: usize,
        pub prompt_len: usize,
        pub hydrated_tokens: usize,
        pub dram_hit_pages: usize,
        pub nvme_hit_pages: usize,
        pub published_pages: usize,
        pub output_tokens: Vec<u32>,
        pub first_step_top5_ids: Vec<u32>,
        pub first_step_top5_logprobs: Vec<f32>,
        pub first_step_logits: Vec<f32>,
    }

    /// Optional CUDA Graph shape bucketing configuration for pure single-token autoregressive steps.
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct ShapeBucketingConfig {
        pub single_token_batch_buckets: Vec<usize>,
    }
    impl ShapeBucketingConfig {
        /// Selects the smallest configured bucket `B` satisfying `actual_seqs <= B <= max_batch_seqs`.
        pub fn select_bucket(&self, actual_seqs: usize, max_batch_seqs: usize) -> Option<usize>;
    }

    /// Load-over resource reuse invariants verified during A→B swap.
    // traits: Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct SpanDiffLoadStats {
        pub disk_bytes_after_load_a: u64,
        pub disk_bytes_read_during_swap: u64,
        pub weight_ptrs_preserved: bool,
        pub state_ptrs_preserved: bool,
    }

    /// Configuration for optional `VeriCache` Host DRAM + Local NVMe prefix caching during `run`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct VeriCacheRunConfig {
        pub dram_frames: u32,
        pub per_seq_dram_frames: Option<u32>,
        pub nvme_dir: Option<PathBuf>,
        pub nvme_frames: u32,
        pub per_seq_nvme_frames: Option<u32>,
        pub tenant_id: String,
        pub evict_gpu_between_turns: bool,
    }

    /// Outcome of one non-blocking [`step_reclaim_capacity`] pass on a single `(arena, tier)`.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Send, Sync
    pub enum ReclaimStepOutcome {
        Satisfied,
        InProgress,
        Stalled,
    }

    /// Single-line stdout marker prefix used by `sandbox-worker` to report structured JSON outcomes
    /// unambiguously even when third-party drivers print banners.
    pub const SANDBOX_OUTCOME_PREFIX: &str = "MAKOS_SANDBOX_OUTCOME:";

    /// Runs a prompt eagerly call-by-call on `runner`, dumping requested intermediate output/workspace
    /// tensors (converted to little-endian `f32` `.bin` files + `manifest.json`) alongside final
    /// logits.
    pub fn dump_prompt_call_tensors(runner: &mut GpuModelRunner<'_>, prompt: &[u32], dump_dir: &Path, call_indices: &[usize]) -> Result<(Vec<f32>, Vec<CallTensorDump>), Diagnostic>;

    /// Cascades all cold GPU VRAM blocks across both [`PAGED_ARENA`] and [`PER_SEQ_ARENA`] to
    /// Host DRAM / Local NVMe and delegates to [`CacheSession::wipe_vmm_when_gpu_empty`] to
    /// enforce the mandatory all-empty safety interlock and zero the requested VMM pages/slots.
    pub fn evict_all_cold_pages_and_wipe_vmm<E, T, L, I>(session: &mut CacheSession<E, T, L, I>, wipe_pages: &[u32], wipe_slots: &[u32]) -> Result<usize, Diagnostic> where E: EvictionPolicy, T: TieringPolicy, L: PeerLocator, I: InboundPeerPolicy;

    /// Reclaims or demotes unpinned cold GPU blocks on [`PAGED_ARENA`] and [`PER_SEQ_ARENA`]
    /// until at least `needed_pages` / `needed_slots` are free, or no reclaimable blocks remain.
    pub fn prepare_gpu_capacity<E, T, L, I>(session: &mut CacheSession<E, T, L, I>, needed_pages: usize, needed_slots: usize) -> Result<(), Diagnostic> where E: EvictionPolicy, T: TieringPolicy, L: PeerLocator, I: InboundPeerPolicy;

    /// Spawns `worker_exe` (or `std::env::current_exe()` when `None`) in `sandbox-worker` mode to
    /// screen `candidate_path` against `base_graph` without loading full model weights.
    pub fn run_candidate_sandbox_subprocess(base_graph: &StepGraph, candidate_path: &Path, artifact_roots: &[PathBuf], device_ordinal: i32, timeout_secs: u64, worker_exe: Option<&Path>) -> Result<SandboxReport, Diagnostic>;

    /// Executes isolated single-op candidate screening inside the current (child) process using
    /// [`EmptyTensors`] (zero model-weight loading), testing boundary shapes and floating-point
    /// finiteness.
    pub fn run_isolated_op_sandbox_in_process(base: &StepGraph, candidate: &OpCandidate, serving: Option<&ServingBindings>, artifact_roots: &[PathBuf], device_ordinal: i32) -> SandboxOutcome;

    /// Runs an arbitrary worker executable inside a timeout-guarded subprocess and classifies its
    /// termination into [`SandboxOutcome`].
    pub fn run_sandbox_subprocess(exe_path: &Path, args: &[String], mode: &str, target_op: Option<String>, timeout_secs: u64) -> Result<SandboxReport, Diagnostic>;

    /// Millisecond-precision variant of [`run_sandbox_subprocess`] (useful for deterministic fast
    /// timeout tests).
    pub fn run_sandbox_subprocess_ms(exe_path: &Path, args: &[String], mode: &str, target_op: Option<String>, timeout_ms: u64) -> Result<SandboxReport, Diagnostic>;

    /// Spawns a dedicated GPU scheduler thread using the default [`BaselineSchedulerFactory`]
    /// (configured from `bundle` and `config`, with optional step-boundary `params.toml` hot reload).
    pub fn spawn_gpu_scheduler(bundle: ModelRuntimeBundle, verified_override: Option<VerifiedStepGraph>, config: GpuSchedulerConfig, trace_sink: Option<Box<dyn StepTraceSink>>) -> Result<SchedulerHandle, Diagnostic>;

    /// Spawns a dedicated GPU scheduler thread driving an arbitrary generic [`SchedulerFactory`]
    /// over [`GpuBackend`], with optional step-boundary `params.toml` hot reload and trace sinks.
    pub fn spawn_gpu_scheduler_with<F: SchedulerFactory>(bundle: ModelRuntimeBundle, verified_override: Option<VerifiedStepGraph>, config: GpuSchedulerConfig, factory: F, trace_sink: Option<Box<dyn StepTraceSink>>, request_trace_sink: Option<Box<dyn RequestTraceSink>>) -> Result<SchedulerHandle, Diagnostic>;
}

/// Whitebox CUDA engine and VMM inspection primitives for low-level reference-model GPU tests
/// (`feature = "gpu"`).
#[cfg(feature = "gpu")]
pub mod whitebox {
    /// Resolved flat buffer handle valid for the active [`CompiledGraph`].
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Send, Sync
    pub struct BufferHandle { /* opaque */ }

    /// Owned RAII multi-arena `VeriCache` session bound directly over [`StatePools`]'s permanent
    /// VMM paged (`PAGED_ARENA`) and per-sequence (`PER_SEQ_ARENA`) pools.
    // traits: Send
    pub struct CacheSession<E: EvictionPolicy = LruEviction, T: TieringPolicy = CascadeTiering, L: PeerLocator = ProbeAllPeers, I: InboundPeerPolicy = DefaultInboundPolicy> { /* opaque */ }
    impl CacheSession<LruEviction, CascadeTiering, ProbeAllPeers, DefaultInboundPolicy> {
        /// Opens a multi-arena `VeriCache` session over `state_pools` using default LRU eviction,
        /// cascading tiering, full-peer probing, and default inbound admission policies.
        pub fn open(state_pools: Arc<StatePools>, cfg: CacheSessionConfig) -> Result<Self, CudaError>;
    }
    impl<E, T, L, I> CacheSession<E, T, L, I> where E: EvictionPolicy, T: TieringPolicy, L: PeerLocator, I: InboundPeerPolicy {
        /// Opens a multi-arena `VeriCache` session over `state_pools` with caller-supplied eviction,
        /// tiering, peer-locator, and inbound admission policies.
        pub fn open_managed(state_pools: Arc<StatePools>, cfg: CacheSessionConfig, eviction: E, tiering: T, peers: L, inbound: I) -> Result<Self, CudaError>;
        /// Gracefully drains pending `VeriCache` transfers, shuts down the session, and releases the
        /// exclusive session lock on [`StatePools`].
        pub fn shutdown(self) -> Result<(), CudaError>;
        /// Shared pass-through reference to the underlying [`VeriCache`] for `makos_pool::Pool` queries.
        pub fn cache(&self) -> &VeriCache;
        /// Mutable pass-through reference to the underlying [`VeriCache`] for `makos_pool::Pool`
        /// operations (keeps policy event state coherent via [`ManagedCache::core_mut`]).
        pub fn cache_mut(&mut self) -> &mut VeriCache;
        /// Shared reference to the policy-managed [`ManagedCache`] wrapper.
        pub fn managed(&self) -> &ManagedCache<E, T, L, I>;
        /// Mutable reference to the policy-managed [`ManagedCache`] wrapper.
        pub fn managed_mut(&mut self) -> &mut ManagedCache<E, T, L, I>;
        /// Advances `VeriCache` hardware completions, policy demotions, and reclamation.
        pub fn poll(&mut self) -> Result<PollReport, CudaError>;
        /// Attempts a single O(1) non-blocking `ensure_capacity` step for `(arena, tier, needed)`.
        pub fn try_ensure_capacity(&mut self, arena: ArenaId, tier: TierKind, needed: usize) -> Result<CapacityOutcome, CudaError>;
        /// Reclaims up to `max_blocks` retired (unlinked and unpinned) blocks on `(arena, tier)`
        /// in a single non-blocking step.
        pub fn reclaim_retired_blocks(&mut self, arena: ArenaId, tier: TierKind, max_blocks: usize) -> Result<usize, CudaError>;
        /// Frame byte size of `arena`, if configured on this session.
        pub fn arena_frame_size(&self, arena: ArenaId) -> Option<usize>;
        /// Frame byte size of the primary paged arena (or per-seq arena for unpaged models).
        pub fn frame_size(&self) -> usize;
        /// Metadata-only local tier probe for `keys` in `arena` across GPU / DRAM / NVMe.
        pub fn probe_local(&self, arena: ArenaId, keys: &[ObjectKey]) -> Vec<Option<TierKind>>;
        /// Registers an [`crate::Engine`]'s primary compute lane (`lane 0`) with this session without
        /// exposing raw `CUstream` handles outside `makos-cuda`.
        pub fn register_compute_stream(&mut self, compute_stream: ComputeStreamRef<'_>) -> Result<StreamId, CudaError>;
        /// Records a compute-lane completion watermark token on `stream` for read-retirement fencing.
        pub fn record_compute_sync(&mut self, stream: StreamId) -> Result<SyncToken, CudaError>;
        /// Records a compute-stream read watermark on every source [`makos_pool::BlockRef`] pinned
        /// inside `plan` so D2D copy sources remain protected under Observed Reclamation.
        pub fn record_copy_plan_reads(&mut self, plan: &CopyPlan, sync: SyncToken) -> Result<(), CudaError>;
        /// Zeroes specified VMM pages and per-sequence slots on the dedicated transfer stream after
        /// enforcing the mandatory safety interlock that EVERY configured GPU arena is 100% free.
        pub fn wipe_vmm_when_gpu_empty(&mut self, wipe_pages: &[u32], wipe_slots: &[u32]) -> Result<(), CudaError>;
    }

    /// Configuration for opening a [`CacheSession`] backed by a monomorphic multi-arena `VeriCache`
    /// over [`StatePools`]'s permanent fixed-address VMM state pools.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub struct CacheSessionConfig {
        pub dram_frames: u32,
        pub per_seq_dram_frames: Option<u32>,
        pub nvme_dir: Option<PathBuf>,
        pub nvme_frames: u32,
        pub per_seq_nvme_frames: Option<u32>,
        pub version_quota: u64,
    }
    impl CacheSessionConfig {
        /// Default minimal ephemeral session for single-turn, batched, or span-diff execution.
        pub fn ephemeral() -> Self;
        /// Creates a multi-tier session configuration with `dram_frames` Host DRAM frames.
        pub fn new(dram_frames: u32) -> Self;
        /// Sets an explicit Host DRAM frame capacity for `PER_SEQ_ARENA`.
        pub fn with_per_seq_dram_frames(self, frames: u32) -> Self;
        /// Attaches a local NVMe tier (`nvme_frames` frames under `nvme_dir`).
        pub fn with_nvme(self, nvme_dir: impl Into<PathBuf>, nvme_frames: u32) -> Self;
        /// Sets an explicit local NVMe frame capacity for `PER_SEQ_ARENA`.
        pub fn with_per_seq_nvme_frames(self, frames: u32) -> Self;
        /// Overrides the per-session `VeriCache` version quota.
        pub fn with_version_quota(self, version_quota: u64) -> Self;
    }

    /// Opaque borrowed reference to an [`crate::Engine`]'s primary compute stream (`lane 0`) bound
    /// to a specific [`StatePools`] instance, keeping raw `CUstream` handles strictly private.
    // traits: Clone, Copy
    pub struct ComputeStreamRef<'a> { /* opaque */ }

    /// Retained primary CUDA context for one NVIDIA GPU device.
    // traits: Send, Sync
    pub struct CudaContext { /* opaque */ }
    impl CudaContext {
        /// Retains the primary CUDA context for `device_ordinal` and queries hardware capabilities.
        pub fn new(device_ordinal: i32) -> Result<Arc<Self>, CudaError>;
        /// Binds this device's primary context as current on the calling OS thread.
        pub fn bind_current(&self) -> Result<(), CudaError>;
        /// CUDA device ordinal (`0..device_count`).
        pub fn device_ordinal(&self) -> i32;
        /// Human-readable GPU product name.
        pub fn device_name(&self) -> &str;
        /// Compute capability `(major, minor)`.
        pub fn compute_capability(&self) -> (u32, u32);
        /// Exact SM architecture tag for this device (for example, `"sm_120"` or `"sm_90"`).
        pub fn sm_tag(&self) -> String;
        /// Whether CUDA Virtual Memory Management (`cuMemAddressReserve`/`cuMemCreate`) is supported.
        pub fn vmm_supported(&self) -> bool;
        /// Whether GPUDirect RDMA is supported for CUDA VMM allocations (`gpuDirectRDMACapable`).
        pub fn gdr_vmm_supported(&self) -> bool;
        /// Maximum opt-in dynamic shared memory per block in bytes.
        pub fn max_optin_shared_mem(&self) -> u32;
        /// Device L2 cache capacity in bytes (`CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE`).
        pub fn l2_cache_size_bytes(&self) -> usize;
        /// Linux NUMA node local to this GPU's PCIe root complex, if discoverable.
        pub fn numa_node(&self) -> Option<i32>;
    }

    /// Active RAII CUPTI profiling session started against an [`Engine`].
    // traits: Send, Sync
    pub struct CuptiSession { /* opaque */ }
    impl CuptiSession {
        /// Synchronizes all active compute lanes on `engine` and starts an on-demand CUPTI kernel
        /// timing session (`libcupti.so` is `dlopen`ed lazily here).
        pub fn start(engine: &Engine) -> Result<Self, CudaError>;
        /// Negotiated timestamp source (`HardwareEventSystem` on Blackwell or `ActivitySoftware`).
        pub fn timestamp_source(&self) -> CuptiTimestampSource;
        /// Synchronizes all active compute lanes on `engine`, flushes buffered CUPTI records,
        /// disables collection, and returns attributed per-kernel timing records.
        pub fn finish(self, engine: &Engine) -> Result<CuptiTraceCapture, CudaError>;
    }

    /// Complete captured CUPTI kernel trace returned when a tracing session completes.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct CuptiTraceCapture {
        pub timestamp_source: CuptiTimestampSource,
        pub records: Vec<KernelTimingRecord>,
        pub dropped_records: usize,
    }
    impl CuptiTraceCapture {
        /// Wall-clock GPU execution span (`max(end_ns) - min(start_ns)`) across all captured kernels.
        pub fn total_gpu_span_ns(&self) -> u64;
    }

    /// Zero-weight [`Tensors`] source for isolated single-op sandbox graphs that declare no bound
    /// `Weight` or `Source` buffers (zero disk I/O).
    // traits: Clone, Copy, Debug, Default, Send, Sync
    pub struct EmptyTensors;

    /// Single-GPU online CUDA execution engine.
    // traits: Send
    pub struct Engine { /* opaque */ }
    impl Engine {
        /// Allocates permanent [`StatePools`] and loads a [`VerifiedStepGraph`] onto `ctx`.
        pub fn load(ctx: Arc<CudaContext>, verified: VerifiedStepGraph, state_caps: &StatePoolCapacity, tensors: &dyn Tensors, config: EngineConfig) -> Result<Self, CudaError>;
        /// Loads a [`VerifiedStepGraph`] bound to pre-allocated shared [`StatePools`].
        pub fn from_state_pools(state_pools: Arc<StatePools>, verified: VerifiedStepGraph, tensors: &dyn Tensors, config: EngineConfig) -> Result<Self, CudaError>;
        /// Hot-reloads a new [`VerifiedStepGraph`] at a step boundary while reusing 100% of resident
        /// weights, carry buffers, permanent [`StatePools`], and compute streams.
        pub fn swap_graph(&mut self, new_verified: VerifiedStepGraph, artifact_roots: &[PathBuf]) -> Result<(), CudaError>;
        /// Overwrites all bound resident weights in place from `tensors` and re-executes all
        /// staging/weight-dependent `ProgramKind::Init` programs at identical permanent device
        /// addresses without invalidating captured CUDA Graphs.
        pub fn refresh_weights_in_place(&mut self, tensors: &dyn Tensors, ranks: &RankAssignment) -> Result<(), CudaError>;
        /// Owning CUDA context.
        pub fn context(&self) -> &Arc<CudaContext>;
        /// Shared permanent fixed-address VMM state pools.
        pub fn state_pools(&self) -> &StatePools;
        /// Clones a shared `Arc<StatePools>` handle for [`crate::CacheSession`] and concurrent transfer ops.
        pub fn state_pools_arc(&self) -> Arc<StatePools>;
        /// Snapshot of all permanent resident weight device addresses (for `swap_graph` invariants).
        pub fn weight_device_ptrs(&self) -> BTreeMap<String, u64>;
        /// Borrows the verified [`StepGraph`] metadata for the currently active graph.
        pub fn active_graph(&self) -> &StepGraph;
        /// Monotonic generation counter incremented on every [`Engine::swap_graph`] hot swap.
        pub fn active_graph_generation(&self) -> u64;
        /// Opaque reference to this engine's primary compute stream (`lane 0`) for
        /// [`crate::CacheSession::register_compute_stream`] and [`StatePools::apply_copy_plan_async`].
        pub fn compute_stream_ref(&self) -> ComputeStreamRef<'_>;
        /// Synchronizes the primary compute stream (`lane 0`) at coarse-grained boundaries.
        pub fn synchronize_compute(&self) -> Result<(), CudaError>;
        /// Synchronizes every active compute lane (used by profiling/debugging session boundaries).
        pub fn synchronize_all_lanes(&self) -> Result<(), CudaError>;
        /// Executes a [`CopyPlan`] asynchronously on the dedicated transfer stream fenced against `lane 0`.
        pub fn apply_copy_plan_async(&self, plan: &CopyPlan) -> Result<(), CudaError>;
        /// Returns `(workspace_allocated_bytes, workspace_unshared_bytes)` for the active graph.
        pub fn workspace_memory_stats(&self) -> (usize, usize);
        /// Enables or disables eager execution mode (bypassing CUDA Graph capture).
        pub fn set_eager_mode(&mut self, eager: bool);
        /// Returns `true` when eager mode is enabled.
        pub fn is_eager_mode(&self) -> bool;
        /// Resolves a `Step` program name to a flat [`ProgramHandle`].
        pub fn program_handle(&self, name: &str) -> Result<ProgramHandle, CudaError>;
        /// Resolves a graph-local buffer name (`Input` / `Output` / `InOut` / `Workspace`) to a flat [`BufferHandle`].
        pub fn buffer_handle(&self, name: &str) -> Result<BufferHandle, CudaError>;
        /// Resolves a dynamic variable name to a flat [`VarHandle`].
        pub fn var_handle(&self, name: &str) -> Result<VarHandle, CudaError>;
        /// Asynchronously stages host input bytes into an `Input` or `InOut` buffer by flat
        /// [`BufferHandle`] via the double-buffered pinned host staging ring (zero host stream sync).
        pub fn stage_input_handle(&mut self, handle: BufferHandle, bytes: &[u8]) -> Result<(), CudaError>;
        /// Asynchronously stages host input bytes into an `Input` or `InOut` buffer by name.
        pub fn stage_input(&mut self, name: &str, bytes: &[u8]) -> Result<(), CudaError>;
        /// Reads device bytes back from an `Output` or `InOut` buffer by flat [`BufferHandle`].
        pub fn read_output_handle(&self, handle: BufferHandle, dst: &mut [u8]) -> Result<(), CudaError>;
        /// Reads device bytes back from an `Output` or `InOut` buffer by name.
        pub fn read_output(&self, name: &str, dst: &mut [u8]) -> Result<(), CudaError>;
        /// Enqueues a single GPU step asynchronously using pre-resolved flat [`VarHandle`]s.
        pub fn enqueue_handles(&mut self, program: ProgramHandle, vars: &[(VarHandle, u64)]) -> Result<PendingStep, CudaError>;
        /// Enqueues a single GPU step asynchronously without blocking the host thread.
        pub fn enqueue(&mut self, program: ProgramHandle, vars: &BTreeMap<String, u64>) -> Result<PendingStep, CudaError>;
        /// Waits for a previously enqueued [`PendingStep`] to complete on the GPU.
        pub fn synchronize(&self, pending: PendingStep) -> Result<(), CudaError>;
    }

    /// Runtime options for [`Engine`].
    // traits: Clone, Debug, Default, Send, Sync
    pub struct EngineConfig {
        pub artifact_roots: Vec<PathBuf>,
        pub ranks: RankAssignment,
        pub weight_bindings: WeightBindings,
        pub eager_mode: bool,
        pub disable_workspace_reuse: bool,
    }

    /// Offline debug & inspection view borrowing an [`Engine`].
    pub struct EngineDebug<'a> { /* opaque */ }
    impl<'a> EngineDebug<'a> {
        /// Creates an offline debug view over `engine`.
        pub fn new(engine: &'a Engine) -> Self;
        /// Returns allocated device capacity in bytes for a mutable buffer or resident `Carry` buffer.
        pub fn buffer_size_bytes(&self, name: &str) -> Result<usize, CudaError>;
        /// Synchronously reads `[byte_offset..byte_offset + dst.len())` from any readable buffer.
        pub fn read_buffer(&self, name: &str, byte_offset: usize, dst: &mut [u8]) -> Result<(), CudaError>;
        /// Synchronously writes `src` into `[byte_offset..byte_offset + src.len())` of any mutable buffer.
        pub fn write_buffer(&self, name: &str, byte_offset: usize, src: &[u8]) -> Result<(), CudaError>;
        /// Zero-fills all `Workspace` and `Output` buffers in the active graph and synchronizes.
        pub fn zero_workspaces(&self) -> Result<(), CudaError>;
        /// Returns `(freed_derive_source_count, peak_live_derive_source_bytes)`.
        pub fn derive_stats(&self) -> (usize, usize);
        /// Returns `(workspace_allocated_bytes, workspace_unshared_bytes)`.
        pub fn workspace_memory_stats(&self) -> (usize, usize);
        /// Number of captured CUDA Graph buckets currently cached on the active graph.
        pub fn captured_graph_count(&self) -> usize;
    }
    impl EngineDebug<'_> {
        /// Executes a contiguous call sub-range `call_range` (`start..end`) of `program` eagerly and
        /// synchronizes `lane 0` before returning (used by Span differential replay and layer dumps).
        pub fn run_call_range_eager(engine: &mut Engine, program: ProgramHandle, vars: &BTreeMap<String, u64>, call_range: Range<usize>) -> Result<(), CudaError>;
    }

    /// One GPU kernel execution record attributed back to its originating `StepGraph` call.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct KernelTimingRecord {
        pub program_name: Option<String>,
        pub call_idx: Option<usize>,
        pub op_name: Option<String>,
        pub lane: Option<usize>,
        pub kernel_name: String,
        pub start_ns: u64,
        pub end_ns: u64,
        pub duration_ns: u64,
        pub device_id: u32,
        pub stream_id: u32,
        pub grid: [i32; 3],
        pub block: [i32; 3],
        pub graph_id: u32,
        pub graph_node_id: u64,
        pub correlation_id: u32,
    }

    /// Standalone cold-cache L2 flusher for in-situ benchmarking (`8× L2` device fill).
    // traits: Send
    pub struct L2CacheFlusher { /* opaque */ }
    impl L2CacheFlusher {
        /// Creates a lazy L2 flusher bound to `ctx` (allocates the `8× L2` scratch buffer on first flush).
        pub fn new(ctx: Arc<CudaContext>) -> Result<Self, CudaError>;
        /// Synchronizes `engine`, overwrites an `8× L2` device buffer to evict resident L2 cache lines,
        /// and returns the flushed byte count.
        pub fn flush(&mut self, engine: &Engine) -> Result<usize, CudaError>;
    }

    /// In-flight GPU step handle returned by [`Engine::enqueue`] / [`Engine::enqueue_handles`]
    /// and consumed by [`Engine::synchronize`].
    // traits: Send, Sync
    pub struct PendingStep { /* opaque */ }

    /// Resolved flat program handle valid for the active [`CompiledGraph`].
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Send, Sync
    pub struct ProgramHandle { /* opaque */ }

    /// Per-rank group assignment for SPMD weight sharding (`WeightShard` and `WeightBind::ByGroup`).
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct RankAssignment { /* opaque */ }
    impl RankAssignment {
        /// Creates an empty single-device assignment (every group defaults to rank 0 of 1).
        pub fn single_gpu() -> Self;
        /// Assigns `(rank, world_size)` for topology `group`.
        pub fn with_group(self, group: impl Into<String>, rank: u32, world_size: u32) -> Result<Self, Diagnostic>;
        /// Resolves `(rank, world_size)` for `group`.
        pub fn resolve(&self, group: &str) -> Result<(u32, u32), Diagnostic>;
        /// Validates this rank assignment against a `StepGraph`'s declared [`GroupDecl`] slice.
        pub fn for_groups(&self, groups: &[GroupDecl]) -> Result<Self, Diagnostic>;
    }

    /// Zero-`mmap` HuggingFace `.safetensors` directory / single-file loader using lock-free POSIX
    /// `pread` (`FileExt::read_exact_at`) across shard file descriptors.
    // traits: Send, Sync
    pub struct SafetensorsDir { /* opaque */ }
    impl SafetensorsDir {
        /// Opens a single `.safetensors` file or a directory containing `model.safetensors`,
        /// `model.safetensors.index.json`, or sorted `*.safetensors` shard files.
        pub fn open(path: impl AsRef<Path>) -> Result<Self, Diagnostic>;
        /// Lists all tensor names discovered across shards in deterministic sorted order.
        pub fn tensor_names(&self) -> Vec<&str>;
        /// Cumulative bytes read from disk via `pread`.
        pub fn bytes_read_from_disk(&self) -> u64;
    }

    /// Physical capacity sizing for persistent VMM state pools.
    // traits: Clone, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct StatePoolCapacity {
        pub total_pages: u32,
        pub total_slots: u32,
    }
    impl StatePoolCapacity {
        /// Creates a state pool capacity specification.
        pub const fn new(total_pages: u32, total_slots: u32) -> Self;
    }

    /// Offline synchronous host read/write helpers over a [`VmmStatePool`].
    // traits: Send, Sync
    pub struct StatePoolDebug<'a> { /* opaque */ }
    impl<'a> StatePoolDebug<'a> {
        /// Creates an offline host I/O view over `pool`.
        pub fn new(pool: &'a VmmStatePool) -> Self;
        /// Synchronously downloads the full byte extent of `span` into host memory.
        pub fn read_span(&self, span: StateSpan<'_>) -> Result<Vec<u8>, CudaError>;
        /// Synchronously uploads `src` at `byte_offset` inside `span`.
        pub fn write_span_slice(&self, span: StateSpan<'_>, byte_offset: usize, src: &[u8]) -> Result<(), CudaError>;
    }

    /// Shared permanent fixed-address CUDA VMM state pools (merged `Paged` and merged `PerSeq`)
    /// together with a dedicated transfer stream for [`CopyPlan`] execution.
    // traits: Send, Sync
    pub struct StatePools { /* opaque */ }
    impl StatePools {
        /// Allocates permanent fixed-address CUDA VMM state pools matching every state declared in
        /// `verified` with capacities given by `caps`.
        pub fn allocate(ctx: Arc<CudaContext>, verified: &VerifiedStepGraph, caps: &StatePoolCapacity) -> Result<Arc<Self>, CudaError>;
        /// Context owning these permanent VMM allocations.
        pub fn context(&self) -> &Arc<CudaContext>;
        /// Merged Page-First VMM pool backing all declared `StateKind::Paged` planes.
        pub fn paged_pool(&self) -> Option<&VmmStatePool>;
        /// Merged VMM pool backing all declared `StateKind::PerSeq` planes (slot 0 reserved).
        pub fn per_seq_pool(&self) -> Option<&VmmStatePool>;
        /// Looks up the permanent VMM state pool backing declared state `name`.
        pub fn state(&self, name: &str) -> Option<&VmmStatePool>;
        /// Returns the permanent fixed GPU base pointer for declared state `name`.
        pub fn state_base_ptr(&self, name: &str) -> Result<u64, CudaError>;
        /// Snapshot of all permanent state device base pointers (for `swap_graph` stability checks).
        pub fn state_device_ptrs(&self) -> BTreeMap<String, u64>;
        /// Executes a pure-CPU [`CopyPlan`] on the dedicated transfer stream and synchronizes it.
        pub fn apply_copy_plan(&self, plan: &CopyPlan) -> Result<(), CudaError>;
        /// Executes a pure-CPU [`CopyPlan`] asynchronously on the dedicated transfer stream using a
        /// non-blocking bidirectional CUDA event fence against `compute_stream` (zero host sync).
        pub fn apply_copy_plan_async(&self, plan: &CopyPlan, compute_stream: ComputeStreamRef<'_>) -> Result<(), CudaError>;
    }

    /// Resolved flat dynamic-variable handle valid for the active [`CompiledGraph`].
    // traits: Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Send, Sync
    pub struct VarHandle { /* opaque */ }

    /// Persistent GPU state pool backed by a permanent fixed-address [`VmmRegion`].
    // traits: Send, Sync
    pub struct VmmStatePool { /* opaque */ }
    impl VmmStatePool {
        /// Declared state or merged pool name.
        pub fn name(&self) -> &str;
        /// Declared state specification kind.
        pub fn kind(&self) -> &StateKind;
        /// Concrete VMM layout metadata.
        pub fn layout(&self) -> &VmmStateLayout;
        /// Permanent fixed GPU virtual base address (never changes for the lifetime of this pool).
        pub fn base_ptr(&self) -> u64;
        /// Reserved VMM byte size (rounded up to hardware granularity).
        pub fn reserved_bytes(&self) -> usize;
        /// Logical state capacity in bytes.
        pub fn logical_bytes(&self) -> usize;
        /// Permanent fixed GPU base pointer for one named plane inside a merged `Paged` or `PerSeq` pool.
        pub fn plane_base_ptr(&self, plane_name: &str) -> Result<u64, CudaError>;
        /// Resolves `(device_ptr, byte_len)` for `span`.
        pub fn span(&self, span: StateSpan<'_>) -> Result<(u64, usize), CudaError>;
    }

    /// Active CUPTI timestamp acquisition backend negotiated for the GPU architecture.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum CuptiTimestampSource {
        HardwareEventSystem,
        ActivitySoftware,
    }
    impl CuptiTimestampSource {
        /// Canonical lowercase label for CLI fact lines and reports.
        pub const fn as_str(self) -> &'static str;
    }

    /// Logical address selector within a [`VmmStatePool`].
    // traits: Clone, Copy, Debug, Eq, PartialEq, Send, Sync
    pub enum StateSpan<'a> {
        PagedFrame(u32),
        PagedPlane {
            plane: &'a str,
            page: u32,
        },
        PerSeqSlot(u32),
        PerSeqPlane {
            plane: &'a str,
            slot: u32,
        },
    }

    /// Layout metadata for one fixed-address persistent state pool allocated with CUDA VMM.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub enum VmmStateLayout {
        Paged {
            tokens_per_page: u32,
            frame_size: usize,
            total_pages: u32,
            planes: BTreeMap<String, PagedPlaneLayout>,
        },
        PerSeq {
            frame_size: usize,
            total_slots: u32,
            planes: BTreeMap<String, PerSeqPlaneLayout>,
        },
    }

    /// Runtime error classified into one of the five explicit blame categories
    /// (`Verify`, `KernelArtifact`, `WeightArtifact`, `CallerApi`, `CudaDriver`).
    pub type CudaError = Diagnostic;
}

/// Optional HTTP/SSE serving test harness (`feature = "serve"`).
#[cfg(feature = "serve")]
pub mod serve {
    /// Handle to a running HTTP/SSE server bound to a local TCP socket.
    // traits: Send, Sync
    pub struct RunningServer { /* opaque */ }
    impl RunningServer {
        /// Bound socket address of the HTTP server.
        pub fn addr(&self) -> SocketAddr;
        /// Reference to the underlying [`ServeEngine`] for state and capability inspection.
        pub fn serve_engine(&self) -> &ServeEngine;
        /// Most recently observed scheduler metrics snapshot.
        pub fn metrics(&self) -> SchedulerMetrics;
        /// Triggers graceful shutdown and awaits clean termination of the server task.
        pub async fn shutdown(self) -> Result<(), ServeError>;
        /// Waits for the server to exit on its own (for example after a fatal engine error).
        pub async fn wait(self) -> Result<(), ServeError>;
    }

    /// Configuration for [`ServeEngine`] and the HTTP server.
    // traits: Clone, Debug, Send, Sync
    pub struct ServeConfig {
        pub model_id: String,
        pub reasoning_parser: Option<String>,
        pub tool_parser: Option<String>,
        pub default_max_tokens: usize,
        pub max_body_bytes: usize,
        pub created_timestamp: u64,
    }
    impl ServeConfig {
        /// Creates a minimal configuration with the given public model identifier.
        pub fn new(model_id: impl Into<String>) -> Self;
    }

    /// Cloneable async serving engine bridging Axum handlers to a [`SchedulerHandle`].
    // traits: Clone, Send, Sync
    pub struct ServeEngine { /* opaque */ }
    impl ServeEngine {
        /// Starts the dedicated demultiplexer thread over `scheduler_handle` and validates configured
        /// parsers upfront.
        pub fn new(scheduler_handle: SchedulerHandle, frontend: Arc<TextFrontend>, config: ServeConfig) -> Result<Self, ServeError>;
        /// Public model identifier configured for this server.
        pub fn model_id(&self) -> &str;
        /// Startup Unix timestamp (seconds) reported by `/v1/models`.
        pub fn created_timestamp(&self) -> u64;
        /// Default completion token budget when requests omit `max_tokens`.
        pub fn default_max_tokens(&self) -> usize;
        /// Configured HTTP request body size limit in bytes.
        pub fn max_body_bytes(&self) -> usize;
        /// Advertised engine capabilities.
        pub fn capabilities(&self) -> &Capabilities;
        /// Shared tokenizer and chat-template frontend.
        pub fn frontend(&self) -> &TextFrontend;
        /// Clones a shared handle to [`TextFrontend`] for offloading CPU-bound rendering/tokenization
        /// onto `tokio::task::spawn_blocking`.
        pub fn frontend_arc(&self) -> Arc<TextFrontend>;
        /// Shared upstream reasoning and tool parser factories.
        pub fn factories(&self) -> &ParserFactories;
        /// Active reasoning parser name, if configured.
        pub fn reasoning_parser_name(&self) -> Option<&str>;
        /// Active tool parser name, if configured or advertised by capabilities.
        pub fn tool_parser_name(&self) -> Option<&str>;
        /// Whether the active reasoning parser requires preserving special tokens during detokenization.
        pub fn reasoning_requires_special_tokens(&self) -> bool;
        /// Whether the active tool parser relies on tokenizer special tokens as tool-call markers.
        pub fn tool_requires_special_tokens(&self) -> bool;
        /// Most recently observed scheduler metrics snapshot.
        pub fn metrics(&self) -> SchedulerMetrics;
        /// Current engine lifecycle state.
        pub fn state(&self) -> EngineState;
        /// Subscribes to lifecycle state changes (used for fatal-error graceful server shutdown).
        pub fn subscribe_state(&self) -> Receiver<EngineState>;
        /// Validates `req` against advertised capabilities, registers an async output stream, and
        /// submits `req` non-blockingly to the scheduler thread.
        pub fn submit(&self, req: QueuedRequest) -> Result<RequestStream, ServeError>;
        /// Initiates graceful shutdown of the underlying scheduler and asynchronously awaits the
        /// demux OS thread via `tokio::task::spawn_blocking` so Tokio worker threads never block.
        pub async fn shutdown(&self);
    }

    /// Lifecycle state observed by `/health`, request intake, and graceful server shutdown.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    #[non_exhaustive]
    pub enum EngineState {
        Running,
        ShuttingDown,
        Fatal(String),
    }

    /// Default HTTP request body size limit (64 MiB) supporting long-context multi-turn and tool payloads.
    pub const DEFAULT_MAX_BODY_BYTES: usize = 67_108_864usize;

    /// Builds the Axum router exposing `/health`, `/v1/models`, `/v1/completions`, and
    /// `/v1/chat/completions`, enforcing [`ServeEngine::max_body_bytes`] via [`DefaultBodyLimit`].
    pub fn build_router(engine: ServeEngine) -> Router;

    /// Runs an OpenAI-compatible HTTP/SSE server backed by an existing [`SchedulerHandle`] until
    /// `shutdown_signal` resolves or the scheduler terminates fatally.
    pub async fn serve_with_handle<F>(listener: TcpListener, scheduler_handle: SchedulerHandle, frontend: Arc<TextFrontend>, config: ServeConfig, shutdown_signal: F) -> Result<(), ServeError> where F: Future<Output = ()> + Send + 'static;

    /// Runs an OpenAI-compatible HTTP/SSE server until `shutdown_signal` resolves or the scheduler
    /// terminates fatally.
    pub async fn serve_with_scheduler<S, F>(listener: TcpListener, scheduler: S, frontend: Arc<TextFrontend>, config: ServeConfig, shutdown_signal: F) -> Result<(), ServeError> where S: Scheduler + Send + 'static, F: Future<Output = ()> + Send + 'static;

    /// Starts an OpenAI-compatible HTTP/SSE server in the background on `listener` backed by an
    /// existing [`SchedulerHandle`].
    pub fn start_server_with_handle(listener: TcpListener, scheduler_handle: SchedulerHandle, frontend: Arc<TextFrontend>, config: ServeConfig) -> Result<RunningServer, ServeError>;

    /// Starts an OpenAI-compatible HTTP/SSE server in the background on `listener` backed by any
    /// [`Scheduler`].
    pub fn start_server_with_scheduler<S: Scheduler + Send + 'static>(listener: TcpListener, scheduler: S, frontend: Arc<TextFrontend>, config: ServeConfig) -> Result<RunningServer, ServeError>;
}
