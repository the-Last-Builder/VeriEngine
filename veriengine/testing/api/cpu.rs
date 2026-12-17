// AUTO-GENERATED ROLE-SCOPED TESTING API HEADER for `veriengine-testing` (`veriengine/testing`) — DO NOT EDIT MANUALLY.
// Role: CPU Verification, Pool, Opt & Benchmarking Tester (`veriengine_testing::{pool, opt, verify, bench}`).
// Regenerate via `just audit sync-api`. Verified byte-for-byte in CI against `rustdoc` JSON.
//
// Dev-only pure-CPU facade (`[dev-dependencies]` only). Complements `veriengine/sdk/api/model.rs`.
// See `veriengine/sdk/api/INDEX.md` for all role headers.

/// Pure-CPU `Pool` and `VeriCache` integration test helpers.
pub mod pool {
    // --- Contracts & Entrypoints ---

    /// Pure-CPU host bookkeeping pool delegating both paged frames and per-sequence slots directly
    /// to `VeriCache` without hidden eviction or wall-clock dependencies.
    // traits: Send, Sync
    pub struct Pool { /* opaque */ }
    impl Pool {
        /// Hydrates the longest contiguous cached prefix of `prompt_tokens[..max_hydrate_tokens]`
        /// by combining zero-copy local [`Checkpoint`] reuse with `VeriCache` multi-tier promotion
        /// across [`PAGED_ARENA`] and [`PER_SEQ_ARENA`], then allocates writable capacity up to
        /// `target_tokens`.
        pub fn hydrate_from_cache(&self, cache: &mut VeriCache, local_prefix: Option<(&Checkpoint, usize)>, prompt_tokens: &[u32], max_hydrate_tokens: usize, target_tokens: usize, stream: Option<StreamId>) -> Result<HydrateResult, PoolError>;
        /// Multimodal-aware variant of [`Self::hydrate_from_cache`] folding `media_spans` into prefix
        /// lookup keys and attaching them onto the returned [`Lease`].
        pub fn hydrate_from_cache_with_media(&self, cache: &mut VeriCache, local_prefix: Option<(&Checkpoint, usize)>, prompt: (&[u32], &[MediaSpan]), max_hydrate_tokens: usize, target_tokens: usize, stream: Option<StreamId>) -> Result<HydrateResult, PoolError>;
        /// Captures an immutable [`Checkpoint`] at `lease.filled_len()` while keeping `lease`
        /// writable (Copy-On-Freeze invariant).
        pub fn checkpoint(&self, cache: &mut VeriCache, lease: &mut Lease, stream: Option<StreamId>) -> Result<(Checkpoint, CopyPlan), PoolError>;
        /// Forks a child [`Lease`] from `parent` at `split_len` with capacity `child_target_tokens`.
        pub fn fork(&self, cache: &mut VeriCache, parent: &mut Lease, split_len: usize, child_target_tokens: usize, stream: Option<StreamId>) -> Result<(Lease, CopyPlan), PoolError>;
        /// Rolls `lease` back to a previously captured [`Checkpoint`], releasing diverged mutable
        /// pages via `VeriCache::free_mut` (fenced by `in_flight` when kernels may still be
        /// writing) while reusing one existing writable page for any partial tail when available.
        pub fn rollback(&self, cache: &mut VeriCache, lease: &mut Lease, checkpoint: &Checkpoint, in_flight: Option<StreamId>) -> Result<CopyPlan, PoolError>;
        /// Saves an ephemeral in-lease `PER_SEQ_ARENA` scratch `MutBlock` snapshot before a
        /// speculative verification step without touching the persistent `VeriCache` catalog.
        pub fn begin_speculative_step(&self, cache: &mut VeriCache, lease: &mut Lease, stream: Option<StreamId>) -> Result<CopyPlan, PoolError>;
        /// Discards the in-lease speculative scratch slot after all draft tokens are accepted (or on
        /// partial multi-rank cleanup), performing zero device copies and zero catalog writes.
        pub fn commit_speculative_step(&self, cache: &mut VeriCache, lease: &mut Lease, in_flight: Option<StreamId>) -> Result<(), PoolError>;
        /// Restores the pre-speculation `PER_SEQ_ARENA` slot via zero-copy `MutBlock` swap after one
        /// or more speculative draft tokens are rejected, freeing the contaminated slot behind the
        /// compute-stream fence while leaving all `PAGED_ARENA` pages intact.
        pub fn rollback_speculative_step(&self, cache: &mut VeriCache, lease: &mut Lease, in_flight: Option<StreamId>) -> Result<(), PoolError>;
        /// Explicitly aborts an active [`Lease`], scheduling stream-fenced releases via
        /// `VeriCache::free_mut` for every written mutable block while immediately releasing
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
        /// Monotonic weight epoch scoping all content-addressed keys derived by this pool.
        pub const fn weight_epoch(&self) -> u64;
        /// Advances the pool's monotonic weight epoch to `new_epoch` (`new_epoch > current`),
        /// unlinking all resident blocks across [`PAGED_ARENA`] and [`PER_SEQ_ARENA`] on every local
        /// tier (`Gpu`, `Dram`, `Nvme`) for every tenant and reclaiming newly retired slots.
        pub fn set_weight_epoch(&mut self, cache: &mut VeriCache, new_epoch: u64) -> Result<usize, PoolError>;
        /// Total published and sealing cached blocks across [`PAGED_ARENA`] and [`PER_SEQ_ARENA`] on
        /// `tier`.
        pub fn cached_tier_blocks(&self, cache: &VeriCache, tier: TierKind) -> usize;
        /// Returns current capacity and free counts across [`PAGED_ARENA`] and [`PER_SEQ_ARENA`].
        pub fn stats(&self, cache: &VeriCache) -> PoolStats;
        /// Polls `cache` to retire in-flight writes/fences, drain RDMA P/D capability grants and
        /// deferred `LOCAL_INV` revocations, and reclaim draining pages and slots.
        pub fn poll(&self, cache: &mut VeriCache) -> Result<PollReport, PoolError>;
        /// Computes pages required to hold `tokens` tokens (`0` for unpaged per-sequence-only pools).
        pub fn pages_for_tokens(&self, tokens: usize) -> usize;
        /// Metadata-only local tier probe for the longest contiguous hydratable full-page prefix of
        /// `prompt_tokens[..max_tokens.min(prompt_tokens.len())]` across [`PAGED_ARENA`] (and aligned
        /// [`PER_SEQ_ARENA`] checkpoints when `has_per_seq` is enabled), triggering zero data movement.
        pub fn probe_prefix(&self, cache: &VeriCache, prompt_tokens: &[u32], max_tokens: usize) -> Vec<TierKind>;
        /// Multimodal-aware variant of [`Self::probe_prefix`] folding `media_spans` into every token
        /// position's prefix hash so identical placeholder token IDs carrying distinct media payloads
        /// never collide in `VeriCache`.
        pub fn probe_prefix_with_media(&self, cache: &VeriCache, prompt_tokens: &[u32], media_spans: &[MediaSpan], max_tokens: usize) -> Vec<TierKind>;
        /// Metadata-only local tier probe returning EVERY valid hydratable prefix length `<= max_tokens`
        /// paired with its per-page [`TierKind`] vector, in strictly ascending token-length order.
        pub fn probe_hydratable_boundaries(&self, cache: &VeriCache, prompt_tokens: &[u32], max_tokens: usize) -> Vec<(usize, Vec<TierKind>)>;
        /// Multimodal-aware variant of [`Self::probe_hydratable_boundaries`] folding `media_spans`
        /// into every token position's prefix hash.
        pub fn probe_hydratable_boundaries_with_media(&self, cache: &VeriCache, prompt_tokens: &[u32], media_spans: &[MediaSpan], max_tokens: usize) -> Vec<(usize, Vec<TierKind>)>;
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
        /// Non-destructively shrinks trailing untouched writable pages on `lease` back down to
        /// `target_capacity_pages`, immediately returning those blocks to `VeriCache`.
        pub fn shrink_reserved_to(&self, cache: &mut VeriCache, lease: &mut Lease, target_capacity_pages: usize) -> Result<(), PoolError>;
        /// Freezes all newly completed full pages in `lease` (`shared_pages .. filled_len / tpp`) in
        /// place via `VeriCache`, redirecting `lease.page_table[p]` to the canonical page ID whenever
        /// `VeriCache` deduplicates a concurrent identical prefix page (`SealMode::InsertIfAbsent`).
        pub fn seal_full_pages(&self, cache: &mut VeriCache, lease: &mut Lease, stream: Option<StreamId>) -> Result<usize, PoolError>;
    }

    /// Gracefully shuts down a pure-CPU test `VeriCache`.
    pub fn close_cpu_test_cache(cache: VeriCache) -> Result<(), Diagnostic>;

    /// Evicts and reclaims all unpinned resident blocks across the specified DRAM arenas in LRU order.
    pub fn evict_and_reclaim_cpu_dram(cache: &mut VeriCache, arenas: &[ArenaId]);

    /// Opens an in-memory pure-CPU `VeriCache` configured for `paged` and optional `per_seq`
    /// arenas matching `PoolConfig::from_specs`.
    pub fn open_cpu_test_cache(paged_frame_bytes: usize, paged_blocks: u32, per_seq: Option<(usize, u32)>) -> Result<VeriCache, Diagnostic>;

    /// Registers a non-zero virtual stream handle on a pure-CPU test `VeriCache`.
    pub fn register_cpu_test_stream(cache: &mut VeriCache, raw_handle: usize) -> Result<StreamId, Diagnostic>;

    // --- Core Types & Descriptors ---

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
        /// Returns `true` iff every [`PageNode`] and optional per-sequence `BlockRef` in this
        /// checkpoint has retired its write fence and entered the `VeriCache` catalog (`Published`).
        pub fn is_published(&self) -> bool;
        /// Whether this checkpoint includes a per-sequence recurrent state slot.
        pub fn has_slot(&self) -> bool;
        /// Physical slot ID (`1..total_slots`) if this checkpoint pins a per-sequence state slot.
        pub fn slot_id(&self) -> Option<u32>;
        /// Underlying `BlockRef` pinning the per-sequence state slot, if any.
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

    /// Output of `Pool::hydrate_from_cache`, combining local prefix reuse and multi-tier
    /// `VeriCache` promotion across `PAGED_ARENA` and `PER_SEQ_ARENA` into a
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
        /// Sets the monotonic weight epoch isolating keys across online weight refreshes.
        pub const fn with_weight_epoch(self, weight_epoch: u64) -> Self;
        /// Tenant identifier scoping this namespace.
        pub fn tenant_id(&self) -> &str;
        /// 32-byte layout + sharding fingerprint scoping this namespace.
        pub fn layout_fingerprint(&self) -> [u8; 32];
        /// Monotonic weight epoch scoping this namespace.
        pub const fn weight_epoch(&self) -> u64;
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
        /// Monotonic process-unique identifier for this active lease instance.
        pub fn lease_id(&self) -> u64;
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
        /// Attaches multimodal [`MediaSpan`] descriptors folded into prefix-cache key derivation
        /// for every token position covered by this lease.
        pub fn set_media_spans(&mut self, spans: &[MediaSpan]);
        /// Returns the multimodal [`MediaSpan`] descriptors attached to this lease.
        pub fn media_spans(&self) -> &[MediaSpan];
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

    /// Immutable, reference-counted prefix-chain node backed directly by a `VeriCache` `BlockRef`.
    // traits: Debug, Send, Sync
    pub struct PageNode { /* opaque */ }
    impl PageNode {
        /// Physical page identifier (`0..total_pages`) owned by this node's `BlockRef`.
        pub fn page_id(&self) -> u32;
        /// Content-addressed `ObjectKey` under which this page was frozen.
        pub fn key(&self) -> ObjectKey;
        /// Underlying `BlockRef` pinning this page in `VeriCache`.
        pub fn block(&self) -> &BlockRef;
        /// Returns `true` when the page write has retired and entered the `VeriCache` catalog.
        pub fn is_published(&self) -> bool;
        /// Returns `true` while the asynchronous write into this page is still in flight.
        pub fn is_sealing(&self) -> bool;
        /// Lifetime-pinned `EventFence` guarding reads from this page while `Sealing`,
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
        /// Total number of physical pages managed in `PAGED_ARENA` (`0` for unpaged pools).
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

    /// Re-exported from `vericache::TierKind`.
    pub use vericache::TierKind;

    /// Computes a deterministic SHA-256 layout fingerprint over an ordered list of [`StateSpec`]s
    /// and a caller-supplied model/quantization layout tag (single-rank default).
    pub fn layout_fingerprint(specs: &[StateSpec], layout_tag: &str) -> Result<[u8; 32], PoolError>;

    /// Computes the recommended `VeriCache` `frame_size` for a model's paged [`StateSpec`] set.
    pub fn recommended_frame_size(specs: &[StateSpec]) -> Result<usize, PoolError>;

    /// Computes the recommended `VeriCache` `frame_size` for a model's merged [`StateSpec::PerSeq`]
    /// arena, or `Ok(None)` when no per-sequence state is declared.
    pub fn recommended_per_seq_frame_size(specs: &[StateSpec]) -> Result<Option<usize>, PoolError>;

    /// Derives canonical [`StateSpec`] descriptors directly from a [`StepGraph`]'s `states`.
    pub fn state_specs_from_graph(graph: &StepGraph) -> Vec<StateSpec>;

    // --- Typed IDs, Constants & Errors ---

    /// Logical storage arena identifier (for example, paged KV vs per-sequence state).
    // traits: Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash, Send, Sync
    pub struct ArenaId(pub u16);
    impl ArenaId {
        /// Returns the raw numeric arena identifier.
        pub const fn as_u16(self) -> u16;
    }

    /// Canonical `VeriCache` arena identifier for merged Page-First `StateSpec::Paged` frames.
    pub const PAGED_ARENA: ArenaId = _;

    /// Canonical `VeriCache` arena identifier for merged `StateSpec::PerSeq` recurrent frames.
    pub const PER_SEQ_ARENA: ArenaId = _;
}

/// Offline `StepGraph` optimization passes (`OpPatch`, `OptRecipe`), profile manifest resolution,
/// driver role projection, weight plan derivation, and whitebox graph inspection helpers.
pub mod opt {
    // --- Contracts & Entrypoints ---

    /// Applies a single [`OpPatch`] to `op_name` on `base`, prunes orphans, verifies static
    /// correctness, and verifies `swap_graph` compatibility.
    pub fn apply_patch(base: &StepGraph, op_name: &str, patch: &OpPatch) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Compiles an [`OptRecipe`] over `base`, resolving relative external patch files against `base_dir`.
    pub fn compile_recipe(base: &StepGraph, recipe: &OptRecipe, base_dir: Option<&Path>) -> Result<VerifiedStepGraph, VerifyErrors>;

    /// Returns every declared persistent state name and its [`StateKind`] from `graph`.
    pub fn graph_state_kinds(graph: &StepGraph) -> BTreeMap<String, StateKind>;

    /// Applies `mutate` to the launch list of op `op_name` inside `graph`, returning `true` when found.
    pub fn mutate_op_launches(graph: &mut StepGraph, op_name: &str, mutate: impl FnOnce(&mut Vec<LaunchSpec>)) -> bool;

    /// Returns `(call_id, lane, after)` entries for every call in `program`, or `None` if absent.
    pub fn program_call_schedule(graph: &StepGraph, program: &str) -> Option<Vec<(CallId, u32, Vec<CallId>)>>;

    /// Resolves `profile_path` and its inheritance chain against `expected_package_id` and
    /// `default_graph`, collecting all static violations in a single pass.
    pub fn resolve_profile(profile_path: &Path, expected_package_id: &str, default_graph: &StepGraph) -> Result<ResolvedProfile, VerifyErrors>;

    // --- Core Types & Descriptors ---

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
        /// Projects driver buffer bindings for a specific pipeline stage under `reqs`, collecting all
        /// projection diagnostics in a single pass.
        pub fn project_for_stage(verified: &VerifiedStepGraph, serving: &ServingBindings, max_context_tokens: usize, tool_parser_hint: Option<String>, reqs: StageRoleRequirements) -> Result<Self, VerifyErrors>;
    }

    /// One lane assignment rule inside [`GraphPass::ScheduleLanes`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LaneRule {
        pub selector: CallSelector,
        pub lane: u32,
    }

    /// One conditional or unconditional GPU action inside an `OpDecl`.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LaunchSpec {
        pub when: Option<WhenRange>,
        pub action: LaunchAction,
    }
    impl LaunchSpec {
        /// Attaches an inclusive `when` range on op `Dim` parameter `param`.
        pub fn with_when(&mut self, param: ParamIdx, min: u64, max: u64) -> &mut Self;
    }

    /// Op-local temporary buffer declaration unified into the shared workspace arena during planning.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct LocalTempDecl {
        pub name: String,
        pub dtype: DType,
        pub shape: Vec<DimExpr>,
    }

    /// Content-addressed GPU kernel binary artifact declaration.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct ModuleDecl {
        pub name: String,
        pub sha256: String,
        pub source: String,
        pub kind: ModuleKind,
        pub target_sm: String,
    }

    /// Standalone target-bound [`OpPatch`] artifact (for example, `candidate.json` passed to CLI
    /// verification, sandboxing, diffing, or in-situ benchmarking).
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpCandidate {
        pub op: String,
        pub patch: OpPatch,
    }

    /// Formal parameter in an `OpDecl` interface.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct OpParam {
        pub name: String,
        pub kind: ParamKind,
        pub access: Access,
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
        pub target_sm: String,
        pub repro_cmd: String,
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
        pub draft_tokens_k: usize,
        pub draft_per_token: bool,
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

    /// Per-stage required serving roles for [`GraphRoleBindings::project_for_stage`].
    // traits: Clone, Copy, Debug, Default, Eq, PartialEq, Send, Sync
    pub struct StageRoleRequirements {
        pub require_token_ids: bool,
        pub require_output_logits: bool,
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

    /// Inclusive runtime dimension interval selecting a launch specialization (`min <= param <= max`).
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WhenRange {
        pub param: ParamIdx,
        pub min: u64,
        pub max: u64,
    }

    /// One inclusive shape tile entry for [`GraphPass::TileOp`].
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct WhenTile {
        pub min: u64,
        pub max: u64,
        pub source: PatchSource,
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

    /// Actual argument bound to an op formal parameter at a program call site.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum CallArg {
        Buffer {
            buf: BufId,
            byte_offset: DimExpr,
        },
        State {
            state: StateId,
            byte_offset: DimExpr,
        },
        Dim(DimExpr),
        Const(ScalarConst),
    }
    impl CallArg {
        /// Zero-offset buffer argument.
        pub const fn buf(buf: BufId) -> Self;
        /// Zero-offset state argument.
        pub const fn state(state: StateId) -> Self;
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

    /// Typed GPU execution action eliminating invalid field combinations at compile time.
    // traits: Clone, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum LaunchAction {
        Kernel {
            module: ModuleId,
            entry: String,
            grid: [DimExpr; 3],
            block: [u32; 3],
            shared_mem: DimExpr,
            cluster: Option<[u32; 3]>,
            pdl: bool,
            args: Vec<KernelArg>,
        },
        Gemm {
            a: ResourceSlice,
            b: ResourceSlice,
            d: ResourceSlice,
            m: DimExpr,
            n: DimExpr,
            k: DimExpr,
            trans_a: bool,
            trans_b: bool,
            accumulate: bool,
            scale_a: Option<ResourceSlice>,
            scale_b: Option<ResourceSlice>,
            fast_accum: bool,
        },
        Collective {
            op: CollectiveOp,
            group: GroupId,
            src: ResourceSlice,
            dst: ResourceSlice,
            count: DimExpr,
        },
        Send {
            group: GroupId,
            peer: u32,
            src: ResourceSlice,
            count: DimExpr,
        },
        Recv {
            group: GroupId,
            peer: u32,
            dst: ResourceSlice,
            count: DimExpr,
        },
    }

    /// Type category of an op formal parameter.
    // traits: Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, Send, Sync
    pub enum ParamKind {
        Buffer {
            dtype: DType,
        },
        State,
        Dim,
        Const {
            dtype: DType,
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

    /// Provenance of the active [`VerifiedStepGraph`] selected by a resolved profile.
    // traits: Clone, Debug, Eq, PartialEq, Send, Sync
    pub enum ResolvedGraphSource {
        PackageDefault,
        File(PathBuf),
    }

    /// Extracts an existing op's current implementation and referenced modules from `base` into a
    /// self-contained [`OpPatch`] (for example, as a baseline fallback tile in `TileOp`).
    pub fn baseline_patch_for_op(base: &StepGraph, op_name: &str) -> Option<OpPatch>;

    /// Loads an [`OptRecipe`] from a `.toml` or `.json` file on disk.
    pub fn load_recipe_file(path: &Path) -> Result<OptRecipe, Diagnostic>;
}

/// Correctness verification corpora, `.logits` baseline recording/evaluation, and Span diffing.
pub mod verify {
    // --- Contracts & Entrypoints ---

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

    /// Verifies that raw `f32` logits are strictly bit-identical (`to_bits()` equality, `noise == 0`)
    /// across `bs = 1`, `bs = mixed_batch_size`, and reversed-order `bs = mixed_batch_size` on both
    /// multi-token prompt ingestion and single-token autoregressive step paths.
    pub fn evaluate_batch_invariant(side: &mut dyn LogitsRunner, prompts: &[&[u32]], config: &BatchInvariantConfig) -> Result<BatchInvariantReport, Diagnostic>;

    /// Evaluates candidate `side` via teacher-forcing against frozen `baseline`.
    pub fn evaluate_logits(side: &mut dyn LogitsRunner, baseline: &LogitsBaseline, config: &LogitsEvalConfig) -> Result<LogitsEvalReport, Diagnostic>;

    /// Loads one of the two built-in fixed-SHA-256 standard corpora (`Smoke` = 16, `Standard` = 96).
    pub fn load_builtin_corpus(tier: CorpusTier) -> Result<Corpus, Diagnostic>;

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

    /// Serializes and writes a validated [`LogitsBaseline`] to `path` in `.logits` binary format,
    /// returning the lowercase 64-hex SHA-256 digest of the written file.
    pub fn write_logits_baseline(path: &Path, baseline: &LogitsBaseline) -> Result<String, Diagnostic>;

    // --- Core Types & Descriptors ---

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

    /// Diagnostic details identifying the exact first diverging call/span.
    // traits: Clone, Debug, PartialEq, Serialize, Deserialize, Send, Sync
    pub struct DivergingSpanDetail {
        pub boundary_index: usize,
        pub a_call_range: Range<usize>,
        pub b_call_range: Range<usize>,
        pub a_ops: Vec<String>,
        pub b_ops: Vec<String>,
        pub b_entries: Vec<String>,
        pub isolated_replay_confirmed: bool,
        pub isolated_resources: Vec<ResourceDiffMetrics>,
        pub cumulative_resources: Vec<ResourceDiffMetrics>,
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

    // --- Typed IDs, Constants & Errors ---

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
}

/// Benchmarking suite, JSONL step-trace I/O, workload synthesis, and objective CUPTI profiling.
pub mod bench {
    // --- Contracts & Entrypoints ---

    /// Abstract benchmark execution side implemented by GPU drivers in `veriengine-cli` and synthetic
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

    /// Runs the in-situ benchmark protocol for op-level `candidates` over `side`.
    pub fn run_bench_suite<S: BenchSide>(side: &mut S, workload: &WorkloadSpec, candidates: &[(String, OpCandidate)], config: &BenchConfig) -> Result<(BenchSuiteReport, VerifiedStepGraph), Diagnostic>;

    /// Synthesizes a weighted [`WorkloadSpec`] from recorded [`StepTraceRow`] observations and
    /// computes its `fidelity` self-check directly from the trace's observed `step_us`.
    pub fn synthesize_workload(rows: &[StepTraceRow], source_trace_bytes: Option<&[u8]>, config: &WorkloadSynthConfig) -> Result<WorkloadSpec, Diagnostic>;

    // --- Core Types & Descriptors ---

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

    /// Pure-CPU kernel execution record (decoupled from `veriengine-cuda` so analysis runs on any host).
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

    /// One contiguous inclusive `when` shape tile produced by the minimal `when`-interval solver.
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

    /// Serializes a [`WorkloadSpec`] to deterministic TOML text.
    pub fn format_workload_toml(spec: &WorkloadSpec) -> Result<String, Diagnostic>;

    /// Parses a `workload.toml` string strictly.
    pub fn parse_workload_toml(raw: &str, subject: &str) -> Result<WorkloadSpec, Diagnostic>;

    /// Reads back all [`StepTraceRow`] records written to a JSONL step-trace file.
    pub fn read_step_trace(path: &Path) -> Result<Vec<StepTraceRow>, Diagnostic>;
}
