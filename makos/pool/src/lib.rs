#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unreachable,
        clippy::fn_params_excessive_bools,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

//! Pure-CPU byte-level state pool backed directly by [`vericache::VeriCache`] and
//! domain-separated content-addressed key derivation.
//!
//! This crate manages opaque persistent dynamic inference state (`Paged` and `PerSeq`
//! byte specifications) strictly on the host without touching CUDA or wall-clock time.

pub mod keys;
pub mod pool;
pub mod sim_cache;
pub mod spec;

pub use keys::{
    DistributedKeyContext, KeyNamespace, MediaModality, MediaSpan, PrefixHasher,
    VERICACHE_FRAME_ALIGN, align_frame_size, layout_fingerprint, layout_fingerprint_with_sharding,
    prefix_hash, probe_local, recommended_frame_size, recommended_per_seq_frame_size,
};
pub use pool::{
    Checkpoint, CopyPlan, Denied, HydrateJob, HydrateRequest, HydrateResult, HydrateStep, Lease,
    NULL_SLOT_ID, PageNode, Pool, PoolConfig, PoolError, PoolStats, ScratchSnapshot, begin_hydrate,
    checkpoint_for_tenant, discard_per_seq_scratch, gather_ro_slab_rows, hydrate_for_tenant,
    poll_hydrate, restore_per_seq_scratch, retire_for_tenant, rewind_unsealed,
    snapshot_per_seq_scratch,
};
pub use sim_cache::{
    CpuSimCacheConfig, close_cpu_sim_cache, evict_cold_cpu_dram, open_cpu_sim_cache,
};
pub use spec::{
    PAGE_PLANE_ALIGN, PAGED_ARENA, PER_SEQ_ARENA, PagedFrameLayout, PagedPlaneLayout,
    PerSeqFrameLayout, PerSeqPlaneLayout, StateShard, StateSpec,
};
pub use vericache::{
    ArenaId, BlockPresence, BlockRef, BlockState, CacheError, EventFence, EvictMode, FreeFence,
    GrantCapFrame, MutBlock, ObjectKey, PeerEndpoint, PeerId, PolicyConfig, PollReport, PullHandle,
    Readiness, ResidentEntry, RevokeFenceFrame, RoSlabBacking, RoSlabConfig, SealMode, SlabId,
    StageHandle, StageStatus, StreamId, SubRange, SyncToken, TcpChannel, TenantId, TenantQuota,
    TierKind, TierMask, TierStats, TransferOpts, VeriCache, VersionId,
};
