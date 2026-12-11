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

//! Pure-CPU byte-level state pool backed directly by [`vericache::VeriCache`], deterministic
//! radix prefix index, and domain-separated key derivation.
//!
//! This crate manages opaque persistent dynamic inference state (`Paged` and `PerSeq`
//! byte specifications) strictly on the host without touching CUDA or wall-clock time.

pub mod keys;
pub mod pool;
pub mod prefix;
pub mod sim_cache;
pub mod spec;

pub use keys::{
    DistributedKeyContext, KeyNamespace, PrefixHasher, VERICACHE_FRAME_ALIGN, align_frame_size,
    layout_fingerprint, layout_fingerprint_with_sharding, prefix_hash, probe_local,
    recommended_frame_size, recommended_per_seq_frame_size,
};
pub use pool::{
    Checkpoint, CopyPlan, Denied, HydrateResult, Lease, NULL_SLOT_ID, PageNode, Pool, PoolConfig,
    PoolError, PoolStats,
};
pub use prefix::{PrefixIndex, PrefixMatch};
pub use sim_cache::{
    CpuSimCacheConfig, close_cpu_sim_cache, evict_cold_cpu_dram, open_cpu_sim_cache,
};
pub use spec::{
    PAGE_PLANE_ALIGN, PAGED_ARENA, PER_SEQ_ARENA, PagedFrameLayout, PagedPlaneLayout,
    PerSeqFrameLayout, PerSeqPlaneLayout, StateShard, StateSpec,
};
pub use vericache::{
    ArenaId, BlockPresence, BlockRef, BlockState, CascadeTiering, DataDomain, DefaultInboundPolicy,
    DemoteMode, EventFence, EvictionPolicy, HitSource, InboundDecision, InboundFetch,
    InboundPeerPolicy, LruEviction, ObjectKey, PeerId, PeerInfo, PeerLocator, PollReport,
    ProbeAllPeers, Readiness, ResidentEntry, SpillWatermark, StreamId, SyncToken, TierKind,
    TierMask, TierStats, TieringPolicy, VeriCache,
};
