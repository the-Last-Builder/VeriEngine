#![forbid(unsafe_code)]
//! # `vericache` — Clean-Slate Multi-Arena 4-Tier Verified KV Cache Facade
//!
//! `vericache` sits above the formally verified `vericache-core`, `vericache-transfer`,
//! `vericache-kernel`, and `vericache-foundation` crates with **zero `unsafe`** and
//! **zero generics** on its core runtime types:
//!
//! - **Pure-mechanism [`VeriCache`] core**: `'static + Send`, multi-arena (distinct fixed
//!   block sizes sharing one CUDA / `io_uring` / RDMA base), strictly O(1) non-blocking
//!   allocation/freeze/pin/eviction/transfer primitives, lifetime-pinned [`EventFence`]s,
//!   and multi-consumer [`EventCursor`] change feeds.
//! - **Anonymous writable [`MutBlock`] + shared [`BlockRef`]**: native OS `malloc`/`free`
//!   semantics alongside content-addressed zero-copy shared caching and Observed Reclamation.
//! - **Composable [`ManagedCache`] & 2-hop [`StagePipeline`]**: built strictly over
//!   [`VeriCache`] public primitives for default LRU eviction, cascading watermarks,
//!   noisy-neighbor-safe inbound peer admission, and zero-catalog-pollution NVMe->DRAM->GPU staging.

pub mod cache;
pub mod config;
pub mod error;
pub mod handles;
pub mod managed;
pub mod transport;
pub mod types;

pub use cache::{ArenaView, VeriCache};
pub use config::{
    ArenaConfig, CacheConfig, DEFAULT_EVENT_RING_CAP, DEFAULT_VERSION_QUOTA, DramTierConfig,
    ExternalDeviceSlab, ExternalHostSlab, GpuBacking, GpuDeviceConfig, GpuTierConfig, HostBacking,
    HostPinning, NodeRuntime, NvmeBacking, NvmeHubConfig, NvmeTierConfig, PeerInfo, PeerLink,
    PeerState, RdmaHubConfig,
};
pub use error::{CacheError, Subsystem};
pub use handles::{
    BlockRef, CacheCounters, CacheEvent, CopyOutcome, EventCursor, EventReadResult, EvictMode,
    EvictOutcome, FetchSource, FinishMutError, FreeFence, FreezeOutcome, HostSlabRegion,
    InFlightMut, InboundFetch, MutBlock, PollReport, PullHandle, PullPoll, ResidentEntry,
    SubmitMode, TierStats, TransferOpts,
};
pub use managed::{
    CascadeTiering, DefaultInboundPolicy, DefaultManagedCache, DemoteMode, EvictionPolicy,
    InboundDecision, InboundPeerPolicy, LruEviction, ManagedCache, PeerLocator, ProbeAllPeers,
    SpillWatermark, StageCompletion, StageConfig, StageId, StageLaunch, StagePipeline, StageTarget,
    TieringPolicy,
};
pub use transport::{PeerTransport, TcpTransport};
pub use types::{
    ArenaId, BlockPresence, BlockState, DataDomain, DeviceAddr, EventFence, ExternalStream,
    HitSource, HostAddr, ObjectKey, PeerId, Readiness, SealMode, StreamId, SyncToken, TierKind,
    TierMask, TransferId, VersionId,
};

/// Internal debugging re-exports gated strictly behind the opt-in `internals` Cargo feature.
#[cfg(feature = "internals")]
pub mod internals {
    pub use vericache_core::engine::CacheEngine;
    pub use vericache_core::spec::{FrameId, Ticket, TierId};
}
