#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

//! Pure-CPU byte-level state pool backed by [`vericache::PageLedger`], deterministic radix
//! prefix index, and domain-separated key derivation.
//!
//! This crate manages opaque persistent inference state (`Paged`, `PerSeq`, and `Fixed`
//! byte specifications) strictly on the host without touching CUDA or wall-clock time.

pub mod keys;
pub mod pool;
pub mod prefix;
pub mod spec;

pub use keys::{
    DistributedKeyContext, FetchedBlob, KeyNamespace, PrefixHasher, VERICACHE_FRAME_ALIGN,
    align_frame_size, chunk_count, fetch_host_blob, layout_fingerprint,
    layout_fingerprint_with_sharding, prefix_hash, probe_local, publish_host_blob,
    recommended_frame_size,
};
pub use pool::{
    Checkpoint, CopyPlan, Denied, HydrateResult, Lease, NULL_SLOT_ID, OwnedSlot, PageNode, Pool,
    PoolConfig, PoolError, PoolStats,
};
pub use prefix::{PrefixIndex, PrefixMatch};
pub use spec::{PAGE_PLANE_ALIGN, PagedFrameLayout, PagedPlaneLayout, StateShard, StateSpec};
pub use vericache::{
    ComputeStreamId, ComputeSyncToken, EventFence, HitLocation, ObjectKey, PageLease, PageLedger,
    ReadHit, ReapSummary,
};
