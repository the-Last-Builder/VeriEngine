#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]

//! Pure-CPU byte-level state pool, deterministic radix prefix index, and
//! [`vericache`] public-facade bridge.
//!
//! This crate manages opaque persistent inference state (`Paged`, `PerSeq`, and
//! `Fixed` byte specifications) without touching CUDA or wall-clock time.

pub mod bridge;
pub mod pool;
pub mod prefix;
pub mod spec;

pub use bridge::{
    FetchedBlob, KeyNamespace, PrefixHasher, VERICACHE_FRAME_ALIGN, align_frame_size, chunk_count,
    fetch_gpu_pipelined, fetch_host_blob, layout_fingerprint, prefix_hash, probe_local,
    publish_host_blob, publish_host_write_batch, recommended_frame_size,
};
pub use pool::{
    Checkpoint, CopyPlan, Denied, FrozenNode, Hydrating, Lease, NULL_SLOT_ID, OwnedSlot, Pool,
    PoolConfig, PoolError, PoolStats,
};
pub use prefix::{PrefixIndex, PrefixMatch};
pub use spec::{StateShard, StateSpec};
