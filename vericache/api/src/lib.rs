#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unreachable,
        clippy::dbg_macro,
        clippy::print_stdout,
    )
)]

//! Safe, deterministic multi-arena 4-tier storage facade over the formally verified
//! `vericache-tokens`, `vericache-kernel`, and `vericache-drivers` stack.
//!
//! All safety-critical state (slot lifecycle, lease refcounting via move-only tickets,
//! timeline/event-fence reclamation, tenant catalog isolation, `ValueCertificate` provenance,
//! `ReadOnlySlab` bounds, and Type-2B RDMA memory window revocation) is enforced inside the
//! dual-SMT (`Z3 ∧ CVC5`) verified lower layers. This crate adds a pure-CPU `#![forbid(unsafe_code)]`
//! Sans-IO staging/eviction/quota controller and zero-CUDA-in-`Drop` RAII handles.

mod cache;
mod config;
mod handles;
mod policy;
mod staging;
mod types;

pub use cache::VeriCache;
pub use config::{
    ArenaConfig, CacheConfig, DramTierConfig, GpuBacking, GpuDeviceConfig, GpuTierConfig,
    HostBacking, HostPinning, NvmeBacking, NvmeHubConfig, NvmeTierConfig, PolicyConfig,
    RdmaHubConfig, RoSlabBacking, RoSlabConfig, TenantQuota,
};
pub use handles::{BlockRef, EventFence, MutBlock, PullHandle, StageHandle};
pub use types::{
    ArenaId, BlockPresence, BlockState, CacheError, CopyOutcome, EvictMode, FreeFence,
    FreezeOutcome, ObjectKey, PeerEndpoint, PeerId, PollReport, Readiness, ResidentEntry, SealMode,
    SlabId, StageStatus, StreamId, SubRange, SyncToken, TenantId, TierKind, TierMask, TierStats,
    TransferOpts, VersionId,
};
pub use vericache_drivers::{
    DeviceAddr, DmaKeepAlive, ExternalDeviceSlab, ExternalHostSlab, ExternalStream, HostAddr,
    QpEndpointFrame, TcpChannel,
};
pub use vericache_kernel::rdma::wire_cap::{
    CapWireFrame, GrantCapFrame, ReleaseCapFrame, RevokeFenceFrame,
};
