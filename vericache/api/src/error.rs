//! Structured, attributable error taxonomy for [`crate::VeriCache`] and [`crate::ManagedCache`].

use std::fmt;

use vericache_core::spec::{
    ArenaId, BACKEND_CUDA, BACKEND_HOST, BACKEND_NVME, BACKEND_RDMA, CoreError, ObjectKey,
};

use crate::types::{PeerId, TierKind};

/// Hardware or transport subsystem blamed for a backend or queue error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Subsystem {
    Host,
    Cuda,
    Nvme,
    Rdma,
    Transport,
}

impl Subsystem {
    pub(crate) fn from_backend_kind(kind: u16) -> Self {
        match kind {
            BACKEND_HOST => Subsystem::Host,
            BACKEND_CUDA => Subsystem::Cuda,
            BACKEND_NVME => Subsystem::Nvme,
            BACKEND_RDMA => Subsystem::Rdma,
            _ => Subsystem::Transport,
        }
    }
}

/// Unified, explicitly attributable error type returned by `VeriCache` and `ManagedCache`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CacheError {
    /// Target `(arena, tier)` has zero blocks in `ready_queue`.
    TierFull {
        arena: ArenaId,
        tier: TierKind,
        free: u32,
        draining: u32,
        pinned: u32,
        sealing: u32,
    },
    /// Key absent on required local tier or remote peer.
    NotFound { arena: ArenaId, key: ObjectKey },
    /// Resource currently busy (e.g., `write_mut_host` while an in-flight `LocalMut` transfer reads
    /// `src`, `remove_peer(force = false)` with active grants, or `StagePipeline` budget saturated).
    Busy { detail: String },
    /// Invalid caller argument, cross-cache handle/fence, alignment violation, overlapping NVMe
    /// device range, or illegal 1-hop tier pair.
    InvalidArgument { detail: String },
    /// Tier not configured on arena, GDR unavailable, or hardware Cargo feature not compiled.
    Unsupported { detail: String },
    /// Transient hardware queue saturation (`io_uring` SQ/CQ, RDMA QP/MW bind budget, CUDA event ring).
    QueueFull {
        subsystem: Subsystem,
        detail: String,
    },
    /// Monotonic `VersionId` or timeline sequence space exhausted.
    SequenceExhausted,
    /// Remote peer transport or RDMA QP faulted / disconnected.
    PeerFault { peer: PeerId, detail: String },
    /// Underlying driver/kernel error (`errno` / `CUresult` / `ibv_wc_status`).
    Backend {
        subsystem: Subsystem,
        code: i32,
        detail: String,
    },
    /// Initialization or storage attachment failure.
    Init { detail: String },
}

impl CacheError {
    #[inline]
    pub fn is_tier_full(&self) -> bool {
        matches!(self, CacheError::TierFull { .. })
    }

    #[inline]
    pub fn is_transient(&self) -> bool {
        matches!(
            self,
            CacheError::TierFull { .. } | CacheError::QueueFull { .. } | CacheError::Busy { .. }
        )
    }

    #[inline]
    pub fn is_peer_fault(&self) -> bool {
        matches!(self, CacheError::PeerFault { .. })
    }

    pub(crate) fn from_core(err: CoreError, context: &str) -> Self {
        match err {
            CoreError::InvalidArgument => CacheError::InvalidArgument {
                detail: format!("{context}: invalid argument"),
            },
            CoreError::UnsupportedTier => CacheError::Unsupported {
                detail: format!("{context}: unsupported or unconfigured tier"),
            },
            CoreError::CapacityExhausted => CacheError::QueueFull {
                subsystem: Subsystem::Host,
                detail: format!("{context}: capacity exhausted"),
            },
            CoreError::WouldConflict => CacheError::Busy {
                detail: format!("{context}: frame or lease conflict"),
            },
            CoreError::SequenceExhausted => CacheError::SequenceExhausted,
            CoreError::Miss => CacheError::InvalidArgument {
                detail: format!("{context}: object or frame miss"),
            },
            CoreError::StaleReplica => CacheError::Busy {
                detail: format!("{context}: stale replica version"),
            },
            CoreError::Backend { kind, code } => CacheError::Backend {
                subsystem: Subsystem::from_backend_kind(kind),
                code,
                detail: format!("{context}: backend error code {code}"),
            },
        }
    }
}

impl From<transfer::host::HostError> for CacheError {
    fn from(err: transfer::host::HostError) -> Self {
        CacheError::Backend {
            subsystem: Subsystem::Host,
            code: err.0,
            detail: format!("host slab error ({})", err.0),
        }
    }
}

#[cfg(feature = "cuda")]
impl From<transfer::cuda::CudaError> for CacheError {
    fn from(err: transfer::cuda::CudaError) -> Self {
        CacheError::Backend {
            subsystem: Subsystem::Cuda,
            code: err.0,
            detail: format!("cuda driver error ({})", err.0),
        }
    }
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CacheError::TierFull {
                arena,
                tier,
                free,
                draining,
                pinned,
                sealing,
            } => write!(
                f,
                "tier full (arena={}, tier={tier:?}, free={free}, draining={draining}, pinned={pinned}, sealing={sealing})",
                arena.0
            ),
            CacheError::NotFound { arena, key } => {
                write!(f, "not found (arena={}, key={key:?})", arena.0)
            }
            CacheError::Busy { detail } => write!(f, "busy: {detail}"),
            CacheError::InvalidArgument { detail } => write!(f, "invalid argument: {detail}"),
            CacheError::Unsupported { detail } => write!(f, "unsupported: {detail}"),
            CacheError::QueueFull { subsystem, detail } => {
                write!(f, "queue full ({subsystem:?}): {detail}")
            }
            CacheError::SequenceExhausted => write!(f, "sequence space exhausted"),
            CacheError::PeerFault { peer, detail } => {
                write!(f, "peer {} fault: {detail}", peer.0)
            }
            CacheError::Backend {
                subsystem,
                code,
                detail,
            } => write!(f, "{subsystem:?} backend error ({code}): {detail}"),
            CacheError::Init { detail } => write!(f, "init error: {detail}"),
        }
    }
}

impl std::error::Error for CacheError {}
