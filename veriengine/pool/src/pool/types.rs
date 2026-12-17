//! Pool configuration, statistics, error types, copy plans, and hydration results.

use std::collections::BTreeSet;
use std::fmt;
use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};
use vericache::{BlockRef, CacheError, EventFence, TierKind};

use crate::spec::StateSpec;

use super::Lease;

/// Permanently reserved slot index used by kernels for invalid or padded rows.
///
/// Slot `0` is never leased to any active sequence (enforced via `reserved_prefix_blocks = 1`
/// on `PER_SEQ_ARENA`).
pub const NULL_SLOT_ID: u32 = 0;

#[derive(Deserialize)]
struct PoolConfigWire {
    total_pages: u32,
    tokens_per_page: u32,
    total_slots: u32,
    has_per_seq: bool,
}

impl TryFrom<PoolConfigWire> for PoolConfig {
    type Error = PoolError;

    fn try_from(wire: PoolConfigWire) -> Result<Self, Self::Error> {
        Self::new(
            wire.total_pages,
            wire.tokens_per_page,
            wire.total_slots,
            wire.has_per_seq,
        )
    }
}

/// Fixed-capacity configuration for a single-device active state pool.
///
/// Invariants are enforced once at construction (and deserialization) so callers cannot observe
/// `tokens_per_page == 0`, an empty unpaged/no-per-seq pool, or `has_per_seq` with `< 2` slots.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "PoolConfigWire")]
pub struct PoolConfig {
    /// Total number of physical pages managed in `PAGED_ARENA` (`0` for unpaged pools).
    total_pages: u32,
    /// Number of tokens stored per physical page (`>= 1`).
    tokens_per_page: NonZeroU32,
    /// Total physical per-sequence slots (`0..total_slots`) in [`crate::PER_SEQ_ARENA`],
    /// including permanently reserved slot `0`.
    total_slots: u32,
    /// Whether this pool allocates an exclusive per-sequence slot for each active sequence.
    has_per_seq: bool,
}

impl PoolConfig {
    /// Creates and validates an explicit pool configuration.
    pub fn new(
        total_pages: u32,
        tokens_per_page: u32,
        total_slots: u32,
        has_per_seq: bool,
    ) -> Result<Self, PoolError> {
        if total_pages == 0 && !has_per_seq {
            return Err(PoolError::InvalidConfig {
                detail: "total_pages must be >= 1 when has_per_seq is false, got 0".to_owned(),
            });
        }
        let tokens_per_page =
            NonZeroU32::new(tokens_per_page).ok_or_else(|| PoolError::InvalidConfig {
                detail: "tokens_per_page must be >= 1, got 0".to_owned(),
            })?;
        if has_per_seq && total_slots < 2 {
            return Err(PoolError::InvalidConfig {
                detail: format!(
                    "has_per_seq requires total_slots >= 2 (slot 0 is permanently reserved), got {total_slots}"
                ),
            });
        }
        Ok(Self {
            total_pages,
            tokens_per_page,
            total_slots,
            has_per_seq,
        })
    }

    /// Derives a pool configuration from registered [`StateSpec`] declarations.
    ///
    /// All [`StateSpec::Paged`] entries must share the same `tokens_per_page`.
    pub fn from_specs(
        specs: &[StateSpec],
        total_pages: u32,
        total_slots: u32,
    ) -> Result<Self, PoolError> {
        if specs.is_empty() {
            return Err(PoolError::InvalidConfig {
                detail: "state specs must not be empty".to_owned(),
            });
        }
        let mut tokens_per_page: Option<u32> = None;
        let mut has_per_seq = false;
        let mut seen_names = BTreeSet::new();

        for spec in specs {
            spec.validate()?;
            if !seen_names.insert(spec.name().to_owned()) {
                return Err(PoolError::InvalidSpec {
                    name: spec.name().to_owned(),
                    detail: "duplicate state name".to_owned(),
                });
            }
            match *spec {
                StateSpec::Paged {
                    tokens_per_page: tpp,
                    ..
                } => {
                    if let Some(existing) = tokens_per_page {
                        if existing != tpp {
                            return Err(PoolError::InvalidSpec {
                                name: spec.name().to_owned(),
                                detail: format!(
                                    "mismatched tokens_per_page: expected {existing}, got {tpp}"
                                ),
                            });
                        }
                    } else {
                        tokens_per_page = Some(tpp);
                    }
                }
                StateSpec::PerSeq { .. } => {
                    has_per_seq = true;
                }
            }
        }

        if tokens_per_page.is_some() && total_pages == 0 {
            return Err(PoolError::InvalidConfig {
                detail: "total_pages must be >= 1 when any Paged state is declared, got 0"
                    .to_owned(),
            });
        }
        if tokens_per_page.is_none() && !has_per_seq {
            return Err(PoolError::InvalidConfig {
                detail: "state specs must include at least one Paged or PerSeq state to construct a Pool".to_owned(),
            });
        }

        let effective_pages = if tokens_per_page.is_some() {
            total_pages
        } else {
            0
        };
        let effective_slots = if has_per_seq { total_slots } else { 0 };
        let tpp = tokens_per_page.unwrap_or(1);
        Self::new(effective_pages, tpp, effective_slots, has_per_seq)
    }

    /// Validates capacity and slot reservation invariants (always `Ok(())` for constructed configs).
    pub fn validate(&self) -> Result<(), PoolError> {
        if self.total_pages == 0 && !self.has_per_seq {
            return Err(PoolError::InvalidConfig {
                detail: "total_pages must be >= 1 when has_per_seq is false, got 0".to_owned(),
            });
        }
        if self.has_per_seq && self.total_slots < 2 {
            return Err(PoolError::InvalidConfig {
                detail: format!(
                    "has_per_seq requires total_slots >= 2 (slot 0 is permanently reserved), got {}",
                    self.total_slots
                ),
            });
        }
        Ok(())
    }

    /// Total number of physical pages managed in `PAGED_ARENA` (`0` for unpaged pools).
    pub const fn total_pages(&self) -> u32 {
        self.total_pages
    }

    /// Number of tokens stored per physical page (guaranteed `>= 1`).
    pub const fn tokens_per_page(&self) -> u32 {
        self.tokens_per_page.get()
    }

    /// Total physical per-sequence slots (`0..total_slots`), including reserved slot `0`.
    pub const fn total_slots(&self) -> u32 {
        self.total_slots
    }

    /// Whether this pool allocates an exclusive per-sequence slot for each active sequence.
    pub const fn has_per_seq(&self) -> bool {
        self.has_per_seq
    }

    /// Number of rentable per-sequence slots (excluding permanently reserved slot `0`).
    pub const fn usable_slots(&self) -> u32 {
        if self.has_per_seq {
            self.total_slots.saturating_sub(1)
        } else {
            0
        }
    }
}

/// Snapshot of backing `VeriCache` paged and per-sequence arena capacities.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolStats {
    pub total_pages: usize,
    pub free_pages: usize,
    pub usable_slots: usize,
    pub free_slots: usize,
    pub quarantined_slots: usize,
}

/// Explicit capacity denial reasons returned by allocation primitives.
#[must_use]
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Denied {
    /// Request fits in an empty pool, but currently active leases, pinned checkpoints, or
    /// fenced in-flight pages/slots occupy the required capacity.
    Busy {
        needed_pages: usize,
        free_pages: usize,
        needed_slots: usize,
        free_slots: usize,
        quarantined_slots: usize,
    },
    /// Request exceeds the physical capacity of the pool even when completely empty.
    ExceedsPool {
        requested_pages: usize,
        total_pages: usize,
        needed_slots: usize,
        usable_slots: usize,
    },
}

impl fmt::Display for Denied {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Denied::Busy {
                needed_pages,
                free_pages,
                needed_slots,
                free_slots,
                quarantined_slots,
            } => write!(
                f,
                "pool busy: needed {needed_pages} pages ({free_pages} free) and {needed_slots} slots ({free_slots} free, {quarantined_slots} quarantined)"
            ),
            Denied::ExceedsPool {
                requested_pages,
                total_pages,
                needed_slots,
                usable_slots,
            } => write!(
                f,
                "request exceeds pool capacity: requested {requested_pages} pages (total {total_pages}) and {needed_slots} slots (usable {usable_slots})"
            ),
        }
    }
}

impl std::error::Error for Denied {}

/// Errors surfaced by persistent state pool allocation, lease operations, and key derivation.
#[must_use]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PoolError {
    InvalidConfig {
        detail: String,
    },
    InvalidSpec {
        name: String,
        detail: String,
    },
    InvalidShard {
        detail: String,
    },
    Denied(Denied),
    PoolMismatch {
        expected_pool: u64,
        actual_pool: u64,
    },
    FrozenPosition {
        pos: usize,
        frozen_tokens: usize,
    },
    OutOfBounds {
        pos: usize,
        capacity_tokens: usize,
    },
    InvalidLength {
        detail: String,
    },
    PerSeqTruncationForbidden {
        requested_len: usize,
        exact_len: usize,
    },
    CacheBridge {
        detail: String,
    },
}

impl From<Denied> for PoolError {
    fn from(denied: Denied) -> Self {
        PoolError::Denied(denied)
    }
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PoolError::InvalidConfig { detail } => write!(f, "invalid pool config: {detail}"),
            PoolError::InvalidSpec { name, detail } => {
                write!(f, "invalid state spec `{name}`: {detail}")
            }
            PoolError::InvalidShard { detail } => write!(f, "invalid state shard: {detail}"),
            PoolError::Denied(d) => write!(f, "{d}"),
            PoolError::PoolMismatch {
                expected_pool,
                actual_pool,
            } => write!(
                f,
                "handle belongs to different pool: expected pool {expected_pool}, got {actual_pool}"
            ),
            PoolError::FrozenPosition { pos, frozen_tokens } => write!(
                f,
                "cannot write frozen token position {pos} (frozen prefix covers 0..{frozen_tokens})"
            ),
            PoolError::OutOfBounds {
                pos,
                capacity_tokens,
            } => write!(
                f,
                "token position {pos} out of bounds for lease capacity {capacity_tokens}"
            ),
            PoolError::InvalidLength { detail } => write!(f, "invalid token length: {detail}"),
            PoolError::PerSeqTruncationForbidden {
                requested_len,
                exact_len,
            } => write!(
                f,
                "cannot truncate checkpoint with per-sequence state: expected exact length {exact_len}, got {requested_len}"
            ),
            PoolError::CacheBridge { detail } => write!(f, "cache bridge error: {detail}"),
        }
    }
}

impl std::error::Error for PoolError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            PoolError::Denied(denied) => Some(denied),
            _ => None,
        }
    }
}

pub(super) fn is_tier_full(err: &CacheError) -> bool {
    matches!(err, CacheError::TierFull { .. })
}

pub(crate) fn map_cache_err(err: CacheError) -> PoolError {
    PoolError::CacheBridge {
        detail: err.to_string(),
    }
}

/// Pure-data device copy, zero-fill, and stream-wait plan emitted by pool state transitions.
#[must_use]
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CopyPlan {
    /// Device-to-device full-page copies `(src_page_id, dst_page_id)` (e.g., partial tail pages).
    pub page_copies: Vec<(u32, u32)>,
    /// Device-to-device per-sequence slot copy `(src_slot_id, dst_slot_id)`.
    pub slot_copy: Option<(u32, u32)>,
    /// Freshly allocated per-sequence slot IDs that must be zero-initialized before compute.
    pub zero_slots: Vec<u32>,
    /// Lifetime-pinned GPU stream-event fences that the transfer stream must wait on
    /// (`cuStreamWaitEvent`) before reading any in-flight source page or slot in this plan.
    #[serde(skip)]
    pub wait_events: Vec<EventFence>,
    /// Source [`BlockRef`]s pinned for the duration of executing this plan so source pages/slots
    /// remain immune to eviction until D2D copies finish.
    #[serde(skip)]
    pub pinned_sources: Vec<BlockRef>,
}

impl CopyPlan {
    /// Returns `true` when no copies, zero-fills, or stream waits are required.
    pub fn is_empty(&self) -> bool {
        self.page_copies.is_empty()
            && self.slot_copy.is_none()
            && self.zero_slots.is_empty()
            && self.wait_events.is_empty()
    }
}

/// Output of `Pool::hydrate_from_cache`, combining local prefix reuse and multi-tier
/// `VeriCache` promotion across `PAGED_ARENA` and `PER_SEQ_ARENA` into a
/// compute-ready [`Lease`].
#[must_use]
#[derive(Debug)]
pub struct HydrateResult {
    pub lease: Lease,
    pub copy_plan: CopyPlan,
    /// Total prefix tokens populated (`local_prefix_pages * tpp + cache_hit_pages * tpp`
    /// plus any local partial tail, or exact length for unpaged per-sequence hits).
    pub hydrated_tokens: usize,
    /// Number of full pages reused zero-copy from `local_prefix`.
    pub local_prefix_pages: usize,
    /// Number of additional full pages promoted/pinned from `VeriCache`.
    pub cache_hit_pages: usize,
    /// Per-page local tier observed prior to promoting each cache hit page.
    pub hit_tiers: Vec<Option<TierKind>>,
    /// Tier from which the per-sequence state slot was hydrated, if any.
    pub per_seq_hit_tier: Option<TierKind>,
}
