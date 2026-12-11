//! Pure-CPU `VeriCache` HostDram simulation helpers for offline policy replay and property tests.
//!
//! Confines direct `VeriCache` construction, eviction, and reclamation inside `makos-pool` so
//! downstream policy crates run on the real `VeriCache` engine with strict `1 page = 1 frame`
//! alignment while honoring `clippy.toml` redlines against direct `VeriCache` calls.

use vericache::{
    ArenaConfig, ArenaId, CacheConfig, CacheError, DramTierConfig, EvictMode, HostBacking,
    HostPinning, TierKind, VeriCache,
};

use crate::keys::{recommended_frame_size, recommended_per_seq_frame_size};
use crate::pool::PoolError;
use crate::spec::{PAGED_ARENA, PER_SEQ_ARENA, StateSpec};

/// Configuration for opening a pure-CPU HostDram `VeriCache` instance matching a set of
/// [`StateSpec`] declarations.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuSimCacheConfig {
    /// Total HostDram blocks in [`PAGED_ARENA`] (strict `1 page = 1 frame`).
    pub paged_blocks: u32,
    /// Optional HostDram blocks in [`PER_SEQ_ARENA`] (slot `0` reserved; requires `>= 2` when `PerSeq` specs exist).
    pub per_seq_blocks: u32,
    /// Version quota for the simulated cache instance.
    pub version_quota: u64,
}

impl CpuSimCacheConfig {
    /// Creates a pure-CPU simulation cache configuration.
    pub const fn new(paged_blocks: u32, per_seq_blocks: u32) -> Self {
        Self {
            paged_blocks,
            per_seq_blocks,
            version_quota: 1 << 20,
        }
    }
}

/// Opens a pure-CPU `VeriCache` backed by owned aligned HostDram arenas sized directly from
/// `specs` via [`recommended_frame_size`] and [`recommended_per_seq_frame_size`].
pub fn open_cpu_sim_cache(
    specs: &[StateSpec],
    config: &CpuSimCacheConfig,
) -> Result<VeriCache, PoolError> {
    if specs.is_empty() {
        return Err(PoolError::InvalidConfig {
            detail: "state specs must not be empty".to_owned(),
        });
    }
    let has_paged = specs.iter().any(|s| matches!(s, StateSpec::Paged { .. }));
    let has_per_seq = specs.iter().any(|s| matches!(s, StateSpec::PerSeq { .. }));
    if !has_paged && !has_per_seq {
        return Err(PoolError::InvalidConfig {
            detail: "state specs must include at least one Paged or PerSeq state".to_owned(),
        });
    }

    let mut arenas = Vec::new();
    if has_paged {
        let frame_size = recommended_frame_size(specs)?;
        arenas.push(ArenaConfig {
            id: PAGED_ARENA,
            name: "paged".to_owned(),
            block_size: frame_size,
            reserved_prefix_blocks: 0,
            gpu: None,
            dram: Some(DramTierConfig {
                num_blocks: config.paged_blocks.max(1),
                backing: HostBacking::Owned { alignment: 4096 },
                pinning: HostPinning::None,
                rdma_capable: false,
            }),
            nvme: None,
        });
    }
    if has_per_seq {
        let slot_size =
            recommended_per_seq_frame_size(specs)?.ok_or_else(|| PoolError::InvalidConfig {
                detail: "missing PerSeq frame size for PerSeq state specs".to_owned(),
            })?;
        arenas.push(ArenaConfig {
            id: PER_SEQ_ARENA,
            name: "per_seq".to_owned(),
            block_size: slot_size,
            reserved_prefix_blocks: 1,
            gpu: None,
            dram: Some(DramTierConfig {
                num_blocks: config.per_seq_blocks.max(2),
                backing: HostBacking::Owned { alignment: 4096 },
                pinning: HostPinning::None,
                rdma_capable: false,
            }),
            nvme: None,
        });
    }
    let cfg = CacheConfig::multi_arena(0, arenas).with_version_quota(config.version_quota.max(1));
    VeriCache::open(cfg).map_err(|err| PoolError::CacheBridge {
        detail: err.to_string(),
    })
}

/// Evicts up to `max_evict` cold (unpinned) HostDram blocks in `arena` (oldest snapshot order)
/// and immediately reclaims retired blocks, returning the number of evicted blocks.
pub fn evict_cold_cpu_dram(cache: &mut VeriCache, arena: ArenaId, max_evict: usize) -> usize {
    if max_evict == 0 {
        let _ = cache.reclaim(arena, TierKind::Dram, 64);
        return 0;
    }
    let mut entries = Vec::new();
    cache.snapshot_resident(arena, TierKind::Dram, &mut entries);
    let mut evicted = 0usize;
    for entry in entries {
        if evicted >= max_evict {
            break;
        }
        if cache
            .evict(arena, entry.key, TierKind::Dram, EvictMode::IfUnpinned)
            .is_ok()
        {
            evicted += 1;
        }
    }
    let _ = cache.reclaim(arena, TierKind::Dram, max_evict.max(64));
    evicted
}

/// Cleanly shuts down a pure-CPU simulation `VeriCache` instance.
pub fn close_cpu_sim_cache(cache: VeriCache) -> Result<(), CacheError> {
    cache.shutdown()
}
