//! Opaque byte-level state specifications and deterministic sharding arithmetic.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use serde::{Deserialize, Serialize};
use vericache::ArenaId;

use crate::keys::align_frame_size;
use crate::pool::PoolError;

/// Canonical `VeriCache` arena identifier for merged Page-First `StateSpec::Paged` frames.
pub const PAGED_ARENA: ArenaId = ArenaId(0);

/// Canonical `VeriCache` arena identifier for merged `StateSpec::PerSeq` recurrent frames.
///
/// Physical slot `0` is permanently reserved via `reserved_prefix_blocks = 1` for
/// [`crate::NULL_SLOT_ID`].
pub const PER_SEQ_ARENA: ArenaId = ArenaId(1);

/// Required per-plane starting byte alignment inside a merged Page-First physical frame.
///
/// 128 B satisfies both CUDA `cuTensorMapEncodeTiled` 16 B alignment and `SwizzleMode::B128`.
pub const PAGE_PLANE_ALIGN: u64 = 128;

/// Static byte offset and logical size of one `StateSpec::Paged` plane inside a merged frame.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PagedPlaneLayout {
    pub name: String,
    pub byte_offset: u64,
    pub logical_bytes: u64,
    pub bytes_per_token: u64,
}

/// Deterministic Page-First merged frame layout across all `StateSpec::Paged` planes of a model.
///
/// Every paged plane sharing `tokens_per_page` is packed in canonical sorted-name order at
/// [`PAGE_PLANE_ALIGN`] (128 B) boundaries inside one physical frame, and the total frame stride
/// `frame_size` is rounded up to 4096 B so every logical page maps 1:1 to a `VeriCache` frame.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PagedFrameLayout {
    pub tokens_per_page: u32,
    pub frame_size: usize,
    pub planes: BTreeMap<String, PagedPlaneLayout>,
}

impl PagedFrameLayout {
    /// Computes the canonical Page-First merged frame layout from a model's [`StateSpec`] list.
    ///
    /// Returns `Ok(None)` when `specs` contains no [`StateSpec::Paged`] entries (while still
    /// validating every entry and rejecting duplicate state names).
    pub fn from_specs(specs: &[StateSpec]) -> Result<Option<Self>, PoolError> {
        if specs.is_empty() {
            return Err(PoolError::InvalidConfig {
                detail: "state specs must not be empty".to_owned(),
            });
        }
        let mut seen_names = BTreeSet::new();
        let mut tokens_per_page: Option<u32> = None;
        let mut paged_specs: BTreeMap<String, (u64, u64)> = BTreeMap::new();

        for spec in specs {
            spec.validate()?;
            if !seen_names.insert(spec.name().to_owned()) {
                return Err(PoolError::InvalidSpec {
                    name: spec.name().to_owned(),
                    detail: "duplicate state name".to_owned(),
                });
            }
            if let StateSpec::Paged {
                name,
                bytes_per_token,
                tokens_per_page: tpp,
            } = spec
            {
                if let Some(existing) = tokens_per_page {
                    if existing != *tpp {
                        return Err(PoolError::InvalidSpec {
                            name: name.clone(),
                            detail: format!(
                                "mismatched tokens_per_page: expected {existing}, got {tpp}"
                            ),
                        });
                    }
                } else {
                    tokens_per_page = Some(*tpp);
                }
                let page_bytes = bytes_per_token
                    .checked_mul(u64::from(*tpp))
                    .ok_or_else(|| PoolError::InvalidSpec {
                        name: name.clone(),
                        detail: "bytes_per_page overflow".to_owned(),
                    })?;
                paged_specs.insert(name.clone(), (*bytes_per_token, page_bytes));
            }
        }

        let Some(tpp) = tokens_per_page else {
            return Ok(None);
        };

        let mut planes = BTreeMap::new();
        let mut cursor: u64 = 0;
        for (name, (bytes_per_token, logical_bytes)) in paged_specs {
            let offset =
                align_up_u64(cursor, PAGE_PLANE_ALIGN).ok_or_else(|| PoolError::InvalidSpec {
                    name: name.clone(),
                    detail: "merged paged frame offset overflow".to_owned(),
                })?;
            let end = offset
                .checked_add(logical_bytes)
                .ok_or_else(|| PoolError::InvalidSpec {
                    name: name.clone(),
                    detail: "merged paged frame byte length overflow".to_owned(),
                })?;
            cursor = align_up_u64(end, PAGE_PLANE_ALIGN).ok_or_else(|| PoolError::InvalidSpec {
                name: name.clone(),
                detail: "merged paged frame aligned size overflow".to_owned(),
            })?;
            planes.insert(
                name.clone(),
                PagedPlaneLayout {
                    name,
                    byte_offset: offset,
                    logical_bytes,
                    bytes_per_token,
                },
            );
        }

        let frame_size = align_frame_size(cursor)?;
        Ok(Some(Self {
            tokens_per_page: tpp,
            frame_size,
            planes,
        }))
    }
}

/// Static byte offset and logical size of one `StateSpec::PerSeq` plane inside a merged slot frame.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerSeqPlaneLayout {
    pub name: String,
    pub byte_offset: u64,
    pub logical_bytes: u64,
}

/// Deterministic merged frame layout across all `StateSpec::PerSeq` planes of a model.
///
/// Every per-sequence plane is packed in canonical sorted-name order at [`PAGE_PLANE_ALIGN`]
/// (128 B) boundaries inside one physical frame, and the total frame stride `frame_size` is
/// rounded up to 4096 B so every logical sequence slot maps 1:1 to a `VeriCache` frame in
/// [`PER_SEQ_ARENA`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerSeqFrameLayout {
    pub frame_size: usize,
    pub planes: BTreeMap<String, PerSeqPlaneLayout>,
}

impl PerSeqFrameLayout {
    /// Computes the canonical merged frame layout across all [`StateSpec::PerSeq`] entries.
    ///
    /// Returns `Ok(None)` when `specs` contains no [`StateSpec::PerSeq`] entries (while still
    /// validating every entry and rejecting duplicate state names).
    pub fn from_specs(specs: &[StateSpec]) -> Result<Option<Self>, PoolError> {
        if specs.is_empty() {
            return Err(PoolError::InvalidConfig {
                detail: "state specs must not be empty".to_owned(),
            });
        }
        let mut seen_names = BTreeSet::new();
        let mut per_seq_specs: BTreeMap<String, u64> = BTreeMap::new();

        for spec in specs {
            spec.validate()?;
            if !seen_names.insert(spec.name().to_owned()) {
                return Err(PoolError::InvalidSpec {
                    name: spec.name().to_owned(),
                    detail: "duplicate state name".to_owned(),
                });
            }
            if let StateSpec::PerSeq {
                name,
                bytes_per_seq,
            } = spec
            {
                per_seq_specs.insert(name.clone(), *bytes_per_seq);
            }
        }

        if per_seq_specs.is_empty() {
            return Ok(None);
        }

        let mut planes = BTreeMap::new();
        let mut cursor: u64 = 0;
        for (name, logical_bytes) in per_seq_specs {
            let offset =
                align_up_u64(cursor, PAGE_PLANE_ALIGN).ok_or_else(|| PoolError::InvalidSpec {
                    name: name.clone(),
                    detail: "merged per-seq frame offset overflow".to_owned(),
                })?;
            let end = offset
                .checked_add(logical_bytes)
                .ok_or_else(|| PoolError::InvalidSpec {
                    name: name.clone(),
                    detail: "merged per-seq frame byte length overflow".to_owned(),
                })?;
            cursor = align_up_u64(end, PAGE_PLANE_ALIGN).ok_or_else(|| PoolError::InvalidSpec {
                name: name.clone(),
                detail: "merged per-seq frame aligned size overflow".to_owned(),
            })?;
            planes.insert(
                name.clone(),
                PerSeqPlaneLayout {
                    name,
                    byte_offset: offset,
                    logical_bytes,
                },
            );
        }

        let frame_size = align_frame_size(cursor)?;
        Ok(Some(Self { frame_size, planes }))
    }
}

fn align_up_u64(value: u64, align: u64) -> Option<u64> {
    value.checked_add(align - 1).map(|v| (v / align) * align)
}

/// Opaque persistent state specification registered by a model package.
///
/// The pool tracks only byte sizes and page granularity; it has no knowledge of
/// tensor ranks, head counts, attention variants, or element types.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum StateSpec {
    /// Per-token page-allocated state (for example, paged attention or latent caches).
    Paged {
        name: String,
        bytes_per_token: u64,
        tokens_per_page: u32,
    },
    /// Fixed-size per-sequence state slot (for example, recurrent or convolutional state).
    PerSeq { name: String, bytes_per_seq: u64 },
    /// Model-global fixed-size persistent state.
    Fixed { name: String, bytes: u64 },
}

impl StateSpec {
    /// Returns the declared state identifier.
    pub fn name(&self) -> &str {
        match self {
            StateSpec::Paged { name, .. }
            | StateSpec::PerSeq { name, .. }
            | StateSpec::Fixed { name, .. } => name,
        }
    }

    /// Validates that dimensions are non-zero and do not overflow 64-bit byte counts.
    pub fn validate(&self) -> Result<(), PoolError> {
        if self.name().is_empty() {
            return Err(PoolError::InvalidSpec {
                name: String::new(),
                detail: "state name must not be empty".to_owned(),
            });
        }
        match self {
            StateSpec::Paged {
                name,
                bytes_per_token,
                tokens_per_page,
            } => {
                if *bytes_per_token == 0 {
                    return Err(PoolError::InvalidSpec {
                        name: name.clone(),
                        detail: "bytes_per_token must be >= 1, got 0".to_owned(),
                    });
                }
                if *tokens_per_page == 0 {
                    return Err(PoolError::InvalidSpec {
                        name: name.clone(),
                        detail: "tokens_per_page must be >= 1, got 0".to_owned(),
                    });
                }
                bytes_per_token
                    .checked_mul(u64::from(*tokens_per_page))
                    .ok_or_else(|| PoolError::InvalidSpec {
                        name: name.clone(),
                        detail: format!(
                            "bytes_per_page overflow for bytes_per_token={bytes_per_token}, tokens_per_page={tokens_per_page}"
                        ),
                    })?;
            }
            StateSpec::PerSeq {
                name,
                bytes_per_seq,
            } => {
                if *bytes_per_seq == 0 {
                    return Err(PoolError::InvalidSpec {
                        name: name.clone(),
                        detail: "bytes_per_seq must be >= 1, got 0".to_owned(),
                    });
                }
            }
            StateSpec::Fixed { name, bytes } => {
                if *bytes == 0 {
                    return Err(PoolError::InvalidSpec {
                        name: name.clone(),
                        detail: "bytes must be >= 1, got 0".to_owned(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Returns bytes per page for [`StateSpec::Paged`], or `None` for non-paged states.
    pub fn bytes_per_page(&self) -> Result<Option<u64>, PoolError> {
        self.validate()?;
        match self {
            StateSpec::Paged {
                bytes_per_token,
                tokens_per_page,
                ..
            } => Ok(Some(
                bytes_per_token.saturating_mul(u64::from(*tokens_per_page)),
            )),
            StateSpec::PerSeq { .. } | StateSpec::Fixed { .. } => Ok(None),
        }
    }

    /// Returns the unit payload byte size (one page for `Paged`, one slot for `PerSeq`,
    /// or the full blob size for `Fixed`).
    pub fn unit_bytes(&self) -> Result<u64, PoolError> {
        self.validate()?;
        match self {
            StateSpec::Paged {
                bytes_per_token,
                tokens_per_page,
                ..
            } => Ok(bytes_per_token.saturating_mul(u64::from(*tokens_per_page))),
            StateSpec::PerSeq { bytes_per_seq, .. } => Ok(*bytes_per_seq),
            StateSpec::Fixed { bytes, .. } => Ok(*bytes),
        }
    }
}

/// Pure-CPU multi-rank sharding rule for distributed state pools.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum StateShard {
    /// Interleave token positions across ranks: global position `p` resides on
    /// rank `p % world_size` at local position `p / world_size`.
    ByPosition { world_size: u32 },
    /// Partition contiguous state segments evenly across ranks.
    ByHeads { world_size: u32, segments: u32 },
}

impl StateShard {
    /// Validates shard parameters.
    pub fn validate(&self) -> Result<(), PoolError> {
        match *self {
            StateShard::ByPosition { world_size } => {
                if world_size == 0 {
                    return Err(PoolError::InvalidShard {
                        detail: "ByPosition world_size must be >= 1, got 0".to_owned(),
                    });
                }
            }
            StateShard::ByHeads {
                world_size,
                segments,
            } => {
                if world_size == 0 {
                    return Err(PoolError::InvalidShard {
                        detail: "ByHeads world_size must be >= 1, got 0".to_owned(),
                    });
                }
                if segments == 0 || !segments.is_multiple_of(world_size) {
                    return Err(PoolError::InvalidShard {
                        detail: format!(
                            "ByHeads segments ({segments}) must be a positive multiple of world_size ({world_size})"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Maps a global token position to `(owner_rank, local_position)` for `ByPosition` sharding.
    pub fn position_owner_and_local(&self, global_pos: usize) -> Result<(u32, usize), PoolError> {
        self.validate()?;
        match *self {
            StateShard::ByPosition { world_size } => {
                let w = world_size as usize;
                let rank = (global_pos % w) as u32;
                let local = global_pos / w;
                Ok((rank, local))
            }
            StateShard::ByHeads { .. } => Err(PoolError::InvalidShard {
                detail: "position_owner_and_local requires StateShard::ByPosition".to_owned(),
            }),
        }
    }

    /// Inverse mapping from `(rank, local_position)` back to global token position.
    pub fn local_to_global_position(
        &self,
        rank: u32,
        local_pos: usize,
    ) -> Result<usize, PoolError> {
        self.validate()?;
        match *self {
            StateShard::ByPosition { world_size } => {
                if rank >= world_size {
                    return Err(PoolError::InvalidShard {
                        detail: format!("rank {rank} out of bounds for world_size {world_size}"),
                    });
                }
                local_pos
                    .checked_mul(world_size as usize)
                    .and_then(|base| base.checked_add(rank as usize))
                    .ok_or_else(|| PoolError::InvalidShard {
                        detail: format!(
                            "global position overflow for rank={rank}, local_pos={local_pos}, world_size={world_size}"
                        ),
                    })
            }
            StateShard::ByHeads { .. } => Err(PoolError::InvalidShard {
                detail: "local_to_global_position requires StateShard::ByPosition".to_owned(),
            }),
        }
    }

    /// Returns the half-open segment range owned by `rank` for `ByHeads` sharding.
    pub fn head_segment_range(&self, rank: u32) -> Result<Range<u32>, PoolError> {
        self.validate()?;
        match *self {
            StateShard::ByHeads {
                world_size,
                segments,
            } => {
                if rank >= world_size {
                    return Err(PoolError::InvalidShard {
                        detail: format!("rank {rank} out of bounds for world_size {world_size}"),
                    });
                }
                let per_rank = segments / world_size;
                let start = rank.saturating_mul(per_rank);
                Ok(start..start.saturating_add(per_rank))
            }
            StateShard::ByPosition { .. } => Err(PoolError::InvalidShard {
                detail: "head_segment_range requires StateShard::ByHeads".to_owned(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_spec_validation_rejects_zero_and_overflow() {
        let bad_empty = StateSpec::Fixed {
            name: String::new(),
            bytes: 64,
        };
        assert!(bad_empty.validate().is_err());

        let bad_zero_tpp = StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 128,
            tokens_per_page: 0,
        };
        assert!(bad_zero_tpp.validate().is_err());

        let bad_overflow = StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: u64::MAX,
            tokens_per_page: 2,
        };
        assert!(bad_overflow.validate().is_err());

        let ok = StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 16,
        };
        assert_eq!(ok.bytes_per_page().unwrap(), Some(4096));
    }

    #[test]
    fn shard_interleave_and_split_roundtrip() {
        let interleave = StateShard::ByPosition { world_size: 4 };
        for global in 0..128 {
            let (rank, local) = interleave.position_owner_and_local(global).unwrap();
            assert!(rank < 4);
            let recovered = interleave.local_to_global_position(rank, local).unwrap();
            assert_eq!(recovered, global);
        }
        assert!(interleave.local_to_global_position(4, 0).is_err());

        let split = StateShard::ByHeads {
            world_size: 4,
            segments: 32,
        };
        let mut covered = Vec::new();
        for rank in 0..4 {
            let range = split.head_segment_range(rank).unwrap();
            assert_eq!(range.len(), 8);
            covered.extend(range);
        }
        assert_eq!(covered, (0..32).collect::<Vec<_>>());
        assert!(
            StateShard::ByHeads {
                world_size: 4,
                segments: 30,
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn per_seq_frame_layout_packs_sorted_128b_planes_and_aligns_4k() {
        let paged_only = vec![StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 16,
        }];
        assert_eq!(PerSeqFrameLayout::from_specs(&paged_only).unwrap(), None);

        let specs_a = vec![
            StateSpec::PerSeq {
                name: "ssm_state".to_owned(),
                bytes_per_seq: 5000,
            },
            StateSpec::PerSeq {
                name: "conv_state".to_owned(),
                bytes_per_seq: 100,
            },
        ];
        let specs_b = vec![specs_a[1].clone(), specs_a[0].clone()];
        let layout_a = PerSeqFrameLayout::from_specs(&specs_a).unwrap().unwrap();
        let layout_b = PerSeqFrameLayout::from_specs(&specs_b).unwrap().unwrap();
        assert_eq!(layout_a, layout_b);
        assert_eq!(layout_a.planes["conv_state"].byte_offset, 0);
        assert_eq!(layout_a.planes["conv_state"].logical_bytes, 100);
        assert_eq!(layout_a.planes["ssm_state"].byte_offset, 128);
        assert_eq!(layout_a.planes["ssm_state"].logical_bytes, 5000);
        assert_eq!(layout_a.frame_size, 8192);
    }
}
