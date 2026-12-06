//! Pure-CPU weight binding resolution, zero-`mmap` multi-threaded `pread` `.safetensors`
//! reading/writing, and deterministic SHA-256 hex digest helpers.

mod bind;
mod safetensors;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use sha2::{Digest, Sha256};

use crate::ir::{DType, Diagnostic, TopologyDecl};

pub use bind::{
    CopySegment, ResolvedWeightPlan, materialize_plan_to_host, read_disjoint_ops_to_host,
    resolve_weight_bind,
};
pub use safetensors::{SafetensorsDir, write_safetensors};

/// Encodes a 32-byte digest as a lowercase 64-character hex string.
pub(crate) fn encode_hex_32(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Computes a lowercase 64-character hex SHA-256 digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    encode_hex_32(&digest)
}

/// Per-rank group assignment for SPMD weight sharding (`WeightShard` and `WeightBind::ByGroup`).
///
/// Single-device runs use [`RankAssignment::single_gpu()`] (rank 0, world_size 1).
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RankAssignment {
    groups: BTreeMap<String, (u32, u32)>,
}

impl RankAssignment {
    /// Creates an empty single-device assignment (every group defaults to rank 0 of 1).
    pub fn single_gpu() -> Self {
        Self::default()
    }

    /// Assigns `(rank, world_size)` for topology `group`.
    pub fn with_group(
        mut self,
        group: impl Into<String>,
        rank: u32,
        world_size: u32,
    ) -> Result<Self, Diagnostic> {
        let group = group.into();
        if world_size == 0 || rank >= world_size {
            return Err(Diagnostic::caller_api(
                format!("RankAssignment.{group}"),
                "world_size >= 1 and 0 <= rank < world_size",
                format!("rank={rank}, world_size={world_size}"),
                "invalid rank assignment for topology group",
            ));
        }
        self.groups.insert(group, (rank, world_size));
        Ok(self)
    }

    /// Resolves `(rank, world_size)` for `group`.
    ///
    /// When no explicit topology groups were configured ([`RankAssignment::single_gpu`]), every
    /// group defaults to `(0, 1)` for standalone single-device binding resolution. Multi-device
    /// loads additionally validate all declared groups via [`RankAssignment::for_topology`].
    pub fn resolve(&self, group: &str) -> Result<(u32, u32), Diagnostic> {
        if let Some(&pair) = self.groups.get(group) {
            return Ok(pair);
        }
        if self.groups.is_empty() {
            return Ok((0, 1));
        }
        Err(Diagnostic::caller_api(
            format!("RankAssignment.{group}"),
            "rank assignment for declared topology group",
            "missing",
            "weight binding references topology group with no rank assignment",
        ))
    }

    /// Validates this rank assignment against a `StepGraph`'s declared [`TopologyDecl`] and
    /// materializes an explicit per-group assignment map:
    /// - Topology groups of size `1` default to `(rank = 0, world_size = 1)` when omitted;
    /// - Topology groups of size `> 1` MUST be explicitly assigned with matching `world_size`.
    pub fn for_topology(&self, topology: &TopologyDecl) -> Result<Self, Diagnostic> {
        let mut resolved = self.groups.clone();
        for (group, &expected_world) in &topology.groups {
            match self.groups.get(group) {
                Some(&(rank, world)) => {
                    if world != expected_world || rank >= expected_world {
                        return Err(Diagnostic::caller_api(
                            format!("RankAssignment.{group}"),
                            format!("rank in 0..{expected_world} with world_size={expected_world}"),
                            format!("rank={rank}, world_size={world}"),
                            "rank assignment does not match StepGraph topology group size",
                        ));
                    }
                }
                None if expected_world == 1 => {
                    resolved.insert(group.clone(), (0, 1));
                }
                None => {
                    return Err(Diagnostic::caller_api(
                        format!("RankAssignment.{group}"),
                        format!("explicit rank assignment for world_size={expected_world}"),
                        "missing",
                        "multi-device topology group requires an explicit rank assignment",
                    ));
                }
            }
        }
        Ok(Self { groups: resolved })
    }
}

/// Metadata describing one checkpoint tensor inside a [`HostTensors`] store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorMeta {
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub byte_len: u64,
}

/// Pure-CPU weight source abstraction for reading checkpoint tensor metadata and host slices.
pub trait HostTensors: Send + Sync {
    /// Returns metadata for tensor `name`, or `WeightArtifact` if absent.
    fn meta(&self, name: &str) -> Result<TensorMeta, Diagnostic>;

    /// Reads exact `dst.len()` bytes starting at `byte_offset` from tensor `name` into host slice `dst`.
    fn read_into_host(
        &self,
        name: &str,
        byte_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), Diagnostic>;

    /// Cumulative bytes read from disk by this tensor source (`0` for memory-resident sources).
    fn bytes_read_from_disk(&self) -> u64;
}

/// Computes the checked element count product of a tensor shape.
pub fn checked_shape_product(shape: &[u64]) -> Option<u64> {
    let mut acc = 1u64;
    for &dim in shape {
        acc = acc.checked_mul(dim)?;
    }
    Some(acc)
}
