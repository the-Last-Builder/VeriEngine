//! Compact 64-byte aligned write-set delta snapshots for differential step replay.

use std::collections::BTreeMap;

use crate::error::VerifyError;
use crate::runner::ResourceId;

/// Alignment granularity (bytes) of compact write-set delta snapshots.
pub const WRITE_SET_LINE_BYTES: usize = 64;

/// Single modified 64-byte aligned line inside a [`DeltaSnapshot64`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeltaChunk64 {
    pub line_offset: u64,
    pub len: u8,
    pub data: [u8; WRITE_SET_LINE_BYTES],
}

/// Compact 64-byte write-set delta capturing only bytes modified across one span or call range.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeltaSnapshot64 {
    pub resources: BTreeMap<ResourceId, Vec<DeltaChunk64>>,
    pub total_scanned_bytes: u64,
    pub total_changed_bytes: u64,
}

impl DeltaSnapshot64 {
    /// Computes the 64-byte aligned delta from `before` to `after` for `res` and appends any
    /// modified chunks into `self`.
    pub fn record_resource_diff(
        &mut self,
        res: ResourceId,
        before: &[u8],
        after: &[u8],
    ) -> Result<(), VerifyError> {
        if before.len() != after.len() {
            return Err(VerifyError::verify(
                format!("delta64.{}", res.label()),
                format!("{} bytes matching pre-span size", before.len()),
                format!("{} bytes", after.len()),
                "resource active byte length changed mid-step",
            ));
        }
        self.total_scanned_bytes = self.total_scanned_bytes.saturating_add(after.len() as u64);
        let mut chunks = Vec::new();
        let mut off = 0usize;
        while off < after.len() {
            let len = (after.len() - off).min(WRITE_SET_LINE_BYTES);
            if before[off..off + len] != after[off..off + len] {
                let mut data = [0u8; WRITE_SET_LINE_BYTES];
                data[..len].copy_from_slice(&after[off..off + len]);
                chunks.push(DeltaChunk64 {
                    line_offset: off as u64,
                    len: len as u8,
                    data,
                });
                self.total_changed_bytes = self.total_changed_bytes.saturating_add(len as u64);
            }
            off += WRITE_SET_LINE_BYTES;
        }
        if !chunks.is_empty() {
            self.resources.insert(res, chunks);
        }
        Ok(())
    }

    /// Applies all stored 64-byte deltas for `res` onto host buffer `dst`.
    pub fn apply_to_host(&self, res: &ResourceId, dst: &mut [u8]) -> Result<(), VerifyError> {
        let Some(chunks) = self.resources.get(res) else {
            return Ok(());
        };
        for chunk in chunks {
            let start = usize::try_from(chunk.line_offset).map_err(|_| {
                VerifyError::verify(
                    format!("delta64.{}", res.label()),
                    "offset fitting in usize",
                    chunk.line_offset.to_string(),
                    "delta chunk offset overflow",
                )
            })?;
            let end = start.saturating_add(chunk.len as usize);
            if end > dst.len() {
                return Err(VerifyError::verify(
                    format!("delta64.{}", res.label()),
                    format!("<= {} bytes", dst.len()),
                    format!("{start}..{end}"),
                    "delta chunk exceeds target buffer size",
                ));
            }
            dst[start..end].copy_from_slice(&chunk.data[..chunk.len as usize]);
        }
        Ok(())
    }
}
