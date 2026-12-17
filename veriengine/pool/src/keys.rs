//! Deterministic key derivation, 4 KiB frame sizing, and local `VeriCache` probing helpers.
//!
//! Computes domain-separated SHA-256 `ObjectKey`s for merged Page-First logical pages
//! (both full pages and partial tail snapshots) and merged per-sequence recurrent frames,
//! isolating keys across tenants, model layouts, and distributed rank assignments.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use vericache::{ArenaId, ObjectKey, TierKind, VeriCache};

use crate::pool::PoolError;
use crate::spec::{PagedFrameLayout, PerSeqFrameLayout, StateShard, StateSpec};

/// Required byte alignment for `VeriCache` storage frames (4 KiB for direct I/O).
pub const VERICACHE_FRAME_ALIGN: usize = 4096;

const KEY_DOMAIN_PREFIX: &[u8] = b"veriengine.pool.object_key\0";
const LAYOUT_DOMAIN_PREFIX: &[u8] = b"veriengine.pool.layout\0";
const TOKEN_CHAIN_DOMAIN: &[u8] = b"veriengine.pool.tokens\0";
const MEDIA_SPAN_MARKER: u8 = 0xFF;

/// Multimodal content kind tagged onto a contiguous span of placeholder tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MediaModality {
    /// Encoded image patch sequence.
    Image,
    /// Encoded video frame/patch sequence.
    Video,
    /// Encoded audio frame sequence.
    Audio,
    /// Model-defined extension modality tag.
    Custom(u16),
}

impl MediaModality {
    fn domain_code(self) -> u32 {
        match self {
            Self::Image => 1,
            Self::Video => 2,
            Self::Audio => 3,
            Self::Custom(tag) => 0x1_0000u32 | u32::from(tag),
        }
    }
}

/// Model-agnostic multimodal payload span aligned to placeholder token positions.
///
/// Folded per token position inside [`PrefixHasher::update_tokens_with_media`] so identical
/// placeholder token IDs carrying different images/video frames never collide in `VeriCache`,
/// while remaining 100% invariant to arbitrary chunk or page-boundary splits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MediaSpan {
    /// First logical token position covered by this media payload.
    pub start_pos: usize,
    /// Number of contiguous placeholder tokens occupied by this media payload.
    pub token_len: usize,
    /// Modality tag separating disjoint encoder pipelines.
    pub modality: MediaModality,
    /// Content SHA-256 digest of the raw media payload (or preprocessed tensor).
    pub content_sha256: [u8; 32],
}

impl MediaSpan {
    /// Returns the exclusive end token position covered by this span.
    pub const fn end_pos(&self) -> usize {
        self.start_pos.saturating_add(self.token_len)
    }
}

/// Distributed topology, rank assignment, and per-state sharding identity folded into
/// [`layout_fingerprint_with_sharding`] so distinct parallel ranks derive strictly disjoint keys.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistributedKeyContext {
    /// Declared parallelism group sizes (e.g., `tp -> 8`, `ep -> 4`).
    pub topology_groups: BTreeMap<String, u32>,
    /// Local rank inside each parallelism group (e.g., `tp -> 3`, `ep -> 1`).
    pub rank_assignment: BTreeMap<String, u32>,
    /// Per-state sharding specification keyed by state name.
    pub state_shards: BTreeMap<String, StateShard>,
}

/// Rounds `raw_bytes` up to a multiple of [`VERICACHE_FRAME_ALIGN`] (4 KiB).
pub fn align_frame_size(raw_bytes: u64) -> Result<usize, PoolError> {
    if raw_bytes == 0 {
        return Err(PoolError::CacheBridge {
            detail: "frame size input must be >= 1 byte, got 0".to_owned(),
        });
    }
    let align = VERICACHE_FRAME_ALIGN as u64;
    let rounded = raw_bytes
        .checked_add(align - 1)
        .map(|v| (v / align) * align)
        .ok_or_else(|| PoolError::CacheBridge {
            detail: format!("frame size overflow aligning {raw_bytes} bytes to {align}"),
        })?;
    usize::try_from(rounded).map_err(|_| PoolError::CacheBridge {
        detail: format!("aligned frame size {rounded} exceeds usize"),
    })
}

/// Computes the recommended `VeriCache` `frame_size` for a model's paged [`StateSpec`] set.
///
/// Validates every declared specification. When any [`StateSpec::Paged`] state is present,
/// sums all paged planes aligned to 128 B boundaries and rounds up to 4096 B so each merged
/// logical page maps 1:1 to a storage frame (independent of declaration order). Falls back to
/// [`PerSeqFrameLayout::from_specs`] or the maximum aligned unit size when no paged state is
/// present.
pub fn recommended_frame_size(specs: &[StateSpec]) -> Result<usize, PoolError> {
    if let Some(layout) = PagedFrameLayout::from_specs(specs)? {
        return Ok(layout.frame_size);
    }
    if let Some(layout) = PerSeqFrameLayout::from_specs(specs)? {
        return Ok(layout.frame_size);
    }
    let mut max_unit_bytes: u64 = 0;
    for spec in specs {
        let unit = spec.unit_bytes()?;
        max_unit_bytes = max_unit_bytes.max(unit);
    }
    align_frame_size(max_unit_bytes)
}

/// Computes the recommended `VeriCache` `frame_size` for a model's merged [`StateSpec::PerSeq`]
/// arena, or `Ok(None)` when no per-sequence state is declared.
pub fn recommended_per_seq_frame_size(specs: &[StateSpec]) -> Result<Option<usize>, PoolError> {
    Ok(PerSeqFrameLayout::from_specs(specs)?.map(|layout| layout.frame_size))
}

/// Computes a deterministic SHA-256 layout fingerprint over an ordered list of [`StateSpec`]s
/// and a caller-supplied model/quantization layout tag (single-rank default).
pub fn layout_fingerprint(specs: &[StateSpec], layout_tag: &str) -> Result<[u8; 32], PoolError> {
    layout_fingerprint_with_sharding(specs, layout_tag, &DistributedKeyContext::default())
}

/// Computes a deterministic SHA-256 layout fingerprint incorporating distributed topology groups,
/// local rank assignments, and per-state sharding specs so distinct parallel ranks derive
/// strictly disjoint `ObjectKey` namespaces.
pub fn layout_fingerprint_with_sharding(
    specs: &[StateSpec],
    layout_tag: &str,
    distributed: &DistributedKeyContext,
) -> Result<[u8; 32], PoolError> {
    let mut hasher = Sha256::new();
    hasher.update(LAYOUT_DOMAIN_PREFIX);
    update_len_prefixed(&mut hasher, layout_tag.as_bytes());
    hasher.update((specs.len() as u64).to_le_bytes());

    let mut seen_names = BTreeSet::new();
    for spec in specs {
        spec.validate()?;
        if !seen_names.insert(spec.name().to_owned()) {
            return Err(PoolError::InvalidSpec {
                name: spec.name().to_owned(),
                detail: "duplicate state name".to_owned(),
            });
        }
        match spec {
            StateSpec::Paged {
                name,
                bytes_per_token,
                tokens_per_page,
            } => {
                hasher.update([1u8]);
                update_len_prefixed(&mut hasher, name.as_bytes());
                hasher.update(bytes_per_token.to_le_bytes());
                hasher.update(tokens_per_page.to_le_bytes());
            }
            StateSpec::PerSeq {
                name,
                bytes_per_seq,
            } => {
                hasher.update([2u8]);
                update_len_prefixed(&mut hasher, name.as_bytes());
                hasher.update(bytes_per_seq.to_le_bytes());
            }
        }
    }

    // Fold distributed topology, rank assignment, and state sharding deterministically.
    hasher.update((distributed.topology_groups.len() as u64).to_le_bytes());
    for (group, &size) in &distributed.topology_groups {
        update_len_prefixed(&mut hasher, group.as_bytes());
        hasher.update(size.to_le_bytes());
    }
    hasher.update((distributed.rank_assignment.len() as u64).to_le_bytes());
    for (group, &rank) in &distributed.rank_assignment {
        update_len_prefixed(&mut hasher, group.as_bytes());
        hasher.update(rank.to_le_bytes());
    }
    hasher.update((distributed.state_shards.len() as u64).to_le_bytes());
    for (state_name, shard) in &distributed.state_shards {
        update_len_prefixed(&mut hasher, state_name.as_bytes());
        match *shard {
            StateShard::ByPosition { world_size } => {
                hasher.update([1u8]);
                hasher.update(world_size.to_le_bytes());
            }
            StateShard::ByHeads {
                world_size,
                segments,
            } => {
                hasher.update([2u8]);
                hasher.update(world_size.to_le_bytes());
                hasher.update(segments.to_le_bytes());
            }
        }
    }

    Ok(hasher.finalize().into())
}

/// Streaming, chunk-boundary-independent SHA-256 prefix hasher over token IDs.
///
/// Feeding a token sequence all at once or in arbitrary incremental chunks always produces
/// the exact same 32-byte digest at any prefix length, preventing key divergence between
/// page-by-page sealing and whole-prompt lookup.
#[must_use]
#[derive(Clone, Debug)]
pub struct PrefixHasher {
    hasher: Sha256,
    token_len: u64,
}

impl Default for PrefixHasher {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefixHasher {
    /// Initializes an empty prefix hasher.
    pub fn new() -> Self {
        let mut hasher = Sha256::new();
        hasher.update(TOKEN_CHAIN_DOMAIN);
        Self {
            hasher,
            token_len: 0,
        }
    }

    /// Appends the next contiguous slice of tokens to the stream in O(tokens.len()).
    pub fn update_tokens(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.hasher.update(tok.to_le_bytes());
        }
        self.token_len = self.token_len.saturating_add(tokens.len() as u64);
    }

    /// Appends tokens starting at logical position `start_pos` while folding any overlapping
    /// [`MediaSpan`] entries per token position so the resulting digest is strictly invariant
    /// to how the prompt is split across chunks or page boundaries.
    ///
    /// When `media` is empty, produces the bit-identical stream as [`Self::update_tokens`].
    pub fn update_tokens_with_media(
        &mut self,
        start_pos: usize,
        tokens: &[u32],
        media: &[MediaSpan],
    ) {
        if media.is_empty() {
            self.update_tokens(tokens);
            return;
        }
        for (idx, &tok) in tokens.iter().enumerate() {
            let pos = start_pos.saturating_add(idx);
            self.hasher.update(tok.to_le_bytes());
            for span in media {
                if pos >= span.start_pos && pos < span.end_pos() {
                    let rel = u64::try_from(pos - span.start_pos).unwrap_or(u64::MAX);
                    self.hasher.update([MEDIA_SPAN_MARKER]);
                    self.hasher
                        .update(span.modality.domain_code().to_le_bytes());
                    self.hasher.update(span.content_sha256);
                    self.hasher.update(rel.to_le_bytes());
                }
            }
        }
        self.token_len = self
            .token_len
            .saturating_add(u64::try_from(tokens.len()).unwrap_or(u64::MAX));
    }

    /// Returns the number of tokens absorbed so far.
    pub fn token_len(&self) -> u64 {
        self.token_len
    }

    /// Produces the canonical 32-byte prefix digest at the current position without consuming
    /// the streaming state so subsequent pages can continue extending it.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut snapshot = self.hasher.clone();
        snapshot.update(self.token_len.to_le_bytes());
        snapshot.finalize().into()
    }

    /// One-shot convenience digest for a complete token slice.
    pub fn digest_of(tokens: &[u32]) -> [u8; 32] {
        let mut h = Self::new();
        h.update_tokens(tokens);
        h.digest()
    }

    /// One-shot convenience digest for a complete token slice with optional multimodal spans.
    pub fn digest_of_with_media(tokens: &[u32], media: &[MediaSpan]) -> [u8; 32] {
        let mut h = Self::new();
        h.update_tokens_with_media(0, tokens, media);
        h.digest()
    }
}

/// Computes the canonical prefix digest for a token slice (identical to incremental [`PrefixHasher`]).
#[must_use]
pub fn prefix_hash(tokens: &[u32]) -> [u8; 32] {
    PrefixHasher::digest_of(tokens)
}

/// Tenant and layout namespace preventing key collisions across tenants, models, ranks, or layouts.
#[must_use]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyNamespace {
    tenant_id: String,
    layout_fingerprint: [u8; 32],
    weight_epoch: u64,
}

impl KeyNamespace {
    /// Creates a validated namespace for object key derivation.
    pub fn new(
        tenant_id: impl Into<String>,
        layout_fingerprint: [u8; 32],
    ) -> Result<Self, PoolError> {
        let tenant_id = tenant_id.into();
        if tenant_id.is_empty() {
            return Err(PoolError::CacheBridge {
                detail: "tenant_id must not be empty".to_owned(),
            });
        }
        Ok(Self {
            tenant_id,
            layout_fingerprint,
            weight_epoch: 0,
        })
    }

    /// Sets the monotonic weight epoch isolating keys across online weight refreshes.
    pub const fn with_weight_epoch(mut self, weight_epoch: u64) -> Self {
        self.weight_epoch = weight_epoch;
        self
    }

    /// Tenant identifier scoping this namespace.
    pub fn tenant_id(&self) -> &str {
        &self.tenant_id
    }

    /// 32-byte layout + sharding fingerprint scoping this namespace.
    pub fn layout_fingerprint(&self) -> [u8; 32] {
        self.layout_fingerprint
    }

    /// Monotonic weight epoch scoping this namespace.
    pub const fn weight_epoch(&self) -> u64 {
        self.weight_epoch
    }

    /// Derives the 1:1 `ObjectKey` for a full merged Page-First logical page at `page_index`.
    pub fn derive_full_page_key(&self, prefix_digest: [u8; 32], page_index: u64) -> ObjectKey {
        self.derive_key(3, "", prefix_digest, page_index, 0)
    }

    /// Derives a domain-separated `ObjectKey` for a partial tail page snapshot at `page_index`
    /// covering `valid_tokens` (`1..tokens_per_page`), guaranteed disjoint from full-page keys.
    pub fn derive_partial_page_key(
        &self,
        prefix_digest: [u8; 32],
        page_index: u64,
        valid_tokens: u32,
    ) -> ObjectKey {
        self.derive_key(4, "", prefix_digest, page_index, valid_tokens)
    }

    /// Derives the 1:1 `ObjectKey` for a merged `PerSeq` recurrent state frame at exact `token_len`,
    /// guaranteed domain-separated from full and partial paged keys.
    pub fn derive_per_seq_key(&self, prefix_digest: [u8; 32], token_len: u64) -> ObjectKey {
        self.derive_key(5, "", prefix_digest, token_len, 0)
    }

    fn derive_key(
        &self,
        block_kind: u8,
        state_name: &str,
        prefix_digest: [u8; 32],
        position_or_page: u64,
        sub_index: u32,
    ) -> ObjectKey {
        let mut hasher = Sha256::new();
        hasher.update(KEY_DOMAIN_PREFIX);
        hasher.update([block_kind]);
        update_len_prefixed(&mut hasher, self.tenant_id.as_bytes());
        hasher.update(self.layout_fingerprint);
        hasher.update(self.weight_epoch.to_le_bytes());
        update_len_prefixed(&mut hasher, state_name.as_bytes());
        hasher.update(prefix_digest);
        hasher.update(position_or_page.to_le_bytes());
        hasher.update(sub_index.to_le_bytes());
        digest_to_object_key(hasher.finalize().into())
    }
}

fn update_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn digest_to_object_key(bytes: [u8; 32]) -> ObjectKey {
    ObjectKey(bytes)
}

/// Metadata-only local tier probe for a batch of derived object keys in `arena`
/// (triggers zero data movement).
pub fn probe_local(cache: &VeriCache, arena: ArenaId, keys: &[ObjectKey]) -> Vec<Option<TierKind>> {
    let mut presence = Vec::with_capacity(keys.len());
    cache.locate_batch(arena, keys, &mut presence);
    presence.into_iter().map(|p| p.hottest_live()).collect()
}

#[cfg(test)]
mod tests;
