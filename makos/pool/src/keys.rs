//! Deterministic key derivation, 4 KiB frame sizing, and host-blob `VeriCache` helpers.
//!
//! Computes domain-separated SHA-256 `ObjectKey`s for merged Page-First logical pages
//! (both full pages and partial tail snapshots) and multi-frame per-sequence blobs,
//! isolating keys across tenants, model layouts, and distributed rank assignments.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use vericache::transport::ByteTransport;
use vericache::{
    CacheError, DeviceRuntime, EvictionPolicy, HitLocation, ObjectKey, PeerRoutingPolicy, ReadHit,
    TieringPolicy, VeriCache,
};

use crate::pool::PoolError;
use crate::spec::{PagedFrameLayout, StateShard, StateSpec};

/// Required byte alignment for `VeriCache` storage frames (4 KiB for direct I/O).
pub const VERICACHE_FRAME_ALIGN: usize = 4096;

const KEY_DOMAIN_PREFIX: &[u8] = b"makos.pool.object_key\0";
const LAYOUT_DOMAIN_PREFIX: &[u8] = b"makos.pool.layout\0";
const TOKEN_CHAIN_DOMAIN: &[u8] = b"makos.pool.tokens\0";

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

/// Computes the recommended `VeriCache` `frame_size` for a model's [`StateSpec`] set.
///
/// Validates every declared specification. When any [`StateSpec::Paged`] state is present,
/// sums all paged planes aligned to 128 B boundaries and rounds up to 4096 B so each merged
/// logical page maps 1:1 to a storage frame (independent of declaration order). Falls back to
/// the maximum aligned unit size when no paged state is present.
pub fn recommended_frame_size(specs: &[StateSpec]) -> Result<usize, PoolError> {
    if let Some(layout) = PagedFrameLayout::from_specs(specs)? {
        return Ok(layout.frame_size);
    }
    let mut max_unit_bytes: u64 = 0;
    for spec in specs {
        let unit = spec.unit_bytes()?;
        max_unit_bytes = max_unit_bytes.max(unit);
    }
    align_frame_size(max_unit_bytes)
}

/// Returns the number of fixed-size `frame_size` chunks needed to store `payload_bytes`.
pub fn chunk_count(payload_bytes: u64, frame_size: usize) -> Result<usize, PoolError> {
    if frame_size == 0 || !frame_size.is_multiple_of(VERICACHE_FRAME_ALIGN) {
        return Err(PoolError::CacheBridge {
            detail: format!(
                "frame_size ({frame_size}) must be a positive multiple of {VERICACHE_FRAME_ALIGN}"
            ),
        });
    }
    if payload_bytes == 0 {
        return Err(PoolError::CacheBridge {
            detail: "payload_bytes must be >= 1, got 0".to_owned(),
        });
    }
    let chunks = payload_bytes.div_ceil(frame_size as u64);
    usize::try_from(chunks).map_err(|_| PoolError::CacheBridge {
        detail: format!("chunk count {chunks} exceeds usize"),
    })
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
            StateSpec::Fixed { name, bytes } => {
                hasher.update([3u8]);
                update_len_prefixed(&mut hasher, name.as_bytes());
                hasher.update(bytes.to_le_bytes());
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

    /// Returns the number of tokens absorbed so far.
    pub fn token_len(&self) -> u64 {
        self.token_len
    }

    /// Produces the canonical 32-byte prefix digest at the current position without consuming
    /// the streaming state so subsequent pages can continue extending it.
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
}

/// Computes the canonical prefix digest for a token slice (identical to incremental [`PrefixHasher`]).
pub fn prefix_hash(tokens: &[u32]) -> [u8; 32] {
    PrefixHasher::digest_of(tokens)
}

/// Tenant and layout namespace preventing key collisions across tenants, models, ranks, or layouts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyNamespace {
    tenant_id: String,
    layout_fingerprint: [u8; 32],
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
        })
    }

    /// Tenant identifier scoping this namespace.
    pub fn tenant_id(&self) -> &str {
        &self.tenant_id
    }

    /// 32-byte layout + sharding fingerprint scoping this namespace.
    pub fn layout_fingerprint(&self) -> [u8; 32] {
        self.layout_fingerprint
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

    /// Derives the `ObjectKey` for one chunk of a per-sequence state slot at exact `token_len`.
    pub fn derive_per_seq_chunk_key(
        &self,
        state_name: &str,
        prefix_digest: [u8; 32],
        token_len: u64,
        chunk_index: u32,
    ) -> ObjectKey {
        self.derive_key(2, state_name, prefix_digest, token_len, chunk_index)
    }

    /// Generates all contiguous chunk keys `0..K` for one per-sequence state slot at `token_len`.
    pub fn chunk_keys_for_per_seq_slot(
        &self,
        state_name: &str,
        prefix_digest: [u8; 32],
        token_len: u64,
        slot_bytes: u64,
        frame_size: usize,
    ) -> Result<Vec<ObjectKey>, PoolError> {
        let count = chunk_count(slot_bytes, frame_size)?;
        let mut keys = Vec::with_capacity(count);
        for chunk_idx in 0..count {
            let chunk_u32 = u32::try_from(chunk_idx).map_err(|_| PoolError::CacheBridge {
                detail: format!("chunk index {chunk_idx} exceeds u32"),
            })?;
            keys.push(self.derive_per_seq_chunk_key(
                state_name,
                prefix_digest,
                token_len,
                chunk_u32,
            ));
        }
        Ok(keys)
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
    let w0 = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let w1 = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let w2 = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);
    let w3 = u64::from_le_bytes([
        bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
    ]);
    ObjectKey([w0, w1, w2, w3])
}

fn map_cache_err(err: CacheError) -> PoolError {
    PoolError::CacheBridge {
        detail: err.to_string(),
    }
}

/// Metadata-only local tier probe for a batch of derived object keys (triggers zero data movement).
pub fn probe_local<T, E, P, R, RT>(
    cache: &VeriCache<'_, T, E, P, R, RT>,
    keys: &[ObjectKey],
) -> Vec<Option<HitLocation>>
where
    T: ByteTransport,
    E: EvictionPolicy,
    P: TieringPolicy,
    R: PeerRoutingPolicy,
    RT: DeviceRuntime,
{
    cache.contains_batch_local(keys)
}

/// Publishes an arbitrarily sized host byte payload across `keys`, zero-padding the final
/// chunk to `cache.frame_size()`.
pub fn publish_host_blob<T, E, P, R, RT>(
    cache: &mut VeriCache<'_, T, E, P, R, RT>,
    keys: &[ObjectKey],
    payload: &[u8],
) -> Result<usize, PoolError>
where
    T: ByteTransport,
    E: EvictionPolicy,
    P: TieringPolicy,
    R: PeerRoutingPolicy,
    RT: DeviceRuntime,
{
    let frame_size = cache.frame_size();
    let expected_chunks = chunk_count(payload.len() as u64, frame_size)?;
    if keys.len() != expected_chunks {
        return Err(PoolError::CacheBridge {
            detail: format!(
                "key count mismatch for publish: expected {expected_chunks} keys for {} bytes at frame_size={frame_size}, got {}",
                payload.len(),
                keys.len()
            ),
        });
    }

    let mut scratch: Option<Vec<u8>> = None;
    for (idx, &key) in keys.iter().enumerate() {
        let start = idx * frame_size;
        let end = (start + frame_size).min(payload.len());
        let slice = &payload[start..end];
        if slice.len() == frame_size {
            cache.put_host(key, slice).map_err(map_cache_err)?;
        } else {
            let buf = scratch.get_or_insert_with(|| vec![0u8; frame_size]);
            buf.fill(0);
            buf[..slice.len()].copy_from_slice(slice);
            cache.put_host(key, buf).map_err(map_cache_err)?;
        }
    }
    Ok(keys.len())
}

/// Reassembled multi-chunk host payload together with per-chunk `VeriCache` read metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FetchedBlob {
    pub bytes: Vec<u8>,
    pub hits: Vec<ReadHit>,
}

/// Reads a multi-chunk host payload back from `VeriCache`.
///
/// Returns `Ok(None)` if any constituent chunk is missing (atomic multi-frame semantics);
/// otherwise strips trailing frame alignment padding and returns exact `exact_len` bytes.
pub fn fetch_host_blob<T, E, P, R, RT>(
    cache: &mut VeriCache<'_, T, E, P, R, RT>,
    keys: &[ObjectKey],
    exact_len: usize,
) -> Result<Option<FetchedBlob>, PoolError>
where
    T: ByteTransport,
    E: EvictionPolicy,
    P: TieringPolicy,
    R: PeerRoutingPolicy,
    RT: DeviceRuntime,
{
    let frame_size = cache.frame_size();
    let expected_chunks = chunk_count(exact_len as u64, frame_size)?;
    if keys.len() != expected_chunks {
        return Err(PoolError::CacheBridge {
            detail: format!(
                "key count mismatch for fetch: expected {expected_chunks} keys for {exact_len} bytes at frame_size={frame_size}, got {}",
                keys.len()
            ),
        });
    }

    let mut out = Vec::with_capacity(exact_len);
    let mut hits = Vec::with_capacity(keys.len());
    let mut frame_buf = vec![0u8; frame_size];
    let mut remaining = exact_len;

    for &key in keys {
        let Some(hit) = cache
            .get_into_host(key, &mut frame_buf)
            .map_err(map_cache_err)?
        else {
            return Ok(None);
        };
        let take = remaining.min(frame_size);
        out.extend_from_slice(&frame_buf[..take]);
        remaining -= take;
        hits.push(hit);
    }

    Ok(Some(FetchedBlob { bytes: out, hits }))
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use vericache::{CpuOnlyRuntime, DefaultPolicy, NoTransport, StorageConfig};

    use super::*;

    #[test]
    fn frame_alignment_and_chunk_count_math() {
        assert_eq!(align_frame_size(1).unwrap(), 4096);
        assert_eq!(align_frame_size(4096).unwrap(), 4096);
        assert_eq!(align_frame_size(4097).unwrap(), 8192);
        assert!(align_frame_size(0).is_err());

        assert_eq!(chunk_count(1, 4096).unwrap(), 1);
        assert_eq!(chunk_count(4096, 4096).unwrap(), 1);
        assert_eq!(chunk_count(10_000, 4096).unwrap(), 3);
        assert!(chunk_count(100, 1024).is_err());

        let specs = vec![
            StateSpec::Paged {
                name: "kv_cache".to_owned(),
                bytes_per_token: 300,
                tokens_per_page: 16,
            },
            StateSpec::PerSeq {
                name: "recurrent".to_owned(),
                bytes_per_seq: 12_000,
            },
        ];
        assert_eq!(recommended_frame_size(&specs).unwrap(), 8192);

        let multi_a = vec![
            StateSpec::Paged {
                name: "small_kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 16,
            },
            StateSpec::Paged {
                name: "large_kv".to_owned(),
                bytes_per_token: 600,
                tokens_per_page: 16,
            },
        ];
        let multi_b = vec![multi_a[1].clone(), multi_a[0].clone()];
        assert_eq!(recommended_frame_size(&multi_a).unwrap(), 16384);
        assert_eq!(recommended_frame_size(&multi_b).unwrap(), 16384);
        let layout_a = PagedFrameLayout::from_specs(&multi_a).unwrap().unwrap();
        let layout_b = PagedFrameLayout::from_specs(&multi_b).unwrap().unwrap();
        assert_eq!(layout_a, layout_b);
        assert_eq!(layout_a.planes["large_kv"].byte_offset, 0);
        assert_eq!(layout_a.planes["small_kv"].byte_offset, 9600);
        assert_eq!(layout_a.frame_size, 16384);

        let unaligned_planes = vec![
            StateSpec::Paged {
                name: "plane_a".to_owned(),
                bytes_per_token: 10,
                tokens_per_page: 8,
            },
            StateSpec::Paged {
                name: "plane_b".to_owned(),
                bytes_per_token: 20,
                tokens_per_page: 8,
            },
        ];
        let ulayout = PagedFrameLayout::from_specs(&unaligned_planes)
            .unwrap()
            .unwrap();
        assert_eq!(ulayout.planes["plane_a"].byte_offset, 0);
        assert_eq!(ulayout.planes["plane_b"].byte_offset, 128);
        assert_eq!(ulayout.frame_size, 4096);

        let invalid_trailing = vec![
            specs[0].clone(),
            StateSpec::PerSeq {
                name: "broken".to_owned(),
                bytes_per_seq: 0,
            },
        ];
        assert!(recommended_frame_size(&invalid_trailing).is_err());

        let dup_specs = vec![specs[0].clone(), specs[0].clone()];
        assert!(layout_fingerprint(&dup_specs, "tag").is_err());
    }

    #[test]
    fn prefix_hasher_is_invariant_to_chunk_boundaries() {
        let all: Vec<u32> = (1..=25).collect();
        let one_shot = prefix_hash(&all);

        let mut by_one = PrefixHasher::new();
        for &tok in &all {
            by_one.update_tokens(&[tok]);
        }
        assert_eq!(by_one.digest(), one_shot);

        let mut irregular = PrefixHasher::new();
        irregular.update_tokens(&all[..3]);
        assert_eq!(irregular.digest(), prefix_hash(&all[..3]));
        irregular.update_tokens(&all[3..11]);
        assert_eq!(irregular.digest(), prefix_hash(&all[..11]));
        irregular.update_tokens(&all[11..]);
        assert_eq!(irregular.digest(), one_shot);
    }

    #[test]
    fn tenant_layout_sharding_and_partial_domain_isolation() {
        let specs_a = vec![StateSpec::Paged {
            name: "kv_cache".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 16,
        }];
        let specs_b = vec![StateSpec::Paged {
            name: "kv_cache".to_owned(),
            bytes_per_token: 512,
            tokens_per_page: 16,
        }];

        let fp_a = layout_fingerprint(&specs_a, "bf16-default").unwrap();
        let fp_b = layout_fingerprint(&specs_b, "bf16-default").unwrap();
        assert_ne!(fp_a, fp_b);

        // Multi-GPU sharding ranks must derive orthogonal fingerprints.
        let dist_r0 = DistributedKeyContext {
            topology_groups: BTreeMap::from([("tp".to_owned(), 4)]),
            rank_assignment: BTreeMap::from([("tp".to_owned(), 0)]),
            state_shards: BTreeMap::from([(
                "kv_cache".to_owned(),
                StateShard::ByPosition { world_size: 4 },
            )]),
        };
        let dist_r1 = DistributedKeyContext {
            rank_assignment: BTreeMap::from([("tp".to_owned(), 1)]),
            ..dist_r0.clone()
        };
        let fp_r0 = layout_fingerprint_with_sharding(&specs_a, "bf16-default", &dist_r0).unwrap();
        let fp_r1 = layout_fingerprint_with_sharding(&specs_a, "bf16-default", &dist_r1).unwrap();
        assert_ne!(fp_r0, fp_a);
        assert_ne!(fp_r0, fp_r1);

        let ns_t1_a = KeyNamespace::new("tenant-alpha", fp_a).unwrap();
        let ns_t2_a = KeyNamespace::new("tenant-beta", fp_a).unwrap();
        let ns_t1_b = KeyNamespace::new("tenant-alpha", fp_b).unwrap();

        let mut seen_t1_a = BTreeSet::new();
        let mut seen_t2_a = BTreeSet::new();
        let mut seen_t1_b = BTreeSet::new();

        let mut hasher = PrefixHasher::new();
        for page_idx in 0..32u64 {
            let block_tokens = [page_idx as u32 + 1, page_idx as u32 + 2, 7, 9];
            hasher.update_tokens(&block_tokens);
            let digest = hasher.digest();
            let full_k = ns_t1_a.derive_full_page_key(digest, page_idx);
            let partial_k = ns_t1_a.derive_partial_page_key(digest, page_idx, 4);
            assert_ne!(
                full_k, partial_k,
                "full and partial page keys must be domain-separated"
            );
            seen_t1_a.insert(full_k.0);
            seen_t2_a.insert(ns_t2_a.derive_full_page_key(digest, page_idx).0);
            seen_t1_b.insert(ns_t1_b.derive_full_page_key(digest, page_idx).0);
        }

        assert_eq!(seen_t1_a.len(), 32);
        assert!(seen_t1_a.is_disjoint(&seen_t2_a));
        assert!(seen_t1_a.is_disjoint(&seen_t1_b));
        assert!(seen_t2_a.is_disjoint(&seen_t1_b));
    }

    #[test]
    fn host_blob_roundtrip_multi_frame_per_seq() {
        let specs = vec![
            StateSpec::Paged {
                name: "paged_state".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 16,
            },
            StateSpec::PerSeq {
                name: "recurrent_state".to_owned(),
                bytes_per_seq: 10_000,
            },
        ];
        let frame_size = recommended_frame_size(&specs).unwrap();
        assert_eq!(frame_size, 4096);

        let fp = layout_fingerprint(&specs, "unit-test-layout").unwrap();
        let ns = KeyNamespace::new("tenant-local", fp).unwrap();
        let prompt_digest = prefix_hash(&[11, 22, 33, 44, 55, 66, 77, 88]);
        let slot_keys = ns
            .chunk_keys_for_per_seq_slot("recurrent_state", prompt_digest, 8, 10_000, frame_size)
            .unwrap();
        assert_eq!(slot_keys.len(), 3);

        let slot_payload: Vec<u8> = (0..10_000usize)
            .map(|i| ((i * 13 + 5) % 239) as u8)
            .collect();

        let cfg = StorageConfig::new(0, frame_size, 16);
        VeriCache::<NoTransport, _, _, _, CpuOnlyRuntime>::with_runtime_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                assert_eq!(probe_local(cache, &slot_keys), vec![None, None, None]);
                assert_eq!(
                    publish_host_blob(cache, &slot_keys, &slot_payload).unwrap(),
                    3
                );
                assert_eq!(
                    probe_local(cache, &slot_keys),
                    vec![
                        Some(HitLocation::LocalDram),
                        Some(HitLocation::LocalDram),
                        Some(HitLocation::LocalDram),
                    ]
                );
                let fetched = fetch_host_blob(cache, &slot_keys, 10_000)
                    .unwrap()
                    .expect("per-seq blob hit");
                assert_eq!(fetched.bytes, slot_payload);
                assert_eq!(fetched.hits.len(), 3);
                Ok(())
            },
        )
        .expect("CPU host blob roundtrip");
    }
}
