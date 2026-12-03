//! Public-facade bridge between [`crate::Pool`] and [`vericache::VeriCache`].
//!
//! Performs domain-separated SHA-256 key derivation, 4 KiB `frame_size` alignment,
//! multi-frame blob chunking, local tier metadata probing, host DRAM roundtrips,
//! and pipelined GPU read batch bridging strictly through `vericache` public exports.

use std::collections::BTreeSet;

use sha2::{Digest, Sha256};
use vericache::transport::ByteTransport;
use vericache::{
    BatchReadSource, CacheError, DeviceRuntime, EvictionPolicy, HitLocation, ObjectKey,
    PeerRoutingPolicy, ReadHit, TieringPolicy, VeriCache,
};

use crate::pool::PoolError;
use crate::spec::StateSpec;

/// Required byte alignment for `VeriCache` storage frames (4 KiB for direct I/O).
pub const VERICACHE_FRAME_ALIGN: usize = 4096;

const KEY_DOMAIN_PREFIX: &[u8] = b"makos.pool.object_key\0";
const LAYOUT_DOMAIN_PREFIX: &[u8] = b"makos.pool.layout\0";
const TOKEN_CHAIN_DOMAIN: &[u8] = b"makos.pool.tokens\0";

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
/// Validates every declared specification, then uses the aligned maximum single-page byte
/// size across all [`StateSpec::Paged`] states (independent of declaration order) so every
/// paged block maps 1:1 to a storage frame; falls back to the maximum aligned unit size
/// when no paged state is present.
pub fn recommended_frame_size(specs: &[StateSpec]) -> Result<usize, PoolError> {
    if specs.is_empty() {
        return Err(PoolError::CacheBridge {
            detail: "cannot compute frame_size from empty StateSpec list".to_owned(),
        });
    }
    let mut seen_names = BTreeSet::new();
    let mut max_paged_bytes: Option<u64> = None;
    let mut max_unit_bytes: u64 = 0;
    for spec in specs {
        spec.validate()?;
        if !seen_names.insert(spec.name().to_owned()) {
            return Err(PoolError::InvalidSpec {
                name: spec.name().to_owned(),
                detail: "duplicate state name".to_owned(),
            });
        }
        let unit = spec.unit_bytes()?;
        max_unit_bytes = max_unit_bytes.max(unit);
        if let Some(page_bytes) = spec.bytes_per_page()? {
            max_paged_bytes = Some(max_paged_bytes.map_or(page_bytes, |m| m.max(page_bytes)));
        }
    }
    if let Some(page_bytes) = max_paged_bytes {
        return align_frame_size(page_bytes);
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
/// and a caller-supplied model/quantization layout tag.
pub fn layout_fingerprint(specs: &[StateSpec], layout_tag: &str) -> Result<[u8; 32], PoolError> {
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

    Ok(hasher.finalize().into())
}

/// Streaming, chunk-boundary-independent SHA-256 prefix hasher over token IDs.
///
/// Feeding a token sequence all at once or in arbitrary incremental chunks always produces
/// the exact same 32-byte digest at any prefix length, preventing key divergence between
/// page-by-page publishing and whole-prompt lookup.
#[derive(Clone)]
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

/// Tenant and layout namespace preventing key collisions across tenants, models, or layouts.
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

    /// Derives the `ObjectKey` for one chunk of a paged block at `page_index`.
    pub fn derive_paged_chunk_key(
        &self,
        state_name: &str,
        prefix_digest: [u8; 32],
        page_index: u64,
        chunk_index: u32,
    ) -> ObjectKey {
        self.derive_key(1, state_name, prefix_digest, page_index, chunk_index)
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

    /// Generates all contiguous chunk keys `0..K` for one paged state page.
    pub fn chunk_keys_for_paged_page(
        &self,
        state_name: &str,
        prefix_digest: [u8; 32],
        page_index: u64,
        page_bytes: u64,
        frame_size: usize,
    ) -> Result<Vec<ObjectKey>, PoolError> {
        let count = chunk_count(page_bytes, frame_size)?;
        let mut keys = Vec::with_capacity(count);
        for chunk_idx in 0..count {
            let chunk_u32 = u32::try_from(chunk_idx).map_err(|_| PoolError::CacheBridge {
                detail: format!("chunk index {chunk_idx} exceeds u32"),
            })?;
            keys.push(self.derive_paged_chunk_key(
                state_name,
                prefix_digest,
                page_index,
                chunk_u32,
            ));
        }
        Ok(keys)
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
        chunk_index: u32,
    ) -> ObjectKey {
        let mut hasher = Sha256::new();
        hasher.update(KEY_DOMAIN_PREFIX);
        hasher.update([block_kind]);
        update_len_prefixed(&mut hasher, self.tenant_id.as_bytes());
        hasher.update(self.layout_fingerprint);
        update_len_prefixed(&mut hasher, state_name.as_bytes());
        hasher.update(prefix_digest);
        hasher.update(position_or_page.to_le_bytes());
        hasher.update(chunk_index.to_le_bytes());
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

/// Bridges batched chunk keys directly to [`VeriCache::with_gpu_read_batch_pipelined`]
/// for double-buffered 1-hop H2D / D2D hydration into fixed-address pool memory.
pub fn fetch_gpu_pipelined<T, E, P, R, RT, FEmit, FWait>(
    cache: &mut VeriCache<'_, T, E, P, R, RT>,
    keys: &[ObjectKey],
    on_chunk_emit: FEmit,
    on_chunk_sync: FWait,
) -> Result<Vec<Option<ReadHit>>, PoolError>
where
    T: ByteTransport,
    E: EvictionPolicy,
    P: TieringPolicy,
    R: PeerRoutingPolicy,
    RT: DeviceRuntime,
    FEmit: FnMut(usize, &[(usize, BatchReadSource)]) -> Result<(), CacheError>,
    FWait: FnMut(usize) -> Result<(), CacheError>,
{
    cache
        .with_gpu_read_batch_pipelined(keys, on_chunk_emit, on_chunk_sync)
        .map_err(map_cache_err)
}

/// Bridges batched chunk keys directly to [`VeriCache::with_host_write_batch`] for zero-bounce
/// D2H / direct-to-pinned-frame publishing without double host copies.
pub fn publish_host_write_batch<T, E, P, R, RT, FFrame, FFlush>(
    cache: &mut VeriCache<'_, T, E, P, R, RT>,
    keys: &[ObjectKey],
    on_frame: FFrame,
    on_flush: FFlush,
) -> Result<usize, PoolError>
where
    T: ByteTransport,
    E: EvictionPolicy,
    P: TieringPolicy,
    R: PeerRoutingPolicy,
    RT: DeviceRuntime,
    FFrame: FnMut(usize, usize) -> Result<(), CacheError>,
    FFlush: FnMut() -> Result<(), CacheError>,
{
    cache
        .with_host_write_batch(keys, on_frame, on_flush)
        .map_err(map_cache_err)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use vericache::{CpuOnlyRuntime, DefaultPolicy, NoTransport, StorageConfig, TierKind};

    use super::*;
    use crate::pool::{Pool, PoolConfig};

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
        // 300 * 16 = 4800 -> rounded up to 8192.
        assert_eq!(recommended_frame_size(&specs).unwrap(), 8192);

        // Multiple Paged specs with different page sizes must yield an order-independent max.
        let multi_a = vec![
            StateSpec::Paged {
                name: "small_kv".to_owned(),
                bytes_per_token: 256,
                tokens_per_page: 16, // 4096
            },
            StateSpec::Paged {
                name: "large_kv".to_owned(),
                bytes_per_token: 600,
                tokens_per_page: 16, // 9600 -> 12288
            },
        ];
        let multi_b = vec![multi_a[1].clone(), multi_a[0].clone()];
        assert_eq!(recommended_frame_size(&multi_a).unwrap(), 12288);
        assert_eq!(recommended_frame_size(&multi_b).unwrap(), 12288);

        // Trailing invalid spec after a valid Paged spec must still be rejected.
        let invalid_trailing = vec![
            specs[0].clone(),
            StateSpec::PerSeq {
                name: "broken".to_owned(),
                bytes_per_seq: 0,
            },
        ];
        assert!(recommended_frame_size(&invalid_trailing).is_err());

        // Duplicate state names must be rejected by layout_fingerprint as well.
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
    fn tenant_and_layout_isolation_produces_disjoint_keys() {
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
            seen_t1_a.insert(
                ns_t1_a
                    .derive_paged_chunk_key("kv_cache", digest, page_idx, 0)
                    .0,
            );
            seen_t2_a.insert(
                ns_t2_a
                    .derive_paged_chunk_key("kv_cache", digest, page_idx, 0)
                    .0,
            );
            seen_t1_b.insert(
                ns_t1_b
                    .derive_paged_chunk_key("kv_cache", digest, page_idx, 0)
                    .0,
            );
        }

        assert_eq!(seen_t1_a.len(), 32);
        assert!(seen_t1_a.is_disjoint(&seen_t2_a));
        assert!(seen_t1_a.is_disjoint(&seen_t1_b));
        assert!(seen_t2_a.is_disjoint(&seen_t1_b));
    }

    #[test]
    fn vericache_cpu_dram_roundtrip_single_and_multi_frame_with_hydrating() {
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

        let page_keys = ns
            .chunk_keys_for_paged_page("paged_state", prompt_digest, 0, 4096, frame_size)
            .unwrap();
        assert_eq!(page_keys.len(), 1);

        let slot_keys = ns
            .chunk_keys_for_per_seq_slot("recurrent_state", prompt_digest, 8, 10_000, frame_size)
            .unwrap();
        assert_eq!(slot_keys.len(), 3);

        let page_payload: Vec<u8> = (0..4096usize).map(|i| ((i * 7 + 3) % 251) as u8).collect();
        let slot_payload: Vec<u8> = (0..10_000usize)
            .map(|i| ((i * 13 + 5) % 239) as u8)
            .collect();

        // All tests in this OS process share VeriCache node_id = 0.
        let cfg = StorageConfig::new(0, frame_size, 16);
        VeriCache::<NoTransport, _, _, _, CpuOnlyRuntime>::with_runtime_session(
            cfg,
            Vec::new(),
            DefaultPolicy::default(),
            |cache| {
                // Initially missing in local tiers.
                assert_eq!(probe_local(cache, &page_keys), vec![None]);
                assert_eq!(probe_local(cache, &slot_keys), vec![None, None, None]);

                // Publish both 1-frame paged state and 3-frame unaligned per-seq blob.
                assert_eq!(
                    publish_host_blob(cache, &page_keys, &page_payload).unwrap(),
                    1
                );
                assert_eq!(
                    publish_host_blob(cache, &slot_keys, &slot_payload).unwrap(),
                    3
                );

                // Metadata probe confirms LocalDram hits for every chunk.
                assert_eq!(
                    probe_local(cache, &page_keys),
                    vec![Some(HitLocation::LocalDram)]
                );
                assert_eq!(
                    probe_local(cache, &slot_keys),
                    vec![
                        Some(HitLocation::LocalDram),
                        Some(HitLocation::LocalDram),
                        Some(HitLocation::LocalDram),
                    ]
                );

                // Integrate with Pool::begin_hydrate -> Hydrating::finish typestate.
                let pool = Pool::new(PoolConfig::from_specs(&specs, 8, 4).unwrap()).unwrap();
                let (hyd, _plan) = pool.begin_hydrate(None, 16, 32).unwrap();
                assert_eq!(hyd.destination_pages().len(), 1);
                assert!(hyd.destination_slot().is_some());

                let fetched_page = fetch_host_blob(cache, &page_keys, 4096)
                    .unwrap()
                    .expect("paged blob hit");
                assert_eq!(fetched_page.bytes, page_payload);
                assert_eq!(fetched_page.hits[0].location, HitLocation::LocalDram);

                let fetched_slot = fetch_host_blob(cache, &slot_keys, 10_000)
                    .unwrap()
                    .expect("per-seq blob hit");
                assert_eq!(fetched_slot.bytes, slot_payload);
                assert_eq!(fetched_slot.hits.len(), 3);

                let lease = hyd.finish();
                assert_eq!(lease.filled_len(), 16);
                // Full hydrated page 0 is now frozen and cannot be overwritten.
                assert!(matches!(
                    lease.slot_for(0),
                    Err(PoolError::FrozenPosition {
                        pos: 0,
                        frozen_tokens: 16
                    })
                ));
                drop(lease);
                assert_eq!(pool.stats().free_pages, 8);
                assert_eq!(pool.stats().free_slots, 3);

                // Exercise pipelined GPU read batch bridge & host write batch bridge on CpuOnlyRuntime.
                let mut all_keys = Vec::new();
                all_keys.extend_from_slice(&page_keys);
                all_keys.extend_from_slice(&slot_keys);
                let mut emitted_indices = Vec::new();
                let mut synced_slots = Vec::new();
                let pipelined = fetch_gpu_pipelined(
                    cache,
                    &all_keys,
                    |_slot, entries| {
                        for &(idx, src) in entries {
                            assert!(matches!(src, BatchReadSource::PinnedHost { .. }));
                            emitted_indices.push(idx);
                        }
                        Ok(())
                    },
                    |slot| {
                        synced_slots.push(slot);
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(pipelined.len(), all_keys.len());
                assert!(pipelined.iter().all(|h| h.is_some()));
                assert_eq!(emitted_indices.len(), all_keys.len());
                assert!(!synced_slots.is_empty());

                // Batch write bridge reserves non-null pinned frame addresses for new keys.
                let extra_keys = ns
                    .chunk_keys_for_paged_page("paged_state", prompt_digest, 1, 8192, frame_size)
                    .unwrap();
                let mut reserved_addrs = Vec::new();
                let mut flush_calls = 0usize;
                let written = publish_host_write_batch(
                    cache,
                    &extra_keys,
                    |_idx, addr| {
                        assert_ne!(addr, 0);
                        reserved_addrs.push(addr);
                        Ok(())
                    },
                    || {
                        flush_calls += 1;
                        Ok(())
                    },
                )
                .unwrap();
                assert_eq!(written, extra_keys.len());
                assert_eq!(reserved_addrs.len(), extra_keys.len());
                assert!(flush_calls >= 1);
                assert_eq!(
                    probe_local(cache, &extra_keys),
                    vec![Some(HitLocation::LocalDram), Some(HitLocation::LocalDram)]
                );

                // Evicting a single chunk makes multi-frame fetch return Ok(None) atomically.
                assert!(cache.evict_from_tier(slot_keys[1], TierKind::HostDram)?);
                assert!(
                    fetch_host_blob(cache, &slot_keys, 10_000)
                        .unwrap()
                        .is_none()
                );

                Ok(())
            },
        )
        .expect("VeriCache CPU DRAM roundtrip session");
    }
}
