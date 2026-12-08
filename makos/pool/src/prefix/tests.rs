use vericache::{
    ArenaConfig, ArenaId, CacheConfig, DramTierConfig, EvictMode, HostBacking, HostPinning,
    TierKind, VeriCache,
};

use super::*;
use crate::keys::{KeyNamespace, layout_fingerprint};
use crate::pool::{Pool, PoolConfig};
use crate::spec::{PAGED_ARENA, PER_SEQ_ARENA, StateSpec};

fn open_cpu_cache(total_pages: u32, total_slots: u32) -> VeriCache {
    let mut arenas = Vec::new();
    if total_pages > 0 {
        arenas.push(ArenaConfig {
            id: PAGED_ARENA,
            name: "paged".to_owned(),
            block_size: 4096,
            reserved_prefix_blocks: 0,
            gpu: None,
            dram: Some(DramTierConfig {
                num_blocks: total_pages,
                backing: HostBacking::Owned { alignment: 4096 },
                pinning: HostPinning::None,
                rdma_capable: false,
            }),
            nvme: None,
        });
    }
    if total_slots >= 2 {
        arenas.push(ArenaConfig {
            id: PER_SEQ_ARENA,
            name: "per_seq".to_owned(),
            block_size: 4096,
            reserved_prefix_blocks: 1,
            gpu: None,
            dram: Some(DramTierConfig {
                num_blocks: total_slots,
                backing: HostBacking::Owned { alignment: 4096 },
                pinning: HostPinning::None,
                rdma_capable: false,
            }),
            nvme: None,
        });
    }
    VeriCache::open(CacheConfig::multi_arena(0, arenas)).expect("CPU VeriCache open")
}

fn evict_cold(cache: &mut VeriCache, arena: ArenaId, budget: usize) -> usize {
    let mut entries = Vec::new();
    cache.snapshot_resident(arena, TierKind::Dram, &mut entries);
    let mut evicted = 0usize;
    for entry in entries {
        if evicted >= budget {
            break;
        }
        if !entry.pinned
            && cache
                .evict(arena, entry.key, TierKind::Dram, EvictMode::IfUnpinned)
                .is_ok()
        {
            evicted += 1;
        }
    }
    let _ = cache.reclaim(arena, TierKind::Dram, budget);
    evicted
}

fn test_ns(tag: &str) -> KeyNamespace {
    let specs = vec![StateSpec::Paged {
        name: "kv".to_owned(),
        bytes_per_token: 256,
        tokens_per_page: 4,
    }];
    let fp = layout_fingerprint(&specs, tag).unwrap();
    KeyNamespace::new("tenant-prefix", fp).unwrap()
}

#[test]
fn paged_prefix_allows_truncation_and_lru_eviction() {
    let mut cache = open_cpu_cache(16, 0);
    let cfg = PoolConfig::new(16, 4, 0, false).unwrap();
    let pool = Pool::new(cfg, test_ns("paged-lru")).unwrap();
    let mut idx = PrefixIndex::new();

    let (mut l1, _) = pool.lease(&mut cache, 8).unwrap();
    l1.advance_filled_tokens(&[10, 20, 30, 40, 50, 60]).unwrap();
    let c1 = pool.retire(&mut cache, l1, 6, None).unwrap();
    idx.insert("t0", &[10, 20, 30, 40, 50, 60], c1, 1).unwrap();

    let (mut l2, _) = pool.lease(&mut cache, 8).unwrap();
    l2.advance_filled_tokens(&[1, 2, 3, 4]).unwrap();
    let c2 = pool.retire(&mut cache, l2, 4, None).unwrap();
    idx.insert("t0", &[1, 2, 3, 4], c2, 2).unwrap();

    // Partial match on pure-paged entry returns longest common prefix (length 4)
    // and promotes entry 1 to MRU at step 3.
    let m = idx.match_longest("t0", &[10, 20, 30, 40, 99], 3).unwrap();
    assert_eq!(m.matched_len, 4);

    // LRU eviction removes entry 2 (last accessed at step 2) before entry 1 (step 3).
    let evicted = idx.evict_lru().unwrap();
    assert_eq!(evicted.token_len(), 4);
    assert!(idx.match_longest("t0", &[1, 2, 3, 4], 4).is_none());
    assert!(idx.match_longest("t0", &[10, 20, 30, 40], 4).is_some());
    drop(m);
    drop(evicted);
    idx.clear();
    cache.shutdown().unwrap();
}

#[test]
fn per_seq_prefix_only_matches_exact_boundaries() {
    let mut cache = open_cpu_cache(16, 4);
    let cfg = PoolConfig::new(16, 4, 4, true).unwrap();
    let pool = Pool::new(cfg, test_ns("per-seq")).unwrap();
    let mut idx = PrefixIndex::new();

    let (mut l1, _) = pool.lease(&mut cache, 8).unwrap();
    l1.advance_filled_tokens(&[10, 20, 30, 40, 50, 60]).unwrap();
    let c1 = pool.retire(&mut cache, l1, 6, None).unwrap();
    idx.insert("t0", &[10, 20, 30, 40, 50, 60], c1, 1).unwrap();

    assert!(idx.match_longest("t0", &[10, 20, 30, 40], 2).is_none());
    assert!(
        idx.match_longest("t0", &[10, 20, 30, 40, 99, 99], 2)
            .is_none()
    );
    let m = idx
        .match_longest("t0", &[10, 20, 30, 40, 50, 60, 70, 80], 2)
        .unwrap();
    assert_eq!(m.matched_len, 6);
    assert!(m.checkpoint.has_slot());
    drop(m);
    idx.clear();
    cache.shutdown().unwrap();
}

#[test]
fn overwrite_existing_key_remains_searchable_and_reclaims_old_pages() {
    let mut cache = open_cpu_cache(8, 0);
    let cfg = PoolConfig::new(8, 4, 0, false).unwrap();
    let pool = Pool::new(cfg, test_ns("overwrite")).unwrap();
    let mut idx = PrefixIndex::new();

    let (mut l1, _) = pool.lease(&mut cache, 8).unwrap();
    l1.advance_filled_tokens(&[10, 20, 30, 40, 50, 60]).unwrap();
    let c1 = pool.retire(&mut cache, l1, 6, None).unwrap();
    let c1_pages = c1.page_ids();
    idx.insert("t0", &[10, 20, 30, 40, 50, 60], c1, 1).unwrap();
    assert_eq!(idx.len(), 1);
    assert_eq!(pool.stats(&cache).free_pages, 6);

    // Overwriting with identical tokens deduplicates onto the canonical VeriCache pages!
    let (mut l2, _) = pool.lease(&mut cache, 8).unwrap();
    l2.advance_filled_tokens(&[10, 20, 30, 40, 50, 60]).unwrap();
    let c2 = pool.retire(&mut cache, l2, 6, None).unwrap();
    let c2_pages = c2.page_ids();
    assert_eq!(c1_pages, c2_pages);
    idx.insert("t0", &[10, 20, 30, 40, 50, 60], c2, 2).unwrap();
    let _ = pool.poll(&mut cache).unwrap();

    assert_eq!(idx.len(), 1);
    assert_eq!(pool.stats(&cache).free_pages, 6);
    let m = idx
        .match_longest("t0", &[10, 20, 30, 40, 50, 60], 3)
        .unwrap();
    assert_eq!(m.matched_len, 6);
    assert_eq!(m.checkpoint.page_ids(), c2_pages);

    let m_part = idx.match_longest("t0", &[10, 20, 30, 99], 4).unwrap();
    assert_eq!(m_part.matched_len, 3);
    assert_eq!(m_part.checkpoint.page_ids(), c2_pages);

    drop(m);
    drop(m_part);
    idx.clear();
    let _ = pool.poll(&mut cache).unwrap();
    let _ = evict_cold(&mut cache, PAGED_ARENA, 8);
    assert_eq!(pool.stats(&cache).free_pages, 8);
    cache.shutdown().unwrap();
}

#[test]
fn radix_compression_and_node_recycling_keep_arena_bounded() {
    let long_tokens: Vec<u32> = (1..=4096).collect();
    {
        let mut cache_long = open_cpu_cache(1024, 0);
        let cfg_long = PoolConfig::new(1024, 4, 0, false).unwrap();
        let pool_long = Pool::new(cfg_long, test_ns("long")).unwrap();
        let mut idx = PrefixIndex::new();
        let (mut ll, _) = pool_long.lease(&mut cache_long, 4096).unwrap();
        ll.advance_filled_tokens(&long_tokens).unwrap();
        let cl = pool_long.retire(&mut cache_long, ll, 4096, None).unwrap();
        idx.insert("t0", &long_tokens, cl, 1).unwrap();
        assert_eq!(idx.live_node_count(), 2);
        let m = idx.match_longest("t0", &long_tokens[..1000], 2).unwrap();
        assert_eq!(m.matched_len, 1000);
        drop(m);
        assert!(idx.evict_lru().is_some());
        assert_eq!(idx.live_node_count(), 0);
        cache_long.shutdown().unwrap();
    }

    let mut cache = open_cpu_cache(32, 0);
    let cfg = PoolConfig::new(32, 4, 0, false).unwrap();
    let pool = Pool::new(cfg, test_ns("churn")).unwrap();
    let mut idx = PrefixIndex::new();

    for step in 1..=500u64 {
        if pool.stats(&cache).free_pages < 4 {
            let _ = evict_cold(&mut cache, PAGED_ARENA, 32);
        }
        let base = (step as u32) * 10;
        let toks = [base, base + 1, base + 2, base + 3];
        let (mut l, _) = pool.lease(&mut cache, 4).unwrap();
        l.advance_filled_tokens(&toks).unwrap();
        let c = pool.retire(&mut cache, l, 4, None).unwrap();
        let tenant = format!("tenant-{step}");
        idx.insert(&tenant, &toks, c, step).unwrap();
        assert!(idx.match_longest(&tenant, &toks, step).is_some());
        assert!(idx.evict_lru().is_some());
        let _ = pool.poll(&mut cache).unwrap();
    }
    assert_eq!(idx.live_node_count(), 0);
    assert!(
        idx.node_arena_len() <= 4,
        "radix arena leaked nodes across churn: {}",
        idx.node_arena_len()
    );
    let _ = evict_cold(&mut cache, PAGED_ARENA, 32);
    assert_eq!(pool.stats(&cache).free_pages, 32);
    cache.shutdown().unwrap();
}

#[test]
fn tenant_isolation_and_randomized_differential_oracle() {
    {
        let mut cache = open_cpu_cache(256, 0);
        let pool_paged =
            Pool::new(PoolConfig::new(256, 4, 0, false).unwrap(), test_ns("iso")).unwrap();
        let mut idx = PrefixIndex::new();
        assert!(
            idx.insert(
                "",
                &[1, 2],
                {
                    let (mut l, _) = pool_paged.lease(&mut cache, 4).unwrap();
                    l.advance_filled_tokens(&[1, 2]).unwrap();
                    pool_paged.retire(&mut cache, l, 2, None).unwrap()
                },
                1
            )
            .is_err()
        );

        let (mut l_a, _) = pool_paged.lease(&mut cache, 4).unwrap();
        l_a.advance_filled_tokens(&[1, 2, 3, 4]).unwrap();
        let c_a = pool_paged.retire(&mut cache, l_a, 4, None).unwrap();
        idx.insert("tenant-a", &[1, 2, 3, 4], c_a, 1).unwrap();
        assert!(idx.match_longest("tenant-b", &[1, 2, 3, 4], 2).is_none());
        assert_eq!(
            idx.match_longest("tenant-a", &[1, 2, 3, 4], 2)
                .unwrap()
                .matched_len,
            4
        );
        idx.clear();
        cache.shutdown().unwrap();
    }

    for has_per_seq in [false, true] {
        let total_slots = if has_per_seq { 256 } else { 0 };
        let mut cache = open_cpu_cache(512, total_slots);
        let pool = Pool::new(
            PoolConfig::new(512, 4, total_slots, has_per_seq).unwrap(),
            test_ns(if has_per_seq { "diff-rec" } else { "diff-kv" }),
        )
        .unwrap();
        let mut radix = PrefixIndex::new();
        let mut oracle: BTreeMap<(String, Vec<u32>), (Checkpoint, u64, u64)> = BTreeMap::new();
        let mut rng = fastrand::Rng::with_seed(if has_per_seq {
            0xCAFE_0002
        } else {
            0xCAFE_0001
        });
        let tenants = ["t1", "t2", "t3"];
        let mut seq_num = 1u64;

        for step in 1..=600u64 {
            let tenant = tenants[rng.usize(0..tenants.len())];
            let action = rng.u8(0..10);
            match action {
                0..=4 => {
                    let len = rng.usize(1..=6);
                    let tokens: Vec<u32> = (0..len).map(|_| rng.u32(1..=3)).collect();
                    let _ = evict_cold(&mut cache, PAGED_ARENA, 16);
                    if has_per_seq {
                        let _ = evict_cold(&mut cache, PER_SEQ_ARENA, 16);
                    }
                    if let Ok((mut l, _)) = pool.lease(&mut cache, len) {
                        l.advance_filled_tokens(&tokens).unwrap();
                        let ckpt = pool.retire(&mut cache, l, len, None).unwrap();
                        radix.insert(tenant, &tokens, ckpt.clone(), step).unwrap();
                        oracle.insert((tenant.to_owned(), tokens), (ckpt, step, seq_num));
                        seq_num += 1;
                    }
                }
                5..=7 => {
                    let len = rng.usize(1..=7);
                    let query: Vec<u32> = (0..len).map(|_| rng.u32(1..=3)).collect();
                    let expected_len = oracle
                        .iter()
                        .filter(|((t, _), _)| t == tenant)
                        .filter_map(|((_, k), _)| {
                            let lcp = longest_common_prefix(&query, k);
                            if lcp == 0 {
                                None
                            } else if has_per_seq {
                                (lcp == k.len()).then_some(lcp)
                            } else {
                                Some(lcp)
                            }
                        })
                        .max();
                    let got = radix.match_longest(tenant, &query, step);
                    assert_eq!(
                        got.as_ref().map(|m| m.matched_len),
                        expected_len,
                        "radix match diverged from oracle at step {step} (has_per_seq={has_per_seq})"
                    );
                    if let Some(ref m) = got
                        && let Some((_, val)) = oracle.iter_mut().find(|((t, k), (c, _, _))| {
                            t == tenant
                                && k.len() >= m.matched_len
                                && k[..m.matched_len] == query[..m.matched_len]
                                && c.page_ids() == m.checkpoint.page_ids()
                                && c.slot_id() == m.checkpoint.slot_id()
                        })
                    {
                        val.1 = step;
                    }
                }
                _ => {
                    let evicted = radix.evict_lru();
                    if let Some(lru_key) = oracle
                        .iter()
                        .min_by_key(|(_, (_, s, id))| (*s, *id))
                        .map(|(k, _)| k.clone())
                    {
                        assert!(evicted.is_some());
                        oracle.remove(&lru_key);
                    } else {
                        assert!(evicted.is_none());
                    }
                    drop(evicted);
                    let _ = pool.poll(&mut cache).unwrap();
                }
            }
            assert_eq!(radix.len(), oracle.len());
        }
        radix.clear();
        oracle.clear();
        let _ = pool.poll(&mut cache).unwrap();
        let _ = evict_cold(&mut cache, PAGED_ARENA, 512);
        if has_per_seq {
            let _ = evict_cold(&mut cache, PER_SEQ_ARENA, 256);
        }
        assert_eq!(radix.live_node_count(), 0);
        assert_eq!(pool.stats(&cache).free_pages, 512);
        if has_per_seq {
            assert_eq!(pool.stats(&cache).free_slots, 255);
        }
        cache.shutdown().unwrap();
    }
}
