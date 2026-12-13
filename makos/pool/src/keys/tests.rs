use std::collections::{BTreeMap, BTreeSet};

use vericache::{TierKind, VeriCache};

use super::*;
use crate::spec::PAGED_ARENA;

#[test]
fn frame_alignment_and_merged_layout_math() {
    assert_eq!(align_frame_size(1).unwrap(), 4096);
    assert_eq!(align_frame_size(4096).unwrap(), 4096);
    assert_eq!(align_frame_size(4097).unwrap(), 8192);
    assert!(align_frame_size(0).is_err());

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
    assert_eq!(recommended_per_seq_frame_size(&specs).unwrap(), Some(12288));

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
    assert_eq!(recommended_per_seq_frame_size(&multi_a).unwrap(), None);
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
fn tenant_layout_sharding_and_domain_isolation() {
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
        let per_seq_k = ns_t1_a.derive_per_seq_key(digest, page_idx);
        assert_ne!(
            full_k, partial_k,
            "full and partial page keys must be domain-separated"
        );
        assert_ne!(
            full_k, per_seq_k,
            "full page and per-seq keys must be domain-separated"
        );
        assert_ne!(
            partial_k, per_seq_k,
            "partial page and per-seq keys must be domain-separated"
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
fn probe_local_reports_dram_residency_without_data_movement() {
    let specs = vec![StateSpec::Paged {
        name: "paged_state".to_owned(),
        bytes_per_token: 256,
        tokens_per_page: 16,
    }];
    let frame_size = recommended_frame_size(&specs).unwrap();
    assert_eq!(frame_size, 4096);

    let fp = layout_fingerprint(&specs, "unit-test-layout").unwrap();
    let ns = KeyNamespace::new("tenant-local", fp).unwrap();
    let k0 = ns.derive_full_page_key(prefix_hash(&[1, 2, 3, 4]), 0);
    let k1 = ns.derive_full_page_key(prefix_hash(&[5, 6, 7, 8]), 1);

    use vericache::{ArenaConfig, CacheConfig, DramTierConfig, HostBacking, HostPinning, SealMode};
    let cfg = CacheConfig::multi_arena(
        0,
        vec![ArenaConfig {
            id: PAGED_ARENA,
            name: "paged".to_owned(),
            block_size: frame_size,
            reserved_prefix_blocks: 0,
            gpu: None,
            dram: Some(DramTierConfig {
                num_blocks: 8,
                backing: HostBacking::Owned { alignment: 4096 },
                pinning: HostPinning::None,
                rdma_capable: false,
            }),
            nvme: None,
        }],
    );
    let mut cache = VeriCache::open(cfg).unwrap();
    assert_eq!(
        probe_local(&cache, PAGED_ARENA, &[k0, k1]),
        vec![None, None]
    );

    let m = cache.alloc_mut(PAGED_ARENA, TierKind::Dram).unwrap();
    cache
        .write_mut_host(&m, 0, &vec![0x5Au8; frame_size])
        .unwrap();
    let _blk = cache
        .freeze_sync(m, k0, SealMode::InsertIfAbsent)
        .unwrap()
        .block;
    assert_eq!(
        probe_local(&cache, PAGED_ARENA, &[k0, k1]),
        vec![Some(TierKind::Dram), None]
    );
    cache.shutdown().unwrap();
}
