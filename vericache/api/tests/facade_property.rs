//! Comprehensive pure-CPU facade, multi-tenant quota, StageDag, ReadOnlySlab, scratch copy,
//! DropInbox RAII, and 1,000-step deterministic randomized state-machine property tests.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use vericache::{
    ArenaConfig, ArenaId, BlockRef, BlockState, CacheConfig, CacheError, DramTierConfig, EvictMode,
    ExternalStream, FreeFence, HostBacking, HostPinning, MutBlock, ObjectKey, PolicyConfig,
    RoSlabBacking, RoSlabConfig, SealMode, StageStatus, TenantId, TenantQuota, TierKind,
    TransferOpts, VeriCache,
};

const PAGED: ArenaId = ArenaId(0);
const PER_SEQ: ArenaId = ArenaId(1);

fn make_key(tag: u64) -> ObjectKey {
    let mut b = [0u8; 32];
    b[..8].copy_from_slice(&tag.to_le_bytes());
    b[8..16].copy_from_slice(&(tag.wrapping_mul(0x9E37_79B9_7F4A_7C15)).to_le_bytes());
    ObjectKey(b)
}

fn fill_pattern(seed: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut x = seed ^ 0x517C_C1B7_2722_0A95;
    for byte in &mut out {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *byte = (x & 0xFF) as u8;
    }
    out
}

fn open_two_arena_cpu(paged_blocks: u32, per_seq_blocks: u32, block_size: usize) -> VeriCache {
    let cfg = CacheConfig::multi_arena(
        0,
        vec![
            ArenaConfig {
                id: PAGED,
                name: "paged".to_owned(),
                block_size,
                reserved_prefix_blocks: 0,
                gpu: None,
                dram: Some(DramTierConfig {
                    num_blocks: paged_blocks,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::None,
                    rdma_capable: false,
                }),
                nvme: None,
            },
            ArenaConfig {
                id: PER_SEQ,
                name: "per_seq".to_owned(),
                block_size,
                reserved_prefix_blocks: 1,
                gpu: None,
                dram: Some(DramTierConfig {
                    num_blocks: per_seq_blocks,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::None,
                    rdma_capable: false,
                }),
                nvme: None,
            },
        ],
    );
    VeriCache::open(cfg).expect("open cpu VeriCache")
}

#[test]
fn reserved_prefix_and_drop_inbox_raii_lifecycle() {
    let mut cache = open_two_arena_cpu(4, 3, 4096);
    let ps = cache.tier_stats(PER_SEQ, TierKind::Dram).unwrap();
    assert_eq!(ps.total_blocks, 3);
    assert_eq!(ps.reserved_prefix_blocks, 1);
    assert_eq!(ps.free_blocks, 2);
    assert_eq!(ps.mutable_blocks, 0);

    // Allocated PerSeq frames must never hand out slot 0 (NULL_SLOT_ID).
    let m1 = cache.alloc_mut(PER_SEQ, TierKind::Dram).unwrap();
    let m2 = cache.alloc_mut(PER_SEQ, TierKind::Dram).unwrap();
    assert!(m1.slot_index() >= 1);
    assert!(m2.slot_index() >= 1);
    assert_ne!(m1.slot_index(), m2.slot_index());
    assert!(matches!(
        cache.alloc_mut(PER_SEQ, TierKind::Dram),
        Err(CacheError::TierFull {
            arena: PER_SEQ,
            tier: TierKind::Dram
        })
    ));

    // Dropping a MutBlock returns its ticket cleanly through DropInbox without explicit free_mut.
    drop(m1);
    let ps_mid = cache.tier_stats(PER_SEQ, TierKind::Dram).unwrap();
    assert_eq!(ps_mid.draining_blocks, 1);

    let m3 = cache.alloc_mut(PER_SEQ, TierKind::Dram).unwrap();
    assert!(m3.slot_index() >= 1);
    cache.free_mut(m2, FreeFence::Immediate).unwrap();
    cache.free_mut(m3, FreeFence::Immediate).unwrap();
    let _ = cache.poll().unwrap();
    let ps_end = cache.tier_stats(PER_SEQ, TierKind::Dram).unwrap();
    assert_eq!(ps_end.free_blocks, 2);
    assert_eq!(ps_end.mutable_blocks, 0);
    assert_eq!(ps_end.draining_blocks, 0);
    cache.shutdown().unwrap();
}

#[test]
fn multi_tenant_isolation_quotas_and_over_soft_victim_selection() {
    let mut cache = open_two_arena_cpu(6, 2, 4096);
    let t_a = TenantId(1);
    let t_b = TenantId(2);
    cache
        .set_tenant_quota(
            t_a,
            PAGED,
            TierKind::Dram,
            TenantQuota {
                min_guaranteed: 2,
                soft_limit: 2,
                hard_limit: 4,
            },
        )
        .unwrap();
    cache
        .set_tenant_quota(
            t_b,
            PAGED,
            TierKind::Dram,
            TenantQuota {
                min_guaranteed: 2,
                soft_limit: 3,
                hard_limit: 4,
            },
        )
        .unwrap();

    // Same ObjectKey under two tenants must remain strictly isolated in content and catalog.
    let shared_key = make_key(42);
    let pat_a = fill_pattern(100, 4096);
    let pat_b = fill_pattern(200, 4096);

    let ma = cache
        .alloc_mut_for_tenant(t_a, PAGED, TierKind::Dram)
        .unwrap();
    cache.write_mut_host(&ma, 0, &pat_a).unwrap();
    let ba = cache
        .freeze_sync(ma, shared_key, SealMode::InsertIfAbsent)
        .unwrap()
        .block;

    let mb = cache
        .alloc_mut_for_tenant(t_b, PAGED, TierKind::Dram)
        .unwrap();
    cache.write_mut_host(&mb, 0, &pat_b).unwrap();
    let bb = cache
        .freeze_sync(mb, shared_key, SealMode::InsertIfAbsent)
        .unwrap()
        .block;

    let mut rd_a = vec![0u8; 4096];
    let mut rd_b = vec![0u8; 4096];
    cache.read_host(&ba, 0, &mut rd_a).unwrap();
    cache.read_host(&bb, 0, &mut rd_b).unwrap();
    assert_eq!(rd_a, pat_a);
    assert_eq!(rd_b, pat_b);
    drop(ba);
    drop(bb);

    // Fill tenant A to hard_limit (4 total) and tenant B to min_guaranteed (2 total).
    for k in 1..=3 {
        let m = cache
            .alloc_mut_for_tenant(t_a, PAGED, TierKind::Dram)
            .unwrap();
        let out = cache
            .freeze_sync(m, make_key(1000 + k), SealMode::InsertIfAbsent)
            .unwrap();
        drop(out.block);
    }
    assert!(matches!(
        cache.alloc_mut_for_tenant(t_a, PAGED, TierKind::Dram),
        Err(CacheError::QuotaExceeded { tenant, .. }) if tenant == t_a
    ));

    let mb2 = cache
        .alloc_mut_for_tenant(t_b, PAGED, TierKind::Dram)
        .unwrap();
    let out_b2 = cache
        .freeze_sync(mb2, make_key(2001), SealMode::InsertIfAbsent)
        .unwrap();
    drop(out_b2.block);
    let _ = cache.poll().unwrap();
    assert_eq!(cache.tenant_usage(t_a, PAGED, TierKind::Dram), 4);
    assert_eq!(cache.tenant_usage(t_b, PAGED, TierKind::Dram), 2);

    // ensure_capacity(2) must evict tenant A (over soft_limit=2) and NEVER touch tenant B (at min_guaranteed=2).
    cache.ensure_capacity(PAGED, TierKind::Dram, 2).unwrap();
    assert_eq!(cache.tenant_usage(t_a, PAGED, TierKind::Dram), 2);
    assert_eq!(cache.tenant_usage(t_b, PAGED, TierKind::Dram), 2);
    assert!(
        cache
            .locate_for_tenant(t_b, PAGED, shared_key)
            .has_published_on(TierKind::Dram)
    );

    // Explicit evict_tenant can purge tenant B even below min_guaranteed.
    let purged = cache.evict_tenant(t_b, PAGED, TierKind::Dram, 2);
    assert_eq!(purged, 2);
    assert_eq!(cache.tenant_usage(t_b, PAGED, TierKind::Dram), 0);
    cache.shutdown().unwrap();
}

#[test]
fn virtual_stream_sealing_dedup_and_quarantine_fence() {
    let mut cache = open_two_arena_cpu(6, 3, 4096);
    let s0 = cache
        .register_stream(ExternalStream::new(NonZeroUsize::new(0x1000).unwrap()))
        .unwrap();

    // Virtual async freeze stays Sealing until poll(), and duplicate freeze deduplicates onto it.
    let key = make_key(77);
    let m1 = cache.alloc_mut(PAGED, TierKind::Dram).unwrap();
    let orig_slot = m1.slot_index();
    let payload = fill_pattern(77, 4096);
    cache.write_mut_host(&m1, 0, &payload).unwrap();
    let f1 = cache
        .freeze_async(m1, key, s0, SealMode::InsertIfAbsent)
        .unwrap();
    assert!(!f1.deduplicated);
    assert_eq!(f1.block.state(), BlockState::Sealing);
    assert!(!f1.block.is_published());
    assert!(cache.locate(PAGED, key).sealing.contains(TierKind::Dram));

    let m2 = cache.alloc_mut(PAGED, TierKind::Dram).unwrap();
    let f2 = cache
        .freeze_async(m2, key, s0, SealMode::InsertIfAbsent)
        .unwrap();
    assert!(f2.deduplicated);
    assert_eq!(f2.block.slot_index(), orig_slot);

    let rep = cache.poll().unwrap();
    assert_eq!(rep.blocks_published, 1);
    assert!(f1.block.is_published());
    assert!(f2.block.is_published());
    let mut got = vec![0u8; 4096];
    cache.read_host(&f1.block, 0, &mut got).unwrap();
    assert_eq!(got, payload);

    // Virtual sync quarantine holds dropped PerSeq slot until poll retires the watermark.
    let slot_mut = cache.alloc_mut(PER_SEQ, TierKind::Dram).unwrap();
    let sync = cache.record_sync(s0).unwrap();
    assert!(!cache.is_sync_retired(sync));
    cache.record_mut_access(&slot_mut, sync);
    drop(slot_mut);
    assert_eq!(
        cache
            .tier_stats(PER_SEQ, TierKind::Dram)
            .unwrap()
            .draining_blocks,
        1
    );
    assert_eq!(
        cache
            .tier_stats(PER_SEQ, TierKind::Dram)
            .unwrap()
            .free_blocks,
        1
    );

    let _ = cache.poll().unwrap();
    assert!(cache.is_sync_retired(sync));
    assert_eq!(
        cache
            .tier_stats(PER_SEQ, TierKind::Dram)
            .unwrap()
            .free_blocks,
        2
    );
    assert_eq!(
        cache
            .tier_stats(PER_SEQ, TierKind::Dram)
            .unwrap()
            .draining_blocks,
        0
    );

    drop(f1);
    drop(f2);
    cache.shutdown().unwrap();
}

#[test]
fn read_only_slab_host_gather_and_mut_to_mut_scratch_copy() {
    let mut cache = open_two_arena_cpu(4, 3, 4096);
    let row_bytes = 256u64;
    let num_rows = 32u64;
    let table = fill_pattern(999, (row_bytes * num_rows) as usize);
    let slab = cache
        .register_ro_slab(RoSlabConfig {
            num_rows,
            row_bytes,
            backing: RoSlabBacking::HostOwned(table.clone()),
        })
        .unwrap();
    assert!(cache.ro_slab_host_addr(slab).is_ok());

    let dst = cache.alloc_mut(PAGED, TierKind::Dram).unwrap();
    let row_ids = [5u32, 6, 7, 0, 31, 12];
    let async_gid = cache.gather_ro_rows_to_host(slab, &row_ids, &dst).unwrap();
    assert_eq!(async_gid, None);

    let mut gathered = vec![0u8; row_ids.len() * row_bytes as usize];
    cache.read_mut_host(&dst, 0, &mut gathered).unwrap();
    for (i, &rid) in row_ids.iter().enumerate() {
        let src_start = rid as usize * row_bytes as usize;
        let dst_start = i * row_bytes as usize;
        assert_eq!(
            &gathered[dst_start..dst_start + row_bytes as usize],
            &table[src_start..src_start + row_bytes as usize]
        );
    }

    // Out-of-bounds row ID must be rejected cleanly.
    assert!(cache.gather_ro_rows_to_host(slab, &[32], &dst).is_err());

    // Lightweight Mutable -> Mutable scratch copy (zero catalog churn).
    let dst2 = cache.alloc_mut(PAGED, TierKind::Dram).unwrap();
    let fence = cache.copy_mut_to_mut_async(&dst, &dst2, None).unwrap();
    assert!(fence.is_none());
    let mut copied = vec![0u8; gathered.len()];
    cache.read_mut_host(&dst2, 0, &mut copied).unwrap();
    assert_eq!(copied, gathered);
    assert_eq!(
        cache
            .tier_stats(PAGED, TierKind::Dram)
            .unwrap()
            .published_blocks,
        0
    );

    // StageDag 0-hop & missing-key handling.
    let key = make_key(501);
    let frozen = cache
        .freeze_sync(dst2, key, SealMode::InsertIfAbsent)
        .unwrap();
    drop(frozen.block);
    let sh = cache.stage_to_tier_async(PAGED, key, TierKind::Dram, &TransferOpts::new());
    match cache.poll_stage(sh) {
        StageStatus::Ready { block, origin_tier } => {
            assert_eq!(origin_tier, TierKind::Dram);
            let mut verify = vec![0u8; gathered.len()];
            cache.read_host(&block, 0, &mut verify).unwrap();
            assert_eq!(verify, gathered);
        }
        other => panic!("expected Ready, got {other:?}"),
    }
    let sh_miss = cache.stage_to_tier_async(
        PAGED,
        make_key(999_999),
        TierKind::Dram,
        &TransferOpts::new(),
    );
    assert!(matches!(
        cache.poll_stage(sh_miss),
        StageStatus::Failed(CacheError::NotFound { .. })
    ));

    drop(dst);
    cache.shutdown().unwrap();
}

#[test]
fn deterministic_1000_step_state_machine_property_suite() {
    let block_size = 4096usize;
    let total_paged = 12u32;
    let mut cache = open_two_arena_cpu(total_paged, 4, block_size);
    cache.set_policy(PolicyConfig {
        demote_gpu_to_dram: false,
        demote_dram_to_nvme: false,
    });

    // Reference oracle: (tenant_u32, key_tag) -> expected first 64 bytes.
    let mut oracle: BTreeMap<(u32, u64), Vec<u8>> = BTreeMap::new();
    let mut held_pins: Vec<(u32, u64, BlockRef)> = Vec::new();
    let mut held_muts: Vec<(u32, MutBlock)> = Vec::new();

    let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
    let mut next_rand = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for step in 0..1000u64 {
        let op = next_rand() % 10;
        let tenant = TenantId((next_rand() % 3) as u32);
        let key_tag = next_rand() % 24;
        let key = make_key(key_tag);

        match op {
            0..=2 => {
                // Allocate + write + freeze (InsertIfAbsent or Overwrite).
                if let Ok(m) = cache.alloc_mut_for_tenant(tenant, PAGED, TierKind::Dram) {
                    let payload = fill_pattern(step.wrapping_mul(31) ^ key_tag, 64);
                    cache.write_mut_host(&m, 0, &payload).unwrap();
                    let mode = if next_rand() % 4 == 0 {
                        SealMode::Overwrite
                    } else {
                        SealMode::InsertIfAbsent
                    };
                    match cache.freeze_sync(m, key, mode) {
                        Ok(out) => {
                            if !out.deduplicated {
                                oracle.insert((tenant.0, key_tag), payload);
                            }
                            if let Some(expected) = oracle.get(&(tenant.0, key_tag)) {
                                let mut got = vec![0u8; 64];
                                cache.read_host(&out.block, 0, &mut got).unwrap();
                                assert_eq!(&got, expected);
                            }
                            if held_pins.len() < 4 && next_rand() % 2 == 0 {
                                held_pins.push((tenant.0, key_tag, out.block));
                            }
                        }
                        Err((_, returned_mut)) => {
                            let _ = cache.free_mut(returned_mut, FreeFence::Immediate);
                        }
                    }
                }
            }
            3..=4 => {
                // Pin existing key and verify byte-exact contents against oracle.
                if let Ok(Some(bref)) = cache.pin_for_tenant(tenant, PAGED, key, TierKind::Dram) {
                    let expected = oracle
                        .get(&(tenant.0, key_tag))
                        .expect("published key must exist in oracle");
                    let mut got = vec![0u8; 64];
                    cache.read_host(&bref, 0, &mut got).unwrap();
                    assert_eq!(&got, expected);
                    if held_pins.len() < 4 {
                        held_pins.push((tenant.0, key_tag, bref));
                    }
                }
            }
            5 => {
                // Allocate scratch MutBlock and optionally copy from another MutBlock.
                if held_muts.len() < 3
                    && let Ok(m) = cache.alloc_mut_for_tenant(tenant, PAGED, TierKind::Dram)
                {
                    let data = fill_pattern(step, 64);
                    cache.write_mut_host(&m, 0, &data).unwrap();
                    held_muts.push((tenant.0, m));
                } else if let Some((_, m)) = held_muts.pop() {
                    if next_rand() % 2 == 0 {
                        cache.free_mut(m, FreeFence::Immediate).unwrap();
                    } else {
                        drop(m);
                    }
                }
            }
            6 => {
                // Drop one held pin.
                if !held_pins.is_empty() {
                    let idx = (next_rand() as usize) % held_pins.len();
                    let _ = held_pins.swap_remove(idx);
                }
            }
            7 => {
                // Evict one key if unpinned or unlink.
                let mode = if next_rand() % 3 == 0 {
                    EvictMode::Unlink
                } else {
                    EvictMode::IfUnpinned
                };
                if cache
                    .evict_for_tenant(tenant, PAGED, key, TierKind::Dram, mode)
                    .is_ok()
                {
                    oracle.remove(&(tenant.0, key_tag));
                }
            }
            8 => {
                // Ensure capacity via 2-band LRU eviction.
                let _ = cache.ensure_capacity(PAGED, TierKind::Dram, 2);
                // Re-sync oracle for any unpinned keys evicted by ensure_capacity.
                oracle.retain(|&(t, k), _| {
                    cache
                        .locate_for_tenant(TenantId(t), PAGED, make_key(k))
                        .has_published_on(TierKind::Dram)
                });
            }
            _ => {
                // Poll and reclaim.
                let _ = cache.poll().unwrap();
            }
        }
    }

    // Drop every held handle, evict all remaining published entries, and confirm zero leaks.
    held_pins.clear();
    held_muts.clear();
    let _ = cache.poll().unwrap();
    for t in 0..3u32 {
        let _ = cache.evict_tenant(TenantId(t), PAGED, TierKind::Dram, 64);
    }
    let _ = cache.poll().unwrap();
    let final_stats = cache.tier_stats(PAGED, TierKind::Dram).unwrap();
    assert_eq!(
        final_stats.free_blocks, total_paged,
        "zero leaked blocks after 1,000-step randomized suite: {final_stats:?}"
    );
    assert_eq!(final_stats.published_blocks, 0);
    assert_eq!(final_stats.mutable_blocks, 0);
    assert_eq!(final_stats.draining_blocks, 0);
    cache.shutdown().unwrap();
}
