use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use vericache::{
    ArenaConfig, ArenaId, BlockState, CacheConfig, DramTierConfig, EvictMode, ExternalStream,
    HostBacking, TenantId, TierKind, VeriCache,
};

use super::*;
use crate::keys::{
    MediaModality, MediaSpan, layout_fingerprint, prefix_hash, recommended_frame_size,
    recommended_per_seq_frame_size,
};
use crate::spec::{PAGED_ARENA, PER_SEQ_ARENA, StateSpec};

fn test_stream(raw: usize) -> ExternalStream {
    ExternalStream::new(NonZeroUsize::new(raw).unwrap())
}

fn test_namespace(specs: &[StateSpec], tag: &str) -> KeyNamespace {
    let fp = layout_fingerprint(specs, tag).unwrap();
    KeyNamespace::new("tenant-test", fp).unwrap()
}

fn open_cpu_cache(
    paged_frame_size: usize,
    total_pages: u32,
    per_seq_frame_size: Option<usize>,
    total_slots: u32,
) -> VeriCache {
    let mut arenas = Vec::new();
    if total_pages > 0 {
        arenas.push(ArenaConfig {
            id: PAGED_ARENA,
            block_size: paged_frame_size,
            reserved_prefix_blocks: 0,
            gpu: None,
            dram: Some(DramTierConfig {
                num_blocks: total_pages,
                backing: HostBacking::Owned,
            }),
            nvme: None,
        });
    }
    if total_slots >= 2 {
        arenas.push(ArenaConfig {
            id: PER_SEQ_ARENA,
            block_size: per_seq_frame_size.unwrap_or(4096),
            reserved_prefix_blocks: 1,
            gpu: None,
            dram: Some(DramTierConfig {
                num_blocks: total_slots,
                backing: HostBacking::Owned,
            }),
            nvme: None,
        });
    }
    VeriCache::open(CacheConfig::multi_arena(0, arenas)).expect("CPU VeriCache open")
}

fn evict_cold(cache: &mut VeriCache, arena: ArenaId, budget: usize) -> usize {
    cache.evict_cold(arena, TierKind::Dram, budget)
}

#[test]
fn config_validation_and_slot_zero_never_rented() {
    assert!(PoolConfig::new(0, 16, 0, false).is_err());
    assert!(PoolConfig::new(8, 0, 0, false).is_err());
    assert!(PoolConfig::new(8, 16, 1, true).is_err());
    let cfg = PoolConfig::new(0, 1, 2, true).unwrap();
    assert_eq!(cfg.usable_slots(), 1);

    let specs = vec![
        StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        },
        StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 1024,
        },
    ];
    let frame_size = recommended_frame_size(&specs).unwrap();
    let per_seq_size = recommended_per_seq_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "slot-zero");
    let mut cache = open_cpu_cache(frame_size, 8, per_seq_size, 3);
    let pool = Pool::new(PoolConfig::from_specs(&specs, 8, 3).unwrap(), ns).unwrap();
    let (l1, p1) = pool.lease(&mut cache, 4).unwrap();
    let (l2, p2) = pool.lease(&mut cache, 4).unwrap();
    assert_ne!(l1.slot_id(), Some(NULL_SLOT_ID));
    assert_ne!(l2.slot_id(), Some(NULL_SLOT_ID));
    assert_ne!(l1.slot_id(), l2.slot_id());
    assert_eq!(p1.zero_slots, vec![l1.slot_id().unwrap()]);
    assert_eq!(p2.zero_slots, vec![l2.slot_id().unwrap()]);
    assert!(matches!(
        pool.lease(&mut cache, 4),
        Err(PoolError::Denied(Denied::Busy {
            needed_slots: 1,
            free_slots: 0,
            ..
        }))
    ));
    drop(l1);
    drop(l2);
    let _ = pool.poll(&mut cache).unwrap();
    let stats = pool.stats(&cache);
    assert_eq!(stats.free_pages, 8);
    assert_eq!(stats.free_slots, 2);
    assert_eq!(stats.quarantined_slots, 0);
    cache.shutdown().unwrap();
}

#[test]
fn sealing_local_sharing_is_published_gate_and_dedup() {
    let specs = vec![StateSpec::Paged {
        name: "kv".to_owned(),
        bytes_per_token: 256,
        tokens_per_page: 4,
    }];
    let frame_size = recommended_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "sealing-gate");

    let mut cache = open_cpu_cache(frame_size, 8, None, 0);
    let s0 = cache.register_stream(test_stream(0x1000)).unwrap();
    let pool = Pool::new(PoolConfig::from_specs(&specs, 8, 0).unwrap(), ns).unwrap();

    // 1. Incremental decode + Copy-On-Freeze checkpoint at partial tail len=6.
    let (mut l1, _) = pool.lease(&mut cache, 12).unwrap();
    l1.advance_filled_tokens(&[10, 20, 30, 40, 50, 60]).unwrap();
    let (ckpt_sealing, plan_ckpt) = pool.checkpoint(&mut cache, &mut l1, Some(s0)).unwrap();
    assert_eq!(plan_ckpt.page_copies.len(), 1);
    assert!(!ckpt_sealing.is_published(), "must be Sealing before poll");

    // Local sharing of a Sealing checkpoint via Pool::lease_from is allowed immediately.
    let (l_shared, plan_shared) = pool.lease_from(&mut cache, &ckpt_sealing, 6, 8).unwrap();
    assert_eq!(l_shared.page_table()[0], ckpt_sealing.page_ids()[0]);
    assert_eq!(plan_shared.page_copies.len(), 1);
    assert_eq!(plan_shared.page_copies[0].0, ckpt_sealing.page_ids()[1]);
    drop(l_shared);
    drop(plan_shared);
    drop(plan_ckpt);

    // 2. Concurrent cold request computing identical first page deduplicates onto canonical page.
    let (mut l2, _) = pool.lease(&mut cache, 8).unwrap();
    let orig_l2_p0 = l2.page_table()[0];
    assert_ne!(orig_l2_p0, l1.page_table()[0]);
    l2.advance_filled_tokens(&[10, 20, 30, 40]).unwrap();
    let sealed = pool.seal_full_pages(&mut cache, &mut l2, Some(s0)).unwrap();
    assert_eq!(sealed, 1);
    assert_eq!(
        l2.page_table()[0],
        l1.page_table()[0],
        "duplicate freeze must redirect page_table[0] to canonical resident page"
    );

    // 3. Poll transitions Sealing -> Published and enables cross-node P/D handoff gate.
    let reap = pool.poll(&mut cache).unwrap();
    assert!(reap.blocks_published >= 2);
    assert!(ckpt_sealing.is_published());

    // 4. Hydrate a fresh request directly from VeriCache after dropping local handles.
    drop(l1);
    drop(l2);
    drop(ckpt_sealing);
    let _ = pool.poll(&mut cache).unwrap();

    let hyd = pool
        .hydrate_from_cache(&mut cache, None, &[10, 20, 30, 40, 99], 4, 8, Some(s0))
        .unwrap();
    assert_eq!(hyd.hydrated_tokens, 4);
    assert_eq!(hyd.cache_hit_pages, 1);
    assert_eq!(hyd.hit_tiers, vec![Some(TierKind::Dram)]);
    // Writing to hydrated frozen page 0 must be rejected.
    assert!(matches!(
        hyd.lease.slot_for(0),
        Err(PoolError::FrozenPosition {
            pos: 0,
            frozen_tokens: 4
        })
    ));
    drop(hyd);
    let _ = pool.poll(&mut cache).unwrap();
    let _ = evict_cold(&mut cache, PAGED_ARENA, 8);
    assert_eq!(pool.stats(&cache).free_pages, 8);
    cache.shutdown().unwrap();
}

#[test]
fn per_seq_slot_fenced_reclamation_waits_for_sync_token() {
    let specs = vec![
        StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        },
        StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 1024,
        },
    ];
    let frame_size = recommended_frame_size(&specs).unwrap();
    let per_seq_size = recommended_per_seq_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "slot-fence");

    let mut cache = open_cpu_cache(frame_size, 8, per_seq_size, 2);
    let s0 = cache.register_stream(test_stream(0x1000)).unwrap();
    let pool = Pool::new(PoolConfig::from_specs(&specs, 8, 2).unwrap(), ns).unwrap();
    let (lease, _) = pool.lease(&mut cache, 4).unwrap();
    let sync = cache.record_sync(s0).unwrap();
    assert!(!cache.is_sync_retired(sync));
    lease.record_read(&mut cache, sync);
    drop(lease);

    // Before poll retires `sync`, slot 1 is quarantined and cannot be re-leased.
    assert_eq!(pool.stats(&cache).free_slots, 0);
    assert_eq!(pool.stats(&cache).quarantined_slots, 1);
    assert!(matches!(
        pool.lease(&mut cache, 4),
        Err(PoolError::Denied(Denied::Busy {
            needed_slots: 1,
            free_slots: 0,
            quarantined_slots: 1,
            ..
        }))
    ));

    // Poll retires `sync` and immediately reclaims the slot.
    let _ = pool.poll(&mut cache).unwrap();
    assert!(cache.is_sync_retired(sync));
    assert_eq!(pool.stats(&cache).free_slots, 1);
    assert_eq!(pool.stats(&cache).quarantined_slots, 0);
    cache.shutdown().unwrap();
}

#[test]
fn hybrid_and_unpaged_per_seq_native_freeze_and_hydrate() {
    // 1. Unpaged PerSeq-only pool: advance_filled_tokens tracks digest and hydrate restores exact slot.
    let unpaged_specs = vec![StateSpec::PerSeq {
        name: "rec".to_owned(),
        bytes_per_seq: 2048,
    }];
    let per_seq_size = recommended_per_seq_frame_size(&unpaged_specs).unwrap();
    let unpaged_ns = test_namespace(&unpaged_specs, "unpaged-per-seq");
    let mut unpaged_cache = open_cpu_cache(4096, 0, per_seq_size, 4);
    let unpaged_pool = Pool::new(
        PoolConfig::from_specs(&unpaged_specs, 0, 4).unwrap(),
        unpaged_ns,
    )
    .unwrap();

    let prompt = [11u32, 22, 33, 44, 55, 66];
    let (mut l_u, p_u) = unpaged_pool.lease(&mut unpaged_cache, 6).unwrap();
    assert_eq!(p_u.zero_slots, vec![l_u.slot_id().unwrap()]);
    let orig_slot = l_u.slot_id().unwrap();
    l_u.advance_filled_tokens(&prompt).unwrap();
    let ckpt_u = unpaged_pool
        .retire(&mut unpaged_cache, l_u, 6, None)
        .unwrap();
    assert_eq!(ckpt_u.slot_id(), Some(orig_slot));
    assert!(ckpt_u.is_published());
    drop(ckpt_u);
    let _ = unpaged_pool.poll(&mut unpaged_cache).unwrap();

    let hyd_u = unpaged_pool
        .hydrate_from_cache(&mut unpaged_cache, None, &prompt, 6, 8, None)
        .unwrap();
    assert_eq!(hyd_u.hydrated_tokens, 6);
    assert_eq!(hyd_u.per_seq_hit_tier, Some(TierKind::Dram));
    assert_eq!(
        hyd_u.copy_plan.slot_copy,
        Some((orig_slot, hyd_u.lease.slot_id().unwrap()))
    );
    assert_eq!(hyd_u.copy_plan.pinned_sources.len(), 1);
    drop(hyd_u);
    unpaged_cache.shutdown().unwrap();

    // 2. Hybrid Paged + PerSeq pool: exact boundary alignment & fallback when PerSeq is evicted.
    let hybrid_specs = vec![
        StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        },
        StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 1024,
        },
    ];
    let paged_sz = recommended_frame_size(&hybrid_specs).unwrap();
    let rec_sz = recommended_per_seq_frame_size(&hybrid_specs).unwrap();
    let hybrid_ns = test_namespace(&hybrid_specs, "hybrid-per-seq");
    let mut cache = open_cpu_cache(paged_sz, 16, rec_sz, 6);
    let pool = Pool::new(
        PoolConfig::from_specs(&hybrid_specs, 16, 6).unwrap(),
        hybrid_ns.clone(),
    )
    .unwrap();

    let full_prompt: Vec<u32> = (1..=12).collect(); // 3 full pages
    let (mut l_h, _) = pool.lease(&mut cache, 12).unwrap();
    l_h.advance_filled_tokens(&full_prompt[..4]).unwrap();
    let (ckpt4, _) = pool.checkpoint(&mut cache, &mut l_h, None).unwrap();
    let slot4 = ckpt4.slot_id().unwrap();
    l_h.advance_filled_tokens(&full_prompt[4..]).unwrap();
    let ckpt12 = pool.retire(&mut cache, l_h, 12, None).unwrap();
    let slot12 = ckpt12.slot_id().unwrap();
    drop(ckpt4);
    drop(ckpt12);
    let _ = pool.poll(&mut cache).unwrap();

    // Normal hydrate hits all 3 pages + PerSeq at len 12.
    let hyd12 = pool
        .hydrate_from_cache(&mut cache, None, &full_prompt, 12, 16, None)
        .unwrap();
    assert_eq!(hyd12.hydrated_tokens, 12);
    assert_eq!(hyd12.cache_hit_pages, 3);
    assert_eq!(hyd12.per_seq_hit_tier, Some(TierKind::Dram));
    assert_eq!(
        hyd12.copy_plan.slot_copy,
        Some((slot12, hyd12.lease.slot_id().unwrap()))
    );
    drop(hyd12);
    let _ = pool.poll(&mut cache).unwrap();

    // Evict ONLY the len=12 PerSeq entry -> hydrate must truncate cleanly to len=4 (where PerSeq exists)!
    let key12 = hybrid_ns.derive_per_seq_key(prefix_hash(&full_prompt), 12);
    cache
        .evict(PER_SEQ_ARENA, key12, TierKind::Dram, EvictMode::IfUnpinned)
        .unwrap();
    let hyd4 = pool
        .hydrate_from_cache(&mut cache, None, &full_prompt, 12, 16, None)
        .unwrap();
    assert_eq!(hyd4.hydrated_tokens, 4);
    assert_eq!(hyd4.cache_hit_pages, 1);
    assert_eq!(hyd4.per_seq_hit_tier, Some(TierKind::Dram));
    assert_eq!(
        hyd4.copy_plan.slot_copy,
        Some((slot4, hyd4.lease.slot_id().unwrap()))
    );
    drop(hyd4);
    let _ = pool.poll(&mut cache).unwrap();

    // Evict the remaining len=4 PerSeq entry -> hydrate must fall back cleanly to 0 + zero_slots!
    let key4 = hybrid_ns.derive_per_seq_key(prefix_hash(&full_prompt[..4]), 4);
    cache
        .evict(PER_SEQ_ARENA, key4, TierKind::Dram, EvictMode::IfUnpinned)
        .unwrap();
    let hyd0 = pool
        .hydrate_from_cache(&mut cache, None, &full_prompt, 12, 16, None)
        .unwrap();
    assert_eq!(hyd0.hydrated_tokens, 0);
    assert_eq!(hyd0.cache_hit_pages, 0);
    assert_eq!(hyd0.per_seq_hit_tier, None);
    assert_eq!(hyd0.copy_plan.slot_copy, None);
    assert_eq!(
        hyd0.copy_plan.zero_slots,
        vec![hyd0.lease.slot_id().unwrap()]
    );
    drop(hyd0);
    cache.shutdown().unwrap();
}

#[test]
fn randomized_1000_round_property_oracle_on_vericache_host_dram() {
    let specs = vec![
        StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        },
        StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 2048,
        },
    ];
    let frame_size = recommended_frame_size(&specs).unwrap();
    let per_seq_size = recommended_per_seq_frame_size(&specs).unwrap();
    let total_pages = 16u32;
    let total_slots = 8u32; // 7 usable slots
    let ns = test_namespace(&specs, "prop-1000");

    let mut cache = open_cpu_cache(frame_size, total_pages, per_seq_size, total_slots);
    let s0 = cache.register_stream(test_stream(0xA000)).unwrap();
    let pool = Pool::new(
        PoolConfig::from_specs(&specs, total_pages, total_slots).unwrap(),
        ns,
    )
    .unwrap();
    let mut local_ckpts: BTreeMap<Vec<u32>, Checkpoint> = BTreeMap::new();
    let mut rng = fastrand::Rng::with_seed(0xC0DE_5EED_1000);

    struct ActiveSeq {
        lease: Lease,
        tokens: Vec<u32>,
        checkpoints: Vec<(Checkpoint, Vec<u32>)>,
        logical_stamps: Vec<u64>,
    }

    let mut phys_page_stamps: Vec<[u64; 4]> = vec![[0; 4]; total_pages as usize];
    let mut phys_slot_stamps: Vec<u64> = vec![0; total_slots as usize];
    let mut seqs: Vec<ActiveSeq> = Vec::new();
    let mut next_stamp = 1u64;
    let mut total_sealing_shared = 0usize;
    let mut total_busy_recoveries = 0usize;

    let apply_oracle_plan = |plan: &CopyPlan, pages: &mut Vec<[u64; 4]>, slots: &mut Vec<u64>| {
        for &(src, dst) in &plan.page_copies {
            pages[dst as usize] = pages[src as usize];
        }
        if let Some((src, dst)) = plan.slot_copy {
            slots[dst as usize] = slots[src as usize];
        }
        for &z in &plan.zero_slots {
            slots[z as usize] = 0;
        }
    };

    let verify_seq_oracle = |seq: &ActiveSeq, pages: &[[u64; 4]]| {
        for (pos, &expected_stamp) in seq.logical_stamps.iter().enumerate() {
            let pid = seq.lease.page_table()[pos / 4] as usize;
            let off = pos % 4;
            assert_eq!(
                pages[pid][off], expected_stamp,
                "page stamp corruption at pos={pos}, pid={pid}, off={off}"
            );
        }
    };

    let recover_busy =
        |pool: &Pool, cache: &mut VeriCache, ckpts: &mut BTreeMap<Vec<u32>, Checkpoint>| {
            let _ = ckpts.pop_first();
            let _ = pool.poll(cache).unwrap();
            let _ = evict_cold(cache, PAGED_ARENA, 6);
            let _ = evict_cold(cache, PER_SEQ_ARENA, 6);
        };

    for _round in 1..=1000u64 {
        let action = rng.u8(0..100);
        match action {
            0..=22 if seqs.len() < 4 => {
                let prompt_len = rng.usize(1..=10);
                let target_len = prompt_len + rng.usize(0..=6);
                let prompt: Vec<u32> = (0..prompt_len).map(|_| rng.u32(1..=4)).collect();

                let matched = (1..=prompt.len()).rev().find_map(|len| {
                    local_ckpts
                        .get(&prompt[..len])
                        .cloned()
                        .map(|ckpt| (len, ckpt))
                });
                if let Some((matched_len, ckpt)) = matched
                    && matched_len == ckpt.token_len()
                {
                    if !ckpt.is_published() {
                        total_sealing_shared += 1;
                    }
                    match pool.lease_from(
                        &mut cache,
                        &ckpt,
                        matched_len,
                        target_len.max(matched_len),
                    ) {
                        Ok((lease, plan)) => {
                            apply_oracle_plan(&plan, &mut phys_page_stamps, &mut phys_slot_stamps);
                            let mut stamps = Vec::with_capacity(matched_len);
                            for pos in 0..matched_len {
                                let pid = lease.page_table()[pos / 4] as usize;
                                stamps.push(phys_page_stamps[pid][pos % 4]);
                            }
                            seqs.push(ActiveSeq {
                                lease,
                                tokens: prompt[..matched_len].to_vec(),
                                checkpoints: Vec::new(),
                                logical_stamps: stamps,
                            });
                        }
                        Err(PoolError::Denied(Denied::Busy { .. })) => {
                            recover_busy(&pool, &mut cache, &mut local_ckpts);
                            total_busy_recoveries += 1;
                        }
                        Err(e) => panic!("unexpected lease_from error: {e}"),
                    }
                } else {
                    match pool.lease(&mut cache, target_len) {
                        Ok((lease, plan)) => {
                            apply_oracle_plan(&plan, &mut phys_page_stamps, &mut phys_slot_stamps);
                            seqs.push(ActiveSeq {
                                lease,
                                tokens: Vec::new(),
                                checkpoints: Vec::new(),
                                logical_stamps: Vec::new(),
                            });
                        }
                        Err(PoolError::Denied(Denied::Busy { .. })) => {
                            recover_busy(&pool, &mut cache, &mut local_ckpts);
                            total_busy_recoveries += 1;
                        }
                        Err(e) => panic!("unexpected lease error: {e}"),
                    }
                }
            }
            23..=52 if !seqs.is_empty() => {
                let idx = rng.usize(0..seqs.len());
                let step_toks = rng.usize(1..=3);
                let new_cap = seqs[idx].lease.filled_len() + step_toks;
                if new_cap <= 16 {
                    if seqs[idx].lease.capacity_tokens() < new_cap {
                        match pool.ensure_capacity(&mut cache, &mut seqs[idx].lease, new_cap) {
                            Ok(()) => {}
                            Err(PoolError::Denied(Denied::Busy { .. })) => {
                                recover_busy(&pool, &mut cache, &mut local_ckpts);
                                total_busy_recoveries += 1;
                                continue;
                            }
                            Err(e) => panic!("unexpected grow error: {e}"),
                        }
                    }
                    let mut written = Vec::with_capacity(step_toks);
                    for _ in 0..step_toks {
                        let pos = seqs[idx].lease.filled_len() + written.len();
                        let (pid, off) = seqs[idx].lease.slot_for(pos).unwrap();
                        let stamp = next_stamp;
                        next_stamp += 1;
                        phys_page_stamps[pid as usize][off as usize] = stamp;
                        seqs[idx].logical_stamps.push(stamp);
                        written.push(rng.u32(1..=4));
                    }
                    seqs[idx].lease.advance_filled_tokens(&written).unwrap();
                    seqs[idx].tokens.extend_from_slice(&written);
                    let sync = cache.record_sync(s0).unwrap();
                    seqs[idx].lease.record_read(&mut cache, sync);

                    if rng.bool() {
                        let old_pages = seqs[idx].lease.page_table().to_vec();
                        let _ = pool
                            .seal_full_pages(&mut cache, &mut seqs[idx].lease, Some(s0))
                            .unwrap();
                        for (p, &old_pid) in old_pages
                            .iter()
                            .enumerate()
                            .take(seqs[idx].lease.shared_pages())
                        {
                            let new_pid = seqs[idx].lease.page_table()[p];
                            if new_pid != old_pid {
                                for (off, &stamp) in
                                    phys_page_stamps[new_pid as usize].iter().enumerate()
                                {
                                    seqs[idx].logical_stamps[p * 4 + off] = stamp;
                                }
                            }
                        }
                    }
                    verify_seq_oracle(&seqs[idx], &phys_page_stamps);
                }
            }
            53..=67 if !seqs.is_empty() => {
                let idx = rng.usize(0..seqs.len());
                if seqs[idx].lease.filled_len() > 0 {
                    match pool.checkpoint(&mut cache, &mut seqs[idx].lease, Some(s0)) {
                        Ok((ckpt, plan)) => {
                            apply_oracle_plan(&plan, &mut phys_page_stamps, &mut phys_slot_stamps);
                            for pos in 0..seqs[idx].lease.filled_len() {
                                let pid = seqs[idx].lease.page_table()[pos / 4] as usize;
                                seqs[idx].logical_stamps[pos] = phys_page_stamps[pid][pos % 4];
                            }
                            let toks = seqs[idx].tokens.clone();
                            local_ckpts.insert(toks.clone(), ckpt.clone());
                            seqs[idx].checkpoints.push((ckpt, toks));
                            verify_seq_oracle(&seqs[idx], &phys_page_stamps);
                        }
                        Err(PoolError::Denied(Denied::Busy { .. })) => {
                            recover_busy(&pool, &mut cache, &mut local_ckpts);
                            total_busy_recoveries += 1;
                        }
                        Err(e) => panic!("unexpected checkpoint error: {e}"),
                    }
                }
            }
            68..=76 if !seqs.is_empty() && seqs.len() < 4 => {
                let idx = rng.usize(0..seqs.len());
                let split_len = seqs[idx].lease.filled_len();
                let child_target = (split_len + rng.usize(0..=4)).min(16);
                match pool.fork(
                    &mut cache,
                    &mut seqs[idx].lease,
                    split_len,
                    child_target,
                    Some(s0),
                ) {
                    Ok((child, plan)) => {
                        apply_oracle_plan(&plan, &mut phys_page_stamps, &mut phys_slot_stamps);
                        for pos in 0..seqs[idx].lease.filled_len() {
                            let pid = seqs[idx].lease.page_table()[pos / 4] as usize;
                            seqs[idx].logical_stamps[pos] = phys_page_stamps[pid][pos % 4];
                        }
                        let child_tokens = seqs[idx].tokens.clone();
                        let mut child_stamps = Vec::with_capacity(split_len);
                        for pos in 0..split_len {
                            let pid = child.page_table()[pos / 4] as usize;
                            child_stamps.push(phys_page_stamps[pid][pos % 4]);
                        }
                        seqs.push(ActiveSeq {
                            lease: child,
                            tokens: child_tokens,
                            checkpoints: Vec::new(),
                            logical_stamps: child_stamps,
                        });
                    }
                    Err(PoolError::Denied(Denied::Busy { .. })) => {
                        recover_busy(&pool, &mut cache, &mut local_ckpts);
                        total_busy_recoveries += 1;
                    }
                    Err(e) => panic!("unexpected fork error: {e}"),
                }
            }
            77..=83 if !seqs.is_empty() => {
                let idx = rng.usize(0..seqs.len());
                if let Some((ckpt, toks)) = seqs[idx].checkpoints.pop() {
                    match pool.rollback(&mut cache, &mut seqs[idx].lease, &ckpt, Some(s0)) {
                        Ok(plan) => {
                            apply_oracle_plan(&plan, &mut phys_page_stamps, &mut phys_slot_stamps);
                            let len = ckpt.token_len();
                            seqs[idx].tokens = toks;
                            let mut restored = Vec::with_capacity(len);
                            for pos in 0..len {
                                let pid = seqs[idx].lease.page_table()[pos / 4] as usize;
                                restored.push(phys_page_stamps[pid][pos % 4]);
                            }
                            seqs[idx].logical_stamps = restored;
                        }
                        Err(PoolError::Denied(Denied::Busy { .. })) => {
                            recover_busy(&pool, &mut cache, &mut local_ckpts);
                            total_busy_recoveries += 1;
                        }
                        Err(e) => panic!("unexpected rollback error: {e}"),
                    }
                }
            }
            84..=91 if !seqs.is_empty() => {
                let idx = rng.usize(0..seqs.len());
                let seq = seqs.swap_remove(idx);
                if seq.lease.filled_len() > 0 && rng.bool() {
                    let len = seq.lease.filled_len();
                    let ckpt = pool.retire(&mut cache, seq.lease, len, Some(s0)).unwrap();
                    local_ckpts.insert(seq.tokens, ckpt);
                } else {
                    drop(seq);
                }
            }
            _ => {
                if rng.bool() {
                    let _ = local_ckpts.pop_first();
                }
                let _ = pool.poll(&mut cache).unwrap();
            }
        }
    }

    seqs.clear();
    local_ckpts.clear();
    let _ = pool.poll(&mut cache).unwrap();
    let _ = evict_cold(&mut cache, PAGED_ARENA, total_pages as usize);
    let _ = evict_cold(&mut cache, PER_SEQ_ARENA, total_slots as usize);
    let _ = pool.poll(&mut cache).unwrap();

    let final_stats = pool.stats(&cache);
    assert_eq!(
        final_stats.free_pages, total_pages as usize,
        "page leak detected after 1000 randomized rounds"
    );
    assert_eq!(
        final_stats.free_slots,
        (total_slots - 1) as usize,
        "slot leak detected after 1000 randomized rounds"
    );
    assert_eq!(final_stats.quarantined_slots, 0);
    let _ = (
        total_sealing_shared,
        total_busy_recoveries,
        BTreeMap::<u32, u32>::new(),
    );
    cache.shutdown().unwrap();
}

#[test]
fn fenced_abort_drop_rollback_and_per_seq_sealing_lifecycle() {
    let specs = vec![
        StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        },
        StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 1024,
        },
    ];
    let frame_size = recommended_frame_size(&specs).unwrap();
    let per_seq_size = recommended_per_seq_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "fencing-and-lifecycle");

    let mut cache = open_cpu_cache(frame_size, 12, per_seq_size, 6);
    let s0 = cache.register_stream(test_stream(0x3000)).unwrap();
    let pool = Pool::new(PoolConfig::from_specs(&specs, 12, 6).unwrap(), ns).unwrap();

    // 1. set_in_flight_stream fences dropped MutBlocks (pages AND PerSeq slot) until poll.
    let (mut l_drop, _) = pool.lease(&mut cache, 8).unwrap();
    l_drop.set_in_flight_stream(Some(s0));
    assert_eq!(l_drop.in_flight_stream(), Some(s0));
    assert_eq!(pool.stats(&cache).free_pages, 10);
    assert_eq!(pool.stats(&cache).free_slots, 4);
    drop(l_drop);
    assert_eq!(pool.stats(&cache).free_pages, 10);
    assert_eq!(pool.stats(&cache).free_slots, 4);
    let reap = pool.poll(&mut cache).unwrap();
    assert_eq!(reap.blocks_reclaimed, 3); // 2 pages + 1 per_seq slot
    assert_eq!(reap.blocks_failed, 0);
    assert_eq!(pool.stats(&cache).free_pages, 12);
    assert_eq!(pool.stats(&cache).free_slots, 5);

    // 2. Explicit Pool::abort fences written pages & slot while immediately freeing unwritten pages.
    let (mut l_abort, _) = pool.lease(&mut cache, 8).unwrap();
    l_abort.advance_filled_tokens(&[1, 2]).unwrap(); // page 0 written; page 1 unwritten
    pool.abort(&mut cache, l_abort, Some(s0)).unwrap();
    assert_eq!(pool.stats(&cache).free_pages, 11);
    assert_eq!(pool.stats(&cache).free_slots, 4);
    let reap_a = pool.poll(&mut cache).unwrap();
    assert_eq!(reap_a.blocks_reclaimed, 2); // written page 0 + per_seq slot
    assert_eq!(reap_a.blocks_failed, 0);
    assert_eq!(pool.stats(&cache).free_pages, 12);
    assert_eq!(pool.stats(&cache).free_slots, 5);

    // 3. Rollback prefers unwritten reserved page for tail reuse; PerSeq checkpoint freezes in Sealing.
    let (mut l_rb, _) = pool.lease(&mut cache, 12).unwrap();
    l_rb.advance_filled_tokens(&[10, 20]).unwrap();
    let (ckpt, ckpt_plan) = pool.checkpoint(&mut cache, &mut l_rb, Some(s0)).unwrap();
    assert!(ckpt_plan.slot_copy.is_some());
    assert!(!ckpt.is_published());
    assert_eq!(ckpt.slot_block().unwrap().state(), BlockState::Sealing);
    let _ = pool.poll(&mut cache).unwrap();
    assert!(ckpt.is_published());
    let unwritten_pid = l_rb.page_table()[1];
    let rb_plan = pool
        .rollback(&mut cache, &mut l_rb, &ckpt, Some(s0))
        .unwrap();
    assert_eq!(rb_plan.page_copies[0].1, unwritten_pid);
    assert_eq!(
        rb_plan.slot_copy,
        Some((ckpt.slot_id().unwrap(), l_rb.slot_id().unwrap()))
    );

    // 4. Retire freezes PerSeq slot asynchronously on stream s0.
    l_rb.advance_filled_tokens(&[30, 40]).unwrap();
    let retired = pool.retire(&mut cache, l_rb, 4, Some(s0)).unwrap();
    assert!(!retired.is_published());
    assert_eq!(retired.slot_block().unwrap().state(), BlockState::Sealing);
    let _ = pool.poll(&mut cache).unwrap();
    assert!(retired.is_published());
    drop(ckpt);
    drop(retired);
    drop(ckpt_plan);
    drop(rb_plan);
    let _ = pool.poll(&mut cache).unwrap();
    let _ = evict_cold(&mut cache, PAGED_ARENA, 12);
    let _ = evict_cold(&mut cache, PER_SEQ_ARENA, 6);
    assert_eq!(pool.stats(&cache).free_pages, 12);
    assert_eq!(pool.stats(&cache).free_slots, 5);
    cache.shutdown().unwrap();
}

#[test]
fn hydrate_with_single_usable_per_seq_slot_falls_back_cleanly_without_busy_deadlock() {
    let specs = vec![
        StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        },
        StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 1024,
        },
    ];
    let frame_size = recommended_frame_size(&specs).unwrap();
    let per_seq_size = recommended_per_seq_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "single-usable-slot-fallback");

    // total_slots = 2 -> 1 reserved NULL_SLOT_ID + 1 usable slot (cannot hold src + dst at once).
    let mut cache = open_cpu_cache(frame_size, 8, per_seq_size, 2);
    let pool = Pool::new(PoolConfig::from_specs(&specs, 8, 2).unwrap(), ns).unwrap();

    // Seed a published KV page + PerSeq snapshot into the single usable slot, then evict the cold
    // PerSeq slot so the 1 usable slot is free for a new cold sequence.
    let (mut l1, _) = pool.lease(&mut cache, 8).unwrap();
    l1.advance_filled_tokens(&[1, 2, 3, 4]).unwrap();
    let ckpt = pool.retire(&mut cache, l1, 4, None).unwrap();
    drop(ckpt);
    let _ = pool.poll(&mut cache).unwrap();
    let _ = evict_cold(&mut cache, PER_SEQ_ARENA, 2);

    // Hydrating a continuation when usable_slots == 1 must fall back to 0 hydrated tokens and
    // succeed with a fresh zeroed mutable slot rather than failing on a 2-slot copy requirement.
    let hyd = pool
        .hydrate_from_cache(&mut cache, None, &[1, 2, 3, 4, 5], 4, 8, None)
        .expect("single usable PerSeq slot must fall back cleanly to fresh lease");
    assert_eq!(hyd.hydrated_tokens, 0);
    assert!(hyd.copy_plan.slot_copy.is_none());
    assert_eq!(hyd.copy_plan.zero_slots.len(), 1);
    drop(hyd);
    let _ = pool.poll(&mut cache).unwrap();
    let _ = evict_cold(&mut cache, PAGED_ARENA, 8);
    let _ = evict_cold(&mut cache, PER_SEQ_ARENA, 2);
    cache.shutdown().unwrap();
}

#[test]
fn probe_prefix_respects_paged_contiguity_and_hybrid_per_seq_alignment() {
    let specs = vec![
        StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        },
        StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 1024,
        },
    ];
    let frame_size = recommended_frame_size(&specs).unwrap();
    let per_seq_size = recommended_per_seq_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "probe-prefix-hybrid");
    let mut cache = open_cpu_cache(frame_size, 12, per_seq_size, 4);
    let pool = Pool::new(PoolConfig::from_specs(&specs, 12, 4).unwrap(), ns).unwrap();

    let tokens: Vec<u32> = (1..=16).collect();
    // Cold pool returns empty probe.
    assert!(pool.probe_prefix(&cache, &tokens, 16).is_empty());

    // Seal 2 full KV pages WITHOUT a PerSeq checkpoint -> hybrid probe must report 0 hits
    // because hydrate_from_cache cannot resume PerSeq state without a matching slot snapshot.
    let (mut lease, _) = pool.lease(&mut cache, 16).unwrap();
    lease.advance_filled_tokens(&tokens[..8]).unwrap();
    assert_eq!(
        pool.seal_full_pages(&mut cache, &mut lease, None).unwrap(),
        2
    );
    assert!(pool.probe_prefix(&cache, &tokens, 16).is_empty());

    // Capture a PerSeq checkpoint at token 8 (page 2), then seal page 3 (token 12) without
    // another PerSeq checkpoint -> probe must truncate to 2 pages (token 8), matching hydrate.
    let (ckpt, _) = pool.checkpoint(&mut cache, &mut lease, None).unwrap();
    drop(ckpt);
    lease.advance_filled_tokens(&tokens[8..12]).unwrap();
    assert_eq!(
        pool.seal_full_pages(&mut cache, &mut lease, None).unwrap(),
        1
    );
    assert_eq!(
        pool.probe_prefix(&cache, &tokens, 16),
        vec![TierKind::Dram, TierKind::Dram]
    );
    assert_eq!(pool.probe_prefix(&cache, &tokens, 7), vec![]);

    pool.abort(&mut cache, lease, None).unwrap();
    let _ = pool.poll(&mut cache).unwrap();
    let _ = evict_cold(&mut cache, PAGED_ARENA, 12);
    let _ = evict_cold(&mut cache, PER_SEQ_ARENA, 4);
    cache.shutdown().unwrap();
}

#[test]
fn lease_paged_only_preserves_all_per_seq_slots_even_when_single_usable_slot() {
    let specs = vec![
        StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        },
        StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 1024,
        },
    ];
    let frame_size = recommended_frame_size(&specs).unwrap();
    let per_seq_size = recommended_per_seq_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "paged-only-pad");
    // total_slots = 2 -> slot 0 reserved, exactly 1 usable PerSeq slot.
    let mut cache = open_cpu_cache(frame_size, 8, per_seq_size, 2);
    let pool = Pool::new(PoolConfig::from_specs(&specs, 8, 2).unwrap(), ns).unwrap();

    let pad_lease = pool
        .lease_paged_only(&mut cache, 1)
        .expect("paged-only padding lease must succeed");
    assert_eq!(pad_lease.page_table().len(), 1);
    assert_eq!(pad_lease.slot_id(), None);
    let stats_with_pad = pool.stats(&cache);
    assert_eq!(stats_with_pad.free_pages, 7);
    assert_eq!(stats_with_pad.usable_slots, 1);
    assert_eq!(stats_with_pad.free_slots, 1);

    // The sole usable PerSeq slot remains available for an active request lease!
    let (req_lease, _) = pool
        .lease(&mut cache, 4)
        .expect("sole usable PerSeq slot must remain free alongside pad_lease");
    assert_eq!(req_lease.slot_id(), Some(1));
    assert_eq!(pool.stats(&cache).free_slots, 0);

    drop(req_lease);
    drop(pad_lease);
    let _ = pool.poll(&mut cache).unwrap();
    let stats_after = pool.stats(&cache);
    assert_eq!(stats_after.free_pages, 8);
    assert_eq!(stats_after.free_slots, 1);
    cache.shutdown().unwrap();
}

#[test]
fn hydrate_hybrid_paged_and_per_seq_long_prefix_scales_linearly() {
    let specs = vec![
        StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 64,
            tokens_per_page: 4,
        },
        StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 256,
        },
    ];
    let frame_size = recommended_frame_size(&specs).unwrap();
    let per_seq_size = recommended_per_seq_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "hybrid-long-prefix");
    let total_pages = 320u32;
    let total_slots = 16u32;
    let mut cache = open_cpu_cache(frame_size, total_pages, per_seq_size, total_slots);
    let pool = Pool::new(
        PoolConfig::from_specs(&specs, total_pages, total_slots).unwrap(),
        ns,
    )
    .unwrap();

    // Populate a 200-page (800-token) prompt, capturing a PerSeq checkpoint at page 150 (token 600)
    // and sealing all 200 KV pages.
    let prefix_pages = 200usize;
    let ckpt_pages = 150usize;
    let prompt: Vec<u32> = (1..=(prefix_pages * 4) as u32).collect();
    let (mut seed_lease, _) = pool.lease(&mut cache, prompt.len() + 8).unwrap();
    seed_lease
        .advance_filled_tokens(&prompt[..ckpt_pages * 4])
        .unwrap();
    assert_eq!(
        pool.seal_full_pages(&mut cache, &mut seed_lease, None)
            .unwrap(),
        ckpt_pages
    );
    let (ckpt, _) = pool.checkpoint(&mut cache, &mut seed_lease, None).unwrap();
    drop(ckpt);
    seed_lease
        .advance_filled_tokens(&prompt[ckpt_pages * 4..])
        .unwrap();
    assert_eq!(
        pool.seal_full_pages(&mut cache, &mut seed_lease, None)
            .unwrap(),
        prefix_pages - ckpt_pages
    );
    pool.abort(&mut cache, seed_lease, None).unwrap();
    let _ = pool.poll(&mut cache).unwrap();

    // Query with a prompt that shares all 200 pages and appends 4 new tokens.
    // Streaming PrefixHasher + locate_batch must resolve in O(N) and truncate cleanly to the
    // latest PerSeq checkpoint at 150 pages (600 tokens).
    let mut query = prompt.clone();
    query.extend_from_slice(&[99_001, 99_002, 99_003, 99_004]);
    let probe = pool.probe_prefix(&cache, &query, query.len());
    assert_eq!(probe.len(), ckpt_pages);

    let hyd = pool
        .hydrate_from_cache(&mut cache, None, &query, query.len(), query.len() + 8, None)
        .unwrap();
    assert_eq!(hyd.hydrated_tokens, ckpt_pages * 4);
    assert_eq!(hyd.lease.shared_pages(), ckpt_pages);
    assert_eq!(hyd.lease.filled_len(), ckpt_pages * 4);
    assert!(hyd.lease.slot_id().is_some());
    assert!(hyd.copy_plan.slot_copy.is_some());

    pool.abort(&mut cache, hyd.lease, None).unwrap();
    let _ = pool.poll(&mut cache).unwrap();
    let _ = evict_cold(&mut cache, PAGED_ARENA, total_pages as usize);
    let _ = evict_cold(&mut cache, PER_SEQ_ARENA, total_slots as usize);
    cache.shutdown().unwrap();
}

#[test]
fn media_span_hashing_is_chunk_boundary_independent() {
    let tokens: Vec<u32> = vec![10, 20, 999, 999, 999, 999, 999, 30, 40, 50];
    let img_a = MediaSpan {
        start_pos: 2,
        token_len: 5,
        modality: MediaModality::Image,
        content_sha256: [0x11; 32],
    };
    let img_b = MediaSpan {
        start_pos: 2,
        token_len: 5,
        modality: MediaModality::Image,
        content_sha256: [0x22; 32],
    };
    let vid_a = MediaSpan {
        start_pos: 2,
        token_len: 5,
        modality: MediaModality::Video,
        content_sha256: [0x11; 32],
    };

    let oneshot = PrefixHasher::digest_of_with_media(&tokens, &[img_a]);
    let mut chunked = PrefixHasher::new();
    chunked.update_tokens_with_media(0, &tokens[..3], &[img_a]);
    chunked.update_tokens_with_media(3, &tokens[3..6], &[img_a]);
    chunked.update_tokens_with_media(6, &tokens[6..], &[img_a]);
    assert_eq!(oneshot, chunked.digest());

    // Different image payload or modality with identical placeholder token IDs must never collide.
    assert_ne!(
        oneshot,
        PrefixHasher::digest_of_with_media(&tokens, &[img_b])
    );
    assert_ne!(
        oneshot,
        PrefixHasher::digest_of_with_media(&tokens, &[vid_a])
    );
    assert_ne!(oneshot, PrefixHasher::digest_of(&tokens));
    // Empty media slice matches pure-text digest bit-for-bit.
    assert_eq!(
        PrefixHasher::digest_of_with_media(&tokens, &[]),
        PrefixHasher::digest_of(&tokens)
    );
}

#[test]
fn unaligned_hybrid_cosnapshot_nonblocking_hydrate_and_lru_sim_eviction() {
    let specs = vec![
        StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        },
        StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 1024,
        },
    ];
    let paged_sz = recommended_frame_size(&specs).unwrap();
    let rec_sz = recommended_per_seq_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "hybrid-unaligned-cosnapshot");
    let mut cache = open_cpu_cache(paged_sz, 16, rec_sz, 6);
    let pool = Pool::new(PoolConfig::from_specs(&specs, 16, 6).unwrap(), ns).unwrap();

    // 1. Exact unaligned turn boundary (6 tokens = 1 full page + 2-token partial tail + PerSeq).
    let prompt: Vec<u32> = vec![10, 20, 30, 40, 50, 60];
    let (mut lease, _) = pool.lease(&mut cache, 8).unwrap();
    lease.advance_filled_tokens(&prompt).unwrap();
    let ckpt = pool.retire(&mut cache, lease, 6, None).unwrap();
    assert_eq!(ckpt.token_len(), 6);
    drop(ckpt);
    let _ = pool.poll(&mut cache).unwrap();

    // Non-blocking begin_hydrate / poll_hydrate restores all 6 tokens across PAGED + PER_SEQ.
    let job = begin_hydrate(
        &pool,
        &mut cache,
        HydrateRequest {
            tenant: TenantId::DEFAULT,
            local_prefix: None,
            prompt_tokens: &prompt,
            media_spans: &[],
            max_hydrate_tokens: 6,
            target_tokens: 12,
            stream: None,
            remote_grants: None,
        },
    )
    .unwrap();
    let hyd = match poll_hydrate(&pool, &mut cache, job).unwrap() {
        HydrateStep::Ready(r) => r,
        HydrateStep::Pending(_) => panic!("CPU DRAM stage must resolve immediately"),
    };
    assert_eq!(hyd.hydrated_tokens, 6);
    assert_eq!(hyd.cache_hit_pages, 1);
    assert_eq!(hyd.copy_plan.page_copies.len(), 1);
    assert!(hyd.copy_plan.slot_copy.is_some());
    assert_eq!(hyd.per_seq_hit_tier, Some(TierKind::Dram));

    // Another tenant must NOT see TenantId::DEFAULT's entries (strict tenant isolation).
    let job_other = begin_hydrate(
        &pool,
        &mut cache,
        HydrateRequest {
            tenant: TenantId(7),
            local_prefix: None,
            prompt_tokens: &prompt,
            media_spans: &[],
            max_hydrate_tokens: 6,
            target_tokens: 8,
            stream: None,
            remote_grants: None,
        },
    )
    .unwrap();
    let hyd_other = match poll_hydrate(&pool, &mut cache, job_other).unwrap() {
        HydrateStep::Ready(r) => r,
        HydrateStep::Pending(_) => panic!("CPU DRAM stage must resolve immediately"),
    };
    assert_eq!(hyd_other.hydrated_tokens, 0);
    drop(hyd_other);
    drop(hyd);
    let _ = pool.poll(&mut cache).unwrap();
    cache.shutdown().unwrap();

    // 2. Verify `evict_cold_cpu_dram` obeys deterministic 2-band LRU order (not slot-index order).
    let paged_only = vec![StateSpec::Paged {
        name: "kv".to_owned(),
        bytes_per_token: 256,
        tokens_per_page: 4,
    }];
    let mut sim_cache = crate::sim_cache::open_cpu_sim_cache(
        &paged_only,
        &crate::sim_cache::CpuSimCacheConfig::new(4, 0),
    )
    .unwrap();
    let sim_ns = test_namespace(&paged_only, "sim-lru-order");
    let k0 = sim_ns.derive_full_page_key(prefix_hash(&[1, 2, 3, 4]), 0);
    let k1 = sim_ns.derive_full_page_key(prefix_hash(&[5, 6, 7, 8]), 0);
    let m0 = sim_cache.alloc_mut(PAGED_ARENA, TierKind::Dram).unwrap();
    let b0 = sim_cache
        .freeze_sync(m0, k0, vericache::SealMode::InsertIfAbsent)
        .unwrap()
        .block;
    let m1 = sim_cache.alloc_mut(PAGED_ARENA, TierKind::Dram).unwrap();
    let b1 = sim_cache
        .freeze_sync(m1, k1, vericache::SealMode::InsertIfAbsent)
        .unwrap()
        .block;
    assert_eq!(b0.slot_index(), 0);
    assert_eq!(b1.slot_index(), 1);
    drop(b0);
    drop(b1);
    // Touch k0 (physical slot 0) so k1 (physical slot 1) becomes the LRU victim.
    let touched = sim_cache.pin(PAGED_ARENA, k0, TierKind::Dram).unwrap();
    assert!(touched.is_some());
    drop(touched);
    assert_eq!(
        crate::sim_cache::evict_cold_cpu_dram(&mut sim_cache, PAGED_ARENA, 1),
        1
    );
    assert!(
        sim_cache
            .locate(PAGED_ARENA, k0)
            .has_published_on(TierKind::Dram),
        "recently touched slot 0 must survive LRU eviction"
    );
    assert!(
        !sim_cache
            .locate(PAGED_ARENA, k1)
            .has_published_on(TierKind::Dram),
        "cold slot 1 must be evicted before recently touched slot 0"
    );
    crate::sim_cache::close_cpu_sim_cache(sim_cache).unwrap();
}

#[test]
fn probe_boundaries_shrink_reserved_pure_paged_partial_tail_and_pd_manifest_checks() {
    // 1. Pure-Paged pool: checkpoint unaligned partial tail (6 tokens, tpp=4 -> 1 full + 2 tail),
    //    drop checkpoint, and verify hydrate_from_cache restores all 6 tokens via Copy-On-Import!
    let mut cache = open_cpu_cache(4096, 8, None, 0);
    let cfg = PoolConfig::new(8, 4, 0, false).unwrap();
    let ns = KeyNamespace::new("tenant-pd", [7u8; 32])
        .unwrap()
        .with_weight_epoch(3);
    let pool = Pool::new(cfg, ns).unwrap();

    let prompt: Vec<u32> = (10..16).collect(); // 6 tokens (1 full page + 2 partial tail)
    let (mut lease, _plan) = pool.lease(&mut cache, 8).unwrap();
    lease.advance_filled_tokens(&prompt).unwrap();
    let (ckpt, _ckpt_plan) = pool.checkpoint(&mut cache, &mut lease, None).unwrap();
    assert!(ckpt.is_published());

    // Non-destructive grow + shrink_reserved_to preserves live lease and returns freed pages.
    let before_free = pool.stats(&cache).free_pages;
    let before_cap = lease.capacity_pages();
    pool.ensure_capacity(&mut cache, &mut lease, 16).unwrap();
    assert_eq!(lease.capacity_pages(), 4);
    assert_eq!(
        pool.stats(&cache).free_pages,
        before_free - (4 - before_cap)
    );
    pool.shrink_reserved_to(&mut cache, &mut lease, before_cap)
        .unwrap();
    assert_eq!(lease.capacity_pages(), before_cap);
    assert_eq!(pool.stats(&cache).free_pages, before_free);
    assert!(pool.shrink_reserved_to(&mut cache, &mut lease, 1).is_err());

    drop(lease);
    drop(ckpt);
    let _ = pool.poll(&mut cache).unwrap();

    // Hydrate 6 tokens (max_hydrate_tokens = 6, prompt has 7 tokens -> 1 full + 2 tail).
    let mut decode_prompt = prompt.clone();
    decode_prompt.push(99);
    let hyd = pool
        .hydrate_from_cache(&mut cache, None, &decode_prompt, 6, 12, None)
        .unwrap();
    assert_eq!(hyd.hydrated_tokens, 6);
    assert_eq!(hyd.lease.filled_len(), 6);
    assert_eq!(hyd.lease.shared_pages(), 1);
    assert_eq!(hyd.copy_plan.page_copies.len(), 1);
    drop(hyd);

    // 2. probe_hydratable_boundaries returns exact sorted boundary set.
    let bounds = pool.probe_hydratable_boundaries(&cache, &decode_prompt, 6);
    assert_eq!(bounds.len(), 1);
    assert_eq!(bounds[0].0, 4);

    // 3. PdRankManifest validation rejects mismatched layout_fingerprint and weight_epoch.
    let bad_fp = crate::PdRankManifest {
        source_node_id: 1,
        layout_fingerprint: [9u8; 32],
        weight_epoch: 3,
        tokens_per_page: 4,
        token_len: 6,
        page_grants: Vec::new(),
        per_seq_grant: None,
    };
    assert!(crate::begin_pd_import(&pool, &mut cache, &bad_fp, &decode_prompt, 12, None).is_err());
    let bad_epoch = crate::PdRankManifest {
        source_node_id: 1,
        layout_fingerprint: [7u8; 32],
        weight_epoch: 4,
        tokens_per_page: 4,
        token_len: 6,
        page_grants: Vec::new(),
        per_seq_grant: None,
    };
    assert!(
        crate::begin_pd_import(&pool, &mut cache, &bad_epoch, &decode_prompt, 12, None).is_err()
    );

    // Local-hit-only P/D import succeeds cleanly with 0 RDMA pulls required!
    let ok_manifest = crate::PdRankManifest {
        source_node_id: 1,
        layout_fingerprint: [7u8; 32],
        weight_epoch: 3,
        tokens_per_page: 4,
        token_len: 6,
        page_grants: Vec::new(),
        per_seq_grant: None,
    };
    let job =
        crate::begin_pd_import(&pool, &mut cache, &ok_manifest, &decode_prompt, 12, None).unwrap();
    match crate::poll_pd_import(&pool, &mut cache, job).unwrap() {
        crate::PdImportStep::Ready(res) => assert_eq!(res.hydrated_tokens, 6),
        crate::PdImportStep::Pending(_) => panic!("local-only P/D import must resolve immediately"),
    }

    cache.shutdown().unwrap();

    // 4. Hybrid Paged + PerSeq boundary-set probe skips pages without PerSeq checkpoint.
    let mut hcache = open_cpu_cache(4096, 8, Some(4096), 4);
    let hcfg = PoolConfig::new(8, 4, 4, true).unwrap();
    let hpool = Pool::new(hcfg, KeyNamespace::new("t-hyb", [3u8; 32]).unwrap()).unwrap();
    let hprompt: Vec<u32> = (100..112).collect(); // 12 tokens = 3 full pages
    let (mut hlease, _) = hpool.lease(&mut hcache, 12).unwrap();
    hlease.advance_filled_tokens(&hprompt[..4]).unwrap();
    let (c4, _) = hpool.checkpoint(&mut hcache, &mut hlease, None).unwrap();
    hlease.advance_filled_tokens(&hprompt[4..12]).unwrap();
    let (c12, _) = hpool.checkpoint(&mut hcache, &mut hlease, None).unwrap();
    drop(hlease);
    drop(c4);
    drop(c12);
    let _ = hpool.poll(&mut hcache).unwrap();
    let hbounds = hpool.probe_hydratable_boundaries(&hcache, &hprompt, 12);
    let lens: Vec<usize> = hbounds.iter().map(|(l, _)| *l).collect();
    assert_eq!(
        lens,
        vec![4, 12],
        "must list only boundaries with BOTH paged prefix and PerSeq checkpoint (skipping 8)"
    );
    hcache.shutdown().unwrap();
}

#[test]
fn per_seq_only_from_specs_clamps_unused_pages_and_leases_cleanly() {
    let specs = vec![StateSpec::PerSeq {
        name: "rec".to_owned(),
        bytes_per_seq: 1024,
    }];
    let per_seq_size = recommended_per_seq_frame_size(&specs).unwrap();
    let cfg = PoolConfig::from_specs(&specs, 64, 8).expect("per-seq-only PoolConfig");
    assert_eq!(cfg.total_pages(), 0);
    assert_eq!(cfg.usable_slots(), 7);
    assert!(cfg.has_per_seq());

    let ns = test_namespace(&specs, "per-seq-only-clamp");
    let mut cache = open_cpu_cache(0, 0, per_seq_size, 8);
    let pool = Pool::new(cfg, ns).expect("pool");
    assert!(pool.is_unpaged());
    let (lease, plan) = pool
        .lease(&mut cache, 13)
        .expect("unpaged per-seq lease must ignore unused kv_pool_pages");
    assert!(lease.page_table().is_empty());
    assert!(lease.slot_id().is_some());
    assert_eq!(plan.zero_slots.len(), 1);
    drop(lease);
    let _ = pool.poll(&mut cache).unwrap();
    cache.shutdown().unwrap();

    // Symmetric check: paged-only specs clamp unused per_seq_slots to 0.
    let paged_specs = vec![StateSpec::Paged {
        name: "kv".to_owned(),
        bytes_per_token: 256,
        tokens_per_page: 4,
    }];
    let pcfg = PoolConfig::from_specs(&paged_specs, 16, 8).expect("paged-only PoolConfig");
    assert_eq!(pcfg.total_pages(), 16);
    assert_eq!(pcfg.total_slots(), 0);
    assert!(!pcfg.has_per_seq());
}

#[test]
fn speculative_savepoint_begin_commit_rollback_zero_catalog_churn() {
    let specs = vec![
        StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 128,
            tokens_per_page: 4,
        },
        StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 512,
        },
    ];
    let paged_sz = recommended_frame_size(&specs).unwrap();
    let rec_sz = recommended_per_seq_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "speculative-savepoint");
    let mut cache = open_cpu_cache(paged_sz, 8, rec_sz, 4);
    let pool = Pool::new(PoolConfig::from_specs(&specs, 8, 4).unwrap(), ns).unwrap();

    let (mut lease, _) = pool.lease(&mut cache, 16).unwrap();
    let initial_pages = lease.page_table().to_vec();
    let orig_slot = lease.slot_id().expect("initial per-seq slot");
    assert_eq!(pool.stats(&cache).free_slots, 2);
    assert_eq!(
        cache
            .tier_stats(PER_SEQ_ARENA, TierKind::Dram)
            .unwrap()
            .published_blocks,
        0
    );

    // 1. Begin speculative step -> allocates 1 scratch slot, emits slot_copy(orig -> scratch),
    //    inserts 0 catalog entries, preserves all PAGED_ARENA reservations.
    let copy_plan = pool
        .begin_speculative_step(&mut cache, &mut lease, None)
        .unwrap();
    let (src_slot, scratch_slot) = copy_plan.slot_copy.expect("slot_copy for scratch backup");
    assert_eq!(src_slot, orig_slot);
    assert_ne!(scratch_slot, orig_slot);
    assert_eq!(lease.slot_id(), Some(orig_slot));
    assert_eq!(lease.page_table(), initial_pages.as_slice());
    assert_eq!(pool.stats(&cache).free_slots, 1);
    assert_eq!(
        cache
            .tier_stats(PER_SEQ_ARENA, TierKind::Dram)
            .unwrap()
            .published_blocks,
        0
    );

    // 2. Rollback -> zero-copy swap makes scratch_slot active and frees dirty orig_slot!
    pool.rollback_speculative_step(&mut cache, &mut lease, None)
        .unwrap();
    let _ = pool.poll(&mut cache).unwrap();
    assert_eq!(lease.slot_id(), Some(scratch_slot));
    assert_eq!(lease.page_table(), initial_pages.as_slice());
    assert_eq!(pool.stats(&cache).free_slots, 2);
    assert_eq!(
        cache
            .tier_stats(PER_SEQ_ARENA, TierKind::Dram)
            .unwrap()
            .published_blocks,
        0
    );

    // 3. Begin + commit -> frees scratch without swapping active slot.
    let copy_plan2 = pool
        .begin_speculative_step(&mut cache, &mut lease, None)
        .unwrap();
    assert_eq!(copy_plan2.slot_copy.unwrap().0, scratch_slot);
    pool.commit_speculative_step(&mut cache, &mut lease, None)
        .unwrap();
    let _ = pool.poll(&mut cache).unwrap();
    assert_eq!(lease.slot_id(), Some(scratch_slot));
    assert_eq!(pool.stats(&cache).free_slots, 2);

    // 4. Pool::rollback while a speculative savepoint is live frees the scratch slot cleanly.
    let (ckpt_rb, _) = pool.checkpoint(&mut cache, &mut lease, None).unwrap();
    let _ = pool
        .begin_speculative_step(&mut cache, &mut lease, None)
        .unwrap();
    let _ = pool
        .rollback(&mut cache, &mut lease, &ckpt_rb, None)
        .unwrap();
    drop(ckpt_rb);
    let _ = pool.poll(&mut cache).unwrap();
    let _ = evict_cold(&mut cache, PER_SEQ_ARENA, 8);
    let _ = pool.poll(&mut cache).unwrap();
    assert_eq!(pool.stats(&cache).free_slots, 2);

    // 5. Abort while a speculative savepoint is live frees BOTH active and scratch slots with 0 leaks.
    let _ = pool
        .begin_speculative_step(&mut cache, &mut lease, None)
        .unwrap();
    assert_eq!(pool.stats(&cache).free_slots, 1);
    pool.abort(&mut cache, lease, None).unwrap();
    let _ = pool.poll(&mut cache).unwrap();
    assert_eq!(pool.stats(&cache).free_pages, 8);
    assert_eq!(pool.stats(&cache).free_slots, 3);
    cache.shutdown().unwrap();
}

#[test]
fn media_span_end_to_end_pool_isolation_across_page_boundaries_and_per_seq() {
    let specs = vec![
        StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 128,
            tokens_per_page: 4,
        },
        StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 512,
        },
    ];
    let paged_sz = recommended_frame_size(&specs).unwrap();
    let rec_sz = recommended_per_seq_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "media-span-isolation");
    let mut cache = open_cpu_cache(paged_sz, 16, rec_sz, 8);
    let pool = Pool::new(PoolConfig::from_specs(&specs, 16, 8).unwrap(), ns).unwrap();

    // Identical placeholder token sequence [1, 2, 999, 999, 999, 999, 7, 8] with media spanning
    // across the page 0 / page 1 boundary (positions 2..6 with tpp = 4).
    let prompt: Vec<u32> = vec![1, 2, 999, 999, 999, 999, 7, 8, 9];
    let span_a = [MediaSpan {
        start_pos: 2,
        token_len: 4,
        modality: MediaModality::Image,
        content_sha256: [0xAA; 32],
    }];
    let span_b = [MediaSpan {
        start_pos: 2,
        token_len: 4,
        modality: MediaModality::Image,
        content_sha256: [0xBB; 32],
    }];

    // Seed prefix for Image A across 2 full pages + PerSeq checkpoint at token 8.
    let (mut lease_a, _) = pool.lease(&mut cache, 12).unwrap();
    lease_a.set_media_spans(&span_a);
    lease_a.advance_filled_tokens(&prompt[..8]).unwrap();
    assert_eq!(
        pool.seal_full_pages(&mut cache, &mut lease_a, None)
            .unwrap(),
        2
    );
    let (ckpt_a, _) = pool.checkpoint(&mut cache, &mut lease_a, None).unwrap();
    drop(ckpt_a);
    pool.abort(&mut cache, lease_a, None).unwrap();
    let _ = pool.poll(&mut cache).unwrap();

    // Probe & hydrate with Image A -> hits all 2 pages (8 tokens) and attaches span_a.
    assert_eq!(
        pool.probe_prefix_with_media(&cache, &prompt, &span_a, 8),
        vec![TierKind::Dram, TierKind::Dram]
    );
    let bounds_a = pool.probe_hydratable_boundaries_with_media(&cache, &prompt, &span_a, 8);
    assert_eq!(bounds_a.len(), 1);
    assert_eq!(bounds_a[0].0, 8);

    // Probe with Image B or text-only (&[]) -> MUST MISS completely (0 cross-contamination!).
    assert!(
        pool.probe_prefix_with_media(&cache, &prompt, &span_b, 8)
            .is_empty()
    );
    assert!(pool.probe_prefix(&cache, &prompt, 8).is_empty());

    let hyd_b = pool
        .hydrate_from_cache_with_media(&mut cache, None, (&prompt, &span_b), 8, 12, None)
        .unwrap();
    assert_eq!(hyd_b.hydrated_tokens, 0);
    assert_eq!(hyd_b.lease.media_spans(), &span_b);
    pool.abort(&mut cache, hyd_b.lease, None).unwrap();

    let hyd_a = pool
        .hydrate_from_cache_with_media(&mut cache, None, (&prompt, &span_a), 8, 12, None)
        .unwrap();
    assert_eq!(hyd_a.hydrated_tokens, 8);
    assert_eq!(hyd_a.lease.media_spans(), &span_a);
    pool.abort(&mut cache, hyd_a.lease, None).unwrap();

    let _ = pool.poll(&mut cache).unwrap();
    let _ = evict_cold(&mut cache, PAGED_ARENA, 16);
    let _ = evict_cold(&mut cache, PER_SEQ_ARENA, 8);
    cache.shutdown().unwrap();
}

#[test]
fn set_weight_epoch_unlinks_all_tenants_and_invalidates_stale_prefix_hits() {
    let specs = vec![
        StateSpec::Paged {
            name: "kv".to_owned(),
            bytes_per_token: 256,
            tokens_per_page: 4,
        },
        StateSpec::PerSeq {
            name: "rec".to_owned(),
            bytes_per_seq: 1024,
        },
    ];
    let frame_size = recommended_frame_size(&specs).unwrap();
    let per_seq_size = recommended_per_seq_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "weight-epoch");
    let mut cache = open_cpu_cache(frame_size, 16, per_seq_size, 6);
    let mut pool = Pool::new(PoolConfig::from_specs(&specs, 16, 6).unwrap(), ns).unwrap();
    assert_eq!(pool.weight_epoch(), 0);

    // Seed two full pages + PerSeq checkpoint in epoch 0, plus an extra block published under
    // a non-default VeriCache tenant to verify multi-tenant eviction (`evict_for_tenant`).
    let prompt: Vec<u32> = vec![10, 11, 12, 13, 14, 15, 16, 17, 18];
    let (mut lease, _) = pool.lease(&mut cache, 12).unwrap();
    lease.advance_filled_tokens(&prompt[..8]).unwrap();
    assert_eq!(
        pool.seal_full_pages(&mut cache, &mut lease, None).unwrap(),
        2
    );
    let (ckpt, _) = pool.checkpoint(&mut cache, &mut lease, None).unwrap();
    drop(ckpt);
    pool.abort(&mut cache, lease, None).unwrap();
    let _ = pool.poll(&mut cache).unwrap();

    let extra_tenant = TenantId(42);
    let extra_mut = cache
        .alloc_mut_for_tenant(extra_tenant, PAGED_ARENA, TierKind::Dram)
        .unwrap();
    let extra_key = ObjectKey([0xDEu8; 32]);
    let extra_pub = cache
        .freeze_sync(extra_mut, extra_key, SealMode::InsertIfAbsent)
        .unwrap();
    drop(extra_pub);

    assert_eq!(pool.probe_prefix(&cache, &prompt, 8).len(), 2);
    assert!(pool.cached_tier_blocks(&cache, TierKind::Dram) >= 4);

    // Non-monotonic epoch values must be rejected cleanly.
    assert!(pool.set_weight_epoch(&mut cache, 0).is_err());
    assert_eq!(pool.weight_epoch(), 0);

    // Advancing epoch to 1 unlinks all tenants across PAGED_ARENA + PER_SEQ_ARENA and reclaims.
    let unlinked = pool.set_weight_epoch(&mut cache, 1).unwrap();
    assert!(unlinked >= 4);
    assert_eq!(pool.weight_epoch(), 1);
    assert!(pool.probe_prefix(&cache, &prompt, 8).is_empty());
    assert_eq!(pool.cached_tier_blocks(&cache, TierKind::Dram), 0);
    assert!(
        !cache
            .locate_for_tenant(extra_tenant, PAGED_ARENA, extra_key)
            .has_live_on(TierKind::Dram)
    );

    // Re-sealing under epoch 1 works cleanly and hits only in epoch 1.
    let (mut lease2, _) = pool.lease(&mut cache, 12).unwrap();
    lease2.advance_filled_tokens(&prompt[..8]).unwrap();
    assert_eq!(
        pool.seal_full_pages(&mut cache, &mut lease2, None).unwrap(),
        2
    );
    let (ckpt2, _) = pool.checkpoint(&mut cache, &mut lease2, None).unwrap();
    // Leave `ckpt2` pinned during epoch 1 -> 2 bump: must succeed without error!
    let unlinked_pinned = pool.set_weight_epoch(&mut cache, 2).unwrap();
    assert!(unlinked_pinned >= 3);
    assert_eq!(pool.weight_epoch(), 2);
    assert!(pool.probe_prefix(&cache, &prompt, 8).is_empty());
    drop(ckpt2);
    pool.abort(&mut cache, lease2, None).unwrap();
    let _ = pool.poll(&mut cache).unwrap();
    cache.shutdown().unwrap();
}
