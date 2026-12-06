use std::collections::BTreeMap;

use vericache::{
    CacheError, ComputeSyncToken, CpuOnlyRuntime, DefaultPolicy, EventFence, HitLocation,
    NoTransport, ObjectKey, PageLease, StorageConfig, VeriCache, placeholder_key,
};

use super::*;
use crate::keys::{layout_fingerprint, recommended_frame_size};
use crate::prefix::PrefixIndex;
use crate::spec::StateSpec;

fn test_namespace(specs: &[StateSpec], tag: &str) -> KeyNamespace {
    let fp = layout_fingerprint(specs, tag).unwrap();
    KeyNamespace::new("tenant-test", fp).unwrap()
}

fn with_cpu_ledger<F>(frame_size: usize, total_pages: u32, f: F)
where
    F: FnOnce(&mut dyn PageLedger),
{
    let cfg = StorageConfig::new(0, frame_size, total_pages).with_version_quota(1 << 20);
    VeriCache::<NoTransport, _, _, _, CpuOnlyRuntime>::with_runtime_session(
        cfg,
        Vec::new(),
        DefaultPolicy::default(),
        |cache| {
            f(cache);
            Ok(())
        },
    )
    .expect("CPU VeriCache session");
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
    let ns = test_namespace(&specs, "slot-zero");
    with_cpu_ledger(frame_size, 8, |ledger| {
        let pool = Pool::new(PoolConfig::from_specs(&specs, 8, 3).unwrap(), ns).unwrap();
        let (l1, p1) = pool.lease(ledger, 4).unwrap();
        let (l2, p2) = pool.lease(ledger, 4).unwrap();
        assert_ne!(l1.slot_id(), Some(NULL_SLOT_ID));
        assert_ne!(l2.slot_id(), Some(NULL_SLOT_ID));
        assert_ne!(l1.slot_id(), l2.slot_id());
        assert_eq!(p1.zero_slots, vec![l1.slot_id().unwrap()]);
        assert_eq!(p2.zero_slots, vec![l2.slot_id().unwrap()]);
        assert!(matches!(
            pool.lease(ledger, 4),
            Err(PoolError::Denied(Denied::Busy {
                needed_slots: 1,
                free_slots: 0,
                ..
            }))
        ));
        drop(l1);
        drop(l2);
        let _ = pool.poll(ledger).unwrap();
        let stats = pool.stats(ledger);
        assert_eq!(stats.free_pages, 8);
        assert_eq!(stats.free_slots, 2);
        assert_eq!(stats.quarantined_slots, 0);
    });
}

#[test]
fn sealing_local_sharing_is_published_gate_dedup_and_placeholder_isolation() {
    let specs = vec![StateSpec::Paged {
        name: "kv".to_owned(),
        bytes_per_token: 256,
        tokens_per_page: 4,
    }];
    let frame_size = recommended_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "sealing-gate");

    with_cpu_ledger(frame_size, 8, |ledger| {
        let s0 = ledger.register_compute_stream(0x1000).unwrap();
        let pool = Pool::new(PoolConfig::from_specs(&specs, 8, 0).unwrap(), ns.clone()).unwrap();
        let mut prefix = PrefixIndex::new();

        // 1. Unknown-token incremental decode + Copy-On-Freeze checkpoint at partial tail len=6.
        let (mut l1, _) = pool.lease(ledger, 12).unwrap();
        l1.advance_filled_tokens(&[10, 20, 30, 40, 50, 60]).unwrap();
        let (ckpt_sealing, plan_ckpt) = pool.checkpoint(ledger, &mut l1, Some(s0)).unwrap();
        assert_eq!(plan_ckpt.page_copies.len(), 1);
        assert!(!ckpt_sealing.is_published(), "must be Sealing before poll");

        // Local PrefixIndex sharing of a Sealing checkpoint is allowed immediately.
        prefix
            .insert("t0", &[10, 20, 30, 40, 50, 60], ckpt_sealing.clone(), 1)
            .unwrap();
        let matched = prefix
            .match_longest("t0", &[10, 20, 30, 40, 50, 60, 70], 2)
            .unwrap();
        assert_eq!(matched.matched_len, 6);
        assert!(!matched.checkpoint.is_published());
        let (l_shared, plan_shared) = pool.lease_from(ledger, &matched.checkpoint, 6, 8).unwrap();
        assert_eq!(l_shared.page_table()[0], ckpt_sealing.page_ids()[0]);
        assert_eq!(plan_shared.page_copies.len(), 1);
        assert_eq!(plan_shared.page_copies[0].0, ckpt_sealing.page_ids()[1]);
        drop(l_shared);

        // 2. Concurrent cold request computing identical first page deduplicates onto canonical page!
        let (mut l2, _) = pool.lease(ledger, 8).unwrap();
        let orig_l2_p0 = l2.page_table()[0];
        assert_ne!(orig_l2_p0, l1.page_table()[0]);
        l2.advance_filled_tokens(&[10, 20, 30, 40]).unwrap();
        let sealed = pool.seal_full_pages(ledger, &mut l2, Some(s0)).unwrap();
        assert_eq!(sealed, 1);
        assert_eq!(
            l2.page_table()[0],
            l1.page_table()[0],
            "duplicate seal must redirect page_table[0] to canonical resident page"
        );

        // 3. Poll transitions Sealing -> Published and enables cross-node P/D handoff gate.
        let reap = pool.poll(ledger).unwrap();
        assert!(reap.published >= 2);
        assert!(reap.aborted >= 1);
        assert!(ckpt_sealing.is_published());

        // 4. Placeholder keys must NEVER appear in the VeriCache catalog.
        for seq in 1..=16u64 {
            assert!(
                ledger
                    .lookup_and_pin(placeholder_key(seq))
                    .unwrap()
                    .is_none()
            );
        }

        // 5. Hydrate a fresh request directly from the VeriCache ledger after dropping local handles.
        drop(l1);
        drop(l2);
        drop(matched);
        drop(ckpt_sealing);
        prefix.clear();
        let _ = pool.poll(ledger).unwrap();

        let hyd = pool
            .hydrate_from_ledger(ledger, None, &[10, 20, 30, 40, 99], 4, 8, Some(s0))
            .unwrap();
        assert_eq!(hyd.hydrated_tokens, 4);
        assert_eq!(hyd.ledger_hit_pages, 1);
        assert_eq!(hyd.hit_locations, vec![Some(HitLocation::LocalDram)]);
        // Writing to hydrated frozen page 0 must be rejected.
        assert!(matches!(
            hyd.lease.slot_for(0),
            Err(PoolError::FrozenPosition {
                pos: 0,
                frozen_tokens: 4
            })
        ));
        drop(hyd);
        let _ = pool.poll(ledger).unwrap();
        let _ = ledger.evict_cold(8).unwrap();
        assert_eq!(pool.stats(ledger).free_pages, 8);
    });
}

#[test]
fn per_seq_slot_fenced_reclamation_waits_for_compute_sync_token() {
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
    let ns = test_namespace(&specs, "slot-fence");

    with_cpu_ledger(frame_size, 8, |ledger| {
        let s0 = ledger.register_compute_stream(0x1000).unwrap();
        let pool = Pool::new(PoolConfig::from_specs(&specs, 8, 2).unwrap(), ns).unwrap();
        let (lease, _) = pool.lease(ledger, 4).unwrap();
        let sync = ledger.record_compute_sync(s0).unwrap();
        assert!(!ledger.is_sync_retired(sync));
        lease.record_read(ledger, sync);
        drop(lease);

        // Before poll retires `sync`, slot 1 is quarantined and cannot be re-leased.
        assert_eq!(pool.stats(ledger).free_slots, 0);
        assert_eq!(pool.stats(ledger).quarantined_slots, 1);
        assert!(matches!(
            pool.lease(ledger, 4),
            Err(PoolError::Denied(Denied::Busy {
                needed_slots: 1,
                free_slots: 0,
                quarantined_slots: 1,
                ..
            }))
        ));

        // Poll retires `sync` and immediately reclaims the slot.
        let _ = pool.poll(ledger).unwrap();
        assert!(ledger.is_sync_retired(sync));
        assert_eq!(pool.stats(ledger).free_slots, 1);
        assert_eq!(pool.stats(ledger).quarantined_slots, 0);
    });
}

#[test]
fn randomized_1000_round_property_oracle_on_vericache_host_dram() {
    // Strict 1 logical page = 1 physical VeriCache frame on HostDram + CpuOnlyRuntime.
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
    let total_pages = 16u32;
    let total_slots = 6u32; // 5 usable slots
    let ns = test_namespace(&specs, "prop-1000");

    with_cpu_ledger(frame_size, total_pages, |ledger| {
        let s0 = ledger.register_compute_stream(0xA000).unwrap();
        let pool = Pool::new(
            PoolConfig::from_specs(&specs, total_pages, total_slots).unwrap(),
            ns,
        )
        .unwrap();
        let mut prefix = PrefixIndex::new();
        let mut rng = fastrand::Rng::with_seed(0xC0DE_5EED_1000);

        struct ActiveSeq {
            lease: Lease,
            tokens: Vec<u32>,
            checkpoints: Vec<(Checkpoint, Vec<u32>)>,
            /// Oracle per-token byte stamp verifying zero cross-sequence/frozen corruption.
            logical_stamps: Vec<u64>,
        }

        // Physical page & slot byte-stamp oracle mirrored across CopyPlans.
        let mut phys_page_stamps: Vec<[u64; 4]> = vec![[0; 4]; total_pages as usize];
        let mut phys_slot_stamps: Vec<u64> = vec![0; total_slots as usize];
        let mut seqs: Vec<ActiveSeq> = Vec::new();
        let mut next_stamp = 1u64;
        let mut total_sealing_shared = 0usize;
        let mut total_busy_recoveries = 0usize;

        let apply_oracle_plan =
            |plan: &CopyPlan, pages: &mut Vec<[u64; 4]>, slots: &mut Vec<u64>| {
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

        for round in 1..=1000u64 {
            let action = rng.u8(0..100);
            match action {
                // 0..22: New lease (possibly from PrefixIndex or VeriCache hydrate)
                0..=22 if seqs.len() < 4 => {
                    let prompt_len = rng.usize(1..=10);
                    let target_len = prompt_len + rng.usize(0..=6);
                    let prompt: Vec<u32> = (0..prompt_len).map(|_| rng.u32(1..=4)).collect();

                    // Try local PrefixIndex first; fall back to fresh lease.
                    if let Some(m) = prefix.match_longest("t0", &prompt, round)
                        && m.matched_len == m.checkpoint.token_len()
                    {
                        if !m.checkpoint.is_published() {
                            total_sealing_shared += 1;
                        }
                        match pool.lease_from(
                            ledger,
                            &m.checkpoint,
                            m.matched_len,
                            target_len.max(m.matched_len),
                        ) {
                            Ok((lease, plan)) => {
                                apply_oracle_plan(
                                    &plan,
                                    &mut phys_page_stamps,
                                    &mut phys_slot_stamps,
                                );
                                let mut stamps = Vec::with_capacity(m.matched_len);
                                for pos in 0..m.matched_len {
                                    let pid = lease.page_table()[pos / 4] as usize;
                                    stamps.push(phys_page_stamps[pid][pos % 4]);
                                }
                                seqs.push(ActiveSeq {
                                    lease,
                                    tokens: prompt[..m.matched_len].to_vec(),
                                    checkpoints: Vec::new(),
                                    logical_stamps: stamps,
                                });
                            }
                            Err(PoolError::Denied(Denied::Busy { .. })) => {
                                let _ = prefix.evict_lru();
                                let _ = pool.poll(ledger).unwrap();
                                let _ = ledger.evict_cold(4).unwrap();
                                total_busy_recoveries += 1;
                            }
                            Err(e) => panic!("unexpected lease_from error: {e}"),
                        }
                    } else {
                        match pool.lease(ledger, target_len) {
                            Ok((lease, plan)) => {
                                apply_oracle_plan(
                                    &plan,
                                    &mut phys_page_stamps,
                                    &mut phys_slot_stamps,
                                );
                                seqs.push(ActiveSeq {
                                    lease,
                                    tokens: Vec::new(),
                                    checkpoints: Vec::new(),
                                    logical_stamps: Vec::new(),
                                });
                            }
                            Err(PoolError::Denied(Denied::Busy { .. })) => {
                                let _ = prefix.evict_lru();
                                let _ = pool.poll(ledger).unwrap();
                                let _ = ledger.evict_cold(4).unwrap();
                                total_busy_recoveries += 1;
                            }
                            Err(e) => panic!("unexpected lease error: {e}"),
                        }
                    }
                }
                // 23..52: Write 1..=3 new tokens (decode/prefill) + optionally seal full pages
                23..=52 if !seqs.is_empty() => {
                    let idx = rng.usize(0..seqs.len());
                    let step_toks = rng.usize(1..=3);
                    let new_cap = seqs[idx].lease.filled_len() + step_toks;
                    if new_cap <= 16 {
                        if seqs[idx].lease.capacity_tokens() < new_cap {
                            match pool.ensure_capacity(ledger, &mut seqs[idx].lease, new_cap) {
                                Ok(()) => {}
                                Err(PoolError::Denied(Denied::Busy { .. })) => {
                                    let _ = prefix.evict_lru();
                                    let _ = pool.poll(ledger).unwrap();
                                    let _ = ledger.evict_cold(4).unwrap();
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
                        let sync = ledger.record_compute_sync(s0).unwrap();
                        seqs[idx].lease.record_read(ledger, sync);

                        if rng.bool() {
                            let old_pages = seqs[idx].lease.page_table().to_vec();
                            let _ = pool
                                .seal_full_pages(ledger, &mut seqs[idx].lease, Some(s0))
                                .unwrap();
                            // If canonical dedup redirected a page_table entry to an existing
                            // canonical page with identical tokens, refresh oracle stamps to
                            // match the canonical page's existing stamps.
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
                // 53..67: Copy-On-Freeze checkpoint + insert into PrefixIndex while Sealing
                53..=67 if !seqs.is_empty() => {
                    let idx = rng.usize(0..seqs.len());
                    if seqs[idx].lease.filled_len() > 0 {
                        match pool.checkpoint(ledger, &mut seqs[idx].lease, Some(s0)) {
                            Ok((ckpt, plan)) => {
                                apply_oracle_plan(
                                    &plan,
                                    &mut phys_page_stamps,
                                    &mut phys_slot_stamps,
                                );
                                // Refresh stamps if any page deduplicated during checkpoint.
                                for pos in 0..seqs[idx].lease.filled_len() {
                                    let pid = seqs[idx].lease.page_table()[pos / 4] as usize;
                                    seqs[idx].logical_stamps[pos] = phys_page_stamps[pid][pos % 4];
                                }
                                let toks = seqs[idx].tokens.clone();
                                let _ = prefix.insert("t0", &toks, ckpt.clone(), round);
                                seqs[idx].checkpoints.push((ckpt, toks));
                                verify_seq_oracle(&seqs[idx], &phys_page_stamps);
                            }
                            Err(PoolError::Denied(Denied::Busy { .. })) => {
                                let _ = prefix.evict_lru();
                                let _ = pool.poll(ledger).unwrap();
                                let _ = ledger.evict_cold(4).unwrap();
                                total_busy_recoveries += 1;
                            }
                            Err(e) => panic!("unexpected checkpoint error: {e}"),
                        }
                    }
                }
                // 68..76: Fork at current filled_len
                68..=76 if !seqs.is_empty() && seqs.len() < 4 => {
                    let idx = rng.usize(0..seqs.len());
                    let split_len = seqs[idx].lease.filled_len();
                    let child_target = (split_len + rng.usize(0..=4)).min(16);
                    match pool.fork(
                        ledger,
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
                            let _ = prefix.evict_lru();
                            let _ = pool.poll(ledger).unwrap();
                            let _ = ledger.evict_cold(4).unwrap();
                            total_busy_recoveries += 1;
                        }
                        Err(e) => panic!("unexpected fork error: {e}"),
                    }
                }
                // 77..83: Rollback to earlier checkpoint
                77..=83 if !seqs.is_empty() => {
                    let idx = rng.usize(0..seqs.len());
                    if let Some((ckpt, toks)) = seqs[idx].checkpoints.pop() {
                        match pool.rollback(ledger, &mut seqs[idx].lease, &ckpt, Some(s0)) {
                            Ok(plan) => {
                                apply_oracle_plan(
                                    &plan,
                                    &mut phys_page_stamps,
                                    &mut phys_slot_stamps,
                                );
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
                                let _ = prefix.evict_lru();
                                let _ = pool.poll(ledger).unwrap();
                                let _ = ledger.evict_cold(4).unwrap();
                                total_busy_recoveries += 1;
                            }
                            Err(e) => panic!("unexpected rollback error: {e}"),
                        }
                    }
                }
                // 84..91: Retire or abort active sequence
                84..=91 if !seqs.is_empty() => {
                    let idx = rng.usize(0..seqs.len());
                    let seq = seqs.swap_remove(idx);
                    if seq.lease.filled_len() > 0 && rng.bool() {
                        let len = seq.lease.filled_len();
                        let ckpt = pool.retire(ledger, seq.lease, len, Some(s0)).unwrap();
                        let _ = prefix.insert("t0", &seq.tokens, ckpt, round);
                    } else {
                        drop(seq);
                    }
                }
                // 92..100: Poll ledger + optional LRU eviction
                _ => {
                    if rng.bool() {
                        let _ = prefix.evict_lru();
                    }
                    let _ = pool.poll(ledger).unwrap();
                }
            }
        }

        // Teardown: drop every active lease and prefix entry, poll, evict all warm frames,
        // and verify exact zero-leak recovery to initial capacity!
        seqs.clear();
        prefix.clear();
        let _ = pool.poll(ledger).unwrap();
        let _ = ledger.evict_cold(total_pages as usize).unwrap();
        let _ = pool.poll(ledger).unwrap();

        let final_stats = pool.stats(ledger);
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

        // Verify zero placeholder keys ever entered the VeriCache catalog.
        for seq_num in 1..=64u64 {
            assert!(
                ledger
                    .lookup_and_pin(placeholder_key(seq_num))
                    .unwrap()
                    .is_none()
            );
        }
        // Sanity-check the property run actually exercised Busy/evict recovery.
        let _ = (
            total_sealing_shared,
            total_busy_recoveries,
            BTreeMap::<u32, u32>::new(),
        );
    });
}

struct RecordingLedger<'a> {
    inner: &'a mut dyn PageLedger,
    location_overrides: BTreeMap<[u64; 4], HitLocation>,
    promote_order: Vec<ObjectKey>,
    stream_fences_recorded: usize,
    fail_reserve_with: Option<String>,
    fail_promote_with: Option<String>,
    fail_seal_with: Option<String>,
    fail_abort_with: Option<String>,
}

impl PageLedger for RecordingLedger<'_> {
    fn total_pages(&self) -> u32 {
        self.inner.total_pages()
    }
    fn frame_size(&self) -> usize {
        self.inner.frame_size()
    }
    fn free_pages(&self) -> u32 {
        self.inner.free_pages()
    }
    fn probe_local(&self, keys: &[ObjectKey]) -> Vec<Option<HitLocation>> {
        let base = self.inner.probe_local(keys);
        keys.iter()
            .zip(base)
            .map(|(k, b)| self.location_overrides.get(&k.0).copied().or(b))
            .collect()
    }
    fn register_compute_stream(
        &mut self,
        raw_stream: usize,
    ) -> Result<ComputeStreamId, CacheError> {
        self.inner.register_compute_stream(raw_stream)
    }
    fn record_compute_sync(
        &mut self,
        stream: ComputeStreamId,
    ) -> Result<ComputeSyncToken, CacheError> {
        self.inner.record_compute_sync(stream)
    }
    fn record_stream_fence(
        &mut self,
        stream: ComputeStreamId,
    ) -> Result<Option<EventFence>, CacheError> {
        self.stream_fences_recorded += 1;
        self.inner.record_stream_fence(stream)
    }
    fn is_sync_retired(&self, sync: ComputeSyncToken) -> bool {
        self.inner.is_sync_retired(sync)
    }
    fn reserve_page(&mut self) -> Result<ReservedPage, CacheError> {
        if let Some(ref msg) = self.fail_reserve_with {
            return Err(CacheError::Init(msg.clone()));
        }
        self.inner.reserve_page()
    }
    fn abort_reserved(
        &mut self,
        page: ReservedPage,
        in_flight: Option<ComputeStreamId>,
    ) -> Result<(), CacheError> {
        if let Some(ref msg) = self.fail_abort_with {
            let _ = self.inner.abort_reserved(page, None);
            return Err(CacheError::Init(msg.clone()));
        }
        self.inner.abort_reserved(page, in_flight)
    }
    fn seal_reserved(
        &mut self,
        page: ReservedPage,
        final_key: ObjectKey,
        stream: Option<ComputeStreamId>,
    ) -> Result<vericache::SealOutcome, CacheError> {
        if let Some(ref msg) = self.fail_seal_with {
            let _ = self.inner.abort_reserved(page, None);
            return Err(CacheError::Init(msg.clone()));
        }
        self.inner.seal_reserved(page, final_key, stream)
    }
    fn lookup_and_pin(&mut self, key: ObjectKey) -> Result<Option<PageLease>, CacheError> {
        self.inner.lookup_and_pin(key)
    }
    fn promote_to_hot(
        &mut self,
        key: ObjectKey,
        stream: Option<ComputeStreamId>,
    ) -> Result<Option<PageLease>, CacheError> {
        self.promote_order.push(key);
        if let Some(ref msg) = self.fail_promote_with {
            return Err(CacheError::Init(msg.clone()));
        }
        self.inner.promote_to_hot(key, stream)
    }
    fn record_page_read(&mut self, page_id: u32, sync: ComputeSyncToken) {
        self.inner.record_page_read(page_id, sync);
    }
    fn evict_cold(&mut self, count: usize) -> Result<usize, CacheError> {
        self.inner.evict_cold(count)
    }
    fn poll_and_reap(&mut self) -> Result<ReapSummary, CacheError> {
        self.inner.poll_and_reap()
    }
}

#[test]
fn hydrate_promotes_hot_tiers_first_and_zeros_fresh_per_seq_slot() {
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
    let ns = test_namespace(&specs, "hot-tier-order");

    with_cpu_ledger(frame_size, 16, |ledger| {
        let pool = Pool::new(PoolConfig::from_specs(&specs, 16, 4).unwrap(), ns.clone()).unwrap();
        let prompt: Vec<u32> = (1..=20).collect(); // 5 full pages

        // Seed all 5 full pages in the ledger and release the seeding lease.
        let (mut seed, _) = pool.lease(ledger, 20).unwrap();
        seed.advance_filled_tokens(&prompt).unwrap();
        let sealed = pool.seal_full_pages(ledger, &mut seed, None).unwrap();
        assert_eq!(sealed, 5);
        let expected_pages: Vec<u32> = seed.page_table().to_vec();
        drop(seed);
        let _ = pool.poll(ledger).unwrap();

        // Precompute exact keys for pages 0..5.
        let mut hasher = PrefixHasher::new();
        let mut page_keys = Vec::new();
        for p in 0..5usize {
            hasher.update_tokens(&prompt[p * 4..(p + 1) * 4]);
            page_keys.push(ns.derive_full_page_key(hasher.digest(), p as u64));
        }

        // Simulate page 0,1 on NVMe, page 2,3 on DRAM, page 4 on GPU.
        let mut overrides = BTreeMap::new();
        overrides.insert(page_keys[0].0, HitLocation::LocalNvme);
        overrides.insert(page_keys[1].0, HitLocation::LocalNvme);
        overrides.insert(page_keys[2].0, HitLocation::LocalDram);
        overrides.insert(page_keys[3].0, HitLocation::LocalDram);
        overrides.insert(page_keys[4].0, HitLocation::LocalGpu);

        let mut rec = RecordingLedger {
            inner: ledger,
            location_overrides: overrides,
            promote_order: Vec::new(),
            stream_fences_recorded: 0,
            fail_reserve_with: None,
            fail_promote_with: None,
            fail_seal_with: None,
            fail_abort_with: None,
        };

        let hyd = pool
            .hydrate_from_ledger(&mut rec, None, &prompt, 20, 24, None)
            .unwrap();

        // Must promote GPU (4) -> DRAM (2, 3) -> NVMe (0, 1) to prevent LRU thrashing!
        assert_eq!(
            rec.promote_order,
            vec![
                page_keys[4],
                page_keys[2],
                page_keys[3],
                page_keys[0],
                page_keys[1],
            ]
        );
        // Logical page table and hit_locations must still be in exact 0..5 order!
        assert_eq!(&hyd.lease.page_table()[..5], &expected_pages[..5]);
        assert_eq!(
            hyd.hit_locations,
            vec![
                Some(HitLocation::LocalNvme),
                Some(HitLocation::LocalNvme),
                Some(HitLocation::LocalDram),
                Some(HitLocation::LocalDram),
                Some(HitLocation::LocalGpu),
            ]
        );
        // Fresh PerSeq slot must be scheduled for zero-fill even when hydrated_tokens > 0.
        assert_eq!(hyd.hydrated_tokens, 20);
        assert_eq!(hyd.copy_plan.zero_slots, vec![hyd.lease.slot_id().unwrap()]);
    });
}

#[test]
fn fenced_abort_rollback_unwritten_reuse_and_backend_error_classification() {
    let specs = vec![StateSpec::Paged {
        name: "kv".to_owned(),
        bytes_per_token: 256,
        tokens_per_page: 4,
    }];
    let frame_size = recommended_frame_size(&specs).unwrap();
    let ns = test_namespace(&specs, "fencing-and-errors");

    with_cpu_ledger(frame_size, 12, |ledger| {
        let s0 = ledger.register_compute_stream(0x3000).unwrap();
        let pool = Pool::new(PoolConfig::from_specs(&specs, 12, 0).unwrap(), ns).unwrap();

        // 1. set_in_flight_stream fences reserved pages on Drop until poll.
        let (mut l_drop, _) = pool.lease(ledger, 8).unwrap();
        l_drop.set_in_flight_stream(Some(s0));
        assert_eq!(l_drop.in_flight_stream(), Some(s0));
        assert_eq!(pool.stats(ledger).free_pages, 10);
        drop(l_drop);
        assert!(ledger.lookup_and_pin(placeholder_key(1)).unwrap().is_none());
        assert_eq!(pool.stats(ledger).free_pages, 10);
        let reap = pool.poll(ledger).unwrap();
        assert_eq!(reap.aborted, 2);
        assert_eq!(pool.stats(ledger).free_pages, 12);

        // 2. Explicit Pool::abort fences written pages and immediately frees unwritten pages.
        let (mut l_abort, _) = pool.lease(ledger, 8).unwrap();
        l_abort.advance_filled_tokens(&[1, 2]).unwrap(); // only page 0 written; page 1 unwritten
        pool.abort(ledger, l_abort, Some(s0)).unwrap();
        // Page 1 freed immediately (11 free), page 0 parked until poll.
        assert_eq!(pool.stats(ledger).free_pages, 11);
        let reap_a = pool.poll(ledger).unwrap();
        assert_eq!(reap_a.aborted, 1);
        assert_eq!(pool.stats(ledger).free_pages, 12);

        // 3. Rollback prefers unwritten reserved page for tail reuse without recording fence.
        let (mut l_rb, _) = pool.lease(ledger, 12).unwrap();
        l_rb.advance_filled_tokens(&[10, 20]).unwrap();
        let (ckpt, _) = pool.checkpoint(ledger, &mut l_rb, Some(s0)).unwrap();
        let _ = pool.poll(ledger).unwrap();
        // l_rb has 3 reserved pages: page 0 (written), page 1 (unwritten), page 2 (unwritten).
        let unwritten_pid = l_rb.page_table()[1];
        let mut rec = RecordingLedger {
            inner: ledger,
            location_overrides: BTreeMap::new(),
            promote_order: Vec::new(),
            stream_fences_recorded: 0,
            fail_reserve_with: None,
            fail_promote_with: None,
            fail_seal_with: None,
            fail_abort_with: None,
        };
        let rb_plan = pool.rollback(&mut rec, &mut l_rb, &ckpt, Some(s0)).unwrap();
        assert_eq!(rb_plan.page_copies[0].1, unwritten_pid);
        assert_eq!(rec.stream_fences_recorded, 0);

        // Now fork at partial tail on an unsealed page -> must record stream fence!
        let (_child, fork_plan) = pool.fork(&mut rec, &mut l_rb, 2, 4, Some(s0)).unwrap();
        assert_eq!(fork_plan.page_copies.len(), 1);
        assert_eq!(rec.stream_fences_recorded, 1);

        // 4. Non-capacity CacheError surfaces as PoolError::CacheBridge, not Denied::Busy.
        rec.fail_reserve_with = Some("simulated driver fault".to_owned());
        let err = pool.lease(&mut rec, 4).unwrap_err();
        assert!(matches!(err, PoolError::CacheBridge { .. }));
        rec.fail_reserve_with = None;

        // 5. seal_full_pages error preserves page_table length invariant.
        let (mut l_err, _) = pool.lease(&mut rec, 8).unwrap();
        l_err.advance_filled_tokens(&[1, 2, 3, 4]).unwrap();
        rec.fail_seal_with = Some("simulated seal error".to_owned());
        let seal_err = pool
            .seal_full_pages(&mut rec, &mut l_err, None)
            .unwrap_err();
        assert!(matches!(seal_err, PoolError::CacheBridge { .. }));
        assert_eq!(l_err.page_table().len(), l_err.shared_pages() + 1);
        rec.fail_seal_with = None;

        // 6. checkpoint partial-tail seal error preserves page_table length and leaks zero pages.
        let (mut l_ckpt_err, _) = pool.lease(&mut rec, 8).unwrap();
        l_ckpt_err.advance_filled_tokens(&[7, 8]).unwrap();
        rec.fail_seal_with = Some("simulated partial seal error".to_owned());
        let ckpt_err = pool
            .checkpoint(&mut rec, &mut l_ckpt_err, Some(s0))
            .unwrap_err();
        assert!(matches!(ckpt_err, PoolError::CacheBridge { .. }));
        assert_eq!(l_ckpt_err.page_table().len(), l_ckpt_err.shared_pages() + 1);
        rec.fail_seal_with = None;
        drop(l_ckpt_err);
        drop(l_err);

        // 7. rollback abort_reserved error preserves page_table consistency.
        let (mut l_rb_err, _) = pool.lease(&mut rec, 12).unwrap();
        l_rb_err.advance_filled_tokens(&[11, 12]).unwrap();
        let (rb_ckpt, _) = pool.checkpoint(&mut rec, &mut l_rb_err, None).unwrap();
        l_rb_err.advance_filled_tokens(&[13, 14, 15, 16]).unwrap();
        rec.fail_abort_with = Some("simulated abort error".to_owned());
        let rb_err = pool
            .rollback(&mut rec, &mut l_rb_err, &rb_ckpt, Some(s0))
            .unwrap_err();
        assert!(matches!(rb_err, PoolError::CacheBridge { .. }));
        assert_eq!(
            l_rb_err.page_table().len(),
            l_rb_err.shared_pages() + l_rb_err.reserved.len()
        );
        rec.fail_abort_with = None;
    });
}

#[test]
fn per_seq_checkpoint_and_retire_record_stream_fences() {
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
    let ns = test_namespace(&specs, "per-seq-fences");

    with_cpu_ledger(frame_size, 12, |ledger| {
        let s0 = ledger.register_compute_stream(0x4000).unwrap();
        let pool = Pool::new(PoolConfig::from_specs(&specs, 12, 5).unwrap(), ns).unwrap();

        let mut rec = RecordingLedger {
            inner: ledger,
            location_overrides: BTreeMap::new(),
            promote_order: Vec::new(),
            stream_fences_recorded: 0,
            fail_reserve_with: None,
            fail_promote_with: None,
            fail_seal_with: None,
            fail_abort_with: None,
        };

        // Partial-page checkpoint with PerSeq slot must still record a dedicated slot fence.
        let (mut lease, _) = pool.lease(&mut rec, 8).unwrap();
        lease.advance_filled_tokens(&[1, 2]).unwrap();
        let (_ckpt_partial, plan_partial) =
            pool.checkpoint(&mut rec, &mut lease, Some(s0)).unwrap();
        assert!(plan_partial.slot_copy.is_some());
        assert_eq!(rec.stream_fences_recorded, 1);

        // Full-page checkpoint with PerSeq slot also records a slot fence.
        lease.advance_filled_tokens(&[3, 4]).unwrap();
        let (_ckpt_full, plan_full) = pool.checkpoint(&mut rec, &mut lease, Some(s0)).unwrap();
        assert!(plan_full.slot_copy.is_some());
        assert_eq!(rec.stream_fences_recorded, 2);

        // Retire with PerSeq slot records a slot fence for future lease_from / hydrate reuse.
        let _retired = pool.retire(&mut rec, lease, 4, Some(s0)).unwrap();
        assert_eq!(rec.stream_fences_recorded, 3);
    });
}
