#![forbid(unsafe_code)]

use std::num::NonZeroUsize;

use vericache::{
    ArenaConfig, ArenaId, BlockRef, BlockState, CacheConfig, CacheEvent, DefaultManagedCache,
    DramTierConfig, EventFence, EventReadResult, EvictMode, EvictOutcome, ExternalStream,
    FetchSource, FreeFence, HostBacking, HostPinning, InFlightMut, ManagedCache, MutBlock,
    NodeRuntime, ObjectKey, Readiness, ResidentEntry, SealMode, TierKind, TierMask, TransferOpts,
    VeriCache,
};

fn key(tag: u8) -> ObjectKey {
    ObjectKey([tag as u64; 4])
}

#[test]
fn assert_static_send_sync_bounds() {
    fn assert_static_send<T: 'static + Send>() {}
    fn assert_static_send_sync<T: 'static + Send + Sync>() {}

    assert_static_send::<VeriCache>();
    assert_static_send::<DefaultManagedCache>();
    assert_static_send_sync::<MutBlock>();
    assert_static_send_sync::<BlockRef>();
    assert_static_send_sync::<InFlightMut>();
    assert_static_send_sync::<EventFence>();
}

#[test]
fn multi_arena_reserved_prefix_and_mut_lifecycle() {
    let runtime = NodeRuntime::get_or_init(0).expect("init runtime");
    let a0 = ArenaId(0);
    let a1 = ArenaId(1);
    let cfg = CacheConfig::multi_arena(
        0,
        vec![
            ArenaConfig {
                id: a0,
                name: "paged".to_owned(),
                block_size: 4096,
                reserved_prefix_blocks: 0,
                gpu: None,
                dram: Some(DramTierConfig {
                    num_blocks: 3,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::None,
                    rdma_capable: false,
                }),
                nvme: None,
            },
            ArenaConfig {
                id: a1,
                name: "per_seq".to_owned(),
                block_size: 512,
                reserved_prefix_blocks: 1,
                gpu: None,
                dram: Some(DramTierConfig {
                    num_blocks: 4,
                    backing: HostBacking::Owned { alignment: 64 },
                    pinning: HostPinning::None,
                    rdma_capable: false,
                }),
                nvme: None,
            },
        ],
    );
    let mut cache = runtime.open(cfg).expect("open multi-arena cache");

    // Arena 1 reserves slot 0 permanently: only slots 1, 2, 3 may be allocated.
    let s1_stats = cache.tier_stats(a1, TierKind::Dram).expect("a1 stats");
    assert_eq!(s1_stats.total_blocks, 4);
    assert_eq!(s1_stats.reserved_prefix_blocks, 1);
    assert_eq!(s1_stats.free_blocks, 3);
    assert_eq!(s1_stats.block_size, 512);

    let mut b1 = cache.alloc_mut(a1, TierKind::Dram).expect("alloc 1");
    let b2 = cache.alloc_mut(a1, TierKind::Dram).expect("alloc 2");
    let b3 = cache.alloc_mut(a1, TierKind::Dram).expect("alloc 3");
    assert!(b1.slot_index() >= 1 && b1.slot_index() < 4);
    assert!(b2.slot_index() >= 1 && b2.slot_index() < 4);
    assert!(b3.slot_index() >= 1 && b3.slot_index() < 4);
    assert_ne!(b1.slot_index(), b2.slot_index());
    assert_ne!(b2.slot_index(), b3.slot_index());

    // 4th allocation must fail with TierFull (zero hidden eviction).
    let err = cache
        .alloc_mut(a1, TierKind::Dram)
        .expect_err("a1 must be full");
    assert!(err.is_tier_full());
    assert!(err.is_transient());

    // Host read/write on MutBlock.
    let payload = vec![0x5Au8; 512];
    cache.write_mut_host(&mut b1, &payload).expect("write mut");
    let mut readback = vec![0u8; 512];
    cache.read_mut_host(&b1, &mut readback).expect("read mut");
    assert_eq!(readback, payload);

    // Freeze sync + InsertIfAbsent deduplication.
    let out1 = cache
        .freeze_sync(b1, key(11), SealMode::InsertIfAbsent)
        .expect("freeze b1");
    assert!(!out1.deduplicated);
    assert!(out1.block.is_published());
    assert_eq!(out1.block.readiness(), Readiness::Ready);

    let out_dup = cache
        .freeze_sync(b2, key(11), SealMode::InsertIfAbsent)
        .expect("freeze dup b2");
    assert!(out_dup.deduplicated);
    assert_eq!(out_dup.block.slot_index(), out1.block.slot_index());

    // Cross-thread implicit Drop on MutBlock returns safely via ReturnQueue (zero CUDA calls).
    let dropper = std::thread::spawn(move || {
        drop(b3);
    });
    dropper.join().expect("join dropper");
    let _report = cache.poll().expect("poll after drop");

    // After b2 was deduplicated & reclaimed and b3 was dropped, 2 blocks are free in a1.
    let s1_after = cache.tier_stats(a1, TierKind::Dram).expect("a1 stats");
    assert_eq!(s1_after.free_blocks, 2);
    assert_eq!(s1_after.published_blocks, 1);

    // Verify Arena 0 isolation and read_host.
    let a0_data = vec![0xA5u8; 4096];
    let a0_out = cache
        .default_arena()
        .put_host(key(11), &a0_data, SealMode::InsertIfAbsent)
        .expect("put a0");
    assert_eq!(a0_out.block.arena(), a0);
    let mut a0_buf = vec![0u8; 4096];
    cache
        .read_host(&a0_out.block, &mut a0_buf)
        .expect("read_host a0");
    assert_eq!(a0_buf, a0_data);

    // Same key in a0 vs a1 have distinct sizes & independent presence.
    assert!(cache.locate(a0, key(11)).has_published_on(TierKind::Dram));
    assert!(cache.locate(a1, key(11)).has_published_on(TierKind::Dram));
    assert_eq!(cache.resident_tiers(a0, key(11)), TierMask::DRAM);

    let slab = cache.host_slab_region(a0).expect("a0 host slab");
    assert_eq!(slab.block_size, 4096);
    assert_eq!(slab.num_blocks, 3);

    drop(out1);
    drop(out_dup);
    drop(a0_out);
    cache.shutdown().expect("shutdown");
}

#[test]
fn virtual_stream_freeze_async_and_observed_reclamation() {
    let mut cache = VeriCache::open(CacheConfig::single_arena(0, 4096, 4)).expect("open");
    let s1 = cache
        .register_stream(ExternalStream(NonZeroUsize::new(0x1001).expect("nz")))
        .expect("register stream");
    // Re-registering same handle returns identical StreamId.
    let s1_again = cache
        .register_stream(ExternalStream(NonZeroUsize::new(0x1001).expect("nz")))
        .expect("re-register stream");
    assert_eq!(s1, s1_again);

    let mut blk = cache
        .alloc_mut(ArenaId::DEFAULT, TierKind::Dram)
        .expect("alloc");
    let data = vec![0x33u8; 4096];
    cache.write_mut_host(&mut blk, &data).expect("write");
    let frozen = cache
        .freeze_async(blk, key(21), s1, SealMode::InsertIfAbsent)
        .expect("freeze_async");
    assert_eq!(frozen.block.state(), BlockState::Sealing);
    assert_eq!(
        cache.locate(ArenaId::DEFAULT, key(21)).dram,
        Some(BlockState::Sealing)
    );

    // Poll transitions virtual-stream Sealing -> Published.
    let rep = cache.poll().expect("poll");
    assert_eq!(rep.blocks_published, 1);
    assert_eq!(frozen.block.state(), BlockState::Published);
    assert!(
        cache
            .locate(ArenaId::DEFAULT, key(21))
            .has_published_on(TierKind::Dram)
    );

    // Record a read sync watermark on `s1`, drop pin, then unlink-evict: must stay Draining until poll!
    let sync = cache.record_sync(s1).expect("record_sync");
    assert!(!cache.is_sync_retired(sync));
    let pinned = cache
        .pin(ArenaId::DEFAULT, key(21), TierKind::Dram)
        .expect("pin")
        .expect("hit");
    cache.record_read(&pinned, sync);
    drop(pinned);
    drop(frozen);

    let ev = cache
        .evict(ArenaId::DEFAULT, key(21), TierKind::Dram, EvictMode::Unlink)
        .expect("evict");
    assert!(matches!(ev, EvictOutcome::Draining { .. }));

    // Poll retires virtual stream watermark and reclaims block.
    let rep2 = cache.poll().expect("poll 2");
    assert!(cache.is_sync_retired(sync));
    assert!(rep2.blocks_reclaimed >= 1);
    assert_eq!(
        cache
            .tier_stats(ArenaId::DEFAULT, TierKind::Dram)
            .expect("stats")
            .free_blocks,
        4
    );
}

#[test]
fn transient_fetch_into_async_local_ref_and_mut() {
    let mut cache = VeriCache::open(CacheConfig::single_arena(0, 1024, 4)).expect("open");
    let src_data = vec![0x77u8; 1024];
    let published = cache
        .put_host(
            ArenaId::DEFAULT,
            key(31),
            &src_data,
            SealMode::InsertIfAbsent,
        )
        .expect("put_host");

    // FetchSource::LocalRef -> MutBlock
    let dst1 = cache
        .alloc_mut(ArenaId::DEFAULT, TierKind::Dram)
        .expect("alloc dst1");
    let inflight1 = cache
        .fetch_into_async(
            FetchSource::LocalRef(&published.block),
            dst1,
            &TransferOpts::new(),
        )
        .expect("fetch LocalRef");
    assert_eq!(inflight1.readiness(), Readiness::Ready);
    let mut mut1 = cache.finish_mut(inflight1).expect("finish_mut 1");
    let mut got1 = vec![0u8; 1024];
    cache.read_mut_host(&mut1, &mut got1).expect("read mut1");
    assert_eq!(got1, src_data);

    // FetchSource::LocalMut -> MutBlock
    let dst2 = cache
        .alloc_mut(ArenaId::DEFAULT, TierKind::Dram)
        .expect("alloc dst2");
    let inflight2 = cache
        .fetch_into_async(FetchSource::LocalMut(&mut1), dst2, &TransferOpts::new())
        .expect("fetch LocalMut");
    let mut2 = cache.finish_mut(inflight2).expect("finish_mut 2");
    let mut got2 = vec![0u8; 1024];
    cache.read_mut_host(&mut2, &mut got2).expect("read mut2");
    assert_eq!(got2, src_data);

    // Overwrite mut1 and free via free_in_flight path.
    let new_data = vec![0x88u8; 1024];
    cache
        .write_mut_host(&mut mut1, &new_data)
        .expect("write mut1");
    let inflight3 = cache
        .fetch_into_async(
            FetchSource::Local {
                arena: ArenaId::DEFAULT,
                key: key(31),
                tier: TierKind::Dram,
            },
            mut2,
            &TransferOpts::new(),
        )
        .expect("fetch Local");
    cache
        .free_in_flight(inflight3, FreeFence::None)
        .expect("free_in_flight");
    cache.free_mut(mut1, FreeFence::None).expect("free mut1");
    drop(published);
    cache.poll().expect("poll");
    assert_eq!(
        cache
            .tier_stats(ArenaId::DEFAULT, TierKind::Dram)
            .expect("stats")
            .free_blocks,
        3
    );
}

#[test]
fn multi_consumer_event_cursor_and_lag_recovery() {
    let cfg = CacheConfig::single_arena(0, 512, 8).with_event_ring_cap(4);
    let mut cache = VeriCache::open(cfg).expect("open");

    let mut fast_cursor = cache.event_cursor();
    let mut slow_cursor = cache.event_cursor();
    let mut fast_events = Vec::new();
    let mut slow_events = Vec::new();

    for i in 1..=6u8 {
        let blk = cache
            .put_host(
                ArenaId::DEFAULT,
                key(i),
                &vec![i; 512],
                SealMode::InsertIfAbsent,
            )
            .expect("put");
        drop(blk);
        cache.poll().expect("poll");
        let res = cache.read_events(&mut fast_cursor, &mut fast_events);
        assert!(matches!(res, EventReadResult::Ok { .. }));
    }

    assert!(
        fast_events
            .iter()
            .any(|e| matches!(e, CacheEvent::Published { .. }))
    );

    // Slow cursor missed oldest events because ring capacity was 4.
    let slow_res = cache.read_events(&mut slow_cursor, &mut slow_events);
    assert!(matches!(slow_res, EventReadResult::Lagged { missed, .. } if missed > 0));

    // Recover deterministically via snapshot_resident.
    let mut snapshot: Vec<ResidentEntry> = Vec::new();
    cache.snapshot_resident(ArenaId::DEFAULT, TierKind::Dram, &mut snapshot);
    assert_eq!(snapshot.len(), 6);
    assert!(snapshot.iter().all(|e| !e.pinned));
}

#[test]
fn managed_cache_lru_eviction_and_pinned_protection() {
    let core = VeriCache::open(CacheConfig::single_arena(0, 512, 3)).expect("open");
    let mut managed = ManagedCache::with_defaults(core);

    let p1 = managed
        .put_host(ArenaId::DEFAULT, key(1), &[1u8; 512])
        .expect("put k1");
    let p2 = managed
        .put_host(ArenaId::DEFAULT, key(2), &[2u8; 512])
        .expect("put k2");
    let p3 = managed
        .put_host(ArenaId::DEFAULT, key(3), &[3u8; 512])
        .expect("put k3");

    // Keep p1 pinned, release p2 and p3; LRU victim order is k2 then k3 (k1 is protected).
    drop(p2);
    drop(p3);
    managed.poll().expect("poll after unpin");

    let p4 = managed
        .put_host(ArenaId::DEFAULT, key(4), &[4u8; 512])
        .expect("put k4 should evict k2");
    assert!(
        managed
            .core()
            .locate(ArenaId::DEFAULT, key(1))
            .has_published_on(TierKind::Dram)
    );
    assert!(
        !managed
            .core()
            .locate(ArenaId::DEFAULT, key(2))
            .has_published_on(TierKind::Dram)
    );
    assert!(
        managed
            .core()
            .locate(ArenaId::DEFAULT, key(3))
            .has_published_on(TierKind::Dram)
    );
    assert!(
        managed
            .core()
            .locate(ArenaId::DEFAULT, key(4))
            .has_published_on(TierKind::Dram)
    );

    // Pin k3 too so all 3 slots are pinned -> next alloc_mut must fail with TierFull.
    let p3_pin = managed
        .core_mut()
        .pin(ArenaId::DEFAULT, key(3), TierKind::Dram)
        .expect("pin k3")
        .expect("k3 present");
    let err = managed
        .alloc_mut(ArenaId::DEFAULT, TierKind::Dram)
        .expect_err("all 3 blocks pinned");
    assert!(err.is_tier_full());

    drop(p1);
    drop(p3_pin);
    drop(p4);
    managed.poll().expect("poll release all");
    let m = managed
        .alloc_mut(ArenaId::DEFAULT, TierKind::Dram)
        .expect("alloc after unpin");
    managed
        .core_mut()
        .free_mut(m, FreeFence::None)
        .expect("free");
    managed.shutdown().expect("shutdown");
}

#[test]
fn evict_reports_draining_when_unrelated_frame_reclaimed_first() {
    let mut cache = VeriCache::open(CacheConfig::single_arena(0, 512, 4)).expect("open");

    let p1 = cache
        .put_host(
            ArenaId::DEFAULT,
            key(1),
            &[1u8; 512],
            SealMode::InsertIfAbsent,
        )
        .expect("put k1");
    let p2 = cache
        .put_host(
            ArenaId::DEFAULT,
            key(2),
            &[2u8; 512],
            SealMode::InsertIfAbsent,
        )
        .expect("put k2");

    // Unlink k1 while pinned -> k1 enters Draining.
    let ev1 = cache
        .evict(ArenaId::DEFAULT, key(1), TierKind::Dram, EvictMode::Unlink)
        .expect("evict k1");
    assert!(matches!(ev1, EvictOutcome::Draining { .. }));

    // Drop p1 so k1 becomes reclaimable on next drain_return_queue, while p2 remains pinned!
    drop(p1);

    // Evicting k2 (still pinned by p2) triggers reclaim_draining(tid, 1) which reclaims k1,
    // NOT k2! evict(k2) MUST report Draining rather than falsely claiming Reclaimed.
    let ev2 = cache
        .evict(ArenaId::DEFAULT, key(2), TierKind::Dram, EvictMode::Unlink)
        .expect("evict k2");
    assert!(
        matches!(ev2, EvictOutcome::Draining { pending_local_fences, .. } if pending_local_fences >= 1),
        "expected Draining for still-pinned k2, got {ev2:?}"
    );

    drop(p2);
    cache.poll().expect("poll reclaim k2");
    assert_eq!(
        cache
            .tier_stats(ArenaId::DEFAULT, TierKind::Dram)
            .expect("stats")
            .free_blocks,
        4
    );
    cache.shutdown().expect("shutdown");
}

#[test]
fn free_mut_virtual_watermark_and_unregistered_drop_stream_and_live_reclaim() {
    let mut cache = VeriCache::open(CacheConfig::single_arena(0, 512, 4)).expect("open");
    let s1 = cache
        .register_stream(ExternalStream(NonZeroUsize::new(0x2001).expect("nz")))
        .expect("register stream");

    // 1. Live Published frame carrying an unretired virtual watermark must NOT block reclaim()
    //    of an unrelated retired Draining frame in the same tier.
    let p_live = cache
        .put_host(
            ArenaId::DEFAULT,
            key(10),
            &[10u8; 512],
            SealMode::InsertIfAbsent,
        )
        .expect("put live");
    let sync = cache.record_sync(s1).expect("record_sync");
    cache.record_read(&p_live.block, sync);

    let p_drain = cache
        .put_host(
            ArenaId::DEFAULT,
            key(11),
            &[11u8; 512],
            SealMode::InsertIfAbsent,
        )
        .expect("put drain");
    let ev = cache
        .evict(ArenaId::DEFAULT, key(11), TierKind::Dram, EvictMode::Unlink)
        .expect("evict drain");
    assert!(matches!(ev, EvictOutcome::Draining { .. }));
    drop(p_drain);
    let reclaimed = cache.reclaim(ArenaId::DEFAULT, TierKind::Dram, 4);
    assert_eq!(
        reclaimed, 1,
        "live frame watermark must not block reclaiming unrelated draining frame"
    );

    // 2. free_mut with unretired virtual watermark must defer reclaim cleanly without inflating blocks_aborted.
    let b_mut = cache
        .alloc_mut(ArenaId::DEFAULT, TierKind::Dram)
        .expect("alloc mut");
    cache.record_mut_access(&b_mut, sync);
    cache
        .free_mut(b_mut, FreeFence::None)
        .expect("free_mut with virtual watermark");
    let stats_before = cache
        .tier_stats(ArenaId::DEFAULT, TierKind::Dram)
        .expect("stats before poll");
    assert_eq!(stats_before.draining_blocks, 1);

    // 3. Dropping a MutBlock with an unregistered drop_fence stream must NOT leak the frame.
    let mut b_bad = cache
        .alloc_mut(ArenaId::DEFAULT, TierKind::Dram)
        .expect("alloc bad fence");
    b_bad.set_drop_fence(Some(vericache::StreamId(9999)));
    drop(b_bad);

    let rep = cache.poll().expect("poll retire");
    assert_eq!(
        rep.blocks_reclaimed, 1,
        "free_mut virtual watermark must report under blocks_reclaimed"
    );
    assert_eq!(
        rep.blocks_aborted, 0,
        "free_mut virtual watermark must not burn a version or count as blocks_aborted"
    );
    drop(p_live);
    cache
        .evict(
            ArenaId::DEFAULT,
            key(10),
            TierKind::Dram,
            EvictMode::IfUnpinned,
        )
        .expect("evict live");
    cache.poll().expect("poll final");
    assert_eq!(
        cache
            .tier_stats(ArenaId::DEFAULT, TierKind::Dram)
            .expect("stats final")
            .free_blocks,
        4
    );
    cache.shutdown().expect("shutdown");
}

#[test]
fn freeze_async_duplicate_marks_discarded_ref_aborted() {
    let mut cache = VeriCache::open(CacheConfig::single_arena(0, 512, 4)).expect("open");
    let s1 = cache
        .register_stream(ExternalStream(NonZeroUsize::new(0x3001).expect("nz")))
        .expect("register stream");

    let mut blk = cache
        .alloc_mut(ArenaId::DEFAULT, TierKind::Dram)
        .expect("alloc");
    cache
        .write_mut_host(&mut blk, &[0x11u8; 512])
        .expect("write");
    let frozen = cache
        .freeze_async(blk, key(42), s1, SealMode::InsertIfAbsent)
        .expect("freeze_async");
    assert_eq!(frozen.block.state(), BlockState::Sealing);

    // Concurrently publish the same key synchronously with SealMode::Replace before `poll()`.
    let winner = cache
        .put_host(ArenaId::DEFAULT, key(42), &[0x22u8; 512], SealMode::Replace)
        .expect("sync put winner");

    // On poll(), the losing async freeze resolves as Duplicate and its BlockRef must NOT report Published!
    let _ = cache.poll().expect("poll");
    assert_eq!(frozen.block.state(), BlockState::Aborted);
    assert_eq!(frozen.block.readiness(), Readiness::Failed);

    let mut readback = [0u8; 512];
    cache
        .read_host(&winner.block, &mut readback)
        .expect("read winner");
    assert_eq!(readback, [0x22u8; 512]);
    drop(frozen);
    drop(winner);
    cache.poll().expect("poll cleanup");
    cache.shutdown().expect("shutdown");
}

#[test]
fn managed_cache_lease_churn_beyond_max_leases_succeeds() {
    let cfg = CacheConfig::single_arena(0, 512, 4).with_max_leases(8);
    let core = VeriCache::open(cfg).expect("open");
    let mut managed = ManagedCache::with_defaults(core);

    for i in 0..64u64 {
        let k = ObjectKey([i + 1, 0, 0, 0]);
        let blk = managed
            .put_host(ArenaId::DEFAULT, k, &[(i & 0xFF) as u8; 512])
            .expect("put_host under lease churn");
        drop(blk);
        managed.poll().expect("poll");
    }
    managed.shutdown().expect("shutdown");
}

#[test]
fn has_reclaimable_in_flight_ignores_locally_pinned_draining_frames() {
    let mut cache = VeriCache::open(CacheConfig::single_arena(0, 512, 2)).expect("open");
    let pin = cache
        .put_host(
            ArenaId::DEFAULT,
            key(99),
            &[0x99u8; 512],
            SealMode::InsertIfAbsent,
        )
        .expect("put");
    let ev = cache
        .evict(ArenaId::DEFAULT, key(99), TierKind::Dram, EvictMode::Unlink)
        .expect("unlink pinned");
    assert!(matches!(ev, EvictOutcome::Draining { .. }));
    let stats = cache
        .tier_stats(ArenaId::DEFAULT, TierKind::Dram)
        .expect("stats");
    assert_eq!(stats.draining_blocks, 1);
    assert_eq!(stats.pinned_blocks, 1);
    assert!(
        !cache.has_reclaimable_in_flight(ArenaId::DEFAULT, TierKind::Dram),
        "locally pinned Draining frame cannot be reclaimed by poll() alone"
    );

    drop(pin);
    assert!(
        cache.has_reclaimable_in_flight(ArenaId::DEFAULT, TierKind::Dram),
        "queued BlockRef drop makes Draining frame reclaimable on poll()"
    );
    cache.poll().expect("poll reclaim");
    assert_eq!(
        cache
            .tier_stats(ArenaId::DEFAULT, TierKind::Dram)
            .expect("stats")
            .free_blocks,
        2
    );
    assert!(!cache.has_reclaimable_in_flight(ArenaId::DEFAULT, TierKind::Dram));
    cache.shutdown().expect("shutdown");
}
