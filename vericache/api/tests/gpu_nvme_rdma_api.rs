#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::time::{Duration, Instant};

use vericache::{
    ArenaConfig, ArenaId, BlockState, CacheConfig, CascadeTiering, DefaultInboundPolicy,
    DefaultManagedCache, DramTierConfig, EvictMode, EvictOutcome, FetchSource, FreeFence,
    GpuBacking, GpuDeviceConfig, GpuTierConfig, HostBacking, HostPinning, LruEviction,
    ManagedCache, NvmeBacking, NvmeHubConfig, NvmeTierConfig, ObjectKey, PeerId, PeerLink,
    ProbeAllPeers, PullPoll, RdmaHubConfig, Readiness, SealMode, SpillWatermark, StageCompletion,
    StageConfig, StageLaunch, StagePipeline, StageTarget, TcpTransport, TierKind, TransferOpts,
    VeriCache,
};

fn key(tag: u8) -> ObjectKey {
    ObjectKey([tag as u64; 4])
}

fn make_temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vericache-api-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn poll_until(cache: &mut VeriCache, mut pred: impl FnMut(&mut VeriCache) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !pred(cache) {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for VeriCache progress"
        );
        cache.poll().expect("poll");
        std::thread::yield_now();
    }
}

#[test]
fn nvme_tempdir_and_offset_partition_spill_warm_and_cascading() {
    let dir = make_temp_dir("nvme-e2e");
    let shared_file = dir.join("partitioned.slab");

    let a0 = ArenaId(0);
    let a1 = ArenaId(1);
    let cfg = CacheConfig::multi_arena(
        0,
        vec![
            ArenaConfig {
                id: a0,
                name: "tempdir_arena".to_owned(),
                block_size: 4096,
                reserved_prefix_blocks: 0,
                gpu: None,
                dram: Some(DramTierConfig {
                    num_blocks: 4,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::None,
                    rdma_capable: false,
                }),
                nvme: Some(NvmeTierConfig {
                    num_blocks: 8,
                    backing: NvmeBacking::TempDir(dir.clone()),
                }),
            },
            ArenaConfig {
                id: a1,
                name: "offset_arena".to_owned(),
                block_size: 4096,
                reserved_prefix_blocks: 0,
                gpu: None,
                dram: Some(DramTierConfig {
                    num_blocks: 4,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::None,
                    rdma_capable: false,
                }),
                nvme: Some(NvmeTierConfig {
                    num_blocks: 4,
                    backing: NvmeBacking::PathOrBlockDevice {
                        path: shared_file.clone(),
                        create_if_missing: true,
                        byte_offset: 0,
                    },
                }),
            },
        ],
    )
    .with_nvme_hub(NvmeHubConfig { queue_depth: 32 });

    let mut cache = VeriCache::open(cfg).expect("open NVMe multi-arena cache");

    // Attach a 3rd arena sharing the same backing file at a disjoint byte_offset (4 * 4096 = 16384).
    let a2 = ArenaId(2);
    cache
        .add_arena(ArenaConfig {
            id: a2,
            name: "offset_arena_2".to_owned(),
            block_size: 4096,
            reserved_prefix_blocks: 0,
            gpu: None,
            dram: Some(DramTierConfig {
                num_blocks: 2,
                backing: HostBacking::Owned { alignment: 4096 },
                pinning: HostPinning::None,
                rdma_capable: false,
            }),
            nvme: Some(NvmeTierConfig {
                num_blocks: 4,
                backing: NvmeBacking::PathOrBlockDevice {
                    path: shared_file.clone(),
                    create_if_missing: true,
                    byte_offset: 4 * 4096,
                },
            }),
        })
        .expect("attach disjoint offset arena");

    // Overlapping byte_offset on the same backing file must fail closed!
    let overlap_err = cache.add_arena(ArenaConfig {
        id: ArenaId(3),
        name: "overlap".to_owned(),
        block_size: 4096,
        reserved_prefix_blocks: 0,
        gpu: None,
        dram: Some(DramTierConfig {
            num_blocks: 2,
            backing: HostBacking::Owned { alignment: 4096 },
            pinning: HostPinning::None,
            rdma_capable: false,
        }),
        nvme: Some(NvmeTierConfig {
            num_blocks: 2,
            backing: NvmeBacking::PathOrBlockDevice {
                path: shared_file.clone(),
                create_if_missing: true,
                byte_offset: 2 * 4096,
            },
        }),
    });
    assert!(
        overlap_err.is_err(),
        "overlapping NVMe offset must fail closed"
    );

    // Put, staged spill Dram -> Nvme, flush_staged, evict Dram, warm Nvme -> Dram, verify exact bytes!
    let data = (0..4096usize)
        .map(|i| ((i * 13 + 7) & 0xFF) as u8)
        .collect::<Vec<_>>();
    let put = cache
        .put_host(a0, key(41), &data, SealMode::InsertIfAbsent)
        .expect("put_host");
    drop(put);
    cache.poll().expect("poll after drop");

    let spill = cache
        .copy_to_tier_async(
            a0,
            key(41),
            TierKind::Dram,
            TierKind::Nvme,
            &TransferOpts::new().staged(),
        )
        .expect("staged spill");
    assert_eq!(spill.block.state(), BlockState::Sealing);
    let submitted = cache.flush_staged().expect("flush_staged");
    assert_eq!(submitted, 1);

    poll_until(&mut cache, |c| {
        c.locate(a0, key(41)).has_published_on(TierKind::Nvme)
    });
    assert_eq!(spill.block.state(), BlockState::Published);
    drop(spill);

    cache
        .evict(a0, key(41), TierKind::Dram, EvictMode::IfUnpinned)
        .expect("evict Dram");
    assert!(!cache.locate(a0, key(41)).has_published_on(TierKind::Dram));

    // Warm back Nvme -> Dram and verify exact byte parity.
    let warm = cache
        .copy_to_tier_async(
            a0,
            key(41),
            TierKind::Nvme,
            TierKind::Dram,
            &TransferOpts::new(),
        )
        .expect("warm Nvme -> Dram");
    poll_until(&mut cache, |c| {
        c.locate(a0, key(41)).has_published_on(TierKind::Dram)
    });
    assert_eq!(warm.block.state(), BlockState::Published);
    let warmed_pin = cache
        .pin(a0, key(41), TierKind::Dram)
        .expect("pin")
        .expect("hit");
    let mut out = vec![0u8; 4096];
    cache.read_host(&warmed_pin, &mut out).expect("read_host");
    assert_eq!(out, data);
    drop(warm);
    drop(warmed_pin);

    // Also exercise ManagedCache cascading spill watermark on a1.
    let tiering = CascadeTiering::cascading().with_watermark(
        a1,
        TierKind::Dram,
        SpillWatermark {
            low_free_blocks: 2,
            target_free_blocks: 3,
            max_in_flight: 2,
        },
    );
    let mut managed = ManagedCache::new(
        cache,
        LruEviction::new(),
        tiering,
        ProbeAllPeers,
        DefaultInboundPolicy::default(),
    );
    for k in 1..=3u8 {
        let blk = managed
            .put_host(a1, key(100 + k), &vec![k; 4096])
            .expect("put a1");
        drop(blk);
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while !managed
        .core()
        .locate(a1, key(101))
        .has_published_on(TierKind::Nvme)
    {
        assert!(Instant::now() < deadline, "watermark spill timed out");
        managed.poll().expect("managed poll");
        std::thread::yield_now();
    }
    managed.shutdown().expect("shutdown");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gpu_owned_dma_event_fence_and_stage_pipeline() {
    let dir = make_temp_dir("gpu-stage");
    let a0 = ArenaId(0);
    let cfg = CacheConfig::multi_arena(
        0,
        vec![ArenaConfig {
            id: a0,
            name: "gpu_kv".to_owned(),
            block_size: 4096,
            reserved_prefix_blocks: 0,
            gpu: Some(GpuTierConfig {
                num_blocks: 4,
                backing: GpuBacking::Owned,
                rdma_capable: false,
            }),
            dram: Some(DramTierConfig {
                num_blocks: 4,
                backing: HostBacking::Owned { alignment: 4096 },
                pinning: HostPinning::CudaRegister,
                rdma_capable: false,
            }),
            nvme: Some(NvmeTierConfig {
                num_blocks: 8,
                backing: NvmeBacking::TempDir(dir.clone()),
            }),
        }],
    )
    .with_gpu_device(GpuDeviceConfig {
        device_id: 0,
        internal_event_ring: 32,
    })
    .with_nvme_hub(NvmeHubConfig { queue_depth: 32 });

    let mut cache = VeriCache::open(cfg).expect("open GPU+NVMe VeriCache");

    // 1. Put in DRAM, spill to NVMe, evict DRAM so key(55) lives ONLY on NVMe.
    let payload = (0..4096usize)
        .map(|i| ((i * 7 + 3) & 0xFF) as u8)
        .collect::<Vec<_>>();
    let p = cache
        .put_host(a0, key(55), &payload, SealMode::InsertIfAbsent)
        .expect("put_host");
    drop(p);
    cache.poll().expect("poll");

    let sp = cache
        .copy_to_tier_async(
            a0,
            key(55),
            TierKind::Dram,
            TierKind::Nvme,
            &TransferOpts::new(),
        )
        .expect("spill");
    poll_until(&mut cache, |c| {
        c.locate(a0, key(55)).has_published_on(TierKind::Nvme)
    });
    drop(sp);
    cache
        .evict(a0, key(55), TierKind::Dram, EvictMode::IfUnpinned)
        .expect("evict Dram");

    // 2. 2-hop StagePipeline NVMe -> DRAM -> GPU Transient (zero GPU catalog pollution!).
    let mut pipeline = StagePipeline::new(StageConfig {
        max_in_flight: 8,
        drop_dram_after_h2d: true,
    });
    let scratch_gpu = cache
        .alloc_mut(a0, TierKind::Gpu)
        .expect("alloc gpu scratch");
    let launch = pipeline
        .launch(
            &mut cache,
            a0,
            key(55),
            StageTarget::Transient(scratch_gpu),
            &TransferOpts::new(),
        )
        .expect("launch 2-hop transient");
    let sid = match launch {
        StageLaunch::InFlight(id) => id,
        _ => panic!("expected Hop 1 InFlight for NVMe-only key"),
    };

    let deadline = Instant::now() + Duration::from_secs(10);
    let in_flight = loop {
        assert!(Instant::now() < deadline, "StagePipeline advance timed out");
        cache.poll().expect("poll");
        let done = pipeline.advance(&mut cache);
        if let Some((done_id, comp)) = done.into_iter().next() {
            assert_eq!(done_id, sid);
            match comp {
                StageCompletion::Transient(inf) => break inf,
                other => panic!(
                    "unexpected StageCompletion: {:?}",
                    std::mem::discriminant(&other)
                ),
            }
        }
        std::thread::yield_now();
    };

    // GPU Catalog must remain unpolluted by transient prefetch!
    assert!(!cache.locate(a0, key(55)).has_live_on(TierKind::Gpu));

    // Hold EventFence clone across poll to exercise quarantine, then finish_mut & read back via D2H!
    let held_fence = in_flight.ready_fence();
    poll_until(&mut cache, |_| in_flight.readiness() == Readiness::Ready);
    if let Some(ref f) = held_fence {
        assert!(f.is_completed());
        assert!(f.raw_handle().is_none());
    }
    drop(held_fence);

    let gpu_mut = cache.finish_mut(in_flight).expect("finish_mut gpu");
    // Copy GPU MutBlock -> DRAM MutBlock via LocalMut and verify byte parity!
    let dram_dst = cache.alloc_mut(a0, TierKind::Dram).expect("alloc dram dst");
    let d2h = cache
        .fetch_into_async(
            FetchSource::LocalMut(&gpu_mut),
            dram_dst,
            &TransferOpts::new(),
        )
        .expect("fetch LocalMut Gpu->Dram");
    poll_until(&mut cache, |_| d2h.readiness() == Readiness::Ready);
    let dram_mut = cache.finish_mut(d2h).expect("finish_mut dram");
    let mut got = vec![0u8; 4096];
    cache
        .read_mut_host(&dram_mut, &mut got)
        .expect("read_mut_host");
    assert_eq!(got, payload);

    cache
        .free_mut(dram_mut, FreeFence::None)
        .expect("free dram_mut");
    cache
        .free_mut(gpu_mut, FreeFence::None)
        .expect("free gpu_mut");
    cache.poll().expect("poll cleanup");
    let _ = pipeline.advance(&mut cache);
    cache.shutdown().expect("shutdown");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn nvme_cascade_full_evicts_coldest_nvme_and_sealing_copy_locate_cancel_and_lesson4() {
    let dir = make_temp_dir("nvme-cascade-full");
    let a0 = ArenaId(0);
    let cfg = CacheConfig::multi_arena(
        0,
        vec![ArenaConfig {
            id: a0,
            name: "tight_nvme".to_owned(),
            block_size: 4096,
            reserved_prefix_blocks: 0,
            gpu: None,
            dram: Some(DramTierConfig {
                num_blocks: 2,
                backing: HostBacking::Owned { alignment: 4096 },
                pinning: HostPinning::None,
                rdma_capable: false,
            }),
            nvme: Some(NvmeTierConfig {
                num_blocks: 2,
                backing: NvmeBacking::TempDir(dir.clone()),
            }),
        }],
    )
    .with_nvme_hub(NvmeHubConfig { queue_depth: 32 });

    let mut core = VeriCache::open(cfg).expect("open tight NVMe cache");

    // 1. Staged NVMe copy must appear as Sealing in locate(Nvme), reject IfUnpinned as Pinned,
    //    and cancel cleanly under EvictMode::Unlink without publishing.
    let p_cancel = core
        .put_host(a0, key(90), &[0x90u8; 4096], SealMode::InsertIfAbsent)
        .expect("put cancel test");
    drop(p_cancel);
    core.poll().expect("poll");

    let staged = core
        .copy_to_tier_async(
            a0,
            key(90),
            TierKind::Dram,
            TierKind::Nvme,
            &TransferOpts::new().staged(),
        )
        .expect("staged nvme copy");
    assert_eq!(core.locate(a0, key(90)).nvme, Some(BlockState::Sealing));
    let pin_ev = core
        .evict(a0, key(90), TierKind::Nvme, EvictMode::IfUnpinned)
        .expect("evict IfUnpinned on sealing nvme copy");
    assert_eq!(pin_ev, EvictOutcome::Pinned);
    let unlink_ev = core
        .evict(a0, key(90), TierKind::Nvme, EvictMode::Unlink)
        .expect("evict Unlink cancels sealing nvme copy");
    assert!(matches!(unlink_ev, EvictOutcome::Draining { .. }));
    assert_eq!(staged.block.state(), BlockState::Aborted);
    drop(staged);
    let _ = core.flush_staged().expect("flush cancelled");
    poll_until(&mut core, |c| {
        c.tier_stats(a0, TierKind::Nvme)
            .is_some_and(|s| s.free_blocks == 2)
    });
    assert!(!core.locate(a0, key(90)).has_live_on(TierKind::Nvme));
    core.evict(a0, key(90), TierKind::Dram, EvictMode::IfUnpinned)
        .expect("evict dram");
    core.poll().expect("poll clean");

    // 2. ManagedCache cascading overflow when BOTH DRAM (2) AND NVMe (2) fill completely:
    //    inserting 5 distinct keys must cascade Dram -> Nvme and evict coldest NVMe without deadlock!
    let mut managed = ManagedCache::new(
        core,
        LruEviction::new(),
        CascadeTiering::cascading(),
        ProbeAllPeers,
        DefaultInboundPolicy::default(),
    );

    for k in 1..=5u8 {
        let payload = vec![k; 4096];
        let deadline = Instant::now() + Duration::from_secs(10);
        let blk = loop {
            assert!(
                Instant::now() < deadline,
                "timed out inserting key {k} under full DRAM+NVMe cascade"
            );
            match managed.put_host(a0, key(k), &payload) {
                Ok(out) => break out,
                Err(e) if e.is_tier_full() => {
                    managed.poll().expect("managed poll");
                    std::thread::yield_now();
                }
                Err(e) => panic!("unexpected put_host error for key {k}: {e}"),
            }
        };
        drop(blk);
        managed.poll().expect("poll after drop");
    }

    // 3. Lesson #4 regression: pin_or_promote_async(Nvme -> Dram) when DRAM is full must protect
    //    the NVMe source block from cascading eviction before staging completes!
    let nvme_only_key = (1..=5u8)
        .map(key)
        .find(|&k| {
            let p = managed.core().locate(a0, k);
            p.has_published_on(TierKind::Nvme) && !p.has_published_on(TierKind::Dram)
        })
        .expect("at least one key must have cascaded to NVMe-only");

    let deadline = Instant::now() + Duration::from_secs(10);
    let promoted = loop {
        assert!(
            Instant::now() < deadline,
            "pin_or_promote_async Nvme->Dram timed out"
        );
        match managed.pin_or_promote_async(a0, nvme_only_key, TierKind::Dram, &TransferOpts::new())
        {
            Ok(Some(bref)) => break bref,
            Ok(None) => panic!("source key on NVMe was unexpectedly evicted during promotion!"),
            Err(e) if e.is_tier_full() => {
                managed.poll().expect("managed poll");
                std::thread::yield_now();
            }
            Err(e) => panic!("pin_or_promote_async failed: {e}"),
        }
    };
    while promoted.state() == BlockState::Sealing {
        managed.poll().expect("poll promote");
        std::thread::yield_now();
    }
    assert_eq!(promoted.state(), BlockState::Published);
    drop(promoted);
    managed.poll().expect("poll cleanup");
    managed.shutdown().expect("shutdown");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn rdma_two_node_host_pull_transient_and_capacity_exhausted_releases_donor_mw() {
    std::thread::Builder::new()
        .name("rdma-api-test".to_owned())
        .stack_size(16 * 1024 * 1024)
        .spawn(run_rdma_two_node_host_pull_test)
        .expect("spawn rdma test thread")
        .join()
        .expect("rdma test panicked");
}

fn run_rdma_two_node_host_pull_test() {
    use std::net::{TcpListener, TcpStream};

    let dev_name = std::env::var("VERICACHE_RDMA_DEVICE").ok();
    let gid_index: u8 = std::env::var("VERICACHE_RDMA_GID_INDEX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let a0 = ArenaId(0);

    let make_cfg = |node_id: u64, dram_blocks: u32| {
        CacheConfig::multi_arena(
            node_id,
            vec![ArenaConfig {
                id: a0,
                name: "rdma_dram".to_owned(),
                block_size: 4096,
                reserved_prefix_blocks: 0,
                gpu: None,
                dram: Some(DramTierConfig {
                    num_blocks: dram_blocks,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::None,
                    rdma_capable: true,
                }),
                nvme: None,
            }],
        )
        .with_rdma_hub(RdmaHubConfig {
            device_name: dev_name.clone(),
            gid_index,
            windows_per_peer: 2,
            cq_depth: 64,
            qp_depth: 32,
        })
    };

    let mut donor_core = VeriCache::open(make_cfg(0, 4)).expect("open donor RDMA VeriCache");
    let mut recv_core = VeriCache::open(make_cfg(0, 2)).expect("open receiver RDMA VeriCache");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind tcp");
    let addr = listener.local_addr().expect("local addr");
    let connect_thread = std::thread::spawn(move || {
        let stream = TcpStream::connect(addr).expect("tcp connect");
        TcpTransport::new(stream).expect("tcp transport client")
    });
    let (srv_stream, _) = listener.accept().expect("tcp accept");
    let srv_transport = TcpTransport::new(srv_stream).expect("tcp transport server");
    let cli_transport = connect_thread.join().expect("join connect");

    // Handshake concurrently across both peers.
    let donor_thread = std::thread::Builder::new()
        .name("rdma-donor-handshake".to_owned())
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            donor_core
                .add_peer(PeerLink {
                    peer: PeerId(11),
                    transport: Box::new(srv_transport),
                    psn_hint: 0,
                })
                .expect("donor add_peer");
            donor_core
        })
        .expect("spawn donor handshake");
    recv_core
        .add_peer(PeerLink {
            peer: PeerId(10),
            transport: Box::new(cli_transport),
            psn_hint: 0,
        })
        .expect("recv add_peer");
    let donor_core = donor_thread.join().expect("join donor handshake");

    let mut donor = ManagedCache::with_defaults(donor_core);
    let mut recv = ManagedCache::with_defaults(recv_core);

    let payload = (0..4096usize)
        .map(|i| ((i * 31 + 17) & 0xFF) as u8)
        .collect::<Vec<_>>();
    let p_donor = donor
        .put_host(a0, key(71), &payload)
        .expect("donor put_host");
    drop(p_donor);
    donor.poll().expect("donor poll");

    // 1. Repeated CapacityExhausted pulls (4 attempts > windows_per_peer=2) when receiver DRAM
    //    is 100% pinned: every failed pull MUST send ReadRelease so donor's 2 Type-2B MWs never leak!
    let pin_a = recv.put_host(a0, key(1), &[1u8; 4096]).expect("pin a");
    let pin_b = recv.put_host(a0, key(2), &[2u8; 4096]).expect("pin b");
    for attempt in 0..4usize {
        let ph = recv
            .core_mut()
            .pull_from_peer_async(
                PeerId(10),
                a0,
                key(71),
                TierKind::Dram,
                &TransferOpts::new(),
            )
            .expect("issue pull");
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            assert!(
                Instant::now() < deadline,
                "timed out on CapacityExhausted pull attempt {attempt} (donor MW leak!)"
            );
            donor.poll().expect("donor poll");
            recv.poll().expect("recv poll");
            match recv.core_mut().poll_pull(ph) {
                PullPoll::Pending => std::thread::yield_now(),
                PullPoll::Failed(e) if e.is_tier_full() => break,
                other => panic!("expected TierFull on attempt {attempt}, got {other:?}"),
            }
        }
    }

    // 2. Unpin receiver slots -> cached RDMA pull AND transient FetchSource::Remote pull both succeed
    //    with bit-exact payload parity (proving donor Type-2B MWs were cleanly released!).
    drop(pin_a);
    drop(pin_b);
    recv.poll().expect("recv poll unpin");
    recv.ensure_capacity(a0, TierKind::Dram, 2)
        .expect("reclaim recv dram");

    let ph = recv
        .core_mut()
        .pull_from_peer_async(
            PeerId(10),
            a0,
            key(71),
            TierKind::Dram,
            &TransferOpts::new(),
        )
        .expect("issue cached pull");
    let deadline = Instant::now() + Duration::from_secs(10);
    let pulled = loop {
        assert!(Instant::now() < deadline, "cached RDMA pull timed out");
        donor.poll().expect("donor poll");
        recv.poll().expect("recv poll");
        match recv.core_mut().poll_pull(ph) {
            PullPoll::Pending => std::thread::yield_now(),
            PullPoll::Hit(bref) => break bref,
            other => panic!("unexpected cached pull outcome: {other:?}"),
        }
    };
    let mut got = vec![0u8; 4096];
    recv.core_mut()
        .read_host(&pulled, &mut got)
        .expect("read pulled");
    assert_eq!(got, payload);
    drop(pulled);
    recv.poll().expect("recv poll");
    recv.core_mut()
        .evict(a0, key(71), TierKind::Dram, EvictMode::IfUnpinned)
        .expect("evict cached");
    recv.poll().expect("recv poll");

    // Transient FetchSource::Remote into MutBlock.
    let dst_mut = recv
        .core_mut()
        .alloc_mut(a0, TierKind::Dram)
        .expect("alloc dst mut");
    let inflight = recv
        .core_mut()
        .fetch_into_async(
            FetchSource::Remote {
                peer: PeerId(10),
                arena: a0,
                key: key(71),
            },
            dst_mut,
            &TransferOpts::new(),
        )
        .expect("fetch_into_async Remote");
    let deadline = Instant::now() + Duration::from_secs(10);
    while inflight.readiness() != Readiness::Ready {
        assert!(Instant::now() < deadline, "transient remote pull timed out");
        assert_ne!(
            inflight.readiness(),
            Readiness::Failed,
            "transient remote pull failed"
        );
        donor.poll().expect("donor poll");
        recv.poll().expect("recv poll");
        std::thread::yield_now();
    }
    let finished = recv.core_mut().finish_mut(inflight).expect("finish_mut");
    let mut got2 = vec![0u8; 4096];
    recv.core_mut()
        .read_mut_host(&finished, &mut got2)
        .expect("read mut");
    assert_eq!(got2, payload);
    recv.core_mut()
        .free_mut(finished, FreeFence::None)
        .expect("free_mut");
    donor.poll().expect("donor poll final");
    recv.poll().expect("recv poll final");

    recv.shutdown().expect("recv shutdown");
    donor.shutdown().expect("donor shutdown");
}

#[test]
fn host_pinning_external_pinned_rejects_unpinned_owned_dram() {
    let a0 = ArenaId(0);
    let cfg = CacheConfig::multi_arena(
        0,
        vec![ArenaConfig {
            id: a0,
            name: "unpinned_ext_check".to_owned(),
            block_size: 4096,
            reserved_prefix_blocks: 0,
            gpu: Some(GpuTierConfig {
                num_blocks: 2,
                backing: GpuBacking::Owned,
                rdma_capable: false,
            }),
            dram: Some(DramTierConfig {
                num_blocks: 2,
                backing: HostBacking::Owned { alignment: 4096 },
                pinning: HostPinning::ExternalPinned,
                rdma_capable: false,
            }),
            nvme: None,
        }],
    )
    .with_gpu_device(GpuDeviceConfig {
        device_id: 0,
        internal_event_ring: 16,
    });

    let err = VeriCache::open(cfg);
    assert!(
        err.is_err(),
        "HostPinning::ExternalPinned must fail closed on unpinned HostBacking::Owned memory"
    );
}

fn connect_rdma_pair(
    mut donor_core: VeriCache,
    mut recv_core: VeriCache,
) -> (DefaultManagedCache, DefaultManagedCache) {
    use std::net::{TcpListener, TcpStream};

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind tcp");
    let addr = listener.local_addr().expect("local addr");
    let connect_thread = std::thread::spawn(move || {
        let stream = TcpStream::connect(addr).expect("tcp connect");
        TcpTransport::new(stream).expect("tcp transport client")
    });
    let (srv_stream, _) = listener.accept().expect("tcp accept");
    let srv_transport = TcpTransport::new(srv_stream).expect("tcp transport server");
    let cli_transport = connect_thread.join().expect("join connect");

    let donor_thread = std::thread::Builder::new()
        .name("rdma-gpu-donor-handshake".to_owned())
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            donor_core
                .add_peer(PeerLink {
                    peer: PeerId(11),
                    transport: Box::new(srv_transport),
                    psn_hint: 0,
                })
                .expect("donor add_peer");
            donor_core
        })
        .expect("spawn donor handshake");
    recv_core
        .add_peer(PeerLink {
            peer: PeerId(10),
            transport: Box::new(cli_transport),
            psn_hint: 0,
        })
        .expect("recv add_peer");
    let donor_core = donor_thread.join().expect("join donor handshake");

    (
        ManagedCache::with_defaults(donor_core),
        ManagedCache::with_defaults(recv_core),
    )
}

fn read_gpu_mut_bytes(
    cache: &mut VeriCache,
    arena: ArenaId,
    gpu_mut: &vericache::MutBlock,
) -> Vec<u8> {
    let dram_dst = cache
        .alloc_mut(arena, TierKind::Dram)
        .expect("alloc dram dst");
    let d2h = cache
        .fetch_into_async(
            FetchSource::LocalMut(gpu_mut),
            dram_dst,
            &TransferOpts::new(),
        )
        .expect("fetch LocalMut Gpu->Dram");
    poll_until(cache, |_| d2h.readiness() == Readiness::Ready);
    let dram_mut = cache.finish_mut(d2h).expect("finish_mut dram");
    let mut got = vec![0u8; gpu_mut.byte_len()];
    cache
        .read_mut_host(&dram_mut, &mut got)
        .expect("read_mut_host");
    cache
        .free_mut(dram_mut, FreeFence::None)
        .expect("free dram_mut");
    cache.poll().expect("poll cleanup");
    got
}

#[test]
fn rdma_gpu_remote_fetch_host_staged_and_gdr() {
    std::thread::Builder::new()
        .name("rdma-gpu-remote-test".to_owned())
        .stack_size(16 * 1024 * 1024)
        .spawn(run_rdma_gpu_remote_fetch_host_staged_and_gdr)
        .expect("spawn rdma gpu remote test thread")
        .join()
        .expect("rdma gpu remote test panicked");
}

fn run_rdma_gpu_remote_fetch_host_staged_and_gdr() {
    let dev_name = std::env::var("VERICACHE_RDMA_DEVICE").ok();
    let gid_index: u8 = std::env::var("VERICACHE_RDMA_GID_INDEX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let a0 = ArenaId(0);

    // -------------------------------------------------------------------------
    // Part A: GPU FetchSource::Remote via Host-RDMA + H2D GPU staging
    //         (`gpu.rdma_capable = false`, `dram.rdma_capable = true`).
    // -------------------------------------------------------------------------
    {
        let make_staged_cfg = |gpu_dev: u32| {
            CacheConfig::multi_arena(
                0,
                vec![ArenaConfig {
                    id: a0,
                    name: "gpu_staged_remote".to_owned(),
                    block_size: 4096,
                    reserved_prefix_blocks: 0,
                    gpu: Some(GpuTierConfig {
                        num_blocks: 4,
                        backing: GpuBacking::Owned,
                        rdma_capable: false,
                    }),
                    dram: Some(DramTierConfig {
                        num_blocks: 4,
                        backing: HostBacking::Owned { alignment: 4096 },
                        pinning: HostPinning::CudaRegister,
                        rdma_capable: true,
                    }),
                    nvme: None,
                }],
            )
            .with_gpu_device(GpuDeviceConfig {
                device_id: gpu_dev,
                internal_event_ring: 32,
            })
            .with_rdma_hub(RdmaHubConfig {
                device_name: dev_name.clone(),
                gid_index,
                windows_per_peer: 4,
                cq_depth: 64,
                qp_depth: 32,
            })
        };

        let donor_core =
            VeriCache::open(make_staged_cfg(0)).expect("open donor staged GPU+RDMA cache");
        let recv_core =
            VeriCache::open(make_staged_cfg(0)).expect("open recv staged GPU+RDMA cache");
        let (mut donor, mut recv) = connect_rdma_pair(donor_core, recv_core);

        let payload = (0..4096usize)
            .map(|i| ((i * 19 + 11) & 0xFF) as u8)
            .collect::<Vec<_>>();
        let p = donor
            .put_host(a0, key(81), &payload)
            .expect("donor put_host");
        drop(p);
        donor.poll().expect("donor poll");

        // Also place a copy in donor's non-RDMA GPU tier so donor holds BOTH GPU and DRAM;
        // ManagedCache must skip non-RDMA GPU and grant from RDMA-capable DRAM.
        let copy_gpu = donor
            .core_mut()
            .copy_to_tier_async(
                a0,
                key(81),
                TierKind::Dram,
                TierKind::Gpu,
                &TransferOpts::new(),
            )
            .expect("donor copy Dram->Gpu");
        let deadline = Instant::now() + Duration::from_secs(10);
        while copy_gpu.block.state() == BlockState::Sealing {
            assert!(Instant::now() < deadline, "donor Dram->Gpu timed out");
            donor.poll().expect("donor poll");
            std::thread::yield_now();
        }
        drop(copy_gpu);
        donor.poll().expect("donor poll");

        let gpu_dst = recv
            .core_mut()
            .alloc_mut(a0, TierKind::Gpu)
            .expect("alloc recv gpu MutBlock");
        let inflight = recv
            .core_mut()
            .fetch_into_async(
                FetchSource::Remote {
                    peer: PeerId(10),
                    arena: a0,
                    key: key(81),
                },
                gpu_dst,
                &TransferOpts::new(),
            )
            .expect("fetch_into_async Remote -> Gpu (host-staged)");

        let deadline = Instant::now() + Duration::from_secs(10);
        while inflight.readiness() != Readiness::Ready {
            assert!(
                Instant::now() < deadline,
                "GPU host-staged FetchSource::Remote timed out"
            );
            assert_ne!(
                inflight.readiness(),
                Readiness::Failed,
                "GPU host-staged FetchSource::Remote failed"
            );
            donor.poll().expect("donor poll");
            recv.poll().expect("recv poll");
            std::thread::yield_now();
        }

        let gpu_mut = recv
            .core_mut()
            .finish_mut(inflight)
            .expect("finish_mut gpu (host-staged)");
        let got = read_gpu_mut_bytes(recv.core_mut(), a0, &gpu_mut);
        assert_eq!(got, payload);
        recv.core_mut()
            .free_mut(gpu_mut, FreeFence::None)
            .expect("free gpu_mut");
        donor.poll().expect("donor poll final");
        recv.poll().expect("recv poll final");
        recv.shutdown().expect("recv shutdown");
        donor.shutdown().expect("donor shutdown");
    }

    // -------------------------------------------------------------------------
    // Part B: GPU FetchSource::Remote + cached pull_from_peer_async over GPUDirect RDMA
    //         (`gpu.rdma_capable = true`, donor GPU 0 -> receiver GPU 1 when 2 GPUs visible).
    // -------------------------------------------------------------------------
    {
        let recv_gpu_dev = if transfer::cuda::device_count().unwrap_or(1) >= 2 {
            1
        } else {
            0
        };
        let make_gdr_cfg = |gpu_dev: u32| {
            CacheConfig::multi_arena(
                0,
                vec![ArenaConfig {
                    id: a0,
                    name: "gpu_gdr_remote".to_owned(),
                    block_size: 4096,
                    reserved_prefix_blocks: 0,
                    gpu: Some(GpuTierConfig {
                        num_blocks: 4,
                        backing: GpuBacking::Owned,
                        rdma_capable: true,
                    }),
                    dram: Some(DramTierConfig {
                        num_blocks: 4,
                        backing: HostBacking::Owned { alignment: 4096 },
                        pinning: HostPinning::CudaRegister,
                        rdma_capable: false,
                    }),
                    nvme: None,
                }],
            )
            .with_gpu_device(GpuDeviceConfig {
                device_id: gpu_dev,
                internal_event_ring: 32,
            })
            .with_rdma_hub(RdmaHubConfig {
                device_name: dev_name.clone(),
                gid_index,
                windows_per_peer: 4,
                cq_depth: 64,
                qp_depth: 32,
            })
        };

        let donor_core = VeriCache::open(make_gdr_cfg(0)).expect("open donor GDR cache");
        let recv_core = VeriCache::open(make_gdr_cfg(recv_gpu_dev)).expect("open recv GDR cache");
        let (mut donor, mut recv) = connect_rdma_pair(donor_core, recv_core);

        let payload = (0..4096usize)
            .map(|i| ((i * 37 + 5) & 0xFF) as u8)
            .collect::<Vec<_>>();
        let p = donor
            .put_host(a0, key(82), &payload)
            .expect("donor put_host");
        drop(p);
        donor.poll().expect("donor poll");

        // Promote to Donor GPU 0 and evict DRAM so donor serves strictly from GPU VRAM via GDR.
        let copy_gpu = donor
            .core_mut()
            .copy_to_tier_async(
                a0,
                key(82),
                TierKind::Dram,
                TierKind::Gpu,
                &TransferOpts::new(),
            )
            .expect("donor copy Dram->Gpu");
        let deadline = Instant::now() + Duration::from_secs(10);
        while copy_gpu.block.state() == BlockState::Sealing {
            assert!(
                Instant::now() < deadline,
                "donor GDR prep Dram->Gpu timed out"
            );
            donor.poll().expect("donor poll");
            std::thread::yield_now();
        }
        drop(copy_gpu);
        donor.poll().expect("donor poll");
        donor
            .core_mut()
            .evict(a0, key(82), TierKind::Dram, EvictMode::IfUnpinned)
            .expect("evict donor dram");
        donor.poll().expect("donor poll");
        assert!(
            donor
                .core()
                .locate(a0, key(82))
                .has_published_on(TierKind::Gpu)
        );
        assert!(!donor.core().locate(a0, key(82)).has_live_on(TierKind::Dram));

        // 1. Cached GPU GDR pull (`pull_from_peer_async(..., TierKind::Gpu)`).
        let ph = recv
            .core_mut()
            .pull_from_peer_async(PeerId(10), a0, key(82), TierKind::Gpu, &TransferOpts::new())
            .expect("issue cached GDR pull");
        let deadline = Instant::now() + Duration::from_secs(10);
        let gpu_ref = loop {
            assert!(Instant::now() < deadline, "cached GDR pull timed out");
            donor.poll().expect("donor poll");
            recv.poll().expect("recv poll");
            match recv.core_mut().poll_pull(ph) {
                PullPoll::Pending => std::thread::yield_now(),
                PullPoll::Hit(bref) => break bref,
                other => panic!("unexpected cached GDR pull outcome: {other:?}"),
            }
        };
        let dram_check = recv
            .core_mut()
            .alloc_mut(a0, TierKind::Dram)
            .expect("alloc dram check");
        let d2h = recv
            .core_mut()
            .fetch_into_async(
                FetchSource::Local {
                    arena: a0,
                    key: key(82),
                    tier: TierKind::Gpu,
                },
                dram_check,
                &TransferOpts::new(),
            )
            .expect("D2H cached GDR block");
        poll_until(recv.core_mut(), |_| d2h.readiness() == Readiness::Ready);
        let dram_mut = recv.core_mut().finish_mut(d2h).expect("finish_mut dram");
        let mut got1 = vec![0u8; 4096];
        recv.core_mut()
            .read_mut_host(&dram_mut, &mut got1)
            .expect("read_mut_host");
        assert_eq!(got1, payload);
        recv.core_mut()
            .free_mut(dram_mut, FreeFence::None)
            .expect("free dram_mut");
        drop(gpu_ref);
        recv.poll().expect("recv poll");
        recv.core_mut()
            .evict(a0, key(82), TierKind::Gpu, EvictMode::IfUnpinned)
            .expect("evict cached gpu");
        recv.poll().expect("recv poll");

        // 2. Transient GPU GDR pull (`FetchSource::Remote` into GPU `MutBlock`, zero GPU catalog leak).
        let gpu_dst = recv
            .core_mut()
            .alloc_mut(a0, TierKind::Gpu)
            .expect("alloc recv gpu MutBlock");
        let inflight = recv
            .core_mut()
            .fetch_into_async(
                FetchSource::Remote {
                    peer: PeerId(10),
                    arena: a0,
                    key: key(82),
                },
                gpu_dst,
                &TransferOpts::new(),
            )
            .expect("fetch_into_async Remote -> Gpu (GDR)");

        let deadline = Instant::now() + Duration::from_secs(10);
        while inflight.readiness() != Readiness::Ready {
            assert!(
                Instant::now() < deadline,
                "GPU GDR FetchSource::Remote timed out"
            );
            assert_ne!(
                inflight.readiness(),
                Readiness::Failed,
                "GPU GDR FetchSource::Remote failed"
            );
            donor.poll().expect("donor poll");
            recv.poll().expect("recv poll");
            std::thread::yield_now();
        }
        assert!(
            !recv.core().locate(a0, key(82)).has_live_on(TierKind::Gpu),
            "transient GDR fetch must not pollute receiver GPU catalog"
        );

        let gpu_mut = recv
            .core_mut()
            .finish_mut(inflight)
            .expect("finish_mut gpu (GDR)");
        let got2 = read_gpu_mut_bytes(recv.core_mut(), a0, &gpu_mut);
        assert_eq!(got2, payload);
        recv.core_mut()
            .free_mut(gpu_mut, FreeFence::None)
            .expect("free gpu_mut");
        donor.poll().expect("donor poll final");
        recv.poll().expect("recv poll final");
        recv.shutdown().expect("recv shutdown");
        donor.shutdown().expect("donor shutdown");
    }
}

#[test]
fn gpu_freeze_async_pinned_block_protected_from_lru_demotion_and_eviction() {
    let a0 = ArenaId(0);
    let cfg = CacheConfig::multi_arena(
        0,
        vec![ArenaConfig {
            id: a0,
            name: "gpu_pin_order".to_owned(),
            block_size: 4096,
            reserved_prefix_blocks: 0,
            gpu: Some(GpuTierConfig {
                num_blocks: 2,
                backing: GpuBacking::Owned,
                rdma_capable: false,
            }),
            dram: Some(DramTierConfig {
                num_blocks: 2,
                backing: HostBacking::Owned { alignment: 4096 },
                pinning: HostPinning::CudaRegister,
                rdma_capable: false,
            }),
            nvme: None,
        }],
    )
    .with_gpu_device(GpuDeviceConfig {
        device_id: 0,
        internal_event_ring: 16,
    });

    let core = VeriCache::open(cfg).expect("open GPU cache");
    let mut managed = ManagedCache::new(
        core,
        LruEviction::new(),
        CascadeTiering::cascading(),
        ProbeAllPeers,
        DefaultInboundPolicy::default(),
    );

    // Freeze key(91) and key(92) asynchronously on GPU; keep key(91) PINNED across poll()
    // while releasing key(92).
    let g1 = managed
        .core_mut()
        .alloc_mut(a0, TierKind::Gpu)
        .expect("alloc g1");
    let g2 = managed
        .core_mut()
        .alloc_mut(a0, TierKind::Gpu)
        .expect("alloc g2");
    let f1 = managed
        .core_mut()
        .freeze_sync(g1, key(91), SealMode::InsertIfAbsent)
        .expect("freeze g1");
    let f2 = managed
        .core_mut()
        .freeze_sync(g2, key(92), SealMode::InsertIfAbsent)
        .expect("freeze g2");
    drop(f2);
    managed.poll().expect("poll publish");

    // Request 2 GPU blocks: key(92) is unpinned and may demote, whereas key(91) is PINNED
    // and MUST NEVER be selected by LruEviction or needlessly demoted to DRAM!
    let deadline = Instant::now() + Duration::from_secs(10);
    while managed
        .core()
        .tier_stats(a0, TierKind::Gpu)
        .expect("gpu stats")
        .free_blocks
        < 1
    {
        assert!(Instant::now() < deadline, "timed out demoting unpinned g2");
        let _ = managed.ensure_capacity(a0, TierKind::Gpu, 2);
        managed.poll().expect("poll");
        std::thread::yield_now();
    }
    // Call ensure_capacity(Gpu, 2) once more while only pinned key(91) remains on GPU.
    let err = managed
        .ensure_capacity(a0, TierKind::Gpu, 2)
        .expect_err("pinned key(91) cannot be evicted");
    assert!(err.is_tier_full());
    managed.poll().expect("poll settle");
    assert!(
        !managed
            .core()
            .locate(a0, key(91))
            .has_live_on(TierKind::Dram),
        "pinned GPU freeze_async block must NOT be selected by LruEviction for DRAM demotion"
    );
    assert!(
        managed
            .core()
            .locate(a0, key(91))
            .has_published_on(TierKind::Gpu)
    );
    assert!(
        managed
            .core()
            .locate(a0, key(92))
            .has_published_on(TierKind::Dram)
    );
    drop(f1);
    managed.poll().expect("poll cleanup");
    managed.shutdown().expect("shutdown");
}

#[test]
fn rdma_dynamic_add_arena_after_add_peer_and_non_rdma_pull_and_preexisting_preserved() {
    std::thread::Builder::new()
        .name("rdma-dynamic-arena-test".to_owned())
        .stack_size(16 * 1024 * 1024)
        .spawn(run_rdma_dynamic_add_arena_test)
        .expect("spawn rdma dynamic arena test")
        .join()
        .expect("rdma dynamic arena test panicked");
}

fn run_rdma_dynamic_add_arena_test() {
    let dev_name = std::env::var("VERICACHE_RDMA_DEVICE").ok();
    let gid_index: u8 = std::env::var("VERICACHE_RDMA_GID_INDEX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let a0 = ArenaId(0);
    let a1 = ArenaId(1);
    let recv_gpu_dev = if transfer::cuda::device_count().unwrap_or(1) >= 2 {
        1
    } else {
        0
    };

    // Start with Arena 0 having `gpu.rdma_capable = false` and `dram.rdma_capable = true`,
    // connect peers BEFORE adding Arena 1!
    let make_base_cfg = |gpu_dev: u32| {
        CacheConfig::multi_arena(
            0,
            vec![ArenaConfig {
                id: a0,
                name: "base_a0".to_owned(),
                block_size: 4096,
                reserved_prefix_blocks: 0,
                gpu: Some(GpuTierConfig {
                    num_blocks: 4,
                    backing: GpuBacking::Owned,
                    rdma_capable: false,
                }),
                dram: Some(DramTierConfig {
                    num_blocks: 4,
                    backing: HostBacking::Owned { alignment: 4096 },
                    pinning: HostPinning::CudaRegister,
                    rdma_capable: true,
                }),
                nvme: None,
            }],
        )
        .with_gpu_device(GpuDeviceConfig {
            device_id: gpu_dev,
            internal_event_ring: 32,
        })
        .with_rdma_hub(RdmaHubConfig {
            device_name: dev_name.clone(),
            gid_index,
            windows_per_peer: 2,
            cq_depth: 64,
            qp_depth: 32,
        })
    };

    let donor_core = VeriCache::open(make_base_cfg(0)).expect("open donor base");
    let recv_core = VeriCache::open(make_base_cfg(recv_gpu_dev)).expect("open recv base");
    let (mut donor, mut recv) = connect_rdma_pair(donor_core, recv_core);

    // 1. Calling `pull_from_peer_async(..., TierKind::Gpu)` on non-RDMA-capable Arena 0 GPU
    //    must fail upfront with `Unsupported` without touching donor's 2 MWs!
    let budget_before = donor
        .core()
        .peer_bind_budget(PeerId(11))
        .expect("donor bind budget");
    for _ in 0..4 {
        let err = recv
            .core_mut()
            .pull_from_peer_async(PeerId(10), a0, key(1), TierKind::Gpu, &TransferOpts::new())
            .expect_err("non-RDMA GPU pull must fail upfront");
        assert!(matches!(err, vericache::CacheError::Unsupported { .. }));
    }
    donor.poll().expect("donor poll");
    recv.poll().expect("recv poll");
    assert_eq!(
        donor
            .core()
            .peer_bind_budget(PeerId(11))
            .expect("donor bind budget after"),
        budget_before,
        "rejected non-RDMA GPU pulls must never leak donor MWs"
    );

    // 2. Transient FetchSource::Remote into DRAM MutBlock when receiver ALREADY caches key(95)
    //    in DRAM must NOT wipe out receiver's pre-existing DRAM catalog entry!
    let donor_p95 = vec![0xA5u8; 4096];
    let recv_p95 = vec![0x5Au8; 4096];
    let d95 = donor
        .put_host(a0, key(95), &donor_p95)
        .expect("donor put k95");
    drop(d95);
    donor.poll().expect("donor poll");
    let r95 = recv.put_host(a0, key(95), &recv_p95).expect("recv put k95");
    drop(r95);
    recv.poll().expect("recv poll");

    let dst_mut = recv
        .core_mut()
        .alloc_mut(a0, TierKind::Dram)
        .expect("alloc dram mut");
    let inflight = recv
        .core_mut()
        .fetch_into_async(
            FetchSource::Remote {
                peer: PeerId(10),
                arena: a0,
                key: key(95),
            },
            dst_mut,
            &TransferOpts::new(),
        )
        .expect("transient remote pull with preexisting local key");
    let deadline = Instant::now() + Duration::from_secs(10);
    while inflight.readiness() != Readiness::Ready {
        assert!(Instant::now() < deadline, "transient pull timed out");
        assert_ne!(inflight.readiness(), Readiness::Failed);
        donor.poll().expect("donor poll");
        recv.poll().expect("recv poll");
        std::thread::yield_now();
    }
    let finished = recv.core_mut().finish_mut(inflight).expect("finish_mut");
    let mut got = vec![0u8; 4096];
    recv.core_mut()
        .read_mut_host(&finished, &mut got)
        .expect("read_mut_host");
    assert_eq!(got, donor_p95);
    recv.core_mut()
        .free_mut(finished, FreeFence::None)
        .expect("free_mut");
    recv.poll().expect("recv poll");
    assert!(
        recv.core()
            .locate(a0, key(95))
            .has_published_on(TierKind::Dram),
        "transient remote pull must not destroy pre-existing local catalog entry for same key"
    );

    // 3. Dynamically add Arena 1 (with GPU GDR + Host RDMA) AFTER `add_peer` on BOTH peers!
    assert!(!donor.core().peers()[0].supports_gdr);
    assert!(!recv.core().peers()[0].supports_gdr);
    let make_a1 = || ArenaConfig {
        id: a1,
        name: "dynamic_gdr_a1".to_owned(),
        block_size: 4096,
        reserved_prefix_blocks: 0,
        gpu: Some(GpuTierConfig {
            num_blocks: 4,
            backing: GpuBacking::Owned,
            rdma_capable: true,
        }),
        dram: Some(DramTierConfig {
            num_blocks: 4,
            backing: HostBacking::Owned { alignment: 4096 },
            pinning: HostPinning::CudaRegister,
            rdma_capable: true,
        }),
        nvme: None,
    };
    donor
        .core_mut()
        .add_arena(make_a1())
        .expect("donor dynamic add_arena a1");
    recv.core_mut()
        .add_arena(make_a1())
        .expect("recv dynamic add_arena a1");
    assert!(donor.core().peers()[0].supports_gdr);
    assert!(recv.core().peers()[0].supports_gdr);

    // Populate Arena 1 GPU on donor (evict DRAM so donor MUST serve via GDR on dynamically added Arena 1).
    let payload_a1: Vec<u8> = (0..4096usize)
        .map(|i| ((i * 53 + 11) & 0xFF) as u8)
        .collect();
    let p_a1 = donor
        .put_host(a1, key(96), &payload_a1)
        .expect("donor put a1");
    drop(p_a1);
    donor.poll().expect("donor poll");
    let c_a1 = donor
        .core_mut()
        .copy_to_tier_async(
            a1,
            key(96),
            TierKind::Dram,
            TierKind::Gpu,
            &TransferOpts::new(),
        )
        .expect("donor copy a1 Dram->Gpu");
    let deadline = Instant::now() + Duration::from_secs(10);
    while c_a1.block.state() == BlockState::Sealing {
        assert!(Instant::now() < deadline, "donor a1 Dram->Gpu timed out");
        donor.poll().expect("donor poll");
        std::thread::yield_now();
    }
    drop(c_a1);
    donor.poll().expect("donor poll");
    donor
        .core_mut()
        .evict(a1, key(96), TierKind::Dram, EvictMode::IfUnpinned)
        .expect("evict donor a1 dram");
    donor.poll().expect("donor poll");

    // Pull Arena 1 GPU block from donor -> receiver via 2-GPU GDR over the EXISTING peer connection!
    let ph = recv
        .core_mut()
        .pull_from_peer_async(PeerId(10), a1, key(96), TierKind::Gpu, &TransferOpts::new())
        .expect("pull dynamically added Arena 1 GPU via GDR");
    let deadline = Instant::now() + Duration::from_secs(10);
    let gpu_ref = loop {
        assert!(
            Instant::now() < deadline,
            "dynamic add_arena GDR pull timed out"
        );
        donor.poll().expect("donor poll");
        recv.poll().expect("recv poll");
        match recv.core_mut().poll_pull(ph) {
            PullPoll::Pending => std::thread::yield_now(),
            PullPoll::Hit(bref) => break bref,
            other => panic!("unexpected dynamic add_arena GDR pull outcome: {other:?}"),
        }
    };
    let check_dram = recv
        .core_mut()
        .alloc_mut(a1, TierKind::Dram)
        .expect("alloc check dram");
    let d2h = recv
        .core_mut()
        .fetch_into_async(
            FetchSource::LocalRef(&gpu_ref),
            check_dram,
            &TransferOpts::new(),
        )
        .expect("D2H dynamic a1 block");
    poll_until(recv.core_mut(), |_| d2h.readiness() == Readiness::Ready);
    let check_mut = recv.core_mut().finish_mut(d2h).expect("finish_mut");
    let mut got_a1 = vec![0u8; 4096];
    recv.core_mut()
        .read_mut_host(&check_mut, &mut got_a1)
        .expect("read_mut_host");
    assert_eq!(got_a1, payload_a1);
    recv.core_mut()
        .free_mut(check_mut, FreeFence::None)
        .expect("free_mut");
    drop(gpu_ref);
    recv.poll().expect("recv poll");

    // 4. Verify `FetchSource::Remote` -> GPU `MutBlock` honors `TransferOpts::on_stream`
    //    (rejects unregistered StreamId upfront; executes on a caller-registered CUDA stream
    //    while preserving pre-existing cached GPU replica of `key(96)`!).
    let bad_stream_mut = recv
        .core_mut()
        .alloc_mut(a1, TierKind::Gpu)
        .expect("alloc gpu mut");
    let (bad_err, recovered_mut) = recv
        .core_mut()
        .fetch_into_async(
            FetchSource::Remote {
                peer: PeerId(10),
                arena: a1,
                key: key(96),
            },
            bad_stream_mut,
            &TransferOpts::on_stream(vericache::StreamId(9999)),
        )
        .expect_err("unregistered StreamId must fail upfront on Remote -> GPU fetch");
    assert!(matches!(
        bad_err,
        vericache::CacheError::InvalidArgument { .. }
    ));

    let custom_cuda_stream =
        transfer::cuda::CudaStream::new(recv_gpu_dev, vstd::prelude::Tracked::assume_new())
            .expect("create custom CUDA stream");
    let custom_sid = recv
        .core_mut()
        .register_stream(
            vericache::ExternalStream::new(custom_cuda_stream.raw_handle()).expect("non-null"),
        )
        .expect("register custom CUDA stream");
    let inflight_stream = recv
        .core_mut()
        .fetch_into_async(
            FetchSource::Remote {
                peer: PeerId(10),
                arena: a1,
                key: key(96),
            },
            recovered_mut,
            &TransferOpts::on_stream(custom_sid),
        )
        .expect("Remote -> GPU on custom registered CUDA stream");
    let deadline = Instant::now() + Duration::from_secs(10);
    while inflight_stream.readiness() != Readiness::Ready {
        assert!(
            Instant::now() < deadline,
            "custom-stream Remote -> GPU timed out"
        );
        assert_ne!(inflight_stream.readiness(), Readiness::Failed);
        donor.poll().expect("donor poll");
        recv.poll().expect("recv poll");
        std::thread::yield_now();
    }
    let finished_gpu = recv
        .core_mut()
        .finish_mut(inflight_stream)
        .expect("finish_mut custom-stream gpu");
    assert_eq!(
        read_gpu_mut_bytes(recv.core_mut(), a1, &finished_gpu),
        payload_a1
    );
    recv.core_mut()
        .free_mut(finished_gpu, FreeFence::None)
        .expect("free_mut gpu");
    assert!(
        recv.core()
            .locate(a1, key(96))
            .has_published_on(TierKind::Gpu),
        "transient Remote -> GPU fetch must preserve pre-existing cached GPU entry for key(96)"
    );
    donor.poll().expect("donor final poll");
    recv.poll().expect("recv final poll");
    recv.shutdown().expect("recv shutdown");
    donor.shutdown().expect("donor shutdown");
    custom_cuda_stream
        .destroy()
        .expect("destroy custom CUDA stream");
}
