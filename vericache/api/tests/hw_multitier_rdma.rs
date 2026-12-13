#![forbid(unsafe_code)]
//! Real-hardware end-to-end verification of the 4-tier verified VeriCache stack on:
//! 1. Local GPU VRAM <-> Host Pinned DRAM <-> Local NVMe (`O_DIRECT` + `io_uring`) cascade,
//!    2-hop non-blocking `StageDag` (`Nvme -> Dram -> Gpu`) with automatic transient DRAM unlink
//!    under `dram_blocks == 1`, and Host/NVMe `ReadOnlySlab` row gather;
//! 2. Dual-HCA / 2-GPU real `mlx5` RoCE v2 (`GID[3]`) cross-node RDMA via 2-sided RC QP
//!    handshake (`add_peer` + `connect_peer`), Type-2B Memory Window binding (`grant_remote_read`)
//!    for both full-frame and `SubRange` sub-plane slices, automatic TCP `GrantCapFrame` delivery,
//!    async `IBV_WR_RDMA_READ` (`pull_slice_from_peer_async`), GPU promotion on receiver, and
//!    unilateral IBTA fenced `LOCAL_INV` revocation (`revoke_remote_grant`).

use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use vericache::{
    ArenaConfig, ArenaId, BlockRef, BlockState, CacheConfig, DramTierConfig, EvictMode, GpuBacking,
    GpuDeviceConfig, GpuTierConfig, HostBacking, HostPinning, NvmeBacking, NvmeHubConfig,
    NvmeTierConfig, ObjectKey, PeerEndpoint, PeerId, PolicyConfig, RdmaHubConfig, RoSlabBacking,
    RoSlabConfig, SealMode, StageStatus, SubRange, TcpChannel, TenantId, TierKind, TransferOpts,
    VeriCache,
};

const ARENA: ArenaId = ArenaId(0);
const FRAME_BYTES: usize = 64 * 1024;
const HW_TIMEOUT: Duration = Duration::from_secs(30);

fn make_key(tag: u64) -> ObjectKey {
    let mut b = [0u8; 32];
    b[..8].copy_from_slice(&tag.to_le_bytes());
    b[8..16].copy_from_slice(&tag.wrapping_mul(0x9E37_79B9_7F4A_7C15).to_le_bytes());
    b[16..24].copy_from_slice(&(!tag).to_le_bytes());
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

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = PathBuf::from("/workspace/target").join(format!(
        "{prefix}_{}_{}",
        std::process::id(),
        nanos
    ));
    fs::create_dir_all(&dir).expect("create temp nvme dir under /workspace/target");
    dir
}

fn wait_published(cache: &mut VeriCache, block: &BlockRef, label: &str) {
    let deadline = Instant::now() + HW_TIMEOUT;
    while !block.is_published() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {label} to reach Published (state={:?})",
            block.state()
        );
        assert_ne!(
            block.state(),
            BlockState::Empty,
            "{label} transitioned unexpectedly to Empty"
        );
        let rep = cache.poll().expect("cache.poll() during wait_published");
        assert_eq!(rep.blocks_failed, 0, "{label} reported failed block seal");
        std::thread::sleep(Duration::from_micros(200));
    }
}

fn wait_for_nvme_only(cache: &mut VeriCache, arena: ArenaId, key: ObjectKey, label: &str) {
    let deadline = Instant::now() + HW_TIMEOUT;
    loop {
        let p = cache.locate(arena, key);
        if p.has_published_on(TierKind::Nvme)
            && !p.has_live_on(TierKind::Gpu)
            && !p.has_live_on(TierKind::Dram)
        {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {label} to cascade to NVMe-only (presence={p:?})"
        );
        let _ = cache.poll().expect("cache.poll() during cascade");
        let _ = cache.ensure_capacity(arena, TierKind::Gpu, 4);
        let _ = cache.ensure_capacity(arena, TierKind::Dram, 1);
        std::thread::sleep(Duration::from_micros(200));
    }
}

fn loopback_tcp_pair() -> (TcpChannel, TcpChannel) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback TcpListener");
    let addr = listener.local_addr().expect("local_addr");
    let client = TcpStream::connect(addr).expect("connect loopback TcpStream");
    let (server, _) = listener.accept().expect("accept loopback TcpStream");
    (
        TcpChannel::new(client).expect("TcpChannel::new(client)"),
        TcpChannel::new(server).expect("TcpChannel::new(server)"),
    )
}

#[test]
#[ignore = "requires real H20 GPU, NVMe O_DIRECT, and dual-HCA mlx5 RoCE v2"]
fn hw_four_tier_gpu_dram_nvme_and_ro_slab() {
    let nvme_dir = unique_temp_dir("hw_vericache_4tier");
    let ro_nvme_path = nvme_dir.join("ro_slab_4k.bin");

    // Create a 16-row x 4096-byte O_DIRECT-aligned NVMe ReadOnlySlab file.
    const RO_ROWS: usize = 16;
    const RO_ROW_BYTES: usize = 4096;
    let ro_table = fill_pattern(0xBEEF_0042, RO_ROWS * RO_ROW_BYTES);
    {
        let mut f = File::create(&ro_nvme_path).expect("create ro_slab file");
        f.write_all(&ro_table).expect("write ro_slab file");
        f.sync_all().expect("sync ro_slab file");
    }

    // Configure GPU (4 blocks), Host Pinned DRAM (strictly 1 block!), and Local NVMe O_DIRECT (4 blocks).
    let cfg = CacheConfig::multi_arena(
        10,
        vec![ArenaConfig {
            id: ARENA,
            name: "paged".to_owned(),
            block_size: FRAME_BYTES,
            reserved_prefix_blocks: 0,
            gpu: Some(GpuTierConfig {
                num_blocks: 4,
                backing: GpuBacking::Owned,
                rdma_capable: false,
            }),
            dram: Some(DramTierConfig {
                num_blocks: 1,
                backing: HostBacking::Owned { alignment: 4096 },
                pinning: HostPinning::CudaRegister,
                rdma_capable: false,
            }),
            nvme: Some(NvmeTierConfig {
                num_blocks: 4,
                backing: NvmeBacking::TempDir(nvme_dir.clone()),
            }),
        }],
    )
    .with_gpu_device(GpuDeviceConfig {
        device_id: 0,
        internal_event_ring: 64,
    })
    .with_nvme_hub(NvmeHubConfig { queue_depth: 32 })
    .with_policy(PolicyConfig {
        demote_gpu_to_dram: true,
        demote_dram_to_nvme: true,
    });

    let mut cache = VeriCache::open(cfg).expect("open 4-tier hardware VeriCache");

    // 1. Write K1 on Host Pinned DRAM, copy H2D onto real H20 GPU, and verify CUDA event seal.
    let k1 = make_key(1001);
    let payload_1 = fill_pattern(0x1111_2222, FRAME_BYTES);
    {
        let m = cache.alloc_mut(ARENA, TierKind::Dram).expect("alloc DRAM");
        cache.write_mut_host(&m, 0, &payload_1).expect("write DRAM");
        let dram_out = cache
            .freeze_sync(m, k1, SealMode::InsertIfAbsent)
            .expect("freeze DRAM K1");
        assert!(dram_out.block.is_published());

        let gpu_out = cache
            .copy_to_tier_async(
                ARENA,
                k1,
                TierKind::Dram,
                TierKind::Gpu,
                &TransferOpts::new(),
            )
            .expect("copy DRAM -> GPU K1");
        wait_published(&mut cache, &gpu_out.block, "K1 DRAM->GPU");

        // Pin protection check: while `gpu_out.block` is alive, `EvictMode::IfUnpinned` must fail.
        assert!(
            cache
                .evict(ARENA, k1, TierKind::Gpu, EvictMode::IfUnpinned)
                .is_err(),
            "pinned GPU block must reject EvictMode::IfUnpinned"
        );
        drop(gpu_out.block);
        drop(dram_out.block);
        let _ = cache.poll().expect("poll after unpinning K1");
    }

    // 2. Cascade K1 from GPU -> DRAM -> NVMe (O_DIRECT io_uring) and assert NVMe-only residency.
    //    Evict K1 from DRAM after cascading DRAM -> NVMe, then cascade GPU -> DRAM -> NVMe.
    let nvme_copy = cache
        .copy_to_tier_async(
            ARENA,
            k1,
            TierKind::Dram,
            TierKind::Nvme,
            &TransferOpts::new(),
        )
        .expect("copy DRAM -> NVMe K1");
    wait_published(&mut cache, &nvme_copy.block, "K1 DRAM->NVMe");
    drop(nvme_copy.block);
    let _ = cache.poll().expect("poll after K1 NVMe publish");

    cache
        .evict(ARENA, k1, TierKind::Gpu, EvictMode::IfUnpinned)
        .expect("evict K1 from GPU");
    cache
        .evict(ARENA, k1, TierKind::Dram, EvictMode::IfUnpinned)
        .expect("evict K1 from DRAM");
    let _ = cache.reclaim(ARENA, TierKind::Gpu, 16);
    let _ = cache.reclaim(ARENA, TierKind::Dram, 16);
    wait_for_nvme_only(&mut cache, ARENA, k1, "K1");
    assert_eq!(
        cache.tier_stats(ARENA, TierKind::Dram).unwrap().free_blocks,
        1,
        "DRAM (1 block) must be 100% free before 2-hop StageDag"
    );

    // 3. Non-blocking 2-hop StageDag promotion: NVMe -> transient DRAM(1 block!) -> GPU,
    //    verifying automatic transient DRAM unlink so DRAM returns to 1 free block!
    let stage = cache.stage_to_tier_async(ARENA, k1, TierKind::Gpu, &TransferOpts::new());
    let deadline = Instant::now() + HW_TIMEOUT;
    let gpu_promoted = loop {
        let _ = cache.poll().expect("poll during 2-hop StageDag");
        match cache.poll_stage(stage) {
            StageStatus::Pending => {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for 2-hop NVMe->DRAM->GPU StageDag"
                );
                std::thread::sleep(Duration::from_micros(200));
            }
            StageStatus::Ready { block, origin_tier } => {
                assert_eq!(origin_tier, TierKind::Nvme);
                break block;
            }
            StageStatus::Failed(err) => panic!("2-hop StageDag failed: {err:?}"),
        }
    };
    wait_published(&mut cache, &gpu_promoted, "K1 2-hop GPU");
    let _ = cache.poll().expect("poll after 2-hop ready");
    let _ = cache.reclaim(ARENA, TierKind::Dram, 16);

    // Verify transient DRAM copy was automatically unlinked and DRAM(1) is free again!
    let p_after = cache.locate(ARENA, k1);
    assert!(p_after.has_published_on(TierKind::Gpu));
    assert!(
        !p_after.has_live_on(TierKind::Dram),
        "transient 2-hop DRAM copy must be auto-unlinked (presence={p_after:?})"
    );
    assert_eq!(
        cache.tier_stats(ARENA, TierKind::Dram).unwrap().free_blocks,
        1,
        "transient 1-block DRAM must be reclaimed immediately after GPU hop completes"
    );

    // Read K1 back from GPU -> DRAM (using the freshly reclaimed sole DRAM block!) and check bytes.
    let d2h = cache
        .copy_to_tier_async(
            ARENA,
            k1,
            TierKind::Gpu,
            TierKind::Dram,
            &TransferOpts::new(),
        )
        .expect("copy GPU -> DRAM K1 readback");
    wait_published(&mut cache, &d2h.block, "K1 GPU->DRAM readback");
    let mut readback = vec![0u8; FRAME_BYTES];
    cache
        .read_host(&d2h.block, 0, &mut readback)
        .expect("read DRAM readback");
    assert_eq!(
        readback, payload_1,
        "2-hop NVMe->DRAM->GPU->DRAM payload must be 100% byte-exact"
    );
    drop(d2h.block);
    drop(gpu_promoted);
    let _ = cache.poll().expect("poll after readback drop");
    cache
        .evict(ARENA, k1, TierKind::Dram, EvictMode::IfUnpinned)
        .expect("evict readback DRAM");
    let _ = cache.reclaim(ARENA, TierKind::Dram, 16);

    // 4. ReadOnlySlab row gather from BOTH Host DRAM and real NVMe O_DIRECT io_uring.
    let host_slab = cache
        .register_ro_slab(RoSlabConfig {
            num_rows: RO_ROWS as u64,
            row_bytes: RO_ROW_BYTES as u64,
            backing: RoSlabBacking::HostOwned(ro_table.clone()),
        })
        .expect("register Host ReadOnlySlab");
    let nvme_slab = cache
        .register_ro_slab(RoSlabConfig {
            num_rows: RO_ROWS as u64,
            row_bytes: RO_ROW_BYTES as u64,
            backing: RoSlabBacking::NvmePath {
                path: ro_nvme_path.clone(),
                base_offset: 0,
            },
        })
        .expect("register NVMe O_DIRECT ReadOnlySlab");

    let row_ids = [13u32, 0, 7, 15];
    let dst_host = cache
        .alloc_mut(ARENA, TierKind::Dram)
        .expect("alloc DRAM for ro_slab gather");

    // Host synchronous gather
    let sync_gid = cache
        .gather_ro_rows_to_host(host_slab, &row_ids, &dst_host)
        .expect("gather Host ReadOnlySlab");
    assert!(sync_gid.is_none(), "Host ReadOnlySlab gather is immediate");
    let mut gathered_host = vec![0u8; row_ids.len() * RO_ROW_BYTES];
    cache
        .read_mut_host(&dst_host, 0, &mut gathered_host)
        .expect("read gathered Host rows");
    for (i, &row) in row_ids.iter().enumerate() {
        let start = (row as usize) * RO_ROW_BYTES;
        assert_eq!(
            &gathered_host[i * RO_ROW_BYTES..(i + 1) * RO_ROW_BYTES],
            &ro_table[start..start + RO_ROW_BYTES],
            "Host ReadOnlySlab row {row} mismatch"
        );
    }

    // Overwrite dst_host with zeros, then run async NVMe O_DIRECT io_uring gather
    cache
        .write_mut_host(&dst_host, 0, &vec![0u8; gathered_host.len()])
        .expect("zero dst_host");
    let async_gid = cache
        .gather_ro_rows_to_host(nvme_slab, &row_ids, &dst_host)
        .expect("submit NVMe ReadOnlySlab gather")
        .expect("NVMe ReadOnlySlab gather must return async gather_id");
    let gather_deadline = Instant::now() + HW_TIMEOUT;
    let gathered_bytes = loop {
        let _ = cache.poll().expect("poll during NVMe ReadOnlySlab gather");
        if let Some(res) = cache.poll_ro_gather(async_gid) {
            break res.expect("NVMe ReadOnlySlab gather succeeded");
        }
        assert!(
            Instant::now() < gather_deadline,
            "timed out waiting for NVMe O_DIRECT ReadOnlySlab gather"
        );
        std::thread::sleep(Duration::from_micros(200));
    };
    assert_eq!(gathered_bytes, row_ids.len() * RO_ROW_BYTES);
    let mut gathered_nvme = vec![0u8; row_ids.len() * RO_ROW_BYTES];
    cache
        .read_mut_host(&dst_host, 0, &mut gathered_nvme)
        .expect("read gathered NVMe rows");
    assert_eq!(
        gathered_nvme, gathered_host,
        "NVMe O_DIRECT io_uring ReadOnlySlab gather must match Host ReadOnlySlab byte-for-byte"
    );
    drop(dst_host);

    // 4b. Multi-SQE concurrent NVMe O_DIRECT batch regression check (verifies out-of-order
    //     io_uring CQE completions never strand any slot in Sealing).
    let batch_dir = unique_temp_dir("hw_vericache_nvme_batch");
    let batch_cfg = CacheConfig::multi_arena(
        11,
        vec![ArenaConfig {
            id: ARENA,
            name: "batch_nvme".to_owned(),
            block_size: FRAME_BYTES,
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
                backing: NvmeBacking::TempDir(batch_dir.clone()),
            }),
        }],
    )
    .with_nvme_hub(NvmeHubConfig { queue_depth: 32 });
    let mut batch_cache = VeriCache::open(batch_cfg).expect("open batch NVMe VeriCache");
    let batch_keys: Vec<ObjectKey> = (3001..3005u64).map(make_key).collect();
    let batch_payloads: Vec<Vec<u8>> = (0..4u64)
        .map(|i| fill_pattern(0xABCD_0000 + i, FRAME_BYTES))
        .collect();
    let mut dram_refs = Vec::new();
    for i in 0..4 {
        let m = batch_cache
            .alloc_mut(ARENA, TierKind::Dram)
            .expect("batch alloc DRAM");
        batch_cache
            .write_mut_host(&m, 0, &batch_payloads[i])
            .expect("batch write DRAM");
        dram_refs.push(
            batch_cache
                .freeze_sync(m, batch_keys[i], SealMode::InsertIfAbsent)
                .expect("batch freeze DRAM")
                .block,
        );
    }
    // Submit all 4 DRAM -> NVMe writes concurrently into the same io_uring queue before polling!
    let mut nvme_refs = Vec::new();
    for &key in &batch_keys {
        nvme_refs.push(
            batch_cache
                .copy_to_tier_async(
                    ARENA,
                    key,
                    TierKind::Dram,
                    TierKind::Nvme,
                    &TransferOpts::new(),
                )
                .expect("batch submit DRAM -> NVMe")
                .block,
        );
    }
    for (i, bref) in nvme_refs.iter().enumerate() {
        wait_published(&mut batch_cache, bref, &format!("batch DRAM->NVMe[{i}]"));
    }
    drop(nvme_refs);
    drop(dram_refs);
    let _ = batch_cache.poll().expect("batch poll after write");
    for &key in &batch_keys {
        batch_cache
            .evict(ARENA, key, TierKind::Dram, EvictMode::IfUnpinned)
            .expect("evict batch DRAM");
    }
    let _ = batch_cache.reclaim(ARENA, TierKind::Dram, 16);
    // Submit all 4 NVMe -> DRAM reads concurrently into the same io_uring queue before polling!
    let mut read_refs = Vec::new();
    for &key in &batch_keys {
        read_refs.push(
            batch_cache
                .copy_to_tier_async(
                    ARENA,
                    key,
                    TierKind::Nvme,
                    TierKind::Dram,
                    &TransferOpts::new(),
                )
                .expect("batch submit NVMe -> DRAM")
                .block,
        );
    }
    for (i, bref) in read_refs.iter().enumerate() {
        wait_published(&mut batch_cache, bref, &format!("batch NVMe->DRAM[{i}]"));
        let mut buf = vec![0u8; FRAME_BYTES];
        batch_cache
            .read_host(bref, 0, &mut buf)
            .expect("read batch DRAM");
        assert_eq!(
            buf, batch_payloads[i],
            "concurrent 4-SQE NVMe O_DIRECT roundtrip block {i} mismatch"
        );
    }
    drop(read_refs);
    batch_cache
        .shutdown()
        .expect("shutdown batch NVMe VeriCache");
    let _ = fs::remove_dir_all(&batch_dir);

    // 5. Clean shutdown + directory cleanup.
    let _ = cache.poll().expect("final poll");
    cache
        .shutdown()
        .expect("shutdown 4-tier hardware VeriCache");
    let _ = fs::remove_dir_all(&nvme_dir);
    eprintln!(
        "PASS hw_four_tier_gpu_dram_nvme_and_ro_slab: GPU<->DRAM(1)<->NVMe O_DIRECT + 2-hop StageDag auto-unlink + Host/NVMe ReadOnlySlab verified"
    );
}

#[test]
#[ignore = "requires real H20 GPU, NVMe O_DIRECT, and dual-HCA mlx5 RoCE v2"]
fn hw_dual_hca_mlx5_roce_v2_type2b_mw_grant_pull_and_revoke() {
    let hca_a = env::var("VERI_HCA_A").unwrap_or_else(|_| "mlx5_1".to_owned());
    let hca_b = env::var("VERI_HCA_B").unwrap_or_else(|_| "mlx5_3".to_owned());
    let gid_index: u32 = env::var("VERICACHE_RDMA_GID_INDEX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);

    const NODE_A: u64 = 101;
    const NODE_B: u64 = 202;

    let open_node = |node_id: u64, gpu_dev: u32, hca: &str| {
        let cfg = CacheConfig::multi_arena(
            node_id,
            vec![ArenaConfig {
                id: ARENA,
                name: "paged".to_owned(),
                block_size: FRAME_BYTES,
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
            }],
        )
        .with_gpu_device(GpuDeviceConfig {
            device_id: gpu_dev,
            internal_event_ring: 64,
        })
        .with_rdma(RdmaHubConfig {
            device_name: Some(hca.to_owned()),
            port: 1,
            gid_index,
        });
        VeriCache::open(cfg).unwrap_or_else(|e| {
            panic!("open RDMA node {node_id} on gpu={gpu_dev} hca={hca} gid={gid_index}: {e:?}")
        })
    };

    let mut node_a = open_node(NODE_A, 0, &hca_a);
    let mut node_b = open_node(NODE_B, 1, &hca_b);

    assert!(
        node_a.local_rdma_endpoint().is_some(),
        "node_a must expose local RDMA endpoint on {hca_a}"
    );
    assert!(
        node_b.local_rdma_endpoint().is_some(),
        "node_b must expose local RDMA endpoint on {hca_b}"
    );

    // Establish non-blocking loopback TCP control channel and complete 2-sided RC QP handshake.
    let (tcp_a, tcp_b) = loopback_tcp_pair();
    let ep_a = node_a
        .add_peer(
            PeerEndpoint {
                peer_id: PeerId(NODE_B),
                qp_endpoint: None,
            },
            tcp_a,
        )
        .expect("node_a.add_peer")
        .expect("node_a must return local RC QP endpoint");
    let ep_b = node_b
        .add_peer(
            PeerEndpoint {
                peer_id: PeerId(NODE_A),
                qp_endpoint: Some(ep_a),
            },
            tcp_b,
        )
        .expect("node_b.add_peer(Some(ep_a))")
        .expect("node_b must return local RC QP endpoint");
    node_a
        .connect_peer(PeerEndpoint {
            peer_id: PeerId(NODE_B),
            qp_endpoint: Some(ep_b),
        })
        .expect("node_a.connect_peer(Some(ep_b)) -> RTS");

    // Publish full 64 KiB block K_FULL on node_a DRAM.
    let k_full = make_key(2001);
    let payload_full = fill_pattern(0xCAFE_BABE, FRAME_BYTES);
    let m_a = node_a
        .alloc_mut(ARENA, TierKind::Dram)
        .expect("node_a alloc DRAM");
    node_a
        .write_mut_host(&m_a, 0, &payload_full)
        .expect("node_a write DRAM");
    let block_a = node_a
        .freeze_sync(m_a, k_full, SealMode::InsertIfAbsent)
        .expect("node_a freeze DRAM")
        .block;

    // 1. Bind Type-2B MW covering the FULL 64 KiB frame, poll until node_b receives GrantCapFrame,
    //    and pull asynchronously over mlx5 RoCE v2 RDMA READ.
    let full_tag = node_a
        .grant_remote_read(
            PeerId(NODE_B),
            &block_a,
            SubRange {
                byte_offset: 0,
                byte_len: FRAME_BYTES as u64,
            },
        )
        .expect("node_a grant_remote_read (full 64 KiB)");

    let deadline = Instant::now() + HW_TIMEOUT;
    let full_grant = loop {
        let _ = node_a.poll().expect("node_a poll bind");
        let _ = node_b.poll().expect("node_b poll inbound grant");
        let grants = node_b.take_inbound_grants();
        if let Some(g) = grants.into_iter().find(|g| g.grant_tag == full_tag) {
            break g;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for full GrantCapFrame over TCP/RDMA"
        );
        std::thread::sleep(Duration::from_micros(200));
    };

    let (pull_h, pull_ref) = node_b
        .pull_slice_from_peer_async(
            PeerId(NODE_A),
            full_grant,
            ARENA,
            TierKind::Dram,
            k_full,
            0,
            TenantId::DEFAULT,
        )
        .expect("node_b pull_slice_from_peer_async (full 64 KiB)");
    let pull_deadline = Instant::now() + HW_TIMEOUT;
    let pulled_block = loop {
        let _ = node_a.poll().expect("node_a poll during RDMA READ");
        let _ = node_b.poll().expect("node_b poll during RDMA READ");
        if let Some(res) = node_b.poll_pull(pull_h) {
            break res.expect("RDMA READ full 64 KiB pull succeeded");
        }
        assert!(
            Instant::now() < pull_deadline,
            "timed out waiting for mlx5 RoCE v2 RDMA READ completion"
        );
        std::thread::sleep(Duration::from_micros(200));
    };
    drop(pull_ref);
    let mut recv_full = vec![0u8; FRAME_BYTES];
    node_b
        .read_host(&pulled_block, 0, &mut recv_full)
        .expect("node_b read pulled full frame");
    assert_eq!(
        recv_full, payload_full,
        "full 64 KiB mlx5 RoCE v2 RDMA READ must be 100% byte-exact"
    );

    // Promote the RDMA-pulled block onto node_b's H20 GPU and verify D2H roundtrip.
    let gpu_b = node_b
        .copy_to_tier_async(
            ARENA,
            k_full,
            TierKind::Dram,
            TierKind::Gpu,
            &TransferOpts::new(),
        )
        .expect("node_b promote RDMA-pulled block to GPU");
    wait_published(&mut node_b, &gpu_b.block, "node_b RDMA->GPU");
    drop(gpu_b.block);
    drop(pulled_block);

    // 2. Bind a second Type-2B MW covering a 16 KiB SubRange at 4 KiB offset, pull into dst_offset=0,
    //    and verify exact sub-plane bytes.
    const SLICE_OFF: usize = 4096;
    const SLICE_LEN: usize = 16 * 1024;
    let k_slice = make_key(2002);
    let slice_tag = node_a
        .grant_remote_read(
            PeerId(NODE_B),
            &block_a,
            SubRange {
                byte_offset: SLICE_OFF as u64,
                byte_len: SLICE_LEN as u64,
            },
        )
        .expect("node_a grant_remote_read (16 KiB SubRange)");
    let slice_deadline = Instant::now() + HW_TIMEOUT;
    let slice_grant = loop {
        let _ = node_a.poll().expect("node_a poll slice bind");
        let _ = node_b.poll().expect("node_b poll slice grant");
        let grants = node_b.take_inbound_grants();
        if let Some(g) = grants.into_iter().find(|g| g.grant_tag == slice_tag) {
            break g;
        }
        assert!(
            Instant::now() < slice_deadline,
            "timed out waiting for SubRange GrantCapFrame"
        );
        std::thread::sleep(Duration::from_micros(200));
    };
    let (slice_pull_h, slice_pull_ref) = node_b
        .pull_slice_from_peer_async(
            PeerId(NODE_A),
            slice_grant,
            ARENA,
            TierKind::Dram,
            k_slice,
            0,
            TenantId::DEFAULT,
        )
        .expect("node_b pull_slice_from_peer_async (SubRange)");
    let slice_pull_deadline = Instant::now() + HW_TIMEOUT;
    let pulled_slice = loop {
        let _ = node_a.poll().expect("node_a poll slice RDMA READ");
        let _ = node_b.poll().expect("node_b poll slice RDMA READ");
        if let Some(res) = node_b.poll_pull(slice_pull_h) {
            break res.expect("RDMA READ SubRange pull succeeded");
        }
        assert!(
            Instant::now() < slice_pull_deadline,
            "timed out waiting for SubRange RDMA READ completion"
        );
        std::thread::sleep(Duration::from_micros(200));
    };
    drop(slice_pull_ref);
    let mut recv_slice = vec![0u8; SLICE_LEN];
    node_b
        .read_host(&pulled_slice, 0, &mut recv_slice)
        .expect("node_b read SubRange slice");
    assert_eq!(
        recv_slice,
        &payload_full[SLICE_OFF..SLICE_OFF + SLICE_LEN],
        "16 KiB SubRange mlx5 RoCE v2 RDMA READ must match exact source slice"
    );
    drop(pulled_slice);

    // 3. Optional GPUDirect RDMA VRAM probe (when nvidia_peermem registered GPU MR):
    let gpu_a = node_a
        .copy_to_tier_async(
            ARENA,
            k_full,
            TierKind::Dram,
            TierKind::Gpu,
            &TransferOpts::new(),
        )
        .expect("node_a copy DRAM -> GPU for GPUDirect RDMA probe");
    wait_published(&mut node_a, &gpu_a.block, "node_a GPU block");
    let mut gpudirect_verified = false;
    if let Ok(gpu_tag) = node_a.grant_remote_read(
        PeerId(NODE_B),
        &gpu_a.block,
        SubRange {
            byte_offset: 0,
            byte_len: FRAME_BYTES as u64,
        },
    ) {
        let gd_deadline = Instant::now() + HW_TIMEOUT;
        let gpu_grant = loop {
            let _ = node_a.poll().expect("node_a poll GPUDirect bind");
            let _ = node_b.poll().expect("node_b poll GPUDirect grant");
            let grants = node_b.take_inbound_grants();
            if let Some(g) = grants.into_iter().find(|g| g.grant_tag == gpu_tag) {
                break g;
            }
            assert!(
                Instant::now() < gd_deadline,
                "timed out waiting for GPUDirect GrantCapFrame"
            );
            std::thread::sleep(Duration::from_micros(200));
        };
        let k_gd = make_key(2003);
        let (gd_h, gd_ref) = node_b
            .pull_slice_from_peer_async(
                PeerId(NODE_A),
                gpu_grant,
                ARENA,
                TierKind::Dram,
                k_gd,
                0,
                TenantId::DEFAULT,
            )
            .expect("node_b pull GPUDirect RDMA VRAM block");
        let gd_pull_deadline = Instant::now() + HW_TIMEOUT;
        let gd_block = loop {
            let _ = node_a.poll().expect("node_a poll GPUDirect READ");
            let _ = node_b.poll().expect("node_b poll GPUDirect READ");
            if let Some(res) = node_b.poll_pull(gd_h) {
                break res.expect("GPUDirect RDMA READ succeeded");
            }
            assert!(
                Instant::now() < gd_pull_deadline,
                "timed out waiting for GPUDirect RDMA READ"
            );
            std::thread::sleep(Duration::from_micros(200));
        };
        drop(gd_ref);
        let mut recv_gd = vec![0u8; FRAME_BYTES];
        node_b
            .read_host(&gd_block, 0, &mut recv_gd)
            .expect("read GPUDirect pulled block");
        assert_eq!(
            recv_gd, payload_full,
            "GPUDirect RDMA VRAM->Remote pull must be 100% byte-exact"
        );
        drop(gd_block);
        if node_a.revoke_remote_grant(gpu_tag).is_ok() {
            let rev_deadline = Instant::now() + HW_TIMEOUT;
            loop {
                let _ = node_a.poll().expect("node_a poll GPUDirect revoke");
                let _ = node_b.poll().expect("node_b poll GPUDirect revoke");
                if node_a.take_completed_rdma_revokes().contains(&gpu_tag) {
                    break;
                }
                assert!(
                    Instant::now() < rev_deadline,
                    "timed out waiting for GPUDirect LOCAL_INV CQE"
                );
                std::thread::sleep(Duration::from_micros(200));
            }
        }
        gpudirect_verified = true;
    }
    drop(gpu_a.block);

    // 4. Unilateral IBTA fenced LOCAL_INV revocation on an unreleased Type-2B MW + full reclamation.
    //    (Note: `full_tag` and `slice_tag` were already cooperatively released by node_b upon RDMA READ
    //    completion; bind a fresh grant `revoke_tag` that node_b holds open without releasing.)
    let revoke_tag = node_a
        .grant_remote_read(
            PeerId(NODE_B),
            &block_a,
            SubRange {
                byte_offset: 0,
                byte_len: FRAME_BYTES as u64,
            },
        )
        .expect("node_a grant_remote_read for unilateral LOCAL_INV test");
    let bind_deadline = Instant::now() + HW_TIMEOUT;
    loop {
        let _ = node_a.poll().expect("node_a poll revoke_tag bind");
        let _ = node_b.poll().expect("node_b poll revoke_tag grant");
        if node_b
            .take_inbound_grants()
            .into_iter()
            .any(|g| g.grant_tag == revoke_tag)
        {
            break;
        }
        assert!(
            Instant::now() < bind_deadline,
            "timed out waiting for revoke_tag GrantCapFrame"
        );
        std::thread::sleep(Duration::from_micros(200));
    }

    drop(block_a);
    let _ = node_a.poll().expect("node_a poll after dropping local ref");
    // Unlink block while `revoke_tag` MW lease is still active: slot must stay protected until LOCAL_INV completes!
    node_a
        .evict(ARENA, k_full, TierKind::Dram, EvictMode::Unlink)
        .expect("node_a unlink K_FULL while revoke_tag MW is active");
    let reclaimed_early = node_a.reclaim(ARENA, TierKind::Dram, 16);
    assert_eq!(
        reclaimed_early, 0,
        "slot with active Type-2B MW grant must NOT reclaim before LOCAL_INV completes"
    );

    node_a
        .revoke_remote_grant(revoke_tag)
        .expect("node_a revoke revoke_tag (IBV_WR_LOCAL_INV)");

    let rev_deadline = Instant::now() + HW_TIMEOUT;
    loop {
        let _ = node_a.poll().expect("node_a poll LOCAL_INV");
        let _ = node_b.poll().expect("node_b poll inbound revoke");
        if node_a.take_completed_rdma_revokes().contains(&revoke_tag) {
            break;
        }
        assert!(
            Instant::now() < rev_deadline,
            "timed out waiting for IBTA LOCAL_INV CQE for revoke_tag"
        );
        std::thread::sleep(Duration::from_micros(200));
    }

    let _ = node_a.poll().expect("node_a poll post-revoke");
    let _ = node_a.reclaim(ARENA, TierKind::Dram, 16);
    let dram_stats = node_a
        .tier_stats(ARENA, TierKind::Dram)
        .expect("node_a dram stats");
    assert_eq!(
        dram_stats.free_blocks, dram_stats.total_blocks,
        "100% of node_a DRAM frames must reclaim once Type-2B MW LOCAL_INV CQE completes ({dram_stats:?})"
    );

    node_a.shutdown().expect("shutdown node_a");
    node_b.shutdown().expect("shutdown node_b");
    eprintln!(
        "PASS hw_dual_hca_mlx5_roce_v2_type2b_mw_grant_pull_and_revoke: {hca_a} <-> {hca_b} (gid={gid_index}, full 64KiB + 16KiB SubRange + LOCAL_INV reclaim + gpudirect_vram={gpudirect_verified})"
    );
}
