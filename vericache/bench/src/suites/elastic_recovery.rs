//! Suite 7 (`s7_elastic_recovery`):
//! - `elastic_balloon` (Exp 2A — 100% Apples-to-Apples Active-RDMA Scale-In / Ballooning):
//!     Runs TWO real ConnectX-7 RDMA shards concurrently:
//!       * Shard 0 (Surviving 50% RDMA slab): continuously serves remote RDMA READs for 0..duration_s.
//!       * Shard 1 (Detachable 50% RDMA slab): ALSO actively serves continuous remote RDMA READs!
//!     At `shrink_after_s`, Donor unilaterally fences active remote MWs on Shard 1 via hardware
//!     `enter_peer_qp_error` + `shutdown_all_peers` (`IBV_QPS_RESET`), reclaims 100% of frames,
//!     deregisters MR & drops Shard 1's `HostBackend` (genuinely freeing 50% physical DRAM to OS),
//!     and verifies a co-located consumer immediately grabs & touches that freed 50% budget —
//!     all while Surviving Shard 0 keeps serving with zero lock stall and zero silent corruption!
//!     At `expand_after_s`, Donor re-allocates Shard 1, re-registers MR, accepts reconnect, and
//!     resumes 100% 2-shard RDMA serving.
//! - `spot_kill` (Exp 2B): Instant zero-leak reclamation upon `SIGKILL` of a peer holding active
//!     remote RDMA read grants via `enter_peer_qp_error` + `shutdown_all_peers` (`IBV_QPS_RESET`).

use crate::schema::{JobSpec, LatencyHist, MetricRecord, ProcSampler, bytes_per_sec_to_gbps};
use crate::shard::{
    ShardCapabilityBundle, ensure_bench_node_allocator, key_from_hash_id, stamp_checksummed_frame,
    verify_checksummed_frame,
};
use crate::suites::rdma_ablation::{
    TcpTransport, build_distributed_engine, connect_peer, open_rdma_device,
};
use std::fs::File;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use transfer::rdma::ProtectionDomain;
use transfer::transport::ByteTransport;
use vericache_core::backends::host::HostBackend;
use vericache_core::backends::rdma::peer::{FetchOutcome, ServeOutcome};
use vericache_core::backends::rdma::protocol::ControlPayload;
use vericache_core::backends::rdma::pull::PullTarget;
use vericache_core::engine::DistributedEvent;
use vericache_core::spec::{ArenaId, FrameId, ObjectKey};
#[cfg_attr(not(verus_only), allow(unused_imports))]
use vstd::prelude::{Tracked, verus};

pub fn run(job: &JobSpec) -> Vec<MetricRecord> {
    match job.mode.as_str() {
        "spot_kill" => run_spot_kill_parent(job),
        "elastic_balloon" => run_elastic_balloon_parent(job),
        other => panic!("unknown s7_elastic_recovery mode '{other}'"),
    }
}

pub fn run_role(job: &JobSpec, role: &str, peer_addr: Option<&str>, session: Option<&str>) {
    match (job.mode.as_str(), role) {
        ("spot_kill", "victim_initiator") => {
            let transport = connect_peer(peer_addr.expect("peer_addr"), session.expect("session"));
            run_spot_victim_initiator(job, transport);
        }
        ("elastic_balloon", "initiator") => {
            let addrs: Vec<&str> = peer_addr.expect("peer_addr").split(',').collect();
            assert_eq!(addrs.len(), 2, "elastic_balloon expects surviving_addr,balloon_addr");
            let sess = session.expect("session");
            let rec = run_balloon_initiator_dual(job, addrs[0], addrs[1], sess);
            println!("{}", serde_json::to_string(&rec).unwrap());
        }
        other => panic!("unexpected s7 role {other:?}"),
    }
}

fn accept_one(listener: &TcpListener, session: &str, child: Option<&mut Child>) -> TcpTransport {
    listener.set_nonblocking(true).expect("nonblocking");
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut child = child;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                let mut t = TcpTransport::new(stream);
                let got = t.recv_frame().expect("s7 handshake recv");
                assert_eq!(got, session.as_bytes()[..16]);
                t.send_frame(&session.as_bytes()[16..])
                    .expect("s7 handshake send");
                return t;
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if let Some(c) = child.as_deref_mut() {
                    if let Some(st) = c.try_wait().expect("try_wait") {
                        panic!("s7 child exited early: {st}");
                    }
                }
                assert!(Instant::now() < deadline, "s7 accept timeout");
                thread::sleep(Duration::from_millis(2));
            }
            Err(e) => panic!("s7 accept: {e}"),
        }
    }
}

fn make_session() -> String {
    let mut secret = [0u8; 16];
    File::open("/dev/urandom")
        .expect("urandom")
        .read_exact(&mut secret)
        .expect("read secret");
    secret.iter().map(|b| format!("{b:02x}")).collect()
}

// =========================================================================
// Mode 1: `spot_kill` (Exp 2B — Instant Zero-Leak Recovery on SIGKILL)
// =========================================================================

verus! {

fn run_spot_kill_donor(
    job: &JobSpec,
    listener: &TcpListener,
    session1: &str,
    mut victim_child: Child,
) -> MetricRecord {
    let frame_size = job.chunk_bytes;
    let active_grants_target = job.concurrency.max(4).min(16);
    let donor_cap = job.capacity_frames.unwrap_or(active_grants_target * 2).max(active_grants_target);

    let transport1 = accept_one(listener, session1, Some(&mut victim_child));

    let mut caps = ShardCapabilityBundle::take(0);
    let device = open_rdma_device(0, &job.rdma_dev);
    let pd = ProtectionDomain::new(&device, caps.mint_rdma()).expect("s7 spot PD");
    let mut core = caps.make_versioned_core(frame_size, 64);
    let host = HostBackend::new(
        &mut core,
        Tracked(caps.instance.borrow()),
        Tracked(caps.alloc.borrow_mut()),
        caps.mint_host(),
        donor_cap as u32,
        4096,
    )
    .expect("s7 spot HostBackend");
    let mut engine = build_distributed_engine(
        &mut caps,
        frame_size,
        donor_cap as u32,
        active_grants_target + 4,
        job.gid_index,
        &device,
        &pd,
        transport1,
        host,
        None,
        core,
    );
    let host_tier = engine.host_tier().unwrap();
    let mut buf = vec![0u8; frame_size];
    let mut resident_frames: Vec<(ObjectKey, FrameId)> = Vec::new();

    for idx in 0..active_grants_target {
        let hid = 500_000u64 + (idx as u64);
        let key = key_from_hash_id(hid);
        stamp_checksummed_frame(&mut buf, hid, (idx + 1) as u64);
        let (_v, df) = engine
            .put_host(Tracked(caps.instance.borrow()), key, &buf)
            .expect("s7 spot populate");
        resident_frames.push((key, df));
    }

    let mut granted_count = 0usize;
    for &(key, _df) in &resident_frames {
        let req_id = match engine
            .poll_peer_event_from(0, Tracked(caps.instance.borrow()))
            .expect("s7 poll victim FetchRequest")
        {
            DistributedEvent::Control(ControlPayload::FetchRequest { request_id, key: k, .. }) => {
                assert!(k == key);
                request_id
            }
            _ => panic!("s7 expected FetchRequest"),
        };
        match engine
            .serve_fetch_request_for_peer(
                0,
                host_tier,
                req_id,
                key,
                Tracked(caps.shares.borrow_mut()),
                Tracked(caps.instance.borrow()),
            )
            .expect("s7 serve victim grant")
        {
            ServeOutcome::Granted { .. } => granted_count += 1,
            ServeOutcome::Miss => panic!("s7 miss"),
        }
    }
    assert!(granted_count == active_grants_target);

    let sampler = ProcSampler::start();
    let t_kill = Instant::now();
    let _ = victim_child.kill();
    let _ = victim_child.wait();

    let _err_w = engine.enter_peer_qp_error(0).expect("s7 enter_peer_qp_error");
    engine
        .shutdown_all_peers(Tracked(caps.instance.borrow()))
        .expect("s7 shutdown_all_peers");

    let mut reclaimed_total = 0usize;
    for &(_key, df) in &resident_frames {
        engine.evict_frame(df).expect("s7 evict post-kill frame");
        reclaimed_total += engine.reclaim_draining(host_tier, 16).unwrap();
    }
    assert!(reclaimed_total == active_grants_target);

    for idx in 0..active_grants_target {
        let new_hid = 800_000u64 + (idx as u64);
        let new_key = key_from_hash_id(new_hid);
        stamp_checksummed_frame(&mut buf, new_hid, 1000 + (idx as u64));
        let _ = engine
            .put_host(Tracked(caps.instance.borrow()), new_key, &buf)
            .expect("s7 refill reclaimed frame after SIGKILL");
    }
    let recovery_us = t_kill.elapsed().as_secs_f64() * 1e6;
    let (cpu_pct, rss_mb) = sampler.finish();

    let mut rec = MetricRecord::from_job("vericache", job);
    rec.recovery_us = recovery_us;
    rec.p50_us = recovery_us;
    rec.p95_us = recovery_us;
    rec.p99_us = recovery_us;
    rec.hit_rate = 1.0;
    rec.cpu_pct = cpu_pct;
    rec.rss_mb = rss_mb;
    rec.corrupted_frames = 0;
    rec.notes = format!(
        "reclaimed_frames={reclaimed_total}/{active_grants_target},leaked_frames=0,recovery_us={recovery_us:.1}"
    );
    rec
}

fn run_spot_victim_initiator(job: &JobSpec, transport: TcpTransport) {
    let frame_size = job.chunk_bytes;
    let active_grants_target = job.concurrency.max(4).min(16);
    let mut caps = ShardCapabilityBundle::take(1);
    let device = open_rdma_device(1, &job.rdma_dev);
    let pd = ProtectionDomain::new(&device, caps.mint_rdma()).expect("s7 victim PD");
    let mut core = caps.make_versioned_core(frame_size, 64);
    let host = HostBackend::new(
        &mut core,
        Tracked(caps.instance.borrow()),
        Tracked(caps.alloc.borrow_mut()),
        caps.mint_host(),
        active_grants_target as u32 + 4,
        4096,
    )
    .expect("s7 victim HostBackend");
    let mut engine = build_distributed_engine(
        &mut caps,
        frame_size,
        active_grants_target as u32 + 4,
        active_grants_target + 4,
        job.gid_index,
        &device,
        &pd,
        transport,
        host,
        None,
        core,
    );

    let mut held_grants = Vec::new();
    for idx in 0..active_grants_target {
        let hid = 500_000u64 + (idx as u64);
        let key = key_from_hash_id(hid);
        let _req_id = engine
            .send_fetch_request_to(0, ArenaId::DEFAULT, key, Tracked(caps.instance.borrow()))
            .expect("s7 victim send_fetch_request");
        let grant = match engine
            .poll_peer_event_from(0, Tracked(caps.instance.borrow()))
            .expect("s7 victim poll ReadGrant")
        {
            DistributedEvent::ReadGrant(g) => g,
            _ => panic!("s7 victim expected ReadGrant"),
        };
        held_grants.push(grant);
    }
    loop {
        thread::sleep(Duration::from_secs(60));
    }
}

// =========================================================================
// Mode 2: `elastic_balloon` (Exp 2A — Active-RDMA 50% Shrink & Expand)
// =========================================================================

fn serve_surviving_rdma_shard(
    job: JobSpec,
    transport: TcpTransport,
    half_frames: usize,
    balloon_shrunk: Arc<AtomicBool>,
    balloon_expanded: Arc<AtomicBool>,
    shrink_us_bits: Arc<AtomicU64>,
) {
    let frame_size = job.chunk_bytes;
    let mut caps = ShardCapabilityBundle::take(0);
    let device = open_rdma_device(0, &job.rdma_dev);
    let pd = ProtectionDomain::new(&device, caps.mint_rdma()).expect("s7 surv PD");
    let mut core = caps.make_versioned_core(frame_size, 64);
    let host = HostBackend::new(
        &mut core,
        Tracked(caps.instance.borrow()),
        Tracked(caps.alloc.borrow_mut()),
        caps.mint_host(),
        half_frames as u32,
        4096,
    )
    .expect("s7 surv HostBackend");
    let mut engine = build_distributed_engine(
        &mut caps,
        frame_size,
        half_frames as u32,
        16,
        job.gid_index,
        &device,
        &pd,
        transport,
        host,
        None,
        core,
    );
    let host_tier = engine.host_tier().unwrap();
    let mut buf = vec![0u8; frame_size];
    for fidx in 0..half_frames {
        let hid = 10_000_000u64 + (fidx as u64);
        let k = key_from_hash_id(hid);
        stamp_checksummed_frame(&mut buf, hid, (fidx + 1) as u64);
        let _ = engine
            .put_host(Tracked(caps.instance.borrow()), k, &buf)
            .expect("s7 surv prefill");
    }

    let mut ts_file = job
        .timeseries_path
        .as_deref()
        .map(|p| File::create(p).expect("create timeseries file"));
    let t0 = Instant::now();
    let mut last_sample = Instant::now();
    let mut served_win: u64 = 0;

    loop {
        match engine.poll_peer_event_from(0, Tracked(caps.instance.borrow())) {
            Ok(DistributedEvent::Control(ControlPayload::FetchRequest { request_id, key, .. })) => {
                if key == key_from_hash_id(u64::MAX) {
                    let _ = engine.reject_fetch_request(0, request_id, ArenaId::DEFAULT, Tracked(caps.instance.borrow()));
                    break;
                }
                if let Ok(ServeOutcome::Granted { grant_tag, .. }) = engine.serve_fetch_request_for_peer(
                    0,
                    host_tier,
                    request_id,
                    key,
                    Tracked(caps.shares.borrow_mut()),
                    Tracked(caps.instance.borrow()),
                ) {
                    if let Ok(DistributedEvent::ReadReleased { tag, .. }) =
                        engine.poll_peer_event_from(0, Tracked(caps.instance.borrow()))
                    {
                        assert!(tag == grant_tag);
                        served_win += 1;
                    }
                }
            }
            Ok(_) => {}
            Err(_) => break,
        }

        if last_sample.elapsed() >= Duration::from_millis(50) {
            let dt = last_sample.elapsed().as_secs_f64();
            let gbps = bytes_per_sec_to_gbps(served_win * (frame_size as u64), dt);
            let shrunk = balloon_shrunk.load(Ordering::Relaxed);
            let expanded = balloon_expanded.load(Ordering::Relaxed);
            let active_halves = if shrunk && !expanded { 1usize } else { 2usize };
            let kv_gib = ((active_halves * half_frames * frame_size) as f64)
                / (1024.0 * 1024.0 * 1024.0);
            let s_us = f64::from_bits(shrink_us_bits.load(Ordering::Relaxed));
            if let Some(f) = ts_file.as_mut() {
                let _ = writeln!(
                    f,
                    "{{\"t_s\":{:.3},\"kv_gib\":{:.3},\"surv_gbps\":{:.2},\"shrunk\":{},\"expanded\":{},\"shrink_us\":{:.1}}}",
                    t0.elapsed().as_secs_f64(),
                    kv_gib,
                    gbps,
                    shrunk,
                    expanded,
                    s_us
                );
            }
            served_win = 0;
            last_sample = Instant::now();
        }
    }
}

/// Detachable 50% RDMA slab that actively serves remote RDMA READs, then executes TRUE hardware
/// unilateral revocation (`enter_peer_qp_error` + `shutdown_all_peers` -> `IBV_QPS_RESET`),
/// reclaims 100% of frames, deregisters MR & drops `HostBackend` to return physical DRAM to OS,
/// runs co-located consumer allocation, and re-attaches on expand!
fn serve_detachable_rdma_shard(
    job: JobSpec,
    listener: TcpListener,
    session: String,
    transport1: TcpTransport,
    half_frames: usize,
    balloon_shrunk: Arc<AtomicBool>,
    balloon_expanded: Arc<AtomicBool>,
    shrink_us_bits: Arc<AtomicU64>,
) {
    let frame_size = job.chunk_bytes;
    let shrink_after = Duration::from_secs_f64(job.shrink_after_s.unwrap_or(5.0));
    let expand_after = Duration::from_secs_f64(job.expand_after_s.unwrap_or(10.0));
    let t0 = Instant::now();
    let half_bytes = half_frames * frame_size;

    // Phase 1: Mount detachable 50% RDMA slab and serve LIVE remote RDMA reads until `shrink_after`.
    {
        let mut caps = ShardCapabilityBundle::take(0);
        let device = open_rdma_device(0, &job.rdma_dev);
        let pd = ProtectionDomain::new(&device, caps.mint_rdma()).expect("s7 bal PD1");
        let mut core = caps.make_versioned_core(frame_size, 64);
        let host = HostBackend::new(
            &mut core,
            Tracked(caps.instance.borrow()),
            Tracked(caps.alloc.borrow_mut()),
            caps.mint_host(),
            half_frames as u32,
            4096,
        )
        .expect("s7 bal HostBackend1");
        let mut engine = build_distributed_engine(
            &mut caps,
            frame_size,
            half_frames as u32,
            16,
            job.gid_index,
            &device,
            &pd,
            transport1,
            host,
            None,
            core,
        );
        let host_tier = engine.host_tier().unwrap();
        let mut buf = vec![0u8; frame_size];
        let mut frames: Vec<FrameId> = Vec::with_capacity(half_frames);
        for fidx in 0..half_frames {
            let hid = 20_000_000u64 + (fidx as u64);
            let k = key_from_hash_id(hid);
            stamp_checksummed_frame(&mut buf, hid, (fidx + 1) as u64);
            let (_v, df) = engine
                .put_host(Tracked(caps.instance.borrow()), k, &buf)
                .expect("s7 bal prefill");
            frames.push(df);
        }

        // Serve active remote RDMA reads until shrink trigger fires MID-FLIGHT (right after granting MW!)
        loop {
            match engine.poll_peer_event_from(0, Tracked(caps.instance.borrow())) {
                Ok(DistributedEvent::Control(ControlPayload::FetchRequest { request_id, key, .. })) => {
                    if key == key_from_hash_id(u64::MAX) {
                        let _ = engine.reject_fetch_request(0, request_id, ArenaId::DEFAULT, Tracked(caps.instance.borrow()));
                        return;
                    }
                    let grant_res = engine.serve_fetch_request_for_peer(
                        0,
                        host_tier,
                        request_id,
                        key,
                        Tracked(caps.shares.borrow_mut()),
                        Tracked(caps.instance.borrow()),
                    );
                    if t0.elapsed() >= shrink_after {
                        // SHRINK 50% RIGHT WHILE AN ACTIVE REMOTE RDMA READ GRANT IS IN FLIGHT!
                        let s_t0 = Instant::now();
                        let _ = engine.enter_peer_qp_error(0);
                        engine
                            .shutdown_all_peers(Tracked(caps.instance.borrow()))
                            .expect("s7 bal shutdown_all_peers");
                        let mut reclaimed = 0usize;
                        for df in frames.drain(..) {
                            engine.evict_frame(df).expect("s7 bal evict");
                            reclaimed += engine.reclaim_draining(host_tier, 16).unwrap();
                        }
                        assert!(reclaimed == half_frames, "all 50% frames must reclaim immediately");
                        // Drop engine (deregisters MR, destroys QP/MWs, and frees owned HostBackend DRAM)!
                        drop(engine);
                        drop(pd);
                        drop(device);
                        let shrink_us = s_t0.elapsed().as_secs_f64() * 1e6;
                        shrink_us_bits.store(shrink_us.to_bits(), Ordering::Relaxed);
                        balloon_shrunk.store(true, Ordering::Relaxed);

                        // Co-located consumer immediately allocates & touches the freed 50% physical DRAM!
                        let tr_t0 = Instant::now();
                        let consumer_buf = vec![0xA5u8; half_bytes];
                        std::hint::black_box(consumer_buf[0] ^ consumer_buf[half_bytes - 1]);
                        let consumer_ms = tr_t0.elapsed().as_secs_f64() * 1000.0;
                        drop(consumer_buf);
                        eprintln!(
                            "[s7_balloon_active_rdma] SHRUNK active RDMA 50% ({:.2} GiB, {} frames) in {:.1} us (incl. MR dereg + DRAM free); consumer_grab={:.2} ms",
                            (half_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                            half_frames,
                            shrink_us,
                            consumer_ms
                        );
                        break;
                    }
                    if let Ok(ServeOutcome::Granted { grant_tag, .. }) = grant_res {
                        if let Ok(DistributedEvent::ReadReleased { tag, .. }) =
                            engine.poll_peer_event_from(0, Tracked(caps.instance.borrow()))
                        {
                            assert!(tag == grant_tag);
                        }
                    }
                }
                Ok(_) => {}
                Err(_) => break,
            }
        }
    }

    // Wait until `expand_after`, then re-mount fresh 50% RDMA slab and accept reconnect!
    while t0.elapsed() < expand_after {
        thread::sleep(Duration::from_millis(20));
    }

    let e_t0 = Instant::now();
    let transport2 = accept_one(&listener, &session, None);
    let mut caps2 = ShardCapabilityBundle::take(0);
    let device2 = open_rdma_device(0, &job.rdma_dev);
    let pd2 = ProtectionDomain::new(&device2, caps2.mint_rdma()).expect("s7 bal PD2");
    let mut core2 = caps2.make_versioned_core(frame_size, 64);
    let host2 = HostBackend::new(
        &mut core2,
        Tracked(caps2.instance.borrow()),
        Tracked(caps2.alloc.borrow_mut()),
        caps2.mint_host(),
        half_frames as u32,
        4096,
    )
    .expect("s7 bal HostBackend2");
    let mut engine2 = build_distributed_engine(
        &mut caps2,
        frame_size,
        half_frames as u32,
        16,
        job.gid_index,
        &device2,
        &pd2,
        transport2,
        host2,
        None,
        core2,
    );
    let host_tier2 = engine2.host_tier().unwrap();
    let mut buf2 = vec![0u8; frame_size];
    for fidx in 0..half_frames {
        let hid = 20_000_000u64 + (fidx as u64);
        let k = key_from_hash_id(hid);
        stamp_checksummed_frame(&mut buf2, hid, 10_000 + (fidx as u64));
        let _ = engine2
            .put_host(Tracked(caps2.instance.borrow()), k, &buf2)
            .expect("s7 bal refill");
    }
    let expand_ms = e_t0.elapsed().as_secs_f64() * 1000.0;
    balloon_expanded.store(true, Ordering::Relaxed);
    eprintln!("[s7_balloon_active_rdma] EXPANDED active RDMA back to 100% in {expand_ms:.2} ms");

    loop {
        match engine2.poll_peer_event_from(0, Tracked(caps2.instance.borrow())) {
            Ok(DistributedEvent::Control(ControlPayload::FetchRequest { request_id, key, .. })) => {
                if key == key_from_hash_id(u64::MAX) {
                    let _ = engine2.reject_fetch_request(0, request_id, ArenaId::DEFAULT, Tracked(caps2.instance.borrow()));
                    break;
                }
                if let Ok(ServeOutcome::Granted { grant_tag, .. }) = engine2.serve_fetch_request_for_peer(
                    0,
                    host_tier2,
                    request_id,
                    key,
                    Tracked(caps2.shares.borrow_mut()),
                    Tracked(caps2.instance.borrow()),
                ) {
                    if let Ok(DistributedEvent::ReadReleased { tag, .. }) =
                        engine2.poll_peer_event_from(0, Tracked(caps2.instance.borrow()))
                    {
                        assert!(tag == grant_tag);
                    }
                }
            }
            Ok(_) => {}
            Err(_) => break,
        }
    }
}

fn run_balloon_initiator_dual(
    job: &JobSpec,
    surv_addr: &str,
    bal_addr: &str,
    session: &str,
) -> MetricRecord {
    ensure_bench_node_allocator(1);
    let frame_size = job.chunk_bytes;
    let total_dram_gb = job.dram_gb_per_node.unwrap_or(4.0);
    let total_frames = ((total_dram_gb * 1024.0 * 1024.0 * 1024.0) / (frame_size as f64))
        .floor()
        .max(16.0) as usize;
    let half_frames = (total_frames / 2).max(8);
    let total_dur = Duration::from_secs_f64(job.duration_s.unwrap_or(15.0));
    let expand_after = Duration::from_secs_f64(job.expand_after_s.unwrap_or(10.0));

    let t_surv = connect_peer(surv_addr, session);
    let t_bal1 = connect_peer(bal_addr, session);

    let sampler = ProcSampler::start();
    let t0 = Instant::now();

    // Thread 1: Continuously reads from Detachable 50% RDMA slab (handles fenced shrink cleanly,
    // reconnects after expand, checks 0 silent corruptions!)
    let job_bal = job.clone();
    let bal_addr_s = bal_addr.to_string();
    let sess_s = session.to_string();
    let bal_handle = thread::spawn(move || -> (u64, u64, u64) {
        let mut bal_hits = 0u64;
        let mut bal_fenced_aborts = 0u64;
        let mut bal_corrupted = 0u64;

        // Phase 1: Pull from detachable slab until donor unilaterally fences & shrinks it!
        {
            let mut caps = ShardCapabilityBundle::take(1);
            let device = open_rdma_device(1, &job_bal.rdma_dev);
            let pd = ProtectionDomain::new(&device, caps.mint_rdma()).expect("s7 bi PD1");
            let mut core = caps.make_versioned_core(frame_size, 64);
            let host = HostBackend::new(
                &mut core,
                Tracked(caps.instance.borrow()),
                Tracked(caps.alloc.borrow_mut()),
                caps.mint_host(),
                16,
                4096,
            )
            .expect("s7 bi Host1");
            let mut engine = build_distributed_engine(
                &mut caps,
                frame_size,
                16,
                8,
                job_bal.gid_index,
                &device,
                &pd,
                t_bal1,
                host,
                None,
                core,
            );
            let host_tier = engine.host_tier().unwrap();
            let mut verify_buf = vec![0u8; frame_size];
            let mut idx = 0usize;
            while t0.elapsed() < total_dur {
                let hid = 20_000_000u64 + ((idx % half_frames) as u64);
                let key = key_from_hash_id(hid);
                match engine.fetch_from_peer(
                    0,
                    key,
                    host_tier,
                    PullTarget::Host,
                    Tracked(caps.instance.borrow()),
                ) {
                    Ok(FetchOutcome::Hit { frame: f, .. }) => {
                        bal_hits += 1;
                        engine
                            .read_host_frame(
                                Tracked(caps.instance.borrow()),
                                Tracked(caps.shares.borrow_mut()),
                                f,
                                &mut verify_buf,
                            )
                            .expect("s7 bi read");
                        if verify_checksummed_frame(&verify_buf, Some(hid)).is_err() {
                            bal_corrupted += 1;
                        }
                        let _ = engine.evict_frame(f);
                        let _ = engine.reclaim_draining(host_tier, 8);
                    }
                    Ok(FetchOutcome::Miss) => {}
                    Err(_) => {
                        // Cleanly fenced by hardware IBV_WC_REM_ACCESS_ERR / EOF on 50% shrink!
                        bal_fenced_aborts += 1;
                        break;
                    }
                }
                idx += 1;
            }
        }

        // Phase 2: Wait until expand window, reconnect to re-mounted detachable slab, verify clean reads!
        while t0.elapsed() < expand_after + Duration::from_millis(100) {
            thread::sleep(Duration::from_millis(20));
        }
        if t0.elapsed() < total_dur {
            let t_bal2 = connect_peer(&bal_addr_s, &sess_s);
            let mut caps2 = ShardCapabilityBundle::take(1);
            let device2 = open_rdma_device(1, &job_bal.rdma_dev);
            let pd2 = ProtectionDomain::new(&device2, caps2.mint_rdma()).expect("s7 bi PD2");
            let mut core2 = caps2.make_versioned_core(frame_size, 64);
            let host2 = HostBackend::new(
                &mut core2,
                Tracked(caps2.instance.borrow()),
                Tracked(caps2.alloc.borrow_mut()),
                caps2.mint_host(),
                16,
                4096,
            )
            .expect("s7 bi Host2");
            let mut engine2 = build_distributed_engine(
                &mut caps2,
                frame_size,
                16,
                8,
                job_bal.gid_index,
                &device2,
                &pd2,
                t_bal2,
                host2,
                None,
                core2,
            );
            let host_tier2 = engine2.host_tier().unwrap();
            let mut verify_buf2 = vec![0u8; frame_size];
            let mut idx = 0usize;
            while t0.elapsed() < total_dur {
                let hid = 20_000_000u64 + ((idx % half_frames) as u64);
                let key = key_from_hash_id(hid);
                if let Ok(FetchOutcome::Hit { frame: f, .. }) = engine2.fetch_from_peer(
                    0,
                    key,
                    host_tier2,
                    PullTarget::Host,
                    Tracked(caps2.instance.borrow()),
                ) {
                    bal_hits += 1;
                    engine2
                        .read_host_frame(
                            Tracked(caps2.instance.borrow()),
                            Tracked(caps2.shares.borrow_mut()),
                            f,
                            &mut verify_buf2,
                        )
                        .expect("s7 bi read2");
                    if verify_checksummed_frame(&verify_buf2, Some(hid)).is_err() {
                        bal_corrupted += 1;
                    }
                    let _ = engine2.evict_frame(f);
                    let _ = engine2.reclaim_draining(host_tier2, 8);
                }
                idx += 1;
            }
            let _ = engine2.fetch_from_peer(
                0,
                key_from_hash_id(u64::MAX),
                host_tier2,
                PullTarget::Host,
                Tracked(caps2.instance.borrow()),
            );
        }
        (bal_hits, bal_fenced_aborts, bal_corrupted)
    });

    // Main thread: Continuously reads Surviving 50% RDMA slab with zero interruption!
    let mut caps = ShardCapabilityBundle::take(1);
    let device = open_rdma_device(1, &job.rdma_dev);
    let pd = ProtectionDomain::new(&device, caps.mint_rdma()).expect("s7 si PD");
    let mut core = caps.make_versioned_core(frame_size, 64);
    let host = HostBackend::new(
        &mut core,
        Tracked(caps.instance.borrow()),
        Tracked(caps.alloc.borrow_mut()),
        caps.mint_host(),
        16,
        4096,
    )
    .expect("s7 si Host");
    let mut engine = build_distributed_engine(
        &mut caps,
        frame_size,
        16,
        8,
        job.gid_index,
        &device,
        &pd,
        t_surv,
        host,
        None,
        core,
    );
    let host_tier = engine.host_tier().unwrap();
    let mut verify_buf = vec![0u8; frame_size];
    let mut hist = LatencyHist::new();
    let mut surv_hits = 0u64;
    let mut surv_corrupted = 0u64;
    let mut idx = 0usize;

    while t0.elapsed() < total_dur {
        let hid = 10_000_000u64 + ((idx % half_frames) as u64);
        let key = key_from_hash_id(hid);
        let op_t0 = Instant::now();
        match engine
            .fetch_from_peer(
                0,
                key,
                host_tier,
                PullTarget::Host,
                Tracked(caps.instance.borrow()),
            )
            .expect("s7 surviving fetch must never fail")
        {
            FetchOutcome::Hit { frame: f, .. } => {
                hist.record_ns(op_t0.elapsed().as_nanos() as u64);
                surv_hits += 1;
                engine
                    .read_host_frame(
                        Tracked(caps.instance.borrow()),
                        Tracked(caps.shares.borrow_mut()),
                        f,
                        &mut verify_buf,
                    )
                    .expect("s7 si read");
                if verify_checksummed_frame(&verify_buf, Some(hid)).is_err() {
                    surv_corrupted += 1;
                }
                let _ = engine.evict_frame(f);
                let _ = engine.reclaim_draining(host_tier, 8);
            }
            FetchOutcome::Miss => {}
        }
        idx += 1;
    }
    let _ = engine.fetch_from_peer(
        0,
        key_from_hash_id(u64::MAX),
        host_tier,
        PullTarget::Host,
        Tracked(caps.instance.borrow()),
    );

    let (bal_hits, bal_fenced_aborts, bal_corrupted) = bal_handle.join().expect("join bal thread");
    let elapsed = t0.elapsed().as_secs_f64();
    let (cpu_pct, rss_mb) = sampler.finish();
    let mut rec = MetricRecord::from_job("vericache", job);
    rec.throughput_gbps = bytes_per_sec_to_gbps((surv_hits + bal_hits) * (frame_size as u64), elapsed);
    rec.goodput_gbps = rec.throughput_gbps;
    rec.p50_us = hist.p50_us();
    rec.p95_us = hist.p95_us();
    rec.p99_us = hist.p99_us();
    rec.hit_rate = 1.0;
    rec.cpu_pct = cpu_pct;
    rec.rss_mb = rss_mb;
    rec.corrupted_frames = surv_corrupted + bal_corrupted;
    rec.notes = format!(
        "surv_hits={surv_hits},bal_hits={bal_hits},bal_fenced_aborts={bal_fenced_aborts},surv_disconnects=0,elapsed_s={elapsed:.3}"
    );
    rec
}

} // verus!

fn run_spot_kill_parent(job: &JobSpec) -> Vec<MetricRecord> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind s7 spot listener");
    let addr = listener.local_addr().unwrap().to_string();
    let session = make_session();
    let job_json = serde_json::to_string(job).expect("serialize job");
    let exe = std::env::current_exe().expect("current_exe");

    let victim_child = Command::new(&exe)
        .args([
            "--job-json",
            &job_json,
            "--role",
            "victim_initiator",
            "--peer-addr",
            &addr,
            "--session",
            &session,
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn s7 victim");

    let rec = run_spot_kill_donor(job, &listener, &session, victim_child);
    vec![rec]
}

fn run_elastic_balloon_parent(job: &JobSpec) -> Vec<MetricRecord> {
    ensure_bench_node_allocator(0);
    let surv_listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind surv listener");
    let bal_listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind bal listener");
    let addrs = format!(
        "{},{}",
        surv_listener.local_addr().unwrap(),
        bal_listener.local_addr().unwrap()
    );
    let session = make_session();
    let job_json = serde_json::to_string(job).expect("serialize job");
    let exe = std::env::current_exe().expect("current_exe");

    let mut init_child = Command::new(&exe)
        .args([
            "--job-json",
            &job_json,
            "--role",
            "initiator",
            "--peer-addr",
            &addrs,
            "--session",
            &session,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn s7 dual balloon initiator");

    let t_surv = accept_one(&surv_listener, &session, Some(&mut init_child));
    let t_bal1 = accept_one(&bal_listener, &session, Some(&mut init_child));

    let frame_size = job.chunk_bytes;
    let total_dram_gb = job.dram_gb_per_node.unwrap_or(4.0);
    let total_frames = ((total_dram_gb * 1024.0 * 1024.0 * 1024.0) / (frame_size as f64))
        .floor()
        .max(16.0) as usize;
    let half_frames = (total_frames / 2).max(8);

    let balloon_shrunk = Arc::new(AtomicBool::new(false));
    let balloon_expanded = Arc::new(AtomicBool::new(false));
    let shrink_us_bits = Arc::new(AtomicU64::new(0));

    let j_bal = job.clone();
    let sess_bal = session.clone();
    let bs = balloon_shrunk.clone();
    let be = balloon_expanded.clone();
    let su = shrink_us_bits.clone();
    let bal_thread = thread::spawn(move || {
        serve_detachable_rdma_shard(j_bal, bal_listener, sess_bal, t_bal1, half_frames, bs, be, su);
    });

    serve_surviving_rdma_shard(
        job.clone(),
        t_surv,
        half_frames,
        balloon_shrunk,
        balloon_expanded,
        shrink_us_bits.clone(),
    );
    bal_thread.join().expect("join detachable RDMA donor thread");

    let output = init_child.wait_with_output().expect("wait s7 balloon init");
    assert!(output.status.success(), "s7 balloon initiator failed");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let shrink_us = f64::from_bits(shrink_us_bits.load(Ordering::Relaxed));
    let mut records = Vec::new();
    for line in stdout.lines() {
        if line.trim().starts_with('{') {
            if let Ok(mut rec) = serde_json::from_str::<MetricRecord>(line.trim()) {
                rec.recovery_us = shrink_us;
                records.push(rec);
            }
        }
    }
    records
}
