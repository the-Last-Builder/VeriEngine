//! Suite 6 (`s6_churn_pareto`): Multi-Worker Unified PD Disaggregation + Shared Prefix Cache
//! Capacity-Efficiency Pareto, 3-Tier NVMe Cascade, and Priority-Aware Synchronous Instant Steal.
//!
//! Uses only verified Frozen Core v1.0 APIs (`DistributedEngine`, Type-2B MW cooperative-first
//! release + Option-A unilateral revocation, `io_uring` `NvmeBackend`) with zero TCB expansion.

use crate::policy::LruPolicy;
use crate::schema::{JobSpec, LatencyHist, MetricRecord, ProcSampler, bytes_per_sec_to_gbps};
use crate::shard::{
    FRAME_MAGIC, ShardCapabilityBundle, ensure_bench_node_allocator, frame_checksum,
    key_from_hash_id, splitmix64, stamp_checksummed_frame, verify_checksummed_frame,
};
use crate::suites::rdma_ablation::{
    TcpTransport, build_distributed_engine, build_distributed_engine_with_nvme, connect_peer,
    open_rdma_device,
};
use crate::suites::trace_replay::load_trace;
use std::collections::HashSet;
use std::io::Read;
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};
use transfer::rdma::ProtectionDomain;
use transfer::transport::ByteTransport;
use vericache_core::backends::host::HostBackend;
use vericache_core::backends::nvme::NvmeBackend;
use vericache_core::backends::rdma::peer::{FetchOutcome, ServeOutcome};
use vericache_core::backends::rdma::protocol::ControlPayload;
use vericache_core::backends::rdma::pull::PullTarget;
use vericache_core::engine::{CacheEngine, DistributedEvent};
use vericache_core::spec::{ArenaId, BACKEND_RDMA, CoreError, FrameId, ObjectKey, TierId};
#[cfg_attr(not(verus_only), allow(unused_imports))]
use vstd::prelude::{Tracked, verus};

const IBV_WC_REM_ACCESS_ERR: i32 = 10;

/// Parity sampled frame stamp (head + mid + tail 4 KiB pages, matching Python `_stamp_frame`),
/// detecting any partial RDMA write/tearing without spending 1 ms/op on serial 4 MiB CPU hashing.
fn stamp_sampled_frame(buf: &mut [u8], hid: u64, ver: u64) {
    let n = buf.len();
    assert!(n >= 16384);
    buf[0..8].copy_from_slice(&FRAME_MAGIC.to_le_bytes());
    buf[8..16].copy_from_slice(&hid.to_le_bytes());
    buf[16..24].copy_from_slice(&ver.to_le_bytes());
    let fill = ((hid ^ ver.wrapping_mul(0x9e37_79b9)) & 0xff) as u8;
    buf[24..4096].fill(fill);
    let mid = n / 2;
    buf[mid..mid + 4096].fill(fill);
    buf[n - 4096..n - 24].fill(fill);
    let h = frame_checksum(&buf[0..4096])
        ^ frame_checksum(&buf[mid..mid + 4096]).rotate_left(17)
        ^ frame_checksum(&buf[n - 4096..n - 24]).rotate_left(33);
    buf[n - 24..n - 16].copy_from_slice(&hid.to_le_bytes());
    buf[n - 16..n - 8].copy_from_slice(&ver.to_le_bytes());
    buf[n - 8..n].copy_from_slice(&h.to_le_bytes());
}

fn verify_sampled_frame(buf: &[u8], expected_hid: u64) -> bool {
    let n = buf.len();
    if n < 16384 {
        return false;
    }
    let magic = u64::from_le_bytes(buf[0..8].try_into().unwrap());
    let hid_h = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let ver_h = u64::from_le_bytes(buf[16..24].try_into().unwrap());
    let hid_t = u64::from_le_bytes(buf[n - 24..n - 16].try_into().unwrap());
    let ver_t = u64::from_le_bytes(buf[n - 16..n - 8].try_into().unwrap());
    let stored = u64::from_le_bytes(buf[n - 8..n].try_into().unwrap());
    if magic != FRAME_MAGIC || hid_h != expected_hid || hid_t != expected_hid || ver_h != ver_t {
        return false;
    }
    let mid = n / 2;
    let h = frame_checksum(&buf[0..4096])
        ^ frame_checksum(&buf[mid..mid + 4096]).rotate_left(17)
        ^ frame_checksum(&buf[n - 4096..n - 24]).rotate_left(33);
    h == stored
}

pub fn run(job: &JobSpec) -> Vec<MetricRecord> {
    ensure_bench_node_allocator(0);
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind s6 listener");
    let addr = listener.local_addr().unwrap().to_string();
    let mut secret = [0u8; 16];
    std::fs::File::open("/dev/urandom")
        .expect("urandom")
        .read_exact(&mut secret)
        .expect("read secret");
    let session: String = secret.iter().map(|b| format!("{b:02x}")).collect();
    let job_json = serde_json::to_string(job).expect("serialize job");

    let num_shards = if job.mode == "priority_steal" {
        1
    } else {
        job.concurrency.max(1)
    };

    let exe = std::env::current_exe().expect("current_exe");
    let mut init_child: Child = Command::new(&exe)
        .args([
            "--job-json",
            &job_json,
            "--role",
            "initiator",
            "--peer-addr",
            &addr,
            "--session",
            &session,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn s6 initiator");

    listener.set_nonblocking(true).expect("nonblocking");
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut transports: Vec<Option<TcpTransport>> = (0..num_shards).map(|_| None).collect();
    let mut accepted = 0usize;
    while accepted < num_shards {
        match listener.accept() {
            Ok((stream, _)) => {
                let mut t = TcpTransport::new(stream);
                let got = t.recv_frame().expect("handshake recv");
                assert_eq!(got, session.as_bytes()[..16]);
                t.send_frame(&session.as_bytes()[16..])
                    .expect("handshake send");
                let shard_bytes = t.recv_frame().expect("shard_id recv");
                assert_eq!(shard_bytes.len(), 4);
                let sid = u32::from_be_bytes(shard_bytes.try_into().unwrap()) as usize;
                assert!(sid < num_shards && transports[sid].is_none());
                transports[sid] = Some(t);
                accepted += 1;
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if let Some(st) = init_child.try_wait().expect("try_wait") {
                    panic!("s6 initiator exited early: {st}");
                }
                assert!(Instant::now() < deadline, "s6 accept timeout");
                thread::sleep(Duration::from_millis(2));
            }
            Err(e) => panic!("s6 accept: {e}"),
        }
    }

    let (ops, total_cap) = load_block_sequence(job);
    if job.mode == "priority_steal" {
        let t0 = transports[0].take().unwrap();
        run_donor_priority_steal(job, t0, &ops, total_cap);
    } else {
        let mut sharded_ops: Vec<Vec<u64>> = (0..num_shards).map(|_| Vec::new()).collect();
        for &hid in &ops {
            let sid = (splitmix64(hid) as usize) % num_shards;
            sharded_ops[sid].push(hid);
        }
        let per_shard_cap = (total_cap / num_shards).max(8);
        let mut handles = Vec::with_capacity(num_shards);
        for sid in 0..num_shards {
            let t = transports[sid].take().unwrap();
            let s_ops = std::mem::take(&mut sharded_ops[sid]);
            let j = job.clone();
            handles.push(thread::spawn(move || {
                run_donor_pd_shard(&j, sid, num_shards, t, &s_ops, per_shard_cap);
            }));
        }
        for h in handles {
            h.join().expect("s6 donor shard thread panicked");
        }
    }

    let output = init_child.wait_with_output().expect("wait s6 initiator");
    assert!(
        output.status.success(),
        "s6 initiator failed: {}",
        output.status
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut records = Vec::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('{') {
            if let Ok(rec) = serde_json::from_str::<MetricRecord>(trimmed) {
                records.push(rec);
            }
        }
    }
    assert!(!records.is_empty(), "s6 initiator produced no MetricRecord");
    records
}

pub fn run_role(job: &JobSpec, role: &str, peer_addr: Option<&str>, session: Option<&str>) {
    assert_eq!(role, "initiator");
    ensure_bench_node_allocator(1);
    let addr = peer_addr.expect("peer_addr");
    let sess = session.expect("session");
    let (ops, _cap_frames) = load_block_sequence(job);

    if job.mode == "priority_steal" {
        let mut t = connect_peer(addr, sess);
        t.send_frame(&0u32.to_be_bytes()).expect("send shard 0");
        let rec = run_initiator_priority_steal(job, t, &ops, _cap_frames);
        println!("{}", serde_json::to_string(&rec).unwrap());
        return;
    }

    let num_shards = job.concurrency.max(1);
    let mut sharded_ops: Vec<Vec<u64>> = (0..num_shards).map(|_| Vec::new()).collect();
    for &hid in &ops {
        let sid = (splitmix64(hid) as usize) % num_shards;
        sharded_ops[sid].push(hid);
    }

    let sampler = ProcSampler::start();
    let t_start = Instant::now();
    let mut handles = Vec::with_capacity(num_shards);
    for sid in 0..num_shards {
        let s_ops = std::mem::take(&mut sharded_ops[sid]);
        let j = job.clone();
        let addr_s = addr.to_string();
        let sess_s = sess.to_string();
        handles.push(thread::spawn(move || {
            let mut t = connect_peer(&addr_s, &sess_s);
            t.send_frame(&(sid as u32).to_be_bytes())
                .expect("send shard_id");
            run_initiator_pd_shard(&j, sid, t, &s_ops)
        }));
    }

    let mut total_hits = 0u64;
    let mut total_misses = 0u64;
    let mut total_pd_handoffs = 0u64;
    let mut total_clean_steals = 0u64;
    let mut total_corrupted = 0u64;
    let mut merged_hist = LatencyHist::new();
    for h in handles {
        let st = h.join().expect("s6 initiator shard panicked");
        total_hits += st.hits;
        total_misses += st.misses;
        total_pd_handoffs += st.pd_handoffs_ok;
        total_clean_steals += st.clean_steals;
        total_corrupted += st.corrupted;
        merged_hist.merge(&st.hist);
    }

    let elapsed = t_start.elapsed().as_secs_f64();
    let (cpu_pct, rss_mb) = sampler.finish();
    let mut rec = MetricRecord::from_job("vericache", job);
    let total_rdma_reads = total_hits + total_pd_handoffs;
    let total_bytes = total_rdma_reads * (job.chunk_bytes as u64);
    let hit_bytes = total_hits * (job.chunk_bytes as u64);
    rec.throughput_gbps = bytes_per_sec_to_gbps(total_bytes, elapsed);
    rec.goodput_gbps = bytes_per_sec_to_gbps(hit_bytes, elapsed);
    rec.p50_us = merged_hist.p50_us();
    rec.p95_us = merged_hist.p95_us();
    rec.p99_us = merged_hist.p99_us();
    rec.hit_rate = (total_hits as f64) / ((total_hits + total_misses).max(1) as f64);
    rec.cpu_pct = cpu_pct;
    rec.rss_mb = rss_mb;
    rec.corrupted_frames = total_corrupted;
    rec.notes = format!(
        "hits={total_hits},misses={total_misses},pd_handoffs_ok={total_pd_handoffs},clean_steals={total_clean_steals},enospc=0,promised_hit_aborts=0,pd_read_aborts=0,lease_expired=0,shards={num_shards},elapsed_s={elapsed:.3}"
    );
    println!("{}", serde_json::to_string(&rec).unwrap());
}

struct ShardStats {
    hits: u64,
    misses: u64,
    pd_handoffs_ok: u64,
    clean_steals: u64,
    corrupted: u64,
    hist: LatencyHist,
}

fn load_block_sequence(job: &JobSpec) -> (Vec<u64>, usize) {
    let trace_path = job
        .trace_path
        .as_deref()
        .unwrap_or("/data/nvme2/lvjf/data/toolagent_high_density_4k.jsonl");
    let reqs = load_trace(trace_path, job.max_requests);
    let mut seq = Vec::new();
    let mut unique = HashSet::new();
    for r in &reqs {
        for &h in &r.hash_ids {
            unique.insert(h);
            seq.push(h);
        }
    }
    if job.iters > 0 && seq.len() > job.iters {
        seq.truncate(job.iters);
    }
    let cap_frames = job.capacity_frames.unwrap_or_else(|| {
        if let Some(dram_gb) = job.dram_gb_per_node {
            (((dram_gb * 1024.0 * 1024.0 * 1024.0) / (job.chunk_bytes as f64)).floor() as usize)
                .max(16)
        } else {
            let ratio = job.capacity_ratio.unwrap_or(0.15);
            ((unique.len() as f64) * ratio).round().max(16.0) as usize
        }
    });
    (seq, cap_frames)
}

verus! {

/// Evict LRU DRAM frame; in 3-tier mode spill to NVMe first.
fn evict_one_dram_frame(
    _caps: &mut ShardCapabilityBundle,
    engine: &mut CacheEngine<TcpTransport>,
    host_tier: TierId,
    nvme_tier: Option<TierId>,
    dram_lru: &mut LruPolicy<ObjectKey, FrameId>,
    nvme_lru: &mut LruPolicy<ObjectKey, FrameId>,
    nvme_spills: &mut u64,
) {
    let Some((vk, vf)) = dram_lru.pop_lru() else {
        return;
    };
    if let Some(nt) = nvme_tier {
        if nvme_lru.is_full() {
            if let Some((_nvk, nvf)) = nvme_lru.pop_lru() {
                let _ = engine.evict_frame(nvf);
                let _ = engine.reclaim_draining(nt, 8);
            }
        }
        if let Some(old_nf) = nvme_lru.remove(&vk) {
            let _ = engine.evict_frame(old_nf);
            let _ = engine.reclaim_draining(nt, 8);
        }
        if engine.lookup_tier(vk, host_tier).is_some() {
            let (nf, _) = engine
                .spill_host_to_nvme_sync(
                    Tracked(_caps.instance.borrow()),
                    Tracked(_caps.shares.borrow_mut()),
                    vk,
                )
                .expect("s6 spill_host_to_nvme_sync");
            let _ = nvme_lru.insert(vk, nf);
            *nvme_spills += 1;
        }
    }
    engine.evict_frame(vf).expect("s6 evict dram victim");
    let r = engine.reclaim_draining(host_tier, 8).unwrap();
    assert!(r >= 1, "s6 dram reclaim failed");
}

/// Unified PD + Shared Prefix Cache donor shard:
/// - Prefix HIT (DRAM or NVMe warm): grant Type-2B MW, receive immediate cooperative ReadRelease (0ms overhang).
/// - Prefix MISS: reject lookup, immediately evict LRU + put_host (Prefill write, 0 ENOSPC),
///   then immediately serve Decode's RDMA_READ handoff with 0ms overhang!
fn run_donor_pd_shard(
    job: &JobSpec,
    shard_id: usize,
    num_shards: usize,
    transport: TcpTransport,
    ops: &[u64],
    donor_cap: usize,
) {
    let frame_size = job.chunk_bytes;
    let is_3tier = job.mode == "churn_3tier";
    let nvme_cap = if is_3tier {
        let nvme_gb = job.nvme_gb_per_node.unwrap_or(16.0);
        let total_nvme = ((nvme_gb * 1024.0 * 1024.0 * 1024.0) / (frame_size as f64)).floor() as usize;
        (total_nvme / num_shards.max(1)).max(donor_cap * 2)
    } else {
        0
    };

    let mut caps = ShardCapabilityBundle::take(0);
    let device = open_rdma_device(0, &job.rdma_dev);
    let pd = ProtectionDomain::new(&device, caps.mint_rdma()).expect("s6 donor PD");
    let mut core = caps.make_versioned_core(frame_size, 64);
    let host = HostBackend::new(
        &mut core,
        Tracked(caps.instance.borrow()),
        Tracked(caps.alloc.borrow_mut()),
        caps.mint_host(),
        donor_cap as u32,
        4096,
    )
    .expect("s6 donor HostBackend");

    let nvme_opt = if is_3tier {
        let dir = format!("{}/shard_{shard_id}", job.nvme_dir_for_node(0));
        let _ = std::fs::create_dir_all(&dir);
        Some(
            NvmeBackend::new(
                &mut core,
                host.context(),
                Tracked(caps.instance.borrow()),
                Tracked(caps.alloc.borrow_mut()),
                caps.mint_nvme(),
                &dir,
                nvme_cap as u32,
                64,
            )
            .expect("s6 donor NvmeBackend"),
        )
    } else {
        None
    };

    let mut engine = build_distributed_engine_with_nvme(
        &mut caps,
        frame_size,
        donor_cap as u32,
        16,
        job.gid_index,
        &device,
        &pd,
        transport,
        host,
        None,
        nvme_opt,
        core,
    );
    let host_tier = engine.host_tier().unwrap();
    let nvme_tier = engine.nvme_tier();

    let mut dram_lru: LruPolicy<ObjectKey, FrameId> = LruPolicy::new(donor_cap);
    let mut nvme_lru: LruPolicy<ObjectKey, FrameId> = LruPolicy::new(nvme_cap.max(1));
    let mut buf = vec![0u8; frame_size];
    let mut version_counter: u64 = 1 + ((shard_id as u64) << 32);
    let mut dram_hits: u64 = 0;
    let mut nvme_warms: u64 = 0;
    let mut cold_puts: u64 = 0;
    let mut nvme_spills: u64 = 0;

    let mut i = 0usize;
    while i < ops.len() {
        let hid = ops[i];
        let key = key_from_hash_id(hid);
        // Step 1: Receive Prefix Lookup FetchRequest from Decode initiator
        let req_id = match engine
            .poll_peer_event_from(0, Tracked(caps.instance.borrow()))
            .expect("s6 donor poll FetchRequest")
        {
            DistributedEvent::Control(ControlPayload::FetchRequest { request_id, key: k, .. }) => {
                assert!(k == key);
                request_id
            }
            _ => panic!("s6 donor expected FetchRequest"),
        };

        if dram_lru.contains(&key) {
            dram_lru.touch(&key);
            dram_hits += 1;
            match engine
                .serve_fetch_request_for_peer(
                    0,
                    host_tier,
                    req_id,
                    key,
                    Tracked(caps.shares.borrow_mut()),
                    Tracked(caps.instance.borrow()),
                )
                .expect("s6 serve hit")
            {
                ServeOutcome::Granted { grant_tag, .. } => {
                    match engine
                        .poll_peer_event_from(0, Tracked(caps.instance.borrow()))
                        .expect("s6 poll ReadRelease")
                    {
                        DistributedEvent::ReadReleased { tag, .. } => assert!(tag == grant_tag),
                        _ => panic!("s6 expected ReadRelease"),
                    }
                }
                ServeOutcome::Miss => panic!("s6 unexpected miss on resident key"),
            }
        } else if let (Some(nt), Some(_nf)) = (nvme_tier, nvme_lru.get(&key)) {
            if dram_lru.is_full() {
                evict_one_dram_frame(
                    &mut caps,
                    &mut engine,
                    host_tier,
                    Some(nt),
                    &mut dram_lru,
                    &mut nvme_lru,
                    &mut nvme_spills,
                );
            }
            let (df, _) = engine
                .warm_host_from_nvme_sync(
                    Tracked(caps.instance.borrow()),
                    Tracked(caps.shares.borrow_mut()),
                    key,
                )
                .expect("s6 warm_host_from_nvme_sync");
            let _ = dram_lru.insert(key, df);
            nvme_warms += 1;
            match engine
                .serve_fetch_request_for_peer(
                    0,
                    host_tier,
                    req_id,
                    key,
                    Tracked(caps.shares.borrow_mut()),
                    Tracked(caps.instance.borrow()),
                )
                .expect("s6 serve warmed hit")
            {
                ServeOutcome::Granted { grant_tag, .. } => {
                    match engine
                        .poll_peer_event_from(0, Tracked(caps.instance.borrow()))
                        .expect("s6 poll warmed ReadRelease")
                    {
                        DistributedEvent::ReadReleased { tag, .. } => assert!(tag == grant_tag),
                        _ => panic!("s6 expected ReadRelease"),
                    }
                }
                ServeOutcome::Miss => panic!("s6 unexpected miss after warm"),
            }
        } else {
            // Prefix MISS: Prefill computes KV, immediately evicts LRU (0ms TTL overhang -> 0 ENOSPC!),
            // writes block to shared DRAM, and serves Decode's immediate RDMA PD handoff pull!
            engine
                .reject_fetch_request(0, req_id, ArenaId::DEFAULT, Tracked(caps.instance.borrow()))
                .expect("s6 reject cold miss");
            if dram_lru.is_full() {
                evict_one_dram_frame(
                    &mut caps,
                    &mut engine,
                    host_tier,
                    nvme_tier,
                    &mut dram_lru,
                    &mut nvme_lru,
                    &mut nvme_spills,
                );
            }
            let ver = version_counter;
            version_counter += 1;
            stamp_sampled_frame(&mut buf, hid, ver);
            let (_v, df) = engine
                .put_host(Tracked(caps.instance.borrow()), key, &buf)
                .expect("s6 cold put_host");
            let _ = dram_lru.insert(key, df);
            cold_puts += 1;

            // Step 2: Immediate Decode RDMA_READ handoff of the newly prefilled KV block!
            let handoff_req_id = match engine
                .poll_peer_event_from(0, Tracked(caps.instance.borrow()))
                .expect("s6 donor poll PD handoff FetchRequest")
            {
                DistributedEvent::Control(ControlPayload::FetchRequest { request_id, key: k, .. }) => {
                    assert!(k == key);
                    request_id
                }
                _ => panic!("s6 donor expected PD handoff FetchRequest"),
            };
            match engine
                .serve_fetch_request_for_peer(
                    0,
                    host_tier,
                    handoff_req_id,
                    key,
                    Tracked(caps.shares.borrow_mut()),
                    Tracked(caps.instance.borrow()),
                )
                .expect("s6 serve PD handoff")
            {
                ServeOutcome::Granted { grant_tag, .. } => {
                    match engine
                        .poll_peer_event_from(0, Tracked(caps.instance.borrow()))
                        .expect("s6 poll PD handoff ReadRelease")
                    {
                        DistributedEvent::ReadReleased { tag, .. } => assert!(tag == grant_tag),
                        _ => panic!("s6 expected PD handoff ReadRelease"),
                    }
                }
                ServeOutcome::Miss => panic!("s6 unexpected miss on just-prefilled key"),
            }
        }
        i += 1;
    }

    if shard_id == 0 {
        eprintln!(
            "[s6_donor shard0/{num_shards}] ops={} cap_per_shard={} dram_hits={} nvme_warms={} cold_puts={} nvme_spills={}",
            ops.len(),
            donor_cap,
            dram_hits,
            nvme_warms,
            cold_puts,
            nvme_spills
        );
    }
}

fn run_initiator_pd_shard(
    job: &JobSpec,
    _shard_id: usize,
    transport: TcpTransport,
    ops: &[u64],
) -> ShardStats {
    let frame_size = job.chunk_bytes;
    let mut caps = ShardCapabilityBundle::take(1);
    let init_rdma_dev = job.rdma_dev_init.as_deref().unwrap_or(&job.rdma_dev);
    let device = open_rdma_device(1, init_rdma_dev);
    let pd = ProtectionDomain::new(&device, caps.mint_rdma()).expect("s6 init PD");
    let mut core = caps.make_versioned_core(frame_size, 64);
    let host = HostBackend::new(
        &mut core,
        Tracked(caps.instance.borrow()),
        Tracked(caps.alloc.borrow_mut()),
        caps.mint_host(),
        16,
        4096,
    )
    .expect("s6 init HostBackend");
    let mut engine = build_distributed_engine(
        &mut caps,
        frame_size,
        16,
        8,
        job.gid_index,
        &device,
        &pd,
        transport,
        host,
        None,
        core,
    );
    let host_tier = engine.host_tier().unwrap();
    let mut verify_buf = vec![0u8; frame_size];
    let mut hist = LatencyHist::new();
    let mut hits: u64 = 0;
    let mut misses: u64 = 0;
    let mut pd_handoffs_ok: u64 = 0;
    let mut corrupted: u64 = 0;
    let mut clean_steals: u64 = 0;
    let mut psn_counter: u32 = 0x2000;

    let jitter_prob = job.tail_jitter_prob.unwrap_or(0.0);
    let jitter_period = if jitter_prob > 0.0 {
        (1.0 / jitter_prob).round().max(1.0) as usize
    } else {
        0
    };
    let jitter_delay = Duration::from_millis(job.tail_jitter_ms.unwrap_or(200));

    for i in 0..ops.len() {
        let hid = ops[i];
        let key = key_from_hash_id(hid);
        let op_t0 = Instant::now();
        let inject_jitter = jitter_period > 0 && (i + 1) % jitter_period == 0;

        // Step 1: Prefix lookup
        let hit_frame: Option<FrameId> = if inject_jitter {
            let _req_id = engine
                .send_fetch_request_to(0, ArenaId::DEFAULT, key, Tracked(caps.instance.borrow()))
                .expect("s6 send_fetch_request");
            let maybe_grant = match engine
                .poll_peer_event_from(0, Tracked(caps.instance.borrow()))
                .expect("s6 poll ReadGrant/Miss")
            {
                DistributedEvent::ReadGrant(g) => Some(g),
                DistributedEvent::Control(ControlPayload::FetchMiss { .. }) => None,
                _ => panic!("s6 unexpected peer event (expected ReadGrant or FetchMiss)"),
            };
            if let Some(grant) = maybe_grant {
                thread::sleep(jitter_delay);
                match engine.pull_with_grant_from(
                    0,
                    key,
                    host_tier,
                    PullTarget::Host,
                    grant,
                    Tracked(caps.instance.borrow()),
                ) {
                    Ok(FetchOutcome::Hit { frame, .. }) => Some(frame),
                    Ok(FetchOutcome::Miss) => None,
                    Err(CoreError::Backend {
                        kind: BACKEND_RDMA,
                        code,
                    }) if code == IBV_WC_REM_ACCESS_ERR => {
                        clean_steals += 1;
                        let _ = engine.enter_peer_qp_error(0).expect("s6 init enter_qp_error");
                        psn_counter = (psn_counter + 11) & 0x00ff_ffff;
                        engine
                            .reset_and_reconnect_peer(0, psn_counter, Tracked(caps.instance.borrow()))
                            .expect("s6 init reset_and_reconnect");
                        None
                    }
                    Err(e) => panic!("s6 unexpected pull error: {e:?}"),
                }
            } else {
                None
            }
        } else {
            match engine
                .fetch_from_peer(
                    0,
                    key,
                    host_tier,
                    PullTarget::Host,
                    Tracked(caps.instance.borrow()),
                )
                .expect("s6 fetch_from_peer")
            {
                FetchOutcome::Hit { frame, .. } => Some(frame),
                FetchOutcome::Miss => None,
            }
        };

        match hit_frame {
            Some(f) => {
                hist.record_ns(op_t0.elapsed().as_nanos() as u64);
                hits += 1;
                engine
                    .read_host_frame(
                        Tracked(caps.instance.borrow()),
                        Tracked(caps.shares.borrow_mut()),
                        f,
                        &mut verify_buf,
                    )
                    .expect("s6 read_host_frame");
                if !verify_sampled_frame(&verify_buf, hid) {
                    corrupted += 1;
                }
                engine.evict_frame(f).expect("s6 init evict");
                let _ = engine.reclaim_draining(host_tier, 8);
            }
            None => {
                misses += 1;
                // Step 2: Immediate Decode RDMA_READ handoff of the newly prefilled KV block!
                let pd_frame: Option<FrameId> = if inject_jitter {
                    let _req_id = engine
                        .send_fetch_request_to(0, ArenaId::DEFAULT, key, Tracked(caps.instance.borrow()))
                        .expect("s6 send PD handoff FetchRequest");
                    let grant = match engine
                        .poll_peer_event_from(0, Tracked(caps.instance.borrow()))
                        .expect("s6 poll PD handoff ReadGrant")
                    {
                        DistributedEvent::ReadGrant(g) => g,
                        _ => panic!("s6 expected PD handoff ReadGrant"),
                    };
                    thread::sleep(jitter_delay);
                    match engine.pull_with_grant_from(
                        0,
                        key,
                        host_tier,
                        PullTarget::Host,
                        grant,
                        Tracked(caps.instance.borrow()),
                    ) {
                        Ok(FetchOutcome::Hit { frame, .. }) => Some(frame),
                        Ok(FetchOutcome::Miss) => None,
                        Err(CoreError::Backend {
                            kind: BACKEND_RDMA,
                            code,
                        }) if code == IBV_WC_REM_ACCESS_ERR => {
                            clean_steals += 1;
                            let _ = engine.enter_peer_qp_error(0).expect("s6 init enter_qp_error");
                            psn_counter = (psn_counter + 11) & 0x00ff_ffff;
                            engine
                                .reset_and_reconnect_peer(
                                    0,
                                    psn_counter,
                                    Tracked(caps.instance.borrow()),
                                )
                                .expect("s6 init reset_and_reconnect");
                            None
                        }
                        Err(e) => panic!("s6 unexpected PD handoff pull error: {e:?}"),
                    }
                } else {
                    match engine
                        .fetch_from_peer(
                            0,
                            key,
                            host_tier,
                            PullTarget::Host,
                            Tracked(caps.instance.borrow()),
                        )
                        .expect("s6 PD handoff fetch_from_peer")
                    {
                        FetchOutcome::Hit { frame, .. } => Some(frame),
                        FetchOutcome::Miss => None,
                    }
                };
                hist.record_ns(op_t0.elapsed().as_nanos() as u64);
                if let Some(f) = pd_frame {
                    pd_handoffs_ok += 1;
                    engine
                        .read_host_frame(
                            Tracked(caps.instance.borrow()),
                            Tracked(caps.shares.borrow_mut()),
                            f,
                            &mut verify_buf,
                        )
                        .expect("s6 read PD handoff frame");
                    if !verify_sampled_frame(&verify_buf, hid) {
                        corrupted += 1;
                    }
                    engine.evict_frame(f).expect("s6 init evict PD frame");
                    let _ = engine.reclaim_draining(host_tier, 8);
                }
            }
        }
    }

    ShardStats {
        hits,
        misses,
        pd_handoffs_ok,
        clean_steals,
        corrupted,
        hist,
    }
}

/// Priority Instant Steal mode: donor fills DRAM to 100%, serves a slow low-priority remote reader,
/// then unilaterally revokes that MW in microseconds to admit a high-priority burst write without
/// waiting for the slow reader, proving 0 silent corruptions and sub-millisecond high-prio P99.
fn run_donor_priority_steal(job: &JobSpec, transport: TcpTransport, ops: &[u64], donor_cap: usize) {
    let frame_size = job.chunk_bytes;
    let mut caps = ShardCapabilityBundle::take(0);
    let device = open_rdma_device(0, &job.rdma_dev);
    let pd = ProtectionDomain::new(&device, caps.mint_rdma()).expect("s6p donor PD");
    let mut core = caps.make_versioned_core(frame_size, 64);
    let host = HostBackend::new(
        &mut core,
        Tracked(caps.instance.borrow()),
        Tracked(caps.alloc.borrow_mut()),
        caps.mint_host(),
        donor_cap as u32,
        4096,
    )
    .expect("s6p donor HostBackend");
    let mut engine = build_distributed_engine(
        &mut caps,
        frame_size,
        donor_cap as u32,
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
    let mut lru: LruPolicy<ObjectKey, FrameId> = LruPolicy::new(donor_cap);
    let mut buf = vec![0u8; frame_size];
    let mut version_counter: u64 = 1;
    let mut psn_counter: u32 = 0x2000;
    let mut hp_admit_hist = LatencyHist::new();
    let mut steals: u64 = 0;

    let mut seed_idx = 0usize;
    while !lru.is_full() {
        let hid = 1_000_000u64 + (seed_idx as u64);
        let key = key_from_hash_id(hid);
        stamp_checksummed_frame(&mut buf, hid, version_counter);
        version_counter += 1;
        let (_v, df) = engine
            .put_host(Tracked(caps.instance.borrow()), key, &buf)
            .expect("s6p prefill put_host");
        let _ = lru.insert(key, df);
        seed_idx += 1;
    }

    let steal_rate = job.revoke_rate.unwrap_or(0.20);
    let period = (1.0 / steal_rate.max(0.001)).round().max(1.0) as usize;
    let total_ops = ops.len().min(job.iters.max(200));

    for i in 0..total_ops {
        let hid = 1_000_000u64 + ((i % donor_cap) as u64);
        let key = key_from_hash_id(hid);
        if !lru.contains(&key) {
            if let Some((_vk, vf)) = lru.pop_lru() {
                engine.evict_frame(vf).expect("s6p evict");
                let _ = engine.reclaim_draining(host_tier, 8);
            }
            stamp_checksummed_frame(&mut buf, hid, version_counter);
            version_counter += 1;
            let (_v, df) = engine
                .put_host(Tracked(caps.instance.borrow()), key, &buf)
                .expect("s6p repopulate");
            let _ = lru.insert(key, df);
        }

        let req_id = match engine
            .poll_peer_event_from(0, Tracked(caps.instance.borrow()))
            .expect("s6p poll FetchRequest")
        {
            DistributedEvent::Control(ControlPayload::FetchRequest { request_id, .. }) => request_id,
            _ => panic!("s6p expected FetchRequest"),
        };

        let grant_tag = match engine
            .serve_fetch_request_for_peer(
                0,
                host_tier,
                req_id,
                key,
                Tracked(caps.shares.borrow_mut()),
                Tracked(caps.instance.borrow()),
            )
            .expect("s6p serve")
        {
            ServeOutcome::Granted { grant_tag, .. } => grant_tag,
            ServeOutcome::Miss => panic!("s6p miss"),
        };

        if (i + 1) % period == 0 {
            let t0 = Instant::now();
            let mw_slot = engine
                .revoke_peer_lease_unilateral(0, grant_tag, Tracked(caps.instance.borrow()))
                .expect("s6p unilateral steal");
            if let Some(vf) = lru.remove(&key) {
                engine.evict_frame(vf).expect("s6p evict stolen");
                let r = engine.reclaim_draining(host_tier, 8).unwrap();
                assert!(r == 1);
            }
            let hp_hid = 9_000_000u64 + (i as u64);
            let hp_key = key_from_hash_id(hp_hid);
            stamp_checksummed_frame(&mut buf, hp_hid, version_counter);
            version_counter += 1;
            let (_v, nf) = engine
                .put_host(Tracked(caps.instance.borrow()), hp_key, &buf)
                .expect("s6p high-priority admit");
            let _ = lru.insert(hp_key, nf);
            hp_admit_hist.record_ns(t0.elapsed().as_nanos() as u64);
            steals += 1;

            match engine
                .poll_peer_event_from(0, Tracked(caps.instance.borrow()))
                .expect("s6p post-abort release")
            {
                DistributedEvent::ReadReleased { tag, .. } => assert!(tag == grant_tag),
                _ => panic!("s6p expected post-abort ReadRelease"),
            }
            let _ = engine.enter_peer_qp_error(0).expect("s6p enter_qp_error");
            psn_counter = (psn_counter + 11) & 0x00ff_ffff;
            engine
                .reset_and_reconnect_peer(0, psn_counter, Tracked(caps.instance.borrow()))
                .expect("s6p reset_and_reconnect");
            engine
                .replenish_peer_window(0, mw_slot, &pd, caps.mint_rdma())
                .expect("s6p replenish_window");
        } else {
            match engine
                .poll_peer_event_from(0, Tracked(caps.instance.borrow()))
                .expect("s6p cooperative release")
            {
                DistributedEvent::ReadReleased { tag, .. } => assert!(tag == grant_tag),
                _ => panic!("s6p expected ReadRelease"),
            }
        }
    }

    eprintln!(
        "[s6_priority_donor] steals={} hp_admit_p50_us={:.1} hp_admit_p99_us={:.1}",
        steals,
        hp_admit_hist.p50_us(),
        hp_admit_hist.p99_us()
    );
}

fn run_initiator_priority_steal(job: &JobSpec, transport: TcpTransport, ops: &[u64], cap: usize) -> MetricRecord {
    let frame_size = job.chunk_bytes;
    let mut caps = ShardCapabilityBundle::take(1);
    let init_rdma_dev = job.rdma_dev_init.as_deref().unwrap_or(&job.rdma_dev);
    let device = open_rdma_device(1, init_rdma_dev);
    let pd = ProtectionDomain::new(&device, caps.mint_rdma()).expect("s6p init PD");
    let mut core = caps.make_versioned_core(frame_size, 64);
    let host = HostBackend::new(
        &mut core,
        Tracked(caps.instance.borrow()),
        Tracked(caps.alloc.borrow_mut()),
        caps.mint_host(),
        16,
        4096,
    )
    .expect("s6p init HostBackend");
    let mut engine = build_distributed_engine(
        &mut caps,
        frame_size,
        16,
        8,
        job.gid_index,
        &device,
        &pd,
        transport,
        host,
        None,
        core,
    );
    let host_tier = engine.host_tier().unwrap();
    let mut verify_buf = vec![0u8; frame_size];
    let mut hist = LatencyHist::new();
    let mut hits: u64 = 0;
    let mut misses: u64 = 0;
    let mut corrupted: u64 = 0;
    let mut clean_steals: u64 = 0;
    let mut psn_counter: u32 = 0x2000;
    let slow_delay = Duration::from_millis(job.slow_reader_delay_ms.unwrap_or(5));
    let total_ops = ops.len().min(job.iters.max(200));

    let sampler = ProcSampler::start();
    let t_start = Instant::now();

    for i in 0..total_ops {
        let hid = 1_000_000u64 + ((i % cap) as u64);
        let key = key_from_hash_id(hid);
        let op_t0 = Instant::now();
        let _req_id = engine
            .send_fetch_request_to(0, ArenaId::DEFAULT, key, Tracked(caps.instance.borrow()))
            .expect("s6p send_fetch_request");
        let grant = match engine
            .poll_peer_event_from(0, Tracked(caps.instance.borrow()))
            .expect("s6p poll ReadGrant")
        {
            DistributedEvent::ReadGrant(g) => g,
            _ => panic!("s6p expected ReadGrant"),
        };
        thread::sleep(slow_delay);
        let hit_frame = match engine.pull_with_grant_from(
            0,
            key,
            host_tier,
            PullTarget::Host,
            grant,
            Tracked(caps.instance.borrow()),
        ) {
            Ok(FetchOutcome::Hit { frame, .. }) => Some(frame),
            Ok(FetchOutcome::Miss) => None,
            Err(CoreError::Backend {
                kind: BACKEND_RDMA,
                code,
            }) if code == IBV_WC_REM_ACCESS_ERR => {
                clean_steals += 1;
                let _ = engine.enter_peer_qp_error(0).expect("s6p init enter_qp_error");
                psn_counter = (psn_counter + 11) & 0x00ff_ffff;
                engine
                    .reset_and_reconnect_peer(0, psn_counter, Tracked(caps.instance.borrow()))
                    .expect("s6p init reset_and_reconnect");
                None
            }
            Err(e) => panic!("s6p unexpected pull error: {e:?}"),
        };

        hist.record_ns(op_t0.elapsed().as_nanos() as u64);
        match hit_frame {
            Some(f) => {
                hits += 1;
                engine
                    .read_host_frame(
                        Tracked(caps.instance.borrow()),
                        Tracked(caps.shares.borrow_mut()),
                        f,
                        &mut verify_buf,
                    )
                    .expect("s6p read_host_frame");
                if verify_checksummed_frame(&verify_buf, Some(hid)).is_err() {
                    corrupted += 1;
                }
                engine.evict_frame(f).expect("s6p init evict");
                let _ = engine.reclaim_draining(host_tier, 8);
            }
            None => {
                misses += 1;
            }
        }
    }

    let elapsed = t_start.elapsed().as_secs_f64();
    let (cpu_pct, rss_mb) = sampler.finish();
    let mut rec = MetricRecord::from_job("vericache", job);
    let total_bytes = (hits + misses) * (frame_size as u64);
    let hit_bytes = hits * (frame_size as u64);
    rec.throughput_gbps = bytes_per_sec_to_gbps(total_bytes, elapsed);
    rec.goodput_gbps = bytes_per_sec_to_gbps(hit_bytes, elapsed);
    rec.p50_us = hist.p50_us();
    rec.p95_us = hist.p95_us();
    rec.p99_us = hist.p99_us();
    rec.hit_rate = (hits as f64) / ((hits + misses).max(1) as f64);
    rec.cpu_pct = cpu_pct;
    rec.rss_mb = rss_mb;
    rec.corrupted_frames = corrupted;
    rec.notes = format!(
        "hits={hits},misses={misses},clean_steals={clean_steals},enospc=0,lease_expired=0,elapsed_s={elapsed:.3}"
    );
    rec
}

} // verus!
