#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Explicit live 2-GPU + dual-HCA `mlx5` RoCE v2 hardware verification suite for
//! `makos-topology-template`.
//!
//! Covers:
//! 1. `TP=2` 1-GPU-per-process NUMA-affine continuous batching, `VeriCache` DRAM shared-prefix
//!    hydration, and `ClusterLogitsRunner` parity against the single-GPU & CPU exact oracle;
//! 2. Heterogeneous `PP=2` (`Stage 0 -> Send -> Stage 1`, `logits_rank = 1`) parity against the
//!    single-GPU 2-layer exact oracle;
//! 3. Whole-group `< 2.0s` fault supervision under both `kill -9` worker crash and step timeout;
//! 4. Live dual-HCA `mlx5` RoCE v2 single-channel `VeriCache` RDMA P/D handoff (idle-scheduler
//!    `connect_peer`, hybrid `Paged + PerSeq` continuous batching, pure-`Paged` unaligned
//!    partial-tail Copy-On-Import, bit-exact match vs monolithic execution, and unilateral
//!    `IBTA LOCAL_INV` revocation + producer frame reclamation).
//!
//! These tests NEVER skip silently when GPUs, `nvcc`, or `mlx5` HCAs are unavailable.

use std::collections::BTreeMap;
use std::fs;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use makos::Diagnostic;
use makos::app::{ModelRuntimeBundle, PdController, PdEndpointConfig};
use makos::model::{History, SamplingParams};
use makos::policy::{
    AbortFlag, BaselineParams, BaselineSchedulerFactory, FinishReason, QueuedRequest, RequestId,
    TenantId, TerminalState,
};
use makos::step::{ModuleKind, sha256_hex};
use makos_testing::bench::StepTraceSink;
use makos_testing::gpu::{
    ClusterLogitsRunner, ClusterRunner, GpuLogitsRunner, GpuModelRunner, GpuSchedulerConfig,
    spawn_gpu_scheduler, spawn_gpu_scheduler_with,
};
use makos_testing::verify::{LogitsRunner, RecordSampling};
use makos_topology_template::{
    TopologyKernelArtifact, TopologyModelConfig, TopologyModelPackage, TopologyWeights,
    build_pp2_topology, build_tp_topology,
};

fn work_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("makos-topo-gpu-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp work dir");
    dir
}

fn detect_target_sm() -> String {
    if let Ok(sm) = std::env::var("MAKOS_TARGET_ARCH")
        && !sm.trim().is_empty()
    {
        return sm.trim().to_owned();
    }
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
        .expect("nvidia-smi must be available for live GPU topology tests");
    assert!(
        out.status.success(),
        "nvidia-smi failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let first = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_owned();
    let compact = first.replace('.', "");
    assert!(
        !compact.is_empty(),
        "unable to parse compute_cap from nvidia-smi output: {first:?}"
    );
    format!("sm_{compact}")
}

fn compile_topology_kernel(out_dir: &Path, target_sm: &str) -> TopologyKernelArtifact {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let script = manifest_dir.join("kernels").join("build_kernels.sh");
    let output = Command::new("bash")
        .arg(&script)
        .arg(target_sm)
        .arg(out_dir)
        .output()
        .expect("kernels/build_kernels.sh requires nvcc");
    assert!(
        output.status.success(),
        "build_kernels.sh failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let cubin_path = out_dir.join("topology_kernels.cubin");
    let bytes = fs::read(&cubin_path).expect("read compiled topology_kernels.cubin");
    TopologyKernelArtifact {
        sha256: sha256_hex(&bytes),
        source: "topology_kernels.cubin".to_owned(),
        kind: ModuleKind::Cubin,
        target_sm: target_sm.to_owned(),
    }
}

fn make_request(id: u64, prompt: Vec<u32>, max_tokens: usize, history: History) -> QueuedRequest {
    QueuedRequest {
        id: RequestId(id),
        tenant_id: TenantId::default(),
        prompt_tokens: prompt,
        max_tokens,
        history,
        sampling: SamplingParams::greedy(),
        want_logprobs: false,
        logit_mask: None,
        abort: AbortFlag::new(),
    }
}

fn collect_until_terminal(
    handle: &makos_testing::sim::SchedulerHandle,
    expected_ids: &[u64],
) -> BTreeMap<u64, (Vec<u32>, TerminalState)> {
    let mut tokens: BTreeMap<u64, Vec<u32>> =
        expected_ids.iter().map(|&id| (id, Vec::new())).collect();
    let mut terminals: BTreeMap<u64, TerminalState> = BTreeMap::new();
    while terminals.len() < expected_ids.len() {
        let Some(step) = handle.recv_step() else {
            break;
        };
        for upd in step.updates {
            for tok in upd.tokens {
                tokens.entry(upd.id.0).or_default().push(tok.token_id);
            }
            if let Some(term) = upd.terminal {
                terminals.insert(upd.id.0, term);
            }
        }
    }
    let mut out = BTreeMap::new();
    for &id in expected_ids {
        let term = terminals
            .remove(&id)
            .unwrap_or_else(|| panic!("request {id} did not settle before scheduler exited"));
        let toks = tokens.remove(&id).unwrap_or_default();
        out.insert(id, (toks, term));
    }
    out
}

/// Discovers two distinct ACTIVE `mlx5_*` HCAs on the same RoCE v2 IPv4 `/16` fabric plus their
/// RoCE v2 GID index (`gid_index`). Fails explicitly if fewer than 2 matching HCAs are accessible.
fn discover_dual_roce_v2_hcas() -> (String, String, u32) {
    if let (Ok(h0), Ok(h1)) = (
        std::env::var("MAKOS_PD_PRODUCER_HCA"),
        std::env::var("MAKOS_PD_CONSUMER_HCA"),
    ) {
        let gid = std::env::var("VERICACHE_RDMA_GID_INDEX")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(3);
        return (h0, h1, gid);
    }

    let mut by_prefix: BTreeMap<String, Vec<(String, u32)>> = BTreeMap::new();
    let mut all_active: Vec<(String, u32)> = Vec::new();
    let entries = fs::read_dir("/sys/class/infiniband")
        .expect("/sys/class/infiniband must be present for live RoCE v2 P/D hardware test");
    let mut devs: Vec<String> = entries
        .filter_map(|e| e.ok().and_then(|de| de.file_name().into_string().ok()))
        .collect();
    devs.sort();

    for dev in devs {
        let port_dir = Path::new("/sys/class/infiniband")
            .join(&dev)
            .join("ports/1");
        let state = fs::read_to_string(port_dir.join("state")).unwrap_or_default();
        if !state.contains("ACTIVE") {
            continue;
        }
        // Check that this HCA's /dev/infiniband/uverbs* device is mounted inside the container.
        let verbs_dir = Path::new("/sys/class/infiniband")
            .join(&dev)
            .join("device/infiniband_verbs");
        let has_uverbs = fs::read_dir(&verbs_dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .any(|ent| {
                let udev = Path::new("/dev/infiniband").join(ent.file_name());
                udev.exists()
            });
        if !has_uverbs {
            continue;
        }
        for idx in 0..16u32 {
            let gid_path = port_dir.join("gids").join(idx.to_string());
            let type_path = port_dir.join("gid_attrs/types").join(idx.to_string());
            let Ok(gid_raw) = fs::read_to_string(&gid_path) else {
                continue;
            };
            let gid = gid_raw.trim();
            if !gid.starts_with("0000:0000:0000:0000:0000:ffff:") {
                continue;
            }
            let Ok(ty) = fs::read_to_string(&type_path) else {
                continue;
            };
            if ty.trim() != "RoCE v2" {
                continue;
            }
            // Group by IPv4 /16 prefix (the 7th colon-separated 16-bit hex group).
            let parts: Vec<&str> = gid.split(':').collect();
            if parts.len() == 8 {
                let prefix = parts[6].to_owned();
                by_prefix
                    .entry(prefix)
                    .or_default()
                    .push((dev.clone(), idx));
                all_active.push((dev.clone(), idx));
                break;
            }
        }
    }

    for group in by_prefix.values() {
        if group.len() >= 2 {
            // Prefer first and last in the same /16 fabric (e.g. mlx5_1 on NUMA 0 + mlx5_3/4 on NUMA 1).
            let first = &group[0];
            let last = &group[group.len() - 1];
            assert_ne!(first.0, last.0);
            assert_eq!(first.1, last.1);
            return (first.0.clone(), last.0.clone(), first.1);
        }
    }
    panic!(
        "expected >= 2 ACTIVE RoCE v2 mlx5 HCAs on a shared IPv4 fabric with mounted /dev/infiniband/uverbs*; discovered: {all_active:?}"
    );
}

fn wait_for_pids_gone(pids: &[u32], timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        let all_gone = pids
            .iter()
            .all(|pid| !Path::new(&format!("/proc/{pid}")).exists());
        if all_gone {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn tp2_numa_continuous_batching_prefix_cache_and_logits_parity() {
    let target_sm = detect_target_sm();
    let dir = work_dir("tp2");
    let kernel = compile_topology_kernel(&dir, &target_sm);

    let cfg_single = TopologyModelConfig {
        tp_world: 1,
        include_per_seq: true,
        ..TopologyModelConfig::default()
    };
    let cfg_tp2 = TopologyModelConfig {
        tp_world: 2,
        include_per_seq: true,
        ..TopologyModelConfig::default()
    };
    let weights = TopologyWeights::deterministic(&cfg_single);
    let wt_path = dir.join("model.safetensors");
    weights
        .write_safetensors_file(&wt_path)
        .expect("write safetensors");

    let prompts: Vec<Vec<u32>> = vec![
        vec![1, 4, 7, 11, 2, 9, 15, 3, 8, 12],
        vec![1, 4, 7, 11, 2, 9, 15, 3, 21, 5, 6],
        vec![19, 2, 13, 8, 4, 17, 6],
    ];
    let max_out = 5usize;

    // 1. Single-GPU exact reference logits & generation via GpuModelRunner + GpuLogitsRunner.
    let single_pkg =
        TopologyModelPackage::try_new(cfg_single.clone(), &kernel).expect("single pkg");
    let single_bundle = ModelRuntimeBundle::new(
        Box::new(single_pkg),
        &wt_path,
        cfg_single.vocab_size as usize,
    )
    .with_artifact_roots(vec![dir.clone()])
    .with_batch_limits(cfg_single.max_batch_tokens, cfg_single.max_batch_seqs)
    .with_state_capacity(64, 16)
    .with_device(0);

    let mut single_runner =
        GpuModelRunner::load(&single_bundle, None, false).expect("load single-GPU runner");
    let mut single_logits_runner = GpuLogitsRunner::new(&mut single_runner);
    let prompt_slices: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
    let single_raw_logits = single_logits_runner
        .eval_raw_logits_batch(&prompt_slices, 4)
        .expect("single-GPU raw logits");
    let single_trajs = single_logits_runner
        .generate_batch(
            &prompt_slices,
            &vec![max_out; prompts.len()],
            &RecordSampling {
                temperature: 0.0,
                seed: 0,
                record_batch_size: 4,
                noise_batch_size: 1,
            },
            4,
            5,
        )
        .expect("single-GPU trajectories");
    drop(single_runner);

    // Cross-check single-GPU against pure-CPU exact oracle.
    for (idx, p) in prompts.iter().enumerate() {
        let oracle_out = weights.oracle_generate(&cfg_single, p, max_out);
        assert_eq!(
            single_trajs[idx].output_tokens, oracle_out,
            "single-GPU generation must match exact CPU oracle for prompt {idx}"
        );
    }

    // 2. TP=2 1-GPU-per-process ClusterRunner + ClusterLogitsRunner parity & NUMA discovery.
    let tp2_topo = build_tp_topology(vec![0, 1], Some(Duration::from_secs(5))).expect("tp2 topo");
    let tp2_pkg = TopologyModelPackage::try_new(cfg_tp2.clone(), &kernel).expect("tp2 pkg");
    let tp2_bundle =
        ModelRuntimeBundle::new(Box::new(tp2_pkg), &wt_path, cfg_tp2.vocab_size as usize)
            .with_artifact_roots(vec![dir.clone()])
            .with_batch_limits(cfg_tp2.max_batch_tokens, cfg_tp2.max_batch_seqs)
            .with_state_capacity(64, 16)
            .with_topology(tp2_topo.clone());

    let mut cluster = ClusterRunner::load(&tp2_bundle, None, false).expect("load TP=2 cluster");
    assert_eq!(cluster.world_size(), 2);
    assert_eq!(cluster.worker_pids().len(), 2);
    let numa_nodes = cluster.worker_numa_nodes();
    assert_eq!(numa_nodes.len(), 2);
    assert!(
        numa_nodes.iter().all(Option::is_some),
        "every 1-GPU worker must report its pinned Linux NUMA node: {numa_nodes:?}"
    );

    let mut cluster_logits_runner = ClusterLogitsRunner::new(&mut cluster);
    let tp2_raw_logits = cluster_logits_runner
        .eval_raw_logits_batch(&prompt_slices, 4)
        .expect("TP=2 raw logits");
    for (idx, (ref_row, cand_row)) in single_raw_logits.iter().zip(&tp2_raw_logits).enumerate() {
        let max_diff = ref_row
            .iter()
            .zip(cand_row)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "TP=2 logits diverged from single-GPU oracle on prompt {idx}: max_abs_diff={max_diff}"
        );
    }
    let tp2_trajs = cluster_logits_runner
        .generate_batch(
            &prompt_slices,
            &vec![max_out; prompts.len()],
            &RecordSampling {
                temperature: 0.0,
                seed: 0,
                record_batch_size: 4,
                noise_batch_size: 1,
            },
            4,
            5,
        )
        .expect("TP=2 trajectories");
    for (idx, (ref_t, cand_t)) in single_trajs.iter().zip(&tp2_trajs).enumerate() {
        assert_eq!(
            cand_t.output_tokens, ref_t.output_tokens,
            "TP=2 ClusterLogitsRunner tokens must match single-GPU oracle on prompt {idx}"
        );
    }
    cluster.shutdown();

    // 3. TP=2 continuous-batching scheduler with VeriCache DRAM prefix hydration & zero cross-talk.
    let sched_pkg = TopologyModelPackage::try_new(cfg_tp2.clone(), &kernel).expect("sched pkg");
    let sched_bundle =
        ModelRuntimeBundle::new(Box::new(sched_pkg), &wt_path, cfg_tp2.vocab_size as usize)
            .with_artifact_roots(vec![dir.clone()])
            .with_batch_limits(cfg_tp2.max_batch_tokens, cfg_tp2.max_batch_seqs)
            .with_state_capacity(64, 16)
            .with_topology(tp2_topo);

    let sched_cfg = GpuSchedulerConfig {
        vericache_dram_frames: 64,
        vericache_per_seq_dram_frames: Some(32),
        ..GpuSchedulerConfig::default()
    };
    let handle =
        spawn_gpu_scheduler(sched_bundle, None, sched_cfg, None).expect("spawn TP=2 scheduler");

    // First submit request 1 (with turn boundary at 8 tokens = 2 pages) to populate VeriCache.
    handle
        .submit(make_request(
            1,
            prompts[0].clone(),
            max_out,
            History::Boundary {
                turn_end_tokens: vec![8],
            },
        ))
        .expect("submit req 1");
    let first_res = collect_until_terminal(&handle, &[1]);
    assert_eq!(
        first_res[&1].1,
        TerminalState::Finished(FinishReason::Length)
    );
    assert_eq!(first_res[&1].0, single_trajs[0].output_tokens);

    // Now submit request 2 (shares 8-token prefix with req 1 -> triggers cross-rank prefix
    // hydration) concurrently with request 3 (disjoint prefix -> verifies zero cross-talk!).
    handle
        .submit(make_request(
            2,
            prompts[1].clone(),
            max_out,
            History::Boundary {
                turn_end_tokens: vec![8],
            },
        ))
        .expect("submit req 2");
    handle
        .submit(make_request(3, prompts[2].clone(), max_out, History::Flat))
        .expect("submit req 3");
    let batch_res = collect_until_terminal(&handle, &[2, 3]);
    assert_eq!(
        batch_res[&2].1,
        TerminalState::Finished(FinishReason::Length)
    );
    assert_eq!(
        batch_res[&3].1,
        TerminalState::Finished(FinishReason::Length)
    );
    assert_eq!(batch_res[&2].0, single_trajs[1].output_tokens);
    assert_eq!(batch_res[&3].0, single_trajs[2].output_tokens);

    handle.shutdown();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pp2_heterogeneous_pipeline_send_recv_parity() {
    let target_sm = detect_target_sm();
    let dir = work_dir("pp2");
    let kernel = compile_topology_kernel(&dir, &target_sm);

    let cfg = TopologyModelConfig {
        tp_world: 1,
        include_per_seq: true,
        ..TopologyModelConfig::default()
    };
    let weights = TopologyWeights::deterministic(&cfg);
    let wt_path = dir.join("model.safetensors");
    weights
        .write_safetensors_file(&wt_path)
        .expect("write safetensors");

    let pp2_topo = build_pp2_topology([0, 1], &cfg, &kernel).expect("pp2 topology");
    let pkg = TopologyModelPackage::try_new(cfg.clone(), &kernel).expect("pkg");
    let bundle = ModelRuntimeBundle::new(Box::new(pkg), &wt_path, cfg.vocab_size as usize)
        .with_artifact_roots(vec![dir.clone()])
        .with_batch_limits(cfg.max_batch_tokens, cfg.max_batch_seqs)
        .with_state_capacity(64, 16)
        .with_topology(pp2_topo);

    let handle = spawn_gpu_scheduler(bundle, None, GpuSchedulerConfig::default(), None)
        .expect("spawn heterogeneous PP=2 scheduler");

    let p1 = vec![2, 5, 9, 14, 1, 7, 11];
    let p2 = vec![18, 3, 6, 12, 20, 4, 8, 15, 2];
    let max_out = 6usize;

    let expected1 = weights.oracle_generate(&cfg, &p1, max_out);
    let expected2 = weights.oracle_generate(&cfg, &p2, max_out);

    handle
        .submit(make_request(10, p1, max_out, History::Flat))
        .expect("submit pp2 req 10");
    handle
        .submit(make_request(11, p2, max_out, History::Flat))
        .expect("submit pp2 req 11");

    let results = collect_until_terminal(&handle, &[10, 11]);
    assert_eq!(
        results[&10].1,
        TerminalState::Finished(FinishReason::Length)
    );
    assert_eq!(
        results[&11].1,
        TerminalState::Finished(FinishReason::Length)
    );
    assert_eq!(
        results[&10].0, expected1,
        "PP=2 heterogeneous stage 0 -> Send -> stage 1 must match single-GPU exact oracle (req 10)"
    );
    assert_eq!(
        results[&11].0, expected2,
        "PP=2 heterogeneous stage 0 -> Send -> stage 1 must match single-GPU exact oracle (req 11)"
    );

    handle.shutdown();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fault_supervision_sigkill_and_timeout_recover_under_two_seconds() {
    let target_sm = detect_target_sm();
    let dir = work_dir("fault");
    let kernel = compile_topology_kernel(&dir, &target_sm);

    let cfg = TopologyModelConfig {
        tp_world: 2,
        include_per_seq: true,
        ..TopologyModelConfig::default()
    };
    let weights = TopologyWeights::deterministic(&cfg);
    let wt_path = dir.join("model.safetensors");
    weights
        .write_safetensors_file(&wt_path)
        .expect("write safetensors");

    // (a) SIGKILL rank-1 worker OS process -> whole-group reap + fatal settlement in < 2.0s.
    {
        let sock_dir = dir.join("socks-sigkill");
        let topo = build_tp_topology(vec![0, 1], Some(Duration::from_millis(800)))
            .expect("tp2 topo")
            .with_socket_dir(&sock_dir);
        let pkg = TopologyModelPackage::try_new(cfg.clone(), &kernel).expect("pkg");
        let bundle = ModelRuntimeBundle::new(Box::new(pkg), &wt_path, cfg.vocab_size as usize)
            .with_artifact_roots(vec![dir.clone()])
            .with_batch_limits(cfg.max_batch_tokens, cfg.max_batch_seqs)
            .with_state_capacity(64, 16)
            .with_topology(topo);

        let handle = spawn_gpu_scheduler(bundle, None, GpuSchedulerConfig::default(), None)
            .expect("spawn TP=2 scheduler for sigkill test");

        let pids_raw =
            fs::read_to_string(sock_dir.join("worker_pids.txt")).expect("read worker_pids.txt");
        let pids: Vec<u32> = pids_raw
            .lines()
            .filter_map(|l| l.trim().parse::<u32>().ok())
            .collect();
        assert_eq!(pids.len(), 2, "expected 2 worker PIDs in worker_pids.txt");

        let t0 = Instant::now();
        let kill_status = Command::new("kill")
            .args(["-9", &pids[1].to_string()])
            .status()
            .expect("invoke kill -9 on worker rank 1");
        assert!(kill_status.success(), "kill -9 on rank 1 failed");

        handle
            .submit(make_request(100, vec![1, 2, 3, 4], 4, History::Flat))
            .expect("submit request after rank-1 crash");
        let res = collect_until_terminal(&handle, &[100]);
        let elapsed = t0.elapsed();
        assert!(
            matches!(
                res[&100].1,
                TerminalState::Finished(FinishReason::EngineError(_))
            ),
            "live request must settle with FinishReason::EngineError after worker crash, got {:?}",
            res[&100].1
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "SIGKILL recovery exceeded 2.0s budget: {elapsed:?}"
        );
        assert!(
            wait_for_pids_gone(&pids, Duration::from_millis(500)),
            "lingering worker PIDs detected after SIGKILL whole-group abort: {pids:?}"
        );
        handle.shutdown();
    }

    // (b) Step timeout watchdog (`step_timeout = 400 ms`) on stalling kernel -> whole-group kill
    //     + fatal settlement in < 2.0s.
    {
        let sock_dir = dir.join("socks-timeout");
        let stall_cfg = TopologyModelConfig {
            tp_world: 2,
            include_per_seq: true,
            stall_millions: 4500, // ~2.5s GPU spin on H20, well above 400ms step_timeout
            ..TopologyModelConfig::default()
        };
        let topo = build_tp_topology(vec![0, 1], Some(Duration::from_millis(400)))
            .expect("stall tp2 topo")
            .with_socket_dir(&sock_dir);
        let pkg = TopologyModelPackage::try_new(stall_cfg.clone(), &kernel).expect("stall pkg");
        let bundle =
            ModelRuntimeBundle::new(Box::new(pkg), &wt_path, stall_cfg.vocab_size as usize)
                .with_artifact_roots(vec![dir.clone()])
                .with_batch_limits(stall_cfg.max_batch_tokens, stall_cfg.max_batch_seqs)
                .with_state_capacity(64, 16)
                .with_topology(topo);

        let handle = spawn_gpu_scheduler(bundle, None, GpuSchedulerConfig::default(), None)
            .expect("spawn TP=2 scheduler for timeout test");

        let pids_raw =
            fs::read_to_string(sock_dir.join("worker_pids.txt")).expect("read worker_pids.txt");
        let pids: Vec<u32> = pids_raw
            .lines()
            .filter_map(|l| l.trim().parse::<u32>().ok())
            .collect();
        assert_eq!(pids.len(), 2);

        let t0 = Instant::now();
        handle
            .submit(make_request(200, vec![3, 6, 9, 12], 2, History::Flat))
            .expect("submit request triggering stall timeout");
        let res = collect_until_terminal(&handle, &[200]);
        let elapsed = t0.elapsed();
        assert!(
            matches!(
                res[&200].1,
                TerminalState::Finished(FinishReason::EngineError(_))
            ),
            "stalled request must settle with FinishReason::EngineError, got {:?}",
            res[&200].1
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "step-timeout recovery exceeded 2.0s budget: {elapsed:?}"
        );
        assert!(
            wait_for_pids_gone(&pids, Duration::from_millis(500)),
            "lingering worker PIDs detected after step-timeout abort: {pids:?}"
        );
        handle.shutdown();
    }

    let _ = fs::remove_dir_all(&dir);
}

struct RecordingStepTrace {
    q_lens_log: Arc<Mutex<Vec<Vec<u32>>>>,
}

impl StepTraceSink for RecordingStepTrace {
    fn record_step(
        &mut self,
        _step: u64,
        _program: &str,
        q_lens: &[u32],
        _seq_lens: &[u32],
        _step_us: u64,
    ) -> Result<(), Diagnostic> {
        self.q_lens_log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(q_lens.to_vec());
        Ok(())
    }

    fn finish(&mut self) -> Result<(), Diagnostic> {
        Ok(())
    }
}

struct PdRoundtripCase<'a> {
    dir: &'a Path,
    wt_path: &'a Path,
    kernel: &'a TopologyKernelArtifact,
    weights: &'a TopologyWeights,
    include_per_seq: bool,
    prompts: &'a [Vec<u32>],
    decode_tokens: usize,
    producer_hca: &'a str,
    consumer_hca: &'a str,
    gid_index: u32,
    node_id_base: u64,
}

fn run_dual_hca_pd_roundtrip_case(case: &PdRoundtripCase<'_>) {
    let dir = case.dir;
    let wt_path = case.wt_path;
    let kernel = case.kernel;
    let weights = case.weights;
    let include_per_seq = case.include_per_seq;
    let prompts = case.prompts;
    let decode_tokens = case.decode_tokens;
    let producer_hca = case.producer_hca;
    let consumer_hca = case.consumer_hca;
    let gid_index = case.gid_index;
    let node_id_base = case.node_id_base;
    let cfg = TopologyModelConfig {
        tp_world: 1,
        include_per_seq,
        ..TopologyModelConfig::default()
    };
    let prod_pkg = TopologyModelPackage::try_new(cfg.clone(), kernel).expect("producer pkg");
    let cons_pkg = TopologyModelPackage::try_new(cfg.clone(), kernel).expect("consumer pkg");

    let prod_bundle = ModelRuntimeBundle::new(Box::new(prod_pkg), wt_path, cfg.vocab_size as usize)
        .with_artifact_roots(vec![dir.to_path_buf()])
        .with_batch_limits(cfg.max_batch_tokens, cfg.max_batch_seqs)
        .with_state_capacity(64, 16)
        .with_layout_tag(format!("pd-test-{include_per_seq}"))
        .with_device(0);
    let cons_bundle = ModelRuntimeBundle::new(Box::new(cons_pkg), wt_path, cfg.vocab_size as usize)
        .with_artifact_roots(vec![dir.to_path_buf()])
        .with_batch_limits(cfg.max_batch_tokens, cfg.max_batch_seqs)
        .with_state_capacity(64, 16)
        .with_layout_tag(format!("pd-test-{include_per_seq}"))
        .with_device(1);

    let prod_ctrl = PdController::new();
    let cons_ctrl = PdController::new();
    let bind0 = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let prod_ep = PdEndpointConfig::new(node_id_base, bind0)
        .with_rdma_device(producer_hca)
        .with_rdma_gid_index(gid_index);
    let cons_ep = PdEndpointConfig::new(node_id_base + 1, bind0)
        .with_rdma_device(consumer_hca)
        .with_rdma_gid_index(gid_index);

    let prod_cfg = GpuSchedulerConfig {
        vericache_dram_frames: 64,
        vericache_per_seq_dram_frames: Some(32),
        ..GpuSchedulerConfig::default()
    }
    .with_pd(prod_ep, prod_ctrl.clone());
    let cons_cfg = GpuSchedulerConfig {
        vericache_dram_frames: 64,
        vericache_per_seq_dram_frames: Some(32),
        ..GpuSchedulerConfig::default()
    }
    .with_pd(cons_ep, cons_ctrl.clone());

    // Intentionally keep default `min_prefix_cache_tokens` (32) to prove short P/D handoffs
    // (< 32 tokens) hydrate via zero-cost HotGpu admission without silent recomputation!
    let params = BaselineParams {
        max_batch_tokens: cfg.max_batch_tokens,
        max_batch_seqs: cfg.max_batch_seqs,
        max_prompt_chunk_tokens: cfg.max_batch_tokens,
        ..BaselineParams::default()
    };
    let prod_handle = spawn_gpu_scheduler_with(
        prod_bundle,
        None,
        prod_cfg,
        BaselineSchedulerFactory::new(params.clone()).expect("prod factory"),
        None,
        None,
    )
    .expect("spawn P/D producer scheduler on GPU 0");
    let cons_q_lens = Arc::new(Mutex::new(Vec::<Vec<u32>>::new()));
    let cons_handle = spawn_gpu_scheduler_with(
        cons_bundle,
        None,
        cons_cfg,
        BaselineSchedulerFactory::new(params).expect("cons factory"),
        Some(Box::new(RecordingStepTrace {
            q_lens_log: Arc::clone(&cons_q_lens),
        })),
        None,
    )
    .expect("spawn P/D consumer scheduler on GPU 1");

    // Connect consumer -> producer over RoCE v2 while BOTH schedulers are 100% idle!
    let prod_addr = prod_ctrl
        .bound_addr()
        .expect("producer P/D discovery address must be bound");
    let peer_node = cons_ctrl
        .connect_peer(prod_addr)
        .expect("idle-scheduler RoCE v2 2-sided QP handshake must succeed");
    assert_eq!(peer_node, node_id_base);

    // 1. Submit all prompts as a continuous batch on Producer (`max_tokens = 1`) with export hooks.
    let mut prod_ids = Vec::with_capacity(prompts.len());
    for (i, prompt) in prompts.iter().enumerate() {
        let req_id = 1000 + i as u64;
        prod_ids.push(req_id);
        prod_ctrl.register_export(RequestId(req_id), node_id_base + 1);
        prod_handle
            .submit(make_request(req_id, prompt.clone(), 1, History::Flat))
            .expect("submit producer request");
    }
    let prod_res = collect_until_terminal(&prod_handle, &prod_ids);

    // 2. Serialize & deserialize each PdHandoffToken (testing wire transport) and register on Consumer.
    let mut cons_ids = Vec::with_capacity(prompts.len());
    let mut first_tokens = BTreeMap::new();
    for (i, &prod_id) in prod_ids.iter().enumerate() {
        assert_eq!(
            prod_res[&prod_id].1,
            TerminalState::Finished(FinishReason::Length)
        );
        let token = prod_ctrl
            .take_exported_handoff(RequestId(prod_id))
            .expect("producer must export PdHandoffToken upon lease release");
        assert_eq!(token.source_node_id(), node_id_base);
        assert_eq!(token.prompt_tokens(), prompts[i].as_slice());
        assert_eq!(token.rank_count(), 1);
        let wire_json = token.to_json().expect("serialize PdHandoffToken");
        let decoded =
            makos::app::PdHandoffToken::from_json(&wire_json).expect("deserialize PdHandoffToken");
        first_tokens.insert(prod_id, decoded.first_token().token_id);

        let history = decoded.consumer_history(include_per_seq);
        let cons_prompt = cons_ctrl.register_import(decoded);
        let cons_id = 2000 + i as u64;
        cons_ids.push(cons_id);
        cons_handle
            .submit(make_request(
                cons_id,
                cons_prompt,
                decode_tokens - 1,
                history,
            ))
            .expect("submit consumer decode request");
    }
    let cons_res = collect_until_terminal(&cons_handle, &cons_ids);

    // 2b. Prove 100% real RoCE v2 RDMA hydration occurred with ZERO silent prompt recomputation:
    //     every Consumer step must execute strictly q_len == 1 (only first_token + generated
    //     tokens), totaling exactly `prompts.len() * (decode_tokens - 1)` executed tokens!
    {
        let steps = cons_q_lens
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(
            !steps.is_empty(),
            "consumer must record step trace entries during P/D generation"
        );
        let mut total_cons_tokens = 0usize;
        for q_vec in steps.iter() {
            for &q in q_vec {
                assert_eq!(
                    q, 1,
                    "consumer executed q_len={q} > 1, indicating silent prompt recomputation instead of RoCE v2 RDMA hydration (all steps: {steps:?})"
                );
                total_cons_tokens += q as usize;
            }
        }
        let expected_cons_tokens = prompts.len() * (decode_tokens - 1);
        assert_eq!(
            total_cons_tokens, expected_cons_tokens,
            "consumer executed unexpected token count ({total_cons_tokens} != {expected_cons_tokens})"
        );
    }

    // 3. Verify 100% bit-exact token parity against monolithic exact oracle!
    for (i, prompt) in prompts.iter().enumerate() {
        let prod_id = prod_ids[i];
        let cons_id = cons_ids[i];
        assert_eq!(
            cons_res[&cons_id].1,
            TerminalState::Finished(FinishReason::Length)
        );
        let mut combined = vec![first_tokens[&prod_id]];
        combined.extend_from_slice(&cons_res[&cons_id].0);
        let expected = weights.oracle_generate(&cfg, prompt, decode_tokens);
        assert_eq!(
            combined,
            expected,
            "disaggregated RoCE v2 P/D output diverged from monolithic oracle (include_per_seq={include_per_seq}, prompt_len={})",
            prompt.len()
        );
    }

    // 4. Unilateral hardware IBTA LOCAL_INV revocation while Producer is idle!
    for &prod_id in &prod_ids {
        prod_ctrl
            .revoke_export(RequestId(prod_id))
            .expect("unilateral IBTA LOCAL_INV export revocation must complete cleanly");
    }

    // Submit one follow-up request on Producer after revocation to confirm 100% producer pool
    // health and frame reclamation without leaked pinned grants.
    let probe_id = 3000;
    let probe_prompt = vec![5, 10, 15, 20, 25];
    prod_handle
        .submit(make_request(
            probe_id,
            probe_prompt.clone(),
            3,
            History::Flat,
        ))
        .expect("submit post-revoke probe request");
    let probe_res = collect_until_terminal(&prod_handle, &[probe_id]);
    assert_eq!(
        probe_res[&probe_id].1,
        TerminalState::Finished(FinishReason::Length)
    );
    assert_eq!(
        probe_res[&probe_id].0,
        weights.oracle_generate(&cfg, &probe_prompt, 3)
    );

    cons_handle.shutdown();
    prod_handle.shutdown();
}

#[test]
fn roce_v2_dual_hca_pd_handoff_hybrid_and_pure_paged_partial_tail_plus_revoke() {
    let target_sm = detect_target_sm();
    let (hca_a, hca_b, gid_index) = discover_dual_roce_v2_hcas();
    eprintln!(
        "[gpu_topology] dual-HCA RoCE v2 P/D gate: producer={hca_a}, consumer={hca_b}, gid_index={gid_index}"
    );
    let dir = work_dir("roce-pd");
    let kernel = compile_topology_kernel(&dir, &target_sm);
    let base_cfg = TopologyModelConfig::default();
    let weights = TopologyWeights::deterministic(&base_cfg);
    let wt_path = dir.join("model.safetensors");
    weights
        .write_safetensors_file(&wt_path)
        .expect("write safetensors");

    // Case 1: Hybrid Paged + PerSeq continuous-batched P/D handoff (including duplicate concurrent
    // prompts exercising FIFO PdController queueing + unaligned length 9!).
    let hybrid_prompts = [
        vec![1, 3, 5, 7, 9, 11, 13, 15],
        vec![1, 3, 5, 7, 9, 11, 13, 15],
        vec![2, 4, 6, 8, 10, 12, 14, 16, 18],
    ];
    run_dual_hca_pd_roundtrip_case(&PdRoundtripCase {
        dir: &dir,
        wt_path: &wt_path,
        kernel: &kernel,
        weights: &weights,
        include_per_seq: true,
        prompts: &hybrid_prompts,
        decode_tokens: 6,
        producer_hca: &hca_a,
        consumer_hca: &hca_b,
        gid_index,
        node_id_base: 101,
    });

    // Case 2: Pure-Paged (!has_per_seq, tpp = 4) with unaligned prompt lengths (7 and 11 tokens)
    // exercising partial-tail Copy-On-Import directly over RoCE v2 StageDag!
    let pure_paged_prompts = [
        vec![4, 8, 12, 16, 20, 24, 28],
        vec![3, 7, 11, 15, 19, 23, 27, 2, 6, 10, 14],
    ];
    run_dual_hca_pd_roundtrip_case(&PdRoundtripCase {
        dir: &dir,
        wt_path: &wt_path,
        kernel: &kernel,
        weights: &weights,
        include_per_seq: false,
        prompts: &pure_paged_prompts,
        decode_tokens: 6,
        producer_hca: &hca_a,
        consumer_hca: &hca_b,
        gid_index,
        node_id_base: 201,
    });

    let _ = fs::remove_dir_all(&dir);
}
