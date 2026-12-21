#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

//! Explicit live 2-GPU + dual-HCA `mlx5` RoCE v2 hardware verification suite for
//! `veriengine-topology-template`.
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

use veriengine::Diagnostic;
use veriengine::app::{ModelRuntimeBundle, PdController, PdEndpointConfig};
use veriengine::model::{History, SamplingParams};
use veriengine::policy::{
    AbortFlag, BaselineParams, BaselineSchedulerFactory, FinishReason, QueuedRequest, RequestId,
    TenantId, TerminalState,
};
use veriengine::step::{ModuleKind, sha256_hex, verify};
use veriengine_testing::bench::StepTraceSink;
use veriengine_testing::gpu::{
    ClusterLogitsRunner, ClusterRunner, GpuLogitsRunner, GpuModelRunner, GpuSchedulerConfig,
    spawn_gpu_scheduler, spawn_gpu_scheduler_with,
};
use veriengine_testing::verify::{LogitsRunner, RecordSampling};
use veriengine_topology_template::{
    TopologyKernelArtifact, TopologyModelConfig, TopologyModelPackage, TopologyWeights,
    build_pp2_topology, build_tp_topology,
};

fn work_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("veriengine-topo-gpu-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp work dir");
    dir
}

fn detect_target_sm() -> String {
    if let Ok(sm) = std::env::var("VERIENGINE_TARGET_ARCH")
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
        media_spans: Vec::new(),
        custom_inputs: std::sync::Arc::new(BTreeMap::new()),
    }
}

fn collect_until_terminal(
    handle: &veriengine_testing::sim::SchedulerHandle,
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
        std::env::var("VERIENGINE_PD_PRODUCER_HCA"),
        std::env::var("VERIENGINE_PD_CONSUMER_HCA"),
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
        let decoded = veriengine::app::PdHandoffToken::from_json(&wire_json)
            .expect("deserialize PdHandoffToken");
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

const TP2_HYBRID_MTP_MM_CU: &str = r#"
#include <stdint.h>

__device__ __forceinline__ float step_recurrence(
    float acc,
    float prev_kv,
    uint32_t tok,
    uint32_t pos,
    float vb
) {
    return acc * 0.5f + prev_kv * 0.25f + (float)((tok & 31u) + 1u) + vb
         + (float)((pos & 7u) + 1u) * 0.125f;
}

__device__ __forceinline__ uint32_t pred_token(float next_acc, uint32_t tok, uint32_t pos) {
    return (((uint32_t)(next_acc * 16.0f)) ^ (pos * 5u + tok * 3u)) & 31u;
}

extern "C" __global__ void tp2_hybrid_step_k0(
    const uint32_t* tokens,
    const uint32_t* positions,
    const uint32_t* query_lens,
    const uint32_t* page_table,
    const uint32_t* slot_ids,
    const float* vision_bias,
    const uint8_t* vision_blob,
    float* kv_pool,
    float* rec_pool,
    float* logits_partial,
    uint32_t seqs,
    uint32_t max_pages
) {
    if (threadIdx.x != 0) return;
    uint32_t s = blockIdx.x;
    if (s >= seqs) return;
    uint32_t tok_start = 0u;
    for (uint32_t i = 0u; i < s; ++i) {
        tok_start += query_lens[i];
    }
    uint32_t q_len = query_lens[s];
    uint32_t sid = slot_ids[s];
    // Fold first and last bytes of the 256 KiB binary IPC vision blob on GPU to prove full delivery.
    float blob_salt = (float)((uint32_t)vision_blob[0] + (uint32_t)vision_blob[262143]) * 0.0625f;
    if (sid == 0u) {
        for (uint32_t k = 0u; k < q_len; ++k) {
            uint32_t t = tok_start + k;
            for (uint32_t v = 0u; v < 32u; ++v) {
                logits_partial[t * 32u + v] = 0.0f;
            }
        }
        return;
    }
    for (uint32_t k = 0u; k < q_len; ++k) {
        uint32_t t = tok_start + k;
        uint32_t tok = tokens[t];
        uint32_t pos = positions[t];
        float vb = vision_bias[t] + ((vision_bias[t] > 0.0f) ? blob_salt : 0.0f);
        float acc = (pos == 0u) ? 0.0f : rec_pool[sid * 1024u];
        float prev_kv = 0.0f;
        if (pos > 0u) {
            uint32_t p_idx = (pos - 1u) / 4u;
            uint32_t p_off = (pos - 1u) & 3u;
            uint32_t phys = page_table[s * max_pages + p_idx];
            prev_kv = kv_pool[phys * 1024u + p_off * 4u];
        }
        float next_acc = step_recurrence(acc, prev_kv, tok, pos, vb);
        uint32_t cur_phys = page_table[s * max_pages + (pos / 4u)];
        kv_pool[cur_phys * 1024u + (pos & 3u) * 4u] = next_acc;
        rec_pool[sid * 1024u] = next_acc;
        uint32_t pred = pred_token(next_acc, tok, pos);
        for (uint32_t v = 0u; v < 32u; ++v) {
            logits_partial[t * 32u + v] = (v == pred) ? 5.0f : 0.0f;
        }
    }
}

extern "C" __global__ void tp2_hybrid_step_k3(
    const uint32_t* tokens,
    const uint32_t* positions,
    const uint32_t* query_lens,
    const uint32_t* page_table,
    const uint32_t* slot_ids,
    const float* vision_bias,
    const uint8_t* vision_blob,
    float* kv_pool,
    float* rec_pool,
    float* logits_partial,
    uint32_t* draft_out,
    uint32_t seqs,
    uint32_t max_pages
) {
    if (threadIdx.x != 0) return;
    uint32_t s = blockIdx.x;
    if (s >= seqs) return;
    uint32_t tok_start = 0u;
    for (uint32_t i = 0u; i < s; ++i) {
        tok_start += query_lens[i];
    }
    uint32_t q_len = query_lens[s];
    uint32_t sid = slot_ids[s];
    float blob_salt = (float)((uint32_t)vision_blob[0] + (uint32_t)vision_blob[262143]) * 0.0625f;
    if (sid == 0u) {
        for (uint32_t k = 0u; k < q_len; ++k) {
            uint32_t t = tok_start + k;
            for (uint32_t v = 0u; v < 32u; ++v) {
                logits_partial[t * 32u + v] = 0.0f;
            }
            draft_out[t * 3u + 0u] = 0u;
            draft_out[t * 3u + 1u] = 0u;
            draft_out[t * 3u + 2u] = 0u;
        }
        return;
    }
    for (uint32_t k = 0u; k < q_len; ++k) {
        uint32_t t = tok_start + k;
        uint32_t tok = tokens[t];
        uint32_t pos = positions[t];
        float vb = vision_bias[t] + ((vision_bias[t] > 0.0f) ? blob_salt : 0.0f);
        float acc = (pos == 0u) ? 0.0f : rec_pool[sid * 1024u];
        float prev_kv = 0.0f;
        if (pos > 0u) {
            uint32_t p_idx = (pos - 1u) / 4u;
            uint32_t p_off = (pos - 1u) & 3u;
            uint32_t phys = page_table[s * max_pages + p_idx];
            prev_kv = kv_pool[phys * 1024u + p_off * 4u];
        }
        float next_acc = step_recurrence(acc, prev_kv, tok, pos, vb);
        uint32_t cur_phys = page_table[s * max_pages + (pos / 4u)];
        kv_pool[cur_phys * 1024u + (pos & 3u) * 4u] = next_acc;
        rec_pool[sid * 1024u] = next_acc;
        uint32_t pred = pred_token(next_acc, tok, pos);
        for (uint32_t v = 0u; v < 32u; ++v) {
            logits_partial[t * 32u + v] = (v == pred) ? 5.0f : 0.0f;
        }
        float sim_acc = next_acc;
        float sim_kv = next_acc;
        uint32_t sim_tok = pred;
        uint32_t d[3];
        for (uint32_t j = 0u; j < 3u; ++j) {
            uint32_t sim_pos = pos + 1u + j;
            float na = step_recurrence(sim_acc, sim_kv, sim_tok, sim_pos, 0.0f);
            uint32_t p = pred_token(na, sim_tok, sim_pos);
            d[j] = p;
            sim_acc = na;
            sim_kv = na;
            sim_tok = p;
        }
        uint32_t regime = pos % 3u;
        if (regime == 1u) {
            d[1] = (d[1] + 1u) & 31u;
        } else if (regime == 2u) {
            d[0] = (d[0] + 1u) & 31u;
        }
        draft_out[t * 3u + 0u] = d[0];
        draft_out[t * 3u + 1u] = d[1];
        draft_out[t * 3u + 2u] = d[2];
    }
}

extern "C" __global__ void argmax_tokens_32(
    const float* logits,
    uint32_t* sampled_out,
    uint32_t tokens
) {
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens) return;
    uint32_t best_v = 0u;
    float best_val = logits[t * 32u];
    for (uint32_t v = 1u; v < 32u; ++v) {
        float val = logits[t * 32u + v];
        if (val > best_val) {
            best_val = val;
            best_v = v;
        }
    }
    sampled_out[t] = best_v;
}
"#;

#[test]
fn tp2_hybrid_mtp_speculative_and_multimodal_binary_ipc_gate() {
    use veriengine::model::{
        BatchRole, Capabilities, InputRole, MediaModality, MediaSpan, ModelPackage, OutputRole,
        ServingBindings, StepBatch, StepDispatch, StepInputs,
    };
    use veriengine::step::{
        Access, CollectiveOp, DType, DimExpr, KernelArg, ResourceSlice, StepBuilder, StepGraph,
    };
    use veriengine::weights::{WeightBindings, write_safetensors};

    let target_sm = detect_target_sm();
    let dir = work_dir("tp2-mtp-mm");
    let cu_path = dir.join("tp2_hybrid_mtp_mm.cu");
    let cubin_path = dir.join("tp2_hybrid_mtp_mm.cubin");
    fs::write(&cu_path, TP2_HYBRID_MTP_MM_CU).expect("write tp2_hybrid_mtp_mm.cu");
    let nvcc_out = Command::new("nvcc")
        .args([
            "-cubin",
            "-arch",
            &target_sm,
            cu_path.to_str().unwrap(),
            "-o",
            cubin_path.to_str().unwrap(),
        ])
        .output()
        .expect("nvcc must be available for gpu_topology");
    assert!(
        nvcc_out.status.success(),
        "nvcc failed:\n{}",
        String::from_utf8_lossy(&nvcc_out.stderr)
    );
    let cubin_sha = sha256_hex(&fs::read(&cubin_path).expect("read cubin"));

    let wt_path = dir.join("dummy.safetensors");
    write_safetensors(
        &wt_path,
        &BTreeMap::from([("dummy".to_owned(), (DType::F32, vec![1], vec![0u8; 4]))]),
    )
    .expect("write dummy safetensors");

    const BLOB_BYTES: usize = 256 * 1024;

    struct Tp2HybridMtpMmPkg {
        with_drafts: bool,
        cubin_sha: String,
        target_sm: String,
    }

    impl Tp2HybridMtpMmPkg {
        const MAX_CTX: usize = 64;
        const TPP: u32 = 4;
        const MAX_PAGES: usize = 16;
        const MAX_TOKS: u64 = 64;
        const MAX_SEQS: u64 = 8;
        const VOCAB: u64 = 32;
    }

    impl ModelPackage for Tp2HybridMtpMmPkg {
        fn package_id(&self) -> &str {
            if self.with_drafts {
                "tp2-hybrid-mtp-mm-k3"
            } else {
                "tp2-hybrid-mtp-mm-k0"
            }
        }

        fn capabilities(&self) -> Capabilities {
            Capabilities {
                supports_sampling: true,
                supports_logprobs: false,
                supports_logit_mask: false,
                max_context_tokens: Self::MAX_CTX,
                tool_parser_hint: None,
                requires_turn_boundaries: true,
                max_speculative_tokens: if self.with_drafts { 3 } else { 0 },
                supported_modalities: vec![MediaModality::Image],
                batch_invariant: false,
            }
        }

        fn serving_bindings(&self) -> ServingBindings {
            let mut sb = ServingBindings::new()
                .input(InputRole::TokenIds, "in_tokens")
                .input(InputRole::Positions, "in_positions")
                .input(InputRole::QueryLens, "in_query_lens")
                .input(
                    InputRole::PageTable {
                        state: "kv".to_owned(),
                    },
                    "in_page_table",
                )
                .input(
                    InputRole::SlotIds {
                        state: "rec".to_owned(),
                    },
                    "in_slot_ids",
                )
                .input(
                    InputRole::Custom("vision_bias".to_owned()),
                    "in_vision_bias",
                )
                .input(
                    InputRole::Custom("vision_blob".to_owned()),
                    "in_vision_blob",
                )
                .output(OutputRole::Logits, "out_logits")
                .program_batch("step", BatchRole::tokens_and_seqs("tokens", "seqs"));
            if self.with_drafts {
                sb = sb.output(OutputRole::DraftTokens, "out_draft_tokens");
            }
            sb
        }

        fn weight_bindings(&self) -> WeightBindings {
            WeightBindings::new()
        }

        fn reference_graph(&self) -> StepGraph {
            let mut b = StepBuilder::new();
            let v_tok = b.var("tokens", Self::MAX_TOKS);
            let v_seq = b.var("seqs", Self::MAX_SEQS);
            let tp = b.group("tp", 2);
            let in_tok = b.input("in_tokens", DType::U32, [v_tok]);
            let in_pos = b.input("in_positions", DType::U32, [v_tok]);
            let in_ql = b.input("in_query_lens", DType::U32, [v_seq]);
            let in_pt = b.input(
                "in_page_table",
                DType::U32,
                [DimExpr::var(v_seq) * (Self::MAX_PAGES as u64)],
            );
            let in_sid = b.input("in_slot_ids", DType::U32, [v_seq]);
            let in_vb = b.input("in_vision_bias", DType::F32, [v_tok]);
            let in_blob = b.input(
                "in_vision_blob",
                DType::U8,
                [DimExpr::Const(BLOB_BYTES as u64)],
            );
            let st_kv = b.paged_state("kv", 16, Self::TPP);
            let st_rec = b.per_seq_state("rec", 16);
            let partial = b.workspace(
                "logits_partial",
                DType::F32,
                [DimExpr::var(v_tok), DimExpr::Const(Self::VOCAB)],
            );
            let out_logits = b.output(
                "out_logits",
                DType::F32,
                [DimExpr::var(v_tok), DimExpr::Const(Self::VOCAB)],
            );
            let m = b.module(
                "tp2_hybrid_mod",
                &self.cubin_sha,
                "tp2_hybrid_mtp_mm.cubin",
                ModuleKind::Cubin,
                &self.target_sm,
            );
            let reduce_op = b.op("tp2_allreduce", |o| {
                let src = o.buf("src", DType::F32, Access::In);
                let dst = o.buf("dst", DType::F32, Access::Out);
                let count = o.dim("count");
                o.collective(
                    CollectiveOp::AllReduce,
                    tp,
                    ResourceSlice::param(src),
                    ResourceSlice::param(dst),
                    count,
                );
            });
            if self.with_drafts {
                let out_draft = b.output(
                    "out_draft_tokens",
                    DType::U32,
                    [DimExpr::var(v_tok), DimExpr::Const(3)],
                );
                let step_op = b.op("tp2_hybrid_k3", |o| {
                    let p_tok = o.buf("tok", DType::U32, Access::In);
                    let p_pos = o.buf("pos", DType::U32, Access::In);
                    let p_ql = o.buf("ql", DType::U32, Access::In);
                    let p_pt = o.buf("pt", DType::U32, Access::In);
                    let p_sid = o.buf("sid", DType::U32, Access::In);
                    let p_vb = o.buf("vb", DType::F32, Access::In);
                    let p_blob = o.buf("blob", DType::U8, Access::In);
                    let p_kv = o.state("kv", Access::InOut);
                    let p_rec = o.state("rec", Access::InOut);
                    let p_log = o.buf("logits", DType::F32, Access::Out);
                    let p_dr = o.buf("draft", DType::U32, Access::Out);
                    let d_seq = o.dim("seqs");
                    o.kernel_1d(
                        m,
                        "tp2_hybrid_step_k3",
                        DimExpr::Param(d_seq),
                        32,
                        vec![
                            KernelArg::param(p_tok),
                            KernelArg::param(p_pos),
                            KernelArg::param(p_ql),
                            KernelArg::param(p_pt),
                            KernelArg::param(p_sid),
                            KernelArg::param(p_vb),
                            KernelArg::param(p_blob),
                            KernelArg::param(p_kv),
                            KernelArg::param(p_rec),
                            KernelArg::param(p_log),
                            KernelArg::param(p_dr),
                            KernelArg::dim_u32(d_seq),
                            KernelArg::dim_u32(DimExpr::Const(Self::MAX_PAGES as u64)),
                        ],
                    );
                });
                b.step_program("step", true, |p| {
                    p.call(step_op, |c| {
                        c.buf(in_tok)
                            .buf(in_pos)
                            .buf(in_ql)
                            .buf(in_pt)
                            .buf(in_sid)
                            .buf(in_vb)
                            .buf(in_blob)
                            .state(st_kv)
                            .state(st_rec)
                            .buf(partial)
                            .buf(out_draft)
                            .dim(v_seq);
                    });
                    p.call(reduce_op, |c| {
                        c.buf(partial)
                            .buf(out_logits)
                            .dim(DimExpr::var(v_tok) * Self::VOCAB)
                            .lane(0);
                    });
                });
            } else {
                let step_op = b.op("tp2_hybrid_k0", |o| {
                    let p_tok = o.buf("tok", DType::U32, Access::In);
                    let p_pos = o.buf("pos", DType::U32, Access::In);
                    let p_ql = o.buf("ql", DType::U32, Access::In);
                    let p_pt = o.buf("pt", DType::U32, Access::In);
                    let p_sid = o.buf("sid", DType::U32, Access::In);
                    let p_vb = o.buf("vb", DType::F32, Access::In);
                    let p_blob = o.buf("blob", DType::U8, Access::In);
                    let p_kv = o.state("kv", Access::InOut);
                    let p_rec = o.state("rec", Access::InOut);
                    let p_log = o.buf("logits", DType::F32, Access::Out);
                    let d_seq = o.dim("seqs");
                    o.kernel_1d(
                        m,
                        "tp2_hybrid_step_k0",
                        DimExpr::Param(d_seq),
                        32,
                        vec![
                            KernelArg::param(p_tok),
                            KernelArg::param(p_pos),
                            KernelArg::param(p_ql),
                            KernelArg::param(p_pt),
                            KernelArg::param(p_sid),
                            KernelArg::param(p_vb),
                            KernelArg::param(p_blob),
                            KernelArg::param(p_kv),
                            KernelArg::param(p_rec),
                            KernelArg::param(p_log),
                            KernelArg::dim_u32(d_seq),
                            KernelArg::dim_u32(DimExpr::Const(Self::MAX_PAGES as u64)),
                        ],
                    );
                });
                b.step_program("step", true, |p| {
                    p.call(step_op, |c| {
                        c.buf(in_tok)
                            .buf(in_pos)
                            .buf(in_ql)
                            .buf(in_pt)
                            .buf(in_sid)
                            .buf(in_vb)
                            .buf(in_blob)
                            .state(st_kv)
                            .state(st_rec)
                            .buf(partial)
                            .dim(v_seq);
                    });
                    p.call(reduce_op, |c| {
                        c.buf(partial)
                            .buf(out_logits)
                            .dim(DimExpr::var(v_tok) * Self::VOCAB)
                            .lane(0);
                    });
                });
            }
            b.build()
        }

        fn plan_step(&self, batch: &StepBatch, out: &mut StepInputs) -> StepDispatch {
            out.set_var("tokens", batch.tokens.len() as u64);
            out.set_var("seqs", batch.seq_lens.len() as u64);
            out.set_u32_slice("in_tokens", &batch.tokens);
            out.set_u32_slice("in_positions", &batch.positions);
            out.set_u32_slice("in_query_lens", &batch.query_lens);
            if let Some(pt) = batch.page_tables.get("kv") {
                out.set_u32_slice("in_page_table", pt);
            }
            if let Some(sids) = batch.slot_ids.get("rec") {
                out.set_u32_slice("in_slot_ids", sids);
            }
            let mut vb = vec![0.0f32; batch.tokens.len()];
            let mut blob = vec![0u8; BLOB_BYTES];
            let mut tok_cursor = 0usize;
            for (s, &ql) in batch.query_lens.iter().enumerate() {
                let q = ql as usize;
                if let (Some(spans), Some(custom)) =
                    (batch.seq_media_spans.get(s), batch.seq_custom_inputs.get(s))
                {
                    if let Some(raw_blob) = custom.get("vision_blob")
                        && raw_blob.len() == BLOB_BYTES
                    {
                        blob.copy_from_slice(raw_blob);
                    }
                    if let Some(raw_bytes) = custom.get("vision_bias") {
                        let floats: Vec<f32> = raw_bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|&c| f32::from_le_bytes(c))
                            .collect();
                        let mut float_offset = 0usize;
                        for span in spans {
                            for local_k in 0..q {
                                let pos = batch.positions[tok_cursor + local_k] as usize;
                                if pos >= span.start_pos && pos < span.end_pos() {
                                    let idx = float_offset + (pos - span.start_pos);
                                    if let Some(&val) = floats.get(idx) {
                                        vb[tok_cursor + local_k] = val;
                                    }
                                }
                            }
                            float_offset += span.token_len;
                        }
                    }
                }
                tok_cursor += q;
            }
            out.set_f32_slice("in_vision_bias", &vb);
            out.set_bytes("in_vision_blob", blob);
            StepDispatch::program("step")
        }
    }

    let tp2_topo = build_tp_topology(vec![0, 1], Some(Duration::from_secs(10))).expect("tp2 topo");
    let make_bundle = |with_drafts: bool| {
        ModelRuntimeBundle::new(
            Box::new(Tp2HybridMtpMmPkg {
                with_drafts,
                cubin_sha: cubin_sha.clone(),
                target_sm: target_sm.clone(),
            }),
            &wt_path,
            32,
        )
        .with_artifact_roots(vec![dir.clone()])
        .with_batch_limits(64, 8)
        .with_state_capacity(64, 16)
        .with_topology(tp2_topo.clone())
    };

    // 1. TP=2 lockstep hybrid Paged + PerSeq K=3 MTP speculative verification vs K=0 baseline.
    let prompts = [
        vec![1u32, 4, 7, 10, 13],
        vec![2u32, 5, 8, 11, 14, 17],
        vec![3u32, 6, 9, 12, 15, 18, 21],
    ];
    let max_out = 10usize;
    let run_tp2_batch = |with_drafts: bool| -> (BTreeMap<u64, Vec<u32>>, u64, u64) {
        let handle = spawn_gpu_scheduler(
            make_bundle(with_drafts),
            None,
            GpuSchedulerConfig {
                eager_mode: false,
                supports_sampling: true,
                vericache_dram_frames: 16,
                vericache_tenant_id: "tp2-mtp".to_owned(),
                single_token_batch_buckets: vec![1, 2, 4],
                ..GpuSchedulerConfig::default()
            },
            None,
        )
        .expect("spawn TP=2 hybrid scheduler");
        assert_eq!(
            handle.capabilities().max_speculative_tokens,
            if with_drafts { 3 } else { 0 }
        );
        for (idx, p) in prompts.iter().enumerate() {
            handle
                .submit(make_request(
                    (idx + 1) as u64,
                    p.clone(),
                    max_out,
                    History::Flat,
                ))
                .expect("submit tp2 mtp request");
        }
        let mut out: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
        let mut done = 0usize;
        let mut drafted = 0u64;
        let mut accepted = 0u64;
        while done < prompts.len() {
            let step = handle.recv_step().expect("tp2 step");
            drafted = step.metrics.spec_drafted_tokens;
            accepted = step.metrics.spec_accepted_tokens;
            for upd in step.updates {
                out.entry(upd.id.0)
                    .or_default()
                    .extend(upd.tokens.iter().map(|t| t.token_id));
                if let Some(term) = upd.terminal {
                    assert_eq!(term, TerminalState::Finished(FinishReason::Length));
                    done += 1;
                }
            }
        }
        handle.shutdown();
        (out, drafted, accepted)
    };

    let (base_out, base_drafted, _) = run_tp2_batch(false);
    let (spec_out, spec_drafted, spec_accepted) = run_tp2_batch(true);
    assert_eq!(base_drafted, 0);
    assert!(
        spec_drafted > 0 && spec_accepted > 0 && spec_accepted < spec_drafted,
        "TP=2 speculative verification must exercise both accept & rollback paths: drafted={spec_drafted}, accepted={spec_accepted}"
    );
    for idx in 1..=(prompts.len() as u64) {
        assert_eq!(
            spec_out[&idx], base_out[&idx],
            "TP=2 K=3 hybrid speculative output diverged from K=0 baseline for seq {idx}"
        );
    }

    // 2. TP=2 multimodal MediaSpan VeriCache isolation + 256 KiB binary IPC vision blob delivery.
    let mm_handle = spawn_gpu_scheduler(
        make_bundle(false),
        None,
        GpuSchedulerConfig {
            eager_mode: false,
            supports_sampling: true,
            vericache_dram_frames: 16,
            vericache_tenant_id: "tp2-mm".to_owned(),
            ..GpuSchedulerConfig::default()
        },
        None,
    )
    .expect("spawn TP=2 multimodal scheduler");

    let shared_prompt = vec![10u32, 31, 31, 31, 31, 20, 21, 22, 23];
    let make_mm_custom = |vals: &[f32], blob_byte: u8| -> Arc<BTreeMap<String, Vec<u8>>> {
        let bias_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let blob = vec![blob_byte; BLOB_BYTES];
        Arc::new(BTreeMap::from([
            ("vision_bias".to_owned(), bias_bytes),
            ("vision_blob".to_owned(), blob),
        ]))
    };
    let span_a = vec![MediaSpan {
        start_pos: 1,
        token_len: 4,
        modality: MediaModality::Image,
        content_sha256: [0xAA; 32],
    }];
    let span_b = vec![MediaSpan {
        start_pos: 1,
        token_len: 4,
        modality: MediaModality::Image,
        content_sha256: [0xBB; 32],
    }];
    let run_tp2_mm =
        |id: u64, spans: Vec<MediaSpan>, custom: Arc<BTreeMap<String, Vec<u8>>>| -> Vec<u32> {
            mm_handle
                .submit(QueuedRequest {
                    id: RequestId(id),
                    tenant_id: TenantId("tp2-mm".to_owned()),
                    prompt_tokens: shared_prompt.clone(),
                    max_tokens: 6,
                    history: History::Boundary {
                        turn_end_tokens: vec![8],
                    },
                    sampling: SamplingParams::greedy(),
                    want_logprobs: false,
                    logit_mask: None,
                    abort: AbortFlag::new(),
                    media_spans: spans,
                    custom_inputs: custom,
                })
                .expect("submit tp2 mm req");
            collect_until_terminal(&mm_handle, &[id])[&id].0.clone()
        };

    let out_a1 = run_tp2_mm(
        101,
        span_a.clone(),
        make_mm_custom(&[1.0, 2.0, 3.0, 4.0], 0x10),
    );
    let out_b = run_tp2_mm(102, span_b, make_mm_custom(&[1.0, 2.0, 3.0, 4.0], 0x80));
    let out_a2 = run_tp2_mm(103, span_a, make_mm_custom(&[1.0, 2.0, 3.0, 4.0], 0x10));

    // Concurrent identical-image requests admitted before either seals exercise VeriCache
    // SealMode::InsertIfAbsent page deduplication and WorkerAck::Sealed rank_metas refresh.
    let span_c = vec![MediaSpan {
        start_pos: 1,
        token_len: 4,
        modality: MediaModality::Image,
        content_sha256: [0xCC; 32],
    }];
    let custom_c = make_mm_custom(&[1.0, 2.0, 3.0, 4.0], 0x40);
    for id in [104u64, 105u64] {
        mm_handle
            .submit(QueuedRequest {
                id: RequestId(id),
                tenant_id: TenantId("tp2-mm".to_owned()),
                prompt_tokens: shared_prompt.clone(),
                max_tokens: 6,
                history: History::Boundary {
                    turn_end_tokens: vec![8],
                },
                sampling: SamplingParams::greedy(),
                want_logprobs: false,
                logit_mask: None,
                abort: AbortFlag::new(),
                media_spans: span_c.clone(),
                custom_inputs: Arc::clone(&custom_c),
            })
            .expect("submit concurrent tp2 dedup req");
    }
    let conc_out = collect_until_terminal(&mm_handle, &[104, 105]);
    mm_handle.shutdown();

    assert_ne!(
        out_a1, out_b,
        "TP=2 identical placeholders + identical vision_bias but distinct 256 KiB binary vision_blob & MediaSpan must NOT collide"
    );
    assert_eq!(
        out_a2, out_a1,
        "TP=2 repeat MediaSpan request must match image-A output bit-for-bit across both worker ranks"
    );
    assert_eq!(
        conc_out[&104].0, conc_out[&105].0,
        "concurrent TP=2 requests deduplicating identical prefix pages on SealFullPages must match bit-for-bit"
    );
    assert_ne!(
        conc_out[&104].0, out_a1,
        "distinct MediaSpan image-C must not collide with image-A"
    );

    let _ = fs::remove_dir_all(&dir);
}

fn mutate_topology_weights(base: &TopologyWeights) -> TopologyWeights {
    let mut next = base.clone();
    for v in &mut next.lm_head_w {
        *v = -*v;
    }
    for (idx, v) in next.embed_w.iter_mut().enumerate() {
        *v = if idx % 2 == 0 { -*v } else { *v * 0.5 + 0.125 };
    }
    for v in &mut next.w_o {
        *v = -*v;
    }
    next
}

fn verify_tp2_resilience_controller(dir: &Path, kernel: &TopologyKernelArtifact) {
    use veriengine::app::RuntimeController;
    use veriengine::step::DType;
    use veriengine::weights::write_safetensors;

    let cfg = TopologyModelConfig {
        tp_world: 2,
        include_per_seq: true,
        ..TopologyModelConfig::default()
    };
    let base_weights = TopologyWeights::deterministic(&cfg);
    let refreshed_weights = mutate_topology_weights(&base_weights);
    let prompt_a = vec![1u32, 4, 7, 10, 13, 16, 19, 22, 25, 28];
    let prompt_b = vec![3u32, 6, 9, 12, 15, 18, 21, 24, 27, 30];
    let max_out = 6usize;
    let exp_base_a = base_weights.oracle_generate(&cfg, &prompt_a, max_out);
    let exp_base_b = base_weights.oracle_generate(&cfg, &prompt_b, max_out);
    let exp_ref_a = refreshed_weights.oracle_generate(&cfg, &prompt_a, max_out);
    assert_ne!(
        exp_base_a, exp_ref_a,
        "mutated TP=2 weights must produce distinct argmax trajectory"
    );

    let initial_dir = dir.join("tp2_weights_initial");
    let refreshed_dir = dir.join("tp2_weights_refreshed");
    let bad_dir = dir.join("tp2_weights_bad");
    fs::create_dir_all(&initial_dir).expect("mkdir tp2 initial");
    fs::create_dir_all(&refreshed_dir).expect("mkdir tp2 refreshed");
    fs::create_dir_all(&bad_dir).expect("mkdir tp2 bad");
    let initial_st = initial_dir.join("model.safetensors");
    base_weights
        .write_safetensors_file(&initial_st)
        .expect("write tp2 initial");
    refreshed_weights
        .write_safetensors_file(&refreshed_dir.join("model.safetensors"))
        .expect("write tp2 refreshed");
    write_safetensors(
        bad_dir.join("model.safetensors"),
        &BTreeMap::from([(
            "embed.weight".to_owned(),
            (DType::F32, vec![1u64, 1u64], vec![0u8; 4]),
        )]),
    )
    .expect("write bad tp2 checkpoint");

    let tp2_topo = build_tp_topology(vec![0, 1], Some(Duration::from_secs(15))).expect("tp2 topo");
    let pkg = TopologyModelPackage::try_new(cfg.clone(), kernel).expect("tp2 pkg");
    let ref_graph = veriengine::model::ModelPackage::reference_graph(&pkg);
    let rt_ctrl = RuntimeController::new();
    let bundle = ModelRuntimeBundle::new(Box::new(pkg), &initial_st, cfg.vocab_size as usize)
        .with_artifact_roots(vec![dir.to_path_buf()])
        .with_batch_limits(cfg.max_batch_tokens, cfg.max_batch_seqs)
        .with_state_capacity(64, 16)
        .with_topology(tp2_topo);
    let sched_cfg = GpuSchedulerConfig {
        vericache_dram_frames: 64,
        vericache_per_seq_dram_frames: Some(32),
        single_token_batch_buckets: vec![1, 2, 4],
        batch_invariant: true,
        runtime_controller: Some(rt_ctrl.clone()),
        ..GpuSchedulerConfig::default()
    };
    let handle = spawn_gpu_scheduler_with(
        bundle,
        None,
        sched_cfg,
        BaselineSchedulerFactory::new(BaselineParams {
            max_batch_tokens: cfg.max_batch_tokens,
            max_batch_seqs: cfg.max_batch_seqs,
            max_prompt_chunk_tokens: cfg.max_batch_tokens,
            min_prefix_cache_tokens: 4,
            ..BaselineParams::default()
        })
        .expect("baseline factory"),
        None,
        None,
    )
    .expect("spawn TP=2 resilience sched");
    assert!(handle.capabilities().batch_invariant);

    // 1. Concurrent TP=2 batch_invariant execution + telemetry aggregation across both workers.
    handle
        .submit(make_request(
            1,
            prompt_a.clone(),
            max_out,
            History::Boundary {
                turn_end_tokens: vec![8],
            },
        ))
        .expect("submit tp2 req 1");
    handle
        .submit(make_request(2, prompt_b, max_out, History::Flat))
        .expect("submit tp2 req 2");
    let out1 = collect_until_terminal(&handle, &[1, 2]);
    assert_eq!(out1[&1].0, exp_base_a);
    assert_eq!(out1[&2].0, exp_base_b);

    let st0 = rt_ctrl.refresh_status().expect("tp2 initial status");
    assert_eq!(st0.weight_epoch, 0);
    assert_eq!(st0.graph_generation, 1);
    assert!(st0.batch_invariant);
    assert!(st0.vram_total_bytes > 0);
    assert!(st0.rss_bytes > 0);
    assert!(st0.system_fingerprint.ends_with("-e0-g1-bi1"));

    // 2. Non-fatal malformed checkpoint rejection during preparation must NOT kill workers.
    let err = rt_ctrl
        .refresh_weights_from_dir(&bad_dir)
        .expect_err("malformed TP=2 checkpoint must fail cleanly during preparation");
    assert_eq!(err.category, veriengine::ErrorCategory::WeightArtifact);
    assert_eq!(rt_ctrl.status().weight_epoch, 0);
    handle
        .submit(make_request(3, prompt_a.clone(), max_out, History::Flat))
        .expect("submit post-rejected-refresh req");
    let out3 = collect_until_terminal(&handle, &[3]);
    assert_eq!(out3[&3].0, exp_base_a);

    // 3. Valid non-blocking 2PC weight refresh triggered while TP=2 request 4 is mid-generation.
    handle
        .submit(make_request(
            4,
            prompt_a.clone(),
            max_out,
            History::Boundary {
                turn_end_tokens: vec![8],
            },
        ))
        .expect("submit pre-refresh tp2 req");
    let mut pre_toks = Vec::new();
    let mut refresh_thr = None;
    loop {
        let step = handle.recv_step().expect("tp2 pre-refresh step");
        let mut done = false;
        for upd in step.updates {
            if upd.id.0 == 4 {
                pre_toks.extend(upd.tokens.iter().map(|t| t.token_id));
                if !pre_toks.is_empty() && refresh_thr.is_none() {
                    let ctrl_bg = rt_ctrl.clone();
                    let ref_dir_owned = refreshed_dir.clone();
                    refresh_thr = Some(std::thread::spawn(move || {
                        ctrl_bg.refresh_weights_from_dir(&ref_dir_owned)
                    }));
                }
                if upd.terminal.is_some() {
                    done = true;
                }
            }
        }
        if done {
            break;
        }
    }
    let st1 = refresh_thr
        .expect("tp2 refresh must trigger mid-flight")
        .join()
        .expect("tp2 refresh thread")
        .expect("TP=2 lockstep weight refresh must succeed");
    assert_eq!(pre_toks, exp_base_a);
    assert_eq!(st1.weight_epoch, 1);
    assert_eq!(st1.dram_cached_blocks, 0);
    assert!(st1.system_fingerprint.ends_with("-e1-g1-bi1"));

    handle
        .submit(make_request(
            5,
            prompt_a.clone(),
            max_out,
            History::Boundary {
                turn_end_tokens: vec![8],
            },
        ))
        .expect("submit post-refresh tp2 req");
    let out5 = collect_until_terminal(&handle, &[5]);
    assert_eq!(out5[&5].0, exp_ref_a);

    // 4. Lockstep TP=2 graph hot-swap (gen -> 2).
    let st2 = rt_ctrl
        .swap_graph(
            verify(ref_graph).expect("verify tp2 ref"),
            vec![dir.to_path_buf()],
        )
        .expect("TP=2 lockstep swap_graph must succeed");
    assert_eq!(st2.graph_generation, 2);
    assert!(st2.system_fingerprint.ends_with("-e1-g2-bi1"));
    handle
        .submit(make_request(6, prompt_a, max_out, History::Flat))
        .expect("submit post-swap tp2 req");
    let out6 = collect_until_terminal(&handle, &[6]);
    assert_eq!(out6[&6].0, exp_ref_a);

    handle.shutdown();
}

fn verify_pp2_swap_rejection_and_liveness(dir: &Path, kernel: &TopologyKernelArtifact) {
    use veriengine::app::RuntimeController;

    let cfg = TopologyModelConfig {
        tp_world: 1,
        include_per_seq: true,
        ..TopologyModelConfig::default()
    };
    let weights = TopologyWeights::deterministic(&cfg);
    let wt_path = dir.join("pp2_model.safetensors");
    weights
        .write_safetensors_file(&wt_path)
        .expect("write pp2 weights");
    let pp2_topo = build_pp2_topology([0, 1], &cfg, kernel).expect("pp2 topology");
    let pkg = TopologyModelPackage::try_new(cfg.clone(), kernel).expect("pp2 pkg");
    let single_graph = veriengine::model::ModelPackage::reference_graph(&pkg);
    let rt_ctrl = RuntimeController::new();
    let bundle = ModelRuntimeBundle::new(Box::new(pkg), &wt_path, cfg.vocab_size as usize)
        .with_artifact_roots(vec![dir.to_path_buf()])
        .with_batch_limits(cfg.max_batch_tokens, cfg.max_batch_seqs)
        .with_state_capacity(64, 16)
        .with_topology(pp2_topo);
    let handle = spawn_gpu_scheduler(
        bundle,
        None,
        GpuSchedulerConfig::default().with_runtime_controller(rt_ctrl.clone()),
        None,
    )
    .expect("spawn PP=2 resilience sched");

    // Heterogeneous PP=2 must cleanly reject single-graph swap without harming workers.
    let pp_swap_err = rt_ctrl
        .swap_graph(
            verify(single_graph).expect("verify pp2 single"),
            vec![dir.to_path_buf()],
        )
        .expect_err("heterogeneous PP=2 must reject single-graph swap_graph");
    assert_eq!(pp_swap_err.category, veriengine::ErrorCategory::CallerApi);
    let prompt = vec![2u32, 5, 9, 14, 1, 7, 11];
    let expected = weights.oracle_generate(&cfg, &prompt, 6);
    handle
        .submit(make_request(50, prompt, 6, History::Flat))
        .expect("submit pp2 liveness req");
    let out = collect_until_terminal(&handle, &[50]);
    assert_eq!(out[&50].0, expected);

    handle.shutdown();
}

#[test]
fn tp2_and_pp2_runtime_controller_nonblocking_2pc_refresh_swap_and_batch_invariant() {
    let target_sm = detect_target_sm();
    let dir = work_dir("tp2_pp2_resilience");
    let kernel = compile_topology_kernel(&dir, &target_sm);

    verify_tp2_resilience_controller(&dir, &kernel);
    verify_pp2_swap_rejection_and_liveness(&dir, &kernel);

    let _ = fs::remove_dir_all(&dir);
}

struct ZeroLogitsMtpPkg {
    cubin_sha: String,
    target_sm: String,
}

impl veriengine::model::ModelPackage for ZeroLogitsMtpPkg {
    fn package_id(&self) -> &str {
        "tp2-zero-logits-mtp-k3"
    }
    fn capabilities(&self) -> veriengine::model::Capabilities {
        veriengine::model::Capabilities {
            supports_sampling: false,
            supports_logprobs: false,
            supports_logit_mask: false,
            max_context_tokens: 64,
            tool_parser_hint: None,
            requires_turn_boundaries: true,
            max_speculative_tokens: 3,
            supported_modalities: Vec::new(),
            batch_invariant: false,
        }
    }
    fn serving_bindings(&self) -> veriengine::model::ServingBindings {
        use veriengine::model::{BatchRole, InputRole, OutputRole, ServingBindings};
        ServingBindings::new()
            .input(InputRole::TokenIds, "in_tokens")
            .input(InputRole::Positions, "in_positions")
            .input(InputRole::QueryLens, "in_query_lens")
            .input(
                InputRole::PageTable {
                    state: "kv".to_owned(),
                },
                "in_page_table",
            )
            .input(
                InputRole::SlotIds {
                    state: "rec".to_owned(),
                },
                "in_slot_ids",
            )
            .output(OutputRole::SampledTokens, "out_sampled")
            .output(OutputRole::DraftTokens, "out_draft")
            .program_batch("step", BatchRole::tokens_and_seqs("tokens", "seqs"))
    }
    fn weight_bindings(&self) -> veriengine::weights::WeightBindings {
        veriengine::weights::WeightBindings::new()
    }
    fn reference_graph(&self) -> veriengine::step::StepGraph {
        use veriengine::step::{
            Access, CollectiveOp, DType, DimExpr, KernelArg, ResourceSlice, StepBuilder,
        };
        const BLOB_BYTES: usize = 256 * 1024;
        let mut b = StepBuilder::new();
        let v_tok = b.var("tokens", 64);
        let v_seq = b.var("seqs", 8);
        let tp = b.group("tp", 2);
        let in_tok = b.input("in_tokens", DType::U32, [v_tok]);
        let in_pos = b.input("in_positions", DType::U32, [v_tok]);
        let in_ql = b.input("in_query_lens", DType::U32, [v_seq]);
        let in_pt = b.input("in_page_table", DType::U32, [DimExpr::var(v_seq) * 16]);
        let in_sid = b.input("in_slot_ids", DType::U32, [v_seq]);
        let in_vb = b.input("in_vision_bias", DType::F32, [v_tok]);
        let in_blob = b.input(
            "in_vision_blob",
            DType::U8,
            [DimExpr::Const(BLOB_BYTES as u64)],
        );
        let st_kv = b.paged_state("kv", 16, 4);
        let st_rec = b.per_seq_state("rec", 16);
        let partial = b.workspace(
            "logits_partial",
            DType::F32,
            [DimExpr::var(v_tok), DimExpr::Const(32)],
        );
        let reduced = b.workspace(
            "logits_reduced",
            DType::F32,
            [DimExpr::var(v_tok), DimExpr::Const(32)],
        );
        let out_sampled = b.output("out_sampled", DType::U32, [v_tok]);
        let out_draft = b.output(
            "out_draft",
            DType::U32,
            [DimExpr::var(v_tok), DimExpr::Const(3)],
        );
        let m = b.module(
            "m",
            &self.cubin_sha,
            "tp2_hybrid_mtp_mm.cubin",
            ModuleKind::Cubin,
            &self.target_sm,
        );
        let step_op = b.op("step_k3", |o| {
            let p_tok = o.buf("tok", DType::U32, Access::In);
            let p_pos = o.buf("pos", DType::U32, Access::In);
            let p_ql = o.buf("ql", DType::U32, Access::In);
            let p_pt = o.buf("pt", DType::U32, Access::In);
            let p_sid = o.buf("sid", DType::U32, Access::In);
            let p_vb = o.buf("vb", DType::F32, Access::In);
            let p_blob = o.buf("blob", DType::U8, Access::In);
            let p_kv = o.state("kv", Access::InOut);
            let p_rec = o.state("rec", Access::InOut);
            let p_log = o.buf("logits", DType::F32, Access::Out);
            let p_dr = o.buf("draft", DType::U32, Access::Out);
            let d_seq = o.dim("seqs");
            o.kernel_1d(
                m,
                "tp2_hybrid_step_k3",
                DimExpr::Param(d_seq),
                32,
                vec![
                    KernelArg::param(p_tok),
                    KernelArg::param(p_pos),
                    KernelArg::param(p_ql),
                    KernelArg::param(p_pt),
                    KernelArg::param(p_sid),
                    KernelArg::param(p_vb),
                    KernelArg::param(p_blob),
                    KernelArg::param(p_kv),
                    KernelArg::param(p_rec),
                    KernelArg::param(p_log),
                    KernelArg::param(p_dr),
                    KernelArg::dim_u32(d_seq),
                    KernelArg::dim_u32(16),
                ],
            );
        });
        let reduce_op = b.op("reduce", |o| {
            let src = o.buf("src", DType::F32, Access::In);
            let dst = o.buf("dst", DType::F32, Access::Out);
            let count = o.dim("count");
            o.collective(
                CollectiveOp::AllReduce,
                tp,
                ResourceSlice::param(src),
                ResourceSlice::param(dst),
                count,
            );
        });
        let argmax_op = b.op("argmax", |o| {
            let log = o.buf("log", DType::F32, Access::In);
            let out = o.buf("out", DType::U32, Access::Out);
            let n = o.dim("n");
            o.kernel_1d(
                m,
                "argmax_tokens_32",
                DimExpr::ceil_div(DimExpr::param(n), 32),
                32,
                vec![
                    KernelArg::param(log),
                    KernelArg::param(out),
                    KernelArg::dim_u32(n),
                ],
            );
        });
        b.step_program("step", true, |p| {
            p.call(step_op, |c| {
                c.buf(in_tok)
                    .buf(in_pos)
                    .buf(in_ql)
                    .buf(in_pt)
                    .buf(in_sid)
                    .buf(in_vb)
                    .buf(in_blob)
                    .state(st_kv)
                    .state(st_rec)
                    .buf(partial)
                    .buf(out_draft)
                    .dim(v_seq);
            });
            p.call(reduce_op, |c| {
                c.buf(partial)
                    .buf(reduced)
                    .dim(DimExpr::var(v_tok) * 32)
                    .lane(0);
            });
            p.call(argmax_op, |c| {
                c.buf(reduced).buf(out_sampled).dim(v_tok);
            });
        });
        b.build()
    }
    fn plan_step(
        &self,
        batch: &veriengine::model::StepBatch,
        out: &mut veriengine::model::StepInputs,
    ) -> veriengine::model::StepDispatch {
        const BLOB_BYTES: usize = 256 * 1024;
        out.set_var("tokens", batch.tokens.len() as u64);
        out.set_var("seqs", batch.seq_lens.len() as u64);
        out.set_u32_slice("in_tokens", &batch.tokens);
        out.set_u32_slice("in_positions", &batch.positions);
        out.set_u32_slice("in_query_lens", &batch.query_lens);
        if let Some(pt) = batch.page_tables.get("kv") {
            out.set_u32_slice("in_page_table", pt);
        }
        if let Some(sids) = batch.slot_ids.get("rec") {
            out.set_u32_slice("in_slot_ids", sids);
        }
        out.set_f32_slice("in_vision_bias", &vec![0.0f32; batch.tokens.len()]);
        out.set_bytes("in_vision_blob", vec![0u8; BLOB_BYTES]);
        veriengine::model::StepDispatch::program("step")
    }
}

#[test]
fn tp2_greedy_mtp_sampled_tokens_zero_logits_fast_path() {
    use veriengine::app::DistributedTopology;
    use veriengine::step::DType;
    use veriengine::weights::write_safetensors;

    let target_sm = detect_target_sm();
    let dir = work_dir("tp2-mtp-zero-logits");
    let cu_path = dir.join("tp2_hybrid_mtp_mm.cu");
    let cubin_path = dir.join("tp2_hybrid_mtp_mm.cubin");
    fs::write(&cu_path, TP2_HYBRID_MTP_MM_CU).expect("write cu");
    let nvcc_out = Command::new("nvcc")
        .args([
            "-cubin",
            "-arch",
            &target_sm,
            cu_path.to_str().unwrap(),
            "-o",
            cubin_path.to_str().unwrap(),
        ])
        .output()
        .expect("nvcc");
    assert!(
        nvcc_out.status.success(),
        "nvcc failed:\n{}",
        String::from_utf8_lossy(&nvcc_out.stderr)
    );
    let cubin_sha = sha256_hex(&fs::read(&cubin_path).expect("read cubin"));
    let wt_path = dir.join("dummy.safetensors");
    write_safetensors(
        &wt_path,
        &BTreeMap::from([("dummy".to_owned(), (DType::F32, vec![1], vec![0u8; 4]))]),
    )
    .expect("write dummy safetensors");

    let oracle = |prompt: &[u32], max_out: usize| -> Vec<u32> {
        let mut acc = 0.0f32;
        let mut prev_kv = 0.0f32;
        let mut last_pred = 0u32;
        let mut pos = 0u32;
        for &tok in prompt {
            let na = acc * 0.5
                + prev_kv * 0.25
                + ((tok & 31) + 1) as f32
                + ((pos & 7) + 1) as f32 * 0.125;
            last_pred =
                ((na * 16.0) as u32 ^ (pos.wrapping_mul(5).wrapping_add(tok.wrapping_mul(3)))) & 31;
            acc = na;
            prev_kv = na;
            pos += 1;
        }
        let mut out = vec![last_pred];
        while out.len() < max_out {
            let tok = last_pred;
            let na = acc * 0.5
                + prev_kv * 0.25
                + ((tok & 31) + 1) as f32
                + ((pos & 7) + 1) as f32 * 0.125;
            last_pred =
                ((na * 16.0) as u32 ^ (pos.wrapping_mul(5).wrapping_add(tok.wrapping_mul(3)))) & 31;
            acc = na;
            prev_kv = na;
            pos += 1;
            out.push(last_pred);
        }
        out
    };

    let tp2_topo = DistributedTopology::from_group_specs(vec![0, 1], &["tp=2@1".to_owned()])
        .expect("from_group_specs tp=2@1")
        .with_step_timeout(Duration::from_secs(10))
        .expect("timeout");
    let bundle = ModelRuntimeBundle::new(
        Box::new(ZeroLogitsMtpPkg {
            cubin_sha,
            target_sm,
        }),
        &wt_path,
        32,
    )
    .with_artifact_roots(vec![dir.clone()])
    .with_batch_limits(64, 8)
    .with_state_capacity(64, 16)
    .with_topology(tp2_topo);

    let handle = spawn_gpu_scheduler(
        bundle,
        None,
        GpuSchedulerConfig {
            eager_mode: false,
            supports_sampling: false,
            single_token_batch_buckets: vec![1, 2, 4],
            ..GpuSchedulerConfig::default()
        },
        None,
    )
    .expect("spawn zero-logits TP=2 MTP scheduler");

    let prompts = [
        vec![1u32, 4, 7, 10, 13],
        vec![2u32, 5, 8, 11, 14, 17],
        vec![3u32, 6, 9, 12, 15, 18, 21],
    ];
    let max_out = 10usize;
    for (i, p) in prompts.iter().enumerate() {
        handle
            .submit(make_request(
                (i + 1) as u64,
                p.clone(),
                max_out,
                History::Flat,
            ))
            .expect("submit");
    }
    let mut got: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    let mut done = 0usize;
    let mut drafted = 0u64;
    let mut accepted = 0u64;
    let mut saw_multi_tok_step = false;
    while done < prompts.len() {
        let step = handle.recv_step().expect("step");
        drafted = step.metrics.spec_drafted_tokens;
        accepted = step.metrics.spec_accepted_tokens;
        for upd in step.updates {
            if upd.tokens.len() > 1 {
                saw_multi_tok_step = true;
            }
            got.entry(upd.id.0)
                .or_default()
                .extend(upd.tokens.iter().map(|t| t.token_id));
            if let Some(term) = upd.terminal {
                assert_eq!(term, TerminalState::Finished(FinishReason::Length));
                done += 1;
            }
        }
    }
    handle.shutdown();

    assert!(
        drafted > 0 && accepted > 0,
        "expected speculative drafts/accepts, got {drafted}/{accepted}"
    );
    assert!(
        saw_multi_tok_step,
        "expected >= 1 step emitting multiple accepted tokens"
    );
    for (i, p) in prompts.iter().enumerate() {
        let id = (i + 1) as u64;
        assert_eq!(
            got[&id],
            oracle(p, max_out),
            "zero-logits TP=2 MTP diverged on req {id}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}
