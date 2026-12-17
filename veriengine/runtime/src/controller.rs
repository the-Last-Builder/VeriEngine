//! Thread-safe online runtime control handle ([`RuntimeController`]) and non-blocking telemetry
//! snapshot ([`RuntimeStatusSnapshot`]) for stall-free weight refresh, graph hot-swap, and
//! CUDA-thread-owned VRAM/RSS/cache observability across single-GPU and distributed clusters.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use veriengine_contract::{ServingBindings, compute_system_fingerprint};
use veriengine_cuda::{
    PreparedGraphSwap, PreparedWeightRefresh, WeightRefreshSpec, prepare_graph_swap_off_thread,
    prepare_weight_refresh_from_dir,
};
use veriengine_opt::resolve_profile;
use veriengine_step::{DType, Diagnostic, StepGraph, VerifiedStepGraph, verify};

use crate::runner::validate_swap_capabilities;

const STATUS_REFRESH_TIMEOUT: Duration = Duration::from_secs(15);
const ADMIN_OP_TIMEOUT: Duration = Duration::from_secs(120);

fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Non-blocking snapshot of active runtime identity, drain status, memory telemetry, and
/// `VeriCache` tier occupancy sampled strictly on the CUDA-owning scheduler or worker thread.
#[must_use]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeStatusSnapshot {
    /// Deterministic OpenAI-compatible fingerprint (`ve-<manifest12>-e<epoch>-g<gen>-bi<0|1>`).
    pub system_fingerprint: String,
    /// Active compiled `StepGraph` SHA-256 hex digest.
    pub manifest_sha256: String,
    /// Monotonic cache namespace epoch incremented on weight refresh and prefix-cache reset.
    pub weight_epoch: u64,
    /// Monotonic compiled-graph generation incremented on every committed `swap_graph`.
    pub graph_generation: u64,
    /// Whether bitwise batch-invariant execution mode is active.
    pub batch_invariant: bool,
    /// Whether the backend is currently pausing new admissions to drain active requests before
    /// committing a weight refresh, graph hot-swap or prefix-cache reset.
    pub draining: bool,
    /// Total GPU VRAM currently in use across local device(s) (`total - free` from `cuMemGetInfo_v2`).
    pub vram_used_bytes: u64,
    /// Total GPU VRAM capacity across local device(s) (`cuMemGetInfo_v2`).
    pub vram_total_bytes: u64,
    /// Host process resident set size (`VmRSS`) in bytes (summed across workers for clusters).
    pub rss_bytes: u64,
    /// Currently free pages in the hot GPU paged state pool.
    pub free_pages: usize,
    /// Currently occupied usable slots in the hot GPU `PerSeq` state pool.
    pub active_slots: usize,
    /// Currently free usable slots in the hot GPU `PerSeq` state pool.
    pub free_slots: usize,
    /// Cached published/sealing blocks currently resident in the `VeriCache` Host DRAM tier.
    pub dram_cached_blocks: usize,
    /// Cached published/sealing blocks currently resident in the `VeriCache` local NVMe tier.
    pub nvme_cached_blocks: usize,
}

/// Reads current process resident set size (`VmRSS`) in bytes from `/proc/self/status` (pure safe Rust).
#[must_use]
pub(crate) fn sample_process_rss_bytes() -> u64 {
    let Ok(raw) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb_str) = rest.split_whitespace().next()
                && let Ok(kb) = kb_str.parse::<u64>()
            {
                return kb.saturating_mul(1024);
            }
            break;
        }
    }
    0
}

pub(crate) enum RuntimeBackendCmd {
    ResetCache {
        reply: mpsc::SyncSender<Result<usize, Diagnostic>>,
    },
    RefreshStatus {
        reply: mpsc::SyncSender<Result<RuntimeStatusSnapshot, Diagnostic>>,
    },
    CommitSingleGpuWeights {
        prepared: Box<PreparedWeightRefresh>,
        reply: mpsc::SyncSender<Result<RuntimeStatusSnapshot, Diagnostic>>,
    },
    CommitSingleGpuSwap {
        prepared: Box<PreparedGraphSwap>,
        new_manifest_sha256: String,
        new_graph: Box<StepGraph>,
        reply: mpsc::SyncSender<Result<RuntimeStatusSnapshot, Diagnostic>>,
    },
    ClusterRefreshWeights {
        weights_dir: PathBuf,
        reply: mpsc::SyncSender<Result<RuntimeStatusSnapshot, Diagnostic>>,
    },
    ClusterSwapGraph {
        graph: Box<StepGraph>,
        extra_artifact_roots: Vec<PathBuf>,
        new_manifest_sha256: String,
        reply: mpsc::SyncSender<Result<RuntimeStatusSnapshot, Diagnostic>>,
    },
}

pub(crate) type RuntimeCmdRx = Receiver<RuntimeBackendCmd>;
type WakerFn = Arc<dyn Fn() + Send + Sync>;
type AttachedDispatch = (AttachedBackendMeta, Sender<RuntimeBackendCmd>, WakerFn);

#[derive(Clone)]
pub(crate) struct SingleGpuAttachMeta {
    pub(crate) package_id: String,
    pub(crate) reference_graph: StepGraph,
    pub(crate) active_graph: StepGraph,
    pub(crate) serving_bindings: ServingBindings,
    pub(crate) device_sm: (u32, u32),
    pub(crate) base_artifact_roots: Vec<PathBuf>,
    pub(crate) weight_refresh_spec: WeightRefreshSpec,
    pub(crate) logits_dtype: DType,
    pub(crate) supports_sampled_tokens: bool,
    pub(crate) max_speculative_tokens: usize,
    pub(crate) max_context_tokens: usize,
    pub(crate) batch_invariant: bool,
}

#[derive(Clone)]
pub(crate) struct ClusterAttachMeta {
    pub(crate) package_id: String,
    pub(crate) reference_graph: StepGraph,
    pub(crate) serving_bindings: ServingBindings,
    pub(crate) logits_dtype: DType,
    pub(crate) supports_sampled_tokens: bool,
    pub(crate) max_speculative_tokens: usize,
    pub(crate) max_context_tokens: usize,
    pub(crate) batch_invariant: bool,
    pub(crate) is_heterogeneous_pp: bool,
}

#[derive(Clone)]
enum AttachedBackendMeta {
    SingleGpu(Box<SingleGpuAttachMeta>),
    Cluster(Box<ClusterAttachMeta>),
}

struct RuntimeControllerState {
    attached: Option<AttachedBackendMeta>,
    cmd_tx: Option<Sender<RuntimeBackendCmd>>,
    waker: Option<Arc<dyn Fn() + Send + Sync>>,
    snapshot: RuntimeStatusSnapshot,
}

/// Thread-safe (`Clone + Send + Sync`) runtime control handle attached to a live single-GPU or
/// distributed cluster scheduler via `GpuSchedulerConfig::with_runtime_controller`.
///
/// Supports non-blocking status inspection (`status`), on-demand CUDA-thread telemetry refresh
/// (`refresh_status`), atomic drain-and-commit RL weight reloads (`refresh_weights_from_dir`),
/// and atomic online `StepGraph` hot-swaps (`swap_graph`, `swap_graph_from_profile`) without
/// calling any CUDA Driver API on caller or HTTP threads.
#[must_use]
#[derive(Clone)]
pub struct RuntimeController {
    inner: Arc<Mutex<RuntimeControllerState>>,
    op_lock: Arc<Mutex<()>>,
    pending_cmds: Arc<AtomicUsize>,
}

impl std::fmt::Debug for RuntimeController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guard = lock_unpoisoned(&self.inner);
        f.debug_struct("RuntimeController")
            .field("attached", &guard.attached.is_some())
            .field("system_fingerprint", &guard.snapshot.system_fingerprint)
            .field("weight_epoch", &guard.snapshot.weight_epoch)
            .field("graph_generation", &guard.snapshot.graph_generation)
            .finish()
    }
}

impl Default for RuntimeController {
    fn default() -> Self {
        Self::new()
    }
}

impl RuntimeController {
    /// Creates a detached [`RuntimeController`] ready to bind to a scheduler configuration.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(RuntimeControllerState {
                attached: None,
                cmd_tx: None,
                waker: None,
                snapshot: RuntimeStatusSnapshot::default(),
            })),
            op_lock: Arc::new(Mutex::new(())),
            pending_cmds: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Returns `true` while a live GPU or distributed cluster backend is attached.
    #[must_use]
    pub fn is_attached(&self) -> bool {
        lock_unpoisoned(&self.inner).cmd_tx.is_some()
    }

    /// Returns the latest cached [`RuntimeStatusSnapshot`] immediately (zero CUDA Driver calls;
    /// safe on high-QPS HTTP `/health` and `/metrics` handlers).
    pub fn status(&self) -> RuntimeStatusSnapshot {
        lock_unpoisoned(&self.inner).snapshot.clone()
    }

    /// Triggers an immediate telemetry sample on the CUDA-owning scheduler/worker thread and
    /// returns the freshly captured [`RuntimeStatusSnapshot`].
    pub fn refresh_status(&self) -> Result<RuntimeStatusSnapshot, Diagnostic> {
        let (tx, waker) = self.require_channel("RuntimeController::refresh_status")?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.pending_cmds.fetch_add(1, Ordering::AcqRel);
        if tx
            .send(RuntimeBackendCmd::RefreshStatus { reply: reply_tx })
            .is_err()
        {
            self.pending_cmds.fetch_sub(1, Ordering::AcqRel);
            return Err(detached_err(
                "RuntimeController::refresh_status",
                "backend exited before sampling runtime status",
            ));
        }
        waker();
        reply_rx
            .recv_timeout(STATUS_REFRESH_TIMEOUT)
            .map_err(|err| {
                Diagnostic::cuda_driver(
                    "RuntimeController::refresh_status",
                    "runtime status sample reply",
                    err.to_string(),
                    "timed out waiting for CUDA-thread runtime status sample",
                )
            })?
    }

    /// Validates all external `Weight` and refreshable `Staging` checkpoint bindings in
    /// `weights_dir` off the execution loop (zero stall), pauses new request admissions until
    /// in-flight requests drain to zero, commits the updated weights in place at identical
    /// permanent device addresses, advances `weight_epoch`, and unlinks stale `VeriCache` entries.
    pub fn refresh_weights_from_dir(
        &self,
        weights_dir: &Path,
    ) -> Result<RuntimeStatusSnapshot, Diagnostic> {
        let _op_guard = lock_unpoisoned(&self.op_lock);
        let (meta, tx, waker) =
            self.require_attached("RuntimeController::refresh_weights_from_dir")?;

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let cmd = match meta {
            AttachedBackendMeta::SingleGpu(sg) => {
                // Pure-CPU off-thread validation on caller thread (zero CUDA calls, zero decode stall).
                let prepared =
                    prepare_weight_refresh_from_dir(weights_dir, &sg.weight_refresh_spec)?;
                RuntimeBackendCmd::CommitSingleGpuWeights {
                    prepared: Box::new(prepared),
                    reply: reply_tx,
                }
            }
            AttachedBackendMeta::Cluster(_) => RuntimeBackendCmd::ClusterRefreshWeights {
                weights_dir: weights_dir.to_path_buf(),
                reply: reply_tx,
            },
        };

        self.pending_cmds.fetch_add(1, Ordering::AcqRel);
        if tx.send(cmd).is_err() {
            self.pending_cmds.fetch_sub(1, Ordering::AcqRel);
            return Err(detached_err(
                "RuntimeController::refresh_weights_from_dir",
                "backend exited before committing weight refresh",
            ));
        }
        waker();
        reply_rx.recv_timeout(ADMIN_OP_TIMEOUT).map_err(|err| {
            Diagnostic::cuda_driver(
                "RuntimeController::refresh_weights_from_dir",
                "weight refresh commit reply",
                err.to_string(),
                "timed out waiting for atomic weight refresh commit",
            )
        })?
    }

    /// Pre-verifies swap compatibility, capability invariance, SM tags, SHA-256 digests, and
    /// multicast provenance off the execution loop (zero stall), pauses new request admissions
    /// until in-flight requests drain to zero, and atomically hot-swaps the active `StepGraph`
    /// while reusing permanent weights, `StatePools`, and `workspace_arena`.
    pub fn swap_graph(
        &self,
        new_verified: VerifiedStepGraph,
        extra_artifact_roots: Vec<PathBuf>,
    ) -> Result<RuntimeStatusSnapshot, Diagnostic> {
        let _op_guard = lock_unpoisoned(&self.op_lock);
        let (meta, tx, waker) = self.require_attached("RuntimeController::swap_graph")?;

        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let cmd = match meta {
            AttachedBackendMeta::SingleGpu(sg) => {
                let new_manifest_sha256 = validate_swap_capabilities(
                    &sg.serving_bindings,
                    sg.logits_dtype,
                    sg.supports_sampled_tokens,
                    sg.max_speculative_tokens,
                    sg.max_context_tokens,
                    &new_verified,
                )?;
                let mut merged_roots = extra_artifact_roots;
                merged_roots.extend(sg.base_artifact_roots);
                let new_graph = new_verified.graph().clone();
                let prepared = prepare_graph_swap_off_thread(
                    &sg.active_graph,
                    sg.device_sm,
                    new_verified,
                    merged_roots,
                )?;
                RuntimeBackendCmd::CommitSingleGpuSwap {
                    prepared: Box::new(prepared),
                    new_manifest_sha256,
                    new_graph: Box::new(new_graph),
                    reply: reply_tx,
                }
            }
            AttachedBackendMeta::Cluster(cl) => {
                if cl.is_heterogeneous_pp {
                    return Err(Diagnostic::caller_api(
                        "RuntimeController::swap_graph",
                        "homogeneous TP/EP/CP distributed topology",
                        "heterogeneous pipeline-parallel rank_stages",
                        "single-graph swap_graph is unsupported on heterogeneous pipeline-parallel clusters",
                    ));
                }
                let new_manifest_sha256 = validate_swap_capabilities(
                    &cl.serving_bindings,
                    cl.logits_dtype,
                    cl.supports_sampled_tokens,
                    cl.max_speculative_tokens,
                    cl.max_context_tokens,
                    &new_verified,
                )?;
                RuntimeBackendCmd::ClusterSwapGraph {
                    graph: Box::new(new_verified.graph().clone()),
                    extra_artifact_roots,
                    new_manifest_sha256,
                    reply: reply_tx,
                }
            }
        };

        self.pending_cmds.fetch_add(1, Ordering::AcqRel);
        if tx.send(cmd).is_err() {
            self.pending_cmds.fetch_sub(1, Ordering::AcqRel);
            return Err(detached_err(
                "RuntimeController::swap_graph",
                "backend exited before committing graph hot-swap",
            ));
        }
        waker();
        reply_rx.recv_timeout(ADMIN_OP_TIMEOUT).map_err(|err| {
            Diagnostic::cuda_driver(
                "RuntimeController::swap_graph",
                "graph hot-swap commit reply",
                err.to_string(),
                "timed out waiting for atomic graph hot-swap commit",
            )
        })?
    }

    /// Resolves a static `profiles/*.toml` manifest against the attached model package, enforces
    /// `batch_invariant` monotonicity, and delegates to [`Self::swap_graph`].
    pub fn swap_graph_from_profile(
        &self,
        profile_path: &Path,
    ) -> Result<RuntimeStatusSnapshot, Diagnostic> {
        let (package_id, reference_graph, active_batch_invariant) = {
            let guard = lock_unpoisoned(&self.inner);
            match &guard.attached {
                Some(AttachedBackendMeta::SingleGpu(sg)) => (
                    sg.package_id.clone(),
                    sg.reference_graph.clone(),
                    sg.batch_invariant,
                ),
                Some(AttachedBackendMeta::Cluster(cl)) => (
                    cl.package_id.clone(),
                    cl.reference_graph.clone(),
                    cl.batch_invariant,
                ),
                None => {
                    return Err(detached_err(
                        "RuntimeController::swap_graph_from_profile",
                        "RuntimeController is not attached to a live scheduler",
                    ));
                }
            }
        };
        let resolved =
            resolve_profile(profile_path, &package_id, &reference_graph).map_err(|errs| {
                Diagnostic::verify(
                    profile_path.display().to_string(),
                    "valid verified profile manifest",
                    errs.to_string(),
                    "failed to resolve profile manifest for swap_graph_from_profile",
                )
            })?;
        if active_batch_invariant && !resolved.batch_invariant {
            return Err(Diagnostic::verify(
                profile_path.display().to_string(),
                "profile with batch_invariant = true matching running engine",
                "batch_invariant = false",
                "cannot hot-swap a batch-invariant engine to a non-batch-invariant profile",
            ));
        }
        let extra_roots = profile_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| vec![p.to_path_buf()])
            .unwrap_or_default();
        self.swap_graph(resolved.verified_graph, extra_roots)
    }

    /// Reads, statically verifies, and atomically hot-swaps a serialized `StepGraph` JSON file.
    pub fn swap_graph_from_json_file(
        &self,
        graph_path: &Path,
        extra_artifact_roots: Vec<PathBuf>,
    ) -> Result<RuntimeStatusSnapshot, Diagnostic> {
        let raw = fs::read_to_string(graph_path).map_err(|err| {
            Diagnostic::caller_api(
                graph_path.display().to_string(),
                "readable StepGraph JSON file",
                err.to_string(),
                "failed to read StepGraph JSON for swap_graph_from_json_file",
            )
        })?;
        let graph: StepGraph = serde_json::from_str(&raw).map_err(|err| {
            Diagnostic::verify(
                graph_path.display().to_string(),
                "valid StepGraph JSON",
                err.to_string(),
                "failed to parse StepGraph JSON for swap_graph_from_json_file",
            )
        })?;
        let verified = verify(graph).map_err(|errs| {
            Diagnostic::verify(
                graph_path.display().to_string(),
                "statically verified StepGraph",
                errs.to_string(),
                "static verification failed for swap_graph_from_json_file",
            )
        })?;
        self.swap_graph(verified, extra_artifact_roots)
    }

    pub(crate) fn pending_cmds_counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.pending_cmds)
    }

    pub(crate) fn attach_single_gpu(
        &self,
        meta: SingleGpuAttachMeta,
        initial_snapshot: RuntimeStatusSnapshot,
        cmd_tx: Sender<RuntimeBackendCmd>,
        waker: Arc<dyn Fn() + Send + Sync>,
    ) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.attached = Some(AttachedBackendMeta::SingleGpu(Box::new(meta)));
        guard.cmd_tx = Some(cmd_tx);
        guard.waker = Some(waker);
        guard.snapshot = initial_snapshot;
    }

    pub(crate) fn attach_cluster(
        &self,
        meta: ClusterAttachMeta,
        initial_snapshot: RuntimeStatusSnapshot,
        cmd_tx: Sender<RuntimeBackendCmd>,
        waker: Arc<dyn Fn() + Send + Sync>,
    ) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.attached = Some(AttachedBackendMeta::Cluster(Box::new(meta)));
        guard.cmd_tx = Some(cmd_tx);
        guard.waker = Some(waker);
        guard.snapshot = initial_snapshot;
    }

    pub(crate) fn update_snapshot(&self, snapshot: RuntimeStatusSnapshot) {
        lock_unpoisoned(&self.inner).snapshot = snapshot;
    }

    pub(crate) fn set_draining(&self, draining: bool) {
        lock_unpoisoned(&self.inner).snapshot.draining = draining;
    }

    pub(crate) fn update_single_gpu_active_graph(&self, new_graph: StepGraph) {
        let mut guard = lock_unpoisoned(&self.inner);
        if let Some(AttachedBackendMeta::SingleGpu(ref mut sg)) = guard.attached {
            sg.active_graph = new_graph;
        }
    }

    pub(crate) fn detach_backend(&self) {
        let mut guard = lock_unpoisoned(&self.inner);
        guard.attached = None;
        guard.cmd_tx = None;
        guard.waker = None;
        guard.snapshot.draining = false;
    }

    fn require_channel(
        &self,
        subject: &str,
    ) -> Result<(Sender<RuntimeBackendCmd>, WakerFn), Diagnostic> {
        let guard = lock_unpoisoned(&self.inner);
        match (&guard.cmd_tx, &guard.waker) {
            (Some(tx), Some(waker)) => Ok((tx.clone(), Arc::clone(waker))),
            _ => Err(detached_err(
                subject,
                "RuntimeController is not attached to a live scheduler",
            )),
        }
    }

    fn require_attached(&self, subject: &str) -> Result<AttachedDispatch, Diagnostic> {
        let guard = lock_unpoisoned(&self.inner);
        match (&guard.attached, &guard.cmd_tx, &guard.waker) {
            (Some(meta), Some(tx), Some(waker)) => {
                Ok((meta.clone(), tx.clone(), Arc::clone(waker)))
            }
            _ => Err(detached_err(
                subject,
                "RuntimeController is not attached to a live scheduler",
            )),
        }
    }
}

/// Drains active requests and invalidates all cached pages and recurrent checkpoints without
/// reloading weights or graphs. Returns the number of resident blocks unlinked across ranks.
pub fn reset_cache(controller: &RuntimeController) -> Result<usize, Diagnostic> {
    let _op_guard = lock_unpoisoned(&controller.op_lock);
    let (tx, waker) = controller.require_channel("reset_cache")?;
    let (reply, rx) = mpsc::sync_channel(1);
    controller.pending_cmds.fetch_add(1, Ordering::AcqRel);
    if tx.send(RuntimeBackendCmd::ResetCache { reply }).is_err() {
        controller.pending_cmds.fetch_sub(1, Ordering::AcqRel);
        return Err(detached_err(
            "reset_cache",
            "backend exited before cache reset",
        ));
    }
    waker();
    rx.recv_timeout(ADMIN_OP_TIMEOUT).map_err(|err| {
        Diagnostic::cuda_driver(
            "reset_cache",
            "cache reset reply after active leases drain",
            err.to_string(),
            "failed waiting for prefix-cache reset",
        )
    })?
}

pub(crate) fn build_status_snapshot(
    manifest_sha256: String,
    weight_epoch: u64,
    graph_generation: u64,
    batch_invariant: bool,
    draining: bool,
    memory: (u64, u64, u64),
    pool_counts: (usize, usize, usize, usize, usize),
) -> RuntimeStatusSnapshot {
    let system_fingerprint = compute_system_fingerprint(
        &manifest_sha256,
        weight_epoch,
        graph_generation,
        batch_invariant,
    );
    RuntimeStatusSnapshot {
        system_fingerprint,
        manifest_sha256,
        weight_epoch,
        graph_generation,
        batch_invariant,
        draining,
        vram_used_bytes: memory.0,
        vram_total_bytes: memory.1,
        rss_bytes: memory.2,
        free_pages: pool_counts.0,
        active_slots: pool_counts.1,
        free_slots: pool_counts.2,
        dram_cached_blocks: pool_counts.3,
        nvme_cached_blocks: pool_counts.4,
    }
}

fn detached_err(subject: &str, detail: &str) -> Diagnostic {
    Diagnostic::caller_api(
        subject,
        "running scheduler backend attached to this RuntimeController",
        "detached controller",
        detail,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_cache_wakes_idle_backend_and_returns_its_count() {
        let ctrl = RuntimeController::new();
        let (tx, rx) = mpsc::channel();
        let (wake_tx, wake_rx) = mpsc::channel();
        {
            let mut state = lock_unpoisoned(&ctrl.inner);
            state.cmd_tx = Some(tx);
            state.waker = Some(Arc::new(move || wake_tx.send(()).unwrap()));
        }
        let client = ctrl.clone();
        let task = std::thread::spawn(move || reset_cache(&client));
        wake_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(ctrl.pending_cmds.load(Ordering::Acquire), 1);
        let RuntimeBackendCmd::ResetCache { reply } = rx.try_recv().unwrap() else {
            panic!("expected cache reset command");
        };
        reply.send(Ok(17)).unwrap();
        assert_eq!(task.join().unwrap().unwrap(), 17);
    }

    #[test]
    fn detached_controller_reports_clean_errors_and_safe_rss() {
        let ctrl = RuntimeController::new();
        assert!(!ctrl.is_attached());
        assert_eq!(ctrl.status(), RuntimeStatusSnapshot::default());
        assert!(ctrl.refresh_status().is_err());
        assert!(reset_cache(&ctrl).is_err());
        assert!(
            ctrl.refresh_weights_from_dir(Path::new("/nonexistent"))
                .is_err()
        );
        assert!(
            ctrl.swap_graph_from_profile(Path::new("/nonexistent.toml"))
                .is_err()
        );
        // On Linux hosts `/proc/self/status` exposes non-zero VmRSS.
        #[cfg(target_os = "linux")]
        assert!(sample_process_rss_bytes() > 0);
    }
}
