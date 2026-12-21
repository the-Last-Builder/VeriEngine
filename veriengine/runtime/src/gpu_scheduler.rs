//! Pure-mechanism GPU [`ExecutionBackend`] ([`GpuBackend`]) and background scheduler spawners
//! ([`spawn_gpu_scheduler`] / [`spawn_gpu_scheduler_with`]).
//!
//! Encapsulates `GpuModelRunner`, single-token CUDA Graph shape bucketing with an isolated
//! padding lease, `CacheSession` + `Pool`, async `CopyPlan` execution, stream read
//! watermarks, step-boundary `params.toml` file watching, and [`StepTraceSink`] /
//! [`RequestTraceSink`] recording so any generic [`veriengine_contract::SchedulerFactory`] executes
//! identically on live GPUs and in pure-CPU simulation.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant, SystemTime};

use veriengine_contract::{
    AnonymizedRequestEvent, BackendInfo, BackendPoolStats, BaselineParams,
    BaselineSchedulerFactory, ErrorCategory, ExecutionBackend, FatalEngineError, History, PageTier,
    PrefixProbe, RequestId, RequestTraceSink, Scheduler, SchedulerFactory, SchedulerHandle,
    SchedulerLoop, StepExecOutput, StepItem, StepTraceSink, TokenOutput, spawn_scheduler_with,
    state_specs_from_graph,
};
use veriengine_cuda::{
    CacheSession, PreparedGraphSwap, PreparedWeightRefresh, pin_current_process_to_device_numa,
};
use veriengine_pool::{
    Checkpoint, Denied, Lease, MediaSpan, PAGED_ARENA, PER_SEQ_ARENA, Pool, PoolError, StateSpec,
    StreamId, TierKind,
};
use veriengine_step::{Diagnostic, StepGraph, VerifiedStepGraph, graph_ir};

use crate::ModelRuntimeBundle;
use crate::cache_ops::{
    apply_and_fence_copy_plan, ensure_nvme_staging_slot, prepare_gpu_capacity, reset_prefix_cache,
};
use crate::controller::{
    RuntimeBackendCmd, RuntimeCmdRx, RuntimeController, RuntimeStatusSnapshot, SingleGpuAttachMeta,
    build_status_snapshot, sample_process_rss_bytes,
};
use crate::pd::{
    PdBackendCmd, PdCmdRx, PdController, PdDiscoveryServer, PdEndpointConfig, PdHandoffToken,
    PdImportSyncParams, PdRankRuntime, query_peer_rank_addrs,
};
use crate::runner::{
    GpuModelRunner, PrefixTail, ShapeBucketingConfig, VerifyStepInput, map_pool_err,
    max_speculative_k_from_graph, settle_speculative_step_outputs, step_custom_inputs,
};
use crate::state_layout::StateRuntimeLayout;

const DEFAULT_MAX_QUEUE_DEPTH: usize = 256;
const FAST_STAT_GRACE_WINDOW: Duration = Duration::from_millis(100);
const SINGLE_GPU_PD_TIMEOUT: Duration = Duration::from_secs(15);

/// Configuration for [`spawn_gpu_scheduler`] and [`spawn_gpu_scheduler_with`].
#[derive(Clone, Debug)]
pub struct GpuSchedulerConfig {
    /// Maximum number of queued waiting requests before returning `RejectReason::QueueFull`.
    pub max_queue_depth: usize,
    /// When `true`, skips CUDA Graph capture and executes launches eagerly.
    pub eager_mode: bool,
    /// When `true`, advertises `supports_sampling = true` and runs deterministic temperature /
    /// `top_p` / `top_k` sampling on host logits (greedy argmax when `temperature == 0.0`).
    pub supports_sampling: bool,
    /// Host DRAM frame capacity for `VeriCache` prefix caching (`0` disables persistent prefix
    /// caching and uses an ephemeral session).
    pub vericache_dram_frames: u32,
    /// Optional Host DRAM frame capacity override for `PER_SEQ_ARENA` (defaults to `vericache_dram_frames`).
    pub vericache_per_seq_dram_frames: Option<u32>,
    /// Optional local NVMe spill/promotion directory (active when `vericache_dram_frames > 0`).
    pub vericache_nvme_dir: Option<PathBuf>,
    /// Local NVMe frame capacity when `vericache_nvme_dir` is set.
    pub vericache_nvme_frames: u32,
    /// Optional local NVMe frame capacity override for `PER_SEQ_ARENA` (defaults to `vericache_nvme_frames`).
    pub vericache_per_seq_nvme_frames: Option<u32>,
    /// Namespace tenant identifier eligible for `VeriCache` prefix reuse and sealing.
    pub vericache_tenant_id: String,
    /// Optional path to a `params.toml` file checked and atomically hot-reloaded at step boundaries.
    pub policy_params_path: Option<PathBuf>,
    /// Optional sorted CUDA Graph shape buckets for pure single-token autoregressive steps
    /// (e.g., `vec![1, 2, 4, 8, 16]`; empty disables padding).
    pub single_token_batch_buckets: Vec<usize>,
    /// Optional RDMA disaggregated P/D endpoint configuration enabling single-channel state handoff.
    pub pd_endpoint: Option<PdEndpointConfig>,
    /// Optional thread-safe controller bound to the live backend when `pd_endpoint` is enabled.
    pub pd_controller: Option<PdController>,
    /// When `true`, enforces bitwise batch-invariant execution (`cuBLASLt` canonical algorithms
    /// and deterministic `Capabilities.batch_invariant`).
    pub batch_invariant: bool,
    /// Optional thread-safe online control handle for atomic weight refresh, `swap_graph`, and
    /// CUDA-thread telemetry inspection.
    pub runtime_controller: Option<RuntimeController>,
}

impl Default for GpuSchedulerConfig {
    fn default() -> Self {
        Self {
            max_queue_depth: DEFAULT_MAX_QUEUE_DEPTH,
            eager_mode: false,
            supports_sampling: true,
            vericache_dram_frames: 0,
            vericache_per_seq_dram_frames: None,
            vericache_nvme_dir: None,
            vericache_nvme_frames: 0,
            vericache_per_seq_nvme_frames: None,
            vericache_tenant_id: "default".to_owned(),
            policy_params_path: None,
            single_token_batch_buckets: Vec::new(),
            pd_endpoint: None,
            pd_controller: None,
            batch_invariant: false,
            runtime_controller: None,
        }
    }
}

impl GpuSchedulerConfig {
    /// Enables single-channel RDMA disaggregated P/D handoff and binds `controller` to this
    /// scheduler's backend upon startup.
    #[must_use]
    pub fn with_pd(mut self, endpoint: PdEndpointConfig, controller: PdController) -> Self {
        self.pd_endpoint = Some(endpoint);
        self.pd_controller = Some(controller);
        self
    }

    /// Enables or disables bitwise batch-invariant execution mode.
    #[must_use]
    pub fn with_batch_invariant(mut self, enabled: bool) -> Self {
        self.batch_invariant = enabled;
        self
    }

    /// Binds a thread-safe [`RuntimeController`] to the live scheduler backend upon startup.
    #[must_use]
    pub fn with_runtime_controller(mut self, controller: RuntimeController) -> Self {
        self.runtime_controller = Some(controller);
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileStatKey {
    modified: Option<SystemTime>,
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
}

impl FileStatKey {
    fn from_meta(meta: &fs::Metadata) -> Self {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Self {
            modified: meta.modified().ok(),
            len: meta.len(),
            #[cfg(unix)]
            dev: meta.dev(),
            #[cfg(unix)]
            ino: meta.ino(),
            #[cfg(unix)]
            ctime: meta.ctime(),
            #[cfg(unix)]
            ctime_nsec: meta.ctime_nsec(),
        }
    }
}

pub(crate) struct ParamsHotReloader {
    path: PathBuf,
    initial_raw: Option<String>,
    last_stat: Option<FileStatKey>,
    last_raw: String,
    last_change_at: Instant,
}

impl ParamsHotReloader {
    pub(crate) fn open(path: PathBuf) -> Result<Self, Diagnostic> {
        let raw = fs::read_to_string(&path).map_err(|err| {
            Diagnostic::caller_api(
                path.display().to_string(),
                "readable scheduler params.toml",
                err.to_string(),
                "failed to read initial scheduler params.toml",
            )
        })?;
        let last_stat = fs::metadata(&path).ok().map(|m| FileStatKey::from_meta(&m));
        Ok(Self {
            path,
            initial_raw: Some(raw.clone()),
            last_stat,
            last_raw: raw,
            last_change_at: Instant::now(),
        })
    }

    /// Delivers the initial `params.toml` text on first poll, and subsequently returns updated
    /// raw TOML text whenever on-disk contents change (deduplicating identical contents so
    /// invalid edits are attempted once without per-step spam).
    pub(crate) fn poll_raw(&mut self) -> Option<String> {
        if let Some(init) = self.initial_raw.take() {
            return Some(init);
        }
        let stat = fs::metadata(&self.path)
            .ok()
            .map(|m| FileStatKey::from_meta(&m));
        if stat.is_some()
            && stat == self.last_stat
            && self.last_change_at.elapsed() >= FAST_STAT_GRACE_WINDOW
        {
            return None;
        }
        let Ok(raw) = fs::read_to_string(&self.path) else {
            return None;
        };
        if raw == self.last_raw {
            self.last_stat = stat;
            return None;
        }
        self.last_stat = stat;
        self.last_raw = raw.clone();
        self.last_change_at = Instant::now();
        Some(raw)
    }
}

enum PendingSingleGpuCommit {
    ResetCache {
        reply: mpsc::SyncSender<Result<usize, Diagnostic>>,
    },
    Weights {
        prepared: Box<PreparedWeightRefresh>,
        reply: mpsc::SyncSender<Result<RuntimeStatusSnapshot, Diagnostic>>,
    },
    Swap {
        prepared: Box<PreparedGraphSwap>,
        new_manifest_sha256: String,
        new_graph: Box<StepGraph>,
        reply: mpsc::SyncSender<Result<RuntimeStatusSnapshot, Diagnostic>>,
    },
}

#[derive(Default)]
struct LeaseTokens {
    prefix_tail: Option<PrefixTail>,
    recent_tail: Option<PrefixTail>,
    // Only P/D exports need a copy of the complete token history.
    captured: Vec<u32>,
}

/// Live GPU [`ExecutionBackend`] backed by an owned `CacheSession` and `GpuModelRunner`.
pub struct GpuBackend<'s, 'b> {
    side: &'s mut GpuModelRunner<'b>,
    pad_lease: Option<Lease>,
    session: CacheSession,
    pool: Pool,
    info: BackendInfo,
    params_reloader: Option<ParamsHotReloader>,
    bucketing: ShapeBucketingConfig,
    compute_stream: StreamId,
    trace_sink: Option<Box<dyn StepTraceSink>>,
    step_counter: u64,
    pd_runtime: Option<PdRankRuntime>,
    _pd_discovery: Option<PdDiscoveryServer>,
    pd_controller: Option<PdController>,
    pd_cmd_rx: Option<PdCmdRx>,
    pd_node_id: Option<u64>,
    lease_tokens: BTreeMap<u64, LeaseTokens>,
    lease_export_ctx: BTreeMap<u64, (RequestId, u64, Option<TokenOutput>)>,
    pending_draft_logits: BTreeMap<u64, (Vec<u32>, Vec<f32>)>,
    active_user_leases: usize,
    batch_invariant: bool,
    runtime_controller: Option<RuntimeController>,
    runtime_cmd_rx: Option<RuntimeCmdRx>,
    runtime_pending_cmds: Option<Arc<AtomicUsize>>,
    pending_admin_commit: Option<PendingSingleGpuCommit>,
}

impl GpuBackend<'_, '_> {
    fn finish_traces(&mut self) {
        if let Some(mut sink) = self.trace_sink.take()
            && let Err(err) = sink.finish()
        {
            eprintln!("[veriengine] warning: failed to finalize step trace: {err}");
        }
    }

    fn sample_runtime_status(&self) -> RuntimeStatusSnapshot {
        let (vram_free, vram_total) = self.side.engine.context().memory_info().unwrap_or((0, 0));
        let vram_used = vram_total.saturating_sub(vram_free);
        let rss_bytes = sample_process_rss_bytes();
        let stats = self.pool.stats(self.session.cache());
        let pad_slots = self
            .pad_lease
            .as_ref()
            .and_then(Lease::slot_id)
            .map_or(0, |_| 1);
        let usable_slots = stats.usable_slots.saturating_sub(pad_slots);
        let active_slots = usable_slots.saturating_sub(stats.free_slots);
        let dram_cached = self
            .pool
            .cached_tier_blocks(self.session.cache(), TierKind::Dram);
        let nvme_cached = self
            .pool
            .cached_tier_blocks(self.session.cache(), TierKind::Nvme);
        build_status_snapshot(
            self.side.manifest_sha256().to_owned(),
            self.pool.weight_epoch(),
            self.side.engine.active_graph_generation(),
            self.batch_invariant,
            self.pending_admin_commit.is_some(),
            (vram_used, vram_total, rss_bytes),
            (
                stats.free_pages,
                active_slots,
                stats.free_slots,
                dram_cached,
                nvme_cached,
            ),
        )
    }

    fn drain_runtime_commands(&mut self) -> Result<(), FatalEngineError> {
        let mut received = Vec::new();
        if let Some(ref rx) = self.runtime_cmd_rx {
            while let Ok(cmd) = rx.try_recv() {
                if let Some(ref counter) = self.runtime_pending_cmds {
                    counter.fetch_sub(1, Ordering::AcqRel);
                }
                received.push(cmd);
            }
        }
        for cmd in received {
            match cmd {
                RuntimeBackendCmd::RefreshStatus { reply } => {
                    let snap = self.sample_runtime_status();
                    if let Some(ref ctrl) = self.runtime_controller {
                        ctrl.update_snapshot(snap.clone());
                    }
                    let _ = reply.send(Ok(snap));
                }
                RuntimeBackendCmd::ResetCache { reply } => {
                    self.pending_admin_commit = Some(PendingSingleGpuCommit::ResetCache { reply });
                    if let Some(ref ctrl) = self.runtime_controller {
                        ctrl.set_draining(true);
                    }
                }
                RuntimeBackendCmd::CommitSingleGpuWeights { prepared, reply } => {
                    self.pending_admin_commit =
                        Some(PendingSingleGpuCommit::Weights { prepared, reply });
                    if let Some(ref ctrl) = self.runtime_controller {
                        ctrl.set_draining(true);
                    }
                }
                RuntimeBackendCmd::CommitSingleGpuSwap {
                    prepared,
                    new_manifest_sha256,
                    new_graph,
                    reply,
                } => {
                    self.pending_admin_commit = Some(PendingSingleGpuCommit::Swap {
                        prepared,
                        new_manifest_sha256,
                        new_graph,
                        reply,
                    });
                    if let Some(ref ctrl) = self.runtime_controller {
                        ctrl.set_draining(true);
                    }
                }
                RuntimeBackendCmd::ClusterRefreshWeights { reply, .. }
                | RuntimeBackendCmd::ClusterSwapGraph { reply, .. } => {
                    let _ = reply.send(Err(Diagnostic::caller_api(
                        "GpuBackend",
                        "single-GPU runtime command",
                        "cluster runtime command",
                        "cluster admin command routed to single-GPU backend",
                    )));
                }
            }
        }
        if self.active_user_leases == 0
            && let Some(commit) = self.pending_admin_commit.take()
        {
            match commit {
                PendingSingleGpuCommit::ResetCache { reply } => {
                    let new_epoch = self.pool.weight_epoch().saturating_add(1);
                    let result =
                        reset_prefix_cache(&mut self.pool, self.session.cache_mut(), new_epoch);
                    if result.is_ok() {
                        if let Some(ref pd) = self.pd_controller {
                            pd.set_weight_epoch(new_epoch);
                        }
                        if let Some(ref ctrl) = self.runtime_controller {
                            ctrl.update_snapshot(self.sample_runtime_status());
                        }
                    } else if let Some(ref ctrl) = self.runtime_controller {
                        ctrl.set_draining(false);
                    }
                    let _ = reply.send(result);
                }
                PendingSingleGpuCommit::Weights { prepared, reply } => {
                    let res = (|| -> Result<RuntimeStatusSnapshot, Diagnostic> {
                        veriengine_cuda::engine_commit_prepared_weights(
                            &mut self.side.engine,
                            &prepared,
                        )?;
                        let new_epoch = self.pool.weight_epoch().saturating_add(1);
                        let _ = self
                            .pool
                            .set_weight_epoch(self.session.cache_mut(), new_epoch)
                            .map_err(map_pool_err)?;
                        if let Some(ref pd) = self.pd_controller {
                            pd.set_weight_epoch(new_epoch);
                        }
                        Ok(self.sample_runtime_status())
                    })();
                    if let Some(ref ctrl) = self.runtime_controller {
                        ctrl.set_draining(false);
                        if let Ok(ref snap) = res {
                            ctrl.update_snapshot(snap.clone());
                        }
                    }
                    let _ = reply.send(res);
                }
                PendingSingleGpuCommit::Swap {
                    prepared,
                    new_manifest_sha256,
                    new_graph,
                    reply,
                } => {
                    let res = (|| -> Result<RuntimeStatusSnapshot, Diagnostic> {
                        self.side.commit_prepared_swap_graph(
                            *prepared,
                            new_manifest_sha256,
                            self.pad_lease.as_ref(),
                            &self.bucketing.single_token_batch_buckets,
                        )?;
                        Ok(self.sample_runtime_status())
                    })();
                    if let Some(ref ctrl) = self.runtime_controller {
                        ctrl.set_draining(false);
                        if let Ok(ref snap) = res {
                            ctrl.update_single_gpu_active_graph(*new_graph);
                            ctrl.update_snapshot(snap.clone());
                        }
                    }
                    let _ = reply.send(res);
                }
            }
        }
        Ok(())
    }

    fn drain_pd_activity(&mut self) -> Result<(), FatalEngineError> {
        if let Some(ref mut pd_rt) = self.pd_runtime {
            pd_rt
                .poll_inbound(&mut self.session)
                .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
        }
        let Some(ref rx) = self.pd_cmd_rx else {
            return Ok(());
        };
        let mut pending = Vec::new();
        while let Ok(cmd) = rx.try_recv() {
            pending.push(cmd);
        }
        for cmd in pending {
            match cmd {
                PdBackendCmd::ConnectPeer { peer_addr, reply } => {
                    let res = (|| {
                        let (remote_node_id, rank_addrs) = query_peer_rank_addrs(peer_addr)?;
                        if rank_addrs.len() != 1 {
                            return Err(Diagnostic::caller_api(
                                "GpuBackend::connect_pd_peer",
                                "1 peer rank matching single-GPU node",
                                rank_addrs.len().to_string(),
                                "single-GPU P/D endpoint requires a 1-rank peer",
                            ));
                        }
                        let pd_rt = self.pd_runtime.as_mut().ok_or_else(|| {
                            Diagnostic::caller_api(
                                "GpuBackend::connect_pd_peer",
                                "initialized PdRankRuntime",
                                "None",
                                "P/D endpoint is not enabled on this backend",
                            )
                        })?;
                        let confirmed =
                            pd_rt.connect_to_peer_rank(&mut self.session, rank_addrs[0])?;
                        if confirmed != remote_node_id {
                            return Err(Diagnostic::cuda_driver(
                                "GpuBackend::connect_pd_peer",
                                format!("peer node_id {remote_node_id}"),
                                confirmed.to_string(),
                                "peer node_id mismatch during single-GPU QP handshake",
                            ));
                        }
                        Ok(remote_node_id)
                    })();
                    let _ = reply.send(res);
                }
                PdBackendCmd::RevokeExport { req_id, reply } => {
                    let res = if let Some(ref mut pd_rt) = self.pd_runtime {
                        pd_rt.revoke_export_sync(
                            &self.pool,
                            &mut self.session,
                            req_id,
                            SINGLE_GPU_PD_TIMEOUT,
                        )
                    } else {
                        Ok(())
                    };
                    let _ = reply.send(res);
                }
            }
        }
        Ok(())
    }
}

impl Drop for GpuBackend<'_, '_> {
    fn drop(&mut self) {
        if let Some(ref ctrl) = self.runtime_controller {
            ctrl.detach_backend();
        }
        if let Some(ref pd) = self.pd_controller {
            pd.detach_backend();
        }
        self.pad_lease = None;
        self.pd_runtime = None;
        let _ = self.pool.poll(self.session.cache_mut());
        let _ = self.session.poll();
        self.finish_traces();
    }
}

impl ExecutionBackend for GpuBackend<'_, '_> {
    type Lease = Lease;
    type Checkpoint = Checkpoint;

    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn pool_stats(&self, active_leases: &[&Lease]) -> BackendPoolStats {
        let stats = self.pool.stats(self.session.cache());
        let occupied = stats.total_pages.saturating_sub(stats.free_pages);
        let mut unique_active_pages = BTreeSet::new();
        for lease in active_leases {
            unique_active_pages.extend(lease.page_table().iter().copied());
        }
        if let Some(ref pad) = self.pad_lease {
            unique_active_pages.extend(pad.page_table().iter().copied());
        }
        let cached_pages = occupied.saturating_sub(unique_active_pages.len());

        let pad_pages = self
            .pad_lease
            .as_ref()
            .map_or(0, |pad| pad.page_table().len());
        let pad_slots = self
            .pad_lease
            .as_ref()
            .and_then(Lease::slot_id)
            .map_or(0, |_| 1);
        BackendPoolStats {
            total_pages: stats.total_pages.saturating_sub(pad_pages),
            free_pages: stats.free_pages,
            cached_pages,
            total_slots: stats.usable_slots.saturating_sub(pad_slots),
            free_slots: stats.free_slots,
            quarantined_slots: stats.quarantined_slots,
        }
    }

    fn probe_prefix(
        &self,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        max_tokens: usize,
    ) -> PrefixProbe {
        if let Some(ref pd) = self.pd_controller
            && let Some(pd_tokens) =
                pd.peek_import_for_prefix(prompt_tokens, media_spans, max_tokens)
        {
            let tpp = self.info.primary_tpp.unwrap_or(1).max(1);
            let pages = pd_tokens.div_ceil(tpp);
            return PrefixProbe {
                hit_pages: pages,
                hit_tokens: pd_tokens,
                page_tiers: vec![PageTier::HotGpu; pages],
            };
        }
        if !self.info.cache_enabled {
            return PrefixProbe::default();
        }
        let Some(tpp) = self.info.primary_tpp else {
            return PrefixProbe::default();
        };
        if self.info.has_per_seq {
            let stats = self.pool.stats(self.session.cache());
            let pad_slots = self
                .pad_lease
                .as_ref()
                .and_then(Lease::slot_id)
                .map_or(0, |_| 1);
            if stats.usable_slots.saturating_sub(pad_slots) < 2 {
                return PrefixProbe::default();
            }
        }
        let tiers = self.pool.probe_prefix_with_media(
            self.session.cache(),
            prompt_tokens,
            media_spans,
            max_tokens,
        );
        let page_tiers: Vec<PageTier> = tiers
            .into_iter()
            .map(|tier| match tier {
                TierKind::Gpu => PageTier::HotGpu,
                TierKind::Dram => PageTier::HostDram,
                TierKind::Nvme => PageTier::LocalNvme,
            })
            .collect();
        let hit_pages = page_tiers.len();
        PrefixProbe {
            hit_pages,
            hit_tokens: hit_pages.saturating_mul(tpp),
            page_tiers,
        }
    }

    fn poll_cache(&mut self) -> Result<(), FatalEngineError> {
        self.drain_pd_activity()?;
        self.drain_runtime_commands()?;
        let _ = self
            .pool
            .poll(self.session.cache_mut())
            .map_err(|err| fatal_cuda(format!("pool.poll failed: {err}")))?;
        Ok(())
    }

    fn evict_cold(
        &mut self,
        target_pages: usize,
        target_slots: usize,
    ) -> Result<usize, FatalEngineError> {
        let before = self.pool.stats(self.session.cache());
        let pad_pages = self
            .pad_lease
            .as_ref()
            .map_or(0, |pad| pad.page_table().len());
        let pad_slots = self
            .pad_lease
            .as_ref()
            .and_then(Lease::slot_id)
            .map_or(0, |_| 1);
        let max_free_pages = before.total_pages.saturating_sub(pad_pages);
        let max_free_slots = before.usable_slots.saturating_sub(pad_slots);
        // Translate delta eviction targets (`target_pages`/`target_slots` additional blocks to
        // reclaim) into absolute desired free counts expected by `prepare_gpu_capacity`.
        let desired_free_pages = if target_pages > 0 {
            before
                .free_pages
                .saturating_add(target_pages)
                .min(max_free_pages)
        } else {
            0
        };
        let desired_free_slots = if target_slots > 0 {
            before
                .free_slots
                .saturating_add(target_slots)
                .min(max_free_slots)
        } else {
            0
        };
        prepare_gpu_capacity(&mut self.session, desired_free_pages, desired_free_slots)
            .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;
        let _ = self
            .session
            .poll()
            .map_err(|err| fatal_cuda(format!("session.poll failed after evict_cold: {err}")))?;
        let after = self.pool.stats(self.session.cache());
        let freed_pages = after.free_pages.saturating_sub(before.free_pages);
        let freed_slots = after.free_slots.saturating_sub(before.free_slots);
        Ok(freed_pages.saturating_add(freed_slots))
    }

    fn lease_cold(&mut self, capacity_tokens: usize) -> Result<Lease, PoolError> {
        let _ = self.drain_pd_activity();
        let (mut lease, plan) = self.pool.lease(self.session.cache_mut(), capacity_tokens)?;
        lease.set_in_flight_stream(Some(self.compute_stream));
        self.session
            .apply_copy_plan_async(&plan, self.side.engine.compute_stream_ref())
            .map_err(|err| PoolError::CacheBridge {
                detail: err.to_string(),
            })?;
        self.active_user_leases = self.active_user_leases.saturating_add(1);
        Ok(lease)
    }

    fn hydrate_prefix(
        &mut self,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        max_hydrate_tokens: usize,
        capacity_tokens: usize,
    ) -> Result<(Lease, usize), PoolError> {
        let _ = self.drain_pd_activity();
        if let Some(ref pd) = self.pd_controller
            && let Some(token) =
                pd.take_import_for_prefix(prompt_tokens, media_spans, max_hydrate_tokens)
        {
            if token.rank_manifests.len() != 1 {
                return Err(PoolError::CacheBridge {
                    detail: format!(
                        "single-GPU P/D import expected 1 rank manifest, got {}",
                        token.rank_manifests.len()
                    ),
                });
            }
            let pd_rt = self
                .pd_runtime
                .as_mut()
                .ok_or_else(|| PoolError::CacheBridge {
                    detail: "PdRankRuntime missing during single-GPU P/D import".to_owned(),
                })?;
            let hyd = pd_rt
                .import_manifest_sync(
                    &self.pool,
                    &mut self.session,
                    PdImportSyncParams {
                        manifest: &token.rank_manifests[0],
                        prompt_tokens,
                        media_spans,
                        capacity_tokens,
                        stream: Some(self.compute_stream),
                        timeout: SINGLE_GPU_PD_TIMEOUT,
                    },
                )
                .map_err(|d| PoolError::CacheBridge {
                    detail: d.to_string(),
                })?;
            let mut lease = hyd.lease;
            lease.set_in_flight_stream(Some(self.compute_stream));
            apply_and_fence_copy_plan(
                &mut self.session,
                self.compute_stream,
                self.side.engine.compute_stream_ref(),
                &hyd.copy_plan,
            )
            .map_err(|err| PoolError::CacheBridge {
                detail: err.to_string(),
            })?;
            // The handoff suffix is already a generated token, not a resumed prompt chunk.
            self.lease_tokens.insert(
                lease.lease_id(),
                LeaseTokens {
                    prefix_tail: None,
                    recent_tail: PrefixTail::from_prefix(&prompt_tokens[..hyd.hydrated_tokens]),
                    captured: prompt_tokens[..hyd.hydrated_tokens].to_vec(),
                },
            );
            self.active_user_leases = self.active_user_leases.saturating_add(1);
            return Ok((lease, hyd.hydrated_tokens));
        }
        ensure_nvme_staging_slot(&mut self.session, PAGED_ARENA).map_err(|err| {
            PoolError::CacheBridge {
                detail: err.to_string(),
            }
        })?;
        if self.info.has_per_seq {
            ensure_nvme_staging_slot(&mut self.session, PER_SEQ_ARENA).map_err(|err| {
                PoolError::CacheBridge {
                    detail: err.to_string(),
                }
            })?;
        }
        let hyd = self.pool.hydrate_from_cache_with_media(
            self.session.cache_mut(),
            None,
            (prompt_tokens, media_spans),
            max_hydrate_tokens,
            capacity_tokens,
            Some(self.compute_stream),
        )?;
        let mut lease = hyd.lease;
        lease.set_in_flight_stream(Some(self.compute_stream));
        apply_and_fence_copy_plan(
            &mut self.session,
            self.compute_stream,
            self.side.engine.compute_stream_ref(),
            &hyd.copy_plan,
        )
        .map_err(|err| PoolError::CacheBridge {
            detail: err.to_string(),
        })?;
        let prefix = &prompt_tokens[..hyd.hydrated_tokens];
        let captured = if self.pd_controller.is_some() {
            prefix.to_vec()
        } else {
            Vec::new()
        };
        let tail = PrefixTail::from_prefix(prefix);
        self.lease_tokens.insert(
            lease.lease_id(),
            LeaseTokens {
                prefix_tail: tail,
                recent_tail: tail,
                captured,
            },
        );
        self.active_user_leases = self.active_user_leases.saturating_add(1);
        Ok((lease, hyd.hydrated_tokens))
    }

    fn grow_lease(
        &mut self,
        lease: &mut Lease,
        new_capacity_tokens: usize,
    ) -> Result<(), PoolError> {
        self.pool
            .ensure_capacity(self.session.cache_mut(), lease, new_capacity_tokens)
    }

    fn fork_lease(
        &mut self,
        src: &mut Lease,
        prefix_tokens: usize,
        new_capacity_tokens: usize,
    ) -> Result<Lease, PoolError> {
        let (mut child, plan) = self.pool.fork(
            self.session.cache_mut(),
            src,
            prefix_tokens,
            new_capacity_tokens,
            Some(self.compute_stream),
        )?;
        child.set_in_flight_stream(Some(self.compute_stream));
        apply_and_fence_copy_plan(
            &mut self.session,
            self.compute_stream,
            self.side.engine.compute_stream_ref(),
            &plan,
        )
        .map_err(|err| PoolError::CacheBridge {
            detail: err.to_string(),
        })?;
        if let Some(parent) = self.lease_tokens.get(&src.lease_id()) {
            let captured = if self.pd_controller.is_some() {
                parent.captured[..prefix_tokens.min(parent.captured.len())].to_vec()
            } else {
                Vec::new()
            };
            let tail = parent
                .recent_tail
                .and_then(|t| t.at_pos(prefix_tokens))
                .or_else(|| {
                    (captured.len() == prefix_tokens)
                        .then(|| PrefixTail::from_prefix(&captured))
                        .flatten()
                });
            self.lease_tokens.insert(
                child.lease_id(),
                LeaseTokens {
                    captured,
                    prefix_tail: tail,
                    recent_tail: tail,
                },
            );
        }
        self.active_user_leases = self.active_user_leases.saturating_add(1);
        Ok(child)
    }

    fn seal_full_pages(&mut self, lease: &mut Lease) -> Result<usize, FatalEngineError> {
        self.pool
            .seal_full_pages(self.session.cache_mut(), lease, Some(self.compute_stream))
            .map_err(|err| fatal_cuda(format!("seal_full_pages failed: {err}")))
    }

    fn checkpoint_lease(
        &mut self,
        lease: &mut Lease,
        token_len: usize,
    ) -> Result<Checkpoint, PoolError> {
        if token_len != lease.filled_len() {
            return Err(PoolError::InvalidLength {
                detail: format!(
                    "checkpoint_lease token_len ({token_len}) must match lease.filled_len() ({})",
                    lease.filled_len()
                ),
            });
        }
        let (ckpt, ckpt_plan) =
            self.pool
                .checkpoint(self.session.cache_mut(), lease, Some(self.compute_stream))?;
        self.session
            .apply_copy_plan_async(&ckpt_plan, self.side.engine.compute_stream_ref())
            .map_err(|err| PoolError::CacheBridge {
                detail: err.to_string(),
            })?;
        let snap_sync = self
            .session
            .record_compute_sync(self.compute_stream)
            .map_err(|err| PoolError::CacheBridge {
                detail: err.to_string(),
            })?;
        ckpt.record_read(self.session.cache_mut(), snap_sync);
        self.session
            .record_copy_plan_reads(&ckpt_plan, snap_sync)
            .map_err(|err| PoolError::CacheBridge {
                detail: err.to_string(),
            })?;
        // PerSeq checkpointing rotates the active lease to a fresh COW physical slot;
        // surface the last two accepted tokens once at `token_len` so slot-indexed model
        // state (e.g. n-gram token history) seamlessly re-seeds the rotated slot.
        if let Some(entry) = self.lease_tokens.get_mut(&lease.lease_id()) {
            entry.prefix_tail = entry.recent_tail.and_then(|t| t.at_pos(token_len));
        }
        Ok(ckpt)
    }

    fn release_lease(
        &mut self,
        mut lease: Lease,
        seal_before_release: bool,
    ) -> Result<(), FatalEngineError> {
        self.active_user_leases = self.active_user_leases.saturating_sub(1);
        let lid = lease.lease_id();
        self.pending_draft_logits.remove(&lid);
        let captured_tokens = self.lease_tokens.remove(&lid).unwrap_or_default().captured;
        if let Some((req_id, peer_node_id, Some(first_token))) = self.lease_export_ctx.remove(&lid)
            && let (Some(pd_ctrl), Some(source_node_id)) =
                (self.pd_controller.as_ref(), self.pd_node_id)
            && self.pd_runtime.is_some()
        {
            let ckpt_pair = match self.pool.checkpoint(
                self.session.cache_mut(),
                &mut lease,
                Some(self.compute_stream),
            ) {
                Ok(pair) => pair,
                Err(PoolError::Denied(Denied::Busy {
                    needed_pages,
                    needed_slots,
                    ..
                })) => {
                    let _ = prepare_gpu_capacity(&mut self.session, needed_pages, needed_slots);
                    let _ = self.pool.poll(self.session.cache_mut());
                    self.pool
                        .checkpoint(
                            self.session.cache_mut(),
                            &mut lease,
                            Some(self.compute_stream),
                        )
                        .map_err(|err| fatal_cuda(format!("P/D export checkpoint failed: {err}")))?
                }
                Err(err) => {
                    return Err(fatal_cuda(format!("P/D export checkpoint failed: {err}")));
                }
            };
            let (ckpt, ckpt_plan) = ckpt_pair;
            self.session
                .apply_copy_plan_async(&ckpt_plan, self.side.engine.compute_stream_ref())
                .map_err(|err| fatal_cuda(err.to_string()))?;
            let snap_sync = self
                .session
                .record_compute_sync(self.compute_stream)
                .map_err(|err| fatal_cuda(err.to_string()))?;
            ckpt.record_read(self.session.cache_mut(), snap_sync);
            self.session
                .record_copy_plan_reads(&ckpt_plan, snap_sync)
                .map_err(|err| fatal_cuda(err.to_string()))?;
            let manifest = if let Some(ref mut pd_rt) = self.pd_runtime {
                pd_rt
                    .export_checkpoint_sync(
                        &self.pool,
                        &mut self.session,
                        req_id,
                        &ckpt,
                        peer_node_id,
                        SINGLE_GPU_PD_TIMEOUT,
                    )
                    .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?
            } else {
                return Err(fatal_cuda("missing PdRankRuntime during export".to_owned()));
            };
            let token = PdHandoffToken::new_with_media(
                source_node_id,
                captured_tokens,
                lease.media_spans().to_vec(),
                first_token,
                vec![manifest],
            );
            pd_ctrl.store_completed_export(req_id, token);
        }
        if seal_before_release {
            let _ = self
                .pool
                .seal_full_pages(
                    self.session.cache_mut(),
                    &mut lease,
                    Some(self.compute_stream),
                )
                .map_err(|err| fatal_cuda(format!("seal_full_pages failed on release: {err}")))?;
        }
        let read_sync = self
            .session
            .record_compute_sync(self.compute_stream)
            .map_err(|err| fatal_cuda(err.to_string()))?;
        lease.record_read(self.session.cache_mut(), read_sync);
        drop(lease);
        let _ = self
            .pool
            .poll(self.session.cache_mut())
            .map_err(|err| fatal_cuda(format!("pool.poll failed on release: {err}")))?;
        Ok(())
    }

    fn execute_step(
        &mut self,
        items: &[StepItem<'_, Lease>],
    ) -> Result<StepExecOutput, FatalEngineError> {
        self.drain_pd_activity()?;
        self.step_counter = self.step_counter.saturating_add(1);
        let mut lease_refs: Vec<&Lease> = Vec::with_capacity(items.len());
        let mut lease_ids: Vec<u64> = Vec::with_capacity(items.len());
        let mut chunks: Vec<(&[u32], usize)> = Vec::with_capacity(items.len());
        let mut media_spans: Vec<&[MediaSpan]> = Vec::with_capacity(items.len());
        let mut tail_counts: Vec<usize> = Vec::with_capacity(items.len());
        for item in items {
            let lid = item.lease.lease_id();
            if let Some(ref pd) = self.pd_controller
                && !self.lease_export_ctx.contains_key(&lid)
                && let Some(peer_node_id) = pd.take_pending_export_peer(item.id)
            {
                self.lease_export_ctx
                    .insert(lid, (item.id, peer_node_id, None));
            }
            lease_refs.push(item.lease);
            lease_ids.push(lid);
            chunks.push((item.chunk_tokens, item.start_pos));
            media_spans.push(item.media_spans);
            tail_counts.push(item.draft_tokens.len().saturating_add(1));
        }
        let custom_inputs = step_custom_inputs(items, |lease| {
            self.lease_tokens.get(&lease.lease_id())?.prefix_tail
        });
        let batch = self.side.build_multi_prompt_batch_with_media(
            &lease_refs,
            &chunks,
            &media_spans,
            custom_inputs,
        );

        let allow_sampled_tokens = self.side.supports_in_graph_sampled_tokens()
            && items
                .iter()
                .all(|item| !item.produces_output || item.sampling.is_greedy());
        let read_draft_logits = items
            .iter()
            .any(|item| item.produces_output && !item.sampling.is_greedy());

        let step_t0 = Instant::now();
        let raw = self
            .side
            .exec_batch_speculative_bucketed(
                &batch,
                self.pad_lease.as_ref(),
                &self.bucketing,
                &tail_counts,
                allow_sampled_tokens,
                read_draft_logits,
            )
            .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;
        let step_us = u64::try_from(step_t0.elapsed().as_micros()).unwrap_or(u64::MAX);

        let settled = settle_speculative_step_outputs(
            items,
            &lease_ids,
            &mut self.pending_draft_logits,
            VerifyStepInput {
                vocab_size: self.side.bundle.vocab_size,
                sampled_tokens: raw.sampled_tokens.as_deref(),
                target_logits_flat: if raw.sampled_tokens.is_some() {
                    None
                } else {
                    Some(raw.target_logits_flat.as_slice())
                },
                draft_tokens_out: raw
                    .draft_tokens_out
                    .as_ref()
                    .map(|(layout, vals)| (*layout, vals.as_slice())),
                draft_logits_out: raw
                    .draft_logits_out
                    .as_ref()
                    .map(|(layout, v, vals)| (*layout, *v, vals.as_slice())),
            },
        )
        .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;

        // Track recent two tokens per lease (for COW checkpoint slot rotation) and full
        // confirmed tokens for any lease marked for P/D export.
        for ((item, &accepted_len), emitted) in items
            .iter()
            .zip(&settled.accepted_chunk_lens)
            .zip(&settled.emitted_tokens)
        {
            let lid = item.lease.lease_id();
            let entry = self.lease_tokens.entry(lid).or_default();
            entry.recent_tail = PrefixTail::advance(
                entry.recent_tail,
                item.start_pos,
                &item.chunk_tokens[..accepted_len],
            );
            if self.pd_controller.is_some() && entry.captured.len() == item.start_pos {
                entry
                    .captured
                    .extend_from_slice(&item.chunk_tokens[..accepted_len]);
            }
            if let Some(&first_tok) = emitted.first()
                && let Some(entry) = self.lease_export_ctx.get_mut(&lid)
                && entry.2.is_none()
            {
                entry.2 = Some(first_tok);
            }
        }

        let program_name = self.side.last_program_name().to_owned();
        if let Some(ref mut sink) = self.trace_sink {
            sink.record_step(
                self.step_counter,
                &program_name,
                &batch.query_lens,
                &batch.seq_lens,
                step_us,
            )
            .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;
        }

        if self.step_counter.is_multiple_of(64)
            && let Some(ref ctrl) = self.runtime_controller
        {
            ctrl.update_snapshot(self.sample_runtime_status());
        }

        Ok(StepExecOutput {
            emitted_tokens: settled.emitted_tokens,
            accepted_chunk_lens: settled.accepted_chunk_lens,
            next_draft_tokens: settled.next_draft_tokens,
            step_us,
            program_name,
        })
    }

    fn begin_speculative_step(&mut self, lease: &mut Lease) -> Result<(), PoolError> {
        let plan = self.pool.begin_speculative_step(
            self.session.cache_mut(),
            lease,
            Some(self.compute_stream),
        )?;
        if !plan.is_empty()
            && let Err(err) = apply_and_fence_copy_plan(
                &mut self.session,
                self.compute_stream,
                self.side.engine.compute_stream_ref(),
                &plan,
            )
        {
            let _ = self.pool.commit_speculative_step(
                self.session.cache_mut(),
                lease,
                Some(self.compute_stream),
            );
            return Err(PoolError::CacheBridge {
                detail: err.to_string(),
            });
        }
        Ok(())
    }

    fn commit_speculative_step(&mut self, lease: &mut Lease) -> Result<(), FatalEngineError> {
        self.pool
            .commit_speculative_step(self.session.cache_mut(), lease, Some(self.compute_stream))
            .map_err(|err| fatal_cuda(format!("commit_speculative_step failed: {err}")))?;
        let _ = self.pool.poll(self.session.cache_mut());
        Ok(())
    }

    fn rollback_speculative_step(&mut self, lease: &mut Lease) -> Result<(), FatalEngineError> {
        self.pool
            .rollback_speculative_step(self.session.cache_mut(), lease, Some(self.compute_stream))
            .map_err(|err| fatal_cuda(format!("rollback_speculative_step failed: {err}")))?;
        let _ = self.pool.poll(self.session.cache_mut());
        Ok(())
    }

    fn is_pd_export_active(&self, req_id: RequestId) -> bool {
        self.pd_controller
            .as_ref()
            .is_some_and(|pd| pd.has_pending_export(req_id))
            || self
                .lease_export_ctx
                .values()
                .any(|(id, _, _)| *id == req_id)
    }

    fn poll_params_toml(&mut self) -> Option<String> {
        self.params_reloader
            .as_mut()
            .and_then(ParamsHotReloader::poll_raw)
    }

    fn is_draining(&self) -> bool {
        self.pending_admin_commit.is_some()
    }

    fn has_pending_backend_work(&self) -> bool {
        self.pending_admin_commit.is_some()
            || self
                .runtime_pending_cmds
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Acquire) > 0)
    }
}

/// Spawns a dedicated GPU scheduler thread using the default [`BaselineSchedulerFactory`]
/// (configured from `bundle` and `config`, with optional step-boundary `params.toml` hot reload).
pub fn spawn_gpu_scheduler(
    bundle: ModelRuntimeBundle,
    verified_override: Option<VerifiedStepGraph>,
    config: GpuSchedulerConfig,
    trace_sink: Option<Box<dyn StepTraceSink>>,
) -> Result<SchedulerHandle, Diagnostic> {
    let default_params = BaselineParams {
        max_batch_tokens: bundle.max_batch_tokens.max(1),
        max_batch_seqs: bundle.max_batch_seqs.max(1),
        max_prompt_chunk_tokens: bundle.max_batch_tokens.max(1),
        max_queue_depth: config.max_queue_depth.max(1),
        prioritize_generating: true,
        min_prefix_cache_tokens: 1,
        ..BaselineParams::default()
    };
    let factory = BaselineSchedulerFactory::new(default_params)?;
    spawn_gpu_scheduler_with(bundle, verified_override, config, factory, trace_sink, None)
}

/// Spawns a dedicated GPU scheduler thread driving an arbitrary generic [`SchedulerFactory`]
/// over [`GpuBackend`], with optional step-boundary `params.toml` hot reload and trace sinks.
pub fn spawn_gpu_scheduler_with<F: SchedulerFactory>(
    bundle: ModelRuntimeBundle,
    verified_override: Option<VerifiedStepGraph>,
    config: GpuSchedulerConfig,
    factory: F,
    trace_sink: Option<Box<dyn StepTraceSink>>,
    request_trace_sink: Option<Box<dyn RequestTraceSink>>,
) -> Result<SchedulerHandle, Diagnostic> {
    if bundle.topology.is_some() {
        return crate::cluster::spawn_cluster_scheduler_with(
            bundle,
            verified_override,
            config,
            factory,
            trace_sink,
            request_trace_sink,
        );
    }

    let params_reloader = match config.policy_params_path.clone() {
        Some(path) => Some(ParamsHotReloader::open(path)?),
        None => None,
    };

    let ref_graph;
    let active_graph = match verified_override.as_ref() {
        Some(verified) => verified.graph(),
        None => {
            ref_graph = bundle.package.reference_graph();
            &ref_graph
        }
    };
    let state_specs = state_specs_from_graph(active_graph);
    let projected_max_spec =
        max_speculative_k_from_graph(graph_ir(active_graph), &bundle.package.serving_bindings());
    let mut caps = bundle.package.capabilities();
    caps.supports_sampling = config.supports_sampling;
    caps.supports_logprobs = false;
    caps.supports_logit_mask = false;
    caps.batch_invariant = caps.batch_invariant || config.batch_invariant;
    caps.max_speculative_tokens = caps.max_speculative_tokens.max(projected_max_spec);
    if state_specs
        .iter()
        .any(|spec| matches!(spec, StateSpec::PerSeq { .. }))
    {
        caps.requires_turn_boundaries = true;
    }

    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), Diagnostic>>(1);
    let (wake_tx, wake_rx) = mpsc::sync_channel::<Arc<dyn Fn() + Send + Sync>>(1);
    let worker_caps = caps.clone();

    let handle = spawn_scheduler_with(caps, move |runner| {
        let pd_waker = wake_rx.recv().unwrap_or_else(|_| Arc::new(|| {}));
        let effective_batch_invariant = worker_caps.batch_invariant;
        let bucket_count = config.single_token_batch_buckets.len();
        let pad_tokens = if bucket_count == 0 {
            0
        } else {
            worker_caps.max_speculative_tokens.saturating_add(1)
        };
        let mut side = match GpuModelRunner::load_inner(
            &bundle,
            verified_override,
            config.eager_mode,
            effective_batch_invariant,
            bundle.device_ordinal,
            bucket_count,
            pad_tokens,
        ) {
            Ok(s) => s,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        };

        let primary_tpp = side.state_layout.primary_tpp;
        let has_per_seq = !side.state_layout.per_seq_states.is_empty();
        let (pool, _namespace) = match side.state_layout.build_pool(
            side.pool.config().total_pages(),
            bundle.per_seq_slots,
            &bundle.layout_tag,
            &config.vericache_tenant_id,
        ) {
            Ok(pair) => pair,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        };

        let mut cache_cfg = match StateRuntimeLayout::build_cache_config_with_per_seq(
            config.vericache_dram_frames,
            config.vericache_per_seq_dram_frames,
            config.vericache_nvme_dir.as_deref(),
            config.vericache_nvme_frames,
            config.vericache_per_seq_nvme_frames,
        ) {
            Ok(cfg) => cfg,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        };

        if let Some(ref pd_ep) = config.pd_endpoint {
            let rdma_dev = match pd_ep.rdma_device.clone() {
                Some(dev) => Some(dev),
                None => pin_current_process_to_device_numa(bundle.device_ordinal)
                    .ok()
                    .and_then(|aff| aff.preferred_rdma_device),
            };
            cache_cfg = cache_cfg.with_rdma(
                pd_ep.node_id,
                rdma_dev,
                pd_ep.rdma_port,
                pd_ep.rdma_gid_index,
            );
        }

        let eos_token_ids: BTreeSet<u32> = bundle.eos_token_ids.iter().copied().collect();
        let cache_enabled = (config.vericache_dram_frames > 0
            && (primary_tpp.is_some() || has_per_seq))
            || config.pd_endpoint.is_some();
        let info = BackendInfo {
            capabilities: worker_caps,
            state_specs,
            primary_tpp,
            has_per_seq,
            cache_enabled,
            cache_tenant_id: Some(config.vericache_tenant_id.clone()),
            max_batch_tokens: side.bundle.max_batch_tokens.max(1),
            max_batch_seqs: side.bundle.max_batch_seqs.max(1),
            graph_buckets: config.single_token_batch_buckets.clone(),
            eos_token_ids,
        };
        let mut ready_slot = Some(ready_tx);

        let session_res: Result<(), Diagnostic> = (|| {
            let mut session = CacheSession::open(side.engine.state_pools_arc(), cache_cfg)?;
            let compute_stream =
                session.register_compute_stream(side.engine.compute_stream_ref())?;

            let mut pd_runtime = None;
            let mut pd_discovery = None;
            let mut pd_cmd_rx = None;
            let pd_node_id = config.pd_endpoint.as_ref().map(|p| p.node_id);
            if let Some(ref pd_ep) = config.pd_endpoint {
                let rt = PdRankRuntime::start(
                    pd_ep.bind_addr.ip(),
                    pd_ep.node_id,
                    Some(Arc::clone(&pd_waker)),
                )?;
                let disc = PdDiscoveryServer::start(
                    pd_ep.bind_addr,
                    pd_ep.node_id,
                    vec![rt.bound_addr()],
                )?;
                if let Some(ref pd_ctrl) = config.pd_controller {
                    let (cmd_tx, cmd_rx) = mpsc::channel();
                    pd_ctrl.attach_backend(
                        pd_ep.node_id,
                        1,
                        disc.bound_addr(),
                        cmd_tx,
                        Arc::clone(&pd_waker),
                    );
                    pd_cmd_rx = Some(cmd_rx);
                }
                pd_runtime = Some(rt);
                pd_discovery = Some(disc);
            }

            let bucketing = ShapeBucketingConfig {
                single_token_batch_buckets: config.single_token_batch_buckets.clone(),
            };
            let pad_lease = if !bucketing.single_token_batch_buckets.is_empty()
                && !side.state_layout.paged_states.is_empty()
            {
                let lease = pool
                    .lease_paged_only(session.cache_mut(), pad_tokens)
                    .map_err(|err| {
                        Diagnostic::caller_api(
                            "single_token_batch_buckets",
                            format!("{pad_tokens}-token isolated padding lease for shape bucketing"),
                            err.to_string(),
                            "failed to reserve isolated padding page for CUDA Graph shape bucketing",
                        )
                    })?;
                Some(lease)
            } else {
                None
            };

            let (runtime_cmd_rx, runtime_pending_cmds) = if let Some(ref rt_ctrl) =
                config.runtime_controller
            {
                let (cmd_tx, cmd_rx) = mpsc::channel();
                let attach_meta = SingleGpuAttachMeta {
                    package_id: side.bundle.package.package_id().to_owned(),
                    reference_graph: side.bundle.package.reference_graph(),
                    active_graph: side.engine.active_graph().clone(),
                    serving_bindings: side.serving_bindings().clone(),
                    device_sm: side.engine.context().compute_capability(),
                    base_artifact_roots: side.bundle.artifact_roots.clone(),
                    weight_refresh_spec: veriengine_cuda::engine_weight_refresh_spec(&side.engine),
                    logits_dtype: side.logits_dtype(),
                    supports_sampled_tokens: side.supports_in_graph_sampled_tokens(),
                    max_speculative_tokens: info.capabilities.max_speculative_tokens,
                    max_context_tokens: side.max_context_tokens(),
                    batch_invariant: effective_batch_invariant,
                };
                let init_vram = side.engine.context().memory_info().unwrap_or((0, 0));
                let init_stats = pool.stats(session.cache());
                let pad_slots = pad_lease.as_ref().and_then(Lease::slot_id).map_or(0, |_| 1);
                let usable_slots = init_stats.usable_slots.saturating_sub(pad_slots);
                let active_slots = usable_slots.saturating_sub(init_stats.free_slots);
                let init_snap = build_status_snapshot(
                    side.manifest_sha256().to_owned(),
                    pool.weight_epoch(),
                    side.engine.active_graph_generation(),
                    effective_batch_invariant,
                    false,
                    (
                        init_vram.1.saturating_sub(init_vram.0),
                        init_vram.1,
                        sample_process_rss_bytes(),
                    ),
                    (
                        init_stats.free_pages,
                        active_slots,
                        init_stats.free_slots,
                        pool.cached_tier_blocks(session.cache(), TierKind::Dram),
                        pool.cached_tier_blocks(session.cache(), TierKind::Nvme),
                    ),
                );
                rt_ctrl.attach_single_gpu(attach_meta, init_snap, cmd_tx, Arc::clone(&pd_waker));
                (Some(cmd_rx), Some(rt_ctrl.pending_cmds_counter()))
            } else {
                (None, None)
            };

            let backend = GpuBackend {
                side: &mut side,
                pad_lease,
                session,
                pool,
                info,
                params_reloader,
                bucketing,
                compute_stream,
                trace_sink,
                step_counter: 0,
                pd_runtime,
                _pd_discovery: pd_discovery,
                pd_controller: config.pd_controller.clone(),
                pd_cmd_rx,
                pd_node_id,
                lease_tokens: BTreeMap::new(),
                lease_export_ctx: BTreeMap::new(),
                pending_draft_logits: BTreeMap::new(),
                active_user_leases: 0,
                batch_invariant: effective_batch_invariant,
                runtime_controller: config.runtime_controller.clone(),
                runtime_cmd_rx,
                runtime_pending_cmds,
                pending_admin_commit: None,
            };

            let scheduler = factory.build(backend)?;
            if let Some(tx) = ready_slot.take() {
                let _ = tx.send(Ok(()));
            }
            run_scheduler_with_request_trace(runner, scheduler, request_trace_sink);
            Ok(())
        })();

        if let Err(err) = session_res
            && let Some(tx) = ready_slot.take()
        {
            let _ = tx.send(Err(err));
        }
    });

    let submit_waker = handle.submitter();
    let _ = wake_tx.send(Arc::new(move || submit_waker.wake()));

    match ready_rx.recv() {
        Ok(Ok(())) => Ok(handle),
        Ok(Err(err)) => {
            handle.shutdown();
            Err(err)
        }
        Err(_) => {
            handle.shutdown();
            Err(Diagnostic::cuda_driver(
                "spawn_gpu_scheduler",
                "scheduler startup handshake",
                "channel disconnected",
                "GPU scheduler thread exited before completing initialization",
            ))
        }
    }
}

pub(crate) fn run_scheduler_with_request_trace<S: Scheduler>(
    runner: SchedulerLoop,
    scheduler: S,
    mut req_sink: Option<Box<dyn RequestTraceSink>>,
) {
    let started_at = Instant::now();
    runner.run_with_request_observer(scheduler, |req| {
        if let Some(ref mut sink) = req_sink
            && !req.abort.is_aborted()
            && !req.prompt_tokens.is_empty()
        {
            let turn_end_tokens = match &req.history {
                History::Flat => Vec::new(),
                History::Boundary { turn_end_tokens } => turn_end_tokens.clone(),
            };
            let event = AnonymizedRequestEvent {
                request_id: req.id.0,
                arrival_us: started_at.elapsed().as_micros() as u64,
                tenant_id: req.tenant_id.0.clone(),
                prompt_tokens: req.prompt_tokens.len(),
                output_tokens: req.max_tokens,
                shared_prefix_id: None,
                shared_prefix_tokens: 0,
                turn_end_tokens,
                abort_after_tokens: None,
                media_spans: req.media_spans.clone(),
            };
            sink.record_request(&event)
                .map_err(|err| FatalEngineError::new(err.category, err.to_string()))?;
        }
        Ok(())
    });
    if let Some(mut sink) = req_sink
        && let Err(err) = sink.finish()
    {
        eprintln!("[veriengine] warning: failed to finalize request trace: {err}");
    }
}

fn fatal_cuda(message: String) -> FatalEngineError {
    FatalEngineError::new(ErrorCategory::CudaDriver, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_hot_reloader_delivers_initial_deduplicates_and_detects_same_tick_updates() {
        let dir = std::env::temp_dir().join(format!(
            "veriengine-runtime-params-reload-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("params.toml");

        let initial_toml = "max_prompt_chunk_tokens = 128\n";
        fs::write(&path, initial_toml).unwrap();
        let mut reloader = ParamsHotReloader::open(path.clone()).expect("open initial");
        assert_eq!(reloader.poll_raw().as_deref(), Some(initial_toml));
        assert!(reloader.poll_raw().is_none());

        // Write invalid TOML -> delivered once, then deduplicated on repeat polls.
        let bad_toml = "max_batch_tokens = 0\n";
        fs::write(&path, bad_toml).unwrap();
        assert_eq!(reloader.poll_raw().as_deref(), Some(bad_toml));
        assert!(reloader.poll_raw().is_none());

        // Same-tick overwrite with same-length valid update -> detected immediately!
        let updated_toml = "max_prompt_chunk_tokens = 256\n";
        fs::write(&path, updated_toml).unwrap();
        assert_eq!(reloader.poll_raw().as_deref(), Some(updated_toml));
        assert!(reloader.poll_raw().is_none());

        // Atomic rename replacement with identical length after grace window -> detected via inode/ctime!
        reloader.last_change_at = Instant::now() - Duration::from_secs(1);
        let tmp_path = dir.join("params.toml.tmp");
        let renamed_toml = "max_prompt_chunk_tokens = 512\n";
        fs::write(&tmp_path, renamed_toml).unwrap();
        fs::rename(&tmp_path, &path).unwrap();
        assert_eq!(reloader.poll_raw().as_deref(), Some(renamed_toml));
        assert!(reloader.poll_raw().is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn shape_bucketing_selects_smallest_covering_bucket_within_max() {
        let cfg = ShapeBucketingConfig {
            single_token_batch_buckets: vec![1, 2, 4, 8, 16],
        };
        assert_eq!(cfg.select_bucket(1, 8), Some(1));
        assert_eq!(cfg.select_bucket(3, 8), Some(4));
        assert_eq!(cfg.select_bucket(5, 8), Some(8));
        assert_eq!(cfg.select_bucket(9, 8), None);
        assert_eq!(ShapeBucketingConfig::default().select_bucket(3, 8), None);
    }
}
