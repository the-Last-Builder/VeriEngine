//! Pure-CPU lockstep [`ExecutionBackend`] (`ClusterBackend`) driving `W` isolated 1-GPU worker
//! OS processes beneath any generic [`SchedulerFactory`] (zero CUDA handles in parent).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard};

use veriengine_contract::{
    BackendInfo, BackendPoolStats, ExecutionBackend, FatalEngineError, PageTier, PrefixProbe,
    RequestId, RequestTraceSink, SchedulerFactory, SchedulerHandle, StateCheckpoint, StateLease,
    StepExecOutput, StepItem, StepTraceSink, TokenOutput, spawn_scheduler_with,
};
use veriengine_pool::{MediaSpan, PoolError};
use veriengine_step::{Diagnostic, StepGraph, VerifiedStepGraph, graph_ir};

use crate::ModelRuntimeBundle;
use crate::cluster::protocol::{
    WireTier, WorkerAck, WorkerCommand, WorkerLeaseMeta, WorkerMemorySnapshot,
};
use crate::cluster::runner::{
    ADMIN_COMMIT_TIMEOUT, ClusterRunner, ClusterSessionOpts, PlannedStepRequest,
};
use crate::controller::{
    ClusterAttachMeta, RuntimeBackendCmd, RuntimeCmdRx, RuntimeController, RuntimeStatusSnapshot,
    build_status_snapshot,
};
use crate::gpu_scheduler::{
    GpuSchedulerConfig, ParamsHotReloader, run_scheduler_with_request_trace,
};
use crate::pd::{PdBackendCmd, PdCmdRx, PdController, PdHandoffToken};
use crate::runner::{
    PrefixTail, ShapeBucketingConfig, VerifyStepInput, max_speculative_k_from_graph,
    settle_speculative_step_outputs, step_custom_inputs,
};

const PD_TRANSFER_TIMEOUT_MS: u64 = 15_000;

fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Logical state lease owned by the pure-CPU parent scheduler, tracking synchronized per-rank
/// physical mappings across all `W` worker OS processes.
#[derive(Debug)]
pub struct ClusterLease {
    pub(crate) lease_id: u64,
    pub(crate) rank_metas: Vec<WorkerLeaseMeta>,
    pub(crate) filled_len: usize,
    pub(crate) shared_pages: usize,
    pub(crate) capacity_pages: usize,
    pub(crate) tokens_per_page: u32,
    pub(crate) unpaged: bool,
    pub(crate) full_tokens: Vec<u32>,
    prefix_tail: Option<PrefixTail>,
    pub(crate) media_spans: Vec<MediaSpan>,
    pub(crate) media_spans_gen: u64,
}

impl ClusterLease {
    pub(crate) fn from_rank_metas(
        lease_id: u64,
        rank_metas: Vec<WorkerLeaseMeta>,
        initial_tokens: Vec<u32>,
    ) -> Self {
        let primary = rank_metas
            .iter()
            .find(|m| !m.unpaged)
            .or_else(|| rank_metas.first());
        Self {
            lease_id,
            filled_len: primary.map_or(0, |m| m.filled_len),
            shared_pages: primary.map_or(0, |m| m.shared_pages),
            capacity_pages: primary.map_or(0, |m| m.capacity_pages),
            tokens_per_page: primary.map_or(1, |m| m.tokens_per_page),
            unpaged: primary.is_some_and(|m| m.unpaged),
            rank_metas,
            full_tokens: initial_tokens,
            prefix_tail: None,
            media_spans: Vec::new(),
            media_spans_gen: 0,
        }
    }
}

impl StateLease for ClusterLease {
    fn filled_len(&self) -> usize {
        self.filled_len
    }

    fn shared_pages(&self) -> usize {
        self.shared_pages
    }

    fn frozen_tokens(&self) -> usize {
        self.shared_pages
            .saturating_mul(self.tokens_per_page as usize)
    }

    fn capacity_pages(&self) -> usize {
        self.capacity_pages
    }

    fn capacity_tokens(&self) -> usize {
        self.capacity_pages
            .saturating_mul(self.tokens_per_page as usize)
    }

    fn is_unpaged(&self) -> bool {
        self.unpaged
    }

    fn tokens_per_page(&self) -> u32 {
        self.tokens_per_page
    }

    fn advance_filled_tokens(&mut self, tokens: &[u32]) -> Result<(), PoolError> {
        let next = self.filled_len.saturating_add(tokens.len());
        if !self.unpaged && next > self.capacity_tokens() {
            return Err(PoolError::OutOfBounds {
                pos: next,
                capacity_tokens: self.capacity_tokens(),
            });
        }
        self.filled_len = next;
        self.full_tokens.extend_from_slice(tokens);
        Ok(())
    }

    fn set_media_spans(&mut self, media_spans: &[MediaSpan]) {
        self.media_spans = media_spans.to_vec();
        self.media_spans_gen = self.media_spans_gen.saturating_add(1);
    }
}

/// Logical immutable checkpoint mirrored across all `W` distributed workers.
#[derive(Clone, Debug)]
pub struct ClusterCheckpoint {
    token_len: usize,
    full_pages: usize,
    total_pages: usize,
    is_published: bool,
    has_slot: bool,
}

impl StateCheckpoint for ClusterCheckpoint {
    fn token_len(&self) -> usize {
        self.token_len
    }

    fn full_pages(&self) -> usize {
        self.full_pages
    }

    fn total_pages(&self) -> usize {
        self.total_pages
    }

    fn is_published(&self) -> bool {
        self.is_published
    }

    fn has_slot(&self) -> bool {
        self.has_slot
    }
}

enum ClusterAdminOp {
    RefreshWeights {
        new_epoch: u64,
    },
    SwapGraph {
        graph: Box<StepGraph>,
        new_manifest_sha256: String,
    },
}

enum ClusterAdminState {
    Idle,
    DrainingForReset {
        reply: mpsc::SyncSender<Result<usize, Diagnostic>>,
    },
    PreparingOnWorkers {
        op: ClusterAdminOp,
        reply: mpsc::SyncSender<Result<RuntimeStatusSnapshot, Diagnostic>>,
    },
    DrainingToCommit {
        op: ClusterAdminOp,
        reply: mpsc::SyncSender<Result<RuntimeStatusSnapshot, Diagnostic>>,
    },
}

/// Pure-CPU lockstep [`ExecutionBackend`] coordinating `W` isolated 1-GPU workers via
/// [`ClusterRunner`] with zero CUDA handles in the parent process.
pub(crate) struct ClusterBackend<'s, 'b> {
    cluster: Mutex<&'s mut ClusterRunner<'b>>,
    info: BackendInfo,
    params_reloader: Option<ParamsHotReloader>,
    bucketing: ShapeBucketingConfig,
    trace_sink: Option<Box<dyn StepTraceSink>>,
    step_counter: u64,
    pd_controller: Option<PdController>,
    pd_cmd_rx: Option<PdCmdRx>,
    pd_node_id: Option<u64>,
    /// Tracks how many tokens of each active lease have already been advanced on workers.
    synced_filled_len: BTreeMap<u64, usize>,
    /// Tracks the last synced `media_spans_gen` per lease across all workers.
    synced_media_gen: BTreeMap<u64, u64>,
    /// Tracks active lease_id -> (RequestId, peer_node_id, first sampled TokenOutput) for P/D export.
    lease_export_ctx: BTreeMap<u64, (RequestId, u64, Option<TokenOutput>)>,
    /// Tracks optional previous-step stochastic `DraftLogits` per lease for exact residual verification.
    pending_draft_logits: BTreeMap<u64, (Vec<u32>, Vec<f32>)>,
    /// Cached last-polled pool stats for `&self` `pool_stats()` queries.
    cached_pool_stats: BackendPoolStats,
    active_user_leases: usize,
    batch_invariant: bool,
    runtime_controller: Option<RuntimeController>,
    runtime_cmd_rx: Option<RuntimeCmdRx>,
    runtime_pending_cmds: Option<Arc<AtomicUsize>>,
    admin_state: ClusterAdminState,
}

impl ClusterBackend<'_, '_> {
    fn snapshot_from_worker_mem(
        &self,
        mem: WorkerMemorySnapshot,
        manifest_sha256: String,
    ) -> RuntimeStatusSnapshot {
        let stats = self.cached_pool_stats;
        let active_slots = stats.total_slots.saturating_sub(stats.free_slots);
        build_status_snapshot(
            manifest_sha256,
            mem.weight_epoch,
            mem.graph_generation,
            self.batch_invariant,
            self.is_draining(),
            (mem.vram_used_bytes, mem.vram_total_bytes, mem.rss_bytes),
            (
                stats.free_pages,
                active_slots,
                stats.free_slots,
                mem.dram_cached_blocks,
                mem.nvme_cached_blocks,
            ),
        )
    }

    fn refresh_runtime_status(&mut self) -> Result<RuntimeStatusSnapshot, Diagnostic> {
        self.refresh_cached_stats(&[]);
        let mut cluster = lock_unpoisoned(&self.cluster);
        let mem = cluster.sample_cluster_memory_status()?;
        let snap = self.snapshot_from_worker_mem(mem, cluster.manifest_sha256.clone());
        if let Some(ref ctrl) = self.runtime_controller {
            ctrl.update_snapshot(snap.clone());
        }
        Ok(snap)
    }

    fn reset_cache(&mut self) -> Result<usize, Diagnostic> {
        let mut cluster = lock_unpoisoned(&self.cluster);
        let new_epoch = cluster.weight_epoch.saturating_add(1);
        let acks = cluster.broadcast_command_timeout(
            &WorkerCommand::ResetCache { new_epoch },
            ADMIN_COMMIT_TIMEOUT,
        )?;
        let evicted = reset_cache_count(acks)?;
        cluster.weight_epoch = new_epoch;
        drop(cluster);
        if let Some(ref pd) = self.pd_controller {
            pd.set_weight_epoch(new_epoch);
        }
        let _ = self.refresh_runtime_status()?;
        Ok(evicted)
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
                    let _ = reply.send(self.refresh_runtime_status());
                }
                RuntimeBackendCmd::ResetCache { reply } => {
                    self.admin_state = ClusterAdminState::DrainingForReset { reply };
                    if let Some(ref ctrl) = self.runtime_controller {
                        ctrl.set_draining(true);
                    }
                }
                RuntimeBackendCmd::ClusterRefreshWeights { weights_dir, reply } => {
                    let begin_res = {
                        let mut cluster = lock_unpoisoned(&self.cluster);
                        let new_epoch = cluster.weight_epoch.saturating_add(1);
                        cluster
                            .broadcast_command(&WorkerCommand::BeginPrepareWeights { weights_dir })
                            .map(|_| new_epoch)
                    };
                    match begin_res {
                        Ok(new_epoch) => {
                            if let Some(ref ctrl) = self.runtime_controller {
                                ctrl.set_draining(false);
                            }
                            self.admin_state = ClusterAdminState::PreparingOnWorkers {
                                op: ClusterAdminOp::RefreshWeights { new_epoch },
                                reply,
                            };
                        }
                        Err(err) => {
                            let _ = reply.send(Err(err));
                        }
                    }
                }
                RuntimeBackendCmd::ClusterSwapGraph {
                    graph,
                    extra_artifact_roots,
                    new_manifest_sha256,
                    reply,
                } => {
                    let begin_res = lock_unpoisoned(&self.cluster).broadcast_command(
                        &WorkerCommand::BeginPrepareGraphSwap {
                            graph: (*graph).clone(),
                            extra_artifact_roots,
                        },
                    );
                    match begin_res {
                        Ok(_) => {
                            if let Some(ref ctrl) = self.runtime_controller {
                                ctrl.set_draining(false);
                            }
                            self.admin_state = ClusterAdminState::PreparingOnWorkers {
                                op: ClusterAdminOp::SwapGraph {
                                    graph,
                                    new_manifest_sha256,
                                },
                                reply,
                            };
                        }
                        Err(err) => {
                            let _ = reply.send(Err(err));
                        }
                    }
                }
                RuntimeBackendCmd::CommitSingleGpuWeights { reply, .. }
                | RuntimeBackendCmd::CommitSingleGpuSwap { reply, .. } => {
                    let _ = reply.send(Err(Diagnostic::caller_api(
                        "ClusterBackend",
                        "cluster runtime command",
                        "single-GPU runtime command",
                        "single-GPU admin command routed to cluster backend",
                    )));
                }
            }
        }
        self.advance_cluster_admin_state()
    }

    fn advance_cluster_admin_state(&mut self) -> Result<(), FatalEngineError> {
        match std::mem::replace(&mut self.admin_state, ClusterAdminState::Idle) {
            ClusterAdminState::Idle => {}
            ClusterAdminState::DrainingForReset { reply } => {
                if self.active_user_leases > 0 {
                    self.admin_state = ClusterAdminState::DrainingForReset { reply };
                    return Ok(());
                }
                match self.reset_cache() {
                    Ok(count) => {
                        let _ = reply.send(Ok(count));
                    }
                    Err(diag) => {
                        // A partially advanced namespace cannot be used in lockstep.
                        lock_unpoisoned(&self.cluster).abort_all_workers();
                        let fatal = FatalEngineError::new(diag.category, diag.to_string());
                        let _ = reply.send(Err(diag));
                        return Err(fatal);
                    }
                }
            }
            ClusterAdminState::PreparingOnWorkers { op, reply } => {
                let poll_res =
                    lock_unpoisoned(&self.cluster).broadcast_command(&WorkerCommand::PollPrepare);
                match poll_res {
                    Err(err) => {
                        let _ = reply.send(Err(err));
                    }
                    Ok(acks) => {
                        let mut first_err: Option<Diagnostic> = None;
                        let mut any_pending = false;
                        for ack in acks {
                            match ack {
                                WorkerAck::PrepareReady => {}
                                WorkerAck::PreparePending => any_pending = true,
                                WorkerAck::PrepareErr(wdiag) => {
                                    if first_err.is_none() {
                                        first_err = Some(wdiag.into());
                                    }
                                }
                                other => {
                                    if first_err.is_none() {
                                        first_err = Some(Diagnostic::cuda_driver(
                                            "ClusterBackend::PollPrepare",
                                            "PrepareReady / PreparePending / PrepareErr",
                                            format!("{other:?}"),
                                            "unexpected worker ack during prepare poll",
                                        ));
                                    }
                                }
                            }
                        }
                        if let Some(err) = first_err {
                            let _ = lock_unpoisoned(&self.cluster)
                                .broadcast_command(&WorkerCommand::AbortPrepared);
                            let _ = reply.send(Err(err));
                        } else if any_pending {
                            self.admin_state = ClusterAdminState::PreparingOnWorkers { op, reply };
                        } else {
                            if let Some(ref ctrl) = self.runtime_controller {
                                ctrl.set_draining(true);
                            }
                            self.admin_state = ClusterAdminState::DrainingToCommit { op, reply };
                            // If already idle (`active_user_leases == 0`), commit immediately!
                            if self.active_user_leases == 0 {
                                return self.advance_cluster_admin_state();
                            }
                        }
                    }
                }
            }
            ClusterAdminState::DrainingToCommit { op, reply } => {
                if self.active_user_leases > 0 {
                    self.admin_state = ClusterAdminState::DrainingToCommit { op, reply };
                    return Ok(());
                }
                let commit_res = self.commit_cluster_admin_op(op);
                if let Some(ref ctrl) = self.runtime_controller {
                    ctrl.set_draining(false);
                }
                match commit_res {
                    Ok(snap) => {
                        if let Some(ref ctrl) = self.runtime_controller {
                            ctrl.update_snapshot(snap.clone());
                        }
                        let _ = reply.send(Ok(snap));
                    }
                    Err((diag, false)) => {
                        let _ = reply.send(Err(diag));
                    }
                    Err((diag, true)) => {
                        lock_unpoisoned(&self.cluster).abort_all_workers();
                        let fatal = FatalEngineError::new(diag.category, diag.to_string());
                        let _ = reply.send(Err(diag));
                        return Err(fatal);
                    }
                }
            }
        }
        Ok(())
    }

    fn commit_cluster_admin_op(
        &mut self,
        op: ClusterAdminOp,
    ) -> Result<RuntimeStatusSnapshot, (Diagnostic, bool)> {
        match op {
            ClusterAdminOp::RefreshWeights { new_epoch } => {
                let acks = lock_unpoisoned(&self.cluster)
                    .broadcast_command_timeout(
                        &WorkerCommand::CommitPreparedWeights { new_epoch },
                        ADMIN_COMMIT_TIMEOUT,
                    )
                    .map_err(|d| (d, true))?;
                let mem = match parse_admin_committed_acks(acks) {
                    AdminCommitOutcome::AllCommitted(mem) => mem,
                    AdminCommitOutcome::RecoverableErr(d) => return Err((d, false)),
                    AdminCommitOutcome::SplitBrainFatal(d) => return Err((d, true)),
                };
                let manifest = {
                    let mut cluster = lock_unpoisoned(&self.cluster);
                    cluster.weight_epoch = mem.weight_epoch;
                    cluster.manifest_sha256.clone()
                };
                if let Some(ref pd) = self.pd_controller {
                    pd.set_weight_epoch(mem.weight_epoch);
                }
                self.refresh_cached_stats(&[]);
                Ok(self.snapshot_from_worker_mem(mem, manifest))
            }
            ClusterAdminOp::SwapGraph {
                graph,
                new_manifest_sha256,
            } => {
                let acks = lock_unpoisoned(&self.cluster)
                    .broadcast_command_timeout(
                        &WorkerCommand::CommitPreparedGraphSwap,
                        ADMIN_COMMIT_TIMEOUT,
                    )
                    .map_err(|d| (d, true))?;
                let mem = match parse_admin_committed_acks(acks) {
                    AdminCommitOutcome::AllCommitted(mem) => mem,
                    AdminCommitOutcome::RecoverableErr(d) => return Err((d, false)),
                    AdminCommitOutcome::SplitBrainFatal(d) => return Err((d, true)),
                };
                let manifest = {
                    let mut cluster = lock_unpoisoned(&self.cluster);
                    cluster.update_homogeneous_graph_metadata(&graph, new_manifest_sha256);
                    cluster.graph_generation = mem.graph_generation;
                    cluster.manifest_sha256.clone()
                };
                self.refresh_cached_stats(&[]);
                Ok(self.snapshot_from_worker_mem(mem, manifest))
            }
        }
    }

    fn drain_pd_commands(&mut self) -> Result<(), FatalEngineError> {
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
                    let res = lock_unpoisoned(&self.cluster).connect_pd_peer(peer_addr);
                    let _ = reply.send(res);
                }
                PdBackendCmd::RevokeExport { req_id, reply } => {
                    let res = lock_unpoisoned(&self.cluster)
                        .pd_revoke_export_all(req_id.0, PD_TRANSFER_TIMEOUT_MS);
                    let _ = reply.send(res);
                }
            }
        }
        Ok(())
    }

    fn sync_lease_tokens(&mut self, lease: &ClusterLease) -> Result<(), FatalEngineError> {
        let synced_gen = self
            .synced_media_gen
            .get(&lease.lease_id)
            .copied()
            .unwrap_or(0);
        if synced_gen != lease.media_spans_gen {
            lock_unpoisoned(&self.cluster)
                .set_media_spans_raw(lease.lease_id, &lease.media_spans)
                .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
            self.synced_media_gen
                .insert(lease.lease_id, lease.media_spans_gen);
        }
        let synced = self
            .synced_filled_len
            .get(&lease.lease_id)
            .copied()
            .unwrap_or(0);
        if lease.filled_len <= synced {
            return Ok(());
        }
        let end = lease.filled_len.min(lease.full_tokens.len());
        if end > synced {
            let slice = &lease.full_tokens[synced..end];
            lock_unpoisoned(&self.cluster)
                .advance_lease_raw(lease.lease_id, slice)
                .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
            self.synced_filled_len.insert(lease.lease_id, end);
        }
        Ok(())
    }

    fn refresh_cached_stats(&mut self, active_ids: &[u64]) {
        if let Ok(stats) = lock_unpoisoned(&self.cluster).pool_stats_raw(active_ids) {
            self.cached_pool_stats = stats;
        }
    }
}

impl Drop for ClusterBackend<'_, '_> {
    fn drop(&mut self) {
        if let Some(ref ctrl) = self.runtime_controller {
            ctrl.detach_backend();
        }
        if let Some(ref pd) = self.pd_controller {
            pd.detach_backend();
        }
        if let Some(mut sink) = self.trace_sink.take() {
            let _ = sink.finish();
        }
    }
}

impl ExecutionBackend for ClusterBackend<'_, '_> {
    type Lease = ClusterLease;
    type Checkpoint = ClusterCheckpoint;

    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn pool_stats(&self, _active_leases: &[&ClusterLease]) -> BackendPoolStats {
        self.cached_pool_stats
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
            // Explicitly registered P/D handoffs represent pre-pinned remote state that must
            // always be imported rather than recomputed under default fetch-vs-recompute ratios.
            return PrefixProbe {
                hit_pages: pages,
                hit_tokens: pd_tokens,
                page_tiers: vec![PageTier::HotGpu; pages],
            };
        }
        if !self.info.cache_enabled {
            return PrefixProbe::default();
        }
        let mut cluster = lock_unpoisoned(&self.cluster);
        match cluster.probe_intersected_boundaries(prompt_tokens, media_spans, max_tokens) {
            Ok(Some((hit_tokens, wire_tiers))) => {
                let page_tiers: Vec<PageTier> =
                    wire_tiers.into_iter().map(wire_tier_to_page_tier).collect();
                PrefixProbe {
                    hit_pages: page_tiers.len(),
                    hit_tokens,
                    page_tiers,
                }
            }
            Ok(None) | Err(_) => PrefixProbe::default(),
        }
    }

    fn poll_cache(&mut self) -> Result<(), FatalEngineError> {
        self.drain_pd_commands()?;
        self.drain_runtime_commands()?;
        let _ = lock_unpoisoned(&self.cluster)
            .broadcast_command(&WorkerCommand::PollCache)
            .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
        self.refresh_cached_stats(&[]);
        Ok(())
    }

    fn evict_cold(
        &mut self,
        target_pages: usize,
        target_slots: usize,
    ) -> Result<usize, FatalEngineError> {
        self.drain_pd_commands()?;
        let acks = lock_unpoisoned(&self.cluster)
            .broadcast_command(&WorkerCommand::EvictCold {
                target_pages,
                target_slots,
            })
            .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
        let mut min_freed = usize::MAX;
        for ack in acks {
            if let WorkerAck::Count(n) = ack {
                min_freed = min_freed.min(n);
            }
        }
        self.refresh_cached_stats(&[]);
        Ok(if min_freed == usize::MAX {
            0
        } else {
            min_freed
        })
    }

    fn lease_cold(&mut self, capacity_tokens: usize) -> Result<ClusterLease, PoolError> {
        let _ = self.drain_pd_commands();
        let (lease_id, metas) = {
            let mut cluster = lock_unpoisoned(&self.cluster);
            let lease_id = cluster.alloc_lease_id();
            let metas = cluster.lease_cold_raw(lease_id, capacity_tokens)?;
            (lease_id, metas)
        };
        self.synced_filled_len.insert(lease_id, 0);
        self.active_user_leases = self.active_user_leases.saturating_add(1);
        self.refresh_cached_stats(&[lease_id]);
        Ok(ClusterLease::from_rank_metas(lease_id, metas, Vec::new()))
    }

    fn hydrate_prefix(
        &mut self,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        max_hydrate_tokens: usize,
        capacity_tokens: usize,
    ) -> Result<(ClusterLease, usize), PoolError> {
        let _ = self.drain_pd_commands();
        // 1. Check for registered single-channel VeriCache RDMA P/D handoff import first.
        if let Some(ref pd) = self.pd_controller
            && let Some(token) =
                pd.take_import_for_prefix(prompt_tokens, media_spans, max_hydrate_tokens)
        {
            let (lease_id, metas, hydrated) = {
                let mut cluster = lock_unpoisoned(&self.cluster);
                let lease_id = cluster.alloc_lease_id();
                let (metas, hydrated) = cluster.pd_import_hydrate_all(
                    lease_id,
                    &token.rank_manifests,
                    prompt_tokens,
                    media_spans,
                    capacity_tokens,
                    PD_TRANSFER_TIMEOUT_MS,
                )?;
                (lease_id, metas, hydrated)
            };
            let mut lease =
                ClusterLease::from_rank_metas(lease_id, metas, prompt_tokens[..hydrated].to_vec());
            // The handoff suffix is already a generated token, not a resumed prompt chunk.
            lease.filled_len = hydrated;
            if !media_spans.is_empty() {
                lease.set_media_spans(media_spans);
                self.synced_media_gen
                    .insert(lease_id, lease.media_spans_gen);
            }
            self.synced_filled_len.insert(lease_id, hydrated);
            self.active_user_leases = self.active_user_leases.saturating_add(1);
            self.refresh_cached_stats(&[lease_id]);
            return Ok((lease, hydrated));
        }

        // 2. Intersect valid hydratable boundaries across ALL W ranks (`max(\bigcap_r H_r)`).
        let agreed_tokens = match lock_unpoisoned(&self.cluster).probe_intersected_boundaries(
            prompt_tokens,
            media_spans,
            max_hydrate_tokens,
        ) {
            Ok(Some((len, _tiers))) => len,
            Ok(None) => 0,
            Err(d) => {
                return Err(PoolError::CacheBridge {
                    detail: d.to_string(),
                });
            }
        };
        if agreed_tokens == 0 {
            let mut lease = self.lease_cold(capacity_tokens)?;
            if !media_spans.is_empty() {
                lease.set_media_spans(media_spans);
            }
            return Ok((lease, 0));
        }

        let (lease_id, acks) = {
            let mut cluster = lock_unpoisoned(&self.cluster);
            let lease_id = cluster.alloc_lease_id();
            let acks = cluster
                .broadcast_command(&WorkerCommand::HydratePrefix {
                    lease_id,
                    prompt_tokens: prompt_tokens.to_vec(),
                    media_spans: media_spans.to_vec(),
                    max_hydrate_tokens: agreed_tokens,
                    capacity_tokens,
                })
                .map_err(|d| PoolError::CacheBridge {
                    detail: d.to_string(),
                })?;
            (lease_id, acks)
        };

        let mut metas = Vec::with_capacity(acks.len());
        let mut hydrated_vals = Vec::with_capacity(acks.len());
        let mut pool_err: Option<PoolError> = None;
        for ack in acks {
            match ack {
                WorkerAck::Lease {
                    meta,
                    hydrated_tokens,
                } => {
                    metas.push(meta);
                    hydrated_vals.push(hydrated_tokens);
                }
                WorkerAck::PoolErr(pe) => {
                    if pool_err.is_none() {
                        pool_err = Some(pe.into());
                    }
                }
                other => {
                    if pool_err.is_none() {
                        pool_err = Some(PoolError::CacheBridge {
                            detail: format!("unexpected HydratePrefix ack: {other:?}"),
                        });
                    }
                }
            }
        }
        if let Some(err) = pool_err {
            let _ = lock_unpoisoned(&self.cluster)
                .broadcast_command(&WorkerCommand::AbortLease { lease_id });
            return Err(err);
        }

        // Strict cross-rank lockstep invariant: if mid-tick eviction caused any rank to diverge
        // from `agreed_tokens`, abort this lease across all ranks and fall back cleanly to cold.
        let all_match = hydrated_vals.iter().all(|&h| h == agreed_tokens);
        if !all_match {
            let _ = lock_unpoisoned(&self.cluster)
                .broadcast_command(&WorkerCommand::AbortLease { lease_id });
            let mut lease = self.lease_cold(capacity_tokens)?;
            if !media_spans.is_empty() {
                lease.set_media_spans(media_spans);
            }
            return Ok((lease, 0));
        }

        let mut lease =
            ClusterLease::from_rank_metas(lease_id, metas, prompt_tokens[..agreed_tokens].to_vec());
        lease.filled_len = agreed_tokens;
        lease.prefix_tail = PrefixTail::from_prefix(&lease.full_tokens);
        if !media_spans.is_empty() {
            lease.set_media_spans(media_spans);
            self.synced_media_gen
                .insert(lease_id, lease.media_spans_gen);
        }
        self.synced_filled_len.insert(lease_id, agreed_tokens);
        self.active_user_leases = self.active_user_leases.saturating_add(1);
        self.refresh_cached_stats(&[lease_id]);
        Ok((lease, agreed_tokens))
    }

    fn grow_lease(
        &mut self,
        lease: &mut ClusterLease,
        new_capacity_tokens: usize,
    ) -> Result<(), PoolError> {
        let prev_cap_pages = lease.capacity_pages;
        let acks = lock_unpoisoned(&self.cluster)
            .broadcast_command(&WorkerCommand::GrowLease {
                lease_id: lease.lease_id,
                new_capacity_tokens,
            })
            .map_err(|d| PoolError::CacheBridge {
                detail: d.to_string(),
            })?;
        let mut new_metas = Vec::with_capacity(acks.len());
        let mut err: Option<PoolError> = None;
        for ack in acks {
            match ack {
                WorkerAck::Lease { meta, .. } => new_metas.push(meta),
                WorkerAck::PoolErr(pe) => {
                    if err.is_none() {
                        err = Some(pe.into());
                    }
                }
                other => {
                    if err.is_none() {
                        err = Some(PoolError::CacheBridge {
                            detail: format!("unexpected GrowLease ack: {other:?}"),
                        });
                    }
                }
            }
        }
        if let Some(e) = err {
            // Non-destructive rollback: shrink only newly appended trailing pages back to prior cap.
            let _ =
                lock_unpoisoned(&self.cluster).broadcast_command(&WorkerCommand::RollbackGrow {
                    lease_id: lease.lease_id,
                    target_capacity_pages: prev_cap_pages,
                });
            return Err(e);
        }
        if let Some(primary) = new_metas
            .iter()
            .find(|m| !m.unpaged)
            .or_else(|| new_metas.first())
        {
            lease.capacity_pages = primary.capacity_pages;
        }
        lease.rank_metas = new_metas;
        self.refresh_cached_stats(&[lease.lease_id]);
        Ok(())
    }

    fn fork_lease(
        &mut self,
        src: &mut ClusterLease,
        prefix_tokens: usize,
        new_capacity_tokens: usize,
    ) -> Result<ClusterLease, PoolError> {
        if let Err(err) = self.sync_lease_tokens(src) {
            return Err(PoolError::CacheBridge {
                detail: err.to_string(),
            });
        }
        let (dst_id, acks) = {
            let mut cluster = lock_unpoisoned(&self.cluster);
            let dst_id = cluster.alloc_lease_id();
            let acks = cluster
                .broadcast_command(&WorkerCommand::ForkLease {
                    src_lease_id: src.lease_id,
                    dst_lease_id: dst_id,
                    prefix_tokens,
                    new_capacity_tokens,
                })
                .map_err(|d| PoolError::CacheBridge {
                    detail: d.to_string(),
                })?;
            (dst_id, acks)
        };
        let mut metas = Vec::with_capacity(acks.len());
        let mut err: Option<PoolError> = None;
        for (r, ack) in acks.into_iter().enumerate() {
            match ack {
                WorkerAck::Forked {
                    src_meta, dst_meta, ..
                } => {
                    if let Some(slot) = src.rank_metas.get_mut(r) {
                        *slot = src_meta;
                    }
                    metas.push(dst_meta);
                }
                WorkerAck::PoolErr(pe) => {
                    if err.is_none() {
                        err = Some(pe.into());
                    }
                }
                other => {
                    if err.is_none() {
                        err = Some(PoolError::CacheBridge {
                            detail: format!("unexpected ForkLease ack: {other:?}"),
                        });
                    }
                }
            }
        }
        if let Some(primary) = src
            .rank_metas
            .iter()
            .find(|m| !m.unpaged)
            .or_else(|| src.rank_metas.first())
        {
            src.shared_pages = primary.shared_pages;
        }
        if let Some(e) = err {
            let _ = lock_unpoisoned(&self.cluster)
                .broadcast_command(&WorkerCommand::AbortLease { lease_id: dst_id });
            return Err(e);
        }
        let init_toks = src.full_tokens[..prefix_tokens.min(src.full_tokens.len())].to_vec();
        self.synced_filled_len.insert(dst_id, init_toks.len());
        self.active_user_leases = self.active_user_leases.saturating_add(1);
        let mut child = ClusterLease::from_rank_metas(dst_id, metas, init_toks);
        if !src.media_spans.is_empty() {
            child.set_media_spans(&src.media_spans);
            self.synced_media_gen.insert(dst_id, child.media_spans_gen);
        }
        Ok(child)
    }

    fn seal_full_pages(&mut self, lease: &mut ClusterLease) -> Result<usize, FatalEngineError> {
        self.sync_lease_tokens(lease)?;
        let acks = lock_unpoisoned(&self.cluster)
            .broadcast_command(&WorkerCommand::SealFullPages {
                lease_id: lease.lease_id,
            })
            .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
        let any_paged = lease.rank_metas.iter().any(|m| !m.unpaged);
        let mut min_sealed = usize::MAX;
        for (r, ack) in acks.into_iter().enumerate() {
            if let WorkerAck::Sealed { count, meta } = ack {
                let rank_unpaged = meta.unpaged;
                if let Some(slot) = lease.rank_metas.get_mut(r) {
                    *slot = meta;
                }
                if !(any_paged && rank_unpaged) {
                    min_sealed = min_sealed.min(count);
                }
            }
        }
        let sealed = if min_sealed == usize::MAX {
            0
        } else {
            min_sealed
        };
        if let Some(primary) = lease
            .rank_metas
            .iter()
            .find(|m| !m.unpaged)
            .or_else(|| lease.rank_metas.first())
        {
            lease.shared_pages = primary.shared_pages;
        }
        Ok(sealed)
    }

    fn checkpoint_lease(
        &mut self,
        lease: &mut ClusterLease,
        token_len: usize,
    ) -> Result<ClusterCheckpoint, PoolError> {
        if let Err(err) = self.sync_lease_tokens(lease) {
            return Err(PoolError::CacheBridge {
                detail: err.to_string(),
            });
        }
        let acks = lock_unpoisoned(&self.cluster)
            .broadcast_command(&WorkerCommand::CheckpointLease {
                lease_id: lease.lease_id,
                token_len,
            })
            .map_err(|d| PoolError::CacheBridge {
                detail: d.to_string(),
            })?;
        let mut ckpt_token_len = token_len;
        let mut max_full_pages = 0usize;
        let mut max_total_pages = 0usize;
        let mut any_slot = false;
        let mut all_pub = true;
        let mut err: Option<PoolError> = None;
        for (r, ack) in acks.into_iter().enumerate() {
            match ack {
                WorkerAck::Checkpoint {
                    meta,
                    token_len: ack_len,
                    full_pages,
                    total_pages,
                    is_published,
                    has_slot,
                } => {
                    if let Some(slot) = lease.rank_metas.get_mut(r) {
                        *slot = meta;
                    }
                    ckpt_token_len = ack_len;
                    max_full_pages = max_full_pages.max(full_pages);
                    max_total_pages = max_total_pages.max(total_pages);
                    any_slot |= has_slot;
                    all_pub &= is_published;
                }
                WorkerAck::PoolErr(pe) => {
                    if err.is_none() {
                        err = Some(pe.into());
                    }
                }
                other => {
                    if err.is_none() {
                        err = Some(PoolError::CacheBridge {
                            detail: format!("unexpected CheckpointLease ack: {other:?}"),
                        });
                    }
                }
            }
        }
        if let Some(primary) = lease
            .rank_metas
            .iter()
            .find(|m| !m.unpaged)
            .or_else(|| lease.rank_metas.first())
        {
            lease.shared_pages = primary.shared_pages;
        }
        if let Some(e) = err {
            return Err(e);
        }
        lease.prefix_tail = PrefixTail::from_prefix(
            &lease.full_tokens[..ckpt_token_len.min(lease.full_tokens.len())],
        );
        Ok(ClusterCheckpoint {
            token_len: ckpt_token_len,
            full_pages: max_full_pages,
            total_pages: max_total_pages,
            is_published: all_pub,
            has_slot: any_slot,
        })
    }

    fn release_lease(
        &mut self,
        lease: ClusterLease,
        seal_before_release: bool,
    ) -> Result<(), FatalEngineError> {
        self.active_user_leases = self.active_user_leases.saturating_sub(1);
        self.sync_lease_tokens(&lease)?;
        self.synced_filled_len.remove(&lease.lease_id);
        self.synced_media_gen.remove(&lease.lease_id);
        self.pending_draft_logits.remove(&lease.lease_id);
        // If this request was registered for P/D handoff export, checkpoint & bind Type-2B MWs
        // across all W ranks BEFORE releasing the lease.
        if let Some((req_id, peer_node_id, Some(first_token))) =
            self.lease_export_ctx.remove(&lease.lease_id)
            && let Some(ref pd) = self.pd_controller
            && let Some(source_node_id) = self.pd_node_id
        {
            let manifests = lock_unpoisoned(&self.cluster)
                .pd_export_lease_all(
                    lease.lease_id,
                    req_id.0,
                    peer_node_id,
                    PD_TRANSFER_TIMEOUT_MS,
                )
                .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
            let token = PdHandoffToken::new_with_media(
                source_node_id,
                lease.full_tokens.clone(),
                lease.media_spans.clone(),
                first_token,
                manifests,
            );
            pd.store_completed_export(req_id, token);
        }
        lock_unpoisoned(&self.cluster)
            .release_lease_raw(lease.lease_id, seal_before_release)
            .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
        self.refresh_cached_stats(&[]);
        Ok(())
    }

    fn execute_step(
        &mut self,
        items: &[StepItem<'_, ClusterLease>],
    ) -> Result<StepExecOutput, FatalEngineError> {
        self.drain_pd_commands()?;
        self.step_counter = self.step_counter.saturating_add(1);

        // Flush any newly advanced tokens or media spans on active leases before invoking workers.
        for item in items {
            self.sync_lease_tokens(item.lease)?;
            if let Some(ref pd) = self.pd_controller
                && !self.lease_export_ctx.contains_key(&item.lease.lease_id)
                && let Some(peer_node_id) = pd.take_pending_export_peer(item.id)
            {
                self.lease_export_ctx
                    .insert(item.lease.lease_id, (item.id, peer_node_id, None));
            }
        }

        let (world, supports_in_graph, vocab) = {
            let cluster = lock_unpoisoned(&self.cluster);
            (
                cluster.world_size(),
                cluster.supports_in_graph_sampled_tokens,
                cluster.bundle.vocab_size,
            )
        };
        let mut rank_metas: Vec<Vec<&WorkerLeaseMeta>> = (0..world)
            .map(|_| Vec::with_capacity(items.len()))
            .collect();
        let mut chunks: Vec<(&[u32], usize)> = Vec::with_capacity(items.len());
        let mut media_spans: Vec<&[MediaSpan]> = Vec::with_capacity(items.len());
        let mut lease_ids: Vec<u64> = Vec::with_capacity(items.len());
        let mut tail_counts: Vec<usize> = Vec::with_capacity(items.len());
        let mut q_lens = Vec::with_capacity(items.len());
        let mut s_lens = Vec::with_capacity(items.len());
        for item in items {
            for (r, slot) in rank_metas.iter_mut().enumerate().take(world) {
                slot.push(&item.lease.rank_metas[r]);
            }
            chunks.push((item.chunk_tokens, item.start_pos));
            media_spans.push(item.media_spans);
            lease_ids.push(item.lease.lease_id);
            tail_counts.push(item.draft_tokens.len().saturating_add(1));
            q_lens.push(u32::try_from(item.chunk_tokens.len()).unwrap_or(u32::MAX));
            s_lens
                .push(u32::try_from(item.start_pos + item.chunk_tokens.len()).unwrap_or(u32::MAX));
        }

        let allow_sampled_tokens = supports_in_graph
            && items
                .iter()
                .all(|item| !item.produces_output || item.sampling.is_greedy());
        let read_draft_logits = items
            .iter()
            .any(|item| item.produces_output && !item.sampling.is_greedy());

        let (step_out, program_name) = {
            let mut cluster = lock_unpoisoned(&self.cluster);
            let step_out = cluster
                .execute_planned_step(PlannedStepRequest {
                    rank_metas: &rank_metas,
                    chunks: &chunks,
                    media_spans: &media_spans,
                    custom_inputs: &step_custom_inputs(items, |lease| lease.prefix_tail),
                    tail_counts: &tail_counts,
                    bucketing: &self.bucketing,
                    read_sampled_tokens: allow_sampled_tokens,
                    read_draft_logits,
                })
                .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
            (step_out, cluster.last_program_name.clone())
        };
        let step_us = step_out.step_us;

        let settled = settle_speculative_step_outputs(
            items,
            &lease_ids,
            &mut self.pending_draft_logits,
            VerifyStepInput {
                vocab_size: vocab,
                sampled_tokens: step_out.sampled_tokens.as_deref(),
                target_logits_flat: step_out.logits_f32.as_deref(),
                draft_tokens_out: step_out
                    .draft_tokens_out
                    .as_ref()
                    .map(|(layout, vals)| (*layout, vals.as_slice())),
                draft_logits_out: step_out
                    .draft_logits_out
                    .as_ref()
                    .map(|(layout, v, vals)| (*layout, *v, vals.as_slice())),
            },
        )
        .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;

        // Capture first sampled token for any lease marked for P/D export.
        for (item, emitted) in items.iter().zip(&settled.emitted_tokens) {
            if let Some(&first_tok) = emitted.first()
                && let Some(entry) = self.lease_export_ctx.get_mut(&item.lease.lease_id)
                && entry.2.is_none()
            {
                entry.2 = Some(first_tok);
            }
        }

        if let Some(ref mut sink) = self.trace_sink {
            sink.record_step(self.step_counter, &program_name, &q_lens, &s_lens, step_us)
                .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
        }

        if self.step_counter.is_multiple_of(64)
            && let Some(ref ctrl) = self.runtime_controller
        {
            let sample = {
                let mut cluster = lock_unpoisoned(&self.cluster);
                cluster
                    .sample_cluster_memory_status()
                    .ok()
                    .map(|mem| (mem, cluster.manifest_sha256.clone()))
            };
            if let Some((mem, manifest)) = sample {
                ctrl.update_snapshot(self.snapshot_from_worker_mem(mem, manifest));
            }
        }

        Ok(StepExecOutput {
            emitted_tokens: settled.emitted_tokens,
            accepted_chunk_lens: settled.accepted_chunk_lens,
            next_draft_tokens: settled.next_draft_tokens,
            step_us,
            program_name,
        })
    }

    fn begin_speculative_step(&mut self, lease: &mut ClusterLease) -> Result<(), PoolError> {
        lock_unpoisoned(&self.cluster).begin_speculative_step_raw(lease.lease_id)
    }

    fn commit_speculative_step(
        &mut self,
        lease: &mut ClusterLease,
    ) -> Result<(), FatalEngineError> {
        lock_unpoisoned(&self.cluster)
            .commit_speculative_step_raw(lease.lease_id)
            .map_err(|d| FatalEngineError::new(d.category, d.to_string()))
    }

    fn rollback_speculative_step(
        &mut self,
        lease: &mut ClusterLease,
    ) -> Result<(), FatalEngineError> {
        let metas = lock_unpoisoned(&self.cluster)
            .rollback_speculative_step_raw(lease.lease_id)
            .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
        lease.rank_metas = metas;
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
        matches!(
            self.admin_state,
            ClusterAdminState::DrainingToCommit { .. } | ClusterAdminState::DrainingForReset { .. }
        )
    }

    fn has_pending_backend_work(&self) -> bool {
        !matches!(self.admin_state, ClusterAdminState::Idle)
            || self
                .runtime_pending_cmds
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Acquire) > 0)
    }
}

/// Spawns a pure-CPU scheduler thread driving `W` isolated 1-GPU worker OS processes via
/// [`ClusterRunner`] and [`ClusterBackend`], returning the standard [`SchedulerHandle`].
pub fn spawn_cluster_scheduler_with<F: SchedulerFactory>(
    bundle: ModelRuntimeBundle,
    verified_override: Option<VerifiedStepGraph>,
    config: GpuSchedulerConfig,
    factory: F,
    trace_sink: Option<Box<dyn StepTraceSink>>,
    request_trace_sink: Option<Box<dyn RequestTraceSink>>,
) -> Result<SchedulerHandle, Diagnostic> {
    let params_reloader = match config.policy_params_path.clone() {
        Some(path) => Some(ParamsHotReloader::open(path)?),
        None => None,
    };
    let projected_max_spec = if let Some(ref topo) = bundle.topology
        && let Some(stages) = topo.rank_stages()
        && let Some(st) = stages.get(usize::try_from(topo.logits_rank()).unwrap_or(0))
    {
        max_speculative_k_from_graph(graph_ir(&st.graph), &st.serving_bindings)
    } else {
        let ref_graph;
        let g = match verified_override.as_ref() {
            Some(v) => v.graph(),
            None => {
                ref_graph = bundle.package.reference_graph();
                &ref_graph
            }
        };
        max_speculative_k_from_graph(graph_ir(g), &bundle.package.serving_bindings())
    };
    let mut caps = bundle.package.capabilities();
    caps.supports_sampling = config.supports_sampling;
    caps.supports_logprobs = false;
    caps.supports_logit_mask = false;
    caps.batch_invariant = caps.batch_invariant || config.batch_invariant;
    caps.max_speculative_tokens = caps.max_speculative_tokens.max(projected_max_spec);

    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), Diagnostic>>(1);
    let (wake_tx, wake_rx) = mpsc::sync_channel::<Arc<dyn Fn() + Send + Sync>>(1);
    let worker_caps = caps.clone();

    let handle = spawn_scheduler_with(caps, move |runner| {
        let pd_waker = wake_rx.recv().unwrap_or_else(|_| Arc::new(|| {}));
        let effective_batch_invariant = worker_caps.batch_invariant;
        let opts = ClusterSessionOpts {
            eager_mode: config.eager_mode,
            batch_invariant: effective_batch_invariant,
            vericache_dram_frames: config.vericache_dram_frames,
            vericache_per_seq_dram_frames: config.vericache_per_seq_dram_frames,
            vericache_nvme_dir: config.vericache_nvme_dir.clone(),
            vericache_nvme_frames: config.vericache_nvme_frames,
            vericache_per_seq_nvme_frames: config.vericache_per_seq_nvme_frames,
            vericache_tenant_id: config.vericache_tenant_id.clone(),
            single_token_batch_buckets: config.single_token_batch_buckets.clone(),
            pd_endpoint: config.pd_endpoint.clone(),
        };
        let mut cluster =
            match ClusterRunner::load_with_opts(&bundle, None, verified_override, opts) {
                Ok(c) => c,
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };

        let mut pd_cmd_rx = None;
        let pd_node_id = config.pd_endpoint.as_ref().map(|p| p.node_id);
        if let (Some(pd_ctrl), Some(bound_addr), Some(node_id)) = (
            config.pd_controller.as_ref(),
            cluster.pd_bound_addr(),
            pd_node_id,
        ) {
            let (cmd_tx, cmd_rx) = mpsc::channel();
            pd_ctrl.attach_backend(
                node_id,
                cluster.world_size(),
                bound_addr,
                cmd_tx,
                Arc::clone(&pd_waker),
            );
            pd_cmd_rx = Some(cmd_rx);
        }

        let initial_stats = match cluster.pool_stats_raw(&[]) {
            Ok(s) => s,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        };

        let mut final_caps = worker_caps;
        if cluster.has_per_seq {
            final_caps.requires_turn_boundaries = true;
        }
        final_caps.max_speculative_tokens = final_caps
            .max_speculative_tokens
            .max(cluster.max_speculative_tokens);
        let eos_token_ids: BTreeSet<u32> = bundle.eos_token_ids.iter().copied().collect();
        let cache_enabled = (config.vericache_dram_frames > 0
            && (cluster.primary_tpp.is_some() || cluster.has_per_seq))
            || config.pd_endpoint.is_some();
        let info = BackendInfo {
            capabilities: final_caps,
            state_specs: cluster.state_specs.clone(),
            primary_tpp: cluster.primary_tpp,
            has_per_seq: cluster.has_per_seq,
            cache_enabled,
            cache_tenant_id: Some(config.vericache_tenant_id.clone()),
            max_batch_tokens: bundle.max_batch_tokens.max(1),
            max_batch_seqs: bundle.max_batch_seqs.max(1),
            graph_buckets: config.single_token_batch_buckets.clone(),
            eos_token_ids,
        };
        let bucketing = ShapeBucketingConfig {
            single_token_batch_buckets: config.single_token_batch_buckets.clone(),
        };
        let (runtime_cmd_rx, runtime_pending_cmds) = attach_cluster_runtime_controller(
            config.runtime_controller.as_ref(),
            &mut cluster,
            &bundle,
            &info,
            initial_stats,
            Arc::clone(&pd_waker),
        );

        let backend = ClusterBackend {
            cluster: Mutex::new(&mut cluster),
            info,
            params_reloader,
            bucketing,
            trace_sink,
            step_counter: 0,
            pd_controller: config.pd_controller.clone(),
            pd_cmd_rx,
            pd_node_id,
            synced_filled_len: BTreeMap::new(),
            synced_media_gen: BTreeMap::new(),
            lease_export_ctx: BTreeMap::new(),
            pending_draft_logits: BTreeMap::new(),
            cached_pool_stats: initial_stats,
            active_user_leases: 0,
            batch_invariant: effective_batch_invariant,
            runtime_controller: config.runtime_controller.clone(),
            runtime_cmd_rx,
            runtime_pending_cmds,
            admin_state: ClusterAdminState::Idle,
        };

        let scheduler = match factory.build(backend) {
            Ok(s) => s,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        };
        let _ = ready_tx.send(Ok(()));
        run_scheduler_with_request_trace(runner, scheduler, request_trace_sink);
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
                "spawn_cluster_scheduler_with",
                "cluster startup handshake",
                "channel disconnected",
                "distributed cluster scheduler exited before initialization completed",
            ))
        }
    }
}

fn attach_cluster_runtime_controller(
    rt_ctrl: Option<&RuntimeController>,
    cluster: &mut ClusterRunner,
    bundle: &ModelRuntimeBundle,
    info: &BackendInfo,
    initial_stats: BackendPoolStats,
    waker: Arc<dyn Fn() + Send + Sync>,
) -> (Option<RuntimeCmdRx>, Option<Arc<AtomicUsize>>) {
    let Some(rt_ctrl) = rt_ctrl else {
        return (None, None);
    };
    let (cmd_tx, cmd_rx) = mpsc::channel();
    let init_mem = cluster.sample_cluster_memory_status().unwrap_or_default();
    let active_slots = initial_stats
        .total_slots
        .saturating_sub(initial_stats.free_slots);
    let init_snap = build_status_snapshot(
        cluster.manifest_sha256.clone(),
        init_mem.weight_epoch,
        init_mem.graph_generation,
        info.capabilities.batch_invariant,
        false,
        (
            init_mem.vram_used_bytes,
            init_mem.vram_total_bytes,
            init_mem.rss_bytes,
        ),
        (
            initial_stats.free_pages,
            active_slots,
            initial_stats.free_slots,
            init_mem.dram_cached_blocks,
            init_mem.nvme_cached_blocks,
        ),
    );
    let attach_meta = ClusterAttachMeta {
        package_id: bundle.package.package_id().to_owned(),
        reference_graph: bundle.package.reference_graph(),
        serving_bindings: bundle.package.serving_bindings(),
        logits_dtype: cluster.logits_dtype,
        supports_sampled_tokens: cluster.supports_in_graph_sampled_tokens,
        max_speculative_tokens: info.capabilities.max_speculative_tokens,
        max_context_tokens: cluster.max_context_tokens,
        batch_invariant: info.capabilities.batch_invariant,
        is_heterogeneous_pp: cluster.topology.rank_stages().is_some(),
    };
    rt_ctrl.attach_cluster(attach_meta, init_snap, cmd_tx, waker);
    (Some(cmd_rx), Some(rt_ctrl.pending_cmds_counter()))
}

#[derive(Debug)]
enum AdminCommitOutcome {
    AllCommitted(WorkerMemorySnapshot),
    RecoverableErr(Diagnostic),
    SplitBrainFatal(Diagnostic),
}

fn reset_cache_count(acks: Vec<WorkerAck>) -> Result<usize, Diagnostic> {
    acks.into_iter().try_fold(0usize, |total, ack| match ack {
        WorkerAck::Count(count) => Ok(total.saturating_add(count)),
        other => Err(Diagnostic::cuda_driver(
            "ClusterBackend::reset_cache",
            "unlinked block count from every rank",
            format!("{other:?}"),
            "unexpected worker acknowledgement during cache reset",
        )),
    })
}

fn parse_admin_committed_acks(acks: Vec<WorkerAck>) -> AdminCommitOutcome {
    if acks.is_empty() {
        return AdminCommitOutcome::RecoverableErr(Diagnostic::cuda_driver(
            "ClusterBackend::commit",
            "non-empty worker acks",
            "0 acks",
            "no worker acknowledgements received for admin commit",
        ));
    }
    let mut agg = WorkerMemorySnapshot::default();
    let mut committed = 0usize;
    let mut first_err: Option<Diagnostic> = None;
    let mut any_fatal_or_unexpected = false;
    for ack in acks {
        match ack {
            WorkerAck::AdminCommitted(snap) => {
                agg.vram_used_bytes = agg.vram_used_bytes.saturating_add(snap.vram_used_bytes);
                agg.vram_total_bytes = agg.vram_total_bytes.saturating_add(snap.vram_total_bytes);
                agg.rss_bytes = agg.rss_bytes.saturating_add(snap.rss_bytes);
                if committed == 0 {
                    agg.dram_cached_blocks = snap.dram_cached_blocks;
                    agg.nvme_cached_blocks = snap.nvme_cached_blocks;
                    agg.weight_epoch = snap.weight_epoch;
                    agg.graph_generation = snap.graph_generation;
                } else {
                    agg.dram_cached_blocks = agg.dram_cached_blocks.min(snap.dram_cached_blocks);
                    agg.nvme_cached_blocks = agg.nvme_cached_blocks.min(snap.nvme_cached_blocks);
                }
                committed = committed.saturating_add(1);
            }
            WorkerAck::PrepareErr(wdiag) => {
                if first_err.is_none() {
                    first_err = Some(wdiag.into());
                }
            }
            other => {
                any_fatal_or_unexpected = true;
                if first_err.is_none() {
                    first_err = Some(Diagnostic::cuda_driver(
                        "ClusterBackend::commit",
                        "AdminCommitted ack",
                        format!("{other:?}"),
                        "unexpected worker ack during admin commit",
                    ));
                }
            }
        }
    }
    match first_err {
        None => AdminCommitOutcome::AllCommitted(agg),
        Some(err) if committed == 0 && !any_fatal_or_unexpected => {
            AdminCommitOutcome::RecoverableErr(err)
        }
        Some(err) => AdminCommitOutcome::SplitBrainFatal(Diagnostic::cuda_driver(
            "ClusterBackend::commit.split_brain",
            "unanimous admin commit across all ranks",
            format!("{committed} ranks committed before failure: {err}"),
            "partial admin commit detected across ranks; failing closed to prevent split-brain",
        )),
    }
}

fn wire_tier_to_page_tier(tier: WireTier) -> PageTier {
    match tier {
        WireTier::Gpu => PageTier::HotGpu,
        WireTier::Dram => PageTier::HostDram,
        WireTier::Nvme => PageTier::LocalNvme,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_cache_count_sums_ranks_and_rejects_missing_counts() {
        assert_eq!(
            reset_cache_count(vec![WorkerAck::Count(5), WorkerAck::Count(3)]).unwrap(),
            8
        );
        assert!(reset_cache_count(vec![WorkerAck::Count(5), WorkerAck::Ok]).is_err());
    }

    #[test]
    fn parse_admin_committed_acks_distinguishes_all_recoverable_and_split_brain() {
        let s0 = WorkerMemorySnapshot {
            vram_used_bytes: 100,
            vram_total_bytes: 1000,
            rss_bytes: 500,
            dram_cached_blocks: 2,
            nvme_cached_blocks: 0,
            weight_epoch: 1,
            graph_generation: 2,
        };
        let s1 = WorkerMemorySnapshot {
            vram_used_bytes: 200,
            vram_total_bytes: 1000,
            rss_bytes: 600,
            dram_cached_blocks: 1,
            nvme_cached_blocks: 0,
            weight_epoch: 1,
            graph_generation: 2,
        };
        match parse_admin_committed_acks(vec![
            WorkerAck::AdminCommitted(s0),
            WorkerAck::AdminCommitted(s1),
        ]) {
            AdminCommitOutcome::AllCommitted(agg) => {
                assert_eq!(agg.vram_used_bytes, 300);
                assert_eq!(agg.vram_total_bytes, 2000);
                assert_eq!(agg.rss_bytes, 1100);
                assert_eq!(agg.dram_cached_blocks, 1);
                assert_eq!(agg.weight_epoch, 1);
                assert_eq!(agg.graph_generation, 2);
            }
            other => panic!("expected AllCommitted, got {other:?}"),
        }

        let err = Diagnostic::weight_artifact("w", "ok", "bad", "missing");
        assert!(matches!(
            parse_admin_committed_acks(vec![
                WorkerAck::PrepareErr(err.clone().into()),
                WorkerAck::PrepareErr(err.clone().into()),
            ]),
            AdminCommitOutcome::RecoverableErr(_)
        ));

        // Partial commit (rank 0 committed, rank 1 failed) MUST fail closed as SplitBrainFatal.
        assert!(matches!(
            parse_admin_committed_acks(vec![
                WorkerAck::AdminCommitted(s0),
                WorkerAck::PrepareErr(err.into()),
            ]),
            AdminCommitOutcome::SplitBrainFatal(_)
        ));
    }
}
