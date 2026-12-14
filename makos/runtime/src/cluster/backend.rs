//! Pure-CPU lockstep [`ExecutionBackend`] (`ClusterBackend`) driving `W` isolated 1-GPU worker
//! OS processes beneath any generic [`SchedulerFactory`] (zero CUDA handles in parent).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard};

use makos_contract::{
    BackendInfo, BackendPoolStats, ErrorCategory, ExecutionBackend, FatalEngineError, PageTier,
    PrefixProbe, RequestId, RequestTraceSink, SchedulerFactory, SchedulerHandle, StateCheckpoint,
    StateLease, StepExecOutput, StepItem, StepTraceSink, TokenOutput,
    sample_from_logits_with_params, spawn_scheduler_with,
};
use makos_pool::PoolError;
use makos_step::{Diagnostic, VerifiedStepGraph};

use crate::ModelRuntimeBundle;
use crate::cluster::protocol::{WireTier, WorkerAck, WorkerCommand, WorkerLeaseMeta};
use crate::cluster::runner::{ClusterRunner, ClusterSessionOpts};
use crate::gpu_scheduler::{
    GpuSchedulerConfig, ParamsHotReloader, run_scheduler_with_request_trace,
};
use crate::pd::{PdBackendCmd, PdCmdRx, PdController, PdHandoffToken};
use crate::runner::ShapeBucketingConfig;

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
    /// Tracks active lease_id -> (RequestId, peer_node_id, first sampled TokenOutput) for P/D export.
    lease_export_ctx: BTreeMap<u64, (RequestId, u64, Option<TokenOutput>)>,
    /// Cached last-polled pool stats for `&self` `pool_stats()` queries.
    cached_pool_stats: BackendPoolStats,
}

impl ClusterBackend<'_, '_> {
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

    fn probe_prefix(&self, prompt_tokens: &[u32], max_tokens: usize) -> PrefixProbe {
        if let Some(ref pd) = self.pd_controller
            && let Some(pd_tokens) = pd.peek_import_for_prefix(prompt_tokens, max_tokens)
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
        match cluster.probe_intersected_boundaries(prompt_tokens, max_tokens) {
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
        self.refresh_cached_stats(&[lease_id]);
        Ok(ClusterLease::from_rank_metas(lease_id, metas, Vec::new()))
    }

    fn hydrate_prefix(
        &mut self,
        prompt_tokens: &[u32],
        max_hydrate_tokens: usize,
        capacity_tokens: usize,
    ) -> Result<(ClusterLease, usize), PoolError> {
        let _ = self.drain_pd_commands();
        // 1. Check for registered single-channel VeriCache RDMA P/D handoff import first.
        if let Some(ref pd) = self.pd_controller
            && let Some(token) = pd.take_import_for_prefix(prompt_tokens, max_hydrate_tokens)
        {
            let (lease_id, metas, hydrated) = {
                let mut cluster = lock_unpoisoned(&self.cluster);
                let lease_id = cluster.alloc_lease_id();
                let (metas, hydrated) = cluster.pd_import_hydrate_all(
                    lease_id,
                    &token.rank_manifests,
                    prompt_tokens,
                    capacity_tokens,
                    PD_TRANSFER_TIMEOUT_MS,
                )?;
                (lease_id, metas, hydrated)
            };
            let mut lease =
                ClusterLease::from_rank_metas(lease_id, metas, prompt_tokens[..hydrated].to_vec());
            lease.filled_len = hydrated;
            self.synced_filled_len.insert(lease_id, hydrated);
            self.refresh_cached_stats(&[lease_id]);
            return Ok((lease, hydrated));
        }

        // 2. Intersect valid hydratable boundaries across ALL W ranks (`max(\bigcap_r H_r)`).
        let agreed_tokens = match lock_unpoisoned(&self.cluster)
            .probe_intersected_boundaries(prompt_tokens, max_hydrate_tokens)
        {
            Ok(Some((len, _tiers))) => len,
            Ok(None) => 0,
            Err(d) => {
                return Err(PoolError::CacheBridge {
                    detail: d.to_string(),
                });
            }
        };
        if agreed_tokens == 0 {
            let lease = self.lease_cold(capacity_tokens)?;
            return Ok((lease, 0));
        }

        let (lease_id, acks) = {
            let mut cluster = lock_unpoisoned(&self.cluster);
            let lease_id = cluster.alloc_lease_id();
            let acks = cluster
                .broadcast_command(&WorkerCommand::HydratePrefix {
                    lease_id,
                    prompt_tokens: prompt_tokens.to_vec(),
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
            let lease = self.lease_cold(capacity_tokens)?;
            return Ok((lease, 0));
        }

        let mut lease =
            ClusterLease::from_rank_metas(lease_id, metas, prompt_tokens[..agreed_tokens].to_vec());
        lease.filled_len = agreed_tokens;
        self.synced_filled_len.insert(lease_id, agreed_tokens);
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
        for ack in acks {
            match ack {
                WorkerAck::Lease { meta, .. } => metas.push(meta),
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
        if let Some(e) = err {
            let _ = lock_unpoisoned(&self.cluster)
                .broadcast_command(&WorkerCommand::AbortLease { lease_id: dst_id });
            return Err(e);
        }
        let init_toks = src.full_tokens[..prefix_tokens.min(src.full_tokens.len())].to_vec();
        self.synced_filled_len.insert(dst_id, init_toks.len());
        Ok(ClusterLease::from_rank_metas(dst_id, metas, init_toks))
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
            if any_paged && lease.rank_metas.get(r).is_some_and(|m| m.unpaged) {
                continue;
            }
            if let WorkerAck::Count(n) = ack {
                min_sealed = min_sealed.min(n);
            }
        }
        let sealed = if min_sealed == usize::MAX {
            0
        } else {
            min_sealed
        };
        lease.shared_pages = lease.shared_pages.saturating_add(sealed);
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
        for ack in acks {
            match ack {
                WorkerAck::Checkpoint {
                    token_len: ack_len,
                    full_pages,
                    total_pages,
                    is_published,
                    has_slot,
                } => {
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
        if let Some(e) = err {
            return Err(e);
        }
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
        self.sync_lease_tokens(&lease)?;
        self.synced_filled_len.remove(&lease.lease_id);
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
            let token = PdHandoffToken::new(
                source_node_id,
                lease.full_tokens.clone(),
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

        // Flush any newly advanced tokens on active leases before invoking workers.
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
        let mut q_lens = Vec::with_capacity(items.len());
        let mut s_lens = Vec::with_capacity(items.len());
        for item in items {
            for (r, slot) in rank_metas.iter_mut().enumerate().take(world) {
                slot.push(&item.lease.rank_metas[r]);
            }
            chunks.push((item.chunk_tokens, item.start_pos));
            q_lens.push(item.chunk_tokens.len() as u32);
            s_lens.push((item.start_pos + item.chunk_tokens.len()) as u32);
        }

        let use_in_graph_greedy = supports_in_graph
            && items
                .iter()
                .all(|item| !item.produces_output || item.sampling.is_greedy());

        let (step_out, program_name) = {
            let mut cluster = lock_unpoisoned(&self.cluster);
            let step_out = cluster
                .execute_planned_step(&rank_metas, &chunks, &self.bucketing, use_in_graph_greedy)
                .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
            (step_out, cluster.last_program_name.clone())
        };
        let step_us = step_out.step_us;
        let logits_opt = step_out.logits_f32;
        let sampled_opt = step_out.sampled_tokens;

        let sampled_tokens = if let Some(toks) = sampled_opt {
            if toks.len() != items.len() {
                return Err(FatalEngineError::new(
                    ErrorCategory::CudaDriver,
                    format!(
                        "cluster sampled_tokens len {} != items len {}",
                        toks.len(),
                        items.len()
                    ),
                ));
            }
            items
                .iter()
                .zip(toks)
                .map(|(item, tid)| {
                    if item.produces_output {
                        Some(TokenOutput {
                            token_id: tid,
                            logprob: None,
                        })
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            let flat = logits_opt.ok_or_else(|| {
                FatalEngineError::new(
                    ErrorCategory::CudaDriver,
                    "logits_rank returned neither sampled_tokens nor logits_f32",
                )
            })?;
            if flat.len() != items.len().saturating_mul(vocab) {
                return Err(FatalEngineError::new(
                    ErrorCategory::CudaDriver,
                    format!(
                        "cluster logits_f32 len {} != items ({}) * vocab ({vocab})",
                        flat.len(),
                        items.len()
                    ),
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                if !item.produces_output {
                    out.push(None);
                    continue;
                }
                let row = &flat[idx * vocab..(idx + 1) * vocab];
                let next_tok = sample_from_logits_with_params(
                    row,
                    &item.sampling,
                    item.generated_so_far as u64,
                )
                .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
                out.push(Some(TokenOutput {
                    token_id: next_tok,
                    logprob: None,
                }));
            }
            out
        };

        // Capture first sampled token for any lease marked for P/D export.
        for (item, tok_opt) in items.iter().zip(&sampled_tokens) {
            if let Some(tok) = tok_opt
                && let Some(entry) = self.lease_export_ctx.get_mut(&item.lease.lease_id)
                && entry.2.is_none()
            {
                entry.2 = Some(*tok);
            }
        }

        if let Some(ref mut sink) = self.trace_sink {
            sink.record_step(self.step_counter, &program_name, &q_lens, &s_lens, step_us)
                .map_err(|d| FatalEngineError::new(d.category, d.to_string()))?;
        }

        Ok(StepExecOutput {
            sampled_tokens,
            step_us,
            program_name,
        })
    }

    fn poll_params_toml(&mut self) -> Option<String> {
        self.params_reloader
            .as_mut()
            .and_then(ParamsHotReloader::poll_raw)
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
    let mut caps = bundle.package.capabilities();
    caps.supports_sampling = config.supports_sampling;
    caps.supports_logprobs = false;
    caps.supports_logit_mask = false;

    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), Diagnostic>>(1);
    let (wake_tx, wake_rx) = mpsc::sync_channel::<Arc<dyn Fn() + Send + Sync>>(1);
    let worker_caps = caps.clone();

    let handle = spawn_scheduler_with(caps, move |runner| {
        let pd_waker = wake_rx.recv().unwrap_or_else(|_| Arc::new(|| {}));
        let opts = ClusterSessionOpts {
            eager_mode: config.eager_mode,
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
            pd_ctrl.attach_backend(node_id, cluster.world_size(), bound_addr, cmd_tx, pd_waker);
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
            lease_export_ctx: BTreeMap::new(),
            cached_pool_stats: initial_stats,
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

fn wire_tier_to_page_tier(tier: WireTier) -> PageTier {
    match tier {
        WireTier::Gpu => PageTier::HotGpu,
        WireTier::Dram => PageTier::HostDram,
        WireTier::Nvme => PageTier::LocalNvme,
    }
}
