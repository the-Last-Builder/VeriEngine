//! Isolated 1-GPU OS worker process entrypoint and deterministic lockstep command loop.
//!
//! Each worker process:
//! 1. Spawns a zero-CPU lifeline watcher thread monitoring a dedicated parent socket (`EOF` while
//!    not shutting down gracefully immediately calls `veriengine_cuda::exit_process_immediate(1)`);
//! 2. Pins its Linux NUMA CPU affinity to its target GPU **before** creating any `CudaContext` or
//!    opening `CacheSession` (ensuring local NUMA first-touch for pinned host DRAM slabs);
//! 3. Loads its rank's `Engine` (including multi-rank `UnixGroupBootstrap` for `Peer`/`Multicast`/
//!    `NCCL`), `CacheSession` (with optional RDMA HCA), and `Pool` (`layout_fingerprint_with_sharding`);
//! 4. Executes deterministic lockstep [`WorkerCommand`]s sent by the pure-CPU parent coordinator.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use veriengine_contract::{
    GraphRoleBindings, OutputRole, RequestId, SampledTokensLayout, ServingBindings,
    StageRoleRequirements, state_specs_from_graph,
};
use veriengine_cuda::{
    BufferHandle, CacheSession, Engine, EngineConfig, PreparedGraphSwap, PreparedWeightRefresh,
    ProgramHandle, StatePoolCapacity, UnixGroupBootstrap, VarHandle, exit_process_immediate,
    pin_current_process_to_device_numa, prepare_graph_swap_off_thread,
    prepare_weight_refresh_from_dir,
};
use veriengine_pool::{
    Denied, Lease, MediaSpan, PAGED_ARENA, PER_SEQ_ARENA, Pool, PoolError, StreamId, TierKind,
};
use veriengine_step::{
    Access, BufferDecl, BufferKind, DType, Diagnostic, LaunchAction, ProgramKind, StepGraph,
    VerifiedStepGraph, graph_ir, verify,
};

use crate::cache_ops::{apply_and_fence_copy_plan, ensure_nvme_staging_slot, prepare_gpu_capacity};
use crate::cluster::protocol::{
    WORKER_CONTROL_SOCK_ENV, WORKER_LIFELINE_SOCK_ENV, WireDiagnostic, WirePoolError, WireTier,
    WorkerAck, WorkerCommand, WorkerInitSpec, WorkerLeaseMeta, WorkerMemorySnapshot,
    WorkerPoolStats, decode_command_body, read_command_frame, read_frame, write_ack_frame,
    write_frame,
};
use crate::controller::sample_process_rss_bytes;
use crate::pd::{PdImportSyncParams, PdRankRuntime};
use crate::runner::{
    DraftLogitsBinding, DraftTokensBinding, OutputBatchShape, bytes_to_f32_into,
    discover_draft_bindings, discover_sampled_tokens_binding, extract_draft_logits_f32,
    extract_draft_tokens_u32, extract_tail_logits_rows, extract_tail_sampled_tokens_u32,
    map_pool_err, validate_swap_capabilities,
};
use crate::state_layout::StateRuntimeLayout;
use crate::topology::distributed_key_context_from_graph;

/// Checks `VERIENGINE_WORKER_CONTROL_SOCK` in the process environment; if present, executes the
/// 1-GPU distributed worker loop and returns `Some(exit_code)`. Returns `None` for normal callers.
#[must_use]
pub fn try_run_worker_from_env() -> Option<i32> {
    let ctrl_sock = std::env::var_os(WORKER_CONTROL_SOCK_ENV)?;
    let lifeline_sock = std::env::var_os(WORKER_LIFELINE_SOCK_ENV);
    let code = run_worker_from_paths(
        Path::new(&ctrl_sock),
        lifeline_sock.as_deref().map(Path::new),
    );
    Some(code)
}

fn run_worker_from_paths(ctrl_sock: &Path, lifeline_sock: Option<&Path>) -> i32 {
    let graceful = Arc::new(AtomicBool::new(false));
    if let Some(lp) = lifeline_sock {
        match UnixStream::connect(lp) {
            Ok(mut life) => {
                let graceful_bg = Arc::clone(&graceful);
                let _ = thread::Builder::new()
                    .name("veriengine-worker-lifeline".to_owned())
                    .spawn(move || {
                        let mut byte = [0u8; 1];
                        let _ = life.read(&mut byte);
                        if !graceful_bg.load(Ordering::Acquire) {
                            // Parent supervisor exited or died unexpectedly; terminate OS process
                            // immediately so kernel reclaims GPU/RDMA/socket handles without races.
                            exit_process_immediate(1);
                        }
                    });
            }
            Err(err) => {
                eprintln!("[veriengine-worker] failed connecting lifeline socket: {err}");
                return 1;
            }
        }
    }

    let mut ctrl = match UnixStream::connect(ctrl_sock) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("[veriengine-worker] failed connecting control socket: {err}");
            return 1;
        }
    };

    let init: WorkerInitSpec = match read_frame(&mut ctrl, "worker.init") {
        Ok(spec) => spec,
        Err(err) => {
            eprintln!("[veriengine-worker] failed reading WorkerInitSpec: {err}");
            return 1;
        }
    };

    match WorkerState::initialize(init) {
        Ok((mut state, ready)) => {
            if let Err(err) =
                write_frame(&mut ctrl, &Ok::<_, WireDiagnostic>(ready), "worker.ready")
            {
                eprintln!("[veriengine-worker] failed sending WorkerReadyInfo: {err}");
                return 1;
            }
            let exit_code = state.serve_loop(&mut ctrl, &graceful);
            graceful.store(true, Ordering::Release);
            exit_code
        }
        Err(diag) => {
            let _ = write_frame(
                &mut ctrl,
                &Err::<crate::cluster::protocol::WorkerReadyInfo, WireDiagnostic>(diag.into()),
                "worker.init_err",
            );
            graceful.store(true, Ordering::Release);
            1
        }
    }
}

struct WorkerHotHandles {
    logits: Option<(BufferHandle, BufferDecl)>,
    sampled: Option<(
        String,
        BufferHandle,
        BufferDecl,
        BTreeMap<String, SampledTokensLayout>,
    )>,
    draft_tokens: Option<DraftTokensBinding>,
    draft_logits: Option<DraftLogitsBinding>,
    programs: BTreeMap<String, ProgramHandle>,
    inputs: BTreeMap<String, BufferHandle>,
    vars: BTreeMap<String, VarHandle>,
    var_names: Vec<String>,
    var_vals_buf: Vec<u64>,
    staged_vars: Vec<(VarHandle, u64)>,
    logits_raw: Vec<u8>,
    logits_f32: Vec<f32>,
    sampled_raw: Vec<u8>,
    draft_tokens_raw: Vec<u8>,
    draft_logits_raw: Vec<u8>,
    draft_logits_f32: Vec<f32>,
}

struct StepExecParams<'a> {
    program_name: &'a str,
    buffers: &'a BTreeMap<String, Vec<u8>>,
    vars: &'a BTreeMap<String, u64>,
    seq_count: usize,
    actual_seq_count: usize,
    total_tokens: usize,
    query_lens: &'a [u32],
    tail_counts: &'a [usize],
    read_sampled_tokens: bool,
    read_draft_logits: bool,
}

struct WorkerDraftOutputs {
    tokens: Option<(veriengine_contract::DraftLayout, Vec<u32>)>,
    logits: Option<(veriengine_contract::DraftLayout, usize, Vec<f32>)>,
}

fn recv_command_polling_pd(
    ctrl: &mut UnixStream,
    mut pd_runtime: Option<&mut PdRankRuntime>,
    pool: &Pool,
    session: &mut CacheSession,
) -> Result<WorkerCommand, Diagnostic> {
    if pd_runtime.is_none() {
        return read_command_frame(ctrl, "worker.recv_cmd");
    }
    let mut first_byte = [0u8; 1];
    loop {
        let _ = ctrl.set_read_timeout(Some(Duration::from_millis(5)));
        match ctrl.read(&mut first_byte) {
            Ok(0) => {
                return Err(Diagnostic::cuda_driver(
                    "worker.recv_cmd",
                    "command frame",
                    "EOF",
                    "parent control socket closed",
                ));
            }
            Ok(1) => break,
            Ok(_) => break,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err)
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.kind() == std::io::ErrorKind::TimedOut =>
            {
                if let Some(ref mut pd) = pd_runtime {
                    let _ = pd.poll_inbound(session);
                    let _ = pool.poll(session.cache_mut());
                }
            }
            Err(err) => {
                return Err(Diagnostic::cuda_driver(
                    "worker.recv_cmd",
                    "command byte",
                    err.to_string(),
                    "failed reading command socket",
                ));
            }
        }
    }
    let _ = ctrl.set_read_timeout(None);
    let mut rest_len = [0u8; 3];
    ctrl.read_exact(&mut rest_len).map_err(|err| {
        Diagnostic::cuda_driver(
            "worker.recv_cmd.len",
            "3 remaining length bytes",
            err.to_string(),
            "failed reading command length",
        )
    })?;
    let len = usize::try_from(u32::from_le_bytes([
        first_byte[0],
        rest_len[0],
        rest_len[1],
        rest_len[2],
    ]))
    .unwrap_or(usize::MAX);
    if len == 0 || len > 256 * 1024 * 1024 {
        return Err(Diagnostic::cuda_driver(
            "worker.recv_cmd.len",
            "valid frame length",
            len.to_string(),
            "invalid command frame length",
        ));
    }
    let mut body = vec![0u8; len];
    ctrl.read_exact(&mut body).map_err(|err| {
        Diagnostic::cuda_driver(
            "worker.recv_cmd.body",
            "command body",
            err.to_string(),
            "failed reading command frame body",
        )
    })?;
    decode_command_body(&body, "worker.recv_cmd.parse")
}

enum PreparedWorkerPayload {
    Weights(PreparedWeightRefresh),
    GraphSwap {
        prepared: Box<PreparedGraphSwap>,
        verified: Box<VerifiedStepGraph>,
    },
}

enum WorkerPrepareJob {
    Running(JoinHandle<Result<PreparedWorkerPayload, Diagnostic>>),
    Ready(PreparedWorkerPayload),
}

struct WorkerState {
    rank: u32,
    is_logits_rank: bool,
    require_token_ids: bool,
    vocab_size: usize,
    max_context_tokens: usize,
    serving_bindings: ServingBindings,
    base_artifact_roots: Vec<PathBuf>,
    logits_dtype: Option<DType>,
    max_speculative_tokens: usize,
    engine: Engine,
    session: CacheSession,
    pool: Pool,
    compute_stream: StreamId,
    hot: WorkerHotHandles,
    pad_lease: Option<Lease>,
    leases: BTreeMap<u64, Lease>,
    pd_runtime: Option<PdRankRuntime>,
    prepare_job: Option<WorkerPrepareJob>,
}

impl WorkerState {
    fn initialize(
        init: WorkerInitSpec,
    ) -> Result<(Self, crate::cluster::protocol::WorkerReadyInfo), Diagnostic> {
        // Pin NUMA affinity BEFORE retaining any CUDA context or opening VeriCache DRAM slabs.
        let affinity = pin_current_process_to_device_numa(init.device_ordinal)?;

        let verified = verify(init.graph).map_err(|errs| {
            Diagnostic::verify(
                format!("worker[{}].StepGraph", init.rank),
                "0 static verification errors",
                format!("{} errors", errs.len()),
                errs.to_string(),
            )
        })?;
        let projected = GraphRoleBindings::project_for_stage(
            &verified,
            &init.serving_bindings,
            init.max_context_tokens,
            None,
            StageRoleRequirements {
                require_token_ids: init.require_token_ids,
                require_output_logits: init.is_logits_rank,
            },
        )
        .map_err(|errs| {
            Diagnostic::verify(
                format!("worker[{}].GraphRoleBindings", init.rank),
                "valid stage role projection",
                format!("{} errors", errs.len()),
                errs.to_string(),
            )
        })?;

        let ir = graph_ir(verified.graph());
        let bootstrap = connect_graph_bootstraps(
            ir,
            &init.ranks,
            &init.bootstrap_socket_dir,
            Duration::from_millis(init.bootstrap_timeout_ms.max(1000)),
        )?;

        let specs = state_specs_from_graph(verified.graph());
        let state_layout = StateRuntimeLayout::from_specs(specs.clone(), init.max_context_tokens)?;
        let dist_ctx = distributed_key_context_from_graph(verified.graph(), &init.ranks);
        let base_artifact_roots = init.artifact_roots.clone();
        let logits_dtype = projected.outputs.get(&OutputRole::Logits).and_then(|name| {
            let g_ir = graph_ir(verified.graph());
            g_ir.buf_id(name)
                .and_then(|id| g_ir.buf(id))
                .map(|b| b.dtype)
        });
        let bucket_count = init.single_token_batch_buckets.len();
        let pad_tokens = if bucket_count == 0 {
            0
        } else {
            init.pad_capacity_tokens.max(1)
        };
        let (engine, pages) = crate::gpu_memory::load_runtime_engine(
            init.device_ordinal,
            verified,
            StatePoolCapacity::new(init.kv_pool_pages, init.per_seq_slots),
            &init.weights_path,
            EngineConfig {
                artifact_roots: init.artifact_roots,
                ranks: init.ranks,
                eager_mode: init.eager_mode,
                disable_workspace_reuse: false,
                batch_invariant: init.batch_invariant,
                weight_bindings: init.weight_bindings,
                bootstrap,
            },
            bucket_count,
            state_layout.min_pool_pages(pad_tokens),
        )?;
        let (pool, _) = state_layout.build_pool_distributed(
            pages,
            init.per_seq_slots,
            &init.layout_tag,
            &init.vericache_tenant_id,
            &dist_ctx,
        )?;

        let mut cache_cfg = StateRuntimeLayout::build_cache_config_with_per_seq(
            init.vericache_dram_frames,
            init.vericache_per_seq_dram_frames,
            init.vericache_nvme_dir.as_deref(),
            init.vericache_nvme_frames,
            init.vericache_per_seq_nvme_frames,
        )?;
        let effective_rdma_dev = init
            .pd_rdma_device
            .clone()
            .or_else(|| affinity.preferred_rdma_device.clone());
        if let Some(node_id) = init.pd_node_id {
            cache_cfg = cache_cfg.with_rdma(
                node_id,
                effective_rdma_dev.clone(),
                init.pd_rdma_port,
                init.pd_rdma_gid_index,
            );
        }

        let mut session = CacheSession::open(engine.state_pools_arc(), cache_cfg)?;
        let compute_stream = session.register_compute_stream(engine.compute_stream_ref())?;

        let pd_runtime = if let Some(node_id) = init.pd_node_id {
            let ip = init
                .pd_bind_ip
                .unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
            Some(PdRankRuntime::start(ip, node_id, None)?)
        } else {
            None
        };

        let pad_lease = if !init.single_token_batch_buckets.is_empty()
            && !state_layout.paged_states.is_empty()
        {
            Some(
                pool.lease_paged_only(session.cache_mut(), pad_tokens)
                    .map_err(map_pool_err)?,
            )
        } else {
            None
        };

        let hot = build_worker_hot_handles(
            &engine,
            &projected,
            &init.serving_bindings,
            init.is_logits_rank,
        )?;
        let ready = crate::cluster::protocol::WorkerReadyInfo {
            rank: init.rank,
            numa_node: affinity.numa_node,
            cpu_count: affinity.cpu_count,
            preferred_rdma_device: effective_rdma_dev,
            supports_in_graph_sampled_tokens: hot.sampled.is_some(),
            max_speculative_tokens: projected.capabilities.max_speculative_tokens,
            primary_tpp: state_layout.primary_tpp,
            has_per_seq: !state_layout.per_seq_states.is_empty(),
            max_pages_per_seq: state_layout.max_pages_per_seq,
            usable_pages: pool.stats(session.cache()).free_pages,
            state_specs: specs,
            pad_page_table: pad_lease
                .as_ref()
                .map_or_else(Vec::new, |l| l.page_table().to_vec()),
            pad_slot_id: pad_lease.as_ref().and_then(Lease::slot_id),
            pad_capacity_tokens: pad_lease.as_ref().map_or(0, Lease::capacity_tokens),
            pd_rank_addr: pd_runtime.as_ref().map(PdRankRuntime::bound_addr),
        };

        Ok((
            Self {
                rank: init.rank,
                is_logits_rank: init.is_logits_rank,
                require_token_ids: init.require_token_ids,
                vocab_size: init.vocab_size,
                max_context_tokens: init.max_context_tokens,
                serving_bindings: init.serving_bindings,
                base_artifact_roots,
                logits_dtype,
                max_speculative_tokens: projected.capabilities.max_speculative_tokens,
                engine,
                session,
                pool,
                compute_stream,
                hot,
                pad_lease,
                leases: BTreeMap::new(),
                pd_runtime,
                prepare_job: None,
            },
            ready,
        ))
    }

    fn serve_loop(&mut self, ctrl: &mut UnixStream, graceful: &AtomicBool) -> i32 {
        loop {
            if let Some(ref mut pd) = self.pd_runtime {
                let _ = pd.poll_inbound(&mut self.session);
                let _ = self.pool.poll(self.session.cache_mut());
            }
            let cmd: WorkerCommand = match recv_command_polling_pd(
                ctrl,
                self.pd_runtime.as_mut(),
                &self.pool,
                &mut self.session,
            ) {
                Ok(c) => c,
                Err(_) => return 1,
            };
            if matches!(cmd, WorkerCommand::Shutdown) {
                graceful.store(true, Ordering::Release);
                self.abort_prepare_job();
                self.leases.clear();
                self.pad_lease = None;
                let _ = self.pool.poll(self.session.cache_mut());
                let _ = write_ack_frame(ctrl, &WorkerAck::Ok, "worker.shutdown_ack");
                return 0;
            }
            let ack = self.handle_command(cmd);
            if write_ack_frame(ctrl, &ack, "worker.send_ack").is_err() {
                return 1;
            }
        }
    }

    fn handle_command(&mut self, cmd: WorkerCommand) -> WorkerAck {
        if let Some(ref mut pd) = self.pd_runtime
            && let Err(diag) = pd.poll_inbound(&mut self.session)
        {
            return WorkerAck::Fatal(diag.into());
        }
        match cmd {
            WorkerCommand::PoolStats { active_lease_ids } => self.cmd_pool_stats(&active_lease_ids),
            WorkerCommand::ProbeBoundaries {
                prompt_tokens,
                media_spans,
                max_tokens,
            } => {
                let bounds = self.pool.probe_hydratable_boundaries_with_media(
                    self.session.cache(),
                    &prompt_tokens,
                    &media_spans,
                    max_tokens,
                );
                let wire = bounds
                    .into_iter()
                    .map(|(len, tiers)| (len, tiers.into_iter().map(WireTier::from).collect()))
                    .collect();
                WorkerAck::Boundaries(wire)
            }
            WorkerCommand::PollCache => match self.pool.poll(self.session.cache_mut()) {
                Ok(_) => WorkerAck::Ok,
                Err(err) => WorkerAck::Fatal(map_pool_err(err).into()),
            },
            WorkerCommand::ResetCache { new_epoch } => match crate::cache_ops::reset_prefix_cache(
                &mut self.pool,
                self.session.cache_mut(),
                new_epoch,
            ) {
                Ok(evicted) => WorkerAck::Count(evicted),
                Err(err) => WorkerAck::Fatal(err.into()),
            },
            WorkerCommand::EvictCold {
                target_pages,
                target_slots,
            } => self.cmd_evict_cold(target_pages, target_slots),
            WorkerCommand::LeaseCold {
                lease_id,
                capacity_tokens,
            } => self.cmd_lease_cold(lease_id, capacity_tokens),
            WorkerCommand::HydratePrefix {
                lease_id,
                prompt_tokens,
                media_spans,
                max_hydrate_tokens,
                capacity_tokens,
            } => self.cmd_hydrate_prefix(
                lease_id,
                &prompt_tokens,
                &media_spans,
                max_hydrate_tokens,
                capacity_tokens,
            ),
            WorkerCommand::SetMediaSpans {
                lease_id,
                media_spans,
            } => {
                if let Some(lease) = self.leases.get_mut(&lease_id) {
                    lease.set_media_spans(&media_spans);
                }
                WorkerAck::Ok
            }
            WorkerCommand::BeginSpeculativeStep { lease_id } => {
                self.cmd_begin_speculative_step(lease_id)
            }
            WorkerCommand::CommitSpeculativeStep { lease_id } => {
                self.cmd_commit_speculative_step(lease_id)
            }
            WorkerCommand::RollbackSpeculativeStep { lease_id } => {
                self.cmd_rollback_speculative_step(lease_id)
            }
            WorkerCommand::GrowLease {
                lease_id,
                new_capacity_tokens,
            } => self.cmd_grow_lease(lease_id, new_capacity_tokens),
            WorkerCommand::RollbackGrow {
                lease_id,
                target_capacity_pages,
            } => self.cmd_rollback_grow(lease_id, target_capacity_pages),
            WorkerCommand::ForkLease {
                src_lease_id,
                dst_lease_id,
                prefix_tokens,
                new_capacity_tokens,
            } => self.cmd_fork_lease(
                src_lease_id,
                dst_lease_id,
                prefix_tokens,
                new_capacity_tokens,
            ),
            WorkerCommand::SealFullPages { lease_id } => self.cmd_seal_full_pages(lease_id),
            WorkerCommand::CheckpointLease {
                lease_id,
                token_len,
            } => self.cmd_checkpoint_lease(lease_id, token_len),
            WorkerCommand::AdvanceTokens { lease_id, tokens } => {
                let Some(lease) = self.leases.get_mut(&lease_id) else {
                    return WorkerAck::PoolErr(WirePoolError::Other(format!(
                        "worker[{}] missing lease_id {lease_id}",
                        self.rank
                    )));
                };
                match lease.advance_filled_tokens(&tokens) {
                    Ok(()) => WorkerAck::Ok,
                    Err(err) => WorkerAck::PoolErr(err.into()),
                }
            }
            WorkerCommand::ReleaseLease {
                lease_id,
                seal_before_release,
            } => self.cmd_release_lease(lease_id, seal_before_release),
            WorkerCommand::AbortLease { lease_id } => {
                self.leases.remove(&lease_id);
                let _ = self.pool.poll(self.session.cache_mut());
                WorkerAck::Ok
            }
            WorkerCommand::ExecuteStep {
                program_name,
                buffers,
                vars,
                seq_count,
                actual_seq_count,
                total_tokens,
                query_lens,
                tail_counts,
                read_sampled_tokens,
                read_draft_logits,
            } => self.cmd_execute_step(StepExecParams {
                program_name: &program_name,
                buffers: &buffers,
                vars: &vars,
                seq_count,
                actual_seq_count,
                total_tokens,
                query_lens: &query_lens,
                tail_counts: &tail_counts,
                read_sampled_tokens,
                read_draft_logits,
            }),
            WorkerCommand::PdConnectPeer { peer_rank_addr } => self.cmd_pd_connect(peer_rank_addr),
            WorkerCommand::PdExportLease {
                lease_id,
                req_id,
                peer_node_id,
                timeout_ms,
            } => self.cmd_pd_export_lease(lease_id, req_id, peer_node_id, timeout_ms),
            WorkerCommand::PdImportHydrate {
                lease_id,
                manifest,
                prompt_tokens,
                media_spans,
                capacity_tokens,
                timeout_ms,
            } => self.cmd_pd_import_hydrate(
                lease_id,
                &manifest,
                &prompt_tokens,
                &media_spans,
                capacity_tokens,
                timeout_ms,
            ),
            WorkerCommand::PdRevokeExport { req_id, timeout_ms } => {
                self.cmd_pd_revoke_export(req_id, timeout_ms)
            }
            WorkerCommand::SampleMemoryStatus => {
                WorkerAck::MemoryStatus(self.sample_memory_status())
            }
            WorkerCommand::BeginPrepareWeights { weights_dir } => {
                self.cmd_begin_prepare_weights(weights_dir)
            }
            WorkerCommand::BeginPrepareGraphSwap {
                graph,
                extra_artifact_roots,
            } => self.cmd_begin_prepare_graph_swap(graph, extra_artifact_roots),
            WorkerCommand::PollPrepare => self.cmd_poll_prepare(),
            WorkerCommand::AbortPrepared => {
                self.abort_prepare_job();
                WorkerAck::Ok
            }
            WorkerCommand::CommitPreparedWeights { new_epoch } => {
                self.cmd_commit_prepared_weights(new_epoch)
            }
            WorkerCommand::CommitPreparedGraphSwap => self.cmd_commit_prepared_graph_swap(),
            WorkerCommand::Shutdown => WorkerAck::Ok,
        }
    }

    fn abort_prepare_job(&mut self) {
        if let Some(WorkerPrepareJob::Running(jh)) = self.prepare_job.take() {
            let _ = jh.join();
        }
    }

    fn sample_memory_status(&self) -> WorkerMemorySnapshot {
        let (free, total) = self.engine.context().memory_info().unwrap_or((0, 0));
        WorkerMemorySnapshot {
            vram_used_bytes: total.saturating_sub(free),
            vram_total_bytes: total,
            rss_bytes: sample_process_rss_bytes(),
            dram_cached_blocks: self
                .pool
                .cached_tier_blocks(self.session.cache(), TierKind::Dram),
            nvme_cached_blocks: self
                .pool
                .cached_tier_blocks(self.session.cache(), TierKind::Nvme),
            weight_epoch: self.pool.weight_epoch(),
            graph_generation: self.engine.active_graph_generation(),
        }
    }

    fn cmd_begin_prepare_weights(&mut self, weights_dir: PathBuf) -> WorkerAck {
        self.abort_prepare_job();
        let spec = veriengine_cuda::engine_weight_refresh_spec(&self.engine);
        let handle = thread::spawn(move || {
            prepare_weight_refresh_from_dir(&weights_dir, &spec).map(PreparedWorkerPayload::Weights)
        });
        self.prepare_job = Some(WorkerPrepareJob::Running(handle));
        WorkerAck::Ok
    }

    fn cmd_begin_prepare_graph_swap(
        &mut self,
        graph: StepGraph,
        extra_artifact_roots: Vec<PathBuf>,
    ) -> WorkerAck {
        self.abort_prepare_job();
        let active_graph = self.engine.active_graph().clone();
        let sm = self.engine.context().compute_capability();
        let mut roots = extra_artifact_roots;
        roots.extend(self.base_artifact_roots.clone());
        let serving = self.serving_bindings.clone();
        let is_logits = self.is_logits_rank;
        let require_token_ids = self.require_token_ids;
        let max_ctx = self.max_context_tokens;
        let old_sampled = self.hot.sampled.is_some();
        let old_spec = self.max_speculative_tokens;
        let old_logits_dtype = self.logits_dtype;
        let rank = self.rank;

        let handle = thread::spawn(move || {
            let verified = verify(graph).map_err(|errs| {
                Diagnostic::verify(
                    format!("worker[{rank}].swap_graph"),
                    "0 static verification errors",
                    format!("{} errors", errs.len()),
                    errs.to_string(),
                )
            })?;
            let _ = GraphRoleBindings::project_for_stage(
                &verified,
                &serving,
                max_ctx,
                None,
                StageRoleRequirements {
                    require_token_ids,
                    require_output_logits: is_logits,
                },
            )
            .map_err(|errs| {
                Diagnostic::verify(
                    format!("worker[{rank}].swap_graph.roles"),
                    "valid stage role projection",
                    format!("{} errors", errs.len()),
                    errs.to_string(),
                )
            })?;
            if is_logits && let Some(dtype) = old_logits_dtype {
                let _ = validate_swap_capabilities(
                    &serving,
                    dtype,
                    old_sampled,
                    old_spec,
                    max_ctx,
                    &verified,
                )?;
            }
            let prepared =
                prepare_graph_swap_off_thread(&active_graph, sm, verified.clone(), roots)?;
            Ok(PreparedWorkerPayload::GraphSwap {
                prepared: Box::new(prepared),
                verified: Box::new(verified),
            })
        });
        self.prepare_job = Some(WorkerPrepareJob::Running(handle));
        WorkerAck::Ok
    }

    fn cmd_poll_prepare(&mut self) -> WorkerAck {
        match self.prepare_job.take() {
            None => WorkerAck::PrepareErr(
                Diagnostic::caller_api(
                    format!("worker[{}].PollPrepare", self.rank),
                    "active prepare job",
                    "none",
                    "no prepare job is active on worker",
                )
                .into(),
            ),
            Some(WorkerPrepareJob::Ready(payload)) => {
                self.prepare_job = Some(WorkerPrepareJob::Ready(payload));
                WorkerAck::PrepareReady
            }
            Some(WorkerPrepareJob::Running(jh)) => {
                if !jh.is_finished() {
                    self.prepare_job = Some(WorkerPrepareJob::Running(jh));
                    return WorkerAck::PreparePending;
                }
                match jh.join() {
                    Ok(Ok(payload)) => {
                        self.prepare_job = Some(WorkerPrepareJob::Ready(payload));
                        WorkerAck::PrepareReady
                    }
                    Ok(Err(diag)) => WorkerAck::PrepareErr(diag.into()),
                    Err(_) => WorkerAck::PrepareErr(
                        Diagnostic::cuda_driver(
                            format!("worker[{}].PollPrepare", self.rank),
                            "completed CPU prepare thread",
                            "thread panicked",
                            "worker prepare thread terminated unexpectedly",
                        )
                        .into(),
                    ),
                }
            }
        }
    }

    fn cmd_commit_prepared_weights(&mut self, new_epoch: u64) -> WorkerAck {
        let Some(WorkerPrepareJob::Ready(PreparedWorkerPayload::Weights(prepared))) =
            self.prepare_job.take()
        else {
            return WorkerAck::PrepareErr(
                Diagnostic::caller_api(
                    format!("worker[{}].CommitPreparedWeights", self.rank),
                    "ready PreparedWeightRefresh",
                    "missing or wrong prepared payload",
                    "CommitPreparedWeights called before PrepareReady",
                )
                .into(),
            );
        };
        if let Err(err) =
            veriengine_cuda::engine_commit_prepared_weights(&mut self.engine, &prepared)
        {
            return WorkerAck::PrepareErr(err.into());
        }
        if let Err(err) = self
            .pool
            .set_weight_epoch(self.session.cache_mut(), new_epoch)
        {
            return WorkerAck::Fatal(map_pool_err(err).into());
        }
        WorkerAck::AdminCommitted(self.sample_memory_status())
    }

    fn cmd_commit_prepared_graph_swap(&mut self) -> WorkerAck {
        let Some(WorkerPrepareJob::Ready(PreparedWorkerPayload::GraphSwap { prepared, verified })) =
            self.prepare_job.take()
        else {
            return WorkerAck::PrepareErr(
                Diagnostic::caller_api(
                    format!("worker[{}].CommitPreparedGraphSwap", self.rank),
                    "ready PreparedGraphSwap",
                    "missing or wrong prepared payload",
                    "CommitPreparedGraphSwap called before PrepareReady",
                )
                .into(),
            );
        };
        let projected = match GraphRoleBindings::project_for_stage(
            &verified,
            &self.serving_bindings,
            self.max_context_tokens,
            None,
            StageRoleRequirements {
                require_token_ids: self.require_token_ids,
                require_output_logits: self.is_logits_rank,
            },
        ) {
            Ok(p) => p,
            Err(errs) => {
                return WorkerAck::PrepareErr(
                    Diagnostic::verify(
                        format!("worker[{}].CommitPreparedGraphSwap", self.rank),
                        "valid stage role projection",
                        format!("{} errors", errs.len()),
                        errs.to_string(),
                    )
                    .into(),
                );
            }
        };
        if let Err(err) =
            veriengine_cuda::engine_commit_prepared_graph_swap(&mut self.engine, *prepared)
        {
            return WorkerAck::PrepareErr(err.into());
        }
        match build_worker_hot_handles(
            &self.engine,
            &projected,
            &self.serving_bindings,
            self.is_logits_rank,
        ) {
            Ok(hot) => {
                self.hot = hot;
                WorkerAck::AdminCommitted(self.sample_memory_status())
            }
            Err(err) => WorkerAck::Fatal(err.into()),
        }
    }

    fn lease_meta(lease_id: u64, lease: &Lease) -> WorkerLeaseMeta {
        WorkerLeaseMeta {
            lease_id,
            page_table: lease.page_table().to_vec(),
            slot_id: lease.slot_id(),
            filled_len: lease.filled_len(),
            shared_pages: lease.shared_pages(),
            capacity_pages: lease.capacity_pages(),
            tokens_per_page: lease.tokens_per_page(),
            unpaged: lease.is_unpaged(),
        }
    }

    fn cmd_pool_stats(&self, active_ids: &[u64]) -> WorkerAck {
        let stats = self.pool.stats(self.session.cache());
        let occupied = stats.total_pages.saturating_sub(stats.free_pages);
        let mut unique_active = BTreeSet::new();
        for id in active_ids {
            if let Some(l) = self.leases.get(id) {
                unique_active.extend(l.page_table().iter().copied());
            }
        }
        if let Some(ref pad) = self.pad_lease {
            unique_active.extend(pad.page_table().iter().copied());
        }
        let cached_pages = occupied.saturating_sub(unique_active.len());
        let pad_pages = self.pad_lease.as_ref().map_or(0, |p| p.page_table().len());
        let pad_slots = self
            .pad_lease
            .as_ref()
            .and_then(Lease::slot_id)
            .map_or(0, |_| 1);
        WorkerAck::PoolStats(WorkerPoolStats {
            total_pages: stats.total_pages.saturating_sub(pad_pages),
            free_pages: stats.free_pages,
            cached_pages,
            total_slots: stats.usable_slots.saturating_sub(pad_slots),
            free_slots: stats.free_slots,
            quarantined_slots: stats.quarantined_slots,
        })
    }

    fn cmd_evict_cold(&mut self, target_pages: usize, target_slots: usize) -> WorkerAck {
        let before = self.pool.stats(self.session.cache());
        let pad_pages = self.pad_lease.as_ref().map_or(0, |p| p.page_table().len());
        let pad_slots = self
            .pad_lease
            .as_ref()
            .and_then(Lease::slot_id)
            .map_or(0, |_| 1);
        let max_free_pages = before.total_pages.saturating_sub(pad_pages);
        let max_free_slots = before.usable_slots.saturating_sub(pad_slots);
        let desired_pages = if target_pages > 0 {
            before
                .free_pages
                .saturating_add(target_pages)
                .min(max_free_pages)
        } else {
            0
        };
        let desired_slots = if target_slots > 0 {
            before
                .free_slots
                .saturating_add(target_slots)
                .min(max_free_slots)
        } else {
            0
        };
        if let Err(err) = prepare_gpu_capacity(&mut self.session, desired_pages, desired_slots) {
            return WorkerAck::Fatal(err.into());
        }
        if let Err(err) = self.pool.poll(self.session.cache_mut()) {
            return WorkerAck::Fatal(map_pool_err(err).into());
        }
        let after = self.pool.stats(self.session.cache());
        let freed = after
            .free_pages
            .saturating_sub(before.free_pages)
            .saturating_add(after.free_slots.saturating_sub(before.free_slots));
        WorkerAck::Count(freed)
    }

    fn cmd_lease_cold(&mut self, lease_id: u64, capacity_tokens: usize) -> WorkerAck {
        let (mut lease, plan) = match self.pool.lease(self.session.cache_mut(), capacity_tokens) {
            Ok(pair) => pair,
            Err(err) => return WorkerAck::PoolErr(err.into()),
        };
        lease.set_in_flight_stream(Some(self.compute_stream));
        if let Err(err) = self
            .session
            .apply_copy_plan_async(&plan, self.engine.compute_stream_ref())
        {
            return WorkerAck::PoolErr(WirePoolError::Other(err.to_string()));
        }
        let meta = Self::lease_meta(lease_id, &lease);
        self.leases.insert(lease_id, lease);
        WorkerAck::Lease {
            meta,
            hydrated_tokens: 0,
        }
    }

    fn cmd_hydrate_prefix(
        &mut self,
        lease_id: u64,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        max_hydrate_tokens: usize,
        capacity_tokens: usize,
    ) -> WorkerAck {
        if let Err(err) = ensure_nvme_staging_slot(&mut self.session, PAGED_ARENA) {
            return WorkerAck::PoolErr(WirePoolError::Other(err.to_string()));
        }
        if self.pool.config().has_per_seq()
            && let Err(err) = ensure_nvme_staging_slot(&mut self.session, PER_SEQ_ARENA)
        {
            return WorkerAck::PoolErr(WirePoolError::Other(err.to_string()));
        }
        let hyd = match self.pool.hydrate_from_cache_with_media(
            self.session.cache_mut(),
            None,
            (prompt_tokens, media_spans),
            max_hydrate_tokens,
            capacity_tokens,
            Some(self.compute_stream),
        ) {
            Ok(h) => h,
            Err(err) => return WorkerAck::PoolErr(err.into()),
        };
        let mut lease = hyd.lease;
        lease.set_in_flight_stream(Some(self.compute_stream));
        if let Err(err) = apply_and_fence_copy_plan(
            &mut self.session,
            self.compute_stream,
            self.engine.compute_stream_ref(),
            &hyd.copy_plan,
        ) {
            return WorkerAck::PoolErr(WirePoolError::Other(err.to_string()));
        }
        let meta = Self::lease_meta(lease_id, &lease);
        self.leases.insert(lease_id, lease);
        WorkerAck::Lease {
            meta,
            hydrated_tokens: hyd.hydrated_tokens,
        }
    }

    fn cmd_begin_speculative_step(&mut self, lease_id: u64) -> WorkerAck {
        let Some(lease) = self.leases.get_mut(&lease_id) else {
            return WorkerAck::PoolErr(WirePoolError::Other(format!(
                "worker[{}] missing lease {lease_id}",
                self.rank
            )));
        };
        let plan = match self.pool.begin_speculative_step(
            self.session.cache_mut(),
            lease,
            Some(self.compute_stream),
        ) {
            Ok(p) => p,
            Err(err) => return WorkerAck::PoolErr(err.into()),
        };
        if !plan.is_empty()
            && let Err(err) = apply_and_fence_copy_plan(
                &mut self.session,
                self.compute_stream,
                self.engine.compute_stream_ref(),
                &plan,
            )
        {
            let _ = self.pool.commit_speculative_step(
                self.session.cache_mut(),
                lease,
                Some(self.compute_stream),
            );
            return WorkerAck::PoolErr(WirePoolError::Other(err.to_string()));
        }
        WorkerAck::Ok
    }

    fn cmd_commit_speculative_step(&mut self, lease_id: u64) -> WorkerAck {
        let Some(lease) = self.leases.get_mut(&lease_id) else {
            return WorkerAck::Ok;
        };
        if let Err(err) = self.pool.commit_speculative_step(
            self.session.cache_mut(),
            lease,
            Some(self.compute_stream),
        ) {
            return WorkerAck::Fatal(map_pool_err(err).into());
        }
        let _ = self.pool.poll(self.session.cache_mut());
        WorkerAck::Ok
    }

    fn cmd_rollback_speculative_step(&mut self, lease_id: u64) -> WorkerAck {
        let Some(lease) = self.leases.get_mut(&lease_id) else {
            return WorkerAck::Fatal(
                Diagnostic::caller_api(
                    "worker.rollback_speculative_step",
                    "existing lease_id",
                    lease_id.to_string(),
                    "unknown lease_id for rollback_speculative_step",
                )
                .into(),
            );
        };
        if let Err(err) = self.pool.rollback_speculative_step(
            self.session.cache_mut(),
            lease,
            Some(self.compute_stream),
        ) {
            return WorkerAck::Fatal(map_pool_err(err).into());
        }
        let _ = self.pool.poll(self.session.cache_mut());
        WorkerAck::Lease {
            meta: Self::lease_meta(lease_id, lease),
            hydrated_tokens: 0,
        }
    }

    fn cmd_grow_lease(&mut self, lease_id: u64, new_capacity_tokens: usize) -> WorkerAck {
        let Some(lease) = self.leases.get_mut(&lease_id) else {
            return WorkerAck::PoolErr(WirePoolError::Other(format!(
                "worker[{}] missing lease {lease_id}",
                self.rank
            )));
        };
        if let Err(err) =
            self.pool
                .ensure_capacity(self.session.cache_mut(), lease, new_capacity_tokens)
        {
            return WorkerAck::PoolErr(err.into());
        }
        let meta = Self::lease_meta(lease_id, lease);
        WorkerAck::Lease {
            meta,
            hydrated_tokens: 0,
        }
    }

    fn cmd_rollback_grow(&mut self, lease_id: u64, target_capacity_pages: usize) -> WorkerAck {
        let Some(lease) = self.leases.get_mut(&lease_id) else {
            return WorkerAck::Ok;
        };
        match self
            .pool
            .shrink_reserved_to(self.session.cache_mut(), lease, target_capacity_pages)
        {
            Ok(()) => WorkerAck::Lease {
                meta: Self::lease_meta(lease_id, lease),
                hydrated_tokens: 0,
            },
            Err(err) => WorkerAck::PoolErr(err.into()),
        }
    }

    fn cmd_fork_lease(
        &mut self,
        src_id: u64,
        dst_id: u64,
        prefix_tokens: usize,
        new_capacity_tokens: usize,
    ) -> WorkerAck {
        let Some(src) = self.leases.get_mut(&src_id) else {
            return WorkerAck::PoolErr(WirePoolError::Other(format!(
                "worker[{}] missing src lease {src_id}",
                self.rank
            )));
        };
        let (mut child, plan) = match self.pool.fork(
            self.session.cache_mut(),
            src,
            prefix_tokens,
            new_capacity_tokens,
            Some(self.compute_stream),
        ) {
            Ok(pair) => pair,
            Err(err) => return WorkerAck::PoolErr(err.into()),
        };
        let src_meta = Self::lease_meta(src_id, src);
        child.set_in_flight_stream(Some(self.compute_stream));
        if let Err(err) = apply_and_fence_copy_plan(
            &mut self.session,
            self.compute_stream,
            self.engine.compute_stream_ref(),
            &plan,
        ) {
            return WorkerAck::Fatal(err.into());
        }
        let dst_meta = Self::lease_meta(dst_id, &child);
        self.leases.insert(dst_id, child);
        WorkerAck::Forked {
            src_meta,
            dst_meta,
            hydrated_tokens: prefix_tokens,
        }
    }

    fn cmd_seal_full_pages(&mut self, lease_id: u64) -> WorkerAck {
        let Some(lease) = self.leases.get_mut(&lease_id) else {
            return WorkerAck::Fatal(
                Diagnostic::caller_api(
                    "worker.seal_full_pages",
                    "existing lease_id",
                    lease_id.to_string(),
                    "unknown lease_id",
                )
                .into(),
            );
        };
        match self
            .pool
            .seal_full_pages(self.session.cache_mut(), lease, Some(self.compute_stream))
        {
            Ok(count) => WorkerAck::Sealed {
                count,
                meta: Self::lease_meta(lease_id, lease),
            },
            Err(err) => WorkerAck::Fatal(map_pool_err(err).into()),
        }
    }

    fn cmd_checkpoint_lease(&mut self, lease_id: u64, token_len: usize) -> WorkerAck {
        let Some(lease) = self.leases.get_mut(&lease_id) else {
            return WorkerAck::PoolErr(WirePoolError::Other(format!(
                "worker[{}] missing lease {lease_id}",
                self.rank
            )));
        };
        if token_len != lease.filled_len() {
            return WorkerAck::PoolErr(WirePoolError::Other(format!(
                "checkpoint token_len ({token_len}) != filled_len ({})",
                lease.filled_len()
            )));
        }
        let (ckpt, ckpt_plan) =
            match self
                .pool
                .checkpoint(self.session.cache_mut(), lease, Some(self.compute_stream))
            {
                Ok(pair) => pair,
                Err(err) => return WorkerAck::PoolErr(err.into()),
            };
        let meta = Self::lease_meta(lease_id, lease);
        if let Err(err) = self
            .session
            .apply_copy_plan_async(&ckpt_plan, self.engine.compute_stream_ref())
        {
            return WorkerAck::Fatal(err.into());
        }
        match self.session.record_compute_sync(self.compute_stream) {
            Ok(sync) => {
                ckpt.record_read(self.session.cache_mut(), sync);
                if let Err(err) = self.session.record_copy_plan_reads(&ckpt_plan, sync) {
                    return WorkerAck::Fatal(err.into());
                }
            }
            Err(err) => return WorkerAck::Fatal(err.into()),
        }
        let ack = WorkerAck::Checkpoint {
            meta,
            token_len: ckpt.token_len(),
            full_pages: ckpt.full_pages(),
            total_pages: ckpt.total_pages(),
            is_published: ckpt.is_published(),
            has_slot: ckpt.has_slot(),
        };
        drop(ckpt);
        let _ = self.pool.poll(self.session.cache_mut());
        ack
    }

    fn cmd_release_lease(&mut self, lease_id: u64, seal_before_release: bool) -> WorkerAck {
        let Some(mut lease) = self.leases.remove(&lease_id) else {
            return WorkerAck::Ok;
        };
        if seal_before_release
            && let Err(err) = self.pool.seal_full_pages(
                self.session.cache_mut(),
                &mut lease,
                Some(self.compute_stream),
            )
        {
            return WorkerAck::Fatal(map_pool_err(err).into());
        }
        match self.session.record_compute_sync(self.compute_stream) {
            Ok(sync) => lease.record_read(self.session.cache_mut(), sync),
            Err(err) => return WorkerAck::Fatal(err.into()),
        }
        drop(lease);
        if let Err(err) = self.pool.poll(self.session.cache_mut()) {
            return WorkerAck::Fatal(map_pool_err(err).into());
        }
        WorkerAck::Ok
    }

    fn cmd_execute_step(&mut self, p: StepExecParams<'_>) -> WorkerAck {
        let program_name = p.program_name;
        let buffers = p.buffers;
        let vars = p.vars;
        let seq_count = p.seq_count;
        let actual_seq_count = p.actual_seq_count;
        let total_tokens = p.total_tokens;
        let query_lens = p.query_lens;
        let tail_counts = p.tail_counts;
        let read_sampled_tokens = p.read_sampled_tokens;
        let read_draft_logits = p.read_draft_logits;
        let t0 = Instant::now();
        for (buf_name, payload) in buffers {
            if let Some(&handle) = self.hot.inputs.get(buf_name)
                && let Err(err) = self.engine.stage_input_handle(handle, payload)
            {
                return WorkerAck::Fatal(err.into());
            }
        }
        let Some(&prog) = self.hot.programs.get(program_name) else {
            return WorkerAck::Fatal(
                Diagnostic::verify(
                    format!("worker[{}].programs.{program_name}", self.rank),
                    "declared Step program",
                    "missing",
                    "dispatched program not found on worker rank",
                )
                .into(),
            );
        };
        let (kv_pages, per_seq_slots) = crate::gpu_memory::live_state_pool_capacity(&self.engine);
        crate::gpu_memory::pack_vars_with_runtime_capacities(
            vars,
            &self.hot.vars,
            kv_pages,
            per_seq_slots,
            &mut self.hot.staged_vars,
        );
        let pending = match self.engine.enqueue_handles(prog, &self.hot.staged_vars) {
            Ok(p) => p,
            Err(err) => return WorkerAck::Fatal(err.into()),
        };
        if let Err(err) = self.engine.synchronize(pending) {
            return WorkerAck::Fatal(err.into());
        }
        let step_us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);

        if !self.is_logits_rank {
            return WorkerAck::StepDone {
                step_us,
                logits_f32: None,
                sampled_tokens: None,
                draft_tokens_out: None,
                draft_logits_out: None,
            };
        }

        let draft_layout = self
            .hot
            .draft_tokens
            .as_ref()
            .and_then(|b| b.programs.get(program_name).copied());
        let shape = OutputBatchShape {
            seq_count,
            actual_seq_count,
            total_tokens,
            query_lens,
        };
        let has_spec_drafts = tail_counts.iter().any(|&c| c > 1);

        if read_sampled_tokens
            && let Some((ref name, handle, ref decl, ref progs)) = self.hot.sampled
            && let Some(&s_layout) = progs.get(program_name)
            && (s_layout == SampledTokensLayout::PerToken || !has_spec_drafts)
        {
            let active_bytes = match eval_worker_buf_bytes(
                decl,
                &self.hot.var_names,
                vars,
                &mut self.hot.var_vals_buf,
            ) {
                Ok(b) => b,
                Err(diag) => return WorkerAck::Fatal(diag.into()),
            };
            self.hot.sampled_raw.resize(active_bytes, 0);
            if let Err(err) = self
                .engine
                .read_output_handle(handle, &mut self.hot.sampled_raw)
            {
                return WorkerAck::Fatal(err.into());
            }
            let toks = match extract_tail_sampled_tokens_u32(
                name,
                s_layout,
                &self.hot.sampled_raw,
                shape,
                tail_counts,
            ) {
                Ok(v) => v,
                Err(diag) => return WorkerAck::Fatal(diag.into()),
            };
            let drafts = match self.read_worker_draft_outputs(
                program_name,
                draft_layout,
                vars,
                shape,
                tail_counts,
                false,
            ) {
                Ok(out) => out,
                Err(diag) => return WorkerAck::Fatal(diag.into()),
            };
            return WorkerAck::StepDone {
                step_us,
                logits_f32: None,
                sampled_tokens: Some(toks),
                draft_tokens_out: drafts.tokens,
                draft_logits_out: None,
            };
        }

        let Some((logits_handle, ref logits_decl)) = self.hot.logits else {
            return WorkerAck::Fatal(
                Diagnostic::verify(
                    format!("worker[{}].OutputRole::Logits", self.rank),
                    "bound logits buffer on logits_rank",
                    "missing",
                    "logits_rank worker has no OutputRole::Logits buffer",
                )
                .into(),
            );
        };
        let active_bytes = match eval_worker_buf_bytes(
            logits_decl,
            &self.hot.var_names,
            vars,
            &mut self.hot.var_vals_buf,
        ) {
            Ok(b) => b,
            Err(diag) => return WorkerAck::Fatal(diag.into()),
        };
        self.hot.logits_raw.resize(active_bytes, 0);
        if let Err(err) = self
            .engine
            .read_output_handle(logits_handle, &mut self.hot.logits_raw)
        {
            return WorkerAck::Fatal(err.into());
        }
        if let Err(diag) = bytes_to_f32_into(
            &self.hot.logits_raw,
            logits_decl.dtype,
            &mut self.hot.logits_f32,
        ) {
            return WorkerAck::Fatal(diag.into());
        }
        let rows = match extract_tail_logits_rows(
            &self.hot.logits_f32,
            self.vocab_size,
            shape,
            tail_counts,
        ) {
            Ok(r) => r,
            Err(diag) => return WorkerAck::Fatal(diag.into()),
        };

        let drafts = match self.read_worker_draft_outputs(
            program_name,
            draft_layout,
            vars,
            shape,
            tail_counts,
            read_draft_logits,
        ) {
            Ok(out) => out,
            Err(diag) => return WorkerAck::Fatal(diag.into()),
        };

        WorkerAck::StepDone {
            step_us,
            logits_f32: Some(rows),
            sampled_tokens: None,
            draft_tokens_out: drafts.tokens,
            draft_logits_out: drafts.logits,
        }
    }

    fn read_worker_draft_outputs(
        &mut self,
        program_name: &str,
        draft_layout: Option<veriengine_contract::DraftLayout>,
        vars: &BTreeMap<String, u64>,
        shape: OutputBatchShape<'_>,
        tail_counts: &[usize],
        read_draft_logits: bool,
    ) -> Result<WorkerDraftOutputs, Diagnostic> {
        let mut tokens = None;
        if let Some(layout) = draft_layout
            && let Some(ref binding) = self.hot.draft_tokens
        {
            let dt_bytes = eval_worker_buf_bytes(
                &binding.decl,
                &self.hot.var_names,
                vars,
                &mut self.hot.var_vals_buf,
            )?;
            self.hot.draft_tokens_raw.resize(dt_bytes, 0);
            self.engine
                .read_output_handle(binding.handle, &mut self.hot.draft_tokens_raw)?;
            let flat = extract_draft_tokens_u32(
                &binding.buf_name,
                layout,
                &self.hot.draft_tokens_raw,
                shape,
                tail_counts,
            )?;
            tokens = Some((layout, flat));
        }

        let mut logits = None;
        if read_draft_logits
            && tokens.is_some()
            && let Some(ref binding) = self.hot.draft_logits
            && let Some(&(dl_layout, dl_vocab)) = binding.programs.get(program_name)
        {
            let dl_bytes = eval_worker_buf_bytes(
                &binding.decl,
                &self.hot.var_names,
                vars,
                &mut self.hot.var_vals_buf,
            )?;
            self.hot.draft_logits_raw.resize(dl_bytes, 0);
            self.engine
                .read_output_handle(binding.handle, &mut self.hot.draft_logits_raw)?;
            bytes_to_f32_into(
                &self.hot.draft_logits_raw,
                binding.decl.dtype,
                &mut self.hot.draft_logits_f32,
            )?;
            let flat = extract_draft_logits_f32(
                &binding.buf_name,
                dl_layout,
                dl_vocab,
                &self.hot.draft_logits_f32,
                shape,
                tail_counts,
            )?;
            logits = Some((dl_layout, dl_vocab, flat));
        }

        Ok(WorkerDraftOutputs { tokens, logits })
    }

    fn cmd_pd_connect(&mut self, peer_rank_addr: std::net::SocketAddr) -> WorkerAck {
        let Some(ref mut pd) = self.pd_runtime else {
            return WorkerAck::Fatal(
                Diagnostic::caller_api(
                    "worker.pd_connect",
                    "RDMA P/D endpoint enabled on worker",
                    "disabled",
                    "cannot connect P/D peer when PdEndpointConfig was not configured",
                )
                .into(),
            );
        };
        match pd.connect_to_peer_rank(&mut self.session, peer_rank_addr) {
            Ok(peer_node_id) => WorkerAck::PdConnected { peer_node_id },
            Err(diag) => WorkerAck::Fatal(diag.into()),
        }
    }

    fn cmd_pd_export_lease(
        &mut self,
        lease_id: u64,
        req_id: u64,
        peer_node_id: u64,
        timeout_ms: u64,
    ) -> WorkerAck {
        let Some(ref mut pd) = self.pd_runtime else {
            return WorkerAck::Fatal(
                Diagnostic::caller_api(
                    "worker.pd_export",
                    "RDMA P/D endpoint enabled",
                    "disabled",
                    "cannot export P/D lease without PdEndpointConfig",
                )
                .into(),
            );
        };
        let Some(lease) = self.leases.get_mut(&lease_id) else {
            return WorkerAck::Fatal(
                Diagnostic::caller_api(
                    "worker.pd_export",
                    "existing lease_id",
                    lease_id.to_string(),
                    "missing lease for P/D export",
                )
                .into(),
            );
        };
        let (ckpt, ckpt_plan) =
            match self
                .pool
                .checkpoint(self.session.cache_mut(), lease, Some(self.compute_stream))
            {
                Ok(pair) => pair,
                Err(PoolError::Denied(Denied::Busy {
                    needed_pages,
                    needed_slots,
                    ..
                })) => {
                    let _ = prepare_gpu_capacity(&mut self.session, needed_pages, needed_slots);
                    let _ = self.pool.poll(self.session.cache_mut());
                    match self.pool.checkpoint(
                        self.session.cache_mut(),
                        lease,
                        Some(self.compute_stream),
                    ) {
                        Ok(pair) => pair,
                        Err(err) => return WorkerAck::Fatal(map_pool_err(err).into()),
                    }
                }
                Err(err) => return WorkerAck::Fatal(map_pool_err(err).into()),
            };
        if let Err(err) = self
            .session
            .apply_copy_plan_async(&ckpt_plan, self.engine.compute_stream_ref())
        {
            return WorkerAck::Fatal(err.into());
        }
        match self.session.record_compute_sync(self.compute_stream) {
            Ok(sync) => {
                ckpt.record_read(self.session.cache_mut(), sync);
                if let Err(err) = self.session.record_copy_plan_reads(&ckpt_plan, sync) {
                    return WorkerAck::Fatal(err.into());
                }
            }
            Err(err) => return WorkerAck::Fatal(err.into()),
        }
        match pd.export_checkpoint_sync(
            &self.pool,
            &mut self.session,
            RequestId(req_id),
            &ckpt,
            peer_node_id,
            Duration::from_millis(timeout_ms.max(1000)),
        ) {
            Ok(manifest) => WorkerAck::PdExported { manifest },
            Err(diag) => WorkerAck::Fatal(diag.into()),
        }
    }

    fn cmd_pd_import_hydrate(
        &mut self,
        lease_id: u64,
        manifest: &veriengine_pool::PdRankManifest,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        capacity_tokens: usize,
        timeout_ms: u64,
    ) -> WorkerAck {
        let Some(ref mut pd) = self.pd_runtime else {
            return WorkerAck::Fatal(
                Diagnostic::caller_api(
                    "worker.pd_import",
                    "RDMA P/D endpoint enabled",
                    "disabled",
                    "cannot import P/D manifest without PdEndpointConfig",
                )
                .into(),
            );
        };
        let hyd = match pd.import_manifest_sync(
            &self.pool,
            &mut self.session,
            PdImportSyncParams {
                manifest,
                prompt_tokens,
                media_spans,
                capacity_tokens,
                stream: Some(self.compute_stream),
                timeout: Duration::from_millis(timeout_ms.max(1000)),
            },
        ) {
            Ok(h) => h,
            Err(diag) => return WorkerAck::PoolErr(WirePoolError::Other(diag.to_string())),
        };
        let mut lease = hyd.lease;
        lease.set_in_flight_stream(Some(self.compute_stream));
        if let Err(err) = apply_and_fence_copy_plan(
            &mut self.session,
            self.compute_stream,
            self.engine.compute_stream_ref(),
            &hyd.copy_plan,
        ) {
            return WorkerAck::PoolErr(WirePoolError::Other(err.to_string()));
        }
        let meta = Self::lease_meta(lease_id, &lease);
        self.leases.insert(lease_id, lease);
        WorkerAck::Lease {
            meta,
            hydrated_tokens: hyd.hydrated_tokens,
        }
    }

    fn cmd_pd_revoke_export(&mut self, req_id: u64, timeout_ms: u64) -> WorkerAck {
        let Some(ref mut pd) = self.pd_runtime else {
            return WorkerAck::Ok;
        };
        match pd.revoke_export_sync(
            &self.pool,
            &mut self.session,
            RequestId(req_id),
            Duration::from_millis(timeout_ms.max(1000)),
        ) {
            Ok(()) => WorkerAck::Ok,
            Err(diag) => WorkerAck::Fatal(diag.into()),
        }
    }
}

fn connect_graph_bootstraps(
    graph: &veriengine_step::StepGraphIr,
    ranks: &veriengine_weights::RankAssignment,
    socket_dir: &Path,
    timeout: Duration,
) -> Result<BTreeMap<String, UnixGroupBootstrap>, Diagnostic> {
    let mut active_groups = BTreeSet::new();
    for buf in &graph.buffers {
        match buf.kind {
            BufferKind::Peer { group, .. } | BufferKind::Multicast { group, .. } => {
                active_groups.insert(group);
            }
            _ => {}
        }
    }
    for op in &graph.ops {
        for launch in &op.launches {
            match launch.action {
                LaunchAction::Collective { group, .. }
                | LaunchAction::Send { group, .. }
                | LaunchAction::Recv { group, .. } => {
                    active_groups.insert(group);
                }
                _ => {}
            }
        }
    }

    let mut out = BTreeMap::new();
    for gid in active_groups {
        let Some(g_decl) = graph.group(gid) else {
            continue;
        };
        let (local_rank, world_size) = ranks.resolve(&g_decl.name)?;
        if world_size <= 1 {
            continue;
        }
        let sub = ranks.subgroup_id(&g_decl.name);
        let socket_group_name = if sub == 0 {
            g_decl.name.clone()
        } else {
            format!("{}__sub{sub}", g_decl.name)
        };
        let boot = UnixGroupBootstrap::bind_or_connect(
            socket_dir,
            &socket_group_name,
            local_rank,
            world_size,
            timeout,
        )?;
        out.insert(g_decl.name.clone(), boot);
    }
    Ok(out)
}

fn build_worker_hot_handles(
    engine: &Engine,
    projected: &GraphRoleBindings,
    serving: &ServingBindings,
    is_logits_rank: bool,
) -> Result<WorkerHotHandles, Diagnostic> {
    let graph = graph_ir(engine.active_graph());
    let logits = if is_logits_rank {
        if let Some(name) = projected.outputs.get(&OutputRole::Logits) {
            let decl = graph
                .buf_id(name)
                .and_then(|id| graph.buf(id))
                .cloned()
                .ok_or_else(|| {
                    Diagnostic::verify(
                        format!("buffers.{name}"),
                        "declared logits buffer",
                        "missing",
                        "projected logits buffer absent from graph",
                    )
                })?;
            let handle = engine.buffer_handle(name)?;
            Some((handle, decl))
        } else {
            None
        }
    } else {
        None
    };

    let sampled = if is_logits_rank {
        discover_sampled_tokens_binding(graph, serving).and_then(|(name, decl, programs)| {
            let handle = engine.buffer_handle(&name).ok()?;
            Some((name, handle, decl, programs))
        })
    } else {
        None
    };

    let (draft_tokens, draft_logits) = if is_logits_rank {
        discover_draft_bindings(graph, serving, engine)?
    } else {
        (None, None)
    };

    let mut programs = BTreeMap::new();
    for prog in &graph.programs {
        if matches!(prog.kind, ProgramKind::Step { .. }) {
            programs.insert(prog.name.clone(), engine.program_handle(&prog.name)?);
        }
    }
    let mut inputs = BTreeMap::new();
    for decl in &graph.buffers {
        if matches!(decl.kind, BufferKind::Io(Access::In | Access::InOut)) {
            inputs.insert(decl.name.clone(), engine.buffer_handle(&decl.name)?);
        }
    }
    let mut vars = BTreeMap::new();
    let mut var_names = Vec::with_capacity(graph.vars.len());
    for v in &graph.vars {
        vars.insert(v.name.clone(), engine.var_handle(&v.name)?);
        var_names.push(v.name.clone());
    }

    Ok(WorkerHotHandles {
        logits,
        sampled,
        draft_tokens,
        draft_logits,
        programs,
        inputs,
        vars,
        var_vals_buf: Vec::with_capacity(var_names.len()),
        var_names,
        staged_vars: Vec::with_capacity(graph.vars.len()),
        logits_raw: Vec::new(),
        logits_f32: Vec::new(),
        sampled_raw: Vec::new(),
        draft_tokens_raw: Vec::new(),
        draft_logits_raw: Vec::new(),
        draft_logits_f32: Vec::new(),
    })
}

fn eval_worker_buf_bytes(
    decl: &BufferDecl,
    var_names: &[String],
    vars: &BTreeMap<String, u64>,
    scratch: &mut Vec<u64>,
) -> Result<usize, Diagnostic> {
    scratch.clear();
    scratch.reserve(var_names.len());
    for name in var_names {
        scratch.push(vars.get(name).copied().unwrap_or(0));
    }
    let bytes = decl.eval_bytes(scratch).map_err(|err| {
        Diagnostic::verify(
            format!("buffers.{}.shape", decl.name),
            "evaluatable active byte count",
            err.to_string(),
            err.to_string(),
        )
    })?;
    Ok(usize::try_from(bytes).unwrap_or(usize::MAX))
}
