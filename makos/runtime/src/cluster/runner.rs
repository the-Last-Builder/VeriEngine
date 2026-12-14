//! Pure-CPU parent cluster coordinator (`ClusterRunner`) owning zero CUDA handles, managing `W`
//! isolated 1-GPU worker OS processes with dedicated lifelines, `< 2.0s` whole-group fault
//! supervision, lockstep step execution, and offline/online batch runners.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::net::SocketAddr;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use makos_contract::{
    BackendPoolStats, DraftLayout, SamplingParams, StepBatch, StepInputs, log_softmax_top_k,
    sample_from_logits_with_params, state_specs_from_graph,
};
use makos_pool::{MediaSpan, NULL_SLOT_ID, PdRankManifest, PoolError, StateSpec};
use makos_step::{Diagnostic, StepGraph, VerifiedStepGraph, graph_ir, sha256_hex, verify};

use crate::ModelRuntimeBundle;
use crate::cluster::backend::ClusterLease;
use crate::cluster::protocol::{
    WORKER_CONTROL_SOCK_ENV, WORKER_LIFELINE_SOCK_ENV, WireDiagnostic, WireTier, WorkerAck,
    WorkerCommand, WorkerInitSpec, WorkerLeaseMeta, WorkerMemorySnapshot, WorkerReadyInfo,
    read_ack_frame, read_frame, write_command_frame, write_frame,
};
use crate::pd::{PdDiscoveryServer, PdEndpointConfig, query_peer_rank_addrs};
use crate::runner::{ShapeBucketingConfig, max_speculative_k_from_graph};
use crate::state_layout::StateRuntimeLayout;
use crate::topology::DistributedTopology;
use crate::vericache::RunTurnOutput;

static NEXT_CLUSTER_DIR_ID: AtomicU64 = AtomicU64::new(1);
const STARTUP_TIMEOUT_SECS: u64 = 60;
pub(crate) const ADMIN_COMMIT_TIMEOUT: Duration = Duration::from_secs(60);

pub(crate) struct WorkerConn {
    pub(crate) rank: u32,
    pub(crate) child: Child,
    pub(crate) ctrl: UnixStream,
    pub(crate) _lifeline: UnixStream,
    pub(crate) ready: WorkerReadyInfo,
    pub(crate) state_layout: StateRuntimeLayout,
    pub(crate) declared_inputs: BTreeSet<String>,
    pub(crate) declared_vars: BTreeSet<String>,
}

pub(crate) struct PlannedStepOut {
    pub(crate) step_us: u64,
    pub(crate) logits_f32: Option<Vec<f32>>,
    pub(crate) sampled_tokens: Option<Vec<u32>>,
    pub(crate) draft_tokens_out: Option<(DraftLayout, Vec<u32>)>,
    pub(crate) draft_logits_out: Option<(DraftLayout, usize, Vec<f32>)>,
}

pub(crate) struct PlannedStepRequest<'a> {
    pub(crate) rank_metas: &'a [Vec<&'a WorkerLeaseMeta>],
    pub(crate) chunks: &'a [(&'a [u32], usize)],
    pub(crate) media_spans: &'a [&'a [MediaSpan]],
    pub(crate) custom_inputs: &'a [&'a Arc<BTreeMap<String, Vec<u8>>>],
    pub(crate) tail_counts: &'a [usize],
    pub(crate) bucketing: &'a ShapeBucketingConfig,
    pub(crate) read_sampled_tokens: bool,
    pub(crate) read_draft_logits: bool,
}

struct PreparedRankStage {
    graph: StepGraph,
    weight_bindings: makos_weights::WeightBindings,
    serving_bindings: makos_contract::ServingBindings,
    state_layout: StateRuntimeLayout,
    declared_inputs: BTreeSet<String>,
    declared_vars: BTreeSet<String>,
}

struct WorkerInitContext<'a> {
    bundle: &'a ModelRuntimeBundle,
    topology: &'a DistributedTopology,
    opts: &'a ClusterSessionOpts,
    max_context_tokens: usize,
    pad_capacity_tokens: usize,
    socket_dir: &'a Path,
    startup_timeout: Duration,
}

fn build_worker_init_spec(
    ctx: &WorkerInitContext<'_>,
    r: usize,
    world_size: usize,
    stage: &PreparedRankStage,
) -> WorkerInitSpec {
    let pd_cfg = ctx.opts.pd_endpoint.as_ref();
    let rdma_dev = ctx.topology.rdma_devices()[r]
        .clone()
        .or_else(|| pd_cfg.and_then(|p| p.rdma_device.clone()));
    let rank_u32 = u32::try_from(r).unwrap_or(u32::MAX);
    WorkerInitSpec {
        rank: rank_u32,
        world_size: u32::try_from(world_size).unwrap_or(u32::MAX),
        device_ordinal: ctx.topology.devices()[r],
        is_logits_rank: rank_u32 == ctx.topology.logits_rank(),
        require_token_ids: ctx.topology.rank_stages().is_none() || r == 0,
        graph: stage.graph.clone(),
        weight_bindings: stage.weight_bindings.clone(),
        serving_bindings: stage.serving_bindings.clone(),
        ranks: ctx.topology.rank_assignments()[r].clone(),
        weights_path: ctx.bundle.weights_path.clone(),
        artifact_roots: ctx.bundle.artifact_roots.clone(),
        layout_tag: ctx.bundle.layout_tag.clone(),
        max_context_tokens: ctx.max_context_tokens,
        max_batch_tokens: ctx.bundle.max_batch_tokens,
        max_batch_seqs: ctx.bundle.max_batch_seqs,
        kv_pool_pages: ctx.bundle.kv_pool_pages,
        per_seq_slots: ctx.bundle.per_seq_slots,
        vocab_size: ctx.bundle.vocab_size,
        eager_mode: ctx.opts.eager_mode,
        batch_invariant: ctx.opts.batch_invariant,
        vericache_dram_frames: ctx.opts.vericache_dram_frames,
        vericache_per_seq_dram_frames: ctx.opts.vericache_per_seq_dram_frames,
        vericache_nvme_dir: ctx
            .opts
            .vericache_nvme_dir
            .as_ref()
            .map(|d| d.join(format!("rank-{r}"))),
        vericache_nvme_frames: ctx.opts.vericache_nvme_frames,
        vericache_per_seq_nvme_frames: ctx.opts.vericache_per_seq_nvme_frames,
        vericache_tenant_id: if ctx.opts.vericache_tenant_id.is_empty() {
            "default".to_owned()
        } else {
            ctx.opts.vericache_tenant_id.clone()
        },
        single_token_batch_buckets: ctx.opts.single_token_batch_buckets.clone(),
        pad_capacity_tokens: ctx.pad_capacity_tokens,
        bootstrap_socket_dir: ctx.socket_dir.to_path_buf(),
        bootstrap_timeout_ms: u64::try_from(ctx.startup_timeout.as_millis()).unwrap_or(u64::MAX),
        pd_node_id: pd_cfg.map(|p| p.node_id),
        pd_bind_ip: pd_cfg.map(|p| p.bind_addr.ip()),
        pd_rdma_device: rdma_dev,
        pd_rdma_port: pd_cfg.map_or(1, |p| p.rdma_port),
        pd_rdma_gid_index: pd_cfg.map_or(3, |p| p.rdma_gid_index),
    }
}

struct SharedStepInputs {
    tokens: Vec<u32>,
    positions: Vec<u32>,
    token_seq_indices: Vec<u32>,
    seq_lens: Vec<u32>,
    query_lens: Vec<u32>,
    seq_media_spans: Vec<Vec<MediaSpan>>,
    seq_custom_inputs: Vec<Arc<BTreeMap<String, Vec<u8>>>>,
    actual_seqs: usize,
    target_seqs: usize,
}

fn pack_rank_step_command(
    package: &dyn makos_contract::ModelPackage,
    staged_scratch: &mut StepInputs,
    w: &WorkerConn,
    metas_for_rank: &[&WorkerLeaseMeta],
    shared: &SharedStepInputs,
    req: &PlannedStepRequest<'_>,
) -> WorkerCommand {
    let mut page_tables = BTreeMap::new();
    if !w.state_layout.paged_states.is_empty() {
        let mut pt_refs: Vec<&[u32]> = Vec::with_capacity(shared.target_seqs);
        for meta in metas_for_rank {
            pt_refs.push(&meta.page_table);
        }
        pt_refs.extend(std::iter::repeat_n(
            w.ready.pad_page_table.as_slice(),
            shared.target_seqs.saturating_sub(shared.actual_seqs),
        ));
        let packed = makos_contract::pack_page_tables(&pt_refs, w.state_layout.max_pages_per_seq);
        for (name, _) in &w.state_layout.paged_states {
            page_tables.insert(name.clone(), packed.clone());
        }
    }
    let mut slot_ids = BTreeMap::new();
    if !w.state_layout.per_seq_states.is_empty() {
        let mut sids: Vec<u32> = Vec::with_capacity(shared.target_seqs);
        for meta in metas_for_rank {
            sids.push(meta.slot_id.unwrap_or(NULL_SLOT_ID));
        }
        sids.extend(std::iter::repeat_n(
            NULL_SLOT_ID,
            shared.target_seqs.saturating_sub(shared.actual_seqs),
        ));
        for name in &w.state_layout.per_seq_states {
            slot_ids.insert(name.clone(), sids.clone());
        }
    }

    let batch = StepBatch {
        tokens: shared.tokens.clone(),
        positions: shared.positions.clone(),
        token_seq_indices: shared.token_seq_indices.clone(),
        seq_lens: shared.seq_lens.clone(),
        query_lens: shared.query_lens.clone(),
        page_tables,
        slot_ids,
        seq_media_spans: shared.seq_media_spans.clone(),
        seq_custom_inputs: shared.seq_custom_inputs.clone(),
    };
    staged_scratch.clear();
    let dispatch = package.plan_step(&batch, staged_scratch);
    let buffers: BTreeMap<String, Vec<u8>> = staged_scratch
        .buffers
        .iter()
        .filter(|(k, _)| w.declared_inputs.contains(*k))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let vars: BTreeMap<String, u64> = staged_scratch
        .vars
        .iter()
        .filter(|(k, _)| w.declared_vars.contains(*k))
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    WorkerCommand::ExecuteStep {
        program_name: dispatch.program_name,
        buffers,
        vars,
        seq_count: shared.target_seqs,
        actual_seq_count: shared.actual_seqs,
        total_tokens: shared.tokens.len(),
        query_lens: shared.query_lens.clone(),
        tail_counts: req.tail_counts.to_vec(),
        read_sampled_tokens: req.read_sampled_tokens,
        read_draft_logits: req.read_draft_logits,
    }
}

/// Optional persistent cache and P/D settings forwarded to every 1-GPU worker process.
#[derive(Clone, Debug, Default)]
pub(crate) struct ClusterSessionOpts {
    pub(crate) eager_mode: bool,
    pub(crate) batch_invariant: bool,
    pub(crate) vericache_dram_frames: u32,
    pub(crate) vericache_per_seq_dram_frames: Option<u32>,
    pub(crate) vericache_nvme_dir: Option<PathBuf>,
    pub(crate) vericache_nvme_frames: u32,
    pub(crate) vericache_per_seq_nvme_frames: Option<u32>,
    pub(crate) vericache_tenant_id: String,
    pub(crate) single_token_batch_buckets: Vec<usize>,
    pub(crate) pd_endpoint: Option<PdEndpointConfig>,
}

/// Pure-CPU multi-GPU cluster runner owning `W` isolated 1-GPU worker OS processes and zero CUDA
/// handles, usable directly by offline CLI drivers (`logits`, `run`, `bench`) and beneath
/// `ClusterBackend` for online continuous-batching schedulers.
#[must_use]
pub struct ClusterRunner<'a> {
    pub(crate) bundle: &'a ModelRuntimeBundle,
    pub(crate) topology: DistributedTopology,
    pub(crate) workers: Vec<WorkerConn>,
    pub(crate) primary_tpp: Option<usize>,
    pub(crate) has_per_seq: bool,
    pub(crate) state_specs: Vec<StateSpec>,
    pub(crate) supports_in_graph_sampled_tokens: bool,
    pub(crate) max_speculative_tokens: usize,
    pub(crate) logits_dtype: makos_step::DType,
    pub(crate) manifest_sha256: String,
    pub(crate) weight_epoch: u64,
    pub(crate) graph_generation: u64,
    pub(crate) max_context_tokens: usize,
    pub(crate) last_program_name: String,
    pub(crate) pd_discovery: Option<PdDiscoveryServer>,
    pub(crate) socket_dir: PathBuf,
    cleanup_socket_dir: bool,
    aborted: bool,
    next_lease_id: u64,
    staged_inputs_scratch: StepInputs,
}

impl<'a> ClusterRunner<'a> {
    /// Spawns `W` isolated 1-GPU NUMA-affine worker OS processes for `bundle`'s configured
    /// [`DistributedTopology`] (using ephemeral cache settings for offline CLI / testing).
    pub fn load(
        bundle: &'a ModelRuntimeBundle,
        verified_override: Option<VerifiedStepGraph>,
        eager_mode: bool,
    ) -> Result<Self, Diagnostic> {
        Self::load_with_topology(bundle, None, verified_override, eager_mode)
    }

    /// Spawns `W` isolated 1-GPU NUMA-affine worker OS processes using `topology_override` when
    /// provided (falling back to `bundle.topology`).
    pub fn load_with_topology(
        bundle: &'a ModelRuntimeBundle,
        topology_override: Option<DistributedTopology>,
        verified_override: Option<VerifiedStepGraph>,
        eager_mode: bool,
    ) -> Result<Self, Diagnostic> {
        Self::load_with_opts(
            bundle,
            topology_override,
            verified_override,
            ClusterSessionOpts {
                eager_mode,
                vericache_tenant_id: "default".to_owned(),
                ..ClusterSessionOpts::default()
            },
        )
    }

    fn prepare_rank_stages(
        bundle: &ModelRuntimeBundle,
        topology: &DistributedTopology,
        verified_override: Option<VerifiedStepGraph>,
        max_context_tokens: usize,
    ) -> Result<Vec<PreparedRankStage>, Diagnostic> {
        let world_size = topology.world_size();
        let base_verified = if topology.rank_stages().is_none() {
            Some(match verified_override {
                Some(v) => v,
                None => verify(bundle.package.reference_graph()).map_err(|errs| {
                    Diagnostic::verify(
                        "StepGraph",
                        "0 static verification errors",
                        format!("{} errors", errs.len()),
                        errs.to_string(),
                    )
                })?,
            })
        } else {
            None
        };

        let mut rank_graphs = Vec::with_capacity(world_size);
        let mut uniform_tpp: Option<usize> = None;
        for r in 0..world_size {
            let (graph, wb, sb) = if let Some(stages) = topology.rank_stages() {
                let st = &stages[r];
                let verified = verify(st.graph.clone()).map_err(|errs| {
                    Diagnostic::verify(
                        format!("DistributedTopology.rank_stages[{r}].StepGraph"),
                        "0 static verification errors",
                        format!("{} errors", errs.len()),
                        errs.to_string(),
                    )
                })?;
                (
                    verified.graph().clone(),
                    st.weight_bindings.clone(),
                    st.serving_bindings.clone(),
                )
            } else {
                let g = base_verified
                    .as_ref()
                    .map(|v| v.graph().clone())
                    .ok_or_else(|| {
                        Diagnostic::caller_api(
                            "ClusterRunner::load",
                            "base verified StepGraph",
                            "None",
                            "internal missing base graph",
                        )
                    })?;
                (
                    g,
                    bundle.package.weight_bindings(),
                    bundle.package.serving_bindings(),
                )
            };

            let specs = state_specs_from_graph(&graph);
            let layout = StateRuntimeLayout::from_specs(specs, max_context_tokens)?;
            if let Some(tpp) = layout.primary_tpp {
                if let Some(prev) = uniform_tpp {
                    if prev != tpp {
                        return Err(Diagnostic::verify(
                            format!("DistributedTopology.rank[{r}].tokens_per_page"),
                            format!("uniform tokens_per_page={prev}"),
                            tpp.to_string(),
                            "all pipeline stages with Paged states must agree on tokens_per_page",
                        ));
                    }
                } else {
                    uniform_tpp = Some(tpp);
                }
            }
            let ir = graph_ir(&graph);
            let declared_inputs: BTreeSet<String> =
                ir.buffers.iter().map(|b| b.name.clone()).collect();
            let declared_vars: BTreeSet<String> = ir.vars.iter().map(|v| v.name.clone()).collect();
            rank_graphs.push(PreparedRankStage {
                graph,
                weight_bindings: wb,
                serving_bindings: sb,
                state_layout: layout,
                declared_inputs,
                declared_vars,
            });
        }
        Ok(rank_graphs)
    }

    fn spawn_and_handshake_workers(
        bundle: &ModelRuntimeBundle,
        topology: &DistributedTopology,
        opts: &ClusterSessionOpts,
        rank_graphs: Vec<PreparedRankStage>,
        max_context_tokens: usize,
        socket_dir: &Path,
    ) -> Result<Vec<WorkerConn>, Diagnostic> {
        let world_size = topology.world_size();
        let worker_exe = resolve_worker_executable(topology)?;
        let startup_timeout = Duration::from_secs(STARTUP_TIMEOUT_SECS);
        let mut ctrl_listeners = Vec::with_capacity(world_size);
        let mut life_listeners = Vec::with_capacity(world_size);
        let mut children: Vec<Child> = Vec::with_capacity(world_size);

        for r in 0..world_size {
            let ctrl_path = socket_dir.join(format!("ctrl-{r}.sock"));
            let life_path = socket_dir.join(format!("life-{r}.sock"));
            let _ = fs::remove_file(&ctrl_path);
            let _ = fs::remove_file(&life_path);
            let cl = UnixListener::bind(&ctrl_path).map_err(|err| {
                Diagnostic::caller_api(
                    ctrl_path.display().to_string(),
                    "bindable UnixListener",
                    err.to_string(),
                    "failed binding worker control socket",
                )
            })?;
            let ll = UnixListener::bind(&life_path).map_err(|err| {
                Diagnostic::caller_api(
                    life_path.display().to_string(),
                    "bindable UnixListener",
                    err.to_string(),
                    "failed binding worker lifeline socket",
                )
            })?;
            let _ = cl.set_nonblocking(true);
            let _ = ll.set_nonblocking(true);
            ctrl_listeners.push((ctrl_path, cl));
            life_listeners.push((life_path, ll));
        }

        // Spawn all W worker OS processes before accepting so bootstrap barriers overlap cleanly.
        for r in 0..world_size {
            let mut cmd = Command::new(&worker_exe);
            cmd.env(WORKER_CONTROL_SOCK_ENV, &ctrl_listeners[r].0)
                .env(WORKER_LIFELINE_SOCK_ENV, &life_listeners[r].0)
                .stdin(Stdio::null())
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit());
            match cmd.spawn() {
                Ok(child) => children.push(child),
                Err(err) => {
                    kill_all_children(&mut children);
                    return Err(Diagnostic::caller_api(
                        worker_exe.display().to_string(),
                        "spawnable 1-GPU worker executable",
                        err.to_string(),
                        "failed spawning distributed worker process",
                    ));
                }
            }
        }

        let pid_lines: String = children
            .iter()
            .map(|c| c.id().to_string())
            .collect::<Vec<_>>()
            .join("\n");
        let _ = fs::write(socket_dir.join("worker_pids.txt"), pid_lines);

        let logits_idx = usize::try_from(topology.logits_rank()).unwrap_or(0);
        let projected_max_spec = rank_graphs.get(logits_idx).map_or(0, |st| {
            max_speculative_k_from_graph(graph_ir(&st.graph), &st.serving_bindings)
        });
        let pad_capacity_tokens = bundle
            .package
            .capabilities()
            .max_speculative_tokens
            .max(projected_max_spec)
            .saturating_add(1)
            .max(1);

        let init_ctx = WorkerInitContext {
            bundle,
            topology,
            opts,
            max_context_tokens,
            pad_capacity_tokens,
            socket_dir,
            startup_timeout,
        };
        let deadline = Instant::now() + startup_timeout;
        let mut ctrl_streams = Vec::with_capacity(world_size);
        let mut life_streams = Vec::with_capacity(world_size);
        for r in 0..world_size {
            let life = match accept_with_deadline(&life_listeners[r].1, deadline, "lifeline") {
                Ok(s) => s,
                Err(err) => {
                    kill_all_children(&mut children);
                    return Err(err);
                }
            };
            let mut ctrl = match accept_with_deadline(&ctrl_listeners[r].1, deadline, "control") {
                Ok(s) => s,
                Err(err) => {
                    kill_all_children(&mut children);
                    return Err(err);
                }
            };
            let _ = ctrl.set_read_timeout(Some(startup_timeout));
            let _ = ctrl.set_write_timeout(Some(startup_timeout));
            let spec = build_worker_init_spec(&init_ctx, r, world_size, &rank_graphs[r]);
            if let Err(err) = write_frame(&mut ctrl, &spec, "cluster.send_init") {
                kill_all_children(&mut children);
                return Err(err);
            }
            ctrl_streams.push(ctrl);
            life_streams.push(life);
        }

        let step_timeout = topology.step_timeout();
        let mut ready_list = Vec::with_capacity(world_size);
        let mut init_err: Option<Diagnostic> = None;
        for ctrl in &mut ctrl_streams {
            match read_frame::<Result<WorkerReadyInfo, WireDiagnostic>>(ctrl, "cluster.recv_ready")
            {
                Ok(Ok(ready)) => {
                    let _ = ctrl.set_read_timeout(Some(step_timeout));
                    let _ = ctrl.set_write_timeout(Some(step_timeout));
                    ready_list.push(ready);
                }
                Ok(Err(wdiag)) => {
                    init_err = Some(wdiag.into());
                    break;
                }
                Err(err) => {
                    init_err = Some(err);
                    break;
                }
            }
        }
        if let Some(err) = init_err {
            kill_all_children(&mut children);
            return Err(err);
        }

        let mut worker_conns = Vec::with_capacity(world_size);
        for (r, ((((child, ctrl), life), ready), stage)) in children
            .into_iter()
            .zip(ctrl_streams)
            .zip(life_streams)
            .zip(ready_list)
            .zip(rank_graphs)
            .enumerate()
        {
            worker_conns.push(WorkerConn {
                rank: r as u32,
                child,
                ctrl,
                _lifeline: life,
                ready,
                state_layout: stage.state_layout,
                declared_inputs: stage.declared_inputs,
                declared_vars: stage.declared_vars,
            });
        }
        Ok(worker_conns)
    }

    pub(crate) fn load_with_opts(
        bundle: &'a ModelRuntimeBundle,
        topology_override: Option<DistributedTopology>,
        verified_override: Option<VerifiedStepGraph>,
        opts: ClusterSessionOpts,
    ) -> Result<Self, Diagnostic> {
        let topology = topology_override
            .or_else(|| bundle.topology.clone())
            .ok_or_else(|| {
                Diagnostic::caller_api(
                    "ClusterRunner::load",
                    "ModelRuntimeBundle configured with DistributedTopology",
                    "None",
                    "ClusterRunner requires ModelRuntimeBundle::with_topology",
                )
            })?;
        let world_size = topology.world_size();
        let caps = bundle.package.capabilities();
        let rank_graphs = Self::prepare_rank_stages(
            bundle,
            &topology,
            verified_override,
            caps.max_context_tokens,
        )?;

        let manifest_bytes = serde_json::to_vec(&rank_graphs[0].graph).map_err(|err| {
            Diagnostic::verify(
                "ClusterRunner.manifest",
                "serializable StepGraph",
                err.to_string(),
                "failed hashing cluster StepGraph",
            )
        })?;
        let manifest_sha256 = sha256_hex(&manifest_bytes);
        let logits_idx_pre = usize::try_from(topology.logits_rank()).unwrap_or(0);
        let logits_dtype = rank_graphs[logits_idx_pre]
            .serving_bindings
            .outputs
            .get(&makos_contract::OutputRole::Logits)
            .and_then(|name| {
                let g_ir = graph_ir(&rank_graphs[logits_idx_pre].graph);
                g_ir.buf_id(name)
                    .and_then(|id| g_ir.buf(id))
                    .map(|b| b.dtype)
            })
            .unwrap_or(makos_step::DType::F32);

        let (socket_dir, cleanup_socket_dir) = match topology.socket_dir() {
            Some(dir) => {
                fs::create_dir_all(dir).map_err(|err| {
                    Diagnostic::caller_api(
                        dir.display().to_string(),
                        "creatable socket directory",
                        err.to_string(),
                        "failed creating configured cluster socket_dir",
                    )
                })?;
                (dir.to_path_buf(), false)
            }
            None => {
                let seq = NEXT_CLUSTER_DIR_ID.fetch_add(1, Ordering::Relaxed);
                let dir = std::env::temp_dir()
                    .join(format!("makos-cluster-{}-{seq}", std::process::id()));
                let _ = fs::remove_dir_all(&dir);
                fs::create_dir_all(&dir).map_err(|err| {
                    Diagnostic::caller_api(
                        dir.display().to_string(),
                        "creatable temporary socket directory",
                        err.to_string(),
                        "failed creating temporary cluster socket_dir",
                    )
                })?;
                (dir, true)
            }
        };

        let worker_conns = match Self::spawn_and_handshake_workers(
            bundle,
            &topology,
            &opts,
            rank_graphs,
            caps.max_context_tokens,
            &socket_dir,
        ) {
            Ok(conns) => conns,
            Err(err) => {
                if cleanup_socket_dir {
                    let _ = fs::remove_dir_all(&socket_dir);
                }
                return Err(err);
            }
        };

        let logits_idx = usize::try_from(topology.logits_rank()).unwrap_or(0);
        let supports_in_graph_sampled_tokens = worker_conns[logits_idx]
            .ready
            .supports_in_graph_sampled_tokens;
        let max_speculative_tokens = caps
            .max_speculative_tokens
            .max(worker_conns[logits_idx].ready.max_speculative_tokens);
        let primary_tpp = worker_conns.iter().find_map(|w| w.ready.primary_tpp);
        let has_per_seq = worker_conns.iter().any(|w| w.ready.has_per_seq);
        let mut seen_state_names = BTreeSet::new();
        let mut state_specs = Vec::new();
        for w in &worker_conns {
            for spec in &w.ready.state_specs {
                let name = match spec {
                    StateSpec::Paged { name, .. } | StateSpec::PerSeq { name, .. } => name.as_str(),
                };
                if seen_state_names.insert(name.to_owned()) {
                    state_specs.push(spec.clone());
                }
            }
        }

        let pd_discovery = if let Some(ref pd) = opts.pd_endpoint {
            let mut rank_addrs = Vec::with_capacity(world_size);
            for w in &worker_conns {
                let addr = w.ready.pd_rank_addr.ok_or_else(|| {
                    Diagnostic::cuda_driver(
                        format!("worker[{}].pd_rank_addr", w.rank),
                        "bound per-rank P/D listener address",
                        "None",
                        "worker failed to report P/D listener address",
                    )
                })?;
                rank_addrs.push(addr);
            }
            Some(PdDiscoveryServer::start(
                pd.bind_addr,
                pd.node_id,
                rank_addrs,
            )?)
        } else {
            None
        };

        Ok(Self {
            bundle,
            topology,
            workers: worker_conns,
            primary_tpp,
            has_per_seq,
            state_specs,
            supports_in_graph_sampled_tokens,
            max_speculative_tokens,
            logits_dtype,
            manifest_sha256,
            weight_epoch: 0,
            graph_generation: 1,
            max_context_tokens: caps.max_context_tokens,
            last_program_name: String::new(),
            pd_discovery,
            socket_dir,
            cleanup_socket_dir,
            aborted: false,
            next_lease_id: 1,
            staged_inputs_scratch: StepInputs::default(),
        })
    }

    /// Borrows the model runtime bundle used to spawn this cluster.
    #[must_use]
    pub fn bundle(&self) -> &ModelRuntimeBundle {
        self.bundle
    }

    /// Number of 1-GPU worker OS processes managed by this cluster.
    #[must_use]
    pub fn world_size(&self) -> usize {
        self.workers.len()
    }

    /// OS process IDs of the `W` 1-GPU worker subprocesses in rank order `0..world_size`.
    #[must_use]
    pub fn worker_pids(&self) -> Vec<u32> {
        self.workers.iter().map(|w| w.child.id()).collect()
    }

    /// Discovered Linux NUMA node per worker rank (reported after pre-context pinning).
    #[must_use]
    pub fn worker_numa_nodes(&self) -> Vec<Option<u32>> {
        self.workers.iter().map(|w| w.ready.numa_node).collect()
    }

    /// Canonical SHA-256 digest of rank 0's `StepGraph` manifest.
    #[must_use]
    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    /// Bound P/D discovery TCP address when `PdEndpointConfig` is enabled.
    #[must_use]
    pub fn pd_bound_addr(&self) -> Option<SocketAddr> {
        self.pd_discovery
            .as_ref()
            .map(PdDiscoveryServer::bound_addr)
    }

    /// Immediately terminates all `W` worker OS processes (`SIGKILL` + `wait`) and cleans up IPC
    /// sockets without touching any CUDA Driver API.
    pub fn abort_all_workers(&mut self) {
        if self.aborted {
            return;
        }
        self.aborted = true;
        for w in &mut self.workers {
            let _ = w.ctrl.shutdown(std::net::Shutdown::Both);
            let _ = w._lifeline.shutdown(std::net::Shutdown::Both);
        }
        for w in &mut self.workers {
            let _ = w.child.kill();
            let _ = w.child.wait();
        }
        if self.cleanup_socket_dir {
            let _ = fs::remove_dir_all(&self.socket_dir);
        }
    }

    pub(crate) fn alloc_lease_id(&mut self) -> u64 {
        let id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        id
    }

    /// Checks whether any worker process has already exited unexpectedly before issuing a command.
    fn check_worker_health(&mut self) -> Result<(), Diagnostic> {
        if self.aborted {
            return Err(Diagnostic::cuda_driver(
                "ClusterRunner",
                "live worker cluster",
                "aborted",
                "distributed worker cluster has already terminated after a fatal fault",
            ));
        }
        for r in 0..self.workers.len() {
            match self.workers[r].child.try_wait() {
                Ok(Some(status)) => {
                    let rank = self.workers[r].rank;
                    self.abort_all_workers();
                    return Err(Diagnostic::cuda_driver(
                        format!("ClusterRunner.worker[{rank}]"),
                        "running 1-GPU worker process",
                        format!("exited ({status})"),
                        "worker process terminated unexpectedly; whole group aborted",
                    ));
                }
                Ok(None) => {}
                Err(err) => {
                    self.abort_all_workers();
                    return Err(Diagnostic::cuda_driver(
                        "ClusterRunner.try_wait",
                        "queryable child status",
                        err.to_string(),
                        "failed checking worker process health; whole group aborted",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Broadcasts one command to all `W` workers and collects replies within a single shared
    /// `timeout` budget (`1 x timeout`, never `W x timeout`). Aborts the whole cluster on any
    /// timeout, EOF, or fatal worker error.
    pub(crate) fn broadcast_command_timeout(
        &mut self,
        cmd: &WorkerCommand,
        timeout: Duration,
    ) -> Result<Vec<WorkerAck>, Diagnostic> {
        self.check_worker_health()?;
        let deadline = Instant::now() + timeout;
        for w in &mut self.workers {
            let rem = deadline
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(1));
            let _ = w.ctrl.set_write_timeout(Some(rem));
            if let Err(err) = write_command_frame(&mut w.ctrl, cmd, "cluster.broadcast_send") {
                self.abort_all_workers();
                return Err(err);
            }
        }
        self.collect_acks_deadline(deadline)
    }

    pub(crate) fn broadcast_command(
        &mut self,
        cmd: &WorkerCommand,
    ) -> Result<Vec<WorkerAck>, Diagnostic> {
        let timeout = self.topology.step_timeout();
        self.broadcast_command_timeout(cmd, timeout)
    }

    pub(crate) fn sample_cluster_memory_status(
        &mut self,
    ) -> Result<WorkerMemorySnapshot, Diagnostic> {
        let acks = self.broadcast_command(&WorkerCommand::SampleMemoryStatus)?;
        let mut agg = WorkerMemorySnapshot::default();
        let mut first = true;
        for ack in acks {
            match ack {
                WorkerAck::MemoryStatus(snap) => {
                    agg.vram_used_bytes = agg.vram_used_bytes.saturating_add(snap.vram_used_bytes);
                    agg.vram_total_bytes =
                        agg.vram_total_bytes.saturating_add(snap.vram_total_bytes);
                    agg.rss_bytes = agg.rss_bytes.saturating_add(snap.rss_bytes);
                    if first {
                        agg.dram_cached_blocks = snap.dram_cached_blocks;
                        agg.nvme_cached_blocks = snap.nvme_cached_blocks;
                        agg.weight_epoch = snap.weight_epoch;
                        agg.graph_generation = snap.graph_generation;
                        first = false;
                    } else {
                        agg.dram_cached_blocks =
                            agg.dram_cached_blocks.min(snap.dram_cached_blocks);
                        agg.nvme_cached_blocks =
                            agg.nvme_cached_blocks.min(snap.nvme_cached_blocks);
                    }
                }
                other => {
                    return Err(Diagnostic::cuda_driver(
                        "ClusterRunner::sample_cluster_memory_status",
                        "MemoryStatus ack",
                        format!("{other:?}"),
                        "unexpected worker ack during SampleMemoryStatus",
                    ));
                }
            }
        }
        Ok(agg)
    }

    pub(crate) fn update_homogeneous_graph_metadata(
        &mut self,
        graph: &StepGraph,
        new_manifest_sha256: String,
    ) {
        let ir = graph_ir(graph);
        let declared_inputs: BTreeSet<String> = ir.buffers.iter().map(|b| b.name.clone()).collect();
        let declared_vars: BTreeSet<String> = ir.vars.iter().map(|v| v.name.clone()).collect();
        for w in &mut self.workers {
            w.declared_inputs = declared_inputs.clone();
            w.declared_vars = declared_vars.clone();
        }
        self.manifest_sha256 = new_manifest_sha256;
    }

    /// Sends per-rank distinct commands (pipelined to all `W` workers first) and collects all
    /// replies within one shared `timeout` deadline.
    pub(crate) fn send_per_rank_timeout(
        &mut self,
        cmds: &[WorkerCommand],
        timeout: Duration,
    ) -> Result<Vec<WorkerAck>, Diagnostic> {
        self.check_worker_health()?;
        let deadline = Instant::now() + timeout;
        for (w, cmd) in self.workers.iter_mut().zip(cmds.iter()) {
            let rem = deadline
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(1));
            let _ = w.ctrl.set_write_timeout(Some(rem));
            if let Err(err) = write_command_frame(&mut w.ctrl, cmd, "cluster.per_rank_send") {
                self.abort_all_workers();
                return Err(err);
            }
        }
        self.collect_acks_deadline(deadline)
    }

    fn collect_acks_deadline(&mut self, deadline: Instant) -> Result<Vec<WorkerAck>, Diagnostic> {
        let mut acks = Vec::with_capacity(self.workers.len());
        for r in 0..self.workers.len() {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                self.abort_all_workers();
                return Err(Diagnostic::cuda_driver(
                    format!("ClusterRunner.worker[{r}]"),
                    format!("reply within {:?}", self.topology.step_timeout()),
                    "timed out",
                    "distributed worker step timed out; whole group aborted",
                ));
            }
            let _ = self.workers[r].ctrl.set_read_timeout(Some(rem));
            match read_ack_frame(&mut self.workers[r].ctrl, "cluster.recv_ack") {
                Ok(WorkerAck::Fatal(wdiag)) => {
                    self.abort_all_workers();
                    return Err(wdiag.into());
                }
                Ok(ack) => acks.push(ack),
                Err(err) => {
                    self.abort_all_workers();
                    return Err(err);
                }
            }
        }
        Ok(acks)
    }

    /// Connects all `W` workers to the remote P/D peer cluster at `peer_addr`.
    pub(crate) fn connect_pd_peer(&mut self, peer_addr: SocketAddr) -> Result<u64, Diagnostic> {
        let (remote_node_id, peer_rank_addrs) = query_peer_rank_addrs(peer_addr)?;
        if peer_rank_addrs.len() != self.workers.len() {
            return Err(Diagnostic::caller_api(
                "ClusterRunner::connect_pd_peer",
                format!(
                    "{} peer ranks matching local world_size",
                    self.workers.len()
                ),
                peer_rank_addrs.len().to_string(),
                "P/D peer cluster world_size does not match local cluster world_size",
            ));
        }
        let cmds: Vec<WorkerCommand> = peer_rank_addrs
            .into_iter()
            .map(|peer_rank_addr| WorkerCommand::PdConnectPeer { peer_rank_addr })
            .collect();
        let acks = self.send_per_rank_timeout(&cmds, Duration::from_secs(15))?;
        for ack in acks {
            match ack {
                WorkerAck::PdConnected { peer_node_id } if peer_node_id == remote_node_id => {}
                WorkerAck::PdConnected { peer_node_id } => {
                    return Err(Diagnostic::cuda_driver(
                        "ClusterRunner::connect_pd_peer",
                        format!("peer node_id {remote_node_id}"),
                        peer_node_id.to_string(),
                        "mismatched peer node_id reported by worker",
                    ));
                }
                other => {
                    return Err(Diagnostic::cuda_driver(
                        "ClusterRunner::connect_pd_peer",
                        "PdConnected ack",
                        format!("{other:?}"),
                        "unexpected worker ack during P/D peer connect",
                    ));
                }
            }
        }
        Ok(remote_node_id)
    }

    /// Executes one multi-sequence forward step across all `W` workers, running `package.plan_step`
    /// in the pure-CPU parent per rank (packing each rank's local physical page tables / slot IDs)
    /// and returning outputs from `logits_rank`.
    pub(crate) fn execute_planned_step(
        &mut self,
        req: PlannedStepRequest<'_>,
    ) -> Result<PlannedStepOut, Diagnostic> {
        let actual_seqs = req.chunks.len();
        let uniform_q_len = if actual_seqs > 0 && req.custom_inputs.iter().all(|m| m.is_empty()) {
            let q0 = req.chunks[0].0.len();
            if q0 > 0 && req.chunks.iter().all(|(toks, _)| toks.len() == q0) {
                Some(q0)
            } else {
                None
            }
        } else {
            None
        };
        let (target_seqs, pad_q_len) = if let Some(q_len) = uniform_q_len {
            let max_bucket = self
                .bundle
                .max_batch_seqs
                .min(self.bundle.max_batch_tokens / q_len);
            let bucket = req
                .bucketing
                .select_bucket(actual_seqs, max_bucket)
                .filter(|&b| b > actual_seqs);
            let can_pad = bucket.is_some()
                && self.workers.iter().all(|w| {
                    w.state_layout.paged_states.is_empty()
                        || (!w.ready.pad_page_table.is_empty()
                            && w.ready.pad_capacity_tokens >= q_len)
                });
            if can_pad {
                (bucket.unwrap_or(actual_seqs), q_len)
            } else {
                (actual_seqs, 1)
            }
        } else {
            (actual_seqs, 1)
        };

        let mut base_tokens = Vec::new();
        let mut base_positions = Vec::new();
        let mut base_seq_idx = Vec::new();
        let mut base_seq_lens = Vec::with_capacity(target_seqs);
        let mut base_query_lens = Vec::with_capacity(target_seqs);
        for (seq_i, &(toks, start_pos)) in req.chunks.iter().enumerate() {
            base_tokens.extend_from_slice(toks);
            let seq_u32 = u32::try_from(seq_i).unwrap_or(u32::MAX);
            for off in 0..toks.len() {
                base_positions.push(u32::try_from(start_pos + off).unwrap_or(u32::MAX));
                base_seq_idx.push(seq_u32);
            }
            base_seq_lens.push(u32::try_from(start_pos + toks.len()).unwrap_or(u32::MAX));
            base_query_lens.push(u32::try_from(toks.len()).unwrap_or(u32::MAX));
        }
        let pad_q_u32 = u32::try_from(pad_q_len).unwrap_or(u32::MAX);
        for pad_i in actual_seqs..target_seqs {
            let pad_u32 = u32::try_from(pad_i).unwrap_or(u32::MAX);
            for pos in 0..pad_q_len {
                base_tokens.push(0);
                base_positions.push(u32::try_from(pos).unwrap_or(u32::MAX));
                base_seq_idx.push(pad_u32);
            }
            base_seq_lens.push(pad_q_u32);
            base_query_lens.push(pad_q_u32);
        }

        let has_media = req.media_spans.iter().any(|spans| !spans.is_empty());
        let mut seq_media_spans = if has_media {
            req.media_spans
                .iter()
                .map(|s| s.to_vec())
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        if has_media {
            seq_media_spans.resize_with(target_seqs, Vec::new);
        }
        let has_custom = req.custom_inputs.iter().any(|m| !m.is_empty());
        let mut seq_custom_inputs = if has_custom {
            req.custom_inputs
                .iter()
                .map(|m| Arc::clone(m))
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        if has_custom {
            seq_custom_inputs.resize_with(target_seqs, || Arc::new(BTreeMap::new()));
        }

        let shared = SharedStepInputs {
            tokens: base_tokens,
            positions: base_positions,
            token_seq_indices: base_seq_idx,
            seq_lens: base_seq_lens,
            query_lens: base_query_lens,
            seq_media_spans,
            seq_custom_inputs,
            actual_seqs,
            target_seqs,
        };
        let world = self.workers.len();
        let mut cmds = Vec::with_capacity(world);
        let mut dispatched_program = String::new();
        for (r, (w, metas_for_rank)) in self
            .workers
            .iter()
            .zip(req.rank_metas.iter())
            .enumerate()
            .take(world)
        {
            let cmd = pack_rank_step_command(
                self.bundle.package.as_ref(),
                &mut self.staged_inputs_scratch,
                w,
                metas_for_rank,
                &shared,
                &req,
            );
            if r == 0
                && let WorkerCommand::ExecuteStep {
                    ref program_name, ..
                } = cmd
            {
                dispatched_program.clone_from(program_name);
            }
            cmds.push(cmd);
        }
        self.last_program_name = dispatched_program;

        let acks = self.send_per_rank_timeout(&cmds, self.topology.step_timeout())?;
        let logits_idx = usize::try_from(self.topology.logits_rank()).unwrap_or(0);
        let mut max_step_us = 0u64;
        let mut logits_f32 = None;
        let mut sampled_tokens = None;
        let mut draft_tokens_out = None;
        let mut draft_logits_out = None;
        for (r, ack) in acks.into_iter().enumerate() {
            match ack {
                WorkerAck::StepDone {
                    step_us,
                    logits_f32: l,
                    sampled_tokens: s,
                    draft_tokens_out: dt,
                    draft_logits_out: dl,
                } => {
                    max_step_us = max_step_us.max(step_us);
                    if r == logits_idx {
                        logits_f32 = l;
                        sampled_tokens = s;
                        draft_tokens_out = dt;
                        draft_logits_out = dl;
                    }
                }
                other => {
                    self.abort_all_workers();
                    return Err(Diagnostic::cuda_driver(
                        format!("ClusterRunner.worker[{r}]"),
                        "StepDone ack",
                        format!("{other:?}"),
                        "unexpected worker ack from ExecuteStep",
                    ));
                }
            }
        }
        Ok(PlannedStepOut {
            step_us: max_step_us,
            logits_f32,
            sampled_tokens,
            draft_tokens_out,
            draft_logits_out,
        })
    }

    /// Runs a single prompt through chunked ingestion + autoregressive generation across all `W`
    /// worker GPUs, matching `GpuModelRunner::run_single_turn`.
    pub fn run_single_turn(
        &mut self,
        prompt: &[u32],
        max_output_tokens: usize,
        sampling: &SamplingParams,
    ) -> Result<RunTurnOutput, Diagnostic> {
        if prompt.is_empty() {
            return Err(Diagnostic::caller_api(
                "ClusterRunner::run_single_turn",
                "at least 1 prompt token",
                "0 tokens",
                "prompt must not be empty",
            ));
        }
        let max_len = prompt.len().saturating_add(max_output_tokens);
        if max_len > self.max_context_tokens {
            return Err(Diagnostic::caller_api(
                "ClusterRunner::run_single_turn",
                format!("<= max_context_tokens ({})", self.max_context_tokens),
                max_len.to_string(),
                "sequence length exceeds model max_context_tokens",
            ));
        }

        let lease_id = self.alloc_lease_id();
        let metas = self.lease_cold_raw(lease_id, max_len).map_err(|err| {
            Diagnostic::caller_api(
                "ClusterRunner::run_single_turn.lease",
                "allocated distributed lease",
                err.to_string(),
                "failed leasing distributed state for prompt",
            )
        })?;

        let max_chunk = self.bundle.max_batch_tokens.max(1);
        let mut cursor = 0usize;
        let mut first_logits = Vec::new();
        let empty_custom = Arc::new(BTreeMap::new());
        while cursor < prompt.len() {
            let end = (cursor + max_chunk).min(prompt.len());
            let chunk = &prompt[cursor..end];
            let rank_refs: Vec<Vec<&WorkerLeaseMeta>> = metas.iter().map(|m| vec![m]).collect();
            let step_out = self.execute_planned_step(PlannedStepRequest {
                rank_metas: &rank_refs,
                chunks: &[(chunk, cursor)],
                media_spans: &[&[]],
                custom_inputs: &[&empty_custom],
                tail_counts: &[1],
                bucketing: &ShapeBucketingConfig::default(),
                read_sampled_tokens: false,
                read_draft_logits: false,
            })?;
            self.advance_lease_raw(lease_id, chunk)?;
            first_logits = step_out.logits_f32.ok_or_else(|| {
                Diagnostic::cuda_driver(
                    "ClusterRunner::run_single_turn",
                    "logits rows from logits_rank",
                    "None",
                    "missing logits row after prompt chunk",
                )
            })?;
            cursor = end;
        }

        let top5 = log_softmax_top_k(&first_logits, 5)?;
        let mut output_tokens = Vec::with_capacity(max_output_tokens);
        let eos = &self.bundle.eos_token_ids;
        let mut next_tok = sample_from_logits_with_params(&first_logits, sampling, 0)?;
        for step_idx in 0..max_output_tokens {
            output_tokens.push(next_tok);
            if eos.contains(&next_tok) || step_idx + 1 == max_output_tokens {
                break;
            }
            let pos = prompt.len() + step_idx;
            let tok_slice = [next_tok];
            let rank_refs: Vec<Vec<&WorkerLeaseMeta>> = metas.iter().map(|m| vec![m]).collect();
            let step_out = self.execute_planned_step(PlannedStepRequest {
                rank_metas: &rank_refs,
                chunks: &[(&tok_slice, pos)],
                media_spans: &[&[]],
                custom_inputs: &[&empty_custom],
                tail_counts: &[1],
                bucketing: &ShapeBucketingConfig::default(),
                read_sampled_tokens: false,
                read_draft_logits: false,
            })?;
            self.advance_lease_raw(lease_id, &tok_slice)?;
            let row = step_out.logits_f32.ok_or_else(|| {
                Diagnostic::cuda_driver(
                    "ClusterRunner::run_single_turn",
                    "logits row from logits_rank",
                    "None",
                    "missing logits row during generation",
                )
            })?;
            next_tok = sample_from_logits_with_params(&row, sampling, (step_idx + 1) as u64)?;
        }

        let _ = self.broadcast_command(&WorkerCommand::ReleaseLease {
            lease_id,
            seal_before_release: false,
        });
        Ok(RunTurnOutput {
            turn_index: 0,
            prompt_len: prompt.len(),
            hydrated_tokens: 0,
            dram_hit_pages: 0,
            nvme_hit_pages: 0,
            published_pages: 0,
            output_tokens,
            first_step_top5_ids: top5.top_ids,
            first_step_top5_logprobs: top5.top_logprobs,
            first_step_logits: first_logits,
        })
    }

    /// Allocates a cold distributed [`ClusterLease`] across all `W` worker GPUs.
    pub fn lease_cold(&mut self, capacity_tokens: usize) -> Result<ClusterLease, Diagnostic> {
        let lease_id = self.alloc_lease_id();
        let metas = self
            .lease_cold_raw(lease_id, capacity_tokens)
            .map_err(crate::runner::map_pool_err)?;
        Ok(ClusterLease::from_rank_metas(lease_id, metas, Vec::new()))
    }

    /// Advances `lease`'s filled token cursor in lockstep across all `W` worker GPUs.
    pub fn advance_lease(
        &mut self,
        lease: &mut ClusterLease,
        tokens: &[u32],
    ) -> Result<(), Diagnostic> {
        use makos_contract::StateLease;
        lease
            .advance_filled_tokens(tokens)
            .map_err(crate::runner::map_pool_err)?;
        self.advance_lease_raw(lease.lease_id, tokens)
    }

    /// Releases `lease` across all `W` worker GPUs without sealing.
    pub fn release_lease(&mut self, lease: ClusterLease) -> Result<(), Diagnostic> {
        self.release_lease_raw(lease.lease_id, false)
    }

    /// Executes a batch of prompts in lockstep across all `W` workers and returns per-sequence
    /// logits rows (`Vec<Vec<f32>>`) for offline `.logits` verification and benchmarking.
    pub fn exec_multi_prompt_logits(
        &mut self,
        leases: &[&ClusterLease],
        chunks: &[(&[u32], usize)],
    ) -> Result<Vec<Vec<f32>>, Diagnostic> {
        if leases.len() != chunks.len() {
            return Err(Diagnostic::caller_api(
                "ClusterRunner::exec_multi_prompt_logits",
                "leases.len() == chunks.len()",
                format!("leases={}, chunks={}", leases.len(), chunks.len()),
                "mismatched leases and chunks lengths",
            ));
        }
        let world = self.workers.len();
        let mut rank_metas: Vec<Vec<&WorkerLeaseMeta>> = (0..world)
            .map(|_| Vec::with_capacity(leases.len()))
            .collect();
        for lease in leases {
            for (r, slot) in rank_metas.iter_mut().enumerate().take(world) {
                slot.push(&lease.rank_metas[r]);
            }
        }
        let empty_custom = Arc::new(BTreeMap::new());
        let media_spans = vec![&[][..]; leases.len()];
        let custom_inputs = vec![&empty_custom; leases.len()];
        let tail_counts = vec![1usize; leases.len()];
        let step_out = self.execute_planned_step(PlannedStepRequest {
            rank_metas: &rank_metas,
            chunks,
            media_spans: &media_spans,
            custom_inputs: &custom_inputs,
            tail_counts: &tail_counts,
            bucketing: &ShapeBucketingConfig::default(),
            read_sampled_tokens: false,
            read_draft_logits: false,
        })?;
        let flat = step_out.logits_f32.ok_or_else(|| {
            Diagnostic::cuda_driver(
                "ClusterRunner::exec_multi_prompt_logits",
                "logits rows from logits_rank",
                "None",
                "missing logits output from cluster step",
            )
        })?;
        let vocab = self.bundle.vocab_size;
        Ok(flat.chunks_exact(vocab).map(<[f32]>::to_vec).collect())
    }

    pub(crate) fn lease_cold_raw(
        &mut self,
        lease_id: u64,
        capacity_tokens: usize,
    ) -> Result<Vec<WorkerLeaseMeta>, PoolError> {
        let acks = self
            .broadcast_command(&WorkerCommand::LeaseCold {
                lease_id,
                capacity_tokens,
            })
            .map_err(|d| PoolError::CacheBridge {
                detail: d.to_string(),
            })?;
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
                            detail: format!("unexpected LeaseCold ack: {other:?}"),
                        });
                    }
                }
            }
        }
        if let Some(e) = err {
            let _ = self.broadcast_command(&WorkerCommand::AbortLease { lease_id });
            return Err(e);
        }
        Ok(metas)
    }

    pub(crate) fn advance_lease_raw(
        &mut self,
        lease_id: u64,
        tokens: &[u32],
    ) -> Result<(), Diagnostic> {
        let acks = self.broadcast_command(&WorkerCommand::AdvanceTokens {
            lease_id,
            tokens: tokens.to_vec(),
        })?;
        for ack in acks {
            if let WorkerAck::PoolErr(pe) = ack {
                let err: PoolError = pe.into();
                return Err(crate::runner::map_pool_err(err));
            }
        }
        Ok(())
    }

    pub(crate) fn release_lease_raw(
        &mut self,
        lease_id: u64,
        seal_before_release: bool,
    ) -> Result<(), Diagnostic> {
        let _ = self.broadcast_command(&WorkerCommand::ReleaseLease {
            lease_id,
            seal_before_release,
        })?;
        Ok(())
    }

    pub(crate) fn pool_stats_raw(
        &mut self,
        active_lease_ids: &[u64],
    ) -> Result<BackendPoolStats, Diagnostic> {
        let acks = self.broadcast_command(&WorkerCommand::PoolStats {
            active_lease_ids: active_lease_ids.to_vec(),
        })?;
        let mut total_pages = usize::MAX;
        let mut free_pages = usize::MAX;
        let mut cached_pages = usize::MAX;
        let mut total_slots = usize::MAX;
        let mut free_slots = usize::MAX;
        let mut quarantined_slots = 0usize;
        for (r, ack) in acks.into_iter().enumerate() {
            let WorkerAck::PoolStats(s) = ack else {
                return Err(Diagnostic::cuda_driver(
                    "ClusterRunner::pool_stats",
                    "PoolStats ack",
                    format!("{ack:?}"),
                    "unexpected ack for PoolStats",
                ));
            };
            let layout = &self.workers[r].state_layout;
            if !layout.paged_states.is_empty() {
                total_pages = total_pages.min(s.total_pages);
                free_pages = free_pages.min(s.free_pages);
                cached_pages = cached_pages.min(s.cached_pages);
            }
            if !layout.per_seq_states.is_empty() {
                total_slots = total_slots.min(s.total_slots);
                free_slots = free_slots.min(s.free_slots);
                quarantined_slots = quarantined_slots.max(s.quarantined_slots);
            }
        }
        Ok(BackendPoolStats {
            total_pages: if total_pages == usize::MAX {
                0
            } else {
                total_pages
            },
            free_pages: if free_pages == usize::MAX {
                0
            } else {
                free_pages
            },
            cached_pages: if cached_pages == usize::MAX {
                0
            } else {
                cached_pages
            },
            total_slots: if total_slots == usize::MAX {
                0
            } else {
                total_slots
            },
            free_slots: if free_slots == usize::MAX {
                0
            } else {
                free_slots
            },
            quarantined_slots,
        })
    }

    pub(crate) fn set_media_spans_raw(
        &mut self,
        lease_id: u64,
        media_spans: &[MediaSpan],
    ) -> Result<(), Diagnostic> {
        let _ = self.broadcast_command(&WorkerCommand::SetMediaSpans {
            lease_id,
            media_spans: media_spans.to_vec(),
        })?;
        Ok(())
    }

    pub(crate) fn begin_speculative_step_raw(&mut self, lease_id: u64) -> Result<(), PoolError> {
        let acks = self
            .broadcast_command(&WorkerCommand::BeginSpeculativeStep { lease_id })
            .map_err(|d| PoolError::CacheBridge {
                detail: d.to_string(),
            })?;
        let mut first_err: Option<PoolError> = None;
        for ack in acks {
            match ack {
                WorkerAck::Ok => {}
                WorkerAck::PoolErr(pe) => {
                    if first_err.is_none() {
                        first_err = Some(pe.into());
                    }
                }
                other => {
                    if first_err.is_none() {
                        first_err = Some(PoolError::CacheBridge {
                            detail: format!("unexpected BeginSpeculativeStep ack: {other:?}"),
                        });
                    }
                }
            }
        }
        if let Some(err) = first_err {
            // Partial-rank rollback: discard scratch slots on ranks that succeeded.
            let _ = self.broadcast_command(&WorkerCommand::CommitSpeculativeStep { lease_id });
            return Err(err);
        }
        Ok(())
    }

    pub(crate) fn commit_speculative_step_raw(&mut self, lease_id: u64) -> Result<(), Diagnostic> {
        let _ = self.broadcast_command(&WorkerCommand::CommitSpeculativeStep { lease_id })?;
        Ok(())
    }

    pub(crate) fn rollback_speculative_step_raw(
        &mut self,
        lease_id: u64,
    ) -> Result<Vec<WorkerLeaseMeta>, Diagnostic> {
        let acks = self.broadcast_command(&WorkerCommand::RollbackSpeculativeStep { lease_id })?;
        let mut metas = Vec::with_capacity(acks.len());
        for ack in acks {
            match ack {
                WorkerAck::Lease { meta, .. } => metas.push(meta),
                other => {
                    return Err(Diagnostic::cuda_driver(
                        "ClusterRunner::rollback_speculative_step",
                        "Lease ack with restored slot_id",
                        format!("{other:?}"),
                        "unexpected ack for RollbackSpeculativeStep",
                    ));
                }
            }
        }
        Ok(metas)
    }

    pub(crate) fn probe_intersected_boundaries(
        &mut self,
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        max_tokens: usize,
    ) -> Result<Option<(usize, Vec<WireTier>)>, Diagnostic> {
        let acks = self.broadcast_command(&WorkerCommand::ProbeBoundaries {
            prompt_tokens: prompt_tokens.to_vec(),
            media_spans: media_spans.to_vec(),
            max_tokens,
        })?;
        let mut per_rank: Vec<BTreeMap<usize, Vec<WireTier>>> = Vec::new();
        for (r, ack) in acks.into_iter().enumerate() {
            let WorkerAck::Boundaries(list) = ack else {
                return Err(Diagnostic::cuda_driver(
                    "ClusterRunner::probe_boundaries",
                    "Boundaries ack",
                    format!("{ack:?}"),
                    "unexpected ack for ProbeBoundaries",
                ));
            };
            let layout = &self.workers[r].state_layout;
            if !layout.paged_states.is_empty() || !layout.per_seq_states.is_empty() {
                per_rank.push(list.into_iter().collect());
            }
        }
        let Some(first) = per_rank.first() else {
            return Ok(None);
        };
        // Intersect valid boundary lengths across all stateful ranks and choose the maximum common length.
        let mut best_len = 0usize;
        for &len in first.keys() {
            if per_rank[1..].iter().all(|m| m.contains_key(&len)) && len > best_len {
                best_len = len;
            }
        }
        if best_len == 0 {
            return Ok(None);
        }
        let page_count = per_rank
            .iter()
            .filter_map(|m| m.get(&best_len).map(Vec::len))
            .max()
            .unwrap_or(0);
        let mut slowest = vec![WireTier::Gpu; page_count];
        for map in &per_rank {
            if let Some(tiers) = map.get(&best_len) {
                for (i, &t) in tiers.iter().enumerate() {
                    if i < slowest.len() && t > slowest[i] {
                        slowest[i] = t;
                    }
                }
            }
        }
        Ok(Some((best_len, slowest)))
    }

    pub(crate) fn pd_export_lease_all(
        &mut self,
        lease_id: u64,
        req_id: u64,
        peer_node_id: u64,
        timeout_ms: u64,
    ) -> Result<Vec<PdRankManifest>, Diagnostic> {
        let acks = self.broadcast_command_timeout(
            &WorkerCommand::PdExportLease {
                lease_id,
                req_id,
                peer_node_id,
                timeout_ms,
            },
            Duration::from_millis(timeout_ms.max(2000)),
        )?;
        let mut manifests = Vec::with_capacity(acks.len());
        for ack in acks {
            match ack {
                WorkerAck::PdExported { manifest } => manifests.push(manifest),
                other => {
                    return Err(Diagnostic::cuda_driver(
                        "ClusterRunner::pd_export_lease_all",
                        "PdExported ack",
                        format!("{other:?}"),
                        "unexpected ack during P/D lease export",
                    ));
                }
            }
        }
        Ok(manifests)
    }

    pub(crate) fn pd_import_hydrate_all(
        &mut self,
        lease_id: u64,
        manifests: &[PdRankManifest],
        prompt_tokens: &[u32],
        media_spans: &[MediaSpan],
        capacity_tokens: usize,
        timeout_ms: u64,
    ) -> Result<(Vec<WorkerLeaseMeta>, usize), PoolError> {
        if manifests.len() != self.workers.len() {
            return Err(PoolError::CacheBridge {
                detail: format!(
                    "P/D handoff rank_manifests.len() ({}) != cluster world_size ({})",
                    manifests.len(),
                    self.workers.len()
                ),
            });
        }
        let cmds: Vec<WorkerCommand> = manifests
            .iter()
            .map(|m| WorkerCommand::PdImportHydrate {
                lease_id,
                manifest: m.clone(),
                prompt_tokens: prompt_tokens.to_vec(),
                media_spans: media_spans.to_vec(),
                capacity_tokens,
                timeout_ms,
            })
            .collect();
        let acks = self
            .send_per_rank_timeout(&cmds, Duration::from_millis(timeout_ms.max(2000)))
            .map_err(|d| PoolError::CacheBridge {
                detail: d.to_string(),
            })?;
        let mut metas = Vec::with_capacity(acks.len());
        let mut hydrated = None;
        for ack in acks {
            match ack {
                WorkerAck::Lease {
                    meta,
                    hydrated_tokens,
                } => {
                    if let Some(prev) = hydrated
                        && prev != hydrated_tokens
                    {
                        let _ = self.broadcast_command(&WorkerCommand::AbortLease { lease_id });
                        return Err(PoolError::CacheBridge {
                            detail: format!(
                                "P/D import hydrated_tokens diverged across ranks: {prev} vs {hydrated_tokens}"
                            ),
                        });
                    }
                    hydrated = Some(hydrated_tokens);
                    metas.push(meta);
                }
                WorkerAck::PoolErr(pe) => {
                    let _ = self.broadcast_command(&WorkerCommand::AbortLease { lease_id });
                    return Err(pe.into());
                }
                other => {
                    let _ = self.broadcast_command(&WorkerCommand::AbortLease { lease_id });
                    return Err(PoolError::CacheBridge {
                        detail: format!("unexpected PdImportHydrate ack: {other:?}"),
                    });
                }
            }
        }
        Ok((metas, hydrated.unwrap_or(0)))
    }

    pub(crate) fn pd_revoke_export_all(
        &mut self,
        req_id: u64,
        timeout_ms: u64,
    ) -> Result<(), Diagnostic> {
        let _ = self.broadcast_command_timeout(
            &WorkerCommand::PdRevokeExport { req_id, timeout_ms },
            Duration::from_millis(timeout_ms.max(2000)),
        )?;
        Ok(())
    }

    /// Gracefully shuts down all `W` worker OS processes and cleans up temporary sockets.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        if self.aborted {
            return;
        }
        self.aborted = true;
        for w in &mut self.workers {
            let _ = w.ctrl.set_write_timeout(Some(Duration::from_millis(500)));
            let _ = write_command_frame(&mut w.ctrl, &WorkerCommand::Shutdown, "cluster.shutdown");
        }
        for w in &mut self.workers {
            let _ = w.ctrl.set_read_timeout(Some(Duration::from_millis(500)));
            let _ = read_ack_frame(&mut w.ctrl, "cluster.shutdown_ack");
            let _ = w.ctrl.shutdown(std::net::Shutdown::Both);
            let _ = w._lifeline.shutdown(std::net::Shutdown::Both);
        }
        let deadline = Instant::now() + Duration::from_millis(1000);
        for w in &mut self.workers {
            loop {
                match w.child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) if Instant::now() < deadline => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    _ => {
                        let _ = w.child.kill();
                        let _ = w.child.wait();
                        break;
                    }
                }
            }
        }
        if self.cleanup_socket_dir {
            let _ = fs::remove_dir_all(&self.socket_dir);
        }
    }
}

/// Computes the exclusive upper bound `win_end` (`start < win_end <= req_lens.len()`) of
/// sequences that fit simultaneously inside `cluster`'s KV page pool, `PerSeq` slot pool, and
/// `max_batch_seqs` window limit.
pub fn cluster_plan_window_end(
    cluster: &ClusterRunner<'_>,
    start: usize,
    req_lens: &[usize],
    batch_size: usize,
) -> Result<usize, Diagnostic> {
    let max_seqs = batch_size
        .max(1)
        .min(cluster.bundle().max_batch_seqs.max(1));
    let usable_slots = if cluster.has_per_seq {
        usize::try_from(cluster.bundle().per_seq_slots.saturating_sub(1)).unwrap_or(0)
    } else {
        usize::MAX
    };
    let page_budget = if cluster.primary_tpp.is_some() {
        usize::try_from(cluster.bundle().kv_pool_pages).unwrap_or(0)
    } else {
        usize::MAX
    };
    let tpp = cluster.primary_tpp.unwrap_or(1).max(1);

    let mut used_pages = 0usize;
    let mut end = start;
    while end < req_lens.len() && (end - start) < max_seqs && (end - start) < usable_slots {
        let pages_needed = if cluster.primary_tpp.is_some() {
            req_lens[end].max(1).div_ceil(tpp)
        } else {
            0
        };
        if used_pages.saturating_add(pages_needed) > page_budget {
            break;
        }
        used_pages = used_pages.saturating_add(pages_needed);
        end += 1;
    }
    if end == start {
        return Err(Diagnostic::caller_api(
            "cluster_plan_window_end",
            format!("sufficient state capacity (pages={page_budget}, slots={usable_slots})"),
            format!("seq_len={}", req_lens.get(start).copied().unwrap_or(0)),
            "single sequence exceeds cluster state pool capacity",
        ));
    }
    Ok(end)
}

impl Drop for ClusterRunner<'_> {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

fn kill_all_children(children: &mut [Child]) {
    for ch in children {
        let _ = ch.kill();
        let _ = ch.wait();
    }
}

fn accept_with_deadline(
    listener: &UnixListener,
    deadline: Instant,
    label: &str,
) -> Result<UnixStream, Diagnostic> {
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                return Ok(stream);
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return Err(Diagnostic::cuda_driver(
                        format!("ClusterRunner.accept({label})"),
                        "worker process connection within startup timeout",
                        "timed out",
                        "timed out waiting for distributed worker process to connect",
                    ));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(err) => {
                return Err(Diagnostic::cuda_driver(
                    format!("ClusterRunner.accept({label})"),
                    "accepted worker UnixStream",
                    err.to_string(),
                    "failed accepting distributed worker socket",
                ));
            }
        }
    }
}

fn resolve_worker_executable(topology: &DistributedTopology) -> Result<PathBuf, Diagnostic> {
    if let Some(explicit) = topology.worker_executable() {
        return Ok(explicit.to_path_buf());
    }
    let cur = std::env::current_exe().map_err(|err| {
        Diagnostic::caller_api(
            "resolve_worker_executable",
            "resolvable current executable path",
            err.to_string(),
            "failed resolving current executable for worker spawn",
        )
    })?;
    if let Some(parent) = cur.parent() {
        let direct = parent.join("makos-worker");
        if direct.is_file() {
            return Ok(direct);
        }
        if let Some(grandparent) = parent.parent() {
            let up = grandparent.join("makos-worker");
            if up.is_file() {
                return Ok(up);
            }
        }
    }
    Ok(cur)
}
