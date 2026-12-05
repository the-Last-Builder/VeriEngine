//! Model-agnostic GPU execution driver implementing [`makos_verify::LogitsSide`],
//! intermediate call tensor dumping, and multi-turn `VeriCache` DRAM/NVMe prefix caching.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use makos_contract::{ProjectedDriver, StepBatch, StepInputs};
use makos_cuda::{
    CudaContext, CudaError, Engine, EngineConfig, RankAssignment, ResidentCacheConfig,
    ResidentCacheSession, SafetensorsDir, StatePoolCapacity,
};
use makos_pool::{
    KeyNamespace, Lease, Pool, PoolConfig, PrefixHasher, StateSpec, layout_fingerprint,
    recommended_frame_size,
};
use makos_step::{DType, OutputRole, VerifiedStepGraph, verify};
use makos_verify::{
    GeneratedTrajectory, LogitsSide, RecordSampling, TeacherForceItem, TeacherForceResult,
    VerifyError, bf16_to_f32, f16_to_f32, log_softmax_teacher_force, log_softmax_top_k,
    sample_from_logits, sha256_hex_bytes,
};
use serde::{Deserialize, Serialize};
use vericache::{HitLocation, PageLedger};

use crate::ModelRuntimeBundle;

/// Configuration for optional `VeriCache` Host DRAM + Local NVMe prefix caching during `run`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VeriCacheRunConfig {
    pub dram_frames: u32,
    pub nvme_dir: Option<PathBuf>,
    pub nvme_frames: u32,
    pub tenant_id: String,
    /// When `true`, publishes computed pages then wipes GPU VMM pages and drops leases between
    /// turns so subsequent turns must rehydrate strictly from `VeriCache` DRAM / NVMe.
    pub evict_gpu_between_turns: bool,
}

/// Output of one turn executed via [`GpuModelSide::run_single_turn`] or
/// [`GpuModelSide::run_multi_turn_with_vericache`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RunTurnOutput {
    pub turn_index: usize,
    pub prompt_len: usize,
    pub hydrated_tokens: usize,
    pub dram_hit_pages: usize,
    pub nvme_hit_pages: usize,
    pub published_pages: usize,
    pub output_tokens: Vec<u32>,
    pub first_step_top5_ids: Vec<u32>,
    pub first_step_top5_logprobs: Vec<f32>,
    #[serde(skip)]
    pub first_step_logits: Vec<f32>,
}

/// Aggregate report returned by [`GpuModelSide::run_multi_turn_with_vericache`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiTurnVeriCacheReport {
    pub frame_size_bytes: usize,
    pub dram_frames: u32,
    pub nvme_frames: u32,
    pub total_dram_hits: usize,
    pub total_nvme_hits: usize,
    pub total_published_chunks: usize,
    pub turns: Vec<RunTurnOutput>,
}

/// Metadata entry written alongside each dumped intermediate call tensor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallTensorDump {
    pub call_index: usize,
    pub op: String,
    pub buffer: String,
    pub dtype: String,
    pub num_elements: usize,
    pub file_name: String,
}

/// Model-agnostic GPU execution engine adapter implementing [`LogitsSide`].
pub struct GpuModelSide<'a> {
    bundle: &'a ModelRuntimeBundle,
    engine: Engine,
    pool: Pool,
    specs: Vec<StateSpec>,
    paged_states: Vec<(String, u32)>,
    per_seq_states: Vec<String>,
    max_pages_per_seq: usize,
    logits_buf_name: String,
    logits_dtype: DType,
    manifest_sha256: String,
    max_context_tokens: usize,
}

impl<'a> GpuModelSide<'a> {
    /// Loads `verified_override` (or the model package's default reference graph) onto CUDA
    /// device `bundle.device_ordinal`, projects buffer/state roles purely from `StepGraph`,
    /// allocates permanent VMM state pools, and streams bound weights via `SafetensorsDir`.
    pub fn load(
        bundle: &'a ModelRuntimeBundle,
        verified_override: Option<VerifiedStepGraph>,
        eager_mode: bool,
    ) -> Result<Self, VerifyError> {
        let verified = match verified_override {
            Some(v) => v,
            None => {
                let mut graphs = bundle.package.build_reference_graphs();
                let raw = graphs.remove(&bundle.default_graph_name).ok_or_else(|| {
                    VerifyError::verify(
                        format!("graphs.{}", bundle.default_graph_name),
                        "declared reference graph in ModelPackage",
                        &bundle.default_graph_name,
                        "default graph missing from ModelPackage::build_reference_graphs",
                    )
                })?;
                verify(raw).map_err(|errs| {
                    VerifyError::verify(
                        "StepGraph",
                        "0 static verification errors",
                        format!("{} errors", errs.len()),
                        errs.to_string(),
                    )
                })?
            }
        };

        let caps = bundle.package.capabilities();
        let projected = ProjectedDriver::from_verified(
            &verified,
            caps.max_context_tokens,
            caps.tool_parser_hint.clone(),
        )
        .map_err(|errs| {
            VerifyError::verify(
                "ProjectedDriver",
                "valid role projection",
                format!("{} errors", errs.errors.len()),
                errs.to_string(),
            )
        })?;

        let logits_buf_name = projected
            .outputs
            .get(&OutputRole::Logits)
            .cloned()
            .ok_or_else(|| {
                VerifyError::verify(
                    "ProjectedDriver.outputs",
                    "Output buffer with OutputRole::Logits",
                    "missing",
                    "LogitsSide requires an OutputRole::Logits buffer",
                )
            })?;
        let logits_dtype = verified
            .graph()
            .buffers
            .get(&logits_buf_name)
            .map(|b| b.dtype)
            .ok_or_else(|| {
                VerifyError::verify(
                    format!("buffers.{logits_buf_name}"),
                    "declared buffer",
                    "missing",
                    "projected logits buffer absent from graph",
                )
            })?;

        let graph_json = serde_json::to_vec(verified.graph()).map_err(|err| {
            VerifyError::verify(
                "StepGraph.serialize",
                "serializable StepGraph",
                err.to_string(),
                "failed to hash StepGraph manifest",
            )
        })?;
        let manifest_sha256 = sha256_hex_bytes(&graph_json);

        let specs = bundle.package.state_specs();
        let mut paged_states = Vec::new();
        let mut per_seq_states = Vec::new();
        let mut max_pages_per_seq = 1usize;
        for spec in &specs {
            match spec {
                StateSpec::Paged {
                    name,
                    tokens_per_page,
                    ..
                } => {
                    paged_states.push((name.clone(), *tokens_per_page));
                    max_pages_per_seq = max_pages_per_seq
                        .max(caps.max_context_tokens.div_ceil(*tokens_per_page as usize));
                }
                StateSpec::PerSeq { name, .. } => {
                    per_seq_states.push(name.clone());
                }
                StateSpec::Fixed { .. } => {}
            }
        }

        let pool_cfg = PoolConfig::from_specs(&specs, bundle.kv_pool_pages, bundle.per_seq_slots)
            .map_err(|err| {
            VerifyError::verify(
                "PoolConfig",
                "valid state pool configuration",
                err.to_string(),
                "failed to construct pure-CPU PoolConfig from model StateSpecs",
            )
        })?;
        let default_fp = layout_fingerprint(&specs, &bundle.layout_tag).map_err(map_pool_err)?;
        let default_ns = KeyNamespace::new("default", default_fp).map_err(map_pool_err)?;
        let pool = Pool::new(pool_cfg, default_ns).map_err(|err| {
            VerifyError::verify(
                "Pool::new",
                "valid Pool",
                err.to_string(),
                "failed to initialize state Pool",
            )
        })?;

        let ctx = CudaContext::new(bundle.device_ordinal).map_err(map_cuda_err)?;
        let store = SafetensorsDir::open(&bundle.weights_path).map_err(map_cuda_err)?;
        let engine = Engine::load(
            ctx,
            verified,
            &StatePoolCapacity::new(bundle.kv_pool_pages, bundle.per_seq_slots),
            &store,
            EngineConfig {
                artifact_roots: bundle.artifact_roots.clone(),
                ranks: RankAssignment::single_gpu(),
                eager_mode,
            },
        )
        .map_err(map_cuda_err)?;

        Ok(Self {
            bundle,
            engine,
            pool,
            specs,
            paged_states,
            per_seq_states,
            max_pages_per_seq,
            logits_buf_name,
            logits_dtype,
            manifest_sha256,
            max_context_tokens: caps.max_context_tokens,
        })
    }

    /// Borrows the underlying [`Engine`].
    pub fn engine(&self) -> &Engine {
        &self.engine
    }

    /// Mutably borrows the underlying [`Engine`].
    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }

    /// Runs a single prompt through chunked prompt ingestion + autoregressive generation
    /// (without `VeriCache`), returning the generated tokens and step-0 raw logits.
    pub fn run_single_turn(
        &mut self,
        prompt: &[u32],
        max_output_tokens: usize,
        sampling: &RecordSampling,
    ) -> Result<RunTurnOutput, VerifyError> {
        if prompt.is_empty() {
            return Err(VerifyError::caller_api(
                "run_single_turn.prompt",
                "at least 1 prompt token",
                "0 tokens",
                "prompt must not be empty",
            ));
        }
        let max_len = prompt.len().saturating_add(max_output_tokens);
        self.check_context_fit(max_len)?;

        let resident = self.engine.resident_arc();
        resident
            .with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
                let (mut lease, plan) = self
                    .pool
                    .lease(session.ledger(), max_len)
                    .map_err(CudaError::from)?;
                self.engine.apply_copy_plan_async(&plan)?;

                let first_logits = self
                    .ingest_prompt_chunks(&mut lease, prompt, 0)
                    .map_err(verify_to_cuda_err)?;
                let top5 = log_softmax_top_k(&first_logits, 5).map_err(verify_to_cuda_err)?;
                let mut output_tokens = Vec::with_capacity(max_output_tokens);
                let eos = self.bundle.tokenizer.eos_token_ids();

                let mut cur_logits = first_logits.clone();
                for step_idx in 0..max_output_tokens {
                    let tok = sample_from_logits(
                        &cur_logits,
                        sampling.temperature,
                        sampling.seed,
                        step_idx as u64,
                    )
                    .map_err(verify_to_cuda_err)?;
                    output_tokens.push(tok);
                    if eos.contains(&tok) || step_idx + 1 == max_output_tokens {
                        break;
                    }
                    let pos = prompt.len() + step_idx;
                    let batch = self.build_single_token_batch(&[&lease], &[tok], &[pos as u32]);
                    let mut rows = self.exec_batch_logits(&batch).map_err(verify_to_cuda_err)?;
                    lease
                        .advance_filled_tokens(&[tok])
                        .map_err(CudaError::from)?;
                    cur_logits = rows.pop().ok_or_else(|| {
                        CudaError::cuda_driver(
                            "exec_batch_logits",
                            "1 logits row",
                            "0 rows",
                            "missing logits row during generation",
                        )
                    })?;
                }

                drop(lease);
                let _ = self.pool.poll(session.ledger()).map_err(CudaError::from)?;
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
            })
            .map_err(map_cuda_err)
    }

    /// Runs a prompt eagerly call-by-call, dumping requested intermediate output/workspace tensors
    /// (converted to little-endian `f32` `.bin` files + `manifest.json`) alongside final logits.
    pub fn dump_prompt_call_tensors(
        &mut self,
        prompt: &[u32],
        dump_dir: &Path,
        call_indices: &[usize],
    ) -> Result<(Vec<f32>, Vec<CallTensorDump>), VerifyError> {
        if prompt.is_empty() || prompt.len() > self.bundle.max_batch_tokens {
            return Err(VerifyError::caller_api(
                "dump_prompt_call_tensors.prompt",
                format!("1..={} tokens", self.bundle.max_batch_tokens),
                prompt.len().to_string(),
                "prompt length out of single-step dump range",
            ));
        }
        fs::create_dir_all(dump_dir).map_err(|err| {
            VerifyError::caller_api(
                dump_dir.display().to_string(),
                "creatable dump directory",
                err.to_string(),
                "failed to create tensor dump directory",
            )
        })?;

        let resident = self.engine.resident_arc();
        resident
            .with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
                let (lease, plan) = self
                    .pool
                    .lease(session.ledger(), prompt.len())
                    .map_err(CudaError::from)?;
                self.engine.resident().apply_copy_plan(&plan)?;

                let batch = self.build_single_prompt_batch(&lease, prompt, 0);
                let mut staged = StepInputs::default();
                let dispatch = self.bundle.package.plan_step(&batch, &mut staged);

                self.engine.zero_workspaces()?;
                for (buf_name, payload) in &staged.buffers {
                    self.engine.write_input(buf_name, payload)?;
                }

                let prog_handle = self.engine.program_handle(&dispatch.program_name)?;
                let graph = self.engine.active_graph().clone();
                let prog_decl = graph.programs.get(&dispatch.program_name).ok_or_else(|| {
                    CudaError::verify(
                        format!("programs.{}", dispatch.program_name),
                        "declared program",
                        &dispatch.program_name,
                        "dispatched program missing from active graph",
                    )
                })?;
                let total_calls = prog_decl.calls.len();

                let mut sorted_targets: Vec<usize> = call_indices.to_vec();
                sorted_targets.sort_unstable();
                sorted_targets.dedup();
                for &cidx in &sorted_targets {
                    if cidx >= total_calls {
                        return Err(CudaError::caller_api(
                            "dump_calls",
                            format!("call index < {total_calls}"),
                            cidx.to_string(),
                            "requested dump call index out of range",
                        ));
                    }
                }

                let mut dumps = Vec::new();
                let mut cursor = 0usize;
                for &target_call in &sorted_targets {
                    let end = target_call + 1;
                    self.engine
                        .run_call_range_eager(prog_handle, &staged.vars, cursor..end)?;
                    cursor = end;

                    let call_decl = &prog_decl.calls[target_call];
                    if let Some(op_decl) = graph.ops.get(&call_decl.op) {
                        for param in &op_decl.params {
                            if !param.access.is_write() {
                                continue;
                            }
                            if let Some(makos_step::CallArg::Buffer { name, .. }) =
                                call_decl.args.get(&param.name)
                                && let Some(bdecl) = graph.buffers.get(name)
                            {
                                let active_bytes =
                                    bdecl.size_bytes.eval(&staged.vars).map_err(|err| {
                                        CudaError::verify(
                                            format!("buffers.{name}.size_bytes"),
                                            "evaluatable active byte size",
                                            err.clone(),
                                            err,
                                        )
                                    })? as usize;
                                let mut raw = vec![0u8; active_bytes];
                                self.engine.read_buffer_debug(name, 0, &mut raw)?;
                                let f32_vals = bytes_to_f32_vec(&raw, bdecl.dtype)
                                    .map_err(verify_to_cuda_err)?;
                                let fname = format!(
                                    "call_{target_call:04}_{}_{name}.f32.bin",
                                    call_decl.op
                                );
                                let mut out_bytes = Vec::with_capacity(f32_vals.len() * 4);
                                for v in &f32_vals {
                                    out_bytes.extend_from_slice(&v.to_le_bytes());
                                }
                                fs::write(dump_dir.join(&fname), &out_bytes).map_err(|err| {
                                    CudaError::caller_api(
                                        dump_dir.join(&fname).display().to_string(),
                                        "writable tensor dump file",
                                        err.to_string(),
                                        "failed to write tensor dump file",
                                    )
                                })?;
                                dumps.push(CallTensorDump {
                                    call_index: target_call,
                                    op: call_decl.op.clone(),
                                    buffer: name.clone(),
                                    dtype: format!("{:?}", bdecl.dtype),
                                    num_elements: f32_vals.len(),
                                    file_name: fname,
                                });
                            }
                        }
                    }
                }

                if cursor < total_calls {
                    self.engine.run_call_range_eager(
                        prog_handle,
                        &staged.vars,
                        cursor..total_calls,
                    )?;
                }

                let logits = self
                    .read_logits_for_batch(&batch, &staged.vars)
                    .map_err(verify_to_cuda_err)?;
                let last_logits = logits.into_iter().next().ok_or_else(|| {
                    CudaError::cuda_driver(
                        "dump_prompt_call_tensors",
                        "1 logits row",
                        "0 rows",
                        "missing logits row after eager execution",
                    )
                })?;

                let manifest_bytes = serde_json::to_vec_pretty(&dumps).map_err(|err| {
                    CudaError::verify(
                        "dump_manifest",
                        "serializable JSON",
                        err.to_string(),
                        "failed to serialize tensor dump manifest",
                    )
                })?;
                fs::write(dump_dir.join("manifest.json"), manifest_bytes).map_err(|err| {
                    CudaError::caller_api(
                        dump_dir.join("manifest.json").display().to_string(),
                        "writable manifest file",
                        err.to_string(),
                        "failed to write tensor dump manifest",
                    )
                })?;

                drop(lease);
                let _ = self.pool.poll(session.ledger()).map_err(CudaError::from)?;
                Ok((last_logits, dumps))
            })
            .map_err(map_cuda_err)
    }

    /// Executes a sequence of multi-turn prompts backed directly by a resident `VeriCache`
    /// external-VMM `PageLedger` (GPU HBM -> Host DRAM -> optional Local NVMe cascade).
    pub fn run_multi_turn_with_vericache(
        &mut self,
        turns: &[Vec<u32>],
        max_output_tokens: usize,
        sampling: &RecordSampling,
        vc_cfg: &VeriCacheRunConfig,
    ) -> Result<MultiTurnVeriCacheReport, VerifyError> {
        if turns.is_empty() {
            return Err(VerifyError::caller_api(
                "run_multi_turn_with_vericache.turns",
                "at least 1 conversation turn",
                "0 turns",
                "multi-turn VeriCache session requires at least one turn",
            ));
        }
        if self.paged_states.is_empty() {
            return Err(VerifyError::verify(
                "state_specs",
                "at least 1 Paged state spec for VeriCache prefix caching",
                "0 Paged states",
                "model declares no Paged state for prefix caching",
            ));
        }

        let frame_size = recommended_frame_size(&self.specs).map_err(map_pool_err)?;
        let fp = layout_fingerprint(&self.specs, &self.bundle.layout_tag).map_err(map_pool_err)?;
        let ns = KeyNamespace::new(&vc_cfg.tenant_id, fp).map_err(map_pool_err)?;
        let pool_cfg = PoolConfig::from_specs(
            &self.specs,
            self.bundle.kv_pool_pages,
            self.bundle.per_seq_slots,
        )
        .map_err(map_pool_err)?;
        let turn_pool = Pool::new(pool_cfg, ns.clone()).map_err(map_pool_err)?;

        let mut cache_cfg = ResidentCacheConfig::new(vc_cfg.dram_frames);
        if let Some(ref nvme_dir) = vc_cfg.nvme_dir {
            fs::create_dir_all(nvme_dir).map_err(|err| {
                VerifyError::caller_api(
                    nvme_dir.display().to_string(),
                    "creatable NVMe cache directory",
                    err.to_string(),
                    "failed to create VeriCache NVMe directory",
                )
            })?;
            cache_cfg = cache_cfg.with_nvme(nvme_dir, vc_cfg.nvme_frames);
        }

        let resident = self.engine.resident_arc();
        let compute_raw = self.engine.primary_compute_stream_raw();
        let mut total_dram_hits = 0usize;
        let mut total_nvme_hits = 0usize;
        let mut total_published_chunks = 0usize;
        let mut turn_outputs = Vec::with_capacity(turns.len());

        let primary_tpp = self.paged_states[0].1 as usize;
        for &(_, tpp) in &self.paged_states[1..] {
            if tpp as usize != primary_tpp {
                return Err(VerifyError::verify(
                    "state_specs.tokens_per_page",
                    format!("uniform tokens_per_page={primary_tpp}"),
                    tpp.to_string(),
                    "all Paged states must share tokens_per_page",
                ));
            }
        }

        resident
            .with_cache_session(cache_cfg, |session| {
                let compute_stream = session.ledger().register_compute_stream(compute_raw)?;

                for (turn_idx, prompt) in turns.iter().enumerate() {
                    if prompt.is_empty() {
                        return Err(CudaError::caller_api(
                            format!("turns[{turn_idx}]"),
                            "non-empty turn prompt",
                            "0 tokens",
                            "turn prompt must not be empty",
                        ));
                    }
                    let max_len = prompt.len().saturating_add(max_output_tokens);
                    if max_len > self.max_context_tokens {
                        return Err(CudaError::caller_api(
                            format!("turns[{turn_idx}].len"),
                            format!("<= {}", self.max_context_tokens),
                            max_len.to_string(),
                            "turn prompt + max_output_tokens exceeds max_context_tokens",
                        ));
                    }

                    // Leave at least 1 trailing token un-hydrated so the model computes exact
                    // next-token logits at `prompt.len() - 1`.
                    let max_hydratable_pages = prompt.len().saturating_sub(1) / primary_tpp;
                    let (target_hydrate_pages, per_seq_hit_keys) = probe_cached_prefix(
                        session,
                        &resident,
                        &ns,
                        &self.per_seq_states,
                        prompt,
                        max_hydratable_pages,
                        primary_tpp,
                        frame_size,
                    )?;

                    let mut dram_hits_turn = 0usize;
                    let mut nvme_hits_turn = 0usize;

                    // Fetch PerSeq blobs into host memory BEFORE promoting KV pages so DRAM
                    // evictions caused by KV hydration cannot evict probed PerSeq chunks.
                    let mut fetched_per_seq: Vec<(String, Vec<u8>)> =
                        Vec::with_capacity(per_seq_hit_keys.len());
                    let mut effective_hydrate_pages = target_hydrate_pages;
                    if target_hydrate_pages > 0 && !per_seq_hit_keys.is_empty() {
                        let mut all_fetched = true;
                        for (state_name, keys) in &per_seq_hit_keys {
                            if let Some(blob) =
                                session.fetch_per_seq_slot_bytes(state_name, keys)?
                            {
                                for hit in blob.hits {
                                    match hit.location {
                                        HitLocation::LocalDram => dram_hits_turn += 1,
                                        HitLocation::LocalNvme => nvme_hits_turn += 1,
                                        _ => {}
                                    }
                                }
                                fetched_per_seq.push((state_name.clone(), blob.bytes));
                            } else {
                                all_fetched = false;
                                break;
                            }
                        }
                        if !all_fetched {
                            fetched_per_seq.clear();
                            effective_hydrate_pages = 0;
                        }
                    }

                    let hyd = turn_pool
                        .hydrate_from_ledger(
                            session.ledger(),
                            None,
                            prompt,
                            effective_hydrate_pages * primary_tpp,
                            max_len,
                            Some(compute_stream),
                        )
                        .map_err(CudaError::from)?;
                    // On hybrid models, PerSeq state is valid only at the exact token boundary
                    // it was captured for; fall back to fresh prefill if KV hydration came up short.
                    let hyd = if !fetched_per_seq.is_empty()
                        && hyd.hydrated_tokens != effective_hydrate_pages * primary_tpp
                    {
                        fetched_per_seq.clear();
                        drop(hyd);
                        let _ = turn_pool.poll(session.ledger()).map_err(CudaError::from)?;
                        turn_pool
                            .hydrate_from_ledger(
                                session.ledger(),
                                None,
                                prompt,
                                0,
                                max_len,
                                Some(compute_stream),
                            )
                            .map_err(CudaError::from)?
                    } else {
                        hyd
                    };
                    let hydrated_tokens = hyd.hydrated_tokens;
                    for loc in hyd.hit_locations.into_iter().flatten() {
                        match loc {
                            HitLocation::LocalDram => dram_hits_turn += 1,
                            HitLocation::LocalNvme => nvme_hits_turn += 1,
                            _ => {}
                        }
                    }

                    let mut lease = hyd.lease;
                    lease.set_in_flight_stream(Some(compute_stream));
                    self.engine.apply_copy_plan_async(&hyd.copy_plan)?;

                    if hydrated_tokens > 0
                        && !fetched_per_seq.is_empty()
                        && let Some(dst_slot) = lease.slot_id()
                    {
                        // Drain any asynchronous zero-fill on `dst_slot` before writing hydrated
                        // PerSeq bytes into the slot from host memory.
                        self.engine.resident().sync_transfer_stream()?;
                        for (state_name, bytes) in &fetched_per_seq {
                            session.write_per_seq_slot_bytes(state_name, dst_slot, bytes)?;
                        }
                    }

                    total_dram_hits += dram_hits_turn;
                    total_nvme_hits += nvme_hits_turn;

                    let mut published_turn = 0usize;
                    let full_prompt_tokens = (prompt.len() / primary_tpp) * primary_tpp;
                    let first_logits = if !self.per_seq_states.is_empty()
                        && full_prompt_tokens > hydrated_tokens
                        && full_prompt_tokens < prompt.len()
                    {
                        // Ingest up to the exact full-page boundary first so PerSeq state can be
                        // published aligned with the last full KV page even when prompt.len() is
                        // not a multiple of tokens_per_page.
                        let _ = self
                            .ingest_prompt_chunks(
                                &mut lease,
                                &prompt[..full_prompt_tokens],
                                hydrated_tokens,
                            )
                            .map_err(verify_to_cuda_err)?;
                        if let Some(slot_id) = lease.slot_id() {
                            published_turn += publish_per_seq_snapshot(
                                session,
                                &resident,
                                &ns,
                                &self.per_seq_states,
                                slot_id,
                                &prompt[..full_prompt_tokens],
                                frame_size,
                            )?;
                        }
                        self.ingest_prompt_chunks(&mut lease, prompt, full_prompt_tokens)
                            .map_err(verify_to_cuda_err)?
                    } else {
                        let logits = self
                            .ingest_prompt_chunks(&mut lease, prompt, hydrated_tokens)
                            .map_err(verify_to_cuda_err)?;
                        if !self.per_seq_states.is_empty()
                            && prompt.len().is_multiple_of(primary_tpp)
                            && prompt.len() > hydrated_tokens
                            && let Some(slot_id) = lease.slot_id()
                        {
                            published_turn += publish_per_seq_snapshot(
                                session,
                                &resident,
                                &ns,
                                &self.per_seq_states,
                                slot_id,
                                prompt,
                                frame_size,
                            )?;
                        }
                        logits
                    };
                    let top5 = log_softmax_top_k(&first_logits, 5).map_err(verify_to_cuda_err)?;

                    // Seal newly completed full prompt pages directly in place in the VeriCache ledger.
                    published_turn += turn_pool
                        .seal_full_pages(session.ledger(), &mut lease, Some(compute_stream))
                        .map_err(CudaError::from)?;
                    let _ = turn_pool.poll(session.ledger()).map_err(CudaError::from)?;

                    // Generate turn output tokens.
                    let eos = self.bundle.tokenizer.eos_token_ids();
                    let mut output_tokens = Vec::with_capacity(max_output_tokens);
                    let mut filled_tokens = prompt.to_vec();
                    let mut cur_logits = first_logits.clone();
                    for step_idx in 0..max_output_tokens {
                        let tok = sample_from_logits(
                            &cur_logits,
                            sampling.temperature,
                            sampling.seed,
                            ((turn_idx as u64) << 32) | (step_idx as u64),
                        )
                        .map_err(verify_to_cuda_err)?;
                        output_tokens.push(tok);
                        if eos.contains(&tok) || step_idx + 1 == max_output_tokens {
                            break;
                        }
                        let pos = prompt.len() + step_idx;
                        let batch = self.build_single_token_batch(&[&lease], &[tok], &[pos as u32]);
                        let mut rows =
                            self.exec_batch_logits(&batch).map_err(verify_to_cuda_err)?;
                        lease
                            .advance_filled_tokens(&[tok])
                            .map_err(CudaError::from)?;
                        filled_tokens.push(tok);
                        if !self.per_seq_states.is_empty()
                            && filled_tokens.len().is_multiple_of(primary_tpp)
                            && let Some(slot_id) = lease.slot_id()
                        {
                            published_turn += publish_per_seq_snapshot(
                                session,
                                &resident,
                                &ns,
                                &self.per_seq_states,
                                slot_id,
                                &filled_tokens,
                                frame_size,
                            )?;
                        }
                        cur_logits = rows.pop().ok_or_else(|| {
                            CudaError::cuda_driver(
                                "exec_batch_logits",
                                "1 row",
                                "0 rows",
                                "missing logits row",
                            )
                        })?;
                    }

                    // Seal newly formed full pages across prompt + generated response.
                    published_turn += turn_pool
                        .seal_full_pages(session.ledger(), &mut lease, Some(compute_stream))
                        .map_err(CudaError::from)?;
                    total_published_chunks += published_turn;

                    // Record read watermark and retire in-flight seals before optional cascade.
                    let read_sync = session.ledger().record_compute_sync(compute_stream)?;
                    lease.record_read(session.ledger(), read_sync);
                    self.engine.primary_compute_stream().synchronize()?;
                    let _ = turn_pool.poll(session.ledger()).map_err(CudaError::from)?;

                    let wipe_pages = lease.page_table().to_vec();
                    let wipe_slot = lease.slot_id();
                    drop(lease);
                    let _ = turn_pool.poll(session.ledger()).map_err(CudaError::from)?;

                    if vc_cfg.evict_gpu_between_turns {
                        let total_gpu_pages = session.ledger().total_pages();
                        let _ = session.ledger().evict_cold(total_gpu_pages as usize)?;
                        let _ = turn_pool.poll(session.ledger()).map_err(CudaError::from)?;
                        let free_after = session.ledger().free_pages();
                        if free_after != total_gpu_pages {
                            return Err(CudaError::cuda_driver(
                                "evict_gpu_between_turns",
                                format!("all {total_gpu_pages} GPU pages evicted before VMM wipe"),
                                format!(
                                    "{free_after} free pages ({} still resident/pinned)",
                                    total_gpu_pages.saturating_sub(free_after)
                                ),
                                "refusing to zero GPU VMM pages while VeriCache frames remain pinned or un-evicted",
                            ));
                        }
                        resident.with_transfer_stream(|stream| {
                            if let Some(p) = resident.paged_pool() {
                                for &pid in &wipe_pages {
                                    p.zero_page_async(pid, stream)?;
                                }
                            }
                            if let Some(sid) = wipe_slot {
                                for state_name in &self.per_seq_states {
                                    if let Some(p) = resident.state(state_name) {
                                        p.zero_slot_async(sid, stream)?;
                                    }
                                }
                            }
                            stream.synchronize()
                        })?;
                    }

                    turn_outputs.push(RunTurnOutput {
                        turn_index: turn_idx,
                        prompt_len: prompt.len(),
                        hydrated_tokens,
                        dram_hit_pages: dram_hits_turn,
                        nvme_hit_pages: nvme_hits_turn,
                        published_pages: published_turn,
                        output_tokens,
                        first_step_top5_ids: top5.top_ids,
                        first_step_top5_logprobs: top5.top_logprobs,
                        first_step_logits: first_logits,
                    });
                }
                Ok(())
            })
            .map_err(map_cuda_err)?;

        Ok(MultiTurnVeriCacheReport {
            frame_size_bytes: frame_size,
            dram_frames: vc_cfg.dram_frames,
            nvme_frames: if vc_cfg.nvme_dir.is_some() {
                vc_cfg.nvme_frames
            } else {
                0
            },
            total_dram_hits,
            total_nvme_hits,
            total_published_chunks,
            turns: turn_outputs,
        })
    }

    fn check_context_fit(&self, required_len: usize) -> Result<(), VerifyError> {
        if required_len > self.max_context_tokens {
            return Err(VerifyError::caller_api(
                "context_length",
                format!("<= max_context_tokens ({})", self.max_context_tokens),
                required_len.to_string(),
                "sequence length exceeds model max_context_tokens",
            ));
        }
        Ok(())
    }

    fn ingest_prompt_chunks(
        &mut self,
        lease: &mut Lease,
        prompt: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>, VerifyError> {
        if start_pos >= prompt.len() {
            return Err(VerifyError::caller_api(
                "ingest_prompt_chunks",
                format!("start_pos < prompt.len() ({})", prompt.len()),
                start_pos.to_string(),
                "at least one prompt token must be ingested to produce next-token logits",
            ));
        }
        let max_chunk = self.bundle.max_batch_tokens.max(1);
        let mut cursor = start_pos;
        let mut last_logits = Vec::new();
        while cursor < prompt.len() {
            let end = (cursor + max_chunk).min(prompt.len());
            let batch = self.build_single_prompt_batch(lease, &prompt[cursor..end], cursor);
            let mut rows = self.exec_batch_logits(&batch)?;
            lease
                .advance_filled_tokens(&prompt[cursor..end])
                .map_err(map_pool_err)?;
            last_logits = rows.pop().ok_or_else(|| {
                VerifyError::cuda_driver(
                    "ingest_prompt_chunks",
                    "1 logits row",
                    "0 rows",
                    "missing logits row after prompt chunk",
                )
            })?;
            cursor = end;
        }
        Ok(last_logits)
    }

    fn build_single_prompt_batch(
        &self,
        lease: &Lease,
        chunk: &[u32],
        start_pos: usize,
    ) -> StepBatch {
        let len = chunk.len();
        let positions: Vec<u32> = (start_pos..start_pos + len).map(|p| p as u32).collect();
        let mut page_tables = BTreeMap::new();
        for (state_name, _) in &self.paged_states {
            page_tables.insert(
                state_name.clone(),
                pack_page_tables(&[lease.page_table()], self.max_pages_per_seq),
            );
        }
        let mut slot_ids = BTreeMap::new();
        if let Some(sid) = lease.slot_id() {
            for state_name in &self.per_seq_states {
                slot_ids.insert(state_name.clone(), vec![sid]);
            }
        }
        StepBatch {
            tokens: chunk.to_vec(),
            positions,
            token_seq_indices: vec![0; len],
            seq_lens: vec![(start_pos + len) as u32],
            query_lens: vec![len as u32],
            page_tables,
            slot_ids,
        }
    }

    fn build_multi_prompt_batch(&self, leases: &[&Lease], chunks: &[(&[u32], usize)]) -> StepBatch {
        let mut tokens = Vec::new();
        let mut positions = Vec::new();
        let mut token_seq_indices = Vec::new();
        let mut seq_lens = Vec::with_capacity(leases.len());
        let mut query_lens = Vec::with_capacity(leases.len());

        for (seq_idx, &(chunk, start_pos)) in chunks.iter().enumerate() {
            tokens.extend_from_slice(chunk);
            for offset in 0..chunk.len() {
                positions.push((start_pos + offset) as u32);
                token_seq_indices.push(seq_idx as u32);
            }
            seq_lens.push((start_pos + chunk.len()) as u32);
            query_lens.push(chunk.len() as u32);
        }

        let pt_refs: Vec<&[u32]> = leases.iter().map(|l| l.page_table()).collect();
        let mut page_tables = BTreeMap::new();
        for (state_name, _) in &self.paged_states {
            page_tables.insert(
                state_name.clone(),
                pack_page_tables(&pt_refs, self.max_pages_per_seq),
            );
        }
        let mut slot_ids = BTreeMap::new();
        if !self.per_seq_states.is_empty() {
            let sids: Vec<u32> = leases.iter().filter_map(|l| l.slot_id()).collect();
            for state_name in &self.per_seq_states {
                slot_ids.insert(state_name.clone(), sids.clone());
            }
        }

        StepBatch {
            tokens,
            positions,
            token_seq_indices,
            seq_lens,
            query_lens,
            page_tables,
            slot_ids,
        }
    }

    fn build_single_token_batch(
        &self,
        leases: &[&Lease],
        tokens: &[u32],
        positions: &[u32],
    ) -> StepBatch {
        let n = leases.len();
        let pt_refs: Vec<&[u32]> = leases.iter().map(|l| l.page_table()).collect();
        let mut page_tables = BTreeMap::new();
        for (state_name, _) in &self.paged_states {
            page_tables.insert(
                state_name.clone(),
                pack_page_tables(&pt_refs, self.max_pages_per_seq),
            );
        }
        let mut slot_ids = BTreeMap::new();
        if !self.per_seq_states.is_empty() {
            let sids: Vec<u32> = leases.iter().filter_map(|l| l.slot_id()).collect();
            for state_name in &self.per_seq_states {
                slot_ids.insert(state_name.clone(), sids.clone());
            }
        }
        StepBatch {
            tokens: tokens.to_vec(),
            positions: positions.to_vec(),
            token_seq_indices: (0..n as u32).collect(),
            seq_lens: positions.iter().map(|&p| p + 1).collect(),
            query_lens: vec![1; n],
            page_tables,
            slot_ids,
        }
    }

    fn exec_batch_logits(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, VerifyError> {
        let mut staged = StepInputs::default();
        let dispatch = self.bundle.package.plan_step(batch, &mut staged);
        for (buf_name, payload) in &staged.buffers {
            self.engine
                .stage_input(buf_name, payload)
                .map_err(map_cuda_err)?;
        }
        let prog = self
            .engine
            .program_handle(&dispatch.program_name)
            .map_err(map_cuda_err)?;
        let pending = self
            .engine
            .enqueue(prog, &staged.vars)
            .map_err(map_cuda_err)?;
        self.engine.synchronize(pending).map_err(map_cuda_err)?;
        self.read_logits_for_batch(batch, &staged.vars)
    }

    fn read_logits_for_batch(
        &self,
        batch: &StepBatch,
        vars: &BTreeMap<String, u64>,
    ) -> Result<Vec<Vec<f32>>, VerifyError> {
        let decl = self
            .engine
            .active_graph()
            .buffers
            .get(&self.logits_buf_name)
            .ok_or_else(|| {
                VerifyError::verify(
                    format!("buffers.{}", self.logits_buf_name),
                    "declared logits buffer",
                    "missing",
                    "logits buffer absent from active graph",
                )
            })?;
        let active_bytes = decl.size_bytes.eval(vars).map_err(|err| {
            VerifyError::verify(
                format!("buffers.{}.size_bytes", self.logits_buf_name),
                "evaluatable active byte count",
                err.clone(),
                err,
            )
        })? as usize;
        let mut raw = vec![0u8; active_bytes];
        self.engine
            .read_output(&self.logits_buf_name, &mut raw)
            .map_err(map_cuda_err)?;
        let all_f32 = bytes_to_f32_vec(&raw, self.logits_dtype)?;
        let v = self.bundle.tokenizer.vocab_size();
        if v == 0 || !all_f32.len().is_multiple_of(v) {
            return Err(VerifyError::verify(
                format!("buffers.{}", self.logits_buf_name),
                format!("multiple of vocab_size ({v})"),
                all_f32.len().to_string(),
                "logits element count is not a multiple of vocab_size",
            ));
        }
        let total_rows = all_f32.len() / v;
        let num_seqs = batch.seq_lens.len();
        let num_toks = batch.tokens.len();

        let mut per_seq = Vec::with_capacity(num_seqs);
        if total_rows == num_seqs {
            for s in 0..num_seqs {
                per_seq.push(all_f32[s * v..(s + 1) * v].to_vec());
            }
        } else if total_rows == num_toks {
            let mut acc = 0usize;
            for &ql in &batch.query_lens {
                let q = ql as usize;
                if q == 0 || acc + q > total_rows {
                    return Err(VerifyError::caller_api(
                        "StepBatch.query_lens",
                        format!("positive query lengths summing to {total_rows}"),
                        format!("{:?}", batch.query_lens),
                        "invalid query_lens for per-token logits indexing",
                    ));
                }
                let row_idx = acc + q - 1;
                per_seq.push(all_f32[row_idx * v..(row_idx + 1) * v].to_vec());
                acc += q;
            }
        } else {
            return Err(VerifyError::verify(
                format!("buffers.{}", self.logits_buf_name),
                format!("rows == seqs ({num_seqs}) or rows == tokens ({num_toks})"),
                total_rows.to_string(),
                "logits output row count matches neither seqs nor tokens",
            ));
        }
        Ok(per_seq)
    }

    fn plan_window_end(
        &self,
        ledger: &dyn PageLedger,
        start: usize,
        required_lens: &[usize],
        desired_bs: usize,
    ) -> Result<usize, VerifyError> {
        let stats = self.pool.stats(ledger);
        let cap_seqs = desired_bs
            .max(1)
            .min(self.bundle.max_batch_seqs.max(1))
            .min(if self.per_seq_states.is_empty() {
                usize::MAX
            } else {
                stats.free_slots
            });
        if cap_seqs == 0 {
            return Err(VerifyError::caller_api(
                "per_seq_slots",
                ">= 1 free per-sequence slot",
                format!(
                    "0 free slots ({} usable, {} quarantined)",
                    stats.usable_slots, stats.quarantined_slots
                ),
                "insufficient GPU PerSeq state slots to execute sequence; increase per_seq_slots",
            ));
        }
        let free_pages = stats.free_pages;
        let tpp = self
            .paged_states
            .first()
            .map(|&(_, t)| t as usize)
            .unwrap_or(1);

        let mut pages_used = 0usize;
        let mut end = start;
        while end < required_lens.len() && (end - start) < cap_seqs {
            let req_len = required_lens[end];
            self.check_context_fit(req_len)?;
            let need_pages = if self.paged_states.is_empty() {
                0
            } else {
                req_len.div_ceil(tpp)
            };
            if pages_used + need_pages > free_pages {
                if end == start {
                    return Err(VerifyError::caller_api(
                        "kv_pool_pages",
                        format!(">= {need_pages} pages for sequence length {req_len}"),
                        format!("{free_pages} free pages"),
                        "insufficient GPU state pool pages to execute sequence; increase --kv-pool-pages",
                    ));
                }
                break;
            }
            pages_used += need_pages;
            end += 1;
        }
        Ok(end)
    }

    /// Prefills `prompts` into `leases` from position 0, greedily packing consecutive prompts
    /// whose combined token length fits in `max_batch_tokens` into multi-sequence prefill steps
    /// when `batch_size > 1`, while keeping `batch_size <= 1` strictly single-sequence.
    fn prefill_window_packed(
        &mut self,
        leases: &mut [Lease],
        prompts: &[&[u32]],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, CudaError> {
        let mut rows = Vec::with_capacity(prompts.len());
        let max_bt = self.bundle.max_batch_tokens;
        if batch_size <= 1 {
            for (local, lease) in leases.iter_mut().enumerate().take(prompts.len()) {
                let logits0 = self
                    .ingest_prompt_chunks(lease, prompts[local], 0)
                    .map_err(verify_to_cuda_err)?;
                rows.push(logits0);
            }
            return Ok(rows);
        }

        let mut idx = 0usize;
        while idx < prompts.len() {
            if prompts[idx].len() > max_bt {
                let logits0 = self
                    .ingest_prompt_chunks(&mut leases[idx], prompts[idx], 0)
                    .map_err(verify_to_cuda_err)?;
                rows.push(logits0);
                idx += 1;
                continue;
            }
            let mut end = idx;
            let mut sum_toks = 0usize;
            while end < prompts.len()
                && (end - idx) < batch_size
                && sum_toks.saturating_add(prompts[end].len()) <= max_bt
            {
                sum_toks += prompts[end].len();
                end += 1;
            }
            if end - idx > 1 {
                let lease_refs: Vec<&Lease> = leases[idx..end].iter().collect();
                let chunks: Vec<(&[u32], usize)> =
                    prompts[idx..end].iter().map(|&p| (p, 0)).collect();
                let batch = self.build_multi_prompt_batch(&lease_refs, &chunks);
                let batch_rows = self.exec_batch_logits(&batch).map_err(verify_to_cuda_err)?;
                for local in idx..end {
                    leases[local]
                        .advance_filled_tokens(prompts[local])
                        .map_err(CudaError::from)?;
                }
                rows.extend(batch_rows);
            } else {
                let logits0 = self
                    .ingest_prompt_chunks(&mut leases[idx], prompts[idx], 0)
                    .map_err(verify_to_cuda_err)?;
                rows.push(logits0);
            }
            idx = end;
        }
        Ok(rows)
    }
}

impl LogitsSide for GpuModelSide<'_> {
    fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    fn vocab_size(&self) -> usize {
        self.bundle.tokenizer.vocab_size()
    }

    fn eos_token_ids(&self) -> &[u32] {
        self.bundle.tokenizer.eos_token_ids()
    }

    fn generate_batch(
        &mut self,
        prompts: &[&[u32]],
        max_output_tokens: &[usize],
        sampling: &RecordSampling,
        batch_size: usize,
        top_k: usize,
    ) -> Result<Vec<GeneratedTrajectory>, VerifyError> {
        if prompts.len() != max_output_tokens.len() {
            return Err(VerifyError::caller_api(
                "generate_batch",
                "prompts.len() == max_output_tokens.len()",
                format!(
                    "prompts={}, max_out={}",
                    prompts.len(),
                    max_output_tokens.len()
                ),
                "mismatched slice lengths",
            ));
        }
        let req_lens: Vec<usize> = prompts
            .iter()
            .zip(max_output_tokens.iter())
            .map(|(p, &m)| p.len().saturating_add(m))
            .collect();
        let eos: Vec<u32> = self.bundle.tokenizer.eos_token_ids().to_vec();

        let resident = self.engine.resident_arc();
        let mut results: Vec<Option<GeneratedTrajectory>> = vec![None; prompts.len()];
        resident
            .with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
                let mut cursor = 0usize;
                while cursor < prompts.len() {
                    let win_end = self
                        .plan_window_end(session.ledger_ref(), cursor, &req_lens, batch_size)
                        .map_err(verify_to_cuda_err)?;
                    let win_len = win_end - cursor;

                    let mut leases = Vec::with_capacity(win_len);
                    let mut outputs: Vec<Vec<u32>> = vec![Vec::new(); win_len];
                    let mut steps_vec: Vec<Vec<makos_verify::TopKStep>> = vec![Vec::new(); win_len];
                    let mut done = vec![false; win_len];
                    let mut next_tok = vec![0u32; win_len];
                    let mut next_pos = vec![0u32; win_len];

                    for local in 0..win_len {
                        let global = cursor + local;
                        let (lease, plan) = self
                            .pool
                            .lease(session.ledger(), req_lens[global])
                            .map_err(CudaError::from)?;
                        self.engine.apply_copy_plan_async(&plan)?;
                        leases.push(lease);
                    }

                    let win_prompts = &prompts[cursor..win_end];
                    let first_logits_rows =
                        self.prefill_window_packed(&mut leases, win_prompts, batch_size)?;

                    for (local, logits0) in first_logits_rows.into_iter().enumerate() {
                        let global = cursor + local;
                        let top0 =
                            log_softmax_top_k(&logits0, top_k).map_err(verify_to_cuda_err)?;
                        let tok0 = sample_from_logits(
                            &logits0,
                            sampling.temperature,
                            sampling.seed,
                            (global as u64) << 32,
                        )
                        .map_err(verify_to_cuda_err)?;
                        steps_vec[local].push(top0);
                        outputs[local].push(tok0);
                        next_tok[local] = tok0;
                        next_pos[local] = prompts[global].len() as u32;
                        if eos.contains(&tok0) || max_output_tokens[global] <= 1 {
                            done[local] = true;
                        }
                    }

                    let mut step_idx = 1usize;
                    loop {
                        let active: Vec<usize> = (0..win_len).filter(|&i| !done[i]).collect();
                        if active.is_empty() {
                            break;
                        }
                        let active_leases: Vec<&Lease> =
                            active.iter().map(|&i| &leases[i]).collect();
                        let active_toks: Vec<u32> = active.iter().map(|&i| next_tok[i]).collect();
                        let active_pos: Vec<u32> = active.iter().map(|&i| next_pos[i]).collect();

                        let batch = self.build_single_token_batch(
                            &active_leases,
                            &active_toks,
                            &active_pos,
                        );
                        let logits_rows =
                            self.exec_batch_logits(&batch).map_err(verify_to_cuda_err)?;

                        for (row_idx, &local) in active.iter().enumerate() {
                            let global = cursor + local;
                            let fed_tok = next_tok[local];
                            leases[local]
                                .advance_filled_tokens(&[fed_tok])
                                .map_err(CudaError::from)?;
                            let logits = &logits_rows[row_idx];
                            let top =
                                log_softmax_top_k(logits, top_k).map_err(verify_to_cuda_err)?;
                            let tok = sample_from_logits(
                                logits,
                                sampling.temperature,
                                sampling.seed,
                                ((global as u64) << 32) | (step_idx as u64),
                            )
                            .map_err(verify_to_cuda_err)?;
                            steps_vec[local].push(top);
                            outputs[local].push(tok);
                            next_tok[local] = tok;
                            next_pos[local] += 1;
                            if eos.contains(&tok)
                                || outputs[local].len() >= max_output_tokens[global]
                            {
                                done[local] = true;
                            }
                        }
                        step_idx += 1;
                    }

                    drop(leases);
                    let _ = self.pool.poll(session.ledger()).map_err(CudaError::from)?;
                    for local in 0..win_len {
                        results[cursor + local] = Some(GeneratedTrajectory {
                            output_tokens: std::mem::take(&mut outputs[local]),
                            steps: std::mem::take(&mut steps_vec[local]),
                        });
                    }
                    cursor = win_end;
                }
                Ok(())
            })
            .map_err(map_cuda_err)?;

        results
            .into_iter()
            .map(|opt| {
                opt.ok_or_else(|| {
                    VerifyError::cuda_driver(
                        "generate_batch",
                        "populated trajectory",
                        "None",
                        "internal error: missing trajectory entry",
                    )
                })
            })
            .collect()
    }

    fn teacher_force_batch(
        &mut self,
        items: &[TeacherForceItem<'_>],
        batch_size: usize,
        top_k: usize,
    ) -> Result<Vec<TeacherForceResult>, VerifyError> {
        let req_lens: Vec<usize> = items
            .iter()
            .map(|it| it.prompt.len().saturating_add(it.output.len()))
            .collect();

        let resident = self.engine.resident_arc();
        let mut results: Vec<Option<TeacherForceResult>> = vec![None; items.len()];
        resident
            .with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
                let mut cursor = 0usize;
                while cursor < items.len() {
                    let win_end = self
                        .plan_window_end(session.ledger_ref(), cursor, &req_lens, batch_size)
                        .map_err(verify_to_cuda_err)?;
                    let win_len = win_end - cursor;

                    let mut leases = Vec::with_capacity(win_len);
                    let mut steps_vec: Vec<Vec<makos_verify::TeacherForceStep>> =
                        vec![Vec::new(); win_len];

                    for local in 0..win_len {
                        let global = cursor + local;
                        let (lease, plan) = self
                            .pool
                            .lease(session.ledger(), req_lens[global])
                            .map_err(CudaError::from)?;
                        self.engine.apply_copy_plan_async(&plan)?;
                        leases.push(lease);
                    }

                    let win_prompts: Vec<&[u32]> =
                        items[cursor..win_end].iter().map(|it| it.prompt).collect();
                    let first_logits_rows =
                        self.prefill_window_packed(&mut leases, &win_prompts, batch_size)?;

                    for (local, logits0) in first_logits_rows.into_iter().enumerate() {
                        let item = &items[cursor + local];
                        steps_vec[local].push(
                            log_softmax_teacher_force(&logits0, &item.reference_top_ids[0], top_k)
                                .map_err(verify_to_cuda_err)?,
                        );
                    }

                    let max_steps = items[cursor..win_end]
                        .iter()
                        .map(|it| it.output.len())
                        .max()
                        .unwrap_or(0);
                    for step_idx in 1..max_steps {
                        let active: Vec<usize> = (0..win_len)
                            .filter(|&local| step_idx < items[cursor + local].output.len())
                            .collect();
                        if active.is_empty() {
                            break;
                        }
                        let active_leases: Vec<&Lease> =
                            active.iter().map(|&i| &leases[i]).collect();
                        let active_toks: Vec<u32> = active
                            .iter()
                            .map(|&i| items[cursor + i].output[step_idx - 1])
                            .collect();
                        let active_pos: Vec<u32> = active
                            .iter()
                            .map(|&i| (items[cursor + i].prompt.len() + step_idx - 1) as u32)
                            .collect();

                        let batch = self.build_single_token_batch(
                            &active_leases,
                            &active_toks,
                            &active_pos,
                        );
                        let logits_rows =
                            self.exec_batch_logits(&batch).map_err(verify_to_cuda_err)?;

                        for (row_idx, &local) in active.iter().enumerate() {
                            let global = cursor + local;
                            let fed_tok = items[global].output[step_idx - 1];
                            leases[local]
                                .advance_filled_tokens(&[fed_tok])
                                .map_err(CudaError::from)?;
                            steps_vec[local].push(
                                log_softmax_teacher_force(
                                    &logits_rows[row_idx],
                                    &items[global].reference_top_ids[step_idx],
                                    top_k,
                                )
                                .map_err(verify_to_cuda_err)?,
                            );
                        }
                    }

                    drop(leases);
                    let _ = self.pool.poll(session.ledger()).map_err(CudaError::from)?;
                    for local in 0..win_len {
                        results[cursor + local] = Some(TeacherForceResult {
                            steps: std::mem::take(&mut steps_vec[local]),
                        });
                    }
                    cursor = win_end;
                }
                Ok(())
            })
            .map_err(map_cuda_err)?;

        results
            .into_iter()
            .map(|opt| {
                opt.ok_or_else(|| {
                    VerifyError::cuda_driver(
                        "teacher_force_batch",
                        "populated TeacherForceResult",
                        "None",
                        "internal error: missing teacher-force entry",
                    )
                })
            })
            .collect()
    }

    fn eval_raw_logits_batch(
        &mut self,
        prompts: &[&[u32]],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, VerifyError> {
        let req_lens: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
        let resident = self.engine.resident_arc();
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(prompts.len());
        resident
            .with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
                let mut cursor = 0usize;
                while cursor < prompts.len() {
                    let win_end = self
                        .plan_window_end(session.ledger_ref(), cursor, &req_lens, batch_size)
                        .map_err(verify_to_cuda_err)?;
                    let win_prompts = &prompts[cursor..win_end];

                    let mut leases = Vec::with_capacity(win_prompts.len());
                    for &p in win_prompts {
                        let (lease, plan) = self
                            .pool
                            .lease(session.ledger(), p.len())
                            .map_err(CudaError::from)?;
                        self.engine.apply_copy_plan_async(&plan)?;
                        leases.push(lease);
                    }

                    let rows = self.prefill_window_packed(&mut leases, win_prompts, batch_size)?;
                    out.extend(rows);

                    drop(leases);
                    let _ = self.pool.poll(session.ledger()).map_err(CudaError::from)?;
                    cursor = win_end;
                }
                Ok(())
            })
            .map_err(map_cuda_err)?;
        Ok(out)
    }

    fn eval_step_raw_logits_batch(
        &mut self,
        items: &[(&[u32], u32)],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, VerifyError> {
        let req_lens: Vec<usize> = items
            .iter()
            .map(|(p, _)| p.len().saturating_add(1))
            .collect();
        let resident = self.engine.resident_arc();
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(items.len());
        resident
            .with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
                let mut cursor = 0usize;
                while cursor < items.len() {
                    let win_end = self
                        .plan_window_end(session.ledger_ref(), cursor, &req_lens, batch_size)
                        .map_err(verify_to_cuda_err)?;
                    let win_items = &items[cursor..win_end];

                    let mut leases = Vec::with_capacity(win_items.len());
                    let mut dec_toks = Vec::with_capacity(win_items.len());
                    let mut dec_pos = Vec::with_capacity(win_items.len());
                    for &(prefix, tok) in win_items {
                        let (mut lease, plan) = self
                            .pool
                            .lease(session.ledger(), prefix.len().saturating_add(1))
                            .map_err(CudaError::from)?;
                        self.engine.apply_copy_plan_async(&plan)?;
                        // Isolate single-token decode invariance by populating each prefix at bs=1.
                        let _ = self
                            .ingest_prompt_chunks(&mut lease, prefix, 0)
                            .map_err(verify_to_cuda_err)?;
                        leases.push(lease);
                        dec_toks.push(tok);
                        dec_pos.push(prefix.len() as u32);
                    }

                    let lease_refs: Vec<&Lease> = leases.iter().collect();
                    let batch = self.build_single_token_batch(&lease_refs, &dec_toks, &dec_pos);
                    let rows = self.exec_batch_logits(&batch).map_err(verify_to_cuda_err)?;
                    out.extend(rows);

                    drop(leases);
                    let _ = self.pool.poll(session.ledger()).map_err(CudaError::from)?;
                    cursor = win_end;
                }
                Ok(())
            })
            .map_err(map_cuda_err)?;
        Ok(out)
    }
}

/// Packs per-sequence page tables into a contiguous `[seqs, max_pages_per_seq]` buffer.
pub fn pack_page_tables(tables: &[&[u32]], max_pages_per_seq: usize) -> Vec<u32> {
    let mut flat = vec![0u32; tables.len() * max_pages_per_seq];
    for (seq_idx, pt) in tables.iter().enumerate() {
        let count = pt.len().min(max_pages_per_seq);
        flat[seq_idx * max_pages_per_seq..seq_idx * max_pages_per_seq + count]
            .copy_from_slice(&pt[..count]);
    }
    flat
}

/// Decodes little-endian `F32`, `BF16`, or `F16` bytes into `Vec<f32>`.
pub fn bytes_to_f32_vec(raw: &[u8], dtype: DType) -> Result<Vec<f32>, VerifyError> {
    match dtype {
        DType::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(VerifyError::verify(
                    "bytes_to_f32_vec",
                    "multiple of 4 bytes",
                    raw.len().to_string(),
                    "unaligned F32 buffer length",
                ));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        }
        DType::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(VerifyError::verify(
                    "bytes_to_f32_vec",
                    "multiple of 2 bytes",
                    raw.len().to_string(),
                    "unaligned BF16 buffer length",
                ));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect())
        }
        DType::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(VerifyError::verify(
                    "bytes_to_f32_vec",
                    "multiple of 2 bytes",
                    raw.len().to_string(),
                    "unaligned F16 buffer length",
                ));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                .collect())
        }
        other => Err(VerifyError::verify(
            "bytes_to_f32_vec",
            "F32, BF16, or F16",
            format!("{other:?}"),
            "unsupported floating-point buffer dtype",
        )),
    }
}

type SlotKeyGroup = (String, Vec<vericache::ObjectKey>);

#[allow(clippy::too_many_arguments)]
fn probe_cached_prefix(
    session: &ResidentCacheSession<'_, '_, '_>,
    resident: &makos_cuda::ResidentResources,
    ns: &KeyNamespace,
    per_seq_states: &[String],
    prompt: &[u32],
    max_pages: usize,
    tpp: usize,
    frame_size: usize,
) -> Result<(usize, Vec<SlotKeyGroup>), CudaError> {
    if max_pages == 0 {
        return Ok((0, Vec::new()));
    }

    let mut hasher = PrefixHasher::new();
    let mut digests = Vec::with_capacity(max_pages);
    let mut merged_keys = Vec::with_capacity(max_pages);
    for p in 0..max_pages {
        hasher.update_tokens(&prompt[p * tpp..(p + 1) * tpp]);
        let digest = hasher.digest();
        digests.push(digest);
        merged_keys.push(ns.derive_full_page_key(digest, p as u64));
    }

    // Find the longest contiguous merged-frame prefix cached locally.
    let probes = session.probe_local(&merged_keys);
    let mut min_contiguous_pages = 0usize;
    for loc in probes {
        if loc.is_some() {
            min_contiguous_pages += 1;
        } else {
            break;
        }
    }

    // If PerSeq states exist, walk down from `min_contiguous_pages` to find the longest prefix
    // that also has a cached PerSeq snapshot at exact `pages * tpp`.
    let mut final_pages = min_contiguous_pages;
    let mut final_slot_keys = Vec::new();
    if !per_seq_states.is_empty() {
        final_pages = 0;
        for cand_pages in (1..=min_contiguous_pages).rev() {
            let tok_len = (cand_pages * tpp) as u64;
            let digest = digests[cand_pages - 1];
            let mut all_present = true;
            let mut candidate_slot_keys = Vec::with_capacity(per_seq_states.len());
            for state_name in per_seq_states {
                let pool_ref = resident.state(state_name).ok_or_else(|| {
                    CudaError::caller_api(state_name, "resident state", "missing", "state missing")
                })?;
                let (_, slot_bytes) = pool_ref.slot_span(1)?;
                let ks = ns
                    .chunk_keys_for_per_seq_slot(
                        state_name,
                        digest,
                        tok_len,
                        slot_bytes as u64,
                        frame_size,
                    )
                    .map_err(CudaError::from)?;
                let slot_probes = session.probe_local(&ks);
                if slot_probes.iter().all(|loc| loc.is_some()) {
                    candidate_slot_keys.push((state_name.clone(), ks));
                } else {
                    all_present = false;
                    break;
                }
            }
            if all_present {
                final_pages = cand_pages;
                final_slot_keys = candidate_slot_keys;
                break;
            }
        }
    }

    Ok((final_pages, final_slot_keys))
}

pub(crate) fn map_cuda_err(err: CudaError) -> VerifyError {
    VerifyError::new(
        err.category,
        err.subject,
        err.expected,
        err.actual,
        err.message,
    )
}

pub(crate) fn map_pool_err<E: std::fmt::Display>(err: E) -> VerifyError {
    VerifyError::caller_api(
        "state_pool",
        "valid Pool operation",
        "PoolError",
        err.to_string(),
    )
}

fn publish_per_seq_snapshot(
    session: &mut ResidentCacheSession<'_, '_, '_>,
    resident: &makos_cuda::ResidentResources,
    ns: &KeyNamespace,
    per_seq_states: &[String],
    slot_id: u32,
    tokens: &[u32],
    frame_size: usize,
) -> Result<usize, CudaError> {
    let exact_digest = PrefixHasher::digest_of(tokens);
    let mut published = 0usize;
    for state_name in per_seq_states {
        let pool_ref = resident.state(state_name).ok_or_else(|| {
            CudaError::caller_api(
                state_name,
                "resident state",
                "missing",
                "state pool missing",
            )
        })?;
        let (_, slot_bytes) = pool_ref.slot_span(slot_id)?;
        let ks = ns
            .chunk_keys_for_per_seq_slot(
                state_name,
                exact_digest,
                tokens.len() as u64,
                slot_bytes as u64,
                frame_size,
            )
            .map_err(CudaError::from)?;
        published += session.publish_per_seq_slot(state_name, slot_id, &ks)?;
    }
    Ok(published)
}

fn verify_to_cuda_err(err: VerifyError) -> CudaError {
    CudaError::new(
        err.category,
        err.subject,
        err.expected,
        err.actual,
        err.message,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use makos_verify::f32_to_bf16;

    #[test]
    fn pack_page_tables_pads_and_truncates_deterministically() {
        let t0 = [10u32, 11];
        let t1 = [20u32, 21, 22, 23];
        let packed = pack_page_tables(&[&t0, &t1], 3);
        assert_eq!(packed, vec![10, 11, 0, 20, 21, 22]);
    }

    #[test]
    fn bytes_to_f32_vec_decodes_supported_dtypes_and_rejects_bad_lengths() {
        let f32_bytes: Vec<u8> = [1.5f32, -2.25f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(
            bytes_to_f32_vec(&f32_bytes, DType::F32).unwrap(),
            vec![1.5, -2.25]
        );
        assert!(bytes_to_f32_vec(&[0u8; 3], DType::F32).is_err());

        let bf16_bytes: Vec<u8> = [f32_to_bf16(3.0), f32_to_bf16(-0.5)]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(
            bytes_to_f32_vec(&bf16_bytes, DType::BF16).unwrap(),
            vec![3.0, -0.5]
        );
        assert!(bytes_to_f32_vec(&[0u8; 1], DType::BF16).is_err());

        // IEEE-754 F16 1.0 = 0x3C00, -2.0 = 0xC000.
        let f16_bytes: Vec<u8> = [0x3C00u16, 0xC000u16]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(
            bytes_to_f32_vec(&f16_bytes, DType::F16).unwrap(),
            vec![1.0, -2.0]
        );
        assert!(bytes_to_f32_vec(&[0u8; 3], DType::F16).is_err());
        assert!(bytes_to_f32_vec(&[0u8; 4], DType::U32).is_err());
    }
}
