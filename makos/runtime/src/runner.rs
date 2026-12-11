//! Model-agnostic GPU execution runner with cached flat engine handles and zero-allocation
//! steady-state decode scratch buffers.

use std::collections::{BTreeMap, BTreeSet};

use makos_contract::{
    GraphRoleBindings, OutputRole, SamplingParams, ServingBindings, StepBatch, StepDispatch,
    StepInputs, log_softmax_top_k, sample_from_logits_with_params,
};
use makos_cuda::{
    BufferHandle, CacheSession, CacheSessionConfig, CudaContext, Engine, EngineConfig,
    ProgramHandle, RankAssignment, StatePoolCapacity, VarHandle,
};
use makos_pool::{Lease, NULL_SLOT_ID, Pool, VeriCache};
use makos_step::{
    Access, BufferDecl, BufferKind, CallArg, DType, Diagnostic, ProgramKind, StepGraph,
    VerifiedStepGraph, bf16_to_f32, f16_to_f32, sha256_hex, verify,
};
use makos_weights::SafetensorsDir;

use crate::ModelRuntimeBundle;
use crate::state_layout::StateRuntimeLayout;
use crate::vericache::RunTurnOutput;

/// Optional CUDA Graph shape bucketing configuration for pure single-token autoregressive steps.
///
/// When `single_token_batch_buckets` is non-empty, single-token steps whose sequence count `n`
/// falls within the configured buckets are padded to the smallest bucket `B >= n` using an
/// isolated padding page (and `NULL_SLOT_ID = 0` for `PerSeq` states), keeping captured CUDA
/// Graph counts bounded without mutating any live request state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShapeBucketingConfig {
    pub single_token_batch_buckets: Vec<usize>,
}

impl ShapeBucketingConfig {
    /// Selects the smallest configured bucket `B` satisfying `actual_seqs <= B <= max_batch_seqs`.
    #[must_use]
    pub fn select_bucket(&self, actual_seqs: usize, max_batch_seqs: usize) -> Option<usize> {
        if actual_seqs == 0 || self.single_token_batch_buckets.is_empty() {
            return None;
        }
        self.single_token_batch_buckets
            .iter()
            .copied()
            .filter(|&b| b >= actual_seqs && b <= max_batch_seqs)
            .min()
    }
}

struct SampledTokensBinding {
    buf_name: String,
    handle: BufferHandle,
    decl: BufferDecl,
    programs: BTreeSet<String>,
}

struct HotPathCache {
    graph_gen: u64,
    logits_handle: BufferHandle,
    logits_decl: BufferDecl,
    sampled_tokens: Option<SampledTokensBinding>,
    program_handles: BTreeMap<String, ProgramHandle>,
    input_handles: BTreeMap<String, BufferHandle>,
    var_handles: BTreeMap<String, VarHandle>,
    var_names: Vec<String>,
    var_vals_buf: Vec<u64>,
    staged_inputs: StepInputs,
    staged_vars: Vec<(VarHandle, u64)>,
    last_program_name: String,
    logits_raw: Vec<u8>,
    logits_f32: Vec<f32>,
    sampled_tokens_raw: Vec<u8>,
}

fn eval_buffer_bytes(
    decl: &BufferDecl,
    var_names: &[String],
    vars: &BTreeMap<String, u64>,
    scratch_vals: &mut Vec<u64>,
) -> Result<usize, Diagnostic> {
    scratch_vals.clear();
    scratch_vals.reserve(var_names.len());
    for name in var_names {
        let val = vars.get(name).copied().unwrap_or(0);
        scratch_vals.push(val);
    }
    let bytes = decl.eval_bytes(scratch_vals).map_err(|err| {
        Diagnostic::verify(
            format!("buffers.{}.shape", decl.name),
            "evaluatable active byte count",
            err.to_string(),
            err.to_string(),
        )
    })?;
    Ok(bytes as usize)
}

fn discover_sampled_tokens_binding(
    graph: &StepGraph,
    serving: &ServingBindings,
) -> Option<(String, BufferDecl, BTreeSet<String>)> {
    let buf_name = serving.outputs.get(&OutputRole::SampledTokens)?;
    let buf_id = graph.buf_id(buf_name)?;
    let decl = graph.buf(buf_id)?;
    if !matches!(decl.kind, BufferKind::Io(Access::Out | Access::InOut))
        || !matches!(decl.dtype, DType::U32 | DType::I32)
    {
        return None;
    }

    let mut writers = BTreeSet::new();
    for prog in &graph.programs {
        if !matches!(prog.kind, ProgramKind::Step { .. }) {
            continue;
        }
        let writes_buf = prog.calls.iter().any(|call| {
            let Some(op_decl) = graph.op(call.op) else {
                return false;
            };
            op_decl.params.iter().zip(&call.args).any(|(param, arg)| {
                param.access.is_write()
                    && matches!(arg, CallArg::Buffer { buf, .. } if *buf == buf_id)
            })
        });
        if writes_buf {
            writers.insert(prog.name.clone());
        }
    }

    if writers.is_empty() {
        return None;
    }
    Some((buf_name.clone(), decl.clone(), writers))
}

impl HotPathCache {
    fn build(
        engine: &Engine,
        serving: &ServingBindings,
        logits_buf_name: &str,
    ) -> Result<Self, Diagnostic> {
        let graph = engine.active_graph();
        let logits_decl = graph
            .buf_id(logits_buf_name)
            .and_then(|id| graph.buf(id))
            .cloned()
            .ok_or_else(|| {
                Diagnostic::verify(
                    format!("buffers.{logits_buf_name}"),
                    "declared logits buffer",
                    "missing",
                    "logits buffer absent from active graph",
                )
            })?;
        let logits_handle = engine.buffer_handle(logits_buf_name)?;

        let sampled_tokens = match discover_sampled_tokens_binding(graph, serving) {
            Some((buf_name, decl, programs)) => {
                let handle = engine.buffer_handle(&buf_name)?;
                Some(SampledTokensBinding {
                    buf_name,
                    handle,
                    decl,
                    programs,
                })
            }
            None => None,
        };

        let mut program_handles = BTreeMap::new();
        for prog in &graph.programs {
            if matches!(prog.kind, ProgramKind::Step { .. }) {
                program_handles.insert(prog.name.clone(), engine.program_handle(&prog.name)?);
            }
        }

        let mut input_handles = BTreeMap::new();
        for decl in &graph.buffers {
            if matches!(decl.kind, BufferKind::Io(Access::In | Access::InOut)) {
                input_handles.insert(decl.name.clone(), engine.buffer_handle(&decl.name)?);
            }
        }

        let mut var_handles = BTreeMap::new();
        let mut var_names = Vec::with_capacity(graph.vars.len());
        for var in &graph.vars {
            var_handles.insert(var.name.clone(), engine.var_handle(&var.name)?);
            var_names.push(var.name.clone());
        }

        Ok(Self {
            graph_gen: engine.active_graph_generation(),
            logits_handle,
            logits_decl,
            sampled_tokens,
            program_handles,
            input_handles,
            var_handles,
            var_vals_buf: Vec::with_capacity(var_names.len()),
            var_names,
            staged_inputs: StepInputs::default(),
            staged_vars: Vec::with_capacity(graph.vars.len()),
            last_program_name: String::new(),
            logits_raw: Vec::new(),
            logits_f32: Vec::new(),
            sampled_tokens_raw: Vec::new(),
        })
    }
}

/// Model-agnostic GPU execution runtime owning the loaded CUDA [`Engine`], pure-CPU [`Pool`],
/// indexed [`StateRuntimeLayout`], and hot-path handle caches.
#[must_use]
pub struct GpuModelRunner<'a> {
    pub(crate) bundle: &'a ModelRuntimeBundle,
    pub(crate) engine: Engine,
    pub(crate) pool: Pool,
    pub(crate) state_layout: StateRuntimeLayout,
    serving: ServingBindings,
    logits_buf_name: String,
    logits_dtype: DType,
    manifest_sha256: String,
    pub(crate) max_context_tokens: usize,
    hot: HotPathCache,
}

impl<'a> GpuModelRunner<'a> {
    /// Loads `verified_override` (or the model package's default reference graph) onto CUDA
    /// device `bundle.device_ordinal`, projects buffer/state roles purely from `StepGraph`,
    /// allocates permanent VMM state pools, and streams bound weights via `SafetensorsDir`.
    pub fn load(
        bundle: &'a ModelRuntimeBundle,
        verified_override: Option<VerifiedStepGraph>,
        eager_mode: bool,
    ) -> Result<Self, Diagnostic> {
        let verified = match verified_override {
            Some(v) => v,
            None => {
                let mut graphs = bundle.package.build_reference_graphs();
                let raw = graphs.remove(&bundle.default_graph_name).ok_or_else(|| {
                    Diagnostic::verify(
                        format!("graphs.{}", bundle.default_graph_name),
                        "declared reference graph in ModelPackage",
                        &bundle.default_graph_name,
                        "default graph missing from ModelPackage::build_reference_graphs",
                    )
                })?;
                verify(raw).map_err(|errs| {
                    Diagnostic::verify(
                        "StepGraph",
                        "0 static verification errors",
                        format!("{} errors", errs.len()),
                        errs.to_string(),
                    )
                })?
            }
        };

        let caps = bundle.package.capabilities();
        let serving = bundle.package.serving_bindings();
        let weight_bindings = bundle.package.weight_bindings();
        let projected = GraphRoleBindings::project(
            &verified,
            &serving,
            caps.max_context_tokens,
            caps.tool_parser_hint.clone(),
        )
        .map_err(|errs| {
            Diagnostic::verify(
                "GraphRoleBindings",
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
                Diagnostic::verify(
                    "GraphRoleBindings.outputs",
                    "Output buffer with OutputRole::Logits",
                    "missing",
                    "GpuModelRunner requires an OutputRole::Logits buffer",
                )
            })?;
        let logits_dtype = verified
            .graph()
            .buf_id(&logits_buf_name)
            .and_then(|id| verified.graph().buf(id))
            .map(|b| b.dtype)
            .ok_or_else(|| {
                Diagnostic::verify(
                    format!("buffers.{logits_buf_name}"),
                    "declared buffer",
                    "missing",
                    "projected logits buffer absent from graph",
                )
            })?;

        let graph_json = serde_json::to_vec(verified.graph()).map_err(|err| {
            Diagnostic::verify(
                "StepGraph.serialize",
                "serializable StepGraph",
                err.to_string(),
                "failed to hash StepGraph manifest",
            )
        })?;
        let manifest_sha256 = sha256_hex(&graph_json);

        let state_layout =
            StateRuntimeLayout::from_specs(bundle.package.state_specs(), caps.max_context_tokens)?;
        let (pool, _) = state_layout.build_pool(
            bundle.kv_pool_pages,
            bundle.per_seq_slots,
            &bundle.layout_tag,
            "default",
        )?;

        let ctx = CudaContext::new(bundle.device_ordinal)?;
        let store = SafetensorsDir::open(&bundle.weights_path)?;
        let engine = Engine::load(
            ctx,
            verified,
            &StatePoolCapacity::new(bundle.kv_pool_pages, bundle.per_seq_slots),
            &store,
            EngineConfig {
                artifact_roots: bundle.artifact_roots.clone(),
                ranks: RankAssignment::single_gpu(),
                eager_mode,
                disable_workspace_reuse: false,
                weight_bindings,
            },
        )?;

        let hot = HotPathCache::build(&engine, &serving, &logits_buf_name)?;

        Ok(Self {
            bundle,
            engine,
            pool,
            state_layout,
            serving,
            logits_buf_name,
            logits_dtype,
            manifest_sha256,
            max_context_tokens: caps.max_context_tokens,
            hot,
        })
    }

    /// Borrows the runtime bundle configuration.
    pub fn bundle(&self) -> &'a ModelRuntimeBundle {
        self.bundle
    }

    /// Borrows the underlying CUDA [`Engine`].
    pub fn cuda_engine(&self) -> &Engine {
        &self.engine
    }

    /// Mutably borrows the underlying CUDA [`Engine`].
    pub fn cuda_engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }

    /// Borrows the pure-CPU [`Pool`] backing this runner.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// Borrows the pre-indexed [`StateRuntimeLayout`].
    pub fn state_layout(&self) -> &StateRuntimeLayout {
        &self.state_layout
    }

    /// Canonical SHA-256 digest of the active `StepGraph` JSON manifest.
    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    /// Name of the `Step` program dispatched on the most recent execution call.
    #[must_use]
    pub fn last_program_name(&self) -> &str {
        &self.hot.last_program_name
    }

    /// Returns `true` when at least one `Step` program in the active graph writes an
    /// `OutputRole::SampledTokens` (`u32`/`i32`) buffer, enabling compact 4-byte-per-sequence
    /// greedy token readback instead of full logits D2H copies on those programs.
    #[must_use]
    pub fn supports_in_graph_sampled_tokens(&self) -> bool {
        self.hot.sampled_tokens.is_some()
    }

    /// Runs a single prompt through chunked prompt ingestion + autoregressive generation
    /// (without persistent `VeriCache`), returning the generated tokens and step-0 raw logits.
    pub fn run_single_turn(
        &mut self,
        prompt: &[u32],
        max_output_tokens: usize,
        sampling: &SamplingParams,
    ) -> Result<RunTurnOutput, Diagnostic> {
        if prompt.is_empty() {
            return Err(Diagnostic::caller_api(
                "run_single_turn.prompt",
                "at least 1 prompt token",
                "0 tokens",
                "prompt must not be empty",
            ));
        }
        let max_len = prompt.len().saturating_add(max_output_tokens);
        self.check_context_fit(max_len)?;

        let mut session = CacheSession::open(
            self.engine.state_pools_arc(),
            CacheSessionConfig::ephemeral(),
        )?;
        let (mut lease, plan) = self
            .pool
            .lease(session.cache_mut(), max_len)
            .map_err(map_pool_err)?;
        self.engine.apply_copy_plan_async(&plan)?;

        let first_logits = self.ingest_prompt_chunks(&mut lease, prompt, 0)?;
        let top5 = log_softmax_top_k(&first_logits, 5)?;
        let mut output_tokens = Vec::with_capacity(max_output_tokens);
        let eos = &self.bundle.eos_token_ids;

        let use_in_graph_greedy = sampling.is_greedy() && self.supports_in_graph_sampled_tokens();
        let mut next_tok = sample_from_logits_with_params(&first_logits, sampling, 0)?;
        for step_idx in 0..max_output_tokens {
            output_tokens.push(next_tok);
            if eos.contains(&next_tok) || step_idx + 1 == max_output_tokens {
                break;
            }
            let pos = prompt.len() + step_idx;
            let batch = self.build_single_token_batch(&[&lease], &[next_tok], &[pos as u32]);
            if use_in_graph_greedy {
                let toks = self.exec_batch_greedy_tokens(&batch)?;
                lease
                    .advance_filled_tokens(&[next_tok])
                    .map_err(map_pool_err)?;
                next_tok = toks.first().copied().ok_or_else(|| {
                    Diagnostic::cuda_driver(
                        "exec_batch_greedy_tokens",
                        "1 sampled token",
                        "0 tokens",
                        "missing sampled token during generation",
                    )
                })?;
            } else {
                let mut rows = self.exec_batch_logits(&batch)?;
                lease
                    .advance_filled_tokens(&[next_tok])
                    .map_err(map_pool_err)?;
                let cur_logits = rows.pop().ok_or_else(|| {
                    Diagnostic::cuda_driver(
                        "exec_batch_logits",
                        "1 logits row",
                        "0 rows",
                        "missing logits row during generation",
                    )
                })?;
                next_tok =
                    sample_from_logits_with_params(&cur_logits, sampling, (step_idx + 1) as u64)?;
            }
        }

        drop(lease);
        let _ = self.pool.poll(session.cache_mut()).map_err(map_pool_err)?;
        session.shutdown()?;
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

    pub(crate) fn check_context_fit(&self, required_len: usize) -> Result<(), Diagnostic> {
        if required_len > self.max_context_tokens {
            return Err(Diagnostic::caller_api(
                "context_length",
                format!("<= max_context_tokens ({})", self.max_context_tokens),
                required_len.to_string(),
                "sequence length exceeds model max_context_tokens",
            ));
        }
        Ok(())
    }

    /// Ingests `prompt[start_pos..]` in chunks up to `bundle.max_batch_tokens`, returning the
    /// logits produced for the final prompt token.
    pub fn ingest_prompt_chunks(
        &mut self,
        lease: &mut Lease,
        prompt: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>, Diagnostic> {
        if start_pos >= prompt.len() {
            return Err(Diagnostic::caller_api(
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
                Diagnostic::cuda_driver(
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

    /// Builds a single-sequence [`StepBatch`] for `chunk` starting at `start_pos`.
    pub fn build_single_prompt_batch(
        &self,
        lease: &Lease,
        chunk: &[u32],
        start_pos: usize,
    ) -> StepBatch {
        self.state_layout
            .build_single_prompt_batch(lease, chunk, start_pos)
    }

    /// Builds a multi-sequence [`StepBatch`] packing `(chunk, start_pos)` slices across `leases`.
    pub fn build_multi_prompt_batch(
        &self,
        leases: &[&Lease],
        chunks: &[(&[u32], usize)],
    ) -> StepBatch {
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

        let (page_tables, slot_ids) = self.state_layout.pack_batch_states(leases);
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

    /// Builds a single-token-per-sequence [`StepBatch`] for autoregressive step execution.
    pub fn build_single_token_batch(
        &self,
        leases: &[&Lease],
        tokens: &[u32],
        positions: &[u32],
    ) -> StepBatch {
        let n = leases.len();
        let (page_tables, slot_ids) = self.state_layout.pack_batch_states(leases);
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

    fn enqueue_and_sync_batch(&mut self, batch: &StepBatch) -> Result<(), Diagnostic> {
        if self.hot.graph_gen != self.engine.active_graph_generation() {
            self.hot = HotPathCache::build(&self.engine, &self.serving, &self.logits_buf_name)?;
        }

        self.hot.staged_inputs.clear();
        let dispatch = self
            .bundle
            .package
            .plan_step(batch, &mut self.hot.staged_inputs);
        validate_dispatch_graph_name(&self.bundle.default_graph_name, &dispatch)?;
        self.hot.last_program_name.clear();
        self.hot.last_program_name.push_str(&dispatch.program_name);

        for (buf_name, payload) in &self.hot.staged_inputs.buffers {
            let handle = match self.hot.input_handles.get(buf_name) {
                Some(&h) => h,
                None => self.engine.buffer_handle(buf_name)?,
            };
            self.engine.stage_input_handle(handle, payload)?;
        }

        let prog = match self.hot.program_handles.get(&dispatch.program_name) {
            Some(&h) => h,
            None => self.engine.program_handle(&dispatch.program_name)?,
        };

        self.hot.staged_vars.clear();
        for (var_name, &val) in &self.hot.staged_inputs.vars {
            let handle = match self.hot.var_handles.get(var_name) {
                Some(&h) => h,
                None => self.engine.var_handle(var_name)?,
            };
            self.hot.staged_vars.push((handle, val));
        }

        let pending = self.engine.enqueue_handles(prog, &self.hot.staged_vars)?;
        self.engine.synchronize(pending)?;
        Ok(())
    }

    /// Executes `batch` using cached flat handles and reusable host scratch buffers, returning
    /// per-sequence logits slices borrowed directly from the internal scratch buffer (zero
    /// per-step heap allocations for logits on steady-state generation).
    pub fn exec_batch_logits_slices(
        &mut self,
        batch: &StepBatch,
    ) -> Result<Vec<&[f32]>, Diagnostic> {
        self.enqueue_and_sync_batch(batch)?;

        let active_bytes = eval_buffer_bytes(
            &self.hot.logits_decl,
            &self.hot.var_names,
            &self.hot.staged_inputs.vars,
            &mut self.hot.var_vals_buf,
        )?;
        self.read_logits_slices_sized(batch, active_bytes)
    }

    fn read_active_sampled_tokens(&mut self, batch: &StepBatch) -> Result<Vec<u32>, Diagnostic> {
        let Some(ref binding) = self.hot.sampled_tokens else {
            return Err(Diagnostic::verify(
                "OutputRole::SampledTokens",
                "declared OutputRole::SampledTokens buffer",
                "missing",
                "exec_batch_sampled_tokens requires an OutputRole::SampledTokens buffer",
            ));
        };
        let buf_name = binding.buf_name.as_str();
        let handle = binding.handle;
        if !binding.programs.contains(&self.hot.last_program_name) {
            return Err(Diagnostic::verify(
                format!("programs.{}", self.hot.last_program_name),
                format!("Step program writing OutputRole::SampledTokens buffer `{buf_name}`"),
                "buffer not written by dispatched program",
                "dispatched Step program does not write OutputRole::SampledTokens",
            ));
        }

        let active_bytes = eval_buffer_bytes(
            &binding.decl,
            &self.hot.var_names,
            &self.hot.staged_inputs.vars,
            &mut self.hot.var_vals_buf,
        )?;
        self.hot.sampled_tokens_raw.resize(active_bytes, 0);
        self.engine
            .read_output_handle(handle, &mut self.hot.sampled_tokens_raw)?;
        extract_sampled_tokens_from_raw(
            buf_name,
            &self.hot.sampled_tokens_raw,
            batch.seq_lens.len(),
            batch.tokens.len(),
            &batch.query_lens,
        )
    }

    /// Executes `batch` and reads compact `u32` token IDs from `OutputRole::SampledTokens`
    /// without transferring full vocabulary logits over PCIe.
    ///
    /// Fails explicitly if the dispatched `Step` program does not write `OutputRole::SampledTokens`.
    pub fn exec_batch_sampled_tokens(&mut self, batch: &StepBatch) -> Result<Vec<u32>, Diagnostic> {
        self.enqueue_and_sync_batch(batch)?;
        self.read_active_sampled_tokens(batch)
    }

    /// Executes `batch` once and returns greedy argmax token IDs for every sequence, reading
    /// compact `OutputRole::SampledTokens` whenever the dispatched `Step` program writes it and
    /// falling back seamlessly to `OutputRole::Logits` argmax on heterogeneous programs that only
    /// write logits (for example, chunked prompt ingestion).
    pub fn exec_batch_greedy_tokens(&mut self, batch: &StepBatch) -> Result<Vec<u32>, Diagnostic> {
        self.enqueue_and_sync_batch(batch)?;
        if self
            .hot
            .sampled_tokens
            .as_ref()
            .is_some_and(|b| b.programs.contains(&self.hot.last_program_name))
        {
            return self.read_active_sampled_tokens(batch);
        }
        let active_bytes = eval_buffer_bytes(
            &self.hot.logits_decl,
            &self.hot.var_names,
            &self.hot.staged_inputs.vars,
            &mut self.hot.var_vals_buf,
        )?;
        let rows = self.read_logits_slices_sized(batch, active_bytes)?;
        let greedy = SamplingParams::greedy();
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            out.push(sample_from_logits_with_params(row, &greedy, 0)?);
        }
        Ok(out)
    }

    /// Executes `batch` with optional single-token CUDA Graph shape bucketing and returns greedy
    /// token IDs truncated to real sequences (using in-graph `OutputRole::SampledTokens` when
    /// written by the dispatched `Step` program, otherwise falling back to logits argmax).
    pub fn exec_batch_greedy_tokens_bucketed(
        &mut self,
        batch: &StepBatch,
        pad_lease: Option<&Lease>,
        bucketing: &ShapeBucketingConfig,
    ) -> Result<Vec<u32>, Diagnostic> {
        let actual_seqs = batch.seq_lens.len();
        let is_single_token = actual_seqs > 0
            && batch.query_lens.iter().all(|&q| q == 1)
            && batch.tokens.len() == actual_seqs;
        let max_single_bucket = self.bundle.max_batch_seqs.min(self.bundle.max_batch_tokens);
        if is_single_token
            && let Some(bucket) = bucketing.select_bucket(actual_seqs, max_single_bucket)
            && bucket > actual_seqs
        {
            let needs_paged = !self.state_layout.paged_states.is_empty();
            if !needs_paged || pad_lease.is_some() {
                let padded = self.pad_single_token_batch(batch, bucket, pad_lease);
                let mut toks = self.exec_batch_greedy_tokens(&padded)?;
                toks.truncate(actual_seqs);
                return Ok(toks);
            }
        }
        self.exec_batch_greedy_tokens(batch)
    }

    /// Executes `batch` with optional single-token CUDA Graph shape bucketing and reads compact
    /// `OutputRole::SampledTokens` outputs truncated to real sequences.
    pub fn exec_batch_sampled_tokens_bucketed(
        &mut self,
        batch: &StepBatch,
        pad_lease: Option<&Lease>,
        bucketing: &ShapeBucketingConfig,
    ) -> Result<Vec<u32>, Diagnostic> {
        let actual_seqs = batch.seq_lens.len();
        let is_single_token = actual_seqs > 0
            && batch.query_lens.iter().all(|&q| q == 1)
            && batch.tokens.len() == actual_seqs;
        let max_single_bucket = self.bundle.max_batch_seqs.min(self.bundle.max_batch_tokens);
        if is_single_token
            && let Some(bucket) = bucketing.select_bucket(actual_seqs, max_single_bucket)
            && bucket > actual_seqs
        {
            let needs_paged = !self.state_layout.paged_states.is_empty();
            if !needs_paged || pad_lease.is_some() {
                let padded = self.pad_single_token_batch(batch, bucket, pad_lease);
                let mut toks = self.exec_batch_sampled_tokens(&padded)?;
                toks.truncate(actual_seqs);
                return Ok(toks);
            }
        }
        self.exec_batch_sampled_tokens(batch)
    }

    /// Executes `batch` with optional single-token CUDA Graph shape bucketing.
    ///
    /// When every sequence in `batch` has `query_len == 1` and `bucketing` selects a padded bucket
    /// `B > batch.seq_lens.len()`, pads the batch to `B` using `pad_lease`'s isolated physical
    /// page and `NULL_SLOT_ID = 0` (leaving every live sequence untouched) and returns only the
    /// real sequences' logits slices.
    pub fn exec_batch_logits_slices_bucketed(
        &mut self,
        batch: &StepBatch,
        pad_lease: Option<&Lease>,
        bucketing: &ShapeBucketingConfig,
    ) -> Result<Vec<&[f32]>, Diagnostic> {
        let actual_seqs = batch.seq_lens.len();
        let is_single_token = actual_seqs > 0
            && batch.query_lens.iter().all(|&q| q == 1)
            && batch.tokens.len() == actual_seqs;
        let max_single_bucket = self.bundle.max_batch_seqs.min(self.bundle.max_batch_tokens);
        if is_single_token
            && let Some(bucket) = bucketing.select_bucket(actual_seqs, max_single_bucket)
            && bucket > actual_seqs
        {
            let needs_paged = !self.state_layout.paged_states.is_empty();
            if !needs_paged || pad_lease.is_some() {
                let padded = self.pad_single_token_batch(batch, bucket, pad_lease);
                let mut rows = self.exec_batch_logits_slices(&padded)?;
                rows.truncate(actual_seqs);
                return Ok(rows);
            }
        }
        self.exec_batch_logits_slices(batch)
    }

    fn pad_single_token_batch(
        &self,
        batch: &StepBatch,
        target_seqs: usize,
        pad_lease: Option<&Lease>,
    ) -> StepBatch {
        let actual_seqs = batch.seq_lens.len();
        let extra = target_seqs.saturating_sub(actual_seqs);
        if extra == 0 {
            return batch.clone();
        }
        let mut padded = batch.clone();
        for pad_idx in 0..extra {
            padded.tokens.push(0);
            padded.positions.push(0);
            padded
                .token_seq_indices
                .push((actual_seqs + pad_idx) as u32);
            padded.seq_lens.push(1);
            padded.query_lens.push(1);
        }
        if let Some(pad) = pad_lease {
            let max_pages = self.state_layout.max_pages_per_seq;
            let pad_pt = pad.page_table();
            let pad_page = pad_pt.first().copied().unwrap_or(0);
            for pt_vec in padded.page_tables.values_mut() {
                for _ in 0..extra {
                    for _ in 0..max_pages {
                        pt_vec.push(pad_page);
                    }
                }
            }
        }
        for slot_vec in padded.slot_ids.values_mut() {
            for _ in 0..extra {
                slot_vec.push(NULL_SLOT_ID);
            }
        }
        padded
    }

    /// Executes `batch` and returns owned `Vec<f32>` logits rows for each sequence.
    pub fn exec_batch_logits(&mut self, batch: &StepBatch) -> Result<Vec<Vec<f32>>, Diagnostic> {
        let slices = self.exec_batch_logits_slices(batch)?;
        Ok(slices.into_iter().map(ToOwned::to_owned).collect())
    }

    /// Reads the active logits output buffer for an already-executed `batch` and variable map.
    pub fn read_logits_for_batch(
        &mut self,
        batch: &StepBatch,
        vars: &BTreeMap<String, u64>,
    ) -> Result<Vec<Vec<f32>>, Diagnostic> {
        if self.hot.graph_gen != self.engine.active_graph_generation() {
            self.hot = HotPathCache::build(&self.engine, &self.serving, &self.logits_buf_name)?;
        }
        let active_bytes = eval_buffer_bytes(
            &self.hot.logits_decl,
            &self.hot.var_names,
            vars,
            &mut self.hot.var_vals_buf,
        )?;
        let slices = self.read_logits_slices_sized(batch, active_bytes)?;
        Ok(slices.into_iter().map(ToOwned::to_owned).collect())
    }

    fn read_logits_slices_sized(
        &mut self,
        batch: &StepBatch,
        active_bytes: usize,
    ) -> Result<Vec<&[f32]>, Diagnostic> {
        self.hot.logits_raw.resize(active_bytes, 0);
        self.engine
            .read_output_handle(self.hot.logits_handle, &mut self.hot.logits_raw)?;
        bytes_to_f32_into(
            &self.hot.logits_raw,
            self.logits_dtype,
            &mut self.hot.logits_f32,
        )?;
        let all_f32 = &self.hot.logits_f32;
        let v = self.bundle.vocab_size;
        if v == 0 || !all_f32.len().is_multiple_of(v) {
            return Err(Diagnostic::verify(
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
                per_seq.push(&all_f32[s * v..(s + 1) * v]);
            }
        } else if total_rows == num_toks {
            if batch.query_lens.len() != num_seqs {
                return Err(Diagnostic::caller_api(
                    "StepBatch.query_lens",
                    format!("query_lens length == num_seqs ({num_seqs})"),
                    format!("{}", batch.query_lens.len()),
                    "mismatched query_lens length for per-token logits indexing",
                ));
            }
            let mut acc = 0usize;
            for &ql in &batch.query_lens {
                let q = ql as usize;
                if q == 0 || acc + q > total_rows {
                    return Err(Diagnostic::caller_api(
                        "StepBatch.query_lens",
                        format!("positive query lengths summing to {total_rows}"),
                        format!("{:?}", batch.query_lens),
                        "invalid query_lens for per-token logits indexing",
                    ));
                }
                let row_idx = acc + q - 1;
                per_seq.push(&all_f32[row_idx * v..(row_idx + 1) * v]);
                acc += q;
            }
        } else {
            return Err(Diagnostic::verify(
                format!("buffers.{}", self.logits_buf_name),
                format!("rows == seqs ({num_seqs}) or rows == tokens ({num_toks})"),
                total_rows.to_string(),
                "logits output row count matches neither seqs nor tokens",
            ));
        }
        Ok(per_seq)
    }

    /// Computes the largest contiguous window `start..end` of `required_lens` that fits in the
    /// currently free GPU state pool pages/slots and `desired_bs`.
    pub fn plan_window_end(
        &self,
        cache: &VeriCache,
        start: usize,
        required_lens: &[usize],
        desired_bs: usize,
    ) -> Result<usize, Diagnostic> {
        let stats = self.pool.stats(cache);
        let cap_seqs = desired_bs
            .max(1)
            .min(self.bundle.max_batch_seqs.max(1))
            .min(if self.state_layout.per_seq_states.is_empty() {
                usize::MAX
            } else {
                stats.free_slots
            });
        if cap_seqs == 0 {
            return Err(Diagnostic::caller_api(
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
        let tpp = self.state_layout.primary_tpp.unwrap_or(1);

        let mut pages_used = 0usize;
        let mut end = start;
        while end < required_lens.len() && (end - start) < cap_seqs {
            let req_len = required_lens[end];
            self.check_context_fit(req_len)?;
            let need_pages = if self.state_layout.paged_states.is_empty() {
                0
            } else {
                req_len.div_ceil(tpp)
            };
            if pages_used + need_pages > free_pages {
                if end == start {
                    return Err(Diagnostic::caller_api(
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

    /// Ingests `prompts` into `leases` from position 0, greedily packing consecutive prompts
    /// whose combined token length fits in `max_batch_tokens` into multi-sequence prompt steps
    /// when `batch_size > 1`, while keeping `batch_size <= 1` strictly single-sequence.
    pub fn prefill_window_packed(
        &mut self,
        leases: &mut [Lease],
        prompts: &[&[u32]],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, Diagnostic> {
        let mut rows = Vec::with_capacity(prompts.len());
        let max_bt = self.bundle.max_batch_tokens;
        if batch_size <= 1 {
            for (local, lease) in leases.iter_mut().enumerate().take(prompts.len()) {
                let logits0 = self.ingest_prompt_chunks(lease, prompts[local], 0)?;
                rows.push(logits0);
            }
            return Ok(rows);
        }

        let mut idx = 0usize;
        while idx < prompts.len() {
            if prompts[idx].len() > max_bt {
                let logits0 = self.ingest_prompt_chunks(&mut leases[idx], prompts[idx], 0)?;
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
                let batch_rows = self.exec_batch_logits(&batch)?;
                for local in idx..end {
                    leases[local]
                        .advance_filled_tokens(prompts[local])
                        .map_err(map_pool_err)?;
                }
                rows.extend(batch_rows);
            } else {
                let logits0 = self.ingest_prompt_chunks(&mut leases[idx], prompts[idx], 0)?;
                rows.push(logits0);
            }
            idx = end;
        }
        Ok(rows)
    }
}

/// Extracts per-sequence `u32` token IDs from an `OutputRole::SampledTokens` output buffer,
/// supporting both per-sequence (`[seqs]`) and per-token (`[tokens]`) layouts identically to
/// `read_logits_slices_sized`.
pub(crate) fn extract_sampled_tokens_from_raw(
    buf_name: &str,
    raw: &[u8],
    num_seqs: usize,
    num_toks: usize,
    query_lens: &[u32],
) -> Result<Vec<u32>, Diagnostic> {
    if !raw.len().is_multiple_of(4) {
        return Err(Diagnostic::verify(
            format!("buffers.{buf_name}.size_bytes"),
            "multiple of 4 bytes (u32)",
            raw.len().to_string(),
            "sampled_tokens buffer byte size is not a multiple of 4",
        ));
    }
    let count = raw.len() / 4;
    let read_u32 = |idx: usize| -> u32 {
        let off = idx * 4;
        u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
    };

    let mut out = Vec::with_capacity(num_seqs);
    if count == num_seqs {
        for s in 0..num_seqs {
            out.push(read_u32(s));
        }
    } else if count == num_toks {
        if query_lens.len() != num_seqs {
            return Err(Diagnostic::caller_api(
                "StepBatch.query_lens",
                format!("{num_seqs} query lengths"),
                query_lens.len().to_string(),
                "query_lens count does not match seq_lens count",
            ));
        }
        let mut acc = 0usize;
        for &ql in query_lens {
            let q = ql as usize;
            if q == 0 || acc + q > count {
                return Err(Diagnostic::caller_api(
                    "StepBatch.query_lens",
                    format!("positive query lengths summing to {count}"),
                    format!("{query_lens:?}"),
                    "invalid query_lens for per-token sampled_tokens indexing",
                ));
            }
            let tok_idx = acc + q - 1;
            out.push(read_u32(tok_idx));
            acc += q;
        }
    } else {
        return Err(Diagnostic::verify(
            format!("buffers.{buf_name}"),
            format!("count == seqs ({num_seqs}) or count == tokens ({num_toks})"),
            count.to_string(),
            "sampled_tokens element count matches neither seqs nor tokens",
        ));
    }
    Ok(out)
}

/// Decodes little-endian `F32`, `BF16`, or `F16` bytes into a reusable `Vec<f32>`.
pub fn bytes_to_f32_into(raw: &[u8], dtype: DType, out: &mut Vec<f32>) -> Result<(), Diagnostic> {
    out.clear();
    match dtype {
        DType::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(Diagnostic::verify(
                    "bytes_to_f32_vec",
                    "multiple of 4 bytes",
                    raw.len().to_string(),
                    "unaligned F32 buffer length",
                ));
            }
            out.reserve(raw.len() / 4);
            out.extend(
                raw.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&c| f32::from_le_bytes(c)),
            );
            Ok(())
        }
        DType::BF16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(Diagnostic::verify(
                    "bytes_to_f32_vec",
                    "multiple of 2 bytes",
                    raw.len().to_string(),
                    "unaligned BF16 buffer length",
                ));
            }
            out.reserve(raw.len() / 2);
            out.extend(
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| bf16_to_f32(u16::from_le_bytes(c))),
            );
            Ok(())
        }
        DType::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(Diagnostic::verify(
                    "bytes_to_f32_vec",
                    "multiple of 2 bytes",
                    raw.len().to_string(),
                    "unaligned F16 buffer length",
                ));
            }
            out.reserve(raw.len() / 2);
            out.extend(
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| f16_to_f32(u16::from_le_bytes(c))),
            );
            Ok(())
        }
        other => Err(Diagnostic::verify(
            "bytes_to_f32_vec",
            "F32, BF16, or F16",
            format!("{other:?}"),
            "unsupported floating-point buffer dtype",
        )),
    }
}

/// Decodes little-endian `F32`, `BF16`, or `F16` bytes into `Vec<f32>`.
pub fn bytes_to_f32_vec(raw: &[u8], dtype: DType) -> Result<Vec<f32>, Diagnostic> {
    let mut out = Vec::new();
    bytes_to_f32_into(raw, dtype, &mut out)?;
    Ok(out)
}

/// Validates that `dispatch.graph_name` matches the active loaded `StepGraph`.
pub fn validate_dispatch_graph_name(
    expected_graph: &str,
    dispatch: &StepDispatch,
) -> Result<(), Diagnostic> {
    if dispatch.graph_name != expected_graph {
        return Err(Diagnostic::caller_api(
            "StepDispatch.graph_name",
            expected_graph,
            &dispatch.graph_name,
            "dispatched graph does not match the loaded StepGraph; declare step variants as distinct Step programs inside one graph",
        ));
    }
    Ok(())
}

/// Converts a pure-CPU [`makos_pool::PoolError`] into a blame-attributed [`Diagnostic`].
pub fn map_pool_err(err: makos_pool::PoolError) -> Diagnostic {
    match err {
        makos_pool::PoolError::CacheBridge { .. } => Diagnostic::cuda_driver(
            "state_pool",
            "successful VeriCache operation",
            "PoolError::CacheBridge",
            err.to_string(),
        ),
        other => Diagnostic::caller_api(
            "state_pool",
            "valid Pool operation",
            "PoolError",
            other.to_string(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use makos_step::f32_to_bf16;

    use super::*;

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

    #[test]
    fn validate_dispatch_graph_name_accepts_match_and_rejects_mismatch() {
        let matching = StepDispatch {
            graph_name: "main_graph".to_owned(),
            program_name: "step_loops_3".to_owned(),
        };
        assert!(validate_dispatch_graph_name("main_graph", &matching).is_ok());

        let mismatched = StepDispatch {
            graph_name: "other_graph".to_owned(),
            program_name: "step_loops_3".to_owned(),
        };
        let err = validate_dispatch_graph_name("main_graph", &mismatched).unwrap_err();
        assert_eq!(err.category, makos_step::ErrorCategory::CallerApi);
        assert_eq!(err.expected, "main_graph");
        assert_eq!(err.actual, "other_graph");
    }

    #[test]
    fn extract_sampled_tokens_supports_per_seq_and_per_token_and_rejects_mismatched_counts() {
        let to_bytes =
            |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };

        // Per-sequence `[seqs]` layout.
        let seq_raw = to_bytes(&[101, 202, 303]);
        assert_eq!(
            extract_sampled_tokens_from_raw("sampled", &seq_raw, 3, 6, &[3, 1, 2]).unwrap(),
            vec![101, 202, 303]
        );

        // Per-token `[tokens]` layout must extract the last token of each sequence (`[2, 3, 5]`),
        // NOT the first `num_seqs` tokens (`[0, 1, 2]`).
        let tok_raw = to_bytes(&[10, 11, 12, 20, 30, 31]);
        assert_eq!(
            extract_sampled_tokens_from_raw("sampled", &tok_raw, 3, 6, &[3, 1, 2]).unwrap(),
            vec![12, 20, 31]
        );

        // Mismatched count (neither seqs nor tokens) and unaligned byte count must fail closed.
        let bad_count = to_bytes(&[1, 2, 3, 4]);
        assert!(extract_sampled_tokens_from_raw("sampled", &bad_count, 3, 6, &[3, 1, 2]).is_err());
        assert!(extract_sampled_tokens_from_raw("sampled", &[0u8; 5], 1, 1, &[1]).is_err());
    }

    #[test]
    fn discover_sampled_tokens_binding_tracks_exact_writing_programs() {
        use makos_contract::{BatchRole, InputRole};
        use makos_step::{DimExpr, KernelArg, ModuleKind, StepBuilder};

        let mut b = StepBuilder::new();
        let v_tok = b.var("tokens", 16);
        let v_seq = b.var("seqs", 4);
        let tok = b.input("tok", DType::U32, [v_tok]);
        let logits = b.output("logits", DType::F32, [DimExpr::from(v_seq), 8.into()]);
        let sampled = b.output("sampled", DType::U32, [v_seq]);
        let m = b.module("m", "0".repeat(64), "m.cubin", ModuleKind::Cubin, "sm_120");
        let emit_logits = b.op("emit_logits", |o| {
            let in_tok = o.buf("in_tok", DType::U32, Access::In);
            let out = o.buf("out", DType::F32, Access::Out);
            o.kernel_1d(
                m,
                "k_logits",
                1,
                32,
                vec![KernelArg::param(in_tok), KernelArg::param(out)],
            );
        });
        let emit_sampled = b.op("emit_sampled", |o| {
            let in_tok = o.buf("in_tok", DType::U32, Access::In);
            let out = o.buf("out", DType::U32, Access::Out);
            o.kernel_1d(
                m,
                "k_sampled",
                1,
                32,
                vec![KernelArg::param(in_tok), KernelArg::param(out)],
            );
        });
        b.step_program("ingest_only_logits", false, |p| {
            p.call(emit_logits, |c| {
                c.buf(tok).buf(logits);
            });
        });
        b.step_program("step_with_sampled", true, |p| {
            p.call(emit_logits, |c| {
                c.buf(tok).buf(logits);
            });
            p.call(emit_sampled, |c| {
                c.buf(tok).buf(sampled);
            });
        });
        let graph = b.build();

        let serving = ServingBindings::new()
            .input(InputRole::TokenIds, "tok")
            .output(OutputRole::Logits, "logits")
            .output(OutputRole::SampledTokens, "sampled")
            .program_batch(
                "ingest_only_logits",
                BatchRole::tokens_and_seqs("tokens", "seqs"),
            )
            .program_batch(
                "step_with_sampled",
                BatchRole::tokens_and_seqs("tokens", "seqs"),
            );

        let (buf, _, writers) =
            discover_sampled_tokens_binding(&graph, &serving).expect("sampled_tokens binding");
        assert_eq!(buf, "sampled");
        assert!(writers.contains("step_with_sampled"));
        assert!(!writers.contains("ingest_only_logits"));
    }
}
