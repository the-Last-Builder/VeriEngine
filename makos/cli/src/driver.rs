//! Model-agnostic GPU execution driver implementing [`makos_verify::LogitsRunner`],
//! intermediate call tensor dumping, and multi-turn `VeriCache` DRAM/NVMe prefix caching.

mod logits_runner;
mod state_layout;
#[cfg(test)]
mod tests;
mod vericache;

use std::collections::BTreeMap;

use makos_contract::{GraphRoleBindings, StepBatch, StepDispatch, StepInputs};
use makos_cuda::{
    BufferHandle, CudaContext, CudaError, Engine, EngineConfig, ProgramHandle, RankAssignment,
    ResidentCacheConfig, SafetensorsDir, StatePoolCapacity, VarHandle,
};
use makos_pool::{Lease, PageLedger, Pool};
use makos_step::{
    BufferKind, DType, OutputRole, ProgramKind, ScalarExpr, VerifiedStepGraph, verify,
};
use makos_verify::{
    RecordSampling, VerifyError, bf16_to_f32, f16_to_f32, log_softmax_top_k, sample_from_logits,
    sha256_hex_bytes,
};

use crate::ModelRuntimeBundle;

pub use logits_runner::CallTensorDump;
pub(crate) use state_layout::StateRuntimeLayout;
pub use vericache::{MultiTurnVeriCacheReport, RunTurnOutput, VeriCacheRunConfig};
pub(crate) use vericache::{
    VeriCacheLayout, fetch_per_seq_blobs, probe_cached_prefix, publish_per_seq_snapshot,
};

pub(super) struct HotPathCache {
    graph_gen: u64,
    logits_handle: BufferHandle,
    logits_size_expr: ScalarExpr,
    program_handles: BTreeMap<String, ProgramHandle>,
    input_handles: BTreeMap<String, BufferHandle>,
    var_handles: BTreeMap<String, VarHandle>,
    staged_inputs: StepInputs,
    staged_vars: Vec<(VarHandle, u64)>,
    logits_raw: Vec<u8>,
    logits_f32: Vec<f32>,
}

impl HotPathCache {
    fn build(engine: &Engine, logits_buf_name: &str) -> Result<Self, VerifyError> {
        let graph = engine.active_graph();
        let logits_size_expr = graph
            .buffers
            .get(logits_buf_name)
            .ok_or_else(|| {
                VerifyError::verify(
                    format!("buffers.{logits_buf_name}"),
                    "declared logits buffer",
                    "missing",
                    "logits buffer absent from active graph",
                )
            })?
            .size_bytes
            .clone();
        let logits_handle = engine.buffer_handle(logits_buf_name)?;

        let mut program_handles = BTreeMap::new();
        for (name, prog) in &graph.programs {
            if matches!(prog.kind, ProgramKind::Step { .. }) {
                program_handles.insert(name.clone(), engine.program_handle(name)?);
            }
        }

        let mut input_handles = BTreeMap::new();
        for (name, decl) in &graph.buffers {
            if matches!(decl.kind, BufferKind::Input { .. } | BufferKind::InOut) {
                input_handles.insert(name.clone(), engine.buffer_handle(name)?);
            }
        }

        let mut var_handles = BTreeMap::new();
        for name in graph.vars.keys() {
            var_handles.insert(name.clone(), engine.var_handle(name)?);
        }

        Ok(Self {
            graph_gen: engine.active_graph_generation(),
            logits_handle,
            logits_size_expr,
            program_handles,
            input_handles,
            var_handles,
            staged_inputs: StepInputs::default(),
            staged_vars: Vec::with_capacity(graph.vars.len()),
            logits_raw: Vec::new(),
            logits_f32: Vec::new(),
        })
    }
}

/// Model-agnostic GPU execution engine adapter implementing [`LogitsRunner`].
#[must_use]
pub struct GpuModelRunner<'a> {
    pub(crate) bundle: &'a ModelRuntimeBundle,
    pub(crate) engine: Engine,
    pub(crate) pool: Pool,
    pub(crate) state_layout: StateRuntimeLayout,
    pub(super) logits_buf_name: String,
    pub(super) logits_dtype: DType,
    pub(super) manifest_sha256: String,
    pub(super) max_context_tokens: usize,
    pub(super) hot: HotPathCache,
}

impl<'a> GpuModelRunner<'a> {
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
        let projected = GraphRoleBindings::from_verified(
            &verified,
            caps.max_context_tokens,
            caps.tool_parser_hint.clone(),
        )
        .map_err(|errs| {
            VerifyError::verify(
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
                VerifyError::verify(
                    "GraphRoleBindings.outputs",
                    "Output buffer with OutputRole::Logits",
                    "missing",
                    "LogitsRunner requires an OutputRole::Logits buffer",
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
            },
        )?;

        let hot = HotPathCache::build(&engine, &logits_buf_name)?;

        Ok(Self {
            bundle,
            engine,
            pool,
            state_layout,
            logits_buf_name,
            logits_dtype,
            manifest_sha256,
            max_context_tokens: caps.max_context_tokens,
            hot,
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
        resident.with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
            let (mut lease, plan) = self
                .pool
                .lease(session.ledger(), max_len)
                .map_err(map_pool_err)?;
            self.engine.apply_copy_plan_async(&plan)?;

            let first_logits = self.ingest_prompt_chunks(&mut lease, prompt, 0)?;
            let top5 = log_softmax_top_k(&first_logits, 5)?;
            let mut output_tokens = Vec::with_capacity(max_output_tokens);
            let eos = self.bundle.tokenizer.eos_token_ids();

            let mut cur_logits = first_logits.clone();
            for step_idx in 0..max_output_tokens {
                let tok = sample_from_logits(
                    &cur_logits,
                    sampling.temperature,
                    sampling.seed,
                    step_idx as u64,
                )?;
                output_tokens.push(tok);
                if eos.contains(&tok) || step_idx + 1 == max_output_tokens {
                    break;
                }
                let pos = prompt.len() + step_idx;
                let batch = self.build_single_token_batch(&[&lease], &[tok], &[pos as u32]);
                let mut rows = self.exec_batch_logits(&batch)?;
                lease.advance_filled_tokens(&[tok]).map_err(map_pool_err)?;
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
            let _ = self.pool.poll(session.ledger()).map_err(map_pool_err)?;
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
    }

    pub(super) fn check_context_fit(&self, required_len: usize) -> Result<(), VerifyError> {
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

    pub(super) fn ingest_prompt_chunks(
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

    pub(crate) fn build_single_prompt_batch(
        &self,
        lease: &Lease,
        chunk: &[u32],
        start_pos: usize,
    ) -> StepBatch {
        self.state_layout
            .build_single_prompt_batch(lease, chunk, start_pos)
    }

    pub(crate) fn build_multi_prompt_batch(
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

    pub(super) fn build_single_token_batch(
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

    /// Executes `batch` using cached flat handles and reusable host scratch buffers, returning
    /// per-sequence logits slices borrowed directly from the internal scratch buffer (zero
    /// per-step heap allocations for logits on steady-state decode).
    pub(crate) fn exec_batch_logits_slices(
        &mut self,
        batch: &StepBatch,
    ) -> Result<Vec<&[f32]>, VerifyError> {
        if self.hot.graph_gen != self.engine.active_graph_generation() {
            self.hot = HotPathCache::build(&self.engine, &self.logits_buf_name)?;
        }

        self.hot.staged_inputs.clear();
        let dispatch = self
            .bundle
            .package
            .plan_step(batch, &mut self.hot.staged_inputs);
        validate_dispatch_graph_name(&self.bundle.default_graph_name, &dispatch)?;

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

        let active_bytes = self
            .hot
            .logits_size_expr
            .eval(&self.hot.staged_inputs.vars)
            .map_err(|err| {
                VerifyError::verify(
                    format!("buffers.{}.size_bytes", self.logits_buf_name),
                    "evaluatable active byte count",
                    err.clone(),
                    err,
                )
            })? as usize;
        self.read_logits_slices_sized(batch, active_bytes)
    }

    pub(crate) fn exec_batch_logits(
        &mut self,
        batch: &StepBatch,
    ) -> Result<Vec<Vec<f32>>, VerifyError> {
        let slices = self.exec_batch_logits_slices(batch)?;
        Ok(slices.into_iter().map(ToOwned::to_owned).collect())
    }

    pub(crate) fn read_logits_for_batch(
        &mut self,
        batch: &StepBatch,
        vars: &BTreeMap<String, u64>,
    ) -> Result<Vec<Vec<f32>>, VerifyError> {
        if self.hot.graph_gen != self.engine.active_graph_generation() {
            self.hot = HotPathCache::build(&self.engine, &self.logits_buf_name)?;
        }
        let active_bytes = self.hot.logits_size_expr.eval(vars).map_err(|err| {
            VerifyError::verify(
                format!("buffers.{}.size_bytes", self.logits_buf_name),
                "evaluatable active byte count",
                err.clone(),
                err,
            )
        })? as usize;
        let slices = self.read_logits_slices_sized(batch, active_bytes)?;
        Ok(slices.into_iter().map(ToOwned::to_owned).collect())
    }

    fn read_logits_slices_sized(
        &mut self,
        batch: &StepBatch,
        active_bytes: usize,
    ) -> Result<Vec<&[f32]>, VerifyError> {
        self.hot.logits_raw.resize(active_bytes, 0);
        self.engine
            .read_output_handle(self.hot.logits_handle, &mut self.hot.logits_raw)?;
        bytes_to_f32_into(
            &self.hot.logits_raw,
            self.logits_dtype,
            &mut self.hot.logits_f32,
        )?;
        let all_f32 = &self.hot.logits_f32;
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
                per_seq.push(&all_f32[s * v..(s + 1) * v]);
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
                per_seq.push(&all_f32[row_idx * v..(row_idx + 1) * v]);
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

    pub(super) fn plan_window_end(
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
            .min(if self.state_layout.per_seq_states.is_empty() {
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
    pub(super) fn prefill_window_packed(
        &mut self,
        leases: &mut [Lease],
        prompts: &[&[u32]],
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, CudaError> {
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

/// Packs per-sequence page tables into a contiguous `[seqs, max_pages_per_seq]` buffer.
#[must_use]
pub fn pack_page_tables(tables: &[&[u32]], max_pages_per_seq: usize) -> Vec<u32> {
    let mut flat = vec![0u32; tables.len() * max_pages_per_seq];
    for (seq_idx, pt) in tables.iter().enumerate() {
        let count = pt.len().min(max_pages_per_seq);
        flat[seq_idx * max_pages_per_seq..seq_idx * max_pages_per_seq + count]
            .copy_from_slice(&pt[..count]);
    }
    flat
}

/// Decodes little-endian `F32`, `BF16`, or `F16` bytes into a reusable `Vec<f32>`.
pub fn bytes_to_f32_into(raw: &[u8], dtype: DType, out: &mut Vec<f32>) -> Result<(), VerifyError> {
    out.clear();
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
                return Err(VerifyError::verify(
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
                return Err(VerifyError::verify(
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
        other => Err(VerifyError::verify(
            "bytes_to_f32_vec",
            "F32, BF16, or F16",
            format!("{other:?}"),
            "unsupported floating-point buffer dtype",
        )),
    }
}

/// Decodes little-endian `F32`, `BF16`, or `F16` bytes into `Vec<f32>`.
pub fn bytes_to_f32_vec(raw: &[u8], dtype: DType) -> Result<Vec<f32>, VerifyError> {
    let mut out = Vec::new();
    bytes_to_f32_into(raw, dtype, &mut out)?;
    Ok(out)
}

pub(crate) fn validate_dispatch_graph_name(
    expected_graph: &str,
    dispatch: &StepDispatch,
) -> Result<(), VerifyError> {
    if dispatch.graph_name != expected_graph {
        return Err(VerifyError::caller_api(
            "StepDispatch.graph_name",
            expected_graph,
            &dispatch.graph_name,
            "dispatched graph does not match the loaded StepGraph; declare step variants as distinct Step programs inside one graph",
        ));
    }
    Ok(())
}

pub(crate) fn map_pool_err<E: std::fmt::Display>(err: E) -> VerifyError {
    VerifyError::caller_api(
        "state_pool",
        "valid Pool operation",
        "PoolError",
        err.to_string(),
    )
}
