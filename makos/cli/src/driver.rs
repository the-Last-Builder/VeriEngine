//! Model-agnostic GPU execution driver implementing [`makos_verify::LogitsRunner`],
//! intermediate call tensor dumping, and multi-turn `VeriCache` DRAM/NVMe prefix caching.

mod logits_runner;
#[cfg(test)]
mod tests;
mod vericache;

use std::collections::BTreeMap;

use makos_contract::{GraphRoleBindings, StepBatch, StepDispatch, StepInputs};
use makos_cuda::{
    CudaContext, CudaError, Engine, EngineConfig, RankAssignment, ResidentCacheConfig,
    SafetensorsDir, StatePoolCapacity,
};
use makos_pool::{
    KeyNamespace, Lease, PageLedger, Pool, PoolConfig, StateSpec, layout_fingerprint,
};
use makos_step::{DType, OutputRole, VerifiedStepGraph, verify};
use makos_verify::{
    RecordSampling, VerifyError, bf16_to_f32, f16_to_f32, log_softmax_top_k, sample_from_logits,
    sha256_hex_bytes,
};

use crate::ModelRuntimeBundle;

pub use logits_runner::CallTensorDump;
pub use vericache::{MultiTurnVeriCacheReport, RunTurnOutput, VeriCacheRunConfig};

/// Model-agnostic GPU execution engine adapter implementing [`LogitsRunner`].
pub struct GpuModelRunner<'a> {
    pub(crate) bundle: &'a ModelRuntimeBundle,
    pub(crate) engine: Engine,
    pub(crate) pool: Pool,
    pub(crate) specs: Vec<StateSpec>,
    pub(crate) paged_states: Vec<(String, u32)>,
    pub(crate) per_seq_states: Vec<String>,
    pub(crate) max_pages_per_seq: usize,
    pub(super) logits_buf_name: String,
    pub(super) logits_dtype: DType,
    pub(super) manifest_sha256: String,
    pub(super) max_context_tokens: usize,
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
        let store =
            SafetensorsDir::open(&bundle.weights_path).map_err(|err| map_cuda_err(err.into()))?;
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

    pub(super) fn build_single_token_batch(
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

    pub(crate) fn exec_batch_logits(
        &mut self,
        batch: &StepBatch,
    ) -> Result<Vec<Vec<f32>>, VerifyError> {
        let mut staged = StepInputs::default();
        let dispatch = self.bundle.package.plan_step(batch, &mut staged);
        validate_dispatch_graph_name(&self.bundle.default_graph_name, &dispatch)?;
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

    pub(crate) fn read_logits_for_batch(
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

pub(crate) fn verify_to_cuda_err(err: VerifyError) -> CudaError {
    CudaError::new(
        err.category,
        err.subject,
        err.expected,
        err.actual,
        err.message,
    )
}
