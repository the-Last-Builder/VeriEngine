//! GPU [`makos_verify::SpanDiffRunner`] adapter built on `Engine::run_call_range_eager`,
//! debug buffer/VMM slice I/O, and zero-weight-copy `Engine::swap_graph`.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use makos_contract::{StepBatch, StepInputs};
use makos_cuda::{
    CudaContext, CudaError, Engine, EngineConfig, RankAssignment, ResidentCacheConfig,
    SafetensorsDir, StatePoolCapacity, VmmStateLayout,
};
use makos_pool::{KeyNamespace, Lease, Pool, PoolConfig, StateSpec, layout_fingerprint};
use makos_step::{BufferKind, VerifiedStepGraph};
use makos_verify::{ResourceId, SpanDiffRunner, VerifyError};
use serde::{Deserialize, Serialize};

use crate::ModelRuntimeBundle;
use crate::driver::{
    map_cuda_err, map_pool_err, pack_page_tables, validate_dispatch_graph_name, verify_to_cuda_err,
};

/// Load-over resource reuse invariants verified during A→B swap.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanDiffLoadStats {
    pub disk_bytes_after_load_a: u64,
    pub disk_bytes_read_during_swap: u64,
    pub weight_ptrs_preserved: bool,
    pub state_ptrs_preserved: bool,
}

/// GPU implementation of [`SpanDiffRunner`] ensuring graphs A and B are never loaded
/// simultaneously (`Engine::swap_graph` reuses 100% of resident weights with 0 disk reads).
pub struct GpuSpanDiffRunner<'a> {
    bundle: &'a ModelRuntimeBundle,
    store: SafetensorsDir,
    engine: Engine,
    graph_a: VerifiedStepGraph,
    graph_b: VerifiedStepGraph,
    staged: StepInputs,
    dispatched_program: String,
    active_pages: BTreeMap<String, Vec<u32>>,
    active_slots: BTreeMap<String, Vec<u32>>,
    initial_state_bytes: BTreeMap<String, Vec<u8>>,
    initial_buffer_bytes: BTreeMap<String, Vec<u8>>,
    stats: SpanDiffLoadStats,
}

impl<'a> GpuSpanDiffRunner<'a> {
    /// Initializes a differential replay session on `bundle` comparing `graph_a` vs `graph_b`
    /// on a concrete target step:
    /// - When `step_index == 0`: replays the prompt step (`prompt_tokens`) from zeroed state;
    /// - When `step_index > 0`: runs `prompt_tokens` + `output_prefix[..step_index - 1]` on
    ///   reference graph A first, snapshots the exact pre-step state, and diffs the single-token
    ///   step feeding `output_prefix[step_index - 1]`!
    pub fn new(
        bundle: &'a ModelRuntimeBundle,
        graph_a: VerifiedStepGraph,
        graph_b: VerifiedStepGraph,
        prompt_tokens: &[u32],
        output_prefix: &[u32],
    ) -> Result<Self, VerifyError> {
        if prompt_tokens.is_empty() {
            return Err(VerifyError::caller_api(
                "GpuSpanDiffRunner::new.prompt_tokens",
                "at least 1 prompt token",
                "0 tokens",
                "span diff requires a non-empty prompt",
            ));
        }

        let specs = bundle.package.state_specs();
        let caps = bundle.package.capabilities();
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

        let total_len = prompt_tokens.len().saturating_add(output_prefix.len());
        if total_len > caps.max_context_tokens {
            return Err(VerifyError::caller_api(
                "GpuSpanDiffRunner::new.total_len",
                format!("<= max_context_tokens ({})", caps.max_context_tokens),
                total_len.to_string(),
                "target step position exceeds max_context_tokens",
            ));
        }

        let pool_cfg = PoolConfig::from_specs(&specs, bundle.kv_pool_pages, bundle.per_seq_slots)
            .map_err(map_pool_err)?;
        let fp = layout_fingerprint(&specs, &bundle.layout_tag).map_err(map_pool_err)?;
        let ns = KeyNamespace::new("span-diff", fp).map_err(map_pool_err)?;
        let pool = Pool::new(pool_cfg, ns).map_err(map_pool_err)?;

        let ctx = CudaContext::new(bundle.device_ordinal).map_err(map_cuda_err)?;
        let store =
            SafetensorsDir::open(&bundle.weights_path).map_err(|err| map_cuda_err(err.into()))?;
        let mut engine = Engine::load(
            ctx,
            graph_a.clone(),
            &StatePoolCapacity::new(bundle.kv_pool_pages, bundle.per_seq_slots),
            &store,
            EngineConfig {
                artifact_roots: bundle.artifact_roots.clone(),
                ranks: RankAssignment::single_gpu(),
                eager_mode: true,
            },
        )
        .map_err(map_cuda_err)?;
        let disk_after_a = store.bytes_read_from_disk();

        // Pre-validate `swap_graph` compatibility before spending time running graph A.
        engine
            .resident()
            .verify_swap_graph_compatible(&graph_b)
            .map_err(map_cuda_err)?;

        let resident = engine.resident_arc();
        let (
            staged,
            dispatched_program,
            active_pages,
            active_slots,
            initial_state_bytes,
            initial_buffer_bytes,
        ) = resident
            .with_cache_session(ResidentCacheConfig::ephemeral(), |session| {
                let (mut lease, plan) = pool
                    .lease(session.ledger(), total_len)
                    .map_err(CudaError::from)?;
                engine.resident().apply_copy_plan(&plan)?;

                // Build helper to construct batches for this single sequence lease.
                let make_batch = |l: &Lease, toks: &[u32], start_pos: usize| -> StepBatch {
                    let mut page_tables = BTreeMap::new();
                    for (sname, _) in &paged_states {
                        page_tables.insert(
                            sname.clone(),
                            pack_page_tables(&[l.page_table()], max_pages_per_seq),
                        );
                    }
                    let mut slot_ids = BTreeMap::new();
                    if let Some(sid) = l.slot_id() {
                        for sname in &per_seq_states {
                            slot_ids.insert(sname.clone(), vec![sid]);
                        }
                    }
                    StepBatch {
                        tokens: toks.to_vec(),
                        positions: (start_pos..start_pos + toks.len())
                            .map(|p| p as u32)
                            .collect(),
                        token_seq_indices: vec![0; toks.len()],
                        seq_lens: vec![(start_pos + toks.len()) as u32],
                        query_lens: vec![toks.len() as u32],
                        page_tables,
                        slot_ids,
                    }
                };

                let target_batch = if output_prefix.is_empty() {
                    if prompt_tokens.len() <= bundle.max_batch_tokens {
                        make_batch(&lease, prompt_tokens, 0)
                    } else {
                        let chunk_cap = bundle.max_batch_tokens.max(1);
                        let mut pos = 0usize;
                        while pos + chunk_cap < prompt_tokens.len() {
                            let b = make_batch(&lease, &prompt_tokens[pos..pos + chunk_cap], pos);
                            run_warmup_step(bundle, &mut engine, &b).map_err(|err| {
                                CudaError::new(
                                    err.category,
                                    err.subject,
                                    err.expected,
                                    err.actual,
                                    err.message,
                                )
                            })?;
                            lease
                                .advance_filled_tokens(&prompt_tokens[pos..pos + chunk_cap])
                                .map_err(CudaError::from)?;
                            pos += chunk_cap;
                        }
                        make_batch(&lease, &prompt_tokens[pos..], pos)
                    }
                } else {
                    let chunk_cap = bundle.max_batch_tokens.max(1);
                    let mut pos = 0usize;
                    while pos < prompt_tokens.len() {
                        let end = (pos + chunk_cap).min(prompt_tokens.len());
                        let b = make_batch(&lease, &prompt_tokens[pos..end], pos);
                        run_warmup_step(bundle, &mut engine, &b).map_err(|err| {
                            CudaError::new(
                                err.category,
                                err.subject,
                                err.expected,
                                err.actual,
                                err.message,
                            )
                        })?;
                        lease
                            .advance_filled_tokens(&prompt_tokens[pos..end])
                            .map_err(CudaError::from)?;
                        pos = end;
                    }
                    for &prev_tok in &output_prefix[..output_prefix.len() - 1] {
                        let b = make_batch(&lease, &[prev_tok], pos);
                        run_warmup_step(bundle, &mut engine, &b).map_err(|err| {
                            CudaError::new(
                                err.category,
                                err.subject,
                                err.expected,
                                err.actual,
                                err.message,
                            )
                        })?;
                        pos += 1;
                        lease
                            .advance_filled_tokens(&[prev_tok])
                            .map_err(CudaError::from)?;
                    }
                    let target_tok = output_prefix[output_prefix.len() - 1];
                    make_batch(&lease, &[target_tok], pos)
                };

                let mut staged = StepInputs::default();
                let dispatch = bundle.package.plan_step(&target_batch, &mut staged);
                validate_dispatch_graph_name(&bundle.default_graph_name, &dispatch)
                    .map_err(verify_to_cuda_err)?;
                let dispatched_program = dispatch.program_name;

                let mut active_pages = BTreeMap::new();
                for (sname, tpp) in &paged_states {
                    let used_pages = total_len.div_ceil(*tpp as usize);
                    let pt = lease.page_table();
                    let mut uniq = BTreeSet::new();
                    let mut list = Vec::new();
                    for &pid in &pt[..used_pages.min(pt.len())] {
                        if uniq.insert(pid) {
                            list.push(pid);
                        }
                    }
                    active_pages.insert(sname.clone(), list);
                }
                let mut active_slots = BTreeMap::new();
                if let Some(sid) = lease.slot_id() {
                    for sname in &per_seq_states {
                        active_slots.insert(sname.clone(), vec![sid]);
                    }
                }

                let mut initial_state_bytes = BTreeMap::new();
                for sname in graph_a.graph().states.keys() {
                    let bytes =
                        read_active_state_bytes(&engine, sname, &active_pages, &active_slots)
                            .map_err(|err| {
                                CudaError::new(
                                    err.category,
                                    err.subject,
                                    err.expected,
                                    err.actual,
                                    err.message,
                                )
                            })?;
                    initial_state_bytes.insert(sname.clone(), bytes);
                }

                let mut initial_buffer_bytes = BTreeMap::new();
                for (bname, bdecl) in &graph_a.graph().buffers {
                    if matches!(bdecl.kind, BufferKind::Carry | BufferKind::InOut)
                        && !staged.buffers.contains_key(bname)
                    {
                        let active_bytes = bdecl.size_bytes.eval(&staged.vars).map_err(|err| {
                            CudaError::verify(
                                format!("buffers.{bname}.size_bytes"),
                                "evaluatable active byte count",
                                err.clone(),
                                err,
                            )
                        })?;
                        let len = usize::try_from(active_bytes).map_err(|_| {
                            CudaError::verify(
                                format!("buffers.{bname}.size_bytes"),
                                "size fitting in usize",
                                active_bytes.to_string(),
                                "buffer byte size overflow",
                            )
                        })?;
                        let mut buf = vec![0u8; len];
                        engine.read_buffer_debug(bname, 0, &mut buf)?;
                        initial_buffer_bytes.insert(bname.clone(), buf);
                    }
                }
                drop(lease);
                let _ = pool.poll(session.ledger()).map_err(CudaError::from)?;
                Ok((
                    staged,
                    dispatched_program,
                    active_pages,
                    active_slots,
                    initial_state_bytes,
                    initial_buffer_bytes,
                ))
            })
            .map_err(map_cuda_err)?;

        Ok(Self {
            bundle,
            store,
            engine,
            graph_a,
            graph_b,
            staged,
            dispatched_program,
            active_pages,
            active_slots,
            initial_state_bytes,
            initial_buffer_bytes,
            stats: SpanDiffLoadStats {
                disk_bytes_after_load_a: disk_after_a,
                disk_bytes_read_during_swap: 0,
                weight_ptrs_preserved: true,
                state_ptrs_preserved: true,
            },
        })
    }

    /// Returns the program name dispatched by `ModelPackage::plan_step` for the target step.
    pub fn dispatched_program(&self) -> &str {
        &self.dispatched_program
    }

    /// Returns verified zero-weight-copy `swap_graph` statistics after differential replay.
    pub fn load_stats(&self) -> &SpanDiffLoadStats {
        &self.stats
    }

    fn active_buffer_len(&self, name: &str) -> Result<usize, VerifyError> {
        let decl = self
            .engine
            .active_graph()
            .buffers
            .get(name)
            .ok_or_else(|| {
                VerifyError::verify(
                    format!("buffers.{name}"),
                    "declared buffer in active StepGraph",
                    name,
                    "buffer missing in active graph",
                )
            })?;
        let bytes = decl.size_bytes.eval(&self.staged.vars).map_err(|err| {
            VerifyError::verify(
                format!("buffers.{name}.size_bytes"),
                "evaluatable active byte count",
                err.clone(),
                err,
            )
        })?;
        usize::try_from(bytes).map_err(|_| {
            VerifyError::verify(
                format!("buffers.{name}.size_bytes"),
                "size fitting in usize",
                bytes.to_string(),
                "buffer byte size overflow",
            )
        })
    }
}

impl SpanDiffRunner for GpuSpanDiffRunner<'_> {
    fn graph_a(&self) -> &VerifiedStepGraph {
        &self.graph_a
    }

    fn graph_b(&self) -> &VerifiedStepGraph {
        &self.graph_b
    }

    fn reset_to_step_start(&mut self) -> Result<(), VerifyError> {
        self.engine.zero_workspaces().map_err(map_cuda_err)?;
        for (buf_name, payload) in &self.staged.buffers {
            self.engine
                .write_input(buf_name, payload)
                .map_err(map_cuda_err)?;
        }
        for (buf_name, init_bytes) in &self.initial_buffer_bytes {
            self.engine
                .write_buffer_debug(buf_name, 0, init_bytes)
                .map_err(map_cuda_err)?;
        }
        for (sname, init_bytes) in &self.initial_state_bytes {
            write_active_state_slice(
                &self.engine,
                sname,
                &self.active_pages,
                &self.active_slots,
                0,
                init_bytes,
            )?;
        }
        Ok(())
    }

    fn run_call_range(
        &mut self,
        program: &str,
        call_range: Range<usize>,
    ) -> Result<(), VerifyError> {
        let handle = self.engine.program_handle(program).map_err(map_cuda_err)?;
        self.engine
            .run_call_range_eager(handle, &self.staged.vars, call_range)
            .map_err(map_cuda_err)
    }

    fn read_resource(&self, res: &ResourceId) -> Result<Vec<u8>, VerifyError> {
        match res {
            ResourceId::Buffer(name) => {
                let len = self.active_buffer_len(name)?;
                let mut out = vec![0u8; len];
                self.engine
                    .read_buffer_debug(name, 0, &mut out)
                    .map_err(map_cuda_err)?;
                Ok(out)
            }
            ResourceId::State(name) => {
                read_active_state_bytes(&self.engine, name, &self.active_pages, &self.active_slots)
            }
        }
    }

    fn write_resource_slice(
        &mut self,
        res: &ResourceId,
        byte_offset: u64,
        bytes: &[u8],
    ) -> Result<(), VerifyError> {
        match res {
            ResourceId::Buffer(name) => {
                let off = usize::try_from(byte_offset).map_err(|_| {
                    VerifyError::caller_api(
                        format!("buffers.{name}"),
                        "offset fitting in usize",
                        byte_offset.to_string(),
                        "byte offset overflow",
                    )
                })?;
                self.engine
                    .write_buffer_debug(name, off, bytes)
                    .map_err(map_cuda_err)
            }
            ResourceId::State(name) => write_active_state_slice(
                &self.engine,
                name,
                &self.active_pages,
                &self.active_slots,
                byte_offset,
                bytes,
            ),
        }
    }

    fn switch_to_candidate(&mut self) -> Result<(), VerifyError> {
        let disk_before = self.store.bytes_read_from_disk();
        let weight_ptrs_before = self.engine.resident().weight_device_ptrs();
        let state_ptrs_before = self.engine.resident().state_device_ptrs();

        self.engine
            .swap_graph(self.graph_b.clone(), &self.bundle.artifact_roots)
            .map_err(map_cuda_err)?;

        let disk_after = self.store.bytes_read_from_disk();
        self.stats.disk_bytes_read_during_swap = disk_after.saturating_sub(disk_before);
        self.stats.weight_ptrs_preserved =
            self.engine.resident().weight_device_ptrs() == weight_ptrs_before;
        self.stats.state_ptrs_preserved =
            self.engine.resident().state_device_ptrs() == state_ptrs_before;

        if self.stats.disk_bytes_read_during_swap != 0 || !self.stats.weight_ptrs_preserved {
            return Err(VerifyError::cuda_driver(
                "Engine::swap_graph",
                "0 disk bytes read and identical resident weight pointers",
                format!(
                    "disk_delta={}, weight_ptrs_preserved={}",
                    self.stats.disk_bytes_read_during_swap, self.stats.weight_ptrs_preserved
                ),
                "swap_graph failed to preserve resident weight allocations",
            ));
        }
        Ok(())
    }
}

fn run_warmup_step(
    bundle: &ModelRuntimeBundle,
    engine: &mut Engine,
    batch: &StepBatch,
) -> Result<(), VerifyError> {
    let mut staged = StepInputs::default();
    let dispatch = bundle.package.plan_step(batch, &mut staged);
    validate_dispatch_graph_name(&bundle.default_graph_name, &dispatch)?;
    for (buf_name, payload) in &staged.buffers {
        engine
            .write_input(buf_name, payload)
            .map_err(map_cuda_err)?;
    }
    let prog = engine
        .program_handle(&dispatch.program_name)
        .map_err(map_cuda_err)?;
    let pending = engine.enqueue(prog, &staged.vars).map_err(map_cuda_err)?;
    engine.synchronize(pending).map_err(map_cuda_err)
}

fn read_active_state_bytes(
    engine: &Engine,
    state_name: &str,
    active_pages: &BTreeMap<String, Vec<u32>>,
    active_slots: &BTreeMap<String, Vec<u32>>,
) -> Result<Vec<u8>, VerifyError> {
    let pool = engine.resident().state(state_name).ok_or_else(|| {
        VerifyError::caller_api(
            format!("states.{state_name}"),
            "resident VMM state pool",
            "missing",
            "state pool absent from ResidentResources",
        )
    })?;
    match pool.layout() {
        VmmStateLayout::Paged { planes, .. } => {
            let plane = planes.get(state_name).ok_or_else(|| {
                VerifyError::caller_api(
                    format!("states.{state_name}"),
                    "declared paged plane in merged VMM pool",
                    "missing",
                    "paged state plane absent from merged VMM pool",
                )
            })?;
            let pbytes = usize::try_from(plane.logical_bytes).map_err(|_| {
                VerifyError::caller_api(
                    format!("states.{state_name}"),
                    "plane logical_bytes fitting in usize",
                    plane.logical_bytes.to_string(),
                    "paged plane byte size overflow",
                )
            })?;
            let pages = active_pages
                .get(state_name)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut out = Vec::with_capacity(pages.len() * pbytes);
            for &pid in pages {
                let bytes = pool
                    .read_plane_page_to_host(state_name, pid)
                    .map_err(map_cuda_err)?;
                out.extend_from_slice(&bytes);
            }
            Ok(out)
        }
        VmmStateLayout::PerSeq { bytes_per_seq, .. } => {
            let slots = active_slots
                .get(state_name)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut out = Vec::with_capacity(slots.len() * (*bytes_per_seq));
            for &sid in slots {
                let bytes = pool.read_slot_to_host(sid).map_err(map_cuda_err)?;
                out.extend_from_slice(&bytes);
            }
            Ok(out)
        }
        VmmStateLayout::Fixed { .. } => pool.read_fixed_to_host().map_err(map_cuda_err),
    }
}

fn write_active_state_slice(
    engine: &Engine,
    state_name: &str,
    active_pages: &BTreeMap<String, Vec<u32>>,
    active_slots: &BTreeMap<String, Vec<u32>>,
    byte_offset: u64,
    bytes: &[u8],
) -> Result<(), VerifyError> {
    if bytes.is_empty() {
        return Ok(());
    }
    let pool = engine.resident().state(state_name).ok_or_else(|| {
        VerifyError::caller_api(
            format!("states.{state_name}"),
            "resident VMM state pool",
            "missing",
            "state pool absent from ResidentResources",
        )
    })?;
    let mut off = usize::try_from(byte_offset).map_err(|_| {
        VerifyError::caller_api(
            format!("states.{state_name}"),
            "offset fitting in usize",
            byte_offset.to_string(),
            "state byte offset overflow",
        )
    })?;
    let mut src_pos = 0usize;

    match pool.layout() {
        VmmStateLayout::Paged { planes, .. } => {
            let plane = planes.get(state_name).ok_or_else(|| {
                VerifyError::caller_api(
                    format!("states.{state_name}"),
                    "declared paged plane in merged VMM pool",
                    "missing",
                    "paged state plane absent from merged VMM pool",
                )
            })?;
            let pbytes = usize::try_from(plane.logical_bytes).map_err(|_| {
                VerifyError::caller_api(
                    format!("states.{state_name}"),
                    "plane logical_bytes fitting in usize",
                    plane.logical_bytes.to_string(),
                    "paged plane byte size overflow",
                )
            })?;
            let pages = active_pages
                .get(state_name)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            while src_pos < bytes.len() {
                let page_ord = off / pbytes;
                let in_page = off % pbytes;
                let &pid = pages.get(page_ord).ok_or_else(|| {
                    VerifyError::caller_api(
                        format!("states.{state_name}"),
                        format!("page ordinal < {}", pages.len()),
                        page_ord.to_string(),
                        "state write slice exceeds active page set",
                    )
                })?;
                let take = (bytes.len() - src_pos).min(pbytes - in_page);
                pool.write_plane_page_slice_from_host(
                    state_name,
                    pid,
                    in_page,
                    &bytes[src_pos..src_pos + take],
                )
                .map_err(map_cuda_err)?;
                off += take;
                src_pos += take;
            }
            Ok(())
        }
        VmmStateLayout::PerSeq { bytes_per_seq, .. } => {
            let slots = active_slots
                .get(state_name)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let sbytes = *bytes_per_seq;
            while src_pos < bytes.len() {
                let slot_ord = off / sbytes;
                let in_slot = off % sbytes;
                let &sid = slots.get(slot_ord).ok_or_else(|| {
                    VerifyError::caller_api(
                        format!("states.{state_name}"),
                        format!("slot ordinal < {}", slots.len()),
                        slot_ord.to_string(),
                        "state write slice exceeds active slot set",
                    )
                })?;
                let take = (bytes.len() - src_pos).min(sbytes - in_slot);
                pool.write_slot_slice_from_host(sid, in_slot, &bytes[src_pos..src_pos + take])
                    .map_err(map_cuda_err)?;
                off += take;
                src_pos += take;
            }
            Ok(())
        }
        VmmStateLayout::Fixed { .. } => pool
            .write_fixed_slice_from_host(off, bytes)
            .map_err(map_cuda_err),
    }
}
