//! GPU [`veriengine_verify::SpanDiffRunner`] adapter built on `veriengine_cuda::debug::{EngineDebug, StatePoolDebug}`,
//! and zero-weight-copy `Engine::swap_graph`.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use serde::{Deserialize, Serialize};
use veriengine_contract::{StepBatch, StepInputs, state_specs_from_graph};
use veriengine_cuda::debug::{EngineDebug, StatePoolDebug};
use veriengine_cuda::{
    CacheSession, CacheSessionConfig, CudaContext, Engine, EngineConfig, RankAssignment,
    StatePoolCapacity, StateSpan, VmmStateLayout,
};
use veriengine_pool::PagedPlaneLayout;
use veriengine_step::{
    Access, BufferKind, Diagnostic, VerifiedStepGraph, graph_ir, verify_swap_graph_compatible,
};
use veriengine_verify::{ResourceId, SpanDiffRunner};
use veriengine_weights::SafetensorsDir;

use veriengine_runtime::{ModelRuntimeBundle, StateRuntimeLayout, map_pool_err};

/// Load-over resource reuse invariants verified during A→B swap.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanDiffLoadStats {
    pub disk_bytes_after_load_a: u64,
    pub disk_bytes_read_during_swap: u64,
    pub weight_ptrs_preserved: bool,
    pub state_ptrs_preserved: bool,
}

/// GPU implementation of [`SpanDiffRunner`] ensuring graphs A and B are never loaded
/// simultaneously (`swap_graph` reuses 100% of resident weights with 0 disk reads).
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
    ) -> Result<Self, Diagnostic> {
        Self::new_on_device(
            bundle,
            graph_a,
            graph_b,
            prompt_tokens,
            output_prefix,
            bundle.device_ordinal,
        )
    }

    pub(crate) fn new_on_device(
        bundle: &'a ModelRuntimeBundle,
        graph_a: VerifiedStepGraph,
        graph_b: VerifiedStepGraph,
        prompt_tokens: &[u32],
        output_prefix: &[u32],
        device_ordinal: i32,
    ) -> Result<Self, Diagnostic> {
        if prompt_tokens.is_empty() {
            return Err(Diagnostic::caller_api(
                "GpuSpanDiffRunner::new.prompt_tokens",
                "at least 1 prompt token",
                "0 tokens",
                "span diff requires a non-empty prompt",
            ));
        }

        let caps = bundle.package.capabilities();
        let state_layout = StateRuntimeLayout::from_specs(
            state_specs_from_graph(graph_a.graph()),
            caps.max_context_tokens,
        )?;

        let total_len = prompt_tokens.len().saturating_add(output_prefix.len());
        if total_len > caps.max_context_tokens {
            return Err(Diagnostic::caller_api(
                "GpuSpanDiffRunner::new.total_len",
                format!("<= max_context_tokens ({})", caps.max_context_tokens),
                total_len.to_string(),
                "target step position exceeds max_context_tokens",
            ));
        }

        let (pool, _) = state_layout.build_pool(
            bundle.kv_pool_pages,
            bundle.per_seq_slots,
            &bundle.layout_tag,
            "span-diff",
        )?;

        let ctx = CudaContext::new(device_ordinal)?;
        let store = SafetensorsDir::open(&bundle.weights_path)?;
        let mut engine = Engine::load(
            ctx,
            graph_a.clone(),
            &StatePoolCapacity::new(bundle.kv_pool_pages, bundle.per_seq_slots),
            &store,
            EngineConfig {
                artifact_roots: bundle.artifact_roots.clone(),
                ranks: RankAssignment::single_gpu(),
                eager_mode: true,
                disable_workspace_reuse: true,
                weight_bindings: bundle.package.weight_bindings(),
                ..EngineConfig::default()
            },
        )?;
        let disk_after_a = store.bytes_read_from_disk();

        // Pre-validate `swap_graph` compatibility before spending time running graph A.
        if let Err(mut errs) = verify_swap_graph_compatible(engine.active_graph(), graph_b.graph())
        {
            return Err(errs.diagnostics.remove(0));
        }

        let mut session =
            CacheSession::open(engine.state_pools_arc(), CacheSessionConfig::ephemeral())?;
        let (mut lease, plan) = pool
            .lease(session.cache_mut(), total_len)
            .map_err(map_pool_err)?;
        engine.state_pools().apply_copy_plan(&plan)?;

        let target_batch = if output_prefix.is_empty() {
            if prompt_tokens.len() <= bundle.max_batch_tokens {
                state_layout.build_single_prompt_batch(&lease, prompt_tokens, 0)
            } else {
                let chunk_cap = bundle.max_batch_tokens.max(1);
                let mut pos = 0usize;
                while pos + chunk_cap < prompt_tokens.len() {
                    let b = state_layout.build_single_prompt_batch(
                        &lease,
                        &prompt_tokens[pos..pos + chunk_cap],
                        pos,
                    );
                    run_warmup_step(bundle, &mut engine, &b)?;
                    lease
                        .advance_filled_tokens(&prompt_tokens[pos..pos + chunk_cap])
                        .map_err(map_pool_err)?;
                    pos += chunk_cap;
                }
                state_layout.build_single_prompt_batch(&lease, &prompt_tokens[pos..], pos)
            }
        } else {
            let chunk_cap = bundle.max_batch_tokens.max(1);
            let mut pos = 0usize;
            while pos < prompt_tokens.len() {
                let end = (pos + chunk_cap).min(prompt_tokens.len());
                let b =
                    state_layout.build_single_prompt_batch(&lease, &prompt_tokens[pos..end], pos);
                run_warmup_step(bundle, &mut engine, &b)?;
                lease
                    .advance_filled_tokens(&prompt_tokens[pos..end])
                    .map_err(map_pool_err)?;
                pos = end;
            }
            for &prev_tok in &output_prefix[..output_prefix.len() - 1] {
                let b = state_layout.build_single_prompt_batch(&lease, &[prev_tok], pos);
                run_warmup_step(bundle, &mut engine, &b)?;
                pos += 1;
                lease
                    .advance_filled_tokens(&[prev_tok])
                    .map_err(map_pool_err)?;
            }
            let target_tok = output_prefix[output_prefix.len() - 1];
            state_layout.build_single_prompt_batch(&lease, &[target_tok], pos)
        };

        let mut staged = StepInputs::default();
        let dispatch = bundle.package.plan_step(&target_batch, &mut staged);
        let dispatched_program = dispatch.program_name;

        let mut active_pages = BTreeMap::new();
        for (sname, tpp) in &state_layout.paged_states {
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
            for sname in &state_layout.per_seq_states {
                active_slots.insert(sname.clone(), vec![sid]);
            }
        }

        let graph_a_ir = graph_ir(graph_a.graph());
        let mut initial_state_bytes = BTreeMap::new();
        for st in &graph_a_ir.states {
            let bytes = read_active_state_bytes(&engine, &st.name, &active_pages, &active_slots)?;
            initial_state_bytes.insert(st.name.clone(), bytes);
        }

        let var_vals_a: Vec<u64> = graph_a_ir
            .vars
            .iter()
            .map(|v| staged.vars.get(&v.name).copied().unwrap_or(0))
            .collect();
        let mut initial_buffer_bytes = BTreeMap::new();
        for bdecl in &graph_a_ir.buffers {
            let bname = &bdecl.name;
            if matches!(
                bdecl.kind,
                BufferKind::Carry | BufferKind::Io(Access::InOut)
            ) && !staged.buffers.contains_key(bname)
            {
                let active_bytes = bdecl.eval_bytes(&var_vals_a).map_err(|err| {
                    Diagnostic::verify(
                        format!("buffers.{bname}.shape"),
                        "evaluatable active byte count",
                        err.to_string(),
                        err.to_string(),
                    )
                })?;
                let len = usize::try_from(active_bytes).map_err(|_| {
                    Diagnostic::verify(
                        format!("buffers.{bname}.shape"),
                        "size fitting in usize",
                        active_bytes.to_string(),
                        "buffer byte size overflow",
                    )
                })?;
                let mut buf = vec![0u8; len];
                EngineDebug::new(&engine).read_buffer(bname, 0, &mut buf)?;
                initial_buffer_bytes.insert(bname.clone(), buf);
            }
        }
        drop(lease);
        let _ = pool.poll(session.cache_mut()).map_err(map_pool_err)?;
        session.shutdown()?;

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

    fn active_buffer_len(&self, name: &str) -> Result<usize, Diagnostic> {
        let graph = graph_ir(self.engine.active_graph());
        let decl = graph
            .buf_id(name)
            .and_then(|id| graph.buf(id))
            .ok_or_else(|| {
                Diagnostic::verify(
                    format!("buffers.{name}"),
                    "declared buffer in active StepGraph",
                    name,
                    "buffer missing in active graph",
                )
            })?;
        let var_vals: Vec<u64> = graph
            .vars
            .iter()
            .map(|v| self.staged.vars.get(&v.name).copied().unwrap_or(0))
            .collect();
        let bytes = decl.eval_bytes(&var_vals).map_err(|err| {
            Diagnostic::verify(
                format!("buffers.{name}.shape"),
                "evaluatable active byte count",
                err.to_string(),
                err.to_string(),
            )
        })?;
        usize::try_from(bytes).map_err(|_| {
            Diagnostic::verify(
                format!("buffers.{name}.shape"),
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

    fn reset_to_step_start(&mut self) -> Result<(), Diagnostic> {
        EngineDebug::new(&self.engine).zero_workspaces()?;
        for (buf_name, payload) in &self.staged.buffers {
            self.engine.stage_input(buf_name, payload)?;
        }
        let dbg = EngineDebug::new(&self.engine);
        for (buf_name, init_bytes) in &self.initial_buffer_bytes {
            dbg.write_buffer(buf_name, 0, init_bytes)?;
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
    ) -> Result<(), Diagnostic> {
        let handle = self.engine.program_handle(program)?;
        EngineDebug::run_call_range_eager(&mut self.engine, handle, &self.staged.vars, call_range)
    }

    fn read_resource(&self, res: &ResourceId) -> Result<Vec<u8>, Diagnostic> {
        match res {
            ResourceId::Buffer(name) => {
                let len = self.active_buffer_len(name)?;
                let mut out = vec![0u8; len];
                EngineDebug::new(&self.engine).read_buffer(name, 0, &mut out)?;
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
    ) -> Result<(), Diagnostic> {
        match res {
            ResourceId::Buffer(name) => {
                let off = usize::try_from(byte_offset).map_err(|_| {
                    Diagnostic::caller_api(
                        format!("buffers.{name}"),
                        "offset fitting in usize",
                        byte_offset.to_string(),
                        "byte offset overflow",
                    )
                })?;
                EngineDebug::new(&self.engine).write_buffer(name, off, bytes)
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

    fn switch_to_candidate(&mut self) -> Result<(), Diagnostic> {
        let disk_before = self.store.bytes_read_from_disk();
        let weight_ptrs_before = self.engine.weight_device_ptrs();
        let state_ptrs_before = self.engine.state_pools().state_device_ptrs();

        self.engine
            .swap_graph(self.graph_b.clone(), &self.bundle.artifact_roots)?;

        let disk_after = self.store.bytes_read_from_disk();
        self.stats.disk_bytes_read_during_swap = disk_after.saturating_sub(disk_before);
        self.stats.weight_ptrs_preserved = self.engine.weight_device_ptrs() == weight_ptrs_before;
        self.stats.state_ptrs_preserved =
            self.engine.state_pools().state_device_ptrs() == state_ptrs_before;

        if self.stats.disk_bytes_read_during_swap != 0 || !self.stats.weight_ptrs_preserved {
            return Err(Diagnostic::cuda_driver(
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
) -> Result<(), Diagnostic> {
    let mut staged = StepInputs::default();
    let dispatch = bundle.package.plan_step(batch, &mut staged);
    for (buf_name, payload) in &staged.buffers {
        engine.stage_input(buf_name, payload)?;
    }
    let prog = engine.program_handle(&dispatch.program_name)?;
    let pending = engine.enqueue(prog, &staged.vars)?;
    engine.synchronize(pending)
}

fn resolve_paged_plane_bytes(
    state_name: &str,
    planes: &BTreeMap<String, PagedPlaneLayout>,
) -> Result<usize, Diagnostic> {
    let plane = planes.get(state_name).ok_or_else(|| {
        Diagnostic::caller_api(
            format!("states.{state_name}"),
            "declared paged plane in merged VMM pool",
            "missing",
            "paged state plane absent from merged VMM pool",
        )
    })?;
    usize::try_from(plane.logical_bytes).map_err(|_| {
        Diagnostic::caller_api(
            format!("states.{state_name}"),
            "plane logical_bytes fitting in usize",
            plane.logical_bytes.to_string(),
            "paged plane byte size overflow",
        )
    })
}

fn resolve_per_seq_plane_bytes(
    state_name: &str,
    planes: &BTreeMap<String, veriengine_pool::PerSeqPlaneLayout>,
) -> Result<usize, Diagnostic> {
    let plane = planes.get(state_name).ok_or_else(|| {
        Diagnostic::caller_api(
            format!("states.{state_name}"),
            "declared per-seq plane layout",
            "missing",
            "per-seq plane missing from merged VMM pool",
        )
    })?;
    usize::try_from(plane.logical_bytes).map_err(|_| {
        Diagnostic::caller_api(
            format!("states.{state_name}"),
            "plane logical_bytes fitting in usize",
            plane.logical_bytes.to_string(),
            "per-seq plane byte size overflow",
        )
    })
}

fn read_active_state_bytes(
    engine: &Engine,
    state_name: &str,
    active_pages: &BTreeMap<String, Vec<u32>>,
    active_slots: &BTreeMap<String, Vec<u32>>,
) -> Result<Vec<u8>, Diagnostic> {
    let pool = engine.state_pools().state(state_name).ok_or_else(|| {
        Diagnostic::caller_api(
            format!("states.{state_name}"),
            "resident VMM state pool",
            "missing",
            "state pool absent from StatePools",
        )
    })?;
    let pool_dbg = StatePoolDebug::new(pool);
    match pool.layout() {
        VmmStateLayout::Paged { planes, .. } => {
            let pbytes = resolve_paged_plane_bytes(state_name, planes)?;
            let pages = active_pages
                .get(state_name)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut out = Vec::with_capacity(pages.len() * pbytes);
            for &pid in pages {
                let bytes = pool_dbg.read_span(StateSpan::PagedPlane {
                    plane: state_name,
                    page: pid,
                })?;
                out.extend_from_slice(&bytes);
            }
            Ok(out)
        }
        VmmStateLayout::PerSeq { planes, .. } => {
            let sbytes = resolve_per_seq_plane_bytes(state_name, planes)?;
            let slots = active_slots
                .get(state_name)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let mut out = Vec::with_capacity(slots.len() * sbytes);
            for &sid in slots {
                let bytes = pool_dbg.read_span(StateSpan::PerSeqPlane {
                    plane: state_name,
                    slot: sid,
                })?;
                out.extend_from_slice(&bytes);
            }
            Ok(out)
        }
    }
}

fn write_active_state_slice(
    engine: &Engine,
    state_name: &str,
    active_pages: &BTreeMap<String, Vec<u32>>,
    active_slots: &BTreeMap<String, Vec<u32>>,
    byte_offset: u64,
    bytes: &[u8],
) -> Result<(), Diagnostic> {
    if bytes.is_empty() {
        return Ok(());
    }
    let pool = engine.state_pools().state(state_name).ok_or_else(|| {
        Diagnostic::caller_api(
            format!("states.{state_name}"),
            "resident VMM state pool",
            "missing",
            "state pool absent from StatePools",
        )
    })?;
    let pool_dbg = StatePoolDebug::new(pool);
    let mut off = usize::try_from(byte_offset).map_err(|_| {
        Diagnostic::caller_api(
            format!("states.{state_name}"),
            "offset fitting in usize",
            byte_offset.to_string(),
            "state byte offset overflow",
        )
    })?;
    let mut src_pos = 0usize;

    match pool.layout() {
        VmmStateLayout::Paged { planes, .. } => {
            let pbytes = resolve_paged_plane_bytes(state_name, planes)?;
            let pages = active_pages
                .get(state_name)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            while src_pos < bytes.len() {
                let page_ord = off / pbytes;
                let in_page = off % pbytes;
                let &pid = pages.get(page_ord).ok_or_else(|| {
                    Diagnostic::caller_api(
                        format!("states.{state_name}"),
                        format!("page ordinal < {}", pages.len()),
                        page_ord.to_string(),
                        "state write slice exceeds active page set",
                    )
                })?;
                let take = (bytes.len() - src_pos).min(pbytes - in_page);
                pool_dbg.write_span_slice(
                    StateSpan::PagedPlane {
                        plane: state_name,
                        page: pid,
                    },
                    in_page,
                    &bytes[src_pos..src_pos + take],
                )?;
                off += take;
                src_pos += take;
            }
            Ok(())
        }
        VmmStateLayout::PerSeq { planes, .. } => {
            let sbytes = resolve_per_seq_plane_bytes(state_name, planes)?;
            let slots = active_slots
                .get(state_name)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            while src_pos < bytes.len() {
                let slot_ord = off / sbytes;
                let in_slot = off % sbytes;
                let &sid = slots.get(slot_ord).ok_or_else(|| {
                    Diagnostic::caller_api(
                        format!("states.{state_name}"),
                        format!("slot ordinal < {}", slots.len()),
                        slot_ord.to_string(),
                        "state write slice exceeds active slot set",
                    )
                })?;
                let take = (bytes.len() - src_pos).min(sbytes - in_slot);
                pool_dbg.write_span_slice(
                    StateSpan::PerSeqPlane {
                        plane: state_name,
                        slot: sid,
                    },
                    in_slot,
                    &bytes[src_pos..src_pos + take],
                )?;
                off += take;
                src_pos += take;
            }
            Ok(())
        }
    }
}
