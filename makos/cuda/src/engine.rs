//! GPU execution [`Engine`], hot-swappable compiled graphs ([`LoadedGraph`]), load-time
//! `cuFuncGetParamInfo` ABI verification, lazy `cuBLASLt` executor, multi-lane bucketed CUDA
//! Graph capture, strict `enqueue` / `synchronize` separation, and zero-weight-copy
//! [`Engine::swap_graph`] hot reload.

mod abi;
mod compiled;
mod cublaslt;
mod derive;
mod loaded;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use makos_step::{BufferKind, ProgramKind, StepGraph, VerifiedStepGraph};

use crate::cupti::{
    self, CuptiTimestampSource, CuptiTraceCapture, GraphCaptureFlagGuard, is_tracing_active,
};
use crate::error::CudaError;
use crate::memory::{CudaEvent, DeviceBuffer};
use crate::resident::{ResidentResources, StatePoolCapacity};
use crate::sys::{CU_STREAM_CAPTURE_MODE_THREAD_LOCAL, CUgraph, CUgraphExec, CudaContext};
use crate::tensors::{RankAssignment, Tensors};
use compiled::{CapturedGraph, GraphBufferBacking, GraphBufferEntry, GraphKey, InputStagingRing};
use derive::{DeriveLivenessMap, DeriveSourceMap, extract_derive_metadata, run_derive_programs};
use loaded::LoadedGraph;

// ============================================================================
// Public Opaque Handles (Zero String Lookup on Hot Path)
// ============================================================================

/// Resolved flat program handle valid for the active [`LoadedGraph`].
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ProgramHandle {
    graph_gen: u64,
    index: usize,
}

/// Resolved flat buffer handle valid for the active [`LoadedGraph`].
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BufferHandle {
    graph_gen: u64,
    index: usize,
}

/// Resolved flat dynamic-variable handle valid for the active [`LoadedGraph`].
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct VarHandle {
    graph_gen: u64,
    index: usize,
}

/// In-flight GPU step handle returned by [`Engine::enqueue`] / [`Engine::enqueue_handles`]
/// and consumed by [`Engine::synchronize`].
///
/// Strictly enforces separation of GPU launch submission from host synchronization. Dropping a
/// `PendingStep` releases its event-slot reservation using pure host atomics (zero CUDA Driver
/// API calls, keeping monitoring/drop threads safe during ahead-of-time launch).
#[must_use = "PendingStep must be passed to Engine::synchronize"]
pub struct PendingStep {
    graph_gen: u64,
    event_slot: usize,
    in_use: Arc<AtomicBool>,
}

impl Drop for PendingStep {
    fn drop(&mut self) {
        self.in_use.store(false, Ordering::Release);
    }
}

/// Runtime options for [`Engine`].
#[derive(Clone, Debug, Default)]
pub struct EngineConfig {
    /// Directories searched for `.cubin` / `.nv_fatbin` artifacts (plus `blobs/<sha256>`).
    pub artifact_roots: Vec<PathBuf>,
    /// Multi-rank topology group assignments (defaults to single-GPU rank 0 of 1).
    pub ranks: RankAssignment,
    /// When `true`, disables CUDA Graph capture and executes every step eagerly.
    pub eager_mode: bool,
    /// When `true`, allocates each `BufferKind::Workspace` separately rather than packing
    /// lifetime-disjoint workspaces into a shared GPU arena (used for differential span debugging).
    pub disable_workspace_reuse: bool,
}

/// Upper bound on simultaneously live `PendingStep` handles to catch leaked handles cleanly.
const MAX_STEP_EVENTS: usize = 256;

/// Single-GPU CUDA execution engine separating long-lived [`ResidentResources`] (weights +
/// permanent fixed-address VMM state pools) from hot-swappable [`LoadedGraph`] (modules +
/// compiled launch tables + bucketed CUDA Graphs).
#[must_use]
pub struct Engine {
    // Field drop order is critical: `profile` (syncing compute lanes, destroying graphs, streams,
    // and unloading modules) MUST drop strictly BEFORE `resident` (which unmaps VMM state pools
    // and frees resident weights).
    loaded: LoadedGraph,
    resident: Arc<ResidentResources>,
    /// Lazily allocated 8×L2 cache flush buffer (allocated only on first `flush_l2_cache()`).
    l2_flush_buf: Option<DeviceBuffer>,
    l2_flush_pattern: u8,
    derive_sources: DeriveSourceMap,
    derive_liveness: DeriveLivenessMap,
    eager_mode: bool,
    disable_workspace_reuse: bool,
    next_generation: u64,
    /// Cumulative number of temporary `Source` buffers freed after `Derive` calls.
    freed_derive_sources: usize,
    /// Peak simultaneously live temporary `Source` buffer bytes during `Derive`.
    peak_live_derive_source_bytes: usize,
}

impl Engine {
    /// Loads a [`VerifiedStepGraph`] onto `ctx`:
    /// 1. Allocates permanent VMM state pools and streams bound weights via `Tensors`;
    /// 2. Verifies `.cubin`/`.nv_fatbin` SHA-256 digests, SM compatibility, and `cuFuncGetParamInfo` ABIs;
    /// 3. Executes all `ProgramKind::Derive` programs with per-call `Source` liveness (allocating
    ///    each `Source` on first use and freeing it immediately after its last consuming call);
    /// 4. Executes all `ProgramKind::Once` initialization programs.
    pub fn load(
        ctx: Arc<CudaContext>,
        verified: VerifiedStepGraph,
        state_caps: &StatePoolCapacity,
        tensors: &dyn Tensors,
        config: EngineConfig,
    ) -> Result<Self, CudaError> {
        let effective_ranks = config.ranks.for_topology(&verified.graph().topology)?;
        let resident = Arc::new(ResidentResources::allocate_and_load_bound_weights(
            Arc::clone(&ctx),
            &verified,
            state_caps,
            tensors,
            &effective_ranks,
        )?);
        let mut loaded = LoadedGraph::compile(
            1,
            Arc::clone(&ctx),
            &verified,
            &resident,
            &config.artifact_roots,
            config.disable_workspace_reuse,
        )?;

        let graph = verified.graph();
        let (derive_sources, derive_liveness) = extract_derive_metadata(graph)?;
        let zero_vars = vec![0u64; loaded.var_names.len()];

        let (freed_derive_sources, peak_live_derive_source_bytes) = run_derive_programs(
            &ctx,
            &resident,
            &mut loaded,
            &derive_sources,
            &derive_liveness,
            tensors,
            &effective_ranks,
            &zero_vars,
        )?;

        // Execute load-time `Once` initialization programs.
        let empty_sources = BTreeMap::new();
        for prog_idx in 0..loaded.programs.len() {
            if !matches!(loaded.programs[prog_idx].kind, ProgramKind::Once) {
                continue;
            }
            loaded.pre_resolve_gemms_for_program(prog_idx, &zero_vars)?;
            loaded.emit_program_calls(prog_idx, &zero_vars, &empty_sources)?;
            loaded.lanes[0].synchronize()?;
        }

        Ok(Self {
            loaded,
            resident,
            l2_flush_buf: None,
            l2_flush_pattern: 0xA5,
            derive_sources,
            derive_liveness,
            eager_mode: config.eager_mode,
            disable_workspace_reuse: config.disable_workspace_reuse,
            next_generation: 2,
            freed_derive_sources,
            peak_live_derive_source_bytes,
        })
    }

    /// Hot-reloads a new [`VerifiedStepGraph`] at a step boundary while reusing 100% of
    /// [`ResidentResources`] (identical weight device addresses, zero disk reads, preserved VMM
    /// state pool contents).
    ///
    /// Atomic on failure: if `new_verified` fails compatibility, SHA-256, SM, or ABI checks,
    /// the previously active graph remains completely intact.
    pub fn swap_graph(
        &mut self,
        new_verified: VerifiedStepGraph,
        artifact_roots: &[PathBuf],
    ) -> Result<(), CudaError> {
        self.resident.verify_swap_graph_compatible(&new_verified)?;
        let new_gen = self.next_generation;
        let new_loaded = LoadedGraph::compile(
            new_gen,
            Arc::clone(self.resident.context()),
            &new_verified,
            &self.resident,
            artifact_roots,
            self.disable_workspace_reuse,
        )?;
        // Synchronize EVERY active compute lane before dropping the previous profile so no
        // secondary lane can still reference unloaded modules or freed scratch buffers.
        for lane in &self.loaded.lanes {
            lane.synchronize()?;
        }
        self.loaded = new_loaded;
        self.next_generation = new_gen.saturating_add(1);
        Ok(())
    }

    /// Overwrites all bound resident weights in place from `tensors` AND re-executes all
    /// load-time `ProgramKind::Derive` programs plus any weight-dependent `ProgramKind::Once`
    /// programs (recomputing derived weights/tables in place at identical permanent device
    /// addresses without invalidating captured CUDA Graphs).
    pub fn refresh_weights_in_place(
        &mut self,
        tensors: &dyn Tensors,
        ranks: &RankAssignment,
    ) -> Result<(), CudaError> {
        let effective_ranks = ranks.for_topology(self.resident.topology())?;
        for lane in &self.loaded.lanes {
            lane.synchronize()?;
        }
        self.resident
            .refresh_bound_weights_internal(tensors, &effective_ranks)?;
        let zero_vars = vec![0u64; self.loaded.var_names.len()];
        if self.resident.has_derive_programs() {
            let ctx = Arc::clone(self.resident.context());
            let (freed, peak) = run_derive_programs(
                &ctx,
                &self.resident,
                &mut self.loaded,
                &self.derive_sources,
                &self.derive_liveness,
                tensors,
                &effective_ranks,
                &zero_vars,
            )?;
            self.freed_derive_sources = self.freed_derive_sources.saturating_add(freed);
            self.peak_live_derive_source_bytes = self.peak_live_derive_source_bytes.max(peak);
        }
        if self.resident.has_weight_dependent_once() {
            let empty_sources = BTreeMap::new();
            for prog_idx in 0..self.loaded.programs.len() {
                if !self.loaded.programs[prog_idx].weight_dependent_once {
                    continue;
                }
                self.loaded
                    .pre_resolve_gemms_for_program(prog_idx, &zero_vars)?;
                self.loaded
                    .emit_program_calls(prog_idx, &zero_vars, &empty_sources)?;
                self.loaded.lanes[0].synchronize()?;
            }
        }
        Ok(())
    }

    /// Borrows the long-lived [`ResidentResources`] (weights, VMM state pools, VeriCache transfers).
    pub fn resident(&self) -> &ResidentResources {
        &self.resident
    }

    /// Borrows the verified [`StepGraph`] metadata for the currently loaded graph.
    pub fn active_graph(&self) -> &StepGraph {
        &self.loaded.graph
    }

    /// Monotonic generation counter incremented on every [`Engine::swap_graph`] hot swap.
    #[must_use]
    pub fn active_graph_generation(&self) -> u64 {
        self.loaded.generation
    }

    /// Clones a shared `Arc<ResidentResources>` handle so callers can overlap dedicated
    /// transfer-stream operations (`CopyPlan`, `VeriCache` sessions) with concurrent
    /// compute steps on `Engine`.
    pub fn resident_arc(&self) -> Arc<ResidentResources> {
        Arc::clone(&self.resident)
    }

    /// Synchronizes the primary compute stream (`lane 0`) at coarse-grained turn, archive,
    /// or verification boundaries. Hot-path step execution must continue using the split
    /// [`Engine::enqueue`] / [`Engine::synchronize`] contract.
    pub fn synchronize_compute(&self) -> Result<(), CudaError> {
        self.loaded.lanes[0].synchronize()
    }

    /// Returns the raw `CUstream` handle (cast to `usize`) of the primary compute stream (`lane 0`)
    /// for registration via [`crate::ResidentCacheSession::register_engine_compute_stream`].
    pub(crate) fn primary_compute_stream_raw(&self) -> usize {
        self.loaded.lanes[0].raw() as usize
    }

    /// Executes a [`makos_pool::CopyPlan`] asynchronously on the dedicated transfer stream with a
    /// non-blocking bidirectional CUDA event fence against `lane 0` (zero host stream sync).
    pub fn apply_copy_plan_async(&self, plan: &makos_pool::CopyPlan) -> Result<(), CudaError> {
        self.resident
            .apply_copy_plan_async(plan, &self.loaded.lanes[0])
    }

    /// Number of temporary `Source` buffers freed immediately after `Derive` at load time.
    pub fn freed_derive_source_count(&self) -> usize {
        self.freed_derive_sources
    }

    /// Peak simultaneously live temporary `Source` buffer bytes during load-time `Derive`.
    pub fn peak_live_derive_source_bytes(&self) -> usize {
        self.peak_live_derive_source_bytes
    }

    /// Toggles eager execution mode (`true` bypasses CUDA Graph capture/replay).
    pub fn set_eager_mode(&mut self, eager: bool) {
        self.eager_mode = eager;
    }

    /// Returns whether eager mode is currently enabled.
    pub fn is_eager_mode(&self) -> bool {
        self.eager_mode
    }

    /// Number of captured CUDA Graph shape buckets currently cached in the active graph.
    pub fn captured_graph_count(&self) -> usize {
        self.loaded.graphs.len()
    }

    /// Returns `(allocated_workspace_bytes, unshared_workspace_bytes)` for the active graph.
    #[must_use]
    pub fn workspace_memory_stats(&self) -> (usize, usize) {
        (
            self.loaded.workspace_allocated_bytes,
            self.loaded.workspace_unshared_bytes,
        )
    }

    /// Evicts the GPU L2 cache by streaming an alternating byte pattern across an `8 × L2`
    /// device buffer on `lanes[0]` and synchronizing, returning the flushed byte count.
    ///
    /// Intended for cold-cache in-situ benchmarking; the scratch buffer is allocated lazily on
    /// first invocation so normal online serving pays zero memory or runtime cost.
    pub fn flush_l2_cache(&mut self) -> Result<usize, CudaError> {
        let l2_bytes = self.loaded.ctx.l2_cache_size_bytes();
        let flush_bytes = l2_bytes.saturating_mul(8).max(8 * 1024 * 1024);
        if self
            .l2_flush_buf
            .as_ref()
            .is_none_or(|b| b.size_bytes() < flush_bytes)
        {
            self.l2_flush_buf = Some(DeviceBuffer::alloc_zeroed(
                Arc::clone(&self.loaded.ctx),
                flush_bytes,
            )?);
        }
        self.l2_flush_pattern = self.l2_flush_pattern.wrapping_add(0x5A);
        if let Some(ref buf) = self.l2_flush_buf {
            buf.fill_byte_on_stream(self.l2_flush_pattern, &self.loaded.lanes[0])?;
            self.loaded.lanes[0].synchronize()?;
        }
        Ok(flush_bytes)
    }

    /// Enables built-in on-demand CUPTI kernel timing (runtime `dlopen` of `libcupti.so`).
    ///
    /// Automatically negotiates Blackwell Hardware Event System (`HES`) timestamps when available
    /// and falls back cleanly to CUPTI Activity software timestamps on Hopper (`sm_90a`) and older
    /// GPUs. When inactive (default), `Engine` incurs zero CUPTI overhead.
    pub fn begin_cupti_trace(&mut self) -> Result<CuptiTimestampSource, CudaError> {
        for lane in &self.loaded.lanes {
            lane.synchronize()?;
        }
        cupti::begin_session(&self.loaded.ctx)
    }

    /// Synchronizes all active compute lanes, flushes buffered CUPTI records, disables CUPTI
    /// collection, and returns attributed per-kernel timing records.
    pub fn end_cupti_trace(&mut self) -> Result<CuptiTraceCapture, CudaError> {
        for lane in &self.loaded.lanes {
            lane.synchronize()?;
        }
        cupti::end_session(&self.loaded.ctx)
    }

    /// Returns `true` when an on-demand CUPTI trace session is currently active.
    #[must_use]
    pub fn is_cupti_tracing(&self) -> bool {
        is_tracing_active()
    }

    /// Resolves a `Step` program name to a flat [`ProgramHandle`] (call once after load / `swap_graph`).
    pub fn program_handle(&self, name: &str) -> Result<ProgramHandle, CudaError> {
        let &index = self.loaded.program_index_map.get(name).ok_or_else(|| {
            CudaError::caller_api(
                format!("program_handle({name})"),
                "declared Step program name",
                name,
                "program not found in active graph",
            )
        })?;
        if !matches!(self.loaded.programs[index].kind, ProgramKind::Step { .. }) {
            return Err(CudaError::caller_api(
                format!("program_handle({name})"),
                "ProgramKind::Step",
                format!("{:?}", self.loaded.programs[index].kind),
                "only Step programs can be enqueued at runtime",
            ));
        }
        Ok(ProgramHandle {
            graph_gen: self.loaded.generation,
            index,
        })
    }

    /// Resolves a graph-owned Input/Output/InOut buffer name to a flat [`BufferHandle`].
    pub fn buffer_handle(&self, name: &str) -> Result<BufferHandle, CudaError> {
        let &index = self.loaded.buffer_index_map.get(name).ok_or_else(|| {
            CudaError::caller_api(
                format!("buffer_handle({name})"),
                "declared Input/Output/InOut buffer name",
                name,
                "buffer not found in active graph",
            )
        })?;
        Ok(BufferHandle {
            graph_gen: self.loaded.generation,
            index,
        })
    }

    /// Resolves a declared dynamic variable name to a flat [`VarHandle`] for zero-string-lookup
    /// hot-path submission via [`Engine::enqueue_handles`].
    pub fn var_handle(&self, name: &str) -> Result<VarHandle, CudaError> {
        let &index = self.loaded.var_index_map.get(name).ok_or_else(|| {
            CudaError::caller_api(
                format!("var_handle({name})"),
                "declared StepGraph var name",
                name,
                "variable not found in active graph",
            )
        })?;
        Ok(VarHandle {
            graph_gen: self.loaded.generation,
            index,
        })
    }

    /// Asynchronously uploads host input bytes into an `Input` or `InOut` buffer by flat
    /// [`BufferHandle`] via the loaded graph's double-buffered pinned host staging ring, strictly
    /// stream-ordered ahead of the next [`Engine::enqueue`] with **zero host-GPU stream sync**.
    pub fn stage_input_handle(
        &mut self,
        handle: BufferHandle,
        bytes: &[u8],
    ) -> Result<(), CudaError> {
        let entry = self.resolve_buffer_entry(handle, "stage_input_handle")?;
        if !matches!(entry.kind, BufferKind::Input { .. } | BufferKind::InOut) {
            return Err(CudaError::caller_api(
                format!("buffers.{}", entry.name),
                "BufferKind::Input or InOut",
                format!("{:?}", entry.kind),
                "cannot stage host input to non-input buffer",
            ));
        }
        let dst_cap = entry.size_bytes();
        let dst_ptr = entry.device_ptr(self.loaded.workspace_arena.as_ref());
        if bytes.len() > dst_cap {
            return Err(CudaError::caller_api(
                format!("buffers.{}", entry.name),
                format!("<= {dst_cap} bytes"),
                format!("{} bytes", bytes.len()),
                "staged host-to-device input exceeds device buffer capacity",
            ));
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let ctx = Arc::clone(&self.loaded.ctx);
        if self.loaded.input_staging.is_none() {
            self.loaded.input_staging = Some(InputStagingRing::new(Arc::clone(&ctx), bytes.len())?);
        }
        let stream = &self.loaded.lanes[0];
        if let Some(ref mut ring) = self.loaded.input_staging {
            ring.stage_copy(&ctx, dst_ptr, bytes, stream)?;
        }
        Ok(())
    }

    /// Asynchronously uploads host input bytes into an `Input` or `InOut` buffer by name with
    /// zero host-GPU stream synchronization.
    pub fn stage_input(&mut self, name: &str, bytes: &[u8]) -> Result<(), CudaError> {
        let handle = self.buffer_handle(name)?;
        self.stage_input_handle(handle, bytes)
    }

    /// Synchronously uploads host input bytes into an `Input` or `InOut` buffer by flat
    /// [`BufferHandle`], ordered on `lanes[0]`. Prefer [`Engine::stage_input_handle`] on the
    /// hot path to avoid per-buffer host synchronization stalls.
    pub fn write_input_handle(&self, handle: BufferHandle, bytes: &[u8]) -> Result<(), CudaError> {
        let entry = self.resolve_buffer_entry(handle, "write_input_handle")?;
        if !matches!(entry.kind, BufferKind::Input { .. } | BufferKind::InOut) {
            return Err(CudaError::caller_api(
                format!("buffers.{}", entry.name),
                "BufferKind::Input or InOut",
                format!("{:?}", entry.kind),
                "cannot write host input to non-input buffer",
            ));
        }
        self.copy_to_profile_entry(handle.index, 0, bytes)
    }

    /// Copies host input bytes into an `Input` or `InOut` buffer by name.
    pub fn write_input(&self, name: &str, bytes: &[u8]) -> Result<(), CudaError> {
        let handle = self.buffer_handle(name)?;
        self.write_input_handle(handle, bytes)
    }

    /// Reads device bytes back from an `Output` or `InOut` buffer by flat [`BufferHandle`],
    /// strictly ordered on the compute stream (`lanes[0]`).
    pub fn read_output_handle(
        &self,
        handle: BufferHandle,
        dst: &mut [u8],
    ) -> Result<(), CudaError> {
        let entry = self.resolve_buffer_entry(handle, "read_output_handle")?;
        if !matches!(entry.kind, BufferKind::Output { .. } | BufferKind::InOut) {
            return Err(CudaError::caller_api(
                format!("buffers.{}", entry.name),
                "BufferKind::Output or InOut",
                format!("{:?}", entry.kind),
                "cannot read host output from non-output buffer",
            ));
        }
        self.copy_from_profile_entry(handle.index, 0, dst)
    }

    /// Reads device bytes back from an `Output` or `InOut` buffer by name.
    pub fn read_output(&self, name: &str, dst: &mut [u8]) -> Result<(), CudaError> {
        let handle = self.buffer_handle(name)?;
        self.read_output_handle(handle, dst)
    }

    /// Enqueues a single GPU step asynchronously using pre-resolved flat [`VarHandle`]s with
    /// zero string lookups on the hot path.
    pub fn enqueue_handles(
        &mut self,
        program: ProgramHandle,
        vars: &[(VarHandle, u64)],
    ) -> Result<PendingStep, CudaError> {
        if program.graph_gen != self.loaded.generation {
            return Err(CudaError::caller_api(
                "Engine::enqueue_handles",
                format!(
                    "ProgramHandle from active graph gen {}",
                    self.loaded.generation
                ),
                format!("stale handle from gen {}", program.graph_gen),
                "stale ProgramHandle used after swap_graph",
            ));
        }
        let var_vals = self.validate_and_pack_var_handles(program.index, vars)?;
        self.enqueue_packed_vars(program.index, &var_vals)
    }

    /// Enqueues a single GPU step asynchronously without blocking the host thread.
    ///
    /// Returns a [`PendingStep`] that must be waited via [`Engine::synchronize`] before reading
    /// step outputs. This strict split guarantees multi-GPU callers can enqueue every rank
    /// before synchronizing any rank.
    pub fn enqueue(
        &mut self,
        program: ProgramHandle,
        vars: &BTreeMap<String, u64>,
    ) -> Result<PendingStep, CudaError> {
        if program.graph_gen != self.loaded.generation {
            return Err(CudaError::caller_api(
                "Engine::enqueue",
                format!(
                    "ProgramHandle from active graph gen {}",
                    self.loaded.generation
                ),
                format!("stale handle from gen {}", program.graph_gen),
                "stale ProgramHandle used after swap_graph",
            ));
        }
        let var_vals = self.validate_and_pack_vars(program.index, vars)?;
        self.enqueue_packed_vars(program.index, &var_vals)
    }

    fn enqueue_packed_vars(
        &mut self,
        prog_idx: usize,
        var_vals: &[u64],
    ) -> Result<PendingStep, CudaError> {
        // Reserve a step-completion event slot BEFORE sealing staged inputs or launching any GPU
        // work so hitting `MAX_STEP_EVENTS` rejects cleanly without mutating GPU state.
        let (event_slot, in_use) = self.acquire_step_event_slot()?;

        let launch_res: Result<(), CudaError> = (|| {
            let prog_graph_capture = self.loaded.programs[prog_idx].graph_capture;
            let use_graph = !self.eager_mode && prog_graph_capture;

            self.loaded
                .pre_resolve_gemms_for_program(prog_idx, var_vals)?;

            // Seal any asynchronously staged inputs on `lanes[0]` BEFORE kernel/graph launch so the
            // staging slot's completion event fires as soon as H2D DMA finishes (never waiting on compute).
            if let Some(ref mut ring) = self.loaded.input_staging {
                ring.seal_step_uploads(&self.loaded.lanes[0])?;
            }

            let empty_sources = BTreeMap::new();
            if use_graph {
                let bucket_vars: Vec<u64> = self.loaded.programs[prog_idx]
                    .used_var_indices
                    .iter()
                    .map(|&idx| var_vals[idx])
                    .collect();
                let key = GraphKey {
                    program_idx: prog_idx,
                    var_values: bucket_vars,
                };

                let need_capture = match self.loaded.graphs.get(&key) {
                    None => true,
                    Some(existing) => is_tracing_active() && !existing.cupti_attributed,
                };
                if need_capture {
                    let captured = self.capture_graph_bucket(prog_idx, var_vals, &empty_sources)?;
                    self.loaded.graphs.insert(key.clone(), captured);
                }

                let exec = self.loaded.graphs[&key].exec;
                self.loaded.ctx.bind_current()?;
                // SAFETY: `exec` is a valid instantiated `CUgraphExec` owned by `self.loaded.graphs`
                // and `self.loaded.lanes[0]` is a live stream on `self.loaded.ctx`.
                let rc = unsafe {
                    (self.loaded.ctx.driver().cuGraphLaunch)(exec, self.loaded.lanes[0].raw())
                };
                self.loaded.ctx.driver().check(rc, "cuGraphLaunch")?;
            } else {
                self.loaded
                    .emit_program_calls(prog_idx, var_vals, &empty_sources)?;
            }

            self.loaded.step_events[event_slot]
                .0
                .record(&self.loaded.lanes[0])
        })();

        if let Err(err) = launch_res {
            in_use.store(false, Ordering::Release);
            return Err(err);
        }

        Ok(PendingStep {
            graph_gen: self.loaded.generation,
            event_slot,
            in_use,
        })
    }

    fn acquire_step_event_slot(&mut self) -> Result<(usize, Arc<AtomicBool>), CudaError> {
        for (idx, (_, flag)) in self.loaded.step_events.iter().enumerate() {
            if flag
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok((idx, Arc::clone(flag)));
            }
        }
        if self.loaded.step_events.len() >= MAX_STEP_EVENTS {
            return Err(CudaError::caller_api(
                "Engine::enqueue",
                format!("< {MAX_STEP_EVENTS} simultaneously live PendingStep handles"),
                self.loaded.step_events.len().to_string(),
                "too many unsynchronized PendingStep handles in flight",
            ));
        }
        let ev = CudaEvent::new(Arc::clone(&self.loaded.ctx))?;
        let flag = Arc::new(AtomicBool::new(true));
        let idx = self.loaded.step_events.len();
        self.loaded.step_events.push((ev, Arc::clone(&flag)));
        Ok((idx, flag))
    }

    /// Waits for a previously enqueued [`PendingStep`] to complete on the GPU.
    pub fn synchronize(&self, pending: PendingStep) -> Result<(), CudaError> {
        if pending.graph_gen != self.loaded.generation {
            return Err(CudaError::caller_api(
                "Engine::synchronize",
                format!(
                    "PendingStep from active graph gen {}",
                    self.loaded.generation
                ),
                format!("stale handle from gen {}", pending.graph_gen),
                "stale PendingStep used after swap_graph",
            ));
        }
        self.loaded.step_events[pending.event_slot].0.synchronize()
    }

    /// Executes a contiguous call sub-range `call_range` (`start..end`) of `program` eagerly
    /// and synchronizes all compute lanes before returning (used by Span differential replay
    /// and intermediate layer tensor inspection).
    pub fn run_call_range_eager(
        &mut self,
        program: ProgramHandle,
        vars: &BTreeMap<String, u64>,
        call_range: Range<usize>,
    ) -> Result<(), CudaError> {
        if program.graph_gen != self.loaded.generation {
            return Err(CudaError::caller_api(
                "Engine::run_call_range_eager",
                format!(
                    "ProgramHandle from active graph gen {}",
                    self.loaded.generation
                ),
                format!("stale handle from gen {}", program.graph_gen),
                "stale ProgramHandle used after swap_graph",
            ));
        }
        let total_calls = self.loaded.programs[program.index].calls.len();
        if call_range.start > call_range.end || call_range.end > total_calls {
            return Err(CudaError::caller_api(
                "Engine::run_call_range_eager.call_range",
                format!("0 <= start <= end <= {total_calls}"),
                format!("{}..{}", call_range.start, call_range.end),
                "call range out of bounds for Step program",
            ));
        }
        let var_vals = self.validate_and_pack_vars(program.index, vars)?;
        if call_range.is_empty() {
            return Ok(());
        }
        self.loaded
            .pre_resolve_gemms_for_range(program.index, &var_vals, call_range.clone())?;
        if let Some(ref mut ring) = self.loaded.input_staging {
            ring.seal_step_uploads(&self.loaded.lanes[0])?;
        }
        let empty_sources = BTreeMap::new();
        self.loaded.emit_program_call_range(
            program.index,
            &var_vals,
            &empty_sources,
            call_range,
        )?;
        self.loaded.lanes[0].synchronize()
    }

    /// Returns allocated device capacity in bytes for a mutable profile buffer (`Input`, `Output`,
    /// `InOut`, `Workspace`) or resident `Carry` buffer.
    pub fn buffer_size_bytes(&self, name: &str) -> Result<usize, CudaError> {
        if let Some(&idx) = self.loaded.buffer_index_map.get(name) {
            return Ok(self.loaded.profile_buffers[idx].size_bytes());
        }
        if let Some(carry) = self.resident.carry_buffer(name) {
            return Ok(carry.size_bytes());
        }
        Err(CudaError::caller_api(
            format!("buffer_size_bytes({name})"),
            "declared mutable buffer (Input/Output/InOut/Workspace/Carry)",
            name,
            "buffer not found in active graph or resident carry set",
        ))
    }

    /// Debug readback of any profile buffer (`Input`/`Output`/`InOut`/`Workspace`) or resident
    /// `Carry`/`Weight` buffer at `[byte_offset..byte_offset + dst.len())`, ordered on `lanes[0]`.
    pub fn read_buffer_debug(
        &self,
        name: &str,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), CudaError> {
        if let Some(&idx) = self.loaded.buffer_index_map.get(name) {
            let entry = &self.loaded.profile_buffers[idx];
            if matches!(entry.kind, BufferKind::Peer { .. }) {
                return Err(CudaError::caller_api(
                    format!("buffers.{name}"),
                    "non-Peer readable buffer",
                    format!("{:?}", entry.kind),
                    "cannot debug-read Peer table buffer",
                ));
            }
            return self.copy_from_profile_entry(idx, byte_offset, dst);
        }
        if let Some(carry) = self.resident.carry_buffer(name) {
            return carry.copy_to_host_on_stream(byte_offset, dst, &self.loaded.lanes[0]);
        }
        if let Some(weight) = self.resident.weight(name) {
            return weight
                .buffer
                .copy_to_host_on_stream(byte_offset, dst, &self.loaded.lanes[0]);
        }
        Err(CudaError::caller_api(
            format!("read_buffer_debug({name})"),
            "declared Input/Output/InOut/Workspace/Carry/Weight buffer",
            name,
            "buffer not found in active graph or resident set",
        ))
    }

    /// Debug write to any mutable profile buffer (`Input`/`Output`/`InOut`/`Workspace`) or
    /// resident `Carry` buffer at `[byte_offset..byte_offset + src.len())`, ordered on `lanes[0]`.
    /// Rejects writes to read-only `Weight` or `Peer` buffers.
    pub fn write_buffer_debug(
        &self,
        name: &str,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        if let Some(&idx) = self.loaded.buffer_index_map.get(name) {
            let entry = &self.loaded.profile_buffers[idx];
            if matches!(entry.kind, BufferKind::Peer { .. }) {
                return Err(CudaError::caller_api(
                    format!("buffers.{name}"),
                    "mutable Input/Output/InOut/Workspace/Carry buffer",
                    format!("{:?}", entry.kind),
                    "cannot debug-write read-only Peer buffer",
                ));
            }
            return self.copy_to_profile_entry(idx, byte_offset, src);
        }
        if let Some(carry) = self.resident.carry_buffer(name) {
            return carry.copy_from_host_on_stream(byte_offset, src, &self.loaded.lanes[0]);
        }
        if self.resident.weight(name).is_some() {
            return Err(CudaError::caller_api(
                format!("buffers.{name}"),
                "mutable Input/Output/InOut/Workspace/Carry buffer",
                "BufferKind::Weight",
                "cannot debug-write immutable resident Weight buffer",
            ));
        }
        Err(CudaError::caller_api(
            format!("write_buffer_debug({name})"),
            "declared Input/Output/InOut/Workspace/Carry buffer",
            name,
            "buffer not found in active graph or resident carry set",
        ))
    }

    /// Zero-fills all `Workspace` and `Output` buffers in the active graph on `lanes[0]` and
    /// synchronizes so differential replay trials start from clean device memory.
    pub fn zero_workspaces(&self) -> Result<(), CudaError> {
        if let Some(ref arena) = self.loaded.workspace_arena {
            arena.zero_on_stream(&self.loaded.lanes[0])?;
        }
        for entry in &self.loaded.profile_buffers {
            if matches!(
                entry.kind,
                BufferKind::Workspace | BufferKind::Output { .. }
            ) && let GraphBufferBacking::Owned(ref buf) = entry.backing
            {
                buf.zero_on_stream(&self.loaded.lanes[0])?;
            }
        }
        self.loaded.lanes[0].synchronize()
    }

    fn copy_to_profile_entry(
        &self,
        entry_idx: usize,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        let entry = &self.loaded.profile_buffers[entry_idx];
        let cap = entry.size_bytes();
        let end = byte_offset.checked_add(src.len()).ok_or_else(|| {
            CudaError::caller_api(
                format!("buffers.{}", entry.name),
                "in-bounds offset",
                "overflow",
                "offset overflow",
            )
        })?;
        if end > cap {
            return Err(CudaError::caller_api(
                format!("buffers.{}", entry.name),
                format!("<= {cap} bytes"),
                format!("{byte_offset} + {} bytes", src.len()),
                "host-to-device copy exceeds buffer capacity",
            ));
        }
        match &entry.backing {
            GraphBufferBacking::Owned(buf) => {
                buf.copy_from_host_on_stream(byte_offset, src, &self.loaded.lanes[0])
            }
            GraphBufferBacking::WorkspaceSlice { arena_offset, .. } => {
                let arena = self.loaded.workspace_arena.as_ref().ok_or_else(|| {
                    CudaError::cuda_driver(
                        format!("buffers.{}", entry.name),
                        "allocated shared workspace arena",
                        "None",
                        "workspace slice missing backing arena",
                    )
                })?;
                arena.copy_from_host_on_stream(
                    arena_offset + byte_offset,
                    src,
                    &self.loaded.lanes[0],
                )
            }
        }
    }

    fn copy_from_profile_entry(
        &self,
        entry_idx: usize,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), CudaError> {
        let entry = &self.loaded.profile_buffers[entry_idx];
        let cap = entry.size_bytes();
        let end = byte_offset.checked_add(dst.len()).ok_or_else(|| {
            CudaError::caller_api(
                format!("buffers.{}", entry.name),
                "in-bounds offset",
                "overflow",
                "offset overflow",
            )
        })?;
        if end > cap {
            return Err(CudaError::caller_api(
                format!("buffers.{}", entry.name),
                format!("<= {cap} bytes"),
                format!("{byte_offset} + {} bytes", dst.len()),
                "device-to-host copy exceeds buffer capacity",
            ));
        }
        match &entry.backing {
            GraphBufferBacking::Owned(buf) => {
                buf.copy_to_host_on_stream(byte_offset, dst, &self.loaded.lanes[0])
            }
            GraphBufferBacking::WorkspaceSlice { arena_offset, .. } => {
                let arena = self.loaded.workspace_arena.as_ref().ok_or_else(|| {
                    CudaError::cuda_driver(
                        format!("buffers.{}", entry.name),
                        "allocated shared workspace arena",
                        "None",
                        "workspace slice missing backing arena",
                    )
                })?;
                arena.copy_to_host_on_stream(arena_offset + byte_offset, dst, &self.loaded.lanes[0])
            }
        }
    }

    fn capture_graph_bucket(
        &self,
        prog_idx: usize,
        var_vals: &[u64],
        derive_sources: &BTreeMap<String, u64>,
    ) -> Result<CapturedGraph, CudaError> {
        let ctx = &self.loaded.ctx;
        let driver = ctx.driver();
        let stream0 = &self.loaded.lanes[0];
        let (emit_res, end_rc, graph) = {
            // Hold the exclusive per-device capture guard across `cuStreamBeginCapture` ..
            // `cuStreamEndCapture` so concurrent threads sharing this GPU's primary context
            // cannot run `cuModuleUnload` / `cuMemFree` / VMM teardown / `cublasLtDestroy`
            // and invalidate the stream capture (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`).
            let _capture_guard = ctx.lock_graph_capture();
            let _cupti_capture_flag = GraphCaptureFlagGuard::enter();
            ctx.bind_current()?;

            // SAFETY: Beginning thread-local stream capture on `stream0` (non-blocking stream).
            let rc = unsafe {
                (driver.cuStreamBeginCapture)(stream0.raw(), CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            };
            driver.check(rc, "cuStreamBeginCapture")?;

            let emit_res = self
                .loaded
                .emit_program_calls(prog_idx, var_vals, derive_sources);
            let mut graph: CUgraph = std::ptr::null_mut();
            // SAFETY: Always end stream capture even if `emit_program_calls` failed so the stream
            // never remains stuck in capturing state.
            let end_rc = unsafe { (driver.cuStreamEndCapture)(stream0.raw(), &mut graph) };
            (emit_res, end_rc, graph)
        };

        let _lifecycle = ctx.lock_context_lifecycle();
        if let Err(err) = emit_res {
            if !graph.is_null() {
                // SAFETY: Release any partial `CUgraph` returned by `cuStreamEndCapture` on error.
                unsafe {
                    let _ = (driver.cuGraphDestroy)(graph);
                }
            }
            return Err(err);
        }
        if let Err(err) = driver.check(end_rc, "cuStreamEndCapture") {
            if !graph.is_null() {
                // SAFETY: Release `CUgraph` handle if driver populated it alongside error status.
                unsafe {
                    let _ = (driver.cuGraphDestroy)(graph);
                }
            }
            return Err(err);
        }

        let mut exec: CUgraphExec = std::ptr::null_mut();
        // SAFETY: `graph` is a valid captured `CUgraph` returned by `cuStreamEndCapture`.
        let inst_rc = unsafe { (driver.cuGraphInstantiateWithFlags)(&mut exec, graph, 0) };
        // SAFETY: Destroy temporary `CUgraph` template regardless of instantiation result.
        unsafe {
            let _ = (driver.cuGraphDestroy)(graph);
        }
        driver.check(inst_rc, "cuGraphInstantiateWithFlags")?;

        let cupti_attributed = is_tracing_active();
        Ok(CapturedGraph {
            ctx: Arc::clone(ctx),
            exec,
            cupti_attributed,
        })
    }

    fn validate_and_pack_var_handles(
        &self,
        prog_idx: usize,
        vars: &[(VarHandle, u64)],
    ) -> Result<Vec<u64>, CudaError> {
        let n = self.loaded.var_names.len();
        let mut out = vec![0u64; n];
        let mut provided = vec![false; n];
        for &(handle, val) in vars {
            if handle.graph_gen != self.loaded.generation {
                return Err(CudaError::caller_api(
                    "Engine::enqueue_handles",
                    format!("VarHandle from active graph gen {}", self.loaded.generation),
                    format!("stale handle from gen {}", handle.graph_gen),
                    "stale VarHandle used after swap_graph",
                ));
            }
            if handle.index >= n {
                return Err(CudaError::caller_api(
                    "Engine::enqueue_handles",
                    format!("var index < {n}"),
                    handle.index.to_string(),
                    "invalid VarHandle index",
                ));
            }
            let max = self.loaded.var_maxes[handle.index];
            if val == 0 || val > max {
                let name = &self.loaded.var_names[handle.index];
                return Err(CudaError::caller_api(
                    format!("vars.{name}"),
                    format!("1..={max}"),
                    val.to_string(),
                    "runtime var value out of declared bounds",
                ));
            }
            out[handle.index] = val;
            provided[handle.index] = true;
        }
        for &idx in &self.loaded.programs[prog_idx].used_var_indices {
            if !provided[idx] {
                let name = &self.loaded.var_names[idx];
                let max = self.loaded.var_maxes[idx];
                return Err(CudaError::caller_api(
                    format!("vars.{name}"),
                    format!("value in 1..={max}"),
                    "missing",
                    "required runtime var not supplied to Engine::enqueue_handles",
                ));
            }
        }
        Ok(out)
    }

    fn validate_and_pack_vars(
        &self,
        prog_idx: usize,
        vars: &BTreeMap<String, u64>,
    ) -> Result<Vec<u64>, CudaError> {
        let mut out = vec![0u64; self.loaded.var_names.len()];
        let required = &self.loaded.programs[prog_idx].used_var_indices;
        for &idx in required {
            let name = &self.loaded.var_names[idx];
            let max = self.loaded.var_maxes[idx];
            let &val = vars.get(name).ok_or_else(|| {
                CudaError::caller_api(
                    format!("vars.{name}"),
                    format!("value in 1..={max}"),
                    "missing",
                    "required runtime var not supplied to Engine::enqueue",
                )
            })?;
            if val == 0 || val > max {
                return Err(CudaError::caller_api(
                    format!("vars.{name}"),
                    format!("1..={max}"),
                    val.to_string(),
                    "runtime var value out of declared bounds",
                ));
            }
            out[idx] = val;
        }
        // Validate every supplied var name and bound (reject typos instead of silently ignoring).
        for (name, &val) in vars {
            let Some(&idx) = self.loaded.var_index_map.get(name) else {
                return Err(CudaError::caller_api(
                    format!("vars.{name}"),
                    "declared StepGraph var name",
                    name,
                    "undeclared runtime var supplied to Engine::enqueue",
                ));
            };
            let max = self.loaded.var_maxes[idx];
            if val == 0 || val > max {
                return Err(CudaError::caller_api(
                    format!("vars.{name}"),
                    format!("1..={max}"),
                    val.to_string(),
                    "runtime var value out of declared bounds",
                ));
            }
            out[idx] = val;
        }
        Ok(out)
    }

    fn resolve_buffer_entry(
        &self,
        handle: BufferHandle,
        op: &str,
    ) -> Result<&GraphBufferEntry, CudaError> {
        if handle.graph_gen != self.loaded.generation {
            return Err(CudaError::caller_api(
                op,
                format!(
                    "BufferHandle from active graph gen {}",
                    self.loaded.generation
                ),
                format!("stale handle from gen {}", handle.graph_gen),
                "stale BufferHandle used after swap_graph",
            ));
        }
        self.loaded
            .profile_buffers
            .get(handle.index)
            .ok_or_else(|| {
                CudaError::caller_api(
                    op,
                    format!("buffer index < {}", self.loaded.profile_buffers.len()),
                    handle.index.to_string(),
                    "invalid BufferHandle index",
                )
            })
    }
}
