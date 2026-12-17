//! Online GPU execution [`Engine`] coordinating [`StatePools`], private resident weights,
//! hot-swappable [`CompiledGraph`] artifacts, and reusable [`GraphExecutor`] facilities.
//!
//! Offline span debugging, buffer inspection, L2 cache flushing, and CUPTI profiling are
//! isolated in [`crate::debug`] and [`crate::cupti`].

mod abi;
mod compile;
mod compiled;
mod cublaslt;
mod derive;
mod distributed;
mod executor;
mod graph_cache;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use veriengine_pool::{CopyPlan, PagedFrameLayout};
use veriengine_step::{
    Access, BufferKind, ProgramKind, StepGraph, VerifiedStepGraph, graph_ir,
    verify_swap_graph_compatible,
};
use veriengine_weights::{RankAssignment, WeightBindings, resolve_weight_bind};

use compile::{
    CompileGraphInput, CompiledGraph, PreloadedModules, preverify_graph_artifacts,
    preverify_graph_artifacts_for_sm,
};
use compiled::{GraphBufferBacking, GraphBufferEntry};
use derive::run_init_programs;
use distributed::DistributedState;
use executor::GraphExecutor;

use crate::error::CudaError;
use crate::state_pool::{ComputeStreamRef, StatePoolCapacity, StatePools};
use crate::sys::{CudaContext, UnixGroupBootstrap, VmmRegion};
use crate::weights::{PreparedWeightRefresh, Tensors, WeightRefreshSpec, WeightStore};

// ============================================================================
// Public Opaque Handles (Zero String Lookup on Hot Path)
// ============================================================================

/// Resolved flat program handle valid for the active compiled graph.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ProgramHandle {
    graph_gen: u64,
    index: usize,
}

/// Resolved flat buffer handle valid for the active compiled graph.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BufferHandle {
    graph_gen: u64,
    index: usize,
}

/// Resolved flat dynamic-variable handle valid for the active compiled graph.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct VarHandle {
    pub(super) graph_gen: u64,
    pub(super) index: usize,
}

/// In-flight GPU step handle returned by [`Engine`] `enqueue` / `enqueue_handles`
/// and consumed by `synchronize`.
///
/// Dropping a `PendingStep` releases its event-slot reservation using pure host atomics (zero
/// CUDA Driver API calls, keeping monitoring/drop threads safe during ahead-of-time launch).
#[must_use = "PendingStep must be passed to Engine::synchronize"]
pub struct PendingStep {
    pub(super) graph_gen: u64,
    pub(super) event_slot: usize,
    pub(super) in_use: Arc<AtomicBool>,
}

impl Drop for PendingStep {
    fn drop(&mut self) {
        self.in_use.store(false, Ordering::Release);
    }
}

/// Runtime options for [`Engine`].
#[derive(Debug, Default)]
pub struct EngineConfig {
    /// Directories searched for `.cubin` / `.nv_fatbin` artifacts (plus `blobs/<sha256>`).
    pub artifact_roots: Vec<PathBuf>,
    /// Multi-rank topology group assignments (defaults to single-GPU rank 0 of 1).
    pub ranks: RankAssignment,
    /// External checkpoint bindings for `Weight(External)` and `Staging` buffers.
    pub weight_bindings: WeightBindings,
    /// When `true`, disables CUDA Graph capture and executes every step eagerly.
    pub eager_mode: bool,
    /// When `true`, allocates each `BufferKind::Workspace` separately rather than packing
    /// lifetime-disjoint workspaces into a shared GPU arena (used for differential span debugging).
    pub disable_workspace_reuse: bool,
    /// When `true`, enforces bitwise batch-invariant `cuBLASLt` algorithm selection
    /// (`CUBLASLT_REDUCTION_SCHEME_NONE`, canonical `M`-independent tile, `fast_accum = false`).
    pub batch_invariant: bool,
    /// Per-topology-group Unix domain socket bootstrap channels for multi-process NCCL / Peer /
    /// NVLS multicast initialization (empty for single-GPU runs).
    pub bootstrap: BTreeMap<String, UnixGroupBootstrap>,
}

/// Online CUDA execution engine (single-GPU and multi-process distributed).
#[must_use]
pub struct Engine {
    // Field drop order is critical for CUDA Driver API soundness:
    //   1. `executor` syncs compute lanes and destroys CUDA Graphs, cuBLASLt, events, and streams;
    //   2. `compiled` frees graph-local buffers/workspaces and unloads `CUmodule`s;
    //   3. `distributed` tears down NVLS multicast mappings, peer VMMs, exported VMMs, and NCCL comms;
    //   4. `weights` frees resident weights and unexported carry buffers;
    //   5. `state_pools` releases the shared reference to permanent VMM state pools last.
    executor: GraphExecutor,
    compiled: CompiledGraph,
    distributed: DistributedState,
    weights: WeightStore,
    ranks: RankAssignment,
    weight_bindings: WeightBindings,
    state_pools: Arc<StatePools>,
    eager_mode: bool,
    disable_workspace_reuse: bool,
    next_generation: u64,
    freed_derive_sources: usize,
    peak_live_derive_source_bytes: usize,
}

/// Loads fixed allocations before asking the runtime for a page count, supplying the
/// canonical merged frame layout and the device's physical VMM allocation granularity.
pub fn load_with_auto_kv_pool(
    ctx: Arc<CudaContext>,
    verified: VerifiedStepGraph,
    total_slots: u32,
    tensors: &dyn Tensors,
    config: EngineConfig,
    size_pool: impl FnOnce(&PagedFrameLayout, usize) -> Result<u32, CudaError>,
) -> Result<Engine, CudaError> {
    let (pools, paged) = StatePools::allocate_fixed(ctx, &verified, total_slots)?;
    Engine::load_inner(pools, verified, tensors, config, |pools| {
        if let Some(layout) = paged {
            let granularity = VmmRegion::state_granularity(pools.context())?;
            let pages = size_pool(&layout, granularity)?;
            pools.allocate_paged(layout, pages)?;
        }
        Ok(())
    })
}

impl Engine {
    /// Allocates permanent [`StatePools`] and loads a [`VerifiedStepGraph`] onto `ctx`.
    pub fn load(
        ctx: Arc<CudaContext>,
        verified: VerifiedStepGraph,
        state_caps: &StatePoolCapacity,
        tensors: &dyn Tensors,
        config: EngineConfig,
    ) -> Result<Self, CudaError> {
        let state_pools = StatePools::allocate(ctx, &verified, state_caps)?;
        Self::from_state_pools(state_pools, verified, tensors, config)
    }

    /// Loads a [`VerifiedStepGraph`] bound to pre-allocated shared [`StatePools`].
    pub fn from_state_pools(
        state_pools: Arc<StatePools>,
        verified: VerifiedStepGraph,
        tensors: &dyn Tensors,
        config: EngineConfig,
    ) -> Result<Self, CudaError> {
        Self::load_inner(state_pools, verified, tensors, config, |_| Ok(()))
    }

    // A preallocated pool is already shared; an auto-sized one stays exclusively owned
    // until the last VMM mapping has been installed.
    fn load_inner<P: std::borrow::Borrow<StatePools> + Into<Arc<StatePools>>>(
        mut pools: P,
        verified: VerifiedStepGraph,
        tensors: &dyn Tensors,
        mut config: EngineConfig,
        allocate_paged: impl FnOnce(&mut P) -> Result<(), CudaError>,
    ) -> Result<Self, CudaError> {
        let graph_limit = graph_cache::graph_limit()?;
        let ctx = Arc::clone(pools.borrow().context());
        let effective_ranks = config.ranks.validate_for_graph(verified.graph())?;
        let preloaded_modules = preverify_graph_artifacts(&ctx, &verified, &config.artifact_roots)?;
        let weights = WeightStore::allocate_and_load_bound(
            Arc::clone(&ctx),
            pools.borrow(),
            &verified,
            &config.weight_bindings,
            tensors,
            &effective_ranks,
        )?;
        let distributed =
            DistributedState::init(&ctx, &verified, &effective_ranks, &mut config.bootstrap)?;
        let mut executor = GraphExecutor::new(
            Arc::clone(&ctx),
            graph_ir(verified.graph()),
            config.batch_invariant,
            graph_limit,
        )?;
        let fixed = &mut pools;
        let compiled = CompiledGraph::compile(CompileGraphInput {
            generation: 1,
            ctx: Arc::clone(&ctx),
            verified: &verified,
            bind_state_pools: move || {
                allocate_paged(fixed)?;
                Ok((*fixed).borrow())
            },
            weights: &weights,
            distributed: &distributed,
            ranks: &effective_ranks,
            weight_bindings: &config.weight_bindings,
            artifact_roots: &config.artifact_roots,
            preloaded_modules: Some(preloaded_modules),
            disable_workspace_reuse: config.disable_workspace_reuse,
            reusable_workspace: None,
        })?;
        let zero_vars = vec![0u64; compiled.var_names.len()];
        let (freed_derive_sources, peak_live_derive_source_bytes) = run_init_programs(
            &ctx,
            pools.borrow(),
            &compiled,
            &mut executor,
            tensors,
            &effective_ranks,
            &zero_vars,
            false,
        )?;

        Ok(Self {
            executor,
            compiled,
            distributed,
            weights,
            ranks: effective_ranks,
            weight_bindings: config.weight_bindings,
            state_pools: pools.into(),
            eager_mode: config.eager_mode,
            disable_workspace_reuse: config.disable_workspace_reuse,
            next_generation: 2,
            freed_derive_sources,
            peak_live_derive_source_bytes,
        })
    }

    /// Hot-reloads a new [`VerifiedStepGraph`] at a step boundary while reusing 100% of resident
    /// weights, carry buffers, distributed VMM/Peer/Multicast/NCCL state, permanent
    /// [`StatePools`], existing `workspace_arena` when capacity suffices (zero 2x workspace VRAM
    /// spike), and compute streams.
    ///
    /// Atomic on failure: if `new_verified` fails `swap_graph` compatibility, SHA-256, SM, or
    /// ABI checks, the previously active graph remains completely intact.
    pub fn swap_graph(
        &mut self,
        new_verified: VerifiedStepGraph,
        artifact_roots: &[PathBuf],
    ) -> Result<(), CudaError> {
        self.swap_graph_inner(new_verified, artifact_roots, None)
    }

    fn swap_graph_inner(
        &mut self,
        new_verified: VerifiedStepGraph,
        artifact_roots: &[PathBuf],
        preloaded_modules: Option<PreloadedModules>,
    ) -> Result<(), CudaError> {
        if let Err(mut errs) =
            verify_swap_graph_compatible(&self.compiled.graph, new_verified.graph())
        {
            return Err(errs.diagnostics.remove(0));
        }
        let reusable_workspace = self
            .compiled
            .workspace_arena
            .as_ref()
            .map(|arena| (arena.device_ptr(), arena.size_bytes()));
        let new_gen = self.next_generation;
        let mut new_compiled = CompiledGraph::compile(CompileGraphInput {
            generation: new_gen,
            ctx: Arc::clone(self.state_pools.context()),
            verified: &new_verified,
            bind_state_pools: || Ok(self.state_pools.as_ref()),
            weights: &self.weights,
            distributed: &self.distributed,
            ranks: &self.ranks,
            weight_bindings: &self.weight_bindings,
            artifact_roots,
            preloaded_modules,
            disable_workspace_reuse: self.disable_workspace_reuse,
            reusable_workspace,
        })?;
        self.executor.prepare_for_graph_swap(&new_compiled)?;
        if new_compiled.reused_existing_workspace {
            if let Some(ref arena) = self.compiled.workspace_arena {
                arena.zero_on_stream(self.executor.primary_lane())?;
                self.executor.synchronize_lane0()?;
            }
            new_compiled.workspace_arena = self.compiled.workspace_arena.take();
        }
        self.compiled = new_compiled;
        self.next_generation = new_gen.saturating_add(1);
        Ok(())
    }

    /// Overwrites all bound resident weights in place from `tensors` and re-executes all
    /// staging/weight-dependent `ProgramKind::Init` programs at identical permanent device
    /// addresses without invalidating captured CUDA Graphs.
    ///
    /// Atomic on metadata/schema errors: validates 100% of external `Weight` and refreshable
    /// `Staging` bindings upfront before writing a single byte of VRAM.
    pub fn refresh_weights_in_place(
        &mut self,
        tensors: &dyn Tensors,
        ranks: &RankAssignment,
    ) -> Result<(), CudaError> {
        let effective_ranks = ranks.validate_for_graph(&self.compiled.graph)?;
        self.validate_refresh_tensors(tensors, &effective_ranks)?;
        self.executor.synchronize_all_lanes()?;
        self.weights
            .refresh_bound_in_place(&self.state_pools, tensors, &effective_ranks)?;
        let zero_vars = vec![0u64; self.compiled.var_names.len()];
        if self.weights.has_refreshable_init() {
            let ctx = Arc::clone(self.state_pools.context());
            let (freed, peak) = run_init_programs(
                &ctx,
                &self.state_pools,
                &self.compiled,
                &mut self.executor,
                tensors,
                &effective_ranks,
                &zero_vars,
                true,
            )?;
            self.freed_derive_sources = self.freed_derive_sources.saturating_add(freed);
            self.peak_live_derive_source_bytes = self.peak_live_derive_source_bytes.max(peak);
        }
        Ok(())
    }

    fn validate_refresh_tensors(
        &self,
        tensors: &dyn Tensors,
        effective_ranks: &RankAssignment,
    ) -> Result<(), CudaError> {
        self.weights
            .validate_bound_tensors(tensors, effective_ranks)?;
        let mut checked_stagings = BTreeSet::new();
        for prog in &self.compiled.programs {
            if matches!(prog.kind, ProgramKind::Init)
                && prog.refresh_on_weight_reload
                && let Some(liveness) = self.compiled.init_liveness.get(&prog.name)
            {
                for s_name in liveness.keys() {
                    if !checked_stagings.insert(s_name.as_str()) {
                        continue;
                    }
                    let Some(spec) = self.compiled.init_stagings.get(s_name) else {
                        return Err(CudaError::verify(
                            format!("buffers.{s_name}"),
                            "declared Staging buffer metadata",
                            "missing",
                            "Staging buffer metadata missing during weight refresh validation",
                        ));
                    };
                    let _ = resolve_weight_bind(
                        s_name,
                        &spec.bind,
                        spec.dtype,
                        spec.size_bytes as u64,
                        tensors,
                        effective_ranks,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Owning CUDA context.
    pub fn context(&self) -> &Arc<CudaContext> {
        self.state_pools.context()
    }

    /// Shared permanent fixed-address VMM state pools.
    pub fn state_pools(&self) -> &StatePools {
        &self.state_pools
    }

    /// Clones a shared `Arc<StatePools>` handle for `CacheSession` and concurrent transfer ops.
    pub fn state_pools_arc(&self) -> Arc<StatePools> {
        Arc::clone(&self.state_pools)
    }

    /// Snapshot of all permanent resident weight device addresses (for `swap_graph` invariants).
    pub fn weight_device_ptrs(&self) -> BTreeMap<String, u64> {
        self.weights.weight_device_ptrs()
    }

    /// Snapshot of all permanent NVLS multicast virtual addresses (for `swap_graph` invariants).
    pub fn multicast_device_ptrs(&self) -> BTreeMap<String, u64> {
        self.distributed.multicast_device_ptrs()
    }

    /// Immediately aborts all initialized NCCL communicators without calling CUDA Driver APIs.
    pub fn abort_comms(&self) {
        self.distributed.abort_comms();
    }

    /// Borrows the verified [`StepGraph`] metadata for the currently active graph.
    pub fn active_graph(&self) -> &StepGraph {
        &self.compiled.graph
    }

    /// Monotonic generation counter incremented on every [`Self::swap_graph`] hot swap.
    #[must_use]
    pub fn active_graph_generation(&self) -> u64 {
        self.compiled.generation
    }

    /// Opaque reference to this engine's primary compute stream (`lane 0`) for
    /// `CacheSession::register_compute_stream` and [`StatePools::apply_copy_plan_async`].
    pub fn compute_stream_ref(&self) -> ComputeStreamRef<'_> {
        ComputeStreamRef {
            state_pools: &self.state_pools,
            stream: self.executor.primary_lane(),
        }
    }

    /// Synchronizes the primary compute stream (`lane 0`) at coarse-grained boundaries.
    pub fn synchronize_compute(&self) -> Result<(), CudaError> {
        self.executor.synchronize_lane0()
    }

    /// Synchronizes every active compute lane (used by profiling/debugging session boundaries).
    pub fn synchronize_all_lanes(&self) -> Result<(), CudaError> {
        self.executor.synchronize_all_lanes()
    }

    /// Executes a [`CopyPlan`] asynchronously on the dedicated transfer stream fenced against `lane 0`.
    pub fn apply_copy_plan_async(&self, plan: &CopyPlan) -> Result<(), CudaError> {
        self.state_pools
            .apply_copy_plan_async_on_stream(plan, self.executor.primary_lane())
    }

    /// Returns `(workspace_allocated_bytes, workspace_unshared_bytes)` for the active graph.
    #[must_use]
    pub fn workspace_memory_stats(&self) -> (usize, usize) {
        (
            self.compiled.workspace_allocated_bytes,
            self.compiled.workspace_unshared_bytes,
        )
    }

    /// Enables or disables eager execution mode (bypassing CUDA Graph capture).
    pub fn set_eager_mode(&mut self, eager: bool) {
        self.eager_mode = eager;
    }

    /// Returns `true` when eager mode is enabled.
    #[must_use]
    pub fn is_eager_mode(&self) -> bool {
        self.eager_mode
    }

    /// Resolves a `Step` program name to a flat [`ProgramHandle`].
    pub fn program_handle(&self, name: &str) -> Result<ProgramHandle, CudaError> {
        let &index = self.compiled.program_index_map.get(name).ok_or_else(|| {
            CudaError::caller_api(
                format!("program_handle({name})"),
                "declared Step program name",
                name,
                "program not found in active graph",
            )
        })?;
        if !matches!(self.compiled.programs[index].kind, ProgramKind::Step { .. }) {
            return Err(CudaError::caller_api(
                format!("program_handle({name})"),
                "ProgramKind::Step",
                format!("{:?}", self.compiled.programs[index].kind),
                "only Step programs may be enqueued at runtime",
            ));
        }
        Ok(ProgramHandle {
            graph_gen: self.compiled.generation,
            index,
        })
    }

    /// Resolves a graph-local buffer name (`Input` / `Output` / `InOut` / `Workspace`) to a flat [`BufferHandle`].
    pub fn buffer_handle(&self, name: &str) -> Result<BufferHandle, CudaError> {
        let &index = self.compiled.buffer_index_map.get(name).ok_or_else(|| {
            CudaError::caller_api(
                format!("buffer_handle({name})"),
                "declared Input/Output/InOut/Workspace buffer name",
                name,
                "buffer not found in active graph",
            )
        })?;
        Ok(BufferHandle {
            graph_gen: self.compiled.generation,
            index,
        })
    }

    /// Resolves a dynamic variable name to a flat [`VarHandle`].
    pub fn var_handle(&self, name: &str) -> Result<VarHandle, CudaError> {
        let &index = self.compiled.var_index_map.get(name).ok_or_else(|| {
            CudaError::caller_api(
                format!("var_handle({name})"),
                "declared StepGraph var name",
                name,
                "var not found in active graph",
            )
        })?;
        Ok(VarHandle {
            graph_gen: self.compiled.generation,
            index,
        })
    }

    /// Asynchronously stages host input bytes into an `Input` or `InOut` buffer by flat
    /// [`BufferHandle`] via the double-buffered pinned host staging ring (zero host stream sync).
    pub fn stage_input_handle(
        &mut self,
        handle: BufferHandle,
        bytes: &[u8],
    ) -> Result<(), CudaError> {
        let entry = self.resolve_buffer_entry(handle, "stage_input_handle")?;
        if !matches!(entry.kind, BufferKind::Io(Access::In | Access::InOut)) {
            return Err(CudaError::caller_api(
                format!("buffers.{}", entry.name),
                "BufferKind::Io(In | InOut)",
                format!("{:?}", entry.kind),
                "cannot stage host input to non-input buffer",
            ));
        }
        let dst_cap = entry.size_bytes();
        let dst_ptr = entry.device_ptr(self.compiled.workspace_arena.as_ref());
        if bytes.len() > dst_cap {
            return Err(CudaError::caller_api(
                format!("buffers.{}", entry.name),
                format!("<= {dst_cap} bytes"),
                format!("{} bytes", bytes.len()),
                "staged host-to-device input exceeds device buffer capacity",
            ));
        }
        self.executor.stage_input_to_ptr(dst_ptr, bytes)
    }

    /// Asynchronously stages host input bytes into an `Input` or `InOut` buffer by name.
    pub fn stage_input(&mut self, name: &str, bytes: &[u8]) -> Result<(), CudaError> {
        let handle = self.buffer_handle(name)?;
        self.stage_input_handle(handle, bytes)
    }

    /// Reads device bytes back from an `Output` or `InOut` buffer by flat [`BufferHandle`].
    pub fn read_output_handle(
        &self,
        handle: BufferHandle,
        dst: &mut [u8],
    ) -> Result<(), CudaError> {
        let entry = self.resolve_buffer_entry(handle, "read_output_handle")?;
        if !matches!(entry.kind, BufferKind::Io(Access::Out | Access::InOut)) {
            return Err(CudaError::caller_api(
                format!("buffers.{}", entry.name),
                "BufferKind::Io(Out | InOut)",
                format!("{:?}", entry.kind),
                "cannot read host output from non-output buffer",
            ));
        }
        self.compiled
            .copy_from_profile_entry(handle.index, 0, dst, self.executor.primary_lane())
    }

    /// Reads device bytes back from an `Output` or `InOut` buffer by name.
    pub fn read_output(&self, name: &str, dst: &mut [u8]) -> Result<(), CudaError> {
        let handle = self.buffer_handle(name)?;
        self.read_output_handle(handle, dst)
    }

    /// Enqueues a single GPU step asynchronously using pre-resolved flat [`VarHandle`]s.
    pub fn enqueue_handles(
        &mut self,
        program: ProgramHandle,
        vars: &[(VarHandle, u64)],
    ) -> Result<PendingStep, CudaError> {
        self.check_program_gen(program, "Engine::enqueue_handles")?;
        self.executor
            .enqueue_handles(&self.compiled, program.index, vars, self.eager_mode)
    }

    /// Enqueues a single GPU step asynchronously without blocking the host thread.
    pub fn enqueue(
        &mut self,
        program: ProgramHandle,
        vars: &BTreeMap<String, u64>,
    ) -> Result<PendingStep, CudaError> {
        self.check_program_gen(program, "Engine::enqueue")?;
        self.executor
            .enqueue_named(&self.compiled, program.index, vars, self.eager_mode)
    }

    /// Waits for a previously enqueued [`PendingStep`] to complete on the GPU.
    pub fn synchronize(&self, pending: PendingStep) -> Result<(), CudaError> {
        self.executor.synchronize_step(&self.compiled, pending)
    }

    fn check_program_gen(&self, program: ProgramHandle, op: &str) -> Result<(), CudaError> {
        if program.graph_gen != self.compiled.generation {
            return Err(CudaError::caller_api(
                op,
                format!(
                    "ProgramHandle from active graph gen {}",
                    self.compiled.generation
                ),
                format!("stale handle from gen {}", program.graph_gen),
                "stale ProgramHandle used after swap_graph",
            ));
        }
        Ok(())
    }

    fn resolve_buffer_entry(
        &self,
        handle: BufferHandle,
        op: &str,
    ) -> Result<&GraphBufferEntry, CudaError> {
        if handle.graph_gen != self.compiled.generation {
            return Err(CudaError::caller_api(
                op,
                format!(
                    "BufferHandle from active graph gen {}",
                    self.compiled.generation
                ),
                format!("stale handle from gen {}", handle.graph_gen),
                "stale BufferHandle used after swap_graph",
            ));
        }
        self.compiled
            .profile_buffers
            .get(handle.index)
            .ok_or_else(|| {
                CudaError::caller_api(
                    op,
                    format!("buffer index < {}", self.compiled.profile_buffers.len()),
                    handle.index.to_string(),
                    "invalid BufferHandle index",
                )
            })
    }

    // ========================================================================
    // Crate-private hooks consumed strictly by `crate::debug`
    // ========================================================================

    pub(crate) fn debug_run_call_range_eager(
        &mut self,
        program: ProgramHandle,
        vars: &BTreeMap<String, u64>,
        call_range: Range<usize>,
    ) -> Result<(), CudaError> {
        self.check_program_gen(program, "EngineDebug::run_call_range_eager")?;
        let total_calls = self.compiled.programs[program.index].calls.len();
        if call_range.start > call_range.end || call_range.end > total_calls {
            return Err(CudaError::caller_api(
                "EngineDebug::run_call_range_eager.call_range",
                format!("0 <= start <= end <= {total_calls}"),
                format!("{}..{}", call_range.start, call_range.end),
                "call range out of bounds for Step program",
            ));
        }
        let var_vals = self.compiled.validate_and_pack_vars(program.index, vars)?;
        if call_range.is_empty() {
            return Ok(());
        }
        self.executor.pre_resolve_gemms_for_range(
            &self.compiled,
            program.index,
            &var_vals,
            call_range.clone(),
        )?;
        self.executor.seal_staged_inputs()?;
        let empty_sources = BTreeMap::new();
        self.executor.emit_program_call_range(
            &self.compiled,
            program.index,
            &var_vals,
            &empty_sources,
            call_range,
        )?;
        self.executor.synchronize_lane0()
    }

    pub(crate) fn debug_buffer_size_bytes(&self, name: &str) -> Result<usize, CudaError> {
        if let Some(&idx) = self.compiled.buffer_index_map.get(name) {
            return Ok(self.compiled.profile_buffers[idx].size_bytes());
        }
        if let Some(carry) = self.weights.carry(name) {
            return Ok(carry.size_bytes());
        }
        if let Some(vmm) = self.distributed.exported_vmm(name) {
            return Ok(vmm.logical_bytes());
        }
        Err(CudaError::caller_api(
            format!("buffer_size_bytes({name})"),
            "declared mutable buffer (Input/Output/InOut/Workspace/Carry)",
            name,
            "buffer not found in active graph or resident carry set",
        ))
    }

    pub(crate) fn debug_read_buffer(
        &self,
        name: &str,
        byte_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), CudaError> {
        let stream = self.executor.primary_lane();
        if let Some(&idx) = self.compiled.buffer_index_map.get(name) {
            return self
                .compiled
                .copy_from_profile_entry(idx, byte_offset, dst, stream);
        }
        if let Some(carry) = self.weights.carry(name) {
            return carry.copy_to_host_on_stream(byte_offset, dst, stream);
        }
        if let Some(vmm) = self.distributed.exported_vmm(name) {
            return vmm.copy_to_host_on_stream(byte_offset, dst, stream);
        }
        if let Some(weight) = self.weights.weight(name) {
            return weight.copy_to_host_on_stream(byte_offset, dst, stream);
        }
        if self.distributed.peer_table_ptr(name).is_some()
            || self.distributed.multicast_ptr(name).is_some()
        {
            return Err(CudaError::caller_api(
                format!("buffers.{name}"),
                "non-Peer/Multicast readable buffer",
                name,
                "cannot debug-read Peer or Multicast buffer",
            ));
        }
        Err(CudaError::caller_api(
            format!("read_buffer({name})"),
            "declared Input/Output/InOut/Workspace/Carry/Weight buffer",
            name,
            "buffer not found in active graph or resident set",
        ))
    }

    pub(crate) fn debug_write_buffer(
        &self,
        name: &str,
        byte_offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        let stream = self.executor.primary_lane();
        if let Some(&idx) = self.compiled.buffer_index_map.get(name) {
            return self
                .compiled
                .copy_to_profile_entry(idx, byte_offset, src, stream);
        }
        if let Some(carry) = self.weights.carry(name) {
            return carry.copy_from_host_on_stream(byte_offset, src, stream);
        }
        if let Some(vmm) = self.distributed.exported_vmm(name) {
            return vmm.copy_from_host_on_stream(byte_offset, src, stream);
        }
        if self.distributed.peer_table_ptr(name).is_some()
            || self.distributed.multicast_ptr(name).is_some()
        {
            return Err(CudaError::caller_api(
                format!("buffers.{name}"),
                "mutable Input/Output/InOut/Workspace/Carry buffer",
                name,
                "cannot debug-write read-only Peer or Multicast buffer",
            ));
        }
        if self.weights.weight(name).is_some() {
            return Err(CudaError::caller_api(
                format!("buffers.{name}"),
                "mutable Input/Output/InOut/Workspace/Carry buffer",
                "BufferKind::Weight",
                "cannot debug-write immutable resident Weight buffer",
            ));
        }
        Err(CudaError::caller_api(
            format!("write_buffer({name})"),
            "declared Input/Output/InOut/Workspace/Carry buffer",
            name,
            "buffer not found in active graph or resident carry set",
        ))
    }

    pub(crate) fn debug_zero_workspaces(&self) -> Result<(), CudaError> {
        let stream = self.executor.primary_lane();
        if let Some(ref arena) = self.compiled.workspace_arena {
            arena.zero_on_stream(stream)?;
        }
        for entry in &self.compiled.profile_buffers {
            if matches!(
                entry.kind,
                BufferKind::Workspace | BufferKind::Io(Access::Out)
            ) {
                match &entry.backing {
                    GraphBufferBacking::Owned(buf) => buf.zero_on_stream(stream)?,
                    GraphBufferBacking::ExportedVmm(vmm) => {
                        vmm.zero_range_async(
                            0,
                            vmm.logical_bytes(),
                            stream,
                            "debug_zero_workspaces",
                        )?;
                    }
                    GraphBufferBacking::WorkspaceSlice { .. } => {}
                }
            }
        }
        stream.synchronize()
    }

    pub(crate) fn debug_derive_stats(&self) -> (usize, usize) {
        (
            self.freed_derive_sources,
            self.peak_live_derive_source_bytes,
        )
    }

    pub(crate) fn debug_workspace_memory_stats(&self) -> (usize, usize) {
        (
            self.compiled.workspace_allocated_bytes,
            self.compiled.workspace_unshared_bytes,
        )
    }

    pub(crate) fn debug_captured_graph_count(&self) -> usize {
        self.executor.captured_graph_count()
    }

    pub(crate) fn debug_workspace_arena_ptr(&self) -> Option<(u64, usize)> {
        self.compiled
            .workspace_arena
            .as_ref()
            .map(|arena| (arena.device_ptr(), arena.size_bytes()))
    }
}

/// Pure-CPU pre-verified graph hot-swap bundle (`verify_swap_graph_compatible` + SM/SHA-256/attestation
/// checks + preloaded artifact bytes, zero CUDA Driver calls).
pub struct PreparedGraphSwap {
    pub(crate) verified: VerifiedStepGraph,
    pub(crate) artifact_roots: Vec<PathBuf>,
    pub(crate) preloaded_modules: PreloadedModules,
}

/// Validates swap compatibility, SM compatibility, SHA-256 digests, and `.intoto.json` multicast
/// attestations on any pure-CPU thread (zero CUDA Driver calls).
pub fn prepare_graph_swap_off_thread(
    active_graph: &StepGraph,
    device_sm: (u32, u32),
    new_verified: VerifiedStepGraph,
    artifact_roots: Vec<PathBuf>,
) -> Result<PreparedGraphSwap, CudaError> {
    if let Err(mut errs) = verify_swap_graph_compatible(active_graph, new_verified.graph()) {
        return Err(errs.diagnostics.remove(0));
    }
    let preloaded_modules =
        preverify_graph_artifacts_for_sm(device_sm.0, device_sm.1, &new_verified, &artifact_roots)?;
    Ok(PreparedGraphSwap {
        verified: new_verified,
        artifact_roots,
        preloaded_modules,
    })
}

/// Commits a pure-CPU pre-verified [`PreparedGraphSwap`] on the CUDA-owning thread, reusing
/// preloaded verified module bytes and the existing `workspace_arena` when capacity suffices.
pub fn engine_commit_prepared_graph_swap(
    engine: &mut Engine,
    prepared: PreparedGraphSwap,
) -> Result<(), CudaError> {
    engine.swap_graph_inner(
        prepared.verified,
        &prepared.artifact_roots,
        Some(prepared.preloaded_modules),
    )
}

/// Extracts a pure-CPU [`WeightRefreshSpec`] capturing all external `Weight` and refreshable
/// `Staging` bindings plus `engine`'s rank assignment for off-thread checkpoint validation.
#[must_use]
pub fn engine_weight_refresh_spec(engine: &Engine) -> WeightRefreshSpec {
    let mut staging_names = BTreeSet::new();
    for prog in &engine.compiled.programs {
        if matches!(prog.kind, ProgramKind::Init)
            && prog.refresh_on_weight_reload
            && let Some(liveness) = engine.compiled.init_liveness.get(&prog.name)
        {
            for name in liveness.keys() {
                staging_names.insert(name.clone());
            }
        }
    }
    let mut refreshable_stagings = Vec::with_capacity(staging_names.len());
    for name in staging_names {
        if let Some(spec) = engine.compiled.init_stagings.get(&name) {
            refreshable_stagings.push((
                name,
                spec.bind.clone(),
                spec.dtype,
                spec.size_bytes as u64,
            ));
        }
    }
    WeightRefreshSpec {
        external_weights: engine.weights.external_bind_specs(),
        refreshable_stagings,
        ranks: engine.ranks.clone(),
    }
}

/// Commits a pure-CPU validated [`PreparedWeightRefresh`] in place on `engine` using its own
/// `RankAssignment` (atomic: validates all external `Weight` and refreshable `Staging` plans
/// before mutating any VRAM).
pub fn engine_commit_prepared_weights(
    engine: &mut Engine,
    prepared: &PreparedWeightRefresh,
) -> Result<(), CudaError> {
    let ranks = engine.ranks.clone();
    engine.refresh_weights_in_place(&prepared.tensors, &ranks)
}
