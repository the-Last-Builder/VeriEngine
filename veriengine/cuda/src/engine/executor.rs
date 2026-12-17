//! Dynamic GPU execution facilities (`GraphExecutor`): compute lane streams, step-completion
//! event pool, double-buffered host input staging ring, lazy `cuBLASLt` handle/cache, and
//! bucketed CUDA Graph capture & replay.
//!
//! Separated from static [`CompiledGraph`] artifacts so `swap_graph` can drain lanes, drop
//! stale captured graphs, and reuse compute streams, events, staging ring, and cuBLASLt handles.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use veriengine_step::{CollectiveOp, LaunchAction, StepGraphIr, graph_ir};

use super::compile::CompiledGraph;
use super::compiled::{
    ArgStorage, CompiledCall, CompiledCollectiveLaunch, CompiledLaunch, CompiledLaunchKind,
    InputStagingRing, LaunchErrCtx, LaunchEvalCtx, resolve_collective_launch, resolve_gemm_launch,
    resolve_p2p_launch,
};
use super::cublaslt::{CublasLtState, EnqueueMatmulParams, GemmCacheKey};
use super::graph_cache::GraphCache;
use super::{PendingStep, VarHandle};
use crate::cupti::{CallAttribution, CallScopeGuard, is_tracing_active};
use crate::error::CudaError;
use crate::sys::{CudaContext, CudaEvent, CudaGraphExec, CudaStream, KernelLaunch, capture_graph};

/// Initial pre-allocated step-completion event slots (grows dynamically up to `MAX_STEP_EVENTS`).
const INITIAL_STEP_EVENTS: usize = 8;
/// Upper bound on simultaneously live `PendingStep` handles to catch leaked handles cleanly.
const MAX_STEP_EVENTS: usize = 256;

fn execution_requirements(graph: &StepGraphIr) -> (usize, usize, bool) {
    let mut lanes = 1;
    let mut max_calls = 0;
    for program in &graph.programs {
        max_calls = max_calls.max(program.calls.len());
        for call in &program.calls {
            lanes = lanes.max(call.lane as usize + 1);
        }
    }
    let needs_cublaslt = graph
        .ops
        .iter()
        .flat_map(|op| &op.launches)
        .any(|launch| matches!(launch.action, LaunchAction::Gemm { .. }));
    (lanes, max_calls, needs_cublaslt)
}

pub(super) struct GraphExecutor {
    // Field drop order is critical for CUDA Driver API soundness:
    //   1. `Drop::drop` synchronizes every compute lane first;
    //   2. `graphs` (`cuGraphExecDestroy`) drops BEFORE `cublaslt`, events, staging, and `lanes`;
    //   3. `cublaslt` and events drop before `lanes`;
    //   4. `input_staging` drops after streams are idle/destroyed;
    //   5. `ctx` releases the retained primary context last.
    graphs: GraphCache<CudaGraphExec>,
    cublaslt: Option<CublasLtState>,
    step_events: Vec<(CudaEvent, Arc<AtomicBool>)>,
    join_events: Vec<CudaEvent>,
    fork_event: CudaEvent,
    call_events: Vec<CudaEvent>,
    input_staging: Option<InputStagingRing>,
    lanes: Vec<CudaStream>,
    var_vals_scratch: Vec<u64>,
    var_seen_scratch: Vec<bool>,
    bucket_vars_scratch: Vec<u64>,
    batch_invariant: bool,
    ctx: Arc<CudaContext>,
}

impl Drop for GraphExecutor {
    fn drop(&mut self) {
        for lane in &self.lanes {
            let _ = lane.synchronize();
        }
    }
}

impl GraphExecutor {
    pub(super) fn new(
        ctx: Arc<CudaContext>,
        graph: &StepGraphIr,
        batch_invariant: bool,
        graph_limit: usize,
    ) -> Result<Self, CudaError> {
        let (num_lanes, max_calls, needs_cublaslt) = execution_requirements(graph);
        let mut lanes = Vec::with_capacity(num_lanes);
        let mut join_events = Vec::with_capacity(num_lanes);
        for _ in 0..num_lanes {
            lanes.push(CudaStream::new(Arc::clone(&ctx))?);
            join_events.push(CudaEvent::new(Arc::clone(&ctx))?);
        }
        let mut call_events = Vec::with_capacity(max_calls);
        for _ in 0..max_calls {
            call_events.push(CudaEvent::new(Arc::clone(&ctx))?);
        }
        let fork_event = CudaEvent::new(Arc::clone(&ctx))?;
        let mut step_events = Vec::with_capacity(INITIAL_STEP_EVENTS);
        for _ in 0..INITIAL_STEP_EVENTS {
            step_events.push((
                CudaEvent::new(Arc::clone(&ctx))?,
                Arc::new(AtomicBool::new(false)),
            ));
        }

        let cublaslt = if needs_cublaslt {
            Some(CublasLtState::new(
                Arc::clone(&ctx),
                num_lanes,
                batch_invariant,
            )?)
        } else {
            None
        };

        let num_vars = graph.vars.len();
        let graphs = GraphCache::new(graph, graph_limit);

        Ok(Self {
            graphs,
            cublaslt,
            step_events,
            join_events,
            fork_event,
            call_events,
            input_staging: None,
            lanes,
            var_vals_scratch: vec![0u64; num_vars],
            var_seen_scratch: vec![false; num_vars],
            bucket_vars_scratch: Vec::with_capacity(num_vars),
            batch_invariant,
            ctx,
        })
    }

    /// Prepares this executor for an incoming [`CompiledGraph`] during `swap_graph`:
    /// synchronizes all active lanes, destroys stale captured CUDA Graphs (BEFORE the caller drops
    /// the previous `CompiledGraph`'s modules and workspaces), and grows reusable lanes/events/
    /// cuBLASLt workspaces if the new graph demands more capacity.
    pub(super) fn prepare_for_graph_swap(
        &mut self,
        new_compiled: &CompiledGraph,
    ) -> Result<(), CudaError> {
        let (needed_lanes, new_max_calls, needs_cublaslt) =
            execution_requirements(graph_ir(&new_compiled.graph));
        // Allocate any extra streams/events/cuBLASLt workspaces BEFORE mutating live state so
        // failure leaves the previously active graph completely intact.
        let mut extra_lanes = Vec::new();
        let mut extra_join_events = Vec::new();
        for _ in self.lanes.len()..needed_lanes {
            extra_lanes.push(CudaStream::new(Arc::clone(&self.ctx))?);
            extra_join_events.push(CudaEvent::new(Arc::clone(&self.ctx))?);
        }
        let mut extra_call_events = Vec::new();
        for _ in self.call_events.len()..new_max_calls {
            extra_call_events.push(CudaEvent::new(Arc::clone(&self.ctx))?);
        }
        if needs_cublaslt {
            match self.cublaslt.as_mut() {
                Some(blas) => blas.ensure_lanes(&self.ctx, needed_lanes)?,
                None => {
                    self.cublaslt = Some(CublasLtState::new(
                        Arc::clone(&self.ctx),
                        needed_lanes,
                        self.batch_invariant,
                    )?);
                }
            }
        }

        self.synchronize_all_lanes()?;
        // Drop all stale `CUgraphExec`s that reference the previous `CompiledGraph`'s modules/buffers.
        self.graphs.reset(graph_ir(&new_compiled.graph));
        self.lanes.extend(extra_lanes);
        self.join_events.extend(extra_join_events);
        self.call_events.extend(extra_call_events);

        let num_vars = new_compiled.var_names.len();
        self.var_vals_scratch.resize(num_vars, 0);
        self.var_seen_scratch.resize(num_vars, false);
        Ok(())
    }

    pub(super) fn primary_lane(&self) -> &CudaStream {
        &self.lanes[0]
    }

    pub(super) fn synchronize_lane0(&self) -> Result<(), CudaError> {
        self.lanes[0].synchronize()
    }

    pub(super) fn synchronize_all_lanes(&self) -> Result<(), CudaError> {
        for lane in &self.lanes {
            lane.synchronize()?;
        }
        Ok(())
    }

    pub(super) fn captured_graph_count(&self) -> usize {
        self.graphs.len()
    }

    pub(super) fn stage_input_to_ptr(
        &mut self,
        dst_dev_ptr: u64,
        bytes: &[u8],
    ) -> Result<(), CudaError> {
        if bytes.is_empty() {
            return Ok(());
        }
        if self.input_staging.is_none() {
            self.input_staging = Some(InputStagingRing::new(Arc::clone(&self.ctx), bytes.len())?);
        }
        if let Some(ref mut ring) = self.input_staging {
            ring.stage_copy(&self.ctx, dst_dev_ptr, bytes, &self.lanes[0])?;
        }
        Ok(())
    }

    pub(super) fn seal_staged_inputs(&mut self) -> Result<(), CudaError> {
        if let Some(ref mut ring) = self.input_staging {
            ring.seal_step_uploads(&self.lanes[0])?;
        }
        Ok(())
    }

    pub(super) fn synchronize_step(
        &self,
        compiled: &CompiledGraph,
        pending: PendingStep,
    ) -> Result<(), CudaError> {
        if pending.graph_gen != compiled.generation {
            return Err(CudaError::caller_api(
                "Engine::synchronize",
                format!("PendingStep from active graph gen {}", compiled.generation),
                format!("stale handle from gen {}", pending.graph_gen),
                "stale PendingStep used after swap_graph",
            ));
        }
        self.step_events[pending.event_slot].0.synchronize()
    }

    pub(super) fn enqueue_handles(
        &mut self,
        compiled: &CompiledGraph,
        prog_idx: usize,
        vars: &[(VarHandle, u64)],
        eager_mode: bool,
    ) -> Result<PendingStep, CudaError> {
        self.pack_var_handles_into_scratch(compiled, prog_idx, vars)?;
        self.enqueue_packed_vars_from_scratch(compiled, prog_idx, eager_mode)
    }

    pub(super) fn enqueue_named(
        &mut self,
        compiled: &CompiledGraph,
        prog_idx: usize,
        vars: &BTreeMap<String, u64>,
        eager_mode: bool,
    ) -> Result<PendingStep, CudaError> {
        let var_vals = compiled.validate_and_pack_vars(prog_idx, vars)?;
        self.var_vals_scratch.clear();
        self.var_vals_scratch.extend_from_slice(&var_vals);
        self.enqueue_packed_vars_from_scratch(compiled, prog_idx, eager_mode)
    }

    fn enqueue_packed_vars_from_scratch(
        &mut self,
        compiled: &CompiledGraph,
        prog_idx: usize,
        eager_mode: bool,
    ) -> Result<PendingStep, CudaError> {
        let (event_slot, in_use) = self.acquire_step_event_slot()?;

        let launch_res = self
            .launch_step(compiled, prog_idx, eager_mode, event_slot)
            .and_then(|()| self.step_events[event_slot].0.record(&self.lanes[0]));

        if let Err(err) = launch_res {
            in_use.store(false, Ordering::Release);
            return Err(err);
        }

        Ok(PendingStep {
            graph_gen: compiled.generation,
            event_slot,
            in_use,
        })
    }

    fn launch_step(
        &mut self,
        compiled: &CompiledGraph,
        prog_idx: usize,
        eager_mode: bool,
        event_slot: usize,
    ) -> Result<(), CudaError> {
        let program = &compiled.programs[prog_idx];
        let use_graph = !eager_mode && program.graph_capture;
        self.seal_staged_inputs()?;
        if use_graph {
            self.bucket_vars_scratch.clear();
            for &idx in &program.used_var_indices {
                self.bucket_vars_scratch.push(self.var_vals_scratch[idx]);
            }
            if let Some(exec) = self.graphs.get(
                prog_idx,
                &self.bucket_vars_scratch,
                is_tracing_active(),
                event_slot,
            ) {
                return exec.launch(&self.lanes[0]);
            }
        }

        let var_vals = self.var_vals_scratch.clone();
        self.pre_resolve_gemms_for_program(compiled, prog_idx, &var_vals)?;
        let sources = BTreeMap::new();
        if use_graph {
            self.graphs.make_room(prog_idx, &self.bucket_vars_scratch);
            let graph = capture_graph(&self.lanes[0], || {
                self.emit_program_calls(compiled, prog_idx, &var_vals, &sources)
            })?;
            let exec = self.graphs.instantiate(
                prog_idx,
                || graph.instantiate(),
                |slot| self.step_events[slot].0.is_complete(),
            )?;
            drop(graph);
            if let Some(ref exec) = exec {
                exec.launch(&self.lanes[0])?;
            }
            let launched = exec.is_some();
            self.graphs.insert(
                prog_idx,
                self.bucket_vars_scratch.clone(),
                exec,
                is_tracing_active(),
                event_slot,
            );
            if launched {
                return Ok(());
            }
            eprintln!(
                "[veriengine-cuda] warning: cuGraphInstantiateWithFlags: CUDA_ERROR_OUT_OF_MEMORY; executing program={} shape={:?} eagerly for this step",
                program.name, self.bucket_vars_scratch
            );
        }
        // Neither capture nor instantiation executes the program. Issue exactly one eager
        // launch on a recoverable OOM.
        self.emit_program_calls(compiled, prog_idx, &var_vals, &sources)
    }

    fn acquire_step_event_slot(&mut self) -> Result<(usize, Arc<AtomicBool>), CudaError> {
        for (idx, (_, flag)) in self.step_events.iter().enumerate() {
            if flag
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok((idx, Arc::clone(flag)));
            }
        }
        if self.step_events.len() >= MAX_STEP_EVENTS {
            return Err(CudaError::caller_api(
                "Engine::enqueue",
                format!("<= {MAX_STEP_EVENTS} in-flight PendingStep handles"),
                self.step_events.len().to_string(),
                "too many unsynchronized PendingStep handles in flight",
            ));
        }
        let ev = CudaEvent::new(Arc::clone(&self.ctx))?;
        let flag = Arc::new(AtomicBool::new(true));
        let idx = self.step_events.len();
        self.step_events.push((ev, Arc::clone(&flag)));
        Ok((idx, flag))
    }

    fn pack_var_handles_into_scratch(
        &mut self,
        compiled: &CompiledGraph,
        prog_idx: usize,
        vars: &[(VarHandle, u64)],
    ) -> Result<(), CudaError> {
        let n = compiled.var_names.len();
        self.var_vals_scratch.resize(n, 0);
        self.var_vals_scratch.fill(0);
        self.var_seen_scratch.resize(n, false);
        self.var_seen_scratch.fill(false);
        for &(handle, val) in vars {
            if handle.graph_gen != compiled.generation {
                return Err(CudaError::caller_api(
                    "Engine::enqueue_handles",
                    format!("VarHandle from active graph gen {}", compiled.generation),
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
            let min = compiled.var_mins[handle.index];
            let max = compiled.var_maxes[handle.index];
            if val < min || val > max {
                return Err(CudaError::caller_api(
                    format!("vars.{}", compiled.var_names[handle.index]),
                    format!("{min}..={max}"),
                    val.to_string(),
                    "runtime var value out of declared bounds",
                ));
            }
            self.var_vals_scratch[handle.index] = val;
            self.var_seen_scratch[handle.index] = true;
        }
        for &req_idx in &compiled.programs[prog_idx].used_var_indices {
            if !self.var_seen_scratch[req_idx] {
                let min = compiled.var_mins[req_idx];
                let max = compiled.var_maxes[req_idx];
                return Err(CudaError::caller_api(
                    format!("vars.{}", compiled.var_names[req_idx]),
                    format!("value in {min}..={max}"),
                    "missing",
                    "required runtime var not supplied to Engine::enqueue_handles",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn pre_resolve_gemms_for_program(
        &mut self,
        compiled: &CompiledGraph,
        prog_idx: usize,
        var_vals: &[u64],
    ) -> Result<(), CudaError> {
        let len = compiled.programs[prog_idx].calls.len();
        self.pre_resolve_gemms_for_range(compiled, prog_idx, var_vals, 0..len)
    }

    pub(super) fn pre_resolve_gemms_for_range(
        &mut self,
        compiled: &CompiledGraph,
        prog_idx: usize,
        var_vals: &[u64],
        call_range: Range<usize>,
    ) -> Result<(), CudaError> {
        let Some(ref mut blas) = self.cublaslt else {
            return Ok(());
        };
        let prog = &compiled.programs[prog_idx];
        for call in &prog.calls[call_range] {
            for launch in &call.launches {
                if let Some(ref w) = launch.when {
                    let v = w.expr.eval(var_vals);
                    if v < w.min || v > w.max {
                        continue;
                    }
                }
                if let CompiledLaunchKind::CublasLtGemm(gemm) = &launch.kind {
                    let key = GemmCacheKey {
                        a_dtype: gemm.a.dtype,
                        b_dtype: gemm.b.dtype,
                        d_dtype: gemm.d.dtype,
                        trans_a: gemm.trans_a,
                        trans_b: gemm.trans_b,
                        accumulate: gemm.accumulate,
                        fast_accum: gemm.fast_accum,
                        m: gemm.m.eval(var_vals),
                        n: gemm.n.eval(var_vals),
                        k: gemm.k.eval(var_vals),
                    };
                    blas.ensure_plan(key)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn emit_program_calls(
        &self,
        compiled: &CompiledGraph,
        prog_idx: usize,
        var_vals: &[u64],
        derive_sources: &BTreeMap<String, u64>,
    ) -> Result<(), CudaError> {
        let len = compiled.programs[prog_idx].calls.len();
        self.emit_program_call_range(compiled, prog_idx, var_vals, derive_sources, 0..len)
    }

    pub(super) fn emit_program_call_range(
        &self,
        compiled: &CompiledGraph,
        prog_idx: usize,
        var_vals: &[u64],
        derive_sources: &BTreeMap<String, u64>,
        call_range: Range<usize>,
    ) -> Result<(), CudaError> {
        if call_range.is_empty() {
            return Ok(());
        }
        self.ctx.bind_current()?;
        let prog = &compiled.programs[prog_idx];
        let range_start = call_range.start;
        let range_end = call_range.end;

        let mut secondary_lanes: BTreeSet<usize> = BTreeSet::new();
        for call in &prog.calls[range_start..range_end] {
            if call.lane != 0 {
                secondary_lanes.insert(call.lane);
            }
        }

        let mut forked_lanes: Vec<usize> = Vec::with_capacity(secondary_lanes.len());
        if !secondary_lanes.is_empty() {
            self.fork_event.record(&self.lanes[0])?;
            for lane in secondary_lanes {
                if let Err(err) = self.lanes[lane].wait_event(&self.fork_event) {
                    for &fl in &forked_lanes {
                        let _ = self.join_events[fl].record(&self.lanes[fl]);
                        let _ = self.lanes[0].wait_event(&self.join_events[fl]);
                    }
                    return Err(err);
                }
                forked_lanes.push(lane);
            }
        }

        let calls_res: Result<(), CudaError> = (|| {
            for call_idx in range_start..range_end {
                let call = &prog.calls[call_idx];
                let stream = &self.lanes[call.lane];
                for &dep_idx in &call.after {
                    if dep_idx >= range_start && prog.calls[dep_idx].lane != call.lane {
                        stream.wait_event(&self.call_events[dep_idx])?;
                    }
                }

                self.emit_call_launches(
                    &prog.name,
                    call_idx,
                    call,
                    call.lane,
                    stream,
                    var_vals,
                    derive_sources,
                )?;

                if prog.cross_lane_dep_targets[call_idx] {
                    self.call_events[call_idx].record(stream)?;
                }
            }
            Ok(())
        })();

        let mut join_res = Ok(());
        for &lane in &forked_lanes {
            if let Err(err) = self.join_events[lane].record(&self.lanes[lane]) {
                if join_res.is_ok() {
                    join_res = Err(err);
                }
            } else if let Err(err) = self.lanes[0].wait_event(&self.join_events[lane])
                && join_res.is_ok()
            {
                join_res = Err(err);
            }
        }

        calls_res?;
        join_res
    }

    pub(super) fn emit_call_launches_on_lane0(
        &self,
        prog_name: &str,
        call_idx: usize,
        call: &CompiledCall,
        var_vals: &[u64],
        derive_sources: &BTreeMap<String, u64>,
    ) -> Result<(), CudaError> {
        self.emit_call_launches(
            prog_name,
            call_idx,
            call,
            0,
            &self.lanes[0],
            var_vals,
            derive_sources,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_call_launches(
        &self,
        prog_name: &str,
        call_idx: usize,
        call: &CompiledCall,
        lane_idx: usize,
        stream: &CudaStream,
        var_vals: &[u64],
        derive_sources: &BTreeMap<String, u64>,
    ) -> Result<(), CudaError> {
        let _cupti_scope = if is_tracing_active() {
            Some(CallScopeGuard::enter(CallAttribution {
                program_name: prog_name.to_owned(),
                call_idx,
                op_name: call.op_name.clone(),
                lane: lane_idx,
            }))
        } else {
            None
        };
        let eval = LaunchEvalCtx {
            ctx: Some(&self.ctx),
            var_vals,
            derive_sources,
            err_ctx: LaunchErrCtx {
                prog_name,
                call_idx,
                op_name: &call.op_name,
            },
        };
        let launches = &call.launches;
        let mut idx = 0usize;
        while idx < launches.len() {
            let launch = &launches[idx];
            if !launch_when_active(launch, var_vals) {
                idx += 1;
                continue;
            }

            if matches!(
                launch.kind,
                CompiledLaunchKind::Send(_) | CompiledLaunchKind::Recv(_)
            ) {
                let mut run_end = idx + 1;
                while run_end < launches.len()
                    && launches[run_end].when == launch.when
                    && matches!(
                        launches[run_end].kind,
                        CompiledLaunchKind::Send(_) | CompiledLaunchKind::Recv(_)
                    )
                {
                    run_end += 1;
                }
                emit_p2p_run(&launches[idx..run_end], eval, stream)?;
                idx = run_end;
                continue;
            }

            match &launch.kind {
                CompiledLaunchKind::Kernel {
                    func,
                    grid,
                    block,
                    shared_mem,
                    cluster,
                    pdl,
                    all_spans_const,
                    args,
                } => {
                    let gx_u64 = grid[0].eval(var_vals);
                    let gy_u64 = grid[1].eval(var_vals);
                    let gz_u64 = grid[2].eval(var_vals);
                    let smem_u64 = shared_mem.eval(var_vals);
                    let gx = u32::try_from(gx_u64).map_err(|_| {
                        CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].grid[0]"),
                            "u32 grid dim",
                            gx_u64.to_string(),
                            "runtime grid X dimension exceeds u32",
                        )
                    })?;
                    let gy = u32::try_from(gy_u64).map_err(|_| {
                        CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].grid[1]"),
                            "u32 grid dim",
                            gy_u64.to_string(),
                            "runtime grid Y dimension exceeds u32",
                        )
                    })?;
                    let gz = u32::try_from(gz_u64).map_err(|_| {
                        CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].grid[2]"),
                            "u32 grid dim",
                            gz_u64.to_string(),
                            "runtime grid Z dimension exceeds u32",
                        )
                    })?;
                    let smem = u32::try_from(smem_u64).map_err(|_| {
                        CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].shared_mem"),
                            "u32 shared memory bytes",
                            smem_u64.to_string(),
                            "runtime dynamic shared memory exceeds u32",
                        )
                    })?;
                    if smem > self.ctx.max_optin_shared_mem() {
                        return Err(CudaError::cuda_driver(
                            format!("programs.{prog_name}.calls[{call_idx}].shared_mem"),
                            format!(
                                "<= {} bytes on {}",
                                self.ctx.max_optin_shared_mem(),
                                self.ctx.sm_tag()
                            ),
                            format!("{smem} bytes"),
                            "runtime dynamic shared memory exceeds device opt-in limit",
                        ));
                    }
                    if gx == 0 || gy == 0 || gz == 0 {
                        return Err(CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].grid"),
                            "all grid dims >= 1",
                            format!("[{gx}, {gy}, {gz}]"),
                            "runtime launch grid evaluated to 0",
                        ));
                    }

                    let mut arg_storage = ArgStorage::build(args, eval, !*all_spans_const)?;
                    let mut ptrs = arg_storage.kernel_param_ptrs();
                    let label = format!("programs.{prog_name}.calls[{call_idx}]");
                    func.launch(
                        &self.ctx,
                        stream,
                        &KernelLaunch {
                            grid: [gx, gy, gz],
                            block: *block,
                            smem,
                            cluster: *cluster,
                            pdl: *pdl,
                            label: &label,
                        },
                        &mut ptrs,
                    )?;
                }
                CompiledLaunchKind::CublasLtGemm(gemm) => {
                    let blas = self.cublaslt.as_ref().ok_or_else(|| {
                        CudaError::cuda_driver(
                            "CublasLtState",
                            "initialized cuBLASLt state",
                            "None",
                            "cuBLASLt state missing for CublasLtGemm launch",
                        )
                    })?;
                    let resolved = resolve_gemm_launch(gemm, eval)?;
                    let key = GemmCacheKey {
                        a_dtype: gemm.a.dtype,
                        b_dtype: gemm.b.dtype,
                        d_dtype: gemm.d.dtype,
                        trans_a: gemm.trans_a,
                        trans_b: gemm.trans_b,
                        accumulate: gemm.accumulate,
                        fast_accum: gemm.fast_accum,
                        m: resolved.m,
                        n: resolved.n,
                        k: resolved.k,
                    };
                    blas.enqueue_matmul(EnqueueMatmulParams {
                        key,
                        a_ptr: resolved.a_ptr,
                        b_ptr: resolved.b_ptr,
                        d_ptr: resolved.d_ptr,
                        scale_a_ptr: resolved.scale_a_ptr,
                        scale_b_ptr: resolved.scale_b_ptr,
                        lane: lane_idx,
                        stream,
                    })?;
                }
                CompiledLaunchKind::Collective(coll) => {
                    emit_collective_launch(coll, eval, stream)?;
                }
                CompiledLaunchKind::Send(_) | CompiledLaunchKind::Recv(_) => {}
            }
            idx += 1;
        }
        Ok(())
    }
}

fn launch_when_active(launch: &CompiledLaunch, var_vals: &[u64]) -> bool {
    match &launch.when {
        Some(w) => {
            let v = w.expr.eval(var_vals);
            v >= w.min && v <= w.max
        }
        None => true,
    }
}

fn emit_collective_launch(
    coll: &CompiledCollectiveLaunch,
    eval: LaunchEvalCtx<'_>,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    let resolved = resolve_collective_launch(coll, eval)?;
    let dtype = coll.src.dtype;
    match coll.op {
        CollectiveOp::AllReduce => coll.comm.all_reduce_sum(
            resolved.src_ptr,
            resolved.dst_ptr,
            resolved.count,
            dtype,
            stream,
        ),
        CollectiveOp::Broadcast { root } => coll.comm.broadcast(
            resolved.src_ptr,
            resolved.dst_ptr,
            resolved.count,
            dtype,
            root,
            stream,
        ),
        CollectiveOp::AllGather => coll.comm.all_gather(
            resolved.src_ptr,
            resolved.dst_ptr,
            resolved.count,
            dtype,
            stream,
        ),
        CollectiveOp::ReduceScatter => coll.comm.reduce_scatter_sum(
            resolved.src_ptr,
            resolved.dst_ptr,
            resolved.count,
            dtype,
            stream,
        ),
        CollectiveOp::AllToAll => coll.comm.all_to_all(
            resolved.src_ptr,
            resolved.dst_ptr,
            resolved.count,
            dtype,
            stream,
        ),
        CollectiveOp::RingSendRecv { delta } => coll.comm.ring_send_recv(
            resolved.src_ptr,
            resolved.dst_ptr,
            resolved.count,
            dtype,
            delta,
            stream,
        ),
    }
}

fn emit_p2p_run(
    run: &[CompiledLaunch],
    eval: LaunchEvalCtx<'_>,
    stream: &CudaStream,
) -> Result<(), CudaError> {
    let grouped = run.len() > 1;
    let first_comm = match &run[0].kind {
        CompiledLaunchKind::Send(p) | CompiledLaunchKind::Recv(p) => &p.comm,
        _ => return Ok(()),
    };
    if grouped {
        first_comm.group_start()?;
    }
    let res: Result<(), CudaError> = (|| {
        for launch in run {
            match &launch.kind {
                CompiledLaunchKind::Send(p2p) => {
                    let (ptr, count) = resolve_p2p_launch(p2p, false, eval)?;
                    p2p.comm.send(ptr, count, p2p.buf.dtype, p2p.peer, stream)?;
                }
                CompiledLaunchKind::Recv(p2p) => {
                    let (ptr, count) = resolve_p2p_launch(p2p, true, eval)?;
                    p2p.comm.recv(ptr, count, p2p.buf.dtype, p2p.peer, stream)?;
                }
                _ => {}
            }
        }
        Ok(())
    })();
    if grouped {
        let end_res = first_comm.group_end();
        res?;
        end_res
    } else {
        res
    }
}
