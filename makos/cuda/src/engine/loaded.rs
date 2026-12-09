//! Hot-swappable [`LoadedGraph`] owning loaded modules, compiled launch tables,
//! bucketed CUDA Graphs, compute lanes, and step-local workspaces.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_int, c_uint, c_void};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use makos_step::{
    BufferKind, CallArg, ExternOp, LaunchTarget, OpParam, ProgramKind, StepGraph,
    VerifiedStepGraph, WhenRange, plan_workspace_reuse,
};

use super::abi::{
    compile_expr_track, compile_gemm_dim_arg, compile_gemm_matrix_arg, compile_launch_arg,
    expected_kernel_param_layout, resolve_and_verify_kernel_abi,
};
use super::compiled::{
    ArgStorage, BasePtrSource, CapturedGraph, CompiledCall, CompiledLaunch, CompiledLaunchKind,
    CompiledProgram, CompiledWhen, GraphBufferBacking, GraphBufferEntry, GraphKey,
    InputStagingRing, LoadedModule, SendCuFunction, resolve_base_ptr,
};
use super::cublaslt::{CublasLtState, GemmCacheKey};
use crate::cupti::{CallAttribution, CallScopeGuard, is_tracing_active};
use crate::error::CudaError;
use crate::memory::{CudaEvent, CudaStream, DeviceBuffer};
use crate::resident::{ResidentResources, program_reads_weight};
use crate::sys::{
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, CUfunction, CUlaunchAttribute, CUlaunchConfig,
    CUmodule, CudaContext,
};
use makos_step::artifact::{
    check_device_sm_compatibility, decode_sha256_hex, extract_device_images,
    load_verified_artifact_bytes, scan_peer_sass_forbidden,
};

/// Default static shared-memory threshold requiring opt-in `cuFuncSetAttribute`.
const DEFAULT_SHARED_MEM_LIMIT: u32 = 48 * 1024;
/// Initial pre-allocated step-completion event slots (grows dynamically up to `MAX_STEP_EVENTS`).
const INITIAL_STEP_EVENTS: usize = 8;

pub(super) struct LoadedGraph {
    // Field drop order is critical for CUDA Driver API soundness:
    //   1. `Drop::drop` synchronizes every compute lane first;
    //   2. `graphs` (`cuGraphExecDestroy`) drops BEFORE `cublaslt`, `lanes`, buffers, and `_modules`;
    //   3. `cublaslt` and events drop before `lanes`;
    //   4. `input_staging`, `profile_buffers`, `_op_scratches` drop after streams are idle/destroyed;
    //   5. `_modules` (`cuModuleUnload`) drops strictly AFTER all graphs and streams are destroyed;
    //   6. `ctx` releases the retained primary context very last.
    pub(super) graphs: BTreeMap<GraphKey, CapturedGraph>,
    pub(super) cublaslt: Option<CublasLtState>,
    /// Dynamically growable pool of `(CudaEvent, in_use)` step completion events so >8 in-flight
    /// `PendingStep` handles never overwrite or alias one another.
    pub(super) step_events: Vec<(CudaEvent, Arc<AtomicBool>)>,
    /// Fork/join events for CUDA Graph multi-lane capture and eager sync.
    pub(super) join_events: Vec<CudaEvent>,
    pub(super) fork_event: CudaEvent,
    /// Pre-allocated per-call completion events for cross-lane `after` dependencies.
    pub(super) call_events: Vec<CudaEvent>,
    /// Lazily initialized double-buffered pinned host staging ring for zero-stall async input upload.
    pub(super) input_staging: Option<InputStagingRing>,
    pub(super) lanes: Vec<CudaStream>,
    /// Step-local Input / Output / InOut / Workspace / Peer entries owned by this profile.
    pub(super) profile_buffers: Vec<GraphBufferEntry>,
    /// Shared GPU arena backing lifetime-packed `BufferKind::Workspace` slices.
    pub(super) workspace_arena: Option<DeviceBuffer>,
    pub(super) workspace_allocated_bytes: usize,
    pub(super) workspace_unshared_bytes: usize,
    /// Op-private scratch allocations (keyed by `(op_name, scratch_name)`).
    pub(super) _op_scratches: BTreeMap<(String, String), DeviceBuffer>,
    pub(super) _modules: BTreeMap<[u8; 32], LoadedModule>,
    pub(super) generation: u64,
    pub(super) graph: StepGraph,
    pub(super) var_names: Vec<String>,
    pub(super) var_maxes: Vec<u64>,
    pub(super) var_index_map: BTreeMap<String, usize>,
    pub(super) buffer_index_map: BTreeMap<String, usize>,
    pub(super) programs: Vec<CompiledProgram>,
    pub(super) program_index_map: BTreeMap<String, usize>,
    pub(super) ctx: Arc<CudaContext>,
}

impl Drop for LoadedGraph {
    fn drop(&mut self) {
        // Drain every compute lane BEFORE any `CUgraphExec`, `DeviceBuffer`, `PinnedHostBuffer`,
        // or `CUmodule` is destroyed so no running GPU kernel can observe freed memory or code.
        for lane in &self.lanes {
            let _ = lane.synchronize();
        }
    }
}

impl LoadedGraph {
    pub(super) fn compile(
        generation: u64,
        ctx: Arc<CudaContext>,
        verified: &VerifiedStepGraph,
        resident: &ResidentResources,
        artifact_roots: &[PathBuf],
        disable_workspace_reuse: bool,
    ) -> Result<Self, CudaError> {
        let graph = verified.graph();
        ctx.bind_current()?;

        // 1. Index vars deterministically.
        let mut var_names = Vec::with_capacity(graph.vars.len());
        let mut var_maxes = Vec::with_capacity(graph.vars.len());
        let mut var_index_map = BTreeMap::new();
        for (idx, (name, decl)) in graph.vars.iter().enumerate() {
            var_names.push(name.clone());
            var_maxes.push(decl.max);
            var_index_map.insert(name.clone(), idx);
        }

        // 2. Plan shared workspace arena (unless explicitly disabled for differential debug isolation)
        //    and allocate profile-owned buffers at fixed device addresses.
        let ws_plan = if disable_workspace_reuse {
            None
        } else {
            Some(plan_workspace_reuse(verified))
        };
        let workspace_arena = match ws_plan.as_ref() {
            Some(plan) if plan.total_arena_bytes > 0 => {
                let arena_usize = usize::try_from(plan.total_arena_bytes).map_err(|_| {
                    CudaError::verify(
                        "workspace_arena.size_bytes",
                        "shared workspace arena fitting in usize",
                        plan.total_arena_bytes.to_string(),
                        "shared workspace arena byte size exceeds usize",
                    )
                })?;
                Some(DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), arena_usize)?)
            }
            _ => None,
        };
        let mut workspace_allocated_bytes =
            workspace_arena.as_ref().map_or(0, DeviceBuffer::size_bytes);
        let mut workspace_unshared_bytes = ws_plan.as_ref().map_or(0, |p| {
            usize::try_from(p.unshared_total_bytes).unwrap_or(usize::MAX)
        });

        let mut profile_buffers = Vec::new();
        let mut buffer_index_map = BTreeMap::new();
        let mut buffer_base_ptrs: BTreeMap<String, BasePtrSource> = BTreeMap::new();

        for (name, decl) in &graph.buffers {
            let max_bytes = decl.size_bytes.max_bound(&graph.vars).map_err(|err| {
                CudaError::verify(
                    format!("buffers.{name}.size_bytes"),
                    "evaluatable upper bound",
                    err.clone(),
                    err,
                )
            })?;
            let size_usize = usize::try_from(max_bytes).map_err(|_| {
                CudaError::verify(
                    format!("buffers.{name}.size_bytes"),
                    "size fitting in usize",
                    max_bytes.to_string(),
                    "buffer byte size exceeds usize",
                )
            })?;

            match &decl.kind {
                BufferKind::Weight { .. } => {
                    let w = resident.weight(name).ok_or_else(|| {
                        CudaError::verify(
                            format!("buffers.{name}"),
                            "present resident Weight buffer",
                            "missing",
                            "weight buffer missing from ResidentResources",
                        )
                    })?;
                    buffer_base_ptrs
                        .insert(name.clone(), BasePtrSource::Fixed(w.buffer.device_ptr()));
                }
                BufferKind::Carry => {
                    let c = resident.carry_buffer(name).ok_or_else(|| {
                        CudaError::verify(
                            format!("buffers.{name}"),
                            "present resident Carry buffer",
                            "missing",
                            "carry buffer missing from ResidentResources",
                        )
                    })?;
                    buffer_base_ptrs.insert(name.clone(), BasePtrSource::Fixed(c.device_ptr()));
                }
                BufferKind::Source { .. } => {
                    // Temporary Source buffers are allocated on demand during `Derive` and freed immediately.
                    buffer_base_ptrs
                        .insert(name.clone(), BasePtrSource::DeriveSource(name.clone()));
                }
                BufferKind::Workspace => {
                    if let (Some(plan), Some(arena)) = (ws_plan.as_ref(), workspace_arena.as_ref())
                        && let Some(slot) = plan.slots.get(name)
                    {
                        let arena_offset = usize::try_from(slot.offset_bytes).map_err(|_| {
                            CudaError::verify(
                                format!("buffers.{name}.arena_offset"),
                                "offset fitting in usize",
                                slot.offset_bytes.to_string(),
                                "workspace arena offset exceeds usize",
                            )
                        })?;
                        let ptr = arena.device_ptr() + slot.offset_bytes;
                        let idx = profile_buffers.len();
                        profile_buffers.push(GraphBufferEntry {
                            name: name.clone(),
                            kind: decl.kind.clone(),
                            backing: GraphBufferBacking::WorkspaceSlice {
                                arena_offset,
                                size_bytes: size_usize,
                            },
                        });
                        buffer_index_map.insert(name.clone(), idx);
                        buffer_base_ptrs.insert(name.clone(), BasePtrSource::Fixed(ptr));
                    } else {
                        let buf = DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), size_usize)?;
                        let ptr = buf.device_ptr();
                        workspace_allocated_bytes =
                            workspace_allocated_bytes.saturating_add(size_usize);
                        workspace_unshared_bytes =
                            workspace_unshared_bytes.saturating_add(size_usize);
                        let idx = profile_buffers.len();
                        profile_buffers.push(GraphBufferEntry {
                            name: name.clone(),
                            kind: decl.kind.clone(),
                            backing: GraphBufferBacking::Owned(buf),
                        });
                        buffer_index_map.insert(name.clone(), idx);
                        buffer_base_ptrs.insert(name.clone(), BasePtrSource::Fixed(ptr));
                    }
                }
                BufferKind::Input { .. }
                | BufferKind::Output { .. }
                | BufferKind::InOut
                | BufferKind::Peer { .. } => {
                    let buf = DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), size_usize)?;
                    let ptr = buf.device_ptr();
                    let idx = profile_buffers.len();
                    profile_buffers.push(GraphBufferEntry {
                        name: name.clone(),
                        kind: decl.kind.clone(),
                        backing: GraphBufferBacking::Owned(buf),
                    });
                    buffer_index_map.insert(name.clone(), idx);
                    buffer_base_ptrs.insert(name.clone(), BasePtrSource::Fixed(ptr));
                }
            }
        }

        // 3. Allocate op-private scratch buffers at fixed addresses.
        let mut op_scratches: BTreeMap<(String, String), DeviceBuffer> = BTreeMap::new();
        let mut scratch_ptrs: BTreeMap<(String, String), u64> = BTreeMap::new();
        for (op_name, op_decl) in &graph.ops {
            for (s_name, s_decl) in &op_decl.implementation.scratch {
                let max_bytes = s_decl.size_bytes.max_bound(&graph.vars).map_err(|err| {
                    CudaError::verify(
                        format!("ops.{op_name}.scratch.{s_name}"),
                        "evaluatable upper bound",
                        err.clone(),
                        err,
                    )
                })?;
                let size_usize = usize::try_from(max_bytes).map_err(|_| {
                    CudaError::verify(
                        format!("ops.{op_name}.scratch.{s_name}"),
                        "size fitting in usize",
                        max_bytes.to_string(),
                        "scratch byte size exceeds usize",
                    )
                })?;
                let buf = DeviceBuffer::alloc_zeroed(Arc::clone(&ctx), size_usize)?;
                let ptr = buf.device_ptr();
                op_scratches.insert((op_name.clone(), s_name.clone()), buf);
                scratch_ptrs.insert((op_name.clone(), s_name.clone()), ptr);
            }
        }

        // 4. Load & SHA-256-verify all declared kernel modules, checking SM compatibility.
        let (dev_major, dev_minor) = ctx.compute_capability();
        let mut modules_by_sha: BTreeMap<[u8; 32], LoadedModule> = BTreeMap::new();
        let mut module_name_to_sha: BTreeMap<String, [u8; 32]> = BTreeMap::new();

        for (mod_name, mod_decl) in &graph.modules {
            check_device_sm_compatibility(mod_name, &mod_decl.target_sm, dev_major, dev_minor)?;
            let digest =
                decode_sha256_hex(&mod_decl.sha256, &format!("modules.{mod_name}.sha256"))?;
            module_name_to_sha.insert(mod_name.clone(), digest);
            if modules_by_sha.contains_key(&digest) {
                continue;
            }
            let (_path, raw_bytes) =
                load_verified_artifact_bytes(mod_name, mod_decl, artifact_roots)?;
            let images = extract_device_images(mod_name, mod_decl, &raw_bytes)?;
            let handles = {
                let _lifecycle = ctx.lock_context_lifecycle();
                ctx.bind_current()?;
                let mut handles = Vec::with_capacity(images.len());
                for (img_idx, img) in images.iter().enumerate() {
                    let mut cu_mod: CUmodule = std::ptr::null_mut();
                    // SAFETY: `img` is a verified `.cubin` ELF or `0xba55ed50` fatbin image slice.
                    let rc = unsafe {
                        (ctx.driver().cuModuleLoadData)(&mut cu_mod, img.as_ptr() as *const c_void)
                    };
                    if let Err(err) = ctx.driver().check(
                        rc,
                        &format!("cuModuleLoadData(modules.{mod_name}[{img_idx}])"),
                    ) {
                        // Clean up already-loaded sub-modules on failure.
                        for &prev in &handles {
                            // SAFETY: Unload previously loaded sub-module handles on error.
                            unsafe {
                                let _ = (ctx.driver().cuModuleUnload)(prev);
                            }
                        }
                        return Err(CudaError::kernel_artifact(
                            format!("modules.{mod_name}"),
                            "loadable CUDA device binary for active GPU",
                            err.actual,
                            err.message,
                        ));
                    }
                    handles.push(cu_mod);
                }
                handles
            };
            modules_by_sha.insert(
                digest,
                LoadedModule {
                    ctx: Arc::clone(&ctx),
                    handles,
                    raw_images: images,
                },
            );
        }

        // Track which ops receive any `Peer` buffer (for mandatory SASS multicast scan).
        let mut peer_ops: BTreeSet<String> = BTreeSet::new();
        for prog in graph.programs.values() {
            for call in &prog.calls {
                for arg in call.args.values() {
                    if let CallArg::Buffer { name, .. } = arg
                        && matches!(
                            graph.buffers.get(name).map(|b| &b.kind),
                            Some(BufferKind::Peer { .. })
                        )
                    {
                        peer_ops.insert(call.op.clone());
                    }
                }
            }
        }

        // 5. Resolve functions & perform exhaustive `cuFuncGetParamInfo` ABI verification for every op launch.
        let mut resolved_funcs: BTreeMap<(String, usize), SendCuFunction> = BTreeMap::new();
        let mut needs_cublaslt = false;
        let mut scanned_peer_kernels: BTreeSet<([u8; 32], usize, String)> = BTreeSet::new();
        let mut func_max_smem: BTreeMap<usize, (CUfunction, u32, String)> = BTreeMap::new();

        for (op_name, op_decl) in &graph.ops {
            let param_map: BTreeMap<&str, &OpParam> = op_decl
                .params
                .iter()
                .map(|p| (p.name.as_str(), p))
                .collect();
            let op_touches_peer = peer_ops.contains(op_name);

            for (l_idx, launch) in op_decl.implementation.launches.iter().enumerate() {
                match &launch.target {
                    LaunchTarget::Kernel { module, entry } => {
                        if (launch.cluster.is_some() || launch.pdl)
                            && ctx.driver().cuLaunchKernelEx.is_none()
                        {
                            return Err(CudaError::cuda_driver(
                                format!("ops.{op_name}.launches[{l_idx}]"),
                                "CUDA Driver exporting cuLaunchKernelEx",
                                "unavailable",
                                "cluster/PDL launches require cuLaunchKernelEx",
                            ));
                        }
                        if launch.cluster.is_some() && dev_major < 9 {
                            return Err(CudaError::cuda_driver(
                                format!("ops.{op_name}.launches[{l_idx}].cluster"),
                                "GPU compute capability >= sm_90",
                                ctx.sm_tag(),
                                "thread-block clusters require sm_90 or newer",
                            ));
                        }
                        if launch.pdl && dev_major < 9 {
                            return Err(CudaError::cuda_driver(
                                format!("ops.{op_name}.launches[{l_idx}].pdl"),
                                "GPU compute capability >= sm_90",
                                ctx.sm_tag(),
                                "programmatic dependent launch (PDL) requires sm_90 or newer",
                            ));
                        }

                        let sha = module_name_to_sha[module];
                        let loaded_mod = &modules_by_sha[&sha];
                        let expected_layout =
                            expected_kernel_param_layout(op_name, l_idx, launch, &param_map)?;
                        let (func, matched_img_idx) = resolve_and_verify_kernel_abi(
                            &ctx,
                            module,
                            entry,
                            loaded_mod,
                            &expected_layout,
                        )?;

                        if op_touches_peer
                            && scanned_peer_kernels.insert((sha, matched_img_idx, entry.clone()))
                        {
                            scan_peer_sass_forbidden(
                                module,
                                entry,
                                &loaded_mod.raw_images[matched_img_idx],
                            )?;
                        }

                        // Record the maximum required dynamic shared memory per distinct `CUfunction`
                        // so multiple launches targeting the same kernel never lower its opt-in cap.
                        let max_smem = launch.shared_mem.max_bound(&graph.vars).map_err(|err| {
                            CudaError::verify(
                                format!("ops.{op_name}.launches[{l_idx}].shared_mem"),
                                "evaluatable dynamic shared memory upper bound",
                                err.clone(),
                                err,
                            )
                        })?;
                        if max_smem > u64::from(DEFAULT_SHARED_MEM_LIMIT) {
                            let max_smem_u32 = u32::try_from(max_smem).map_err(|_| {
                                CudaError::verify(
                                    format!("ops.{op_name}.launches[{l_idx}].shared_mem"),
                                    "shared_mem fitting in u32",
                                    max_smem.to_string(),
                                    "dynamic shared memory exceeds u32",
                                )
                            })?;
                            if max_smem_u32 > ctx.max_optin_shared_mem() {
                                return Err(CudaError::cuda_driver(
                                    format!("ops.{op_name}.launches[{l_idx}].shared_mem"),
                                    format!(
                                        "<= {} bytes on {}",
                                        ctx.max_optin_shared_mem(),
                                        ctx.sm_tag()
                                    ),
                                    format!("{max_smem_u32} bytes"),
                                    "requested dynamic shared memory exceeds device opt-in limit",
                                ));
                            }
                            let func_key = func as usize;
                            func_max_smem
                                .entry(func_key)
                                .and_modify(|(_, existing_max, _)| {
                                    *existing_max = (*existing_max).max(max_smem_u32);
                                })
                                .or_insert((func, max_smem_u32, format!("{module}::{entry}")));
                        }

                        resolved_funcs.insert((op_name.clone(), l_idx), SendCuFunction(func));
                    }
                    LaunchTarget::Extern(ExternOp::CublasLtGemm { .. }) => {
                        needs_cublaslt = true;
                    }
                    LaunchTarget::Extern(other) => {
                        return Err(CudaError::caller_api(
                            format!("ops.{op_name}.launches[{l_idx}].target"),
                            "single-GPU LaunchTarget::Kernel or ExternOp::CublasLtGemm",
                            format!("{other:?}"),
                            "multi-GPU collective extern ops require peer/NCCL initialization",
                        ));
                    }
                }
            }
        }

        // Apply the aggregated global maximum dynamic shared memory opt-in once per `CUfunction`.
        if !func_max_smem.is_empty() {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            for (func, max_smem_u32, label) in func_max_smem.into_values() {
                // SAFETY: `func` is a valid resolved `CUfunction` on the current context.
                let rc = unsafe {
                    (ctx.driver().cuFuncSetAttribute)(
                        func,
                        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        max_smem_u32 as c_int,
                    )
                };
                ctx.driver().check(
                    rc,
                    &format!("cuFuncSetAttribute({label}, MAX_DYNAMIC_SHARED_SIZE)"),
                )?;
            }
        }

        // 6. Compile all programs into flat zero-lookup call tables and encode TMA TensorMaps.
        let mut programs = Vec::with_capacity(graph.programs.len());
        let mut program_index_map = BTreeMap::new();
        let mut max_lane_seen = 0usize;
        let mut max_calls_in_any_prog = 0usize;

        for (prog_idx, (prog_name, prog_decl)) in graph.programs.iter().enumerate() {
            program_index_map.insert(prog_name.clone(), prog_idx);
            let mut compiled_calls = Vec::with_capacity(prog_decl.calls.len());
            let mut used_var_set: BTreeSet<usize> = BTreeSet::new();
            max_calls_in_any_prog = max_calls_in_any_prog.max(prog_decl.calls.len());

            for call in &prog_decl.calls {
                let lane = call.lane as usize;
                max_lane_seen = max_lane_seen.max(lane);

                let op_decl = &graph.ops[&call.op];
                let param_map: BTreeMap<&str, &OpParam> = op_decl
                    .params
                    .iter()
                    .map(|p| (p.name.as_str(), p))
                    .collect();
                let mut compiled_launches =
                    Vec::with_capacity(op_decl.implementation.launches.len());

                for (l_idx, launch) in op_decl.implementation.launches.iter().enumerate() {
                    let compiled_when = match &launch.when {
                        Some(WhenRange { var, min, max }) => {
                            let &v_idx = var_index_map.get(var).ok_or_else(|| {
                                CudaError::verify(
                                    format!("when.{var}"),
                                    "declared var",
                                    var,
                                    "missing var in when predicate",
                                )
                            })?;
                            used_var_set.insert(v_idx);
                            Some(CompiledWhen {
                                var_idx: v_idx,
                                min: *min,
                                max: *max,
                            })
                        }
                        None => None,
                    };

                    let kind = match &launch.target {
                        LaunchTarget::Kernel { .. } => {
                            let func = resolved_funcs[&(call.op.clone(), l_idx)];
                            let grid = [
                                compile_expr_track(
                                    &launch.grid[0],
                                    &var_index_map,
                                    &mut used_var_set,
                                )?,
                                compile_expr_track(
                                    &launch.grid[1],
                                    &var_index_map,
                                    &mut used_var_set,
                                )?,
                                compile_expr_track(
                                    &launch.grid[2],
                                    &var_index_map,
                                    &mut used_var_set,
                                )?,
                            ];
                            let shared_mem = compile_expr_track(
                                &launch.shared_mem,
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            let mut compiled_args = Vec::with_capacity(launch.args.len());
                            for arg in &launch.args {
                                compiled_args.push(compile_launch_arg(
                                    &ctx,
                                    &call.op,
                                    &param_map,
                                    &call.args,
                                    arg,
                                    &buffer_base_ptrs,
                                    resident,
                                    &scratch_ptrs,
                                    &var_index_map,
                                    &mut used_var_set,
                                )?);
                            }
                            CompiledLaunchKind::Kernel {
                                func,
                                grid,
                                block: launch.block,
                                shared_mem,
                                cluster: launch.cluster,
                                pdl: launch.pdl,
                                args: compiled_args,
                            }
                        }
                        LaunchTarget::Extern(ExternOp::CublasLtGemm {
                            trans_a,
                            trans_b,
                            accumulate,
                        }) => {
                            let a = compile_gemm_matrix_arg(
                                graph,
                                &call.op,
                                op_decl,
                                &call.args,
                                &launch.args[0],
                                &buffer_base_ptrs,
                                &scratch_ptrs,
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            let b = compile_gemm_matrix_arg(
                                graph,
                                &call.op,
                                op_decl,
                                &call.args,
                                &launch.args[1],
                                &buffer_base_ptrs,
                                &scratch_ptrs,
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            let d = compile_gemm_matrix_arg(
                                graph,
                                &call.op,
                                op_decl,
                                &call.args,
                                &launch.args[2],
                                &buffer_base_ptrs,
                                &scratch_ptrs,
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            let m = compile_gemm_dim_arg(
                                &call.args,
                                &launch.args[3],
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            let n = compile_gemm_dim_arg(
                                &call.args,
                                &launch.args[4],
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            let k = compile_gemm_dim_arg(
                                &call.args,
                                &launch.args[5],
                                &var_index_map,
                                &mut used_var_set,
                            )?;
                            CompiledLaunchKind::CublasLtGemm {
                                trans_a: *trans_a,
                                trans_b: *trans_b,
                                accumulate: *accumulate,
                                a,
                                b,
                                d,
                                m,
                                n,
                                k,
                            }
                        }
                        LaunchTarget::Extern(_) => unreachable!(),
                    };

                    compiled_launches.push(CompiledLaunch {
                        when: compiled_when,
                        kind,
                    });
                }

                compiled_calls.push(CompiledCall {
                    op_name: call.op.clone(),
                    lane,
                    after: call.after.clone(),
                    launches: compiled_launches,
                });
            }

            let graph_capture = matches!(
                prog_decl.kind,
                ProgramKind::Step {
                    graph_capture: true,
                    ..
                }
            );
            let mut cross_lane_dep_targets = vec![false; compiled_calls.len()];
            for call in &compiled_calls {
                for &dep_idx in &call.after {
                    if compiled_calls[dep_idx].lane != call.lane {
                        cross_lane_dep_targets[dep_idx] = true;
                    }
                }
            }
            let weight_dependent_once = matches!(prog_decl.kind, ProgramKind::Once)
                && program_reads_weight(graph, prog_name);
            programs.push(CompiledProgram {
                name: prog_name.clone(),
                kind: prog_decl.kind.clone(),
                graph_capture,
                weight_dependent_once,
                used_var_indices: used_var_set.into_iter().collect(),
                cross_lane_dep_targets,
                calls: compiled_calls,
            });
        }

        // 7. Create per-lane streams, synchronization events, and optional cuBLASLt state.
        let num_lanes = max_lane_seen + 1;
        let mut lanes = Vec::with_capacity(num_lanes);
        let mut join_events = Vec::with_capacity(num_lanes);
        for _ in 0..num_lanes {
            lanes.push(CudaStream::new(Arc::clone(&ctx))?);
            join_events.push(CudaEvent::new(Arc::clone(&ctx))?);
        }
        let mut call_events = Vec::with_capacity(max_calls_in_any_prog);
        for _ in 0..max_calls_in_any_prog {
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
            Some(CublasLtState::new(Arc::clone(&ctx), num_lanes)?)
        } else {
            None
        };

        Ok(Self {
            graphs: BTreeMap::new(),
            cublaslt,
            step_events,
            join_events,
            fork_event,
            call_events,
            input_staging: None,
            lanes,
            profile_buffers,
            workspace_arena,
            workspace_allocated_bytes,
            workspace_unshared_bytes,
            _op_scratches: op_scratches,
            _modules: modules_by_sha,
            generation,
            graph: graph.clone(),
            var_names,
            var_maxes,
            var_index_map,
            buffer_index_map,
            programs,
            program_index_map,
            ctx,
        })
    }

    pub(super) fn pre_resolve_gemms_for_program(
        &mut self,
        prog_idx: usize,
        var_vals: &[u64],
    ) -> Result<(), CudaError> {
        let len = self.programs[prog_idx].calls.len();
        self.pre_resolve_gemms_for_range(prog_idx, var_vals, 0..len)
    }

    pub(super) fn pre_resolve_gemms_for_range(
        &mut self,
        prog_idx: usize,
        var_vals: &[u64],
        call_range: Range<usize>,
    ) -> Result<(), CudaError> {
        let Some(ref mut blas) = self.cublaslt else {
            return Ok(());
        };
        let prog = &self.programs[prog_idx];
        for call in &prog.calls[call_range] {
            for launch in &call.launches {
                if let Some(ref w) = launch.when {
                    let v = var_vals[w.var_idx];
                    if v < w.min || v > w.max {
                        continue;
                    }
                }
                if let CompiledLaunchKind::CublasLtGemm {
                    trans_a,
                    trans_b,
                    accumulate,
                    a,
                    b,
                    d,
                    m,
                    n,
                    k,
                } = &launch.kind
                {
                    let key = GemmCacheKey {
                        a_dtype: a.dtype,
                        b_dtype: b.dtype,
                        d_dtype: d.dtype,
                        trans_a: *trans_a,
                        trans_b: *trans_b,
                        accumulate: *accumulate,
                        m: m.eval(var_vals),
                        n: n.eval(var_vals),
                        k: k.eval(var_vals),
                    };
                    blas.ensure_plan(key)?;
                }
            }
        }
        Ok(())
    }

    /// Emits all calls of `prog_idx` onto `self.lanes`, respecting multi-lane fork/after/join.
    pub(super) fn emit_program_calls(
        &self,
        prog_idx: usize,
        var_vals: &[u64],
        derive_sources: &BTreeMap<String, u64>,
    ) -> Result<(), CudaError> {
        let len = self.programs[prog_idx].calls.len();
        self.emit_program_call_range(prog_idx, var_vals, derive_sources, 0..len)
    }

    /// Emits calls in `call_range` of `prog_idx` onto `self.lanes`, respecting multi-lane
    /// fork/after/join semantics within the emitted sub-range.
    pub(super) fn emit_program_call_range(
        &self,
        prog_idx: usize,
        var_vals: &[u64],
        derive_sources: &BTreeMap<String, u64>,
        call_range: Range<usize>,
    ) -> Result<(), CudaError> {
        if call_range.is_empty() {
            return Ok(());
        }
        self.ctx.bind_current()?;
        let prog = &self.programs[prog_idx];
        let range_start = call_range.start;
        let range_end = call_range.end;

        let mut secondary_lanes: BTreeSet<usize> = BTreeSet::new();
        for call in &prog.calls[range_start..range_end] {
            if call.lane != 0 {
                secondary_lanes.insert(call.lane);
            }
        }

        // Multi-lane fork: pull secondary lanes into lane 0's execution (and Graph capture!).
        let mut forked_lanes: Vec<usize> = Vec::with_capacity(secondary_lanes.len());
        if !secondary_lanes.is_empty() {
            self.fork_event.record(&self.lanes[0])?;
            for lane in secondary_lanes {
                if let Err(err) = self.lanes[lane].wait_event(&self.fork_event) {
                    // Rejoin any secondary lanes already pulled into stream capture before returning.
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

        // Multi-lane join: unconditionally bring every forked secondary lane back onto lane 0
        // (even if a call failed mid-capture!) so `cuStreamEndCapture(lanes[0])` cleanly ends
        // capture on every participating stream without leaving secondary streams invalidated.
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

    /// Emits all active launches of a single compiled call onto `stream`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_call_launches(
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
        let driver = self.ctx.driver();
        for launch in &call.launches {
            if let Some(ref w) = launch.when {
                let v = var_vals[w.var_idx];
                if v < w.min || v > w.max {
                    continue;
                }
            }

            match &launch.kind {
                CompiledLaunchKind::Kernel {
                    func,
                    grid,
                    block,
                    shared_mem,
                    cluster,
                    pdl,
                    args,
                } => {
                    let gx_u64 = grid[0].eval(var_vals);
                    let gy_u64 = grid[1].eval(var_vals);
                    let gz_u64 = grid[2].eval(var_vals);
                    let smem_u64 = shared_mem.eval(var_vals);
                    let gx = c_uint::try_from(gx_u64).map_err(|_| {
                        CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].grid[0]"),
                            "u32 grid dim",
                            gx_u64.to_string(),
                            "runtime grid X dimension exceeds u32",
                        )
                    })?;
                    let gy = c_uint::try_from(gy_u64).map_err(|_| {
                        CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].grid[1]"),
                            "u32 grid dim",
                            gy_u64.to_string(),
                            "runtime grid Y dimension exceeds u32",
                        )
                    })?;
                    let gz = c_uint::try_from(gz_u64).map_err(|_| {
                        CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].grid[2]"),
                            "u32 grid dim",
                            gz_u64.to_string(),
                            "runtime grid Z dimension exceeds u32",
                        )
                    })?;
                    let smem = c_uint::try_from(smem_u64).map_err(|_| {
                        CudaError::caller_api(
                            format!("programs.{prog_name}.calls[{call_idx}].shared_mem"),
                            "u32 shared memory bytes",
                            smem_u64.to_string(),
                            "runtime dynamic shared memory exceeds u32",
                        )
                    })?;
                    if smem > DEFAULT_SHARED_MEM_LIMIT && smem > self.ctx.max_optin_shared_mem() {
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

                    let mut arg_storage = ArgStorage::build(args, var_vals, derive_sources)?;
                    let mut ptrs = arg_storage.kernel_param_ptrs();

                    if cluster.is_some() || *pdl {
                        let Some(launch_ex) = driver.cuLaunchKernelEx else {
                            return Err(CudaError::cuda_driver(
                                "cuLaunchKernelEx",
                                "driver exporting cuLaunchKernelEx",
                                "unavailable",
                                "cuLaunchKernelEx missing",
                            ));
                        };
                        let mut attrs: Vec<CUlaunchAttribute> = Vec::with_capacity(2);
                        if let Some(cdims) = *cluster {
                            attrs.push(CUlaunchAttribute::cluster_dim(cdims));
                        }
                        if *pdl {
                            attrs.push(CUlaunchAttribute::programmatic_stream_serialization(true));
                        }
                        let cfg = CUlaunchConfig {
                            gridDimX: gx,
                            gridDimY: gy,
                            gridDimZ: gz,
                            blockDimX: block[0],
                            blockDimY: block[1],
                            blockDimZ: block[2],
                            sharedMemBytes: smem,
                            hStream: stream.raw(),
                            attrs: attrs.as_mut_ptr(),
                            numAttrs: attrs.len() as c_uint,
                        };
                        // SAFETY: `func` was verified against `args` via `cuFuncGetParamInfo`,
                        // `ptrs` points into `arg_storage` which outlives `cuLaunchKernelEx`,
                        // and `cfg.attrs` points to valid `attrs` on the stack.
                        let rc = unsafe {
                            launch_ex(&cfg, func.0, ptrs.as_mut_ptr(), std::ptr::null_mut())
                        };
                        driver.check(
                            rc,
                            &format!("cuLaunchKernelEx(programs.{prog_name}.calls[{call_idx}])"),
                        )?;
                    } else {
                        // SAFETY: `func` was verified against `args` via `cuFuncGetParamInfo`,
                        // `ptrs` points into `arg_storage` which outlives `cuLaunchKernel`,
                        // and `stream` is live on `self.ctx`.
                        let rc = unsafe {
                            (driver.cuLaunchKernel)(
                                func.0,
                                gx,
                                gy,
                                gz,
                                block[0],
                                block[1],
                                block[2],
                                smem,
                                stream.raw(),
                                ptrs.as_mut_ptr(),
                                std::ptr::null_mut(),
                            )
                        };
                        driver.check(
                            rc,
                            &format!("cuLaunchKernel(programs.{prog_name}.calls[{call_idx}])"),
                        )?;
                    }
                }
                CompiledLaunchKind::CublasLtGemm {
                    trans_a,
                    trans_b,
                    accumulate,
                    a,
                    b,
                    d,
                    m,
                    n,
                    k,
                } => {
                    let blas = self.cublaslt.as_ref().ok_or_else(|| {
                        CudaError::cuda_driver(
                            "CublasLtState",
                            "initialized cuBLASLt state",
                            "None",
                            "cuBLASLt state missing for CublasLtGemm launch",
                        )
                    })?;
                    let a_ptr = resolve_base_ptr(&a.base, derive_sources)?
                        + a.call_offset.eval(var_vals)
                        + a.launch_offset.eval(var_vals);
                    let b_ptr = resolve_base_ptr(&b.base, derive_sources)?
                        + b.call_offset.eval(var_vals)
                        + b.launch_offset.eval(var_vals);
                    let d_ptr = resolve_base_ptr(&d.base, derive_sources)?
                        + d.call_offset.eval(var_vals)
                        + d.launch_offset.eval(var_vals);
                    let key = GemmCacheKey {
                        a_dtype: a.dtype,
                        b_dtype: b.dtype,
                        d_dtype: d.dtype,
                        trans_a: *trans_a,
                        trans_b: *trans_b,
                        accumulate: *accumulate,
                        m: m.eval(var_vals),
                        n: n.eval(var_vals),
                        k: k.eval(var_vals),
                    };
                    blas.enqueue_matmul(key, a_ptr, b_ptr, d_ptr, lane_idx, stream)?;
                }
            }
        }
        Ok(())
    }
}
