//! Static compiled graph artifact (`CompiledGraph`): loaded CUDA modules, ABI-verified launch
//! tables, unified workspace & op-local temporary arena, index maps, and `Init` staging metadata.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;

use makos_step::{
    BufId, BufferKind, CallArg, CallLocalKey, DimExpr, DimExprError, GroupDecl, LaunchAction,
    LaunchSpec, LocalIdx, ModuleDecl, ModuleId, OpId, ProgramId, ProgramKind, ScheduleAnalysis,
    StepGraph, StepGraphIr, VarDecl, VerifiedStepGraph, WhenRange, graph_ir,
    max_dim_bound_with_groups, plan_workspace_reuse, substitute_dim_params,
};
use makos_weights::{RankAssignment, WeightBindings};

use super::abi::{
    CallCompileEnv, compile_gemm_slice, compile_kernel_arg, expected_kernel_param_layout,
    resolve_and_verify_kernel_abi, substitute_and_compile,
};
use super::compiled::{
    BasePtrSource, CompiledCall, CompiledCollectiveLaunch, CompiledGemmLaunch, CompiledLaunch,
    CompiledLaunchKind, CompiledP2pLaunch, CompiledProgram, CompiledWhen, GraphBufferBacking,
    GraphBufferEntry, LaunchErrCtx, kernel_args_all_spans_const,
    validate_compiled_launch_const_spans,
};
use super::derive::{InitLivenessMap, InitStagingMap, extract_init_metadata};
use super::distributed::DistributedState;
use crate::artifact::{
    check_device_sm_compatibility, decode_sha256_hex, extract_device_images,
    load_verified_artifact_bytes, scan_peer_sass_forbidden, verify_verikernel_multicast_cert,
};
use crate::error::CudaError;
use crate::state_pool::StatePools;
use crate::sys::{CudaContext, CudaFunction, CudaModule, CudaStream, DeviceBuffer};
use crate::weights::{WeightStore, program_reads_staging, program_reads_weight};

/// Maximum portable thread-block cluster product before non-portable opt-in is required.
const PORTABLE_CLUSTER_SIZE_LIMIT: u64 = 8;

/// Computes the dynamic shared-memory upper bound for a call-site-substituted `shared_mem`
/// expression, clamping the gated `when` parameter upper bound when applicable.
pub(super) fn effective_launch_shared_mem_bound(
    launch: &LaunchSpec,
    dim_bindings: &[Option<&DimExpr>],
    vars: &[VarDecl],
    groups: &[GroupDecl],
) -> Result<u64, DimExprError> {
    let LaunchAction::Kernel { shared_mem, .. } = &launch.action else {
        return Ok(0);
    };
    let mut clamped_const = None;
    let mut effective_bindings: Vec<Option<&DimExpr>> = dim_bindings.to_vec();
    if let Some(WhenRange { param, max, .. }) = launch.when
        && let Some(Some(bound)) = dim_bindings.get(param.index())
        && max_dim_bound_with_groups(bound, vars, groups).is_ok_and(|b| max < b)
    {
        clamped_const = Some(DimExpr::Const(max));
    }
    if let (Some(WhenRange { param, .. }), Some(c)) = (launch.when, &clamped_const)
        && param.index() < effective_bindings.len()
    {
        effective_bindings[param.index()] = Some(c);
    }
    let sub = substitute_dim_params(shared_mem, &effective_bindings)?;
    max_dim_bound_with_groups(&sub, vars, groups)
}

/// Returns `true` when `cluster` requests more than 8 CTAs per cluster and therefore requires
/// `CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 1`.
pub(super) fn requires_non_portable_cluster_optin(cluster: Option<[u32; 3]>) -> bool {
    let Some(cdims) = cluster else {
        return false;
    };
    let product = u64::from(cdims[0])
        .saturating_mul(u64::from(cdims[1]))
        .saturating_mul(u64::from(cdims[2]));
    product > PORTABLE_CLUSTER_SIZE_LIMIT
}

pub(super) type PreloadedModules = BTreeMap<ModuleId, (PathBuf, Vec<u8>)>;

/// Pre-verifies module SM compatibility, SHA-256 digests, artifact presence, and sibling
/// `.vkcert.json` multicast provenance certificates BEFORE allocating weights or initializing
/// distributed VMM/NVLS/NCCL resources, returning verified module bytes so `CompiledGraph::compile`
/// avoids reading/hashing each artifact a second time.
pub(super) fn preverify_graph_artifacts(
    ctx: &CudaContext,
    verified: &VerifiedStepGraph,
    artifact_roots: &[PathBuf],
) -> Result<PreloadedModules, CudaError> {
    let (dev_major, dev_minor) = ctx.compute_capability();
    preverify_graph_artifacts_for_sm(dev_major, dev_minor, verified, artifact_roots)
}

/// Pure-CPU variant of [`preverify_graph_artifacts`] taking explicit `(dev_major, dev_minor)` so
/// off-thread graph-swap preparation never calls any CUDA Driver API.
pub(super) fn preverify_graph_artifacts_for_sm(
    dev_major: u32,
    dev_minor: u32,
    verified: &VerifiedStepGraph,
    artifact_roots: &[PathBuf],
) -> Result<PreloadedModules, CudaError> {
    let graph = graph_ir(verified.graph());
    let mut resolved_by_mod: BTreeMap<ModuleId, (ModuleDecl, PathBuf)> = BTreeMap::new();
    let mut preloaded: PreloadedModules = BTreeMap::new();
    for (idx, mod_decl) in graph.modules.iter().enumerate() {
        let mod_id = ModuleId(u32::try_from(idx).map_err(|_| {
            CudaError::verify(
                "modules",
                "index in u32",
                idx.to_string(),
                "module index overflow",
            )
        })?);
        let mod_name = &mod_decl.name;
        check_device_sm_compatibility(mod_name, &mod_decl.target_sm, dev_major, dev_minor)?;
        let _ = decode_sha256_hex(&mod_decl.sha256, &format!("modules.{mod_name}.sha256"))?;
        let (resolved_path, raw_bytes) =
            load_verified_artifact_bytes(mod_name, mod_decl, artifact_roots)?;
        resolved_by_mod.insert(mod_id, (mod_decl.clone(), resolved_path.clone()));
        preloaded.insert(mod_id, (resolved_path, raw_bytes));
    }

    let mut multicast_ops: BTreeSet<OpId> = BTreeSet::new();
    for prog in &graph.programs {
        for call in &prog.calls {
            for arg in &call.args {
                if let CallArg::Buffer { buf, .. } = arg
                    && let Some(b) = graph.buf(*buf)
                    && matches!(b.kind, BufferKind::Multicast { .. })
                {
                    multicast_ops.insert(call.op);
                }
            }
        }
    }

    for op_id in multicast_ops {
        let op_decl = &graph.ops[op_id.index()];
        for launch in &op_decl.launches {
            if let LaunchAction::Kernel { module, entry, .. } = &launch.action
                && let Some((mod_decl, resolved_path)) = resolved_by_mod.get(module)
            {
                verify_verikernel_multicast_cert(&mod_decl.name, mod_decl, resolved_path, entry)?;
            }
        }
    }
    Ok(preloaded)
}

pub(super) struct CompiledGraph {
    // Field drop order: drop graph buffers/workspaces BEFORE unloading `_modules`.
    pub(super) profile_buffers: Vec<GraphBufferEntry>,
    pub(super) workspace_arena: Option<DeviceBuffer>,
    pub(super) reused_existing_workspace: bool,
    pub(super) _unshared_locals: Vec<DeviceBuffer>,
    pub(super) workspace_allocated_bytes: usize,
    pub(super) workspace_unshared_bytes: usize,
    pub(super) _modules: BTreeMap<[u8; 32], CudaModule>,
    pub(super) generation: u64,
    pub(super) graph: StepGraph,
    pub(super) var_names: Vec<String>,
    pub(super) var_mins: Vec<u64>,
    pub(super) var_maxes: Vec<u64>,
    pub(super) var_index_map: BTreeMap<String, usize>,
    pub(super) buffer_index_map: BTreeMap<String, usize>,
    pub(super) programs: Vec<CompiledProgram>,
    pub(super) program_index_map: BTreeMap<String, usize>,
    pub(super) max_lane_seen: usize,
    pub(super) max_calls_in_any_prog: usize,
    pub(super) needs_cublaslt: bool,
    pub(super) init_stagings: InitStagingMap,
    pub(super) init_liveness: InitLivenessMap,
}

pub(super) struct CompileGraphInput<'a> {
    pub(super) generation: u64,
    pub(super) ctx: Arc<CudaContext>,
    pub(super) verified: &'a VerifiedStepGraph,
    pub(super) state_pools: &'a StatePools,
    pub(super) weights: &'a WeightStore,
    pub(super) distributed: &'a DistributedState,
    pub(super) ranks: &'a RankAssignment,
    pub(super) weight_bindings: &'a WeightBindings,
    pub(super) artifact_roots: &'a [PathBuf],
    pub(super) preloaded_modules: Option<PreloadedModules>,
    pub(super) disable_workspace_reuse: bool,
    /// Optional borrowed `(device_ptr, capacity_bytes)` of the outgoing graph's `workspace_arena`
    /// so `swap_graph` binds `BasePtrSource::Fixed` and TMA `CUtensorMap` descriptors directly
    /// against the existing allocation without a 2x VRAM spike (keeping `workspace_arena = None`
    /// during fallible compilation so error drop frees nothing).
    pub(super) reusable_workspace: Option<(u64, usize)>,
}

impl CompiledGraph {
    pub(super) fn compile(input: CompileGraphInput<'_>) -> Result<Self, CudaError> {
        let CompileGraphInput {
            generation,
            ctx,
            verified,
            state_pools,
            weights,
            distributed,
            ranks,
            weight_bindings,
            artifact_roots,
            mut preloaded_modules,
            disable_workspace_reuse,
            reusable_workspace,
        } = input;
        let graph = graph_ir(verified.graph());
        ctx.bind_current()?;

        // 1. Index vars deterministically by VarId and resolve topology group ranks.
        let mut var_names = Vec::with_capacity(graph.vars.len());
        let mut var_mins = Vec::with_capacity(graph.vars.len());
        let mut var_maxes = Vec::with_capacity(graph.vars.len());
        let mut var_index_map = BTreeMap::new();
        for (idx, decl) in graph.vars.iter().enumerate() {
            var_names.push(decl.name.clone());
            var_mins.push(decl.min);
            var_maxes.push(decl.max);
            var_index_map.insert(decl.name.clone(), idx);
        }
        let mut group_ranks = Vec::with_capacity(graph.groups.len());
        for g in &graph.groups {
            let (r, _) = ranks.resolve(&g.name)?;
            group_ranks.push(u64::from(r));
        }

        // 2. Plan unified workspace + op-local temp arena and allocate graph-local buffers.
        let (
            workspace_arena,
            reused_existing_workspace,
            unshared_locals,
            workspace_allocated_bytes,
            workspace_unshared_bytes,
            profile_buffers,
            buffer_index_map,
            buffer_backings,
            local_backings,
        ) = allocate_graph_buffers(
            &ctx,
            verified,
            weights,
            distributed,
            disable_workspace_reuse,
            reusable_workspace,
        )?;

        // 3. Load & SHA-256-verify all declared kernel modules, checking SM compatibility.
        let (dev_major, dev_minor) = ctx.compute_capability();
        let mut modules_by_sha: BTreeMap<[u8; 32], CudaModule> = BTreeMap::new();
        let mut module_raw_images: BTreeMap<[u8; 32], Vec<Vec<u8>>> = BTreeMap::new();
        let mut module_resolved: BTreeMap<[u8; 32], (ModuleDecl, PathBuf)> = BTreeMap::new();
        let mut module_id_to_sha: BTreeMap<ModuleId, [u8; 32]> = BTreeMap::new();

        for (idx, mod_decl) in graph.modules.iter().enumerate() {
            let mod_id = ModuleId(u32::try_from(idx).map_err(|_| {
                CudaError::verify(
                    "modules",
                    "index in u32",
                    idx.to_string(),
                    "module index overflow",
                )
            })?);
            let mod_name = &mod_decl.name;
            check_device_sm_compatibility(mod_name, &mod_decl.target_sm, dev_major, dev_minor)?;
            let digest =
                decode_sha256_hex(&mod_decl.sha256, &format!("modules.{mod_name}.sha256"))?;
            module_id_to_sha.insert(mod_id, digest);
            if modules_by_sha.contains_key(&digest) {
                continue;
            }
            let (resolved_path, raw_bytes) = if let Some(pair) = preloaded_modules
                .as_mut()
                .and_then(|map| map.remove(&mod_id))
            {
                pair
            } else {
                load_verified_artifact_bytes(mod_name, mod_decl, artifact_roots)?
            };
            let images = extract_device_images(mod_name, mod_decl, &raw_bytes)?;
            let loaded_mod = CudaModule::load_images(Arc::clone(&ctx), mod_name, &images)?;
            modules_by_sha.insert(digest, loaded_mod);
            module_raw_images.insert(digest, images);
            module_resolved.insert(digest, (mod_decl.clone(), resolved_path));
        }

        // 4. Resolve functions & perform exhaustive `cuFuncGetParamInfo` ABI + Peer SASS +
        //    Multicast `.vkcert.json` admission checks.
        let (resolved_funcs, needs_cublaslt) = resolve_and_configure_kernels(
            &ctx,
            graph,
            &module_id_to_sha,
            &modules_by_sha,
            &module_raw_images,
            &module_resolved,
        )?;

        // 5. Compile all programs into flat zero-lookup call tables and encode TMA TensorMaps.
        let (programs, program_index_map, max_lane_seen, max_calls_in_any_prog) =
            compile_programs(CompileProgramsInput {
                ctx: &ctx,
                graph,
                group_ranks: &group_ranks,
                state_pools,
                distributed,
                buffer_backings: &buffer_backings,
                local_backings: &local_backings,
                resolved_funcs: &resolved_funcs,
            })?;

        let (init_stagings, init_liveness) = extract_init_metadata(graph, weight_bindings)?;

        Ok(Self {
            profile_buffers,
            workspace_arena,
            reused_existing_workspace,
            _unshared_locals: unshared_locals,
            workspace_allocated_bytes,
            workspace_unshared_bytes,
            _modules: modules_by_sha,
            generation,
            graph: verified.graph().clone(),
            var_names,
            var_mins,
            var_maxes,
            var_index_map,
            buffer_index_map,
            programs,
            program_index_map,
            max_lane_seen,
            max_calls_in_any_prog,
            needs_cublaslt,
            init_stagings,
            init_liveness,
        })
    }

    pub(super) fn validate_and_pack_vars(
        &self,
        prog_idx: usize,
        vars: &BTreeMap<String, u64>,
    ) -> Result<Vec<u64>, CudaError> {
        let mut out = vec![0u64; self.var_names.len()];
        let required = &self.programs[prog_idx].used_var_indices;
        for &idx in required {
            let name = &self.var_names[idx];
            let min = self.var_mins[idx];
            let max = self.var_maxes[idx];
            let &val = vars.get(name).ok_or_else(|| {
                CudaError::caller_api(
                    format!("vars.{name}"),
                    format!("value in {min}..={max}"),
                    "missing",
                    "required runtime var not supplied to Engine::enqueue",
                )
            })?;
            if val < min || val > max {
                return Err(CudaError::caller_api(
                    format!("vars.{name}"),
                    format!("{min}..={max}"),
                    val.to_string(),
                    "runtime var value out of declared bounds",
                ));
            }
            out[idx] = val;
        }
        for (name, &val) in vars {
            let Some(&idx) = self.var_index_map.get(name) else {
                return Err(CudaError::caller_api(
                    format!("vars.{name}"),
                    "declared StepGraph var name",
                    name,
                    "undeclared runtime var supplied to Engine::enqueue",
                ));
            };
            let min = self.var_mins[idx];
            let max = self.var_maxes[idx];
            if val < min || val > max {
                return Err(CudaError::caller_api(
                    format!("vars.{name}"),
                    format!("{min}..={max}"),
                    val.to_string(),
                    "runtime var value out of declared bounds",
                ));
            }
            out[idx] = val;
        }
        Ok(out)
    }

    pub(super) fn copy_to_profile_entry(
        &self,
        entry_idx: usize,
        byte_offset: usize,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let entry = &self.profile_buffers[entry_idx];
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
                buf.copy_from_host_on_stream(byte_offset, src, stream)
            }
            GraphBufferBacking::WorkspaceSlice { arena_offset, .. } => {
                let arena = self.workspace_arena.as_ref().ok_or_else(|| {
                    CudaError::cuda_driver(
                        format!("buffers.{}", entry.name),
                        "allocated shared workspace arena",
                        "None",
                        "workspace slice missing backing arena",
                    )
                })?;
                arena.copy_from_host_on_stream(arena_offset + byte_offset, src, stream)
            }
            GraphBufferBacking::ExportedVmm(vmm) => {
                vmm.copy_from_host_on_stream(byte_offset, src, stream)
            }
        }
    }

    pub(super) fn copy_from_profile_entry(
        &self,
        entry_idx: usize,
        byte_offset: usize,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<(), CudaError> {
        let entry = &self.profile_buffers[entry_idx];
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
            GraphBufferBacking::Owned(buf) => buf.copy_to_host_on_stream(byte_offset, dst, stream),
            GraphBufferBacking::WorkspaceSlice { arena_offset, .. } => {
                let arena = self.workspace_arena.as_ref().ok_or_else(|| {
                    CudaError::cuda_driver(
                        format!("buffers.{}", entry.name),
                        "allocated shared workspace arena",
                        "None",
                        "workspace slice missing backing arena",
                    )
                })?;
                arena.copy_to_host_on_stream(arena_offset + byte_offset, dst, stream)
            }
            GraphBufferBacking::ExportedVmm(vmm) => {
                vmm.copy_to_host_on_stream(byte_offset, dst, stream)
            }
        }
    }
}

type AllocatedGraphBuffers = (
    Option<DeviceBuffer>,
    bool,
    Vec<DeviceBuffer>,
    usize,
    usize,
    Vec<GraphBufferEntry>,
    BTreeMap<String, usize>,
    BTreeMap<BufId, (BasePtrSource, u64)>,
    BTreeMap<CallLocalKey, (u64, u64)>,
);

fn allocate_graph_buffers(
    ctx: &Arc<CudaContext>,
    verified: &VerifiedStepGraph,
    weights: &WeightStore,
    distributed: &DistributedState,
    disable_workspace_reuse: bool,
    reusable_workspace: Option<(u64, usize)>,
) -> Result<AllocatedGraphBuffers, CudaError> {
    let graph = graph_ir(verified.graph());
    let ws_plan = if disable_workspace_reuse {
        None
    } else {
        Some(plan_workspace_reuse(verified))
    };
    let mut reused_existing_workspace = false;
    let (workspace_arena, workspace_base_ptr, mut workspace_allocated_bytes) =
        match ws_plan.as_ref() {
            Some(plan) if plan.total_arena_bytes > 0 => {
                let arena_usize = usize::try_from(plan.total_arena_bytes).map_err(|_| {
                    CudaError::verify(
                        "workspace_arena.size_bytes",
                        "shared workspace arena fitting in usize",
                        plan.total_arena_bytes.to_string(),
                        "shared workspace arena byte size exceeds usize",
                    )
                })?;
                if let Some((existing_ptr, existing_cap)) = reusable_workspace
                    && arena_usize <= existing_cap
                {
                    reused_existing_workspace = true;
                    (None, Some(existing_ptr), existing_cap)
                } else {
                    let buf = DeviceBuffer::alloc_zeroed(Arc::clone(ctx), arena_usize)?;
                    let ptr = buf.device_ptr();
                    let cap = buf.size_bytes();
                    (Some(buf), Some(ptr), cap)
                }
            }
            _ => (None, None, 0),
        };
    let mut workspace_unshared_bytes = ws_plan.as_ref().map_or(0, |p| {
        usize::try_from(p.unshared_total_bytes).unwrap_or(usize::MAX)
    });

    let mut profile_buffers = Vec::new();
    let mut buffer_index_map = BTreeMap::new();
    let mut buffer_backings: BTreeMap<BufId, (BasePtrSource, u64)> = BTreeMap::new();

    for (idx, decl) in graph.buffers.iter().enumerate() {
        let buf_id = BufId(u32::try_from(idx).map_err(|_| {
            CudaError::verify(
                "buffers",
                "index in u32",
                idx.to_string(),
                "buffer index overflow",
            )
        })?);
        let name = &decl.name;
        let max_bytes = decl.max_bytes(&graph.vars).map_err(|err| {
            CudaError::verify(
                format!("buffers.{name}.shape"),
                "evaluatable upper bound",
                err.to_string(),
                err.to_string(),
            )
        })?;
        let size_usize = usize::try_from(max_bytes).map_err(|_| {
            CudaError::verify(
                format!("buffers.{name}.shape"),
                "size fitting in usize",
                max_bytes.to_string(),
                "buffer byte size exceeds usize",
            )
        })?;

        match decl.kind {
            BufferKind::Weight { .. } => {
                let w = weights.weight(name).ok_or_else(|| {
                    CudaError::verify(
                        format!("buffers.{name}"),
                        "present resident Weight buffer",
                        "missing",
                        "weight buffer missing from WeightStore",
                    )
                })?;
                let w_bytes = u64::try_from(w.size_bytes()).unwrap_or(max_bytes);
                buffer_backings.insert(buf_id, (BasePtrSource::Fixed(w.device_ptr()), w_bytes));
            }
            BufferKind::Carry if decl.export => {
                let vmm = distributed.exported_vmm(name).ok_or_else(|| {
                    CudaError::verify(
                        format!("buffers.{name}"),
                        "exported VMM Carry buffer in DistributedState",
                        "missing",
                        "exported Carry buffer missing from DistributedState",
                    )
                })?;
                let v_bytes = u64::try_from(vmm.logical_bytes()).unwrap_or(max_bytes);
                buffer_backings.insert(buf_id, (BasePtrSource::Fixed(vmm.base_ptr()), v_bytes));
            }
            BufferKind::Carry => {
                let c = weights.carry(name).ok_or_else(|| {
                    CudaError::verify(
                        format!("buffers.{name}"),
                        "present resident Carry buffer",
                        "missing",
                        "carry buffer missing from WeightStore",
                    )
                })?;
                let c_bytes = u64::try_from(c.size_bytes()).unwrap_or(max_bytes);
                buffer_backings.insert(buf_id, (BasePtrSource::Fixed(c.device_ptr()), c_bytes));
            }
            BufferKind::Staging => {
                buffer_backings.insert(
                    buf_id,
                    (BasePtrSource::DeriveSource(name.clone()), max_bytes),
                );
            }
            BufferKind::Workspace | BufferKind::Io(_) if decl.export => {
                let vmm = distributed.exported_vmm(name).ok_or_else(|| {
                    CudaError::verify(
                        format!("buffers.{name}"),
                        "exported VMM buffer in DistributedState",
                        "missing",
                        "exported buffer missing from DistributedState",
                    )
                })?;
                let ptr = vmm.base_ptr();
                let v_bytes = u64::try_from(vmm.logical_bytes()).unwrap_or(max_bytes);
                let p_idx = profile_buffers.len();
                profile_buffers.push(GraphBufferEntry {
                    name: name.clone(),
                    kind: decl.kind,
                    backing: GraphBufferBacking::ExportedVmm(Arc::clone(vmm)),
                });
                buffer_index_map.insert(name.clone(), p_idx);
                buffer_backings.insert(buf_id, (BasePtrSource::Fixed(ptr), v_bytes));
            }
            BufferKind::Workspace => {
                if let (Some(plan), Some(arena_ptr)) = (ws_plan.as_ref(), workspace_base_ptr)
                    && let Some(slot) = plan.slots.get(&buf_id)
                {
                    let arena_offset = usize::try_from(slot.offset_bytes).map_err(|_| {
                        CudaError::verify(
                            format!("buffers.{name}.arena_offset"),
                            "offset fitting in usize",
                            slot.offset_bytes.to_string(),
                            "workspace arena offset exceeds usize",
                        )
                    })?;
                    let ptr = arena_ptr.checked_add(slot.offset_bytes).ok_or_else(|| {
                        CudaError::verify(
                            format!("buffers.{name}.arena_offset"),
                            "valid workspace slice address",
                            "overflow",
                            "workspace arena base + slot offset overflow",
                        )
                    })?;
                    let p_idx = profile_buffers.len();
                    profile_buffers.push(GraphBufferEntry {
                        name: name.clone(),
                        kind: decl.kind,
                        backing: GraphBufferBacking::WorkspaceSlice {
                            arena_offset,
                            size_bytes: size_usize,
                        },
                    });
                    buffer_index_map.insert(name.clone(), p_idx);
                    buffer_backings.insert(buf_id, (BasePtrSource::Fixed(ptr), max_bytes));
                } else {
                    let buf = DeviceBuffer::alloc_zeroed(Arc::clone(ctx), size_usize)?;
                    let ptr = buf.device_ptr();
                    let buf_bytes = u64::try_from(buf.size_bytes()).unwrap_or(max_bytes);
                    workspace_allocated_bytes =
                        workspace_allocated_bytes.saturating_add(size_usize);
                    workspace_unshared_bytes = workspace_unshared_bytes.saturating_add(size_usize);
                    let p_idx = profile_buffers.len();
                    profile_buffers.push(GraphBufferEntry {
                        name: name.clone(),
                        kind: decl.kind,
                        backing: GraphBufferBacking::Owned(buf),
                    });
                    buffer_index_map.insert(name.clone(), p_idx);
                    buffer_backings.insert(buf_id, (BasePtrSource::Fixed(ptr), buf_bytes));
                }
            }
            BufferKind::Io(_) => {
                let buf = DeviceBuffer::alloc_zeroed(Arc::clone(ctx), size_usize)?;
                let ptr = buf.device_ptr();
                let buf_bytes = u64::try_from(buf.size_bytes()).unwrap_or(max_bytes);
                let p_idx = profile_buffers.len();
                profile_buffers.push(GraphBufferEntry {
                    name: name.clone(),
                    kind: decl.kind,
                    backing: GraphBufferBacking::Owned(buf),
                });
                buffer_index_map.insert(name.clone(), p_idx);
                buffer_backings.insert(buf_id, (BasePtrSource::Fixed(ptr), buf_bytes));
            }
            BufferKind::Peer { .. } => {
                let (ptr, bytes) = distributed.peer_table_ptr(name).ok_or_else(|| {
                    CudaError::verify(
                        format!("buffers.{name}"),
                        "initialized Peer pointer table in DistributedState",
                        "missing",
                        "Peer table missing from DistributedState",
                    )
                })?;
                buffer_backings.insert(buf_id, (BasePtrSource::Fixed(ptr), bytes));
            }
            BufferKind::Multicast { .. } => {
                let (ptr, bytes) = distributed.multicast_ptr(name).ok_or_else(|| {
                    CudaError::verify(
                        format!("buffers.{name}"),
                        "initialized NVLS Multicast VA mapping in DistributedState",
                        "missing",
                        "Multicast buffer missing from DistributedState",
                    )
                })?;
                buffer_backings.insert(buf_id, (BasePtrSource::Fixed(ptr), bytes));
            }
        }
    }

    // Bind every call-scoped op-local temporary into the shared workspace arena (or allocate
    // dedicated buffers when workspace reuse is disabled for span debugging).
    let mut unshared_locals = Vec::new();
    let mut local_backings: BTreeMap<CallLocalKey, (u64, u64)> = BTreeMap::new();

    if let (Some(plan), Some(arena_ptr)) = (ws_plan.as_ref(), workspace_base_ptr) {
        for (&key, slot) in &plan.local_slots {
            let ptr = arena_ptr.checked_add(slot.offset_bytes).ok_or_else(|| {
                CudaError::verify(
                    "workspace_arena.local_offset",
                    "valid op-local workspace slice address",
                    "overflow",
                    "workspace arena base + local slot offset overflow",
                )
            })?;
            local_backings.insert(key, (ptr, slot.size_bytes));
        }
    } else {
        for (p_idx, prog) in graph.programs.iter().enumerate() {
            let pid = ProgramId(u32::try_from(p_idx).map_err(|_| {
                CudaError::verify(
                    "programs",
                    "index in u32",
                    p_idx.to_string(),
                    "program index overflow",
                )
            })?);
            for call in &prog.calls {
                let op = &graph.ops[call.op.index()];
                if op.locals.is_empty() {
                    continue;
                }
                let dim_bindings: Vec<Option<&DimExpr>> = call
                    .args
                    .iter()
                    .map(|a| match a {
                        CallArg::Dim(e) => Some(e),
                        _ => None,
                    })
                    .collect();
                for (l_idx, local) in op.locals.iter().enumerate() {
                    let bytes =
                        substitute_dim_params(&DimExpr::product(&local.shape), &dim_bindings)
                            .ok()
                            .and_then(|e| {
                                max_dim_bound_with_groups(&e, &graph.vars, &graph.groups).ok()
                            })
                            .and_then(|elems| local.dtype.bytes_for_elements(elems))
                            .unwrap_or(0);
                    let size_usize = usize::try_from(bytes).map_err(|_| {
                        CudaError::verify(
                            format!("ops.{}.locals.{}", op.name, local.name),
                            "size fitting in usize",
                            bytes.to_string(),
                            "op local temp byte size exceeds usize",
                        )
                    })?;
                    let buf = DeviceBuffer::alloc_zeroed(Arc::clone(ctx), size_usize.max(1))?;
                    let ptr = buf.device_ptr();
                    let buf_bytes = u64::try_from(buf.size_bytes()).unwrap_or(bytes.max(1));
                    workspace_allocated_bytes =
                        workspace_allocated_bytes.saturating_add(size_usize);
                    workspace_unshared_bytes = workspace_unshared_bytes.saturating_add(size_usize);
                    unshared_locals.push(buf);
                    local_backings.insert(
                        CallLocalKey {
                            program: pid,
                            call: call.id,
                            local: LocalIdx(u16::try_from(l_idx).map_err(|_| {
                                CudaError::verify(
                                    "locals",
                                    "index in u16",
                                    l_idx.to_string(),
                                    "local index overflow",
                                )
                            })?),
                        },
                        (ptr, buf_bytes),
                    );
                }
            }
        }
    }

    Ok((
        workspace_arena,
        reused_existing_workspace,
        unshared_locals,
        workspace_allocated_bytes,
        workspace_unshared_bytes,
        profile_buffers,
        buffer_index_map,
        buffer_backings,
        local_backings,
    ))
}

type ResolvedKernels = (BTreeMap<(OpId, usize), CudaFunction>, bool);

fn resolve_and_configure_kernels(
    ctx: &CudaContext,
    graph: &StepGraphIr,
    module_id_to_sha: &BTreeMap<ModuleId, [u8; 32]>,
    modules_by_sha: &BTreeMap<[u8; 32], CudaModule>,
    module_raw_images: &BTreeMap<[u8; 32], Vec<Vec<u8>>>,
    module_resolved: &BTreeMap<[u8; 32], (ModuleDecl, PathBuf)>,
) -> Result<ResolvedKernels, CudaError> {
    let (dev_major, _) = ctx.compute_capability();
    let mut peer_ops: BTreeSet<OpId> = BTreeSet::new();
    let mut multicast_ops: BTreeSet<OpId> = BTreeSet::new();
    let mut op_call_dim_bindings: BTreeMap<OpId, Vec<Vec<Option<DimExpr>>>> = BTreeMap::new();

    for prog in &graph.programs {
        for call in &prog.calls {
            let mut dims = Vec::with_capacity(call.args.len());
            for arg in &call.args {
                match arg {
                    CallArg::Buffer { buf, .. } => {
                        if let Some(b) = graph.buf(*buf) {
                            match b.kind {
                                BufferKind::Peer { .. } => {
                                    peer_ops.insert(call.op);
                                }
                                BufferKind::Multicast { .. } => {
                                    multicast_ops.insert(call.op);
                                }
                                _ => {}
                            }
                        }
                        dims.push(None);
                    }
                    CallArg::Dim(e) => dims.push(Some(e.clone())),
                    CallArg::State { .. } | CallArg::Const(_) => dims.push(None),
                }
            }
            op_call_dim_bindings.entry(call.op).or_default().push(dims);
        }
    }

    let mut resolved_funcs: BTreeMap<(OpId, usize), CudaFunction> = BTreeMap::new();
    let mut needs_cublaslt = false;
    let mut scanned_peer_kernels: BTreeSet<([u8; 32], usize, String)> = BTreeSet::new();
    let mut verified_mc_kernels: BTreeSet<([u8; 32], String)> = BTreeSet::new();
    let mut func_max_smem: BTreeMap<CudaFunction, (u32, String)> = BTreeMap::new();
    let mut func_non_portable_cluster: BTreeMap<CudaFunction, String> = BTreeMap::new();

    for (idx, op_decl) in graph.ops.iter().enumerate() {
        let op_id = OpId(u32::try_from(idx).map_err(|_| {
            CudaError::verify("ops", "index in u32", idx.to_string(), "op index overflow")
        })?);
        let op_name = &op_decl.name;
        let op_touches_peer = peer_ops.contains(&op_id);
        let op_touches_multicast = multicast_ops.contains(&op_id);

        for (l_idx, launch) in op_decl.launches.iter().enumerate() {
            match &launch.action {
                LaunchAction::Kernel {
                    module,
                    entry,
                    cluster,
                    pdl,
                    args,
                    ..
                } => {
                    if (cluster.is_some() || *pdl) && !ctx.supports_launch_ex() {
                        return Err(CudaError::cuda_driver(
                            format!("ops.{op_name}.launches[{l_idx}]"),
                            "CUDA Driver exporting cuLaunchKernelEx",
                            "unavailable",
                            "cluster/PDL launches require cuLaunchKernelEx",
                        ));
                    }
                    if cluster.is_some() && dev_major < 9 {
                        return Err(CudaError::cuda_driver(
                            format!("ops.{op_name}.launches[{l_idx}].cluster"),
                            "GPU compute capability >= sm_90",
                            ctx.sm_tag(),
                            "thread-block clusters require sm_90 or newer",
                        ));
                    }
                    if *pdl && dev_major < 9 {
                        return Err(CudaError::cuda_driver(
                            format!("ops.{op_name}.launches[{l_idx}].pdl"),
                            "GPU compute capability >= sm_90",
                            ctx.sm_tag(),
                            "programmatic dependent launch (PDL) requires sm_90 or newer",
                        ));
                    }

                    let mod_name = &graph.modules[module.index()].name;
                    let sha = module_id_to_sha[module];
                    let loaded_mod = &modules_by_sha[&sha];
                    let expected_layout = expected_kernel_param_layout(op_decl, l_idx, args)?;
                    let (func, matched_img_idx) = resolve_and_verify_kernel_abi(
                        ctx,
                        mod_name,
                        entry,
                        loaded_mod,
                        &expected_layout,
                    )?;

                    if op_touches_peer
                        && scanned_peer_kernels.insert((sha, matched_img_idx, entry.clone()))
                    {
                        scan_peer_sass_forbidden(
                            mod_name,
                            entry,
                            &module_raw_images[&sha][matched_img_idx],
                        )?;
                    }
                    if op_touches_multicast && verified_mc_kernels.insert((sha, entry.clone())) {
                        let (mod_decl, resolved_path) = &module_resolved[&sha];
                        verify_verikernel_multicast_cert(mod_name, mod_decl, resolved_path, entry)?;
                    }

                    // Compute tight maximum dynamic shared memory across every call site of this op.
                    let mut max_smem = 0u64;
                    if let Some(call_sites) = op_call_dim_bindings.get(&op_id) {
                        for site_dims in call_sites {
                            let refs: Vec<Option<&DimExpr>> =
                                site_dims.iter().map(|o| o.as_ref()).collect();
                            let bound = effective_launch_shared_mem_bound(
                                launch,
                                &refs,
                                &graph.vars,
                                &graph.groups,
                            )
                            .map_err(|err| {
                                CudaError::verify(
                                    format!("ops.{op_name}.launches[{l_idx}].shared_mem"),
                                    "evaluatable dynamic shared memory upper bound",
                                    err.to_string(),
                                    err.to_string(),
                                )
                            })?;
                            max_smem = max_smem.max(bound);
                        }
                    }

                    if max_smem > 0 {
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
                        func_max_smem
                            .entry(func)
                            .and_modify(|(existing_max, _)| {
                                *existing_max = (*existing_max).max(max_smem_u32);
                            })
                            .or_insert((max_smem_u32, format!("{mod_name}::{entry}")));
                    }
                    if requires_non_portable_cluster_optin(*cluster) {
                        func_non_portable_cluster
                            .entry(func)
                            .or_insert_with(|| format!("{mod_name}::{entry}"));
                    }

                    resolved_funcs.insert((op_id, l_idx), func);
                }
                LaunchAction::Gemm { .. } => {
                    needs_cublaslt = true;
                }
                LaunchAction::Collective { .. }
                | LaunchAction::Send { .. }
                | LaunchAction::Recv { .. } => {}
            }
        }
    }

    for (func, (max_smem_u32, label)) in func_max_smem {
        func.set_max_dynamic_shared_mem(ctx, max_smem_u32, &label)?;
    }
    for (func, label) in func_non_portable_cluster {
        func.enable_non_portable_cluster_size(ctx, &label)?;
    }

    Ok((resolved_funcs, needs_cublaslt))
}

type CompiledProgramsOutput = (Vec<CompiledProgram>, BTreeMap<String, usize>, usize, usize);

struct CompileProgramsInput<'a> {
    ctx: &'a CudaContext,
    graph: &'a StepGraphIr,
    group_ranks: &'a [u64],
    state_pools: &'a StatePools,
    distributed: &'a DistributedState,
    buffer_backings: &'a BTreeMap<BufId, (BasePtrSource, u64)>,
    local_backings: &'a BTreeMap<CallLocalKey, (u64, u64)>,
    resolved_funcs: &'a BTreeMap<(OpId, usize), CudaFunction>,
}

fn compile_programs(input: CompileProgramsInput<'_>) -> Result<CompiledProgramsOutput, CudaError> {
    let CompileProgramsInput {
        ctx,
        graph,
        group_ranks,
        state_pools,
        distributed,
        buffer_backings,
        local_backings,
        resolved_funcs,
    } = input;
    let mut programs = Vec::with_capacity(graph.programs.len());
    let mut program_index_map = BTreeMap::new();
    let mut max_lane_seen = 0usize;
    let mut max_calls_in_any_prog = 0usize;
    let num_vars = graph.vars.len();

    for (prog_idx, prog_decl) in graph.programs.iter().enumerate() {
        let pid = ProgramId(u32::try_from(prog_idx).map_err(|_| {
            CudaError::verify(
                "programs",
                "index in u32",
                prog_idx.to_string(),
                "program index overflow",
            )
        })?);
        program_index_map.insert(prog_decl.name.clone(), prog_idx);
        let schedule = ScheduleAnalysis::from_verified(&prog_decl.calls);
        let mut compiled_calls = Vec::with_capacity(prog_decl.calls.len());
        let mut used_var_set: BTreeSet<usize> = BTreeSet::new();
        max_calls_in_any_prog = max_calls_in_any_prog.max(prog_decl.calls.len());

        for (call_idx, call) in prog_decl.calls.iter().enumerate() {
            let lane = call.lane as usize;
            max_lane_seen = max_lane_seen.max(lane);
            let op_decl = &graph.ops[call.op.index()];

            let dim_bindings: Vec<Option<&DimExpr>> = call
                .args
                .iter()
                .map(|arg| match arg {
                    CallArg::Dim(e) => Some(e),
                    _ => None,
                })
                .collect();

            let env = CallCompileEnv {
                ctx,
                graph,
                group_ranks,
                pid,
                prog_name: &prog_decl.name,
                call_idx,
                call_id: call.id,
                op: op_decl,
                call_args: &call.args,
                dim_bindings: &dim_bindings,
                buffer_backings,
                local_backings,
                state_pools,
            };

            let mut compiled_launches = Vec::with_capacity(op_decl.launches.len());

            for (l_idx, launch) in op_decl.launches.iter().enumerate() {
                let compiled_when = match launch.when {
                    Some(WhenRange { param, min, max }) => {
                        let expr = substitute_and_compile(
                            &DimExpr::Param(param),
                            &dim_bindings,
                            num_vars,
                            group_ranks,
                            &mut used_var_set,
                        )?;
                        Some(CompiledWhen { expr, min, max })
                    }
                    None => None,
                };

                let kind = match &launch.action {
                    LaunchAction::Kernel {
                        grid,
                        block,
                        shared_mem,
                        cluster,
                        pdl,
                        args,
                        ..
                    } => {
                        let func = resolved_funcs[&(call.op, l_idx)];
                        let c_grid = [
                            substitute_and_compile(
                                &grid[0],
                                &dim_bindings,
                                num_vars,
                                group_ranks,
                                &mut used_var_set,
                            )?,
                            substitute_and_compile(
                                &grid[1],
                                &dim_bindings,
                                num_vars,
                                group_ranks,
                                &mut used_var_set,
                            )?,
                            substitute_and_compile(
                                &grid[2],
                                &dim_bindings,
                                num_vars,
                                group_ranks,
                                &mut used_var_set,
                            )?,
                        ];
                        let c_smem = substitute_and_compile(
                            shared_mem,
                            &dim_bindings,
                            num_vars,
                            group_ranks,
                            &mut used_var_set,
                        )?;
                        let mut compiled_args = Vec::with_capacity(args.len());
                        let mut next_arg_idx = 0u16;
                        for arg in args {
                            compiled_args.push(compile_kernel_arg(
                                &env,
                                arg,
                                &mut used_var_set,
                                &mut next_arg_idx,
                            )?);
                        }
                        let all_spans_const = kernel_args_all_spans_const(&compiled_args);
                        CompiledLaunchKind::Kernel {
                            func,
                            grid: c_grid,
                            block: *block,
                            shared_mem: c_smem,
                            cluster: *cluster,
                            pdl: *pdl,
                            all_spans_const,
                            args: compiled_args,
                        }
                    }
                    LaunchAction::Gemm {
                        a,
                        b,
                        d,
                        scale_a,
                        scale_b,
                        m,
                        n,
                        k,
                        trans_a,
                        trans_b,
                        accumulate,
                        fast_accum,
                    } => {
                        let ca = compile_gemm_slice(&env, a, &mut used_var_set)?;
                        let cb = compile_gemm_slice(&env, b, &mut used_var_set)?;
                        let cd = compile_gemm_slice(&env, d, &mut used_var_set)?;
                        let csa = match scale_a {
                            Some(s) => Some(compile_gemm_slice(&env, s, &mut used_var_set)?),
                            None => None,
                        };
                        let csb = match scale_b {
                            Some(s) => Some(compile_gemm_slice(&env, s, &mut used_var_set)?),
                            None => None,
                        };
                        let cm = substitute_and_compile(
                            m,
                            &dim_bindings,
                            num_vars,
                            group_ranks,
                            &mut used_var_set,
                        )?;
                        let cn = substitute_and_compile(
                            n,
                            &dim_bindings,
                            num_vars,
                            group_ranks,
                            &mut used_var_set,
                        )?;
                        let ck = substitute_and_compile(
                            k,
                            &dim_bindings,
                            num_vars,
                            group_ranks,
                            &mut used_var_set,
                        )?;
                        CompiledLaunchKind::CublasLtGemm(Box::new(CompiledGemmLaunch {
                            trans_a: *trans_a,
                            trans_b: *trans_b,
                            accumulate: *accumulate,
                            fast_accum: *fast_accum,
                            a: ca,
                            b: cb,
                            d: cd,
                            scale_a: csa,
                            scale_b: csb,
                            m: cm,
                            n: cn,
                            k: ck,
                        }))
                    }
                    LaunchAction::Collective {
                        op,
                        group,
                        src,
                        dst,
                        count,
                    } => {
                        let g_name = &graph.groups[group.index()].name;
                        let comm = distributed.nccl_comm(g_name).ok_or_else(|| {
                            CudaError::verify(
                                format!(
                                    "programs.{}.calls[{call_idx}].launches[{l_idx}]",
                                    prog_decl.name
                                ),
                                format!("initialized NcclComm for group `{g_name}`"),
                                "missing",
                                "NCCL communicator missing from DistributedState",
                            )
                        })?;
                        let csrc = compile_gemm_slice(&env, src, &mut used_var_set)?;
                        let cdst = compile_gemm_slice(&env, dst, &mut used_var_set)?;
                        let ccnt = substitute_and_compile(
                            count,
                            &dim_bindings,
                            num_vars,
                            group_ranks,
                            &mut used_var_set,
                        )?;
                        CompiledLaunchKind::Collective(Box::new(CompiledCollectiveLaunch {
                            comm,
                            op: *op,
                            src: csrc,
                            dst: cdst,
                            count: ccnt,
                        }))
                    }
                    LaunchAction::Send {
                        group,
                        peer,
                        src,
                        count,
                    } => {
                        let g_name = &graph.groups[group.index()].name;
                        let comm = distributed.nccl_comm(g_name).ok_or_else(|| {
                            CudaError::verify(
                                format!(
                                    "programs.{}.calls[{call_idx}].launches[{l_idx}]",
                                    prog_decl.name
                                ),
                                format!("initialized NcclComm for group `{g_name}`"),
                                "missing",
                                "NCCL communicator missing from DistributedState",
                            )
                        })?;
                        if *peer == comm.rank() {
                            return Err(CudaError::verify(
                                format!(
                                    "programs.{}.calls[{call_idx}].launches[{l_idx}].peer",
                                    prog_decl.name
                                ),
                                format!("peer rank != local rank {}", comm.rank()),
                                peer.to_string(),
                                "LaunchAction::Send cannot target local rank (self-send)",
                            ));
                        }
                        let cbuf = compile_gemm_slice(&env, src, &mut used_var_set)?;
                        let ccnt = substitute_and_compile(
                            count,
                            &dim_bindings,
                            num_vars,
                            group_ranks,
                            &mut used_var_set,
                        )?;
                        CompiledLaunchKind::Send(Box::new(CompiledP2pLaunch {
                            comm,
                            peer: *peer,
                            buf: cbuf,
                            count: ccnt,
                        }))
                    }
                    LaunchAction::Recv {
                        group,
                        peer,
                        dst,
                        count,
                    } => {
                        let g_name = &graph.groups[group.index()].name;
                        let comm = distributed.nccl_comm(g_name).ok_or_else(|| {
                            CudaError::verify(
                                format!(
                                    "programs.{}.calls[{call_idx}].launches[{l_idx}]",
                                    prog_decl.name
                                ),
                                format!("initialized NcclComm for group `{g_name}`"),
                                "missing",
                                "NCCL communicator missing from DistributedState",
                            )
                        })?;
                        if *peer == comm.rank() {
                            return Err(CudaError::verify(
                                format!(
                                    "programs.{}.calls[{call_idx}].launches[{l_idx}].peer",
                                    prog_decl.name
                                ),
                                format!("peer rank != local rank {}", comm.rank()),
                                peer.to_string(),
                                "LaunchAction::Recv cannot target local rank (self-recv)",
                            ));
                        }
                        let cbuf = compile_gemm_slice(&env, dst, &mut used_var_set)?;
                        let ccnt = substitute_and_compile(
                            count,
                            &dim_bindings,
                            num_vars,
                            group_ranks,
                            &mut used_var_set,
                        )?;
                        CompiledLaunchKind::Recv(Box::new(CompiledP2pLaunch {
                            comm,
                            peer: *peer,
                            buf: cbuf,
                            count: ccnt,
                        }))
                    }
                };

                let compiled_launch = CompiledLaunch {
                    when: compiled_when,
                    kind,
                };
                validate_compiled_launch_const_spans(
                    &compiled_launch,
                    LaunchErrCtx {
                        prog_name: &prog_decl.name,
                        call_idx,
                        op_name: &op_decl.name,
                    },
                )?;
                compiled_launches.push(compiled_launch);
            }

            let after_indices: Vec<usize> = call
                .after
                .iter()
                .filter_map(|dep_id| schedule.index_of(*dep_id))
                .collect();

            compiled_calls.push(CompiledCall {
                op_name: op_decl.name.clone(),
                lane,
                after: after_indices,
                launches: compiled_launches,
            });
        }

        let graph_capture = matches!(
            prog_decl.kind,
            ProgramKind::Step {
                graph_capture: true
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
        let refresh_on_weight_reload = matches!(prog_decl.kind, ProgramKind::Init)
            && (program_reads_staging(graph, prog_decl) || program_reads_weight(graph, prog_decl));

        programs.push(CompiledProgram {
            name: prog_decl.name.clone(),
            kind: prog_decl.kind,
            graph_capture,
            refresh_on_weight_reload,
            used_var_indices: used_var_set.into_iter().collect(),
            cross_lane_dep_targets,
            calls: compiled_calls,
        });
    }

    Ok((
        programs,
        program_index_map,
        max_lane_seen,
        max_calls_in_any_prog,
    ))
}
