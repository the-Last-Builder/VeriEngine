//! Load-time `cuFuncGetParamInfo` ABI verification, typed `KernelArg` / `Gemm` compilation,
//! and static `CUtensorMap` encoding.

use std::collections::{BTreeMap, BTreeSet};

use veriengine_step::{
    BufId, CallArg, CallId, CallLocalKey, DimExpr, KernelArg, OpDecl, OpResource, PackStruct,
    ParamKind, ProgramId, ResourceSlice, StepGraphIr, TensorMapDecl, substitute_dim_params,
    tensormap_footprint_bytes_from_values,
};

use super::compiled::{
    BasePtrSource, CompiledArg, CompiledDynamicTensorMap, CompiledGemmArg, CompiledPackField,
    CompiledScalarExpr, LaunchErrCtx, LaunchEvalCtx, PointerBacking, resolve_pointer_and_span,
};
use crate::error::CudaError;
use crate::state_pool::{StatePools, VmmStateLayout};
use crate::sys::{
    CudaContext, CudaFunction, CudaModule, TiledTensorMapSpec, encode_tiled_tensor_map,
};

pub(super) struct ExpectedParamSpec {
    pub(super) size_bytes: usize,
    pub(super) require_align: usize,
}

pub(super) fn expected_kernel_param_layout(
    op: &OpDecl,
    launch_idx: usize,
    args: &[KernelArg],
) -> Result<Vec<ExpectedParamSpec>, CudaError> {
    let mut specs = Vec::with_capacity(args.len());
    for (arg_idx, arg) in args.iter().enumerate() {
        let spec = match arg {
            KernelArg::Slice(_) => ExpectedParamSpec {
                size_bytes: 8,
                require_align: 8,
            },
            KernelArg::Dim { dtype, .. } => {
                let w = dtype.scalar_bytes().ok_or_else(|| {
                    CudaError::verify(
                        format!("ops.{}.launches[{launch_idx}].args[{arg_idx}]", op.name),
                        "byte-addressable integer scalar dtype",
                        format!("{dtype:?}"),
                        "invalid scalar dim width",
                    )
                })? as usize;
                ExpectedParamSpec {
                    size_bytes: w,
                    require_align: w,
                }
            }
            KernelArg::Const(val) => {
                let w = val.byte_width();
                ExpectedParamSpec {
                    size_bytes: w,
                    require_align: w,
                }
            }
            KernelArg::ParamConst(p_idx) => {
                let p = op.params.get(p_idx.index()).ok_or_else(|| {
                    CudaError::verify(
                        format!("ops.{}.launches[{launch_idx}].args[{arg_idx}]", op.name),
                        "declared Const param",
                        p_idx.to_string(),
                        "unknown op Const param",
                    )
                })?;
                let ParamKind::Const { dtype } = p.kind else {
                    return Err(CudaError::verify(
                        format!("ops.{}.params.{}", op.name, p.name),
                        "ParamKind::Const",
                        format!("{:?}", p.kind),
                        "ParamConst must reference ParamKind::Const",
                    ));
                };
                let w = dtype.scalar_bytes().unwrap_or(4) as usize;
                ExpectedParamSpec {
                    size_bytes: w,
                    require_align: w,
                }
            }
            KernelArg::Pack(pack) => ExpectedParamSpec {
                size_bytes: pack.total_bytes as usize,
                require_align: required_pack_align(op, launch_idx, arg_idx, pack)?,
            },
            KernelArg::TensorMap(_) => ExpectedParamSpec {
                size_bytes: 128,
                require_align: 64,
            },
        };
        specs.push(spec);
    }
    Ok(specs)
}

/// Known constant-bank-0 base offset (`EIATTR_PARAM_CBANK`) for kernel parameters on NVIDIA SMs.
pub(super) fn known_param_cbank_base(dev_major: u32) -> Option<usize> {
    match dev_major {
        7 | 8 => Some(0x160),
        9 => Some(0x210),
        10 | 12 => Some(0x380),
        _ => None,
    }
}

pub(super) fn check_param_abi_match(
    subject: &str,
    expected: &[ExpectedParamSpec],
    actual: &[(usize, usize)],
    dev_major: u32,
) -> Result<(), CudaError> {
    if actual.len() != expected.len() {
        return Err(CudaError::kernel_artifact(
            format!("{subject}.params"),
            format!("{} parameters", expected.len()),
            format!("{} parameters", actual.len()),
            "kernel parameter count mismatch detected by cuFuncGetParamInfo",
        ));
    }
    let cbank_base = known_param_cbank_base(dev_major);
    for (idx, (exp, &(act_off, act_size))) in expected.iter().zip(actual.iter()).enumerate() {
        if act_size != exp.size_bytes {
            return Err(CudaError::kernel_artifact(
                format!("{subject}.param[{idx}]"),
                format!("{} bytes", exp.size_bytes),
                format!("{act_size} bytes (offset {act_off})"),
                "kernel parameter byte width mismatch detected by cuFuncGetParamInfo",
            ));
        }
        if exp.require_align > 1 {
            match cbank_base {
                Some(base) => {
                    let cbank_off = base.saturating_add(act_off);
                    if !cbank_off.is_multiple_of(exp.require_align) {
                        return Err(CudaError::kernel_artifact(
                            format!("{subject}.param[{idx}].offset"),
                            format!(
                                "cbank address (0x{base:x} + offset) aligned to {} bytes",
                                exp.require_align
                            ),
                            format!("offset 0x{act_off:x} (cbank 0x{cbank_off:x})"),
                            "kernel parameter alignment mismatch detected by cuFuncGetParamInfo",
                        ));
                    }
                }
                None => {
                    let guaranteed_align = exp.require_align.min(16);
                    if !act_off.is_multiple_of(guaranteed_align) {
                        return Err(CudaError::kernel_artifact(
                            format!("{subject}.param[{idx}].offset"),
                            format!("aligned to {guaranteed_align} bytes"),
                            format!("offset 0x{act_off:x}"),
                            "kernel parameter alignment mismatch detected by cuFuncGetParamInfo",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Resolves `entry` across all loaded sub-modules of `loaded_mod`, disambiguating multi-TU
/// `.nv_fatbin` libraries by exact parameter layout.
pub(super) fn resolve_and_verify_kernel_abi(
    ctx: &CudaContext,
    module_name: &str,
    entry: &str,
    loaded_mod: &CudaModule,
    expected: &[ExpectedParamSpec],
) -> Result<(CudaFunction, usize), CudaError> {
    let subject = format!("modules.{module_name}::{entry}");
    let mut last_abi_err: Option<CudaError> = None;
    let mut found_any = false;

    for img_idx in 0..loaded_mod.sub_module_count() {
        let Some(func) = loaded_mod.get_function_in(img_idx, entry, &subject)? else {
            continue;
        };
        found_any = true;

        let actual = func.param_info(ctx, &subject)?;
        let (dev_major, _) = ctx.compute_capability();
        match check_param_abi_match(&subject, expected, &actual, dev_major) {
            Ok(()) => return Ok((func, img_idx)),
            Err(err) => {
                last_abi_err = Some(err);
            }
        }
    }

    if let Some(err) = last_abi_err {
        return Err(err);
    }
    if !found_any {
        return Err(CudaError::kernel_artifact(
            subject,
            format!("exported kernel symbol `{entry}` in module `{module_name}`"),
            "CUDA_ERROR_NOT_FOUND",
            "kernel entry symbol not found in loaded module",
        ));
    }
    Err(CudaError::kernel_artifact(
        subject,
        format!("ABI-verified kernel `{entry}` in module `{module_name}`"),
        "unresolved",
        "kernel symbol resolution completed without a verified entry",
    ))
}

pub(super) fn compile_expr_track(
    expr: &DimExpr,
    num_vars: usize,
    group_ranks: &[u64],
    used_vars: &mut BTreeSet<usize>,
) -> Result<CompiledScalarExpr, CudaError> {
    let compiled = CompiledScalarExpr::compile(expr, num_vars, group_ranks)?;
    collect_compiled_expr_vars(&compiled, used_vars);
    Ok(compiled)
}

pub(super) fn substitute_and_compile(
    expr: &DimExpr,
    dim_bindings: &[Option<&DimExpr>],
    num_vars: usize,
    group_ranks: &[u64],
    used_vars: &mut BTreeSet<usize>,
) -> Result<CompiledScalarExpr, CudaError> {
    let substituted = substitute_dim_params(expr, dim_bindings).map_err(|err| {
        CudaError::verify(
            "dim_expr.substitute",
            "valid op Dim param substitution",
            err.to_string(),
            "failed to substitute op Dim param at call site",
        )
    })?;
    compile_expr_track(&substituted, num_vars, group_ranks, used_vars)
}

pub(super) fn collect_compiled_expr_vars(expr: &CompiledScalarExpr, out: &mut BTreeSet<usize>) {
    match expr {
        CompiledScalarExpr::Const(_) => {}
        CompiledScalarExpr::Var(idx) => {
            out.insert(*idx);
        }
        CompiledScalarExpr::Add(a, b) | CompiledScalarExpr::Mul(a, b) => {
            collect_compiled_expr_vars(a, out);
            collect_compiled_expr_vars(b, out);
        }
        CompiledScalarExpr::CeilDiv(inner, _) | CompiledScalarExpr::Clamp { expr: inner, .. } => {
            collect_compiled_expr_vars(inner, out);
        }
    }
}

pub(super) struct CallCompileEnv<'a> {
    pub(super) ctx: &'a CudaContext,
    pub(super) graph: &'a StepGraphIr,
    pub(super) group_ranks: &'a [u64],
    pub(super) pid: ProgramId,
    pub(super) prog_name: &'a str,
    pub(super) call_idx: usize,
    pub(super) call_id: CallId,
    pub(super) op: &'a OpDecl,
    pub(super) call_args: &'a [CallArg],
    pub(super) dim_bindings: &'a [Option<&'a DimExpr>],
    pub(super) buffer_backings: &'a BTreeMap<BufId, (BasePtrSource, u64)>,
    pub(super) local_backings: &'a BTreeMap<CallLocalKey, (u64, u64)>,
    pub(super) state_pools: &'a StatePools,
}

fn resource_is_write(op: &OpDecl, resource: OpResource) -> Result<bool, CudaError> {
    match resource {
        OpResource::Param(p_idx) => {
            let param = op.params.get(p_idx.index()).ok_or_else(|| {
                CudaError::verify(
                    format!("ops.{}.param[{p_idx}]", op.name),
                    format!("ParamIdx in 0..{}", op.params.len()),
                    p_idx.to_string(),
                    "parameter index out of range during compilation",
                )
            })?;
            Ok(param.access.is_write())
        }
        OpResource::Local(_) => Ok(true),
    }
}

fn take_arg_idx(next_arg_idx: &mut u16) -> u16 {
    let idx = *next_arg_idx;
    *next_arg_idx = next_arg_idx.saturating_add(1);
    idx
}

fn resolve_state_plane_backing(
    state_pools: &StatePools,
    state_name: &str,
) -> Result<PointerBacking, CudaError> {
    let pool = state_pools.state(state_name).ok_or_else(|| {
        CudaError::verify(
            format!("states.{state_name}"),
            "declared resident state pool",
            "missing",
            "state pool missing from StatePools",
        )
    })?;
    let pool_base = pool.base_ptr();
    let logical_bytes = u64::try_from(pool.logical_bytes()).map_err(|_| {
        CudaError::verify(
            format!("states.{state_name}"),
            "pool logical bytes fitting in u64",
            pool.logical_bytes().to_string(),
            "state pool logical byte size exceeds u64",
        )
    })?;
    let pool_end = pool_base.checked_add(logical_bytes).ok_or_else(|| {
        CudaError::verify(
            format!("states.{state_name}"),
            "valid VMM state pool address range",
            "overflow",
            "state pool base + logical_bytes overflow",
        )
    })?;
    let (plane_offset, plane_logical_bytes) = match pool.layout() {
        VmmStateLayout::Paged { planes, .. } => {
            let p = planes.get(state_name).ok_or_else(|| {
                CudaError::verify(
                    format!("states.{state_name}"),
                    "declared paged plane",
                    state_name,
                    "paged plane missing from merged VMM state pool",
                )
            })?;
            (p.byte_offset, p.logical_bytes)
        }
        VmmStateLayout::PerSeq { planes, .. } => {
            let p = planes.get(state_name).ok_or_else(|| {
                CudaError::verify(
                    format!("states.{state_name}"),
                    "declared per-seq plane",
                    state_name,
                    "per-seq plane missing from merged VMM state pool",
                )
            })?;
            (p.byte_offset, p.logical_bytes)
        }
    };
    let plane_end = plane_offset
        .checked_add(plane_logical_bytes)
        .ok_or_else(|| {
            CudaError::verify(
                format!("states.{state_name}"),
                "valid intra-frame plane range",
                "overflow",
                "state plane offset + logical_bytes overflow",
            )
        })?;
    if plane_logical_bytes == 0
        || pool_base
            .checked_add(plane_end)
            .is_none_or(|end| end > pool_end)
    {
        return Err(CudaError::verify(
            format!("states.{state_name}"),
            format!("plane within pool range 0x{pool_base:x}..0x{pool_end:x}"),
            format!("plane_offset={plane_offset}, logical_bytes={plane_logical_bytes}"),
            "state plane exceeds merged VMM state pool bounds",
        ));
    }
    Ok(PointerBacking::StridedPlane {
        pool_base,
        pool_end,
        plane_offset,
        plane_logical_bytes,
    })
}

pub(super) fn compile_kernel_arg(
    env: &CallCompileEnv<'_>,
    arg: &KernelArg,
    used_vars: &mut BTreeSet<usize>,
    next_arg_idx: &mut u16,
) -> Result<CompiledArg, CudaError> {
    let num_vars = env.graph.vars.len();
    match arg {
        KernelArg::Slice(slice) => compile_resource_slice(env, slice, used_vars, next_arg_idx),
        KernelArg::Dim { expr, dtype } => {
            let width_bytes = dtype.scalar_bytes().unwrap_or(8) as usize;
            Ok(CompiledArg::Scalar {
                expr: substitute_and_compile(
                    expr,
                    env.dim_bindings,
                    num_vars,
                    env.group_ranks,
                    used_vars,
                )?,
                width_bytes,
            })
        }
        KernelArg::Const(val) => Ok(CompiledArg::Const(*val)),
        KernelArg::ParamConst(p_idx) => match env.call_args.get(p_idx.index()) {
            Some(CallArg::Const(val)) => Ok(CompiledArg::Const(*val)),
            other => Err(CudaError::verify(
                format!("ops.{}.param[{p_idx}]", env.op.name),
                "CallArg::Const",
                format!("{other:?}"),
                "unexpected call argument kind for ParamConst",
            )),
        },
        KernelArg::Pack(pack) => {
            let mut fields = Vec::with_capacity(pack.fields.len());
            for f in &pack.fields {
                let compiled_val = compile_kernel_arg(env, &f.value, used_vars, next_arg_idx)?;
                fields.push(CompiledPackField {
                    byte_offset: f.byte_offset as usize,
                    width_bytes: f.width_bytes as usize,
                    value: Box::new(compiled_val),
                });
            }
            Ok(CompiledArg::Pack {
                total_bytes: pack.total_bytes as usize,
                fields,
            })
        }
        KernelArg::TensorMap(tm) => {
            let arg_idx = take_arg_idx(next_arg_idx);
            compile_tensormap_arg(env, tm, used_vars, arg_idx)
        }
    }
}

fn compile_resource_slice(
    env: &CallCompileEnv<'_>,
    slice: &ResourceSlice,
    used_vars: &mut BTreeSet<usize>,
    next_arg_idx: &mut u16,
) -> Result<CompiledArg, CudaError> {
    let num_vars = env.graph.vars.len();
    let launch_offset = substitute_and_compile(
        &slice.byte_offset,
        env.dim_bindings,
        num_vars,
        env.group_ranks,
        used_vars,
    )?;
    let is_write = resource_is_write(env.op, slice.resource)?;
    let arg_idx = take_arg_idx(next_arg_idx);
    match slice.resource {
        OpResource::Param(p_idx) => match env.call_args.get(p_idx.index()) {
            Some(CallArg::Buffer {
                buf,
                byte_offset: call_off,
            }) => {
                let (base, size_bytes) = env.buffer_backings[buf].clone();
                Ok(CompiledArg::Pointer {
                    backing: PointerBacking::Contiguous { base, size_bytes },
                    call_offset: compile_expr_track(
                        call_off,
                        num_vars,
                        env.group_ranks,
                        used_vars,
                    )?,
                    launch_offset,
                    arg_idx,
                    is_write,
                })
            }
            Some(CallArg::State {
                state,
                byte_offset: call_off,
            }) => {
                let state_name = &env.graph.states[state.index()].name;
                let backing = resolve_state_plane_backing(env.state_pools, state_name)?;
                Ok(CompiledArg::Pointer {
                    backing,
                    call_offset: compile_expr_track(
                        call_off,
                        num_vars,
                        env.group_ranks,
                        used_vars,
                    )?,
                    launch_offset,
                    arg_idx,
                    is_write,
                })
            }
            other => Err(CudaError::verify(
                format!("ops.{}.param[{p_idx}]", env.op.name),
                "Buffer or State call argument",
                format!("{other:?}"),
                "unexpected call argument kind for ResourceSlice",
            )),
        },
        OpResource::Local(local) => {
            let key = CallLocalKey {
                program: env.pid,
                call: env.call_id,
                local,
            };
            let (ptr, size_bytes) = env.local_backings.get(&key).copied().ok_or_else(|| {
                CudaError::verify(
                    format!("ops.{}.local[{local}]", env.op.name),
                    "allocated workspace arena slot for op-local temporary",
                    "missing",
                    "op-local temporary missing from compiled workspace arena",
                )
            })?;
            Ok(CompiledArg::Pointer {
                backing: PointerBacking::Contiguous {
                    base: BasePtrSource::Fixed(ptr),
                    size_bytes,
                },
                call_offset: CompiledScalarExpr::Const(0),
                launch_offset,
                arg_idx,
                is_write,
            })
        }
    }
}

pub(super) fn compile_gemm_slice(
    env: &CallCompileEnv<'_>,
    slice: &ResourceSlice,
    used_vars: &mut BTreeSet<usize>,
) -> Result<CompiledGemmArg, CudaError> {
    let num_vars = env.graph.vars.len();
    let launch_offset = substitute_and_compile(
        &slice.byte_offset,
        env.dim_bindings,
        num_vars,
        env.group_ranks,
        used_vars,
    )?;
    match slice.resource {
        OpResource::Param(p_idx) => match env.call_args.get(p_idx.index()) {
            Some(CallArg::Buffer {
                buf,
                byte_offset: call_off,
            }) => {
                let (base, size_bytes) = env.buffer_backings[buf].clone();
                Ok(CompiledGemmArg {
                    backing: PointerBacking::Contiguous { base, size_bytes },
                    call_offset: compile_expr_track(
                        call_off,
                        num_vars,
                        env.group_ranks,
                        used_vars,
                    )?,
                    launch_offset,
                    dtype: env.graph.buffers[buf.index()].dtype,
                })
            }
            other => Err(CudaError::verify(
                format!("ops.{}.gemm.param[{p_idx}]", env.op.name),
                "Buffer call argument",
                format!("{other:?}"),
                "GEMM matrix argument must bind a Buffer",
            )),
        },
        OpResource::Local(local) => {
            let key = CallLocalKey {
                program: env.pid,
                call: env.call_id,
                local,
            };
            let (ptr, size_bytes) = env.local_backings.get(&key).copied().ok_or_else(|| {
                CudaError::verify(
                    format!("ops.{}.gemm.local[{local}]", env.op.name),
                    "allocated workspace arena slot",
                    "missing",
                    "op-local GEMM buffer missing from workspace arena",
                )
            })?;
            Ok(CompiledGemmArg {
                backing: PointerBacking::Contiguous {
                    base: BasePtrSource::Fixed(ptr),
                    size_bytes,
                },
                call_offset: CompiledScalarExpr::Const(0),
                launch_offset,
                dtype: env.op.locals[local.index()].dtype,
            })
        }
    }
}

fn compile_tensormap_arg(
    env: &CallCompileEnv<'_>,
    tm: &TensorMapDecl,
    used_vars: &mut BTreeSet<usize>,
    arg_idx: u16,
) -> Result<CompiledArg, CudaError> {
    let (dev_major, _) = env.ctx.compute_capability();
    if dev_major < 9 {
        return Err(CudaError::cuda_driver(
            format!("ops.{}.tensormap", env.op.name),
            "GPU compute capability >= sm_90",
            env.ctx.sm_tag(),
            "TMA tensor map descriptors require sm_90 or newer",
        ));
    }

    let num_vars = env.graph.vars.len();
    let is_write = resource_is_write(env.op, tm.base)?;
    let mut compiled_dims = Vec::with_capacity(tm.dims.len());
    for expr in &tm.dims {
        compiled_dims.push(substitute_and_compile(
            expr,
            env.dim_bindings,
            num_vars,
            env.group_ranks,
            used_vars,
        )?);
    }
    let mut compiled_strides = Vec::with_capacity(tm.strides.len());
    for expr in &tm.strides {
        compiled_strides.push(substitute_and_compile(
            expr,
            env.dim_bindings,
            num_vars,
            env.group_ranks,
            used_vars,
        )?);
    }

    let (backing, call_offset) = match tm.base {
        OpResource::Param(p_idx) => match env.call_args.get(p_idx.index()) {
            Some(CallArg::Buffer { buf, byte_offset }) => {
                let (BasePtrSource::Fixed(base), size_bytes) = env.buffer_backings[buf] else {
                    return Err(CudaError::verify(
                        format!("ops.{}.tensormap({p_idx})", env.op.name),
                        "fixed-address buffer for TMA encoding",
                        format!(
                            "temporary Staging `{}`",
                            env.graph.buffers[buf.index()].name
                        ),
                        "TMA TensorMap cannot target temporary Staging buffers",
                    ));
                };
                let off = compile_expr_track(byte_offset, num_vars, env.group_ranks, used_vars)?;
                (
                    PointerBacking::Contiguous {
                        base: BasePtrSource::Fixed(base),
                        size_bytes,
                    },
                    off,
                )
            }
            Some(CallArg::State { state, byte_offset }) => {
                let st_name = &env.graph.states[state.index()].name;
                let backing = resolve_state_plane_backing(env.state_pools, st_name)?;
                let off = compile_expr_track(byte_offset, num_vars, env.group_ranks, used_vars)?;
                (backing, off)
            }
            other => {
                return Err(CudaError::verify(
                    format!("ops.{}.tensormap({p_idx})", env.op.name),
                    "Buffer or State call argument",
                    format!("{other:?}"),
                    "TMA TensorMap base must be a Buffer or State",
                ));
            }
        },
        OpResource::Local(local) => {
            let key = CallLocalKey {
                program: env.pid,
                call: env.call_id,
                local,
            };
            let (base, size_bytes) = env.local_backings.get(&key).copied().ok_or_else(|| {
                CudaError::verify(
                    format!("ops.{}.tensormap(local[{local}])", env.op.name),
                    "allocated workspace arena slot",
                    "missing",
                    "op-local TMA base missing from workspace arena",
                )
            })?;
            (
                PointerBacking::Contiguous {
                    base: BasePtrSource::Fixed(base),
                    size_bytes,
                },
                CompiledScalarExpr::Const(0),
            )
        }
    };

    let all_const = call_offset.is_const()
        && compiled_dims.iter().all(CompiledScalarExpr::is_const)
        && compiled_strides.iter().all(CompiledScalarExpr::is_const);
    if !all_const {
        return Ok(CompiledArg::DynamicTensorMap(Box::new(
            CompiledDynamicTensorMap {
                backing,
                call_offset,
                dtype: tm.dtype,
                dims: compiled_dims,
                box_dims: tm.box_dims.clone(),
                strides: compiled_strides,
                swizzle: tm.swizzle,
                arg_idx,
                is_write,
            },
        )));
    }

    let const_dims: Vec<u64> = compiled_dims.iter().map(|d| d.eval(&[])).collect();
    let const_strides: Vec<u64> = compiled_strides.iter().map(|s| s.eval(&[])).collect();
    let footprint = tensormap_footprint_bytes_from_values(tm.dtype, &const_dims, &const_strides)
        .ok_or_else(|| {
            CudaError::verify(
                format!("ops.{}.tensormap", env.op.name),
                "computable non-zero TMA byte footprint",
                "overflow or zero dim",
                "failed to compute TMA TensorMap footprint",
            )
        })?;

    let empty_sources = BTreeMap::new();
    let eval = LaunchEvalCtx {
        ctx: Some(env.ctx),
        var_vals: &[],
        derive_sources: &empty_sources,
        err_ctx: LaunchErrCtx {
            prog_name: env.prog_name,
            call_idx: env.call_idx,
            op_name: &env.op.name,
        },
    };
    let (global_addr, span) = resolve_pointer_and_span(
        &backing,
        &call_offset,
        &CompiledScalarExpr::Const(0),
        Some(footprint),
        arg_idx,
        is_write,
        eval,
    )?;

    let encoded = encode_tiled_tensor_map(
        env.ctx,
        &TiledTensorMapSpec {
            dtype: tm.dtype,
            swizzle: tm.swizzle,
            global_addr,
            dims: &const_dims,
            strides: &const_strides,
            box_dims: &tm.box_dims,
            op_name: &env.op.name,
        },
    )?;
    Ok(CompiledArg::TensorMap {
        map: Box::new(encoded),
        span,
    })
}

pub(super) fn required_pack_align(
    op: &OpDecl,
    launch_idx: usize,
    arg_idx: usize,
    pack: &PackStruct,
) -> Result<usize, CudaError> {
    let mut max_align = 1usize;
    for field in &pack.fields {
        let field_align = match field.value.as_ref() {
            KernelArg::Slice(_) => 8,
            KernelArg::Dim { dtype, .. } => dtype.scalar_bytes().unwrap_or(1) as usize,
            KernelArg::Const(val) => val.byte_width(),
            KernelArg::ParamConst(p_idx) => match op.params.get(p_idx.index()).map(|p| p.kind) {
                Some(ParamKind::Const { dtype }) => dtype.scalar_bytes().unwrap_or(1) as usize,
                _ => {
                    return Err(CudaError::verify(
                        format!("ops.{}.launches[{launch_idx}].args[{arg_idx}]", op.name),
                        "declared Const param",
                        p_idx.to_string(),
                        "unknown op Const param inside PackStruct",
                    ));
                }
            },
            KernelArg::TensorMap(_) => 64,
            KernelArg::Pack(_) => {
                return Err(CudaError::verify(
                    format!("ops.{}.launches[{launch_idx}].args[{arg_idx}]", op.name),
                    "flat packed field",
                    "nested Pack",
                    "nested PackStruct is unsupported",
                ));
            }
        };
        max_align = max_align.max(field_align);
    }
    Ok(max_align)
}
