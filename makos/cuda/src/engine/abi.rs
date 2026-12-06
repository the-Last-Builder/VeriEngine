//! Load-time `cuFuncGetParamInfo` ABI verification, launch argument compilation,
//! and static `CUtensorMap` encoding.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CString, c_uint, c_void};

use makos_step::{
    CallArg, LaunchArg, LaunchDecl, OpDecl, OpParam, PackStruct, ParamKind, ScalarExpr, StepGraph,
    TensorMapBase, TensorMapDecl,
};

use super::compiled::{
    BasePtrSource, CompiledArg, CompiledGemmArg, CompiledPackField, CompiledScalarExpr,
    LoadedModule,
};
use crate::error::CudaError;
use crate::resident::ResidentResources;
use crate::sys::{
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE, CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_NONE, CUDA_ERROR_INVALID_VALUE, CUDA_ERROR_NOT_FOUND, CUfunction,
    CUtensorMap, CudaContext, dtype_to_tma_data_type, swizzle_to_tma,
};

pub(super) struct ExpectedParamSpec {
    pub(super) size_bytes: usize,
    pub(super) require_align: usize,
}

pub(super) fn expected_kernel_param_layout(
    op_name: &str,
    launch_idx: usize,
    launch: &LaunchDecl,
    param_map: &BTreeMap<&str, &OpParam>,
) -> Result<Vec<ExpectedParamSpec>, CudaError> {
    let mut specs = Vec::with_capacity(launch.args.len());
    for (arg_idx, arg) in launch.args.iter().enumerate() {
        let spec = match arg {
            LaunchArg::Param { name, .. } => {
                let param = param_map.get(name.as_str()).ok_or_else(|| {
                    CudaError::verify(
                        format!("ops.{op_name}.launches[{launch_idx}].args[{arg_idx}]"),
                        "declared op param",
                        name,
                        "unknown op param",
                    )
                })?;
                match param.kind {
                    ParamKind::Buffer { .. } | ParamKind::State => ExpectedParamSpec {
                        size_bytes: 8,
                        require_align: 8,
                    },
                    ParamKind::Scalar { dtype } => {
                        let w = dtype.scalar_bytes().ok_or_else(|| {
                            CudaError::verify(
                                format!("ops.{op_name}.params.{name}"),
                                "byte-addressable scalar dtype",
                                format!("{dtype:?}"),
                                "invalid scalar width",
                            )
                        })? as usize;
                        ExpectedParamSpec {
                            size_bytes: w,
                            require_align: w,
                        }
                    }
                }
            }
            LaunchArg::Scratch { .. } => ExpectedParamSpec {
                size_bytes: 8,
                require_align: 8,
            },
            LaunchArg::Scalar { dtype, .. } => {
                let w = dtype.scalar_bytes().ok_or_else(|| {
                    CudaError::verify(
                        format!("ops.{op_name}.launches[{launch_idx}].args[{arg_idx}]"),
                        "byte-addressable scalar dtype",
                        format!("{dtype:?}"),
                        "invalid scalar width",
                    )
                })? as usize;
                ExpectedParamSpec {
                    size_bytes: w,
                    require_align: w,
                }
            }
            LaunchArg::Pack(pack) => ExpectedParamSpec {
                size_bytes: pack.total_bytes as usize,
                require_align: required_pack_align(op_name, launch_idx, arg_idx, pack, param_map)?,
            },
            LaunchArg::TensorMap(_) => ExpectedParamSpec {
                size_bytes: 128,
                require_align: 64,
            },
        };
        specs.push(spec);
    }
    Ok(specs)
}

pub(super) fn query_func_param_info(
    ctx: &CudaContext,
    func: CUfunction,
    subject: &str,
) -> Result<Vec<(usize, usize)>, CudaError> {
    let driver = ctx.driver();
    let mut params = Vec::new();
    let mut idx = 0usize;
    loop {
        let mut offset: usize = 0;
        let mut size: usize = 0;
        // SAFETY: `func` is a valid resolved `CUfunction` and `offset`/`size` are valid stack out-ptrs.
        let rc = unsafe { (driver.cuFuncGetParamInfo)(func, idx, &mut offset, &mut size) };
        if rc == CUDA_ERROR_INVALID_VALUE {
            break;
        }
        driver.check(rc, &format!("cuFuncGetParamInfo({subject}, param[{idx}])"))?;
        params.push((offset, size));
        idx += 1;
        if idx > 1024 {
            return Err(CudaError::kernel_artifact(
                subject,
                "<= 1024 kernel parameters",
                "> 1024",
                "cuFuncGetParamInfo exceeded sanity limit",
            ));
        }
    }
    Ok(params)
}

/// Known constant-bank-0 base offset (`EIATTR_PARAM_CBANK`) for kernel parameters on NVIDIA SMs.
///
/// `cuFuncGetParamInfo` reports each parameter's offset relative to this cbank base, while
/// `ptxas` aligns over-aligned parameters (such as 128-byte-aligned `CUtensorMap`) against the
/// absolute cbank address `cbank_base + param_offset`. For example, on Hopper (`sm_90`),
/// `cbank_base == 0x210`, so a leading `CUtensorMap` resides at `param_offset == 0x70`
/// (`0x210 + 0x70 == 0x280`, 128-byte aligned).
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
                    // Parameter cbank bases on every NVIDIA SM are at least 16-byte aligned;
                    // for unknown future SM generations, verify alignment up to 16 bytes so
                    // over-aligned descriptors never trigger false-positive rejections.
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

/// Resolves `entry` across all loaded sub-modules of `loaded_mod` (supporting multi-TU `.nv_fatbin`
/// libraries and disambiguating identically named specialized kernels by exact parameter layout).
pub(super) fn resolve_and_verify_kernel_abi(
    ctx: &CudaContext,
    module_name: &str,
    entry: &str,
    loaded_mod: &LoadedModule,
    expected: &[ExpectedParamSpec],
) -> Result<(CUfunction, usize), CudaError> {
    let subject = format!("modules.{module_name}::{entry}");
    let c_entry = CString::new(entry).map_err(|_| {
        CudaError::kernel_artifact(
            &subject,
            "valid NUL-free C kernel symbol",
            entry,
            "kernel entry symbol contains interior NUL byte",
        )
    })?;

    let mut last_abi_err: Option<CudaError> = None;
    let mut found_any = false;

    for (img_idx, &cu_mod) in loaded_mod.handles.iter().enumerate() {
        let mut func: CUfunction = std::ptr::null_mut();
        let rc = {
            let _lifecycle = ctx.lock_context_lifecycle();
            ctx.bind_current()?;
            // SAFETY: `cu_mod` is a valid loaded `CUmodule` and `c_entry` is a valid C string.
            unsafe { (ctx.driver().cuModuleGetFunction)(&mut func, cu_mod, c_entry.as_ptr()) }
        };
        if rc == CUDA_ERROR_NOT_FOUND {
            continue;
        }
        ctx.driver()
            .check(rc, &format!("cuModuleGetFunction({subject})"))?;
        found_any = true;

        let actual = query_func_param_info(ctx, func, &subject)?;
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
    unreachable!()
}

pub(super) fn compile_expr_track(
    expr: &ScalarExpr,
    var_index_map: &BTreeMap<String, usize>,
    used_vars: &mut BTreeSet<usize>,
) -> Result<CompiledScalarExpr, CudaError> {
    let compiled = CompiledScalarExpr::compile(expr, var_index_map)?;
    collect_compiled_expr_vars(&compiled, used_vars);
    Ok(compiled)
}

pub(super) fn collect_compiled_expr_vars(expr: &CompiledScalarExpr, out: &mut BTreeSet<usize>) {
    match expr {
        CompiledScalarExpr::Const(_) => {}
        CompiledScalarExpr::Var(idx) => {
            out.insert(*idx);
        }
        CompiledScalarExpr::CeilDiv(inner, _)
        | CompiledScalarExpr::Mul(inner, _)
        | CompiledScalarExpr::Add(inner, _)
        | CompiledScalarExpr::Clamp { expr: inner, .. } => collect_compiled_expr_vars(inner, out),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_launch_arg(
    ctx: &CudaContext,
    op_name: &str,
    param_map: &BTreeMap<&str, &OpParam>,
    call_args: &BTreeMap<String, CallArg>,
    arg: &LaunchArg,
    buffer_base_ptrs: &BTreeMap<String, BasePtrSource>,
    resident: &ResidentResources,
    scratch_ptrs: &BTreeMap<(String, String), u64>,
    var_index_map: &BTreeMap<String, usize>,
    used_vars: &mut BTreeSet<usize>,
) -> Result<CompiledArg, CudaError> {
    match arg {
        LaunchArg::Param { name, byte_offset } => {
            let param = param_map[name.as_str()];
            let call_arg = &call_args[name];
            match (&param.kind, call_arg) {
                (
                    ParamKind::Buffer { .. },
                    CallArg::Buffer {
                        name: buf_name,
                        byte_offset: call_off,
                    },
                ) => Ok(CompiledArg::Pointer {
                    base: buffer_base_ptrs[buf_name].clone(),
                    call_offset: compile_expr_track(call_off, var_index_map, used_vars)?,
                    launch_offset: compile_expr_track(byte_offset, var_index_map, used_vars)?,
                }),
                (
                    ParamKind::State,
                    CallArg::State {
                        name: state_name,
                        byte_offset: call_off,
                    },
                ) => {
                    let base_ptr = resident.state_base_ptr(state_name)?;
                    Ok(CompiledArg::Pointer {
                        base: BasePtrSource::Fixed(base_ptr),
                        call_offset: compile_expr_track(call_off, var_index_map, used_vars)?,
                        launch_offset: compile_expr_track(byte_offset, var_index_map, used_vars)?,
                    })
                }
                (ParamKind::Scalar { dtype }, CallArg::Scalar(expr)) => {
                    let width_bytes = dtype.scalar_bytes().unwrap_or(8) as usize;
                    Ok(CompiledArg::Scalar {
                        expr: compile_expr_track(expr, var_index_map, used_vars)?,
                        width_bytes,
                    })
                }
                _ => Err(CudaError::verify(
                    format!("ops.{op_name}.param.{name}"),
                    "matching call argument kind",
                    format!("{call_arg:?}"),
                    "unexpected call argument kind during profile compilation",
                )),
            }
        }
        LaunchArg::Scratch { name, byte_offset } => {
            let ptr = scratch_ptrs[&(op_name.to_owned(), name.clone())];
            Ok(CompiledArg::Pointer {
                base: BasePtrSource::Fixed(ptr),
                call_offset: CompiledScalarExpr::Const(0),
                launch_offset: compile_expr_track(byte_offset, var_index_map, used_vars)?,
            })
        }
        LaunchArg::Scalar { expr, dtype } => {
            let width_bytes = dtype.scalar_bytes().unwrap_or(8) as usize;
            Ok(CompiledArg::Scalar {
                expr: compile_expr_track(expr, var_index_map, used_vars)?,
                width_bytes,
            })
        }
        LaunchArg::Pack(pack) => {
            let mut fields = Vec::with_capacity(pack.fields.len());
            for f in &pack.fields {
                let compiled_val = compile_launch_arg(
                    ctx,
                    op_name,
                    param_map,
                    call_args,
                    &f.value,
                    buffer_base_ptrs,
                    resident,
                    scratch_ptrs,
                    var_index_map,
                    used_vars,
                )?;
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
        LaunchArg::TensorMap(tm) => {
            let encoded = encode_tensormap_at_load(
                ctx,
                op_name,
                tm,
                call_args,
                buffer_base_ptrs,
                resident,
                scratch_ptrs,
            )?;
            Ok(CompiledArg::TensorMap(Box::new(encoded)))
        }
    }
}

pub(super) fn encode_tensormap_at_load(
    ctx: &CudaContext,
    op_name: &str,
    tm: &TensorMapDecl,
    call_args: &BTreeMap<String, CallArg>,
    buffer_base_ptrs: &BTreeMap<String, BasePtrSource>,
    resident: &ResidentResources,
    scratch_ptrs: &BTreeMap<(String, String), u64>,
) -> Result<CUtensorMap, CudaError> {
    let (dev_major, _) = ctx.compute_capability();
    if dev_major < 9 {
        return Err(CudaError::cuda_driver(
            format!("ops.{op_name}.tensormap"),
            "GPU compute capability >= sm_90",
            ctx.sm_tag(),
            "TMA tensor map descriptors require sm_90 or newer",
        ));
    }
    let Some(encode_fn) = ctx.driver().cuTensorMapEncodeTiled else {
        return Err(CudaError::cuda_driver(
            format!("ops.{op_name}.tensormap"),
            "CUDA driver exporting cuTensorMapEncodeTiled",
            "unavailable",
            "driver does not export cuTensorMapEncodeTiled",
        ));
    };

    let global_addr = match &tm.base {
        TensorMapBase::Param(pname) => match &call_args[pname] {
            CallArg::Buffer { name, byte_offset } => {
                let BasePtrSource::Fixed(base) = buffer_base_ptrs[name] else {
                    return Err(CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname})"),
                        "fixed-address buffer for load-time TMA encoding",
                        format!("temporary Derive Source `{name}`"),
                        "TMA TensorMap cannot target temporary Derive Source buffers",
                    ));
                };
                if !byte_offset.is_const() {
                    return Err(CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname}).byte_offset"),
                        "constant byte_offset for load-time TMA encoding",
                        format!("{byte_offset:?}"),
                        "load-time TMA TensorMap encoding requires a constant buffer byte_offset",
                    ));
                }
                let off = byte_offset.eval(&BTreeMap::new()).map_err(|err| {
                    CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname}).byte_offset"),
                        "evaluatable constant byte_offset",
                        err.clone(),
                        err,
                    )
                })?;
                base.checked_add(off).ok_or_else(|| {
                    CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname})"),
                        "valid device pointer",
                        "overflow",
                        "TMA base address + offset overflow",
                    )
                })?
            }
            CallArg::State { name, byte_offset } => {
                let base = resident.state_base_ptr(name)?;
                if !byte_offset.is_const() {
                    return Err(CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname}).byte_offset"),
                        "constant byte_offset for load-time TMA encoding",
                        format!("{byte_offset:?}"),
                        "load-time TMA TensorMap encoding requires a constant state byte_offset",
                    ));
                }
                let off = byte_offset.eval(&BTreeMap::new()).map_err(|err| {
                    CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname}).byte_offset"),
                        "evaluatable constant byte_offset",
                        err.clone(),
                        err,
                    )
                })?;
                base.checked_add(off).ok_or_else(|| {
                    CudaError::verify(
                        format!("ops.{op_name}.tensormap({pname})"),
                        "valid device pointer",
                        "overflow",
                        "TMA state base address + offset overflow",
                    )
                })?
            }
            other => {
                return Err(CudaError::verify(
                    format!("ops.{op_name}.tensormap({pname})"),
                    "Buffer or State call argument",
                    format!("{other:?}"),
                    "TMA TensorMap base must be a Buffer or State",
                ));
            }
        },
        TensorMapBase::Scratch(sname) => scratch_ptrs[&(op_name.to_owned(), sname.clone())],
    };

    let tma_dt = dtype_to_tma_data_type(tm.dtype)?;
    let swizzle = swizzle_to_tma(tm.swizzle);
    let rank = tm.dims.len() as c_uint;
    let element_strides = vec![1u32; tm.dims.len()];
    let mut out = CUtensorMap::default();
    let strides_ptr = if tm.strides.is_empty() {
        std::ptr::null()
    } else {
        tm.strides.as_ptr()
    };

    // SAFETY: `out` is 128-byte aligned (`#[repr(C, align(128))]`), `dims`/`box_dims`/`element_strides`
    // have length `rank`, `strides` has length `rank - 1`, and `global_addr` is a verified fixed GPU pointer.
    let rc = unsafe {
        encode_fn(
            &mut out,
            tma_dt,
            rank,
            global_addr as *mut c_void,
            tm.dims.as_ptr(),
            strides_ptr,
            tm.box_dims.as_ptr(),
            element_strides.as_ptr(),
            CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    ctx.driver()
        .check(rc, &format!("cuTensorMapEncodeTiled(ops.{op_name})"))?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_gemm_matrix_arg(
    graph: &StepGraph,
    op_name: &str,
    op_decl: &OpDecl,
    call_args: &BTreeMap<String, CallArg>,
    arg: &LaunchArg,
    buffer_base_ptrs: &BTreeMap<String, BasePtrSource>,
    scratch_ptrs: &BTreeMap<(String, String), u64>,
    var_index_map: &BTreeMap<String, usize>,
    used_vars: &mut BTreeSet<usize>,
) -> Result<CompiledGemmArg, CudaError> {
    match arg {
        LaunchArg::Param { name, byte_offset } => match &call_args[name] {
            CallArg::Buffer {
                name: buf_name,
                byte_offset: call_off,
            } => Ok(CompiledGemmArg {
                base: buffer_base_ptrs[buf_name].clone(),
                call_offset: compile_expr_track(call_off, var_index_map, used_vars)?,
                launch_offset: compile_expr_track(byte_offset, var_index_map, used_vars)?,
                dtype: graph.buffers[buf_name].dtype,
            }),
            other => Err(CudaError::verify(
                format!("ops.{op_name}.gemm.{name}"),
                "Buffer call argument",
                format!("{other:?}"),
                "CublasLtGemm matrix argument must be a Buffer",
            )),
        },
        LaunchArg::Scratch { name, byte_offset } => {
            let ptr = scratch_ptrs[&(op_name.to_owned(), name.clone())];
            let dt = op_decl.implementation.scratch[name].dtype;
            Ok(CompiledGemmArg {
                base: BasePtrSource::Fixed(ptr),
                call_offset: CompiledScalarExpr::Const(0),
                launch_offset: compile_expr_track(byte_offset, var_index_map, used_vars)?,
                dtype: dt,
            })
        }
        other => Err(CudaError::verify(
            format!("ops.{op_name}.gemm"),
            "Buffer Param or Scratch",
            format!("{other:?}"),
            "CublasLtGemm matrix argument must be a Buffer Param or Scratch",
        )),
    }
}

pub(super) fn compile_gemm_dim_arg(
    call_args: &BTreeMap<String, CallArg>,
    arg: &LaunchArg,
    var_index_map: &BTreeMap<String, usize>,
    used_vars: &mut BTreeSet<usize>,
) -> Result<CompiledScalarExpr, CudaError> {
    match arg {
        LaunchArg::Scalar { expr, .. } => compile_expr_track(expr, var_index_map, used_vars),
        LaunchArg::Param { name, .. } => match &call_args[name] {
            CallArg::Scalar(expr) => compile_expr_track(expr, var_index_map, used_vars),
            other => Err(CudaError::verify(
                format!("gemm.dim.{name}"),
                "CallArg::Scalar",
                format!("{other:?}"),
                "CublasLtGemm dimension param must be Scalar",
            )),
        },
        other => Err(CudaError::verify(
            "gemm.dim",
            "Scalar launch argument",
            format!("{other:?}"),
            "CublasLtGemm dimension must be Scalar",
        )),
    }
}

/// Computes the natural CUDA parameter alignment required for a `PackStruct` from its fields
/// (`64` when containing a `TensorMap`, `8` for pointers/64-bit scalars, etc.).
pub(super) fn required_pack_align(
    op_name: &str,
    launch_idx: usize,
    arg_idx: usize,
    pack: &PackStruct,
    param_map: &BTreeMap<&str, &OpParam>,
) -> Result<usize, CudaError> {
    let mut max_align = 1usize;
    for field in &pack.fields {
        let field_align = match field.value.as_ref() {
            LaunchArg::Param { name, .. } => {
                let param = param_map.get(name.as_str()).ok_or_else(|| {
                    CudaError::verify(
                        format!("ops.{op_name}.launches[{launch_idx}].args[{arg_idx}]"),
                        "declared op param",
                        name,
                        "unknown op param inside PackStruct",
                    )
                })?;
                match param.kind {
                    ParamKind::Buffer { .. } | ParamKind::State => 8,
                    ParamKind::Scalar { dtype } => dtype.scalar_bytes().unwrap_or(1) as usize,
                }
            }
            LaunchArg::Scratch { .. } => 8,
            LaunchArg::Scalar { dtype, .. } => dtype.scalar_bytes().unwrap_or(1) as usize,
            LaunchArg::TensorMap(_) => 64,
            LaunchArg::Pack(_) => {
                return Err(CudaError::verify(
                    format!("ops.{op_name}.launches[{launch_idx}].args[{arg_idx}]"),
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
