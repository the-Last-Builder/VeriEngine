//! Sole `makos` `OpCandidate` adapter translating verified `(PTX, OpSpec, LaunchBinding)` +
//! compiled `.cubin` provenance into `makos_opt::OpCandidate` ready for `makos_opt::apply_patch`.
//!
//! Uses `verikernel::ptx::resolve_entry_params` as the single source of truth so emitted
//! `LaunchAction::Kernel.args` match the verified `.cubin` ABI in exact positional order.

use makos_opt::{OpCandidate, OpPatch, PatchProvenance};
use makos_step::{
    Access, DType, DimExpr, KernelArg, LaunchAction, LaunchSpec, ModuleDecl, ModuleId, ModuleKind,
    OpParam, OpResource, ParamIdx, ParamKind, SwizzleMode, TensorMapDecl, is_valid_sha256,
    is_valid_target_sm,
};
use std::collections::BTreeMap;
use verikernel::ptx::{ResolvedParamTarget, parse_ptx, resolve_entry_params};
use verikernel::spec::{
    BufferAccess, LaunchBinding, OpSpec, ParamSpec, ShapeDimExpr, SpecDType, SymmetricBufferView,
    SyncChannelKind, TensorMapInterleave, TensorMapOobFill, TensorMapSwizzle,
};

pub(crate) mod contract;
pub(crate) mod graph;
pub(crate) mod partition;

/// Verified inputs needed to emit a content-addressed `makos_opt::OpCandidate`.
#[derive(Clone, Debug)]
pub struct CandidateBuildInput<'a> {
    pub op_name: &'a str,
    pub module_name: &'a str,
    pub cubin_source: &'a str,
    pub cubin_sha256: &'a str,
    pub target_sm: &'a str,
    pub repro_cmd: &'a str,
    pub ptx_src: &'a str,
    pub spec: &'a OpSpec,
    pub launch: &'a LaunchBinding,
}

struct OpParamLayout {
    params: Vec<OpParam>,
    rank_param: Option<ParamIdx>,
    view_params: BTreeMap<String, ParamIdx>,
    sync_params: BTreeMap<String, ParamIdx>,
}

pub(crate) fn map_buffer_access_to_makos(access: BufferAccess) -> Access {
    match access {
        BufferAccess::In => Access::In,
        BufferAccess::Out => Access::Out,
        BufferAccess::InOut => Access::InOut,
    }
}

fn compute_op_param_layout(spec: &OpSpec, launch: &LaunchBinding) -> Result<OpParamLayout, String> {
    launch.validate_multi_gpu(spec).map_err(|e| e.message)?;

    let mut params = Vec::with_capacity(spec.params.len());
    let mut spec_buf_meta: BTreeMap<&str, (ParamIdx, DType, Access)> = BTreeMap::new();
    for (spec_idx, p) in spec.params.iter().enumerate() {
        let idx = u16::try_from(spec_idx)
            .map(ParamIdx)
            .map_err(|_| format!("parameter index {spec_idx} overflows u16"))?;
        match p {
            ParamSpec::Buffer {
                name,
                dtype,
                access,
                ..
            } => {
                let dt = map_spec_dtype_to_makos(*dtype);
                let acc = map_buffer_access_to_makos(*access);
                spec_buf_meta.insert(name.as_str(), (idx, dt, acc));
                params.push(OpParam {
                    name: name.clone(),
                    kind: ParamKind::Buffer { dtype: dt },
                    access: acc,
                });
            }
            ParamSpec::Scalar {
                name,
                dtype,
                binds_dim,
                ..
            } => {
                let kind = if binds_dim.is_some() {
                    ParamKind::Dim
                } else {
                    ParamKind::Const {
                        dtype: map_spec_dtype_to_makos(*dtype),
                    }
                };
                params.push(OpParam {
                    name: name.clone(),
                    kind,
                    access: Access::In,
                });
            }
        }
    }

    let mut rank_param = None;
    let mut view_params = BTreeMap::new();
    let mut sync_params = BTreeMap::new();

    let push_param = |params: &mut Vec<OpParam>, op_param: OpParam| -> Result<ParamIdx, String> {
        let idx = u16::try_from(params.len())
            .map(ParamIdx)
            .map_err(|_| format!("parameter index {} overflows u16", params.len()))?;
        params.push(op_param);
        Ok(idx)
    };

    if let Some(mg) = &launch.multi_gpu {
        launch
            .validate_multi_gpu(spec)
            .map_err(|e| format!("invalid multi_gpu launch binding: {e}"))?;
        let r_idx = push_param(
            &mut params,
            OpParam {
                name: mg.rank_param.clone(),
                kind: ParamKind::Dim,
                access: Access::In,
            },
        )?;
        rank_param = Some(r_idx);

        for (ptx_name, view) in &mg.buffer_views {
            let bname = view.buffer_name();
            let &(spec_pidx, buf_dt, buf_acc) = spec_buf_meta.get(bname).ok_or_else(|| {
                format!("multi_gpu.buffer_views[`{ptx_name}`] references unknown buffer `{bname}`")
            })?;
            let pidx = match view {
                SymmetricBufferView::LocalSlice { .. } => spec_pidx,
                SymmetricBufferView::PeerTable { .. } => push_param(
                    &mut params,
                    OpParam {
                        name: ptx_name.clone(),
                        kind: ParamKind::Buffer { dtype: DType::U64 },
                        access: Access::In,
                    },
                )?,
                SymmetricBufferView::Multicast { .. } => push_param(
                    &mut params,
                    OpParam {
                        name: ptx_name.clone(),
                        kind: ParamKind::Buffer { dtype: buf_dt },
                        access: buf_acc,
                    },
                )?,
            };
            view_params.insert(ptx_name.clone(), pidx);
        }

        for ch_decl in mg.sync_channels.values() {
            let ep_idx = push_param(
                &mut params,
                OpParam {
                    name: ch_decl.epoch_param.clone(),
                    kind: ParamKind::Buffer { dtype: DType::U32 },
                    access: Access::InOut,
                },
            )?;
            sync_params.insert(ch_decl.epoch_param.clone(), ep_idx);
            match &ch_decl.kind {
                SyncChannelKind::PeerMailbox {
                    peer_table_param,
                    local_buf_param,
                } => {
                    let pt_idx = push_param(
                        &mut params,
                        OpParam {
                            name: peer_table_param.clone(),
                            kind: ParamKind::Buffer { dtype: DType::U64 },
                            access: Access::In,
                        },
                    )?;
                    let lb_idx = push_param(
                        &mut params,
                        OpParam {
                            name: local_buf_param.clone(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: Access::InOut,
                        },
                    )?;
                    sync_params.insert(peer_table_param.clone(), pt_idx);
                    sync_params.insert(local_buf_param.clone(), lb_idx);
                }
                SyncChannelKind::MulticastCounter {
                    mc_param,
                    local_buf_param,
                } => {
                    let mc_idx = push_param(
                        &mut params,
                        OpParam {
                            name: mc_param.clone(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: Access::InOut,
                        },
                    )?;
                    let lb_idx = push_param(
                        &mut params,
                        OpParam {
                            name: local_buf_param.clone(),
                            kind: ParamKind::Buffer { dtype: DType::U32 },
                            access: Access::InOut,
                        },
                    )?;
                    sync_params.insert(mc_param.clone(), mc_idx);
                    sync_params.insert(local_buf_param.clone(), lb_idx);
                }
            }
        }
    }

    Ok(OpParamLayout {
        params,
        rank_param,
        view_params,
        sync_params,
    })
}

/// Builds the formal `makos_step::OpParam` signature corresponding to `(spec, launch)`,
/// preserving `0..spec.params.len()` for single-GPU ops and deterministically appending multi-GPU
/// rank, peer-table/multicast views, and `.sys` sync channel parameters when `launch.multi_gpu` is set.
pub fn build_op_params(spec: &OpSpec, launch: &LaunchBinding) -> Result<Vec<OpParam>, String> {
    compute_op_param_layout(spec, launch).map(|l| l.params)
}

fn dim_params(spec: &OpSpec) -> Result<BTreeMap<&str, ParamIdx>, String> {
    let mut dims = BTreeMap::new();
    for (idx, param) in spec.params.iter().enumerate() {
        if let ParamSpec::Scalar {
            binds_dim: Some(name),
            ..
        } = param
        {
            let index =
                u16::try_from(idx).map_err(|_| format!("parameter index {idx} overflows u16"))?;
            dims.entry(name.as_str()).or_insert(ParamIdx(index));
        }
    }
    Ok(dims)
}

/// Builds a self-contained `makos_opt::OpCandidate` from verified `(PTX, OpSpec, LaunchBinding)`
/// and `.cubin` provenance.
pub fn build_op_candidate(input: &CandidateBuildInput<'_>) -> Result<OpCandidate, String> {
    if input.op_name.trim().is_empty() {
        return Err("op_name must not be empty".into());
    }
    if input.module_name.trim().is_empty() {
        return Err("module_name must not be empty".into());
    }
    if !is_valid_sha256(input.cubin_sha256) {
        return Err(format!(
            "invalid cubin SHA-256 digest `{}` (expected 64 lowercase hex chars)",
            input.cubin_sha256
        ));
    }
    if !is_valid_target_sm(input.target_sm) {
        return Err(format!("invalid NVIDIA target_sm `{}`", input.target_sm));
    }
    if input.repro_cmd.trim().is_empty() {
        return Err("repro_cmd must not be empty".into());
    }

    let module_decl = ModuleDecl {
        name: input.module_name.to_owned(),
        sha256: input.cubin_sha256.to_owned(),
        source: input.cubin_source.to_owned(),
        kind: ModuleKind::Cubin,
        target_sm: input.target_sm.to_owned(),
    };

    let launch_spec = LaunchSpec {
        when: None,
        action: kernel_action(input.ptx_src, input.spec, input.launch)?,
    };

    Ok(OpCandidate {
        op: input.op_name.to_owned(),
        patch: OpPatch {
            provenance: PatchProvenance {
                target_sm: input.target_sm.to_owned(),
                repro_cmd: input.repro_cmd.to_owned(),
            },
            modules: vec![module_decl],
            locals: Vec::new(),
            launches: vec![launch_spec],
        },
    })
}

/// Use the same PTX argument order and launch geometry when emitting a candidate
/// and when independently checking a final graph.
pub(crate) fn kernel_action(
    ptx_src: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<LaunchAction, String> {
    let module = parse_ptx(ptx_src)
        .map_err(|errs| format!("failed to parse PTX for OpCandidate ABI binding: {errs:?}"))?;
    let entry = module
        .entries
        .iter()
        .find(|e| e.name == launch.entry)
        .ok_or_else(|| format!("PTX module missing declared entry `{}`", launch.entry))?;
    let layout = compute_op_param_layout(spec, launch)?;
    let resolved_params = resolve_entry_params(entry, spec, launch)
        .map_err(|e| format!("ABI parameter resolution failed: {}", e.message))?;

    let dim_to_param = dim_params(spec)?;
    let grid = [
        resolve_grid_dim_expr(&launch.grid[0], spec, &dim_to_param)?,
        resolve_grid_dim_expr(&launch.grid[1], spec, &dim_to_param)?,
        resolve_grid_dim_expr(&launch.grid[2], spec, &dim_to_param)?,
    ];

    // Emit `KernelArg`s in exact positional `entry.params` (.cubin ABI) order, referencing
    // formal `makos` op parameters via `ParamIdx(spec_idx)`.
    let mut args = Vec::with_capacity(resolved_params.len());
    for rp in &resolved_params {
        match &rp.target {
            ResolvedParamTarget::ZeroConst { width_bits } => match width_bits {
                32 => args.push(KernelArg::dim_u32(DimExpr::Const(0))),
                64 => args.push(KernelArg::dim_u64(DimExpr::Const(0))),
                other => {
                    return Err(format!(
                        "unsupported `zero` parameter width {other} bits for `{}`",
                        rp.ptx_name
                    ));
                }
            },
            ResolvedParamTarget::SpecParam { spec_idx } => {
                let p_idx = u16::try_from(*spec_idx)
                    .map(ParamIdx)
                    .map_err(|_| format!("parameter index {spec_idx} overflows u16"))?;
                match &spec.params[*spec_idx] {
                    ParamSpec::Buffer { .. } => {
                        args.push(KernelArg::param(p_idx));
                    }
                    ParamSpec::Scalar {
                        dtype, binds_dim, ..
                    } => {
                        if binds_dim.is_some() {
                            let arg = match dtype {
                                SpecDType::U32 => KernelArg::dim_u32(DimExpr::Param(p_idx)),
                                SpecDType::I32 => KernelArg::dim_i32(DimExpr::Param(p_idx)),
                                SpecDType::U64 => KernelArg::dim_u64(DimExpr::Param(p_idx)),
                                other => {
                                    return Err(format!(
                                        "bound scalar dim parameter `{spec_idx}` has non-integer dtype `{other:?}`"
                                    ));
                                }
                            };
                            args.push(arg);
                        } else {
                            args.push(KernelArg::ParamConst(p_idx));
                        }
                    }
                }
            }
            ResolvedParamTarget::TensorMap { spec_idx, map_name } => {
                let decl = build_tensor_map_decl(*spec_idx, map_name, spec, launch, &dim_to_param)?;
                args.push(KernelArg::TensorMap(decl));
            }
            ResolvedParamTarget::MultiGpuRank => {
                let r_idx = layout.rank_param.ok_or_else(|| {
                    "multi-GPU rank parameter missing from OpParam layout".to_string()
                })?;
                args.push(KernelArg::dim_u32(DimExpr::Param(r_idx)));
            }
            ResolvedParamTarget::MultiGpuView { .. } => {
                let p_idx = layout
                    .view_params
                    .get(&rp.ptx_name)
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "multi-GPU buffer view `{}` missing from OpParam layout",
                            rp.ptx_name
                        )
                    })?;
                args.push(KernelArg::param(p_idx));
            }
            ResolvedParamTarget::MultiGpuSyncParam { .. } => {
                let p_idx = layout
                    .sync_params
                    .get(&rp.ptx_name)
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "multi-GPU sync channel param `{}` missing from OpParam layout",
                            rp.ptx_name
                        )
                    })?;
                args.push(KernelArg::param(p_idx));
            }
        }
    }

    let cluster = (launch.cluster_ctas > 1).then_some([launch.cluster_ctas, 1, 1]);

    Ok(LaunchAction::Kernel {
        module: ModuleId(0),
        entry: launch.entry.clone(),
        grid,
        block: launch.block,
        shared_mem: DimExpr::Const(u64::from(launch.dynamic_smem_bytes)),
        cluster,
        pdl: launch.pdl,
        args,
    })
}

fn resolve_grid_dim_expr(
    tok: &str,
    spec: &OpSpec,
    dim_to_param: &BTreeMap<&str, ParamIdx>,
) -> Result<DimExpr, String> {
    let trimmed = tok.trim();
    let parsed = ShapeDimExpr::parse(trimmed)
        .map_err(|e| format!("invalid grid dimension `{trimmed}`: {e}"))?;
    let expr = translate_shape_dim_expr(&parsed, spec, dim_to_param)?;
    if matches!(expr, DimExpr::Const(0)) {
        return Err(format!(
            "grid dimension `{trimmed}` resolved to 0 (must be >= 1)"
        ));
    }
    Ok(expr)
}

fn translate_shape_dim_expr(
    expr: &ShapeDimExpr,
    spec: &OpSpec,
    dim_to_param: &BTreeMap<&str, ParamIdx>,
) -> Result<DimExpr, String> {
    match expr {
        ShapeDimExpr::Const(v) => Ok(DimExpr::Const(*v)),
        ShapeDimExpr::Sym(name) => {
            if let Some(&param_idx) = dim_to_param.get(name.as_str()) {
                return Ok(DimExpr::Param(param_idx));
            }
            if let Some(eq) = spec.dims.get(name.as_str()).and_then(|b| b.eq) {
                return Ok(DimExpr::Const(eq));
            }
            Err(format!(
                "grid dimension `{name}` is neither a bound scalar parameter nor a constant spec dim"
            ))
        }
        ShapeDimExpr::DivConst { sym, divisor } => {
            if *divisor == 0 {
                return Err(format!("grid dimension `{sym} / 0` has zero divisor"));
            }
            if let Some(eq) = spec.dims.get(sym.as_str()).and_then(|b| b.eq) {
                if eq % *divisor != 0 {
                    return Err(format!(
                        "grid dimension `{sym} / {divisor}`: eq={eq} is not divisible by {divisor}"
                    ));
                }
                return Ok(DimExpr::Const(eq / *divisor));
            }
            if let Some(&param_idx) = dim_to_param.get(sym.as_str())
                && spec
                    .dims
                    .get(sym.as_str())
                    .and_then(|b| b.multiple_of)
                    .is_some_and(|m| m > 0 && m % *divisor == 0)
            {
                return Ok(DimExpr::CeilDiv(
                    Box::new(DimExpr::Param(param_idx)),
                    *divisor,
                ));
            }
            Err(format!(
                "grid dimension exact division `{sym} / {divisor}` requires a constant `eq` spec dim or a `multiple_of` bound scalar parameter"
            ))
        }
        ShapeDimExpr::CeilDiv(inner, divisor) => {
            if *divisor == 0 {
                return Err(format!(
                    "grid dimension `cdiv({inner}, 0)` has zero divisor"
                ));
            }
            let inner_expr = translate_shape_dim_expr(inner, spec, dim_to_param)?;
            match inner_expr {
                DimExpr::Const(v) => Ok(DimExpr::Const(v.div_ceil(*divisor))),
                other => Ok(DimExpr::CeilDiv(Box::new(other), *divisor)),
            }
        }
        ShapeDimExpr::Mul(lhs, rhs) => {
            let l = translate_shape_dim_expr(lhs, spec, dim_to_param)?;
            let r = translate_shape_dim_expr(rhs, spec, dim_to_param)?;
            Ok(l.mul_expr(r))
        }
        ShapeDimExpr::Add(terms) => {
            let mut iter = terms.iter();
            let first = iter
                .next()
                .ok_or_else(|| "empty addition in grid dimension expression".to_string())?;
            let mut acc = translate_shape_dim_expr(first, spec, dim_to_param)?;
            for t in iter {
                let next = translate_shape_dim_expr(t, spec, dim_to_param)?;
                acc = acc.add_expr(next);
            }
            Ok(acc)
        }
    }
}

pub(crate) fn map_spec_dtype_to_makos(dtype: SpecDType) -> DType {
    match dtype {
        SpecDType::U8 => DType::U8,
        SpecDType::U16 => DType::U16,
        SpecDType::U32 => DType::U32,
        SpecDType::I32 => DType::I32,
        SpecDType::U64 => DType::U64,
        SpecDType::F16 => DType::F16,
        SpecDType::Bf16 => DType::BF16,
        SpecDType::F32 => DType::F32,
        // `makos-step::DType` encodes 8-bit element width for TMA/binding byte transfer.
        SpecDType::E4m3 | SpecDType::Ue4m3 => DType::FP8E4M3,
        SpecDType::E5m2 => DType::FP8E5M2,
        SpecDType::E2m1x2 => DType::FP4E2M1,
        SpecDType::Ue8m0 => DType::FP8E8M0,
    }
}

/// Maps an `OpSpec` `SpecDType` to the `makos` `TensorMapDecl` element type.
/// `E2m1x2` is encoded as 1-byte packed pairs (`DType::U8`, `CU_TENSOR_MAP_DATA_TYPE_UINT8`) so
/// `dims[0]`, `box_dims[0]`, and PTX TMA `coords[0]` stay 100% consistent in packed-pair units
/// across `OpSpec`, `verikernel`, `sim`, and `cuTensorMapEncodeTiled`.
fn map_tmap_dtype_to_makos(dt: SpecDType) -> DType {
    match dt {
        SpecDType::E2m1x2 => DType::U8,
        other => map_spec_dtype_to_makos(other),
    }
}

fn map_swizzle_to_makos(swizzle: TensorMapSwizzle) -> SwizzleMode {
    match swizzle {
        TensorMapSwizzle::None => SwizzleMode::None,
        TensorMapSwizzle::B32 => SwizzleMode::B32,
        TensorMapSwizzle::B64 => SwizzleMode::B64,
        TensorMapSwizzle::B128 => SwizzleMode::B128,
    }
}

fn resolve_tmap_dim_expr(
    tok: &str,
    spec: &OpSpec,
    dim_to_param: &BTreeMap<&str, ParamIdx>,
    map_name: &str,
) -> Result<DimExpr, String> {
    let trimmed = tok.trim();
    let parsed = ShapeDimExpr::parse(trimmed).map_err(|e| {
        format!("tensor map `{map_name}` failed to parse dimension `{trimmed}`: {e}")
    })?;
    let expr = translate_shape_dim_expr(&parsed, spec, dim_to_param).map_err(|e| {
        format!("tensor map `{map_name}` dimension `{trimmed}` failed translation: {e}")
    })?;
    if matches!(expr, DimExpr::Const(0)) {
        return Err(format!(
            "tensor map `{map_name}` dimension `{trimmed}` resolved to 0"
        ));
    }
    Ok(expr)
}

fn build_tensor_map_decl(
    spec_idx: usize,
    map_name: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
    dim_to_param: &BTreeMap<&str, ParamIdx>,
) -> Result<TensorMapDecl, String> {
    let p_idx = u16::try_from(spec_idx)
        .map(ParamIdx)
        .map_err(|_| format!("parameter index {spec_idx} overflows u16"))?;
    let tmap = launch
        .tensor_maps
        .get(map_name)
        .ok_or_else(|| format!("launch binding missing tensor map `{map_name}`"))?;
    let ParamSpec::Buffer {
        dtype: spec_dtype,
        shape,
        ..
    } = spec
        .params
        .get(spec_idx)
        .ok_or_else(|| format!("tensor map `{map_name}` spec index {spec_idx} out of bounds"))?
    else {
        return Err(format!(
            "tensor map `{map_name}` must bind to a buffer param, got scalar at index {spec_idx}"
        ));
    };
    if tmap.interleave != TensorMapInterleave::None {
        return Err(format!(
            "tensor map `{map_name}` uses unsupported interleave `{:?}` for makos TensorMapDecl",
            tmap.interleave
        ));
    }
    if tmap.oob_fill != TensorMapOobFill::Zero {
        return Err(format!(
            "tensor map `{map_name}` uses unsupported oob_fill `{:?}` for makos TensorMapDecl",
            tmap.oob_fill
        ));
    }
    if tmap.effective_elem_strides().iter().any(|&s| s != 1) {
        return Err(format!(
            "tensor map `{map_name}` uses non-unit elem_strides {:?} unsupported by makos TensorMapDecl",
            tmap.elem_strides
        ));
    }
    let geom = tmap.validate_tile_geometry(map_name, shape.len(), spec_dtype.elem_bytes())?;
    let dtype = map_tmap_dtype_to_makos(*spec_dtype);
    let mut dims = Vec::with_capacity(shape.len());
    for tok in shape.iter().rev() {
        dims.push(resolve_tmap_dim_expr(tok, spec, dim_to_param, map_name)?);
    }
    let box_dims = geom.box_dims;

    let mut strides = Vec::with_capacity(dims.len().saturating_sub(1));
    if dims.len() > 1 {
        let elem_bits = dtype.element_bits();
        let mut stride_expr = if let DimExpr::Const(d0) = dims[0] {
            let inner_bits = d0
                .checked_mul(elem_bits)
                .ok_or_else(|| format!("tensor map `{map_name}` stride bit width overflow"))?;
            if inner_bits % 8 != 0 {
                return Err(format!(
                    "tensor map `{map_name}` innermost dimension ({inner_bits} bits) is not byte-aligned"
                ));
            }
            let stride_bytes = inner_bits / 8;
            if stride_bytes == 0 || stride_bytes % 16 != 0 {
                return Err(format!(
                    "tensor map `{map_name}` outer stride[0]={stride_bytes} must be positive and 16-byte aligned"
                ));
            }
            DimExpr::Const(stride_bytes)
        } else {
            if !elem_bits.is_multiple_of(8) {
                return Err(format!(
                    "tensor map `{map_name}` dynamic innermost dimension requires byte-addressable dtype"
                ));
            }
            dims[0].clone().mul_expr(elem_bits / 8)
        };
        strides.push(stride_expr.clone());
        for d in &dims[1..dims.len() - 1] {
            stride_expr = stride_expr.mul_expr(d.clone());
            if let DimExpr::Const(sb) = stride_expr
                && (sb == 0 || sb % 16 != 0)
            {
                return Err(format!(
                    "tensor map `{map_name}` outer stride {sb} must be positive and 16-byte aligned"
                ));
            }
            strides.push(stride_expr.clone());
        }
    }

    Ok(TensorMapDecl {
        base: OpResource::Param(p_idx),
        dtype,
        dims,
        box_dims,
        strides,
        swizzle: map_swizzle_to_makos(tmap.swizzle),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use verikernel::spec::{
        BufferAccess, DimBound, NumericsMode, NumericsPolicy, PointwiseOp, TensorMapBinding,
        TensorMapInterleave, TensorMapOobFill, TensorNode,
    };

    #[test]
    fn build_op_candidate_emits_bf16_and_fp4_tensor_map_decls() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "m".to_string(),
            DimBound {
                min: Some(64),
                max: Some(64),
                eq: Some(64),
                multiple_of: Some(64),
            },
        );
        let spec = OpSpec {
            op_name: "tma_copy_demo".to_string(),
            dims,
            params: vec![
                ParamSpec::Buffer {
                    name: "a_bf16".to_string(),
                    dtype: SpecDType::Bf16,
                    shape: vec!["m".to_string(), "64".to_string()],
                    access: BufferAccess::In,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
                ParamSpec::Buffer {
                    name: "w_fp4".to_string(),
                    dtype: SpecDType::E2m1x2,
                    shape: vec!["32".to_string(), "64".to_string()],
                    access: BufferAccess::In,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
                ParamSpec::Buffer {
                    name: "y".to_string(),
                    dtype: SpecDType::Bf16,
                    shape: vec!["m".to_string(), "64".to_string()],
                    access: BufferAccess::Out,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: None,
            },
            math: vec![TensorNode::Pointwise {
                out: "y".to_string(),
                func: PointwiseOp::Scale,
                inputs: vec!["a_bf16".to_string()],
                const_f64: Some(1.0),
            }],
        };

        let mut tensor_maps = BTreeMap::new();
        tensor_maps.insert(
            "tmap_a".to_string(),
            TensorMapBinding {
                buffer: "a_bf16".to_string(),
                box_dims: vec![64, 16],
                elem_strides: Vec::new(),
                swizzle: TensorMapSwizzle::B128,
                interleave: TensorMapInterleave::None,
                oob_fill: TensorMapOobFill::Zero,
            },
        );
        tensor_maps.insert(
            "tmap_w".to_string(),
            TensorMapBinding {
                buffer: "w_fp4".to_string(),
                box_dims: vec![32, 16],
                elem_strides: Vec::new(),
                swizzle: TensorMapSwizzle::B64,
                interleave: TensorMapInterleave::None,
                oob_fill: TensorMapOobFill::Zero,
            },
        );

        let launch = LaunchBinding {
            entry: "k_tma".to_string(),
            target_sm: "sm_120a".to_string(),
            cuda_minor_version: 0,
            block: [32, 1, 1],
            grid: ["1".to_string(), "1".to_string(), "1".to_string()],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 4096,
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: vec!["tmap_a".to_string(), "tmap_w".to_string(), "y".to_string()],
            tensor_maps,
            multi_gpu: None,
        };

        let ptx = r#"
.version 8.7
.target sm_120a
.address_size 64
.visible .entry k_tma(
    .param .align 64 .b8 tmap_a[128],
    .param .align 64 .b8 tmap_w[128],
    .param .u64 y
)
{
    ret;
}
"#;
        let cand = build_op_candidate(&CandidateBuildInput {
            op_name: "tma_copy_demo",
            module_name: "tma_mod",
            cubin_source: "tma.cubin",
            cubin_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            target_sm: "sm_120a",
            repro_cmd: "verikernel verify",
            ptx_src: ptx,
            spec: &spec,
            launch: &launch,
        })
        .expect("build_op_candidate must succeed for TMA BF16 + FP4");

        let LaunchAction::Kernel { args, .. } = &cand.patch.launches[0].action else {
            panic!("expected LaunchAction::Kernel");
        };
        assert_eq!(args.len(), 3);
        assert_eq!(
            args[0],
            KernelArg::TensorMap(TensorMapDecl {
                base: OpResource::Param(ParamIdx(0)),
                dtype: DType::BF16,
                dims: vec![DimExpr::Const(64), DimExpr::Const(64)],
                box_dims: vec![64, 16],
                strides: vec![DimExpr::Const(128)],
                swizzle: SwizzleMode::B128,
            })
        );
        // E2m1x2 storage shape [32, 64] stays in 1-byte packed-pair units (`DType::U8`,
        // `CU_TENSOR_MAP_DATA_TYPE_UINT8`), matching OpSpec, verikernel, and sim 1:1.
        assert_eq!(
            args[1],
            KernelArg::TensorMap(TensorMapDecl {
                base: OpResource::Param(ParamIdx(1)),
                dtype: DType::U8,
                dims: vec![DimExpr::Const(64), DimExpr::Const(32)],
                box_dims: vec![32, 16],
                strides: vec![DimExpr::Const(64)],
                swizzle: SwizzleMode::B64,
            })
        );
        assert_eq!(args[2], KernelArg::param(ParamIdx(2)));

        // Dynamic outer dimension (`M`) translates to `DimExpr::Param(...)` in TensorMapDecl.
        let mut dyn_spec = spec.clone();
        dyn_spec.dims.insert(
            "M".to_string(),
            DimBound {
                min: Some(16),
                max: Some(1024),
                eq: None,
                multiple_of: Some(16),
            },
        );
        if let ParamSpec::Buffer { shape, .. } = &mut dyn_spec.params[0] {
            shape[0] = "M".to_string();
        }
        dyn_spec.params.push(ParamSpec::Scalar {
            name: "n_m".to_string(),
            dtype: SpecDType::U32,
            binds_dim: Some("M".to_string()),
            positive: true,
            value_range: None,
        });
        let dyn_cand = build_op_candidate(&CandidateBuildInput {
            op_name: "tma_dyn_demo",
            module_name: "tma_dyn_mod",
            cubin_source: "tma_dyn.cubin",
            cubin_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            target_sm: "sm_120a",
            repro_cmd: "verikernel verify",
            ptx_src: ptx,
            spec: &dyn_spec,
            launch: &launch,
        })
        .expect("build_op_candidate must translate symbolic TMA dims");
        let LaunchAction::Kernel { args: dyn_args, .. } = &dyn_cand.patch.launches[0].action else {
            panic!("expected Kernel launch");
        };
        assert_eq!(
            dyn_args[0],
            KernelArg::TensorMap(TensorMapDecl {
                base: OpResource::Param(ParamIdx(0)),
                dtype: DType::BF16,
                dims: vec![DimExpr::Const(64), DimExpr::Param(ParamIdx(3))],
                box_dims: vec![64, 16],
                strides: vec![DimExpr::Const(128)],
                swizzle: SwizzleMode::B128,
            })
        );
    }

    #[test]
    fn resolve_grid_dim_expr_translates_cdiv_mul_add_and_const_div() {
        let mut dims = BTreeMap::new();
        dims.insert(
            "m".to_string(),
            DimBound {
                min: Some(1),
                max: None,
                eq: None,
                multiple_of: None,
            },
        );
        dims.insert(
            "h".to_string(),
            DimBound {
                min: Some(1),
                max: None,
                eq: None,
                multiple_of: None,
            },
        );
        dims.insert(
            "k".to_string(),
            DimBound {
                eq: Some(128),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "grid_expr_demo".to_string(),
            dims,
            params: vec![
                ParamSpec::Buffer {
                    name: "x".to_string(),
                    dtype: SpecDType::F32,
                    shape: vec!["m".to_string(), "h".to_string()],
                    access: BufferAccess::In,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
                ParamSpec::Buffer {
                    name: "y".to_string(),
                    dtype: SpecDType::F32,
                    shape: vec!["m".to_string(), "h".to_string()],
                    access: BufferAccess::Out,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
                ParamSpec::Scalar {
                    name: "n_m".to_string(),
                    dtype: SpecDType::U32,
                    binds_dim: Some("m".to_string()),
                    positive: true,
                    value_range: None,
                },
                ParamSpec::Scalar {
                    name: "n_h".to_string(),
                    dtype: SpecDType::U32,
                    binds_dim: Some("h".to_string()),
                    positive: true,
                    value_range: None,
                },
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: None,
            },
            math: vec![TensorNode::Pointwise {
                out: "y".to_string(),
                func: PointwiseOp::Scale,
                inputs: vec!["x".to_string()],
                const_f64: Some(1.0),
            }],
        };

        let mut dim_to_param = BTreeMap::new();
        dim_to_param.insert("m", ParamIdx(2));
        dim_to_param.insert("h", ParamIdx(3));

        let grid = [
            resolve_grid_dim_expr("cdiv(m, 64)", &spec, &dim_to_param)
                .expect("cdiv(m, 64) must translate"),
            resolve_grid_dim_expr("2 * h", &spec, &dim_to_param).expect("2 * h must translate"),
            resolve_grid_dim_expr("1", &spec, &dim_to_param).expect("1 must translate"),
        ];
        assert_eq!(
            grid,
            [
                DimExpr::CeilDiv(Box::new(DimExpr::Param(ParamIdx(2))), 64),
                DimExpr::Mul(
                    Box::new(DimExpr::Const(2)),
                    Box::new(DimExpr::Param(ParamIdx(3))),
                ),
                DimExpr::Const(1),
            ]
        );
        assert_eq!(
            resolve_grid_dim_expr("k / 32", &spec, &dim_to_param)
                .expect("constant DivConst must fold"),
            DimExpr::Const(4)
        );
        assert_eq!(
            resolve_grid_dim_expr("m + 2 * h", &spec, &dim_to_param)
                .expect("Add + Mul must translate"),
            DimExpr::Add(
                Box::new(DimExpr::Param(ParamIdx(2))),
                Box::new(DimExpr::Mul(
                    Box::new(DimExpr::Const(2)),
                    Box::new(DimExpr::Param(ParamIdx(3))),
                )),
            )
        );
        assert!(resolve_grid_dim_expr("0", &spec, &dim_to_param).is_err());
    }

    #[test]
    fn multigpu_peer_and_nvls_candidates_verify_in_makos_step_and_p2p_has_zero_multimem_sass() {
        use makos_opt::apply_patch;
        use makos_step::StepBuilder;
        use std::process::Command;
        use verikernel::spec::{MultiGpuBinding, ReduceKind};

        // 1. P2P AllReduce (`PeerTable` + `PeerMailbox`) -> `build_op_params` + `build_op_candidate`
        //    + `makos_step::verify` + `makos_opt::apply_patch` (0 diagnostics).
        let mut dims = BTreeMap::new();
        dims.insert(
            "W".into(),
            DimBound {
                eq: Some(8),
                ..Default::default()
            },
        );
        dims.insert(
            "N".into(),
            DimBound {
                min: Some(32),
                max: Some(4096),
                multiple_of: Some(32),
                ..Default::default()
            },
        );
        let spec = OpSpec {
            op_name: "p2p_allreduce".into(),
            dims,
            params: vec![
                ParamSpec::Buffer {
                    name: "x".into(),
                    dtype: SpecDType::F32,
                    shape: vec!["W".into(), "N".into()],
                    access: BufferAccess::In,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
                ParamSpec::Buffer {
                    name: "out".into(),
                    dtype: SpecDType::F32,
                    shape: vec!["W".into(), "N".into()],
                    access: BufferAccess::Out,
                    null_slot_protected: false,
                    elem_invariant: None,
                    value_range: None,
                    tolerance: None,
                },
                ParamSpec::Scalar {
                    name: "n".into(),
                    dtype: SpecDType::U32,
                    binds_dim: Some("N".into()),
                    positive: true,
                    value_range: None,
                },
            ],
            numerics: NumericsPolicy {
                mode: NumericsMode::ExactAlgebraic,
                min_acc_dtype: SpecDType::F32,
                require_finite: true,
                tolerance: None,
            },
            math: vec![TensorNode::Reduce {
                out: "out".into(),
                input: "x".into(),
                axis: Some(0),
                kind: ReduceKind::Sum,
                keepdims: true,
                eps: None,
            }],
        };

        let mut p2p_views = BTreeMap::new();
        p2p_views.insert(
            "p_x_peers".into(),
            SymmetricBufferView::PeerTable { buffer: "x".into() },
        );
        p2p_views.insert(
            "p_out".into(),
            SymmetricBufferView::LocalSlice {
                buffer: "out".into(),
            },
        );
        let mut p2p_sync = BTreeMap::new();
        p2p_sync.insert(
            "bar".into(),
            verikernel::spec::SyncChannelDecl {
                max_ctas: 64,
                epoch_param: "p_epoch".into(),
                kind: SyncChannelKind::PeerMailbox {
                    peer_table_param: "p_mb_peers".into(),
                    local_buf_param: "p_mb_local".into(),
                },
            },
        );
        let p2p_launch = LaunchBinding {
            entry: "k_p2p_ar".into(),
            target_sm: "sm_90a".into(),
            cuda_minor_version: 0,
            block: [32, 1, 1],
            grid: ["N / 32".into(), "1".into(), "1".into()],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: Vec::new(),
            tensor_maps: BTreeMap::new(),
            multi_gpu: Some(MultiGpuBinding {
                world_dim: "W".into(),
                rank_param: "p_rank".into(),
                buffer_views: p2p_views,
                sync_channels: p2p_sync,
            }),
        };
        let p2p_ptx = r#".version 8.7
.target sm_90a
.address_size 64
.visible .entry k_p2p_ar(
    .param .u64 p_x_peers,
    .param .u64 p_out,
    .param .u32 n,
    .param .u32 p_rank,
    .param .u64 p_epoch,
    .param .u64 p_mb_peers,
    .param .u64 p_mb_local
)
{
    .reg .b64 %rd<4>;
    .reg .f32 %f<2>;
    ld.param.u64 %rd0, [p_x_peers];
    ld.param.u64 %rd1, [p_out];
    ld.global.u64 %rd2, [%rd0];
    ld.global.f32 %f0, [%rd2];
    st.global.f32 [%rd1], %f0;
    ret;
}
"#;
        let op_params = build_op_params(&spec, &p2p_launch).expect("build_op_params p2p");
        // 3 spec params + p_rank + p_x_peers + p_epoch + p_mb_peers + p_mb_local = 8
        assert_eq!(op_params.len(), 8);
        let cand = build_op_candidate(&CandidateBuildInput {
            op_name: "p2p_allreduce",
            module_name: "p2p_mod",
            cubin_source: "p2p.cubin",
            cubin_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            target_sm: "sm_90a",
            repro_cmd: "verikernel verify",
            ptx_src: p2p_ptx,
            spec: &spec,
            launch: &p2p_launch,
        })
        .expect("build_op_candidate p2p");

        let mut sb = StepBuilder::new();
        let v_n = sb.var("N", 4096);
        let tp = sb.group("tp", 8);
        let b_x = sb.input("x", DType::F32, [DimExpr::var(v_n)]);
        sb.export_buffer(b_x);
        let b_out = sb.output("out", DType::F32, [DimExpr::var(v_n)]);
        let b_x_peers = sb.peer_table("x_peers", tp, b_x);
        let b_epoch = sb.carry("epoch", DType::U32, [64]);
        let b_mb_local = sb.carry("mb_local", DType::U32, [512]);
        sb.export_buffer(b_mb_local);
        let b_mb_peers = sb.peer_table("mb_peers", tp, b_mb_local);
        let m0 = sb.module(
            "base_mod",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "base.cubin",
            ModuleKind::Cubin,
            "sm_90a",
        );
        let ar_op = sb.op("p2p_allreduce", |op| {
            for p in &op_params {
                match p.kind {
                    ParamKind::Buffer { dtype } => {
                        op.buf(&p.name, dtype, p.access);
                    }
                    ParamKind::Dim => {
                        op.dim(&p.name);
                    }
                    ParamKind::Const { dtype } => {
                        op.scalar_const(&p.name, dtype);
                    }
                    ParamKind::State => {
                        op.state(&p.name, p.access);
                    }
                }
            }
            op.kernel_1d(
                m0,
                "k_p2p_ar",
                1u64,
                32,
                vec![
                    KernelArg::param(ParamIdx(4)),
                    KernelArg::param(ParamIdx(1)),
                    KernelArg::dim_u32(DimExpr::Param(ParamIdx(2))),
                    KernelArg::dim_u32(DimExpr::Param(ParamIdx(3))),
                    KernelArg::param(ParamIdx(5)),
                    KernelArg::param(ParamIdx(6)),
                    KernelArg::param(ParamIdx(7)),
                ],
            );
        });
        sb.step_program("step", true, |prog| {
            prog.call(ar_op, |c| {
                c.buf(b_x)
                    .buf(b_out)
                    .dim(v_n)
                    .dim(DimExpr::rank(tp))
                    .buf(b_x_peers)
                    .buf(b_epoch)
                    .buf(b_mb_peers)
                    .buf(b_mb_local)
                    .lane(0);
            });
        });
        let base_graph = sb.build();
        let verified =
            makos_step::verify(base_graph).expect("base multi-GPU StepGraph must verify");
        let _ = apply_patch(verified.graph(), "p2p_allreduce", &cand.patch)
            .expect("apply_patch with verified P2P candidate must verify with 0 diagnostics");

        // 2. NVLS Multicast candidate (`Multicast` + `MulticastCounter`) builds cleanly & verifies.
        let mut nvls_views = BTreeMap::new();
        nvls_views.insert(
            "p_x_mc".into(),
            SymmetricBufferView::Multicast { buffer: "x".into() },
        );
        nvls_views.insert(
            "p_out_mc".into(),
            SymmetricBufferView::Multicast {
                buffer: "out".into(),
            },
        );
        let mut nvls_sync = BTreeMap::new();
        nvls_sync.insert(
            "mc_bar".into(),
            verikernel::spec::SyncChannelDecl {
                max_ctas: 64,
                epoch_param: "p_epoch".into(),
                kind: SyncChannelKind::MulticastCounter {
                    mc_param: "p_mc_cnt".into(),
                    local_buf_param: "p_cnt_local".into(),
                },
            },
        );
        let nvls_launch = LaunchBinding {
            entry: "k_nvls_ar".into(),
            target_sm: "sm_90a".into(),
            cuda_minor_version: 0,
            block: [32, 1, 1],
            grid: ["N / 32".into(), "1".into(), "1".into()],
            static_smem_bytes: 0,
            dynamic_smem_bytes: 0,
            max_smem_limit: 98_304,
            cluster_ctas: 1,
            non_portable_cluster_optin: false,
            pdl: false,
            pdl_dependent: Vec::new(),
            arg_map: Vec::new(),
            tensor_maps: BTreeMap::new(),
            multi_gpu: Some(MultiGpuBinding {
                world_dim: "W".into(),
                rank_param: "p_rank".into(),
                buffer_views: nvls_views,
                sync_channels: nvls_sync,
            }),
        };
        let nvls_ptx = r#".version 8.7
.target sm_90a
.address_size 64
.visible .entry k_nvls_ar(
    .param .u64 p_x_mc,
    .param .u64 p_out_mc,
    .param .u32 n,
    .param .u32 p_rank,
    .param .u64 p_epoch,
    .param .u64 p_mc_cnt,
    .param .u64 p_cnt_local
)
{
    ret;
}
"#;
        let nvls_params = build_op_params(&spec, &nvls_launch).expect("build_op_params nvls");
        // ParamIdx(0..3) = logical unicast OpSpec params (x, out, n), ParamIdx(3) = p_rank,
        // ParamIdx(4..6) = dedicated auxiliary multicast views (p_out_mc, p_x_mc),
        // ParamIdx(6..9) = sync channel params (p_epoch, p_mc_cnt, p_cnt_local).
        assert_eq!(nvls_params.len(), 9);
        assert_eq!(nvls_params[0].name, "x");
        assert_eq!(nvls_params[1].name, "out");
        let nvls_cand = build_op_candidate(&CandidateBuildInput {
            op_name: "nvls_allreduce",
            module_name: "nvls_mod",
            cubin_source: "nvls.cubin",
            cubin_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            target_sm: "sm_90a",
            repro_cmd: "verikernel verify",
            ptx_src: nvls_ptx,
            spec: &spec,
            launch: &nvls_launch,
        })
        .expect("build_op_candidate nvls");
        let LaunchAction::Kernel { args, .. } = &nvls_cand.patch.launches[0].action else {
            panic!("expected Kernel launch");
        };
        assert_eq!(args.len(), 7);

        let mut nvls_sb = StepBuilder::new();
        let nv_n = nvls_sb.var("N", 1024);
        let nv_tp = nvls_sb.group("tp", 4);
        let nv_x = nvls_sb.input("x", DType::F32, [DimExpr::var(nv_n)]);
        nvls_sb.export_buffer(nv_x);
        let nv_out = nvls_sb.output("out", DType::F32, [DimExpr::var(nv_n)]);
        nvls_sb.export_buffer(nv_out);
        let nv_out_mc = nvls_sb.multicast_buffer("p_out_mc", nv_tp, nv_out);
        let nv_x_mc = nvls_sb.multicast_buffer("p_x_mc", nv_tp, nv_x);
        let nv_epoch = nvls_sb.carry("p_epoch", DType::U32, [64]);
        let nv_cnt_loc = nvls_sb.carry("p_cnt_local", DType::U32, [64]);
        nvls_sb.export_buffer(nv_cnt_loc);
        let nv_mc_cnt = nvls_sb.multicast_buffer("p_mc_cnt", nv_tp, nv_cnt_loc);
        let nv_m0 = nvls_sb.module(
            "base_nvls_mod",
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "base_nvls.cubin",
            ModuleKind::Cubin,
            "sm_90a",
        );
        let nv_op = nvls_sb.op("nvls_allreduce", |op| {
            for p in &nvls_params {
                match p.kind {
                    ParamKind::Buffer { dtype } => {
                        op.buf(&p.name, dtype, p.access);
                    }
                    ParamKind::Dim => {
                        op.dim(&p.name);
                    }
                    ParamKind::Const { dtype } => {
                        op.scalar_const(&p.name, dtype);
                    }
                    ParamKind::State => {
                        op.state(&p.name, p.access);
                    }
                }
            }
            op.kernel_1d(
                nv_m0,
                "k_nvls_ar",
                1u64,
                32,
                vec![
                    KernelArg::param(ParamIdx(5)),
                    KernelArg::param(ParamIdx(4)),
                    KernelArg::dim_u32(DimExpr::Param(ParamIdx(2))),
                    KernelArg::dim_u32(DimExpr::Param(ParamIdx(3))),
                    KernelArg::param(ParamIdx(6)),
                    KernelArg::param(ParamIdx(7)),
                    KernelArg::param(ParamIdx(8)),
                ],
            );
        });
        nvls_sb.step_program("step", true, |prog| {
            prog.call(nv_op, |c| {
                c.buf(nv_x)
                    .buf(nv_out)
                    .dim(nv_n)
                    .dim(DimExpr::rank(nv_tp))
                    .buf(nv_out_mc)
                    .buf(nv_x_mc)
                    .buf(nv_epoch)
                    .buf(nv_mc_cnt)
                    .buf(nv_cnt_loc)
                    .lane(0);
            });
        });
        let nvls_verified =
            makos_step::verify(nvls_sb.build()).expect("base NVLS StepGraph must verify");
        let _ = apply_patch(nvls_verified.graph(), "nvls_allreduce", &nvls_cand.patch)
            .expect("apply_patch with verified NVLS candidate must verify with 0 diagnostics");

        // 3. Assemble P2P PTX with `ptxas -arch=sm_90a` and verify `cuobjdump --dump-sass` emits
        //    zero multicast SASS opcodes (`LDGMC`/`STGMC`/`REDGMC`/`ATOMGMC`).
        let tmp = std::env::temp_dir();
        let ptx_f = tmp.join("verikernel_cli_p2p_sass.ptx");
        let cubin_f = tmp.join("verikernel_cli_p2p_sass.cubin");
        std::fs::write(&ptx_f, p2p_ptx).expect("write p2p ptx");
        let ptxas_out = Command::new("ptxas")
            .args(["-arch=sm_90a"])
            .arg(&ptx_f)
            .arg("-o")
            .arg(&cubin_f)
            .output()
            .expect("run ptxas");
        assert!(
            ptxas_out.status.success(),
            "ptxas failed: {}",
            String::from_utf8_lossy(&ptxas_out.stderr)
        );
        let sass_out = Command::new("cuobjdump")
            .args(["--dump-sass"])
            .arg(&cubin_f)
            .output()
            .expect("run cuobjdump");
        let _ = std::fs::remove_file(&ptx_f);
        let _ = std::fs::remove_file(&cubin_f);
        assert!(sass_out.status.success(), "cuobjdump failed");
        let sass = String::from_utf8_lossy(&sass_out.stdout);
        for forbidden in ["LDGMC", "STGMC", "REDGMC", "ATOMGMC"] {
            assert!(
                !sass.contains(forbidden),
                "P2P cubin must not emit forbidden multicast SASS `{forbidden}`:\n{sass}"
            );
        }
    }
}
