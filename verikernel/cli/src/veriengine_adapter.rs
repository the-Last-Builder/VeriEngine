//! Translate the emitted PTX entry ABI and checked launch into a single VeriEngine candidate.

use std::collections::BTreeMap;
use veriengine_opt::{OpCandidate, OpPatch, PatchProvenance};
use veriengine_step::{
    DType, DimExpr, KernelArg, LaunchAction, LaunchSpec, ModuleDecl, ModuleId, ModuleKind,
    OpResource, ParamIdx, SwizzleMode, TensorMapDecl, is_valid_sha256, is_valid_target_sm,
};
use verikernel_spec_io::{
    LaunchBinding, OpSpec, ParamSpec, ShapeDimExpr, SpecDType, TensorMapInterleave,
    TensorMapOobFill, TensorMapSwizzle,
};
use verikernel_synth::ptx::parse_ptx;

/// Verified inputs needed to emit a content-addressed `veriengine_opt::OpCandidate`.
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

/// Builds a self-contained `veriengine_opt::OpCandidate` from verified `(PTX, OpSpec, LaunchBinding)`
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

fn kernel_action(
    ptx_src: &str,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<LaunchAction, String> {
    let module = parse_ptx(ptx_src)
        .map_err(|errs| format!("failed to parse emitted PTX for OpCandidate: {errs:?}"))?;
    let entry = module
        .entry(&launch.entry)
        .ok_or_else(|| format!("PTX module missing declared entry `{}`", launch.entry))?;
    let dim_to_param = dim_params(spec)?;
    let grid = [
        resolve_grid_dim_expr(&launch.grid[0], spec, &dim_to_param)?,
        resolve_grid_dim_expr(&launch.grid[1], spec, &dim_to_param)?,
        resolve_grid_dim_expr(&launch.grid[2], spec, &dim_to_param)?,
    ];

    // The certified launch binds by position when arg_map is present, otherwise by PTX name.
    let mut args = Vec::with_capacity(entry.params.len());
    for (pos, param) in entry.params.iter().enumerate() {
        let name = launch.arg_map.get(pos).unwrap_or(&param.name);
        let map = launch.tensor_maps.get(name);
        let binding = map.map_or(name, |m| &m.buffer);
        let (idx, spec_param) = spec
            .params
            .iter()
            .enumerate()
            .find(|(_, p)| p.name() == binding)
            .ok_or_else(|| format!("unknown argument binding `{binding}`"))?;
        let index = ParamIdx(
            u16::try_from(idx).map_err(|_| format!("parameter index {idx} overflows u16"))?,
        );
        args.push(match (map, spec_param) {
            (Some(_), _) => KernelArg::TensorMap(build_tensor_map_decl(
                idx,
                name,
                spec,
                launch,
                &dim_to_param,
            )?),
            (None, ParamSpec::Buffer { .. }) => KernelArg::param(index),
            (
                None,
                ParamSpec::Scalar {
                    dtype: SpecDType::U32,
                    binds_dim: Some(_),
                    ..
                },
            ) => KernelArg::dim_u32(DimExpr::Param(index)),
            _ => return Err(format!("unsupported argument binding `{binding}`")),
        });
    }

    Ok(LaunchAction::Kernel {
        module: ModuleId(0),
        entry: launch.entry.clone(),
        grid,
        block: launch.block,
        shared_mem: DimExpr::Const(u64::from(launch.dynamic_smem_bytes)),
        cluster: None,
        pdl: false,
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

fn map_spec_dtype_to_veriengine(dtype: SpecDType) -> DType {
    match dtype {
        SpecDType::U8 => DType::U8,
        SpecDType::U16 => DType::U16,
        SpecDType::U32 => DType::U32,
        SpecDType::I32 => DType::I32,
        SpecDType::U64 => DType::U64,
        SpecDType::F16 => DType::F16,
        SpecDType::Bf16 => DType::BF16,
        SpecDType::F32 => DType::F32,
        // `veriengine-step::DType` encodes 8-bit element width for TMA/binding byte transfer.
        SpecDType::E4m3 | SpecDType::Ue4m3 => DType::FP8E4M3,
        SpecDType::E5m2 => DType::FP8E5M2,
        SpecDType::E2m1x2 => DType::FP4E2M1,
        SpecDType::Ue8m0 => DType::FP8E8M0,
    }
}

/// Maps an `OpSpec` `SpecDType` to the `veriengine` `TensorMapDecl` element type.
/// `E2m1x2` is encoded as 1-byte packed pairs (`DType::U8`, `CU_TENSOR_MAP_DATA_TYPE_UINT8`) so
/// `dims[0]`, `box_dims[0]`, and PTX TMA `coords[0]` stay 100% consistent in packed-pair units
/// across `OpSpec`, `verikernel`, `sim`, and `cuTensorMapEncodeTiled`.
fn map_tmap_dtype_to_veriengine(dt: SpecDType) -> DType {
    match dt {
        SpecDType::E2m1x2 => DType::U8,
        other => map_spec_dtype_to_veriengine(other),
    }
}

fn map_swizzle_to_veriengine(swizzle: TensorMapSwizzle) -> SwizzleMode {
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
            "tensor map `{map_name}` uses unsupported interleave `{:?}` for VeriEngine TensorMapDecl",
            tmap.interleave
        ));
    }
    if tmap.oob_fill != TensorMapOobFill::Zero {
        return Err(format!(
            "tensor map `{map_name}` uses unsupported oob_fill `{:?}` for VeriEngine TensorMapDecl",
            tmap.oob_fill
        ));
    }
    if tmap.effective_elem_strides().iter().any(|&s| s != 1) {
        return Err(format!(
            "tensor map `{map_name}` uses non-unit elem_strides {:?} unsupported by VeriEngine TensorMapDecl",
            tmap.elem_strides
        ));
    }
    let geom = tmap.validate_tile_geometry(map_name, shape.len(), spec_dtype.elem_bytes())?;
    let dtype = map_tmap_dtype_to_veriengine(*spec_dtype);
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
        swizzle: map_swizzle_to_veriengine(tmap.swizzle),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use verikernel_spec_io::{
        BufferAccess, DimBound, MathOp, NumericsMode, NumericsPolicy, PointwiseOp,
        TensorMapBinding, TensorMapInterleave, TensorMapOobFill,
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
            math: vec![MathOp::Pointwise {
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
            math: vec![MathOp::Pointwise {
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
}
