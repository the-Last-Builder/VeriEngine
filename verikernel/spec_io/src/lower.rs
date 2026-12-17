//! Translate operator and launch contracts into the exact core model.

use crate::{
    BufferAccess, ErrorTolerance, LaunchBinding, MathOp, NumericsMode, OpSpec, ParamSpec,
    PointwiseOp, ShapeDimExpr, SpecDType, TensorMapOobFill, ToleranceScale, ValueRange,
    f64_to_dy_exact, f64_to_dy_round_down, f64_to_dy_round_neg_inf, f64_to_dy_round_up,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_spec_model::{
    CoreBufferSpec, CoreDimBound, CoreLaunch, CoreOpKind, CoreOpSpec, CoreParamDecl, CoreParamKind,
    CoreSharedDecl, CoreTensorMapDecl, CoreTolerance, CoreValueRange, DType, DimExpr,
    SharedElemKind,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaunchParam {
    pub name: String,
    pub kind: LaunchParamKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum LaunchParamKind {
    U64,
    U32,
    TensorMap,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaunchShared {
    pub name: String,
    pub align: u32,
    pub elem_kind: LaunchSharedKind,
    pub elem_bytes: u32,
    pub count: u32,
    pub is_extern: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum LaunchSharedKind {
    B8,
    B64,
    F32,
    U32,
}

/// Zero-based ids: dimensions in sorted name order, all other objects in declaration order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoweringTables {
    pub dim_ids: BTreeMap<String, u32>,
    pub buf_ids: BTreeMap<String, u32>,
    pub map_ids: BTreeMap<String, u32>,
    pub region_ids: BTreeMap<String, u32>,
}

fn declare(ids: &mut BTreeMap<String, u32>, name: &str) -> Result<u32, String> {
    let id = u32::try_from(ids.len()).map_err(|_| "too many declarations")?;
    if name.is_empty() || ids.insert(name.to_owned(), id).is_some() {
        return Err(format!("empty or duplicate declaration `{name}`"));
    }
    Ok(id)
}

impl LoweringTables {
    fn dim_id(&self, name: &str) -> Result<u32, String> {
        self.dim_ids
            .get(name)
            .copied()
            .ok_or_else(|| format!("unknown dimension `{name}`"))
    }

    fn dim_expr(&self, raw: &str, spec: &OpSpec) -> Result<DimExpr, String> {
        let expr = ShapeDimExpr::parse(raw)?;
        expr.validate(&spec.dims, false)?;
        match expr {
            ShapeDimExpr::Const(val) => Ok(DimExpr::Const { val }),
            ShapeDimExpr::Sym(sym) => Ok(DimExpr::Dim {
                dim_id: self.dim_id(&sym)?,
            }),
            ShapeDimExpr::DivConst { sym, divisor } => Ok(DimExpr::DivConst {
                dim_id: self.dim_id(&sym)?,
                divisor,
            }),
            ShapeDimExpr::CeilDiv(inner, divisor) => {
                let ShapeDimExpr::Sym(sym) = *inner else {
                    return Err(format!("expected cdiv of a named dimension, got `{raw}`"));
                };
                Ok(DimExpr::CdivConst {
                    dim_id: self.dim_id(&sym)?,
                    divisor,
                })
            }
            _ => Err(format!("unsupported dimension expression `{raw}`")),
        }
    }

    fn buf_id(&self, name: &str) -> Result<u32, String> {
        self.buf_ids
            .get(name)
            .copied()
            .ok_or_else(|| format!("unknown buffer `{name}`"))
    }
}

fn lower_dtype(dtype: SpecDType) -> Result<DType, String> {
    match dtype {
        SpecDType::F16 => Ok(DType::F16),
        SpecDType::Bf16 => Ok(DType::BF16),
        SpecDType::F32 => Ok(DType::F32),
        _ => Err(format!("unsupported storage type `{dtype:?}`")),
    }
}

fn lower_range(range: ValueRange) -> Result<CoreValueRange, String> {
    Ok(CoreValueRange {
        lo: f64_to_dy_round_neg_inf(range.min)
            .ok_or_else(|| format!("expected finite value_range.min, got {}", range.min))?,
        hi: f64_to_dy_round_up(range.max)
            .ok_or_else(|| format!("expected finite value_range.max, got {}", range.max))?,
    })
}

fn lower_tolerance(tol: ErrorTolerance) -> Result<CoreTolerance, String> {
    Ok(CoreTolerance {
        abs_tol: f64_to_dy_round_down(tol.abs_tol)
            .ok_or_else(|| format!("expected finite nonnegative abs_tol, got {}", tol.abs_tol))?,
        rel_tol: f64_to_dy_round_down(tol.rel_tol)
            .ok_or_else(|| format!("expected finite nonnegative rel_tol, got {}", tol.rel_tol))?,
        scale_by_magnitude: tol.scale == ToleranceScale::Magnitude,
    })
}

/// Lower an algebraic operator, rounding tolerances inward and input ranges outward.
/// Bounds use the shortest round-trip decimals of the parsed floats. `OpSpec` does not
/// retain the original JSON digits, so this is not a proof of refinement for arbitrary bytes.
pub fn lower_op_spec_to_core(spec: &OpSpec) -> Result<(CoreOpSpec, LoweringTables), String> {
    spec.validate().map_err(|e| e.to_string())?;
    if spec
        .math
        .iter()
        .any(|op| matches!(op, MathOp::ChunkedWy { .. }))
    {
        return Err("lowering chunked_wy to the core operator model is unsupported".into());
    }
    if spec.numerics.mode != NumericsMode::ExactAlgebraic {
        return Err("the core algebraic contract cannot represent bitwise equivalence".into());
    }
    let mut tables = LoweringTables::default();
    let mut dims = Vec::new();
    for (name, bound) in &spec.dims {
        let (min, max) = bound
            .admissible_bounds()
            .ok_or_else(|| format!("dimension `{name}` has no admissible values"))?;
        dims.push(CoreDimBound {
            dim_id: declare(&mut tables.dim_ids, name)?,
            min,
            max,
            multiple_of: bound.multiple_of.unwrap_or(1),
        });
    }
    let mut buffers = Vec::new();
    let mut output = None;
    for param in &spec.params {
        match param {
            ParamSpec::Buffer {
                name,
                dtype,
                shape,
                access: access @ (BufferAccess::In | BufferAccess::Out),
                null_slot_protected: false,
                elem_invariant: None,
                value_range,
                ..
            } => {
                let writable = *access == BufferAccess::Out;
                if writable && output.replace(name.as_str()).is_some() {
                    return Err("expected exactly one writable output buffer".into());
                }
                buffers.push(CoreBufferSpec {
                    buf_id: declare(&mut tables.buf_ids, name)?,
                    dtype: lower_dtype(*dtype)?,
                    dims: shape
                        .iter()
                        .map(|d| tables.dim_expr(d, spec))
                        .collect::<Result<_, _>>()?,
                    writable,
                    value_range: value_range.map(lower_range).transpose()?,
                    tolerance: spec
                        .effective_tolerance(name)
                        .map(lower_tolerance)
                        .transpose()?,
                });
            }
            ParamSpec::Scalar {
                name,
                dtype: SpecDType::U32,
                binds_dim: Some(dim),
                positive,
                value_range: None,
            } => {
                let id = tables.dim_id(dim)?;
                let bound = &dims[id as usize];
                if (*positive && bound.min == 0) || bound.max > u64::from(u32::MAX) {
                    return Err(format!(
                        "dimension `{dim}` does not imply the u32 scalar contract for `{name}`"
                    ));
                }
            }
            _ => {
                return Err(format!(
                    "unsupported parameter contract for `{}`",
                    param.name()
                ));
            }
        }
    }
    let output = output.ok_or("expected a writable output buffer")?;
    let op = lower_math(&spec.math, output, &tables, &buffers)?;
    let core = CoreOpSpec {
        op,
        dims,
        buffers,
        min_acc_dtype: lower_dtype(spec.numerics.min_acc_dtype)?,
        require_finite: spec.numerics.require_finite,
    };
    Ok((core, tables))
}

fn named_dims<const N: usize>(buf: &CoreBufferSpec) -> Result<[u32; N], String> {
    if buf.dims.len() != N {
        return Err(format!(
            "expected rank {N} for buffer {}, got {}",
            buf.buf_id,
            buf.dims.len()
        ));
    }
    let mut ids = [0; N];
    for (id, expr) in ids.iter_mut().zip(&buf.dims) {
        let DimExpr::Dim { dim_id } = expr else {
            return Err(format!("expected a named dimension, got {expr:?}"));
        };
        *id = *dim_id;
    }
    Ok(ids)
}

fn lower_math(
    math: &[MathOp],
    output: &str,
    tables: &LoweringTables,
    buffers: &[CoreBufferSpec],
) -> Result<CoreOpKind, String> {
    let buffer = |name: &str| -> Result<&CoreBufferSpec, String> {
        Ok(&buffers[tables.buf_id(name)? as usize])
    };
    let result = buffer(output)?;
    let out_buf = result.buf_id;
    let (nodes, expected, out_cast) = match math {
        [
            nodes @ ..,
            MathOp::Pointwise {
                out,
                func: PointwiseOp::CastBf16,
                inputs,
                const_f64: None,
            },
        ] if out == output => {
            let [source] = inputs.as_slice() else {
                return Err("expected one cast input".into());
            };
            (nodes, source.as_str(), Some(DType::BF16))
        }
        _ => (math, output, None),
    };
    match nodes {
        [
            MathOp::Contract {
                out,
                lhs,
                rhs,
                transpose_rhs,
                lhs_index: None,
                rhs_index: None,
            },
        ] if out == expected => {
            let lhs = buffer(lhs)?;
            let rhs = buffer(rhs)?;
            let [m_dim, k_dim] = named_dims(lhs)?;
            let [outer, inner] = named_dims(rhs)?;
            let (n_dim, rhs_k) = if *transpose_rhs {
                (outer, inner)
            } else {
                (inner, outer)
            };
            if rhs_k != k_dim || named_dims(result)? != [m_dim, n_dim] {
                return Err("contraction requires matching M, N, K dimensions".into());
            }
            Ok(CoreOpKind::Contract {
                lhs_buf: lhs.buf_id,
                rhs_buf: rhs.buf_id,
                out_buf,
                m_dim,
                n_dim,
                k_dim,
                transpose_rhs: *transpose_rhs,
                out_cast,
            })
        }
        [
            MathOp::Attention {
                out,
                q,
                k,
                v,
                scale,
                causal,
                swa_window: None,
                varlen_cu_seqlens: None,
                out_lse: None,
                page_table: None,
                kv_lens: None,
                score_softcap: None,
                score_bias: None,
                sinks: None,
            },
        ] if out == expected => {
            let q = buffer(q)?;
            let k = buffer(k)?;
            let v = buffer(v)?;
            let [batch_dim, h_q_dim, seq_dim, head_dim] = named_dims(q)?;
            let gqa_group = attention_group(q, k, v, result)?;
            Ok(CoreOpKind::CausalGqaAttention {
                q_buf: q.buf_id,
                k_buf: k.buf_id,
                v_buf: v.buf_id,
                out_buf,
                batch_dim,
                h_q_dim,
                gqa_group,
                seq_dim,
                head_dim,
                scale: f64_to_dy_exact(*scale)
                    .ok_or_else(|| format!("expected finite scale, got {scale}"))?,
                causal: *causal,
                out_cast,
            })
        }
        _ => {
            let (a, b, scale) = elementwise_inputs(nodes, expected)?;
            let a = buffer(a)?;
            let b = b.map(buffer).transpose()?;
            let [len_dim] = named_dims(a)?;
            if result.dims != a.dims || b.is_some_and(|b| b.dims != a.dims) {
                return Err("elementwise input and output dimensions must be identical".into());
            }
            Ok(CoreOpKind::ElementwiseScaleAdd {
                in_a_buf: a.buf_id,
                in_b_buf: b.map(|b| b.buf_id),
                out_buf,
                len_dim,
                scale: f64_to_dy_exact(scale)
                    .ok_or_else(|| format!("expected finite scale, got {scale}"))?,
                out_cast,
            })
        }
    }
}

fn attention_group(
    q: &CoreBufferSpec,
    k: &CoreBufferSpec,
    v: &CoreBufferSpec,
    result: &CoreBufferSpec,
) -> Result<u32, String> {
    let ([batch, q_heads, seq, depth], [k_batch, k_heads, k_seq, k_depth]) =
        (q.dims.as_slice(), k.dims.as_slice())
    else {
        return Err("attention requires rank-four queries and keys".into());
    };
    if k.dims != v.dims || q.dims != result.dims || (batch, seq, depth) != (k_batch, k_seq, k_depth)
    {
        return Err("attention requires matching batch, sequence and head dimensions".into());
    }
    match (*q_heads, *k_heads) {
        (
            DimExpr::Dim { dim_id },
            DimExpr::DivConst {
                dim_id: source,
                divisor,
            },
        ) if source == dim_id => u32::try_from(divisor)
            .map_err(|_| format!("attention group size {divisor} exceeds u32")),
        (q, k) if q == k => Ok(1),
        _ => Err(
            "expected the key head dimension to be query heads divided by the group size".into(),
        ),
    }
}

fn elementwise_inputs<'a>(
    nodes: &'a [MathOp],
    expected: &str,
) -> Result<(&'a str, Option<&'a str>, f64), String> {
    let (base, expected, scale) = match nodes {
        [
            base @ ..,
            MathOp::Pointwise {
                out,
                func: PointwiseOp::Scale,
                inputs,
                const_f64,
            },
        ] if out == expected => {
            let [source] = inputs.as_slice() else {
                return Err("expected one scale input".into());
            };
            let scale = const_f64.unwrap_or(1.0);
            if base.is_empty() {
                return Ok((source, None, scale));
            }
            (base, source.as_str(), scale)
        }
        _ => (nodes, expected, 1.0),
    };
    if let [
        MathOp::Pointwise {
            out,
            func: PointwiseOp::Add,
            inputs,
            const_f64: None,
        },
    ] = base
        && out == expected
        && let [a, b] = inputs.as_slice()
    {
        return Ok((a, Some(b), scale));
    }
    Err("unsupported operator DAG: expected a contraction, attention, or 1D scale/add".into())
}

fn lower_params(
    spec: &OpSpec,
    launch: &LaunchBinding,
    declarations: &[LaunchParam],
    tables: &mut LoweringTables,
) -> Result<(Vec<CoreParamDecl>, Vec<CoreTensorMapDecl>), String> {
    if !launch.arg_map.is_empty() && launch.arg_map.len() != declarations.len() {
        return Err(format!(
            "expected {} launch.arg_map entries for entry parameters, got {}",
            declarations.len(),
            launch.arg_map.len()
        ));
    }
    let by_name: BTreeMap<_, _> = spec.params.iter().map(|p| (p.name(), p)).collect();
    let mut params = Vec::new();
    let mut maps = Vec::new();
    let mut symbols = BTreeSet::new();
    let mut targets = BTreeSet::new();
    for (idx, param) in declarations.iter().enumerate() {
        if param.name.is_empty() || !symbols.insert(&param.name) {
            return Err(format!("empty or duplicate PTX parameter `{}`", param.name));
        }
        let name = launch.arg_map.get(idx).unwrap_or(&param.name);
        if name.is_empty() || name == "zero" || !targets.insert(name) {
            return Err(format!("invalid or duplicate launch argument `{name}`"));
        }
        let kind = match (
            param.kind,
            by_name.get(name.as_str()),
            launch.tensor_maps.get(name),
        ) {
            (LaunchParamKind::U64, Some(ParamSpec::Buffer { .. }), None) => CoreParamKind::Ptr {
                buf_id: tables.buf_id(name)?,
            },
            (
                LaunchParamKind::U32,
                Some(ParamSpec::Scalar {
                    binds_dim: Some(dim),
                    ..
                }),
                None,
            ) => CoreParamKind::ScalarDim {
                dim_id: tables.dim_id(dim)?,
            },
            (LaunchParamKind::TensorMap, None, Some(map)) => {
                let Some(ParamSpec::Buffer { shape, dtype, .. }) = by_name.get(map.buffer.as_str())
                else {
                    return Err(format!(
                        "tensor map `{name}` references unknown buffer `{}`",
                        map.buffer
                    ));
                };
                let geometry = map.validate_tile_geometry(name, shape.len(), dtype.elem_bytes())?;
                let map_id = declare(&mut tables.map_ids, name)?;
                maps.push(CoreTensorMapDecl {
                    map_id,
                    buf_id: tables.buf_id(&map.buffer)?,
                    box_dims: geometry.box_dims,
                    elem_strides: geometry.elem_strides,
                    swizzle: map.swizzle.to_core_swizzle(),
                    oob_zero: map.oob_fill == TensorMapOobFill::Zero,
                });
                CoreParamKind::TensorMap { map_id }
            }
            _ => {
                return Err(format!(
                    "argument `{name}` does not uniquely bind a {:?} parameter",
                    param.kind
                ));
            }
        };
        params.push(CoreParamDecl {
            param_id: u32::try_from(idx).map_err(|_| "too many kernel parameters")?,
            name: param.name.as_bytes().to_vec(),
            kind,
        });
    }
    if let Some(name) = launch
        .tensor_maps
        .keys()
        .find(|n| !tables.map_ids.contains_key(*n))
    {
        return Err(format!(
            "tensor map `{name}` is missing from the entry parameters"
        ));
    }
    Ok((params, maps))
}

fn lower_shared(
    shared: &[LaunchShared],
    launch: &LaunchBinding,
    tables: &mut LoweringTables,
) -> Result<Vec<CoreSharedDecl>, String> {
    let mut regions = Vec::new();
    let mut static_bytes = 0_u32;
    let mut extern_align = None;
    for decl in shared {
        let name = &decl.name;
        let (elem_kind, elem_bytes) = match decl.elem_kind {
            LaunchSharedKind::B8 => (SharedElemKind::B8, 1),
            LaunchSharedKind::B64 => (SharedElemKind::B64, 8),
            LaunchSharedKind::F32 => (SharedElemKind::F32, 4),
            LaunchSharedKind::U32 => (SharedElemKind::U32, 4),
        };
        if decl.elem_bytes != elem_bytes {
            return Err(format!(
                "shared `{name}`: expected {elem_bytes} bytes per element, got {}",
                decl.elem_bytes
            ));
        }
        if !decl.align.is_power_of_two() || decl.align < elem_bytes {
            return Err(format!(
                "shared `{name}`: invalid alignment {} for {elem_bytes}-byte elements",
                decl.align
            ));
        }
        if decl.is_extern {
            if extern_align.is_some() || decl.count != 0 || decl.elem_kind != LaunchSharedKind::B8 {
                return Err(format!(
                    "shared `{name}`: expected one unsized external byte array"
                ));
            }
            extern_align = Some(decl.align);
        } else {
            if decl.count == 0 {
                return Err(format!(
                    "shared `{name}`: expected a positive static element count"
                ));
            }
            static_bytes = static_bytes
                .checked_next_multiple_of(decl.align)
                .and_then(|offset| offset.checked_add(decl.count.checked_mul(elem_bytes)?))
                .ok_or_else(|| format!("shared `{name}`: static layout exceeds u32"))?;
        }
        regions.push(CoreSharedDecl {
            region_id: declare(&mut tables.region_ids, name)?,
            name: name.as_bytes().to_vec(),
            align_bytes: decl.align,
            elem_bytes,
            count: decl.count,
            is_extern: decl.is_extern,
            elem_kind,
        });
    }
    if static_bytes != launch.static_smem_bytes {
        return Err(format!(
            "expected {} static shared bytes, declarations use {static_bytes}",
            launch.static_smem_bytes
        ));
    }
    if extern_align.is_some() != (launch.dynamic_smem_bytes != 0) {
        return Err(format!(
            "external shared declaration disagrees with {} dynamic shared bytes",
            launch.dynamic_smem_bytes
        ));
    }
    let total = static_bytes
        .checked_next_multiple_of(extern_align.unwrap_or(1))
        .and_then(|offset| offset.checked_add(launch.dynamic_smem_bytes))
        .ok_or("aligned shared footprint exceeds u32")?;
    if total > launch.max_smem_limit {
        return Err(format!(
            "shared footprint {total} exceeds launch limit {}",
            launch.max_smem_limit
        ));
    }
    Ok(regions)
}

/// Lower the operator and bind an entry's ordered parameter and shared-memory declarations.
/// The entry name and target must already agree with the launch binding.
pub fn lower_launch_to_core(
    spec: &OpSpec,
    launch: &LaunchBinding,
    params: &[LaunchParam],
    shared: &[LaunchShared],
    maxnreg: Option<u32>,
) -> Result<(CoreOpSpec, CoreLaunch, LoweringTables), String> {
    let target_arch = launch
        .parsed_target_arch()
        .ok_or_else(|| format!("unsupported target `{}`", launch.target_sm))?;
    if launch.cuda_minor_version != 0 {
        return Err(format!(
            "unsupported launch CUDA minor version {}",
            launch.cuda_minor_version
        ));
    }
    if launch.cluster_ctas != 1
        || launch.non_portable_cluster_optin
        || launch.pdl
        || !launch.pdl_dependent.is_empty()
        || launch.multi_gpu.is_some()
    {
        return Err("cluster, PDL and multi-GPU launch bindings are unsupported".into());
    }
    let (core_spec, mut tables) = lower_op_spec_to_core(spec)?;
    let (params, tensor_maps) = lower_params(spec, launch, params, &mut tables)?;
    let shared_regions = lower_shared(shared, launch, &mut tables)?;
    let [x, y, z] = &launch.grid;
    let core_launch = CoreLaunch {
        entry_name: launch.entry.as_bytes().to_vec(),
        target_arch,
        block: launch.block,
        grid: [
            tables.dim_expr(x, spec)?,
            tables.dim_expr(y, spec)?,
            tables.dim_expr(z, spec)?,
        ],
        static_smem_bytes: launch.static_smem_bytes,
        dynamic_smem_bytes: launch.dynamic_smem_bytes,
        max_smem_limit: launch.max_smem_limit,
        maxnreg,
        params,
        tensor_maps,
        shared_regions,
    };
    Ok((core_spec, core_launch, tables))
}
