//! Parameter ABI binding resolution and buffer/grid shape projection.

use super::LowerError;
use crate::ptx::ast::{PtxEntry, ptx_param_width_bits};
use crate::ptx::sym::{
    VarTable, VarUniformity, expr_as_const, expr_const, expr_normalize, expr_scale, expr_var,
};
use crate::spec::{BufferAccess, DimBound, LaunchBinding, OpSpec, ParamSpec, SpecDType};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::{LinearExpr, LinearTerm, VarScope};

/// Resolved ABI binding target for a single PTX `.entry` parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResolvedParamTarget {
    /// Bound to `spec.params[spec_idx]`.
    SpecParam { spec_idx: usize },
    /// Constant zero scalar injected via `launch.arg_map` (`"zero"`).
    ZeroConst { width_bits: u32 },
    /// Host-encoded 128-byte `CUtensorMap` descriptor bound to `launch.tensor_maps[&map_name]`,
    /// backed by `spec.params[spec_idx]` (`ParamSpec::Buffer`).
    TensorMap { spec_idx: usize, map_name: String },
}

/// Single-source ABI resolution entry pairing each positional PTX `.entry` parameter with its
/// verified `OpSpec` target (used by both `lower_entry_to_core` and `verikernel-cli`'s
/// `makos` `OpCandidate` adapter).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedEntryParam {
    pub ptx_name: String,
    pub ptx_dtype: String,
    pub target: ResolvedParamTarget,
}

/// Resolves every positional `.entry` parameter in `entry.params` against `spec.params` and
/// `launch.arg_map`, enforcing ABI bit-width and scalar-type soundness.
pub fn resolve_entry_params(
    entry: &PtxEntry,
    spec: &OpSpec,
    launch: &LaunchBinding,
) -> Result<Vec<ResolvedEntryParam>, LowerError> {
    if !launch.arg_map.is_empty() && launch.arg_map.len() != entry.params.len() {
        return Err(LowerError::contract(
            1,
            format!(
                "launch.arg_map length ({}) disagrees with PTX `.entry {}` param count ({})",
                launch.arg_map.len(),
                entry.name,
                entry.params.len()
            ),
        ));
    }

    let spec_index_by_name: BTreeMap<&str, usize> = spec
        .params
        .iter()
        .enumerate()
        .map(|(idx, p)| (p.name(), idx))
        .collect();

    let mut resolved = Vec::with_capacity(entry.params.len());
    let mut seen_writable_spec_bufs: BTreeSet<usize> = BTreeSet::new();
    for (idx, ptx_param) in entry.params.iter().enumerate() {
        let mapped_name = launch
            .arg_map
            .get(idx)
            .map(String::as_str)
            .unwrap_or(ptx_param.name.as_str());

        if let Some(tmap_binding) = launch.tensor_maps.get(mapped_name) {
            let is_by_value_tmap = ptx_param.dtype == "b8"
                && ptx_param.array_len == Some(128)
                && ptx_param.align.unwrap_or(0) >= 64;
            if !is_by_value_tmap {
                return Err(LowerError::contract(
                    1,
                    format!(
                        "PTX parameter `{}` bound to tensor map `{mapped_name}` must be `.param .align 64 .b8 [128]`, got align={:?} .{}[{:?}]",
                        ptx_param.name, ptx_param.align, ptx_param.dtype, ptx_param.array_len
                    ),
                ));
            }
            let Some(&spec_idx) = spec_index_by_name.get(tmap_binding.buffer.as_str()) else {
                return Err(LowerError::contract(
                    1,
                    format!(
                        "tensor map `{mapped_name}` references unknown OpSpec buffer `{}`",
                        tmap_binding.buffer
                    ),
                ));
            };
            let ParamSpec::Buffer { name, access, .. } = &spec.params[spec_idx] else {
                return Err(LowerError::contract(
                    1,
                    format!(
                        "tensor map `{mapped_name}` references non-buffer OpSpec parameter `{}`",
                        tmap_binding.buffer
                    ),
                ));
            };
            if matches!(access, BufferAccess::Out | BufferAccess::InOut)
                && !seen_writable_spec_bufs.insert(spec_idx)
            {
                return Err(LowerError::contract(
                    1,
                    format!(
                        "PTX tensor map parameter `{}` aliases writable OpSpec buffer `{name}` already bound to another parameter",
                        ptx_param.name
                    ),
                ));
            }
            resolved.push(ResolvedEntryParam {
                ptx_name: ptx_param.name.clone(),
                ptx_dtype: ptx_param.dtype.clone(),
                target: ResolvedParamTarget::TensorMap {
                    spec_idx,
                    map_name: mapped_name.to_string(),
                },
            });
            continue;
        }

        if ptx_param.array_len.is_some() {
            return Err(LowerError::contract(
                1,
                format!(
                    "PTX parameter `{}` uses unsupported `.param` array syntax (declare it in `launch.tensor_maps` for 128B TMA descriptors)",
                    ptx_param.name
                ),
            ));
        }

        if mapped_name == "zero" {
            let width_bits = match ptx_param.dtype.as_str() {
                "u32" | "s32" | "b32" => 32,
                "u64" | "s64" | "b64" => 64,
                other => {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "PTX parameter `{}` mapped to `zero` has unsupported dtype `.{other}` (expected 32/64-bit integer)",
                            ptx_param.name
                        ),
                    ));
                }
            };
            resolved.push(ResolvedEntryParam {
                ptx_name: ptx_param.name.clone(),
                ptx_dtype: ptx_param.dtype.clone(),
                target: ResolvedParamTarget::ZeroConst { width_bits },
            });
            continue;
        }

        let Some(&spec_idx) = spec_index_by_name.get(mapped_name) else {
            return Err(LowerError::contract(
                1,
                format!(
                    "PTX parameter `{}` (mapped to `{mapped_name}`) is not declared in OpSpec.params",
                    ptx_param.name
                ),
            ));
        };

        match &spec.params[spec_idx] {
            ParamSpec::Buffer { name, access, .. } => {
                if !matches!(ptx_param.dtype.as_str(), "u64" | "b64") {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "PTX parameter `{}` bound to buffer `{name}` must have 64-bit pointer type `.u64`/`.b64`, got `.{}`",
                            ptx_param.name, ptx_param.dtype
                        ),
                    ));
                }
                if matches!(access, BufferAccess::Out | BufferAccess::InOut)
                    && !seen_writable_spec_bufs.insert(spec_idx)
                {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "PTX parameter `{}` aliases writable OpSpec buffer `{name}` already bound to another parameter",
                            ptx_param.name
                        ),
                    ));
                }
            }
            ParamSpec::Scalar { name, dtype, .. } => {
                if matches!(dtype, SpecDType::E2m1x2) {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "scalar parameter `{name}` cannot use sub-byte packed dtype `e2m1x2`"
                        ),
                    ));
                }
                let expected_bits = dtype.elem_bytes().saturating_mul(8);
                let actual_bits = ptx_param_width_bits(&ptx_param.dtype);
                if actual_bits != Some(expected_bits) {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "PTX parameter `{}` bound to scalar `{name}` ({dtype:?}, {expected_bits}-bit) has incompatible type `.{}`",
                            ptx_param.name, ptx_param.dtype
                        ),
                    ));
                }
            }
        }

        resolved.push(ResolvedEntryParam {
            ptx_name: ptx_param.name.clone(),
            ptx_dtype: ptx_param.dtype.clone(),
            target: ResolvedParamTarget::SpecParam { spec_idx },
        });
    }

    Ok(resolved)
}

pub(super) fn parse_grid_upper(expr: &str, dims: &BTreeMap<String, DimBound>) -> Option<i64> {
    if let Ok(v) = expr.trim().parse::<i64>() {
        return Some((v - 1).max(0));
    }
    if let Some(b) = dims.get(expr.trim()) {
        return b.eq.or(b.max).map(|v| (v as i64 - 1).max(0));
    }
    None
}

pub(super) fn resolve_dim_token(
    tok: &str,
    dim_exprs: &BTreeMap<String, LinearExpr>,
    var_table: &mut VarTable,
) -> LinearExpr {
    let t = tok.trim();
    if let Ok(c) = t.parse::<i64>() {
        return expr_const(c);
    }
    if let Some(e) = dim_exprs.get(t) {
        return e.duplicate();
    }
    let id = var_table.intern(
        t.to_string(),
        VarUniformity::Grid,
        Some(1),
        None,
        None,
        false,
    );
    expr_var(id, VarScope::CtaUniform)
}

pub(super) fn resolve_buffer_2d_shape(
    shape: &[String],
    dim_exprs: &BTreeMap<String, LinearExpr>,
    var_table: &mut VarTable,
) -> Result<(LinearExpr, LinearExpr, Option<i64>), LowerError> {
    if shape.is_empty() {
        return Err(LowerError::contract(1, "buffer shape cannot be empty"));
    }
    if shape.len() == 1 {
        let cols = resolve_dim_token(&shape[0], dim_exprs, var_table);
        return Ok((expr_const(1), cols, None));
    }
    let cols = resolve_dim_token(
        shape.last().map(String::as_str).unwrap_or("1"),
        dim_exprs,
        var_table,
    );
    let mut const_prod: i64 = 1;
    let mut sym_leading: Vec<LinearExpr> = Vec::new();
    for tok in &shape[..shape.len() - 1] {
        let e = resolve_dim_token(tok, dim_exprs, var_table);
        if let Some(c) = expr_as_const(&e) {
            const_prod = const_prod.saturating_mul(c);
        } else {
            sym_leading.push(e);
        }
    }
    let rows = match sym_leading.len() {
        0 => expr_const(const_prod),
        1 => expr_scale(&sym_leading[0], const_prod),
        _ => {
            let id = var_table.fresh("dim_rows_prod", VarUniformity::Grid, Some(1), None, None);
            expr_var(id, VarScope::CtaUniform)
        }
    };
    // For 3D+ buffers (`shape.len() > 2`), compute constant inner stride `prod(shape[1..])`
    // to cleanly extract the true outermost `slot` index for `null_slot_protected` buffers.
    let outer_stride = if shape.len() > 2 {
        let mut inner: Option<i64> = Some(1);
        for tok in &shape[1..] {
            let e = resolve_dim_token(tok, dim_exprs, var_table);
            inner = match (inner, expr_as_const(&e)) {
                (Some(a), Some(b)) => a.checked_mul(b),
                _ => None,
            };
        }
        inner
    } else {
        None
    };
    Ok((rows, cols, outer_stride))
}

pub(super) fn split_by_constant_stride(
    elem_off: &LinearExpr,
    stride: i64,
) -> (LinearExpr, LinearExpr) {
    let mut row_terms = Vec::new();
    let mut col_terms = Vec::new();
    for t in &elem_off.terms {
        if t.coeff % stride == 0 {
            row_terms.push(LinearTerm {
                coeff: t.coeff / stride,
                var_id: t.var_id,
                scope: t.scope,
            });
        } else {
            col_terms.push(*t);
        }
    }
    let row_const = elem_off.constant.div_euclid(stride);
    let col_const = elem_off.constant.rem_euclid(stride);
    (
        expr_normalize(&row_terms, row_const),
        expr_normalize(&col_terms, col_const),
    )
}
