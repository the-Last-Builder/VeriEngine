//! Parameter ABI binding resolution and buffer/grid shape projection.

use super::LowerError;
use crate::ptx::ast::{PtxEntry, ptx_param_width_bits};
use crate::ptx::sym::{
    NdStride, VarTable, VarUniformity, expr_add, expr_as_const, expr_const, expr_normalize,
    expr_scale, expr_var,
};
use crate::spec::{
    BufferAccess, DimBound, LaunchBinding, OpSpec, ParamSpec, ShapeDimExpr, SpecDType,
    SymmetricBufferView, SyncChannelKind,
};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::{LinearExpr, LinearTerm, VarScope};

/// Role of an auxiliary multi-GPU `.sys` synchronization channel parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncParamRole {
    /// Per-CTA persistent monotonic step-epoch array (`u32[max_ctas]`).
    Epoch,
    /// `u64[W]` peer mailbox pointer table (`BufferKind::Peer`).
    MailboxPeerTable,
    /// Local persistent mailbox array (`u32[max_ctas * W]`).
    MailboxLocalBuf,
    /// Hopper `sm_90a` NVSwitch multicast counter pointer (`u32[max_ctas]`).
    MulticastCounter,
    /// Local unicast view of the multicast counter (`u32[max_ctas]`).
    MulticastLocalBuf,
}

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
    /// Multi-GPU SPMD device rank scalar (`0 <= rank < W`).
    MultiGpuRank,
    /// Multi-GPU symmetric buffer view (`LocalSlice`, `PeerTable`, or `Multicast`) backed by
    /// `spec.params[spec_idx]`.
    MultiGpuView {
        spec_idx: usize,
        view: SymmetricBufferView,
    },
    /// Multi-GPU persistent `.sys` sync channel or step-epoch parameter.
    MultiGpuSyncParam {
        channel_name: String,
        channel_id: u32,
        role: SyncParamRole,
    },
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

    let mut sync_param_map: BTreeMap<&str, (String, u32, SyncParamRole)> = BTreeMap::new();
    if let Some(mg) = &launch.multi_gpu {
        if mg.sync_channels.len() > 1 {
            return Err(LowerError::contract(
                1,
                format!(
                    "multi_gpu.sync_channels supports at most 1 sync channel per kernel, got {}",
                    mg.sync_channels.len()
                ),
            ));
        }
        for (ch_id, (ch_name, ch_decl)) in (0_u32..).zip(mg.sync_channels.iter()) {
            sync_param_map.insert(
                ch_decl.epoch_param.as_str(),
                (ch_name.clone(), ch_id, SyncParamRole::Epoch),
            );
            match &ch_decl.kind {
                SyncChannelKind::PeerMailbox {
                    peer_table_param,
                    local_buf_param,
                } => {
                    sync_param_map.insert(
                        peer_table_param.as_str(),
                        (ch_name.clone(), ch_id, SyncParamRole::MailboxPeerTable),
                    );
                    sync_param_map.insert(
                        local_buf_param.as_str(),
                        (ch_name.clone(), ch_id, SyncParamRole::MailboxLocalBuf),
                    );
                }
                SyncChannelKind::MulticastCounter {
                    mc_param,
                    local_buf_param,
                } => {
                    sync_param_map.insert(
                        mc_param.as_str(),
                        (ch_name.clone(), ch_id, SyncParamRole::MulticastCounter),
                    );
                    sync_param_map.insert(
                        local_buf_param.as_str(),
                        (ch_name.clone(), ch_id, SyncParamRole::MulticastLocalBuf),
                    );
                }
            }
        }
    }

    let mut resolved = Vec::with_capacity(entry.params.len());
    let mut seen_writable_spec_bufs: BTreeSet<(usize, u8)> = BTreeSet::new();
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
                && !seen_writable_spec_bufs.insert((spec_idx, 0))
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

        if let Some(mg) = &launch.multi_gpu {
            if mapped_name == mg.rank_param {
                if !matches!(ptx_param.dtype.as_str(), "u32" | "s32" | "b32") {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "PTX rank parameter `{}` must have 32-bit integer type, got `.{}`",
                            ptx_param.name, ptx_param.dtype
                        ),
                    ));
                }
                resolved.push(ResolvedEntryParam {
                    ptx_name: ptx_param.name.clone(),
                    ptx_dtype: ptx_param.dtype.clone(),
                    target: ResolvedParamTarget::MultiGpuRank,
                });
                continue;
            }
            if let Some(view) = mg.buffer_views.get(mapped_name) {
                if !matches!(ptx_param.dtype.as_str(), "u64" | "b64") {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "PTX multi-GPU buffer view parameter `{}` must have 64-bit pointer type `.u64`/`.b64`, got `.{}`",
                            ptx_param.name, ptx_param.dtype
                        ),
                    ));
                }
                let bname = view.buffer_name();
                let Some(&spec_idx) = spec_index_by_name.get(bname) else {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "multi_gpu.buffer_views[`{mapped_name}`] references unknown OpSpec buffer `{bname}`"
                        ),
                    ));
                };
                let ParamSpec::Buffer { name, access, .. } = &spec.params[spec_idx] else {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "multi_gpu.buffer_views[`{mapped_name}`] references non-buffer OpSpec parameter `{bname}`"
                        ),
                    ));
                };
                let view_tag = match view {
                    SymmetricBufferView::LocalSlice { .. } => 0,
                    SymmetricBufferView::PeerTable { .. } => 1,
                    SymmetricBufferView::Multicast { .. } => 2,
                };
                if matches!(access, BufferAccess::Out | BufferAccess::InOut)
                    && !seen_writable_spec_bufs.insert((spec_idx, view_tag))
                {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "PTX parameter `{}` aliases writable OpSpec buffer `{name}` with identical view kind",
                            ptx_param.name
                        ),
                    ));
                }
                resolved.push(ResolvedEntryParam {
                    ptx_name: ptx_param.name.clone(),
                    ptx_dtype: ptx_param.dtype.clone(),
                    target: ResolvedParamTarget::MultiGpuView {
                        spec_idx,
                        view: view.clone(),
                    },
                });
                continue;
            }
            if let Some((channel_name, channel_id, role)) = sync_param_map.get(mapped_name) {
                if !matches!(ptx_param.dtype.as_str(), "u64" | "b64") {
                    return Err(LowerError::contract(
                        1,
                        format!(
                            "PTX sync channel parameter `{}` must have 64-bit pointer type `.u64`/`.b64`, got `.{}`",
                            ptx_param.name, ptx_param.dtype
                        ),
                    ));
                }
                resolved.push(ResolvedEntryParam {
                    ptx_name: ptx_param.name.clone(),
                    ptx_dtype: ptx_param.dtype.clone(),
                    target: ResolvedParamTarget::MultiGpuSyncParam {
                        channel_name: channel_name.clone(),
                        channel_id: *channel_id,
                        role: *role,
                    },
                });
                continue;
            }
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
                    && !seen_writable_spec_bufs.insert((spec_idx, 0))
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

pub(super) fn resolve_shape_dim_expr(
    expr: &ShapeDimExpr,
    dim_exprs: &BTreeMap<String, LinearExpr>,
    var_table: &mut VarTable,
) -> LinearExpr {
    match expr {
        ShapeDimExpr::Const(c) => expr_const(*c as i64),
        ShapeDimExpr::Sym(s) => {
            if let Some(e) = dim_exprs.get(s) {
                e.duplicate()
            } else {
                let id =
                    var_table.intern(s.clone(), VarUniformity::Grid, Some(1), None, None, false);
                expr_var(id, VarScope::WorldUniform)
            }
        }
        ShapeDimExpr::DivConst { sym, divisor } => {
            let base =
                resolve_shape_dim_expr(&ShapeDimExpr::Sym(sym.clone()), dim_exprs, var_table);
            let d = (*divisor).max(1) as i64;
            if let Some((q, _)) = var_table.div_mod_const(&base, d) {
                q
            } else {
                let id = var_table.fresh("dim_div", VarUniformity::Grid, Some(0), None, None);
                expr_var(id, VarScope::WorldUniform)
            }
        }
        ShapeDimExpr::CeilDiv(inner, divisor) => {
            let base = resolve_shape_dim_expr(inner, dim_exprs, var_table);
            let d = (*divisor).max(1) as i64;
            if let Some(q) = var_table.ceil_div_const(&base, d) {
                q
            } else {
                let id = var_table.fresh("dim_cdiv", VarUniformity::Grid, Some(1), None, None);
                expr_var(id, VarScope::WorldUniform)
            }
        }
        ShapeDimExpr::Mul(lhs, rhs) => {
            let le = resolve_shape_dim_expr(lhs, dim_exprs, var_table);
            let re = resolve_shape_dim_expr(rhs, dim_exprs, var_table);
            if let Some(c) = expr_as_const(&le) {
                expr_scale(&re, c)
            } else if let Some(c) = expr_as_const(&re) {
                expr_scale(&le, c)
            } else {
                let min_v = match (var_table.expr_min_val(&le), var_table.expr_min_val(&re)) {
                    (Some(a), Some(b)) => a.checked_mul(b),
                    _ => Some(1),
                };
                let max_v = match (var_table.expr_max_val(&le), var_table.expr_max_val(&re)) {
                    (Some(a), Some(b)) => a.checked_mul(b),
                    _ => None,
                };
                let id = var_table.fresh("dim_mul", VarUniformity::Grid, min_v, max_v, None);
                expr_var(id, VarScope::WorldUniform)
            }
        }
        ShapeDimExpr::Add(terms) => {
            let mut acc = expr_const(0);
            for t in terms {
                let te = resolve_shape_dim_expr(t, dim_exprs, var_table);
                acc = expr_add(&acc, &te);
            }
            acc
        }
    }
}

pub(super) fn resolve_dim_token(
    tok: &str,
    dim_exprs: &BTreeMap<String, LinearExpr>,
    var_table: &mut VarTable,
) -> LinearExpr {
    let t = tok.trim();
    if let Ok(parsed) = ShapeDimExpr::parse(t) {
        return resolve_shape_dim_expr(&parsed, dim_exprs, var_table);
    }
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
    expr_var(id, VarScope::WorldUniform)
}

pub(super) fn parse_grid_dim_expr(
    expr: &str,
    dim_exprs: &BTreeMap<String, LinearExpr>,
    var_table: &mut VarTable,
    dims: &BTreeMap<String, DimBound>,
) -> (Option<LinearExpr>, Option<i64>) {
    let trimmed = expr.trim();
    if let Ok(parsed) = ShapeDimExpr::parse(trimmed) {
        let lin = resolve_shape_dim_expr(&parsed, dim_exprs, var_table);
        let upper = var_table
            .expr_max_val(&lin)
            .map(|v| (v - 1).max(0))
            .or_else(|| {
                let (_, hi) = parsed.value_bounds(dims);
                hi.and_then(|v| i64::try_from(v.saturating_sub(1)).ok())
            });
        return (Some(lin), upper);
    }
    if let Some(b) = dims.get(trimmed) {
        let upper = b.eq.or(b.max).map(|v| (v as i64 - 1).max(0));
        return (dim_exprs.get(trimmed).map(LinearExpr::duplicate), upper);
    }
    (None, None)
}

pub(super) type ResolvedBufferShape = (
    LinearExpr,
    LinearExpr,
    Option<i64>,
    Vec<LinearExpr>,
    Vec<Option<NdStride>>,
);

pub(super) fn resolve_buffer_shape(
    shape: &[String],
    dim_exprs: &BTreeMap<String, LinearExpr>,
    var_table: &mut VarTable,
) -> Result<ResolvedBufferShape, LowerError> {
    if shape.is_empty() {
        return Err(LowerError::contract(1, "buffer shape cannot be empty"));
    }
    let nd_dims: Vec<LinearExpr> = shape
        .iter()
        .map(|tok| resolve_dim_token(tok, dim_exprs, var_table))
        .collect();
    let nd_strides: Vec<Option<NdStride>> = nd_dims
        .iter()
        .map(|e| {
            if let Some(c) = expr_as_const(e) {
                Some(NdStride::Const(c))
            } else if e.terms.len() == 1 && e.terms[0].coeff == 1 && e.constant == 0 {
                Some(NdStride::Var(e.terms[0].var_id))
            } else {
                None
            }
        })
        .collect();
    if nd_dims.len() == 1 {
        let cols = nd_dims[0].duplicate();
        return Ok((expr_const(1), cols, None, nd_dims, nd_strides));
    }
    let cols = nd_dims
        .last()
        .map(LinearExpr::duplicate)
        .unwrap_or_else(|| expr_const(1));
    let mut const_prod: i64 = 1;
    let mut sym_leading: Vec<LinearExpr> = Vec::new();
    for e in &nd_dims[..nd_dims.len() - 1] {
        if let Some(c) = expr_as_const(e) {
            const_prod = const_prod.saturating_mul(c);
        } else {
            sym_leading.push(e.duplicate());
        }
    }
    let rows = match sym_leading.len() {
        0 => expr_const(const_prod),
        1 => expr_scale(&sym_leading[0], const_prod),
        _ => {
            let id = var_table.fresh("dim_rows_prod", VarUniformity::Grid, Some(1), None, None);
            expr_var(id, VarScope::WorldUniform)
        }
    };
    // For 3D+ buffers (`shape.len() > 2`), compute constant inner stride `prod(shape[1..])`
    // to cleanly extract the true outermost `slot` index for `null_slot_protected` buffers.
    let outer_stride = if nd_dims.len() > 2 {
        let mut inner: Option<i64> = Some(1);
        for e in &nd_dims[1..] {
            inner = match (inner, expr_as_const(e)) {
                (Some(a), Some(b)) => a.checked_mul(b),
                _ => None,
            };
        }
        inner
    } else {
        None
    };
    Ok((rows, cols, outer_stride, nd_dims, nd_strides))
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
