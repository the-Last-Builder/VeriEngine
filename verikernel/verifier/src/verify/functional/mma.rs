//! Coordinate-exact Hopper (`sm_90a` `wgmma.mma_async`) and Blackwell (`sm_120`/`sm_120a`
//! `mma.sync.aligned` + `ldmatrix`) symbolic lifting onto pure [`TensorExpr`] and [`IdxExpr`]
//! for BF16, FP16, FP8 (`e4m3`/`e5m2`), NVFP4 (`ue4m3`), and MXFP8 (`ue8m0`).

use super::expr::{
    ExprReduceKind, IdxExpr, IdxGuard, ScalarConst, TensorExpr, expr_add, expr_mul, idx_atomic_var,
    swizzle_row_matches_div, tma_swizzle_row_matches,
};
use crate::ptx::VarTable;
use crate::ptx::ast::{MmaDescriptor, Operand, PtxInst, WgmmaDescriptor};
use crate::ptx::lower::{CpAsyncSiteMeta, SharedSiteMeta, WgmmaSiteMeta};
use crate::spec::{BlockQuantFormat, OpSpec, ParamSpec, SpecDType};
use std::collections::BTreeMap;
use verikernel_core::ir::{CmpOp, MmaKind, SwizzleKind, WgmmaInputKind};

/// Unified 2D shared-memory tile staged by `cp.async` or `st.shared` for `ldmatrix` consumption.
///
/// Supports both:
/// - Single-warp 16x16 half-tile staging (`lane < 16` / `lane >= 16`, `half_tile_dst_offset.is_some()`), and
/// - General multi-warp cooperative `BM x BK` / `BN x BK` row-major staging (`smem_row_stride_bytes > 0`)
///   with symbolic `(row_origin, col_origin, smem_base)` and optional 4-operand `cp.async` zero-fill bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SmemTile2D {
    pub(super) buf: String,
    pub(super) leading_coords: Vec<IdxExpr>,
    pub(super) row_origin: IdxExpr,
    pub(super) col_origin: IdxExpr,
    pub(super) smem_base: IdxExpr,
    pub(super) smem_row_stride_bytes: i64,
    pub(super) elem_bytes: u32,
    pub(super) swizzle: SwizzleKind,
    pub(super) swizzle_row_bytes: Option<u32>,
    /// Verified divisor `D` such that `swizzle_row ≡ floor((off - smem_base) / D) (mod 1 << B)`
    /// for 2D stride tiles (`Some(128)` for `Swizzle<B, 4, 3>`, `Some(stride)` for `Swizzle<B, 4, B>`).
    pub(super) swizzle_div_bytes: Option<i64>,
    /// Normalized writer `swizzle_row` for legacy single-warp 16x16 half-tile staging.
    pub(super) half_tile_swizzle_row: Option<IdxExpr>,
    /// Optional row upper bound `row < ub` from 4-operand `cp.async` zero-fill predication.
    pub(super) row_bound_lt: Option<IdxExpr>,
    /// Optional col upper bound `col < ub` from 4-operand `cp.async` zero-fill predication.
    pub(super) col_bound_lt: Option<IdxExpr>,
    /// Present only for single-warp 16x16 half-tile staging (`lane < 16` / `lane >= 16`).
    pub(super) half_tile_dst_offset: Option<IdxExpr>,
    /// Bit 0 = `lane < 16`, Bit 1 = `lane >= 16`; `0b11` = complete tile.
    pub(super) half_tile_mask: u8,
    pub(super) synced: bool,
}

impl SmemTile2D {
    pub(super) fn is_complete(&self) -> bool {
        self.half_tile_dst_offset.is_none() || self.half_tile_mask == 0b11
    }
}

/// Verified 8x8 matrix fragment register returned by `ldmatrix.sync.aligned.m8n8.{x2,x4}{.trans}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LdmatrixFrag8x8 {
    pub(super) buf: String,
    pub(super) leading_coords: Vec<IdxExpr>,
    pub(super) row_base: IdxExpr,
    pub(super) col_base: IdxExpr,
    pub(super) transposed: bool,
    pub(super) row_bound_lt: Option<IdxExpr>,
    pub(super) col_bound_lt: Option<IdxExpr>,
}

/// Shared-memory source view accepted by `eval_ldmatrix`.
pub(super) enum LdmatrixSource<'a> {
    SmemTile2D(&'a SmemTile2D),
    TmaTile {
        buf: &'a str,
        coords: &'a [IdxExpr],
        box_dims: &'a [u32],
        elem_bytes: u32,
        smem_base: &'a IdxExpr,
        swizzle: SwizzleKind,
        synced: bool,
    },
}

/// Register view supplied by `lift.rs` into `eval_mma`.
#[derive(Clone, Debug)]
pub(super) struct MmaOperandView {
    pub(super) expr: TensorExpr,
    pub(super) width_bytes: Option<u32>,
    pub(super) ldmatrix_frag: Option<LdmatrixFrag8x8>,
}

pub(super) fn spec_buf_dtype(name: &str, spec: &OpSpec) -> Option<SpecDType> {
    spec.params.iter().find_map(|p| match p {
        ParamSpec::Buffer {
            name: bn, dtype, ..
        } if bn == name => Some(*dtype),
        _ => None,
    })
}

/// Returns `Some(true)` if `cmp` is exact `laneid < 16`, `Some(false)` if exact `laneid >= 16`.
fn is_lane_lt_16_cmp(cmp: &IdxGuard, vars: &VarTable) -> Option<bool> {
    let lane_norm = idx_atomic_var(vars, "laneid")?;
    let lhs_n = cmp.lhs.normalize_atomic(vars);
    let rhs_n = cmp.rhs.normalize_atomic(vars);
    if lhs_n == lane_norm && rhs_n.as_const() == Some(16) {
        return match cmp.op {
            CmpOp::Lt => Some(true),
            CmpOp::Ge => Some(false),
            _ => None,
        };
    }
    if rhs_n == lane_norm && lhs_n.as_const() == Some(16) {
        return match cmp.op {
            CmpOp::Gt => Some(true),
            CmpOp::Le => Some(false),
            _ => None,
        };
    }
    None
}

fn extract_coord_upper_bound(
    guards: &[IdxGuard],
    coord_norm: &IdxExpr,
    vars: &VarTable,
) -> Option<IdxExpr> {
    for g in guards {
        let lhs = g.lhs.normalize_atomic(vars);
        let rhs = g.rhs.normalize_atomic(vars);
        match g.op {
            CmpOp::Lt if lhs == *coord_norm && rhs.is_cta_uniform(vars) => return Some(rhs),
            CmpOp::Le if lhs == *coord_norm && rhs.is_cta_uniform(vars) => {
                return Some(rhs.add(&IdxExpr::constant(1)));
            }
            CmpOp::Gt if rhs == *coord_norm && lhs.is_cta_uniform(vars) => return Some(lhs),
            CmpOp::Ge if rhs == *coord_norm && lhs.is_cta_uniform(vars) => {
                return Some(lhs.add(&IdxExpr::constant(1)));
            }
            _ => {}
        }
    }
    None
}

/// Attempts to lift a `cp.async` instruction into either a single-warp 16x16 half-tile or a general
/// multi-warp cooperative 2D `SmemTile2D`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_lift_cp_async_tile(
    cp: &CpAsyncSiteMeta,
    off_idx: &IdxExpr,
    dst_sw_row: Option<&IdxExpr>,
    src_row_idx: &IdxExpr,
    src_col_idx: &IdxExpr,
    src_guards: &[IdxGuard],
    known_cmps: &[IdxGuard],
    vars: &VarTable,
    spec: &OpSpec,
) -> Option<SmemTile2D> {
    let elem_bytes = spec_buf_dtype(&cp.src_buf_name, spec)
        .map(SpecDType::elem_bytes)
        .unwrap_or(2);
    let sw = cp
        .dst_swizzle
        .map(|(k, _)| k)
        .unwrap_or(SwizzleKind::Linear);
    let sw_rb = cp.dst_swizzle.map(|(_, rb)| rb);
    let src_row_n = src_row_idx.normalize_atomic(vars);
    let src_col_n = src_col_idx.normalize_atomic(vars);
    let off_n = off_idx.normalize_atomic(vars);

    let row_bound_lt = extract_coord_upper_bound(src_guards, &src_row_n, vars);
    let col_bound_lt = extract_coord_upper_bound(src_guards, &src_col_n, vars);

    let half_sw_row = dst_sw_row.map(|r| r.normalize_atomic(vars));
    // 1. Legacy single-warp 16x16 half-tile (`laneid < 16` / `laneid >= 16`).
    if cp.dst_width_bytes == 16
        && cp.width_elems == 8
        && let Some(lane_norm) = idx_atomic_var(vars, "laneid")
        && let Some(half) = known_cmps.iter().find_map(|c| is_lane_lt_16_cmp(c, vars))
    {
        if sw != SwizzleKind::Linear && half_sw_row.is_none() {
            return None;
        }
        if half {
            let m_base = src_row_n.sub(&lane_norm);
            if m_base.is_cta_uniform(vars) && src_col_n.is_cta_uniform(vars) {
                return Some(SmemTile2D {
                    buf: cp.src_buf_name.clone(),
                    leading_coords: Vec::new(),
                    row_origin: m_base,
                    col_origin: src_col_n,
                    smem_base: IdxExpr::zero(),
                    smem_row_stride_bytes: 0,
                    elem_bytes,
                    swizzle: sw,
                    swizzle_row_bytes: sw_rb,
                    swizzle_div_bytes: None,
                    half_tile_swizzle_row: half_sw_row,
                    row_bound_lt,
                    col_bound_lt,
                    half_tile_dst_offset: Some(off_idx.clone()),
                    half_tile_mask: 0b01,
                    synced: false,
                });
            }
        } else {
            let m_base = src_row_n.sub(&lane_norm).add(&IdxExpr::constant(16));
            let k_base = src_col_n.sub(&IdxExpr::constant(8));
            if m_base.is_cta_uniform(vars) && k_base.is_cta_uniform(vars) {
                return Some(SmemTile2D {
                    buf: cp.src_buf_name.clone(),
                    leading_coords: Vec::new(),
                    row_origin: m_base,
                    col_origin: k_base,
                    smem_base: IdxExpr::zero(),
                    smem_row_stride_bytes: 0,
                    elem_bytes,
                    swizzle: sw,
                    swizzle_row_bytes: sw_rb,
                    swizzle_div_bytes: None,
                    half_tile_swizzle_row: half_sw_row,
                    row_bound_lt,
                    col_bound_lt,
                    half_tile_dst_offset: Some(off_idx.clone()),
                    half_tile_mask: 0b10,
                    synced: false,
                });
            }
        }
    }

    // 2. General multi-warp cooperative 2D row-major tile:
    //    `d_off == dr * smem_row_stride_bytes + dc * elem_bytes`.
    let (row_origin, dr) = src_row_n.split_cta_and_thread(vars);
    let (col_origin, dc) = src_col_n.split_cta_and_thread(vars);
    let (smem_base, d_off) = off_n.split_cta_and_thread(vars);
    if dr.terms.is_empty() {
        return None;
    }
    let rem = d_off.sub(&dc.scale(i64::from(elem_bytes)));
    let (first_atom, &dr_c) = dr.terms.iter().next()?;
    let &rem_c = rem.terms.get(first_atom)?;
    if dr_c == 0 || rem_c % dr_c != 0 {
        return None;
    }
    let stride = rem_c / dr_c;
    if stride <= 0 || rem != dr.scale(stride) {
        return None;
    }
    let swizzle_div_bytes = if sw == SwizzleKind::Linear {
        None
    } else if swizzle_row_matches_div(sw, &d_off, 128, dst_sw_row, vars) {
        Some(128)
    } else if swizzle_row_matches_div(sw, &d_off, stride, dst_sw_row, vars) {
        Some(stride)
    } else {
        return None;
    };
    Some(SmemTile2D {
        buf: cp.src_buf_name.clone(),
        leading_coords: Vec::new(),
        row_origin,
        col_origin,
        smem_base,
        smem_row_stride_bytes: stride,
        elem_bytes,
        swizzle: sw,
        swizzle_row_bytes: sw_rb,
        swizzle_div_bytes,
        half_tile_swizzle_row: None,
        row_bound_lt,
        col_bound_lt,
        half_tile_dst_offset: None,
        half_tile_mask: 0b11,
        synced: false,
    })
}

/// Attempts to lift a `st.shared.v4` instruction whose lanes hold `Ite(lane < 16, lo, hi)` loads
/// into a single-warp 16x16 `SmemTile2D`.
pub(super) fn try_lift_st_shared_v4_tile(
    items: &[Operand],
    sm: &SharedSiteMeta,
    off_idx: &IdxExpr,
    sw_row: Option<&IdxExpr>,
    vars: &VarTable,
    spec: &OpSpec,
    eval_op: impl Fn(&Operand) -> MmaOperandView,
) -> Option<SmemTile2D> {
    if sm.width_bytes != 16 || items.len() != 4 {
        return None;
    }
    let lane_norm = idx_atomic_var(vars, "laneid")?;
    let mut tile_key: Option<(String, IdxExpr, IdxExpr)> = None;
    for (k, it) in items.iter().enumerate() {
        let view = eval_op(it);
        let TensorExpr::Ite {
            cond,
            then_val,
            else_val,
        } = view.expr
        else {
            return None;
        };
        if cond.len() != 1 {
            return None;
        }
        let is_lo_true = is_lane_lt_16_cmp(&cond[0], vars)?;
        let (lo_e, hi_e) = if is_lo_true {
            (then_val.as_ref(), else_val.as_ref())
        } else {
            (else_val.as_ref(), then_val.as_ref())
        };
        let (
            TensorExpr::Load {
                buf: b_lo,
                coords: c_lo,
            },
            TensorExpr::Load {
                buf: b_hi,
                coords: c_hi,
            },
        ) = (lo_e, hi_e)
        else {
            return None;
        };
        if b_lo != b_hi || c_lo.len() != 2 || c_hi.len() != 2 {
            return None;
        }
        let m_lo = c_lo[0].normalize_atomic(vars).sub(&lane_norm);
        let m_hi = c_hi[0]
            .normalize_atomic(vars)
            .sub(&lane_norm)
            .add(&IdxExpr::constant(16));
        if m_lo != m_hi || !m_lo.is_cta_uniform(vars) {
            return None;
        }
        let k_lo = c_lo[1].normalize_atomic(vars);
        let k_hi = c_hi[1].normalize_atomic(vars);
        let k_base = k_lo.sub(&IdxExpr::constant(2 * (k as i64)));
        let expected_hi = k_base.add(&IdxExpr::constant(8 + 2 * (k as i64)));
        if !k_base.is_cta_uniform(vars) || k_hi != expected_hi {
            return None;
        }
        if let Some((ref eb, ref em, ref ek)) = tile_key {
            if eb != b_lo || em != &m_lo || ek != &k_base {
                return None;
            }
        } else {
            tile_key = Some((b_lo.clone(), m_lo, k_base));
        }
    }
    let (buf, m_base, k_base) = tile_key?;
    let elem_bytes = spec_buf_dtype(&buf, spec)
        .map(SpecDType::elem_bytes)
        .unwrap_or(2);
    let sw = sm.swizzle.map(|(k, _, _)| k).unwrap_or(SwizzleKind::Linear);
    let sw_rb = sm.swizzle.map(|(_, _, rb)| rb);
    let half_sw_row = sw_row.map(|r| r.normalize_atomic(vars));
    if sw != SwizzleKind::Linear && half_sw_row.is_none() {
        return None;
    }
    Some(SmemTile2D {
        buf,
        leading_coords: Vec::new(),
        row_origin: m_base,
        col_origin: k_base,
        smem_base: IdxExpr::zero(),
        smem_row_stride_bytes: 0,
        elem_bytes,
        swizzle: sw,
        swizzle_row_bytes: sw_rb,
        swizzle_div_bytes: None,
        half_tile_swizzle_row: half_sw_row,
        row_bound_lt: None,
        col_bound_lt: None,
        half_tile_dst_offset: Some(off_idx.clone()),
        half_tile_mask: 0b11,
        synced: false,
    })
}

/// Evaluates `ldmatrix.sync.aligned.m8n8.{x2,x4}{.trans}.shared.b16` against a verified synced
/// `SmemTile2D` or `TmaTile`, returning one [`LdmatrixFrag8x8`] per destination register.
pub(super) fn eval_ldmatrix(
    inst: &PtxInst,
    source: LdmatrixSource<'_>,
    sm: &SharedSiteMeta,
    read_off: &IdxExpr,
    read_sw: SwizzleKind,
    read_sw_row: Option<&IdxExpr>,
    vars: &VarTable,
) -> Option<Vec<LdmatrixFrag8x8>> {
    let is_x4 = inst.has_modifier("x4");
    let is_x2 = inst.has_modifier("x2");
    let is_trans = inst.has_modifier("trans");
    if !is_x4 && !is_x2 {
        return None;
    }

    match source {
        LdmatrixSource::SmemTile2D(tile) => {
            if !tile.synced
                || !tile.is_complete()
                || !matches!(tile.elem_bytes, 1 | 2)
                || (is_trans && tile.elem_bytes != 2)
            {
                return None;
            }
            // Legacy single-warp 16x16 half-tile mode.
            if let Some(ref leg_off) = tile.half_tile_dst_offset {
                let read_sw_rb = sm.swizzle.map(|(_, _, rb)| rb);
                let sw_row_ok = read_sw == SwizzleKind::Linear
                    || read_sw_row.map(|r| r.normalize_atomic(vars)) == tile.half_tile_swizzle_row;
                if is_x4
                    && !is_trans
                    && tile.elem_bytes == 2
                    && *read_off == *leg_off
                    && read_sw == tile.swizzle
                    && read_sw_rb == tile.swizzle_row_bytes
                    && sw_row_ok
                {
                    let mk = |dr: i64, dc: i64| LdmatrixFrag8x8 {
                        buf: tile.buf.clone(),
                        leading_coords: tile.leading_coords.clone(),
                        row_base: tile.row_origin.add(&IdxExpr::constant(dr)),
                        col_base: tile.col_origin.add(&IdxExpr::constant(dc)),
                        transposed: false,
                        row_bound_lt: tile.row_bound_lt.clone(),
                        col_bound_lt: tile.col_bound_lt.clone(),
                    };
                    return Some(vec![mk(0, 0), mk(8, 0), mk(0, 8), mk(8, 8)]);
                }
                return None;
            }
            if read_sw != tile.swizzle || tile.smem_row_stride_bytes <= 0 {
                return None;
            }
            if read_sw != SwizzleKind::Linear
                && !tile.swizzle_div_bytes.is_some_and(|div| {
                    swizzle_row_matches_div(
                        read_sw,
                        &read_off.sub(&tile.smem_base),
                        div,
                        read_sw_row,
                        vars,
                    )
                })
            {
                return None;
            }
            eval_ldmatrix_2d_stride(
                &tile.buf,
                &tile.leading_coords,
                &tile.row_origin,
                &tile.col_origin,
                &tile.smem_base,
                tile.smem_row_stride_bytes,
                tile.elem_bytes,
                &tile.row_bound_lt,
                &tile.col_bound_lt,
                read_off,
                is_x4,
                is_trans,
                vars,
            )
        }
        LdmatrixSource::TmaTile {
            buf,
            coords,
            box_dims,
            elem_bytes,
            smem_base,
            swizzle,
            synced,
        } => {
            if !synced
                || read_sw != swizzle
                || !tma_swizzle_row_matches(swizzle, read_off, smem_base, read_sw_row, vars)
                || !matches!(elem_bytes, 1 | 2)
                || (is_trans && elem_bytes != 2)
                || coords.len() < 2
                || box_dims.len() != coords.len()
                || !box_dims[2..].iter().all(|&d| d == 1)
            {
                return None;
            }
            let box_c = i64::from(box_dims[0]);
            let box_r = i64::from(box_dims[1]);
            let row_bytes = box_c.checked_mul(i64::from(elem_bytes))?;
            if row_bytes < 16 || box_r < 8 {
                return None;
            }
            let k0 = coords[0].normalize_atomic(vars);
            let m0 = coords[1].normalize_atomic(vars);
            let leading_coords: Vec<IdxExpr> = coords[2..]
                .iter()
                .rev()
                .map(|c| c.normalize_atomic(vars))
                .collect();
            if !m0.is_cta_uniform(vars)
                || !k0.is_cta_uniform(vars)
                || !leading_coords.iter().all(|c| c.is_cta_uniform(vars))
            {
                return None;
            }
            if let Some(frags) = eval_ldmatrix_2d_stride(
                buf,
                &leading_coords,
                &m0,
                &k0,
                smem_base,
                row_bytes,
                elem_bytes,
                &None,
                &None,
                read_off,
                is_x4,
                is_trans,
                vars,
            ) {
                return Some(frags);
            }
            // Fallback packed 16B-per-lane half-tile layout (`laneid * 16`, e.g. `box_dims = [8, 32]` or `[16, 16]`).
            if is_x4
                && !is_trans
                && elem_bytes == 2
                && box_c * box_r == 256
                && let Some(lane_norm) = idx_atomic_var(vars, "laneid")
            {
                let rel_bytes = read_off
                    .normalize_atomic(vars)
                    .sub(&smem_base.normalize_atomic(vars));
                if rel_bytes.sub(&lane_norm.scale(16)).as_const() == Some(0) {
                    let mk = |dr: i64, dc: i64| LdmatrixFrag8x8 {
                        buf: buf.to_string(),
                        leading_coords: leading_coords.clone(),
                        row_base: m0.add(&IdxExpr::constant(dr)),
                        col_base: k0.add(&IdxExpr::constant(dc)),
                        transposed: false,
                        row_bound_lt: None,
                        col_bound_lt: None,
                    };
                    return Some(vec![mk(0, 0), mk(8, 0), mk(0, 8), mk(8, 8)]);
                }
            }
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_ldmatrix_2d_stride(
    buf: &str,
    leading_coords: &[IdxExpr],
    row_origin: &IdxExpr,
    col_origin: &IdxExpr,
    smem_base: &IdxExpr,
    stride: i64,
    elem_bytes: u32,
    row_bound_lt: &Option<IdxExpr>,
    col_bound_lt: &Option<IdxExpr>,
    read_off: &IdxExpr,
    is_x4: bool,
    is_trans: bool,
    vars: &VarTable,
) -> Option<Vec<LdmatrixFrag8x8>> {
    let eb = i64::from(elem_bytes);
    let dc_step = 16 / eb;
    let b4 = idx_atomic_var(vars, "lane_bit4")?;
    let b3 = idx_atomic_var(vars, "lane_bit3")?;
    let b2 = idx_atomic_var(vars, "lane_bit2")?;
    let b1 = idx_atomic_var(vars, "lane_bit1")?;
    let b0 = idx_atomic_var(vars, "lane_bit0")?;

    let lane_low8 = b2.scale(4).add(&b1.scale(2)).add(&b0);
    let lane_low16 = b3.scale(8).add(&lane_low8);
    let rel_bytes = read_off
        .normalize_atomic(vars)
        .sub(&smem_base.normalize_atomic(vars));

    let try_match_pattern =
        |lane_off: &IdxExpr, offsets: &[(i64, i64)]| -> Option<Vec<LdmatrixFrag8x8>> {
            let base_rel = rel_bytes.sub(lane_off);
            // `base_rel` must be free of lane-level bits (CTA or warp uniform).
            let lane_vars: [Option<u32>; 5] = [
                vars.id_of("lane_bit4"),
                vars.id_of("lane_bit3"),
                vars.id_of("lane_bit2"),
                vars.id_of("lane_bit1"),
                vars.id_of("lane_bit0"),
            ];
            let mut used = std::collections::BTreeSet::new();
            base_rel.collect_vars(&mut used);
            if lane_vars.iter().flatten().any(|lv| used.contains(lv)) {
                return None;
            }
            let r_sub = base_rel.floor_div_with_vars(stride, vars);
            let c_sub_bytes = base_rel.floor_mod_with_vars(stride, vars);
            if r_sub.scale(stride).add(&c_sub_bytes) != base_rel {
                return None;
            }
            let c_sub = c_sub_bytes.div_exact(eb)?;
            let r0 = row_origin.add(&r_sub);
            let c0 = col_origin.add(&c_sub);
            Some(
                offsets
                    .iter()
                    .map(|&(dr, dc)| LdmatrixFrag8x8 {
                        buf: buf.to_string(),
                        leading_coords: leading_coords.to_vec(),
                        row_base: r0.add(&IdxExpr::constant(dr)),
                        col_base: c0.add(&IdxExpr::constant(dc)),
                        transposed: is_trans,
                        row_bound_lt: row_bound_lt.clone(),
                        col_bound_lt: col_bound_lt.clone(),
                    })
                    .collect(),
            )
        };

    if is_x4 {
        // Layout 1 (col-major of 8x16B blocks): `(0,0), (8,0), (0,dc_step), (8,dc_step)`.
        // Lanes 0..16 -> row `r + (lane & 15)`, col `c + 0`; lanes 16..32 -> row `r + (lane & 15)`, col `c + dc_step`.
        let pat1 = lane_low16.scale(stride).add(&b4.scale(16));
        if let Some(frags) = try_match_pattern(&pat1, &[(0, 0), (8, 0), (0, dc_step), (8, dc_step)])
        {
            return Some(frags);
        }
        // Layout 2 (row-major of 8x16B blocks): `(0,0), (0,dc_step), (8,0), (8,dc_step)`.
        // Lanes 0..8 -> (0,0), 8..16 -> (0,dc_step), 16..24 -> (8,0), 24..32 -> (8,dc_step).
        let lane_r2 = b4.scale(8).add(&lane_low8);
        let pat2 = lane_r2.scale(stride).add(&b3.scale(16));
        if let Some(frags) = try_match_pattern(&pat2, &[(0, 0), (0, dc_step), (8, 0), (8, dc_step)])
        {
            return Some(frags);
        }
        None
    } else {
        // `m8n8.x2`:
        // Pattern X2-Horizontal (8x32B, e.g. B[N, K] non-transposed):
        // lanes 0..8 -> (0, 0), lanes 8..16 -> (0, dc_step) (wrapped or masked modulo 16).
        let pat_h = lane_low8.scale(stride).add(&b3.scale(16));
        if let Some(frags) = try_match_pattern(&pat_h, &[(0, 0), (0, dc_step)]) {
            return Some(frags);
        }
        // Pattern X2-Vertical (16x16B, e.g. B[K, N] `.trans` or V[seq, D] `.trans`):
        // lanes 0..16 -> (0..16, 0).
        let pat_v = lane_low16.scale(stride);
        if let Some(frags) = try_match_pattern(&pat_v, &[(0, 0), (8, 0)]) {
            return Some(frags);
        }
        None
    }
}

fn is_zero_zero_scale_selector(op: Option<&Operand>) -> bool {
    matches!(
        op,
        Some(Operand::Tuple(items))
            if items.len() == 2
                && matches!(items[0], Operand::ImmInt(0))
                && matches!(items[1], Operand::ImmInt(0))
    )
}

#[derive(Clone, Debug)]
struct VerifiedMmaSide {
    buf: String,
    leading_coords: Vec<IdxExpr>,
    origin: IdxExpr,
    k_base_units: IdxExpr,
    transposed: bool,
    row_bound_lt: Option<IdxExpr>,
    col_bound_lt: Option<IdxExpr>,
}

#[allow(clippy::too_many_arguments)]
fn verify_mma_a_side(
    a_views: &[MmaOperandView],
    gid: &IdxExpr,
    tid4: &IdxExpr,
    col_stride_tid4: i64,
    col_half_step: i64,
    k_tile_units: i64,
    vars: &VarTable,
) -> Result<VerifiedMmaSide, String> {
    if let Some(f0) = &a_views[0].ldmatrix_frag {
        if f0.transposed {
            return Err("mma A ldmatrix fragment must not be transposed".to_string());
        }
        let expected_offs = [(0i64, 0i64), (8, 0), (0, col_half_step), (8, col_half_step)];
        for (idx, (v, &(dr, dc))) in a_views.iter().zip(&expected_offs).enumerate() {
            let Some(f) = &v.ldmatrix_frag else {
                return Err(format!("mma A[{idx}] missing ldmatrix fragment"));
            };
            if f.buf != f0.buf
                || f.leading_coords != f0.leading_coords
                || f.transposed
                || f.row_bound_lt != f0.row_bound_lt
                || f.col_bound_lt != f0.col_bound_lt
                || f.row_base.normalize_atomic(vars)
                    != f0
                        .row_base
                        .add(&IdxExpr::constant(dr))
                        .normalize_atomic(vars)
                || f.col_base.normalize_atomic(vars)
                    != f0
                        .col_base
                        .add(&IdxExpr::constant(dc))
                        .normalize_atomic(vars)
            {
                return Err(format!(
                    "mma A[{idx}] ldmatrix fragment tile/order mismatch"
                ));
            }
        }
        return Ok(VerifiedMmaSide {
            buf: f0.buf.clone(),
            leading_coords: f0.leading_coords.clone(),
            origin: f0.row_base.normalize_atomic(vars),
            k_base_units: f0.col_base.normalize_atomic(vars),
            transposed: false,
            row_bound_lt: f0.row_bound_lt.clone(),
            col_bound_lt: f0.col_bound_lt.clone(),
        });
    }

    // Direct 4-byte global Load fragments.
    let TensorExpr::Load {
        buf,
        coords: c0_vec,
    } = &a_views[0].expr
    else {
        return Err("mma A[0] must be a 4-byte global load or ldmatrix fragment".to_string());
    };
    if a_views[0].width_bytes != Some(4) || c0_vec.len() < 2 {
        return Err("mma A[0] must be a 4-byte >=2D global load".to_string());
    }
    let lead_len = c0_vec.len() - 2;
    let leading_coords: Vec<IdxExpr> = c0_vec[..lead_len]
        .iter()
        .map(|c| c.normalize_atomic(vars))
        .collect();
    let m_base = c0_vec[lead_len].normalize_atomic(vars).sub(gid);
    let k_base = c0_vec[lead_len + 1]
        .normalize_atomic(vars)
        .sub(&tid4.scale(col_stride_tid4));
    if let Some(kc) = k_base.as_const()
        && (kc < 0 || kc % k_tile_units != 0)
    {
        return Err("mma A[0] k_base is negative or unaligned to K-tile".to_string());
    }
    let expected_a = [
        (m_base.add(gid), k_base.add(&tid4.scale(col_stride_tid4))),
        (
            m_base.add(gid).add(&IdxExpr::constant(8)),
            k_base.add(&tid4.scale(col_stride_tid4)),
        ),
        (
            m_base.add(gid),
            k_base
                .add(&tid4.scale(col_stride_tid4))
                .add(&IdxExpr::constant(col_half_step)),
        ),
        (
            m_base.add(gid).add(&IdxExpr::constant(8)),
            k_base
                .add(&tid4.scale(col_stride_tid4))
                .add(&IdxExpr::constant(col_half_step)),
        ),
    ];
    for (idx, (v, (er, ec))) in a_views.iter().zip(&expected_a).enumerate() {
        match &v.expr {
            TensorExpr::Load { buf: b, coords }
                if v.width_bytes == Some(4)
                    && b == buf
                    && coords.len() == lead_len + 2
                    && coords[..lead_len]
                        .iter()
                        .zip(&leading_coords)
                        .all(|(c, lc)| c.normalize_atomic(vars) == *lc)
                    && coords[lead_len].normalize_atomic(vars) == *er
                    && coords[lead_len + 1].normalize_atomic(vars) == *ec => {}
            _ => {
                return Err(format!("mma A[{idx}] coordinate/buffer/width mismatch"));
            }
        }
    }
    Ok(VerifiedMmaSide {
        buf: buf.clone(),
        leading_coords,
        origin: m_base,
        k_base_units: k_base,
        transposed: false,
        row_bound_lt: None,
        col_bound_lt: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn verify_mma_b_side(
    b_views: &[MmaOperandView],
    expected_k_base: &IdxExpr,
    gid: &IdxExpr,
    tid4: &IdxExpr,
    col_stride_tid4: i64,
    col_half_step: i64,
    vars: &VarTable,
) -> Result<VerifiedMmaSide, String> {
    if let (Some(f0), Some(f1)) = (&b_views[0].ldmatrix_frag, &b_views[1].ldmatrix_frag) {
        if f0.buf != f1.buf
            || f0.leading_coords != f1.leading_coords
            || f0.transposed != f1.transposed
            || f0.row_bound_lt != f1.row_bound_lt
            || f0.col_bound_lt != f1.col_bound_lt
        {
            return Err("mma B ldmatrix fragment pair mismatch".to_string());
        }
        if !f0.transposed {
            // Non-transposed `B[..., N, K]`: `f0 = (n_base, k_base)`, `f1 = (n_base, k_base + col_half_step)`.
            let n_base = f0.row_base.normalize_atomic(vars);
            let k0 = f0.col_base.normalize_atomic(vars);
            let k1 = f1.col_base.normalize_atomic(vars);
            if k0 != *expected_k_base
                || f1.row_base.normalize_atomic(vars) != n_base
                || k1 != k0.add(&IdxExpr::constant(col_half_step))
            {
                return Err("mma B ldmatrix non-transposed coordinates disagree with A".to_string());
            }
            return Ok(VerifiedMmaSide {
                buf: f0.buf.clone(),
                leading_coords: f0.leading_coords.clone(),
                origin: n_base,
                k_base_units: k0,
                transposed: false,
                row_bound_lt: f0.row_bound_lt.clone(),
                col_bound_lt: f0.col_bound_lt.clone(),
            });
        } else {
            // Transposed `B[..., K, N]`: `f0 = (k_base, n_base)`, `f1 = (k_base + col_half_step, n_base)`.
            let k0 = f0.row_base.normalize_atomic(vars);
            let n_base = f0.col_base.normalize_atomic(vars);
            let k1 = f1.row_base.normalize_atomic(vars);
            if k0 != *expected_k_base
                || f1.col_base.normalize_atomic(vars) != n_base
                || k1 != k0.add(&IdxExpr::constant(col_half_step))
            {
                return Err("mma B ldmatrix transposed coordinates disagree with A".to_string());
            }
            return Ok(VerifiedMmaSide {
                buf: f0.buf.clone(),
                leading_coords: f0.leading_coords.clone(),
                origin: n_base,
                k_base_units: k0,
                transposed: true,
                row_bound_lt: f0.row_bound_lt.clone(),
                col_bound_lt: f0.col_bound_lt.clone(),
            });
        }
    }

    let TensorExpr::Load {
        buf: b_buf,
        coords: bc0_vec,
    } = &b_views[0].expr
    else {
        return Err("mma B[0] must be a 4-byte global load or ldmatrix fragment".to_string());
    };
    if b_views[0].width_bytes != Some(4) || bc0_vec.len() < 2 {
        return Err("mma B[0] must be a 4-byte >=2D global load".to_string());
    }
    let lead_len = bc0_vec.len() - 2;
    let leading_coords: Vec<IdxExpr> = bc0_vec[..lead_len]
        .iter()
        .map(|c| c.normalize_atomic(vars))
        .collect();
    let n_base = bc0_vec[lead_len].normalize_atomic(vars).sub(gid);
    let expected_b = [
        (
            n_base.add(gid),
            expected_k_base.add(&tid4.scale(col_stride_tid4)),
        ),
        (
            n_base.add(gid),
            expected_k_base
                .add(&tid4.scale(col_stride_tid4))
                .add(&IdxExpr::constant(col_half_step)),
        ),
    ];
    for (idx, (v, (er, ec))) in b_views.iter().zip(&expected_b).enumerate() {
        match &v.expr {
            TensorExpr::Load { buf: b, coords }
                if v.width_bytes == Some(4)
                    && b == b_buf
                    && coords.len() == lead_len + 2
                    && coords[..lead_len]
                        .iter()
                        .zip(&leading_coords)
                        .all(|(c, lc)| c.normalize_atomic(vars) == *lc)
                    && coords[lead_len].normalize_atomic(vars) == *er
                    && coords[lead_len + 1].normalize_atomic(vars) == *ec => {}
            _ => {
                return Err(format!("mma B[{idx}] coordinate/buffer/width mismatch"));
            }
        }
    }
    Ok(VerifiedMmaSide {
        buf: b_buf.clone(),
        leading_coords,
        origin: n_base,
        k_base_units: expected_k_base.clone(),
        transposed: false,
        row_bound_lt: None,
        col_bound_lt: None,
    })
}

fn wrap_with_bounds(
    expr: TensorExpr,
    row_coord: &IdxExpr,
    col_coord: &IdxExpr,
    row_bound_lt: &Option<IdxExpr>,
    col_bound_lt: &Option<IdxExpr>,
) -> TensorExpr {
    let mut cond = Vec::new();
    if let Some(rb) = row_bound_lt {
        cond.push(IdxGuard::new(row_coord.clone(), CmpOp::Lt, rb.clone()));
    }
    if let Some(cb) = col_bound_lt {
        cond.push(IdxGuard::new(col_coord.clone(), CmpOp::Lt, cb.clone()));
    }
    if cond.is_empty() {
        expr
    } else {
        TensorExpr::Ite {
            cond,
            then_val: Box::new(expr),
            else_val: Box::new(TensorExpr::Const(ScalarConst::from_int(0))),
        }
    }
}

/// Evaluates a canonical `sm_120`/`sm_120a` `mma.sync.aligned` instruction directly into 4 pure
/// [`TensorExpr`] accumulator values `d[0..4]` (one `Sum` per output coordinate `(r_slot, c_slot)`).
pub(super) fn eval_mma(
    inst: &PtxInst,
    vars: &VarTable,
    spec: &OpSpec,
    k_bound_id: u32,
    eval_op: impl Fn(&Operand) -> MmaOperandView,
) -> Result<[TensorExpr; 4], String> {
    let Some(Operand::Tuple(d_items)) = inst.operands.first() else {
        return Err("mma destination operand must be a register tuple".to_string());
    };
    if d_items.len() != 4 {
        return Err("mma output tuple must have 4 registers".to_string());
    }
    let (
        Some(Operand::Tuple(a_items)),
        Some(Operand::Tuple(b_items)),
        Some(Operand::Tuple(c_items)),
    ) = (
        inst.operands.get(1),
        inst.operands.get(2),
        inst.operands.get(3),
    )
    else {
        return Err("mma requires tuple A, B, and C operands".to_string());
    };
    if a_items.len() != 4 || b_items.len() != 2 || c_items.len() != 4 {
        return Err("mma operand tuple arity mismatch for m16n8".to_string());
    }

    let desc = MmaDescriptor::parse(inst)?;
    let quant_fmt = match desc.kind {
        MmaKind::M16N8K64NvFp4 => Some(BlockQuantFormat::Nvfp4Ue4m3B16),
        MmaKind::M16N8K32MxFp8 => Some(BlockQuantFormat::Mxfp8Ue8m0B32),
        MmaKind::M16N8K16Bf16 | MmaKind::M16N8K16F16 | MmaKind::M16N8K32Fp8 { .. } => None,
    };

    let (Some(gid), Some(b1), Some(b0)) = (
        idx_atomic_var(vars, "lane_group"),
        idx_atomic_var(vars, "lane_bit1"),
        idx_atomic_var(vars, "lane_bit0"),
    ) else {
        return Err("missing lane coordinate basis for mma".to_string());
    };
    let tid4 = b1.scale(2).add(&b0);

    let (expected_elem_bytes, col_stride_tid4, col_half_step, k_tile_units) = match desc.kind {
        MmaKind::M16N8K16Bf16 | MmaKind::M16N8K16F16 => (2u32, 2i64, 8i64, 16i64),
        MmaKind::M16N8K32Fp8 { .. } | MmaKind::M16N8K32MxFp8 | MmaKind::M16N8K64NvFp4 => {
            (1u32, 4i64, 16i64, 32i64)
        }
    };

    let a_views: Vec<MmaOperandView> = a_items.iter().map(&eval_op).collect();
    let a_side = verify_mma_a_side(
        &a_views,
        &gid,
        &tid4,
        col_stride_tid4,
        col_half_step,
        k_tile_units,
        vars,
    )?;

    let Some(a_dtype) = spec_buf_dtype(&a_side.buf, spec) else {
        return Err("mma A buffer missing from OpSpec".to_string());
    };
    if a_dtype.elem_bytes() != expected_elem_bytes {
        return Err("mma A buffer element width disagrees with instruction".to_string());
    }

    let b_views: Vec<MmaOperandView> = b_items.iter().map(&eval_op).collect();
    let b_side = verify_mma_b_side(
        &b_views,
        &a_side.k_base_units,
        &gid,
        &tid4,
        col_stride_tid4,
        col_half_step,
        vars,
    )?;
    let Some(b_dtype) = spec_buf_dtype(&b_side.buf, spec) else {
        return Err("mma B buffer missing from OpSpec".to_string());
    };
    if b_dtype.elem_bytes() != expected_elem_bytes {
        return Err("mma B buffer element width disagrees with instruction".to_string());
    }

    // Validate block-scales (for NVFP4/MXFP8) or float dtypes (for BF16/FP16).
    let scale_bufs: Option<(String, String, BlockQuantFormat, i64)> = if let Some(fmt) = quant_fmt {
        if !is_zero_zero_scale_selector(inst.operands.get(5))
            || !is_zero_zero_scale_selector(inst.operands.get(7))
        {
            return Err("block-scaled mma requires exact {0, 0} scale selectors".to_string());
        }
        let (exp_code_dt, exp_scale_dt, exp_scale_w, scale_cols_per_tile, group_size) = match fmt {
            BlockQuantFormat::Nvfp4Ue4m3B16 => {
                (SpecDType::E2m1x2, SpecDType::Ue4m3, 4u32, 4i64, 16i64)
            }
            BlockQuantFormat::Mxfp8Ue8m0B32 => {
                (SpecDType::E4m3, SpecDType::Ue8m0, 1u32, 1i64, 32i64)
            }
        };
        if a_dtype != exp_code_dt || b_dtype != exp_code_dt {
            return Err("block-scaled mma code buffer dtype mismatch".to_string());
        }
        let sfa_v = inst
            .operands
            .get(4)
            .map(&eval_op)
            .ok_or_else(|| "missing mma sfa operand".to_string())?;
        let sfb_v = inst
            .operands
            .get(6)
            .map(&eval_op)
            .ok_or_else(|| "missing mma sfb operand".to_string())?;
        let exp_sfa_row = a_side.origin.add(&gid).add(&b0.scale(8));
        let exp_sfb_row = b_side.origin.add(&gid);
        let exp_scale_col = a_side
            .k_base_units
            .floor_div_with_vars(32, vars)
            .scale(scale_cols_per_tile);
        let TensorExpr::Load {
            buf: sfa_buf,
            coords: sfa_c,
        } = &sfa_v.expr
        else {
            return Err("block-scaled mma sfa must be a global load".to_string());
        };
        let a_lead = a_side.leading_coords.len();
        if sfa_v.width_bytes != Some(exp_scale_w)
            || sfa_c.len() != a_lead + 2
            || spec_buf_dtype(sfa_buf, spec) != Some(exp_scale_dt)
            || !sfa_c[..a_lead]
                .iter()
                .zip(&a_side.leading_coords)
                .all(|(c, lc)| c.normalize_atomic(vars) == *lc)
            || sfa_c[a_lead].normalize_atomic(vars) != exp_sfa_row
            || sfa_c[a_lead + 1].normalize_atomic(vars) != exp_scale_col
        {
            return Err("block-scaled mma sfa coordinate/dtype/width mismatch".to_string());
        }
        let TensorExpr::Load {
            buf: sfb_buf,
            coords: sfb_c,
        } = &sfb_v.expr
        else {
            return Err("block-scaled mma sfb must be a global load".to_string());
        };
        let b_lead = b_side.leading_coords.len();
        if sfb_v.width_bytes != Some(exp_scale_w)
            || sfb_c.len() != b_lead + 2
            || spec_buf_dtype(sfb_buf, spec) != Some(exp_scale_dt)
            || !sfb_c[..b_lead]
                .iter()
                .zip(&b_side.leading_coords)
                .all(|(c, lc)| c.normalize_atomic(vars) == *lc)
            || sfb_c[b_lead].normalize_atomic(vars) != exp_sfb_row
            || sfb_c[b_lead + 1].normalize_atomic(vars) != exp_scale_col
        {
            return Err("block-scaled mma sfb coordinate/dtype/width mismatch".to_string());
        }
        Some((sfa_buf.clone(), sfb_buf.clone(), fmt, group_size))
    } else {
        let (expected_a_dt, expected_b_dt) = match desc.kind {
            MmaKind::M16N8K16Bf16 => (SpecDType::Bf16, SpecDType::Bf16),
            MmaKind::M16N8K16F16 => (SpecDType::F16, SpecDType::F16),
            MmaKind::M16N8K32Fp8 {
                a_is_e5m2,
                b_is_e5m2,
            } => (
                if a_is_e5m2 {
                    SpecDType::E5m2
                } else {
                    SpecDType::E4m3
                },
                if b_is_e5m2 {
                    SpecDType::E5m2
                } else {
                    SpecDType::E4m3
                },
            ),
            MmaKind::M16N8K64NvFp4 | MmaKind::M16N8K32MxFp8 => {
                return Err("unexpected block-scaled mma variant".to_string());
            }
        };
        if a_dtype != expected_a_dt || b_dtype != expected_b_dt {
            return Err("mma A/B buffer dtype disagrees with instruction".to_string());
        }
        None
    };

    let (k_lo, k_tile_elems) = match desc.kind {
        MmaKind::M16N8K64NvFp4 => (a_side.k_base_units.scale(2), 64i64),
        MmaKind::M16N8K32MxFp8 | MmaKind::M16N8K32Fp8 { .. } => {
            (a_side.k_base_units.clone(), 32i64)
        }
        MmaKind::M16N8K16Bf16 | MmaKind::M16N8K16F16 => (a_side.k_base_units.clone(), 16i64),
    };
    let k_hi = k_lo.add(&IdxExpr::constant(k_tile_elems));
    let k_var = IdxExpr::bound(k_bound_id);

    let c_views: Vec<MmaOperandView> = c_items.iter().map(&eval_op).collect();
    let mut out = [
        TensorExpr::Const(ScalarConst::from_int(0)),
        TensorExpr::Const(ScalarConst::from_int(0)),
        TensorExpr::Const(ScalarConst::from_int(0)),
        TensorExpr::Const(ScalarConst::from_int(0)),
    ];
    for (slot, dst_slot) in out.iter_mut().enumerate() {
        let r_slot = a_side
            .origin
            .add(&gid)
            .add(&IdxExpr::constant(if slot >= 2 { 8 } else { 0 }));
        let c_slot = b_side
            .origin
            .add(&tid4.scale(2))
            .add(&IdxExpr::constant((slot % 2) as i64));

        let (a_elem, b_elem) = if let Some((ref sfa_buf, ref sfb_buf, fmt, group_size)) = scale_bufs
        {
            let k_scale = k_var.floor_div(group_size);
            let mut a_code_coords = a_side.leading_coords.clone();
            a_code_coords.push(r_slot.clone());
            a_code_coords.push(k_var.clone());
            let mut a_scale_coords = a_side.leading_coords.clone();
            a_scale_coords.push(r_slot.clone());
            a_scale_coords.push(k_scale.clone());
            let mut b_code_coords = b_side.leading_coords.clone();
            b_code_coords.push(c_slot.clone());
            b_code_coords.push(k_var.clone());
            let mut b_scale_coords = b_side.leading_coords.clone();
            b_scale_coords.push(c_slot.clone());
            b_scale_coords.push(k_scale);
            (
                TensorExpr::DequantElem {
                    format: fmt,
                    codes_buf: a_side.buf.clone(),
                    code_coords: a_code_coords,
                    scales_buf: sfa_buf.clone(),
                    scale_coords: a_scale_coords,
                    tensor_scale: None,
                },
                TensorExpr::DequantElem {
                    format: fmt,
                    codes_buf: b_side.buf.clone(),
                    code_coords: b_code_coords,
                    scales_buf: sfb_buf.clone(),
                    scale_coords: b_scale_coords,
                    tensor_scale: None,
                },
            )
        } else {
            let mut a_coords = a_side.leading_coords.clone();
            a_coords.push(r_slot.clone());
            a_coords.push(k_var.clone());
            let a_raw = TensorExpr::Load {
                buf: a_side.buf.clone(),
                coords: a_coords,
            };
            let a_w = wrap_with_bounds(
                a_raw,
                &r_slot,
                &k_var,
                &a_side.row_bound_lt,
                &a_side.col_bound_lt,
            );
            let (b_r, b_c) = if b_side.transposed {
                (k_var.clone(), c_slot.clone())
            } else {
                (c_slot.clone(), k_var.clone())
            };
            let mut b_coords = b_side.leading_coords.clone();
            b_coords.push(b_r.clone());
            b_coords.push(b_c.clone());
            let b_raw = TensorExpr::Load {
                buf: b_side.buf.clone(),
                coords: b_coords,
            };
            let b_w = wrap_with_bounds(
                b_raw,
                &b_r,
                &b_c,
                &b_side.row_bound_lt,
                &b_side.col_bound_lt,
            );
            (a_w, b_w)
        };

        let tile_sum = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: k_bound_id,
            lo: k_lo.clone(),
            hi: k_hi.clone(),
            step: 1,
            body: Box::new(expr_mul(a_elem, b_elem)),
        };

        let c_expr = &c_views[slot].expr;
        *dst_slot = if matches!(c_expr, TensorExpr::Const(sc) if sc.is_zero()) {
            tile_sum
        } else {
            expr_add(c_expr.clone(), tile_sum)
        };
    }

    Ok(out)
}

struct ResolvedGmmaTile {
    buf: String,
    leading_coords: Vec<IdxExpr>,
    mn_origin: IdxExpr,
    k_origin: IdxExpr,
    transposed: bool,
    row_bound_lt: Option<IdxExpr>,
    col_bound_lt: Option<IdxExpr>,
}

#[allow(clippy::too_many_arguments)]
fn resolve_gmma_smem_tile(
    src: LdmatrixSource<'_>,
    desc_off: &IdxExpr,
    sbo_bytes: u32,
    swizzle: SwizzleKind,
    is_mn_major: bool,
    min_inner_bytes: i64,
    expected_dt: SpecDType,
    vars: &VarTable,
    spec: &OpSpec,
) -> Result<ResolvedGmmaTile, String> {
    let eb = expected_dt.elem_bytes();
    if sbo_bytes == 0 || !sbo_bytes.is_multiple_of(8) {
        return Err(format!(
            "wgmma descriptor SBO ({sbo_bytes}) must be a positive multiple of 8 bytes"
        ));
    }
    let row_bytes = i64::from(sbo_bytes / 8);
    let (
        buf,
        leading_coords,
        outer_origin,
        inner_origin,
        smem_base,
        tile_row_bytes,
        tile_sw,
        rb_lt,
        cb_lt,
    ) = match src {
        LdmatrixSource::TmaTile {
            buf,
            coords,
            box_dims,
            elem_bytes,
            smem_base,
            swizzle: t_sw,
            synced,
        } => {
            if !synced {
                return Err("wgmma reads unsynced TMA tile".to_string());
            }
            if elem_bytes != eb
                || coords.len() < 2
                || box_dims.len() != coords.len()
                || !box_dims[2..].iter().all(|&d| d == 1)
            {
                return Err("wgmma TMA tile dtype/rank mismatch".to_string());
            }
            let leading: Vec<IdxExpr> = coords[2..]
                .iter()
                .rev()
                .map(|c| c.normalize_atomic(vars))
                .collect();
            if !leading.iter().all(|c| c.is_cta_uniform(vars)) {
                return Err("wgmma TMA leading coordinates must be CTA-uniform".to_string());
            }
            (
                buf.to_string(),
                leading,
                coords[1].normalize_atomic(vars),
                coords[0].normalize_atomic(vars),
                smem_base.normalize_atomic(vars),
                i64::from(box_dims[0]) * i64::from(elem_bytes),
                t_sw,
                None,
                None,
            )
        }
        LdmatrixSource::SmemTile2D(tile) => {
            if !tile.synced || !tile.is_complete() {
                return Err("wgmma reads unsynced or partial SmemTile2D".to_string());
            }
            if tile.elem_bytes != eb || tile.smem_row_stride_bytes <= 0 {
                return Err("wgmma SmemTile2D dtype/stride mismatch".to_string());
            }
            (
                tile.buf.clone(),
                tile.leading_coords.clone(),
                tile.row_origin.normalize_atomic(vars),
                tile.col_origin.normalize_atomic(vars),
                tile.smem_base.normalize_atomic(vars),
                tile.smem_row_stride_bytes,
                tile.swizzle,
                tile.row_bound_lt.clone(),
                tile.col_bound_lt.clone(),
            )
        }
    };
    if spec_buf_dtype(&buf, spec) != Some(expected_dt) {
        return Err(format!("wgmma buffer `{buf}` dtype mismatch"));
    }
    if tile_sw != swizzle {
        return Err("wgmma descriptor swizzle disagrees with staged SMEM tile".to_string());
    }
    if swizzle == SwizzleKind::Linear && tile_row_bytes > 16 {
        return Err(
            "wgmma NoSwizzle (layout_type=0) uses 8x16B core-matrix LBO/SBO addressing incompatible with flat >16B row-major tiles; use Xor32B, Xor64B, or Xor128B"
                .to_string(),
        );
    }
    if tile_row_bytes != row_bytes {
        return Err("wgmma descriptor SBO row stride disagrees with staged SMEM tile".to_string());
    }
    let rel = desc_off.normalize_atomic(vars).sub(&smem_base);
    let Some(rel_c) = rel.as_const() else {
        return Err(
            "wgmma descriptor relative offset inside tile must be static constant".to_string(),
        );
    };
    if rel_c < 0 || rel_c % i64::from(eb) != 0 {
        return Err("wgmma descriptor offset is negative or misaligned".to_string());
    }
    let d_outer = rel_c / row_bytes;
    let inner_byte_off = rel_c % row_bytes;
    if inner_byte_off.saturating_add(min_inner_bytes) > tile_row_bytes {
        return Err("wgmma descriptor inner sub-tile exceeds staged tile row width".to_string());
    }
    let d_inner = inner_byte_off / i64::from(eb);
    let out_o = outer_origin.add(&IdxExpr::constant(d_outer));
    let inn_o = inner_origin.add(&IdxExpr::constant(d_inner));
    if is_mn_major {
        Ok(ResolvedGmmaTile {
            buf,
            leading_coords,
            mn_origin: inn_o,
            k_origin: out_o,
            transposed: true,
            row_bound_lt: rb_lt,
            col_bound_lt: cb_lt,
        })
    } else {
        Ok(ResolvedGmmaTile {
            buf,
            leading_coords,
            mn_origin: out_o,
            k_origin: inn_o,
            transposed: false,
            row_bound_lt: rb_lt,
            col_bound_lt: cb_lt,
        })
    }
}

/// Evaluates Hopper `wgmma.mma_async.sync.aligned.m64nNk{16,32}` symbolically into per-register
/// `TensorExpr` accumulators across the 4-warp warpgroup.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_wgmma(
    inst: &PtxInst,
    site: &WgmmaSiteMeta,
    a_src: Option<LdmatrixSource<'_>>,
    a_off: Option<&IdxExpr>,
    b_src: LdmatrixSource<'_>,
    b_off: &IdxExpr,
    vars: &VarTable,
    spec: &OpSpec,
    k_bound_id: u32,
    eval_op: impl Fn(&Operand) -> MmaOperandView,
) -> Result<Vec<TensorExpr>, String> {
    let desc = WgmmaDescriptor::parse(inst)?;
    if desc.d_dtype != verikernel_core::ir::DType::F32 {
        return Err("functional wgmma lifting currently supports f32 accumulators".to_string());
    }
    let Some(Operand::Tuple(d_items)) = inst.operands.first() else {
        return Err("wgmma missing destination accumulator tuple".to_string());
    };
    let num_n8 = (desc.kind.n_dim / 8) as usize;
    if d_items.len() != 4 * num_n8 {
        return Err("wgmma destination tuple length disagrees with m64nN shape".to_string());
    }
    let (Some(wg_warp), Some(gid), Some(b1), Some(b0)) = (
        idx_atomic_var(vars, "wg_warp"),
        idx_atomic_var(vars, "lane_group"),
        idx_atomic_var(vars, "lane_bit1"),
        idx_atomic_var(vars, "lane_bit0"),
    ) else {
        return Err("missing warpgroup/lane coordinate basis for wgmma".to_string());
    };
    let tid4 = b1.scale(2).add(&b0);

    let (exp_a_dt, exp_b_dt, k_elems) = match desc.kind.input {
        WgmmaInputKind::Bf16 => (SpecDType::Bf16, SpecDType::Bf16, 16i64),
        WgmmaInputKind::F16 => (SpecDType::F16, SpecDType::F16, 16i64),
        WgmmaInputKind::Fp8 {
            a_is_e5m2,
            b_is_e5m2,
        } => (
            if a_is_e5m2 {
                SpecDType::E5m2
            } else {
                SpecDType::E4m3
            },
            if b_is_e5m2 {
                SpecDType::E5m2
            } else {
                SpecDType::E4m3
            },
            32i64,
        ),
    };

    let b_min_inner = if site.trans_b {
        16i64
    } else {
        k_elems * i64::from(exp_b_dt.elem_bytes())
    };
    let b_tile = resolve_gmma_smem_tile(
        b_src,
        b_off,
        site.b_sbo_bytes,
        site.b_swizzle,
        site.trans_b,
        b_min_inner,
        exp_b_dt,
        vars,
        spec,
    )?;

    let (a_buf, a_leading, a_m_base, a_k_base, a_transposed, a_rb, a_cb) = if desc.a_in_regs {
        let Some(Operand::Tuple(a_items)) = inst.operands.get(1) else {
            return Err("RS wgmma missing A register tuple".to_string());
        };
        let a_views: Vec<MmaOperandView> = a_items.iter().map(&eval_op).collect();
        let (col_stride_tid4, col_half_step, k_units) = if k_elems == 32 {
            (4i64, 16i64, 32i64)
        } else {
            (2i64, 8i64, 16i64)
        };
        let a_side = verify_mma_a_side(
            &a_views,
            &gid,
            &tid4,
            col_stride_tid4,
            col_half_step,
            k_units,
            vars,
        )?;
        if spec_buf_dtype(&a_side.buf, spec) != Some(exp_a_dt) {
            return Err("RS wgmma A buffer dtype disagrees with instruction".to_string());
        }
        (
            a_side.buf,
            a_side.leading_coords,
            a_side.origin,
            a_side.k_base_units,
            false,
            a_side.row_bound_lt,
            a_side.col_bound_lt,
        )
    } else {
        let a_min_inner = if site.trans_a {
            16i64
        } else {
            k_elems * i64::from(exp_a_dt.elem_bytes())
        };
        let a_t = resolve_gmma_smem_tile(
            a_src.ok_or_else(|| "SS wgmma missing staged SMEM tile for A".to_string())?,
            a_off.ok_or_else(|| "SS wgmma missing A byte offset".to_string())?,
            site.a_sbo_bytes,
            site.a_swizzle,
            site.trans_a,
            a_min_inner,
            exp_a_dt,
            vars,
            spec,
        )?;
        (
            a_t.buf,
            a_t.leading_coords,
            a_t.mn_origin.add(&wg_warp.scale(16)),
            a_t.k_origin,
            a_t.transposed,
            a_t.row_bound_lt,
            a_t.col_bound_lt,
        )
    };

    if a_k_base.normalize_atomic(vars) != b_tile.k_origin.normalize_atomic(vars) {
        return Err("wgmma A and B K-tile origins disagree".to_string());
    }
    let scale_d_zero = match inst.operands.get(3) {
        Some(Operand::ImmInt(0)) => true,
        Some(Operand::ImmInt(1)) => false,
        _ => return Err("wgmma scale_d operand must be literal 0 or 1".to_string()),
    };
    let scale_a_neg = match inst.operands.get(4) {
        Some(Operand::ImmInt(1)) => false,
        Some(Operand::ImmInt(-1)) => true,
        _ => return Err("wgmma scale_a operand must be literal 1 or -1".to_string()),
    };
    let scale_b_neg = match inst.operands.get(5) {
        Some(Operand::ImmInt(1)) => false,
        Some(Operand::ImmInt(-1)) => true,
        _ => return Err("wgmma scale_b operand must be literal 1 or -1".to_string()),
    };
    let neg_prod = scale_a_neg ^ scale_b_neg;
    let k_lo = a_k_base;
    let k_hi = k_lo.add(&IdxExpr::constant(k_elems));
    let k_var = IdxExpr::bound(k_bound_id);

    let d_views: Vec<MmaOperandView> = d_items.iter().map(&eval_op).collect();
    let mut out = Vec::with_capacity(d_items.len());
    for (slot, d_view) in d_views.iter().enumerate() {
        let nb = (slot / 4) as i64;
        let sub = slot % 4;
        let r_slot = a_m_base
            .add(&gid)
            .add(&IdxExpr::constant(if sub >= 2 { 8 } else { 0 }));
        let c_slot = b_tile
            .mn_origin
            .add(&IdxExpr::constant(nb * 8))
            .add(&tid4.scale(2))
            .add(&IdxExpr::constant((sub % 2) as i64));
        let (a_r, a_c) = if a_transposed {
            (k_var.clone(), r_slot.clone())
        } else {
            (r_slot.clone(), k_var.clone())
        };
        let mut a_coords = a_leading.clone();
        a_coords.push(a_r.clone());
        a_coords.push(a_c.clone());
        let a_raw = TensorExpr::Load {
            buf: a_buf.clone(),
            coords: a_coords,
        };
        let a_w = wrap_with_bounds(a_raw, &a_r, &a_c, &a_rb, &a_cb);
        let (b_r, b_c) = if b_tile.transposed {
            (k_var.clone(), c_slot.clone())
        } else {
            (c_slot.clone(), k_var.clone())
        };
        let mut b_coords = b_tile.leading_coords.clone();
        b_coords.push(b_r.clone());
        b_coords.push(b_c.clone());
        let b_raw = TensorExpr::Load {
            buf: b_tile.buf.clone(),
            coords: b_coords,
        };
        let b_w = wrap_with_bounds(
            b_raw,
            &b_r,
            &b_c,
            &b_tile.row_bound_lt,
            &b_tile.col_bound_lt,
        );
        let mut prod = expr_mul(a_w, b_w);
        if neg_prod {
            prod = TensorExpr::Unary {
                op: super::expr::UnaryMathOp::Neg,
                arg: Box::new(prod),
            };
        }
        let tile_sum = TensorExpr::Reduce {
            kind: ExprReduceKind::Sum,
            bound_id: k_bound_id,
            lo: k_lo.clone(),
            hi: k_hi.clone(),
            step: 1,
            body: Box::new(prod),
        };
        let acc = if scale_d_zero || matches!(&d_view.expr, TensorExpr::Const(sc) if sc.is_zero()) {
            tile_sum
        } else {
            expr_add(d_view.expr.clone(), tile_sum)
        };
        out.push(acc);
    }
    Ok(out)
}

/// Checks if two `SmemTile2D` slices in the same region are adjacent row chunks of one tile
/// and merges them into a single `SmemTile2D` if so.
pub(super) fn try_merge_adjacent_smem_tiles(
    old: &SmemTile2D,
    new: &SmemTile2D,
) -> Option<SmemTile2D> {
    if old.half_tile_dst_offset.is_some()
        || new.half_tile_dst_offset.is_some()
        || old.smem_row_stride_bytes <= 0
        || old.buf != new.buf
        || old.leading_coords != new.leading_coords
        || old.col_origin != new.col_origin
        || old.smem_row_stride_bytes != new.smem_row_stride_bytes
        || old.elem_bytes != new.elem_bytes
        || old.swizzle != new.swizzle
        || old.swizzle_row_bytes != new.swizzle_row_bytes
        || old.swizzle_div_bytes != new.swizzle_div_bytes
        || old.row_bound_lt != new.row_bound_lt
        || old.col_bound_lt != new.col_bound_lt
    {
        return None;
    }
    let dr = new.row_origin.sub(&old.row_origin).as_const()?;
    let db = new.smem_base.sub(&old.smem_base).as_const()?;
    if db != dr.checked_mul(old.smem_row_stride_bytes)? {
        return None;
    }
    let base = if dr >= 0 { old } else { new };
    Some(SmemTile2D {
        synced: old.synced && new.synced,
        ..base.clone()
    })
}

/// Extracts `BTreeMap<String, usize>` mapping every declared `OpSpec` buffer name to its rank.
pub(super) fn spec_buffer_ranks(spec: &OpSpec) -> BTreeMap<String, usize> {
    let mut out = BTreeMap::new();
    for p in &spec.params {
        if let ParamSpec::Buffer { name, shape, .. } = p {
            out.insert(name.clone(), shape.len().max(1));
        }
    }
    out
}
