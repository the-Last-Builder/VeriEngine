//! Coordinate-exact `sm_120`/`sm_120a` `mma.sync.aligned` and `ldmatrix` symbolic fragment
//! evaluation for BF16, FP16, NVFP4 (`ue4m3`), and MXFP8 (`ue8m0`).

use super::algebra::{AlgExpr, CmpKey, LinKey, atomic_var_key};
use crate::ptx::VarTable;
use crate::ptx::ast::{MmaDescriptor, Operand, PtxInst};
use crate::ptx::lower::{CpAsyncSiteMeta, SharedSiteMeta};
use crate::spec::{BlockQuantFormat, OpSpec, ParamSpec, SpecDType};
use std::collections::{BTreeMap, BTreeSet};
use verikernel_core::ir::{CmpOp, MmaKind, SwizzleKind};

/// Coordinate-exact 16x16 BF16/FP16 A-operand tile staged for `ldmatrix.sync.aligned.m8n8.x4.shared.b16`.
///
/// Both `has_lo` (lanes 0..15 -> `A[m_base + lane, k_base..+8]`) and `has_hi`
/// (lanes 16..31 -> `A[m_base + lane - 16, k_base + 8..+8]`) must be populated and synced,
/// and `ldmatrix` must read the exact same `(dst_offset, swizzle)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct MmaTileA {
    pub(super) buf: String,
    pub(super) m_base: LinKey,
    pub(super) k_base: i64,
    pub(super) dst_offset: LinKey,
    pub(super) swizzle: Option<(SwizzleKind, u32)>,
    pub(super) has_lo: bool,
    pub(super) has_hi: bool,
    pub(super) synced: bool,
}

/// Shared-memory source view accepted by `eval_ldmatrix`.
pub(super) enum LdmatrixSource<'a> {
    MmaTileA(&'a MmaTileA),
    TmaTile {
        buf: &'a str,
        coords: &'a [LinKey],
        box_dims: &'a [u32],
        elem_bytes: u32,
        smem_base: &'a LinKey,
        swizzle: SwizzleKind,
        synced: bool,
    },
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
fn is_lane_lt_16_cmp(cmp: &CmpKey, vars: &VarTable) -> Option<bool> {
    let lane_norm = atomic_var_key(vars, "laneid")?;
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

pub(super) fn try_lift_cp_async_mma_tile_a(
    cp: &CpAsyncSiteMeta,
    off_key: &LinKey,
    known_cmps: &[CmpKey],
    vars: &VarTable,
) -> Option<MmaTileA> {
    if cp.dst_width_bytes != 16 || cp.width_elems != 8 {
        return None;
    }
    let lane_norm = atomic_var_key(vars, "laneid")?;
    let half = known_cmps.iter().find_map(|c| is_lane_lt_16_cmp(c, vars))?;
    let src_row_n = LinKey::from_expr(&cp.src_row).normalize_atomic(vars);
    let src_col_c = LinKey::from_expr(&cp.src_col)
        .normalize_atomic(vars)
        .as_const()?;
    if half {
        let m_base = src_row_n.sub(&lane_norm);
        if !m_base.is_cta_uniform(vars) || src_col_c < 0 {
            return None;
        }
        Some(MmaTileA {
            buf: cp.src_buf_name.clone(),
            m_base,
            k_base: src_col_c,
            dst_offset: off_key.clone(),
            swizzle: cp.dst_swizzle,
            has_lo: true,
            has_hi: false,
            synced: false,
        })
    } else {
        let m_base = src_row_n.sub(&lane_norm).add_const(16);
        let k_base = src_col_c - 8;
        if !m_base.is_cta_uniform(vars) || k_base < 0 {
            return None;
        }
        Some(MmaTileA {
            buf: cp.src_buf_name.clone(),
            m_base,
            k_base,
            dst_offset: off_key.clone(),
            swizzle: cp.dst_swizzle,
            has_lo: false,
            has_hi: true,
            synced: false,
        })
    }
}

pub(super) fn try_lift_st_shared_v4_mma_tile_a(
    items: &[Operand],
    sm: &SharedSiteMeta,
    off_key: &LinKey,
    pred_cmps: &BTreeMap<String, CmpKey>,
    vars: &VarTable,
    eval_op: impl Fn(&Operand) -> AlgExpr,
) -> Option<MmaTileA> {
    if sm.width_bytes != 16 || items.len() != 4 {
        return None;
    }
    let lane_norm = atomic_var_key(vars, "laneid")?;
    let mut tile_key: Option<(String, LinKey, i64)> = None;
    for (k, it) in items.iter().enumerate() {
        let AlgExpr::Select { pred, t_val, f_val } = eval_op(it) else {
            return None;
        };
        let (neg, base_p) = match pred.strip_prefix('!') {
            Some(b) => (true, b),
            None => (false, pred.as_str()),
        };
        let base_cmp = pred_cmps.get(base_p)?;
        let eff_cmp = if neg {
            base_cmp.negated()
        } else {
            base_cmp.clone()
        };
        let is_lo_true = is_lane_lt_16_cmp(&eff_cmp, vars)?;
        let (lo_e, hi_e) = if is_lo_true {
            (t_val.as_ref(), f_val.as_ref())
        } else {
            (f_val.as_ref(), t_val.as_ref())
        };
        let (
            AlgExpr::Load {
                buf: b_lo,
                row: r_lo,
                col: c_lo,
                width_bytes: 4,
            },
            AlgExpr::Load {
                buf: b_hi,
                row: r_hi,
                col: c_hi,
                width_bytes: 4,
            },
        ) = (lo_e, hi_e)
        else {
            return None;
        };
        if b_lo != b_hi {
            return None;
        }
        let m_lo = r_lo.normalize_atomic(vars).sub(&lane_norm);
        let m_hi = r_hi.normalize_atomic(vars).sub(&lane_norm).add_const(16);
        if m_lo != m_hi || !m_lo.is_cta_uniform(vars) {
            return None;
        }
        let k_lo = c_lo.normalize_atomic(vars).as_const()?;
        let k_hi = c_hi.normalize_atomic(vars).as_const()?;
        let k_base = k_lo - 2 * (k as i64);
        if k_base < 0 || k_hi != k_base + 8 + 2 * (k as i64) {
            return None;
        }
        if let Some((ref eb, ref em, ek)) = tile_key {
            if eb != b_lo || em != &m_lo || ek != k_base {
                return None;
            }
        } else {
            tile_key = Some((b_lo.clone(), m_lo, k_base));
        }
    }
    let (buf, m_base, k_base) = tile_key?;
    Some(MmaTileA {
        buf,
        m_base,
        k_base,
        dst_offset: off_key.clone(),
        swizzle: sm.swizzle.map(|(k, _, rb)| (k, rb)),
        has_lo: true,
        has_hi: true,
        synced: false,
    })
}

/// Evaluates `ldmatrix.sync.aligned.m8n8.x4.shared.b16` against a verified synced `MmaTileA` or
/// `TmaTile` shared-memory slice, producing the 4 slot-tagged `LdmatrixFragA` fragments.
pub(super) fn eval_ldmatrix(
    source: LdmatrixSource<'_>,
    sm: &SharedSiteMeta,
    read_off: &LinKey,
    read_sw: SwizzleKind,
    vars: &VarTable,
) -> Option<[AlgExpr; 4]> {
    match source {
        LdmatrixSource::MmaTileA(tile) => {
            if tile.has_lo
                && tile.has_hi
                && tile.synced
                && *read_off == tile.dst_offset
                && sm.swizzle.map(|(k, _, rb)| (k, rb)) == tile.swizzle
            {
                Some([0u8, 1, 2, 3].map(|slot| AlgExpr::LdmatrixFragA {
                    buf: tile.buf.clone(),
                    m_base: tile.m_base.clone(),
                    k_base: tile.k_base,
                    slot,
                }))
            } else {
                None
            }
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
                || elem_bytes != 2
                || coords.len() != 2
                || box_dims.len() != 2
            {
                return None;
            }
            let box_c = i64::from(box_dims[0]);
            let box_r = i64::from(box_dims[1]);
            if box_c < 8 || box_r < 16 {
                return None;
            }
            let k0 = coords[0].normalize_atomic(vars).as_const()?;
            let m0 = coords[1].normalize_atomic(vars);
            if !m0.is_cta_uniform(vars) {
                return None;
            }
            let rel_bytes = read_off.sub(smem_base);
            let row_bytes = box_c.checked_mul(2)?;

            // Pattern 1: row-major 2D tile addressed by `(lane & 15) * row_bytes + (lane >> 4) * 16 + sub_off`.
            let mut has_row_var = false;
            let mut has_half_var = false;
            let mut extra_terms_ok = true;
            for &(vid, coeff) in &rel_bytes.terms {
                let info = vars.get(vid)?;
                if coeff == row_bytes && info.min_val == Some(0) && info.max_val == Some(15) {
                    has_row_var = true;
                } else if coeff == 16 && info.min_val == Some(0) && info.max_val == Some(1) {
                    has_half_var = true;
                } else {
                    extra_terms_ok = false;
                }
            }
            if has_row_var && has_half_var && extra_terms_ok && rel_bytes.constant >= 0 {
                let m_sub = rel_bytes.constant / row_bytes;
                let k_sub_bytes = rel_bytes.constant % row_bytes;
                if k_sub_bytes % 2 == 0 && m_sub + 16 <= box_r && k_sub_bytes / 2 + 16 <= box_c {
                    let m_base = m0.add_const(m_sub);
                    let k_base = k0 + k_sub_bytes / 2;
                    if k_base >= 0 {
                        return Some([0u8, 1, 2, 3].map(|slot| AlgExpr::LdmatrixFragA {
                            buf: buf.to_string(),
                            m_base: m_base.clone(),
                            k_base,
                            slot,
                        }));
                    }
                }
            }

            // Pattern 2: packed 16-byte-per-lane half-tile layout (`laneid * 16`, e.g. `box_dims = [8, 32]` or `[16, 16]`).
            if let Some(lane_norm) = atomic_var_key(vars, "laneid") {
                let rem = rel_bytes.normalize_atomic(vars).sub(&lane_norm.scale(16));
                if rem.as_const() == Some(0) && box_c * box_r == 256 && k0 >= 0 {
                    return Some([0u8, 1, 2, 3].map(|slot| AlgExpr::LdmatrixFragA {
                        buf: buf.to_string(),
                        m_base: m0.clone(),
                        k_base: k0,
                        slot,
                    }));
                }
            }

            None
        }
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

/// Evaluates a canonical `sm_120`/`sm_120a` `mma.sync.aligned` instruction using
/// `MmaDescriptor::parse`, verifying A/B/scale/accumulator fragment coordinates and returning the
/// 4 slot-tagged `MmaAccFrag` expressions for `d[0..4]` (or an explicit fail-closed reason).
pub(super) fn eval_mma(
    inst: &PtxInst,
    vars: &VarTable,
    spec: &OpSpec,
    eval_op: impl Fn(&Operand) -> AlgExpr,
) -> Result<[AlgExpr; 4], String> {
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

    // 1. Validate MMA instruction variant and modifier contract via shared `MmaDescriptor::parse`.
    let desc = MmaDescriptor::parse(inst)?;
    let quant_fmt = match desc.kind {
        MmaKind::M16N8K64NvFp4 => Some(BlockQuantFormat::Nvfp4Ue4m3B16),
        MmaKind::M16N8K32MxFp8 => Some(BlockQuantFormat::Mxfp8Ue8m0B32),
        MmaKind::M16N8K16Bf16 | MmaKind::M16N8K16F16 => None,
    };

    let (Some(gid), Some(b1), Some(b0)) = (
        atomic_var_key(vars, "lane_group"),
        atomic_var_key(vars, "lane_bit1"),
        atomic_var_key(vars, "lane_bit0"),
    ) else {
        return Err("missing lane coordinate basis for mma".to_string());
    };
    let tid4 = b1.scale(2).add(&b0);

    let (expected_elem_bytes, col_stride_tid4, col_half_step, k_tile_units) = match quant_fmt {
        None => (2u32, 2i64, 8i64, 16i64),
        Some(BlockQuantFormat::Nvfp4Ue4m3B16) | Some(BlockQuantFormat::Mxfp8Ue8m0B32) => {
            (1u32, 4i64, 16i64, 32i64)
        }
    };

    // 2. Verify all 4 A fragment registers (either exact `LdmatrixFragA[0..4]` or exact 4B global Loads).
    let a_exprs: Vec<AlgExpr> = a_items.iter().map(&eval_op).collect();
    let (a_buf, m_base, k_base) = if quant_fmt.is_none()
        && matches!(a_exprs[0], AlgExpr::LdmatrixFragA { .. })
    {
        let AlgExpr::LdmatrixFragA {
            buf,
            m_base,
            k_base,
            slot: 0,
        } = &a_exprs[0]
        else {
            return Err("ldmatrix A fragment slot 0 mismatch".to_string());
        };
        for (idx, e) in a_exprs.iter().enumerate() {
            match e {
                AlgExpr::LdmatrixFragA {
                    buf: b,
                    m_base: mb,
                    k_base: kb,
                    slot,
                } if b == buf && mb == m_base && kb == k_base && usize::from(*slot) == idx => {}
                _ => {
                    return Err("ldmatrix A fragment tuple order or tile mismatch".to_string());
                }
            }
        }
        (buf.clone(), m_base.clone(), *k_base)
    } else {
        let AlgExpr::Load {
            buf,
            row: r0,
            col: c0,
            width_bytes: 4,
        } = &a_exprs[0]
        else {
            return Err("mma A[0] must be a 4-byte global load or ldmatrix fragment".to_string());
        };
        let m_base = r0.normalize_atomic(vars).sub(&gid);
        if !m_base.is_cta_uniform(vars) {
            return Err("mma A[0] row does not decompose as m_base + lane_group".to_string());
        }
        let Some(k_base) = c0
            .normalize_atomic(vars)
            .sub(&tid4.scale(col_stride_tid4))
            .as_const()
        else {
            return Err("mma A[0] col does not decompose as k_base + stride*tid4".to_string());
        };
        if k_base < 0 || k_base % k_tile_units != 0 {
            return Err("mma A[0] k_base is negative or unaligned to K-tile".to_string());
        }
        let expected_a = [
            (
                m_base.add(&gid),
                tid4.scale(col_stride_tid4).add_const(k_base),
            ),
            (
                m_base.add(&gid).add_const(8),
                tid4.scale(col_stride_tid4).add_const(k_base),
            ),
            (
                m_base.add(&gid),
                tid4.scale(col_stride_tid4)
                    .add_const(k_base + col_half_step),
            ),
            (
                m_base.add(&gid).add_const(8),
                tid4.scale(col_stride_tid4)
                    .add_const(k_base + col_half_step),
            ),
        ];
        for (idx, (e, (er, ec))) in a_exprs.iter().zip(&expected_a).enumerate() {
            match e {
                AlgExpr::Load {
                    buf: b,
                    row,
                    col,
                    width_bytes: 4,
                } if b == buf
                    && row.normalize_atomic(vars) == *er
                    && col.normalize_atomic(vars) == *ec => {}
                _ => {
                    return Err(format!("mma A[{idx}] coordinate/buffer/width mismatch"));
                }
            }
        }
        (buf.clone(), m_base, k_base)
    };

    // Verify A buffer storage dtype matches MMA format.
    let Some(a_dtype) = spec_buf_dtype(&a_buf, spec) else {
        return Err("mma A buffer missing from OpSpec".to_string());
    };
    if a_dtype.elem_bytes() != expected_elem_bytes {
        return Err("mma A buffer element width disagrees with instruction".to_string());
    }

    // 3. Verify both B fragment registers (exact 4B global Loads matching A's `k_base`).
    let b_exprs: Vec<AlgExpr> = b_items.iter().map(&eval_op).collect();
    let AlgExpr::Load {
        buf: b_buf,
        row: br0,
        col: bc0,
        width_bytes: 4,
    } = &b_exprs[0]
    else {
        return Err("mma B[0] must be a 4-byte global load".to_string());
    };
    let n_base = br0.normalize_atomic(vars).sub(&gid);
    if !n_base.is_cta_uniform(vars) {
        return Err("mma B[0] row does not decompose as n_base + lane_group".to_string());
    }
    let expected_b = [
        (
            n_base.add(&gid),
            tid4.scale(col_stride_tid4).add_const(k_base),
        ),
        (
            n_base.add(&gid),
            tid4.scale(col_stride_tid4)
                .add_const(k_base + col_half_step),
        ),
    ];
    if bc0.normalize_atomic(vars) != expected_b[0].1 {
        return Err("mma B[0] column disagrees with A k_base".to_string());
    }
    for (idx, (e, (er, ec))) in b_exprs.iter().zip(&expected_b).enumerate() {
        match e {
            AlgExpr::Load {
                buf: b,
                row,
                col,
                width_bytes: 4,
            } if b == b_buf
                && row.normalize_atomic(vars) == *er
                && col.normalize_atomic(vars) == *ec => {}
            _ => {
                return Err(format!("mma B[{idx}] coordinate/buffer/width mismatch"));
            }
        }
    }
    let Some(b_dtype) = spec_buf_dtype(b_buf, spec) else {
        return Err("mma B buffer missing from OpSpec".to_string());
    };
    if b_dtype.elem_bytes() != expected_elem_bytes {
        return Err("mma B buffer element width disagrees with instruction".to_string());
    }

    // 4. Construct verified LHS / RHS operands (including exact block-scale provenance & `{0, 0}` selectors).
    let (lhs_op, rhs_op) = if let Some(fmt) = quant_fmt {
        if !is_zero_zero_scale_selector(inst.operands.get(5))
            || !is_zero_zero_scale_selector(inst.operands.get(7))
        {
            return Err("block-scaled mma requires exact {0, 0} scale selectors".to_string());
        }
        let (exp_code_dt, exp_scale_dt, exp_scale_w, scale_cols_per_tile) = match fmt {
            BlockQuantFormat::Nvfp4Ue4m3B16 => (SpecDType::E2m1x2, SpecDType::Ue4m3, 4u32, 4i64),
            BlockQuantFormat::Mxfp8Ue8m0B32 => (SpecDType::E4m3, SpecDType::Ue8m0, 1u32, 1i64),
        };
        if a_dtype != exp_code_dt || b_dtype != exp_code_dt {
            return Err("block-scaled mma code buffer dtype mismatch".to_string());
        }
        let sfa_e = inst
            .operands
            .get(4)
            .map(&eval_op)
            .unwrap_or_else(|| AlgExpr::Opaque("missing mma sfa".to_string()));
        let sfb_e = inst
            .operands
            .get(6)
            .map(&eval_op)
            .unwrap_or_else(|| AlgExpr::Opaque("missing mma sfb".to_string()));
        let exp_sfa_row = m_base.add(&gid).add(&b0.scale(8));
        let exp_sfb_row = n_base.add(&gid);
        let exp_scale_col = LinKey::const_val((k_base / 32) * scale_cols_per_tile);
        let AlgExpr::Load {
            buf: sfa_buf,
            row: sfa_row,
            col: sfa_col,
            width_bytes: sfa_w,
        } = &sfa_e
        else {
            return Err("block-scaled mma sfa must be a global load".to_string());
        };
        if *sfa_w != exp_scale_w
            || spec_buf_dtype(sfa_buf, spec) != Some(exp_scale_dt)
            || sfa_row.normalize_atomic(vars) != exp_sfa_row
            || sfa_col.normalize_atomic(vars) != exp_scale_col
        {
            return Err("block-scaled mma sfa coordinate/dtype/width mismatch".to_string());
        }
        let AlgExpr::Load {
            buf: sfb_buf,
            row: sfb_row,
            col: sfb_col,
            width_bytes: sfb_w,
        } = &sfb_e
        else {
            return Err("block-scaled mma sfb must be a global load".to_string());
        };
        if *sfb_w != exp_scale_w
            || spec_buf_dtype(sfb_buf, spec) != Some(exp_scale_dt)
            || sfb_row.normalize_atomic(vars) != exp_sfb_row
            || sfb_col.normalize_atomic(vars) != exp_scale_col
        {
            return Err("block-scaled mma sfb coordinate/dtype/width mismatch".to_string());
        }
        let mk_ref = |b: String| AlgExpr::Load {
            buf: b,
            row: LinKey::const_val(0),
            col: LinKey::const_val(0),
            width_bytes: 0,
        };
        (
            AlgExpr::Dequant {
                codes: Box::new(mk_ref(a_buf)),
                scales: Box::new(mk_ref(sfa_buf.clone())),
                format: fmt,
                tensor_scale: None,
            },
            AlgExpr::Dequant {
                codes: Box::new(mk_ref(b_buf.clone())),
                scales: Box::new(mk_ref(sfb_buf.clone())),
                format: fmt,
                tensor_scale: None,
            },
        )
    } else {
        let expected_float_dt = match desc.kind {
            MmaKind::M16N8K16Bf16 => SpecDType::Bf16,
            MmaKind::M16N8K16F16 => SpecDType::F16,
            MmaKind::M16N8K64NvFp4 | MmaKind::M16N8K32MxFp8 => {
                return Err("unexpected block-scaled mma variant".to_string());
            }
        };
        if a_dtype != expected_float_dt || b_dtype != expected_float_dt {
            return Err("mma A/B buffer dtype disagrees with instruction".to_string());
        }
        (
            AlgExpr::Load {
                buf: a_buf,
                row: LinKey::const_val(0),
                col: LinKey::const_val(0),
                width_bytes: 0,
            },
            AlgExpr::Load {
                buf: b_buf.clone(),
                row: LinKey::const_val(0),
                col: LinKey::const_val(0),
                width_bytes: 0,
            },
        )
    };

    // 5. Inspect ALL 4 C accumulator registers (`c[0..4]`) and enforce strictly disjoint K-ranges.
    let c_exprs: Vec<AlgExpr> = c_items.iter().map(&eval_op).collect();
    let new_range = (k_base, k_base + k_tile_units);
    let k_ranges = if c_exprs.iter().all(|e| e.as_f32() == Some(0.0)) {
        let mut s = BTreeSet::new();
        s.insert(new_range);
        s
    } else {
        let AlgExpr::MmaAccFrag {
            lhs: c_lhs,
            rhs: c_rhs,
            m_base: c_m,
            n_base: c_n,
            k_ranges: prev_ranges,
            slot: 0,
        } = &c_exprs[0]
        else {
            return Err(
                "mma C accumulator registers are neither zero nor matching prior MmaAccFrag"
                    .to_string(),
            );
        };
        if c_lhs.as_ref() != &lhs_op
            || c_rhs.as_ref() != &rhs_op
            || c_m != &m_base
            || c_n != &n_base
        {
            return Err("mma C[0] accumulator tile/operands disagree with current mma".to_string());
        }
        for (idx, ce) in c_exprs.iter().enumerate() {
            match ce {
                AlgExpr::MmaAccFrag {
                    lhs,
                    rhs,
                    m_base: mb,
                    n_base: nb,
                    k_ranges: kr,
                    slot,
                } if lhs.as_ref() == &lhs_op
                    && rhs.as_ref() == &rhs_op
                    && mb == &m_base
                    && nb == &n_base
                    && kr == prev_ranges
                    && usize::from(*slot) == idx => {}
                _ => {
                    return Err(format!(
                        "mma C[{idx}] accumulator register corrupted or slot-mismatched"
                    ));
                }
            }
        }
        // Reject duplicate or overlapping K-ranges.
        if prev_ranges
            .iter()
            .any(|&(lo, hi)| !(new_range.1 <= lo || new_range.0 >= hi))
        {
            return Err("duplicate or overlapping MMA K-tile range".to_string());
        }
        let mut merged = prev_ranges.clone();
        merged.insert(new_range);
        merged
    };

    // 6. Produce distinct slot-tagged `MmaAccFrag` (`slot = 0..4`) for `d[0..4]`.
    Ok([0u8, 1, 2, 3].map(|slot| AlgExpr::MmaAccFrag {
        lhs: Box::new(lhs_op.clone()),
        rhs: Box::new(rhs_op.clone()),
        m_base: m_base.clone(),
        n_base: n_base.clone(),
        k_ranges: k_ranges.clone(),
        slot,
    }))
}
