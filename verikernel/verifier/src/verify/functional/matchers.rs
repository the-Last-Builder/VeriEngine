//! `OpSpec.math` expected-expression builder (with `visiting` cycle guard for self-referencing
//! `InOut` buffers) and algebraic node matchers (`Pointwise`, `Reduce`, `Contract`, `Dequant`,
//! `CausalConv1d`, `Gather`, and `InOut` `AtomicAdd`).

use super::algebra::{
    AlgExpr, BinOp, LinKey, ReduceAlg, UnOp, approx_f32, atomic_var_key, expr_equal_approx, mk_add,
    mk_div, mk_max, mk_min, mk_mul, mk_sub,
};
use crate::ptx::VarTable;
use crate::spec::{BufferAccess, OpSpec, ParamSpec, PointwiseOp, ReduceKind, TensorNode};
use std::collections::{BTreeMap, BTreeSet};

pub(super) enum MatchVerdict {
    Matched,
    Opaque(String),
    Mismatch(String),
}

pub(super) fn node_out_name(n: &TensorNode) -> &str {
    match n {
        TensorNode::Pointwise { out, .. }
        | TensorNode::Reduce { out, .. }
        | TensorNode::Contract { out, .. }
        | TensorNode::Dequant { out, .. }
        | TensorNode::Attention { out, .. }
        | TensorNode::CausalConv1d { out, .. }
        | TensorNode::Gather { out, .. } => out.as_str(),
    }
}

fn resolve_static_dim(tok: &str, spec: &OpSpec) -> Option<u64> {
    if let Ok(v) = tok.trim().parse::<u64>() {
        return Some(v);
    }
    spec.dims.get(tok.trim()).and_then(|b| b.eq)
}

fn infer_tensor_cols(
    name: &str,
    nodes_by_out: &BTreeMap<&str, &TensorNode>,
    spec: &OpSpec,
    depth: usize,
) -> Option<u64> {
    if depth > 16 {
        return None;
    }
    if let Some(w) = spec.params.iter().find_map(|p| match p {
        ParamSpec::Buffer {
            name: bn, shape, ..
        } if bn == name => shape.last().and_then(|t| resolve_static_dim(t, spec)),
        _ => None,
    }) {
        return Some(w);
    }
    match nodes_by_out.get(name)? {
        TensorNode::Pointwise { inputs, .. } => inputs
            .iter()
            .filter_map(|inp| infer_tensor_cols(inp, nodes_by_out, spec, depth + 1))
            .max(),
        _ => None,
    }
}

fn build_expected_at(
    name: &str,
    dst_row: &LinKey,
    dst_col: &LinKey,
    nodes_by_out: &BTreeMap<&str, &TensorNode>,
    spec: &OpSpec,
) -> AlgExpr {
    let mut visiting = BTreeSet::new();
    build_expected_at_inner(name, dst_row, dst_col, nodes_by_out, spec, &mut visiting)
}

fn build_expected_at_inner<'a>(
    name: &'a str,
    dst_row: &LinKey,
    dst_col: &LinKey,
    nodes_by_out: &BTreeMap<&'a str, &'a TensorNode>,
    spec: &'a OpSpec,
    visiting: &mut BTreeSet<&'a str>,
) -> AlgExpr {
    let make_leaf = || {
        let row = if is_single_row_broadcast_buf(name, spec) {
            LinKey::const_val(0)
        } else {
            dst_row.clone()
        };
        AlgExpr::Load {
            buf: name.to_string(),
            row,
            col: dst_col.clone(),
            width_bytes: 0,
        }
    };
    if visiting.contains(name) {
        // Self-referencing `InOut` buffer reads its pre-update input value.
        return make_leaf();
    }
    let Some(&node) = nodes_by_out.get(name) else {
        return make_leaf();
    };
    visiting.insert(name);
    let res = match node {
        TensorNode::Pointwise {
            func,
            inputs,
            const_f64,
            ..
        } => {
            let e0 = inputs
                .first()
                .map(|s| build_expected_at_inner(s, dst_row, dst_col, nodes_by_out, spec, visiting))
                .unwrap_or_else(|| AlgExpr::Opaque("missing input 0".to_string()));
            let e1 = inputs
                .get(1)
                .map(|s| build_expected_at_inner(s, dst_row, dst_col, nodes_by_out, spec, visiting))
                .unwrap_or_else(|| AlgExpr::Opaque("missing input 1".to_string()));
            match func {
                PointwiseOp::Add => mk_add(e0, e1),
                PointwiseOp::Sub => mk_sub(e0, e1),
                PointwiseOp::Mul => mk_mul(e0, e1),
                PointwiseOp::Div => mk_div(e0, e1),
                PointwiseOp::Max => mk_max(e0, e1),
                PointwiseOp::Min => mk_min(e0, e1),
                PointwiseOp::Rsqrt => AlgExpr::Unary(UnOp::Rsqrt, Box::new(e0)),
                PointwiseOp::Exp => AlgExpr::Unary(UnOp::Exp, Box::new(e0)),
                PointwiseOp::Tanh => AlgExpr::Unary(UnOp::Tanh, Box::new(e0)),
                PointwiseOp::Silu => AlgExpr::Unary(UnOp::Silu, Box::new(e0)),
                PointwiseOp::CastBf16 => AlgExpr::Unary(UnOp::CastBf16, Box::new(e0)),
                PointwiseOp::Scale => {
                    mk_mul(e0, AlgExpr::const_f32(const_f64.unwrap_or(1.0) as f32))
                }
                PointwiseOp::Softcap => {
                    let cap = const_f64.unwrap_or(1.0) as f32;
                    mk_mul(
                        AlgExpr::const_f32(cap),
                        AlgExpr::Unary(UnOp::Tanh, Box::new(mk_div(e0, AlgExpr::const_f32(cap)))),
                    )
                }
            }
        }
        TensorNode::Gather { table, indices, .. } => AlgExpr::Gather {
            table: table.clone(),
            indices: indices.clone(),
            row: dst_row.clone(),
            col: dst_col.clone(),
        },
        TensorNode::Reduce {
            input, kind, eps, ..
        } => {
            let base =
                build_expected_at_inner(input, dst_row, dst_col, nodes_by_out, spec, visiting);
            let width = infer_tensor_cols(input, nodes_by_out, spec, 0);
            let red = AlgExpr::Reduce {
                kind: match kind {
                    ReduceKind::Sum => ReduceAlg::Sum,
                    ReduceKind::Max => ReduceAlg::Max,
                    ReduceKind::MeanSq => ReduceAlg::MeanSq,
                },
                base: Box::new(base),
                reduced_var: None,
                width,
            };
            if matches!(kind, ReduceKind::MeanSq)
                && let Some(ep) = eps
            {
                mk_add(red, AlgExpr::const_f32(*ep as f32))
            } else {
                red
            }
        }
        TensorNode::Dequant {
            codes,
            scales,
            format,
            tensor_scale,
            ..
        } => AlgExpr::Dequant {
            codes: Box::new(AlgExpr::Load {
                buf: codes.clone(),
                row: LinKey::const_val(0),
                col: LinKey::const_val(0),
                width_bytes: 0,
            }),
            scales: Box::new(AlgExpr::Load {
                buf: scales.clone(),
                row: LinKey::const_val(0),
                col: LinKey::const_val(0),
                width_bytes: 0,
            }),
            format: *format,
            tensor_scale: tensor_scale.as_ref().map(|ts| {
                Box::new(AlgExpr::Load {
                    buf: ts.clone(),
                    row: LinKey::const_val(0),
                    col: LinKey::const_val(0),
                    width_bytes: 0,
                })
            }),
        },
        TensorNode::Contract { lhs, rhs, .. } => {
            let l = build_expected_at_inner(lhs, dst_row, dst_col, nodes_by_out, spec, visiting);
            let r = build_expected_at_inner(rhs, dst_row, dst_col, nodes_by_out, spec, visiting);
            AlgExpr::Contract {
                lhs: Box::new(l),
                rhs: Box::new(r),
            }
        }
        TensorNode::CausalConv1d {
            state_inout,
            input,
            weight,
            scale,
            ..
        } => AlgExpr::CausalConvOut {
            state: state_inout.clone(),
            input: input.clone(),
            weight: weight.clone(),
            scale_bits: (*scale as f32).to_bits(),
        },
        TensorNode::Attention { q, k, v, scale, .. } => AlgExpr::AttentionOut {
            q: q.clone(),
            k: k.clone(),
            v: v.clone(),
            scale_bits: (*scale as f32).to_bits(),
        },
    };
    visiting.remove(name);
    res
}

pub(super) fn check_stored_matches_node(
    actual: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    node: &TensorNode,
    nodes_by_out: &BTreeMap<&str, &TensorNode>,
    spec: &OpSpec,
    vars: &VarTable,
) -> MatchVerdict {
    if let Some(reason) = actual.has_opaque() {
        return MatchVerdict::Opaque(reason.to_string());
    }
    let expected = build_expected_at(node_out_name(node), dst_row, dst_col, nodes_by_out, spec);
    if alg_matches(actual, &expected, dst_row, dst_col, spec, vars) {
        MatchVerdict::Matched
    } else {
        MatchVerdict::Mismatch(format!("disagrees with OpSpec `{expected}`"))
    }
}

fn alg_matches(
    actual: &AlgExpr,
    expected: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    spec: &OpSpec,
    vars: &VarTable,
) -> bool {
    if expr_equal_approx(actual, expected) {
        return true;
    }
    match (actual, expected) {
        (AlgExpr::ConstF32(a), AlgExpr::ConstF32(b)) => {
            approx_f32(f32::from_bits(*a), f32::from_bits(*b))
        }
        (AlgExpr::Unary(o1, a1), AlgExpr::Unary(o2, a2)) => {
            o1 == o2 && alg_matches(a1, a2, dst_row, dst_col, spec, vars)
        }
        (AlgExpr::Binary(o1, a1, b1), AlgExpr::Binary(o2, a2, b2)) if o1 == o2 => match o1 {
            BinOp::Add | BinOp::Mul | BinOp::Max | BinOp::Min => {
                (alg_matches(a1, a2, dst_row, dst_col, spec, vars)
                    && alg_matches(b1, b2, dst_row, dst_col, spec, vars))
                    || (alg_matches(a1, b2, dst_row, dst_col, spec, vars)
                        && alg_matches(b1, a2, dst_row, dst_col, spec, vars))
            }
            BinOp::Sub | BinOp::Div => {
                alg_matches(a1, a2, dst_row, dst_col, spec, vars)
                    && alg_matches(b1, b2, dst_row, dst_col, spec, vars)
            }
        },
        // Full `PartialReduce` promotes to `Reduce` ONLY when `covered_mask == width - 1`
        // AND the reduced base indexes unit-stride along the bound reduction variable.
        (
            AlgExpr::PartialReduce {
                kind: k1,
                base: a_base,
                reduced_var,
                covered_mask,
            },
            AlgExpr::Reduce {
                kind: k2,
                base: e_base,
                width: Some(w),
                ..
            },
        ) if k1 == k2 && w.is_power_of_two() && u64::from(*covered_mask) == *w - 1 => {
            let Some(rv) = reduced_var else {
                return false;
            };
            let basis = LinKey::var(*rv).normalize_atomic(vars);
            match_reduced_base(a_base, e_base, &basis, dst_row, vars)
        }
        (
            AlgExpr::Reduce {
                kind: k1,
                base: a_base,
                reduced_var,
                width: aw,
            },
            AlgExpr::Reduce {
                kind: k2,
                base: e_base,
                width: ew,
                ..
            },
        ) if k1 == k2 => {
            let width_ok = match (aw, ew) {
                (Some(a), Some(e)) => a == e,
                (None, None) => true,
                _ => false,
            };
            let Some(rv) = reduced_var else {
                return false;
            };
            let basis = LinKey::var(*rv).normalize_atomic(vars);
            width_ok && match_reduced_base(a_base, e_base, &basis, dst_row, vars)
        }
        // `MeanSq`: requires EXACT `1.0 / width` (no arbitrary `(0, 1]` constant)
        // AND exact unit-stride reduction along the bound lane/thread/loop variable.
        (
            AlgExpr::Binary(BinOp::Mul, lhs, rhs),
            AlgExpr::Reduce {
                kind: ReduceAlg::MeanSq,
                base: e_base,
                width: Some(w),
                ..
            },
        ) => {
            let inv_w = 1.0_f32 / (*w as f32);
            let check = |sum_e: &AlgExpr, scale_e: &AlgExpr| {
                scale_e.as_f32().is_some_and(|c| approx_f32(c, inv_w))
                    && matches_sum_of_squares(sum_e, e_base, dst_row, *w, vars)
            };
            check(lhs, rhs) || check(rhs, lhs)
        }
        // Loop-based FMA contraction matching exact `transpose_rhs`.
        (AlgExpr::Contract { lhs: al, rhs: ar }, AlgExpr::Contract { lhs: el, rhs: er }) => {
            extract_contract_k(al, ar, el, er, dst_row, dst_col, spec).is_some()
        }
        // Coordinate-exact MMA accumulator fragment verifying slot `(dst_row, dst_col)`,
        // disjoint contiguous K-tile cover `[0, K)`, and `transpose_rhs == true`.
        (
            AlgExpr::MmaAccFrag {
                lhs: al,
                rhs: ar,
                m_base,
                n_base,
                k_ranges,
                slot,
            },
            AlgExpr::Contract { lhs: el, rhs: er },
        ) => match_mma_acc_contract(
            al, ar, m_base, n_base, k_ranges, *slot, el, er, dst_row, dst_col, spec, vars,
        ),
        // `(mma_tile) * tensor_scale` for NVFP4 global tensor scale (checking exact `[0, 0]` load).
        (AlgExpr::Binary(BinOp::Mul, a, b), AlgExpr::Contract { lhs: el, rhs: er }) => {
            match_scaled_mma_contract(a, b, el, er, dst_row, dst_col, spec, vars)
                || match_scaled_mma_contract(b, a, el, er, dst_row, dst_col, spec, vars)
        }
        // Warp butterfly GEMV contraction (`PartialReduce(Sum, lhs * rhs, mask = K - 1)`).
        (
            AlgExpr::PartialReduce {
                kind: ReduceAlg::Sum,
                base,
                covered_mask,
                ..
            },
            AlgExpr::Contract { lhs: el, rhs: er },
        ) => match_warp_contract(base, *covered_mask, el, er, dst_row, dst_col, spec, vars),
        // 2-CTA Split-K Cluster DSMEM GEMV contraction (`half_sum[0..K/2] + half_sum[K/2..K]`).
        (AlgExpr::Binary(BinOp::Add, h0, h1), AlgExpr::Contract { lhs: el, rhs: er }) => {
            match_split_k_contract(h0, h1, el, er, dst_row, dst_col, spec, vars)
        }
        // `InOut` global `atom.add` / `red.add`: matches `buf[r, c] + delta` on an `InOut` buffer.
        (
            AlgExpr::AtomicAdd {
                buf, row, col, val, ..
            },
            AlgExpr::Binary(BinOp::Add, lhs, rhs),
        ) if is_inout_buf(buf, spec) && row == dst_row && col == dst_col => {
            let check = |load_cand: &AlgExpr, delta_cand: &AlgExpr| {
                matches!(
                    load_cand,
                    AlgExpr::Load { buf: lb, row: lr, col: lc, .. }
                        if lb == buf && lr == dst_row && lc == dst_col
                ) && alg_matches(val, delta_cand, dst_row, dst_col, spec, vars)
            };
            check(lhs, rhs) || check(rhs, lhs)
        }
        // `InOut` global `atom.add` / `red.add` implementing a parallel `Reduce::Sum`.
        (
            AlgExpr::AtomicAdd {
                buf, row, col, val, ..
            },
            AlgExpr::Reduce {
                kind: ReduceAlg::Sum,
                base: e_base,
                width: Some(w),
                ..
            },
        ) if is_inout_buf(buf, spec) && row == dst_row && col == dst_col => {
            match_atomic_reduce_sum(val, e_base, dst_row, *w, vars)
        }
        // `CausalConv1d`: verify exact tap sum + scale combining `state`, `input`, `weight` (handling guarded `pos >= 1` / `slot != 0` `Select`).
        (
            actual_e,
            AlgExpr::CausalConvOut {
                state,
                input,
                weight,
                scale_bits,
            },
        ) => match_causal_conv_strict(
            actual_e,
            state,
            input,
            weight,
            f32::from_bits(*scale_bits),
            dst_row,
            dst_col,
        ),
        _ => false,
    }
}

fn is_inout_buf(name: &str, spec: &OpSpec) -> bool {
    spec.params.iter().any(|p| {
        matches!(
            p,
            ParamSpec::Buffer {
                name: bn,
                access: BufferAccess::InOut,
                ..
            } if bn == name
        )
    })
}

fn match_atomic_reduce_sum(
    val: &AlgExpr,
    e_base: &AlgExpr,
    dst_row: &LinKey,
    w: u64,
    vars: &VarTable,
) -> bool {
    let target_max = i64::try_from(w.saturating_sub(1)).ok();
    for v in vars.all() {
        if v.is_coord && v.min_val == Some(0) && v.max_val == target_max {
            let basis = LinKey::var(v.id).normalize_atomic(vars);
            if match_reduced_base(val, e_base, &basis, dst_row, vars) {
                return true;
            }
        }
    }
    if let AlgExpr::PartialReduce {
        kind: ReduceAlg::Sum,
        base,
        reduced_var: Some(rv),
        covered_mask,
    } = val
    {
        let sub_w = u64::from(*covered_mask).saturating_add(1);
        if sub_w.is_power_of_two() && w.is_multiple_of(sub_w) {
            let outer_w = w / sub_w;
            let rv_basis = LinKey::var(*rv).normalize_atomic(vars);
            for v in vars.all() {
                if v.is_coord
                    && v.min_val == Some(0)
                    && v.max_val == i64::try_from(outer_w.saturating_sub(1)).ok()
                {
                    let combined = LinKey::var(v.id)
                        .normalize_atomic(vars)
                        .scale(sub_w as i64)
                        .add(&rv_basis);
                    if match_reduced_base(base, e_base, &combined, dst_row, vars) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn match_reduced_base(
    actual_base: &AlgExpr,
    expected_base: &AlgExpr,
    basis_norm: &LinKey,
    dst_row: &LinKey,
    vars: &VarTable,
) -> bool {
    match (actual_base, expected_base) {
        (
            AlgExpr::Load {
                buf: ab,
                row: ar,
                col: ac,
                ..
            },
            AlgExpr::Load { buf: eb, .. },
        ) => {
            let col_ok = ac.normalize_atomic(vars).sub(basis_norm).as_const() == Some(0);
            ab == eb && ar == dst_row && col_ok
        }
        (AlgExpr::Binary(o1, a1, b1), AlgExpr::Binary(o2, a2, b2)) if o1 == o2 => {
            match_reduced_base(a1, a2, basis_norm, dst_row, vars)
                && match_reduced_base(b1, b2, basis_norm, dst_row, vars)
        }
        (AlgExpr::Unary(o1, a1), AlgExpr::Unary(o2, a2)) if o1 == o2 => {
            match_reduced_base(a1, a2, basis_norm, dst_row, vars)
        }
        _ => false,
    }
}

fn matches_sum_of_squares(
    sum_e: &AlgExpr,
    target_base: &AlgExpr,
    dst_row: &LinKey,
    w: u64,
    vars: &VarTable,
) -> bool {
    let (inner, rv) = match sum_e {
        AlgExpr::PartialReduce {
            kind: ReduceAlg::Sum,
            base,
            reduced_var: Some(rv),
            covered_mask,
        } if w.is_power_of_two() && u64::from(*covered_mask) == w - 1 => (base.as_ref(), *rv),
        AlgExpr::Reduce {
            kind: ReduceAlg::Sum,
            base,
            reduced_var: Some(rv),
            width: Some(aw),
        } if *aw == w => (base.as_ref(), *rv),
        _ => return false,
    };
    let AlgExpr::Binary(BinOp::Mul, a, b) = inner else {
        return false;
    };
    let basis = LinKey::var(rv).normalize_atomic(vars);
    expr_equal_approx(a, b) && match_reduced_base(a, target_base, &basis, dst_row, vars)
}

fn match_mma_side(actual: &AlgExpr, expected: &AlgExpr) -> bool {
    match (actual, expected) {
        (AlgExpr::Load { buf: a, .. }, AlgExpr::Load { buf: e, .. }) => a == e,
        (
            AlgExpr::Dequant {
                codes: ac,
                scales: as_,
                format: af,
                tensor_scale: ats,
            },
            AlgExpr::Dequant {
                codes: ec,
                scales: es,
                format: ef,
                tensor_scale: ets,
            },
        ) => {
            af == ef
                && match_mma_side(ac, ec)
                && match_mma_side(as_, es)
                && match (ats, ets) {
                    (None, None) => true,
                    (Some(x), Some(y)) => match_mma_side(x, y),
                    _ => false,
                }
        }
        _ => false,
    }
}

fn is_single_row_broadcast_buf(name: &str, spec: &OpSpec) -> bool {
    spec.params.iter().any(|p| match p {
        ParamSpec::Buffer {
            name: bn, shape, ..
        } if bn == name => {
            shape.len() == 1
                || (shape.len() == 2
                    && shape.first().and_then(|t| resolve_static_dim(t, spec)) == Some(1))
        }
        _ => false,
    })
}

fn contract_k_width(el: &AlgExpr, spec: &OpSpec) -> Option<u64> {
    let buf = match el {
        AlgExpr::Load { buf, .. } => buf.as_str(),
        AlgExpr::Dequant { codes, .. } => match codes.as_ref() {
            AlgExpr::Load { buf, .. } => buf.as_str(),
            _ => return None,
        },
        _ => return None,
    };
    spec.params.iter().find_map(|p| match p {
        ParamSpec::Buffer {
            name: bn, shape, ..
        } if bn == buf => shape.last().and_then(|t| resolve_static_dim(t, spec)),
        _ => None,
    })
}

fn k_ranges_cover_exact(ranges: &BTreeSet<(i64, i64)>, expected_k: i64) -> bool {
    if expected_k <= 0 || ranges.is_empty() {
        return false;
    }
    let mut cursor = 0i64;
    for &(lo, hi) in ranges {
        if lo != cursor || hi <= lo {
            return false;
        }
        cursor = hi;
    }
    cursor == expected_k
}

#[allow(clippy::too_many_arguments)]
fn match_mma_acc_contract(
    al: &AlgExpr,
    ar: &AlgExpr,
    m_base: &LinKey,
    n_base: &LinKey,
    k_ranges: &BTreeSet<(i64, i64)>,
    slot: u8,
    el: &AlgExpr,
    er: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    spec: &OpSpec,
    vars: &VarTable,
) -> bool {
    let transpose_rhs = spec
        .math
        .iter()
        .find_map(|n| match n {
            TensorNode::Contract { transpose_rhs, .. } => Some(*transpose_rhs),
            _ => None,
        })
        .unwrap_or(false);
    if !transpose_rhs || slot >= 4 {
        return false;
    }
    if !match_mma_side(al, el) || !match_mma_side(ar, er) {
        return false;
    }
    let Some(k_units) = contract_k_width(el, spec).and_then(|k| i64::try_from(k).ok()) else {
        return false;
    };
    if !k_ranges_cover_exact(k_ranges, k_units) {
        return false;
    }
    let Some(gid) = atomic_var_key(vars, "lane_group") else {
        return false;
    };
    let Some(b1) = atomic_var_key(vars, "lane_bit1") else {
        return false;
    };
    let Some(b0) = atomic_var_key(vars, "lane_bit0") else {
        return false;
    };
    let tid4 = b1.scale(2).add(&b0);
    let exp_row = m_base
        .normalize_atomic(vars)
        .add(&gid)
        .add_const(if slot >= 2 { 8 } else { 0 });
    let exp_col = n_base
        .normalize_atomic(vars)
        .add(&tid4.scale(2))
        .add_const(i64::from(slot % 2));
    dst_row.normalize_atomic(vars) == exp_row && dst_col.normalize_atomic(vars) == exp_col
}

#[allow(clippy::too_many_arguments)]
fn match_scaled_mma_contract(
    cand: &AlgExpr,
    scale_cand: &AlgExpr,
    el: &AlgExpr,
    er: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    spec: &OpSpec,
    vars: &VarTable,
) -> bool {
    let AlgExpr::MmaAccFrag {
        lhs: al,
        rhs: ar,
        m_base,
        n_base,
        k_ranges,
        slot,
    } = cand
    else {
        return false;
    };
    let AlgExpr::Load {
        buf: ts_buf,
        row: ts_row,
        col: ts_col,
        width_bytes: ts_w,
    } = scale_cand
    else {
        return false;
    };
    if *ts_w != 4 || ts_row.as_const() != Some(0) || ts_col.as_const() != Some(0) {
        return false;
    }
    let check_side = |e_side: &AlgExpr, is_lhs: bool| {
        if let AlgExpr::Dequant {
            codes,
            scales,
            format,
            tensor_scale: Some(ts),
        } = e_side
            && matches!(ts.as_ref(), AlgExpr::Load { buf, .. } if buf == ts_buf)
        {
            let stripped = AlgExpr::Dequant {
                codes: codes.clone(),
                scales: scales.clone(),
                format: *format,
                tensor_scale: None,
            };
            let (new_el, new_er) = if is_lhs {
                (&stripped, er)
            } else {
                (el, &stripped)
            };
            return match_mma_acc_contract(
                al, ar, m_base, n_base, k_ranges, *slot, new_el, new_er, dst_row, dst_col, spec,
                vars,
            );
        }
        false
    };
    check_side(el, true) || check_side(er, false)
}

#[allow(clippy::too_many_arguments)]
fn match_warp_contract(
    base: &AlgExpr,
    covered_mask: u32,
    el: &AlgExpr,
    er: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    spec: &OpSpec,
    vars: &VarTable,
) -> bool {
    let width = u64::from(covered_mask).saturating_add(1);
    if !width.is_power_of_two() || contract_k_width(el, spec) != Some(width) {
        return false;
    }
    let AlgExpr::Binary(BinOp::Mul, al, ar) = base else {
        return false;
    };
    let Some(k_col) = extract_contract_k(al, ar, el, er, dst_row, dst_col, spec) else {
        return false;
    };
    let Some(lane_basis) = atomic_var_key(vars, "laneid") else {
        return false;
    };
    k_col.normalize_atomic(vars).sub(&lane_basis).as_const() == Some(0)
}

#[allow(clippy::too_many_arguments)]
fn match_split_k_contract(
    h0: &AlgExpr,
    h1: &AlgExpr,
    el: &AlgExpr,
    er: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    spec: &OpSpec,
    vars: &VarTable,
) -> bool {
    let (
        AlgExpr::PartialReduce {
            kind: ReduceAlg::Sum,
            base: b0,
            covered_mask: m0,
            ..
        },
        AlgExpr::PartialReduce {
            kind: ReduceAlg::Sum,
            base: b1,
            covered_mask: m1,
            ..
        },
    ) = (h0, h1)
    else {
        return false;
    };
    if m0 != m1 {
        return false;
    }
    let half_k = u64::from(*m0).saturating_add(1);
    if !half_k.is_power_of_two() || contract_k_width(el, spec) != Some(half_k.saturating_mul(2)) {
        return false;
    }
    let (AlgExpr::Binary(BinOp::Mul, a0l, a0r), AlgExpr::Binary(BinOp::Mul, a1l, a1r)) =
        (b0.as_ref(), b1.as_ref())
    else {
        return false;
    };
    let Some(lane_basis) = atomic_var_key(vars, "laneid") else {
        return false;
    };
    let (Some(k0), Some(k1)) = (
        extract_contract_k(a0l, a0r, el, er, dst_row, dst_col, spec),
        extract_contract_k(a1l, a1r, el, er, dst_row, dst_col, spec),
    ) else {
        return false;
    };
    // Require exact unit-stride lane indexing with disjoint half-K offsets `{0, half_k}`.
    let Some(o0) = k0.normalize_atomic(vars).sub(&lane_basis).as_const() else {
        return false;
    };
    let Some(o1) = k1.normalize_atomic(vars).sub(&lane_basis).as_const() else {
        return false;
    };
    let hk = half_k as i64;
    (o0 == 0 && o1 == hk) || (o0 == hk && o1 == 0)
}

fn extract_contract_k(
    al: &AlgExpr,
    ar: &AlgExpr,
    el: &AlgExpr,
    er: &AlgExpr,
    dst_row: &LinKey,
    dst_col: &LinKey,
    spec: &OpSpec,
) -> Option<LinKey> {
    let transpose_rhs = spec
        .math
        .iter()
        .find_map(|n| match n {
            TensorNode::Contract { transpose_rhs, .. } => Some(*transpose_rhs),
            _ => None,
        })
        .unwrap_or(false);
    let check_pair = |lhs_a: &AlgExpr, rhs_a: &AlgExpr| -> Option<LinKey> {
        let (
            AlgExpr::Load {
                buf: lb,
                row: lr,
                col: lc,
                ..
            },
            AlgExpr::Load {
                buf: rb,
                row: rr,
                col: rc,
                ..
            },
            AlgExpr::Load { buf: elb, .. },
            AlgExpr::Load { buf: erb, .. },
        ) = (lhs_a, rhs_a, el, er)
        else {
            return None;
        };
        if lb != elb || rb != erb || lr != dst_row {
            return None;
        }
        let ok = if transpose_rhs {
            rr == dst_col && rc == lc
        } else {
            rc == dst_col && rr == lc
        };
        ok.then(|| lc.clone())
    };
    check_pair(al, ar).or_else(|| check_pair(ar, al))
}

/// Strictly verifies a `CausalConv1d` tap-sum expression: must be a weighted sum of
/// `weight[col, hist] * input[row, col]` plus history tap(s) `weight[col, k] * state[slot, col]`
/// (guarded by `Select` on `pos`/`slot`), multiplied by `scale` when `scale != 1.0`.
fn match_causal_conv_strict(
    actual: &AlgExpr,
    state_name: &str,
    input_name: &str,
    weight_name: &str,
    expected_scale: f32,
    dst_row: &LinKey,
    dst_col: &LinKey,
) -> bool {
    // Strip outer `* scale` if `scale != 1.0`.
    let core = if approx_f32(expected_scale, 1.0) {
        actual
    } else {
        match actual {
            AlgExpr::Binary(BinOp::Mul, a, b) => {
                if a.as_f32().is_some_and(|c| approx_f32(c, expected_scale)) {
                    b.as_ref()
                } else if b.as_f32().is_some_and(|c| approx_f32(c, expected_scale)) {
                    a.as_ref()
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    };

    // Flatten additive terms and require BOTH:
    // (1) current-token tap `weight[dst_col, *] * input[dst_row, dst_col]`
    // (2) history tap `weight[dst_col, *] * state[slot, dst_col]` (optionally wrapped in a zero-pad `Select`).
    let mut terms = Vec::new();
    collect_add_terms(core, &mut terms);
    let mut has_cur_tap = false;
    let mut has_hist_tap = false;

    for term in terms {
        let unwrapped = unwrap_zero_select(term);
        if let AlgExpr::Binary(BinOp::Mul, a, b) = unwrapped {
            let check_tap = |w: &AlgExpr, v: &AlgExpr| {
                let w_ok = matches!(w, AlgExpr::Load { buf, row, .. } if buf == weight_name && row == dst_col);
                if !w_ok {
                    return (false, false);
                }
                let v_unw = unwrap_zero_select(v);
                let cur = matches!(v_unw, AlgExpr::Load { buf, row, col, .. } if buf == input_name && row == dst_row && col == dst_col);
                let hist = matches!(
                    v_unw,
                    AlgExpr::Load { buf, col, .. } | AlgExpr::Gather { table: buf, col, .. }
                        if buf == state_name && col == dst_col
                );
                (cur, hist)
            };
            let (c1, h1) = check_tap(a, b);
            let (c2, h2) = check_tap(b, a);
            has_cur_tap |= c1 || c2;
            has_hist_tap |= h1 || h2;
        }
    }
    has_cur_tap && has_hist_tap
}

fn collect_add_terms<'a>(e: &'a AlgExpr, out: &mut Vec<&'a AlgExpr>) {
    match e {
        AlgExpr::Binary(BinOp::Add, a, b) => {
            collect_add_terms(a, out);
            collect_add_terms(b, out);
        }
        AlgExpr::Select { t_val, f_val, .. } => {
            // If a branch adds history tap conditionally (`slot != 0 ? (cur + hist) : cur`), inspect the active branch.
            if matches!(f_val.as_f32(), Some(v) if v == 0.0) {
                collect_add_terms(t_val, out);
            } else if matches!(t_val.as_f32(), Some(v) if v == 0.0) {
                collect_add_terms(f_val, out);
            } else {
                collect_add_terms(t_val, out);
                collect_add_terms(f_val, out);
            }
        }
        other => out.push(other),
    }
}

fn unwrap_zero_select(e: &AlgExpr) -> &AlgExpr {
    match e {
        AlgExpr::Select { t_val, f_val, .. } => {
            if f_val.as_f32() == Some(0.0) {
                unwrap_zero_select(t_val)
            } else if t_val.as_f32() == Some(0.0) {
                unwrap_zero_select(f_val)
            } else {
                e
            }
        }
        _ => e,
    }
}
