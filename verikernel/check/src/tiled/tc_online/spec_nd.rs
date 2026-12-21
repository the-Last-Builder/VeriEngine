//! Top-level 4D `[B, H, S, D]` (`D in {64, 128}`) causal online `OpSpec`
//! extractor certifying `TcOnlineSpec::valid(s)`.
use super::spec_nd_cert::*;
use super::spec_nd_match::*;
pub use super::spec_nd_types::*;
use crate::tiled::online::spec_domain::*;
use verimath_check::model_proofs::number::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_check::model_proofs::rounding::*;
use verimath_check::numerics::policy::valid_policies;
use verimath_check::numerics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{
    Access, BinaryOp, Expr, Extent, Mode, OpSpec, Storage, TolerancePolicy, UnaryOp,
};
use verimath_model::CoreDy;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

struct Buf4dGeo {
    batch: u64,
    heads: u32,
    kv_heads: u32,
    per_group: u32,
    seq_len: u64,
    feat_dim: u32,
    out_buf: u32,
    out_dtype: Storage,
}

fn check_buffers_4d(s: &OpSpec) -> (out: Option<Buf4dGeo>)
    ensures
        out is Some ==> {
            let g = out->Some_0;
            &&& s.domain.buffers@.len() == 4
            &&& s.math.outputs@.len() == 1
            &&& s.math.outputs@[0].target == g.out_buf
            &&& (g.out_buf as int) < 4
            &&& (g.out_dtype is Bf16 || g.out_dtype is F32)
            &&& (g.feat_dim == 64 || g.feat_dim == 128)
            &&& 0 < g.batch <= u32::MAX as u64 && 0 < g.seq_len <= 4096
            &&& g.heads > 0 && g.kv_heads > 0 && g.per_group > 0
            &&& g.heads as int == (g.kv_heads as int) * (g.per_group as int)
            &&& s.domain.buffers@[g.out_buf as int].dtype == g.out_dtype
            &&& s.domain.buffers@[g.out_buf as int].shape@ == seq![
                Extent::Const { val: g.batch },
                Extent::Const { val: g.heads as u64 },
                Extent::Const { val: g.seq_len },
                Extent::Const { val: g.feat_dim as u64 },
            ]
        },
{
    if s.domain.buffers.len() != 4 || s.math.outputs.len() != 1 {
        return None;
    }
    let out_buf = s.math.outputs[0].target;
    if out_buf as usize >= 4 {
        return None;
    }
    let ob = &s.domain.buffers[out_buf as usize];
    if !matches!(ob.dtype, Storage::Bf16 | Storage::F32) || ob.shape.len() != 4 {
        return None;
    }
    let (
        Extent::Const { val: batch },
        Extent::Const { val: h64 },
        Extent::Const { val: seq_len },
        Extent::Const { val: d64 },
    ) = (&ob.shape[0], &ob.shape[1], &ob.shape[2], &ob.shape[3]) else {
        return None;
    };
    let (batch, h64, seq_len, d64) = (*batch, *h64, *seq_len, *d64);
    if batch == 0 || batch > u32::MAX as u64 || h64 == 0 || h64 > u32::MAX as u64 || seq_len == 0
        || seq_len > 4096 || (d64 != 64 && d64 != 128) {
        return None;
    }
    let heads = h64 as u32;
    let feat_dim = d64 as u32;
    let kv_b_idx: usize = if out_buf == 1 {
        2
    } else {
        1
    };
    let kb = &s.domain.buffers[kv_b_idx];
    if kb.shape.len() != 4 {
        return None;
    }
    let Extent::Const { val: kv64 } = &kb.shape[1] else { return None };
    let kv64 = *kv64;
    if kv64 == 0 || kv64 > h64 || h64 % kv64 != 0 {
        return None;
    }
    let kv_heads = kv64 as u32;
    let per_group = (h64 / kv64) as u32;
    proof {
        lemma_fundamental_div_mod(h64 as int, kv64 as int);
        assert(per_group > 0 && heads as int == (kv_heads as int) * (per_group as int))
            by (nonlinear_arith)
            requires
                0 < kv64 <= h64 <= u32::MAX as u64,
                heads == h64 as u32 && kv_heads == kv64 as u32,
                per_group == (h64 / kv64) as u32,
                h64 as int == (kv64 as int) * ((h64 as int) / (kv64 as int)) + (h64 as int) % (
                kv64 as int),
                (h64 as int) % (kv64 as int) == 0,
        ;
        assert(ob.shape@ =~= seq![
            Extent::Const { val: batch },
            Extent::Const { val: heads as u64 },
            Extent::Const { val: seq_len },
            Extent::Const { val: feat_dim as u64 },
        ]);
    }
    Some(
        Buf4dGeo {
            batch,
            heads,
            kv_heads,
            per_group,
            seq_len,
            feat_dim,
            out_buf,
            out_dtype: ob.dtype,
        },
    )
}

/// Extract and formally certify a 4D causal online rescaled-monoid `OpSpec`
/// (`feat_dim in {64, 128}`, `0 < seq_len <= 4096`).
pub(crate) fn extract_tc_online_spec(s: &OpSpec) -> (out: Option<TcOnlineSpec>)
    ensures
        out is Some ==> out->Some_0.valid(s),
{
    if !s.domain.constraints.is_empty() || !s.domain.scalars.is_empty()
        || !matches!(s.numerics.mode, Mode::ExactAlgebraic) || !check_graph_ordered_nd(
        &s.math.nodes,
    ) || s.effects.access.len() != 4 || s.effects.null_slot_protected.len() != 4
        || s.numerics.output_tolerance.len() != 4 {
        return None;
    }
    let dims_w = check_dims_witness(&s.domain.dims)?;
    let Buf4dGeo { batch, heads, kv_heads, per_group, seq_len, feat_dim, out_buf, out_dtype } =
        check_buffers_4d(s)?;
    if !matches!(s.effects.access[out_buf as usize], Access::Out)
        || s.effects.null_slot_protected[out_buf as usize] {
        return None;
    }
    let mut bi: usize = 0;
    while bi < 4
        invariant
            0 <= bi <= 4,
            s.domain.buffers@.len() == 4,
            s.effects.access@.len() == 4,
            s.effects.null_slot_protected@.len() == 4,
            (out_buf as int) < 4,
            out_dtype is Bf16 || out_dtype is F32,
            s.domain.buffers@[out_buf as int].dtype == out_dtype,
            forall|k: int|
                0 <= k < bi ==> {
                    let buf = #[trigger] s.domain.buffers@[k];
                    &&& buf.elem_invariant is None
                    &&& buf.shape@.len() == 4
                    &&& !s.effects.null_slot_protected@[k]
                    &&& (buf.dtype is Bf16 || buf.dtype is F32)
                    &&& (k == out_buf as int ==> buf.value_range is None)
                    &&& (k != out_buf as int ==> s.effects.access@[k] == Access::In && buf.dtype
                        == Storage::Bf16 && unit_range_with_zero(buf.value_range))
                    &&& (forall|a: int|
                        0 <= a < 4 ==> match #[trigger] buf.shape@[a] {
                            Extent::Const { val } => 0 < val <= u32::MAX as u64,
                            _ => false,
                        })
                },
        decreases 4 - bi,
    {
        if s.domain.buffers[bi].elem_invariant.is_some() || s.domain.buffers[bi].shape.len() != 4
            || s.effects.null_slot_protected[bi] {
            return None;
        }
        let mut ax: usize = 0;
        while ax < 4
            invariant
                0 <= ax <= 4,
                bi < 4 && s.domain.buffers@.len() == 4 && s.domain.buffers@[bi as int].shape@.len()
                    == 4,
                forall|a: int|
                    0 <= a < ax ==> match #[trigger] s.domain.buffers@[bi as int].shape@[a] {
                        Extent::Const { val } => 0 < val <= u32::MAX as u64,
                        _ => false,
                    },
            decreases 4 - ax,
        {
            match &s.domain.buffers[bi].shape[ax] {
                Extent::Const { val } if *val > 0 && *val <= u32::MAX as u64 => {},
                _ => return None,
            }
            ax = ax + 1;
        }
        if bi == out_buf as usize {
            if s.domain.buffers[bi].value_range.is_some() {
                return None;
            }
        } else {
            if !matches!(s.effects.access[bi], Access::In)
                || !matches!(s.domain.buffers[bi].dtype, Storage::Bf16) || !check_unit_range(
                s.domain.buffers[bi].value_range,
            ) {
                return None;
            }
        }
        bi = bi + 1;
    }
    if !valid_policies(s) {
        return None;
    }
    let policy = match s.numerics.output_tolerance[out_buf as usize] {
        Some(p) => p,
        None => s.numerics.default_tolerance?,
    };
    let TolerancePolicy::Bounded { abs_tol, rel_tol, scale } = policy else { return None };
    let z = CoreDy { m: 0, e: 0 };
    if !dy_le(z, abs_tol) || !dy_le(z, rel_tol) {
        return None;
    }
    let nodes = &s.math.nodes;
    let root = s.math.outputs[0].body;
    let (num_fold, mass_fold) = match_bin_nd(nodes, root, BinaryOp::Div)?;
    let (
        Some(Expr::Fold { init: ni, lo: nl, hi: s_hi_num, step: num_step }),
        Some(Expr::Fold { init: mi, lo: ml, hi: s_hi_mass, step: mass_step }),
    ) = (expr_get_nd(nodes, num_fold), expr_get_nd(nodes, mass_fold)) else {
        return None;
    };
    if !matches!(expr_get_nd(nodes, *ni), Some(Expr::RealLit { real_val }) if real_val.m == 0 && real_val.e == 0)
        || !matches!(expr_get_nd(nodes, *nl), Some(Expr::IntLit { int_val: 0 }))
        || !check_const_or_len(nodes, *s_hi_num, seq_len, out_buf, 2)
        || !matches!(expr_get_nd(nodes, *mi), Some(Expr::RealLit { real_val }) if real_val.m == 0 && real_val.e == 0)
        || !matches!(expr_get_nd(nodes, *ml), Some(Expr::IntLit { int_val: 0 }))
        || !check_const_or_len(nodes, *s_hi_mass, seq_len, out_buf, 2) {
        return None;
    }
    let (num_acc, num_term) = match_bin_nd(nodes, *num_step, BinaryOp::Add)?;
    let (mass_acc, weight_id) = match_bin_nd(nodes, *mass_step, BinaryOp::Add)?;
    let (nw, v_read) = match_bin_nd(nodes, num_term, BinaryOp::Mul)?;
    if !matches!(expr_get_nd(nodes, num_acc), Some(Expr::Local { depth: 1 }))
        || !matches!(expr_get_nd(nodes, mass_acc), Some(Expr::Local { depth: 1 })) || nw.node
        != weight_id.node || nw.output != weight_id.output {
        return None;
    }
    let Some(Expr::Read { buf: v_buf, index: v_idx }) = expr_get_nd(nodes, v_read) else {
        return None;
    };
    let Some(Expr::If { cond: mask_cond, then_expr: zero_w, else_expr: exp_id }) = expr_get_nd(
        nodes,
        weight_id,
    ) else {
        return None;
    };
    if !matches!(expr_get_nd(nodes, *zero_w), Some(Expr::RealLit { real_val }) if real_val.m == 0 && real_val.e == 0) {
        return None;
    }
    let (mask_gt, i_coord, j_outer) = match expr_get_nd(nodes, *mask_cond) {
        Some(
            Expr::Binary { binary_op: BinaryOp::Gt, lhs, rhs },
        ) if matches!(expr_get_nd(nodes, *lhs), Some(Expr::Local { depth: 0 }))
            && matches!(expr_get_nd(nodes, *rhs), Some(Expr::Coord { axis: 2 })) => (
            true,
            *rhs,
            *lhs,
        ),
        Some(
            Expr::Binary { binary_op: BinaryOp::Lt, lhs, rhs },
        ) if matches!(expr_get_nd(nodes, *lhs), Some(Expr::Coord { axis: 2 }))
            && matches!(expr_get_nd(nodes, *rhs), Some(Expr::Local { depth: 0 })) => (
            false,
            *lhs,
            *rhs,
        ),
        _ => return None,
    };
    let Some(Expr::Unary { unary_op: UnaryOp::Exp, arg: score_id }) = expr_get_nd(
        nodes,
        *exp_id,
    ) else {
        return None;
    };
    let (dot_id, div_id) = match_bin_nd(nodes, *score_id, BinaryOp::Div)?;
    let Some(Expr::Unary { unary_op: UnaryOp::Sqrt, arg: dim_id }) = expr_get_nd(
        nodes,
        div_id,
    ) else {
        return None;
    };
    let Some(Expr::Unary { unary_op: UnaryOp::ToReal, arg: feat_w }) = expr_get_nd(
        nodes,
        *dim_id,
    ) else {
        return None;
    };
    if !matches!(expr_get_nd(nodes, *feat_w), Some(Expr::IntLit { int_val }) if *int_val == feat_dim as i64) {
        return None;
    }
    let Some(Expr::Fold { init: di, lo: dl, hi: dh, step: dot_step }) = expr_get_nd(
        nodes,
        dot_id,
    ) else {
        return None;
    };
    if !matches!(expr_get_nd(nodes, *di), Some(Expr::RealLit { real_val }) if real_val.m == 0 && real_val.e == 0)
        || !matches!(expr_get_nd(nodes, *dl), Some(Expr::IntLit { int_val: 0 }))
        || !matches!(expr_get_nd(nodes, *dh), Some(Expr::IntLit { int_val }) if *int_val == feat_dim as i64) {
        return None;
    }
    let (dot_acc, dot_term) = match_bin_nd(nodes, *dot_step, BinaryOp::Add)?;
    let (q_read, k_read) = match_bin_nd(nodes, dot_term, BinaryOp::Mul)?;
    if !matches!(expr_get_nd(nodes, dot_acc), Some(Expr::Local { depth: 1 })) {
        return None;
    }
    let (
        Some(Expr::Read { buf: q_buf, index: q_idx }),
        Some(Expr::Read { buf: k_buf, index: k_idx }),
    ) = (expr_get_nd(nodes, q_read), expr_get_nd(nodes, k_read)) else {
        return None;
    };
    let (q_buf, k_buf, v_buf) = (*q_buf, *k_buf, *v_buf);
    if q_buf >= 4 || k_buf >= 4 || v_buf >= 4 || q_buf == out_buf || k_buf == out_buf || v_buf
        == out_buf {
        return None;
    }
    if !check_shape_4d(
        &s.domain.buffers[q_buf as usize].shape,
        batch,
        heads as u64,
        seq_len,
        feat_dim as u64,
    ) || !check_shape_4d(
        &s.domain.buffers[k_buf as usize].shape,
        batch,
        kv_heads as u64,
        seq_len,
        feat_dim as u64,
    ) || !check_shape_4d(
        &s.domain.buffers[v_buf as usize].shape,
        batch,
        kv_heads as u64,
        seq_len,
        feat_dim as u64,
    ) {
        return None;
    }
    let (v_hg, v_pos, v_comp) = match_idx_4d(nodes, *v_idx, kv_heads, seq_len, feat_dim, v_buf)?;
    let (q_hg, q_pos, q_comp) = match_idx_4d(nodes, *q_idx, heads, seq_len, feat_dim, q_buf)?;
    let (k_hg, k_pos, k_comp) = match_idx_4d(nodes, *k_idx, kv_heads, seq_len, feat_dim, k_buf)?;
    if !check_group_head(nodes, v_hg, per_group)
        || !matches!(expr_get_nd(nodes, v_pos), Some(Expr::Local { depth: 0 }))
        || !matches!(expr_get_nd(nodes, v_comp), Some(Expr::Coord { axis: 3 }))
        || !matches!(expr_get_nd(nodes, q_hg), Some(Expr::Coord { axis: 1 }))
        || !matches!(expr_get_nd(nodes, q_pos), Some(Expr::Coord { axis: 2 }))
        || !matches!(expr_get_nd(nodes, q_comp), Some(Expr::Local { depth: 0 }))
        || !check_group_head(nodes, k_hg, per_group)
        || !matches!(expr_get_nd(nodes, k_pos), Some(Expr::Local { depth: 2 }))
        || !matches!(expr_get_nd(nodes, k_comp), Some(Expr::Local { depth: 0 })) {
        return None;
    }
    let sp = TcOnlineSpec {
        batch,
        heads,
        kv_heads,
        per_group,
        seq_len,
        feat_dim,
        q_buf,
        k_buf,
        v_buf,
        out_buf,
        out_dtype,
        abs_tol,
        rel_tol,
        scale,
        root,
    };
    proof {
        let ast = TcNdAst {
            num_fold,
            mass_fold,
            s_hi_num: *s_hi_num,
            s_hi_mass: *s_hi_mass,
            num_step: *num_step,
            mass_step: *mass_step,
            num_acc,
            mass_acc,
            num_term,
            weight_id,
            zero_w: *zero_w,
            mask_cond: *mask_cond,
            mask_gt,
            i_coord,
            j_outer,
            exp_id: *exp_id,
            score_id: *score_id,
            dot_id,
            div_id,
            dim_id: *dim_id,
            feat_w: *feat_w,
            dot_step: *dot_step,
            dot_acc,
            dot_term,
            q_read,
            q_idx: *q_idx,
            k_read,
            k_idx: *k_idx,
            v_read,
            v_idx: *v_idx,
        };
        reveal(TcNdAst::shape);
        lemma_dy_to_rat_wf(z);
        lemma_dy_to_rat_wf(abs_tol);
        lemma_dy_to_rat_wf(rel_tol);
        lemma_dy_to_rat_def(z);
        lemma_dy_to_rat_def(abs_tol);
        lemma_dy_to_rat_def(rel_tol);
        lemma_rat_compare(dy_to_rat(z), dy_to_rat(abs_tol));
        lemma_rat_compare(dy_to_rat(z), dy_to_rat(rel_tol));
        lemma_dy_scale(z);
        assert(real_dy(z) == 0real) by (nonlinear_arith)
            requires
                real_dy(z) == 0real * two(0),
        ;
        lemma_certify_tc_online_spec(s, sp, ast, dims_w@);
    }
    Some(sp)
}

} // verus!
