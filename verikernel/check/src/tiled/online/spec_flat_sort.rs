//! Sort well-formedness proofs for 1D flattened `[H*S*128]` / `[KV*S*128]`
//! `Expr::At` specifications.
use super::spec_domain::*;
use super::spec_flat::*;
use super::spec_types::*;
use crate::tiled::contraction_eval::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{BinaryOp, Expr, OpSpec, Sort, Storage, UnaryOp, ValueId};
use vstd::prelude::*;

verus! {

proof fn lemma_sort_group(
    s: &OpSpec,
    rank: int,
    lsorts: Seq<Sort>,
    head_id: ValueId,
    group_id: ValueId,
    per_group: u32,
)
    requires
        group_expr_matches(s.math.nodes@, group_id, head_id, per_group),
        expr_sort(s, rank, lsorts, &head_id) == Some(Sort::Int),
    ensures
        expr_sort(s, rank, lsorts, &group_id) == Some(Sort::Int),
{
    if !(per_group == 1 && group_id == head_id) {
        match node_at(s.math.nodes@, group_id) {
            Some(Expr::Binary { binary_op, lhs, rhs }) => {
                lemma_sort_leaf(s, rank, lsorts, rhs, Sort::Int);
                lemma_sort_bin(
                    s,
                    rank,
                    lsorts,
                    group_id,
                    binary_op,
                    lhs,
                    rhs,
                    Sort::Int,
                    Sort::Int,
                );
            },
            _ => {},
        }
    }
}

proof fn lemma_sort_zero_fold(
    s: &OpSpec,
    rank: int,
    lsorts: Seq<Sort>,
    fold_id: ValueId,
    step_id: ValueId,
    hi_val: i64,
)
    requires
        zero_fold_const(s.math.nodes@, fold_id, step_id, hi_val),
        expr_sort(s, rank, seq![Sort::Int, Sort::Real] + lsorts, &step_id) == Some(Sort::Real),
    ensures
        expr_sort(s, rank, lsorts, &fold_id) == Some(Sort::Real),
{
    match node_at(s.math.nodes@, fold_id) {
        Some(Expr::Fold { init, lo, hi, step }) => {
            lemma_sort_leaf(s, rank, lsorts, init, Sort::Real);
            lemma_sort_leaf(s, rank, lsorts, lo, Sort::Int);
            lemma_sort_leaf(s, rank, lsorts, hi, Sort::Int);
            lemma_sort_fold(s, rank, lsorts, fold_id, init, lo, hi, step);
        },
        _ => {},
    }
}

/// Prove sort well-formedness for a matched `Flat1DAst` (with `expr_sort` hidden).
pub(super) proof fn lemma_flat1d_sort(s: &OpSpec, spec: &OnlineReduceSpec, ast: Flat1DAst)
    requires
        graph_ordered(s.math.nodes@),
        0 < spec.heads <= 65536 && 0 < spec.kv_heads <= spec.heads && spec.per_group > 0,
        0 < spec.seq_dim.min_val() <= 65536,
        spec.seq_dim == DimSource::Const(spec.seq_dim.min_val()),
        (spec.q_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.q_buf as int),
        (spec.k_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.k_buf as int),
        (spec.v_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.v_buf as int),
        (spec.out_buf as int) < s.domain.buffers@.len() && out_or_inout_at(s, spec.out_buf as int),
        s.domain.buffers@[spec.q_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.k_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.v_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.out_buf as int].dtype == spec.out_dtype,
        spec.out_dtype is Bf16 || spec.out_dtype is F32,
        s.domain.buffers@[spec.out_buf as int].shape@.len() == 1,
        ast.shape(s.math.nodes@, spec),
    ensures
        output_def_well_formed(s, spec.out_buf, &spec.root),
{
    hide(expr_sort);
    let time = spec.seq_dim.min_val() as int;
    assert(0 < (spec.heads as int) * time * 128 <= u64::MAX && 0 < (spec.kv_heads as int) * time
        * 128 <= u64::MAX && 0 < (spec.heads as int) * time * time <= u64::MAX) by (nonlinear_arith)
        requires
            0 < spec.heads <= 65536,
            0 < spec.kv_heads <= spec.heads,
            0 < time <= 65536,
    ;
    let outer = seq![Sort::Int, Sort::Real];
    let inner = seq![Sort::Int, Sort::Real] + outer;
    let empty = Seq::<Sort>::empty();
    assert(inner[0] == Sort::Int && inner[1] == Sort::Real);
    assert(outer[0] == Sort::Int && outer[1] == Sort::Real);
    assert(seq![Sort::Int, Sort::Real] + empty =~= outer);

    lemma_sort_leaf(s, 1, inner, ast.pair_id, Sort::Int);
    lemma_sort_leaf(s, 1, inner, ast.time_id, Sort::Int);
    lemma_sort_bin(
        s,
        1,
        inner,
        ast.query_id,
        BinaryOp::FloorDiv,
        ast.pair_id,
        ast.time_id,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_bin(
        s,
        1,
        inner,
        ast.j_id,
        BinaryOp::Mod,
        ast.pair_id,
        ast.time_id,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_bin(
        s,
        1,
        inner,
        ast.head_id,
        BinaryOp::FloorDiv,
        ast.query_id,
        ast.time_id,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_group(s, 1, inner, ast.head_id, ast.group_id, spec.per_group);
    lemma_sort_bin(
        s,
        1,
        inner,
        ast.group_base,
        BinaryOp::Mul,
        ast.group_id,
        ast.time_id,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_bin(
        s,
        1,
        inner,
        ast.key_id,
        BinaryOp::Add,
        ast.group_base,
        ast.j_id,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_leaf(s, 1, inner, ast.feat_w, Sort::Int);
    lemma_sort_bin(
        s,
        1,
        inner,
        ast.q_base,
        BinaryOp::Mul,
        ast.query_id,
        ast.feat_w,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_bin(
        s,
        1,
        inner,
        ast.k_base,
        BinaryOp::Mul,
        ast.key_id,
        ast.feat_w,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_leaf(s, 1, inner, ast.q_d, Sort::Int);
    lemma_sort_leaf(s, 1, inner, ast.k_d, Sort::Int);
    lemma_sort_bin(
        s,
        1,
        inner,
        ast.q_idx,
        BinaryOp::Add,
        ast.q_base,
        ast.q_d,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_bin(
        s,
        1,
        inner,
        ast.k_idx,
        BinaryOp::Add,
        ast.k_base,
        ast.k_d,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_leaf(s, 1, inner, ast.q_coord, Sort::Int);
    lemma_sort_leaf(s, 1, inner, ast.k_coord, Sort::Int);
    lemma_sort_un_read_at(s, 1, inner, ast.q_read, Sort::Real);
    lemma_sort_un_read_at(s, 1, inner, ast.k_read, Sort::Real);
    lemma_sort_un_read_at(s, 1, inner, ast.q_at, Sort::Real);
    lemma_sort_un_read_at(s, 1, inner, ast.k_at, Sort::Real);
    lemma_sort_bin(
        s,
        1,
        inner,
        ast.dot_term,
        BinaryOp::Mul,
        ast.q_at,
        ast.k_at,
        Sort::Real,
        Sort::Real,
    );
    lemma_sort_leaf(s, 1, inner, ast.dot_acc, Sort::Real);
    lemma_sort_bin(
        s,
        1,
        inner,
        ast.dot_step,
        BinaryOp::Add,
        ast.dot_acc,
        ast.dot_term,
        Sort::Real,
        Sort::Real,
    );
    lemma_sort_zero_fold(s, 1, outer, ast.dot_id, ast.dot_step, 128);

    lemma_sort_leaf(s, 1, outer, ast.feat_w, Sort::Int);
    lemma_sort_un_read_at(s, 1, outer, ast.dim_id, Sort::Real);
    lemma_sort_un_read_at(s, 1, outer, ast.div_id, Sort::Real);
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.score_id,
        BinaryOp::Div,
        ast.dot_id,
        ast.div_id,
        Sort::Real,
        Sort::Real,
    );
    lemma_sort_un_read_at(s, 1, outer, ast.exp_id, Sort::Real);
    lemma_sort_leaf(s, 1, outer, ast.pair_id, Sort::Int);
    lemma_sort_leaf(s, 1, outer, ast.time_id, Sort::Int);
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.query_id,
        BinaryOp::FloorDiv,
        ast.pair_id,
        ast.time_id,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.j_id,
        BinaryOp::Mod,
        ast.pair_id,
        ast.time_id,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.head_id,
        BinaryOp::FloorDiv,
        ast.query_id,
        ast.time_id,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_group(s, 1, outer, ast.head_id, ast.group_id, spec.per_group);
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.group_base,
        BinaryOp::Mul,
        ast.group_id,
        ast.time_id,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.key_id,
        BinaryOp::Add,
        ast.group_base,
        ast.j_id,
        Sort::Int,
        Sort::Int,
    );

    if !(spec.mask is Full) {
        lemma_sort_bin(
            s,
            1,
            outer,
            ast.i_id,
            BinaryOp::Mod,
            ast.query_id,
            ast.time_id,
            Sort::Int,
            Sort::Int,
        );
        match (ast.mask_ast, spec.mask) {
            (MaskAst::CausalLt { cond, i_id, j_id }, MaskKind::Causal) => {
                lemma_sort_bin(s, 1, outer, cond, BinaryOp::Lt, i_id, j_id, Sort::Int, Sort::Bool);
            },
            (MaskAst::CausalGt { cond, j_id, i_id }, MaskKind::Causal) => {
                lemma_sort_bin(s, 1, outer, cond, BinaryOp::Gt, j_id, i_id, Sort::Int, Sort::Bool);
            },
            (
                MaskAst::Window {
                    cond,
                    causal_id,
                    causal_gt,
                    win_id,
                    win_gt,
                    sub_id,
                    i_id,
                    j_id,
                    w_lit,
                },
                MaskKind::SlidingWindow { .. },
            ) => {
                if causal_gt {
                    lemma_sort_bin(
                        s,
                        1,
                        outer,
                        causal_id,
                        BinaryOp::Gt,
                        j_id,
                        i_id,
                        Sort::Int,
                        Sort::Bool,
                    );
                } else {
                    lemma_sort_bin(
                        s,
                        1,
                        outer,
                        causal_id,
                        BinaryOp::Lt,
                        i_id,
                        j_id,
                        Sort::Int,
                        Sort::Bool,
                    );
                }
                lemma_sort_bin(
                    s,
                    1,
                    outer,
                    sub_id,
                    BinaryOp::Sub,
                    i_id,
                    j_id,
                    Sort::Int,
                    Sort::Int,
                );
                lemma_sort_leaf(s, 1, outer, w_lit, Sort::Int);
                lemma_sort_bin(
                    s,
                    1,
                    outer,
                    win_id,
                    if win_gt {
                        BinaryOp::Gt
                    } else {
                        BinaryOp::Ge
                    },
                    sub_id,
                    w_lit,
                    Sort::Int,
                    Sort::Bool,
                );
                lemma_sort_bin(
                    s,
                    1,
                    outer,
                    cond,
                    BinaryOp::Or,
                    causal_id,
                    win_id,
                    Sort::Bool,
                    Sort::Bool,
                );
            },
            _ => {},
        }
        lemma_sort_leaf(s, 1, outer, ast.zero_w->Some_0, Sort::Real);
        lemma_sort_un_read_at(s, 1, outer, ast.choice, Sort::Real);
    }
    lemma_sort_leaf(s, 1, outer, ast.out_coord, Sort::Int);
    lemma_sort_leaf(s, 1, outer, ast.out_w, Sort::Int);
    lemma_sort_leaf(s, 1, outer, ast.out_stride, Sort::Int);
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.out_row,
        BinaryOp::FloorDiv,
        ast.out_coord,
        ast.out_w,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.first_id,
        BinaryOp::Mul,
        ast.out_row,
        ast.out_stride,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_leaf(s, 1, outer, ast.mass_j, Sort::Int);
    lemma_sort_leaf(s, 1, outer, ast.weight_j, Sort::Int);
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.mass_idx,
        BinaryOp::Add,
        ast.first_id,
        ast.mass_j,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.weight_idx,
        BinaryOp::Add,
        ast.first_id,
        ast.weight_j,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.comp_id,
        BinaryOp::Mod,
        ast.out_coord,
        ast.out_w,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_un_read_at(s, 1, outer, ast.key_at, Sort::Int);
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.v_base,
        BinaryOp::Mul,
        ast.key_at,
        ast.out_w,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.v_idx,
        BinaryOp::Add,
        ast.v_base,
        ast.comp_id,
        Sort::Int,
        Sort::Int,
    );
    lemma_sort_leaf(s, 1, outer, ast.v_coord, Sort::Int);
    lemma_sort_un_read_at(s, 1, outer, ast.v_read, Sort::Real);
    lemma_sort_un_read_at(s, 1, outer, ast.v_at, Sort::Real);
    lemma_sort_un_read_at(s, 1, outer, ast.weight_at, Sort::Real);
    lemma_sort_un_read_at(s, 1, outer, ast.mass_term, Sort::Real);
    lemma_sort_leaf(s, 1, outer, ast.mass_acc, Sort::Real);
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.mass_step,
        BinaryOp::Add,
        ast.mass_acc,
        ast.mass_term,
        Sort::Real,
        Sort::Real,
    );
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.num_term,
        BinaryOp::Mul,
        ast.weight_at,
        ast.v_at,
        Sort::Real,
        Sort::Real,
    );
    lemma_sort_leaf(s, 1, outer, ast.num_acc, Sort::Real);
    lemma_sort_bin(
        s,
        1,
        outer,
        ast.num_step,
        BinaryOp::Add,
        ast.num_acc,
        ast.num_term,
        Sort::Real,
        Sort::Real,
    );
    let time_i64 = spec.seq_dim.min_val() as i64;
    lemma_sort_zero_fold(s, 1, empty, ast.num_fold, ast.num_step, time_i64);
    lemma_sort_zero_fold(s, 1, empty, ast.mass_fold, ast.mass_step, time_i64);
    lemma_sort_bin(
        s,
        1,
        empty,
        spec.root,
        BinaryOp::Div,
        ast.num_fold,
        ast.mass_fold,
        Sort::Real,
        Sort::Real,
    );
}

} // verus!
