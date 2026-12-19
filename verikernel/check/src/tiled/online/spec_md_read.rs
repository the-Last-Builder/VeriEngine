//! Group-index and dot-read evaluation lemmas for multi-dimensional
//! `[B..., H, S, 128]` / `[B..., KV, S, 128]` specifications.
use super::spec_domain::*;
use super::spec_eval::*;
use super::spec_md::*;
use super::spec_types::*;
use crate::tiled::contraction_eval::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{BinaryOp, Expr, Extent, OpSpec, Sort, Storage, ValueId};
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_md_group_eval(
    s: &OpSpec,
    inp: &InputState,
    p: Shape,
    locals: Seq<Value>,
    lsorts: Seq<Sort>,
    r: int,
    per_group: u32,
    head: int,
    group: int,
    x: ValueId,
)
    requires
        0 <= r < p.len() && r < 64,
        per_group > 0,
        head >= 0,
        head == p[r] && group == head / (per_group as int),
        md_group_matches(s.math.nodes@, x, r as u32, per_group),
    ensures
        expr_sort(s, p.len() as int, lsorts, &x) == Some(Sort::Int),
        eval_node(s, s.math.nodes@, inp, p, locals, &x) == Value::Int(group),
{
    hide(expr_sort);
    hide(eval_node);
    if per_group == 1 && node_at(s.math.nodes@, x) == Some(Expr::Coord { axis: r as u32 }) {
        lemma_sort_leaf(s, p.len() as int, lsorts, x, Sort::Int);
        lemma_eval_leaf_val(s, inp, p, locals, x, Value::Int(head));
    } else {
        match node_at(s.math.nodes@, x) {
            Some(Expr::Binary { lhs, rhs, .. }) => {
                lemma_sort_leaf(s, p.len() as int, lsorts, lhs, Sort::Int);
                lemma_sort_leaf(s, p.len() as int, lsorts, rhs, Sort::Int);
                lemma_sort_bin(
                    s,
                    p.len() as int,
                    lsorts,
                    x,
                    BinaryOp::FloorDiv,
                    lhs,
                    rhs,
                    Sort::Int,
                    Sort::Int,
                );
                lemma_eval_leaf_val(s, inp, p, locals, lhs, Value::Int(head));
                lemma_eval_leaf_val(s, inp, p, locals, rhs, Value::Int(per_group as int));
                lemma_eval_int_bin(
                    s,
                    inp,
                    p,
                    locals,
                    x,
                    BinaryOp::FloorDiv,
                    lhs,
                    rhs,
                    head,
                    per_group as int,
                    group,
                );
            },
            _ => {},
        }
    }
}

pub(super) proof fn lemma_eval_md_dot_read(
    s: &OpSpec,
    inp: &InputState,
    spec: &OnlineReduceSpec,
    ast: MultiDimAst,
    p: Shape,
    b_flat: int,
    head: int,
    i: int,
    group: int,
    j: int,
    d: int,
    a: Value,
    frame: Seq<Value>,
)
    requires
        graph_ordered(s.math.nodes@),
        spec.batch_dims@.len() < 60,
        spec.heads > 0 && spec.kv_heads > 0 && spec.per_group > 0,
        spec.heads as int == (spec.kv_heads as int) * (spec.per_group as int),
        spec.seq_dim.valid_in(s.domain.dims@) && spec.seq_dim.eval(inp) > 0,
        forall|k: int|
            0 <= k < spec.batch_dims@.len() ==> (#[trigger] spec.batch_dims@[k]).valid_in(
                s.domain.dims@,
            ),
        (spec.q_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.q_buf as int),
        (spec.k_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.k_buf as int),
        s.domain.buffers@[spec.q_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.k_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.q_buf as int].shape@.len() == spec.batch_dims@.len() + 3,
        s.domain.buffers@[spec.k_buf as int].shape@.len() == spec.batch_dims@.len() + 3,
        forall|k: int|
            0 <= k < spec.batch_dims@.len() ==> (#[trigger] spec.batch_dims@[k]).matches_extent(
                s.domain.buffers@[spec.q_buf as int].shape@[k],
            ) && spec.batch_dims@[k].matches_extent(s.domain.buffers@[spec.k_buf as int].shape@[k]),
        s.domain.buffers@[spec.q_buf as int].shape@[spec.batch_dims@.len() as int] == (
        Extent::Const { val: spec.heads as u64 }),
        s.domain.buffers@[spec.k_buf as int].shape@[spec.batch_dims@.len() as int] == (
        Extent::Const { val: spec.kv_heads as u64 }),
        spec.seq_dim.matches_extent(
            s.domain.buffers@[spec.q_buf as int].shape@[(spec.batch_dims@.len() + 1) as int],
        ),
        spec.seq_dim.matches_extent(
            s.domain.buffers@[spec.k_buf as int].shape@[(spec.batch_dims@.len() + 1) as int],
        ),
        s.domain.buffers@[spec.q_buf as int].shape@[(spec.batch_dims@.len() + 2) as int] == (
        Extent::Const { val: 128 }),
        s.domain.buffers@[spec.k_buf as int].shape@[(spec.batch_dims@.len() + 2) as int] == (
        Extent::Const { val: 128 }),
        buffer_input_ok(s, inp, spec.q_buf as int),
        buffer_input_ok(s, inp, spec.k_buf as int),
        p.len() == spec.batch_dims@.len() + 3,
        inside(eval_dims(spec.batch_dims@, inp), p.subrange(0, spec.batch_dims@.len() as int)),
        ({
            let r = spec.batch_dims@.len() as int;
            let bsh = eval_dims(spec.batch_dims@, inp);
            &&& b_flat == (if r == 0 {
                0
            } else {
                horner_flat(bsh, p.subrange(0, r))
            })
            &&& head == p[r] && i == p[r + 1]
            &&& 0 <= head < spec.heads as int && 0 <= i < spec.seq_dim.eval(inp)
            &&& group == head / (spec.per_group as int) && 0 <= group < spec.kv_heads as int
        }),
        0 <= j < spec.seq_dim.eval(inp),
        0 <= d < 128,
        frame.len() >= 1 && frame[0] == Value::Int(j),
        value_valid(a),
        ast.shape(s.math.nodes@, spec),
    ensures
        ({
            let r = spec.batch_dims@.len() as int;
            let rank = r + 3;
            let inner_sorts = seq![Sort::Int, Sort::Real, Sort::Int, Sort::Real];
            let seq_len = spec.seq_dim.eval(inp);
            let q_sh = buffer_shape(s, inp, spec.q_buf as int);
            let k_sh = buffer_shape(s, inp, spec.k_buf as int);
            let q_row = (b_flat * (spec.heads as int) + head) * seq_len + i;
            let k_row = (b_flat * (spec.kv_heads as int) + group) * seq_len + j;
            let dframe = dot_frame(d, a, frame);
            let qb = old_bits(inp, spec.q_buf as int, coord(q_sh, q_row * 128 + d));
            let kb = old_bits(inp, spec.k_buf as int, coord(k_sh, k_row * 128 + d));
            &&& eval_node(s, s.math.nodes@, inp, p, dframe, &ast.q_read) == Value::Real(
                exact(Storage::Bf16.decode(qb)),
            )
            &&& eval_node(s, s.math.nodes@, inp, p, dframe, &ast.k_read) == Value::Real(
                exact(Storage::Bf16.decode(kb)),
            )
            &&& expr_sort(s, rank, inner_sorts, &ast.q_read) == Some(Sort::Real)
            &&& expr_sort(s, rank, inner_sorts, &ast.k_read) == Some(Sort::Real)
        }),
{
    hide(eval_node);
    hide(expr_sort);
    let r = spec.batch_dims@.len() as int;
    let rank = r + 3;
    let bsh = eval_dims(spec.batch_dims@, inp);
    let b_coords = p.subrange(0, r);
    let seq_len = spec.seq_dim.eval(inp);
    let q_sh = bsh.push(spec.heads as int).push(seq_len).push(128);
    let kv_sh = bsh.push(spec.kv_heads as int).push(seq_len).push(128);
    assert(buffer_shape(s, inp, spec.q_buf as int) =~= q_sh);
    assert(buffer_shape(s, inp, spec.k_buf as int) =~= kv_sh);
    let inner_sorts = seq![Sort::Int, Sort::Real, Sort::Int, Sort::Real];
    let dframe = dot_frame(d, a, frame);
    assert(dframe[0] == Value::Int(d) && dframe[2] == Value::Int(j));
    assert(inner_sorts[0] == Sort::Int && inner_sorts[2] == Sort::Int);

    assert forall|x: ValueId| #[trigger]
        node_at(s.math.nodes@, x) == Some(Expr::Coord { axis: r as u32 }) implies expr_sort(
        s,
        rank,
        inner_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(s, s.math.nodes@, inp, p, dframe, &x) == Value::Int(head) by {
        lemma_sort_leaf(s, rank, inner_sorts, x, Sort::Int);
        lemma_eval_leaf_val(s, inp, p, dframe, x, Value::Int(head));
    }
    assert forall|x: ValueId| #[trigger]
        node_at(s.math.nodes@, x) == Some(Expr::Coord { axis: (r + 1) as u32 }) implies expr_sort(
        s,
        rank,
        inner_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(s, s.math.nodes@, inp, p, dframe, &x) == Value::Int(i) by {
        lemma_sort_leaf(s, rank, inner_sorts, x, Sort::Int);
        lemma_eval_leaf_val(s, inp, p, dframe, x, Value::Int(i));
    }
    assert forall|x: ValueId| #[trigger]
        node_at(s.math.nodes@, x) == Some(Expr::Local { depth: 0 }) implies expr_sort(
        s,
        rank,
        inner_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(s, s.math.nodes@, inp, p, dframe, &x) == Value::Int(d) by {
        lemma_sort_leaf(s, rank, inner_sorts, x, Sort::Int);
        lemma_eval_leaf_val(s, inp, p, dframe, x, Value::Int(d));
    }
    assert forall|x: ValueId| #[trigger]
        node_at(s.math.nodes@, x) == Some(Expr::Local { depth: 2 }) implies expr_sort(
        s,
        rank,
        inner_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(s, s.math.nodes@, inp, p, dframe, &x) == Value::Int(j) by {
        lemma_sort_leaf(s, rank, inner_sorts, x, Sort::Int);
        lemma_eval_leaf_val(s, inp, p, dframe, x, Value::Int(j));
    }
    assert forall|x: ValueId| #[trigger]
        md_group_matches(s.math.nodes@, x, r as u32, spec.per_group) implies expr_sort(
        s,
        rank,
        inner_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(s, s.math.nodes@, inp, p, dframe, &x) == Value::Int(
        group,
    ) by {
        lemma_md_group_eval(s, inp, p, dframe, inner_sorts, r, spec.per_group, head, group, x);
    }
    lemma_eval_md_index(
        s,
        inp,
        p,
        dframe,
        inner_sorts,
        spec.batch_dims@,
        spec.heads,
        spec.seq_dim,
        spec.q_buf,
        ast.q_idx,
        |x: ValueId| node_at(s.math.nodes@, x) == Some(Expr::Coord { axis: r as u32 }),
        |x: ValueId| node_at(s.math.nodes@, x) == Some(Expr::Coord { axis: (r + 1) as u32 }),
        |x: ValueId| node_at(s.math.nodes@, x) == Some(Expr::Local { depth: 0 }),
        head,
        i,
        d,
    );
    lemma_eval_md_index(
        s,
        inp,
        p,
        dframe,
        inner_sorts,
        spec.batch_dims@,
        spec.kv_heads,
        spec.seq_dim,
        spec.k_buf,
        ast.k_idx,
        |x: ValueId| md_group_matches(s.math.nodes@, x, r as u32, spec.per_group),
        |x: ValueId| node_at(s.math.nodes@, x) == Some(Expr::Local { depth: 2 }),
        |x: ValueId| node_at(s.math.nodes@, x) == Some(Expr::Local { depth: 0 }),
        group,
        j,
        d,
    );
    lemma_md_horner_flat(bsh, b_coords, spec.heads as int, seq_len, head, i, d);
    lemma_md_horner_flat(bsh, b_coords, spec.kv_heads as int, seq_len, group, j, d);
    let q_row = (b_flat * (spec.heads as int) + head) * seq_len + i;
    let k_row = (b_flat * (spec.kv_heads as int) + group) * seq_len + j;
    let qv = Value::Real(
        exact(Storage::Bf16.decode(old_bits(inp, spec.q_buf as int, coord(q_sh, q_row * 128 + d)))),
    );
    let kv = Value::Real(
        exact(
            Storage::Bf16.decode(old_bits(inp, spec.k_buf as int, coord(kv_sh, k_row * 128 + d))),
        ),
    );
    lemma_eval_at_and_read(s, inp, p, dframe, ast.q_read, qv);
    lemma_eval_at_and_read(s, inp, p, dframe, ast.k_read, kv);
    lemma_sort_un_read_at(s, rank, inner_sorts, ast.q_read, Sort::Real);
    lemma_sort_un_read_at(s, rank, inner_sorts, ast.k_read, Sort::Real);
}

} // verus!
