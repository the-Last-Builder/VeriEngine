//! Sort well-formedness and `weighted::Samples::fold` evaluation proof for
//! multi-dimensional `[B..., H, S, 128]` / `[B..., KV, S, 128]` specifications.
use super::spec_domain::*;
use super::spec_eval::*;
use super::spec_md::*;
use super::spec_types::*;
use crate::tiled::contraction_eval::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::weighted::{self as expr_w, *};
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::Quantity;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{BinaryOp, Expr, Extent, OpSpec, Sort, Storage, UnaryOp, ValueId};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use super::spec_md_read::*;

verus! {

proof fn lemma_eval_md_leaf(
    s: &OpSpec,
    inp: &InputState,
    spec: &OnlineReduceSpec,
    ast: MultiDimAst,
    p: Shape,
    b_flat: int,
    head: int,
    i: int,
    comp: int,
    group: int,
    j: int,
    acc: Value,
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
        (spec.v_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.v_buf as int),
        (spec.out_buf as int) < s.domain.buffers@.len(),
        s.domain.buffers@[spec.q_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.k_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.v_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.out_buf as int].dtype == spec.out_dtype,
        spec.out_dtype is Bf16 || spec.out_dtype is F32,
        s.domain.buffers@[spec.q_buf as int].shape@.len() == spec.batch_dims@.len() + 3,
        s.domain.buffers@[spec.k_buf as int].shape@.len() == spec.batch_dims@.len() + 3,
        s.domain.buffers@[spec.v_buf as int].shape@.len() == spec.batch_dims@.len() + 3,
        s.domain.buffers@[spec.out_buf as int].shape@.len() == spec.batch_dims@.len() + 3,
        forall|k: int|
            0 <= k < spec.batch_dims@.len() ==> (#[trigger] spec.batch_dims@[k]).matches_extent(
                s.domain.buffers@[spec.q_buf as int].shape@[k],
            ) && spec.batch_dims@[k].matches_extent(s.domain.buffers@[spec.k_buf as int].shape@[k])
                && spec.batch_dims@[k].matches_extent(
                s.domain.buffers@[spec.v_buf as int].shape@[k],
            ) && spec.batch_dims@[k].matches_extent(
                s.domain.buffers@[spec.out_buf as int].shape@[k],
            ),
        s.domain.buffers@[spec.q_buf as int].shape@[spec.batch_dims@.len() as int] == (
        Extent::Const { val: spec.heads as u64 }),
        s.domain.buffers@[spec.k_buf as int].shape@[spec.batch_dims@.len() as int] == (
        Extent::Const { val: spec.kv_heads as u64 }),
        s.domain.buffers@[spec.v_buf as int].shape@[spec.batch_dims@.len() as int] == (
        Extent::Const { val: spec.kv_heads as u64 }),
        s.domain.buffers@[spec.out_buf as int].shape@[spec.batch_dims@.len() as int] == (
        Extent::Const { val: spec.heads as u64 }),
        spec.seq_dim.matches_extent(
            s.domain.buffers@[spec.q_buf as int].shape@[(spec.batch_dims@.len() + 1) as int],
        ),
        spec.seq_dim.matches_extent(
            s.domain.buffers@[spec.k_buf as int].shape@[(spec.batch_dims@.len() + 1) as int],
        ),
        spec.seq_dim.matches_extent(
            s.domain.buffers@[spec.v_buf as int].shape@[(spec.batch_dims@.len() + 1) as int],
        ),
        spec.seq_dim.matches_extent(
            s.domain.buffers@[spec.out_buf as int].shape@[(spec.batch_dims@.len() + 1) as int],
        ),
        s.domain.buffers@[spec.q_buf as int].shape@[(spec.batch_dims@.len() + 2) as int] == (
        Extent::Const { val: 128 }),
        s.domain.buffers@[spec.k_buf as int].shape@[(spec.batch_dims@.len() + 2) as int] == (
        Extent::Const { val: 128 }),
        s.domain.buffers@[spec.v_buf as int].shape@[(spec.batch_dims@.len() + 2) as int] == (
        Extent::Const { val: 128 }),
        s.domain.buffers@[spec.out_buf as int].shape@[(spec.batch_dims@.len() + 2) as int] == (
        Extent::Const { val: 128 }),
        buffer_input_ok(s, inp, spec.q_buf as int),
        buffer_input_ok(s, inp, spec.k_buf as int),
        buffer_input_ok(s, inp, spec.v_buf as int),
        inside(buffer_shape(s, inp, spec.out_buf as int), p),
        ({
            let r = spec.batch_dims@.len() as int;
            let bsh = eval_dims(spec.batch_dims@, inp);
            &&& b_flat == (if r == 0 {
                0
            } else {
                horner_flat(bsh, p.subrange(0, r))
            })
            &&& head == p[r] && i == p[r + 1] && comp == p[r + 2]
            &&& group == head / (spec.per_group as int) && 0 <= group < spec.kv_heads as int
        }),
        0 <= j < spec.seq_dim.eval(inp),
        value_valid(acc),
        ast.shape(s.math.nodes@, spec),
        row_samples(s, inp, spec, b_flat, head, i, comp).wf(),
    ensures
        ({
            let r = spec.batch_dims@.len() as int;
            let rank = r + 3;
            let outer_sorts = seq![Sort::Int, Sort::Real];
            let xs = row_samples(s, inp, spec, b_flat, head, i, comp);
            let env = expr_w::Environment {
                op: *s,
                nodes: s.math.nodes@,
                input: *inp,
                coords: p,
                locals: Seq::empty(),
            };
            let sums = expr_w::Sums {
                mass: expr_w::Sum { step: ast.mass_step, acc: ast.mass_acc, term: ast.mass_term },
                numerator: expr_w::Sum { step: ast.num_step, acc: ast.num_acc, term: ast.num_term },
                weight: ast.weight_id,
                value: ast.v_read,
            };
            &&& sums.leaves(env, xs, j, acc)
            &&& expr_sort(s, rank, outer_sorts, &ast.v_read) == Some(Sort::Real)
            &&& expr_sort(s, rank, outer_sorts, &ast.weight_id) == Some(Sort::Real)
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
    assert(buffer_shape(s, inp, spec.v_buf as int) =~= kv_sh);
    assert(buffer_shape(s, inp, spec.out_buf as int) =~= q_sh);
    assert(inside(bsh, b_coords));

    let xs = row_samples(s, inp, spec, b_flat, head, i, comp);
    let env = expr_w::Environment {
        op: *s,
        nodes: s.math.nodes@,
        input: *inp,
        coords: p,
        locals: Seq::empty(),
    };
    let outer_sorts = seq![Sort::Int, Sort::Real];
    let inner_sorts = seq![Sort::Int, Sort::Real, Sort::Int, Sort::Real];
    assert(seq![Sort::Int, Sort::Real] + outer_sorts =~= inner_sorts);
    let frame = seq![Value::Int(j), acc] + Seq::<Value>::empty();
    assert(frame =~= seq![Value::Int(j), acc]);
    let q_row = (b_flat * (spec.heads as int) + head) * seq_len + i;
    let k_row = (b_flat * (spec.kv_heads as int) + group) * seq_len + j;

    assert forall|x: ValueId| #[trigger]
        md_group_matches(s.math.nodes@, x, r as u32, spec.per_group) implies expr_sort(
        s,
        rank,
        outer_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(s, s.math.nodes@, inp, p, frame, &x) == Value::Int(group) by {
        lemma_md_group_eval(s, inp, p, frame, outer_sorts, r, spec.per_group, head, group, x);
    }
    assert forall|x: ValueId| #[trigger]
        node_at(s.math.nodes@, x) == Some(Expr::Local { depth: 0 }) implies expr_sort(
        s,
        rank,
        outer_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(s, s.math.nodes@, inp, p, frame, &x) == Value::Int(j) by {
        lemma_sort_leaf(s, rank, outer_sorts, x, Sort::Int);
        lemma_eval_leaf_val(s, inp, p, frame, x, Value::Int(j));
    }
    assert forall|x: ValueId| #[trigger]
        node_at(s.math.nodes@, x) == Some(Expr::Coord { axis: (r + 2) as u32 }) implies expr_sort(
        s,
        rank,
        outer_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(s, s.math.nodes@, inp, p, frame, &x) == Value::Int(comp) by {
        lemma_sort_leaf(s, rank, outer_sorts, x, Sort::Int);
        lemma_eval_leaf_val(s, inp, p, frame, x, Value::Int(comp));
    }
    lemma_eval_md_index(
        s,
        inp,
        p,
        frame,
        outer_sorts,
        spec.batch_dims@,
        spec.kv_heads,
        spec.seq_dim,
        spec.v_buf,
        ast.v_idx,
        |x: ValueId| md_group_matches(s.math.nodes@, x, r as u32, spec.per_group),
        |x: ValueId| node_at(s.math.nodes@, x) == Some(Expr::Local { depth: 0 }),
        |x: ValueId| node_at(s.math.nodes@, x) == Some(Expr::Coord { axis: (r + 2) as u32 }),
        group,
        j,
        comp,
    );
    lemma_md_horner_flat(bsh, b_coords, spec.kv_heads as int, seq_len, group, j, comp);
    let v_bits = old_bits(inp, spec.v_buf as int, coord(kv_sh, k_row * 128 + comp));
    let v_val = Value::Real(exact(Storage::Bf16.decode(v_bits)));
    lemma_eval_at_and_read(s, inp, p, frame, ast.v_read, v_val);
    lemma_sort_un_read_at(s, rank, outer_sorts, ast.v_read, Sort::Real);
    lemma_denotes_exact_real(Storage::Bf16.decode(v_bits));
    assert(expr_w::denotes(env.at(frame, ast.v_read), xs.values[j]));

    assert forall|d: int, a: Value| 0 <= d < 128 && value_valid(a) implies {
        let dframe = #[trigger] dot_frame(d, a, frame);
        let qb = old_bits(inp, spec.q_buf as int, coord(q_sh, q_row * 128 + d));
        let kb = old_bits(inp, spec.k_buf as int, coord(kv_sh, k_row * 128 + d));
        &&& eval_node(s, s.math.nodes@, inp, p, dframe, &ast.q_read) == Value::Real(
            exact(Storage::Bf16.decode(qb)),
        )
        &&& eval_node(s, s.math.nodes@, inp, p, dframe, &ast.k_read) == Value::Real(
            exact(Storage::Bf16.decode(kb)),
        )
        &&& expr_sort(s, rank, inner_sorts, &ast.q_read) == Some(Sort::Real)
        &&& expr_sort(s, rank, inner_sorts, &ast.k_read) == Some(Sort::Real)
    } by {
        lemma_eval_md_dot_read(s, inp, spec, ast, p, b_flat, head, i, group, j, d, a, frame);
    }
    assert(expr_sort(s, rank, inner_sorts, &ast.q_read) == Some(Sort::Real) && expr_sort(
        s,
        rank,
        inner_sorts,
        &ast.k_read,
    ) == Some(Sort::Real)) by {
        let _df = dot_frame(0, Value::Int(0), frame);
        assert(value_valid(Value::Int(0)));
    }
    lemma_sort_bin(
        s,
        rank,
        inner_sorts,
        ast.dot_term,
        BinaryOp::Mul,
        ast.q_read,
        ast.k_read,
        Sort::Real,
        Sort::Real,
    );
    lemma_sort_leaf(s, rank, inner_sorts, ast.dot_acc, Sort::Real);
    lemma_sort_bin(
        s,
        rank,
        inner_sorts,
        ast.dot_step,
        BinaryOp::Add,
        ast.dot_acc,
        ast.dot_term,
        Sort::Real,
        Sort::Real,
    );
    match node_at(s.math.nodes@, ast.dot_id) {
        Some(Expr::Fold { init, lo, hi, step }) => {
            lemma_sort_leaf(s, rank, outer_sorts, init, Sort::Real);
            lemma_sort_leaf(s, rank, outer_sorts, lo, Sort::Int);
            lemma_sort_leaf(s, rank, outer_sorts, hi, Sort::Int);
            lemma_sort_fold(s, rank, outer_sorts, ast.dot_id, init, lo, hi, step);
        },
        _ => {},
    }
    lemma_sort_leaf(s, rank, outer_sorts, ast.feat_w, Sort::Int);
    lemma_sort_un_read_at(s, rank, outer_sorts, ast.dim_id, Sort::Real);
    lemma_sort_un_read_at(s, rank, outer_sorts, ast.div_id, Sort::Real);
    lemma_sort_bin(
        s,
        rank,
        outer_sorts,
        ast.score_id,
        BinaryOp::Div,
        ast.dot_id,
        ast.div_id,
        Sort::Real,
        Sort::Real,
    );
    lemma_sort_un_read_at(s, rank, outer_sorts, ast.exp_id, Sort::Real);

    lemma_eval_dot_fold_steps(
        s,
        inp,
        p,
        frame,
        ast.dot_step,
        ast.dot_acc,
        ast.dot_term,
        ast.q_read,
        ast.k_read,
        spec.q_buf as int,
        spec.k_buf as int,
        q_sh,
        kv_sh,
        q_row,
        k_row,
        0,
        Value::Real(exact(0real)),
    );
    let dot_v = eval_steps(
        s,
        s.math.nodes@,
        inp,
        p,
        frame,
        None,
        ast.dot_step,
        0,
        128,
        Value::Real(exact(0real)),
    );
    assert(env.at(frame, ast.dot_id) == dot_v) by {
        match node_at(s.math.nodes@, ast.dot_id) {
            Some(Expr::Fold { init, lo, hi, .. }) => {
                lemma_eval_leaf_val(s, inp, p, frame, init, Value::Real(exact(0real)));
                lemma_eval_leaf_val(s, inp, p, frame, lo, Value::Int(0));
                lemma_eval_leaf_val(s, inp, p, frame, hi, Value::Int(128));
                reveal(eval_node);
            },
            _ => {},
        }
    }
    lemma_eval_scaled_exp(dot_v);
    lemma_eval_leaf_val(s, inp, p, frame, ast.feat_w, Value::Int(128));
    let div_v = eval_unary(UnaryOp::Sqrt, Value::Real(exact(128real)));
    let sc_v = eval_binary(BinaryOp::Div, dot_v, div_v);
    let exp_v = eval_unary(UnaryOp::Exp, sc_v);
    assert(env.at(frame, ast.exp_id) == exp_v) by {
        reveal(eval_node);
        assert(env.at(frame, ast.dim_id) == Value::Real(exact(128real)));
        assert(env.at(frame, ast.div_id) == div_v);
        assert(env.at(frame, ast.score_id) == sc_v);
    }
    let w_cut = xs.term(j, Cut::point(0real)).mass;
    lemma_point(0real);
    lemma_term(xs, j, Cut::point(0real));
    if spec.mask is Full {
        assert(xs.active[j]);
        assert(Quantity::read(exp_v) == Some(Quantity::exact(w_cut)));
    } else {
        lemma_sort_leaf(s, rank, outer_sorts, ast.i_coord, Sort::Int);
        lemma_sort_leaf(s, rank, outer_sorts, ast.j_outer, Sort::Int);
        lemma_eval_leaf_val(s, inp, p, frame, ast.i_coord, Value::Int(i));
        lemma_eval_leaf_val(s, inp, p, frame, ast.j_outer, Value::Int(j));
        lemma_eval_mask_ast(
            s,
            inp,
            p,
            frame,
            outer_sorts,
            rank,
            spec.mask,
            ast.mask_ast,
            ast.i_coord,
            ast.j_outer,
            i,
            j,
        );
        lemma_sort_leaf(s, rank, outer_sorts, ast.zero_w->Some_0, Sort::Real);
        lemma_eval_leaf_val(s, inp, p, frame, ast.zero_w->Some_0, Value::Real(exact(0real)));
        lemma_sort_un_read_at(s, rank, outer_sorts, ast.weight_id, Sort::Real);
        let wv = if xs.active[j] {
            exp_v
        } else {
            Value::Real(exact(0real))
        };
        assert(env.at(frame, ast.weight_id) == wv) by {
            reveal(eval_node);
        }
        if !xs.active[j] {
            lemma_denotes_exact_real(0real);
        }
        assert(Quantity::read(wv) == Some(Quantity::exact(w_cut)));
    }
}

/// Evaluate a matched `MultiDimAst` at output coordinate `p`, proving BOTH
/// `output_def_well_formed` AND exact `weighted::Samples::fold` equivalence.
pub(super) proof fn lemma_eval_multidim(
    s: &OpSpec,
    inp: &InputState,
    spec: &OnlineReduceSpec,
    ast: MultiDimAst,
    p: Shape,
)
    requires
        graph_ordered(s.math.nodes@),
        spec.batch_dims@.len() < 60,
        spec.heads > 0 && spec.kv_heads > 0 && spec.per_group > 0,
        spec.heads as int == (spec.kv_heads as int) * (spec.per_group as int),
        spec.seq_dim.valid_in(s.domain.dims@) && spec.seq_dim.eval(inp) > 0,
        forall|j: int|
            0 <= j < spec.batch_dims@.len() ==> (#[trigger] spec.batch_dims@[j]).valid_in(
                s.domain.dims@,
            ),
        (spec.q_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.q_buf as int),
        (spec.k_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.k_buf as int),
        (spec.v_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.v_buf as int),
        (spec.out_buf as int) < s.domain.buffers@.len() && out_or_inout_at(s, spec.out_buf as int),
        s.math.outputs@.len() == 1 && s.math.outputs@[0].body == spec.root,
        s.domain.buffers@[spec.q_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.k_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.v_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.out_buf as int].dtype == spec.out_dtype,
        spec.out_dtype is Bf16 || spec.out_dtype is F32,
        s.domain.buffers@[spec.q_buf as int].shape@.len() == spec.batch_dims@.len() + 3,
        s.domain.buffers@[spec.k_buf as int].shape@.len() == spec.batch_dims@.len() + 3,
        s.domain.buffers@[spec.v_buf as int].shape@.len() == spec.batch_dims@.len() + 3,
        s.domain.buffers@[spec.out_buf as int].shape@.len() == spec.batch_dims@.len() + 3,
        forall|j: int|
            0 <= j < spec.batch_dims@.len() ==> (#[trigger] spec.batch_dims@[j]).matches_extent(
                s.domain.buffers@[spec.q_buf as int].shape@[j],
            ) && spec.batch_dims@[j].matches_extent(s.domain.buffers@[spec.k_buf as int].shape@[j])
                && spec.batch_dims@[j].matches_extent(
                s.domain.buffers@[spec.v_buf as int].shape@[j],
            ) && spec.batch_dims@[j].matches_extent(
                s.domain.buffers@[spec.out_buf as int].shape@[j],
            ),
        s.domain.buffers@[spec.q_buf as int].shape@[spec.batch_dims@.len() as int] == (
        Extent::Const { val: spec.heads as u64 }),
        s.domain.buffers@[spec.k_buf as int].shape@[spec.batch_dims@.len() as int] == (
        Extent::Const { val: spec.kv_heads as u64 }),
        s.domain.buffers@[spec.v_buf as int].shape@[spec.batch_dims@.len() as int] == (
        Extent::Const { val: spec.kv_heads as u64 }),
        s.domain.buffers@[spec.out_buf as int].shape@[spec.batch_dims@.len() as int] == (
        Extent::Const { val: spec.heads as u64 }),
        spec.seq_dim.matches_extent(
            s.domain.buffers@[spec.q_buf as int].shape@[(spec.batch_dims@.len() + 1) as int],
        ),
        spec.seq_dim.matches_extent(
            s.domain.buffers@[spec.k_buf as int].shape@[(spec.batch_dims@.len() + 1) as int],
        ),
        spec.seq_dim.matches_extent(
            s.domain.buffers@[spec.v_buf as int].shape@[(spec.batch_dims@.len() + 1) as int],
        ),
        spec.seq_dim.matches_extent(
            s.domain.buffers@[spec.out_buf as int].shape@[(spec.batch_dims@.len() + 1) as int],
        ),
        s.domain.buffers@[spec.q_buf as int].shape@[(spec.batch_dims@.len() + 2) as int] == (
        Extent::Const { val: 128 }),
        s.domain.buffers@[spec.k_buf as int].shape@[(spec.batch_dims@.len() + 2) as int] == (
        Extent::Const { val: 128 }),
        s.domain.buffers@[spec.v_buf as int].shape@[(spec.batch_dims@.len() + 2) as int] == (
        Extent::Const { val: 128 }),
        s.domain.buffers@[spec.out_buf as int].shape@[(spec.batch_dims@.len() + 2) as int] == (
        Extent::Const { val: 128 }),
        buffer_input_ok(s, inp, spec.q_buf as int),
        buffer_input_ok(s, inp, spec.k_buf as int),
        buffer_input_ok(s, inp, spec.v_buf as int),
        forall|cs: Shape|
            inside(buffer_shape(s, inp, spec.v_buf as int), cs) ==> {
                let bits = #[trigger] tensor_bits(inp, spec.v_buf as int, cs);
                Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
            },
        inside(buffer_shape(s, inp, spec.out_buf as int), p),
        ast.shape(s.math.nodes@, spec),
    ensures
        output_def_well_formed(s, spec.out_buf, &spec.root),
        ({
            let (b_flat, head, i, comp) = split_out_coord(spec, inp, p);
            let seq_len = spec.seq_dim.eval(inp);
            let xs = row_samples(s, inp, spec, b_flat, head, i, comp);
            let exact0 = xs.fold(0, seq_len, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            let ev = out_expr_eval(s, inp, p);
            &&& exact0.normalized() == Some(y)
            &&& y.wf() && y.abs().le(Cut::point(1real))
            &&& expr_w::denotes(ev, y)
            &&& reference_value_defined(spec.out_dtype, ev)
        }),
{
    hide(eval_node);
    hide(expr_sort);
    let r = spec.batch_dims@.len() as int;
    let rank = r + 3;
    let bsh = eval_dims(spec.batch_dims@, inp);
    let seq_len = spec.seq_dim.eval(inp);
    let q_sh = bsh.push(spec.heads as int).push(seq_len).push(128);
    let kv_sh = bsh.push(spec.kv_heads as int).push(seq_len).push(128);
    assert(buffer_shape(s, inp, spec.q_buf as int) =~= q_sh);
    assert(buffer_shape(s, inp, spec.k_buf as int) =~= kv_sh);
    assert(buffer_shape(s, inp, spec.v_buf as int) =~= kv_sh);
    assert(buffer_shape(s, inp, spec.out_buf as int) =~= q_sh);

    let b_coords = p.subrange(0, r);
    let head = p[r];
    let i = p[r + 1];
    let comp = p[r + 2];
    assert(inside(bsh, b_coords));
    let b_flat = if r == 0 {
        0
    } else {
        horner_flat(bsh, b_coords)
    };
    if r > 0 {
        lemma_horner_coord(bsh, b_coords);
    }
    let group = head / (spec.per_group as int);
    lemma_fundamental_div_mod(head, spec.per_group as int);
    lemma_mod_bound(head, spec.per_group as int);
    assert(0 <= group < spec.kv_heads as int) by (nonlinear_arith)
        requires
            0 <= head < spec.heads as int,
            spec.heads as int == (spec.kv_heads as int) * (spec.per_group as int),
            spec.per_group > 0,
            head == (spec.per_group as int) * group + (head % (spec.per_group as int)),
            0 <= head % (spec.per_group as int) < spec.per_group as int,
    ;

    assert forall|j: int| 0 <= j < seq_len implies {
        let bits = #[trigger] v_entry_bits(s, inp, spec, b_flat, group, comp, j);
        Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
    } by {
        lemma_md_horner_flat(bsh, b_coords, spec.kv_heads as int, seq_len, group, j, comp);
        let k_row = (b_flat * (spec.kv_heads as int) + group) * seq_len + j;
        let _tb = tensor_bits(inp, spec.v_buf as int, coord(kv_sh, k_row * 128 + comp));
        assert(old_bits(inp, spec.v_buf as int, coord(kv_sh, k_row * 128 + comp)) == _tb);
    }
    lemma_row_samples_wf(s, inp, spec, b_flat, head, i, comp);

    let xs = row_samples(s, inp, spec, b_flat, head, i, comp);
    let env = expr_w::Environment {
        op: *s,
        nodes: s.math.nodes@,
        input: *inp,
        coords: p,
        locals: Seq::empty(),
    };
    let sums = expr_w::Sums {
        mass: expr_w::Sum { step: ast.mass_step, acc: ast.mass_acc, term: ast.mass_term },
        numerator: expr_w::Sum { step: ast.num_step, acc: ast.num_acc, term: ast.num_term },
        weight: ast.weight_id,
        value: ast.v_read,
    };
    let outer_sorts = seq![Sort::Int, Sort::Real];
    let empty_sorts = Seq::<Sort>::empty();
    assert(seq![Sort::Int, Sort::Real] + empty_sorts =~= outer_sorts);

    assert(sums.paired(env, xs, 0, seq_len) && expr_sort(s, rank, outer_sorts, &ast.v_read) == Some(
        Sort::Real,
    ) && expr_sort(s, rank, outer_sorts, &ast.weight_id) == Some(Sort::Real)) by {
        assert(value_valid(Value::Int(0)));
        lemma_eval_md_leaf(s, inp, spec, ast, p, b_flat, head, i, comp, group, 0, Value::Int(0));
        assert forall|j: int, acc: Value|
            0 <= j < seq_len && value_valid(acc) implies #[trigger] sums.leaves(
            env,
            xs,
            j,
            acc,
        ) by {
            lemma_eval_md_leaf(s, inp, spec, ast, p, b_flat, head, i, comp, group, j, acc);
        }
    }

    lemma_eval_dim_or_len(
        s,
        inp,
        p,
        Seq::empty(),
        empty_sorts,
        rank,
        ast.s_hi_num,
        spec.seq_dim,
        spec.out_buf,
        (r + 1) as u32,
    );
    lemma_eval_dim_or_len(
        s,
        inp,
        p,
        Seq::empty(),
        empty_sorts,
        rank,
        ast.s_hi_mass,
        spec.seq_dim,
        spec.out_buf,
        (r + 1) as u32,
    );
    lemma_sort_leaf(s, rank, outer_sorts, ast.mass_acc, Sort::Real);
    lemma_sort_bin(
        s,
        rank,
        outer_sorts,
        ast.mass_step,
        BinaryOp::Add,
        ast.mass_acc,
        ast.mass_term,
        Sort::Real,
        Sort::Real,
    );
    lemma_sort_leaf(s, rank, outer_sorts, ast.num_acc, Sort::Real);
    lemma_sort_bin(
        s,
        rank,
        outer_sorts,
        ast.num_term,
        BinaryOp::Mul,
        ast.weight_id,
        ast.v_read,
        Sort::Real,
        Sort::Real,
    );
    lemma_sort_bin(
        s,
        rank,
        outer_sorts,
        ast.num_step,
        BinaryOp::Add,
        ast.num_acc,
        ast.num_term,
        Sort::Real,
        Sort::Real,
    );
    match node_at(s.math.nodes@, ast.mass_fold) {
        Some(Expr::Fold { init, lo, hi, step }) => {
            lemma_sort_leaf(s, rank, empty_sorts, init, Sort::Real);
            lemma_sort_leaf(s, rank, empty_sorts, lo, Sort::Int);
            lemma_sort_fold(s, rank, empty_sorts, ast.mass_fold, init, lo, hi, step);
            lemma_eval_leaf_val(s, inp, p, Seq::empty(), init, Value::Real(exact(0real)));
            lemma_eval_leaf_val(s, inp, p, Seq::empty(), lo, Value::Int(0));
        },
        _ => {},
    }
    match node_at(s.math.nodes@, ast.num_fold) {
        Some(Expr::Fold { init, lo, hi, step }) => {
            lemma_sort_leaf(s, rank, empty_sorts, init, Sort::Real);
            lemma_sort_leaf(s, rank, empty_sorts, lo, Sort::Int);
            lemma_sort_fold(s, rank, empty_sorts, ast.num_fold, init, lo, hi, step);
            lemma_eval_leaf_val(s, inp, p, Seq::empty(), init, Value::Real(exact(0real)));
            lemma_eval_leaf_val(s, inp, p, Seq::empty(), lo, Value::Int(0));
        },
        _ => {},
    }
    lemma_sort_bin(
        s,
        rank,
        empty_sorts,
        spec.root,
        BinaryOp::Div,
        ast.num_fold,
        ast.mass_fold,
        Sort::Real,
        Sort::Real,
    );

    lemma_point(0real);
    assert(env.seeded(ast.mass_fold, ast.mass_step, 0, seq_len));
    assert(env.seeded(ast.num_fold, ast.num_step, 0, seq_len));
    verimath_check::model_proofs::opspec::weighted::lemma_quotient(
        env,
        sums,
        xs,
        0,
        seq_len,
        ast.mass_fold,
        ast.num_fold,
        spec.root,
        Cut::point(0real),
    );
    let exact0 = xs.fold(0, seq_len, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    let ev = out_expr_eval(s, inp, p);
    assert(expr_w::denotes(ev, y));
    lemma_denotes_defined(spec.out_dtype, ev, y);
}

} // verus!
