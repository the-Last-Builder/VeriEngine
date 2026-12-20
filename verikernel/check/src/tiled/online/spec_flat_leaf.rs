//! Per-key leaf evaluation proof for 1D flattened `[H*S*128]` / `[KV*S*128]`
//! `Expr::At` specifications.
use super::spec_domain::*;
use super::spec_eval::*;
use super::spec_flat::*;
use super::spec_flat_eval::*;
use super::spec_types::*;
use crate::tiled::contraction_eval::*;
use verimath_check::model_proofs::analysis::weighted::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::opspec::expr::weighted::{self as expr_w, *};
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::Quantity;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{BinaryOp, Expr, OpSpec, Sort, Storage, UnaryOp, ValueId};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_eval_flat1d_leaf(
    s: &OpSpec,
    inp: &InputState,
    spec: &OnlineReduceSpec,
    ast: Flat1DAst,
    p: Shape,
    head: int,
    i: int,
    comp: int,
    group: int,
    j: int,
    acc: Value,
)
    requires
        graph_ordered(s.math.nodes@),
        0 < spec.heads <= 65536 && 0 < spec.kv_heads <= spec.heads && spec.per_group > 0,
        spec.heads as int == (spec.kv_heads as int) * (spec.per_group as int),
        0 < spec.seq_dim.min_val() <= 65536,
        spec.seq_dim == DimSource::Const(spec.seq_dim.min_val()),
        (spec.q_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.q_buf as int),
        (spec.k_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.k_buf as int),
        (spec.v_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.v_buf as int),
        (spec.out_buf as int) < s.domain.buffers@.len(),
        s.domain.buffers@[spec.q_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.k_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.v_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.out_buf as int].dtype == spec.out_dtype,
        spec.out_dtype is Bf16 || spec.out_dtype is F32,
        buffer_input_ok(s, inp, spec.q_buf as int),
        buffer_input_ok(s, inp, spec.k_buf as int),
        buffer_input_ok(s, inp, spec.v_buf as int),
        buffer_shape(s, inp, spec.q_buf as int) == seq![
            (spec.heads as int) * (spec.seq_dim.min_val() as int) * 128,
        ],
        buffer_shape(s, inp, spec.k_buf as int) == seq![
            (spec.kv_heads as int) * (spec.seq_dim.min_val() as int) * 128,
        ],
        buffer_shape(s, inp, spec.v_buf as int) == seq![
            (spec.kv_heads as int) * (spec.seq_dim.min_val() as int) * 128,
        ],
        buffer_shape(s, inp, spec.out_buf as int) == seq![
            (spec.heads as int) * (spec.seq_dim.min_val() as int) * 128,
        ],
        0 <= head < spec.heads as int,
        0 <= i < spec.seq_dim.min_val() as int,
        0 <= comp < 128,
        group == head / (spec.per_group as int),
        0 <= group < spec.kv_heads as int,
        p == seq![(head * (spec.seq_dim.min_val() as int) + i) * 128 + comp],
        0 <= j < spec.seq_dim.min_val() as int,
        value_valid(acc),
        ast.shape(s.math.nodes@, spec),
        row_samples(s, inp, spec, 0, head, i, comp).wf(),
    ensures
        ({
            let xs = row_samples(s, inp, spec, 0, head, i, comp);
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
                weight: ast.weight_at,
                value: ast.v_at,
            };
            sums.leaves(env, xs, j, acc)
        }),
{
    hide(eval_node);
    hide(expr_sort);
    let time = spec.seq_dim.min_val() as int;
    let heads = spec.heads as int;
    let kv = spec.kv_heads as int;
    let kv_len = kv * time * 128;
    let pairs = heads * time * time;
    let q_sh = buffer_shape(s, inp, spec.q_buf as int);
    let k_sh = buffer_shape(s, inp, spec.k_buf as int);
    let v_sh = buffer_shape(s, inp, spec.v_buf as int);
    let q_row = head * time + i;
    let idx = q_row * 128 + comp;
    let xs = row_samples(s, inp, spec, 0, head, i, comp);
    let env = expr_w::Environment {
        op: *s,
        nodes: s.math.nodes@,
        input: *inp,
        coords: p,
        locals: Seq::empty(),
    };
    let frame = seq![Value::Int(j), acc] + Seq::<Value>::empty();
    assert(frame =~= seq![Value::Int(j), acc]);
    let pair_idx = q_row * time + j;
    let k_row = group * time + j;
    assert(0 <= q_row < heads * time) by (nonlinear_arith)
        requires
            0 <= head < heads,
            0 <= i < time,
            q_row == head * time + i,
    ;
    assert(0 <= pair_idx < pairs) by (nonlinear_arith)
        requires
            0 <= q_row < heads * time,
            0 <= j < time,
            pairs == heads * time * time,
            pair_idx == q_row * time + j,
    ;
    assert(0 <= k_row < kv * time) by (nonlinear_arith)
        requires
            0 <= group < kv,
            0 <= j < time,
            k_row == group * time + j,
    ;
    assert(0 <= k_row * 128 + comp < kv_len) by (nonlinear_arith)
        requires
            0 <= k_row < kv * time,
            0 <= comp < 128,
            kv_len == kv * time * 128,
    ;
    lemma_fundamental_div_mod_converse(pair_idx, time, q_row, j);
    lemma_fundamental_div_mod_converse(q_row, time, head, i);
    lemma_fundamental_div_mod_converse(idx, 128, q_row, comp);

    lemma_eval_leaf_val(s, inp, p, frame, ast.out_coord, Value::Int(idx));
    lemma_eval_leaf_val(s, inp, p, frame, ast.out_w, Value::Int(128));
    lemma_eval_leaf_val(s, inp, p, frame, ast.out_stride, Value::Int(time));
    lemma_eval_int_bin(
        s,
        inp,
        p,
        frame,
        ast.out_row,
        BinaryOp::FloorDiv,
        ast.out_coord,
        ast.out_w,
        idx,
        128,
        q_row,
    );
    lemma_eval_int_bin(
        s,
        inp,
        p,
        frame,
        ast.first_id,
        BinaryOp::Mul,
        ast.out_row,
        ast.out_stride,
        q_row,
        time,
        q_row * time,
    );
    lemma_eval_leaf_val(s, inp, p, frame, ast.mass_j, Value::Int(j));
    lemma_eval_leaf_val(s, inp, p, frame, ast.weight_j, Value::Int(j));
    lemma_eval_int_bin(
        s,
        inp,
        p,
        frame,
        ast.mass_idx,
        BinaryOp::Add,
        ast.first_id,
        ast.mass_j,
        q_row * time,
        j,
        pair_idx,
    );
    lemma_eval_int_bin(
        s,
        inp,
        p,
        frame,
        ast.weight_idx,
        BinaryOp::Add,
        ast.first_id,
        ast.weight_j,
        q_row * time,
        j,
        pair_idx,
    );
    lemma_eval_int_bin(
        s,
        inp,
        p,
        frame,
        ast.comp_id,
        BinaryOp::Mod,
        ast.out_coord,
        ast.out_w,
        idx,
        128,
        comp,
    );

    let pcoords = seq![pair_idx];
    lemma_eval_leaf_val(s, inp, pcoords, frame, ast.pair_id, Value::Int(pair_idx));
    lemma_eval_leaf_val(s, inp, pcoords, frame, ast.time_id, Value::Int(time));
    lemma_eval_int_bin(
        s,
        inp,
        pcoords,
        frame,
        ast.query_id,
        BinaryOp::FloorDiv,
        ast.pair_id,
        ast.time_id,
        pair_idx,
        time,
        q_row,
    );
    lemma_eval_int_bin(
        s,
        inp,
        pcoords,
        frame,
        ast.j_id,
        BinaryOp::Mod,
        ast.pair_id,
        ast.time_id,
        pair_idx,
        time,
        j,
    );
    lemma_eval_int_bin(
        s,
        inp,
        pcoords,
        frame,
        ast.head_id,
        BinaryOp::FloorDiv,
        ast.query_id,
        ast.time_id,
        q_row,
        time,
        head,
    );
    if !(spec.per_group == 1 && ast.group_id == ast.head_id) {
        match node_at(s.math.nodes@, ast.group_id) {
            Some(Expr::Binary { lhs, rhs, .. }) => {
                lemma_eval_leaf_val(s, inp, pcoords, frame, rhs, Value::Int(spec.per_group as int));
                lemma_eval_int_bin(
                    s,
                    inp,
                    pcoords,
                    frame,
                    ast.group_id,
                    BinaryOp::FloorDiv,
                    lhs,
                    rhs,
                    head,
                    spec.per_group as int,
                    group,
                );
            },
            _ => {},
        }
    }
    lemma_eval_int_bin(
        s,
        inp,
        pcoords,
        frame,
        ast.group_base,
        BinaryOp::Mul,
        ast.group_id,
        ast.time_id,
        group,
        time,
        group * time,
    );
    lemma_eval_int_bin(
        s,
        inp,
        pcoords,
        frame,
        ast.key_id,
        BinaryOp::Add,
        ast.group_base,
        ast.j_id,
        group * time,
        j,
        k_row,
    );
    assert(0 <= pair_idx < heads * time * time && heads * time * time <= u64::MAX && 0 <= k_row
        * 128 + comp < kv_len && kv_len <= u64::MAX) by (nonlinear_arith)
        requires
            0 < heads <= 65536,
            0 < kv <= heads,
            0 < time <= 65536,
            0 <= head < heads,
            0 <= group < kv,
            0 <= i < time,
            0 <= j < time,
            0 <= comp < 128,
            q_row == head * time + i,
            k_row == group * time + j,
            pair_idx == q_row * time + j,
            kv_len == kv * time * 128,
    ;
    lemma_eval_at_and_read(s, inp, p, frame, ast.key_at, Value::Int(k_row));
    lemma_eval_int_bin(
        s,
        inp,
        p,
        frame,
        ast.v_base,
        BinaryOp::Mul,
        ast.key_at,
        ast.out_w,
        k_row,
        128,
        k_row * 128,
    );
    lemma_eval_int_bin(
        s,
        inp,
        p,
        frame,
        ast.v_idx,
        BinaryOp::Add,
        ast.v_base,
        ast.comp_id,
        k_row * 128,
        comp,
        k_row * 128 + comp,
    );

    assert(v_sh.len() == 1 && v_sh[0] == kv_len && v_sh.skip(1).len() == 0);
    assert(size(v_sh.skip(1)) == 1nat && size(v_sh) == (kv_len as nat) * 1nat);
    lemma_horner_coord(v_sh, seq![k_row * 128 + comp]);
    assert(coord(v_sh, k_row * 128 + comp) =~= seq![k_row * 128 + comp]);
    let v_bits = old_bits(inp, spec.v_buf as int, seq![k_row * 128 + comp]);
    let v_val = Value::Real(exact(Storage::Bf16.decode(v_bits)));
    lemma_eval_leaf_val(
        s,
        inp,
        seq![k_row * 128 + comp],
        frame,
        ast.v_coord,
        Value::Int(k_row * 128 + comp),
    );
    lemma_eval_at_and_read(s, inp, seq![k_row * 128 + comp], frame, ast.v_read, v_val);
    lemma_eval_at_and_read(s, inp, p, frame, ast.v_at, v_val);
    lemma_denotes_exact_real(Storage::Bf16.decode(v_bits));
    assert(expr_w::denotes(env.at(frame, ast.v_at), xs.values[j]));

    assert forall|d: int, a: Value| 0 <= d < 128 && value_valid(a) implies {
        let dframe = #[trigger] dot_frame(d, a, frame);
        let qb = old_bits(inp, spec.q_buf as int, coord(q_sh, q_row * 128 + d));
        let kb = old_bits(inp, spec.k_buf as int, coord(k_sh, k_row * 128 + d));
        &&& eval_node(s, s.math.nodes@, inp, pcoords, dframe, &ast.q_at) == Value::Real(
            exact(Storage::Bf16.decode(qb)),
        )
        &&& eval_node(s, s.math.nodes@, inp, pcoords, dframe, &ast.k_at) == Value::Real(
            exact(Storage::Bf16.decode(kb)),
        )
    } by {
        lemma_eval_flat1d_dot_read(s, inp, spec, ast, head, i, group, j, d, a, frame);
    }
    lemma_eval_dot_fold_steps(
        s,
        inp,
        pcoords,
        frame,
        ast.dot_step,
        ast.dot_acc,
        ast.dot_term,
        ast.q_at,
        ast.k_at,
        spec.q_buf as int,
        spec.k_buf as int,
        q_sh,
        k_sh,
        q_row,
        k_row,
        0,
        Value::Real(exact(0real)),
    );
    let dot_v = eval_steps(
        s,
        s.math.nodes@,
        inp,
        pcoords,
        frame,
        None,
        ast.dot_step,
        0,
        128,
        Value::Real(exact(0real)),
    );
    assert(eval_node(s, s.math.nodes@, inp, pcoords, frame, &ast.dot_id) == dot_v) by {
        match node_at(s.math.nodes@, ast.dot_id) {
            Some(Expr::Fold { init, lo, hi, .. }) => {
                lemma_eval_leaf_val(s, inp, pcoords, frame, init, Value::Real(exact(0real)));
                lemma_eval_leaf_val(s, inp, pcoords, frame, lo, Value::Int(0));
                lemma_eval_leaf_val(s, inp, pcoords, frame, hi, Value::Int(128));
                reveal(eval_node);
            },
            _ => {},
        }
    }
    lemma_eval_scaled_exp(dot_v);
    lemma_eval_leaf_val(s, inp, pcoords, frame, ast.feat_w, Value::Int(128));
    let div_v = eval_unary(UnaryOp::Sqrt, Value::Real(exact(128real)));
    let sc_v = eval_binary(BinaryOp::Div, dot_v, div_v);
    let exp_v = eval_unary(UnaryOp::Exp, sc_v);
    assert(eval_node(s, s.math.nodes@, inp, pcoords, frame, &ast.exp_id) == exp_v) by {
        reveal(eval_node);
        assert(eval_node(s, s.math.nodes@, inp, pcoords, frame, &ast.dim_id) == Value::Real(
            exact(128real),
        ));
        assert(eval_node(s, s.math.nodes@, inp, pcoords, frame, &ast.div_id) == div_v);
        assert(eval_node(s, s.math.nodes@, inp, pcoords, frame, &ast.score_id) == sc_v);
    }
    let w_cut = xs.term(j, Cut::point(0real)).mass;
    lemma_point(0real);
    lemma_term(xs, j, Cut::point(0real));
    if spec.mask is Full {
        assert(xs.active[j]);
        lemma_eval_at_and_read(s, inp, p, frame, ast.mass_term, exp_v);
        lemma_eval_at_and_read(s, inp, p, frame, ast.weight_at, exp_v);
        assert(Quantity::read(exp_v) == Some(Quantity::exact(w_cut)));
    } else {
        lemma_eval_int_bin(
            s,
            inp,
            pcoords,
            frame,
            ast.i_id,
            BinaryOp::Mod,
            ast.query_id,
            ast.time_id,
            q_row,
            time,
            i,
        );
        let outer_sorts = seq![Sort::Int, Sort::Real];
        lemma_sort_leaf(s, 1, outer_sorts, ast.pair_id, Sort::Int);
        lemma_sort_leaf(s, 1, outer_sorts, ast.time_id, Sort::Int);
        lemma_sort_bin(
            s,
            1,
            outer_sorts,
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
            outer_sorts,
            ast.i_id,
            BinaryOp::Mod,
            ast.query_id,
            ast.time_id,
            Sort::Int,
            Sort::Int,
        );
        lemma_sort_bin(
            s,
            1,
            outer_sorts,
            ast.j_id,
            BinaryOp::Mod,
            ast.pair_id,
            ast.time_id,
            Sort::Int,
            Sort::Int,
        );
        lemma_eval_mask_ast(
            s,
            inp,
            pcoords,
            frame,
            outer_sorts,
            1,
            spec.mask,
            ast.mask_ast,
            ast.i_id,
            ast.j_id,
            i,
            j,
        );
        lemma_eval_leaf_val(s, inp, pcoords, frame, ast.zero_w->Some_0, Value::Real(exact(0real)));
        let ch_v = if xs.active[j] {
            exp_v
        } else {
            Value::Real(exact(0real))
        };
        assert(eval_node(s, s.math.nodes@, inp, pcoords, frame, &ast.choice) == ch_v) by {
            reveal(eval_node);
        }
        lemma_eval_at_and_read(s, inp, p, frame, ast.mass_term, ch_v);
        lemma_eval_at_and_read(s, inp, p, frame, ast.weight_at, ch_v);
        if !xs.active[j] {
            lemma_denotes_exact_real(0real);
        }
        assert(Quantity::read(ch_v) == Some(Quantity::exact(w_cut)));
    }
}

} // verus!
