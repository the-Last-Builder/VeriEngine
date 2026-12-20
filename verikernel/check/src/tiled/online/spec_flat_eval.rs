//! Sort well-formedness and `weighted::Samples::fold` evaluation proofs
//! for 1D flattened `[H*S*128]` / `[KV*S*128]` `Expr::At` specifications.
use super::spec_domain::*;
use super::spec_eval::*;
use super::spec_flat::*;
use super::spec_types::*;
use crate::tiled::contraction_eval::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_check::model_proofs::analysis::*;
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

use super::spec_flat_leaf::*;
pub(super) use super::spec_flat_sort::*;

verus! {

pub(super) proof fn lemma_eval_flat1d_dot_read(
    s: &OpSpec,
    inp: &InputState,
    spec: &OnlineReduceSpec,
    ast: Flat1DAst,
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
        0 < spec.heads <= 65536 && 0 < spec.kv_heads <= spec.heads && spec.per_group > 0,
        spec.heads as int == (spec.kv_heads as int) * (spec.per_group as int),
        0 < spec.seq_dim.min_val() <= 65536,
        spec.seq_dim == DimSource::Const(spec.seq_dim.min_val()),
        (spec.q_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.q_buf as int),
        (spec.k_buf as int) < s.domain.buffers@.len() && readable_buffer(s, spec.k_buf as int),
        s.domain.buffers@[spec.q_buf as int].dtype == Storage::Bf16,
        s.domain.buffers@[spec.k_buf as int].dtype == Storage::Bf16,
        buffer_input_ok(s, inp, spec.q_buf as int),
        buffer_input_ok(s, inp, spec.k_buf as int),
        buffer_shape(s, inp, spec.q_buf as int) == seq![
            (spec.heads as int) * (spec.seq_dim.min_val() as int) * 128,
        ],
        buffer_shape(s, inp, spec.k_buf as int) == seq![
            (spec.kv_heads as int) * (spec.seq_dim.min_val() as int) * 128,
        ],
        0 <= head < spec.heads as int,
        0 <= i < spec.seq_dim.min_val() as int,
        0 <= j < spec.seq_dim.min_val() as int,
        0 <= d < 128,
        group == head / (spec.per_group as int),
        0 <= group < spec.kv_heads as int,
        value_valid(a),
        ast.shape(s.math.nodes@, spec),
    ensures
        ({
            let time = spec.seq_dim.min_val() as int;
            let q_row = head * time + i;
            let k_row = group * time + j;
            let pair_idx = q_row * time + j;
            let pcoords = seq![pair_idx];
            let dframe = dot_frame(d, a, frame);
            let q_sh = buffer_shape(s, inp, spec.q_buf as int);
            let k_sh = buffer_shape(s, inp, spec.k_buf as int);
            let qb = old_bits(inp, spec.q_buf as int, coord(q_sh, q_row * 128 + d));
            let kb = old_bits(inp, spec.k_buf as int, coord(k_sh, k_row * 128 + d));
            &&& eval_node(s, s.math.nodes@, inp, pcoords, dframe, &ast.q_at) == Value::Real(
                exact(Storage::Bf16.decode(qb)),
            )
            &&& eval_node(s, s.math.nodes@, inp, pcoords, dframe, &ast.k_at) == Value::Real(
                exact(Storage::Bf16.decode(kb)),
            )
        }),
{
    hide(eval_node);
    let time = spec.seq_dim.min_val() as int;
    let heads = spec.heads as int;
    let kv = spec.kv_heads as int;
    let q_len = heads * time * 128;
    let kv_len = kv * time * 128;
    let q_row = head * time + i;
    let k_row = group * time + j;
    let pair_idx = q_row * time + j;
    let pcoords = seq![pair_idx];
    let dframe = dot_frame(d, a, frame);
    let q_sh = buffer_shape(s, inp, spec.q_buf as int);
    let k_sh = buffer_shape(s, inp, spec.k_buf as int);
    assert(dframe[0] == Value::Int(d));
    assert(0 <= q_row < heads * time) by (nonlinear_arith)
        requires
            0 <= head < heads,
            0 <= i < time,
            q_row == head * time + i,
    ;
    assert(0 <= k_row < kv * time) by (nonlinear_arith)
        requires
            0 <= group < kv,
            0 <= j < time,
            k_row == group * time + j,
    ;
    assert(0 <= q_row * 128 + d < q_len) by (nonlinear_arith)
        requires
            0 <= q_row < heads * time,
            0 <= d < 128,
            q_len == heads * time * 128,
    ;
    assert(0 <= k_row * 128 + d < kv_len) by (nonlinear_arith)
        requires
            0 <= k_row < kv * time,
            0 <= d < 128,
            kv_len == kv * time * 128,
    ;
    lemma_fundamental_div_mod_converse(pair_idx, time, q_row, j);
    lemma_fundamental_div_mod_converse(q_row, time, head, i);
    assert(q_sh.len() == 1 && q_sh[0] == q_len && q_sh.skip(1).len() == 0);
    assert(k_sh.len() == 1 && k_sh[0] == kv_len && k_sh.skip(1).len() == 0);
    assert(size(q_sh.skip(1)) == 1nat && size(k_sh.skip(1)) == 1nat);
    assert(size(q_sh) == (q_len as nat) * 1nat && size(k_sh) == (kv_len as nat) * 1nat);
    lemma_horner_coord(q_sh, seq![q_row * 128 + d]);
    lemma_horner_coord(k_sh, seq![k_row * 128 + d]);
    assert(coord(q_sh, q_row * 128 + d) =~= seq![q_row * 128 + d]);
    assert(coord(k_sh, k_row * 128 + d) =~= seq![k_row * 128 + d]);

    lemma_eval_leaf_val(s, inp, pcoords, dframe, ast.pair_id, Value::Int(pair_idx));
    lemma_eval_leaf_val(s, inp, pcoords, dframe, ast.time_id, Value::Int(time));
    lemma_eval_int_bin(
        s,
        inp,
        pcoords,
        dframe,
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
        dframe,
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
        dframe,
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
                lemma_eval_leaf_val(
                    s,
                    inp,
                    pcoords,
                    dframe,
                    rhs,
                    Value::Int(spec.per_group as int),
                );
                lemma_eval_int_bin(
                    s,
                    inp,
                    pcoords,
                    dframe,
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
        dframe,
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
        dframe,
        ast.key_id,
        BinaryOp::Add,
        ast.group_base,
        ast.j_id,
        group * time,
        j,
        k_row,
    );
    lemma_eval_leaf_val(s, inp, pcoords, dframe, ast.feat_w, Value::Int(128));
    lemma_eval_int_bin(
        s,
        inp,
        pcoords,
        dframe,
        ast.q_base,
        BinaryOp::Mul,
        ast.query_id,
        ast.feat_w,
        q_row,
        128,
        q_row * 128,
    );
    lemma_eval_int_bin(
        s,
        inp,
        pcoords,
        dframe,
        ast.k_base,
        BinaryOp::Mul,
        ast.key_id,
        ast.feat_w,
        k_row,
        128,
        k_row * 128,
    );
    lemma_eval_leaf_val(s, inp, pcoords, dframe, ast.q_d, Value::Int(d));
    lemma_eval_leaf_val(s, inp, pcoords, dframe, ast.k_d, Value::Int(d));
    lemma_eval_int_bin(
        s,
        inp,
        pcoords,
        dframe,
        ast.q_idx,
        BinaryOp::Add,
        ast.q_base,
        ast.q_d,
        q_row * 128,
        d,
        q_row * 128 + d,
    );
    lemma_eval_int_bin(
        s,
        inp,
        pcoords,
        dframe,
        ast.k_idx,
        BinaryOp::Add,
        ast.k_base,
        ast.k_d,
        k_row * 128,
        d,
        k_row * 128 + d,
    );
    let q_v = Value::Real(
        exact(Storage::Bf16.decode(old_bits(inp, spec.q_buf as int, seq![q_row * 128 + d]))),
    );
    let k_v = Value::Real(
        exact(Storage::Bf16.decode(old_bits(inp, spec.k_buf as int, seq![k_row * 128 + d]))),
    );
    assert(0 <= q_row * 128 + d < q_len && q_len <= u64::MAX && 0 <= k_row * 128 + d < kv_len
        && kv_len <= u64::MAX) by (nonlinear_arith)
        requires
            0 < spec.heads <= 65536,
            0 < spec.kv_heads <= spec.heads,
            0 < time <= 65536,
            0 <= head < spec.heads as int,
            0 <= group < spec.kv_heads as int,
            0 <= i < time,
            0 <= j < time,
            0 <= d < 128,
            q_row == head * time + i,
            k_row == group * time + j,
            q_len == (spec.heads as int) * time * 128,
            kv_len == (spec.kv_heads as int) * time * 128,
    ;
    lemma_eval_leaf_val(
        s,
        inp,
        seq![q_row * 128 + d],
        dframe,
        ast.q_coord,
        Value::Int(q_row * 128 + d),
    );
    lemma_eval_leaf_val(
        s,
        inp,
        seq![k_row * 128 + d],
        dframe,
        ast.k_coord,
        Value::Int(k_row * 128 + d),
    );
    lemma_eval_at_and_read(s, inp, seq![q_row * 128 + d], dframe, ast.q_read, q_v);
    lemma_eval_at_and_read(s, inp, seq![k_row * 128 + d], dframe, ast.k_read, k_v);
    lemma_eval_at_and_read(s, inp, pcoords, dframe, ast.q_at, q_v);
    lemma_eval_at_and_read(s, inp, pcoords, dframe, ast.k_at, k_v);
}

/// Evaluate a matched `Flat1DAst` at output coordinate `p` and prove exact
/// equivalence with `row_samples(...).fold(0, S, Cut::point(0real)).normalized()`.
pub(super) proof fn lemma_eval_flat1d(
    s: &OpSpec,
    inp: &InputState,
    spec: &OnlineReduceSpec,
    ast: Flat1DAst,
    p: Shape,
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
        s.math.outputs@.len() == 1 && s.math.outputs@[0].body == spec.root,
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
        forall|idx: int|
            0 <= idx < (spec.kv_heads as int) * (spec.seq_dim.min_val() as int) * 128 ==> {
                let bits = #[trigger] tensor_bits(inp, spec.v_buf as int, seq![idx]);
                Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
            },
        inside(buffer_shape(s, inp, spec.out_buf as int), p),
        ast.shape(s.math.nodes@, spec),
    ensures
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
    let time = spec.seq_dim.min_val() as int;
    let heads = spec.heads as int;
    let kv = spec.kv_heads as int;
    let pg = spec.per_group as int;
    let q_len = heads * time * 128;
    let kv_len = kv * time * 128;
    let v_sh = buffer_shape(s, inp, spec.v_buf as int);

    assert(p.len() == 1 && 0 <= p[0] < q_len);
    let idx = p[0];
    let q_row = idx / 128;
    let comp = idx % 128;
    lemma_fundamental_div_mod(idx, 128);
    lemma_mod_bound(idx, 128);
    assert(0 <= q_row < heads * time) by (nonlinear_arith)
        requires
            0 <= idx < heads * time * 128,
            idx == 128 * q_row + comp,
            0 <= comp < 128,
    ;
    let head = q_row / time;
    let i = q_row % time;
    lemma_fundamental_div_mod(q_row, time);
    lemma_mod_bound(q_row, time);
    assert(0 <= head < heads) by (nonlinear_arith)
        requires
            0 <= q_row < heads * time,
            q_row == time * head + i,
            0 <= i < time,
    ;
    let group = head / pg;
    lemma_fundamental_div_mod(head, pg);
    lemma_mod_bound(head, pg);
    assert(0 <= group < kv) by (nonlinear_arith)
        requires
            0 <= head < heads,
            heads == kv * pg,
            pg > 0,
            head == pg * group + (head % pg),
            0 <= head % pg < pg,
    ;
    assert(q_row == head * time + i) by (nonlinear_arith)
        requires
            q_row == time * head + i,
    ;
    assert(p =~= seq![(head * time + i) * 128 + comp]);
    assert(split_out_coord(spec, inp, p) == (0, head, i, comp));

    assert(v_sh.len() == 1 && v_sh[0] == kv_len && v_sh.skip(1).len() == 0);
    assert(size(v_sh.skip(1)) == 1nat && size(v_sh) == (kv_len as nat) * 1nat);
    assert forall|j: int| 0 <= j < time implies {
        let bits = #[trigger] v_entry_bits(s, inp, spec, 0, group, comp, j);
        Storage::Bf16.finite(bits) && abs(Storage::Bf16.decode(bits)) <= 1real
    } by {
        let k_row = group * time + j;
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
        lemma_horner_coord(v_sh, seq![k_row * 128 + comp]);
        assert(coord(v_sh, k_row * 128 + comp) =~= seq![k_row * 128 + comp]);
        let _tb = tensor_bits(inp, spec.v_buf as int, seq![k_row * 128 + comp]);
        assert(old_bits(inp, spec.v_buf as int, seq![k_row * 128 + comp]) == _tb);
        assert((0 * kv + group) * time + j == k_row);
        assert(v_entry_bits(s, inp, spec, 0, group, comp, j) == _tb);
    }
    lemma_row_samples_wf(s, inp, spec, 0, head, i, comp);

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

    assert(sums.paired(env, xs, 0, time)) by {
        assert forall|j: int, acc: Value|
            0 <= j < time && value_valid(acc) implies #[trigger] sums.leaves(env, xs, j, acc) by {
            lemma_eval_flat1d_leaf(s, inp, spec, ast, p, head, i, comp, group, j, acc);
        }
    }

    lemma_point(0real);
    assert(env.seeded(ast.mass_fold, ast.mass_step, 0, time)) by {
        match node_at(s.math.nodes@, ast.mass_fold) {
            Some(Expr::Fold { init, lo, hi, .. }) => {
                lemma_eval_leaf_val(s, inp, p, Seq::empty(), init, Value::Real(exact(0real)));
                lemma_eval_leaf_val(s, inp, p, Seq::empty(), lo, Value::Int(0));
                lemma_eval_leaf_val(s, inp, p, Seq::empty(), hi, Value::Int(time));
            },
            _ => {},
        }
    }
    assert(env.seeded(ast.num_fold, ast.num_step, 0, time)) by {
        match node_at(s.math.nodes@, ast.num_fold) {
            Some(Expr::Fold { init, lo, hi, .. }) => {
                lemma_eval_leaf_val(s, inp, p, Seq::empty(), init, Value::Real(exact(0real)));
                lemma_eval_leaf_val(s, inp, p, Seq::empty(), lo, Value::Int(0));
                lemma_eval_leaf_val(s, inp, p, Seq::empty(), hi, Value::Int(time));
            },
            _ => {},
        }
    }
    verimath_check::model_proofs::opspec::weighted::lemma_quotient(
        env,
        sums,
        xs,
        0,
        time,
        ast.mass_fold,
        ast.num_fold,
        spec.root,
        Cut::point(0real),
    );
    let exact0 = xs.fold(0, time, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    let ev = out_expr_eval(s, inp, p);
    assert(expr_w::denotes(ev, y));
    lemma_denotes_defined(spec.out_dtype, ev, y);
}

} // verus!
