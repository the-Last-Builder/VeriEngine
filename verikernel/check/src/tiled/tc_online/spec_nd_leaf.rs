//! Outer leaf evaluation, `Samples` well-formedness, and `weighted::lemma_quotient`
//! equivalence proof for 4D `[B, H, S, D]` (`D in {64, 128}`) causal online specs.
use super::spec_nd_eval::*;
use super::spec_nd_step::*;
use super::spec_nd_types::*;
use crate::tiled::contraction_eval::*;
use crate::tiled::online::spec_eval_out::*;
use verimath_check::model_proofs::analysis::*;
use verimath_model::analysis::exponential::weighted::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::expr::weighted::{self as expr_w, *};
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::quantity::Quantity;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Expr, Sort, Storage, ValueId};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Evaluate one inner dot iteration `(q_read, k_read)` cleanly isolated from outer folds.
proof fn lemma_eval_dot_reads(ec: TcNdEvalCtx, frame: Seq<Value>, j: int, d: int, a: Value)
    requires
        tc_spec_buffers_ok(&ec.s, &ec.sp),
        domain_assumptions(&ec.s, &ec.inp),
        ec.ast.shape(ec.s.math.nodes@, &ec.sp),
        readable_buffer(&ec.s, ec.sp.q_buf as int) && readable_buffer(&ec.s, ec.sp.k_buf as int),
        inside(buffer_shape(&ec.s, &ec.inp, ec.sp.out_buf as int), ec.p),
        frame.len() == 2 && frame[0] == Value::Int(j),
        0 <= j < ec.sp.seq_len as int && 0 <= d < ec.sp.feat_dim as int && value_valid(a),
    ensures
        ({
            let df = nd_dot_frame(d, a, frame);
            let inner_sorts = seq![Sort::Int, Sort::Real] + seq![Sort::Int, Sort::Real];
            let group = ec.p[1] / (ec.sp.per_group as int);
            let q_sh = buffer_shape(&ec.s, &ec.inp, ec.sp.q_buf as int);
            let k_sh = buffer_shape(&ec.s, &ec.inp, ec.sp.k_buf as int);
            let q_row = (ec.p[0] * (ec.sp.heads as int) + ec.p[1]) * (ec.sp.seq_len as int)
                + ec.p[2];
            let k_row = (ec.p[0] * (ec.sp.kv_heads as int) + group) * (ec.sp.seq_len as int) + j;
            let qb = old_bits(
                &ec.inp,
                ec.sp.q_buf as int,
                coord(q_sh, q_row * (ec.sp.feat_dim as int) + d),
            );
            let kb = old_bits(
                &ec.inp,
                ec.sp.k_buf as int,
                coord(k_sh, k_row * (ec.sp.feat_dim as int) + d),
            );
            &&& eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, df, &ec.ast.q_read)
                == Value::Real(exact(Storage::Bf16.decode(qb)))
            &&& eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, df, &ec.ast.k_read)
                == Value::Real(exact(Storage::Bf16.decode(kb)))
            &&& expr_sort(&ec.s, 4, inner_sorts, &ec.ast.q_read) == Some(Sort::Real)
            &&& expr_sort(&ec.s, 4, inner_sorts, &ec.ast.k_read) == Some(Sort::Real)
        }),
{
    hide(eval_node);
    hide(expr_sort);
    reveal(TcNdAst::shape);
    let (head, i) = (ec.p[1], ec.p[2]);
    let group = head / (ec.sp.per_group as int);
    lemma_fundamental_div_mod(head, ec.sp.per_group as int);
    lemma_mod_bound(head, ec.sp.per_group as int);
    assert(0 <= group < ec.sp.kv_heads as int) by (nonlinear_arith)
        requires
            0 <= head < ec.sp.heads as int,
            ec.sp.heads as int == (ec.sp.kv_heads as int) * (ec.sp.per_group as int),
            ec.sp.per_group > 0,
            head == (ec.sp.per_group as int) * group + (head % (ec.sp.per_group as int)),
            0 <= head % (ec.sp.per_group as int) < ec.sp.per_group as int,
    ;
    let df = nd_dot_frame(d, a, frame);
    let inner_sorts = seq![Sort::Int, Sort::Real] + seq![Sort::Int, Sort::Real];
    assert(df[0] == Value::Int(d) && df[2] == Value::Int(j));
    assert forall|x: ValueId| #[trigger]
        node_at(ec.s.math.nodes@, x) == Some(Expr::Coord { axis: 1 }) implies expr_sort(
        &ec.s,
        4,
        inner_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, df, &x) == Value::Int(
        head,
    ) by {
        reveal(eval_node);
        reveal(expr_sort);
    }
    assert forall|x: ValueId| #[trigger]
        node_at(ec.s.math.nodes@, x) == Some(Expr::Coord { axis: 2 }) implies expr_sort(
        &ec.s,
        4,
        inner_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, df, &x) == Value::Int(
        i,
    ) by {
        reveal(eval_node);
        reveal(expr_sort);
    }
    assert forall|x: ValueId| #[trigger]
        node_at(ec.s.math.nodes@, x) == Some(Expr::Local { depth: 0 }) implies expr_sort(
        &ec.s,
        4,
        inner_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, df, &x) == Value::Int(
        d,
    ) by {
        reveal(eval_node);
        reveal(expr_sort);
    }
    assert forall|x: ValueId| #[trigger]
        node_at(ec.s.math.nodes@, x) == Some(Expr::Local { depth: 2 }) implies expr_sort(
        &ec.s,
        4,
        inner_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, df, &x) == Value::Int(
        j,
    ) by {
        reveal(eval_node);
        reveal(expr_sort);
    }
    assert forall|x: ValueId| #[trigger]
        group_head_ok(ec.s.math.nodes@, x, ec.sp.per_group) implies expr_sort(
        &ec.s,
        4,
        inner_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, df, &x) == Value::Int(
        group,
    ) by {
        lemma_group_step(ec, df, inner_sorts, x);
    }
    lemma_eval_4d_idx(
        ec,
        df,
        inner_sorts,
        Idx4dArgs {
            idx_id: ec.ast.q_idx,
            buf: ec.sp.q_buf,
            h_dim: ec.sp.heads,
            hg_val: head,
            pos_val: i,
            comp_val: d,
        },
        Idx4dPreds {
            hg_ok: |x: ValueId| node_at(ec.s.math.nodes@, x) == Some(Expr::Coord { axis: 1 }),
            pos_ok: |x: ValueId| node_at(ec.s.math.nodes@, x) == Some(Expr::Coord { axis: 2 }),
            comp_ok: |x: ValueId| node_at(ec.s.math.nodes@, x) == Some(Expr::Local { depth: 0 }),
        },
    );
    lemma_eval_4d_idx(
        ec,
        df,
        inner_sorts,
        Idx4dArgs {
            idx_id: ec.ast.k_idx,
            buf: ec.sp.k_buf,
            h_dim: ec.sp.kv_heads,
            hg_val: group,
            pos_val: j,
            comp_val: d,
        },
        Idx4dPreds {
            hg_ok: |x: ValueId| group_head_ok(ec.s.math.nodes@, x, ec.sp.per_group),
            pos_ok: |x: ValueId| node_at(ec.s.math.nodes@, x) == Some(Expr::Local { depth: 2 }),
            comp_ok: |x: ValueId| node_at(ec.s.math.nodes@, x) == Some(Expr::Local { depth: 0 }),
        },
    );
    lemma_read_step(ec, df, inner_sorts, ec.ast.q_read, ec.sp.q_buf, ec.ast.q_idx);
    lemma_read_step(ec, df, inner_sorts, ec.ast.k_read, ec.sp.k_buf, ec.ast.k_idx);
}

/// Evaluate one outer leaf `(weight, v_read)` and establish its sorts.
proof fn lemma_eval_outer_leaf(ec: TcNdEvalCtx, j: int, acc: Value)
    requires
        tc_spec_buffers_ok(&ec.s, &ec.sp),
        domain_assumptions(&ec.s, &ec.inp),
        ec.ast.shape(ec.s.math.nodes@, &ec.sp),
        readable_buffer(&ec.s, ec.sp.q_buf as int) && readable_buffer(&ec.s, ec.sp.k_buf as int)
            && readable_buffer(&ec.s, ec.sp.v_buf as int),
        inside(buffer_shape(&ec.s, &ec.inp, ec.sp.out_buf as int), ec.p),
        0 <= j < ec.sp.seq_len as int && value_valid(acc),
        tc_nd_row_samples(&ec.s, &ec.inp, &ec.sp, ec.p[0], ec.p[1], ec.p[2], ec.p[3]).wf(),
    ensures
        ({
            let xs = tc_nd_row_samples(&ec.s, &ec.inp, &ec.sp, ec.p[0], ec.p[1], ec.p[2], ec.p[3]);
            let env = expr_w::Environment {
                op: ec.s,
                nodes: ec.s.math.nodes@,
                input: ec.inp,
                coords: ec.p,
                locals: Seq::empty(),
            };
            let sums = expr_w::Sums {
                mass: expr_w::Sum {
                    step: ec.ast.mass_step,
                    acc: ec.ast.mass_acc,
                    term: ec.ast.weight_id,
                },
                numerator: expr_w::Sum {
                    step: ec.ast.num_step,
                    acc: ec.ast.num_acc,
                    term: ec.ast.num_term,
                },
                weight: ec.ast.weight_id,
                value: ec.ast.v_read,
            };
            let outer_sorts = seq![Sort::Int, Sort::Real];
            &&& sums.leaves(env, xs, j, acc)
            &&& expr_sort(&ec.s, 4, outer_sorts, &ec.ast.v_read) == Some(Sort::Real)
            &&& expr_sort(&ec.s, 4, outer_sorts, &ec.ast.weight_id) == Some(Sort::Real)
        }),
{
    hide(eval_node);
    hide(expr_sort);
    reveal(TcNdAst::shape);
    let (b, head, i, comp) = (ec.p[0], ec.p[1], ec.p[2], ec.p[3]);
    let group = head / (ec.sp.per_group as int);
    lemma_fundamental_div_mod(head, ec.sp.per_group as int);
    lemma_mod_bound(head, ec.sp.per_group as int);
    assert(0 <= group < ec.sp.kv_heads as int) by (nonlinear_arith)
        requires
            0 <= head < ec.sp.heads as int,
            ec.sp.heads as int == (ec.sp.kv_heads as int) * (ec.sp.per_group as int),
            ec.sp.per_group > 0,
            head == (ec.sp.per_group as int) * group + (head % (ec.sp.per_group as int)),
            0 <= head % (ec.sp.per_group as int) < ec.sp.per_group as int,
    ;
    let frame = seq![Value::Int(j), acc];
    assert(frame + Seq::<Value>::empty() =~= frame);
    let outer_sorts = seq![Sort::Int, Sort::Real];
    let inner_sorts = seq![Sort::Int, Sort::Real] + outer_sorts;
    assert forall|x: ValueId| #[trigger]
        group_head_ok(ec.s.math.nodes@, x, ec.sp.per_group) implies expr_sort(
        &ec.s,
        4,
        outer_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &x)
        == Value::Int(group) by {
        lemma_group_step(ec, frame, outer_sorts, x);
    }
    assert forall|x: ValueId| #[trigger]
        node_at(ec.s.math.nodes@, x) == Some(Expr::Local { depth: 0 }) implies expr_sort(
        &ec.s,
        4,
        outer_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &x)
        == Value::Int(j) by {
        reveal(eval_node);
        reveal(expr_sort);
    }
    assert forall|x: ValueId| #[trigger]
        node_at(ec.s.math.nodes@, x) == Some(Expr::Coord { axis: 3 }) implies expr_sort(
        &ec.s,
        4,
        outer_sorts,
        &x,
    ) == Some(Sort::Int) && eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &x)
        == Value::Int(comp) by {
        reveal(eval_node);
        reveal(expr_sort);
    }
    lemma_eval_4d_idx(
        ec,
        frame,
        outer_sorts,
        Idx4dArgs {
            idx_id: ec.ast.v_idx,
            buf: ec.sp.v_buf,
            h_dim: ec.sp.kv_heads,
            hg_val: group,
            pos_val: j,
            comp_val: comp,
        },
        Idx4dPreds {
            hg_ok: |x: ValueId| group_head_ok(ec.s.math.nodes@, x, ec.sp.per_group),
            pos_ok: |x: ValueId| node_at(ec.s.math.nodes@, x) == Some(Expr::Local { depth: 0 }),
            comp_ok: |x: ValueId| node_at(ec.s.math.nodes@, x) == Some(Expr::Coord { axis: 3 }),
        },
    );
    lemma_read_step(ec, frame, outer_sorts, ec.ast.v_read, ec.sp.v_buf, ec.ast.v_idx);
    let kv_sh = buffer_shape(&ec.s, &ec.inp, ec.sp.v_buf as int);
    let k_row = (b * (ec.sp.kv_heads as int) + group) * (ec.sp.seq_len as int) + j;
    let v_bits = old_bits(
        &ec.inp,
        ec.sp.v_buf as int,
        coord(kv_sh, k_row * (ec.sp.feat_dim as int) + comp),
    );
    let v_real = Storage::Bf16.decode(v_bits);
    lemma_point(v_real);
    lemma_point(abs(v_real));
    ring::quotient::lemma_abs_point(v_real);
    assert(expr_w::denotes(
        eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, frame, &ec.ast.v_read),
        Cut::point(v_real),
    ));
    assert forall|d: int, a: Value| 0 <= d < ec.sp.feat_dim as int && value_valid(a) implies {
        let df = #[trigger] nd_dot_frame(d, a, frame);
        let q_sh = buffer_shape(&ec.s, &ec.inp, ec.sp.q_buf as int);
        let k_sh = buffer_shape(&ec.s, &ec.inp, ec.sp.k_buf as int);
        let q_row = (b * (ec.sp.heads as int) + head) * (ec.sp.seq_len as int) + i;
        let qb = old_bits(
            &ec.inp,
            ec.sp.q_buf as int,
            coord(q_sh, q_row * (ec.sp.feat_dim as int) + d),
        );
        let kb = old_bits(
            &ec.inp,
            ec.sp.k_buf as int,
            coord(k_sh, k_row * (ec.sp.feat_dim as int) + d),
        );
        &&& eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, df, &ec.ast.q_read) == Value::Real(
            exact(Storage::Bf16.decode(qb)),
        )
        &&& eval_node(&ec.s, ec.s.math.nodes@, &ec.inp, ec.p, df, &ec.ast.k_read) == Value::Real(
            exact(Storage::Bf16.decode(kb)),
        )
        &&& expr_sort(&ec.s, 4, inner_sorts, &ec.ast.q_read) == Some(Sort::Real)
        &&& expr_sort(&ec.s, 4, inner_sorts, &ec.ast.k_read) == Some(Sort::Real)
    } by {
        lemma_eval_dot_reads(ec, frame, j, d, a);
    }
    assert(value_valid(Value::Int(0)));
    assert(expr_sort(&ec.s, 4, inner_sorts, &ec.ast.q_read) == Some(Sort::Real) && expr_sort(
        &ec.s,
        4,
        inner_sorts,
        &ec.ast.k_read,
    ) == Some(Sort::Real)) by {
        assert(nd_dot_frame(0, Value::Int(0), frame) == nd_dot_frame(0, Value::Int(0), frame));
    }
    lemma_dot_fold_node_step(ec, frame);
    lemma_eval_dot_steps(ec, frame, j, 0, Value::Real(exact(0real)));
    lemma_weight_step(ec, frame, j);
}

/// Prove `tc_nd_row_samples` is well-formed and normalized with `|y| <= 1real`.
proof fn lemma_tc_samples_wf(ec: TcNdEvalCtx)
    requires
        tc_spec_buffers_ok(&ec.s, &ec.sp),
        domain_assumptions(&ec.s, &ec.inp),
        readable_buffer(&ec.s, ec.sp.v_buf as int),
        inside(buffer_shape(&ec.s, &ec.inp, ec.sp.out_buf as int), ec.p),
    ensures
        ({
            let xs = tc_nd_row_samples(&ec.s, &ec.inp, &ec.sp, ec.p[0], ec.p[1], ec.p[2], ec.p[3]);
            let exact0 = xs.fold(0, ec.sp.seq_len as int, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            &&& xs.wf() && xs.active[ec.p[2]] && xs.has_active(0, ec.sp.seq_len as int)
            &&& exact0.normalized() == Some(y) && y.wf() && y.abs().le(Cut::point(1real))
        }),
{
    let xs = tc_nd_row_samples(&ec.s, &ec.inp, &ec.sp, ec.p[0], ec.p[1], ec.p[2], ec.p[3]);
    let r = Cut::point(ec.sp.feat_dim as real).sqrt();
    lemma_point(ec.sp.feat_dim as real);
    lemma_point(0real);
    lemma_point(1real);
    limits::lemma_point_order(0real, ec.sp.feat_dim as real);
    root::lemma_sqrt(Cut::point(ec.sp.feat_dim as real));
    root::lemma_square_order(r, 0real);
    positive::lemma_reciprocal(r);
    let group = ec.p[1] / (ec.sp.per_group as int);
    lemma_fundamental_div_mod(ec.p[1], ec.sp.per_group as int);
    lemma_mod_bound(ec.p[1], ec.sp.per_group as int);
    assert(0 <= group < ec.sp.kv_heads as int) by (nonlinear_arith)
        requires
            0 <= ec.p[1] < ec.sp.heads as int,
            ec.sp.heads as int == (ec.sp.kv_heads as int) * (ec.sp.per_group as int),
            ec.sp.per_group > 0,
            ec.p[1] == (ec.sp.per_group as int) * group + (ec.p[1] % (ec.sp.per_group as int)),
            0 <= ec.p[1] % (ec.sp.per_group as int) < ec.sp.per_group as int,
    ;
    let kv_sh = buffer_shape(&ec.s, &ec.inp, ec.sp.v_buf as int);
    assert(kv_sh =~= seq![
        ec.sp.batch as int,
        ec.sp.kv_heads as int,
        ec.sp.seq_len as int,
        ec.sp.feat_dim as int,
    ]);
    assert(buffer_input_ok(&ec.s, &ec.inp, ec.sp.v_buf as int));
    assert forall|j: int| 0 <= j < ec.sp.seq_len as int implies (#[trigger] xs.scores[j]).wf()
        && xs.values[j].wf() && xs.values[j].abs().le(Cut::point(1real)) by {
        let q_row = (ec.p[0] * (ec.sp.heads as int) + ec.p[1]) * (ec.sp.seq_len as int) + ec.p[2];
        let k_row = (ec.p[0] * (ec.sp.kv_heads as int) + group) * (ec.sp.seq_len as int) + j;
        let dot = tc_flat_dot_real(
            &ec.inp,
            ec.sp.q_buf as int,
            ec.sp.k_buf as int,
            buffer_shape(&ec.s, &ec.inp, ec.sp.q_buf as int),
            buffer_shape(&ec.s, &ec.inp, ec.sp.k_buf as int),
            q_row,
            k_row,
            ec.sp.feat_dim as int,
            ec.sp.feat_dim as nat,
        );
        lemma_point(dot);
        ring::lemma_mul(Cut::point(dot), r.reciprocal());
        let cs = seq![ec.p[0], group, j, ec.p[3]];
        lemma_horner_4d(
            ec.sp.batch as int,
            ec.sp.kv_heads as int,
            ec.sp.seq_len as int,
            ec.sp.feat_dim as int,
            cs,
        );
        assert(coord(kv_sh, k_row * (ec.sp.feat_dim as int) + ec.p[3]) =~= cs);
        let bits = tensor_bits(&ec.inp, ec.sp.v_buf as int, cs);
        assert(old_bits(&ec.inp, ec.sp.v_buf as int, cs) == bits);
        let rng = ec.s.domain.buffers@[ec.sp.v_buf as int].value_range->Some_0;
        let tv = (ec.inp.tensors)(ec.sp.v_buf).get(cs);
        assert(tv == bits);
        assert(Storage::Bf16.finite(bits) && real_dy(rng.lo) <= Storage::Bf16.decode(bits)
            && Storage::Bf16.decode(bits) <= real_dy(rng.hi));
        assert(abs(Storage::Bf16.decode(bits)) <= 1real);
        lemma_point(Storage::Bf16.decode(bits));
        ring::quotient::lemma_abs_point(Storage::Bf16.decode(bits));
        limits::lemma_point_order(abs(Storage::Bf16.decode(bits)), 1real);
    }
    assert forall|j: int|
        0 <= j < ec.sp.seq_len as int && #[trigger] xs.active[j] implies xs.values[j].abs().le(
        Cut::point(1real),
    ) by {
        assert(xs.scores[j].wf());
    }
    assert(xs.active[ec.p[2]]);
    assert(xs.has_active(0, ec.sp.seq_len as int));
    weighted_range::lemma_fold_bound(
        xs,
        0,
        ec.sp.seq_len as int,
        Cut::point(0real),
        Cut::point(1real),
    );
}

/// Top-level output expression well-formedness & `weighted::lemma_quotient` proof.
pub proof fn lemma_tc_nd_eval_out(ec: TcNdEvalCtx)
    requires
        tc_spec_buffers_ok(&ec.s, &ec.sp),
        domain_assumptions(&ec.s, &ec.inp),
        ec.s.math.outputs@.len() == 1 && ec.s.math.outputs@[0].target == ec.sp.out_buf
            && ec.s.math.outputs@[0].body == ec.sp.root,
        out_or_inout_at(&ec.s, ec.sp.out_buf as int),
        readable_buffer(&ec.s, ec.sp.q_buf as int) && readable_buffer(&ec.s, ec.sp.k_buf as int)
            && readable_buffer(&ec.s, ec.sp.v_buf as int),
        ec.sp.out_dtype is Bf16 || ec.sp.out_dtype is F32,
        ec.ast.shape(ec.s.math.nodes@, &ec.sp),
        inside(buffer_shape(&ec.s, &ec.inp, ec.sp.out_buf as int), ec.p),
    ensures
        output_def_well_formed(&ec.s, ec.sp.out_buf, &ec.sp.root),
        ({
            let xs = tc_nd_row_samples(&ec.s, &ec.inp, &ec.sp, ec.p[0], ec.p[1], ec.p[2], ec.p[3]);
            let exact0 = xs.fold(0, ec.sp.seq_len as int, Cut::point(0real));
            let y = exact0.numerator.div(exact0.mass);
            let ev = out_expr_eval(&ec.s, &ec.inp, ec.p);
            &&& ec.p.len() == 4
            &&& exact0.normalized() == Some(y) && y.wf() && y.abs().le(Cut::point(1real))
            &&& expr_w::denotes(ev, y) && reference_value_defined(ec.sp.out_dtype, ev)
        }),
{
    hide(eval_node);
    hide(expr_sort);
    reveal(TcNdAst::shape);
    lemma_tc_samples_wf(ec);
    let xs = tc_nd_row_samples(&ec.s, &ec.inp, &ec.sp, ec.p[0], ec.p[1], ec.p[2], ec.p[3]);
    let env = expr_w::Environment {
        op: ec.s,
        nodes: ec.s.math.nodes@,
        input: ec.inp,
        coords: ec.p,
        locals: Seq::empty(),
    };
    let sums = expr_w::Sums {
        mass: expr_w::Sum { step: ec.ast.mass_step, acc: ec.ast.mass_acc, term: ec.ast.weight_id },
        numerator: expr_w::Sum {
            step: ec.ast.num_step,
            acc: ec.ast.num_acc,
            term: ec.ast.num_term,
        },
        weight: ec.ast.weight_id,
        value: ec.ast.v_read,
    };
    assert(value_valid(Value::Int(0)));
    lemma_eval_outer_leaf(ec, 0, Value::Int(0));
    assert forall|j: int, acc: Value|
        0 <= j < ec.sp.seq_len as int && value_valid(acc) implies #[trigger] sums.leaves(
        env,
        xs,
        j,
        acc,
    ) by {
        lemma_eval_outer_leaf(ec, j, acc);
    }
    lemma_outer_folds_seeded(ec);
    lemma_point(0real);
    verimath_check::model_proofs::opspec::weighted::lemma_quotient(
        env,
        sums,
        xs,
        0,
        ec.sp.seq_len as int,
        ec.ast.mass_fold,
        ec.ast.num_fold,
        ec.sp.root,
        Cut::point(0real),
    );
    let exact0 = xs.fold(0, ec.sp.seq_len as int, Cut::point(0real));
    let y = exact0.numerator.div(exact0.mass);
    lemma_denotes_defined(ec.sp.out_dtype, out_expr_eval(&ec.s, &ec.inp, ec.p), y);
}

} // verus!
