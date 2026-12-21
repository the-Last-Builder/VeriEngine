//! Evaluation and sorts of the Q and K reads in one dot iteration.
use super::spec_nd_eval::*;
use super::spec_nd_step::*;
use super::spec_nd_types::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::{Expr, Sort, Storage, ValueId};
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

/// Evaluate one inner dot iteration `(q_read, k_read)` cleanly isolated from outer folds.
pub(super) proof fn lemma_eval_dot_reads(
    ec: TcNdEvalCtx,
    frame: Seq<Value>,
    j: int,
    d: int,
    a: Value,
)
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

} // verus!
