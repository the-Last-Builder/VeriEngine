//! Expression-sort and ideal/bit evaluation invariance under `same_spec`.
use verikernel_format::operator::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::value::*;
use verimath_model::opspec::*;
use vstd::prelude::*;

verus! {

pub(super) proof fn lemma_same_spec_expr_sort(
    a: &OpSpec,
    b: &OpSpec,
    rank: int,
    locals: Seq<Sort>,
    e: ValueId,
)
    requires
        same_spec(*a, *b),
    ensures
        expr_sort(a, rank, locals, &e) == expr_sort(b, rank, locals, &e),
    decreases e.node,
{
    match node_at(a.math.nodes@, e) {
        None => {},
        Some(op) => match op {
            Expr::BoolLit { .. }
            | Expr::IntLit { .. }
            | Expr::RealLit { .. }
            | Expr::Dim { .. }
            | Expr::Scalar { .. }
            | Expr::Coord { .. }
            | Expr::Local { .. } => {},
            Expr::At { value, index, .. } => {
                lemma_same_spec_expr_sort(a, b, rank, locals, index);
                lemma_same_spec_expr_sort(a, b, 1, locals, value);
                assert(expr_sort(a, rank, locals, &e) == expr_sort(b, rank, locals, &e));
            },
            Expr::Read { buf, index } => {
                lemma_same_spec_expr_sort(a, b, rank, locals, index);
                if (buf as int) < a.domain.buffers@.len() {
                    assert(a.domain.buffers@[buf as int].dtype
                        == b.domain.buffers@[buf as int].dtype);
                }
                assert(expr_sort(a, rank, locals, &e) == expr_sort(b, rank, locals, &e));
            },
            Expr::Length { buf, .. } => {
                if (buf as int) < a.domain.buffers@.len() {
                    assert(a.domain.buffers@[buf as int].shape@
                        == b.domain.buffers@[buf as int].shape@);
                }
                assert(expr_sort(a, rank, locals, &e) == expr_sort(b, rank, locals, &e));
            },
            Expr::If { cond, then_expr, else_expr } => {
                lemma_same_spec_expr_sort(a, b, rank, locals, cond);
                lemma_same_spec_expr_sort(a, b, rank, locals, then_expr);
                lemma_same_spec_expr_sort(a, b, rank, locals, else_expr);
                assert(expr_sort(a, rank, locals, &e) == expr_sort(b, rank, locals, &e));
            },
            Expr::Unary { arg, .. } => {
                lemma_same_spec_expr_sort(a, b, rank, locals, arg);
                assert(expr_sort(a, rank, locals, &e) == expr_sort(b, rank, locals, &e)) by {
                    assert(expr_sort(a, rank, locals, &arg) == expr_sort(b, rank, locals, &arg));
                };
            },
            Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => {
                lemma_same_spec_expr_sort(a, b, rank, locals, arg);
                assert(expr_sort(a, rank, locals, &e) == expr_sort(b, rank, locals, &e));
            },
            Expr::Decode { bits, .. } => {
                lemma_same_spec_expr_sort(a, b, rank, locals, bits);
                assert(expr_sort(a, rank, locals, &e) == expr_sort(b, rank, locals, &e));
            },
            Expr::Binary { lhs, rhs, .. } => {
                lemma_same_spec_expr_sort(a, b, rank, locals, lhs);
                lemma_same_spec_expr_sort(a, b, rank, locals, rhs);
                assert(expr_sort(a, rank, locals, &e) == expr_sort(b, rank, locals, &e)) by {
                    assert(expr_sort(a, rank, locals, &lhs) == expr_sort(b, rank, locals, &lhs));
                    assert(expr_sort(a, rank, locals, &rhs) == expr_sort(b, rank, locals, &rhs));
                };
            },
            Expr::Reduce { lo, hi, body, .. } => {
                lemma_same_spec_expr_sort(a, b, rank, locals, lo);
                lemma_same_spec_expr_sort(a, b, rank, locals, hi);
                let inner = seq![Sort::Int] + locals;
                lemma_same_spec_expr_sort(a, b, rank, inner, body);
                assert(expr_sort(a, rank, locals, &e) == expr_sort(b, rank, locals, &e)) by {
                    assert(expr_sort(a, rank, locals, &lo) == expr_sort(b, rank, locals, &lo));
                    assert(expr_sort(a, rank, locals, &hi) == expr_sort(b, rank, locals, &hi));
                    assert(expr_sort(a, rank, inner, &body) == expr_sort(b, rank, inner, &body));
                };
            },
            Expr::Fold { init, lo, hi, step } => {
                lemma_same_spec_expr_sort(a, b, rank, locals, lo);
                lemma_same_spec_expr_sort(a, b, rank, locals, hi);
                lemma_same_spec_expr_sort(a, b, rank, locals, init);
                if let Some(init_sort) = expr_sort(a, rank, locals, &init) {
                    lemma_same_spec_expr_sort(
                        a,
                        b,
                        rank,
                        seq![Sort::Int, init_sort] + locals,
                        step,
                    );
                }
                assert(expr_sort(a, rank, locals, &e) == expr_sort(b, rank, locals, &e));
            },
            Expr::Let { value, body } => {
                lemma_same_spec_expr_sort(a, b, rank, locals, value);
                if let Some(t) = expr_sort(a, rank, locals, &value) {
                    lemma_same_spec_expr_sort(a, b, rank, seq![t] + locals, body);
                }
                assert(expr_sort(a, rank, locals, &e) == expr_sort(b, rank, locals, &e));
            },
        },
    }
}

pub(super) proof fn lemma_same_spec_eval_node(
    a: &OpSpec,
    b: &OpSpec,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    e: ValueId,
)
    requires
        same_spec(*a, *b),
    ensures
        eval_node(a, a.math.nodes@, inp, coords, locals, &e) == eval_node(
            b,
            b.math.nodes@,
            inp,
            coords,
            locals,
            &e,
        ),
    decreases e.node, 0nat,
{
    match node_at(a.math.nodes@, e) {
        None => {},
        Some(op) => match op {
            Expr::BoolLit { .. }
            | Expr::IntLit { .. }
            | Expr::RealLit { .. }
            | Expr::Dim { .. }
            | Expr::Scalar { .. }
            | Expr::Coord { .. }
            | Expr::Local { .. } => {},
            Expr::At { value, extent, index } => {
                lemma_same_spec_eval_node(a, b, inp, coords, locals, index);
                if let Value::Int(i) = eval_node(a, a.math.nodes@, inp, coords, locals, &index) {
                    if 0 <= i < extent {
                        lemma_same_spec_eval_node(a, b, inp, seq![i], locals, value);
                    }
                }
            },
            Expr::Read { buf, index } => {
                lemma_same_spec_eval_node(a, b, inp, coords, locals, index);
                if (buf as int) < a.domain.buffers@.len() {
                    assert(a.domain.buffers@[buf as int].dtype
                        == b.domain.buffers@[buf as int].dtype);
                    assert(a.domain.buffers@[buf as int].shape@
                        == b.domain.buffers@[buf as int].shape@);
                }
            },
            Expr::Length { buf, .. } => {
                if (buf as int) < a.domain.buffers@.len() {
                    assert(a.domain.buffers@[buf as int].shape@
                        == b.domain.buffers@[buf as int].shape@);
                }
            },
            Expr::If { cond, then_expr, else_expr } => {
                lemma_same_spec_eval_node(a, b, inp, coords, locals, cond);
                if let Value::Bool(cond_b) = eval_node(
                    a,
                    a.math.nodes@,
                    inp,
                    coords,
                    locals,
                    &cond,
                ) {
                    if cond_b {
                        lemma_same_spec_eval_node(a, b, inp, coords, locals, then_expr);
                    } else {
                        lemma_same_spec_eval_node(a, b, inp, coords, locals, else_expr);
                    }
                }
            },
            Expr::Unary { arg, .. } | Expr::Cast { arg, .. } | Expr::Quantize { arg, .. } => {
                lemma_same_spec_eval_node(a, b, inp, coords, locals, arg);
            },
            Expr::Decode { bits, .. } => {
                lemma_same_spec_eval_node(a, b, inp, coords, locals, bits);
            },
            Expr::Binary { lhs, rhs, .. } => {
                lemma_same_spec_eval_node(a, b, inp, coords, locals, lhs);
                lemma_same_spec_eval_node(a, b, inp, coords, locals, rhs);
            },
            Expr::Reduce { kind, lo, hi, body } => {
                lemma_same_spec_eval_node(a, b, inp, coords, locals, lo);
                lemma_same_spec_eval_node(a, b, inp, coords, locals, hi);
                match (
                    eval_node(a, a.math.nodes@, inp, coords, locals, &lo),
                    eval_node(a, a.math.nodes@, inp, coords, locals, &hi),
                ) {
                    (Value::Int(l), Value::Int(h)) if l < h => {
                        let first_locals = seq![Value::Int(l)] + locals;
                        lemma_same_spec_eval_node(a, b, inp, coords, first_locals, body);
                        let first = eval_node(a, a.math.nodes@, inp, coords, first_locals, &body);
                        if value_valid(first) && l + 1 < h {
                            lemma_same_spec_eval_steps(
                                a,
                                b,
                                inp,
                                coords,
                                locals,
                                Some(kind),
                                body,
                                l + 1,
                                h,
                                first,
                            );
                        }
                    },
                    _ => {},
                }
            },
            Expr::Fold { init, lo, hi, step } => {
                lemma_same_spec_eval_node(a, b, inp, coords, locals, init);
                lemma_same_spec_eval_node(a, b, inp, coords, locals, lo);
                lemma_same_spec_eval_node(a, b, inp, coords, locals, hi);
                match (
                    eval_node(a, a.math.nodes@, inp, coords, locals, &init),
                    eval_node(a, a.math.nodes@, inp, coords, locals, &lo),
                    eval_node(a, a.math.nodes@, inp, coords, locals, &hi),
                ) {
                    (v, Value::Int(l), Value::Int(h)) if value_valid(v) && l < h => {
                        lemma_same_spec_eval_steps(a, b, inp, coords, locals, None, step, l, h, v);
                    },
                    _ => {},
                }
            },
            Expr::Let { value, body } => {
                lemma_same_spec_eval_node(a, b, inp, coords, locals, value);
                let v = eval_node(a, a.math.nodes@, inp, coords, locals, &value);
                if value_valid(v) {
                    lemma_same_spec_eval_node(a, b, inp, coords, seq![v] + locals, body);
                }
            },
        },
    }
}

proof fn lemma_same_spec_eval_steps(
    a: &OpSpec,
    b: &OpSpec,
    inp: &InputState,
    coords: Seq<int>,
    locals: Seq<Value>,
    reduction: Option<ReduceKind>,
    step: ValueId,
    i: int,
    hi: int,
    acc: Value,
)
    requires
        same_spec(*a, *b),
    ensures
        eval_steps(a, a.math.nodes@, inp, coords, locals, reduction, step, i, hi, acc)
            == eval_steps(b, b.math.nodes@, inp, coords, locals, reduction, step, i, hi, acc),
    decreases
            step.node,
            (1int + if hi > i {
                hi - i
            } else {
                0int
            }),
{
    if i < hi {
        let frame = match reduction {
            Some(_) => seq![Value::Int(i)] + locals,
            None => seq![Value::Int(i), acc] + locals,
        };
        lemma_same_spec_eval_node(a, b, inp, coords, frame, step);
        let term = eval_node(a, a.math.nodes@, inp, coords, frame, &step);
        if value_valid(term) {
            let next = match reduction {
                Some(kind) => combine_reduce(kind, acc, term),
                None => term,
            };
            if value_valid(next) {
                lemma_same_spec_eval_steps(
                    a,
                    b,
                    inp,
                    coords,
                    locals,
                    reduction,
                    step,
                    i + 1,
                    hi,
                    next,
                );
            }
        }
    }
}

} // verus!
