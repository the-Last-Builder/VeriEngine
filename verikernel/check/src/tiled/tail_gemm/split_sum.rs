//! A reduction starts with the first product. Relate the rest of its
//! seedless evaluator steps to both signed and absolute prefix sums.
use super::expression::*;
use super::grid::*;
use super::plan::Plan;
use super::split_read::*;
use verimath_model::opspec::{BinaryOp, Expr, ReduceKind, ValueId};

verus! {

pub open spec fn prefix(e: Evaluation, i: int) -> Value {
    Value::Real(factors(e.inp, e.pos).prefix(0, i))
}

pub open spec fn steps(s: &OpSpec, e: Evaluation, v: ValueId, i: int, k: int) -> Value {
    eval_steps(
        s,
        s.math.nodes@,
        &e.inp,
        e.pos,
        seq![],
        Some(ReduceKind::Sum),
        v,
        i,
        k,
        prefix(e, i),
    )
}

pub open spec fn term(e: Evaluation, i: int) -> Value {
    Value::Real(exact(item(e.inp, e.pos, 0, i) * item(e.inp, e.pos, 1, i)))
}

pub open spec fn terms(s: &OpSpec, e: Evaluation, v: ValueId, k: int) -> bool {
    forall|i: int| 0 <= i < k ==> #[trigger] iteration(e, i).eval(s, v) == term(e, i)
}

proof fn absolute(x: real, y: real)
    ensures
        exact(x).times(exact(y)) == exact(x * y),
{
    assert(abs(x * y) == abs(x) * abs(y)) by (nonlinear_arith)
        requires
            abs(x) == if x < 0real {
                -x
            } else {
                x
            },
            abs(y) == if y < 0real {
                -y
            } else {
                y
            },
            abs(x * y) == if x * y < 0real {
                -(x * y)
            } else {
                x * y
            },
    ;
}

fn product(s: &OpSpec, v: ValueId, p: Plan) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
    ensures
        ok ==> forall|e: Evaluation| domain(s, e, p) ==> #[trigger] terms(s, e, v, p.k as int),
{
    let Some((a, b)) = parse_product(&s.math.nodes, v) else {
        return false;
    };
    if !factor(s, a, 0, p) || !factor(s, b, 1, p) {
        return false;
    }
    proof {
        assert forall|e: Evaluation| domain(s, e, p) implies #[trigger] terms(
            s,
            e,
            v,
            p.k as int,
        ) by {
            assert forall|i: int| 0 <= i < p.k implies #[trigger] iteration(e, i).eval(s, v)
                == term(e, i) by {
                let f = iteration(e, i);
                binary(s, f, v, BinaryOp::Mul, a, b);
                absolute(item(e.inp, e.pos, 0, i), item(e.inp, e.pos, 1, i));
                assert(f.eval(s, a) == Value::Real(exact(item(e.inp, e.pos, 0, i))));
                assert(f.eval(s, b) == Value::Real(exact(item(e.inp, e.pos, 1, i))));
            }
        }
    }
    true
}

proof fn accumulate(s: &OpSpec, e: Evaluation, v: ValueId, i: int, k: int)
    requires
        terms(s, e, v, k),
        1 <= i <= k,
        value_valid(prefix(e, i)),
    ensures
        steps(s, e, v, i, k) == prefix(e, k),
        value_valid(prefix(e, k)),
    decreases k - i,
{
    if i < k {
        let ns = s.math.nodes@;
        let f = seq![Value::Int(i)] + Seq::<Value>::empty();
        assert(f =~= iteration(e, i).locals);
        assert(iteration(e, i).eval(s, v) == term(e, i));
        assert(eval_node(s, ns, &e.inp, e.pos, f, &v) == term(e, i));
        assert(value_valid(term(e, i)));
        let xs = factors(e.inp, e.pos);
        let z = exact((xs.left)(i) * (xs.right)(i));
        assert(xs.prefix(0, i + 1) == xs.prefix(0, i).plus(z));
        assert(combine_reduce(ReduceKind::Sum, prefix(e, i), term(e, i)) == prefix(e, i + 1));
        assert(value_valid(prefix(e, i + 1)));
        assert(steps(s, e, v, i, k) == steps(s, e, v, i + 1, k));
        accumulate(s, e, v, i + 1, k);
    }
}

pub open spec fn result(s: &OpSpec, v: ValueId, p: Plan) -> bool {
    forall|e: Evaluation|
        domain(s, e, p) && e.locals == seq![] ==> {
            &&& #[trigger] e.eval(s, v) == prefix(e, p.k as int)
            &&& value_valid(prefix(e, p.k as int))
        }
}

pub(super) fn check(s: &OpSpec, v: ValueId, p: Plan) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
    ensures
        ok ==> result(s, v, p),
{
    let ns = &s.math.nodes;
    let Some(Expr::Reduce { kind: ReduceKind::Sum, lo, hi, body }) = node(ns, v) else {
        return false;
    };
    if !matches!(node(ns,lo), Some(Expr::IntLit{int_val:0}))
        || !matches!(node(ns,hi), Some(Expr::IntLit{int_val}) if int_val==p.k as i64) || !product(
        s,
        body,
        p,
    ) {
        return false;
    }
    proof {
        assert forall|e: Evaluation| domain(s, e, p) && e.locals == seq![] implies {
            &&& #[trigger] e.eval(s, v) == prefix(e, p.k as int)
            &&& value_valid(prefix(e, p.k as int))
        } by {
            let k = p.k as int;
            assert(terms(s, e, body, k));
            let f = seq![Value::Int(0)] + e.locals;
            assert(f =~= iteration(e, 0).locals);
            assert(iteration(e, 0).eval(s, body) == term(e, 0));
            assert(term(e, 0) == prefix(e, 1)) by {
                reveal_with_fuel(partial, 2);
            }
            assert(eval_node(s, ns@, &e.inp, e.pos, f, &body) == prefix(e, 1));
            assert(e.eval(s, lo) == Value::Int(0) && e.eval(s, hi) == Value::Int(k));
            accumulate(s, e, body, 1, k);
        }
    }
    true
}

} // verus!
