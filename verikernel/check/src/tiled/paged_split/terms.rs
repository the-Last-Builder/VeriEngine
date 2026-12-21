//! Check max-shifted terms for each split and the unshifted reference.
use super::distance::*;
use super::domain::*;
use super::folding::*;
use super::gather::*;
use super::nodes::*;
use super::position::*;
use super::score::*;
use super::values;
use verimath_model::opspec::expr::weighted::*;

verus! {

pub open spec fn reduced(s: &OpSpec, k: Stage, id: ValueId, f: Field) -> bool {
    forall|t: At| f.accepts(t, s, k) ==> f.partial(#[trigger] t.eval(s, id), t.x, t.x.hi())
}

pub(super) fn maximum(s: &OpSpec, k: Stage, v: ValueId) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> reduced(s, k, v, Field::Peak),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let Some(r) = parse(s, k, v, Field::Peak) else {
        return false;
    };
    if !score(s, k, r.input) {
        return false;
    }
    proof {
        assert forall|t: At| r.field.accepts(t, s, k) && t.key(0) implies denotes(
            #[trigger] t.eval(s, r.input),
            r.field.term(t.x, t.local(0)),
        ) by {
            assert(denotes(t.eval(s, r.input), t.x.row.exact_score(t.local(0))));
        }
        meaning(s, k, r);
    }
    true
}

fn centered(s: &OpSpec, k: Stage, v: ValueId) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|t: At|
            t.ok(s, k) && t.key(0) ==> denotes(
                #[trigger] t.eval(s, v),
                t.x.row.exact_score(t.local(0)).sub(shift(t.x)),
            ),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    if matches!(k,Stage::Parts) {
        let Some(Expr::Binary { binary_op: BinaryOp::Sub, lhs: l, rhs: r }) = node(
            &s.math.nodes,
            v,
        ) else {
            return false;
        };
        if !score(s, k, l) || !maximum(s, k, r) {
            return false;
        }
        proof {
            assert forall|t: At| t.ok(s, k) && t.key(0) implies denotes(
                #[trigger] t.eval(s, v),
                t.x.row.exact_score(t.local(0)).sub(shift(t.x)),
            ) by {
                apply(s, t.frame(), v, BinaryOp::Sub, l, r);
                values::difference(
                    t.eval(s, l),
                    t.eval(s, r),
                    t.x.row.exact_score(t.local(0)),
                    shift(t.x),
                );
            }
        }
    } else {
        if !score(s, k, v) {
            return false;
        }
        proof {
            assert forall|t: At| t.ok(s, k) && t.key(0) implies denotes(
                #[trigger] t.eval(s, v),
                t.x.row.exact_score(t.local(0)).sub(shift(t.x)),
            ) by {
                let x = t.x.row.exact_score(t.local(0));
                assert(denotes(t.eval(s, v), x));
                lemma_add_points(0real, 0real);
                lemma_add_zero(x);
            }
        }
    }
    true
}

pub open spec fn weight_value(v: Value, x: Cut) -> bool {
    denotes(v, x) && values::magnitude(v) == x && x.nonnegative()
}

fn weight(s: &OpSpec, k: Stage, v: ValueId) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|t: At|
            t.ok(s, k) && t.key(0) ==> weight_value(
                #[trigger] t.eval(s, v),
                Field::Mass.term(t.x, t.local(0)),
            ),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let Some(Expr::Unary { unary_op: UnaryOp::Exp, arg: d }) = node(&s.math.nodes, v) else {
        return false;
    };
    if !centered(s, k, d) {
        return false;
    }
    proof {
        assert forall|t: At| t.ok(s, k) && t.key(0) implies weight_value(
            #[trigger] t.eval(s, v),
            Field::Mass.term(t.x, t.local(0)),
        ) by {
            let j = t.local(0);
            unary(s, t.frame(), v, UnaryOp::Exp, d);
            values::exp(t.eval(s, d), t.x.row.exact_score(j).sub(shift(t.x)));
            assert(t.x.row.data().active[j]);
        }
    }
    true
}

fn weighted(s: &OpSpec, k: Stage, v: ValueId) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|t: At|
            Field::Numerator.accepts(t, s, k) && t.key(0) ==> Field::Numerator.item(
                #[trigger] t.eval(s, v),
                t.x,
                t.local(0),
            ),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let Some((a, b)) = parse_product(&s.math.nodes, v) else {
        return false;
    };
    if !weight(s, k, a) || !kv(s, k, b, 2) {
        return false;
    }
    proof {
        assert forall|t: At|
            Field::Numerator.accepts(t, s, k) && t.key(0) implies Field::Numerator.item(
            #[trigger] t.eval(s, v),
            t.x,
            t.local(0),
        ) by {
            let j = t.local(0);
            assert(t.eval(s, b) == Value::Real(exact(data(t, 2))));
            values::real_value(data(t, 2));
            apply(s, t.frame(), v, BinaryOp::Mul, a, b);
            values::multiply(t.eval(s, a), t.eval(s, b), Field::Mass.term(t.x, j), pt(data(t, 2)));
            assert(t.x.row.data().active[j]);
            assert(t.x.row.data().values[j] == pt(data(t, 2)));
            super::prefix::ideal(s, k, t.x.row);
            let p = Field::Mass.term(t.x, j);
            let x = pt(data(t, 2));
            let m = values::magnitude(t.eval(s, b));
            assert(bounded(x, 1real));
            lemma_abs_point(data(t, 2));
            lemma_point(1real);
            lemma_mul_one(p);
            lemma_mul_order(m, pt(1real), p);
            lemma_mul(p, m);
        }
    }
    true
}

pub(super) fn total(s: &OpSpec, k: Stage, v: ValueId, f: Field) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> reduced(s, k, v, f),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let Some(r) = parse(s, k, v, f) else {
        return false;
    };
    let valid = match f {
        Field::Mass => weight(s, k, r.input),
        Field::Numerator => weighted(s, k, r.input),
        Field::Peak => false,
    };
    if !valid {
        return false;
    }
    proof {
        assert(r.terms(s, k));
        meaning(s, k, r);
    }
    true
}

} // verus!
