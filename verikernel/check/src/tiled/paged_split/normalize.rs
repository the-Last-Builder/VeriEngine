//! Both sums must use the same two exponential weights, with a common
//! maximum and each operand paired with the corresponding split.
use super::distance::*;
use super::merge::*;
use super::nodes::*;
use super::ratio::Totals;
use super::score;
use super::split_index::*;
use super::values;
use verimath_model::opspec::expr::weighted::*;

verus! {

pub open spec fn component(t: Totals, b: u32) -> Cut {
    if b == 0 {
        t.numerator
    } else {
        t.mass
    }
}

fn top(s: &OpSpec, v: ValueId) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|u: Instance|
            u.valid(s) ==> denotes(#[trigger] u.frame.eval(s, v), u.pair.top()),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    let Some(Expr::Binary { binary_op: BinaryOp::Max, lhs: a, rhs: b }) = node(
        &s.math.nodes,
        v,
    ) else {
        return false;
    };
    if !operand(s, a, 0, 1) || !operand(s, b, 1, 1) {
        return false;
    }
    proof {
        assert forall|u: Instance| u.valid(s) implies denotes(
            #[trigger] u.frame.eval(s, v),
            u.pair.top(),
        ) by {
            let e = u.frame;
            apply(s, e, v, BinaryOp::Max, a, b);
            values::max_value(e.eval(s, a), e.eval(s, b), u.pair.a.peak, u.pair.b.peak);
        }
    }
    true
}

fn factor(s: &OpSpec, v: ValueId, z: i64) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
        0 <= z < 2,
    ensures
        ok ==> forall|u: Instance|
            u.valid(s) ==> denotes(
                #[trigger] u.frame.eval(s, v),
                u.pair.part(z as int).weight(u.pair.top()),
            ),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    let Some(Expr::Unary { unary_op: UnaryOp::Exp, arg: d }) = node(&s.math.nodes, v) else {
        return false;
    };
    let Some(Expr::Binary { binary_op: BinaryOp::Sub, lhs: a, rhs: m }) = node(
        &s.math.nodes,
        d,
    ) else {
        return false;
    };
    if !operand(s, a, z, 1) || !top(s, m) {
        return false;
    }
    proof {
        assert forall|u: Instance| u.valid(s) implies denotes(
            #[trigger] u.frame.eval(s, v),
            u.pair.part(z as int).weight(u.pair.top()),
        ) by {
            let e = u.frame;
            let x = u.pair.part(z as int);
            apply(s, e, d, BinaryOp::Sub, a, m);
            values::difference(e.eval(s, a), e.eval(s, m), x.peak, u.pair.top());
            score::unary(s, e, v, UnaryOp::Exp, d);
            values::exp(e.eval(s, d), x.peak.sub(u.pair.top()));
        }
    }
    true
}

fn scaled(s: &OpSpec, v: ValueId, z: i64, b: u32) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
        0 <= z < 2,
        b == 0 || b == 2,
    ensures
        ok ==> forall|u: Instance|
            u.valid(s) ==> denotes(
                #[trigger] u.frame.eval(s, v),
                component(u.pair.part(z as int).raised(u.pair.top()), b),
            ),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    let Some((w, x)) = parse_product(&s.math.nodes, v) else {
        return false;
    };
    if !factor(s, w, z) || !operand(s, x, z, b) {
        return false;
    }
    proof {
        assert forall|u: Instance| u.valid(s) implies denotes(
            #[trigger] u.frame.eval(s, v),
            component(u.pair.part(z as int).raised(u.pair.top()), b),
        ) by {
            let e = u.frame;
            let r = u.pair.part(z as int);
            apply(s, e, v, BinaryOp::Mul, w, x);
            values::multiply(
                e.eval(s, w),
                e.eval(s, x),
                r.weight(u.pair.top()),
                component(r.sum, b),
            );
        }
    }
    true
}

fn combined(s: &OpSpec, v: ValueId, b: u32) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
        b == 0 || b == 2,
    ensures
        ok ==> forall|u: Instance|
            u.valid(s) ==> denotes(#[trigger] u.frame.eval(s, v), component(u.pair.total(), b)),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    let Some((a, c)) = parse_sum(&s.math.nodes, v) else {
        return false;
    };
    if !scaled(s, a, 0, b) || !scaled(s, c, 1, b) {
        return false;
    }
    proof {
        assert forall|u: Instance| u.valid(s) implies denotes(
            #[trigger] u.frame.eval(s, v),
            component(u.pair.total(), b),
        ) by {
            let e = u.frame;
            let p = u.pair;
            apply(s, e, v, BinaryOp::Add, a, c);
            values::sum(
                e.eval(s, a),
                e.eval(s, c),
                component(p.a.raised(p.top()), b),
                component(p.b.raised(p.top()), b),
            );
        }
    }
    true
}

pub open spec fn combines(s: &OpSpec) -> bool {
    forall|u: Instance|
        u.valid(s) ==> denotes(#[trigger] u.frame.eval(s, s.math.outputs@[0].body), u.pair.out())
}

pub(super) fn recognize(s: &OpSpec) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
        s.math.outputs@.len() == 1,
    ensures
        ok ==> combines(s),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    let v = s.math.outputs[0].body;
    let Some(Expr::Binary { binary_op: BinaryOp::Div, lhs: n, rhs: d }) = node(
        &s.math.nodes,
        v,
    ) else {
        return false;
    };
    if !combined(s, n, 0) || !combined(s, d, 2) {
        return false;
    }
    proof {
        assert forall|u: Instance| u.valid(s) implies denotes(
            #[trigger] u.frame.eval(s, v),
            u.pair.out(),
        ) by {
            let e = u.frame;
            let p = u.pair;
            stable(p);
            apply(s, e, v, BinaryOp::Div, n, d);
            values::divide(e.eval(s, n), e.eval(s, d), p.total().numerator, p.total().mass);
        }
    }
    true
}

} // verus!
