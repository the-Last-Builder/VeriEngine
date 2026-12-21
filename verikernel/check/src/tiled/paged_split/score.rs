//! Score recognition reduces the Q/K gathers to an ordered product fold.
//! The square root belongs to the exact reference even though the kernel
//! multiplies by a rounded reciprocal square root.
use super::domain::*;
use super::gather::*;
use super::nodes::*;
use super::position::*;
use verimath_check::model_proofs::opspec::value::*;
use verimath_model::opspec::expr::{
    inner_product::{Factors, ProductSum},
    weighted::*,
};
use verimath_model::CoreDy;

verus! {

pub(super) fn real_node(s: &OpSpec, v: ValueId, m: i128) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
    ensures
        ok ==> forall|t: At| #[trigger] t.eval(s, v) == Value::Real(exact(m as real)),
{
    if !matches!(node(&s.math.nodes,v),Some(Expr::RealLit{real_val}) if real_val.m==m&&real_val.e==0) {
        return false;
    }
    proof {
        let a = CoreDy { m, e: 0 };
        lemma_dy_scale(a);
        reveal(vstd::arithmetic::power::pow);
        assert(two(0) == 1real) by (compute);
        assert(real_dy(a) == m as real * 1real);
    }
    true
}

#[derive(Clone,Copy)]
pub struct Fold {
    pub init: ValueId,
    pub lo: ValueId,
    pub hi: ValueId,
    pub step: ValueId,
}

impl Fold {
    pub open spec fn expr(self) -> Expr {
        Expr::Fold { init: self.init, lo: self.lo, hi: self.hi, step: self.step }
    }
}

pub(super) fn fold(s: &OpSpec, v: ValueId) -> (out: Option<Fold>)
    requires
        graph_ordered(s.math.nodes@),
    ensures
        out is Some ==> node_at(s.math.nodes@, v) == Some(out->Some_0.expr()),
{
    let Expr::Fold { init, lo, hi, step } = node(&s.math.nodes, v)? else {
        return None;
    };
    Some(Fold { init, lo, hi, step })
}

pub proof fn unary(s: &OpSpec, e: Frame, v: ValueId, op: UnaryOp, a: ValueId)
    requires
        node_at(s.math.nodes@, v) == Some(Expr::Unary { unary_op: op, arg: a }),
    ensures
        e.eval(s, v) == eval_unary(op, e.eval(s, a)),
{
    match e.ideal {
        Some(_) => {},
        None => {},
    }
}

/// Connect the nested query/key gather frame directly to the running
/// score, including the absolute magnitude used by the tolerance policy.
proof fn score_prefix(e: Environment, p: ProductSum, xs: Factors, i: int)
    requires
        p.paired(e, xs, 0, 128),
        0 <= i <= 128,
        value_valid(Value::Real(xs.prefix(0, i))),
    ensures
        e.steps(p.sum.step, i, 128, Value::Real(xs.prefix(0, i))) == Value::Real(xs.prefix(0, 128)),
        value_valid(Value::Real(xs.prefix(0, 128))),
    decreases 128 - i,
{
    if i < 128 {
        let (q, k) = ((xs.left)(i), (xs.right)(i));
        let a = xs.prefix(0, i);
        let f = seq![Value::Int(i), Value::Real(a)] + e.locals;
        assert(p.leaves(e, xs, i, a));
        assert(e.at(f, p.sum.acc) == Value::Real(a));
        assert(e.at(f, p.sum.term) == Value::Real(exact(q).times(exact(k))));
        assert(abs(q * k) == abs(q) * abs(k)) by (nonlinear_arith)
            requires
                abs(q) == if q < 0real {
                    -q
                } else {
                    q
                },
                abs(k) == if k < 0real {
                    -k
                } else {
                    k
                },
                abs(q * k) == if q * k < 0real {
                    -(q * k)
                } else {
                    q * k
                },
        ;
        let next = Value::Real(xs.prefix(0, i + 1));
        assert(xs.prefix(0, i + 1) == a.plus(exact(q * k)));
        assert(exact(q).times(exact(k)) == exact(q * k));
        assert(e.at(f, p.sum.step) == next);
        assert(value_valid(next));
        assert(e.steps(p.sum.step, i, 128, Value::Real(a)) == e.steps(
            p.sum.step,
            i + 1,
            128,
            next,
        ));
        score_prefix(e, p, xs, i + 1);
    }
}

proof fn score_value(e: Environment, p: ProductSum, xs: Factors, v: ValueId)
    requires
        p.paired(e, xs, 0, 128),
        e.seeded(v, p.sum.step, 0, 128),
    ensures
        e.at(e.locals, v) == Value::Real(xs.prefix(0, 128)),
        value_valid(e.at(e.locals, v)),
{
    assert(xs.prefix(0, 0) == exact(0real));
    score_prefix(e, p, xs, 0);
}

fn dot(s: &OpSpec, k: Stage, v: ValueId) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|t: At|
            t.ok(s, k) && t.key(0) ==> {
                let f = t.x.row.factors(t.local(0));
                &&& #[trigger] t.eval(s, v) == Value::Real(f.prefix(0, 128))
                &&& value_valid(t.eval(s, v))
            },
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let ns = &s.math.nodes;
    let Some(d) = fold(s, v) else {
        return false;
    };
    let Some((acc, term)) = parse_sum(ns, d.step) else {
        return false;
    };
    let Some((lhs, rhs)) = parse_product(ns, term) else {
        return false;
    };
    if !real_node(s, d.init, 0) || !integer(s, d.lo, 0) || !integer(s, d.hi, 128) || !local(
        s,
        acc,
        1,
    ) || !query(s, k, lhs) || !kv(s, k, rhs, 1) {
        return false;
    }
    proof {
        let p = ProductSum { sum: Sum { step: d.step, acc, term }, lhs, rhs };
        assert forall|t: At| t.ok(s, k) && t.key(0) implies #[trigger] t.eval(s, v) == Value::Real(
            t.x.row.factors(t.local(0)).prefix(0, 128),
        ) && value_valid(t.eval(s, v)) by {
            let xs = t.x.row.factors(t.local(0));
            let e = t.env(s);
            assert forall|i: int, a: Number|
                0 <= i < 128 && value_valid(Value::Real(a)) implies #[trigger] p.leaves(
                e,
                xs,
                i,
                a,
            ) by {
                let u = t.push(i, Value::Real(a));
                assert(u.locals[0] == Value::Int(i) && u.locals[2] == t.locals[0]);
                assert(u.eval(s, lhs) == Value::Real(exact((xs.left)(i))));
                assert(u.eval(s, rhs) == Value::Real(exact((xs.right)(i))));
            }
            assert(t.eval(s, d.init) == Value::Real(exact(0real)));
            assert(t.frame().eval(s, d.lo) == Value::Int(0));
            assert(t.frame().eval(s, d.hi) == Value::Int(128));
            assert(e.seeded(v, p.sum.step, 0, 128));
            score_value(e, p, xs, v);
        }
    }
    true
}

pub(super) fn score(s: &OpSpec, k: Stage, v: ValueId) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|t: At|
            t.ok(s, k) && t.key(0) ==> denotes(
                #[trigger] t.eval(s, v),
                t.x.row.exact_score(t.local(0)),
            ),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let ns = &s.math.nodes;
    let Some(Expr::Binary { binary_op: BinaryOp::Div, lhs: x, rhs: d }) = node(ns, v) else {
        return false;
    };
    let Some(Expr::Unary { unary_op: UnaryOp::Sqrt, arg: n }) = node(ns, d) else {
        return false;
    };
    if !real_node(s, n, 128) || !dot(s, k, x) {
        return false;
    }
    proof {
        assert forall|t: At| t.ok(s, k) && t.key(0) implies denotes(
            #[trigger] t.eval(s, v),
            t.x.row.exact_score(t.local(0)),
        ) by {
            assert(t.eval(s, n) == Value::Real(exact(128real)));
            assert(value_valid(t.eval(s, x)));
            unary(s, t.frame(), d, UnaryOp::Sqrt, n);
            apply(s, t.frame(), v, BinaryOp::Div, x, d);
            crate::tiled::online::spec_eval::lemma_eval_scaled_exp(t.eval(s, x));
        }
    }
    true
}

} // verus!
