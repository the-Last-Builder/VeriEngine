//! Recognize the suffix mask and the exact half-open split boundaries.
use super::domain::*;
use super::nodes::*;
use super::position::*;
use super::row::*;

verus! {

fn length(s: &OpSpec, k: Stage, v: ValueId) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|t: At| t.ok(s, k) ==> #[trigger] t.eval(s, v) == Value::Int(t.x.row.length()),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let Some(b) = read_node(s, v, 4) else {
        return false;
    };
    let a = batch_axis(k);
    if !coord_node(s, b, a) {
        return false;
    }
    proof {
        assert forall|t: At| t.ok(s, k) implies #[trigger] t.eval(s, v) == Value::Int(
            t.x.row.length(),
        ) by {
            let e = t.frame();
            let r = t.x.row;
            coordinates_at(s, k, t, a);
            assert(e.eval(s, b) == Value::Int(r.b));
            let q = seq![r.b];
            assert(inside(seq![2int], q));
            super::inputs::read(s, k, r.inp, 4, q);
            lookup(s, e.arg, v, 4, b, q);
        }
    }
    true
}

fn dimension(s: &OpSpec, v: ValueId) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|t: At| #[trigger] t.eval(s, v) == Value::Int(t.x.row.rows()),
{
    matches!(node(&s.math.nodes,v),Some(Expr::Dim{id:0}))
}

fn causal_end(s: &OpSpec, k: Stage, v: ValueId) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|t: At| t.ok(s, k) ==> #[trigger] t.eval(s, v) == Value::Int(t.x.row.end()),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let ns = &s.math.nodes;
    let Some((q, one)) = parse_sum(ns, v) else {
        return false;
    };
    let Some((x, i)) = parse_sum(ns, q) else {
        return false;
    };
    let Some(Expr::Binary { binary_op: BinaryOp::Sub, lhs: y, rhs: r }) = node(ns, x) else {
        return false;
    };
    let a = batch_axis(k);
    if !length(s, k, y) || !dimension(s, r) || !coord_node(s, i, a + 2) || !integer(s, one, 1) {
        return false;
    }
    proof {
        assert forall|t: At| t.ok(s, k) implies #[trigger] t.eval(s, v) == Value::Int(
            t.x.row.end(),
        ) by {
            let e = t.frame();
            coordinates_at(s, k, t, a);
            assert(t.eval(s, y) == Value::Int(t.x.row.length()));
            assert(t.eval(s, r) == Value::Int(t.x.row.rows()));
            assert(e.eval(s, i) == Value::Int(t.x.row.i));
            assert(e.eval(s, one) == Value::Int(1));
            apply(s, e, x, BinaryOp::Sub, y, r);
            apply(s, e, q, BinaryOp::Add, x, i);
            apply(s, e, v, BinaryOp::Add, q, one);
        }
    }
    true
}

pub(super) fn interval(s: &OpSpec, k: Stage, lo: ValueId, hi: ValueId) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|t: At|
            t.ok(s, k) ==> (#[trigger] t.eval(s, lo) == Value::Int(t.x.lo()) && #[trigger] t.eval(
                s,
                hi,
            ) == Value::Int(t.x.hi())),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let ns = &s.math.nodes;
    if matches!(k,Stage::Parts) {
        let Some((split, w)) = parse_product(ns, lo) else {
            return false;
        };
        let Some(Expr::Binary { binary_op: BinaryOp::Min, lhs: cap, rhs: end }) = node(
            ns,
            hi,
        ) else {
            return false;
        };
        let Some((start, h)) = parse_sum(ns, cap) else {
            return false;
        };
        if !coord_node(s, split, 0) || !integer(s, w, 2048) || !integer(s, h, 2048) || start.node
            != lo.node || start.output != lo.output || !causal_end(s, k, end) {
            return false;
        }
        proof {
            assert forall|t: At| t.ok(s, k) implies #[trigger] t.eval(s, lo) == Value::Int(t.x.lo())
                && #[trigger] t.eval(s, hi) == Value::Int(t.x.hi()) by {
                let e = t.frame();
                assert(e.eval(s, split) == Value::Int(t.x.part));
                assert(e.eval(s, w) == Value::Int(2048) && e.eval(s, h) == Value::Int(2048));
                assert(t.eval(s, end) == Value::Int(t.x.row.end()));
                apply(s, e, lo, BinaryOp::Mul, split, w);
                apply(s, e, cap, BinaryOp::Add, start, h);
                apply(s, e, hi, BinaryOp::Min, cap, end);
            }
        }
    } else {
        if !integer(s, lo, 0) || !causal_end(s, k, hi) {
            return false;
        }
        proof {
            assert forall|t: At| t.ok(s, k) implies #[trigger] t.eval(s, lo) == Value::Int(t.x.lo())
                && #[trigger] t.eval(s, hi) == Value::Int(t.x.hi()) by {
                super::prefix::segment(s, k, t.x);
                assert(t.frame().eval(s, lo) == Value::Int(0));
                assert(t.eval(s, hi) == Value::Int(t.x.row.end()));
            }
        }
    }
    true
}

} // verus!
