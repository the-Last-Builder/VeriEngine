//! The query head selects the KV head. The logical key selects both
//! the page-table entry and the offset within its physical block.
//! The nested dot introduces two additional local bindings.
use super::domain::*;
use super::nodes::*;
use super::position::*;
use super::row::*;
use verimath_check::verigraph::lemmas::*;

verus! {

fn physical(s: &OpSpec, k: Stage, v: ValueId, depth: u32) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|t: At|
            t.ok(s, k) && t.key(depth) ==> #[trigger] t.eval(s, v) == Value::Int(
                (t.x.row.page(t.local(depth)) * 2 + t.x.row.h / 2) * 16 + t.local(depth) % 16,
            ),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let ns = &s.math.nodes;
    let Some((g, o)) = axis(s, v, 16) else {
        return false;
    };
    let Some((p, h)) = axis(s, g, 2) else {
        return false;
    };
    let Some(Expr::Binary { binary_op: BinaryOp::FloorDiv, lhs: q, rhs: n }) = node(ns, h) else {
        return false;
    };
    let Some(Expr::Binary { binary_op: BinaryOp::Mod, lhs: j, rhs: l }) = node(ns, o) else {
        return false;
    };
    let b = batch_axis(k);
    if !integer(s, n, 2) || !integer(s, l, 16) || !coord_node(s, q, b + 1) || !local(s, j, depth)
        || !page(s, k, p, depth) {
        return false;
    }
    proof {
        assert forall|t: At| t.ok(s, k) && t.key(depth) implies #[trigger] t.eval(s, v)
            == Value::Int(
            (t.x.row.page(t.local(depth)) * 2 + t.x.row.h / 2) * 16 + t.local(depth) % 16,
        ) by {
            let r = t.x.row;
            let a = t.frame();
            coordinates_at(s, k, t, b);
            let key = t.local(depth);
            lemma_int_floor_div(r.h, 2);
            lemma_int_floor_div(key, 16);
            assert(a.eval(s, q) == Value::Int(r.h));
            assert(a.eval(s, j) == Value::Int(key));
            assert(a.eval(s, n) == Value::Int(2));
            assert(a.eval(s, l) == Value::Int(16));
            apply(s, a, h, BinaryOp::FloorDiv, q, n);
            apply(s, a, o, BinaryOp::Mod, j, l);
            assert(t.eval(s, p) == Value::Int(r.page(key)));
            assert(a.eval(s, h) == Value::Int(r.h / 2));
            assert(a.eval(s, o) == Value::Int(key % 16));
            assert(a.eval(s, g) == Value::Int(r.page(key) * 2 + r.h / 2));
            assert(a.eval(s, v) == Value::Int((r.page(key) * 2 + r.h / 2) * 16 + key % 16));
        }
    }
    true
}

pub open spec fn key_frame(t: At, b: u32) -> bool {
    if b == 1 {
        t.key(2) && t.locals[0] is Int && 0 <= t.local(0) < 128
    } else {
        t.key(0) && t.pos == t.x.pos()
    }
}

pub open spec fn data(t: At, b: u32) -> real {
    if b == 1 {
        (t.x.row.factors(t.local(2)).right)(t.local(0))
    } else {
        Storage::F32.decode(t.x.row.value(t.local(0)))
    }
}

pub(super) fn kv(s: &OpSpec, k: Stage, v: ValueId, b: u32) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
        b == 1 || b == 2,
    ensures
        ok ==> forall|t: At|
            t.ok(s, k) && key_frame(t, b) ==> #[trigger] t.eval(s, v) == Value::Real(
                exact(data(t, b)),
            ),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let Some(idx) = read_node(s, v, b) else {
        return false;
    };
    let Some((p, c)) = axis(s, idx, 128) else {
        return false;
    };
    let n = batch_axis(k);
    let depth = if b == 1 {
        2
    } else {
        0
    };
    if !physical(s, k, p, depth) {
        return false;
    }
    if b == 1 {
        if !local(s, c, 0) {
            return false;
        }
    } else if !coord_node(s, c, n + 3) {
        return false;
    }
    proof {
        assert forall|t: At| t.ok(s, k) && key_frame(t, b) implies #[trigger] t.eval(s, v)
            == Value::Real(exact(data(t, b))) by {
            let a = t.frame();
            let r = t.x.row;
            let j = t.local(depth);
            let d = if b == 1 {
                t.local(0)
            } else {
                r.c
            };
            coordinates_at(s, k, t, n);
            causal(s, k, r);
            let group = (r.page(j) * 2 + r.h / 2) * 16 + j % 16;
            assert(t.eval(s, p) == Value::Int(group));
            assert(a.eval(s, c) == Value::Int(d));
            assert(a.eval(s, idx) == Value::Int(group * 128 + d));
            let q = r.kv(j, d);
            crate::tiled::tc_online::spec_nd_index::lemma_horner_4d(512, 2, 16, 128, q);
            super::inputs::read(s, k, r.inp, b as int, q);
            lookup(s, a.arg, v, b, idx, q);
            if b == 2 {
                samples_at(s, k, r, j);
            }
        }
    }
    true
}

} // verus!
