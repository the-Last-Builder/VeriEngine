//! Lexical environments for the outer key fold and nested feature fold.
use super::domain::*;
use super::nodes::*;
use super::prefix::*;
use super::row::*;
use verimath_check::verigraph::lemmas::*;
use verimath_model::opspec::expr::weighted::Environment;

verus! {

pub ghost struct At {
    pub x: Slice,
    pub pos: Shape,
    pub locals: Seq<Value>,
}

impl At {
    pub open spec fn ok(self, s: &OpSpec, k: Stage) -> bool {
        self.x.legal(s, k) && (self.pos == self.x.pos() || (self.x.split && self.pos
            == self.x.stat()))
    }

    pub open spec fn frame(self) -> Frame {
        Frame {
            arg: Evaluation { inp: self.x.row.inp, pos: self.pos, locals: self.locals },
            ideal: None,
        }
    }

    pub open spec fn eval(self, s: &OpSpec, v: ValueId) -> Value {
        self.frame().eval(s, v)
    }

    pub open spec fn env(self, s: &OpSpec) -> Environment {
        Environment {
            op: *s,
            nodes: s.math.nodes@,
            input: self.x.row.inp,
            coords: self.pos,
            locals: self.locals,
        }
    }

    pub open spec fn push(self, i: int, v: Value) -> At {
        At { locals: seq![Value::Int(i), v] + self.locals, ..self }
    }

    pub open spec fn local(self, d: u32) -> int {
        self.locals[d as int]->Int_0
    }

    pub open spec fn key(self, d: u32) -> bool {
        d < self.locals.len() && self.locals[d as int] is Int && 0 <= self.local(d)
            < self.x.row.end()
    }
}

pub(super) fn batch_axis(k: Stage) -> (j: u32)
    ensures
        j == if k is Parts {
            1int
        } else {
            0int
        },
{
    if matches!(k,Stage::Parts) {
        1
    } else {
        0
    }
}

pub proof fn coordinates_at(s: &OpSpec, k: Stage, t: At, i: u32)
    requires
        t.ok(s, k),
        i == if k is Parts {
            1int
        } else {
            0int
        },
    ensures
        i + 2 < t.pos.len(),
        t.pos[i as int] == t.x.row.b,
        t.pos[i + 1] == t.x.row.h,
        t.pos[i + 2] == t.x.row.i,
        t.pos == t.x.pos() ==> i + 3 < t.pos.len() && t.pos[i + 3] == t.x.row.c,
        k is Parts ==> t.pos[0] == t.x.part,
{
}

pub(super) fn query(s: &OpSpec, k: Stage, v: ValueId) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|t: At|
            t.ok(s, k) && t.key(2) && t.locals[0] is Int && 0 <= t.local(0) < 128
                ==> #[trigger] t.eval(s, v) == Value::Real(
                exact((t.x.row.factors(t.local(2)).left)(t.local(0))),
            ),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let Some(idx) = read_node(s, v, 0) else {
        return false;
    };
    let Some((u, d)) = axis(s, idx, 128) else {
        return false;
    };
    let Some((z, i)) = axis(s, u, 0) else {
        return false;
    };
    let Some((b, h)) = axis(s, z, 4) else {
        return false;
    };
    let n = batch_axis(k);
    if !coord_node(s, b, n) || !coord_node(s, h, n + 1) || !coord_node(s, i, n + 2) || !local(
        s,
        d,
        0,
    ) {
        return false;
    }
    proof {
        assert forall|t: At|
            t.ok(s, k) && t.key(2) && t.locals[0] is Int && 0 <= t.local(0)
                < 128 implies #[trigger] t.eval(s, v) == Value::Real(
            exact((t.x.row.factors(t.local(2)).left)(t.local(0))),
        ) by {
            let r = t.x.row;
            let a = t.frame();
            let col = t.local(0);
            coordinates_at(s, k, t, n);
            assert(a.eval(s, b) == Value::Int(r.b));
            assert(a.eval(s, h) == Value::Int(r.h));
            assert(a.eval(s, i) == Value::Int(r.i));
            assert(a.eval(s, d) == Value::Int(col));
            assert(a.eval(s, z) == Value::Int(r.b * 4 + r.h));
            assert(a.eval(s, u) == Value::Int((r.b * 4 + r.h) * r.rows() + r.i));
            assert(a.eval(s, idx) == Value::Int(((r.b * 4 + r.h) * r.rows() + r.i) * 128 + col));
            crate::tiled::tc_online::spec_nd_index::lemma_horner_4d(2, 4, r.rows(), 128, r.q(col));
            super::inputs::read(s, k, r.inp, 0, r.q(col));
            lookup(s, a.arg, v, 0, idx, r.q(col));
        }
    }
    true
}

pub(super) fn page(s: &OpSpec, k: Stage, v: ValueId, depth: u32) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|t: At|
            t.ok(s, k) && t.key(depth) ==> #[trigger] t.eval(s, v) == Value::Int(
                t.x.row.page(t.local(depth)),
            ),
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let ns = &s.math.nodes;
    let Some(idx) = read_node(s, v, 3) else {
        return false;
    };
    let Some((b, page)) = axis(s, idx, 256) else {
        return false;
    };
    let Some(Expr::Binary { binary_op: BinaryOp::FloorDiv, lhs: j, rhs: w }) = node(ns, page) else {
        return false;
    };
    let n = batch_axis(k);
    if !coord_node(s, b, n) || !local(s, j, depth) || !integer(s, w, 16) {
        return false;
    }
    proof {
        assert forall|t: At| t.ok(s, k) && t.key(depth) implies #[trigger] t.eval(s, v)
            == Value::Int(t.x.row.page(t.local(depth))) by {
            let a = t.frame();
            let r = t.x.row;
            let key = t.local(depth);
            coordinates_at(s, k, t, n);
            causal(s, k, r);
            lemma_int_floor_div(key, 16);
            assert(a.eval(s, b) == Value::Int(r.b));
            assert(a.eval(s, j) == Value::Int(key));
            assert(a.eval(s, w) == Value::Int(16));
            binary(s, a.arg, page, BinaryOp::FloorDiv, j, w);
            assert(a.eval(s, page) == Value::Int(key / 16));
            assert(a.eval(s, idx) == Value::Int(r.b * 256 + key / 16));
            let q = r.slot(key);
            let sh = seq![2int, 256int];
            assert(sh.drop_last() =~= seq![2int] && q.drop_last() =~= seq![r.b]);
            let off = crate::tiled::contraction_eval::horner_flat(sh.drop_last(), q.drop_last());
            assert(off == r.b);
            assert(crate::tiled::contraction_eval::horner_flat(sh, q) == off * sh.last()
                + q.last());
            assert(crate::tiled::contraction_eval::horner_flat(sh, q) == r.b * 256 + key / 16);
            assert(inside(sh, q)) by {
                assert forall|d: int| 0 <= d < 2 implies 0 <= #[trigger] q[d] < sh[d] by {
                    assert(d == 0 || d == 1);
                }
            }
            super::inputs::read(s, k, r.inp, 3, q);
            lookup(s, a.arg, v, 3, idx, q);
        }
    }
    true
}

} // verus!
