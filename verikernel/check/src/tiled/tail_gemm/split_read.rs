//! Split K within each input row. A [rows, 2, K/2] view has exactly the
//! same byte order as [rows, K]. Only the output partials are split-major.
use super::expression::*;
use super::grid::*;
use super::plan::Plan;
use crate::tiled::contraction_eval::*;
use verimath_model::opspec::expr::inner_product::Factors;
use verimath_model::opspec::{BinaryOp, Expr, ValueId};

verus! {

pub open spec fn input_shape(rows: int, k: int) -> Shape {
    seq![rows, 2int, k]
}

pub open spec fn domain(s: &OpSpec, e: Evaluation, p: Plan) -> bool {
    let m = (e.inp.dims)(0);
    &&& input_valid(s, &e.inp)
    &&& s.domain.buffers@.len() == 3
    &&& 0 < p.k
    &&& inside(seq![2int, m, p.n as int], e.pos)
    &&& access_at(s, 0) == Some(Access::In) && access_at(s, 1) == Some(Access::In)
    &&& buffer_dtype_at(s, 0) == Storage::Bf16 && buffer_dtype_at(s, 1) == Storage::Bf16
    &&& buffer_shape(s, &e.inp, 0) == input_shape(m, p.k as int)
    &&& buffer_shape(s, &e.inp, 1) == input_shape(p.n as int, p.k as int)
}

pub open spec fn location(q: Shape, b: u32, i: int) -> Shape {
    seq![q[b + 1], q[0], i]
}

pub open spec fn item(inp: InputState, q: Shape, b: u32, i: int) -> real {
    Storage::Bf16.decode(old_bits(&inp, b as int, location(q, b, i)))
}

pub open spec fn factors(inp: InputState, q: Shape) -> Factors {
    Factors { left: |i: int| item(inp, q, 0, i), right: |i: int| item(inp, q, 1, i) }
}

pub open spec fn iteration(e: Evaluation, i: int) -> Evaluation {
    Evaluation { locals: seq![Value::Int(i)], ..e }
}

fn subscript(s: &OpSpec, v: ValueId, b: u32, k: u32) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        b < 2,
    ensures
        ok ==> forall|e: Evaluation, i: int|
            e.pos.len() == 3 ==> #[trigger] iteration(e, i).eval(s, v) == Value::Int(
                (e.pos[b + 1] * 2 + e.pos[0]) * k + i,
            ),
{
    let ns = &s.math.nodes;
    let Some((row, t)) = parse_sum(ns, v) else {
        return false;
    };
    let Some((start, width)) = parse_product(ns, row) else {
        return false;
    };
    let Some((base, side)) = parse_sum(ns, start) else {
        return false;
    };
    let Some((r, count)) = parse_product(ns, base) else {
        return false;
    };
    if !matches!(node(ns,t), Some(Expr::Local {depth:0}))
        || !matches!(node(ns,width), Some(Expr::IntLit {int_val}) if int_val == k as i64)
        || !matches!(node(ns,side), Some(Expr::Coord {axis:0}))
        || !matches!(node(ns,r), Some(Expr::Coord {axis}) if axis == b+1)
        || !matches!(node(ns,count), Some(Expr::IntLit {int_val:2})) {
        return false;
    }
    proof {
        assert forall|e: Evaluation, i: int| e.pos.len() == 3 implies #[trigger] iteration(
            e,
            i,
        ).eval(s, v) == Value::Int((e.pos[b + 1] * 2 + e.pos[0]) * k + i) by {
            let a = iteration(e, i);
            binary(s, a, base, BinaryOp::Mul, r, count);
            binary(s, a, start, BinaryOp::Add, base, side);
            binary(s, a, row, BinaryOp::Mul, start, width);
            binary(s, a, v, BinaryOp::Add, row, t);
        }
    }
    true
}

pub(super) fn factor(s: &OpSpec, v: ValueId, b: u32, p: Plan) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        b < 2,
    ensures
        ok ==> forall|e: Evaluation, i: int|
            domain(s, e, p) && 0 <= i < p.k ==> #[trigger] iteration(e, i).eval(s, v)
                == Value::Real(exact(item(e.inp, e.pos, b, i))),
{
    let Some(Expr::Read { buf, index }) = node(&s.math.nodes, v) else {
        return false;
    };
    if buf != b || !subscript(s, index, b, p.k) {
        return false;
    }
    proof {
        assert forall|e: Evaluation, i: int|
            domain(s, e, p) && 0 <= i < p.k implies #[trigger] iteration(e, i).eval(s, v)
            == Value::Real(exact(item(e.inp, e.pos, b, i))) by {
            reveal_with_fuel(horner_flat, 4);
            let q = location(e.pos, b, i);
            let sh = buffer_shape(s, &e.inp, b as int);
            assert(b == 0 || b == 1);
            assert forall|j: int| 0 <= j < 3 implies 0 <= #[trigger] q[j] < sh[j] by {
                assert(j == 0 || j == 1 || j == 2);
                assert(0 <= e.pos[0] < 2);
                assert(0 <= e.pos[1] < (e.inp.dims)(0));
                assert(0 <= e.pos[2] < p.n);
            }
            assert(inside(sh, q));
            assert(horner_flat(sh, q) == (e.pos[b + 1] * 2 + e.pos[0]) * p.k + i);
            let a = iteration(e, i);
            assert(a.eval(s, index) == Value::Int((e.pos[b + 1] * 2 + e.pos[0]) * p.k + i));
            lookup(s, a, v, b, index, q);
        }
    }
    true
}

} // verus!
