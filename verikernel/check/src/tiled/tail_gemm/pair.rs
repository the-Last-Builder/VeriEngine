//! A rank-three read at [split, row, column] uses the runtime row count
//! as the partition stride. The two indices differ by precisely M * N.
use super::expression::*;
use super::grid::*;
use crate::tiled::contraction_eval::*;
use verimath_model::opspec::{BinaryOp, Expr, ValueId};

verus! {

pub open spec fn ordinal(e: Evaluation, q: i64, n: u32) -> int {
    (q * (e.inp.dims)(0) + e.pos[0]) * n + e.pos[1]
}

fn index(s: &OpSpec, v: ValueId, q: i64, n: u32) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> forall|e: Evaluation|
            e.pos.len() == 2 ==> #[trigger] e.eval(s, v) == Value::Int(ordinal(e, q, n)),
{
    let ns = &s.math.nodes;
    let Some((row, col)) = parse_sum(ns, v) else {
        return false;
    };
    let Some((off, cols)) = parse_product(ns, row) else {
        return false;
    };
    let Some((base, r)) = parse_sum(ns, off) else {
        return false;
    };
    let Some((z, extent)) = parse_product(ns, base) else {
        return false;
    };
    let Some(Expr::IntLit { int_val: width }) = node(ns, cols) else {
        return false;
    };
    let Some(Expr::IntLit { int_val: split }) = node(ns, z) else {
        return false;
    };
    if width != n as i64 || split != q || !matches!(node(ns,col),Some(Expr::Coord{axis:1}))
        || !matches!(node(ns,r),Some(Expr::Coord{axis:0}))
        || !matches!(node(ns,extent),Some(Expr::Dim{id:0})) {
        return false;
    }
    proof {
        assert forall|e: Evaluation| e.pos.len() == 2 implies #[trigger] e.eval(s, v) == Value::Int(
            ordinal(e, q, n),
        ) by {
            binary(s, e, base, BinaryOp::Mul, z, extent);
            binary(s, e, off, BinaryOp::Add, base, r);
            binary(s, e, row, BinaryOp::Mul, off, cols);
            binary(s, e, v, BinaryOp::Add, row, col);
        }
    }
    true
}

pub open spec fn location(e: Evaluation, q: i64) -> Shape {
    seq![q as int, e.pos[0], e.pos[1]]
}

pub open spec fn domain(s: &OpSpec, e: Evaluation, n: u32) -> bool {
    let m = (e.inp.dims)(0);
    &&& input_valid(s, &e.inp)
    &&& inside(seq![m, n as int], e.pos)
    &&& s.domain.buffers@.len() == 2
    &&& access_at(s, 0) == Some(Access::In)
    &&& buffer_dtype_at(s, 0) == Storage::F32
    &&& buffer_shape(s, &e.inp, 0) == seq![2int, m, n as int]
}

pub open spec fn item(e: Evaluation, q: i64) -> real {
    Storage::F32.decode(old_bits(&e.inp, 0, location(e, q)))
}

fn partial(s: &OpSpec, v: ValueId, q: i64, n: u32) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
        0 <= q < 2,
    ensures
        ok ==> forall|e: Evaluation|
            domain(s, e, n) ==> #[trigger] e.eval(s, v) == Value::Real(exact(item(e, q))),
{
    let Some(Expr::Read { buf: 0, index: x }) = node(&s.math.nodes, v) else {
        return false;
    };
    if !index(s, x, q, n) {
        return false;
    }
    proof {
        assert forall|e: Evaluation| domain(s, e, n) implies #[trigger] e.eval(s, v) == Value::Real(
            exact(item(e, q)),
        ) by {
            reveal_with_fuel(horner_flat, 4);
            let a = location(e, q);
            let sh = buffer_shape(s, &e.inp, 0);
            assert forall|j: int| 0 <= j < 3 implies 0 <= #[trigger] a[j] < sh[j] by {
                assert(j == 0 || j == 1 || j == 2);
                assert(0 <= e.pos[0] < (e.inp.dims)(0));
                assert(0 <= e.pos[1] < n);
            }
            assert(horner_flat(sh, a) == ordinal(e, q, n));
            assert(e.eval(s, x) == Value::Int(ordinal(e, q, n)));
            lookup(s, e, v, 0, x, a);
        }
    }
    true
}

pub open spec fn pair_value(e: Evaluation) -> Value {
    value_add(Value::Real(exact(item(e, 0))), Value::Real(exact(item(e, 1))))
}

pub open spec fn formula(s: &OpSpec, v: ValueId, n: u32) -> bool {
    forall|e: Evaluation| domain(s, e, n) ==> #[trigger] e.eval(s, v) == pair_value(e)
}

pub(super) fn check_pair(s: &OpSpec, v: ValueId, n: u32) -> (ok: bool)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        ok ==> formula(s, v, n),
{
    let Some((a, b)) = parse_sum(&s.math.nodes, v) else {
        return false;
    };
    if !partial(s, a, 0, n) || !partial(s, b, 1, n) {
        return false;
    }
    proof {
        assert forall|e: Evaluation| domain(s, e, n) implies #[trigger] e.eval(s, v) == pair_value(
            e,
        ) by {
            binary(s, e, v, BinaryOp::Add, a, b);
        }
    }
    true
}

} // verus!
