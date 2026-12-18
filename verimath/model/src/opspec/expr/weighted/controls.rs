//! Mask the first sample; select a completed outer value at the second.
//! Both At applications must keep the locals while changing the coordinate.
use super::*;
use crate::analysis::exponential::*;

verus! {

spec fn graph() -> Seq<Expr> {
    seq![
        Expr::IntLit { int_val: 0 },
        Expr::IntLit { int_val: 1 },
        Expr::IntLit { int_val: 2 },
        Expr::Unary { unary_op: UnaryOp::ToReal, arg: result(0) },
        Expr::Local { depth: 0 },
        Expr::Local { depth: 1 },
        Expr::Local { depth: 2 },
        Expr::Coord { axis: 0 },
        Expr::Binary { binary_op: BinaryOp::Lt, lhs: result(7), rhs: result(1) },
        Expr::Unary { unary_op: UnaryOp::Exp, arg: result(3) },
        Expr::If { cond: result(8), then_expr: result(3), else_expr: result(9) },
        Expr::At { value: result(10), extent: 2, index: result(4) },
        Expr::If { cond: result(8), then_expr: result(3), else_expr: result(6) },
        Expr::At { value: result(12), extent: 2, index: result(4) },
        Expr::Binary { binary_op: BinaryOp::Mul, lhs: result(11), rhs: result(13) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: result(5), rhs: result(11) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: result(5), rhs: result(14) },
        Expr::Fold { init: result(3), lo: result(0), hi: result(2), step: result(15) },
        Expr::Fold { init: result(3), lo: result(0), hi: result(2), step: result(16) },
        Expr::Binary { binary_op: BinaryOp::Div, lhs: result(18), rhs: result(17) },
        Expr::Fold { init: result(3), lo: result(0), hi: result(1), step: result(15) },
        Expr::Fold { init: result(3), lo: result(0), hi: result(1), step: result(16) },
        Expr::Binary { binary_op: BinaryOp::Div, lhs: result(21), rhs: result(20) },
        // Two alternative numerator steps: hold just one index fixed at zero.
        Expr::At { value: result(10), extent: 2, index: result(0) },
        Expr::At { value: result(12), extent: 2, index: result(0) },
        Expr::Binary { binary_op: BinaryOp::Mul, lhs: result(23), rhs: result(13) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: result(5), rhs: result(25) },
        Expr::Binary { binary_op: BinaryOp::Mul, lhs: result(11), rhs: result(24) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: result(5), rhs: result(27) },
    ]
}

spec fn env(s: &OpSpec, input: &InputState) -> Environment {
    let v = Value::Completed(Quantity { x: Cut::point(3real), mag: Cut::point(5real) });
    Environment { op: *s, nodes: graph(), input: *input, coords: seq![9int], locals: seq![v] }
}

spec fn sums() -> Sums {
    Sums {
        mass: Sum { step: result(15), acc: result(5), term: result(11) },
        numerator: Sum { step: result(16), acc: result(5), term: result(14) },
        weight: result(11),
        value: result(13),
    }
}

spec fn samples() -> Samples {
    let z = Cut::point(0real);
    Samples { scores: seq![z, z], values: seq![z, Cut::point(3real)], active: seq![false, true] }
}

proof fn producer(e: Environment, frame: Seq<Value>, j: int)
    requires
        e.nodes == graph(),
        0 <= j < 2,
        frame.len() > 2,
    ensures
        ({
            let p = Environment { coords: seq![j], ..e };
            let z = Value::Real(exact(0real));
            &&& p.at(frame, result(8)) == Value::Bool(j == 0)
            &&& p.at(frame, result(3)) == z
            &&& p.at(frame, result(10)) == if j == 0 {
                z
            } else {
                Value::Real(exact(1real))
            }
            &&& p.at(frame, result(12)) == if j == 0 {
                z
            } else {
                frame[2]
            }
        }),
{
    let p = Environment { coords: seq![j], ..e };
    let zero = Value::Real(exact(0real));
    assert(p.at(frame, result(0)) == Value::Int(0));
    assert(p.at(frame, result(1)) == Value::Int(1));
    assert(p.at(frame, result(3)) == zero);
    assert(p.at(frame, result(7)) == Value::Int(j));
    assert(p.at(frame, result(8)) == Value::Bool(j < 1));
    assert(p.at(frame, result(6)) == frame[2]);
    lemma_exp_zero();
    quantity::lemma_points(1real, 1real);
    assert(p.at(frame, result(9)) == Value::Real(exact(1real)));
}

proof fn paired(s: &OpSpec, input: &InputState)
    ensures
        sums().paired(env(s, input), samples(), 0, 2),
{
    let e = env(s, input);
    let xs = samples();
    lemma_point(0real);
    lemma_point(3real);
    lemma_point(5real);
    quotient::lemma_abs_point(0real);
    quotient::lemma_abs_point(3real);
    limits::lemma_point_order(3real, 5real);
    assert forall|i: int|
        0 <= i < xs.active.len() && #[trigger] xs.active[i] implies xs.scores[i].wf()
        && xs.values[i].wf() by {
        assert(i == 1);
    }
    assert forall|i: int, acc: Value|
        0 <= i < 2 && value_valid(acc) implies #[trigger] sums().leaves(e, xs, i, acc) by {
        let frame = seq![Value::Int(i), acc] + e.locals;
        let p = Environment { coords: seq![i], ..e };
        assert(i == 0 || i == 1);
        assert(e.at(frame, result(4)) == Value::Int(i));
        producer(e, frame, i);
        lemma_masked_weight(
            e,
            frame,
            xs,
            i,
            result(11),
            result(4),
            2,
            i,
            result(10),
            result(8),
            result(3),
            result(9),
            result(3),
        );
        assert(e.at(frame, result(11)) == p.at(frame, result(10)));
        assert(e.at(frame, result(13)) == p.at(frame, result(12)));
        if i == 1 {
            assert(e.at(frame, result(11)) is Real && e.at(frame, result(13)) is Completed);
        }
    }
}

proof fn masked_quotient(s: &OpSpec, input: &InputState) {
    let e = env(s, input);
    let xs = samples();
    let z = Cut::point(0real);
    let shift = Cut::point(1real);
    paired(s, input);
    lemma_point(1real);
    assert(e.at(e.locals, result(0)) == Value::Int(0));
    assert(e.at(e.locals, result(1)) == Value::Int(1));
    assert(e.at(e.locals, result(2)) == Value::Int(2));
    assert(e.at(e.locals, result(3)) == Value::Real(exact(0real)));
    lemma_prefix(e, sums(), xs, 0, 0, 2);
    assert(!xs.has_active(0, 0));
    assert(sums().paired(e, xs, 0, 1));
    lemma_quotient(e, sums(), xs, 0, 1, result(20), result(21), result(22), shift);
    assert(!xs.has_active(0, 1));
    assert(e.at(e.locals, result(22)) == Value::Invalid);
    lemma_quotient(e, sums(), xs, 0, 2, result(17), result(18), result(19), shift);
    assert(xs.active[1]);
    assert(xs.has_active(0, 2));
    lemma_point(0real);
    lemma_term(xs, 1, z);
    lemma_exp_zero();
    ring::lemma_mul_points(1real, 3real);
    addition::lemma_add_points(0real, 0real);
    addition::lemma_add_points(0real, 1real);
    addition::lemma_add_points(0real, 3real);
    assert(xs.fold(0, 0, z) == Totals::zero());
    assert(xs.fold(0, 1, z) == Totals::zero());
    assert(xs.fold(0, 2, z) == (Totals { mass: shift, numerator: Cut::point(3real) }));
    quotient::lemma_div_points(3real, 1real);
    assert(denotes(e.at(e.locals, result(19)), Cut::point(3real)));
    assert(xs.fold(0, 2, shift).normalized() == Some(Cut::point(3real)));
}

proof fn mismatched_indices(s: &OpSpec, input: &InputState) {
    let e = env(s, input);
    let xs = samples();
    let wrong_weight = Sums {
        weight: result(23),
        numerator: Sum { step: result(26), acc: result(5), term: result(25) },
        ..sums()
    };
    let wrong_value = Sums {
        value: result(24),
        numerator: Sum { step: result(28), acc: result(5), term: result(27) },
        ..sums()
    };
    assert(wrong_weight.shape(e.nodes) && wrong_value.shape(e.nodes));
    let zero = Value::Real(exact(0real));
    let frame = seq![Value::Int(1), zero] + e.locals;
    assert(e.at(frame, result(0)) == Value::Int(0));
    producer(e, frame, 0);
    assert(e.at(frame, result(23)) == zero && e.at(frame, result(24)) == zero);
    paired(s, input);
    lemma_point(0real);
    lemma_point(3real);
    lemma_term(xs, 1, Cut::point(0real));
    assert(xs.term(1, Cut::point(0real)).mass.above(0real));
    assert(Cut::point(3real).above(0real));
    assert(!wrong_weight.leaves(e, xs, 1, zero));
    assert(!wrong_value.leaves(e, xs, 1, zero));
    assert(!wrong_weight.paired(e, xs, 0, 2));
    assert(!wrong_value.paired(e, xs, 0, 2));
}

} // verus!
