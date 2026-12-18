//! The enclosing local survives both trips. Products -3 and 6 leave a
//! nonzero score with triple its absolute value as the scale.
use super::*;

verus! {

spec fn graph() -> Seq<Expr> {
    seq![
        Expr::IntLit { int_val: 0 },
        Expr::IntLit { int_val: 2 },
        Expr::IntLit { int_val: (-1) as i64 },
        Expr::Unary { unary_op: UnaryOp::ToReal, arg: result(0) },
        Expr::Local { depth: 0 },
        Expr::Local { depth: 1 },
        Expr::Local { depth: 2 },
        Expr::Binary { binary_op: BinaryOp::Lt, lhs: result(0), rhs: result(4) },
        Expr::If { cond: result(7), then_expr: result(1), else_expr: result(2) },
        Expr::Unary { unary_op: UnaryOp::ToReal, arg: result(8) },
        Expr::Binary { binary_op: BinaryOp::Mul, lhs: result(6), rhs: result(9) },
        Expr::Binary { binary_op: BinaryOp::Add, lhs: result(5), rhs: result(10) },
        Expr::Fold { init: result(3), lo: result(0), hi: result(1), step: result(11) },
        Expr::IntLit { int_val: 128 },
        Expr::Unary { unary_op: UnaryOp::ToReal, arg: result(13) },
        Expr::Unary { unary_op: UnaryOp::Sqrt, arg: result(14) },
        Expr::Binary { binary_op: BinaryOp::Div, lhs: result(12), rhs: result(15) },
        Expr::Fold { init: result(3), lo: result(0), hi: result(0), step: result(11) },
        Expr::Unary { unary_op: UnaryOp::Sqrt, arg: result(3) },
        Expr::Binary { binary_op: BinaryOp::Div, lhs: result(12), rhs: result(18) },
    ]
}

spec fn product() -> ProductSum {
    ProductSum {
        sum: Sum { step: result(11), acc: result(5), term: result(10) },
        lhs: result(6),
        rhs: result(9),
    }
}

spec fn factors() -> Factors {
    Factors {
        left: |_: int| 3real,
        right: |i: int|
            if i == 0 {
                -1real
            } else {
                2real
            },
    }
}

spec fn env(s: &OpSpec, input: &InputState) -> Environment {
    Environment {
        op: *s,
        nodes: graph(),
        input: *input,
        coords: seq![7int],
        locals: seq![Value::Real(exact(3real))],
    }
}

proof fn operands(s: &OpSpec, input: &InputState)
    ensures
        ({
            let e = env(s, input);
            &&& product().paired(e, factors(), 0, 2)
            &&& e.seeded(result(12), product().sum.step, 0, 2)
            &&& e.seeded(result(17), product().sum.step, 0, 0)
        }),
{
    let e = env(s, input);
    let p = product();
    let xs = factors();
    assert forall|i: int, acc: Number|
        0 <= i < 2 && value_valid(Value::Real(acc)) implies #[trigger] p.leaves(e, xs, i, acc) by {
        let f = seq![Value::Int(i), Value::Real(acc)] + e.locals;
        assert(e.at(f, result(0)) == Value::Int(0));
        assert(e.at(f, result(1)) == Value::Int(2));
        assert(e.at(f, result(2)) == Value::Int(-1));
        assert(e.at(f, result(4)) == Value::Int(i));
        assert(e.at(f, result(6)) == Value::Real(exact(3real)));
        assert(e.at(f, result(7)) == Value::Bool(i > 0));
        assert(e.at(f, result(8)) == Value::Int(
            if i == 0 {
                -1
            } else {
                2
            },
        ));
    }
    assert(p.paired(e, xs, 0, 2));
    assert(e.at(e.locals, result(0)) == Value::Int(0));
    assert(e.at(e.locals, result(1)) == Value::Int(2));
    assert(e.at(e.locals, result(3)) == Value::Real(exact(0real)));
}

proof fn signed_score(s: &OpSpec, input: &InputState) {
    let e = env(s, input);
    let p = product();
    let xs = factors();
    operands(s, input);
    lemma_fold(e, p, xs, 0, 0, result(17));
    assert(e.at(e.locals, result(17)) == Value::Real(exact(0real)));
    lemma_prefix(e, p, xs, 0, 1, 2);
    assert(xs.prefix(0, 0) == exact(0real));
    assert(xs.prefix(0, 1) == exact(-3real));
    assert(e.steps(p.sum.step, 0, 1, Value::Real(exact(0real))) == Value::Real(exact(-3real)));
    assert(xs.prefix(0, 2) == (Number { x: 3real, mag: 9real, valid: true }));
    assert(e.at(e.locals, result(13)) == Value::Int(128));
    lemma_scaled_score(
        e,
        p,
        xs,
        0,
        2,
        result(12),
        128,
        result(13),
        result(14),
        result(15),
        result(16),
    );
    assert(e.at(e.locals, result(12)) == Value::Real(Number { x: 3real, mag: 9real, valid: true }));
    let r = Cut::point(128real).sqrt();
    let v = e.at(e.locals, result(16));
    assert(denotes(v, Cut::point(3real).div(r)));
    assert(Quantity::read(v)->Some_0.mag == Cut::point(9real).div(r));
}

// Dividing the same nonempty fold by sqrt(0) must fail.
proof fn zero_divisor(s: &OpSpec, input: &InputState) {
    let e = env(s, input);
    operands(s, input);
    lemma_fold(e, product(), factors(), 0, 2, result(12));
    let zero = Value::Real(exact(0real));
    assert(eval_unary(UnaryOp::Sqrt, zero) == zero) by {
        sqrt_is_principal_root(0real, 0real);
        native::lemma_sqrt_point(0real, 0real);
        quantity::lemma_points(0real, 0real);
        limits::lemma_point_order(0real, 0real);
    }
    assert(e.at(e.locals, result(0)) == Value::Int(0));
    assert(e.at(e.locals, result(3)) == zero);
    assert(e.at(e.locals, result(18)) == zero);
    assert(e.at(e.locals, result(19)) == Value::Invalid);
}

} // verus!
