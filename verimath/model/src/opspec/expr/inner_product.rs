//! An ordered native inner product and its completed-real scaling. Only the
//! two factors are supplied at each index, in the actual nested fold frame.
use super::*;
use crate::analysis::{self, root};
use weighted::*;

mod controls;
pub mod indexed;

verus! {

pub ghost struct Factors {
    pub left: spec_fn(int) -> real,
    pub right: spec_fn(int) -> real,
}

impl Factors {
    /// Two mathematical sums over [lo, end), independent of the evaluator.
    pub open spec fn prefix(self, lo: int, end: int) -> Number {
        let n = (end - lo) as nat;
        let term = |k: nat| (self.left)(lo + k) * (self.right)(lo + k);
        Number { x: partial(term, n), mag: partial(|k: nat| abs(term(k)), n), valid: true }
    }
}

pub ghost struct ProductSum {
    pub sum: Sum,
    pub lhs: ValueId,
    pub rhs: ValueId,
}

impl ProductSum {
    pub open spec fn leaves(self, e: Environment, xs: Factors, i: int, acc: Number) -> bool {
        let frame = seq![Value::Int(i), Value::Real(acc)] + e.locals;
        &&& e.at(frame, self.lhs) == Value::Real(exact((xs.left)(i)))
        &&& e.at(frame, self.rhs) == Value::Real(exact((xs.right)(i)))
    }

    pub open spec fn paired(self, e: Environment, xs: Factors, lo: int, hi: int) -> bool {
        &&& lo <= hi
        &&& self.sum.shape(e.nodes)
        &&& node_at(e.nodes, self.sum.term) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.lhs, rhs: self.rhs },
        )
        &&& forall|i: int, acc: Number|
            lo <= i < hi && value_valid(Value::Real(acc)) ==> #[trigger] self.leaves(e, xs, i, acc)
    }
}

proof fn product_scale(x: real, y: real)
    ensures
        abs(x * y) == abs(x) * abs(y),
{
    assert(abs(x * y) == abs(x) * abs(y)) by (nonlinear_arith)
        requires
            abs(x) == (if x < 0real {
                -x
            } else {
                x
            }),
            abs(y) == (if y < 0real {
                -y
            } else {
                y
            }),
            abs(x * y) == (if x * y < 0real {
                -(x * y)
            } else {
                x * y
            }),
    ;
}

// The evaluator removes the first step, while partial removes the last.
// Its incoming accumulator is precisely the already consumed prefix.
proof fn walk(e: Environment, p: ProductSum, xs: Factors, lo: int, i: int, end: int)
    requires
        p.paired(e, xs, lo, end),
        lo <= i <= end,
        value_valid(Value::Real(xs.prefix(lo, i))),
    ensures
        e.steps(p.sum.step, i, end, Value::Real(xs.prefix(lo, i))) == Value::Real(
            xs.prefix(lo, end),
        ),
        value_valid(Value::Real(xs.prefix(lo, end))),
    decreases end - i,
{
    let acc = xs.prefix(lo, i);
    if i < end {
        let x = (xs.left)(i);
        let y = (xs.right)(i);
        let frame = seq![Value::Int(i), Value::Real(acc)] + e.locals;
        assert(p.leaves(e, xs, i, acc));
        assert(e.at(frame, p.sum.acc) == Value::Real(acc));
        assert(e.at(frame, p.sum.term) == Value::Real(exact(x).times(exact(y))));
        product_scale(x, y);
        let next = Value::Real(xs.prefix(lo, i + 1));
        assert(xs.prefix(lo, i + 1) == acc.plus(exact(x * y)));
        assert(e.at(frame, p.sum.step) == next);
        assert(value_valid(next));
        assert(e.steps(p.sum.step, i, end, Value::Real(acc)) == e.steps(
            p.sum.step,
            i + 1,
            end,
            next,
        ));
        walk(e, p, xs, lo, i + 1, end);
    }
}

pub proof fn lemma_prefix(e: Environment, p: ProductSum, xs: Factors, lo: int, end: int, hi: int)
    requires
        p.paired(e, xs, lo, hi),
        lo <= end <= hi,
    ensures
        e.steps(p.sum.step, lo, end, Value::Real(exact(0real))) == Value::Real(xs.prefix(lo, end)),
        value_valid(Value::Real(xs.prefix(lo, end))),
{
    assert(p.paired(e, xs, lo, end));
    assert(xs.prefix(lo, lo) == exact(0real));
    walk(e, p, xs, lo, lo, end);
}

pub proof fn lemma_fold(e: Environment, p: ProductSum, xs: Factors, lo: int, hi: int, fold: ValueId)
    requires
        p.paired(e, xs, lo, hi),
        e.seeded(fold, p.sum.step, lo, hi),
    ensures
        e.at(e.locals, fold) == Value::Real(xs.prefix(lo, hi)),
        value_valid(e.at(e.locals, fold)),
{
    lemma_prefix(e, p, xs, lo, hi, hi);
}

proof fn scale(n: Number, width: real)
    requires
        value_valid(Value::Real(n)),
        width > 0real,
    ensures
        ({
            let d = eval_unary(UnaryOp::Sqrt, Value::Real(exact(width)));
            let v = eval_binary(BinaryOp::Div, Value::Real(n), d);
            let r = Cut::point(width).sqrt();
            &&& denotes(d, r) && r.above(0real)
            &&& denotes(v, Cut::point(n.x).div(r))
            &&& Quantity::read(v)->Some_0.mag == Cut::point(n.mag).div(r)
        }),
{
    let t = Cut::point(width);
    let r = t.sqrt();
    analysis::lemma_point(width);
    analysis::lemma_point(0real);
    limits::lemma_point_order(0real, width);
    root::lemma_sqrt(t);
    root::lemma_square_order(r, 0real);
    assert(r.above(0real));
    assert(r != Cut::point(0real));
    let d = eval_unary(UnaryOp::Sqrt, Value::Real(exact(width)));
    quantity::lemma_value(Quantity { x: r, mag: r });
    assert(denotes(d, r));
    let x = Cut::point(n.x);
    let m = Cut::point(n.mag);
    analysis::lemma_point(n.x);
    analysis::lemma_point(n.mag);
    quotient::lemma_abs_point(n.x);
    limits::lemma_point_order(abs(n.x), n.mag);
    quotient::lemma_div(x, r);
    quotient::lemma_div_bound(x, r, m);
    quantity::agreement::lemma_binary(BinaryOp::Div, Value::Real(n), d);
    quantity::lemma_value(Quantity { x: x.div(r), mag: m.div(r) });
}

/// Use the producer's coordinate and enclosing locals as `e.coords` and
/// `e.locals`. The width can be any positive integer, not just a square.
pub proof fn lemma_scaled_score(
    e: Environment,
    p: ProductSum,
    xs: Factors,
    lo: int,
    hi: int,
    fold: ValueId,
    width: int,
    width_id: ValueId,
    dimension: ValueId,
    divisor: ValueId,
    score: ValueId,
)
    requires
        p.paired(e, xs, lo, hi),
        e.seeded(fold, p.sum.step, lo, hi),
        width > 0,
        e.at(e.locals, width_id) == Value::Int(width),
        node_at(e.nodes, dimension) == Some(
            Expr::Unary { unary_op: UnaryOp::ToReal, arg: width_id },
        ),
        node_at(e.nodes, divisor) == Some(Expr::Unary { unary_op: UnaryOp::Sqrt, arg: dimension }),
        node_at(e.nodes, score) == Some(
            Expr::Binary { binary_op: BinaryOp::Div, lhs: fold, rhs: divisor },
        ),
    ensures
        ({
            let dot = xs.prefix(lo, hi);
            let r = Cut::point(width as real).sqrt();
            let v = e.at(e.locals, score);
            &&& e.at(e.locals, fold) == Value::Real(dot) && value_valid(Value::Real(dot))
            &&& denotes(e.at(e.locals, divisor), r) && r.above(0real)
            &&& denotes(v, Cut::point(dot.x).div(r))
            &&& Quantity::read(v)->Some_0.mag == Cut::point(dot.mag).div(r)
        }),
{
    lemma_fold(e, p, xs, lo, hi, fold);
    let d = Value::Real(exact(width as real));
    assert(e.at(e.locals, dimension) == d);
    assert(e.at(e.locals, divisor) == eval_unary(UnaryOp::Sqrt, d));
    assert(e.at(e.locals, score) == eval_binary(
        BinaryOp::Div,
        e.at(e.locals, fold),
        e.at(e.locals, divisor),
    ));
    scale(xs.prefix(lo, hi), width as real);
}

} // verus!
