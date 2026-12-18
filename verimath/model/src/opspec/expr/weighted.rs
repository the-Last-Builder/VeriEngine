//! Two zero-seeded sums in the expression evaluator. Link the leaves of the
//! steps, not their results: the two accumulators generally differ, even when
//! the weight has a single shared node. Only the ideal quotient is shift invariant.
use super::*;
use crate::analysis::exponential::weighted::*;
use crate::analysis::*;
use quantity::agreement::*;

pub mod application;
mod controls;

verus! {

pub ghost struct Environment {
    pub op: OpSpec,
    pub nodes: Seq<Expr>,
    pub input: InputState,
    pub coords: Seq<int>,
    pub locals: Seq<Value>,
}

impl Environment {
    pub open spec fn at(self, frame: Seq<Value>, id: ValueId) -> Value {
        eval_node(&self.op, self.nodes, &self.input, self.coords, frame, &id)
    }

    pub open spec fn steps(self, step: ValueId, i: int, hi: int, acc: Value) -> Value {
        eval_steps(
            &self.op,
            self.nodes,
            &self.input,
            self.coords,
            self.locals,
            None,
            step,
            i,
            hi,
            acc,
        )
    }

    pub open spec fn seeded(self, id: ValueId, step: ValueId, lo: int, hi: int) -> bool {
        match node_at(self.nodes, id) {
            Some(Expr::Fold { init, lo: l, hi: h, step: body }) => {
                &&& body == step
                &&& self.at(self.locals, init) == Value::Real(exact(0real))
                &&& self.at(self.locals, l) == Value::Int(lo)
                &&& self.at(self.locals, h) == Value::Int(hi)
            },
            _ => false,
        }
    }
}

/// A real with a valid cancellation-free scale, in either representation.
pub open spec fn denotes(v: Value, x: Cut) -> bool {
    let q = Quantity::read(v);
    &&& value_valid(v)
    &&& q is Some
    &&& q->Some_0.valid()
    &&& q->Some_0.x == x
}

pub ghost struct Sum {
    pub step: ValueId,
    pub acc: ValueId,
    pub term: ValueId,
}

impl Sum {
    pub open spec fn shape(self, nodes: Seq<Expr>) -> bool {
        &&& node_at(nodes, self.acc) == Some(Expr::Local { depth: 1 })
        &&& node_at(nodes, self.step) == Some(
            Expr::Binary { binary_op: BinaryOp::Add, lhs: self.acc, rhs: self.term },
        )
    }
}

pub ghost struct Sums {
    pub mass: Sum,
    pub numerator: Sum,
    pub weight: ValueId,
    pub value: ValueId,
}

impl Sums {
    pub open spec fn shape(self, nodes: Seq<Expr>) -> bool {
        &&& self.mass.shape(nodes)
        &&& self.numerator.shape(nodes)
        &&& node_at(nodes, self.numerator.term) == Some(
            Expr::Binary { binary_op: BinaryOp::Mul, lhs: self.weight, rhs: self.value },
        )
    }

    /// The mass and product may use distinct applications of the same weight.
    /// Multiplication is strict, so even masked values must be defined.
    pub open spec fn leaves(self, e: Environment, xs: Samples, i: int, acc: Value) -> bool {
        let frame = seq![Value::Int(i), acc] + e.locals;
        let w = Quantity::exact(xs.term(i, Cut::point(0real)).mass);
        &&& Quantity::read(e.at(frame, self.mass.term)) == Some(w)
        &&& Quantity::read(e.at(frame, self.weight)) == Some(w)
        &&& denotes(e.at(frame, self.value), xs.values[i])
    }

    pub open spec fn paired(self, e: Environment, xs: Samples, lo: int, hi: int) -> bool {
        &&& self.shape(e.nodes)
        &&& xs.wf()
        &&& 0 <= lo <= hi <= xs.active.len()
        &&& forall|i: int, acc: Value|
            lo <= i < hi && value_valid(acc) ==> #[trigger] self.leaves(e, xs, i, acc)
    }
}

// Bound both signs of a summand by its scale, then add the bounds for
// whichever sign the result takes. In particular, cancellation does not
// reset the magnitude to the absolute value of the sum.
proof fn signed_bounds(q: Quantity)
    requires
        q.valid(),
    ensures
        q.x.le(q.mag),
        q.x.neg().le(q.mag),
        q.x.neg().wf(),
{
    let z = Cut::point(0real);
    let x = q.x;
    lemma_point(0real);
    addition::lemma_neg(x);
    addition::lemma_add_zero(x.neg());
    addition::lemma_add(z, x.neg());
    addition::lemma_sub_order(z, x);
    lemma_order(x, z);
    lemma_order(x.neg(), z);
    if x.nonnegative() {
        addition::lemma_sub_order(z, x.neg());
        addition::lemma_add_zero(x);
        addition::lemma_add(z, x);
    }
}

proof fn valid_sum(a: Quantity, b: Quantity)
    requires
        a.valid(),
        b.valid(),
    ensures
        (Quantity { x: a.x.add(b.x), mag: a.mag.add(b.mag) }).valid(),
{
    signed_bounds(a);
    signed_bounds(b);
    addition::lemma_add(a.x, b.x);
    addition::lemma_neg_add(a.x, b.x);
    let positive = a.x.add(b.x).nonnegative();
    let x = if positive {
        a.x
    } else {
        a.x.neg()
    };
    let y = if positive {
        b.x
    } else {
        b.x.neg()
    };
    addition::lemma_add_order(x, a.mag, y);
    addition::lemma_add(a.mag, y);
    addition::lemma_add_order(y, b.mag, a.mag);
    addition::lemma_add(a.mag, b.mag);
}

proof fn step_sum(e: Environment, sum: Sum, i: int, acc: Value, x: Cut, y: Cut)
    requires
        sum.shape(e.nodes),
        denotes(acc, x),
        denotes(e.at(seq![Value::Int(i), acc] + e.locals, sum.term), y),
    ensures
        denotes(e.at(seq![Value::Int(i), acc] + e.locals, sum.step), x.add(y)),
{
    let frame = seq![Value::Int(i), acc] + e.locals;
    let term = e.at(frame, sum.term);
    assert(e.at(frame, sum.acc) == acc);
    assert(e.at(frame, sum.step) == eval_binary(BinaryOp::Add, acc, term));
    lemma_binary(BinaryOp::Add, acc, term);
    let a = Quantity::read(acc)->Some_0;
    let b = Quantity::read(term)->Some_0;
    valid_sum(a, b);
    quantity::lemma_value(Quantity { x: x.add(y), mag: a.mag.add(b.mag) });
}

proof fn valid_weight(v: Value, w: Cut)
    requires
        Quantity::read(v) == Some(Quantity::exact(w)),
        w.wf(),
    ensures
        denotes(v, w),
{
    quotient::lemma_abs(w);
    if let Value::Real(n) = v {
        quotient::lemma_abs_point(n.x);
        limits::lemma_point_order(abs(n.x), n.mag);
    }
}

proof fn product(wv: Value, v: Value, w: Cut, x: Cut)
    requires
        Quantity::read(wv) == Some(Quantity::exact(w)),
        w.wf(),
        w.nonnegative(),
        denotes(v, x),
    ensures
        denotes(eval_binary(BinaryOp::Mul, wv, v), w.mul(x)),
{
    let m = Quantity::read(v)->Some_0.mag;
    quotient::lemma_abs(x);
    ring::lemma_mul(w, x);
    ring::lemma_mul_neg(w, x);
    ring::lemma_mul(w, x.abs());
    quotient::lemma_abs(w.mul(x));
    assert(w.mul(x).abs() == w.mul(x.abs()));
    ring::lemma_mul(w, m);
    ring::lemma_mul_order(x.abs(), m, w);
    lemma_binary(BinaryOp::Mul, wv, v);
    quantity::lemma_value(Quantity { x: w.mul(x), mag: w.mul(m) });
}

spec fn matches_totals(m: Value, n: Value, t: Totals) -> bool {
    denotes(m, t.mass) && denotes(n, t.numerator)
}

proof fn advance(e: Environment, sums: Sums, xs: Samples, i: int, m: Value, n: Value, p: Totals)
    requires
        sums.shape(e.nodes),
        xs.wf(),
        0 <= i < xs.active.len(),
        sums.leaves(e, xs, i, m),
        sums.leaves(e, xs, i, n),
        matches_totals(m, n, p),
    ensures
        matches_totals(
            e.at(seq![Value::Int(i), m] + e.locals, sums.mass.step),
            e.at(seq![Value::Int(i), n] + e.locals, sums.numerator.step),
            p.add(xs.term(i, Cut::point(0real))),
        ),
{
    let z = Cut::point(0real);
    let t = xs.term(i, z);
    lemma_point(0real);
    lemma_term(xs, i, z);
    let fm = seq![Value::Int(i), m] + e.locals;
    let fnumer = seq![Value::Int(i), n] + e.locals;
    valid_weight(e.at(fm, sums.mass.term), t.mass);
    step_sum(e, sums.mass, i, m, p.mass, t.mass);
    let w = e.at(fnumer, sums.weight);
    let v = e.at(fnumer, sums.value);
    assert(e.at(fnumer, sums.numerator.term) == eval_binary(BinaryOp::Mul, w, v));
    product(w, v, t.mass, xs.values[i]);
    if !xs.active[i] {
        ring::lemma_mul_zero(xs.values[i]);
    }
    assert(t.numerator == t.mass.mul(xs.values[i]));
    step_sum(e, sums.numerator, i, n, p.numerator, t.numerator);
}

proof fn peel(e: Environment, step: ValueId, i: int, hi: int, acc: Value, next: Value)
    requires
        i < hi,
        next == e.at(seq![Value::Int(i), acc] + e.locals, step),
        value_valid(next),
    ensures
        e.steps(step, i, hi, acc) == e.steps(step, i + 1, hi, next),
{
}

// The evaluator consumes the head, whereas Samples::fold peels the tail.
// Carry the denotation of the prefix already processed at each recursive call.
proof fn walk(e: Environment, sums: Sums, xs: Samples, lo: int, i: int, hi: int, m: Value, n: Value)
    requires
        sums.paired(e, xs, lo, hi),
        lo <= i <= hi,
        matches_totals(m, n, xs.fold(lo, i, Cut::point(0real))),
    ensures
        matches_totals(
            e.steps(sums.mass.step, i, hi, m),
            e.steps(sums.numerator.step, i, hi, n),
            xs.fold(lo, hi, Cut::point(0real)),
        ),
    decreases hi - i,
{
    if i < hi {
        let z = Cut::point(0real);
        let p = xs.fold(lo, i, z);
        let t = xs.term(i, z);
        advance(e, sums, xs, i, m, n, p);
        let next_m = e.at(seq![Value::Int(i), m] + e.locals, sums.mass.step);
        let next_n = e.at(seq![Value::Int(i), n] + e.locals, sums.numerator.step);
        peel(e, sums.mass.step, i, hi, m, next_m);
        peel(e, sums.numerator.step, i, hi, n, next_n);
        assert(xs.fold(lo, i + 1, z) == p.add(t));
        walk(e, sums, xs, lo, i + 1, hi, next_m, next_n);
    }
}

/// Any prefix can stop before the first active index, including at the seed.
pub proof fn lemma_prefix(e: Environment, sums: Sums, xs: Samples, lo: int, end: int, hi: int)
    requires
        sums.paired(e, xs, lo, hi),
        lo <= end <= hi,
    ensures
        ({
            let seed = Value::Real(exact(0real));
            let m = e.steps(sums.mass.step, lo, end, seed);
            let n = e.steps(sums.numerator.step, lo, end, seed);
            let p = xs.fold(lo, end, Cut::point(0real));
            &&& denotes(m, p.mass)
            &&& denotes(n, p.numerator)
            &&& p.mass.above(0real) == xs.has_active(lo, end)
            &&& !xs.has_active(lo, end) ==> p == Totals::zero()
        }),
{
    let seed = Value::Real(exact(0real));
    let z = Cut::point(0real);
    lemma_point(0real);
    quotient::lemma_abs_point(0real);
    lemma_fold(xs, lo, end, z);
    assert(sums.paired(e, xs, lo, end));
    walk(e, sums, xs, lo, lo, end, seed, seed);
}

proof fn seeded_steps(e: Environment, id: ValueId, step: ValueId, lo: int, hi: int)
    requires
        e.seeded(id, step, lo, hi),
        lo <= hi,
    ensures
        e.at(e.locals, id) == e.steps(step, lo, hi, Value::Real(exact(0real))),
{
}

/// The actual two Fold nodes and their Div parent. A shifted analytic fold
/// describes the ideal only; division still uses the actual numerator scale.
pub proof fn lemma_quotient(
    e: Environment,
    sums: Sums,
    xs: Samples,
    lo: int,
    hi: int,
    mass: ValueId,
    numerator: ValueId,
    root: ValueId,
    shift: Cut,
)
    requires
        sums.paired(e, xs, lo, hi),
        shift.wf(),
        e.seeded(mass, sums.mass.step, lo, hi),
        e.seeded(numerator, sums.numerator.step, lo, hi),
        node_at(e.nodes, root) == Some(
            Expr::Binary { binary_op: BinaryOp::Div, lhs: numerator, rhs: mass },
        ),
    ensures
        ({
            let m = e.at(e.locals, mass);
            let n = e.at(e.locals, numerator);
            let v = e.at(e.locals, root);
            let p = xs.fold(lo, hi, Cut::point(0real));
            let shifted = xs.fold(lo, hi, shift);
            &&& denotes(m, p.mass) && denotes(n, p.numerator)
            &&& v == eval_binary(BinaryOp::Div, n, m)
            &&& p.mass.above(0real) == xs.has_active(lo, hi)
            &&& !xs.has_active(lo, hi) ==> v == Value::Invalid && shifted.normalized() == None
            &&& xs.has_active(lo, hi) ==> {
                &&& denotes(v, p.numerator.div(p.mass))
                &&& shifted.normalized() == Some(Quantity::read(v)->Some_0.x)
                &&& Quantity::read(v)->Some_0.mag == Quantity::read(n)->Some_0.mag.div(p.mass.abs())
            }
        }),
{
    lemma_prefix(e, sums, xs, lo, hi, hi);
    seeded_steps(e, mass, sums.mass.step, lo, hi);
    seeded_steps(e, numerator, sums.numerator.step, lo, hi);
    let m = e.at(e.locals, mass);
    let n = e.at(e.locals, numerator);
    let p = xs.fold(lo, hi, Cut::point(0real));
    assert(e.at(e.locals, root) == eval_binary(BinaryOp::Div, n, m));
    lemma_binary(BinaryOp::Div, n, m);
    if xs.has_active(lo, hi) {
        lemma_normalized(xs, lo, hi, shift);
        let scale = Quantity::read(n)->Some_0.mag;
        lemma_point(0real);
        quotient::lemma_div_bound(p.numerator, p.mass, scale);
        quantity::lemma_value(
            Quantity { x: p.numerator.div(p.mass), mag: scale.div(p.mass.abs()) },
        );
    } else {
        lemma_fold(xs, lo, hi, shift);
    }
}

/// Apply a shared masked exponential at a particular index. `At` preserves
/// the fold frame but changes the producer coordinate. The score is needed
/// only on the active branch; a masked zero does not require exp to be native.
pub proof fn lemma_masked_weight(
    e: Environment,
    frame: Seq<Value>,
    xs: Samples,
    i: int,
    application: ValueId,
    index: ValueId,
    extent: u64,
    j: int,
    choice: ValueId,
    mask: ValueId,
    zero: ValueId,
    exp: ValueId,
    score: ValueId,
)
    requires
        xs.wf(),
        0 <= i < xs.active.len(),
        node_at(e.nodes, application) == Some(Expr::At { value: choice, extent, index }),
        e.at(frame, index) == Value::Int(j),
        0 <= j < extent,
        node_at(e.nodes, choice) == Some(Expr::If { cond: mask, then_expr: zero, else_expr: exp }),
        node_at(e.nodes, exp) == Some(Expr::Unary { unary_op: UnaryOp::Exp, arg: score }),
        ({
            let producer = Environment { coords: seq![j], ..e };
            &&& producer.at(frame, mask) == Value::Bool(!xs.active[i])
            &&& !xs.active[i] ==> producer.at(frame, zero) == Value::Real(exact(0real))
            &&& xs.active[i] ==> denotes(producer.at(frame, score), xs.scores[i])
        }),
    ensures
        ({
            let w = xs.term(i, Cut::point(0real)).mass;
            &&& Quantity::read(e.at(frame, application)) == Some(Quantity::exact(w))
            &&& denotes(e.at(frame, application), w)
            &&& w.above(0real) == xs.active[i]
        }),
{
    let producer = Environment { coords: seq![j], ..e };
    let z = Cut::point(0real);
    lemma_point(0real);
    lemma_term(xs, i, z);
    assert(e.at(frame, application) == producer.at(frame, choice));
    if xs.active[i] {
        let v = producer.at(frame, score);
        assert(producer.at(frame, choice) == producer.at(frame, exp));
        assert(producer.at(frame, exp) == eval_unary(UnaryOp::Exp, v));
        quantity::lemma_value(Quantity::exact(xs.scores[i].exp()));
    } else {
        assert(producer.at(frame, choice) == producer.at(frame, zero));
        quotient::lemma_abs_point(0real);
    }
    valid_weight(e.at(frame, application), xs.term(i, z).mass);
}

} // verus!
