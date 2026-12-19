//! The score uses the original query and key rows, not the output of a
//! producer. The two outer folds then share those scores but not their frames.
use super::*;
use inner_product::indexed;

mod controls;

verus! {

pub ghost struct Inputs {
    pub q: u32,
    pub k: u32,
    pub v: u32,
}

pub open spec fn input(e: Environment, buffer: u32, length: int) -> bool {
    let b = buffer as int;
    &&& semantics::buffer_input_ok(&e.op, &e.input, b)
    &&& readable_buffer(&e.op, b)
    &&& !buffer_dtype_at(&e.op, b).integer()
    &&& semantics::buffer_shape(&e.op, &e.input, b) == seq![length]
}

impl Inputs {
    pub open spec fn query(self, r: Row) -> indexed::Row {
        indexed::Row {
            buffer: self.q,
            length: (r.heads * r.time * r.width) as u64,
            base: r.query() * r.width,
        }
    }

    pub open spec fn key(self, r: Row, j: int) -> indexed::Row {
        indexed::Row {
            buffer: self.k,
            length: (r.groups * r.time * r.width) as u64,
            base: r.key(j) * r.width,
        }
    }

    pub open spec fn dot(self, e: Environment, r: Row, j: int) -> Number {
        indexed::factors(e, self.query(r), self.key(r, j)).prefix(0, r.width as int)
    }

    pub open spec fn scores(self, e: Environment, r: Row) -> Seq<Cut> {
        Seq::new(
            r.time as nat,
            |j: int| Cut::point(self.dot(e, r, j).x).div(Cut::point(r.width as real).sqrt()),
        )
    }

    pub open spec fn samples(self, e: Environment, r: Row) -> Samples {
        r.samples(e, self.v, self.scores(e, r))
    }
}

// Each fold can have its own literal IDs, even where their values agree.
pub open spec fn zero_fold(nodes: Seq<Expr>, id: ValueId, step: ValueId, end: i64) -> bool {
    match node_at(nodes, id) {
        Some(Expr::Fold { init, lo, hi, step: body }) => {
            &&& body == step
            &&& node_at(nodes, init) == Some(Expr::RealLit { real_val: CoreDy { m: 0, e: 0 } })
            &&& node_at(nodes, lo) == Some(Expr::IntLit { int_val: 0 })
            &&& node_at(nodes, hi) == Some(Expr::IntLit { int_val: end })
        },
        _ => false,
    }
}

pub proof fn seed(e: Environment, id: ValueId, step: ValueId, end: i64)
    requires
        zero_fold(e.nodes, id, step, end),
    ensures
        e.seeded(id, step, 0, end as int),
{
    crate::lemma_dy_to_rat_def(CoreDy { m: 0, e: 0 });
    if let Some(Expr::Fold { init, lo, hi, .. }) = node_at(e.nodes, id) {
        assert(e.at(e.locals, init) == Value::Real(exact(0real)));
        assert(e.at(e.locals, lo) == Value::Int(0));
        assert(e.at(e.locals, hi) == Value::Int(end as int));
    }
}

/// Projections of the frozen nodes, with no evaluation facts attached.
pub ghost struct Graph {
    pub ids: Indices,
    pub apps: Applications,
    pub product: indexed::IndexedProduct,
    pub dot: ValueId,
    pub dimension: ValueId,
    pub divisor: ValueId,
    pub mass: ValueId,
    pub numerator: ValueId,
}

impl Graph {
    pub open spec fn producer(self, nodes: Seq<Expr>, r: Row, b: Inputs) -> bool {
        let p = self.product.product;
        &&& self.ids.shape(nodes, r, self.apps, b.v)
        &&& self.product.left.base == self.ids.query_base
        &&& self.product.right.base == self.ids.key_base
        &&& self.product.left.shape(nodes, p.lhs, b.query(r))
        &&& self.product.right.shape(nodes, p.rhs, b.key(r, 0))
        &&& p.sum.shape(nodes)
        &&& binary(nodes, p.sum.term, BinaryOp::Mul, p.lhs, p.rhs)
        &&& zero_fold(nodes, self.dot, p.sum.step, r.width)
        &&& node_at(nodes, self.dimension) == Some(
            Expr::Unary { unary_op: UnaryOp::ToReal, arg: self.ids.feature_width },
        )
        &&& node_at(nodes, self.divisor) == Some(
            Expr::Unary { unary_op: UnaryOp::Sqrt, arg: self.dimension },
        )
        &&& binary(nodes, self.apps.score, BinaryOp::Div, self.dot, self.divisor)
    }

    pub open spec fn shape(self, nodes: Seq<Expr>, r: Row, b: Inputs, root: ValueId) -> bool {
        &&& self.producer(nodes, r, b)
        &&& zero_fold(nodes, self.mass, self.apps.sums.mass.step, r.time)
        &&& zero_fold(nodes, self.numerator, self.apps.sums.numerator.step, r.time)
        &&& binary(nodes, root, BinaryOp::Div, self.numerator, self.mass)
    }
}

proof fn readable(e: Environment, row: indexed::Row, width: int)
    requires
        input(e, row.buffer, row.length as int),
        width > 0,
        0 <= row.base && row.base + width <= row.length,
    ensures
        row.readable(e, width),
{
    let b = row.buffer as int;
    assert forall|d: int| 0 <= d < width implies buffer_dtype_at(&e.op, b).finite(
        #[trigger] row.bits(e, d),
    ) by {
        let p = seq![row.base + d];
        assert(inside(semantics::buffer_shape(&e.op, &e.input, b), p));
        assert(buffer_dtype_at(&e.op, b).finite(semantics::old_bits(&e.input, b, p)));
    }
}

/// Rebinding Coord and pushing locals do not change which input cells enter
/// either mathematical factor. Evaluate both bases *inside* the feature fold.
pub proof fn lemma_score(e: Environment, r: Row, b: Inputs, g: Graph, j: int, frame: Seq<Value>)
    requires
        r.legal(),
        g.producer(e.nodes, r, b),
        input(e, b.q, r.heads * r.time * r.width),
        input(e, b.k, r.groups * r.time * r.width),
        0 <= j < r.time,
    ensures
        ({
            let p = Environment { coords: seq![r.first() + j], locals: frame, ..e };
            let q = b.query(r);
            let k = b.key(r, j);
            let dot = b.dot(e, r, j);
            let divisor = Cut::point(r.width as real).sqrt();
            let v = p.at(frame, g.apps.score);
            &&& g.product.indexed(p, q, k, r.width as int)
            &&& g.product.product.paired(p, indexed::factors(e, q, k), 0, r.width as int)
            &&& p.at(frame, g.dot) == Value::Real(dot) && value_valid(Value::Real(dot))
            &&& denotes(p.at(frame, g.divisor), divisor) && divisor.above(0real)
            &&& denotes(v, b.scores(e, r)[j])
            &&& Quantity::read(v)->Some_0.mag == Cut::point(dot.mag).div(divisor)
        }),
{
    hide(eval_node);
    let p = Environment { coords: seq![r.first() + j], locals: frame, ..e };
    let q = b.query(r);
    let k = b.key(r, j);
    let w = r.width as int;
    lemma_domains(r, j, 0);
    lemma_domains(r, j, w - 1);
    readable(p, q, w);
    readable(p, k, w);
    lemma_producer(e, r, g.apps, g.ids, b.v, j, frame);
    let a = g.product;
    assert forall|d: int, acc: Number|
        0 <= d < w && value_valid(Value::Real(acc)) implies #[trigger] a.left.base_at(
        p,
        q,
        d,
        acc,
    ) by {
        let nested = seq![Value::Int(d), Value::Real(acc)] + frame;
        lemma_producer(e, r, g.apps, g.ids, b.v, j, nested);
    }
    assert forall|d: int, acc: Number|
        0 <= d < w && value_valid(Value::Real(acc)) implies #[trigger] a.right.base_at(
        p,
        k,
        d,
        acc,
    ) by {
        let nested = seq![Value::Int(d), Value::Real(acc)] + frame;
        lemma_producer(e, r, g.apps, g.ids, b.v, j, nested);
    }
    assert(a.left.indexed(p, a.product.lhs, q, w));
    assert(a.right.indexed(p, a.product.rhs, k, w));
    seed(p, g.dot, a.product.sum.step, r.width);
    indexed::lemma_indexed_score(
        p,
        a,
        q,
        k,
        w,
        g.dot,
        g.ids.feature_width,
        g.dimension,
        g.divisor,
        g.apps.score,
    );
    let xs = indexed::factors(p, q, k);
    let ys = indexed::factors(e, q, k);
    assert(xs.left =~= ys.left);
    assert(xs.right =~= ys.right);
}

/// Only active scores enter the applications. The value slot, by contrast,
/// remains required through the end of the declared key axis.
pub proof fn lemma_samples(e: Environment, r: Row, b: Inputs, g: Graph)
    requires
        r.legal(),
        e.coords == seq![r.output],
        g.producer(e.nodes, r, b),
        input(e, b.q, r.heads * r.time * r.width),
        input(e, b.k, r.groups * r.time * r.width),
        input(e, b.v, r.groups * r.time * r.width),
    ensures
        ({
            let xs = b.samples(e, r);
            &&& g.apps.indexed(e, r.sources(b.v), xs, 0, r.time as int)
            &&& xs.has_active(0, r.time as int)
            &&& forall|j: int, acc: Value|
                0 <= j <= r.i() && value_valid(acc) ==> #[trigger] denotes(
                    r.score_at(e, g.apps, j, acc),
                    xs.scores[j],
                )
        }),
{
    hide(eval_node);
    lemma_domains(r, 0, 0);
    let scores = b.scores(e, r);
    assert forall|j: int, acc: Value|
        0 <= j <= r.i() && value_valid(acc) implies #[trigger] denotes(
        r.score_at(e, g.apps, j, acc),
        scores[j],
    ) by {
        lemma_score(e, r, b, g, j, seq![Value::Int(j), acc] + e.locals);
    }
    lemma_indexed(e, r, g.apps, g.ids, b.v, scores);
}

pub open spec fn environment(s: &OpSpec, inp: &InputState, r: Row) -> Environment {
    Environment {
        op: *s,
        nodes: s.math.nodes@,
        input: *inp,
        coords: seq![r.output],
        locals: Seq::empty(),
    }
}

/// Evaluate the actual output body. No score table, fold result, or
/// definedness of the output is supplied by the caller.
pub proof fn lemma_reference(
    s: &OpSpec,
    inp: &InputState,
    oi: int,
    r: Row,
    b: Inputs,
    g: Graph,
    shift: Cut,
)
    requires
        r.legal(),
        0 <= oi < s.math.outputs@.len(),
        g.shape(s.math.nodes@, r, b, s.math.outputs@[oi].body),
        ({
            let e = environment(s, inp, r);
            let target = s.math.outputs@[oi].target as int;
            &&& input(e, b.q, r.heads * r.time * r.width)
            &&& input(e, b.k, r.groups * r.time * r.width)
            &&& input(e, b.v, r.groups * r.time * r.width)
            &&& semantics::buffer_shape(s, inp, target) == seq![r.heads * r.time * r.width]
            &&& !buffer_dtype_at(s, target).integer()
        }),
        shift.wf(),
    ensures
        ({
            let e = environment(s, inp, r);
            let o = s.math.outputs@[oi];
            let v = eval_expr(s, inp, seq![r.output], Seq::empty(), &o.body);
            let m = e.at(e.locals, g.mass);
            let n = e.at(e.locals, g.numerator);
            let xs = b.samples(e, r);
            let hi = r.time as int;
            let totals = xs.fold(0, hi, Cut::point(0real));
            &&& inside(semantics::buffer_shape(s, inp, o.target as int), seq![r.output])
            &&& reference_value_defined(buffer_dtype_at(s, o.target as int), v)
            &&& g.apps.indexed(e, r.sources(b.v), xs, 0, hi)
            &&& g.apps.sums.paired(e, xs, 0, hi)
            &&& xs.has_active(0, hi) && totals.mass.above(0real)
            &&& denotes(m, totals.mass) && denotes(n, totals.numerator)
            &&& v == eval_binary(BinaryOp::Div, n, m)
            &&& denotes(v, totals.numerator.div(totals.mass))
            &&& xs.fold(0, hi, shift).normalized() == Some(Quantity::read(v)->Some_0.x)
            &&& Quantity::read(v)->Some_0.mag == Quantity::read(n)->Some_0.mag.div(
                totals.mass.abs(),
            )
        }),
{
    hide(eval_node);
    let e = environment(s, inp, r);
    lemma_samples(e, r, b, g);
    seed(e, g.mass, g.apps.sums.mass.step, r.time);
    seed(e, g.numerator, g.apps.sums.numerator.step, r.time);
    lemma_indexed_quotient(
        e,
        g.apps,
        r.sources(b.v),
        b.samples(e, r),
        0,
        r.time as int,
        g.mass,
        g.numerator,
        s.math.outputs@[oi].body,
        shift,
    );
}

} // verus!
