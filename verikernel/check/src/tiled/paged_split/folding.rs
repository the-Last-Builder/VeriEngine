//! Tie an expression fold evaluated from the left to the prefix ending
//! immediately before its current key. All three accumulators share this rule.
use super::distance::*;
use super::domain::*;
use super::estimate::*;
use super::nodes::*;
use super::position::*;
use super::prefix::*;
use super::score::*;
use super::values;
use verimath_model::opspec::expr::weighted::*;

verus! {

#[derive(Clone,Copy)]
pub enum Field {
    Peak,
    Mass,
    Numerator,
}

pub open spec fn shift(x: Slice) -> Cut {
    if x.split {
        x.peak(x.hi())
    } else {
        pt(0real)
    }
}

impl Field {
    pub open spec fn accepts(self, t: At, s: &OpSpec, k: Stage) -> bool {
        t.ok(s, k) && (self is Numerator ==> t.pos == t.x.pos())
    }

    // In the numerator fold, summing term magnitudes can cancel no
    // contributions. Each is bounded by its nonnegative weight.
    pub open spec fn accounts(self, v: Value, y: Cut, mass: Cut) -> bool {
        denotes(v, y) && (self is Numerator ==> mass.wf() && values::magnitude(v).le(mass))
    }

    pub open spec fn item(self, v: Value, x: Slice, j: int) -> bool {
        self.accounts(v, self.term(x, j), Field::Mass.term(x, j))
    }

    pub open spec fn partial(self, v: Value, x: Slice, j: int) -> bool {
        self.accounts(v, self.prefix(x, j), Field::Mass.prefix(x, j))
    }

    pub open spec fn initial(self) -> real {
        if self is Peak {
            -16real
        } else {
            0real
        }
    }

    pub open spec fn term(self, x: Slice, j: int) -> Cut {
        let a = x.row.data();
        let p = a.term(j, shift(x));
        match self {
            Field::Peak => a.scores[j],
            Field::Mass => p.mass,
            Field::Numerator => p.numerator,
        }
    }

    pub open spec fn prefix(self, x: Slice, i: int) -> Cut {
        let totals = x.row.data().fold(x.lo(), i, shift(x));
        match self {
            Field::Peak => x.peak(i),
            Field::Mass => totals.mass,
            Field::Numerator => totals.numerator,
        }
    }
}

#[derive(Clone,Copy)]
pub struct Reduction {
    pub field: Field,
    pub id: ValueId,
    pub d: Fold,
    pub acc: ValueId,
    pub input: ValueId,
}

impl Reduction {
    pub open spec fn op(self) -> BinaryOp {
        if self.field is Peak {
            BinaryOp::Max
        } else {
            BinaryOp::Add
        }
    }

    pub open spec fn pattern(self, s: &OpSpec, k: Stage) -> bool {
        let ns = s.math.nodes@;
        &&& node_at(ns, self.id) == Some(self.d.expr())
        &&& node_at(ns, self.acc) == Some(Expr::Local { depth: 1 })
        &&& node_at(ns, self.d.step) == Some(
            Expr::Binary { binary_op: self.op(), lhs: self.acc, rhs: self.input },
        )
        &&& forall|t: At|
            t.ok(s, k) ==> {
                &&& #[trigger] t.eval(s, self.d.init) == Value::Real(exact(self.field.initial()))
                &&& t.eval(s, self.d.lo) == Value::Int(t.x.lo())
                &&& t.eval(s, self.d.hi) == Value::Int(t.x.hi())
            }
    }

    pub open spec fn terms(self, s: &OpSpec, k: Stage) -> bool {
        forall|t: At|
            self.field.accepts(t, s, k) && t.key(0) ==> self.field.item(
                #[trigger] t.eval(s, self.input),
                t.x,
                t.local(0),
            )
    }
}

pub(super) fn parse(s: &OpSpec, k: Stage, id: ValueId, f: Field) -> (out: Option<Reduction>)
    requires
        graph_ordered(s.math.nodes@),
        s.domain.dims@.len() > 0,
    ensures
        out is Some ==> out->Some_0.pattern(s, k) && out->Some_0.field == f && out->Some_0.id == id,
{
    hide(eval_node);
    hide(verimath_model::graph::eval_node_ideal);
    hide(well_formed);
    let d = fold(s, id)?;
    let Expr::Binary { binary_op, lhs: acc, rhs: input } = node(&s.math.nodes, d.step)? else {
        return None;
    };
    let seed = match (f, binary_op) {
        (Field::Peak, BinaryOp::Max) => -16,
        (Field::Mass | Field::Numerator, BinaryOp::Add) => 0,
        _ => return None,
    };
    if !local(s, acc, 1) || !real_node(s, d.init, seed) || !super::mask::interval(
        s,
        k,
        d.lo,
        d.hi,
    ) {
        return None;
    }
    Some(Reduction { field: f, id, d, acc, input })
}

proof fn advance(s: &OpSpec, t: At, r: Reduction, j: int, v: Value)
    requires
        node_at(s.math.nodes@, r.acc) == Some(Expr::Local { depth: 1 }),
        node_at(s.math.nodes@, r.d.step) == Some(
            Expr::Binary { binary_op: r.op(), lhs: r.acc, rhs: r.input },
        ),
        t.x.lo() <= j < t.x.hi() <= t.x.row.end(),
        r.field.partial(v, t.x, j),
        r.field.item(t.push(j, v).eval(s, r.input), t.x, j),
    ensures
        r.field.partial(t.push(j, v).eval(s, r.d.step), t.x, j + 1),
{
    let e = t.push(j, v);
    assert(e.locals[1] == v);
    assert(e.eval(s, r.acc) == v);
    let x = r.field.prefix(t.x, j);
    let y = r.field.term(t.x, j);
    apply(s, e.frame(), r.d.step, r.op(), r.acc, r.input);
    if r.field is Peak {
        values::max_value(v, e.eval(s, r.input), x, y);
        assert(r.field.prefix(t.x, j + 1) == greater(x, y));
    } else {
        values::sum(v, e.eval(s, r.input), x, y);
        assert(r.field.prefix(t.x, j + 1) == x.add(y));
        if r.field is Numerator {
            let a = values::magnitude(v);
            let b = values::magnitude(e.eval(s, r.input));
            let m = Field::Mass.prefix(t.x, j);
            let n = Field::Mass.term(t.x, j);
            lemma_add_order(a, m, b);
            lemma_add(m, b);
            lemma_add_order(b, n, m);
            lemma_add(m, n);
            assert(Field::Mass.prefix(t.x, j + 1) == m.add(n));
        }
    }
}

proof fn walk(s: &OpSpec, k: Stage, t: At, r: Reduction, j: int, v: Value)
    requires
        r.pattern(s, k),
        r.terms(s, k),
        r.field.accepts(t, s, k),
        t.x.lo() <= j <= t.x.hi() <= t.x.row.end(),
        r.field.partial(v, t.x, j),
    ensures
        r.field.partial(t.env(s).steps(r.d.step, j, t.x.hi(), v), t.x, t.x.hi()),
    decreases t.x.hi() - j,
{
    if j < t.x.hi() {
        let u = t.push(j, v);
        assert(u.locals[0] == Value::Int(j));
        assert(r.field.accepts(u, s, k));
        assert(r.field.item(u.eval(s, r.input), t.x, j));
        advance(s, t, r, j, v);
        let next = u.eval(s, r.d.step);
        let e = t.env(s);
        assert(value_valid(next));
        assert(e.at(u.locals, r.d.step) == next);
        assert(e.steps(r.d.step, j, t.x.hi(), v) == e.steps(r.d.step, j + 1, t.x.hi(), next));
        walk(s, k, t, r, j + 1, next);
    }
}

pub proof fn meaning(s: &OpSpec, k: Stage, r: Reduction)
    requires
        r.pattern(s, k),
        r.terms(s, k),
    ensures
        forall|t: At|
            r.field.accepts(t, s, k) ==> r.field.partial(#[trigger] t.eval(s, r.id), t.x, t.x.hi()),
{
    assert forall|t: At| r.field.accepts(t, s, k) implies r.field.partial(
        #[trigger] t.eval(s, r.id),
        t.x,
        t.x.hi(),
    ) by {
        let x = t.x;
        segment(s, k, x);
        let init = t.eval(s, r.d.init);
        assert(init == Value::Real(exact(r.field.initial())));
        values::real_value(r.field.initial());
        lemma_point(0real);
        assert(Field::Mass.prefix(x, x.lo()) == pt(0real));
        assert(r.field.prefix(x, x.lo()) == pt(r.field.initial()));
        walk(s, k, t, r, x.lo(), init);
        assert(t.eval(s, r.id) == t.env(s).steps(r.d.step, x.lo(), x.hi(), init));
    }
}

} // verus!
