//! Bind the two folds to the frozen output before considering a physical store.
use super::*;
use application::grouped::{self, score};

verus! {

pub open spec fn output(
    e: weighted::Environment,
    row: grouped::Row,
    g: score::Graph,
    oi: int,
) -> Output
    recommends
        0 <= oi < e.op.math.outputs@.len(),
{
    let o = e.op.math.outputs@[oi];
    Output {
        slot: oi,
        cell: Cell { buf: o.target, index: row.output },
        mass: g.mass,
        numerator: g.numerator,
        root: o.body,
    }
}

pub open spec fn bound(
    e: weighted::Environment,
    row: grouped::Row,
    b: score::Inputs,
    g: score::Graph,
    oi: int,
) -> bool {
    let n = row.heads * row.time * row.width;
    let m = row.groups * row.time * row.width;
    &&& row.legal()
    &&& e == score::environment(&e.op, &e.input, row)
    &&& semantics::input_valid(&e.op, &e.input)
    &&& score::input(e, b.q, n)
    &&& score::input(e, b.k, m)
    &&& score::input(e, b.v, m)
    &&& 0 <= oi < e.op.math.outputs@.len()
    &&& {
        let o = e.op.math.outputs@[oi];
        let target = o.target as int;
        &&& g.shape(e.nodes, row, b, o.body)
        &&& semantics::buffer_shape(&e.op, &e.input, target) == seq![n]
        &&& element::supported(expr::buffer_dtype_at(&e.op, target))
        &&& !semantics::protected_location(&e.op, target, e.coords)
    }
}

pub proof fn lemma_output(
    e: weighted::Environment,
    row: grouped::Row,
    b: score::Inputs,
    g: score::Graph,
    oi: int,
)
    requires
        bound(e, row, b, g, oi),
    ensures
        ({
            let out = output(e, row, g, oi);
            let xs = b.samples(e, row);
            let hi = row.time as int;
            &&& out.declared(e)
            &&& out.seeded(e, g.apps.sums, 0, hi)
            &&& g.apps.indexed(e, row.sources(b.v), xs, 0, hi)
            &&& xs.has_active(0, hi)
            &&& expr::out_or_inout_at(&e.op, out.cell.buf as int)
        }),
{
    hide(semantics::input_valid);
    hide(expr::eval_node);
    hide(score::Graph::producer);
    hide(score::input);
    score::lemma_samples(e, row, b, g);
    score::seed(e, g.mass, g.apps.sums.mass.step, row.time);
    score::seed(e, g.numerator, g.apps.sums.numerator.step, row.time);
}

} // verus!
