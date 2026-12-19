//! Lift live definitions at every update to the same final quotient.
//! Only the second-pass products need typed scale and base-change factors:
//! the actual common shift may be any well-formed number.
use super::*;
use crate::ideal::inputs;
use operand::product::{self, weights::contribution::ideal as selected};
use update::totals;

verus! {

/// A condition on fetched instruction operands, not on the ideal state.
pub open spec fn annotated(r: Run, s: Schedule, time: i64, k: nat) -> bool {
    &&& store::read_only(r, k)
    &&& forall|j: int| 0 <= j < time ==> #[trigger] selected::annotated(r, s, j)
}

// Last-definition order, including the add between consecutive FMAs, places
// each consumer before the first division. No bound on the gaps is needed.
proof fn before(r: Run, f: Fold, tail: Tail, k: nat, j: int)
    requires
        0 <= j < f.sites.len(),
        execution::ready(r.lines, r.ctx, r.init, f.rows(r)),
        tail.reaches(r, f.rows(r).last(), k),
    ensures
        f.sites[j].at < k,
    decreases f.sites.len() - j,
{
    hide(spec_trace_state_after);
    hide(execution::Row::ready);
    hide(execution::Row::in_range);
    hide(execution::Row::converted);
    hide(execution::steps);
    hide(Tail::follows);
    let rows = f.rows(r);
    assert(rows[j].step_index == f.sites[j].at);
    if j + 1 < rows.len() {
        before(r, f, tail, k, j + 1);
        assert(rows[j + 1].step_index == f.sites[j + 1].at);
    } else {
        assert(rows[j] == rows.last());
    }
}

proof fn samples(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    k: nat,
    tail: Tail,
)
    requires
        r.bound(e),
        row.legal(),
        row.width == 128,
        s.wired(r, e, row, b),
        f.wired(r, e, row, b, s),
        execution::ready(r.lines, r.ctx, r.init, f.rows(r)),
        tail.reaches(r, f.rows(r).last(), k),
        inputs::prefix(r.lines, r.ctx, r.init, k),
        annotated(r, s, row.time, k),
    ensures
        selected::center(r, s).wf(),
        forall|j: int|
            0 <= j < row.time ==> #[trigger] totals::sample(
                r,
                f,
                b.samples(e, row),
                selected::center(r, s),
                j,
            ),
{
    hide(Run::bound);
    hide(Schedule::wired);
    hide(Fold::carries);
    hide(Site::consumes);
    hide(product::Definition::zero);
    hide(Tail::reaches);
    hide(execution::ready);
    hide(inputs::read_only);
    hide(store::read_only);
    hide(spec_trace_state_after);
    hide(spec_is_next);
    hide(product::ideal::read);
    hide(selected::annotated);
    hide(selected::center);
    hide(Inputs::samples);
    let h = selected::center(r, s);
    assert forall|j: int| 0 <= j < row.time implies {
        &&& h.wf()
        &&& #[trigger] totals::sample(r, f, b.samples(e, row), h, j)
    } by {
        before(r, f, tail, k, j);
        assert(inputs::prefix(r.lines, r.ctx, r.init, f.sites[j].at));
        selected::lemma_sample(r, e, row, b, s, f, j);
    }
    assert(totals::sample(r, f, b.samples(e, row), h, 0));
}

pub proof fn lemma_exact(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    g: Graph,
    oi: int,
    s: Schedule,
    f: Fold,
    k: nat,
    tail: Tail,
)
    requires
        issued(r, e, row, b, g, oi, s, f, k, tail),
        annotated(r, s, row.time, k),
    ensures
        store::agrees(r, e, graph::output(e, row, g, oi), k),
{
    hide(Run::bound);
    hide(Schedule::wired);
    hide(Fold::wired);
    hide(Tail::fetch);
    hide(Tail::reaches);
    hide(Tail::follows);
    hide(Tail::committed);
    hide(execution::ready);
    hide(policy::absolute);
    hide(graph::bound);
    hide(Output::declared);
    hide(Output::seeded);
    hide(input::declared);
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(expr::eval_expr);
    hide(weighted::denotes);
    hide(Inputs::samples);
    hide(Samples::fold);
    hide(totals::sample);
    hide(product::ideal::read);
    hide(selected::center);
    hide(inputs::prefix);
    hide(store::read_only);
    hide(store::agrees);
    hide(ownership::permitted_at);
    hide(semantics::output_value_ok);
    let n = row.time as int;
    let out = graph::output(e, row, g, oi);
    let x = b.samples(e, row).fold(0, n, Cut::point(0real));
    lemma_cell(r, e, row, b, g, oi, s, f, k, tail);
    graph::lemma_output(e, row, b, g, oi);
    assert(row.legal()) by {
        reveal(graph::bound);
    }
    assert(trace::path(r, k + 3)) by {
        reveal(Tail::committed);
    }
    store::lemma_prefix(r, k);
    samples(r, e, row, b, s, f, k, tail);
    totals::lemma_totals(r, e, row, b, s, f, k, tail, selected::center(r, s));
    store::lemma_store(r, e, out, k, tail, at(f.steps(r), n), x.numerator.div(x.mass));
}

} // verus!
