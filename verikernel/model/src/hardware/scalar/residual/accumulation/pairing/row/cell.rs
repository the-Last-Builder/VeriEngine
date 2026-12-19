//! Check one selected output on the real post-store prefix. Later writes,
//! full launch coverage and the arithmetic ideal of the PTX trace are separate.
use super::*;
use crate::{effects, satisfaction};
use live::trace;
use output::{graph, policy};
use verimath_model::opspec::{expr::weighted::application::grouped::score::Graph, semantics};

pub mod events;
pub mod exact;
pub mod store;

verus! {

/// Structural sites, admissible inputs and declared policy for one store.
/// No arithmetic result, event occurrence, or final image is supplied.
pub open spec fn issued(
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
) -> bool {
    &&& r.bound(e)
    &&& graph::bound(e, row, b, g, oi)
    &&& row.width == 128
    &&& row.time <= 384
    &&& input::declared(e, values(row, b))
    &&& s.wired(r, e, row, b)
    &&& f.wired(r, e, row, b, s)
    &&& (forall|j: int|
        0 <= j < row.time ==> {
            let site = #[trigger] f.sites[j];
            &&& fetch::adjacent(r, site)
            &&& trace::path(r, site.at)
        })
    &&& tail.reaches(r, f.rows(r).last(), k)
    &&& ({
        let out = graph::output(e, row, g, oi);
        &&& tail.dtype() == out.dtype(e)
        &&& tail.fetch(r.lines, r.before(k), out.address(r, e))
        &&& policy::absolute(&e.op, out.cell.buf as int) matches Some(t) && Cut::point(
            49real / 1000real,
        ).le(t)
    })
}

pub proof fn lemma_cell(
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
    ensures
        ({
            let out = graph::output(e, row, g, oi);
            let x = satisfaction::unit_observation(&e.op, &e.input, r.lines, r.ctx, r.init, k + 3);
            &&& out.declared(e) && out.slot == oi && out.cell.index == row.output
            &&& execution::ready(r.lines, r.ctx, r.init, f.rows(r))
            &&& tail.committed(r, k, at(f.steps(r), row.time as int), out.address(r, e))
            &&& out.dtype(e).finite(
                element::load(out.dtype(e), r.before(k + 3).mem, out.address(r, e)),
            )
            &&& ({
                let total = b.samples(e, row).fold(0, row.time as int, Cut::point(0real));
                weighted::denotes(
                    expr::eval_expr(&e.op, &e.input, e.coords, Seq::empty(), &out.root),
                    total.numerator.div(total.mass),
                )
            })
            &&& r.event(k + 2) matches Some(ev) && ownership::permitted_at(
                &e.op,
                &e.input,
                r.ctx,
                ev,
                out.cell.buf,
                e.coords,
            )
            &&& semantics::output_value_ok(
                &e.op,
                &e.input,
                &x,
                out.cell.buf as int,
                e.coords,
                &out.root,
            )
        }),
{
    hide(Run::bound);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(ownership::permitted_at);
    hide(effects::f32_cell);
    hide(semantics::output_value_ok);
    hide(semantics::input_valid);
    hide(expr::eval_node);
    hide(graph::bound);
    hide(Schedule::wired);
    hide(Fold::wired);
    hide(Tail::fetch);
    hide(Tail::reaches);
    hide(Tail::committed);
    hide(policy::absolute);
    hide(Cut::abs);
    hide(Samples::fold);
    graph::lemma_output(e, row, b, g, oi);
    let out = graph::output(e, row, g, oi);
    assert(row.legal()) by {
        reveal(graph::bound);
    }
    fetch::prefix::lemma_ready(r, e, row, b, s, f);
    let bid = out.cell.buf as int;
    let t = policy::absolute(&e.op, bid)->Some_0;
    policy::lemma_radius(&e.op, bid, t);
    lemma_store(r, e, row, b, g.apps, s, f, out, k, tail, t);
    let exact = b.samples(e, row).fold(0, row.time as int, Cut::point(0real));
    let y = exact.numerator.div(exact.mass);
    let bits = element::load(out.dtype(e), r.before(k + 3).mem, out.address(r, e));
    let x = satisfaction::unit_observation(&e.op, &e.input, r.lines, r.ctx, r.init, k + 3);
    assert((x.bits)(out.cell.buf, e.coords) == bits);
    policy::lemma_cell(e, out, bits, y, t, &x);
}

} // verus!
