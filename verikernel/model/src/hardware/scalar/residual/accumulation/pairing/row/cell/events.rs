//! Account for every physical access by dynamic step, not by an address list.
//! Multiple uses can share a load and need not follow its issue order.
use super::*;
use crate::ideal::inputs;
use operand::product::{self, scale::rows};

verus! {

pub open spec fn term(p: rows::Pass, j: int, d: int, i: nat) -> bool {
    let t = p.sweeps[j].terms[d];
    t.left.at == i || t.right.at == i
}

pub open spec fn operand_step(s: Schedule, f: Fold, j: int, i: nat) -> bool {
    f.loads[j] == i || exists|d: int|
        #![trigger term(s.first, j, d, i)]
        #![trigger term(s.second, j, d, i)]
        0 <= d < 128 && (term(s.first, j, d, i) || term(s.second, j, d, i))
}

/// Only fetched opcodes and the step identities of the scheduled operands.
pub open spec fn accounted(r: Run, s: Schedule, f: Fold, k: nat, time: i64) -> bool {
    forall|i: nat|
        i < k ==> {
            let pc = (#[trigger] r.before(i)).pc;
            pc < r.lines.len() && spec_fetched_access(r.lines[pc as int]) is Some ==> exists|j: int|

                0 <= j < time && #[trigger] operand_step(s, f, j, i)
        }
}

proof fn score_source(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    p: rows::Pass,
    j: int,
    d: int,
    i: nat,
) -> (c: operand::Cell)
    requires
        p.wired(r, e, row, b),
        0 <= j < row.time,
        0 <= d < 128,
        term(p, j, d, i),
    ensures
        live::original(r, e, i, c),
{
    hide(live::original);
    hide(trace::path);
    hide(trace::clear);
    hide(product::Term::linked);
    hide(product::Definition::zero);
    hide(input::declared);
    hide(Run::before);
    let sweep = p.sweeps[j];
    assert(sweep.wired(r, e, b.query(row), b.key(row, j), 128));
    let t = sweep.terms[d];
    if t.left.at == i {
        input::cell(b.query(row), d)
    } else {
        input::cell(b.key(row, j), d)
    }
}

proof fn source(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    k: nat,
    i: nat,
) -> (c: operand::Cell)
    requires
        s.wired(r, e, row, b),
        f.wired(r, e, row, b, s),
        accounted(r, s, f, k, row.time),
        i < k,
        r.before(i).pc < r.lines.len(),
        spec_fetched_access(r.lines[r.before(i).pc as int]) is Some,
    ensures
        live::original(r, e, i, c),
{
    hide(Run::before);
    hide(spec_fetched_access);
    hide(rows::Pass::wired);
    hide(product::Definition::zero);
    hide(Fold::carries);
    hide(live::load);
    hide(live::original);
    hide(trace::clear);
    let j = choose|j: int| 0 <= j < row.time && #[trigger] operand_step(s, f, j, i);
    if f.loads[j] == i {
        let c = operand::Cell { buf: b.v, index: row.position(j) };
        assert(f.sites[j].consumes(r, e, i, c, s.visits[j]));
        c
    } else {
        let d = choose|d: int|
            #![trigger term(s.first, j, d, i)]
            #![trigger term(s.second, j, d, i)]
            0 <= d < 128 && (term(s.first, j, d, i) || term(s.second, j, d, i));
        let p = if term(s.first, j, d, i) {
            s.first
        } else {
            s.second
        };
        score_source(r, e, row, b, p, j, d, i)
    }
}

proof fn permission(r: Run, e: weighted::Environment, ev: MemoryEvent, c: operand::Cell)
    requires
        live::original(r, e, ev.step_index, c),
        r.event(ev.step_index) == Some(ev),
        inputs::read_only(r.lines[r.before(ev.step_index).pc as int]),
        spec_mem_event_fields(r.lines, r.ctx, r.before(ev.step_index), ev.step_index, ev),
    ensures
        !ev.is_write,
        ownership::permitted_at(&e.op, &e.input, r.ctx, ev, c.buf, seq![c.index]),
{
    hide(Run::before);
    hide(Run::event);
    hide(spec_step);
    hide(ownership::event_at);
    hide(crate::machine::constant_valid);
    assert(!ev.is_write);
}

// The reciprocal and multiply cannot account for an intervening event.
proof fn suffix(r: Run, k: nat, tail: Tail, p: Pair, address: int)
    requires
        tail.fetch(r.lines, r.before(k), address),
        tail.committed(r, k, p, address),
    ensures
        spec_fetched_access(r.lines[r.before(k).pc as int]) is None,
        spec_fetched_access(r.lines[r.before(k + 1).pc as int]) is None,
        ({
            let events = spec_collect_trace_events(r.lines, r.ctx, r.init, k + 3);
            &&& events.len() > 0
            &&& events.last().step_index == k + 2 && events.last().is_write
            &&& r.event(k + 2) == Some(events.last())
        }),
{
    hide(Run::before);
    hide(Run::event);
    hide(spec_step);
    hide(spec_collect_trace_events);
    hide(trace::path);
    hide(element::load);
    assert(r.before(k + 1).pc == r.before(k).pc + 1);
}

pub proof fn lemma_events(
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
        spec_trace_ends(r.lines, r.ctx, r.init, k + 3, StepOutcome::Terminated(r.before(k + 3))),
        store::read_only(r, k),
        accounted(r, s, f, k, row.time),
    ensures
        ({
            let events = spec_collect_trace_events(r.lines, r.ctx, r.init, k + 3);
            let out = graph::output(e, row, g, oi);
            &&& ownership::accesses_allowed(&e.op, &e.input, r.ctx, events)
            &&& events.len() > 0 && events.last().is_write
            &&& ownership::permitted_at(
                &e.op,
                &e.input,
                r.ctx,
                events.last(),
                out.cell.buf,
                e.coords,
            )
            &&& forall|i: int| 0 <= i < events.len() - 1 ==> !(#[trigger] events[i]).is_write
        }),
{
    hide(Run::bound);
    hide(Schedule::wired);
    hide(Fold::wired);
    hide(Tail::reaches);
    hide(Tail::fetch);
    hide(Tail::committed);
    hide(graph::bound);
    hide(input::declared);
    hide(policy::absolute);
    hide(execution::ready);
    hide(semantics::output_value_ok);
    hide(weighted::denotes);
    hide(spec_trace_ends);
    hide(spec_trace_state_after);
    hide(spec_collect_trace_events);
    hide(spec_step_mem_event);
    hide(spec_mem_event_fields);
    hide(spec_fetched_access);
    hide(inputs::read_only);
    hide(accounted);
    hide(live::original);
    hide(ownership::permitted_at);
    let out = graph::output(e, row, g, oi);
    let events = spec_collect_trace_events(r.lines, r.ctx, r.init, k + 3);
    lemma_cell(r, e, row, b, g, oi, s, f, k, tail);
    suffix(r, k, tail, at(f.steps(r), row.time as int), out.address(r, e));
    lemma_trace_ends_events_adequate_unique(
        r.lines,
        r.ctx,
        r.init,
        k + 3,
        StepOutcome::Terminated(r.before(k + 3)),
    );
    lemma_trace_events_provenance(r.lines, r.ctx, r.init, k + 3, events);
    assert forall|i: int| 0 <= i < events.len() implies {
        let ev = #[trigger] events[i];
        &&& i < events.len() - 1 ==> !ev.is_write
        &&& exists|buf: u32, pos: Seq<int>|
            ownership::permitted_at(&e.op, &e.input, r.ctx, ev, buf, pos)
    } by {
        let ev = events[i];
        if i == events.len() - 1 {
            assert(ev == events.last());
        } else {
            let step = ev.step_index;
            assert(step < events[events.len() - 1].step_index);
            assert(r.event(step) == Some(ev));
            lemma_step_mem_event_iff_access(r.lines, r.ctx, r.before(step), step);
            assert(step < k);
            let c = source(r, e, row, b, s, f, k, step);
            permission(r, e, ev, c);
        }
    }
}

} // verus!
