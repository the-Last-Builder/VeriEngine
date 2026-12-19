//! Reconstruct the fold in trace order. Only a proved prefix can supply
//! the two running totals for the next fetch.
use super::*;

verus! {

proof fn value_range(r: Run, e: weighted::Environment, v: indexed::Row, d: int, k: nat, word: int)
    requires
        r.bound(e),
        input::declared(e, v),
        0 <= v.base + d < v.length,
        r.fetched(e, k, word, input::cell(v, d)),
        word == v.bits(e, d) * 65536,
    ensures
        Storage::F32.finite(word),
        abs(Storage::F32.decode(word)) <= 1real,
{
    hide(input_valid);
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_step_mem_event);
    assert(effects::f32_cell(&e.op, &e.input, v.buffer, seq![v.base + d]));
    input::range(e, v, d);
    lemma_widen_value(v.bits(e, d));
}

// Restricting a prefix cannot change the operands of the next step. Keep
// the selected-state projection out of the quantifier over earlier rows.
proof fn prior(r: Run, rows: Seq<execution::Row>, end: int, i: int)
    requires
        0 <= i <= end <= rows.len(),
    ensures
        at(execution::steps(r.lines, r.ctx, r.init, rows.subrange(0, end)), i) == at(
            execution::steps(r.lines, r.ctx, r.init, rows),
            i,
        ),
{
    hide(execution::Row::selected);
    hide(spec_trace_state_after);
    if i > 0 {
        assert(rows.subrange(0, end)[i - 1] == rows[i - 1]);
    }
}

proof fn commit(r: Run, rows: Seq<execution::Row>, i: int)
    requires
        0 <= i < rows.len(),
        execution::prefix::inputs(r.lines, r.ctx, r.init, rows),
    ensures
        ({
            let row = rows[i];
            let xs = execution::steps(r.lines, r.ctx, r.init, rows);
            row.committed(r.lines, r.ctx, r.before(row.step_index), at(xs, i))
        }),
{
    hide(execution::prefix::inputs);
    hide(execution::steps);
    hide(execution::Row::ready);
    hide(execution::Row::in_range);
    hide(execution::Row::converted);
    hide(execution::Row::committed);
    hide(at);
    hide(spec_trace_state_after);
    let row = rows[i];
    let xs = execution::steps(r.lines, r.ctx, r.init, rows);
    execution::prefix::lemma_ready(r.lines, r.ctx, r.init, rows);
    execution::lemma_execute(r.lines, r.ctx, r.before(row.step_index), row, at(xs, i));
}

proof fn extend(r: Run, rows: Seq<execution::Row>, j: int)
    requires
        0 <= j < rows.len() <= 384,
        execution::prefix::inputs(r.lines, r.ctx, r.init, rows.subrange(0, j)),
        ({
            let u = rows[j];
            let xs = execution::steps(r.lines, r.ctx, r.init, rows);
            let t = Storage::F32;
            &&& j > 0 ==> rows[j - 1].step_index + 2 <= u.step_index
            &&& u.ready(r.lines, r.before(u.step_index), at(xs, j))
            &&& u.half is None && u.wide == u.weight
            &&& t.finite(u.value) && abs(t.decode(u.value)) <= 1real
            &&& t.finite(u.weight) && 0real <= t.decode(u.weight) <= 129real / 128real
        }),
    ensures
        execution::prefix::inputs(r.lines, r.ctx, r.init, rows.subrange(0, j + 1)),
        ({
            let u = rows[j];
            let xs = execution::steps(r.lines, r.ctx, r.init, rows);
            u.committed(r.lines, r.ctx, r.before(u.step_index), at(xs, j))
        }),
{
    hide(spec_trace_state_after);
    hide(execution::steps);
    hide(at);
    hide(execution::Row::ready);
    hide(execution::Row::committed);
    hide(Storage::finite);
    hide(Storage::decode);
    let past = rows.subrange(0, j);
    let next = rows.subrange(0, j + 1);
    let after = execution::steps(r.lines, r.ctx, r.init, next);
    let t = Storage::F32;
    prior(r, rows, j + 1, j);
    assert forall|i: int| 0 <= i < next.len() implies {
        let u = #[trigger] next[i];
        &&& i > 0 ==> next[i - 1].step_index + 2 <= u.step_index
        &&& u.ready(r.lines, r.before(u.step_index), at(after, i))
        &&& u.half is None && u.wide == u.weight
        &&& t.finite(u.value) && abs(t.decode(u.value)) <= 1real
        &&& t.finite(u.weight) && 0real <= t.decode(u.weight) <= 129real / 128real
    } by {
        if i < j {
            assert(next[i] == past[i]);
            prior(r, rows, j, i);
            prior(r, rows, j + 1, i);
        }
    }
    commit(r, next, j);
}

proof fn build(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
    x: Shift,
    v: indexed::Row,
    end: int,
)
    requires
        r.bound(e),
        row.legal(),
        row.time <= 384,
        v == (indexed::Row {
            buffer: b.v,
            length: (row.groups * row.time * row.width) as u64,
            base: 0,
        }),
        input::declared(e, v),
        s.wired(r, e, row, b),
        s.ready(r, e, row, b, x),
        f.wired(r, e, row, b, s),
        0 <= end <= row.time,
        forall|j: int|
            0 <= j < row.time ==> {
                let site = #[trigger] f.sites[j];
                &&& adjacent(r, site)
                &&& trace::path(r, site.at)
            },
    ensures
        execution::prefix::inputs(r.lines, r.ctx, r.init, f.rows(r).subrange(0, end)),
        end > 0 ==> {
            let prev = f.rows(r)[end - 1];
            prev.committed(r.lines, r.ctx, r.before(prev.step_index), at(f.steps(r), end - 1))
        },
    decreases end,
{
    hide(Run::bound);
    hide(Run::fetched);
    hide(input::declared);
    hide(Schedule::wired);
    hide(Schedule::ready);
    hide(Fold::carries);
    hide(Site::consumes);
    hide(Definition::zero);
    hide(Definition::word);
    hide(adjacent);
    hide(trace::path);
    hide(spec_trace_state_after);
    hide(execution::steps);
    hide(execution::Row::ready);
    hide(execution::Row::committed);
    hide(execution::prefix::inputs);
    hide(at);
    let rows = f.rows(r);
    if end == 0 {
        assert(execution::prefix::inputs(r.lines, r.ctx, r.init, rows.subrange(0, end))) by {
            reveal(execution::prefix::inputs);
        }
    } else {
        let j = end - 1;
        build(r, e, row, b, s, f, x, v, j);
        lemma_fetch(r, e, row, b, s, f, x, j);
        grouped::lemma_domains(row, j, 0);
        let d = row.position(j);
        assert(0 <= d < v.length);
        value_range(r, e, v, d, f.loads[j], rows[j].value);
        extend(r, rows, j);
    }
}

/// Neither a current update result nor the success of the final pair is
/// assumed. The sites need only be reachable up to their FMA entries.
pub proof fn lemma_ready(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    f: Fold,
)
    requires
        r.bound(e),
        row.legal(),
        row.width == 128,
        row.time <= 384,
        input::declared(
            e,
            indexed::Row {
                buffer: b.v,
                length: (row.groups * row.time * row.width) as u64,
                base: 0,
            },
        ),
        s.wired(r, e, row, b),
        f.wired(r, e, row, b, s),
        forall|j: int|
            0 <= j < row.time ==> {
                let site = #[trigger] f.sites[j];
                &&& adjacent(r, site)
                &&& trace::path(r, site.at)
            },
    ensures
        execution::prefix::inputs(r.lines, r.ctx, r.init, f.rows(r)),
        execution::ready(r.lines, r.ctx, r.init, f.rows(r)),
{
    hide(Run::bound);
    hide(input::declared);
    hide(Schedule::wired);
    hide(Schedule::ready);
    hide(Schedule::observed);
    hide(maximum::Pass::observed);
    hide(Fold::carries);
    hide(Site::consumes);
    hide(Definition::zero);
    hide(Definition::word);
    hide(adjacent);
    hide(trace::path);
    hide(execution::prefix::inputs);
    hide(execution::ready);
    hide(execution::Row::committed);
    let (x, _) = weights::lemma_row(r, e, row, b, s);
    let v = indexed::Row {
        buffer: b.v,
        length: (row.groups * row.time * row.width) as u64,
        base: 0,
    };
    build(r, e, row, b, s, f, x, v, row.time as int);
    let rows = f.rows(r);
    assert(rows.subrange(0, row.time as int) =~= rows);
    execution::prefix::lemma_ready(r.lines, r.ctx, r.init, rows);
}

} // verus!
