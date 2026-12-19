//! Range safety for uncast rows, using only the history already executed.
use super::*;

verus! {

pub open spec fn inputs(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    start: ThreadState,
    rows: Seq<Row>,
) -> bool {
    let xs = steps(lines, ctx, start, rows);
    let t = Storage::F32;
    &&& rows.len() <= 384
    &&& forall|i: int|
        0 <= i < rows.len() ==> {
            let row = #[trigger] rows[i];
            let s = spec_trace_state_after(lines, ctx, start, row.step_index);
            &&& i > 0 ==> rows[i - 1].step_index + 2 <= row.step_index
            &&& row.ready(lines, s, at(xs, i))
            &&& row.half is None && row.wide == row.weight
            &&& t.finite(row.value) && abs(t.decode(row.value)) <= 1real
            &&& t.finite(row.weight) && 0real <= t.decode(row.weight) <= 129real / 128real
        }
}

// Only the prefix before this row is supplied to the precision theorem.
proof fn next_range(arch: TargetArch, xs: Seq<Step>, i: int, row: Row)
    requires
        0 <= i < xs.len(),
        precision::bounded(xs),
        forall|j: int| 0 <= j < i ==> #[trigger] xs[j].allowed(arch, at(xs, j)),
        xs[i].weight == row.weight,
        xs[i].value == row.value,
        row.wide == row.weight,
        Storage::F32.finite(row.value),
        Storage::F32.decode(row.weight) >= 0real,
    ensures
        row.in_range(at(xs, i)),
{
    hide(fma_rn_f32);
    hide(add_rn_f32);
    let past = xs.subrange(0, i);
    assert forall|j: int| 0 <= j < past.len() implies #[trigger] past[j].allowed(
        arch,
        at(past, j),
    ) by {
        assert(at(past, j) == at(xs, j));
        assert(xs[j].allowed(arch, at(xs, j)));
    }
    assert(precision::bounded(past));
    precision::lemma_prefix_bound(arch, past, i);
    assert(at(past, i) == at(xs, i));
    let t = Storage::F32;
    let w = t.decode(row.weight);
    let v = t.decode(row.value);
    assert(-w <= w * v <= w) by (nonlinear_arith)
        requires
            w >= 0real,
            -1real <= v <= 1real,
    ;
    reveal(vstd::arithmetic::power::pow);
    assert(512real < two(128) - two(103)) by (compute);
}

proof fn progress(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    start: ThreadState,
    rows: Seq<Row>,
    end: int,
)
    requires
        inputs(lines, ctx, start, rows),
        precision::bounded(steps(lines, ctx, start, rows)),
        0 <= end <= rows.len(),
    ensures
        ({
            let xs = steps(lines, ctx, start, rows);
            &&& forall|j: int| 0 <= j < end ==> #[trigger] rows[j].in_range(at(xs, j))
            &&& forall|j: int| 0 <= j < end ==> #[trigger] xs[j].allowed(ctx.target_arch, at(xs, j))
        }),
    decreases end,
{
    // Keep row indexing from recursively instantiating the input condition
    // on every predecessor while lifting the two quantified invariants.
    hide(inputs);
    hide(steps);
    hide(precision::bounded);
    hide(at);
    hide(Step::allowed);
    hide(Row::in_range);
    hide(spec_step);
    if end > 0 {
        let i = end - 1;
        progress(lines, ctx, start, rows, i);
        let xs = steps(lines, ctx, start, rows);
        let row = rows[i];
        let s = spec_trace_state_after(lines, ctx, start, row.step_index);
        assert(xs[i] == row.selected(lines, ctx, s)) by {
            reveal(steps);
        }
        assert(i < xs.len()) by {
            reveal(steps);
        }
        assert(row.ready(lines, s, at(xs, i)) && row.converted(ctx.target_arch) && row.wide
            == row.weight && Storage::F32.finite(row.value)) by {
            reveal(inputs);
        }
        next_range(ctx.target_arch, xs, i, row);
        lemma_execute(lines, ctx, s, row, at(xs, i));
        assert(xs[i].allowed(ctx.target_arch, at(xs, i)));
    }
}

/// No premise about rounded words or the success of either instruction.
pub proof fn lemma_ready(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    start: ThreadState,
    rows: Seq<Row>,
)
    requires
        inputs(lines, ctx, start, rows),
    ensures
        ready(lines, ctx, start, rows),
        admissible(ctx.target_arch, steps(lines, ctx, start, rows)),
        precision::bounded(steps(lines, ctx, start, rows)),
{
    hide(spec_step);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    let xs = steps(lines, ctx, start, rows);
    assert forall|i: int| 0 <= i < xs.len() implies {
        let s = #[trigger] xs[i];
        &&& s.half is None
        &&& Storage::F32.decode(s.weight) <= 129real / 128real
        &&& abs(Storage::F32.decode(s.value)) <= 1real
    } by {
        let row = rows[i];
        let s = spec_trace_state_after(lines, ctx, start, row.step_index);
        assert(xs[i] == row.selected(lines, ctx, s));
    }
    progress(lines, ctx, start, rows, rows.len() as int);
}

} // verus!
