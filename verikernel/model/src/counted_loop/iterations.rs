//! Index a counted loop by dynamic steps. The body length includes any nested
//! control flow; it need not equal the distance between the static PCs.
use super::*;

verus! {

pub open spec fn entered(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    x: int,
    bound: int,
    n: nat,
    j: nat,
    entry: ThreadState,
) -> bool {
    let iv = x + j * c.step;
    &&& next_prefix(lines, ctx, s, j * (n + 5) + 3, entry)
    &&& entry.pc == c.header + 3
    &&& loop_registers(c, entry, iv, bound)
    &&& iv < bound
    &&& entry.p[c.cond_pred.id as int] == Some(true)
}

/// Only the body is supplied, and only once its actual entry has been reached.
/// In particular there is no obligation when the initial comparison fails.
pub open spec fn fixed_body_progress(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    x: int,
    bound: int,
    n: nat,
) -> bool {
    forall|j: nat, entry: ThreadState|
        j < trips(x, bound, c.step as int) && #[trigger] entered(
            lines,
            ctx,
            c,
            s,
            x,
            bound,
            n,
            j,
            entry,
        ) ==> exists|latch: ThreadState| #[trigger] body_run(lines, ctx, c, entry, n, latch)
}

/// The states here are projections of the same prefix starting at the header.
pub open spec fn iteration(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    x: int,
    bound: int,
    n: nat,
    j: nat,
) -> bool {
    let k = j * (n + 5);
    let iv = x + j * c.step;
    let head = spec_trace_state_after(lines, ctx, s, k);
    let entry = spec_trace_state_after(lines, ctx, s, k + 3);
    let latch = spec_trace_state_after(lines, ctx, s, k + 3 + n);
    &&& next_prefix(lines, ctx, s, k, head)
    &&& head.pc == c.header
    &&& loop_registers(c, head, iv, bound)
    &&& next_prefix(lines, ctx, head, 3, entry)
    &&& entered(lines, ctx, c, s, x, bound, n, j, entry)
    &&& body_run(lines, ctx, c, entry, n, latch)
    &&& next_prefix(lines, ctx, s, k + 3 + n, latch)
    &&& loop_registers(c, latch, iv, bound)
}

// Consume one local body witness, then take the actual increment and back edge.
proof fn lemma_lap(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    x: int,
    bound: int,
    n: nat,
    j: nat,
    head: ThreadState,
) -> (next: ThreadState)
    requires
        spec_labels_unique(lines),
        loop_layout(lines, c),
        c.step > 0,
        fixed_body_progress(lines, ctx, c, s, x, bound, n),
        j < trips(x, bound, c.step as int),
        next_prefix(lines, ctx, s, j * (n + 5), head),
        head.pc == c.header,
        loop_registers(c, head, x + j * c.step, bound),
        x + j * c.step < bound,
        x + j * c.step + c.step <= u32::MAX,
    ensures
        iteration(lines, ctx, c, s, x, bound, n, j),
        next_prefix(lines, ctx, s, j * (n + 5) + n + 5, next),
        next.pc == c.header,
        loop_registers(c, next, x + j * c.step + c.step, bound),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(silent_step);
    hide(loop_layout);
    let k = j * (n + 5);
    let iv = x + j * c.step;
    lemma_loop_header(lines, ctx, c, head, iv, bound);
    let entry = spec_with_pc(spec_set_p(head, c.cond_pred.id, true), c.header + 3);
    lemma_join_prefixes(lines, ctx, c, s, k, head, 3, entry);
    assert(entered(lines, ctx, c, s, x, bound, n, j, entry));
    let latch = choose|t: ThreadState| body_run(lines, ctx, c, entry, n, t);
    assert(entry.pc <= lines.len()) by {
        reveal(loop_layout);
    }
    lemma_prefix_properties(lines, ctx, c, entry, n, latch);
    lemma_join_prefixes(lines, ctx, c, s, k + 3, entry, n, latch);
    prefix::lemma_prefix_state(lines, ctx, s, k, head);
    prefix::lemma_prefix_state(lines, ctx, s, k + 3, entry);
    prefix::lemma_prefix_state(lines, ctx, s, k + 3 + n, latch);
    lemma_loop_latch(lines, ctx, c, latch, iv, bound);
    assert(c.iv.id != c.limit.id);
    assert(0 <= iv);
    assert(spec_wrap32(iv + c.step) == iv + c.step);
    let next = spec_with_pc(spec_set_r(latch, c.iv.id, iv + c.step), c.header);
    lemma_join_prefixes(lines, ctx, c, s, k + 3 + n, latch, 2, next);
    next
}

// Count down the remaining mathematical trips while extending the physical
// prefix forward. No successful state is assumed beyond the initial header.
proof fn lemma_headers(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    x: int,
    bound: int,
    n: nat,
    count: nat,
) -> (head: ThreadState)
    requires
        spec_labels_unique(lines),
        loop_layout(lines, c),
        s.pc == c.header,
        loop_registers(c, s, x, bound),
        c.step > 0,
        final_iv(x, bound, c.step as int) <= u32::MAX,
        fixed_body_progress(lines, ctx, c, s, x, bound, n),
        count <= trips(x, bound, c.step as int),
    ensures
        next_prefix(lines, ctx, s, count * (n + 5), head),
        head.pc == c.header,
        loop_registers(c, head, x + count * c.step, bound),
        count + trips(x + count * c.step, bound, c.step as int) == trips(x, bound, c.step as int),
        final_iv(x + count * c.step, bound, c.step as int) == final_iv(x, bound, c.step as int),
        forall|j: nat| j < count ==> #[trigger] iteration(lines, ctx, c, s, x, bound, n, j),
    decreases count,
{
    hide(spec_step);
    hide(loop_layout);
    hide(fixed_body_progress);
    hide(iteration);
    if count == 0 {
        s
    } else {
        let j = (count - 1) as nat;
        let head = lemma_headers(lines, ctx, c, s, x, bound, n, j);
        let iv = x + j * c.step;
        assert(iv < bound);
        lemma_trip_progress(iv, bound, c.step as int);
        let next = lemma_lap(lines, ctx, c, s, x, bound, n, j, head);
        lemma_mul_is_distributive_add_other_way(c.step as int, j as int, 1);
        lemma_mul_is_distributive_add_other_way(n as int + 5, j as int, 1);
        assert forall|i: nat| i < count implies #[trigger] iteration(
            lines,
            ctx,
            c,
            s,
            x,
            bound,
            n,
            i,
        ) by {
            if i != j {
                assert(i < j);
            }
        }
        next
    }
}

/// Execute the fixed-length iterations and the final failed test, including
/// the exit label. No step at the resulting PC is required.
pub proof fn lemma_iterations(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    s: ThreadState,
    x: int,
    bound: int,
    n: nat,
) -> (end: ThreadState)
    requires
        spec_labels_unique(lines),
        loop_layout(lines, c),
        s.pc == c.header,
        loop_registers(c, s, x, bound),
        c.step > 0,
        final_iv(x, bound, c.step as int) <= u32::MAX,
        x < bound ==> fixed_body_progress(lines, ctx, c, s, x, bound, n),
    ensures
        ({
            let count = trips(x, bound, c.step as int);
            let total = 4 + count * (n + 5);
            let y = final_iv(x, bound, c.step as int);
            &&& next_prefix(lines, ctx, s, total, end)
            &&& spec_trace_state_after(lines, ctx, s, total) == end
            &&& end.pc == c.latch + 3
            &&& loop_registers(c, end, y, bound)
            &&& end.p[c.cond_pred.id as int] == Some(false)
            &&& bound <= y
            &&& forall|j: nat| j < count ==> #[trigger] iteration(lines, ctx, c, s, x, bound, n, j)
        }),
{
    hide(spec_step);
    hide(silent_step);
    hide(loop_layout);
    hide(iteration);
    let count = trips(x, bound, c.step as int);
    let k = count * (n + 5);
    let head = lemma_headers(lines, ctx, c, s, x, bound, n, count);
    let y = final_iv(x, bound, c.step as int);
    lemma_mul_is_commutative(count as int, c.step as int);
    if x < bound {
        lemma_trip_progress(x, bound, c.step as int);
    }
    lemma_loop_header(lines, ctx, c, head, y, bound);
    let end = spec_with_pc(spec_set_p(head, c.cond_pred.id, false), c.latch + 3);
    lemma_join_prefixes(lines, ctx, c, s, k, head, 4, end);
    prefix::lemma_prefix_state(lines, ctx, s, k + 4, end);
    end
}

// Split the body at a dynamic offset, not a static instruction distance.
proof fn lemma_body_cut(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    entry: ThreadState,
    n: nat,
    latch: ThreadState,
    offset: nat,
)
    requires
        spec_state_well_formed(entry),
        entry.pc <= lines.len(),
        next_prefix(lines, ctx, entry, n, latch),
        body_steps(lines, ctx, c, entry, n) == n,
        offset <= n,
    ensures
        ({
            let mid = spec_trace_state_after(lines, ctx, entry, offset);
            &&& spec_state_well_formed(mid)
            &&& next_prefix(lines, ctx, entry, offset, mid)
            &&& next_prefix(lines, ctx, mid, (n - offset) as nat, latch)
            &&& offset < n ==> c.header + 3 <= mid.pc < c.latch
        }),
    decreases n,
{
    hide(spec_step);
    if n > 0 {
        let t = spec_next_state(lines, ctx, entry);
        let rest = (n - 1) as nat;
        lemma_step_result_well_formed(lines, ctx, entry);
        lemma_prefix_properties(lines, ctx, c, t, rest, latch);
        if offset > 0 {
            lemma_body_cut(lines, ctx, c, t, rest, latch, (offset - 1) as nat);
        }
    }
}

/// Select a state from a loop embedded at `base` in a larger execution.
/// Both the entry and the selected state are reached on that execution, so
/// either can serve as the starting point for another prefix proof.
pub proof fn lemma_body_state(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    c: CountedLoop,
    init: ThreadState,
    base: nat,
    s: ThreadState,
    x: int,
    bound: int,
    n: nat,
    j: nat,
    offset: nat,
) -> (mid: ThreadState)
    requires
        next_prefix(lines, ctx, init, base, s),
        spec_labels_unique(lines),
        loop_layout(lines, c),
        s.pc == c.header,
        loop_registers(c, s, x, bound),
        c.step > 0,
        final_iv(x, bound, c.step as int) <= u32::MAX,
        fixed_body_progress(lines, ctx, c, s, x, bound, n),
        j < trips(x, bound, c.step as int),
        offset <= n,
    ensures
        iteration(lines, ctx, c, s, x, bound, n, j),
        ({
            let k = j * (n + 5) + 3;
            let entry = spec_trace_state_after(lines, ctx, s, k);
            let latch = spec_trace_state_after(lines, ctx, s, k + n);
            &&& next_prefix(lines, ctx, init, base + k, entry)
            &&& entry == spec_trace_state_after(lines, ctx, init, base + k)
            &&& next_prefix(lines, ctx, entry, offset, mid)
            &&& mid == spec_trace_state_after(lines, ctx, entry, offset)
            &&& mid == spec_trace_state_after(lines, ctx, s, k + offset)
            &&& next_prefix(lines, ctx, init, base + k + offset, mid)
            &&& mid == spec_trace_state_after(lines, ctx, init, base + k + offset)
            &&& next_prefix(lines, ctx, mid, (n - offset) as nat, latch)
            &&& spec_state_well_formed(mid)
            &&& offset < n ==> c.header + 3 <= mid.pc < c.latch && spec_is_next(lines, ctx, mid)
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(fixed_body_progress);
    lemma_iterations(lines, ctx, c, s, x, bound, n);
    assert(iteration(lines, ctx, c, s, x, bound, n, j));
    let k = j * (n + 5) + 3;
    let entry = spec_trace_state_after(lines, ctx, s, k);
    let latch = spec_trace_state_after(lines, ctx, s, k + n);
    lemma_body_cut(lines, ctx, c, entry, n, latch, offset);
    let mid = spec_trace_state_after(lines, ctx, entry, offset);
    lemma_join_prefixes(lines, ctx, c, s, k, entry, offset, mid);
    prefix::lemma_prefix_state(lines, ctx, s, k + offset, mid);
    lemma_join_prefixes(lines, ctx, c, init, base, s, k, entry);
    lemma_join_prefixes(lines, ctx, c, init, base + k, entry, offset, mid);
    prefix::lemma_prefix_state(lines, ctx, init, base + k, entry);
    prefix::lemma_prefix_state(lines, ctx, init, base + k + offset, mid);
    mid
}

} // verus!
