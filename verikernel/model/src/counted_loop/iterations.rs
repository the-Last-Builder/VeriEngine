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

} // verus!
