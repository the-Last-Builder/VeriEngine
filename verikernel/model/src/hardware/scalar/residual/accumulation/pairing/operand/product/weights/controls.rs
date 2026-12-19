//! Reject redirected or overwritten definitions even when the bits tie.
use super::*;

verus! {

proof fn wrong_score(
    r: Run,
    score: Definition,
    last: Definition,
    row: grouped::Row,
    j: int,
    scale: int,
    v: Visit,
    other: RegF32,
)
    requires
        other != score.reg,
        r.lines[r.before(v.at).pc as int] matches FlatPtxLine::Inst {
            inst: KernelInst::SelpF32 { b_f, .. },
        } && b_f == other,
    ensures
        !v.linked(r, score, last, row, j, scale),
{
    hide(trace::path);
    hide(trace::clear);
    hide(comparison);
    hide(spec_trace_state_after);
}

proof fn stale_maximum(
    r: Run,
    score: Definition,
    last: Definition,
    row: grouped::Row,
    j: int,
    scale: int,
    v: Visit,
    k: nat,
)
    requires
        last.at < k < v.at,
        trace::destination(r.lines[r.before(k).pc as int]) == Some(last.reg),
    ensures
        !v.linked(r, score, last, row, j, scale),
{
    hide(trace::path);
    hide(trace::destination);
    hide(comparison);
    hide(argument::Wiring::block);
    hide(spec_trace_state_after);
}

// Even when the comparison bit is unchanged, a different tile end is not i.
proof fn wrong_comparison(
    r: Run,
    score: Definition,
    last: Definition,
    row: grouped::Row,
    j: int,
    scale: int,
    v: Visit,
    tile_end: int,
)
    requires
        tile_end != row.i(),
        comparison(r, v.wiring.compare, v.wiring.regs.mask, j, tile_end),
    ensures
        !v.linked(r, score, last, row, j, scale),
{
    hide(trace::path);
    hide(trace::clear);
    hide(argument::Wiring::block);
    hide(spec_trace_state_after);
}

proof fn missing_or_reused(
    r: Run,
    e: weighted::Environment,
    row: grouped::Row,
    b: Inputs,
    s: Schedule,
    i: int,
    j: int,
)
    requires
        s.visits.len() < row.time || (0 <= i < j < row.time && s.visits[i].at >= s.visits[j].at),
    ensures
        !s.wired(r, e, row, b),
{
    hide(rows::Pass::wired);
    hide(rows::Pass::before);
    hide(maximum::Pass::initialized);
    hide(maximum::Update::linked);
    hide(Visit::linked);
    hide(comparison);
}

} // verus!
