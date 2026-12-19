//! Structural failures matter even if the affected words happen to tie.
use super::*;

verus! {

proof fn missing_or_misordered(r: Run, x: shift::Shift, pass: Pass, scores: Seq<Definition>, i: int)
    requires
        pass.updates.len() < x.scores.len() || scores.len() != x.scores.len() || {
            &&& 0 <= i < x.scores.len()
            &&& pass.updates.len() == x.scores.len() && scores.len() == x.scores.len()
            &&& {
                let u = pass.updates[i];
                ||| scores[i].at >= u.selected.at
                ||| pass.acc(i).at >= u.selected.at
                ||| u.selected.at >= u.result.at
                ||| u.compare >= u.selected.at
            }
        },
    ensures
        !pass.wired(r, x, scores),
{
    hide(trace::path);
    hide(spec_trace_state_after);
    if pass.wired(r, x, scores) {
        assert(pass.updates[i].linked(r, pass.acc(i), scores[i], x.active[i]));
    }
}

proof fn wrong_index(r: Run, x: shift::Shift, pass: Pass, scores: Seq<Definition>, i: int, j: int)
    requires
        pass.wired(r, x, scores),
        0 <= i < scores.len(),
        0 <= j < scores.len(),
        scores[i].reg != scores[j].reg,
    ensures
        !pass.updates[i].linked(r, pass.acc(i), scores[j], x.active[i]),
{
    hide(trace::path);
    hide(predicate::aligned);
    hide(spec_trace_state_after);
}

proof fn inverted_or_altered(r: Run, u: Update, prior: Definition, score: Definition, active: bool)
    requires
        u.linked(r, prior, score, active),
        prior.reg != score.reg,
    ensures
        !u.linked(r, prior, score, !active),
        r.lines[r.before(u.selected.at).pc as int] != (FlatPtxLine::Inst {
            inst: u.select(score, prior),
        }),
{
    hide(trace::path);
    hide(spec_trace_state_after);
    hide(spec_cmp);
}

// A previous iteration's scaled dot cannot be substituted even when the
// register is reused and the two scores have identical bits.
proof fn stale_score(
    r: Run,
    u: Update,
    prior: Definition,
    score: Definition,
    stale: Definition,
    active: bool,
)
    requires
        u.linked(r, prior, score, active),
        stale.at < score.at,
        trace::destination(r.lines[r.before(score.at).pc as int]) == Some(score.reg),
    ensures
        !u.linked(r, prior, stale, active),
{
    hide(trace::path);
    hide(predicate::aligned);
    hide(spec_trace_state_after);
    if u.linked(r, prior, stale, active) {
        assert(trace::destination(r.lines[r.before(score.at).pc as int]) != Some(stale.reg));
    }
}

// Even a move of the very same bits breaks the chain to the max or later use.
proof fn overwritten(
    r: Run,
    u: Update,
    prior: Definition,
    score: Definition,
    active: bool,
    j: nat,
    consumer: nat,
    bits: u32,
)
    requires
        prior.at < j < consumer,
        r.lines[r.before(j).pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f: prior.reg, src_f32: F32Operand::Bits { bits } },
        }),
    ensures
        !trace::clear(r, prior.at, consumer, prior.reg),
        j < u.result.at ==> !u.linked(r, prior, score, active),
{
    hide(trace::path);
    hide(predicate::aligned);
    hide(spec_trace_state_after);
    assert(trace::destination(r.lines[r.before(j).pc as int]) == Some(prior.reg));
}

} // verus!
