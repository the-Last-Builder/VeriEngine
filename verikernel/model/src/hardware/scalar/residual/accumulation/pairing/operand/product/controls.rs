//! Miswired operands cannot be excused by equal inputs or equal FMA results.
use super::*;

verus! {

// This includes a repeated load proposed for the next feature and a load
// from the other row proposed for this feature, even when every bit agrees.
proof fn wrong_cell(
    r: Run,
    e: weighted::Environment,
    src: Definition,
    consumer: nat,
    row: indexed::Row,
    other: indexed::Row,
    d: int,
)
    requires
        r.bound(e),
        live::original(r, e, src.at, input::cell(row, d)),
        other.buffer != row.buffer,
    ensures
        !src.load(r, e, input::cell(row, d + 1), consumer),
        !src.load(r, e, input::cell(other, d), consumer),
{
    hide(Run::bound);
    hide(live::original);
    if src.load(r, e, input::cell(row, d + 1), consumer) {
        input::lemma_distinct(r, e, input::cell(row, d), input::cell(row, d + 1), src.at, src.at);
    }
    if src.load(r, e, input::cell(other, d), consumer) {
        input::lemma_distinct(r, e, input::cell(row, d), input::cell(other, d), src.at, src.at);
    }
}

proof fn swapped_or_skipped(r: Run, t: Term, prior: Definition, stale: Definition)
    requires
        t.linked(r, prior),
        t.left.reg != t.right.reg,
        stale.at < prior.at,
        trace::destination(r.lines[r.before(prior.at).pc as int]) == Some(prior.reg),
    ensures
        !(Term { left: t.right, right: t.left, ..t }).linked(r, prior),
        !t.linked(r, stale),
{
    hide(spec_trace_state_after);
    if stale.reg == prior.reg && t.linked(r, stale) {
        assert(trace::destination(r.lines[r.before(prior.at).pc as int]) != Some(stale.reg));
    }
}

// A same-value move also kills a source. The destination of the consumer
// itself is deliberately outside the interval.
proof fn clobber(
    r: Run,
    e: weighted::Environment,
    t: Term,
    prior: Definition,
    c: Cell,
    j: nat,
    bits: u32,
)
    requires
        prior.at < j < t.result.at,
        t.left.at < j,
        r.lines[r.before(j).pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f: prior.reg, src_f32: F32Operand::Bits { bits } },
        }) || r.lines[r.before(j).pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::MovF32 { dst_f: t.left.reg, src_f32: F32Operand::Bits { bits } },
        }),
    ensures
        !(t.linked(r, prior) && t.left.load(r, e, c, t.result.at)),
{
    hide(spec_trace_state_after);
    hide(live::original);
    let dst = trace::destination(r.lines[r.before(j).pc as int]);
    assert(dst == Some(prior.reg) || dst == Some(t.left.reg));
}

} // verus!
