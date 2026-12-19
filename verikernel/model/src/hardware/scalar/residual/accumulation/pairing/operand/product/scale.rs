//! A fetched RN multiply of the final accumulator. The scale theorem is
//! applied only after all 128 feature products are accounted for.
use super::*;

pub mod rows;

verus! {

// The original raw score scale and the typed mathematical source have the
// same physical effect. Neither a register nor a neighboring word matches.
proof fn scale_words(dot: Definition, out: Definition) {
    let word = 0x3db504f3u32;
    let line = |rhs_f32: F32Operand|
        FlatPtxLine::Inst {
            inst: KernelInst::MulRnF32 { dst_f: out.reg, lhs_f: dot.reg, rhs_f32 },
        };
    let raw = line(F32Operand::Bits { bits: word });
    let rounded = line(F32Operand::Rounded { value: Constant::InvSqrt { n: 128 }, bits: word });
    assert(scales(raw, out.reg, dot.reg, word) && scales(rounded, out.reg, dot.reg, word));
    assert(raw != rounded);
    assert(!scales(raw, out.reg, dot.reg, 0x3db504f4));
    assert(!scales(line(F32Operand::Reg { reg: dot.reg }), out.reg, dot.reg, word));
}

pub open spec fn linked(r: Run, dot: Definition, out: Definition) -> bool {
    let s = r.before(out.at);
    &&& s.pc < r.lines.len()
    &&& scales(r.lines[s.pc as int], out.reg, dot.reg, 0x3db504f3)
    &&& trace::clear(r, dot.at, out.at, dot.reg)
    &&& trace::path(r, out.at + 1)
}

proof fn issue(r: Run, dot: Definition, out: Definition)
    requires
        linked(r, dot, out),
    ensures
        dot.reaches(r, out.at),
        out.written(r),
        mul_rn_f32(r.ctx.target_arch, dot.word(r), 0x3db504f3).allows(out.word(r)),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(mul_rn_f32);
    let s = r.before(out.at);
    assert(spec_step(r.lines, r.ctx, s) == StepOutcome::Next(r.before(out.at + 1)));
    op::lemma_scalar_step(r.lines, r.ctx, s, r.lines[s.pc as int]->Inst_inst, out.reg, out.at);
    reveal(op::spec_scalar_result);
    lemma_carry(r, dot, out.at);
}

pub proof fn lemma_scale(
    r: Run,
    e: weighted::Environment,
    left: indexed::Row,
    right: indexed::Row,
    sweep: Sweep,
    out: Definition,
)
    requires
        r.bound(e),
        sweep.wired(r, e, left, right, 128),
        linked(r, sweep.acc(128), out),
    ensures
        sweep.observed(r, e, left, right, 128),
        sweep.acc(128).reaches(r, out.at),
        out.written(r),
        mul_rn_f32(r.ctx.target_arch, sweep.history(r, 128).last(), 0x3db504f3).allows(out.word(r)),
        dot::scale::scaled(indexed::factors(e, left, right).prefix(0, 128).x, out.word(r)),
{
    hide(Run::bound);
    hide(Sweep::wired);
    hide(Sweep::issued);
    hide(dot::Operands::history);
    hide(dot::Operands::bounded);
    hide(dot::accurate);
    hide(dot::scale::scaled);
    hide(linked);
    hide(mul_rn_f32);
    hide(Definition::word);
    hide(Definition::reaches);
    lemma_prefix(r, e, left, right, sweep, 128);
    issue(r, sweep.acc(128), out);
    let y = dot::scale::lemma_scale(
        r.ctx.target_arch,
        words(e, left, right),
        indexed::factors(e, left, right),
        0,
        sweep.history(r, 128),
    );
    assert(out.word(r) == y);
}

} // verus!
