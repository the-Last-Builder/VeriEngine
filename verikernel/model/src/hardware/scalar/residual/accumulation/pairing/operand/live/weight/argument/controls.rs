//! The two predicate definitions compute the same bit. Redirecting the
//! second to the first predicate is still a clobber, even at a tie.
use super::*;
use crate::counted_loop;

verus! {

spec fn wiring() -> Wiring {
    let f = RegF32 { id: 0 };
    Wiring {
        compare: 0,
        maximum: RegF32 { id: 1 },
        score: f,
        present: f,
        delta: f,
        regs: select::Registers { src: f, exponential: f, weight: f, mask: Pred { id: 0 } },
    }
}

spec fn scores(arch: TargetArch) -> shift::Shift {
    shift::Shift {
        arch,
        scores: seq![0int, 0xc1800000int, 0x7f7fffffint],
        active: seq![true, true, false],
        sentinel: 0xc1800000,
        scale: 0x3fb8aa3b,
    }
}

proof fn row(arch: TargetArch)
    ensures
        scores(arch).ready(32real),
        scores(arch).maximum() == 0,
        Storage::F32.decode(0) == 0real,
{
    hide(max_f32);
    let x = scores(arch);
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0) && t.decode(0) == 0real
        &&& t.finite(0xc1800000) && t.decode(0xc1800000) == -16real
        &&& t.finite(0x7f7fffff)
        &&& t.finite(0x3fb8aa3b) && 0real < t.decode(0x3fb8aa3b)
        &&& t.castable(32real) && t.castable(64real * t.decode(0x3fb8aa3b))
    }) by (compute);
    assert(x.active[0]);
    assert(x.ready(32real));
    let k = x.lemma_prefix(3);
    assert(Storage::F32.decode(x.scores[0]) <= Storage::F32.decode(x.maximum()));
}

spec fn compare(p: Pred) -> FlatPtxLine {
    FlatPtxLine::Inst {
        inst: KernelInst::SetpU32 {
            dst_p: p,
            op: crate::launch::CmpOp::Gt,
            lhs_r: Reg32 { id: 0 },
            rhs_u32: U32Operand::Reg { reg: Reg32 { id: 1 } },
        },
    }
}

spec fn multiply(rhs_f32: F32Operand) -> FlatPtxLine {
    let w = wiring();
    FlatPtxLine::Inst { inst: KernelInst::MulRnF32 { dst_f: w.regs.src, lhs_f: w.delta, rhs_f32 } }
}

spec fn block() -> Seq<FlatPtxLine> {
    let w = wiring();
    seq![
        FlatPtxLine::Inst { inst: w.choose_score() },
        FlatPtxLine::Inst { inst: w.subtract() },
        multiply(F32Operand::Bits { bits: 0x3fb8aa3b }),
        FlatPtxLine::Inst { inst: w.regs.exp() },
        FlatPtxLine::Inst { inst: w.regs.select() },
    ]
}

spec fn run(ctx: ThreadContext, i: int, clobber: bool, code: Seq<FlatPtxLine>) -> Run {
    let p = wiring().regs.mask;
    let other = if clobber {
        p
    } else {
        Pred { id: 1 }
    };
    Run {
        ctx,
        params: seq![],
        lines: seq![compare(p), compare(other)] + code,
        init: ThreadState {
            scalar_ordinal: 7,
            r: seq![Some(i), Some(1int)],
            f: seq![Some(scores(ctx.target_arch).scores[i]), Some(0int)],
            ..spec_initial_state_for_counts(2, 0, 2, 0, 2, Map::empty())
        },
    }
}

proof fn setup(ctx: ThreadContext, i: int, clobber: bool, code: Seq<FlatPtxLine>)
    requires
        0 <= i < 3,
    ensures
        ({
            let r = run(ctx, i, clobber, code);
            let p = wiring().regs.mask;
            let active = scores(ctx.target_arch).active[i];
            &&& r.before(2).pc == 2
            &&& r.before(2).scalar_ordinal == 7
            &&& r.before(2).f == r.init.f
            &&& spec_current_p(r.before(2), p) == Ok(!active)
            &&& predicate::aligned(r, 0, 2, p, active) == !clobber
            &&& !predicate::aligned(r, 0, 2, p, !active)
        }),
{
    let r = run(ctx, i, clobber, code);
    assert(r.before(0) == r.init);
    assert(counted_loop::next_prefix(r.lines, ctx, r.init, 0, r.init));
    prefix::lemma_extend_prefix(
        r.lines,
        ctx,
        r.init,
        0,
        r.init,
        spec_next_state(r.lines, ctx, r.init),
    );
    let s = r.before(1);
    assert(s.pc == 1);
    prefix::lemma_extend_prefix(r.lines, ctx, r.init, 1, s, spec_next_state(r.lines, ctx, s));
    assert(predicate::writes(r.lines[s.pc as int], wiring().regs.mask) == clobber);
}

// Both selects and all three scalar instructions overwrite the same register.
// At the masked slot Ex2 must still commit +1 before the last select writes +0.
proof fn in_place(ctx: ThreadContext, i: int)
    requires
        0 <= i < 3,
{
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    hide(envelope::RationalRange::contains);
    let x = scores(ctx.target_arch);
    let w = wiring();
    let r = run(ctx, i, false, block());
    row(ctx.target_arch);
    setup(ctx, i, false, block());
    let k = lemma_execute(r, 2, w, x, 32real, i);
    assert(spec_current_f(r.before(5), w.score) == Ok(x.argument(i)));
    assert(r.before(7).scalar_ordinal == 10);
    if i == 0 || i == 2 {
        assert(spec_current_f(r.before(3), w.score) == Ok(0int));
        assert(spec_current_f(r.before(6), w.score) == Ok(0x3f800000int));
        if i == 0 {
            assert(spec_current_f(r.before(7), w.score) == Ok(0x3f800000int));
        } else {
            assert(spec_current_f(r.before(7), w.score) == Ok(0int));
        }
    }
}

// The physical shift theorem permits other positive scales, including
// exactly one. Only a separate provenance proof can cancel a logarithm.
proof fn physical_scales(ctx: ThreadContext) {
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(ex2_approx_ftz_f32);
    hide(envelope::RationalRange::contains);
    let w = wiring();
    let x = scores(ctx.target_arch);
    row(ctx.target_arch);
    let unit = shift::Shift { scale: 0x3f800000, ..x };
    reveal(vstd::arithmetic::power::pow);
    assert({
        let d = Storage::F32;
        &&& d.finite(0x3f800000) && d.decode(0x3f800000) == 1real
        &&& d.castable(64real) && d.decode(0xc1800000) == -16real
    }) by (compute);
    let raw = block().update(2, multiply(F32Operand::Bits { bits: 0x3f800000 }));
    setup(ctx, 0, false, raw);
    let r = run(ctx, 0, false, raw);
    assert(unit.ready(32real));
    let k = unit.lemma_prefix(3);
    assert(Storage::F32.decode(unit.scores[0]) <= Storage::F32.decode(unit.maximum()));
    assert(unit.maximum() == 0);
    assert(w.fetched(r, 2, unit, 0));
    lemma_execute(r, 2, w, unit, 32real, 0);
    assert(spec_current_f(r.before(7), w.score) == Ok(0x3f800000int));
    let annotated = block().update(
        2,
        multiply(F32Operand::Rounded { value: Constant::InvLog { n: 2 }, bits: 0x3fb8aa3b }),
    );
    setup(ctx, 0, false, annotated);
    let a = run(ctx, 0, false, annotated);
    assert(w.fetched(a, 2, x, 0));
    assert(!w.fetched(a, 2, unit, 0));
    assert(!scales(multiply(F32Operand::Reg { reg: w.maximum }), w.regs.src, w.delta, 0x3fb8aa3b));
}

proof fn reject(ctx: ThreadContext) {
    hide(spec_trace_state_after);
    let w = wiring();
    let x = scores(ctx.target_arch);
    row(ctx.target_arch);
    setup(ctx, 1, false, block());
    let r = run(ctx, 1, false, block());
    assert(w.fetched(r, 2, x, 1));
    let inverted = shift::Shift { active: seq![true, false, false], ..x };
    assert(!w.fetched(r, 2, inverted, 1));
    setup(ctx, 1, true, block());
    let stale = run(ctx, 1, true, block());
    assert(spec_current_p(stale.before(2), w.regs.mask) == Ok(false));
    assert(!w.fetched(stale, 2, x, 1));
    let swapped = block().update(
        1,
        FlatPtxLine::Inst {
            inst: KernelInst::SubRnF32 { dst_f: w.delta, lhs_f: w.maximum, rhs_f: w.present },
        },
    );
    setup(ctx, 1, false, swapped);
    assert(!w.fetched(run(ctx, 1, false, swapped), 2, x, 1));
    let wrong = block().update(2, multiply(F32Operand::Bits { bits: 0x3fb8aa3a }));
    setup(ctx, 1, false, wrong);
    assert(!w.fetched(run(ctx, 1, false, wrong), 2, x, 1));
    let reversed = block().update(
        0,
        FlatPtxLine::Inst {
            inst: KernelInst::SelpF32 {
                dst_f: w.present,
                a_f32: F32Operand::Reg { reg: w.score },
                b_f: w.maximum,
                pred: w.regs.mask,
            },
        },
    );
    setup(ctx, 1, false, reversed);
    assert(!w.fetched(run(ctx, 1, false, reversed), 2, x, 1));
    let lost = Wiring { present: w.maximum, ..w };
    let clobbered = block().update(0, FlatPtxLine::Inst { inst: lost.choose_score() }).update(
        1,
        FlatPtxLine::Inst { inst: lost.subtract() },
    );
    setup(ctx, 1, false, clobbered);
    assert(!lost.fetched(run(ctx, 1, false, clobbered), 2, x, 1));
}

} // verus!
