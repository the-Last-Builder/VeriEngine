//! Reuse one register throughout. A second predicate has the opposite
//! meaning, so a misbound selector changes a nonzero fetched result.
use super::*;

verus! {

spec fn regs() -> Registers {
    let f = RegF32 { id: 0 };
    Registers { src: f, exponential: f, weight: f, mask: Pred { id: 0 } }
}

spec fn program(pred: Pred, bits: u32) -> Seq<FlatPtxLine> {
    let f = RegF32 { id: 0 };
    seq![
        FlatPtxLine::Inst { inst: KernelInst::Ex2ApproxF32 { dst_f: f, src_f: f, ftz: true } },
        FlatPtxLine::Inst {
            inst: KernelInst::SelpF32 { dst_f: f, a_f32: F32Operand::Bits { bits }, b_f: f, pred },
        },
    ]
}

spec fn state(a: int, masked: bool) -> ThreadState {
    ThreadState {
        scalar_ordinal: 7,
        f: seq![Some(a)],
        p: seq![Some(masked), Some(!masked)],
        ..spec_initial_state_for_counts(2, 0, 0, 0, 1, Map::empty())
    }
}

spec fn bracket() -> RationalRange {
    RationalRange {
        lo: SpecRat { num: 14142135, den: 10000000 },
        hi: SpecRat { num: 14142136, den: 10000000 },
    }
}

proof fn half()
    ensures
        ex2_approx_ftz_f32(TargetArch::Sm120, 0x3f000000).allows(0x3fb504f3),
        bracket().covers(ex2::ideal(flushed(0x3f000000))),
        ({
            let range = ex2_bounds(TargetArch::Sm120, 0x3f000000, bracket());
            &&& 1414213real / 1000000real <= rat_real(range.lo)
            &&& rat_real(range.hi) <= 1414215real / 1000000real
        }),
{
    ex2::lemma_halves();
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    assert({
        let x = flushed(0x3f000000);
        let b = bracket();
        let range = ex2_bounds(TargetArch::Sm120, 0x3f000000, b);
        &&& rat_wf(x) && rat_real(x) == 1real / 2real
        &&& rat_wf(b.lo) && rat_wf(b.hi)
        &&& rat_real(b.lo) == 14142135real / 10000000real
        &&& rat_real(b.hi) == 14142136real / 10000000real
        &&& 1414213real / 1000000real <= rat_real(range.lo)
        &&& rat_real(range.hi) <= 1414215real / 1000000real
    }) by (compute);
    let x = flushed(0x3f000000);
    ex2::halves_bracket(x, SpecRat { num: -1, den: 2 });
    ex2::lemma_ideal(x);
    limits::lemma_endpoints(ex2::ideal(x), rat_real(bracket().lo));
    limits::lemma_endpoints(ex2::ideal(x), rat_real(bracket().hi));
}

// The bracket, not a particular successful request, excludes zero on the
// active path. On the other path the raw value still satisfies that bracket.
proof fn fetched(base: ThreadContext, masked: bool) {
    hide(spec_step);
    hide(ex2_approx_ftz_f32);
    let ctx = ThreadContext { target_arch: TargetArch::Sm120, ..base };
    let lines = program(Pred { id: 0 }, 0);
    let s = state(0x3f000000, masked);
    half();
    assert(exists|y: int| ex2_approx_ftz_f32(ctx.target_arch, 0x3f000000).allows(y));
    lemma_bracket(lines, ctx, s, regs(), 0x3f000000, masked, bracket());
    let mid = spec_next_state(lines, ctx, s);
    let out = spec_next_state(lines, ctx, mid);
    let raw = mid.f[0]->Some_0;
    assert(mid.scalar_ordinal == 8 && out.scalar_ordinal == 8 && out.pc == 2);
    assert(1414213real / 1000000real <= Storage::F32.decode(raw) <= 1414215real / 1000000real);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.decode(0) == 0real) by (compute);
    assert(raw != 0);
    assert(out.f[0] == Some(0int) <==> masked);
    assert(!regs().ready(lines, s, 0x3f000000, !masked));
}

// The requested adjacent word is disallowed. FTZ takes the negative
// subnormal to zero, so the exponential is exactly +1, not +0.
proof fn flushed_input(base: ThreadContext) {
    hide(spec_step);
    hide(ex2_approx_ftz_f32);
    let ctx = ThreadContext {
        target_arch: TargetArch::Sm120,
        scalar_choices: |_: nat| 0x3f800001int,
        ..base
    };
    let s = state(0x80000001, true);
    let lines = program(Pred { id: 0 }, 0);
    sfu_enclosures();
    assert(exists|y: int| ex2_approx_ftz_f32(ctx.target_arch, 0x80000001).allows(y));
    lemma_execute(lines, ctx, s, regs(), 0x80000001, true);
    reveal(vstd::arithmetic::power::pow);
    assert(flushed(0x80000001).num == 0) by (compute);
    let mid = spec_next_state(lines, ctx, s);
    assert(mid.f[0] == Some(0x3f800000int));
    assert(spec_next_state(lines, ctx, mid).f[0] == Some(0int));

    // Switching only the fetched selector to the initialized false bit
    // preserves +1 instead. A -0 immediate cannot certify an exact +0.
    let other = Pred { id: 1 };
    let wrong = program(other, 0);
    assert(!regs().ready(wrong, s, 0x80000001, true));
    lemma_execute(wrong, ctx, s, Registers { mask: other, ..regs() }, 0x80000001, false);
    let t = spec_next_state(wrong, ctx, s);
    assert(spec_next_state(wrong, ctx, t).f[0] == Some(0x3f800000int));
    assert(!regs().ready(program(Pred { id: 0 }, 0x80000000), s, 0x80000001, true));
}

// At -127 both +0 and the smallest normal are permitted. Request the
// opposite member at the next ordinal: even an active zero must be copied
// from the first commit, not resolved again by the selector.
proof fn underflow(base: ThreadContext, flush: bool) {
    hide(spec_step);
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_to_rat);
    reveal(dy_int_to_rat);
    reveal(rat_le);
    reveal(rat_abs);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    assert({
        let t = Storage::F32;
        let x = flushed(0xc2fe0000);
        let p = spec_hw_profile(TargetArch::Sm120);
        let z = dy_int_to_rat(1, -127);
        &&& t.finite(0xc2fe0000) && t.sign_bit() == 0x80000000
        &&& x.num / (x.den as int) == -127 && x.num % (x.den as int) == 0
        &&& spec_hw_ex2_ftz_axiom(p, x, z, binary_value(t, 0))
        &&& spec_hw_ex2_ftz_axiom(p, x, z, binary_value(t, 0x00800000))
    }) by (compute);
    vstd::set_lib::lemma_int_range(0x00800000, 0x7f800000);
    broadcast use ScalarResult::lemma_from_codes;

    let ctx = ThreadContext {
        target_arch: TargetArch::Sm120,
        scalar_choices: |i: nat|
            if (i == 7) == flush {
                0int
            } else {
                0x00800000int
            },
        ..base
    };
    let lines = program(Pred { id: 0 }, 0);
    let s = state(0xc2fe0000, false);
    let result = ex2_approx_ftz_f32(ctx.target_arch, 0xc2fe0000);
    let request = (ctx.scalar_choices)(7);
    assert(result.allows(0) && result.allows(0x00800000));
    assert(exists|y: int| result.allows(y));
    op::lemma_resolve_scalar(result, request);
    lemma_execute(lines, ctx, s, regs(), 0xc2fe0000, false);
    let mid = spec_next_state(lines, ctx, s);
    let out = spec_next_state(lines, ctx, mid);
    assert(mid.f[0] == Some(request) && out.f[0] == Some(request));
    assert(out.scalar_ordinal == 8 && out.f[0] != Some((ctx.scalar_choices)(8)));
}

proof fn missing_selector(base: ThreadContext) {
    hide(spec_exec_inst);
    hide(ex2_approx_ftz_f32);
    let ctx = ThreadContext { target_arch: TargetArch::Sm120, ..base };
    let lines = program(Pred { id: 0 }, 0);
    let s = ThreadState { p: seq![None, Some(false)], ..state(0x3f000000, true) };
    assert(!regs().ready(lines, s, 0x3f000000, true));
    half();
    assert(exists|y: int| ex2_approx_ftz_f32(ctx.target_arch, 0x3f000000).allows(y));
    lemma_exponent(lines, ctx, s, regs(), 0x3f000000);
    let mid = spec_next_state(lines, ctx, s);
    assert(mid.scalar_ordinal == 8);
    lemma_select(lines, ctx, mid, regs(), mid.f[0]->Some_0);
    assert(spec_step(lines, ctx, mid) == StepOutcome::Faulted(
        mid,
        StepFault::UninitializedRegister { bank: RegisterBank::Pred, id: 0 },
    ));
}

// Even though the selector is true, neither +infinity nor 128 can reach it.
proof fn masked_fault(base: ThreadContext, a: int)
    requires
        a == 0x7f800000 || a == 0x43000000,
{
    hide(spec_exec_inst);
    hide(ex2_approx_ftz_f32);
    let ctx = ThreadContext { target_arch: TargetArch::Sm120, ..base };
    let lines = program(Pred { id: 0 }, 0);
    let s = state(a, true);
    assert(regs().ready(lines, s, a, true));
    sfu_enclosures();
    assert(ex2_approx_ftz_f32(ctx.target_arch, a) is Unsupported);
    lemma_exponent(lines, ctx, s, regs(), a);
    assert(spec_step(lines, ctx, s) == StepOutcome::Faulted(s, StepFault::UnsupportedScalar));
    assert(!regs().committed(lines, ctx, s, a, true));
}

} // verus!
