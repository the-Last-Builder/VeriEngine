//! Exact transfer controls and fetched scalar arithmetic on concrete physical traces.
//!
//! Start with `operands`: the F32 bank holds `[1, 1, 2^-24, +0]`. Compare
//! `lemma_half_ulp_steps` (physical states) with `lemma_half_ulp_trace`
//! (ideal values along those states). The later transfer checks isolate aliasing
//! and overwrites. These proofs start with prepared registers, not with a
//! kernel binding; they do not establish whole-program satisfaction.
use super::*;
use crate::operational::scalar::*;
use verikernel_hardware_numerics::scalar::rounding::*;
use verikernel_hardware_numerics::scalar::*;
use verikernel_hardware_numerics::*;
use verikernel_spec_model::number::*;
use verikernel_spec_model::opspec::{TolerancePolicy, ToleranceScale};
use verikernel_spec_model::rounding::*;
use verikernel_spec_model::{CoreDy, TargetArch};

verus! {

/// Both pointer registers name the same initialized word. The FMA destination aliases
/// its first source, and its rounded code at the half-ulp tie is still the code for one.
spec fn operands(bit: bool) -> ThreadState {
    ThreadState {
        pc: 0,
        scalar_ordinal: 0,
        p: seq![Some(bit)],
        h: Seq::empty(),
        r: Seq::empty(),
        rd: seq![Some(4int), Some(4int)],
        f: seq![Some(0x3f800000int), Some(0x3f800000int), Some(0x33800000int), Some(0int)],
        mem: spec_store_u32_le(Map::empty(), 4, 0x3f800000),
    }
}

// addend is a register ID, not an immediate: 2 supplies the half-ulp
// increment, 3 removes it. Both versions overwrite their first operand.
spec fn fma(addend: u32) -> KernelInst {
    KernelInst::FmaRnF32 {
        dst_f: RegF32 { id: 0 },
        a_f: RegF32 { id: 0 },
        b_f: RegF32 { id: 1 },
        c_f: RegF32 { id: addend },
    }
}

spec fn with_result(x: real) -> IdealValues {
    IdealValues { regs: Map::empty().insert(0u32, x), words: Map::empty() }
}

spec fn absolute_budget(e: i64) -> TolerancePolicy {
    TolerancePolicy::Bounded {
        abs_tol: CoreDy { m: 1, e },
        rel_tol: CoreDy { m: 0, e: 0 },
        scale: ToleranceScale::Exact,
    }
}

proof fn lemma_operands()
    ensures
        Storage::F32.finite(0x3f800000),
        Storage::F32.decode(0x3f800000) == 1real,
        Storage::F32.finite(0x33800000),
        Storage::F32.decode(0x33800000) == two(-24),
        Storage::F32.finite(0),
        Storage::F32.decode(0) == 0real,
        two(-24) > 0real,
{
    reveal(vstd::arithmetic::power::pow);
    assert({
        let t = Storage::F32;
        &&& t.finite(0x3f800000) && t.decode(0x3f800000) == 1real
        &&& t.finite(0x33800000) && t.decode(0x33800000) == two(-24)
        &&& t.finite(0) && t.decode(0) == 0real
        &&& two(-24) > 0real
    }) by (compute);
}

/// At x = 1 both the specified and the zero-addend variant can meet the budget with
/// observed value one, but only one transfer implements the exact formula.
proof fn lemma_half_ulp_transfer(bit: bool)
    ensures
        ({
            let s = operands(bit);
            let x = 1real + two(-24);
            let observed = Storage::F32.decode(0x3f800000);
            &&& tolerance_holds(&absolute_budget((-24) as i64), observed, exact(x))
            &&& !tolerance_holds(&absolute_budget((-25) as i64), observed, exact(x))
            &&& ideal_transfer(fma(2), s, empty_ideal()) == Some(with_result(x))
            &&& ideal_transfer(fma(3), s, empty_ideal()) == Some(with_result(observed))
            &&& ideal_transfer(fma(3), s, empty_ideal()) != Some(with_result(x))
            &&& ideal_reg(s, with_result(x), RegF32 { id: 0 }) == Some(x)
            &&& x != observed
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    lemma_operands();
    reveal(vstd::arithmetic::power::pow);
    reveal(verikernel_spec_model::dy_to_rat);
    reveal(verikernel_spec_model::dy_int_to_rat);
    assert(tolerance_holds(&absolute_budget((-24) as i64), 1real, exact(1real + two(-24))))
        by (compute);
    assert(!tolerance_holds(&absolute_budget((-25) as i64), 1real, exact(1real + two(-24))))
        by (compute);
    let s = operands(bit);
    let x = 1real + two(-24);
    assert(ideal_reg(s, empty_ideal(), RegF32 { id: 0 }) == Some(1real));
    assert(ideal_reg(s, empty_ideal(), RegF32 { id: 1 }) == Some(1real));
    assert(ideal_reg(s, empty_ideal(), RegF32 { id: 2 }) == Some(two(-24)));
    assert(ideal_reg(s, empty_ideal(), RegF32 { id: 3 }) == Some(0real));
    assert(1real * 1real == 1real) by (nonlinear_arith);
    assert(ideal_transfer(fma(2), s, empty_ideal()) == Some(with_result(x)));
    assert(ideal_transfer(fma(3), s, empty_ideal()) == Some(with_result(1real)));
    assert(with_result(1real).regs[0] == 1real);
    assert(with_result(1real + two(-24)).regs[0] == 1real + two(-24));
}

/// Both the half-ulp tie and adding zero round to one, regardless of the request.
proof fn lemma_one_results(arch: TargetArch, request: int, c: int)
    requires
        c == 0x33800000 || c == 0,
    ensures
        spec_resolve_scalar(fma_rn_f32(arch, 0x3f800000, 0x3f800000, c), request) == Ok(
            0x3f800000int,
        ),
        spec_resolve_scalar(max_f32(arch, 0x3f800000, 0x3f800000), request) == Ok(0x3f800000int),
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_lt);
    reveal(rat_le);
    assert({
        let t = Storage::F32;
        let one = 0x3f800000int;
        let tie = fma_exact(one, one, 0x33800000);
        let unchanged = fma_exact(one, one, 0);
        &&& t.sign_bit() == 0x80000000
        &&& t.castable(rat_real(tie)) && rn_cell(t, one, tie, false)
        &&& t.castable(rat_real(unchanged)) && rn_cell(t, one, unchanged, false)
        &&& spec_hw_f32_finite(spec_hw_profile(TargetArch::Sm90a), binary_value(t, one))
    }) by (compute);
    let one = 0x3f800000int;
    assert(spec_hw_profile(arch).f32_max_finite == spec_hw_profile(
        TargetArch::Sm90a,
    ).f32_max_finite);
    lemma_operands();
    lemma_fma_exact(one, one, c);
    // The computed rn_cell facts identify one as the nearest-even code:
    // at the midpoint its low bit is 0 and the next code's is 1.
    // Uniqueness connects that candidate to the model's result, rather
    // than assuming a request for that particular code.
    let y = lemma_fma_singleton(arch, one, one, c);
    lemma_rn_cell_unique(y, one, fma_exact(one, one, c), false);
    lemma_resolve_scalar(fma_rn_f32(arch, one, one, c), request);
    let maximum = max_f32(arch, one, one);
    assert(maximum.allows(one));
    lemma_resolve_scalar(maximum, request);
    assert(spec_resolve_scalar(maximum, request) is Ok);
}

spec fn arithmetic_lines(increment: bool) -> Seq<FlatPtxLine> {
    let left = RegF32 { id: 1 };
    let right = RegF32 { id: 0 };
    let fused = fma(
        if increment {
            2
        } else {
            3
        },
    );
    let maximum = KernelInst::MaxF32 { dst_f: left, lhs_f: left, rhs_f: right };
    let store = KernelInst::StGlobalF32 { addr_rd: Reg64 { id: 0 }, val_f: left };
    seq![
        FlatPtxLine::Inst { inst: fused },
        FlatPtxLine::Inst { inst: maximum },
        FlatPtxLine::Inst { inst: store },
        FlatPtxLine::Ret,
    ]
}

proof fn lemma_half_ulp_steps(ctx: ThreadContext, increment: bool)
    ensures
        ({
            let lines = arithmetic_lines(increment);
            let s = operands(true);
            let end = spec_trace_state_after(lines, ctx, s, 3);
            &&& spec_trace_ends(lines, ctx, s, 3, StepOutcome::Terminated(end))
            &&& spec_trace_state_after(lines, ctx, s, 1) == (ThreadState {
                pc: 1,
                scalar_ordinal: 1,
                ..s
            })
            &&& spec_trace_state_after(lines, ctx, s, 2) == (ThreadState {
                pc: 2,
                scalar_ordinal: 2,
                ..s
            })
            &&& end == (ThreadState { pc: 3, scalar_ordinal: 2, ..s })
        }),
{
    hide(fma_rn_f32);
    hide(max_f32);
    hide(spec_resolve_scalar);
    hide(spec_store_u32_le);
    reveal(spec_scalar_result);
    let s = operands(true);
    let lines = arithmetic_lines(increment);
    let fused = lines[0]->Inst_inst;
    let maximum = lines[1]->Inst_inst;
    let left = RegF32 { id: 1 };
    let right = RegF32 { id: 0 };
    let one = 0x3f800000int;
    let c = if increment {
        0x33800000int
    } else {
        0int
    };
    // Equal register contents do not mean no work was done. FMA and Max
    // advance the scalar ordinal once each, then the store advances only
    // the PC. Even the memory image is unchanged because it already held one.
    lemma_one_results(ctx.target_arch, (ctx.scalar_choices)(0), c);
    lemma_one_results(ctx.target_arch, (ctx.scalar_choices)(1), c);
    assert(spec_supported_inst(fused) && spec_supported_inst(maximum) && !transport_lines(lines));
    lemma_scalar_step(lines, ctx, s, fused, right, 0);
    let a = spec_next_state(lines, ctx, s);
    assert(spec_step(lines, ctx, s) == StepOutcome::Next(a));
    assert(a.pc == 1 && a.scalar_ordinal == 1 && a.f[0] == Some(one));
    lemma_scalar_step(lines, ctx, a, maximum, left, 1);
    let b = spec_next_state(lines, ctx, a);
    assert(spec_step(lines, ctx, a) == StepOutcome::Next(b));
    assert(b.pc == 2 && b.scalar_ordinal == 2 && b.f[1] == Some(one));
    let end = spec_next_state(lines, ctx, b);
    assert(spec_step(lines, ctx, b) == StepOutcome::Next(end));
    assert(spec_step(lines, ctx, end) == StepOutcome::Terminated(end));
    assert(a.f =~= s.f);
    assert(b.f =~= s.f);
    assert(end.mem == s.mem) by {
        reveal(spec_store_u32_le);
        assert(spec_store_u32_le(s.mem, 4, one) =~= s.mem);
    }
    reveal_with_fuel(spec_trace_ends, 4);
    reveal_with_fuel(spec_trace_state_after, 4);
    assert(spec_trace_ends(lines, ctx, s, 3, StepOutcome::Terminated(end)));
    assert(spec_trace_state_after(lines, ctx, s, 3) == end);
}

/// Each arithmetic destination aliases one of its own sources. Max sees
/// equal physical words, but in the increment case its right operand carries
/// the exact increment, which must survive even a same-bits store.
proof fn lemma_half_ulp_trace(ctx: ThreadContext, increment: bool) {
    hide(spec_step);
    hide(Storage::finite);
    hide(Storage::decode);
    let lines = arithmetic_lines(increment);
    let s = operands(true);
    let a = spec_trace_state_after(lines, ctx, s, 1);
    let end = spec_trace_state_after(lines, ctx, s, 3);
    let left = RegF32 { id: 1 };
    let right = RegF32 { id: 0 };
    lemma_half_ulp_steps(ctx, increment);
    lemma_trace_successful_prefix(lines, ctx, s, 3, StepOutcome::Terminated(end));
    assert(!spec_is_next(lines, ctx, end)) by {
        reveal(spec_step);
    }
    assert(spec_state_well_formed(s));
    assert(spec_load_u32_le(end.mem, 4) == 0x3f800000);
    lemma_operands();
    lemma_half_ulp_transfer(true);
    let formula = 1real + two(-24);
    let x = if increment {
        formula
    } else {
        1real
    };
    // Follow x from FMA's f[0] through Max's f[1] to the word at byte 4.
    // The zero-addend path propagates 1 along exactly the same route.
    let v = with_result(x);
    let m = IdealValues { regs: v.regs.insert(1, x), ..v };
    let stored = IdealValues { words: m.words.insert(4, x), ..m };
    assert(ideal_after(lines, ctx, s, 0) == Some(empty_ideal()));
    assert(ideal_after(lines, ctx, s, 1) == Some(v));
    assert(ideal_reg(a, v, right) == Some(x));
    assert(ideal_reg(a, v, left) == Some(1real));
    assert(ideal_after(lines, ctx, s, 2) == Some(m));
    assert(ideal_after(lines, ctx, s, 3) == Some(stored));
    // Ret is the endpoint after three Next steps, not a fourth transfer.
    assert(ideal_after(lines, ctx, s, 4) is None);
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(ideal_word(end, stored, 4) == Some(x));
    assert(ideal_word(end, stored, 4) == Some(formula) <==> increment);
    // Hold the reference fixed at 1 + 2^-24, including for the altered
    // instruction. Both physical errors are exactly 2^-24. Tightening only
    // the budget rejects even the version with the correct ideal value.
    let observed = Storage::F32.decode(spec_load_u32_le(end.mem, 4));
    assert(observed != formula);
    assert(tolerance_holds(&absolute_budget((-24) as i64), observed, exact(formula)));
    assert(!tolerance_holds(&absolute_budget((-25) as i64), observed, exact(formula)));
}

proof fn lemma_binary_results()
    ensures
        ({
            let arch = TargetArch::Sm90a;
            &&& add_rn_f32(arch, 0x3f800000, 0x33800000).allows(0x3f800000)
            &&& !add_rn_f32(arch, 0x3f800000, 0x33800000).allows(0x3f800001)
            &&& sub_rn_f32(arch, 0x3f800000, 0x3f800000).allows(0)
            &&& !sub_rn_f32(arch, 0x3f800000, 0x3f800000).allows(0x80000000)
            &&& mul_rn_f32(arch, 0, 0xbf800000).allows(0x80000000)
            &&& !mul_rn_f32(arch, 0, 0xbf800000).allows(0)
        }),
        Storage::F32.finite(0xbf800000),
        Storage::F32.decode(0xbf800000) == -1real,
        Storage::F32.finite(0x80000000),
        Storage::F32.decode(0x80000000) == 0real,
{
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    reveal(rat_mul);
    reveal(rat_add);
    reveal(rat_sub);
    reveal(rat_abs);
    reveal(rat_lt);
    reveal(rat_le);
    assert({
        let t = Storage::F32;
        let p = spec_hw_profile(TargetArch::Sm90a);
        let one = binary_value(t, 0x3f800000);
        let neg = binary_value(t, 0xbf800000);
        let sum = rat_add(one, binary_value(t, 0x33800000));
        let diff = rat_add(one, neg);
        let prod = rat_mul(binary_value(t, 0), neg);
        &&& t.sign_bit() == 0x80000000 && t.finite(0xbf800000) && t.decode(0xbf800000) == -1real
        &&& t.finite(0x80000000) && t.decode(0x80000000) == 0real
        &&& t.castable(rat_real(sum)) && rn_cell(t, 0x3f800000, sum, false)
        &&& !rn_cell(t, 0x3f800001, sum, false)
        &&& spec_hw_f32_round_axiom(one, sum, p.f32_add_rel, p.f32_subnormal_abs)
        &&& t.castable(rat_real(diff)) && rn_cell(t, 0, diff, false) && !rn_cell(
            t,
            0x80000000,
            diff,
            false,
        )
        &&& spec_hw_f32_round_axiom(binary_value(t, 0), diff, p.f32_add_rel, p.f32_subnormal_abs)
        &&& t.castable(rat_real(prod)) && rn_cell(t, 0x80000000, prod, true) && !rn_cell(
            t,
            0,
            prod,
            true,
        )
        &&& spec_hw_f32_round_axiom(
            binary_value(t, 0x80000000),
            prod,
            p.f32_mul_rel,
            p.f32_subnormal_abs,
        )
    }) by (compute);
    lemma_operands();
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use ScalarResult::lemma_from_codes;

}

/// (1 + 2^-24 - 1) * -1. A tie rounds to one, cancellation yields +0 and the
/// product is -0. The ideal prefix retains the increment across both aliased reads.
proof fn lemma_binary_trace(base: ThreadContext) {
    hide(spec_exec_inst);
    hide(spec_scalar_word);
    hide(add_rn_f32);
    hide(sub_rn_f32);
    hide(mul_rn_f32);
    hide(Storage::finite);
    hide(Storage::decode);
    reveal(spec_scalar_result);
    lemma_operands();
    lemma_binary_results();
    // Unlike the arbitrary requests above, this example selects one stream
    // on one target. lemma_binary_results checks that each requested raw
    // code is allowed, including the two different signs of zero.
    let ctx = ThreadContext {
        target_arch: TargetArch::Sm90a,
        scalar_choices: |k: nat|
            if k == 0 {
                0x3f800000int
            } else if k == 1 {
                0int
            } else {
                0x80000000int
            },
        ..base
    };
    let dst = RegF32 { id: 0 };
    let add = KernelInst::AddRnF32 {
        dst_f: dst,
        lhs_f: dst,
        rhs_f32: F32Operand::Bits { bits: 0x33800000 },
    };
    let sub = KernelInst::SubRnF32 { dst_f: dst, lhs_f: dst, rhs_f: RegF32 { id: 1 } };
    let mul = KernelInst::MulRnF32 {
        dst_f: dst,
        lhs_f: dst,
        rhs_f32: F32Operand::Bits { bits: 0xbf800000 },
    };
    let lines = seq![
        FlatPtxLine::Inst { inst: add },
        FlatPtxLine::Inst { inst: sub },
        FlatPtxLine::Inst { inst: mul },
        FlatPtxLine::Ret,
    ];
    assert(spec_supported_inst(add) && spec_supported_inst(sub) && spec_supported_inst(mul));
    assert(!transport_lines(lines));
    let s = operands(true);
    assert(spec_state_well_formed(s));
    lemma_scalar_step(lines, ctx, s, add, dst, 0);
    let a = spec_next_state(lines, ctx, s);
    assert(spec_is_next(lines, ctx, s) && a.f[0] == Some(0x3f800000int) && a.scalar_ordinal == 1);
    lemma_scalar_step(lines, ctx, a, sub, dst, 1);
    let b = spec_next_state(lines, ctx, a);
    assert(spec_is_next(lines, ctx, a) && b.f[0] == Some(0int) && b.scalar_ordinal == 2);
    lemma_scalar_step(lines, ctx, b, mul, dst, 2);
    let end = spec_next_state(lines, ctx, b);
    assert(spec_is_next(lines, ctx, b) && end.f[0] == Some(0x80000000int) && end.scalar_ordinal
        == 3);
    reveal_with_fuel(spec_trace_ends, 4);
    reveal_with_fuel(spec_trace_state_after, 4);
    assert(spec_trace_ends(lines, ctx, s, 3, StepOutcome::Terminated(end)));
    // At subtraction the physical operands are equal but the ideal operands
    // differ by d. Decoding f[0] anew after each instruction would erase d
    // and incorrectly predict zero for the exact product.
    let d = two(-24);
    let va = with_result(1real + d);
    let vb = with_result(d);
    let vc = with_result(-d);
    assert(ideal_after(lines, ctx, s, 0) == Some(empty_ideal()));
    assert(ideal_transfer(add, s, empty_ideal()) == Some(va));
    assert(ideal_after(lines, ctx, s, 1) == Some(va));
    assert(va.regs.insert(0, d) =~= vb.regs);
    assert(ideal_transfer(sub, a, va) == Some(vb));
    assert(ideal_after(lines, ctx, s, 2) == Some(vb));
    assert(vb.regs.insert(0, -d) =~= vc.regs);
    assert(d * -1real == -d) by (nonlinear_arith);
    assert(ideal_transfer(mul, b, vb) == Some(vc));
    assert(ideal_after(lines, ctx, s, 3) == Some(vc));
    assert(ideal_reg(end, vc, dst) == Some(-d));
    assert(Storage::F32.decode(end.f[0]->Some_0) != -d);
}

/// Nonfinite immediates and overflow are different faults. Neither commits a
/// value or choice, and even a defined exact product cannot rescue the prefix.
proof fn lemma_binary_faults(ctx: ThreadContext) {
    reveal(spec_scalar_result);
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(rat_mul);
    assert({
        let t = Storage::F32;
        let large = rat_mul(binary_value(t, 0x7f7fffff), binary_value(t, 0x40000000));
        &&& !t.finite(0x7fc00000) && t.finite(0x7f7fffff) && t.finite(0x40000000)
        &&& !t.castable(rat_real(large))
    }) by (compute);
    let s = spec_set_f(operands(true), 0, 0x7f7fffff);
    let dst = RegF32 { id: 0 };
    let add = KernelInst::AddRnF32 {
        dst_f: dst,
        lhs_f: dst,
        rhs_f32: F32Operand::Bits { bits: 0x7fc00000 },
    };
    let mul = KernelInst::MulRnF32 {
        dst_f: dst,
        lhs_f: dst,
        rhs_f32: F32Operand::Bits { bits: 0x40000000 },
    };
    let nan = seq![FlatPtxLine::Inst { inst: add }];
    let overflow = seq![FlatPtxLine::Inst { inst: mul }];
    lemma_scalar_step(nan, ctx, s, add, dst, 0);
    lemma_scalar_step(overflow, ctx, s, mul, dst, 0);
    assert(spec_step(nan, ctx, s) == StepOutcome::Faulted(s, StepFault::UnsupportedScalar));
    assert(spec_step(overflow, ctx, s) == StepOutcome::Faulted(s, StepFault::ExceptionalScalar));
    // NaN cannot supply a real addend. In contrast, twice the largest
    // finite F32 exists as a real, so ideal_transfer alone succeeds. The
    // physical Next check in ideal_after excludes both faulting steps.
    assert(ideal_transfer(add, s, empty_ideal()) is None);
    assert(ideal_transfer(mul, s, empty_ideal()) is Some);
    assert(ideal_after(nan, ctx, s, 1) is None);
    assert(ideal_after(overflow, ctx, s, 1) is None);
    let uninit = ThreadState { f: s.f.update(0, None), ..s };
    assert(spec_step(nan, ctx, uninit) == StepOutcome::Faulted(
        uninit,
        StepFault::UninitializedRegister { bank: RegisterBank::F32, id: 0 },
    ));
}

/// The next FMA accumulates both increments. Max must distinguish two different
/// ideals even though the physical operands tie (the right ideal is greater).
proof fn lemma_chained_arithmetic()
    ensures
        ({
            let s = operands(true);
            let x = 1real + two(-24);
            let v = with_result(x);
            let left = RegF32 { id: 1 };
            let right = RegF32 { id: 0 };
            let square = KernelInst::FmaRnF32 {
                dst_f: right,
                a_f: right,
                b_f: right,
                c_f: RegF32 { id: 3 },
            };
            let max_inst = KernelInst::MaxF32 { dst_f: left, lhs_f: left, rhs_f: right };
            let reverse = KernelInst::MaxF32 { dst_f: left, lhs_f: right, rhs_f: left };
            &&& ideal_transfer(fma(2), s, empty_ideal()) == Some(v)
            &&& ideal_transfer(fma(2), s, v) == Some(with_result(x + two(-24)))
            &&& ideal_transfer(fma(2), s, v) != Some(v)
            &&& ideal_transfer(square, s, v) == Some(with_result(x * x))
            &&& ideal_transfer(reverse, s, v) == ideal_transfer(max_inst, s, v)
            &&& ideal_transfer(max_inst, s, v) == Some(
                IdealValues { regs: v.regs.insert(1, x), ..v },
            )
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    lemma_operands();
    lemma_half_ulp_transfer(true);
    let x = 1real + two(-24);
    let v = with_result(x);
    assert(v.regs.insert(0, x + two(-24)) =~= with_result(x + two(-24)).regs);
    assert(v.regs.insert(0, x * x) =~= with_result(x * x).regs);
    assert(v.regs[0] == x);
    assert(with_result(x + two(-24)).regs[0] == x + two(-24));
    assert(ideal_reg(operands(true), v, RegF32 { id: 1 }) == Some(1real));
    assert(ideal_reg(operands(true), v, RegF32 { id: 2 }) == Some(two(-24)));
    assert(x * 1real == x) by (nonlinear_arith);
    assert(ideal_transfer(fma(2), operands(true), v) == Some(with_result(x + two(-24))));
}

// Deliberately pair a register override with missing or infinite physical
// data. Provenance can refine a finite value, not initialize the machine.
proof fn lemma_undefined_operands()
    ensures
        ({
            let s = operands(true);
            let v = with_result(1real);
            let uninit = ThreadState { f: s.f.update(0, None), ..s };
            let inf = spec_set_f(s, 0, 0x7f800000);
            let max_inst = KernelInst::MaxF32 {
                dst_f: RegF32 { id: 1 },
                lhs_f: RegF32 { id: 1 },
                rhs_f: RegF32 { id: 0 },
            };
            &&& ideal_transfer(fma(2), uninit, empty_ideal()) is None
            &&& ideal_transfer(fma(2), inf, empty_ideal()) is None
            &&& ideal_transfer(fma(2), uninit, v) is None
            &&& ideal_transfer(fma(2), inf, v) is None
            &&& ideal_transfer(max_inst, uninit, v) is None
            &&& ideal_transfer(max_inst, inf, v) is None
        }),
{
    reveal(vstd::arithmetic::power::pow);
    assert(!Storage::F32.finite(0x7f800000)) by (compute);
}

/// A predicate selects the provenance, not just the bits: all alternatives encode one.
proof fn lemma_selected_operand(bit: bool)
    ensures
        ({
            let s = operands(bit);
            let x = 1real + two(-24);
            let v = with_result(x);
            let dst = RegF32 { id: 0 };
            let other = RegF32 { id: 1 };
            let reg = F32Operand::Reg { reg: dst };
            let imm = F32Operand::Bits { bits: 0x3f800000 };
            let pred = Pred { id: 0 };
            let choose_reg = KernelInst::SelpF32 { dst_f: dst, a_f32: reg, b_f: other, pred };
            let choose_imm = KernelInst::SelpF32 { dst_f: dst, a_f32: imm, b_f: dst, pred };
            &&& ideal_transfer(fma(2), s, empty_ideal()) == Some(v)
            &&& ideal_transfer(choose_reg, s, v) == Some(
                if bit {
                    v
                } else {
                    empty_ideal()
                },
            )
            &&& ideal_transfer(choose_imm, s, v) == Some(
                if bit {
                    empty_ideal()
                } else {
                    v
                },
            )
            &&& ideal_transfer(KernelInst::MovF32 { dst_f: other, src_f32: reg }, s, v) == Some(
                IdealValues { regs: v.regs.insert(1, x), ..v },
            )
            &&& ideal_transfer(KernelInst::MovF32 { dst_f: dst, src_f32: imm }, s, v) == Some(
                empty_ideal(),
            )
        }),
{
    lemma_half_ulp_transfer(bit);
    let x = 1real + two(-24);
    let v = with_result(x);
    assert(v.regs.insert(0, x) =~= v.regs);
    assert(v.regs.remove(0) =~= empty_ideal().regs);
}

/// An InOut store of unchanged bytes followed by a reload through another pointer
/// register must retain the increment. An ordinary word replacing either override clears it.
///
/// Read the last transfers as alternatives from `stored`, not one long run.
/// Loading through b copies the address-4 override to dst, giving `loaded`.
/// Instead, storing the still-plain dst through b clears the word back to `v`.
/// Reloading from that plain word into src then clears its stale register
/// override too. Neither pointer identity nor a byte comparison can tell
/// these cases apart.
proof fn lemma_inout_reload()
    ensures
        ({
            let s = operands(true);
            let x = 1real + two(-24);
            let v = with_result(x);
            let stored = IdealValues { words: v.words.insert(4, x), ..v };
            let loaded = IdealValues { regs: v.regs.insert(1, x), ..stored };
            let a = Reg64 { id: 0 };
            let b = Reg64 { id: 1 };
            let src = RegF32 { id: 0 };
            let dst = RegF32 { id: 1 };
            &&& ideal_transfer(fma(2), s, empty_ideal()) == Some(v)
            &&& spec_store_global_f32(s, a, src) == Ok(s)
            &&& spec_load_global_f32(s, b) == Ok(0x3f800000int)
            &&& ideal_word(s, v, 4) == Some(1real)
            &&& ideal_transfer(KernelInst::StGlobalF32 { addr_rd: a, val_f: src }, s, v) == Some(
                stored,
            )
            &&& ideal_word(s, stored, 4) == Some(x)
            &&& ideal_transfer(KernelInst::LdGlobalF32 { dst_f: dst, addr_rd: b }, s, stored)
                == Some(loaded)
            &&& ideal_reg(s, loaded, dst) == Some(x)
            &&& x != 1real
            &&& ideal_transfer(KernelInst::StGlobalF32 { addr_rd: b, val_f: dst }, s, stored)
                == Some(v)
            &&& ideal_transfer(KernelInst::LdGlobalF32 { dst_f: src, addr_rd: a }, s, v) == Some(
                empty_ideal(),
            )
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    lemma_operands();
    lemma_half_ulp_transfer(true);
    let s = operands(true);
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(spec_bytes_initialized(s.mem, 4, 4));
    lemma_first_uninit_byte_none_iff_initialized(s.mem, 4, 4);
    assert(spec_load_u32_le(s.mem, 4) == 0x3f800000);
    assert(spec_store_u32_le(s.mem, 4, 0x3f800000) =~= s.mem);
    let x = 1real + two(-24);
    let v = with_result(x);
    assert(v.words.insert(4, x).remove(4) =~= v.words);
    assert(v.regs.remove(0) =~= empty_ideal().regs);
}

} // verus!
