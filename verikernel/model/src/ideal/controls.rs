//! Exact transfer controls and fetched scalar arithmetic on concrete physical traces.
//!
//! Start with `operands`: the F32 bank holds `[1, 1, 2^-24, +0]`. Compare
//! `lemma_half_ulp_steps` (physical states) with `lemma_half_ulp_trace`
//! (ideal values along those states). The later transfer checks isolate aliasing
//! and overwrites. These proofs start with prepared registers, not with a
//! kernel binding; they do not establish whole-program satisfaction.
use super::*;
use crate::hardware::scalar::rounding::*;
use crate::hardware::scalar::*;
use crate::hardware::*;
use crate::launch::TargetArch;
use crate::operational::scalar::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;
use verimath_model::opspec::{TolerancePolicy, ToleranceScale};
use verimath_model::rounding::*;
use verimath_model::CoreDy;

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

/// The same emitted word has a different source meaning. Loading raw bits
/// discards a previous exact value; a rounded operand records its own.
proof fn constant_source(value: Constant, bits: u32, v: IdealValues)
    ensures
        ({
            let p = operands(true);
            let d = RegF32 { id: 0 };
            let raw = F32Operand::Bits { bits };
            let rounded = F32Operand::Rounded { value, bits };
            let copy = KernelInst::MovF32 { dst_f: d, src_f32: raw };
            let mov = KernelInst::MovF32 { dst_f: d, src_f32: rounded };
            &&& spec_read_f32_operand(raw, p.f) == spec_read_f32_operand(rounded, p.f)
            &&& spec_transport_inst(copy) && !spec_transport_inst(mov) && spec_supported_inst(mov)
            &&& ideal_transfer(copy, p, v) == Some(write_ideal_reg(v, d, None))
            &&& ideal_transfer(mov, p, v) == Some(write_ideal_reg(v, d, Some(value.exact())))
        }),
{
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
    IdealValues { regs: Map::empty().insert(0u32, Cut::point(x)), words: Map::empty() }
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

// The physical register contains one. Its exact definition can still be
// zero: do not silently fall back to the bits for a reciprocal, even in place.
proof fn aliased_sfu() {
    hide(Storage::finite);
    hide(Storage::decode);
    lemma_operands();
    let s = operands(true);
    let f = RegF32 { id: 0 };
    let v = with_result(0real);
    let one = Cut::point(1real);
    let inv = KernelInst::RcpApproxFtzF32 { dst_f: f, src_f: f };
    let exp = KernelInst::Ex2ApproxF32 { dst_f: f, src_f: f, ftz: true };
    assert(ideal_reg(s, v, f) == Some(Cut::point(0real)));
    assert(ideal_transfer(inv, s, v) == None);
    verimath_model::analysis::lemma_point(0real);
    verimath_model::analysis::lemma_point(1real);
    verimath_model::analysis::limits::lemma_point_order(1real, 0real);
    assert(one != Cut::point(0real));
    assert(ideal_transfer(inv, s, empty_ideal()) == Some(
        write_ideal_reg(empty_ideal(), f, Some(one.div(one))),
    ));
    assert(ideal_transfer(exp, s, v) == Some(
        write_ideal_reg(v, f, Some(ex2::exp2(Cut::point(0real)))),
    ));
    let bad = spec_set_f(s, 0, 0x7fc00000);
    reveal(vstd::arithmetic::power::pow);
    assert(!Storage::F32.finite(0x7fc00000)) by (compute);
    assert(ideal_transfer(exp, bad, v) == None);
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
            &&& ideal_reg(s, with_result(x), RegF32 { id: 0 }) == Some(Cut::point(x))
            &&& x != observed
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    lemma_operands();
    reveal(vstd::arithmetic::power::pow);
    reveal(verimath_model::dy_to_rat);
    reveal(verimath_model::dy_int_to_rat);
    assert(tolerance_holds(&absolute_budget((-24) as i64), 1real, exact(1real + two(-24))))
        by (compute);
    assert(!tolerance_holds(&absolute_budget((-25) as i64), 1real, exact(1real + two(-24))))
        by (compute);
    let s = operands(bit);
    let x = 1real + two(-24);
    assert(ideal_reg(s, empty_ideal(), RegF32 { id: 0 }) == Some(Cut::point(1real)));
    assert(ideal_reg(s, empty_ideal(), RegF32 { id: 1 }) == Some(Cut::point(1real)));
    assert(ideal_reg(s, empty_ideal(), RegF32 { id: 2 }) == Some(Cut::point(two(-24))));
    assert(ideal_reg(s, empty_ideal(), RegF32 { id: 3 }) == Some(Cut::point(0real)));
    assert(1real * 1real == 1real) by (nonlinear_arith);
    verimath_model::analysis::ring::lemma_mul_points(1real, 1real);
    verimath_model::analysis::addition::lemma_add_points(1real, two(-24));
    verimath_model::analysis::addition::lemma_add_points(1real, 0real);
    verimath_model::analysis::limits::lemma_point_order(1real, x);
    assert(ideal_transfer(fma(2), s, empty_ideal()) == Some(with_result(x)));
    assert(ideal_transfer(fma(3), s, empty_ideal()) == Some(with_result(1real)));
    assert(with_result(1real).regs[0] == Cut::point(1real));
    assert(with_result(1real + two(-24)).regs[0] == Cut::point(1real + two(-24)));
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
    let m = IdealValues { regs: v.regs.insert(1, Cut::point(x)), ..v };
    let stored = IdealValues { words: m.words.insert(4, Cut::point(x)), ..m };
    assert(ideal_after(lines, ctx, s, 0) == Some(empty_ideal()));
    verimath_model::analysis::limits::lemma_point_order(1real, x);
    verimath_model::analysis::limits::lemma_point_order(x, 1real);
    verimath_model::analysis::limits::lemma_point_order(x, formula);
    assert(ideal_after(lines, ctx, s, 1) == Some(v));
    assert(ideal_reg(a, v, right) == Some(Cut::point(x)));
    assert(ideal_reg(a, v, left) == Some(Cut::point(1real)));
    assert(ideal_after(lines, ctx, s, 2) == Some(m));
    assert(ideal_after(lines, ctx, s, 3) == Some(stored));
    // Ret is the endpoint after three Next steps, not a fourth transfer.
    assert(ideal_after(lines, ctx, s, 4) is None);
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(ideal_word(end, stored, 4) == Some(Cut::point(x)));
    assert(ideal_word(end, stored, 4) == Some(Cut::point(formula)) <==> increment);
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

spec fn binary_lines() -> Seq<FlatPtxLine> {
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
    seq![
        FlatPtxLine::Inst { inst: add },
        FlatPtxLine::Inst { inst: sub },
        FlatPtxLine::Inst { inst: mul },
        FlatPtxLine::Ret,
    ]
}

// Fix only the three requests used by this trace. The numerical lemma
// establishes membership; a request alone cannot determine a result.
proof fn lemma_binary_steps(ctx: ThreadContext)
    requires
        ctx.target_arch == TargetArch::Sm90a,
        (ctx.scalar_choices)(0) == 0x3f800000,
        (ctx.scalar_choices)(1) == 0,
        (ctx.scalar_choices)(2) == 0x80000000,
    ensures
        ({
            let lines = binary_lines();
            let s = operands(true);
            let a = spec_trace_state_after(lines, ctx, s, 1);
            let b = spec_trace_state_after(lines, ctx, s, 2);
            let end = spec_trace_state_after(lines, ctx, s, 3);
            &&& spec_trace_ends(lines, ctx, s, 3, StepOutcome::Terminated(end))
            &&& a.pc == 1 && a.f == s.f && a.scalar_ordinal == 1
            &&& b.pc == 2 && b.f == s.f.update(0, Some(0int)) && b.scalar_ordinal == 2
            &&& end.pc == 3 && end.f == s.f.update(0, Some(0x80000000int))
            &&& end.scalar_ordinal == 3
        }),
{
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
    let lines = binary_lines();
    let dst = RegF32 { id: 0 };
    let add = lines[0]->Inst_inst;
    let sub = lines[1]->Inst_inst;
    let mul = lines[2]->Inst_inst;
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
    assert(a.f =~= s.f);
    assert(b.f =~= s.f.update(0, Some(0int)));
    assert(end.f =~= s.f.update(0, Some(0x80000000int)));
    reveal_with_fuel(spec_trace_ends, 4);
    reveal_with_fuel(spec_trace_state_after, 4);
    assert(spec_trace_ends(lines, ctx, s, 3, StepOutcome::Terminated(end)));
    assert(spec_trace_state_after(lines, ctx, s, 3) == end);
}

/// (1 + 2^-24 - 1) * -1. A tie rounds to one, cancellation yields +0 and the
/// product is -0. The ideal prefix retains the increment across both aliased reads.
proof fn lemma_binary_trace(base: ThreadContext) {
    hide(spec_step);
    hide(Storage::finite);
    hide(Storage::decode);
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
    let lines = binary_lines();
    let dst = RegF32 { id: 0 };
    let add = lines[0]->Inst_inst;
    let sub = lines[1]->Inst_inst;
    let mul = lines[2]->Inst_inst;
    let s = operands(true);
    lemma_binary_steps(ctx);
    let a = spec_trace_state_after(lines, ctx, s, 1);
    let b = spec_trace_state_after(lines, ctx, s, 2);
    let end = spec_trace_state_after(lines, ctx, s, 3);
    lemma_trace_successful_prefix(lines, ctx, s, 3, StepOutcome::Terminated(end));
    // At subtraction the physical operands are equal but the ideal operands
    // differ by d. Decoding f[0] anew after each instruction would erase d
    // and incorrectly predict zero for the exact product.
    let d = two(-24);
    let va = with_result(1real + d);
    let vb = with_result(d);
    let vc = with_result(-d);
    assert(ideal_after(lines, ctx, s, 0) == Some(empty_ideal()));
    verimath_model::analysis::addition::lemma_add_points(1real, d);
    verimath_model::analysis::addition::lemma_add_points(1real + d, -1real);
    verimath_model::analysis::ring::lemma_mul_points(d, -1real);
    assert(ideal_transfer(add, s, empty_ideal()) == Some(va));
    assert(ideal_after(lines, ctx, s, 1) == Some(va));
    assert(va.regs.insert(0, Cut::point(d)) =~= vb.regs);
    assert(ideal_transfer(sub, a, va) == Some(vb));
    assert(ideal_after(lines, ctx, s, 2) == Some(vb));
    assert(vb.regs.insert(0, Cut::point(-d)) =~= vc.regs);
    assert(d * -1real == -d) by (nonlinear_arith);
    assert(ideal_transfer(mul, b, vb) == Some(vc));
    assert(ideal_after(lines, ctx, s, 3) == Some(vc));
    assert(ideal_reg(end, vc, dst) == Some(Cut::point(-d)));
    assert(Storage::F32.decode(end.f[0]->Some_0) != -d);
}

/// Nonfinite immediates and overflow are different faults. Neither commits a
/// value or choice, and even a defined exact product cannot rescue the prefix.
proof fn lemma_binary_faults(ctx: ThreadContext) {
    hide(spec_exec_inst);
    hide(spec_step_mem_event);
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
    assert(spec_step(nan, ctx, s) == StepOutcome::Faulted(s, StepFault::UnsupportedScalar)) by {
        reveal(spec_scalar_result);
    }
    assert(spec_step(overflow, ctx, s) == StepOutcome::Faulted(s, StepFault::ExceptionalScalar))
        by {
        reveal(spec_scalar_result);
    }
    // NaN cannot supply a real addend. In contrast, twice the largest
    // finite F32 exists as a real, so ideal_transfer alone succeeds. The
    // physical Next check in ideal_after excludes both faulting steps.
    assert(ideal_transfer(add, s, empty_ideal()) is None);
    assert(ideal_transfer(mul, s, empty_ideal()) is Some);
    assert(ideal_after(nan, ctx, s, 1) is None);
    assert(ideal_after(overflow, ctx, s, 1) is None);
    let uninit = ThreadState { f: s.f.update(0, None), ..s };
    lemma_scalar_step(nan, ctx, uninit, add, dst, 0);
    assert(spec_step(nan, ctx, uninit) == StepOutcome::Faulted(
        uninit,
        StepFault::UninitializedRegister { bank: RegisterBank::F32, id: 0 },
    )) by {
        reveal(spec_scalar_result);
    }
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
                IdealValues { regs: v.regs.insert(1, Cut::point(x)), ..v },
            )
        }),
{
    hide(Storage::finite);
    hide(Storage::decode);
    lemma_operands();
    lemma_half_ulp_transfer(true);
    let x = 1real + two(-24);
    let v = with_result(x);
    verimath_model::analysis::ring::lemma_mul_points(x, 1real);
    verimath_model::analysis::ring::lemma_mul_points(x, x);
    verimath_model::analysis::addition::lemma_add_points(x, two(-24));
    verimath_model::analysis::addition::lemma_add_points(x * x, 0real);
    verimath_model::analysis::limits::lemma_point_order(x, x + two(-24));
    verimath_model::analysis::limits::lemma_point_order(1real, x);
    verimath_model::analysis::limits::lemma_point_order(x, 1real);
    assert(v.regs.insert(0, Cut::point(x + two(-24))) =~= with_result(x + two(-24)).regs);
    assert(v.regs.insert(0, Cut::point(x * x)) =~= with_result(x * x).regs);
    assert(v.regs[0] == Cut::point(x));
    assert(with_result(x + two(-24)).regs[0] == Cut::point(x + two(-24)));
    assert(ideal_reg(operands(true), v, RegF32 { id: 1 }) == Some(Cut::point(1real)));
    assert(ideal_reg(operands(true), v, RegF32 { id: 2 }) == Some(Cut::point(two(-24))));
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
                IdealValues { regs: v.regs.insert(1, Cut::point(x)), ..v },
            )
            &&& ideal_transfer(KernelInst::MovF32 { dst_f: dst, src_f32: imm }, s, v) == Some(
                empty_ideal(),
            )
        }),
{
    lemma_half_ulp_transfer(bit);
    let x = 1real + two(-24);
    let v = with_result(x);
    assert(v.regs.insert(0, Cut::point(x)) =~= v.regs);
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
            let stored = IdealValues { words: v.words.insert(4, Cut::point(x)), ..v };
            let loaded = IdealValues { regs: v.regs.insert(1, Cut::point(x)), ..stored };
            let a = Reg64 { id: 0 };
            let b = Reg64 { id: 1 };
            let src = RegF32 { id: 0 };
            let dst = RegF32 { id: 1 };
            &&& ideal_transfer(fma(2), s, empty_ideal()) == Some(v)
            &&& spec_store_global_f32(s, a, src) == Ok(s)
            &&& spec_load_global_f32(s, b) == Ok(0x3f800000int)
            &&& ideal_word(s, v, 4) == Some(Cut::point(1real))
            &&& ideal_transfer(KernelInst::StGlobalF32 { addr_rd: a, val_f: src }, s, v) == Some(
                stored,
            )
            &&& ideal_word(s, stored, 4) == Some(Cut::point(x))
            &&& ideal_transfer(KernelInst::LdGlobalF32 { dst_f: dst, addr_rd: b }, s, stored)
                == Some(loaded)
            &&& ideal_reg(s, loaded, dst) == Some(Cut::point(x))
            &&& x != 1real
            &&& store_provenance(KernelInst::StGlobalF32 { addr_rd: b, val_f: dst }, s, stored)
                == Some(None::<Cut>)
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
    assert(v.words.insert(4, Cut::point(x)).remove(4) =~= v.words);
    assert(v.regs.remove(0) =~= empty_ideal().regs);
}

/// Concrete requests for the midpoint above one, one itself, and negative zero.
proof fn lemma_bf16_samples()
    ensures
        cvt_rn_bf16_f32(TargetArch::Sm90a, 0x3f808000).allows(0x3f80),
        cvt_rn_bf16_f32(TargetArch::Sm90a, 0x3f800000).allows(0x3f80),
        cvt_rn_bf16_f32(TargetArch::Sm90a, 0x80000000).allows(0x8000),
        cvt_f32_bf16(TargetArch::Sm90a, 0x3f80).allows(0x3f800000),
        cvt_f32_bf16(TargetArch::Sm90a, 0x8000).allows(0x80000000),
        Storage::F32.finite(0x3f808000),
        Storage::F32.decode(0x3f808000) == 1real + two(-8),
        two(-8) > 0real,
        Storage::Bf16.finite(0x3f80) && Storage::Bf16.decode(0x3f80) == 1real,
        Storage::Bf16.finite(0x8000),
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
    reveal(rat_le);
    reveal(rat_lt);
    assert({
        let t = Storage::F32;
        let u = Storage::Bf16;
        let p = spec_hw_profile(TargetArch::Sm90a);
        let tie = binary_value(t, 0x3f808000);
        let one = binary_value(t, 0x3f800000);
        let zero = binary_value(t, 0x80000000);
        &&& t.sign_bit() == 0x80000000
        &&& t.finite(0x3f808000) && t.decode(0x3f808000) == 1real + two(-8) && two(-8) > 0real
        &&& u.finite(0x3f80) && u.decode(0x3f80) == 1real && spec_hw_f32_finite(p, one)
        &&& t.finite(0x80000000) && t.decode(0x80000000) == 0real
        &&& u.finite(0x8000) && spec_hw_f32_finite(p, zero)
        &&& u.castable(rat_real(tie)) && rn_cell(u, 0x3f80, tie, false)
        &&& spec_hw_bf16_cast_axiom(p, tie, binary_value(u, 0x3f80))
        &&& t.finite(0x3f800000) && u.castable(rat_real(one)) && rn_cell(u, 0x3f80, one, false)
        &&& spec_hw_bf16_cast_axiom(p, one, binary_value(u, 0x3f80))
        &&& u.castable(rat_real(zero)) && rn_cell(u, 0x8000, zero, true)
        &&& spec_hw_bf16_cast_axiom(p, zero, binary_value(u, 0x8000))
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 65536);
    broadcast use ScalarResult::lemma_from_codes;

}

spec fn narrow() -> KernelInst {
    KernelInst::StGlobalF32AsBf16 {
        addr_rd: Reg64 { id: 0 },
        tmp_h: Reg16 { id: 0 },
        val_f: RegF32 { id: 0 },
    }
}

spec fn round_trip_start(bits: int) -> ThreadState {
    ThreadState {
        f: seq![Some(bits)],
        h: seq![None],
        rd: seq![Some(6int), Some(6int)],
        ..operands(true)
    }
}

spec fn round_trip_lines() -> Seq<FlatPtxLine> {
    let load = KernelInst::LdGlobalBf16ToF32 {
        dst_f: RegF32 { id: 0 },
        tmp_h: Reg16 { id: 0 },
        addr_rd: Reg64 { id: 1 },
    };
    seq![FlatPtxLine::Inst { inst: narrow() }, FlatPtxLine::Inst { inst: load }]
}

// Separate the byte writes and scratch updates from the two ideal folds.
proof fn lemma_round_trip_steps(ctx: ThreadContext, bits: int, h: int)
    requires
        (ctx.scalar_choices)(0) == h,
        0 <= h < 65536,
        cvt_rn_bf16_f32(ctx.target_arch, bits).allows(h),
        cvt_f32_bf16(ctx.target_arch, h).allows(h * 65536),
    ensures
        ({
            let lines = round_trip_lines();
            let s = round_trip_start(bits);
            let mid = spec_next_state(lines, ctx, s);
            let end = spec_next_state(lines, ctx, mid);
            &&& spec_step(lines, ctx, s) == StepOutcome::Next(mid)
            &&& spec_bytes_initialized(mid.mem, 6, 2)
            &&& spec_load_u16_le(mid.mem, 6) == h
            &&& mid.pc == 1 && mid.rd == s.rd
            &&& spec_step(lines, ctx, mid) == StepOutcome::Next(end)
            &&& end.f.len() == 1 && end.f[0] == Some(h * 65536)
            &&& spec_step_mem_event(lines, ctx, s, 0) matches Some(w) && w.is_write && w.width == 2
            &&& spec_step_mem_event(lines, ctx, mid, 1) matches Some(r) && !r.is_write
        }),
{
    hide(cvt_rn_bf16_f32);
    hide(cvt_f32_bf16);
    hide(spec_store_u32_le);
    hide(spec_resolve_scalar);
    lemma_resolve_scalar(cvt_rn_bf16_f32(ctx.target_arch, bits), h);
    let mid = spec_next_state(round_trip_lines(), ctx, round_trip_start(bits));
    assert(spec_load_u16_le(mid.mem, 6) == h);
    reveal_with_fuel(spec_first_uninit_byte, 3);
    reveal_with_fuel(spec_bytes_initialized, 3);
}

/// Two pointers name the upper halfword. A plain source still needs a
/// recorded value: the tie reloads as physical one but ideal one plus 2^-8.
/// For -0 the ideal is zero while both conversions preserve the sign bit.
proof fn lemma_bf16_round_trip(base: ThreadContext, negative_zero: bool) {
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(views::store_override);
    hide(spec_store_u32_le);
    hide(cvt_rn_bf16_f32);
    hide(cvt_f32_bf16);
    hide(Storage::finite);
    hide(Storage::decode);
    lemma_operands();
    lemma_bf16_samples();
    let bits = if negative_zero {
        0x80000000int
    } else {
        0x3f808000int
    };
    let h = if negative_zero {
        0x8000int
    } else {
        0x3f80int
    };
    let x = Storage::F32.decode(bits);
    let ctx = ThreadContext { target_arch: TargetArch::Sm90a, scalar_choices: |_: nat| h, ..base };
    let s = round_trip_start(bits);
    let dst = RegF32 { id: 0 };
    let lines = round_trip_lines();
    let mid = spec_next_state(lines, ctx, s);
    let end = spec_next_state(lines, ctx, mid);
    lemma_round_trip_steps(ctx, bits, h);
    reveal_with_fuel(spec_trace_state_after, 2);
    let stored = IdealValues { words: Map::empty().insert(6, Cut::point(x)), ..empty_ideal() };
    let loaded = IdealValues { regs: stored.regs.insert(0, Cut::point(x)), ..stored };
    assert(ideal_after(lines, ctx, s, 0) == Some(empty_ideal()));
    assert(ideal_after(lines, ctx, s, 1) == Some(stored));
    assert(ideal_after(lines, ctx, s, 2) == Some(loaded));
    assert(ideal_cell(mid, stored, Storage::Bf16, 6) == Some(Cut::point(x)));
    assert(ideal_cell(mid, empty_ideal(), Storage::Bf16, 6) == Some(
        Cut::point(Storage::Bf16.decode(h)),
    ));
    assert(ideal_reg(end, loaded, dst) == Some(Cut::point(x)));
    if negative_zero {
        assert(end.f[0] == Some(0x80000000int) && x == 0real);
    } else {
        assert(x == 1real + two(-8) && x != Storage::Bf16.decode(h));
        assert(x != Storage::F32.decode(end.f[0]->Some_0));
    }
    // Without a memory override the same load kills a stale register entry.
    let stale = with_result(2real);
    assert(stale.regs.remove(0) =~= empty_ideal().regs);
    assert(ideal_step(lines, ctx, mid, stale) == Some(empty_ideal()));
    assert(ideal_reg(end, empty_ideal(), dst) == Some(Cut::point(Storage::F32.decode(h * 65536))));
    let states = seq![s, mid];
    assert(views::local_ideal_after(lines, ctx, states, 0) == Some(empty_ideal()));
    assert(views::local_ideal_after(lines, ctx, states, 1) == Some(stored));
    assert(views::local_ideal_after(lines, ctx, states, 2) == Some(loaded));
    let i = views::lemma_local_word_override(lines, ctx, states, 2, 6, loaded);
    reveal_with_fuel(crate::visibility::spec_local_events_before, 3);
    let events = crate::visibility::spec_local_events_before(lines, ctx, states, 2);
    assert(events.len() == 2 && !events[1].is_write);
    assert(i is Some && events[i->Some_0].is_write);
    assert(i == Some(0int) && events[0].width == 2 && events[0].addr == 6);
    assert(views::store_override(lines, ctx, states, events[0], Some(Cut::point(x))));
}

// Equal width is not type equivalence. The high byte, a valid base and a
// finite physical operand are required even when an override is present.
proof fn halfword_image() {
    lemma_bf16_samples();
    reveal_with_fuel(spec_bytes_initialized, 3);
    let d = Storage::Bf16;
    let mem = Map::<int, int>::empty().insert(4, 0x80).insert(5, 0x3f).insert(6, 0x80).insert(
        7,
        0x3f,
    );
    let image = ThreadState { mem, ..operands(true) };
    let v = IdealValues { words: Map::empty().insert(6, Cut::point(2real)), ..empty_ideal() };
    assert(ideal_cell(image, v, d, 4) == Some(Cut::point(1real)));
    assert(ideal_cell(image, v, d, 6) == Some(Cut::point(2real)));
    assert(ideal_cell(image, v, d, 5) is None);
    assert(ideal_cell(image, v, Storage::F16, 6) is None);
    let hole = ThreadState { mem: mem.remove(7), ..image };
    assert(ideal_cell(hole, v, d, 6) is None);
    let inf = ThreadState { mem: mem.insert(7, 0x7f), ..image };
    assert(!Storage::Bf16.finite(0x7f80)) by (compute);
    assert(ideal_cell(inf, v, d, 6) is None);
}

/// The FMA physically rounds to one before narrowing. The store must use
/// the FMA's exact result, not even the pre-store register's decoded bits.
proof fn lemma_bf16_arithmetic(base: ThreadContext) {
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_store_u32_le);
    hide(Storage::finite);
    hide(Storage::decode);
    hide(cvt_rn_bf16_f32);
    hide(fma_rn_f32);
    hide(spec_resolve_scalar);
    reveal(spec_scalar_result);
    let ctx = ThreadContext {
        target_arch: TargetArch::Sm90a,
        scalar_choices: |_: nat| 0x3f80int,
        ..base
    };
    let s = ThreadState { h: seq![None], ..operands(true) };
    let lines = seq![FlatPtxLine::Inst { inst: fma(2) }, FlatPtxLine::Inst { inst: narrow() }];
    lemma_one_results(ctx.target_arch, 0x3f80, 0x33800000);
    lemma_scalar_step(lines, ctx, s, fma(2), RegF32 { id: 0 }, 0);
    let mid = spec_next_state(lines, ctx, s);
    assert(spec_is_next(lines, ctx, s) && mid.f[0] == Some(0x3f800000int));
    lemma_bf16_samples();
    lemma_resolve_scalar(cvt_rn_bf16_f32(ctx.target_arch, 0x3f800000), 0x3f80);
    assert(spec_is_next(lines, ctx, mid)) by {
        reveal(spec_step);
    }
    lemma_operands();
    let x = 1real + two(-24);
    let v = with_result(x);
    verimath_model::analysis::ring::lemma_mul_points(1real, 1real);
    verimath_model::analysis::addition::lemma_add_points(1real, two(-24));
    assert(1real * 1real == 1real) by (nonlinear_arith);
    reveal_with_fuel(spec_trace_state_after, 2);
    assert(ideal_after(lines, ctx, s, 0) == Some(empty_ideal()));
    assert(ideal_after(lines, ctx, s, 1) == Some(v));
    assert(store_provenance(narrow(), mid, v) == Some(Some(Cut::point(x))));
    assert(x != Storage::F32.decode(mid.f[0]->Some_0));
    assert(ideal_after(lines, ctx, s, 2) == Some(
        IdealValues { words: v.words.insert(4, Cut::point(x)), ..v },
    ));
}

proof fn lemma_bf16_failures(ctx: ThreadContext) {
    reveal(vstd::arithmetic::power::pow);
    assert(!Storage::F32.finite(0x7f800000)) by (compute);
    let s = ThreadState { h: seq![None], ..operands(true) };
    let inf = spec_set_f(s, 0, 0x7f800000);
    let missing = ThreadState { f: s.f.update(0, None), ..s };
    let lines = seq![FlatPtxLine::Inst { inst: narrow() }];
    let v = with_result(1real);
    assert(store_provenance(narrow(), inf, v) is None);
    assert(ideal_transfer(narrow(), inf, v) is None);
    assert(ideal_transfer(narrow(), missing, v) is None);
    assert(spec_step(lines, ctx, inf) == StepOutcome::Faulted(inf, StepFault::UnsupportedScalar));
    assert(ideal_after(lines, ctx, inf, 1) is None);
    // A finite source alone cannot commit a misaligned access.
    lemma_operands();
    let odd = spec_set_rd(s, 0, 5);
    assert(ideal_transfer(narrow(), odd, empty_ideal()) is Some);
    assert(ideal_step(lines, ctx, odd, empty_ideal()) is None);
    assert(spec_step_mem_event(lines, ctx, odd, 0) is None);
}

} // verus!
