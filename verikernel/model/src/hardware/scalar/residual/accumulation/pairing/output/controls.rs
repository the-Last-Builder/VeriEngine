//! One physical row with equal totals. Swapping their definitions does not
//! change the words, and even an exactly rounded answer needs a radius.
use super::*;
use crate::operational::scalar as op;

verus! {

spec fn row() -> execution::Row {
    let w = RegF32 { id: 0 };
    let v = RegF32 { id: 1 };
    let d = RegF32 { id: 2 };
    execution::Row {
        step_index: 0,
        regs: execution::Registers {
            wide: w,
            weight: w,
            value: v,
            numerator: d,
            mass: d,
            dst_numerator: v,
            dst_mass: d,
        },
        weight: 0x40400000,
        half: Some(0x4040),
        wide: 0x40400000,
        value: 0x3f800000,
    }
}

spec fn pair() -> Pair {
    Pair { numerator: 0x40400000, mass: 0x40400000 }
}

spec fn tail() -> store::Tail {
    let d = row().regs.dst_mass;
    store::Tail {
        regs: norm::Registers {
            numerator: row().regs.dst_numerator,
            mass: d,
            reciprocal: d,
            quotient: d,
        },
        addr: Reg64 { id: 0 },
        tmp_h: None,
    }
}

spec fn half() -> store::Tail {
    store::Tail {
        regs: norm::Registers { quotient: row().regs.dst_numerator, ..tail().regs },
        tmp_h: Some(Reg16 { id: 0 }),
        ..tail()
    }
}

spec fn run(base: ThreadContext, gap: Seq<FlatPtxLine>, t: store::Tail, address: int) -> Run {
    let init = ThreadState {
        f: seq![Some(row().weight), Some(row().value), Some(0int)],
        rd: seq![Some(address)],
        ..spec_initial_state_for_counts(0, 1, 0, 1, 3, map![17int => 7int, 20int => 9int])
    };
    let ctx = ThreadContext {
        target_arch: TargetArch::Sm120,
        params_u64: map![0u32 => 16u64],
        scalar_choices: |i: nat|
            if i < 2 {
                0x40400000int
            } else if i == 2 {
                0x3eaaaaabint
            } else if i == 3 {
                0x3f800000int
            } else {
                0x3f80int
            },
        ..base
    };
    let lines = seq![
        FlatPtxLine::Inst { inst: row().regs.fma() },
        FlatPtxLine::Inst { inst: row().regs.add() },
    ] + gap + seq![
        FlatPtxLine::Inst { inst: t.regs.rcp() },
        FlatPtxLine::Inst { inst: t.regs.mul() },
        FlatPtxLine::Inst { inst: t.instruction() },
    ];
    Run { init, lines, ctx, params: seq![] }
}

proof fn words()
    ensures
        ({
            let a = TargetArch::Sm120;
            let d = pair().mass;
            &&& row().converted(a) && row().in_range(Pair { numerator: 0, mass: 0 })
            &&& fma_rn_f32(a, d, row().value, 0).allows(d)
            &&& add_rn_f32(a, 0, d).allows(d)
            &&& Storage::F32.decode(d) == 3real
            &&& norm::in_range(a, pair())
            &&& 0real < normalization::radius(a, d, d) < 3real / 1000000real
            &&& rcp_approx_ftz_f32(a, d).allows(0x3eaaaaab)
            &&& mul_rn_f32(a, d, 0x3eaaaaab).allows(0x3f800000)
        }),
{
    sfu_enclosures();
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
        let b = Storage::Bf16;
        let a = TargetArch::Sm120;
        let h = spec_hw_profile(a);
        let d = binary_value(t, 0x40400000);
        let add = rat_add(binary_value(t, 0), d);
        let fma = rounding::fma_exact(0x40400000, 0x3f800000, 0);
        let mul = rat_mul(d, binary_value(t, 0x3eaaaaab));
        &&& t.sign_bit() == 0x80000000 && t.finite(0) && t.finite(0x40400000)
        &&& t.finite(0x3f800000) && t.finite(0x3eaaaaab)
        &&& t.decode(0x40400000) == 3real
        &&& b.finite(0x4040) && b.castable(rat_real(d)) && rn_cell(b, 0x4040, d, false)
        &&& spec_hw_bf16_cast_axiom(h, d, binary_value(b, 0x4040))
        &&& spec_hw_f32_finite(h, d)
        &&& row().in_range(Pair { numerator: 0, mass: 0 })
        &&& t.castable(rat_real(add)) && rn_cell(t, 0x40400000, add, false)
        &&& t.castable(rat_real(fma)) && rn_cell(t, 0x40400000, fma, false)
        &&& t.castable(rat_real(mul)) && rn_cell(t, 0x3f800000, mul, false)
        &&& spec_hw_f32_round_axiom(d, add, h.f32_add_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(d, fma, h.f32_fma_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(
            binary_value(t, 0x3f800000),
            mul,
            h.f32_mul_rel,
            h.f32_subnormal_abs,
        )
        &&& norm::in_range(a, pair())
        &&& 0real < normalization::radius(a, 0x40400000, 0x40400000) < 3real / 1000000real
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 65536);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use ScalarResult::lemma_from_codes;

}

proof fn cast_word()
    ensures
        cvt_rn_bf16_f32(TargetArch::Sm120, 0x3f800000).allows(0x3f80),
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
        let b = Storage::Bf16;
        let a = TargetArch::Sm120;
        let x = binary_value(t, 0x3f800000);
        &&& t.sign_bit() == 0x80000000 && t.finite(0x3f800000)
        &&& b.finite(0x3f80) && b.castable(rat_real(x))
        &&& rn_cell(b, 0x3f80, x, false)
        &&& spec_hw_bf16_cast_axiom(spec_hw_profile(a), x, binary_value(b, 0x3f80))
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 65536);
    broadcast use ScalarResult::lemma_from_codes;

}

proof fn half_range()
    ensures
        half().in_range(TargetArch::Sm120, pair()),
        narrowing::reserve(TargetArch::Sm120, pair()) > 1real / 1000000real,
{
    hide(normalization::radius);
    hide(cvt_rn_bf16_f32);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    hide(rcp_approx_ftz_f32);
    hide(mul_rn_f32);
    words();
    let a = TargetArch::Sm120;
    reveal(vstd::arithmetic::power::pow);
    reveal(dy_int_to_rat);
    reveal(dy_to_rat);
    assert({
        let p = spec_hw_profile(TargetArch::Sm120);
        &&& real_dy(p.bf16_cast_rel) == 1real / 256real
        &&& real_dy(p.bf16_cast_abs) >= 0real
        &&& two(128) - two(119) > 2real
    }) by (compute);
    let c = normalization::radius(a, pair().numerator, pair().mass);
    assert(narrowing::magnitude(a, pair()) == (3real + c) / 3real);
    assert(1real <= narrowing::magnitude(a, pair()) <= 2real);
}

proof fn prefix_row(base: ThreadContext, gap: Seq<FlatPtxLine>, t: store::Tail, address: int)
    ensures
        ({
            let r = run(base, gap, t, address);
            let steps = execution::steps(r.lines, r.ctx, r.init, seq![row()]);
            &&& trace::path(r, 2)
            &&& r.before(2).pc == 2 && r.before(2).scalar_ordinal == 2
            &&& r.before(2).rd == r.init.rd && r.before(2).h == r.init.h
            &&& r.before(2).f.len() == 3 && r.before(2).mem == r.init.mem
            &&& at(steps, 1) == pair() && admissible(r.ctx.target_arch, steps)
            &&& spec_current_f(r.before(2), tail().regs.numerator) == Ok(pair().numerator)
            &&& spec_current_f(r.before(2), tail().regs.mass) == Ok(pair().mass)
        }),
{
    hide(spec_step);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    let r = run(base, gap, t, address);
    let a = r.ctx.target_arch;
    let steps = execution::steps(r.lines, r.ctx, r.init, seq![row()]);
    words();
    execution::lemma_execute(r.lines, r.ctx, r.init, row(), Pair { numerator: 0, mass: 0 });
    op::lemma_resolve_scalar(fma_rn_f32(a, row().wide, row().value, 0), pair().numerator);
    op::lemma_resolve_scalar(add_rn_f32(a, 0, row().weight), pair().mass);
    assert(r.before(0) == r.init);
    trace::lemma_path(r, 0);
    assert(spec_step(r.lines, r.ctx, r.init) == StepOutcome::Next(r.before(1)));
    trace::lemma_path(r, 1);
    assert(spec_step(r.lines, r.ctx, r.before(1)) == StepOutcome::Next(r.before(2)));
    assert(steps[0] == row().selected(r.lines, r.ctx, r.init));
    assert forall|i: int| 0 <= i < steps.len() implies #[trigger] steps[i].allowed(
        a,
        at(steps, i),
    ) by {
        assert(i == 0);
    }
}

proof fn fetched(base: ThreadContext) {
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_load_u32_le);
    hide(spec_step_mem_event);
    hide(rcp_approx_ftz_f32);
    hide(mul_rn_f32);
    let r = run(base, seq![], tail(), 20);
    let a = r.ctx.target_arch;
    let steps = execution::steps(r.lines, r.ctx, r.init, seq![row()]);
    let y = Cut::point(1real);
    let tol = Cut::point(1real / 1000000real);
    words();
    prefix_row(base, seq![], tail(), 20);
    assert(tail().reaches(r, row(), 2));
    store::lemma_arrival(r, row(), 2, tail(), pair());
    assert(tail().fetch(r.lines, r.before(2), effects::f32_address(r.ctx, 0, seq![1int])));
    lemma_point(1real);
    lemma_point(1real / 1000000real);
    lemma_prefix(a, steps, 1, y);
    lemma_mul_points(1real, 3real);
    lemma_add_points(3real, -3real);
    assert(signed(steps, 1, y) == Cut::point(0real));
    lemma_abs_point(0real);
    let c = normalization::radius(a, pair().numerator, pair().mass);
    lemma_add_points(0real, c);
    lemma_mul_points(1real / 1000000real, 3real);
    lemma_point_order(c, 3real / 1000000real);
    lemma_mul_points(0real, 3real);
    lemma_point_order(c, 0real);
    assert(!store::budget(a, steps, y, Cut::point(0real)));
    store::lemma_finish(r, 2, tail(), 20, steps, y, tol);
    op::lemma_resolve_scalar(rcp_approx_ftz_f32(a, pair().mass), 0x3eaaaaab);
    op::lemma_resolve_scalar(mul_rn_f32(a, pair().numerator, 0x3eaaaaab), 0x3f800000);
    assert(r.before(3).f[2] == Some(0x3eaaaaabint));
    assert(r.before(4).f[2] == Some(0x3f800000int));
    assert(r.event(4) matches Some(ev) && ev.is_write && ev.addr == 20 && ev.bytes
        == spec_u32_le_bytes(0x3f800000));
    assert(spec_load_u32_le(r.before(5).mem, 20) == 0x3f800000);
}

proof fn wrong_sources_and_cell(base: ThreadContext) {
    hide(spec_trace_state_after);
    let r = run(base, seq![], tail(), 20);
    prefix_row(base, seq![], tail(), 20);
    let s = r.before(2);
    let regs = tail().regs;
    assert(!tail().fetch(r.lines, s, effects::f32_address(r.ctx, 0, seq![0int])));
    let wrong = r.lines.update(
        4,
        FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32 { addr_rd: tail().addr, val_f: regs.numerator },
        },
    );
    assert(!tail().fetch(wrong, s, 20));
    let bad = norm::Registers { reciprocal: regs.numerator, ..regs };
    let clobber = r.lines.update(2, FlatPtxLine::Inst { inst: bad.rcp() }).update(
        3,
        FlatPtxLine::Inst { inst: bad.mul() },
    );
    assert(!(store::Tail { regs: bad, ..tail() }).fetch(clobber, s, 20));
    let swapped = norm::Registers {
        mass: regs.numerator,
        numerator: regs.mass,
        reciprocal: regs.numerator,
        ..regs
    };
    let lines = r.lines.update(2, FlatPtxLine::Inst { inst: swapped.rcp() }).update(
        3,
        FlatPtxLine::Inst { inst: swapped.mul() },
    );
    let other = store::Tail { regs: swapped, ..tail() };
    assert(other.fetch(lines, s, 20));
    assert(swapped.ready(lines, s, pair()));
    assert(!other.follows(row()));
}

// A branch skips a same-value write. Its label consumes a step, so the
// dynamic entry, the PC and the scalar ordinal are all different.
spec fn overwrite(dst: RegF32) -> FlatPtxLine {
    FlatPtxLine::Inst {
        inst: KernelInst::MovF32 { dst_f: dst, src_f32: F32Operand::Reg { reg: dst } },
    }
}

spec fn exit_gap() -> Seq<FlatPtxLine> {
    seq![
        FlatPtxLine::Branch { target_label: 2 },
        overwrite(half().regs.mass),
        FlatPtxLine::Label { id: 2 },
    ]
}

// Follow the branch on a symbolic instruction sequence. Resolving its label
// does not require unfolding the operand banks, initial memory or FMA choice.
proof fn exit_path(r: Run)
    requires
        r.before(2).pc == 2,
        r.lines.len() > 4,
        r.lines[0] is Inst,
        r.lines[1] is Inst,
        r.lines[2] == (FlatPtxLine::Branch { target_label: 2 }),
        r.lines[3] is Inst,
        r.lines[4] == (FlatPtxLine::Label { id: 2 }),
    ensures
        trace::path(r, 4),
        r.before(4) == spec_with_pc(r.before(2), 5),
        forall|j: nat|
            1 < j < 4 ==> trace::destination(r.lines[#[trigger] r.before(j).pc as int]) == None,
{
    hide(spec_trace_state_after);
    let s = r.before(2);
    reveal_with_fuel(spec_find_label_from, 6);
    assert(spec_step(r.lines, r.ctx, s) == StepOutcome::Next(spec_with_pc(s, 4)));
    trace::lemma_path(r, 2);
    assert(r.before(3) == spec_with_pc(s, 4));
    trace::lemma_path(r, 3);
    assert(r.before(4) == spec_with_pc(s, 5));
    assert forall|j: nat| 1 < j < 4 implies trace::destination(
        r.lines[#[trigger] r.before(j).pc as int],
    ) == None by {
        assert(j == 2 || j == 3);
    }
}

proof fn through_exit(base: ThreadContext)
    ensures
        ({
            let r = run(base, exit_gap(), half(), 18);
            let raw = execution::Row { half: None, ..row() };
            let steps = execution::steps(r.lines, r.ctx, r.init, seq![raw]);
            &&& admissible(r.ctx.target_arch, steps)
            &&& at(steps, 1) == pair() && steps.len() == 1
            &&& trace::path(r, 4) && r.before(4).scalar_ordinal == 2
            &&& r.before(4).mem == r.init.mem
            &&& half().fetch(r.lines, r.before(4), element::address(Storage::Bf16, 16, 1))
            &&& spec_current_f(r.before(4), half().regs.mass) == Ok(pair().mass)
            &&& spec_current_f(r.before(4), half().regs.numerator) == Ok(pair().numerator)
        }),
{
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    let r = run(base, exit_gap(), half(), 18);
    prefix_row(base, exit_gap(), half(), 18);
    exit_path(r);
    let raw = execution::Row { half: None, ..row() };
    store::lemma_arrival(r, raw, 4, half(), pair());
    let steps = execution::steps(r.lines, r.ctx, r.init, seq![raw]);
    let old = execution::steps(r.lines, r.ctx, r.init, seq![row()]);
    assert(steps[0].out == old[0].out);
    assert(old[0].allowed(r.ctx.target_arch, at(old, 0)));
    assert forall|i: int| 0 <= i < steps.len() implies #[trigger] steps[i].allowed(
        r.ctx.target_arch,
        at(steps, i),
    ) by {
        assert(i == 0);
    }
}

proof fn half_budget(steps: Seq<Step>)
    requires
        admissible(TargetArch::Sm120, steps),
        steps.len() == 1,
        at(steps, 1) == pair(),
    ensures
        ({
            let a = TargetArch::Sm120;
            let tol = Cut::point(1real / 1000000real);
            let y = Cut::point(1real);
            let total = Cut::point(1real / 1000000real + narrowing::reserve(a, pair()));
            &&& total.wf()
            &&& store::budget(a, steps, y, tol)
            &&& !store::budget(a, steps, y, half().inherited(a, pair(), tol))
            &&& store::budget(a, steps, y, half().inherited(a, pair(), total))
        }),
{
    hide(narrowing::reserve);
    let a = TargetArch::Sm120;
    let y = Cut::point(1real);
    let c = normalization::radius(a, pair().numerator, pair().mass);
    let t = 1real / 1000000real;
    let b = narrowing::reserve(a, pair());
    words();
    half_range();
    lemma_point(1real);
    lemma_prefix(a, steps, 1, y);
    lemma_mul_points(1real, 3real);
    lemma_add_points(3real, -3real);
    assert(signed(steps, 1, y) == Cut::point(0real));
    lemma_abs_point(0real);
    lemma_add_points(0real, c);
    lemma_add_points(b, 0real);
    lemma_add_points(t + b, -b);
    lemma_add_points(t, -b);
    lemma_point(t + b);
    lemma_mul_points(t, 3real);
    lemma_mul_points(t - b, 3real);
    lemma_point_order(c, t * 3real);
    lemma_point_order(c, (t - b) * 3real);
}

proof fn stored_half(base: ThreadContext) {
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_load_u16_le);
    hide(rcp_approx_ftz_f32);
    hide(mul_rn_f32);
    hide(cvt_rn_bf16_f32);
    hide(narrowing::reserve);
    let r = run(base, exit_gap(), half(), 18);
    let a = r.ctx.target_arch;
    let raw = execution::Row { half: None, ..row() };
    let steps = execution::steps(r.lines, r.ctx, r.init, seq![raw]);
    let total = Cut::point(1real / 1000000real + narrowing::reserve(a, pair()));
    words();
    cast_word();
    half_range();
    through_exit(base);
    half_budget(steps);
    lemma_point(1real);
    // 18 is aligned for this BF16 store but would not be aligned for F32.
    assert(18int % crate::effects::element::width(half().dtype()) as int == 0) by (compute);
    store::lemma_finish(r, 4, half(), 18, steps, Cut::point(1real), total);
    op::lemma_resolve_scalar(rcp_approx_ftz_f32(a, pair().mass), 0x3eaaaaab);
    op::lemma_resolve_scalar(mul_rn_f32(a, pair().numerator, 0x3eaaaaab), 0x3f800000);
    op::lemma_resolve_scalar(cvt_rn_bf16_f32(a, 0x3f800000), 0x3f80);
    assert(r.before(5).f[2] == Some(0x3eaaaaabint));
    assert(r.before(6).f[1] == Some(0x3f800000int));
    assert(r.before(7).h[0] == Some(0x3f80int) && r.before(7).scalar_ordinal == 5);
    assert(r.event(6) matches Some(ev) && ev.width == 2 && ev.addr == 18 && ev.bytes =~= seq![
        128int,
        63int,
    ]);
    assert(spec_load_u16_le(r.before(7).mem, 18) == 0x3f80);
    assert(r.before(7).mem[17] == 7 && r.before(7).mem[20] == 9);
}

proof fn reject_overwrite(base: ThreadContext, mass: bool) {
    hide(spec_trace_state_after);
    let dst = if mass {
        half().regs.mass
    } else {
        half().regs.numerator
    };
    let gap = seq![overwrite(dst)];
    let r = run(base, gap, half(), 18);
    prefix_row(base, gap, half(), 18);
    assert(trace::destination(r.lines[r.before(2).pc as int]) == Some(dst));
    assert(!half().reaches(r, row(), 3));
}

proof fn reject_scratch_and_address(base: ThreadContext) {
    hide(spec_trace_state_after);
    let bad = store::Tail { tmp_h: Some(Reg16 { id: 1 }), ..half() };
    let r = run(base, seq![], bad, 18);
    prefix_row(base, seq![], bad, 18);
    let s = r.before(2);
    assert(!bad.fetch(r.lines, s, 18));
    assert(!half().fetch(r.lines, s, 18));
    let good = run(base, seq![], half(), 18);
    assert(half().fetch(good.lines, s, 18));
    assert(!tail().fetch(good.lines, s, 18));
    assert(!half().fetch(good.lines, s, element::address(Storage::F32, 16, 1)));
    let odd = spec_set_rd(s, 0, 19);
    let h = half().tmp_h->Some_0;
    assert(!half().fetch(good.lines, odd, 18));
    assert(bf16::spec_address(odd, h, half().addr) == Err(
        StepFault::MisalignedAccess { addr: 19, align_bytes: 2 },
    ));
    let end = 18446744073709551615int;
    assert(bf16::spec_address(spec_set_rd(s, 0, end), h, half().addr) == Err(
        StepFault::AddressOutOfRange { addr: end, width_bytes: 2 },
    ));
}

} // verus!
