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

spec fn tail() -> suffix::Tail {
    let d = row().regs.dst_mass;
    suffix::Tail {
        regs: norm::Registers {
            numerator: row().regs.dst_numerator,
            mass: d,
            reciprocal: d,
            quotient: d,
        },
        addr: Reg64 { id: 0 },
    }
}

spec fn example(base: ThreadContext) -> Run {
    let init = ThreadState {
        f: seq![Some(row().weight), Some(row().value), Some(0int)],
        rd: seq![Some(20int)],
        ..spec_initial_state_for_counts(0, 0, 0, 1, 3, Map::empty())
    };
    let ctx = ThreadContext {
        target_arch: TargetArch::Sm120,
        params_u64: map![0u32 => 16u64],
        scalar_choices: |i: nat|
            if i < 2 {
                0x40400000int
            } else if i == 2 {
                0x3eaaaaabint
            } else {
                0x3f800000int
            },
        ..base
    };
    let lines = seq![
        FlatPtxLine::Inst { inst: row().regs.fma() },
        FlatPtxLine::Inst { inst: row().regs.add() },
        FlatPtxLine::Inst { inst: tail().regs.rcp() },
        FlatPtxLine::Inst { inst: tail().regs.mul() },
        FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32 { addr_rd: tail().addr, val_f: tail().regs.quotient },
        },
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

proof fn prefix_row(base: ThreadContext)
    ensures
        ({
            let r = example(base);
            let steps = execution::steps(r.lines, r.ctx, r.init, seq![row()]);
            &&& trace::path(r, 2)
            &&& r.before(2).pc == 2 && r.before(2).scalar_ordinal == 2
            &&& tail().follows(row()) && tail().fetch(
                r.lines,
                r.before(2),
                effects::f32_address(r.ctx, 0, seq![1int]),
            )
            &&& at(steps, 1) == pair() && admissible(r.ctx.target_arch, steps)
            &&& spec_current_f(r.before(2), tail().regs.numerator) == Ok(pair().numerator)
            &&& spec_current_f(r.before(2), tail().regs.mass) == Ok(pair().mass)
        }),
{
    hide(spec_step);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    let r = example(base);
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
    let r = example(base);
    let a = r.ctx.target_arch;
    let steps = execution::steps(r.lines, r.ctx, r.init, seq![row()]);
    let y = Cut::point(1real);
    let tol = Cut::point(1real / 1000000real);
    words();
    prefix_row(base);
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
    assert(!suffix::budget(a, steps, y, Cut::point(0real)));
    suffix::lemma_finish(r, 2, tail(), 20, steps, y, tol);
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
    let r = example(base);
    prefix_row(base);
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
    assert(!(suffix::Tail { regs: bad, ..tail() }).fetch(clobber, s, 20));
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
    let other = suffix::Tail { regs: swapped, ..tail() };
    assert(other.fetch(lines, s, 20));
    assert(swapped.ready(lines, s, pair()));
    assert(!other.follows(row()));
}

} // verus!
