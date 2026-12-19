//! 257/256 rounds to 1 on the numerator path only. A subsequent masked
//! -0 uses the same live V and leaves both in-place totals unchanged.
use super::*;

verus! {

spec fn live() -> Row {
    Row {
        step_index: 0,
        regs: Registers {
            wide: RegF32 { id: 0 },
            value: RegF32 { id: 1 },
            numerator: RegF32 { id: 2 },
            weight: RegF32 { id: 3 },
            mass: RegF32 { id: 4 },
            dst_numerator: RegF32 { id: 2 },
            dst_mass: RegF32 { id: 4 },
        },
        weight: 0x3f808000,
        half: Some(0x3f80),
        wide: 0x3f800000,
        value: 0x40000000,
    }
}

spec fn masked() -> Row {
    let zero = RegF32 { id: 5 };
    Row {
        step_index: 2,
        regs: Registers { wide: zero, weight: zero, ..live().regs },
        weight: 0x80000000,
        half: Some(0x8000),
        wide: 0x80000000,
        value: live().value,
    }
}

spec fn seed() -> Pair {
    Pair { numerator: 0, mass: 0 }
}

spec fn totals() -> Pair {
    Pair { numerator: 0x40000000, mass: 0x3f808000 }
}

proof fn words()
    ensures
        ({
            let a = TargetArch::Sm90a;
            let t = Storage::F32;
            &&& live().converted(a) && live().in_range(seed())
            &&& masked().converted(a) && masked().in_range(totals())
            &&& t.decode(live().weight) == 257real / 256real
            &&& t.decode(live().wide) == 1real
            &&& t.decode(masked().weight) == 0real
            &&& fma_rn_f32(a, live().wide, live().value, 0).allows(totals().numerator)
            &&& add_rn_f32(a, 0, live().weight).allows(totals().mass)
            &&& fma_rn_f32(a, masked().wide, masked().value, totals().numerator).allows(
                totals().numerator,
            )
            &&& add_rn_f32(a, totals().mass, masked().weight).allows(totals().mass)
        }),
{
    signed_zero_and_conversion();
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
        let h = spec_hw_profile(TargetArch::Sm90a);
        let n = binary_value(t, 0x40000000);
        let d = binary_value(t, 0x3f808000);
        let n1 = rounding::fma_exact(0x3f800000, 0x40000000, 0);
        let d1 = rat_add(binary_value(t, 0), d);
        let n2 = rounding::fma_exact(0x80000000, 0x40000000, 0x40000000);
        let d2 = rat_add(d, binary_value(t, 0x80000000));
        &&& t.sign_bit() == 0x80000000 && t.finite(0) && t.finite(0x80000000)
        &&& t.finite(0x3f808000) && t.finite(0x3f800000) && t.finite(0x40000000)
        &&& t.decode(0x3f808000) == 257real / 256real && t.decode(0x3f800000) == 1real
        &&& t.decode(0x80000000) == 0real
        &&& Storage::Bf16.finite(0x3f80) && Storage::Bf16.finite(0x8000)
        &&& live().in_range(seed()) && masked().in_range(totals())
        &&& t.castable(rat_real(n1)) && t.castable(rat_real(d1))
        &&& t.castable(rat_real(n2)) && t.castable(rat_real(d2))
        &&& rn_cell(t, 0x40000000, n1, false) && rn_cell(t, 0x3f808000, d1, false)
        &&& rn_cell(t, 0x40000000, n2, false) && rn_cell(t, 0x3f808000, d2, false)
        &&& spec_hw_f32_round_axiom(n, n1, h.f32_fma_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(d, d1, h.f32_add_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(n, n2, h.f32_fma_rel, h.f32_subnormal_abs)
        &&& spec_hw_f32_round_axiom(d, d2, h.f32_add_rel, h.f32_subnormal_abs)
    }) by (compute);
    lemma_widen(TargetArch::Sm90a, live().half->Some_0);
    lemma_widen(TargetArch::Sm90a, masked().half->Some_0);
    vstd::set_lib::lemma_int_range(0, 0x100000000);
    broadcast use ScalarResult::lemma_from_codes;

}

// The midpoint 257/256 is not a BF16 word. Using the weight register
// directly gives 257/128, not the narrowed result 2, for any requests.
proof fn native(base: ThreadContext) {
    hide(spec_step);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    let a = TargetArch::Sm90a;
    let ctx = ThreadContext { target_arch: a, ..base };
    let r = Registers { wide: live().regs.weight, ..live().regs };
    let row = Row { regs: r, half: None, wide: live().weight, ..live() };
    let lines = seq![FlatPtxLine::Inst { inst: r.fma() }, FlatPtxLine::Inst { inst: r.add() }];
    let s = ThreadState {
        f: seq![None, Some(0x40000000int), Some(0int), Some(0x3f808000int), Some(0int)],
        ..spec_initial_state_for_counts(0, 0, 0, 0, 5, Map::empty())
    };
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
        let add = rat_add(binary_value(t, 0), binary_value(t, 0x3f808000));
        let fma = rounding::fma_exact(0x3f808000, 0x40000000, 0);
        &&& t.sign_bit() == 0x80000000 && t.finite(0) && t.finite(0x3f808000) && t.finite(
            0x40000000,
        )
        &&& t.decode(0x3f808000) == 257real / 256real && t.decode(0x40008000) == 257real / 128real
        &&& t.castable(rat_real(add)) && t.castable(rat_real(fma))
        &&& rn_cell(t, 0x3f808000, add, false) && rn_cell(t, 0x40008000, fma, false)
        &&& t.castable(t.decode(0x3f808000) * t.decode(0x40000000) + t.decode(0))
        &&& t.castable(t.decode(0) + t.decode(0x3f808000))
    }) by (compute);
    super::super::super::controls::pair(
        a,
        0,
        0,
        row.weight,
        row.value,
        row.wide,
        0x40008000,
        row.weight,
    );
    lemma_execute(lines, ctx, s, row, seed());
    let step = row.selected(lines, ctx, s);
    assert(step.out.numerator == 0x40008000 && step.out.mass == row.weight);
    assert(cast_charge(a, step.weight, step.half) == 0real);
    assert(!(Step { half: Some(0x3f80), ..step }).allowed(a, seed()));
}

proof fn fetched(base: ThreadContext) {
    hide(spec_step);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    let a = TargetArch::Sm90a;
    let ctx = ThreadContext {
        target_arch: a,
        scalar_choices: |k: nat|
            if k == 7 || k == 9 {
                0x40000000int
            } else {
                0x3f808000int
            },
        ..base
    };
    let s = ThreadState {
        scalar_ordinal: 7,
        f: seq![
            Some(0x3f800000int),
            Some(0x40000000int),
            Some(0int),
            Some(0x3f808000int),
            Some(0int),
            Some(0x80000000int),
        ],
        ..spec_initial_state_for_counts(0, 0, 0, 0, 6, Map::empty())
    };
    let r = live().regs;
    let lines = seq![
        FlatPtxLine::Inst {
            inst: KernelInst::FmaRnF32 {
                dst_f: r.numerator,
                a_f: r.wide,
                b_f: r.value,
                c_f: r.numerator,
            },
        },
        FlatPtxLine::Inst {
            inst: KernelInst::AddRnF32 {
                dst_f: r.mass,
                lhs_f: r.mass,
                rhs_f32: F32Operand::Reg { reg: r.weight },
            },
        },
        FlatPtxLine::Inst { inst: masked().regs.fma() },
        FlatPtxLine::Inst { inst: masked().regs.add() },
    ];
    words();
    // These registers and arithmetic words are valid for the rounded path.
    // Neither omitting its witness nor replacing it by the other tie works.
    let missing = Row { half: None, ..live() };
    assert(missing.ready(lines, s, seed()) && !missing.converted(a));
    assert(!(Row { half: Some(0x3f81), ..live() }).converted(a));
    assert(!(Row { half: None, wide: 0, ..masked() }).converted(a));
    lemma_execute(lines, ctx, s, live(), seed());
    let step = live().selected(lines, ctx, s);
    assert(!(Step { half: None, ..step }).allowed(a, seed()));
    assert(!(Step { half: Some(0x3f81), ..step }).allowed(a, seed()));
    op::lemma_resolve_scalar(fma_rn_f32(a, live().wide, live().value, 0), totals().numerator);
    op::lemma_resolve_scalar(add_rn_f32(a, 0, live().weight), totals().mass);
    advance(lines, ctx, s, 0);
    advance(lines, ctx, s, 1);
    let next = spec_trace_state_after(lines, ctx, s, 2);
    assert(next.scalar_ordinal == 9 && next.f[2] == Some(0x40000000int));
    assert(next.f[4] == Some(0x3f808000int));
    assert(masked().ready(lines, next, totals()));
    assert(!masked().ready(lines, next, seed()));
    let rows = seq![live(), masked()];
    let xs = steps(lines, ctx, s, rows);
    assert(xs[0].out == totals());
    assert(ready(lines, ctx, s, rows)) by {
        assert forall|i: int| 0 <= i < rows.len() implies {
            let row = #[trigger] rows[i];
            let pre = spec_trace_state_after(lines, ctx, s, row.step_index);
            let p = at(xs, i);
            &&& i > 0 ==> rows[i - 1].step_index + 2 <= row.step_index
            &&& row.ready(lines, pre, p)
            &&& row.converted(a)
            &&& row.in_range(p)
        } by {
            assert(i == 0 || i == 1);
        }
    }
    lemma_point(2real);
    lemma_fold(lines, ctx, s, rows, 2, Cut::point(2real));
    op::lemma_resolve_scalar(
        fma_rn_f32(a, masked().wide, masked().value, totals().numerator),
        totals().numerator,
    );
    op::lemma_resolve_scalar(add_rn_f32(a, totals().mass, masked().weight), totals().mass);
    assert(rows[1].committed(lines, ctx, next, totals()));
    assert(xs[1].out == totals());
    assert(has_positive(xs, 2)) by {
        assert(Storage::F32.decode(xs[0].weight) > 0real);
    }
    let out = spec_trace_state_after(lines, ctx, s, 4);
    assert(out.f[2] == Some(0x40000000int) && out.f[4] == Some(0x3f808000int));

    // A cast weight in the add or an uncast weight in the FMA changes the
    // fetched operand. Rebinding the register cannot justify the old word.
    let wrong = Registers { weight: r.wide, ..r };
    let bad_add = lines.update(1, FlatPtxLine::Inst { inst: wrong.add() });
    assert(!live().ready(bad_add, s, seed()));
    assert(!(Row { regs: wrong, ..live() }).ready(bad_add, s, seed()));
    let raw = Registers { wide: r.weight, ..r };
    let bad_fma = lines.update(0, FlatPtxLine::Inst { inst: raw.fma() });
    assert(!live().ready(bad_fma, s, seed()));
    assert(!(Row { regs: raw, ..live() }).ready(bad_fma, s, seed()));

    // Isolate each liveness failure with otherwise matching fetches.
    let clobber = Registers { dst_numerator: r.weight, ..r };
    let bad_weight = lines.update(0, FlatPtxLine::Inst { inst: clobber.fma() });
    assert(!(Row { regs: clobber, ..live() }).ready(bad_weight, s, seed()));
    let lost = Registers { dst_numerator: r.mass, dst_mass: r.value, ..r };
    let alias = seq![
        FlatPtxLine::Inst { inst: lost.fma() },
        FlatPtxLine::Inst { inst: lost.add() },
    ];
    assert(!(Row { regs: lost, ..live() }).ready(alias, s, seed()));
    let overwritten = Registers { dst_mass: r.dst_numerator, ..r };
    let bad_dst = lines.update(1, FlatPtxLine::Inst { inst: overwritten.add() });
    assert(!(Row { regs: overwritten, ..live() }).ready(bad_dst, s, seed()));
}

} // verus!
