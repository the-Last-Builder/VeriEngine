//! The same +0 argument is evaluated on both paths. The extra move
//! preserves the bits even when it breaks the reaching definition.
use super::*;
use crate::counted_loop;

verus! {

spec fn input() -> Input {
    let f = RegF32 { id: 0 };
    Input {
        compare: 0,
        argument: 0,
        regs: select::Registers { src: f, exponential: f, weight: f, mask: Pred { id: 0 } },
    }
}

spec fn row(active: bool) -> execution::Row {
    let w = if active {
        0x3f800000int
    } else {
        0int
    };
    execution::Row {
        step_index: 4,
        regs: execution::Registers {
            wide: RegF32 { id: 1 },
            weight: RegF32 { id: 0 },
            value: RegF32 { id: 2 },
            numerator: RegF32 { id: 2 },
            mass: RegF32 { id: 3 },
            dst_numerator: RegF32 { id: 2 },
            dst_mass: RegF32 { id: 3 },
        },
        weight: w,
        wide: w,
        value: 0,
        half: Some(
            if active {
                0x3f80int
            } else {
                0int
            },
        ),
    }
}

spec fn example(ctx: ThreadContext, active: bool, overwrite: bool, wrong: bool) -> Run {
    let regs = input().regs;
    let use_regs = if wrong {
        select::Registers { mask: Pred { id: 1 }, ..regs }
    } else {
        regs
    };
    let v = row(active);
    let init = ThreadState {
        scalar_ordinal: 7,
        r: seq![
            Some(
                if active {
                    0int
                } else {
                    1int
                },
            ),
        ],
        p: seq![None, Some(active)],
        f: seq![Some(0int), Some(v.wide), Some(0int), Some(0int)],
        ..spec_initial_state_for_counts(2, 0, 1, 0, 4, Map::empty())
    };
    let lines = seq![
        FlatPtxLine::Inst {
            inst: KernelInst::SetpU32 {
                dst_p: regs.mask,
                op: crate::launch::CmpOp::Ge,
                lhs_r: Reg32 { id: 0 },
                rhs_u32: U32Operand::Imm { val: 1 },
            },
        },
        FlatPtxLine::Inst { inst: regs.exp() },
        FlatPtxLine::Inst { inst: use_regs.select() },
        FlatPtxLine::Inst {
            inst: KernelInst::MovF32 {
                dst_f: if overwrite {
                    regs.weight
                } else {
                    v.regs.wide
                },
                src_f32: F32Operand::Reg { reg: regs.weight },
            },
        },
        FlatPtxLine::Inst { inst: v.regs.fma() },
        FlatPtxLine::Inst { inst: v.regs.add() },
    ];
    Run {
        ctx: ThreadContext { target_arch: TargetArch::Sm90a, ..ctx },
        lines,
        init,
        params: seq![],
    }
}

proof fn setup(ctx: ThreadContext, active: bool, overwrite: bool, wrong: bool)
    ensures
        ({
            let r = example(ctx, active, overwrite, wrong);
            &&& r.before(1).pc == 1 && r.before(1).f == r.init.f
            &&& input().prepared(r, 2, active) == !wrong
            &&& !input().prepared(r, 2, !active)
            &&& !input().prepared(r, 1, active)
        }),
{
    let r = example(ctx, active, overwrite, wrong);
    assert(r.before(0) == r.init);
    assert(counted_loop::next_prefix(r.lines, r.ctx, r.init, 0, r.init));
    prefix::lemma_extend_prefix(
        r.lines,
        r.ctx,
        r.init,
        0,
        r.init,
        spec_next_state(r.lines, r.ctx, r.init),
    );
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
    assert(r.lines[2] == (FlatPtxLine::Inst { inst: input().regs.select() }) <==> !wrong);
}

proof fn conversion(active: bool)
    ensures
        row(active).converted(TargetArch::Sm90a),
        row(active).in_range(Pair { numerator: 0, mass: 0 }),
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
        let z = binary_value(t, 0);
        let w = binary_value(t, 0x3f800000);
        &&& t.finite(0) && t.finite(0x3f800000) && t.sign_bit() == 0x80000000
        &&& t.decode(0) == 0real && t.decode(0x3f800000) == 1real
        &&& t.castable(0real) && t.castable(1real)
        &&& u.finite(0) && u.finite(0x3f80)
        &&& u.castable(rat_real(z)) && u.castable(rat_real(w))
        &&& rn_cell(u, 0, z, false) && rn_cell(u, 0x3f80, w, false)
        &&& spec_hw_bf16_cast_axiom(p, z, binary_value(u, 0))
        &&& spec_hw_bf16_cast_axiom(p, w, binary_value(u, 0x3f80))
    }) by (compute);
    vstd::set_lib::lemma_int_range(0, 65536);
    broadcast use ScalarResult::lemma_from_codes;

    assert(cvt_rn_bf16_f32(TargetArch::Sm90a, 0).allows(0));
    assert(cvt_rn_bf16_f32(TargetArch::Sm90a, 0x3f800000).allows(0x3f80));

    if active {
        lemma_widen(TargetArch::Sm90a, 0x3f80);
    } else {
        lemma_widen(TargetArch::Sm90a, 0);
    }
}

proof fn selected_zero(ctx: ThreadContext, active: bool, overwrite: bool) {
    hide(spec_trace_state_after);
    hide(ex2_approx_ftz_f32);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    hide(envelope::RationalRange::contains);
    let r = example(ctx, active, overwrite, false);
    let v = row(active);
    setup(ctx, active, overwrite, false);
    lemma_issue(input(), r, 2, active);
    reveal(vstd::arithmetic::power::pow);
    assert(envelope::flushed(0).num == 0 && Storage::F32.decode(0) == 0real && Storage::F32.decode(
        0x3f800000,
    ) == 1real) by (compute);
    assert(input().word(r, 2) == v.weight);
    let s = r.before(3);
    prefix::lemma_extend_prefix(r.lines, r.ctx, r.init, 3, s, spec_next_state(r.lines, r.ctx, s));
    assert(spec_current_f(r.before(4), v.regs.weight) == Ok(v.weight));
    assert(trace::destination(r.lines[s.pc as int]) == Some(
        if overwrite {
            v.regs.weight
        } else {
            v.regs.wide
        },
    ));
    if overwrite {
        assert(!input().linked(r, 2, v, active));
        assert(!mask(r, 2, v, active));
    } else {
        assert(trace::clear(r, 2, 4, v.regs.weight));
        lemma_mask_at(input(), r, 2, v, active);
    }
    let rows = seq![v];
    let steps = execution::steps(r.lines, r.ctx, r.init, rows);
    conversion(active);
    assert(v.ready(r.lines, r.before(4), Pair { numerator: 0, mass: 0 }));
    assert(execution::ready(r.lines, r.ctx, r.init, rows));
    lemma_point(0real);
    execution::lemma_fold(r.lines, r.ctx, r.init, rows, 1, Cut::point(0real));
    assert(steps[0].weight == input().word(r, 2));
    assert(has_positive(steps, 1) == active);
    assert((Storage::F32.decode(steps[0].out.mass) > 0real) == active);
}

} // verus!
