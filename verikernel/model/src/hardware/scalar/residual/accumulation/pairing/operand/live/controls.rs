//! A load of one, a move of the identical word, a weight selection, then
//! a row that reuses the V register for its output and a second load.
use super::*;
use crate::counted_loop;

verus! {

spec fn row() -> execution::Row {
    execution::Row {
        step_index: 3,
        regs: execution::Registers {
            value: RegF32 { id: 0 },
            weight: RegF32 { id: 1 },
            mass: RegF32 { id: 2 },
            numerator: RegF32 { id: 2 },
            wide: RegF32 { id: 3 },
            dst_numerator: RegF32 { id: 0 },
            dst_mass: RegF32 { id: 2 },
        },
        value: 0x3f800000,
        weight: 0x3f808000,
        half: Some(0x3f80),
        wide: 0x3f800000,
    }
}

spec fn example(ctx: ThreadContext, overwrite: bool) -> Run {
    let regs = row().regs;
    let read = FlatPtxLine::Inst {
        inst: KernelInst::LdGlobalBf16ToF32 {
            dst_f: regs.value,
            tmp_h: Reg16 { id: 0 },
            addr_rd: Reg64 { id: 0 },
        },
    };
    let lines = seq![
        read,
        FlatPtxLine::Inst {
            inst: KernelInst::MovF32 {
                dst_f: if overwrite {
                    regs.value
                } else {
                    regs.wide
                },
                src_f32: F32Operand::Bits { bits: 0x3f800000 },
            },
        },
        FlatPtxLine::Inst {
            inst: KernelInst::SelpF32 {
                dst_f: regs.weight,
                a_f32: F32Operand::Bits { bits: 0 },
                b_f: regs.weight,
                pred: Pred { id: 0 },
            },
        },
        FlatPtxLine::Inst { inst: regs.fma() },
        FlatPtxLine::Inst { inst: regs.add() },
        read,
    ];
    let mem = Map::empty().insert(0int, 0x80int).insert(1int, 0x3fint);
    let init = ThreadState {
        scalar_ordinal: 7,
        rd: seq![Some(0int)],
        p: seq![Some(false)],
        f: seq![None, Some(row().weight), Some(0int), Some(row().wide)],
        ..spec_initial_state_for_counts(1, 1, 0, 1, 4, mem)
    };
    Run {
        lines,
        ctx: ThreadContext { target_arch: TargetArch::Sm90a, ..ctx },
        init,
        params: seq![],
    }
}

proof fn read(r: Run, n: nat)
    requires
        r.before(n).pc == n,
        n == 0 || n == 5,
        r.lines == example(r.ctx, false).lines || r.lines == example(r.ctx, true).lines,
        r.before(n).mem == example(r.ctx, false).init.mem,
        r.before(n).rd == seq![Some(0int)],
        r.before(n).h.len() == 1,
        r.before(n).f.len() == 4,
    ensures
        spec_is_next(r.lines, r.ctx, r.before(n)),
        ({
            let s = r.before(n);
            let t = spec_next_state(r.lines, r.ctx, s);
            &&& t.pc == n + 1 && t.scalar_ordinal == s.scalar_ordinal
            &&& t.f == s.f.update(0, Some(row().value))
            &&& t.mem == s.mem && t.p == s.p && t.rd == s.rd && t.h.len() == 1
        }),
{
    hide(spec_trace_state_after);
    let s = r.before(n);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::Bf16.finite(0x3f80)) by (compute);
    lemma_widen(r.ctx.target_arch, 0x3f80);
    assert(spec_load_u16_le(s.mem, 0) == 0x3f80);
    reveal_with_fuel(spec_first_uninit_byte, 3);
    assert(spec_first_uninit_byte(s.mem, 0, 2) == None);
    assert(r.lines[n as int] == example(r.ctx, false).lines[0]);
}

proof fn setup(ctx: ThreadContext, overwrite: bool)
    ensures
        ({
            let r = example(ctx, overwrite);
            let s = r.before(3);
            &&& s.scalar_ordinal == 7
            &&& s.h.len() == 1 && s.mem == r.init.mem && s.rd == r.init.rd && s.f.len() == 4
            &&& row().ready(r.lines, s, Pair { numerator: 0, mass: 0 })
            &&& spec_current_f(r.before(1), row().regs.value) == Ok(row().value)
            &&& spec_current_f(r.before(2), row().regs.value) == Ok(row().value)
            &&& mask(r, 2, row(), true) && !mask(r, 2, row(), false)
            &&& load(r, 0, row()) == !overwrite
        }),
{
    hide(spec_trace_state_after);
    let r = example(ctx, overwrite);
    assert(r.before(0) == r.init) by {
        reveal(spec_trace_state_after);
    }
    read(r, 0);
    assert(counted_loop::next_prefix(r.lines, r.ctx, r.init, 0, r.init));
    prefix::lemma_extend_prefix(
        r.lines,
        r.ctx,
        r.init,
        0,
        r.init,
        spec_next_state(r.lines, r.ctx, r.init),
    );
    let a = r.before(1);
    prefix::lemma_extend_prefix(r.lines, r.ctx, r.init, 1, a, spec_next_state(r.lines, r.ctx, a));
    let b = r.before(2);
    prefix::lemma_extend_prefix(r.lines, r.ctx, r.init, 2, b, spec_next_state(r.lines, r.ctx, b));
    assert(trace::destination(r.lines[a.pc as int]) == Some(
        if overwrite {
            row().regs.value
        } else {
            row().regs.wide
        },
    ));
    assert(trace::destination(r.lines[b.pc as int]) == Some(row().regs.weight));
    if !overwrite {
        assert forall|j: nat| 0 < j < 3 implies trace::destination(
            r.lines[#[trigger] r.before(j).pc as int],
        ) != Some(row().regs.value) by {
            assert(j == 1 || j == 2);
        }
    }
}

proof fn gap_and_reuse(ctx: ThreadContext, overwrite: bool) {
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(fma_rn_f32);
    hide(add_rn_f32);
    let r = example(ctx, overwrite);
    let s = r.before(3);
    let prior = Pair { numerator: 0, mass: 0 };
    setup(ctx, overwrite);
    signed_zero_and_conversion();
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::Bf16.finite(0x3f80) && Storage::F32.decode(0x3f808000) >= 0real
        && row().in_range(Pair { numerator: 0, mass: 0 })) by (compute);
    lemma_widen(r.ctx.target_arch, row().half->Some_0);
    execution::lemma_execute(r.lines, r.ctx, s, row(), prior);
    trace::lemma_path(r, 3);
    lemma_mask(r, 2, row(), true);
    assert(spec_step(r.lines, r.ctx, s) == StepOutcome::Next(r.before(4)));
    assert(r.before(4) == spec_next_state(r.lines, r.ctx, s));
    assert(r.before(4).scalar_ordinal == 8);
    trace::lemma_path(r, 4);
    assert(spec_step(r.lines, r.ctx, r.before(4)) == StepOutcome::Next(r.before(5)));
    assert(r.before(5) == spec_next_state(r.lines, r.ctx, r.before(4)));
    assert(r.before(5).scalar_ordinal == 9);
    read(r, 5);
    assert(!load(r, 5, row()));
    // Both executions commit the FMA with exactly the same three inputs.
    // Only a write to the unrelated wide register leaves V live.
    assert(spec_current_f(s, row().regs.value) == Ok(row().value));
    if overwrite {
        assert(!load(r, 0, row()));
    } else {
        assert(load(r, 0, row()));
        trace::lemma_carry(r, 0, 3, row().regs.value, 1);
        assert(trace::destination(r.lines[s.pc as int]) == Some(row().regs.value));
    }
}

} // verus!
