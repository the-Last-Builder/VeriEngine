//! Two isolated writers, not a coverage example: each writes its word twice.
use super::*;
use crate::hardware::scalar::rounding::*;
use crate::hardware::scalar::*;
use crate::operational::scalar::*;
use verimath_model::analysis::Cut;

verus! {

spec fn initial() -> ThreadState {
    ThreadState {
        f: seq![Some(0int), Some(0int)],
        ..spec_initial_state_for_counts(0, 0, 1, 1, 2, spec_store_u32_le(Map::empty(), 8, 0))
    }
}

spec fn stores(clear: bool) -> Seq<FlatPtxLine> {
    let id = Reg32 { id: 0 };
    let rd = Reg64 { id: 0 };
    let x = RegF32 { id: 0 };
    let y = RegF32 { id: 1 };
    seq![
        FlatPtxLine::Inst { inst: KernelInst::ReadSpecial { dst_r: id, reg: SpecialReg::TidX } },
        FlatPtxLine::Inst {
            inst: KernelInst::MulWideU32 {
                dst_rd: rd,
                lhs_r: id,
                rhs_u32: U32Operand::Imm { val: 4 },
            },
        },
        FlatPtxLine::Inst { inst: KernelInst::MaxF32 { dst_f: x, lhs_f: x, rhs_f: y } },
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd: rd, val_f: x } },
        FlatPtxLine::Inst {
            inst: KernelInst::StGlobalF32 {
                addr_rd: rd,
                val_f: if clear {
                    y
                } else {
                    x
                },
            },
        },
        FlatPtxLine::Ret,
    ]
}

proof fn lemma_zero()
    ensures
        Storage::F32.finite(0),
        Storage::F32.decode(0) == 0real,
{
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
}

spec fn states(ctx: ThreadContext) -> Seq<ThreadState> {
    let a = 4 * ctx.coords.tid_x;
    let init = initial();
    let first = ThreadState { pc: 1, r: seq![Some(ctx.coords.tid_x as int)], ..init };
    let second = ThreadState { pc: 2, rd: seq![Some(a)], ..first };
    let third = ThreadState { pc: 3, scalar_ordinal: 1, ..second };
    let fourth = ThreadState { pc: 4, mem: spec_store_u32_le(init.mem, a, 0), ..third };
    seq![
        init,
        first,
        second,
        third,
        fourth,
        ThreadState { pc: 5, mem: spec_store_u32_le(fourth.mem, a, 0), ..fourth },
    ]
}

proof fn lemma_max_step(ctx: ThreadContext, clear: bool)
    ensures
        spec_step(stores(clear), ctx, states(ctx)[2]) == StepOutcome::Next(states(ctx)[3]),
{
    hide(spec_step);
    hide(Storage::finite);
    hide(Storage::decode);
    hide(max_f32);
    hide(spec_resolve_scalar);
    let lines = stores(clear);
    let ss = states(ctx);
    let second = ss[2];
    lemma_zero();
    lemma_max_singleton(ctx.target_arch, 0, 0);
    lemma_resolve_scalar(max_f32(ctx.target_arch, 0, 0), (ctx.scalar_choices)(0));
    assert(spec_resolve_scalar(max_f32(ctx.target_arch, 0, 0), (ctx.scalar_choices)(0)) == Ok(
        0int,
    ));
    reveal(spec_scalar_result);
    lemma_scalar_step(lines, ctx, second, lines[2]->Inst_inst, RegF32 { id: 0 }, 2);
    assert(second.f.update(0, Some(0int)) =~= second.f);
    assert(spec_step(lines, ctx, second) == StepOutcome::Next(ss[3]));
}

proof fn lemma_word_offset(x: int, y: int)
    requires
        y == 4,
    ensures
        x * y == 4 * x,
{
    assert(y == 4 ==> x * y == 4 * x) by (nonlinear_arith);
}

proof fn lemma_address_steps(ctx: ThreadContext, clear: bool)
    ensures
        ({
            let lines = stores(clear);
            let ss = states(ctx);
            &&& spec_step(lines, ctx, ss[0]) == StepOutcome::Next(ss[1])
            &&& spec_step(lines, ctx, ss[1]) == StepOutcome::Next(ss[2])
        }),
{
    let lines = stores(clear);
    let ss = states(ctx);
    let a = 4 * ctx.coords.tid_x;
    assert(ss[0].r.update(0, Some(ctx.coords.tid_x as int)) =~= ss[1].r);
    assert(ss[1].rd.update(0, Some(a)) =~= ss[2].rd);
    assert(spec_step(lines, ctx, ss[0]) == StepOutcome::Next(ss[1]));
    assert(spec_wrap64(a) == a);
    lemma_word_offset(ctx.coords.tid_x as int, 4);
    assert(spec_eval_mul_wide_u32(ss[1], Reg32 { id: 0 }, U32Operand::Imm { val: 4 }) == Ok(a));
    assert(spec_step(lines, ctx, ss[1]) == StepOutcome::Next(ss[2]));
}

proof fn lemma_store_steps(ctx: ThreadContext, clear: bool)
    ensures
        ({
            let lines = stores(clear);
            let ss = states(ctx);
            &&& spec_step(lines, ctx, ss[3]) == StepOutcome::Next(ss[4])
            &&& spec_step(lines, ctx, ss[4]) == StepOutcome::Next(ss[5])
            &&& spec_step(lines, ctx, ss[5]) == StepOutcome::Terminated(ss[5])
        }),
{
    let lines = stores(clear);
    let ss = states(ctx);
    assert(spec_step(lines, ctx, ss[3]) == StepOutcome::Next(ss[4]));
    assert(spec_step(lines, ctx, ss[4]) == StepOutcome::Next(ss[5]));
}

proof fn lemma_stores(ctx: ThreadContext, clear: bool)
    ensures
        ({
            let lines = stores(clear);
            let init = initial();
            let a = 4 * ctx.coords.tid_x;
            let events = spec_collect_trace_events(lines, ctx, init, 5);
            &&& spec_trace_ends(
                lines,
                ctx,
                init,
                5,
                StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, 5)),
            )
            &&& events.len() == 2
            &&& events[0].bytes == events[1].bytes && events[1].bytes == spec_u32_le_bytes(0)
            &&& events[0].is_write && events[0].addr == a && events[0].width == 4
            &&& events[1].is_write && events[1].addr == a && events[1].width == 4
            &&& ideal_after(lines, ctx, init, 4) matches Some(v) && v.words.get(a) == Some(
                Cut::point(0real),
            )
            &&& ideal_after(lines, ctx, init, 5) matches Some(v) && v.words.get(a) == (if clear {
                None
            } else {
                Some(Cut::point(0real))
            })
        }),
{
    hide(spec_step);
    hide(Storage::finite);
    hide(Storage::decode);
    let lines = stores(clear);
    let init = initial();
    let a = 4 * ctx.coords.tid_x;
    lemma_zero();
    lemma_address_steps(ctx, clear);
    lemma_max_step(ctx, clear);
    lemma_store_steps(ctx, clear);
    reveal_with_fuel(spec_trace_state_after, 6);
    reveal_with_fuel(spec_trace_ends, 6);
    reveal_with_fuel(spec_collect_trace_events_from, 6);
    let events = spec_collect_trace_events(lines, ctx, init, 5);
    assert(events.len() == 2);
    let reg = IdealValues { regs: Map::empty().insert(0u32, Cut::point(0real)), ..empty_ideal() };
    let stored = IdealValues { words: reg.words.insert(a, Cut::point(0real)), ..reg };
    assert(ideal_after(lines, ctx, init, 0) == Some(empty_ideal()));
    assert(ideal_after(lines, ctx, init, 1) == Some(empty_ideal()));
    assert(ideal_after(lines, ctx, init, 2) == Some(empty_ideal()));
    assert(ideal_after(lines, ctx, init, 3) == Some(reg));
    assert(ideal_after(lines, ctx, init, 4) == Some(stored));
}

proof fn example_equal_bits(ctx: ThreadContext, clear: bool) {
    hide(ideal_after);
    hide(spec_trace_ends);
    hide(spec_step);
    hide(store_override);
    hide(Storage::finite);
    hide(Storage::decode);
    let lines = stores(clear);
    // Even when the last store clears the override, Max is not transport.
    assert(!spec_transport_inst(lines[2]->Inst_inst));
    assert(!transport_lines(lines));
    let init = initial();
    let contexts = Seq::new(
        2,
        |t: int| ThreadContext { coords: ThreadCoords { tid_x: t as u32, ..ctx.coords }, ..ctx },
    );
    let ns = seq![5nat, 5nat];
    let traces = isolated_traces(lines, contexts, init, ns);
    lemma_stores(contexts[0], clear);
    lemma_stores(contexts[1], clear);
    assert forall|t: int| 0 <= t < 2 implies {
        let c = #[trigger] contexts[t];
        &&& c.params_u32 == contexts[0].params_u32
        &&& c.params_u64 == contexts[0].params_u64
        &&& spec_trace_ends(
            lines,
            c,
            init,
            ns[t],
            StepOutcome::Terminated(spec_trace_state_after(lines, c, init, ns[t])),
        )
        &&& ideal_after(lines, c, init, ns[t]) is Some
    } by {
        assert(t == 0 || t == 1);
    }
    assert forall|t: int, i: int, u: int, j: int|
        occurrence(traces, t, i) && occurrence(traces, u, j) && t != u implies !conflicts(
        #[trigger] traces[t][i],
        #[trigger] traces[u][j],
    ) by {
        assert(t == 0 && u == 1 || t == 1 && u == 0);
        assert(i == 0 || i == 1);
        assert(j == 0 || j == 1);
    }
    assert forall|a: int| a % 4 == 0 implies #[trigger] cell::whole(traces, a, 4) by {
        assert forall|t: int, i: int| occurrence(traces, t, i) implies {
            let e = #[trigger] traces[t][i];
            e.width == 4 && (e.addr == a || e.addr + 4 <= a || a + 4 <= e.addr)
        } by {
            assert(t == 0 || t == 1);
            assert(i == 0 || i == 1);
            assert(traces[t][i].addr == 4 * t);
        }
    }
    lemma_grid_ideal_exists(lines, contexts, init, ns);
    let (after, words) = choose|after: Map<int, int>, words: Map<int, Cut>|
        grid_ideal_completion(lines, contexts, init, ns, after, words);
    lemma_zero();
    reveal_with_fuel(spec_bytes_initialized, 5);
    let image = ThreadState { mem: after, ..init };
    let v = IdealValues { words, ..empty_ideal() };
    assert forall|a: int| a == 0 || a == 4 implies {
        &&& #[trigger] words.get(a) == (if clear {
            None
        } else {
            Some(Cut::point(0real))
        })
        &&& ideal_word(image, v, a) == Some(Cut::point(0real))
    } by {
        let t = a / 4;
        assert(t == 0 || t == 1);
        assert(writes_byte(traces[t][1], a));
        let i = lemma_grid_ideal_writer(lines, contexts, init, ns, after, words, t, a, 4);
        assert(i == 1);
        assert(after[a] == 0 && after[a + 1] == 0 && after[a + 2] == 0 && after[a + 3] == 0);
    }
    assert forall|t: int, i: int| occurrence(traces, t, i) implies #[trigger] traces[t][i].addr < 8
        && traces[t][i].addr + traces[t][i].width <= 8 by {
        assert(t == 0 || t == 1);
        assert(i == 0 || i == 1);
    }
    lemma_grid_ideal_unwritten(lines, contexts, init, ns, after, words, 8);
    lemma_grid_ideal_unwritten(lines, contexts, init, ns, after, words, 12);
    assert(ideal_word(image, v, 8) == Some(Cut::point(0real)));
    assert(ideal_word(image, v, 12) is None);
    let duplicate = seq![contexts[0], contexts[0]];
    let repeated = isolated_traces(lines, duplicate, init, ns);
    assert(conflicts(repeated[0][1], repeated[1][1]));
    assert(forall|mem: Map<int, int>, overrides: Map<int, Cut>|
        !#[trigger] grid_ideal_completion(lines, duplicate, init, ns, mem, overrides));
}

/// Two idle returns preserve the protected InOut word's negative zero bits.
/// Algebraic comparison still checks the formula there, using real zero.
proof fn example_protected_transport(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    mem: Map<int, int>,
)
    requires
        f32_binding(s, inp, params, ctx, mem),
        s.domain.buffers@.len() == 1,
        buffer_shape(s, inp, 0) == seq![1int],
        access_at(s, 0) == Some(verimath_model::opspec::Access::InOut),
        protected_location(s, 0, seq![0int]),
        old_bits(inp, 0, seq![0int]) == 0x80000000,
        s.math.outputs@.len() == 1,
        s.math.outputs@[0].target == 0,
{
    hide(input_valid);
    hide(eval_expr);
    hide(reference_value_defined);
    hide(value_to_number);
    hide(spec_load_u32_le);
    hide(grid_ideal_outputs_match);
    let lines = seq![FlatPtxLine::Ret];
    let init = spec_initial_state_for_counts(0, 0, 0, 0, 0, mem);
    let contexts = seq![ctx, ctx];
    let ns = seq![0nat, 0nat];
    let traces = isolated_traces(lines, contexts, init, ns);
    assert(traces =~= seq![Seq::empty(), Seq::empty()]);
    assert(grid_completion(mem, mem, traces));
    let pos = seq![0int];
    assert forall|p: Shape| #[trigger] inside(seq![1int], p) implies p == pos by {
        assert(p[0] == 0);
        assert(p =~= pos);
    }
    assert(f32_cell(s, inp, 0, pos));
    lemma_f32_buffer_id(s, inp, params, ctx, mem, 0);
    assert(s.domain.buffers@[0].dtype == Storage::F32);
    lemma_grid_transport_outputs_match(s, inp, params, lines, contexts, init, ns, mem);
    let exec = grid_f32_observation(s, inp, ctx, mem, traces, Storage::F32);
    assert((exec.bits)(0, pos) == 0x80000000);
    reveal(vstd::arithmetic::power::pow);
    assert(Storage::F32.finite(0x80000000) && Storage::F32.decode(0x80000000) == 0real)
        by (compute);
    let reference = eval_expr(s, inp, pos, Seq::empty(), &s.math.outputs@[0].body);
    assert(grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, mem) == (s.numerics.mode
        == Mode::ExactBitwise || (reference_value_defined(Storage::F32, reference)
        && quantity::agrees(reference, Some(Cut::point(0real))))));
}

/// Even for an idle thread, counting Ret as one successful step makes the
/// fold undefined. Identical empty traces cannot excuse it in either mode.
proof fn example_undefined_fold(s: &OpSpec, inp: &InputState, ctx: ThreadContext) {
    hide(ideal_image_matches);
    hide(isolated_returns);
    hide(grid_completion);
    let lines = seq![FlatPtxLine::Ret];
    let init = initial();
    let contexts = seq![ctx, ctx];
    let ns = seq![0nat, 1nat];
    assert(ideal_after(lines, ctx, init, 0) == Some(empty_ideal()));
    assert(ideal_after(lines, ctx, init, 1) is None);
    assert(isolated_traces(lines, contexts, init, ns) =~= seq![Seq::empty(), Seq::empty()]);
    assert(!defined_folds(lines, contexts, init, ns));
    assert(!grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, init.mem));
}

} // verus!
