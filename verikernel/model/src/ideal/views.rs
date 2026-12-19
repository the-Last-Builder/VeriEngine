//! Ideal data flow over local pre-attempt views. The override maps are sparse:
//! agreeing on them does not identify the physical bytes used by `ideal_word`.
use super::*;
use crate::footprint::*;
use crate::hardware::scalar::*;
use crate::hardware::*;
use crate::launch::TargetArch;
use crate::operational::scalar::*;
use crate::visibility::*;
use verimath_model::analysis::Cut;
use verimath_model::number::*;

verus! {

/// Fold the first `k` actions, not necessarily all attempts. The caller supplies
/// the actual views; this fold does not establish their continuity or visibility.
pub open spec fn local_ideal_after(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    k: nat,
) -> Option<IdealValues>
    decreases k,
{
    if k == 0 {
        Some(empty_ideal())
    } else if k > states.len() {
        None
    } else {
        let i = (k - 1) as nat;
        match local_ideal_after(lines, ctx, states, i) {
            None => None,
            Some(v) => ideal_step(lines, ctx, states[i as int], v),
        }
    }
}

/// No later view can repair a fault, return, or undefined transfer.
pub proof fn lemma_local_ideal_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    k: nat,
    i: nat,
)
    requires
        local_ideal_after(lines, ctx, states, k) is Some,
        i <= k,
    ensures
        k <= states.len(),
        local_ideal_after(lines, ctx, states, i) is Some,
        i < k ==> spec_is_next(lines, ctx, states[i as int]),
    decreases k,
{
    hide(spec_step);
    hide(ideal_transfer);
    if i < k {
        lemma_local_ideal_prefix(lines, ctx, states, (k - 1) as nat, i);
    }
}

/// Transfers inspect registers and sparse overrides, not the refreshed byte map.
proof fn lemma_private_transfer(inst: KernelInst, a: ThreadState, b: ThreadState, v: IdealValues)
    requires
        spec_same_private(a, b),
    ensures
        ideal_transfer(inst, a, v) == ideal_transfer(inst, b, v),
{
    hide(ideal_f32);
}

/// One context fixes the choice stream. No final successful attempt or defined
/// ideal result is assumed. Including the terminal attempt yields `None`.
pub proof fn lemma_visible_ideal_replay(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    states: Seq<ThreadState>,
    k: nat,
)
    requires
        spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        ),
        spec_candidate_prefix(lines, ctx, init, states),
        spec_local_visibility(lines, ctx, init, states),
        k <= states.len(),
    ensures
        k <= n + 1,
        local_ideal_after(lines, ctx, states, k) == ideal_after(lines, ctx, init, k),
        k > n ==> local_ideal_after(lines, ctx, states, k) is None,
        spec_local_events_before(lines, ctx, states, k) == spec_collect_trace_events(
            lines,
            ctx,
            init,
            k,
        ),
    decreases k,
{
    hide(ideal_transfer);
    hide(spec_exec_inst);
    hide(spec_trace_state_after);
    if k > 0 {
        let i = (k - 1) as nat;
        lemma_visible_ideal_replay(lines, ctx, init, n, states, i);
        lemma_visible_replay(lines, ctx, init, n, states, i);
        let s = states[i as int];
        let reference = spec_trace_state_after(lines, ctx, init, i);
        if i < n {
            lemma_trace_successful_prefix(
                lines,
                ctx,
                init,
                n,
                StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
            );
            assert(spec_is_next(lines, ctx, reference));
            if let Some(v) = local_ideal_after(lines, ctx, states, i) {
                if let FlatPtxLine::Inst { inst } = lines[s.pc as int] {
                    lemma_private_transfer(inst, s, reference, v);
                }
            }
        } else {
            assert(lines[reference.pc as int] is Ret);
        }
    }
}

/// The source at a cell start comes from *before* this committed store.
/// Only a plain F32 copy clears the entry, even on a same-bits write.
pub open spec fn store_override(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    e: MemoryEvent,
    value: Option<Cut>,
) -> bool {
    &&& e.step_index < states.len()
    &&& e.is_write
    &&& {
        let s = states[e.step_index as int];
        &&& spec_step_mem_event(lines, ctx, s, e.step_index) == Some(e)
        &&& spec_mem_event_fields(lines, ctx, s, e.step_index, e)
        &&& match (lines[s.pc as int], local_ideal_after(lines, ctx, states, e.step_index)) {
            (FlatPtxLine::Inst { inst }, Some(before)) => store_provenance(inst, s, before) == Some(
                value,
            ),
            _ => false,
        }
    }
}

/// The incoming ideal registers may come from either a scalar fold or a joint shuffle.
pub(crate) proof fn lemma_word_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    i: nat,
    addr: int,
    before: IdealValues,
    after: IdealValues,
)
    requires
        ideal_step(lines, ctx, s, before) == Some(after),
    ensures
        match spec_step_mem_event(lines, ctx, s, i) {
            Some(e) => {
                &&& spec_mem_event_fields(lines, ctx, s, i, e)
                &&& if e.is_write && e.addr == addr {
                    match lines[s.pc as int] {
                        FlatPtxLine::Inst { inst } => store_provenance(inst, s, before) == Some(
                            after.words.get(addr),
                        ),
                        _ => false,
                    }
                } else {
                    after.words.get(addr) == before.words.get(addr)
                }
            },
            None => after.words.get(addr) == before.words.get(addr),
        },
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(store_provenance);
    hide(ideal_reg);
    lemma_step_mem_event_iff_access(lines, ctx, s, i);
    if let Some(e) = spec_step_mem_event(lines, ctx, s, i) {
        lemma_step_mem_event_fields(lines, ctx, s, i, e);
    }
}

/// Return the *event index* of the last write starting at `addr`, distinct from its step index.
/// Absence of a write excludes any entry; absence of an entry alone does not
/// exclude writes. This needs only a defined fold, even before replay.
pub proof fn lemma_local_word_override(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    k: nat,
    addr: int,
    v: IdealValues,
) -> (last: Option<int>)
    requires
        k <= states.len(),
        local_ideal_after(lines, ctx, states, k) == Some(v),
    ensures
        ({
            let events = spec_local_events_before(lines, ctx, states, k);
            match last {
                None => {
                    &&& !v.words.dom().contains(addr)
                    &&& forall|j: int|
                        0 <= j < events.len() ==> !(#[trigger] events[j].is_write && events[j].addr
                            == addr)
                },
                Some(i) => {
                    &&& 0 <= i < events.len()
                    &&& events[i].step_index < k
                    &&& events[i].is_write && events[i].addr == addr
                    &&& store_override(lines, ctx, states, events[i], v.words.get(addr))
                    &&& forall|j: int|
                        i < j < events.len() ==> !(#[trigger] events[j].is_write && events[j].addr
                            == addr)
                },
            }
        }),
    decreases k,
{
    hide(ideal_step);
    hide(store_override);
    hide(spec_step_mem_event);
    if k == 0 {
        None
    } else {
        let i = (k - 1) as nat;
        let before = local_ideal_after(lines, ctx, states, i)->Some_0;
        let prior = spec_local_events_before(lines, ctx, states, i);
        lemma_word_step(lines, ctx, states[i as int], i, addr, before, v);
        match spec_step_mem_event(lines, ctx, states[i as int], i) {
            Some(e) if e.is_write && e.addr == addr => {
                reveal(store_override);
                assert(store_override(lines, ctx, states, e, v.words.get(addr)));
                Some(prior.len() as int)
            },
            _ => lemma_local_word_override(lines, ctx, states, i, addr, before),
        }
    }
}

/// Two identical physical writes, first from an arithmetic destination and
/// then from a plain register. Reload into that destination after a refresh.
spec fn overwrite_lines() -> Seq<FlatPtxLine> {
    let rd = Reg64 { id: 0 };
    let x = RegF32 { id: 0 };
    let y = RegF32 { id: 1 };
    seq![
        FlatPtxLine::Inst { inst: KernelInst::MaxF32 { dst_f: x, lhs_f: x, rhs_f: y } },
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd: rd, val_f: x } },
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd: rd, val_f: y } },
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { addr_rd: rd, dst_f: x } },
        FlatPtxLine::Ret,
    ]
}

spec fn overwrite_views() -> Seq<ThreadState> {
    let mem = spec_store_u32_le(Map::empty(), 4, 0);
    let init = ThreadState {
        rd: seq![Some(4int)],
        f: seq![Some(0int), Some(0int)],
        ..spec_initial_state_for_counts(0, 0, 0, 1, 2, mem)
    };
    let first = ThreadState { pc: 1, scalar_ordinal: 1, ..init };
    seq![
        init,
        first,
        ThreadState { pc: 2, ..first },
        ThreadState { pc: 3, mem: mem.insert(8, 42), ..first },
        ThreadState { pc: 4, mem: Map::empty(), ..first },
    ]
}

proof fn lemma_zero_max(ctx: ThreadContext)
    ensures
        spec_step(overwrite_lines(), ctx, overwrite_views()[0]) == StepOutcome::Next(
            overwrite_views()[1],
        ),
{
    hide(spec_step);
    hide(spec_resolve_scalar);
    reveal(spec_scalar_result);
    let lines = overwrite_lines();
    let states = overwrite_views();
    let init = states[0];
    let result = max_f32(ctx.target_arch, 0, 0);
    assert(result.allows(0)) by {
        reveal(vstd::arithmetic::power::pow);
        reveal(rat_mul);
        reveal(dy_to_rat);
        reveal(dy_int_to_rat);
        reveal(rat_abs);
        reveal(rat_le);
        assert(Storage::F32.finite(0) && spec_hw_f32_finite(
            spec_hw_profile(TargetArch::Sm90a),
            verimath_model::rounding::binary_value(Storage::F32, 0),
        )) by (compute);
        assert(spec_hw_profile(ctx.target_arch).f32_max_finite == spec_hw_profile(
            TargetArch::Sm90a,
        ).f32_max_finite);
    }
    lemma_resolve_scalar(result, (ctx.scalar_choices)(0));
    assert(spec_resolve_scalar(result, (ctx.scalar_choices)(0)) == Ok(0int));
    assert(init.f.update(0, Some(0int)) =~= init.f);
    lemma_scalar_step(lines, ctx, init, lines[0]->Inst_inst, RegF32 { id: 0 }, 0);
}

// Settle the two reads (before and after an unrelated byte changes) and
// the equal-bit store before instantiating the instruction transition.
proof fn lemma_overwrite_bytes()
    ensures
        ({
            let views = overwrite_views();
            let init = views[0];
            let reload = ThreadState { pc: 3, ..views[1] };
            &&& init.f.update(0, Some(0int)) == init.f
            &&& spec_store_u32_le(init.mem, 4, 0) == init.mem
            &&& spec_load_global_f32(reload, Reg64 { id: 0 }) == Ok(0int)
            &&& spec_load_global_f32(views[3], Reg64 { id: 0 }) == Ok(0int)
        }),
{
    hide(spec_uninit_ints);
    hide(spec_uninit_preds);
    let init = overwrite_views()[0];
    reveal_with_fuel(spec_first_uninit_byte, 5);
    assert(init.f.update(0, Some(0int)) =~= init.f);
    assert(spec_store_u32_le(init.mem, 4, 0) =~= init.mem);
}

proof fn lemma_overwrite_steps(ctx: ThreadContext)
    ensures
        ({
            let lines = overwrite_lines();
            let states = overwrite_views();
            let reload = ThreadState { pc: 3, ..states[1] };
            let end = ThreadState { pc: 4, ..reload };
            &&& spec_step(lines, ctx, states[1]) == StepOutcome::Next(states[2])
            &&& spec_step(lines, ctx, states[2]) == StepOutcome::Next(reload)
            &&& spec_step(lines, ctx, reload) == StepOutcome::Next(end)
            &&& spec_step(lines, ctx, states[3]) == StepOutcome::Next(
                ThreadState { pc: 4, ..states[3] },
            )
            &&& spec_step(lines, ctx, end) == StepOutcome::Terminated(end)
        }),
{
    hide(spec_store_u32_le);
    hide(spec_load_global_f32);
    hide(spec_uninit_ints);
    hide(spec_uninit_preds);
    lemma_overwrite_bytes();
    let lines = overwrite_lines();
    let states = overwrite_views();
    assert(spec_step(lines, ctx, states[1]) == StepOutcome::Next(states[2]));
    let reload = ThreadState { pc: 3, ..states[1] };
    assert(spec_step(lines, ctx, states[2]) == StepOutcome::Next(reload));
}

proof fn lemma_overwrite_run(ctx: ThreadContext)
    ensures
        ({
            let lines = overwrite_lines();
            let states = overwrite_views();
            let init = states[0];
            let end = spec_trace_state_after(lines, ctx, init, 4);
            &&& spec_trace_ends(lines, ctx, init, 4, StepOutcome::Terminated(end))
            &&& end.mem == init.mem
            &&& spec_candidate_prefix(lines, ctx, init, states)
            &&& spec_local_visibility(lines, ctx, init, states)
        }),
{
    hide(spec_step);
    hide(spec_uninit_ints);
    hide(spec_uninit_preds);
    hide(spec_local_events_before);
    hide(spec_store_u32_le);
    let lines = overwrite_lines();
    let states = overwrite_views();
    let init = states[0];
    lemma_zero_max(ctx);
    lemma_overwrite_steps(ctx);
    reveal_with_fuel(spec_trace_state_after, 5);
    reveal_with_fuel(spec_trace_ends, 5);
    assert forall|i: nat| i + 1 < states.len() implies {
        let s = #[trigger] states[i as int];
        &&& spec_is_next(lines, ctx, s)
        &&& spec_same_private(states[(i + 1) as int], spec_next_state(lines, ctx, s))
    } by {
        assert(i == 0 || i == 1 || i == 2 || i == 3);
    }
    let events = spec_local_events_before(lines, ctx, states, 3);
    assert({
        &&& events.len() == 2 && events[1].is_write
        &&& events[1].addr == 4 && events[1].width == 4
        &&& events[1].bytes == spec_u32_le_bytes(0)
    }) by {
        reveal_with_fuel(spec_local_events_before, 4);
    }
    assert forall|a: int| 4 <= a < 8 implies #[trigger] trace_byte_effect(
        init.mem,
        states[3].mem,
        events,
        a,
    ) by {
        reveal(spec_store_u32_le);
        assert(writes_byte(events[1], a));
        assert(a == 4 || a == 5 || a == 6 || a == 7);
        assert(states[3].mem[a] == events[1].bytes[a - 4]);
    }
    assert forall|i: nat| i < states.len() implies #[trigger] spec_visible_at(
        lines,
        ctx,
        init,
        states,
        i,
    ) by {
        assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4);
    }
}

proof fn example_overwrite(ctx: ThreadContext) {
    hide(spec_step);
    hide(spec_mem_event_fields);
    hide(Storage::finite);
    hide(Storage::decode);
    assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by {
        reveal(vstd::arithmetic::power::pow);
        reveal(Storage::finite);
        reveal(Storage::decode);
        assert(Storage::F32.finite(0) && Storage::F32.decode(0) == 0real) by (compute);
    }
    let lines = overwrite_lines();
    let states = overwrite_views();
    let init = states[0];
    lemma_overwrite_run(ctx);
    assert(!init.mem.dom().contains(8) && states[3].mem[8] == 42);
    lemma_visible_ideal_replay(lines, ctx, init, 4, states, 4);
    lemma_visible_ideal_replay(lines, ctx, init, 4, states, 5);
    let reg = IdealValues { regs: Map::empty().insert(0u32, Cut::point(0real)), ..empty_ideal() };
    let stored = IdealValues { words: reg.words.insert(4, Cut::point(0real)), ..reg };
    assert(local_ideal_after(lines, ctx, states, 0) == Some(empty_ideal()));
    assert(local_ideal_after(lines, ctx, states, 1) == Some(reg));
    assert(local_ideal_after(lines, ctx, states, 2) == Some(stored));
    assert(stored.words.remove(4) =~= reg.words);
    assert(local_ideal_after(lines, ctx, states, 3) == Some(reg));
    assert(reg.regs.remove(0) =~= empty_ideal().regs);
    assert(local_ideal_after(lines, ctx, states, 4) == Some(empty_ideal()));
    assert(ideal_after(lines, ctx, init, 4) == Some(empty_ideal()));
    assert(local_ideal_after(lines, ctx, states, 5) is None);
    reveal_with_fuel(spec_local_events_before, 5);
    let events = spec_local_events_before(lines, ctx, states, 4);
    assert(events.len() == 3 && events[0].bytes == events[1].bytes && !events[2].is_write);
    let first = lemma_local_word_override(lines, ctx, states, 2, 4, stored);
    let last = lemma_local_word_override(lines, ctx, states, 4, 4, empty_ideal());
    let unwritten = lemma_local_word_override(lines, ctx, states, 4, 8, empty_ideal());
    assert(first == Some(0int) && last == Some(1int) && unwritten is None);
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(ideal_word(states[4], empty_ideal(), 4) is None);
    assert(ideal_word(spec_trace_state_after(lines, ctx, init, 4), empty_ideal(), 4) == Some(
        Cut::point(0real),
    ));
}

proof fn example_missing_operand(ctx: ThreadContext) {
    reveal(spec_scalar_result);
    let lines = overwrite_lines();
    let s = ThreadState { f: seq![Some(0int), None], ..overwrite_views()[0] };
    assert(ideal_transfer(lines[0]->Inst_inst, s, empty_ideal()) is None);
    assert(spec_step(lines, ctx, s) is Faulted);
    assert(local_ideal_after(lines, ctx, seq![s], 1) is None);

    // Even a defined value transfer cannot commit a load missing its bytes.
    let load = ThreadState { pc: 3, mem: Map::empty(), ..s };
    assert(ideal_transfer(lines[3]->Inst_inst, load, empty_ideal()) is Some);
    assert(spec_step(lines, ctx, load) is Faulted);
    assert(local_ideal_after(lines, ctx, seq![load], 1) is None);
}

} // verus!
