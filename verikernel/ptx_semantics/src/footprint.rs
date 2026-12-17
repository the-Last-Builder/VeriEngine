//! Local access footprints under arbitrary changes of the byte map between steps.
//! This comparison does not require coherence and does not rule out earlier faults.
use crate::ir::*;
use crate::operational::*;
use vstd::prelude::*;

verus! {

/// The entire private state, including floating-point bits, survives a memory refresh.
pub open spec fn spec_same_private(a: ThreadState, b: ThreadState) -> bool {
    a == ThreadState { mem: a.mem, ..b }
}

/// Each entry is the view before an attempted step. The last step need not succeed.
pub open spec fn spec_candidate_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
) -> bool {
    &&& states.len() > 0
    &&& spec_same_private(states[0], init)
    &&& forall|i: nat|
        i + 1 < states.len() ==> {
            let s = #[trigger] states[i as int];
            &&& spec_is_next(lines, ctx, s)
            &&& spec_same_private(states[(i + 1) as int], spec_next_state(lines, ctx, s))
        }
}

/// Floating-point data can affect success, but never a branch or address in this subset.
pub open spec fn spec_same_control(a: ThreadState, b: ThreadState) -> bool {
    &&& a == ThreadState { f: a.f, mem: a.mem, ..b }
    &&& a.f.len() == b.f.len()
    &&& forall|i: int| 0 <= i < a.f.len() ==> (#[trigger] a.f[i] is Some) == (b.f[i] is Some)
}

proof fn lemma_float_write(
    a: ThreadState,
    b: ThreadState,
    dst: RegF32,
    x: Result<int, StepFault>,
    y: Result<int, StepFault>,
)
    requires
        spec_same_control(a, b),
        spec_commit_f(a, dst, x) is Ok,
        spec_commit_f(b, dst, y) is Ok,
    ensures
        spec_same_control(spec_commit_f(a, dst, x)->Ok_0, spec_commit_f(b, dst, y)->Ok_0),
{
    let u = spec_commit_f(a, dst, x)->Ok_0;
    let v = spec_commit_f(b, dst, y)->Ok_0;
    assert forall|i: int| 0 <= i < u.f.len() implies (#[trigger] u.f[i] is Some) == (
    v.f[i] is Some) by {
        if i != dst.id {
            assert((a.f[i] is Some) == (b.f[i] is Some));
        }
    }
}

proof fn lemma_instruction_control(
    inst: KernelInst,
    ctx: ThreadContext,
    choices: spec_fn(nat) -> int,
    a: ThreadState,
    b: ThreadState,
)
    requires
        spec_same_control(a, b),
        spec_exec_inst(inst, spec_with_choices(ctx, choices), a) is Ok,
        spec_exec_inst(inst, ctx, b) is Ok,
    ensures
        spec_same_control(
            spec_exec_inst(inst, spec_with_choices(ctx, choices), a)->Ok_0,
            spec_exec_inst(inst, ctx, b)->Ok_0,
        ),
{
    hide(scalar::spec_scalar_word);
    match inst {
        KernelInst::MovF32 { dst_f, src_f32 } => lemma_float_write(
            a,
            b,
            dst_f,
            spec_read_f32_operand(src_f32, a.f),
            spec_read_f32_operand(src_f32, b.f),
        ),
        KernelInst::SelpF32 { dst_f, a_f32, b_f, pred } => lemma_float_write(
            a,
            b,
            dst_f,
            spec_eval_selp_f32(a, a_f32, b_f, pred),
            spec_eval_selp_f32(b, a_f32, b_f, pred),
        ),
        KernelInst::LdGlobalF32 { dst_f, addr_rd } => lemma_float_write(
            a,
            b,
            dst_f,
            spec_load_global_f32(a, addr_rd),
            spec_load_global_f32(b, addr_rd),
        ),
        _ => if let Some(dst) = scalar::spec_scalar_dst(inst) {
            lemma_float_write(
                ThreadState { scalar_ordinal: a.scalar_ordinal + 1, ..a },
                ThreadState { scalar_ordinal: b.scalar_ordinal + 1, ..b },
                dst,
                scalar::spec_scalar_word(inst, spec_with_choices(ctx, choices), a),
                scalar::spec_scalar_word(inst, ctx, b),
            );
        },
    }
}

proof fn lemma_step_control(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    choices: spec_fn(nat) -> int,
    a: ThreadState,
    b: ThreadState,
)
    requires
        spec_same_control(a, b),
        spec_is_next(lines, spec_with_choices(ctx, choices), a),
        spec_is_next(lines, ctx, b),
    ensures
        spec_same_control(
            spec_next_state(lines, spec_with_choices(ctx, choices), a),
            spec_next_state(lines, ctx, b),
        ),
{
    hide(spec_exec_inst);
    match lines[a.pc as int] {
        FlatPtxLine::Inst { inst } => lemma_instruction_control(inst, ctx, choices, a, b),
        FlatPtxLine::BranchIf { pred, .. } => {
            assert(spec_current_p(a, pred) == spec_current_p(b, pred));
        },
        _ => {},
    }
}

/// Induct on local steps, not PCs: a back edge revisits the same code with new registers.
proof fn lemma_control_suffix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    choices: spec_fn(nat) -> int,
    states: Seq<ThreadState>,
    init: ThreadState,
    i: nat,
    k: nat,
    reference: ThreadState,
    n: nat,
    end: ThreadState,
)
    requires
        spec_candidate_prefix(lines, spec_with_choices(ctx, choices), init, states),
        i + k < states.len(),
        spec_same_control(states[i as int], reference),
        spec_trace_ends(lines, ctx, reference, n, StepOutcome::Terminated(end)),
    ensures
        k <= n,
        spec_same_control(states[(i + k) as int], spec_trace_state_after(lines, ctx, reference, k)),
        if k < n {
            spec_is_next(lines, ctx, spec_trace_state_after(lines, ctx, reference, k))
        } else {
            spec_is_terminated(lines, ctx, spec_trace_state_after(lines, ctx, reference, k))
        },
    decreases k,
{
    hide(spec_exec_inst);
    if k > 0 {
        let s = states[i as int];
        let candidate = spec_with_choices(ctx, choices);
        assert(spec_is_next(lines, candidate, s));
        assert(n > 0) by {
            if n == 0 {
                assert(lines[reference.pc as int] is Ret);
                assert(!spec_is_next(lines, candidate, s));
            }
        }
        let next = spec_next_state(lines, ctx, reference);
        lemma_step_control(lines, ctx, choices, s, reference);
        assert(spec_same_control(states[(i + 1) as int], next));
        lemma_control_suffix(
            lines,
            ctx,
            choices,
            states,
            init,
            i + 1,
            (k - 1) as nat,
            next,
            (n - 1) as nat,
            end,
        );
    }
}

/// Match the fetched instruction and its evaluated byte address *before* checking
/// whether the candidate can commit. No candidate byte need be present.
pub open spec fn spec_matches_attempt(
    lines: Seq<FlatPtxLine>,
    s: ThreadState,
    k: nat,
    e: MemoryEvent,
) -> bool {
    &&& s.pc < lines.len()
    &&& e.step_index == k && e.pc == s.pc && e.width == 4
    &&& match lines[s.pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { addr_rd, .. } } => {
            !e.is_write && spec_current_rd(s, addr_rd) == Ok(e.addr)
        },
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { addr_rd, .. } } => {
            e.is_write && spec_current_rd(s, addr_rd) == Ok(e.addr)
        },
        _ => false,
    }
}

/// At any candidate view, including its last one, the corresponding isolated
/// event covers the attempted access. Committed data need not be the same.
pub proof fn lemma_access_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    choices: spec_fn(nat) -> int,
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
        spec_candidate_prefix(lines, spec_with_choices(ctx, choices), init, states),
        k < states.len(),
    ensures
        k <= n,
        ({
            let s = states[k as int];
            let reference = spec_trace_state_after(lines, ctx, init, k);
            let candidate = spec_with_choices(ctx, choices);
            let committed = spec_step_mem_event(lines, candidate, s, k);
            &&& spec_same_control(s, reference)
            &&& s.pc < lines.len()
            &&& spec_is_next(lines, ctx, reference) == (k < n)
            &&& spec_is_terminated(lines, candidate, s) == (k == n)
            &&& match spec_step_mem_event(lines, ctx, reference, k) {
                Some(e) => {
                    &&& k < n
                    &&& spec_collect_trace_events(lines, ctx, init, n).contains(e)
                    &&& spec_matches_attempt(lines, s, k, e)
                    &&& committed matches Some(c) ==> {
                        &&& c.step_index == e.step_index && c.pc == e.pc
                        &&& c.is_write == e.is_write && c.addr == e.addr && c.width == e.width
                    }
                },
                None => {
                    &&& committed is None
                    &&& match lines[s.pc as int] {
                        FlatPtxLine::Inst { inst: KernelInst::LdGlobalF32 { .. } }
                        | FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { .. } } => false,
                        _ => true,
                    }
                },
            }
        }),
{
    hide(spec_exec_inst);
    hide(spec_trace_state_after);
    let end = spec_trace_state_after(lines, ctx, init, n);
    lemma_control_suffix(lines, ctx, choices, states, init, 0, k, init, n, end);
    let reference = spec_trace_state_after(lines, ctx, init, k);
    lemma_step_mem_event_iff_access(lines, ctx, reference, k);
    if let Some(e) = spec_step_mem_event(lines, ctx, reference, k) {
        lemma_trace_ends_events_adequate_unique(lines, ctx, init, n, StepOutcome::Terminated(end));
        lemma_trace_events_complete(
            lines,
            ctx,
            init,
            n,
            spec_collect_trace_events(lines, ctx, init, n),
            k,
            e,
        );
    }
}

/// For replay with the same choices, only the bytes of the current load matter.
/// A store needs no prior contents, including at the destination.
pub proof fn lemma_replay_step(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    reference: ThreadState,
    view: ThreadState,
    k: nat,
)
    requires
        spec_same_private(view, reference),
        spec_is_next(lines, ctx, reference),
        spec_step_mem_event(lines, ctx, reference, k) matches Some(e) ==> !e.is_write ==> {
            &&& spec_bytes_initialized(view.mem, e.addr, e.width)
            &&& spec_mem_bytes_le(view.mem, e.addr) == e.bytes
        },
    ensures
        spec_is_next(lines, ctx, view),
        spec_same_private(
            spec_next_state(lines, ctx, view),
            spec_next_state(lines, ctx, reference),
        ),
        spec_step_mem_event(lines, ctx, view, k) == spec_step_mem_event(lines, ctx, reference, k),
{
    if let FlatPtxLine::Inst { inst } = lines[reference.pc as int] {
        if let KernelInst::LdGlobalF32 { addr_rd, .. } = inst {
            let addr = spec_current_rd(reference, addr_rd)->Ok_0;
            assert(spec_mem_bytes_le(view.mem, addr) == spec_mem_bytes_le(reference.mem, addr));
            assert(spec_load_u32_le(view.mem, addr) == spec_load_u32_le(reference.mem, addr));
            lemma_first_uninit_byte_none_iff_initialized(view.mem, addr, 4);
        } else if scalar::spec_scalar_dst(inst) is Some {
            reveal(scalar::spec_scalar_result);
            assert(scalar::spec_scalar_result(inst, ctx.target_arch, view)
                == scalar::spec_scalar_result(inst, ctx.target_arch, reference));
        }
    }
}

/// Two reads of the same address. The first sees different bits, the second
/// lacks a byte. A change of address instead of memory is not a valid prefix.
proof fn example_refreshed_loads(base: ThreadContext) {
    reveal_with_fuel(spec_first_uninit_byte, 5);
    reveal_with_fuel(spec_trace_state_after, 4);
    reveal_with_fuel(spec_trace_ends, 4);
    let ctx = ThreadContext { params_u64: Map::empty().insert(0, 4), ..base };
    let rd = Reg64 { id: 0 };
    let load = FlatPtxLine::Inst {
        inst: KernelInst::LdGlobalF32 { addr_rd: rd, dst_f: RegF32 { id: 0 } },
    };
    let lines = seq![
        FlatPtxLine::Inst { inst: KernelInst::LoadParamU64 { dst_rd: rd, param_id: 0 } },
        load,
        load,
        FlatPtxLine::Ret,
    ];
    let mem = spec_store_u32_le(Map::empty(), 4, 0);
    let init = spec_initial_state_for_counts(0, 0, 0, 1, 1, mem);
    let first = spec_next_state(lines, ctx, init);
    assert(first.pc == 1 && first.rd[0] == Some(4));
    let second = spec_next_state(lines, ctx, first);
    assert(second.pc == 2 && second.f[0] == Some(0));
    let end = spec_next_state(lines, ctx, second);
    assert(end.pc == 3);
    assert(spec_trace_state_after(lines, ctx, init, 3) == end);
    assert(spec_trace_ends(lines, ctx, init, 3, StepOutcome::Terminated(end)));

    let a = ThreadState { mem: mem.insert(4, 1), ..first };
    let b = ThreadState { mem: mem.remove(7), ..spec_next_state(lines, ctx, a) };
    let states = seq![init, a, b];
    assert(b.f[0] == Some(1));
    assert(spec_step(lines, ctx, b) == StepOutcome::Faulted(
        b,
        StepFault::UninitializedRead { addr: 7 },
    ));
    assert(spec_step_mem_event(lines, ctx, b, 2) == None);
    assert(spec_candidate_prefix(lines, ctx, init, states));
    lemma_access_prefix(lines, ctx, init, 3, ctx.scalar_choices, states, 1);
    lemma_access_prefix(lines, ctx, init, 3, ctx.scalar_choices, states, 2);
    assert(spec_step_mem_event(lines, ctx, a, 1) != spec_step_mem_event(lines, ctx, first, 1));
    assert(spec_step_mem_event(lines, ctx, second, 2) is Some);
    let e = spec_step_mem_event(lines, ctx, second, 2)->Some_0;
    assert(!e.is_write && e.addr == 4 && e.width == 4 && e.step_index == 2);
    assert(spec_collect_trace_events(lines, ctx, init, 3).contains(e));
    let altered = spec_set_rd(b, 0, 8);
    assert(!spec_matches_attempt(lines, altered, 2, e));
    assert(!spec_candidate_prefix(lines, ctx, init, seq![init, a, altered]));
}

} // verus!
