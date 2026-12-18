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

/// Rebind adaptive requests without changing any view. Only transitions between
/// entries must succeed; the final attempt can commit, fault, or return.
pub proof fn lemma_candidate_choices(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    requests: spec_fn(nat) -> int,
) -> (choices: spec_fn(nat) -> int)
    requires
        states.len() > 0,
        spec_same_private(states[0], init),
        forall|i: nat|
            i + 1 < states.len() ==> {
                let s = #[trigger] states[i as int];
                let local = spec_with_choices(ctx, |_: nat| requests(i));
                &&& spec_is_next(lines, local, s)
                &&& spec_same_private(states[(i + 1) as int], spec_next_state(lines, local, s))
            },
    ensures
        spec_candidate_prefix(lines, spec_with_choices(ctx, choices), init, states),
        forall|i: nat|
            i < states.len() ==> scalar::spec_replays_attempt(
                lines,
                ctx,
                #[trigger] states[i as int],
                i,
                requests,
                choices,
            ),
{
    hide(spec_exec_inst);
    let last = (states.len() - 1) as nat;
    let local = spec_with_choices(ctx, |_: nat| requests(last));
    // Carry the last attempt's *post*-ordinal into an inert tail. Repeating the
    // last view instead would drop a successful arithmetic request at the boundary.
    let tail = spec_with_pc(spec_next_state(lines, local, states.last()), lines.len());
    let path = |i: nat|
        if i < states.len() {
            states[i as int]
        } else {
            tail
        };
    assert forall|i: nat|
        (#[trigger] path(i + 1)).scalar_ordinal == spec_next_state(
            lines,
            spec_with_choices(ctx, |_: nat| requests(i)),
            path(i),
        ).scalar_ordinal by {
        if i < last {
            assert(path(i) == states[i as int]);
        } else if i == last {
            assert(path(i) == states.last());
        } else {
            assert(path(i).pc == lines.len());
        }
    }
    let choices = scalar::lemma_ordinal_choices(lines, ctx, path, requests);
    assert forall|i: nat| i < states.len() implies scalar::spec_replays_attempt(
        lines,
        ctx,
        #[trigger] states[i as int],
        i,
        requests,
        choices,
    ) by {
        assert(path(i) == states[i as int]);
    }
    choices
}

/// Floating-point data can affect success, but never a branch or address in this subset.
pub open spec fn spec_same_control(a: ThreadState, b: ThreadState) -> bool {
    &&& a == ThreadState { h: a.h, f: a.f, mem: a.mem, ..b }
    &&& a.h.len() == b.h.len()
    &&& forall|i: int| 0 <= i < a.h.len() ==> (#[trigger] a.h[i] is Some) == (b.h[i] is Some)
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

// Successful conversions change data, but not which register entries are
// present. Prove the update once without bringing either numerical profile
// or a physical memory image into the quantifier over the bank.
proof fn lemma_bank(a: Seq<Option<int>>, b: Seq<Option<int>>, i: int, x: int, y: int)
    requires
        a.len() == b.len(),
        0 <= i < a.len(),
        forall|j: int| 0 <= j < a.len() ==> (#[trigger] a[j] is Some) == (b[j] is Some),
    ensures
        ({
            let u = a.update(i, Some(x));
            let v = b.update(i, Some(y));
            forall|j: int| 0 <= j < u.len() ==> (#[trigger] u[j] is Some) == (v[j] is Some)
        }),
{
    let u = a.update(i, Some(x));
    let v = b.update(i, Some(y));
    assert forall|j: int| 0 <= j < u.len() implies (#[trigger] u[j] is Some) == (v[j] is Some) by {
        if j != i {
            assert((a[j] is Some) == (b[j] is Some));
        }
    }
}

proof fn lemma_pair_control(
    inst: KernelInst,
    ctx: ThreadContext,
    choices: spec_fn(nat) -> int,
    a: ThreadState,
    b: ThreadState,
)
    requires
        inst is LdGlobalBf16ToF32 || inst is StGlobalF32AsBf16,
        spec_same_control(a, b),
        spec_exec_inst(inst, spec_with_choices(ctx, choices), a) is Ok,
        spec_exec_inst(inst, ctx, b) is Ok,
    ensures
        spec_same_control(
            spec_exec_inst(inst, spec_with_choices(ctx, choices), a)->Ok_0,
            spec_exec_inst(inst, ctx, b)->Ok_0,
        ),
{
    hide(crate::hardware::scalar::cvt_f32_bf16);
    hide(crate::hardware::scalar::cvt_rn_bf16_f32);
    hide(scalar::spec_resolve_scalar);
    let u = spec_exec_inst(inst, spec_with_choices(ctx, choices), a)->Ok_0;
    let v = spec_exec_inst(inst, ctx, b)->Ok_0;
    match inst {
        KernelInst::LdGlobalBf16ToF32 { dst_f, tmp_h, .. } => {
            let d = dst_f.id as int;
            let h = tmp_h.id as int;
            lemma_bank(a.f, b.f, d, u.f[d]->Some_0, v.f[d]->Some_0);
            lemma_bank(a.h, b.h, h, u.h[h]->Some_0, v.h[h]->Some_0);
        },
        KernelInst::StGlobalF32AsBf16 { tmp_h, .. } => {
            let h = tmp_h.id as int;
            lemma_bank(a.h, b.h, h, u.h[h]->Some_0, v.h[h]->Some_0);
        },
        _ => {},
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
    hide(bf16::spec_load);
    hide(bf16::spec_store);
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
        KernelInst::LdGlobalBf16ToF32 { .. }
        | KernelInst::StGlobalF32AsBf16 { .. } => lemma_pair_control(inst, ctx, choices, a, b),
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
    &&& e.step_index == k && e.pc == s.pc
    &&& spec_fetched_access(lines[s.pc as int]) matches Some((rd, write, width)) && {
        &&& e.is_write == write && e.width == width
        &&& spec_current_rd(s, rd) == Ok(e.addr)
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
                    &&& spec_fetched_access(lines[s.pc as int]) is None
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
            &&& spec_access_bytes(view.mem, e.addr, e.width) == e.bytes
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
        } else if let KernelInst::LdGlobalBf16ToF32 { addr_rd, .. } = inst {
            let addr = spec_current_rd(reference, addr_rd)->Ok_0;
            assert(spec_access_bytes(view.mem, addr, 2) == spec_access_bytes(
                reference.mem,
                addr,
                2,
            ));
            assert(spec_load_u16_le(view.mem, addr) == spec_load_u16_le(reference.mem, addr));
            lemma_first_uninit_byte_none_iff_initialized(view.mem, addr, 2);
        } else if scalar::spec_scalar_dst(inst) is Some {
            reveal(scalar::spec_scalar_result);
            assert(scalar::spec_scalar_result(inst, ctx.target_arch, view)
                == scalar::spec_scalar_result(inst, ctx.target_arch, reference));
        }
    }
}

/// Two visits to one maximum, with different requests. The second visit is the
/// open end of the prefix and must still contribute a request, even when rejected
/// as a result code. A fault at that instruction consumes nothing.
proof fn example_candidate_choices(base: ThreadContext) {
    hide(spec_exec_inst);
    hide(spec_step_mem_event);
    reveal(vstd::arithmetic::power::pow);
    reveal(verimath_model::number::dy_int_to_rat);
    reveal(verimath_model::number::dy_to_rat);
    reveal(verimath_model::number::rat_mul);
    reveal(verimath_model::number::rat_abs);
    reveal(verimath_model::number::rat_le);
    let ctx = ThreadContext { target_arch: crate::launch::TargetArch::Sm90a, ..base };
    assert({
        let t = verimath_model::opspec::Storage::F32;
        &&& t.finite(0)
        &&& crate::hardware::spec_hw_f32_finite(
            crate::hardware::spec_hw_profile(crate::launch::TargetArch::Sm90a),
            verimath_model::rounding::binary_value(t, 0),
        )
    }) by (compute);
    let f = RegF32 { id: 0 };
    let inst = KernelInst::MaxF32 { dst_f: f, lhs_f: f, rhs_f: f };
    let lines = seq![
        FlatPtxLine::Label { id: 0 },
        FlatPtxLine::Inst { inst },
        FlatPtxLine::Branch { target_label: 0 },
    ];
    let empty = spec_with_pc(spec_initial_state_for_counts(0, 0, 0, 0, 1, Map::empty()), 1);
    let s = spec_set_f(empty, 0, 0);
    let requests = |i: nat| -(i as int);
    let first = spec_with_choices(ctx, |_: nat| requests(0));
    scalar::lemma_scalar_step(lines, first, s, inst, f, 0);
    assert(scalar::spec_scalar_word(inst, first, s) == Ok(0)) by {
        reveal(scalar::spec_scalar_result);
    }
    let branch = ThreadState { mem: Map::empty().insert(0, 1), ..spec_next_state(lines, first, s) };
    assert(branch.pc == 2 && branch.scalar_ordinal == 1 && branch.f[0] == Some(0));
    let label = spec_with_pc(branch, 0);
    let again = spec_with_pc(label, 1);
    let states = seq![s, branch, label, again];
    let last = spec_with_choices(ctx, |_: nat| requests(3));
    scalar::lemma_scalar_step(lines, last, again, inst, f, 3);
    assert(spec_is_next(lines, last, again)) by {
        reveal(scalar::spec_scalar_result);
    }
    let choices = lemma_candidate_choices(lines, ctx, s, states, requests);
    assert(states[0] == s && states[3] == again);
    let replay = spec_with_choices(ctx, choices);
    assert(spec_candidate_prefix(lines, replay, s, states));
    assert(spec_is_next(lines, replay, again));
    assert(spec_next_state(lines, replay, again).scalar_ordinal == 2);
    assert(choices(0) == 0 && choices(1) == -3);

    scalar::lemma_scalar_step(lines, first, empty, inst, f, 0);
    assert(spec_step(lines, first, empty) is Faulted) by {
        reveal(scalar::spec_scalar_result);
    }
    let failed = lemma_candidate_choices(lines, ctx, empty, seq![empty], requests);
    let fault = spec_with_choices(ctx, failed);
    assert(spec_step(lines, fault, empty) is Faulted);
    assert(spec_next_state(lines, fault, empty).scalar_ordinal == 0);
}

/// The initial refresh supplies the bytes of a load. Rebinding must keep its
/// committed event, including the data, even with no following view.
proof fn example_open_load(ctx: ThreadContext, requests: spec_fn(nat) -> int) {
    reveal_with_fuel(spec_first_uninit_byte, 5);
    let lines = seq![
        FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalF32 { addr_rd: Reg64 { id: 0 }, dst_f: RegF32 { id: 0 } },
        },
        FlatPtxLine::Ret,
    ];
    let init = spec_set_rd(spec_initial_state_for_counts(0, 0, 0, 1, 1, Map::empty()), 0, 4);
    let s = ThreadState { mem: spec_store_u32_le(init.mem, 4, 1), ..init };
    let choices = lemma_candidate_choices(lines, ctx, init, seq![s], requests);
    let replay = spec_with_choices(ctx, choices);
    assert(spec_step_mem_event(lines, ctx, init, 0) == None);
    let event = spec_step_mem_event(lines, replay, s, 0);
    assert(event is Some && event->Some_0.bytes[0] == 1);
    assert(event == spec_step_mem_event(lines, spec_with_choices(ctx, |_: nat| requests(0)), s, 0));
}

// Open instruction dispatch on one fetched load, not on every symbolic suffix
// generated by the comparison between a candidate and its isolated trace.
proof fn lemma_refresh_load(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    rd: Reg64,
    dst: RegF32,
    result: Result<int, StepFault>,
)
    requires
        s.pc < lines.len(),
        lines[s.pc as int] == (FlatPtxLine::Inst {
            inst: KernelInst::LdGlobalF32 { addr_rd: rd, dst_f: dst },
        }),
        dst.id < s.f.len(),
        spec_load_global_f32(s, rd) == result,
    ensures
        spec_step(lines, ctx, s) == match result {
            Ok(word) => StepOutcome::Next(spec_with_pc(spec_set_f(s, dst.id, word), s.pc + 1)),
            Err(fault) => StepOutcome::Faulted(s, fault),
        },
{
}

// Splice the isolated trace and the legal refreshes without opening instruction
// dispatch or enumerating all possible maps at each recursive suffix.
proof fn lemma_refreshed_prefix(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    first: ThreadState,
    second: ThreadState,
    end: ThreadState,
    a: ThreadState,
    b: ThreadState,
    altered: ThreadState,
)
    requires
        spec_step(lines, ctx, init) == StepOutcome::Next(first),
        spec_step(lines, ctx, first) == StepOutcome::Next(second),
        spec_step(lines, ctx, second) == StepOutcome::Next(end),
        spec_step(lines, ctx, end) == StepOutcome::Terminated(end),
        spec_same_private(a, first),
        spec_is_next(lines, ctx, a),
        spec_same_private(b, spec_next_state(lines, ctx, a)),
    ensures
        spec_trace_state_after(lines, ctx, init, 1) == first,
        spec_trace_state_after(lines, ctx, init, 2) == second,
        spec_trace_state_after(lines, ctx, init, 3) == end,
        spec_trace_ends(lines, ctx, init, 3, StepOutcome::Terminated(end)),
        spec_candidate_prefix(lines, ctx, init, seq![init, a, b]),
        spec_step_mem_event(lines, ctx, second, 2) matches Some(e) ==> {
            &&& spec_collect_trace_events(lines, ctx, init, 3).contains(e)
            &&& !spec_matches_attempt(lines, altered, 2, e) ==> !spec_candidate_prefix(
                lines,
                ctx,
                init,
                seq![init, a, altered],
            )
        },
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_collect_trace_events);
    hide(spec_matches_attempt);
    hide(spec_same_control);
    reveal_with_fuel(spec_trace_state_after, 4);
    reveal_with_fuel(spec_trace_ends, 4);
    let states = seq![init, a, b];
    assert forall|i: nat| i + 1 < states.len() implies {
        let s = #[trigger] states[i as int];
        &&& spec_is_next(lines, ctx, s)
        &&& spec_same_private(states[(i + 1) as int], spec_next_state(lines, ctx, s))
    } by {
        assert(i == 0 || i == 1);
    }
    assert(spec_with_choices(ctx, ctx.scalar_choices) == ctx);
    lemma_access_prefix(lines, ctx, init, 3, ctx.scalar_choices, states, 1);
    lemma_access_prefix(lines, ctx, init, 3, ctx.scalar_choices, states, 2);
    let changed = seq![init, a, altered];
    if spec_candidate_prefix(lines, ctx, init, changed) {
        lemma_access_prefix(lines, ctx, init, 3, ctx.scalar_choices, changed, 2);
        assert(changed[2] == altered);
    }
}

/// Two reads of the same address. The first sees different bits, the second
/// lacks a byte. A change of address instead of memory is not a valid prefix.
proof fn example_refreshed_loads(base: ThreadContext) {
    hide(scalar::spec_scalar_word);
    hide(spec_exec_inst);
    hide(spec_collect_trace_events);
    hide(spec_candidate_prefix);
    hide(spec_same_control);
    hide(spec_step);
    hide(spec_trace_state_after);
    hide(spec_trace_ends);
    reveal_with_fuel(spec_first_uninit_byte, 5);
    let ctx = ThreadContext { params_u64: Map::empty().insert(0, 4), ..base };
    let rd = Reg64 { id: 0 };
    let dst = RegF32 { id: 0 };
    let param = KernelInst::LoadParamU64 { dst_rd: rd, param_id: 0 };
    let ld = KernelInst::LdGlobalF32 { addr_rd: rd, dst_f: dst };
    let load = FlatPtxLine::Inst { inst: ld };
    let lines = seq![FlatPtxLine::Inst { inst: param }, load, load, FlatPtxLine::Ret];
    let mem = spec_store_u32_le(Map::empty(), 4, 0);
    let init = spec_initial_state_for_counts(0, 0, 0, 1, 1, mem);
    let first = spec_with_pc(spec_set_rd(init, 0, 4), 1);
    let second = spec_with_pc(spec_set_f(first, 0, 0), 2);
    let end = spec_with_pc(spec_set_f(second, 0, 0), 3);
    let a = ThreadState { mem: mem.insert(4, 1), ..first };
    let updated = spec_with_pc(spec_set_f(a, 0, 1), 2);
    let b = ThreadState { mem: mem.remove(7), ..updated };
    assert(spec_step(lines, ctx, init) == StepOutcome::Next(first)) by {
        reveal(spec_exec_inst);
        reveal(spec_step);
    }
    assert(first.pc == 1 && first.rd[0] == Some(4));
    lemma_refresh_load(lines, ctx, first, rd, dst, Ok(0));
    assert(second.pc == 2 && second.f[0] == Some(0));
    lemma_refresh_load(lines, ctx, second, rd, dst, Ok(0));
    assert(end.pc == 3);
    assert(spec_step(lines, ctx, end) == StepOutcome::Terminated(end)) by {
        reveal(spec_step);
    }
    lemma_refresh_load(lines, ctx, a, rd, dst, Ok(1));
    assert(b.f[0] == Some(1));
    lemma_refresh_load(lines, ctx, b, rd, dst, Err(StepFault::UninitializedRead { addr: 7 }));
    assert(spec_step_mem_event(lines, ctx, b, 2) == None);
    let altered = spec_set_rd(b, 0, 8);
    lemma_refreshed_prefix(lines, ctx, init, first, second, end, a, b, altered);
    assert(spec_step_mem_event(lines, ctx, a, 1) != spec_step_mem_event(lines, ctx, first, 1)) by {
        assert(spec_step_mem_event(lines, ctx, a, 1)->Some_0.bytes[0] == 1);
        assert(spec_step_mem_event(lines, ctx, first, 1)->Some_0.bytes[0] == 0);
    }
    assert(spec_step_mem_event(lines, ctx, second, 2) is Some);
    let e = spec_step_mem_event(lines, ctx, second, 2)->Some_0;
    assert(!e.is_write && e.addr == 4 && e.width == 4 && e.step_index == 2);
    assert(spec_collect_trace_events(lines, ctx, init, 3).contains(e));
    assert(!spec_matches_attempt(lines, altered, 2, e));
    assert(!spec_candidate_prefix(lines, ctx, init, seq![init, a, altered]));
}

} // verus!
