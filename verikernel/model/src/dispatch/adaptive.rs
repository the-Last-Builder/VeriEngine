//! Requests record decisions after any preceding services, including those of other threads.
//! Attempt ordinals index that record; only successful scalar instructions consume choices.
use super::*;
use crate::geometry::*;
use crate::launch::CoreLaunch;

verus! {

/// Admission and every subsequent service may refresh memory. An absent thread
/// contributes nothing, and the last attempt of each present thread is open.
pub open spec fn spec_adaptive_schedule(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> bool {
    &&& contexts.len() > 0
    &&& forall|i: int| 0 <= i < schedule.len() ==> (#[trigger] schedule[i]).thread < contexts.len()
    &&& forall|t: nat|
        t < contexts.len() ==> {
            let states = #[trigger] spec_projection(schedule, t);
            &&& states.len() > 0 ==> spec_same_private(states[0], init)
            &&& forall|k: nat|
                k + 1 < states.len() ==> {
                    let s = #[trigger] states[k as int];
                    let local = spec_with_choices(contexts[t as int], |_: nat| requests(t, k));
                    &&& spec_is_next(lines, local, s)
                    &&& spec_same_private(states[(k + 1) as int], spec_next_state(lines, local, s))
                }
        }
}

/// The final local attempt must exist and actually return under its recorded request.
pub open spec fn spec_requested_returned(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    states: Seq<ThreadState>,
    requests: spec_fn(nat) -> int,
) -> bool {
    states.len() > 0 && spec_is_terminated(
        lines,
        spec_with_choices(ctx, |_: nat| requests((states.len() - 1) as nat)),
        states.last(),
    )
}

pub open spec fn spec_all_requested_returned(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> bool {
    forall|t: nat|
        t < contexts.len() ==> spec_requested_returned(
            lines,
            contexts[t as int],
            #[trigger] spec_projection(schedule, t),
            |k: nat| requests(t, k),
        )
}

/// Keep the target, coordinates and parameter maps of each thread.
pub open spec fn spec_rebound_contexts(
    contexts: Seq<ThreadContext>,
    choices: spec_fn(nat, nat) -> int,
) -> Seq<ThreadContext> {
    Seq::new(contexts.len(), |i: int| spec_with_choices(contexts[i], |k: nat| choices(i as nat, k)))
}

pub proof fn lemma_grid_rebinding(
    l: &CoreLaunch,
    base: ThreadContext,
    original: spec_fn(nat, nat) -> int,
    choices: spec_fn(nat, nat) -> int,
)
    ensures
        spec_rebound_contexts(grid_contexts(l, base, original), choices) == grid_contexts(
            l,
            base,
            choices,
        ),
{
    let contexts = grid_contexts(l, base, original);
    assert(spec_rebound_contexts(contexts, choices) =~= grid_contexts(l, base, choices));
}

pub open spec fn spec_replays_projection(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    states: Seq<ThreadState>,
    requests: spec_fn(nat) -> int,
    choices: spec_fn(nat) -> int,
) -> bool {
    &&& states.len() > 0 ==> spec_candidate_prefix(
        lines,
        spec_with_choices(ctx, choices),
        init,
        states,
    )
    &&& forall|k: nat|
        k < states.len() ==> scalar::spec_replays_attempt(
            lines,
            ctx,
            #[trigger] states[k as int],
            k,
            requests,
            choices,
        )
}

/// One joint stream replays the unchanged schedule, including the exact outcomes
/// and committed events at every service, not just those with a successor.
pub proof fn lemma_schedule_choices(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> (choices: spec_fn(nat, nat) -> int)
    requires
        spec_adaptive_schedule(lines, contexts, init, schedule, requests),
    ensures
        spec_raw_schedule(lines, spec_rebound_contexts(contexts, choices), init, schedule),
        forall|t: nat|
            t < contexts.len() ==> spec_replays_projection(
                lines,
                contexts[t as int],
                init,
                #[trigger] spec_projection(schedule, t),
                |k: nat| requests(t, k),
                |k: nat| choices(t, k),
            ),
        forall|i: int|
            0 <= i < schedule.len() ==> {
                let a = #[trigger] schedule[i];
                let t = a.thread;
                let k = spec_projection(schedule.take(i), t).len();
                scalar::spec_replays_attempt(
                    lines,
                    contexts[t as int],
                    a.state,
                    k,
                    |j: nat| requests(t, j),
                    |j: nat| choices(t, j),
                )
            },
{
    hide(spec_step);
    let replays = |t: nat, stream: spec_fn(nat) -> int|
        spec_replays_projection(
            lines,
            contexts[t as int],
            init,
            spec_projection(schedule, t),
            |k: nat| requests(t, k),
            stream,
        );
    let streams = |t: nat| choose|stream: spec_fn(nat) -> int| #[trigger] replays(t, stream);
    let choices = |t: nat, k: nat| streams(t)(k);
    assert forall|t: nat| t < contexts.len() implies spec_replays_projection(
        lines,
        contexts[t as int],
        init,
        #[trigger] spec_projection(schedule, t),
        |k: nat| requests(t, k),
        |k: nat| choices(t, k),
    ) by {
        let states = spec_projection(schedule, t);
        let ctx = contexts[t as int];
        let witness = if states.len() > 0 {
            lemma_candidate_choices(lines, ctx, init, states, |k: nat| requests(t, k))
        } else {
            ctx.scalar_choices
        };
        assert(replays(t, witness));
        assert(exists|stream: spec_fn(nat) -> int| #[trigger] replays(t, stream));
        assert(replays(t, streams(t)));
        assert((|k: nat| choices(t, k)) =~= streams(t));
    }
    assert forall|i: int| 0 <= i < schedule.len() implies {
        let a = #[trigger] schedule[i];
        let t = a.thread;
        let k = spec_projection(schedule.take(i), t).len();
        scalar::spec_replays_attempt(
            lines,
            contexts[t as int],
            a.state,
            k,
            |j: nat| requests(t, j),
            |j: nat| choices(t, j),
        )
    } by {
        lemma_service_position(schedule, i);
    }
    choices
}

/// Only the original contexts need isolated returns. Even if the stream family
/// changes with each prefix, each projection has the same upper bound.
pub proof fn lemma_rebound_schedule_bound(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    schedule: Seq<Service>,
    choices: spec_fn(nat, nat) -> int,
)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        spec_raw_schedule(lines, spec_rebound_contexts(contexts, choices), init, schedule),
    ensures
        schedule.len() == spec_service_count(schedule, contexts.len()),
        schedule.len() <= spec_service_bound(lengths),
        forall|t: nat|
            t < lengths.len() ==> (#[trigger] spec_projection(schedule, t)).len()
                <= lengths[t as int] + 1,
{
    hide(spec_step);
    lemma_exact_count(schedule, contexts.len());
    assert forall|t: nat| t < lengths.len() implies (#[trigger] spec_projection(schedule, t)).len()
        <= lengths[t as int] + 1 by {
        let states = spec_projection(schedule, t);
        if states.len() > 0 {
            lemma_access_prefix(
                lines,
                contexts[t as int],
                init,
                lengths[t as int],
                |k: nat| choices(t, k),
                states,
                (states.len() - 1) as nat,
            );
        }
    }
    lemma_sum_bounds(schedule, lengths);
}

pub proof fn lemma_adaptive_bound(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
        spec_adaptive_schedule(lines, contexts, init, schedule, requests),
    ensures
        schedule.len() == spec_service_count(schedule, contexts.len()),
        schedule.len() <= spec_service_bound(lengths),
{
    let choices = lemma_schedule_choices(lines, contexts, init, schedule, requests);
    lemma_rebound_schedule_bound(lines, contexts, init, lengths, schedule, choices);
}

/// The same finite prefix excludes every request record, even without any
/// consistency assumption across prefixes. This does not force service.
pub proof fn lemma_no_infinite_adaptive_schedule(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    lengths: Seq<nat>,
    stream: spec_fn(nat) -> Service,
)
    requires
        spec_isolated_returns(lines, contexts, init, lengths),
    ensures
        ({
            let prefix = Seq::new(spec_service_bound(lengths) + 1, |i: int| stream(i as nat));
            &&& forall|requests: spec_fn(nat, nat) -> int|
                !spec_adaptive_schedule(lines, contexts, init, prefix, requests)
            &&& forall|choices: spec_fn(nat, nat) -> int|
                !spec_raw_schedule(
                    lines,
                    #[trigger] spec_rebound_contexts(contexts, choices),
                    init,
                    prefix,
                )
        }),
{
    let prefix = Seq::new(spec_service_bound(lengths) + 1, |i: int| stream(i as nat));
    assert forall|requests: spec_fn(nat, nat) -> int|
        !spec_adaptive_schedule(lines, contexts, init, prefix, requests) by {
        if spec_adaptive_schedule(lines, contexts, init, prefix, requests) {
            lemma_adaptive_bound(lines, contexts, init, lengths, prefix, requests);
        }
    }
    assert forall|choices: spec_fn(nat, nat) -> int|
        !spec_raw_schedule(
            lines,
            #[trigger] spec_rebound_contexts(contexts, choices),
            init,
            prefix,
        ) by {
        if spec_raw_schedule(lines, spec_rebound_contexts(contexts, choices), init, prefix) {
            lemma_rebound_schedule_bound(lines, contexts, init, lengths, prefix, choices);
        }
    }
}

/// Equal operands and results do not identify the requests. Thread 1 returns,
/// thread 0 stops just after consuming its first choice, and thread 2 never runs.
proof fn example_independent_requests(base: ThreadContext) {
    hide(spec_exec_inst);
    hide(spec_step);
    reveal_with_fuel(spec_projection, 4);
    let ctx = ThreadContext { target_arch: crate::launch::TargetArch::Sm90a, ..base };
    let f = RegF32 { id: 0 };
    let inst = KernelInst::MaxF32 { dst_f: f, lhs_f: f, rhs_f: f };
    let lines = seq![FlatPtxLine::Inst { inst }, FlatPtxLine::Ret];
    let init = spec_set_f(spec_initial_state_for_counts(0, 0, 0, 0, 1, Map::empty()), 0, 0);
    let requests = |t: nat, i: nat| -(t as int) - i;
    let first = spec_with_choices(ctx, |_: nat| requests(1, 0));
    let second = spec_with_choices(ctx, |_: nat| requests(0, 0));
    scalar::lemma_scalar_step(lines, first, init, inst, f, 0);
    scalar::lemma_scalar_step(lines, second, init, inst, f, 0);
    let end = spec_next_state(lines, first, init);
    // Establish the common outcome before reasoning about the two distinct requests.
    assert(scalar::spec_scalar_word(inst, first, init) == Ok(0) && scalar::spec_scalar_word(
        inst,
        second,
        init,
    ) == Ok(0)) by {
        reveal(scalar::spec_scalar_result);
        reveal(vstd::arithmetic::power::pow);
        reveal(verimath_model::number::dy_int_to_rat);
        reveal(verimath_model::number::dy_to_rat);
        reveal(verimath_model::number::rat_mul);
        reveal(verimath_model::number::rat_abs);
        reveal(verimath_model::number::rat_le);
        assert({
            let t = verimath_model::opspec::Storage::F32;
            &&& t.finite(0)
            &&& crate::hardware::spec_hw_f32_finite(
                crate::hardware::spec_hw_profile(crate::launch::TargetArch::Sm90a),
                verimath_model::rounding::binary_value(t, 0),
            )
        }) by (compute);
    }
    assert(end.pc == 1 && end.scalar_ordinal == 1 && end.f[0] == Some(0));
    assert(spec_next_state(lines, second, init) == end);
    let contexts = seq![ctx, ctx, ctx];
    let schedule = seq![
        Service { thread: 1, state: init },
        Service { thread: 0, state: init },
        Service { thread: 1, state: end },
    ];
    assert(spec_adaptive_schedule(lines, contexts, init, schedule, requests));
    let choices = lemma_schedule_choices(lines, contexts, init, schedule, requests);
    let replay = spec_rebound_contexts(contexts, choices);
    assert(spec_projection(schedule, 0)[0] == init && spec_projection(schedule, 1)[0] == init);
    assert(choices(1, 0) == -1 && choices(0, 0) == 0);
    assert(spec_step(lines, replay[0], init) == StepOutcome::Next(end));
    assert(spec_returned(lines, replay[1], spec_projection(schedule, 1))) by {
        reveal(spec_step);
    }
    assert(spec_projection(schedule, 2).len() == 0);
}

// A fault may end a prefix, but it cannot supply another attempt. Replay
// needs only private continuity and the concrete events of the two requests.
proof fn replay_open_fault(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    requests: spec_fn(nat, nat) -> int,
    a: ThreadState,
    b: ThreadState,
)
    requires
        spec_isolated_returns(lines, seq![ctx], init, seq![2nat]),
        spec_same_private(a, init),
        ({
            let first = spec_with_choices(ctx, |_: nat| requests(0, 0));
            let last = spec_with_choices(ctx, |_: nat| requests(0, 1));
            let event = spec_step_mem_event(lines, first, a, 0);
            &&& spec_is_next(lines, first, a)
            &&& spec_same_private(b, spec_next_state(lines, first, a))
            &&& event is Some && event->Some_0.bytes[0] == 1
            &&& event != spec_step_mem_event(lines, ctx, init, 0)
            &&& spec_step(lines, last, b) == StepOutcome::Faulted(
                b,
                StepFault::UninitializedRead { addr: 7 },
            )
            &&& spec_step_mem_event(lines, last, b, 1) == None
        }),
{
    hide(spec_step);
    hide(spec_isolated_returns);
    hide(spec_step_mem_event);
    hide(spec_same_private);
    reveal_with_fuel(spec_projection, 3);
    let contexts = seq![ctx];
    let lengths = seq![2nat];
    let schedule = seq![Service { thread: 0, state: a }, Service { thread: 0, state: b }];
    assert(spec_projection(schedule, 0) =~= seq![a, b]);
    assert(spec_adaptive_schedule(lines, contexts, init, schedule, requests));
    let choices = lemma_schedule_choices(lines, contexts, init, schedule, requests);
    let replay = spec_rebound_contexts(contexts, choices);
    assert(spec_projection(schedule, 0)[0] == a && spec_projection(schedule, 0)[1] == b);
    let event = spec_step_mem_event(lines, replay[0], a, 0);
    assert(event is Some && event->Some_0.bytes[0] == 1);
    assert(event != spec_step_mem_event(lines, ctx, init, 0));
    assert(spec_step(lines, replay[0], b) == StepOutcome::Faulted(
        b,
        StepFault::UninitializedRead { addr: 7 },
    ));
    assert(spec_step_mem_event(lines, replay[0], b, 1) == None);
    let repeated = schedule.push(schedule.last());
    assert(!spec_adaptive_schedule(lines, contexts, init, repeated, requests)) by {
        lemma_projection_push(schedule, schedule.last(), 0);
        assert(spec_projection(repeated, 0)[1] == b);
    }
    lemma_adaptive_bound(lines, contexts, init, lengths, schedule, requests);
}

/// An initial refresh changes a committed read. Refreshing again can fault
/// at the same address even though both isolated reads succeed.
proof fn example_open_fault(ctx: ThreadContext, requests: spec_fn(nat, nat) -> int) {
    hide(spec_step);
    hide(spec_isolated_returns);
    hide(spec_step_mem_event);
    hide(spec_same_private);
    // Only F32 loads are fetched. Keep unrelated result sets out of the
    // symbolic memory views and event comparisons.
    hide(scalar::spec_scalar_word);
    hide(bf16::spec_load);
    hide(bf16::spec_store);
    reveal_with_fuel(spec_first_uninit_byte, 5);
    let load = FlatPtxLine::Inst {
        inst: KernelInst::LdGlobalF32 { addr_rd: Reg64 { id: 0 }, dst_f: RegF32 { id: 0 } },
    };
    let lines = seq![load, load, FlatPtxLine::Ret];
    let mem = spec_store_u32_le(Map::empty(), 4, 0);
    let init = spec_set_rd(spec_initial_state_for_counts(0, 0, 0, 1, 1, mem), 0, 4);
    let contexts = seq![ctx];
    let lengths = seq![2nat];
    assert(spec_isolated_returns(lines, contexts, init, lengths)) by {
        reveal(spec_isolated_returns);
        reveal(spec_step);
        reveal_with_fuel(spec_trace_ends, 3);
        reveal_with_fuel(spec_trace_state_after, 3);
        let second = spec_next_state(lines, ctx, init);
        assert(second.pc == 1 && second.f[0] == Some(0));
        let end = spec_next_state(lines, ctx, second);
        assert(end.pc == 2);
        assert(spec_trace_state_after(lines, ctx, init, 2) == end);
        assert(spec_trace_ends(lines, ctx, init, 2, StepOutcome::Terminated(end)));
    }
    let a = ThreadState { mem: mem.insert(4, 1), ..init };
    let first = spec_with_choices(ctx, |_: nat| requests(0, 0));
    let last = spec_with_choices(ctx, |_: nat| requests(0, 1));
    let b = ThreadState { mem: mem.remove(7), ..spec_next_state(lines, first, a) };
    assert(spec_is_next(lines, ctx, init)) by {
        reveal(spec_step);
    }
    assert(spec_is_next(lines, first, a) && b.pc == 1 && b.f[0] == Some(1)) by {
        reveal(spec_step);
    }
    assert(spec_step(lines, last, b) == StepOutcome::Faulted(
        b,
        StepFault::UninitializedRead { addr: 7 },
    )) by {
        reveal(spec_step);
    }
    assert(spec_same_private(a, init) && spec_same_private(b, spec_next_state(lines, first, a)))
        by {
        reveal(spec_same_private);
    }
    assert({
        let event = spec_step_mem_event(lines, first, a, 0);
        &&& event is Some && event->Some_0.bytes[0] == 1
        &&& event != spec_step_mem_event(lines, ctx, init, 0)
        &&& spec_step_mem_event(lines, last, b, 1) == None
    }) by {
        reveal(spec_step_mem_event);
    }
    replay_open_fault(lines, ctx, init, requests, a, b);
}

} // verus!
