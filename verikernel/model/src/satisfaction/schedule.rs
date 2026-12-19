//! Independent-thread service for programs without collective sites. Raw
//! attempted accesses need no visibility premise. Completion and progress
//! have independent visibility and service assumptions.
use super::grid::observation::*;
use super::grid::prefix::*;
use super::grid::*;
use super::*;
use crate::coherence::progress::*;
use crate::coherence::*;
use crate::dispatch::adaptive::*;
use crate::dispatch::history::*;
use crate::dispatch::*;
use crate::hazards::conditional::*;
use crate::visibility::*;

verus! {

/// Each prefix can determine a different joint choice family. The binding,
/// active thread set and initial state are independent of that choice.
proof fn lemma_launch_returns(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    original: spec_fn(nat, nat) -> int,
)
    requires
        kernel_satisfies_spec(s, p, l),
        !has_joint_site(kernel_lines(p)),
        cells::binding(s, inp, l.params@, base, mem),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let contexts = grid_contexts(l, base, original);
            &&& contexts.len() > 0
            &&& forall|streams: spec_fn(nat, nat) -> int|
                spec_conflict_free_returns(
                    lines,
                    #[trigger] spec_rebound_contexts(contexts, streams),
                    init,
                )
        }),
{
    hide(spec_valid);
    hide(cells::binding);
    hide(unshared_abi_valid);
    hide(kernel_program_valid);
    hide(kernel_lines);
    hide(spec_isolated_returns);
    hide(conflict_free);
    hide(cells::store_coverage);
    hide(run_obligations);
    hide(general::kernel_satisfies_spec);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let contexts = grid_contexts(l, base, original);
    if !static_abi_launch(s, l) {
        reveal(unshared_abi_valid);
        reveal(general::kernel_satisfies_spec);
        reveal(cells::binding);
        lemma_general_disjoint_from_static_binding(s, p, l, inp, base, mem);
    }
    lemma_grid_threads(l);
    assert forall|streams: spec_fn(nat, nat) -> int|
        spec_conflict_free_returns(
            lines,
            #[trigger] spec_rebound_contexts(contexts, streams),
            init,
        ) by {
        lemma_grid_rebinding(l, base, original, streams);
        let family = grid_contexts(l, base, streams);
        let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
            grid_return(s, p, inp, family, mem, ns, after);
        assert(spec_isolated_returns(lines, family, init, ns));
        assert(conflict_free(isolated_traces(lines, family, init, ns)));
    }
}

/// Every prefix fits the reference service bound, including terminal
/// attempts. No foreign store can overlap even an open load or store.
pub proof fn lemma_raw_services(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    original: spec_fn(nat, nat) -> int,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> (ns: Seq<nat>)
    requires
        kernel_satisfies_spec(s, p, l),
        !has_joint_site(kernel_lines(p)),
        cells::binding(s, inp, l.params@, base, mem),
        spec_adaptive_schedule(
            kernel_lines(p),
            grid_contexts(l, base, original),
            spec_initial_state_for_program(p, mem),
            schedule,
            requests,
        ),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let contexts = grid_contexts(l, base, original);
            &&& spec_isolated_returns(lines, contexts, init, ns)
            &&& schedule.len() == spec_service_count(schedule, contexts.len())
            &&& schedule.len() <= spec_service_bound(ns)
            &&& forall|i: int, a: int|
                0 <= i < schedule.len() && ((spec_attempted_load(
                    lines,
                    (#[trigger] schedule[i]).state,
                ) matches Some((addr, width)) && addr <= a < addr + width) || spec_store_attempt_at(
                    lines,
                    schedule[i].state,
                    a,
                )) ==> #[trigger] spec_no_foreign_store(lines, schedule, schedule[i].thread, a)
        }),
{
    hide(spec_valid);
    hide(cells::binding);
    hide(spec_adaptive_schedule);
    hide(spec_isolated_returns);
    hide(spec_attempted_load);
    hide(spec_store_attempt_at);
    hide(spec_no_foreign_store);
    hide(spec_service_count);
    hide(spec_service_bound);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let contexts = grid_contexts(l, base, original);
    let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
        grid_return(s, p, inp, contexts, mem, ns, after);
    lemma_launch_returns(s, p, l, inp, base, mem, original);
    lemma_adaptive_bound(lines, contexts, init, ns, schedule, requests);
    assert forall|i: int, a: int|
        0 <= i < schedule.len() && ((spec_attempted_load(
            lines,
            (#[trigger] schedule[i]).state,
        ) matches Some((addr, width)) && addr <= a < addr + width) || spec_store_attempt_at(
            lines,
            schedule[i].state,
            a,
        )) implies #[trigger] spec_no_foreign_store(lines, schedule, schedule[i].thread, a) by {
        lemma_adaptive_exclusion(lines, contexts, init, schedule, requests, i);
    }
    ns
}

/// The device only supplies raw service and conditional visibility. Construct
/// a replay from *its* requests, including the last open attempt. A finished
/// schedule uses this same replay for effects, physical and ideal outputs.
pub proof fn lemma_visible_services(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    original: spec_fn(nat, nat) -> int,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> (witness: (spec_fn(nat, nat) -> int, Seq<nat>, Map<int, int>))
    requires
        kernel_satisfies_spec(s, p, l),
        !has_joint_site(kernel_lines(p)),
        cells::binding(s, inp, l.params@, base, mem),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let contexts = grid_contexts(l, base, original);
            &&& spec_adaptive_schedule(lines, contexts, init, schedule, requests)
            &&& spec_adaptive_visibility(lines, contexts, init, schedule, requests)
        }),
    ensures
        ({
            let (choices, ns, after) = witness;
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let contexts = grid_contexts(l, base, original);
            let family = grid_contexts(l, base, choices);
            &&& grid_return(s, p, inp, family, mem, ns, after)
            &&& spec_coherent_schedule(lines, family, init, schedule)
            &&& requested_prefix_safe(s, p, inp, contexts, mem, schedule, requests, choices, ns)
            &&& spec_all_requested_returned(lines, contexts, schedule, requests)
                ==> requested_result(s, p, inp, contexts, mem, schedule, requests, after)
        }),
{
    hide(spec_valid);
    hide(cells::binding);
    hide(spec_adaptive_schedule);
    hide(spec_adaptive_visibility);
    hide(spec_coherent_schedule);
    hide(spec_replays_projection);
    hide(spec_all_requested_returned);
    hide(requested_prefix_safe);
    hide(requested_result);
    hide(grid_return);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let contexts = grid_contexts(l, base, original);
    lemma_launch_returns(s, p, l, inp, base, mem, original);
    let choices = lemma_adaptive_coherence(lines, contexts, init, schedule, requests);
    lemma_grid_rebinding(l, base, original, choices);
    let family = grid_contexts(l, base, choices);
    let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
        grid_return(s, p, inp, family, mem, ns, after);
    lemma_requested_prefix_safety(s, p, inp, contexts, mem, schedule, requests, choices, ns, after);
    if spec_all_requested_returned(lines, contexts, schedule, requests) {
        lemma_requested_observation(
            s,
            p,
            inp,
            contexts,
            mem,
            schedule,
            requests,
            choices,
            ns,
            after,
        );
    }
    (choices, ns, after)
}

/// The final image belongs to the same physical services and requests as
/// the return, both for a finite continuation and for each stable prefix.
pub open spec fn completed_services(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    done: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> bool {
    &&& spec_all_requested_returned(kernel_lines(p), contexts, done, requests)
    &&& exists|after: Map<int, int>| #[trigger]
        requested_result(s, p, inp, contexts, mem, done, requests, after)
}

/// Every visible prefix, including the empty one, has a finite continuation
/// with its original views and the same requests. This is not a fairness premise.
pub proof fn lemma_service_completion(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    original: spec_fn(nat, nat) -> int,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
) -> (done: Seq<Service>)
    requires
        kernel_satisfies_spec(s, p, l),
        !has_joint_site(kernel_lines(p)),
        cells::binding(s, inp, l.params@, base, mem),
        schedule.len() > 0 ==> {
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let contexts = grid_contexts(l, base, original);
            &&& spec_adaptive_schedule(lines, contexts, init, schedule, requests)
            &&& spec_adaptive_visibility(lines, contexts, init, schedule, requests)
        },
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let contexts = grid_contexts(l, base, original);
            &&& done.len() >= schedule.len()
            &&& done.take(schedule.len() as int) == schedule
            &&& spec_adaptive_schedule(lines, contexts, init, done, requests)
            &&& spec_adaptive_visibility(lines, contexts, init, done, requests)
            &&& completed_services(s, p, inp, contexts, mem, done, requests)
        }),
{
    hide(kernel_satisfies_spec);
    hide(cells::binding);
    hide(grid_return);
    hide(spec_all_requested_returned);
    hide(requested_result);
    hide(requested_prefix_safe);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let contexts = grid_contexts(l, base, original);
    lemma_launch_returns(s, p, l, inp, base, mem, original);
    if schedule.len() == 0 {
        assert forall|t: nat| t < contexts.len() implies #[trigger] spec_projection(
            schedule,
            t,
        ).len() == 0 by {};
    }
    let done = lemma_complete_adaptive_prefix(lines, contexts, init, schedule, requests);
    lemma_visible_services(s, p, l, inp, base, mem, original, done, requests);
    done
}

/// Stuttering and even different replay requests across prefixes are allowed.
/// Demand a length increase only while a thread is absent or can take a Next
/// step. This does not assume return, freedom from faults, or per-thread fairness.
pub proof fn lemma_service_progress(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    original: spec_fn(nat, nat) -> int,
    history: spec_fn(nat) -> Seq<Service>,
    requests: spec_fn(nat) -> spec_fn(nat, nat) -> int,
    now: nat,
) -> (k: nat)
    requires
        kernel_satisfies_spec(s, p, l),
        !has_joint_site(kernel_lines(p)),
        cells::binding(s, inp, l.params@, base, mem),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let contexts = grid_contexts(l, base, original);
            &&& forall|i: nat|
                spec_adaptive_schedule(lines, contexts, init, #[trigger] history(i), requests(i))
                    && spec_adaptive_visibility(lines, contexts, init, history(i), requests(i))
            &&& forall|i: nat, j: nat|
                i < j ==> (#[trigger] history(i)).len() <= (#[trigger] history(j)).len()
            &&& forall|i: nat|
                spec_adaptive_pending(lines, contexts, #[trigger] history(i), requests(i))
                    ==> exists|j: nat| j > i && (#[trigger] history(j)).len() > history(i).len()
        }),
    ensures
        k >= now,
        forall|j: nat|
            j >= k ==> completed_services(
                s,
                p,
                inp,
                grid_contexts(l, base, original),
                mem,
                #[trigger] history(j),
                requests(j),
            ),
{
    hide(completed_services);
    hide(kernel_satisfies_spec);
    hide(cells::binding);
    hide(grid_return);
    hide(spec_adaptive_schedule);
    hide(spec_adaptive_visibility);
    hide(spec_adaptive_pending);
    hide(spec_all_requested_returned);
    hide(requested_prefix_safe);
    hide(requested_result);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let contexts = grid_contexts(l, base, original);
    lemma_launch_returns(s, p, l, inp, base, mem, original);
    let k = lemma_eventual_adaptive_termination(lines, contexts, init, history, requests, now);
    assert forall|j: nat| j >= k implies completed_services(
        s,
        p,
        inp,
        contexts,
        mem,
        #[trigger] history(j),
        requests(j),
    ) by {
        reveal(completed_services);
        let (_, _, after) = lemma_visible_services(
            s,
            p,
            l,
            inp,
            base,
            mem,
            original,
            history(j),
            requests(j),
        );
        assert(requested_result(s, p, inp, contexts, mem, history(j), requests(j), after));
    }
    k
}

} // verus!
