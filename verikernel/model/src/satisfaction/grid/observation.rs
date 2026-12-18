//! Transfer an isolated grid return to the actual requests and their synchronized
//! image. Terminal views need not contain the final bytes.
use super::*;
use crate::coherence::observation::adaptive::*;
use crate::coherence::observation::*;
use crate::coherence::spec_coherent_schedule;
use crate::dispatch::adaptive::*;
use crate::dispatch::{spec_projection, Service};

verus! {

/// Rebinding choices preserves addresses, including the full set of store
/// occurrences counted at each cell. No permission or binding premise is needed.
proof fn lemma_observation_params(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    other: ThreadContext,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
)
    requires
        ctx.params_u64 == other.params_u64,
    ensures
        f32_store_coverage(s, inp, ctx, grid_events(traces)) == f32_store_coverage(
            s,
            inp,
            other,
            grid_events(traces),
        ),
        grid_f32_observation(s, inp, ctx, after, traces, Storage::F32) == grid_f32_observation(
            s,
            inp,
            other,
            after,
            traces,
            Storage::F32,
        ),
{
    hide(f32_cell);
    hide(protected_location);
    hide(spec_load_u32_le);
    hide(grid_events);
    let events = grid_events(traces);
    let left = grid_f32_observation(s, inp, ctx, after, traces, Storage::F32);
    let right = grid_f32_observation(s, inp, other, after, traces, Storage::F32);
    assert(left.bits =~= right.bits);
    assert forall|b: u32, p: Shape| #[trigger] (left.writes)(b, p) == (right.writes)(b, p) by {
        lemma_f32_write_index(s, inp, ctx, events, b, p);
        lemma_f32_write_index(s, inp, other, events, b, p);
        assert(f32_write_indices(s, inp, ctx, events, b, p) =~= f32_write_indices(
            s,
            inp,
            other,
            events,
            b,
            p,
        ));
    }
    assert(left.writes =~= right.writes);
}

/// The same replay witnesses the physical trace and the ideal fold. The
/// reference supplies a completion; uniqueness fixes every synchronized image.
pub proof fn lemma_requested_observation(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    schedule: Seq<Service>,
    requests: spec_fn(nat, nat) -> int,
    choices: spec_fn(nat, nat) -> int,
    ns: Seq<nat>,
    reference_after: Map<int, int>,
)
    requires
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let family = spec_rebound_contexts(contexts, choices);
            &&& grid_return(s, p, inp, family, mem, ns, reference_after)
            &&& spec_coherent_schedule(lines, family, init, schedule)
            &&& forall|t: nat|
                t < contexts.len() ==> spec_replays_projection(
                    lines,
                    contexts[t as int],
                    init,
                    #[trigger] spec_projection(schedule, t),
                    |k: nat| requests(t, k),
                    |k: nat| choices(t, k),
                )
            &&& spec_all_requested_returned(lines, contexts, schedule, requests)
        }),
    ensures
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let actual = requested_traces(lines, contexts, schedule, requests);
            &&& grid_completion(mem, reference_after, actual)
            &&& f32_store_coverage(s, inp, contexts[0], grid_events(actual))
            &&& forall|after: Map<int, int>| #[trigger]
                grid_completion(mem, after, actual) ==> {
                    &&& after == reference_after
                    &&& run_obligations(
                        s,
                        inp,
                        &grid_f32_observation(s, inp, contexts[0], after, actual, Storage::F32),
                    )
                    &&& exists|words: Map<int, real>|
                        requested_ideal_completion(
                            lines,
                            contexts,
                            init,
                            schedule,
                            requests,
                            after,
                            words,
                        )
                    &&& forall|words: Map<int, real>| #[trigger]
                        requested_ideal_completion(
                            lines,
                            contexts,
                            init,
                            schedule,
                            requests,
                            after,
                            words,
                        ) ==> ideal_image_matches(
                            s,
                            inp,
                            contexts[0],
                            ThreadState { mem: after, ..init },
                            IdealValues { words, ..empty_ideal() },
                        )
                }
        }),
{
    hide(grid_completion);
    hide(f32_store_coverage);
    hide(grid_f32_observation);
    hide(run_obligations);
    hide(grid_ideal_outputs_match);
    hide(projected_ideal_completion);
    hide(requested_ideal_completion);
    hide(ideal_word);
    hide(eval_expr);
    hide(reference_value_defined);
    hide(value_to_number);
    hide(spec_coherent_schedule);
    hide(spec_replays_projection);
    hide(spec_all_requested_returned);
    hide(isolated_returns);
    hide(conflict_free);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let family = spec_rebound_contexts(contexts, choices);
    let actual = requested_traces(lines, contexts, schedule, requests);
    lemma_requested_projections(lines, contexts, init, schedule, requests, choices);
    lemma_returned_projections(lines, family, init, ns, schedule);
    assert forall|after: Map<int, int>| #[trigger] grid_completion(mem, after, actual) implies after
        == reference_after by {
        lemma_grid_completion_unique(mem, after, reference_after, actual);
    }
    lemma_observation_params(s, inp, family[0], contexts[0], reference_after, actual);
    lemma_projected_observation(
        s,
        inp,
        lines,
        family,
        init,
        ns,
        schedule,
        reference_after,
        Storage::F32,
    );
    let end = ThreadState { mem: reference_after, ..init };
    assert forall|words: Map<int, real>| #[trigger]
        requested_ideal_completion(
            lines,
            contexts,
            init,
            schedule,
            requests,
            reference_after,
            words,
        ) implies ideal_image_matches(
        s,
        inp,
        contexts[0],
        end,
        IdealValues { words, ..empty_ideal() },
    ) by {
        let v = IdealValues { words, ..empty_ideal() };
        assert(ideal_image_matches(s, inp, family[0], end, v));
    }
}

} // verus!
