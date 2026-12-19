//! Return obligations for isolated threads and joint warp histories. Scheduling is
//! a separate obligation; this relation neither selects nor validates a launch.
use super::*;
use crate::geometry::*;
use crate::global_effects::*;
use crate::ideal::grid::*;
use crate::interference::*;
use verimath_model::analysis::Cut;

pub mod cta;
pub mod joint;
pub mod observation;
pub mod prefix;

verus! {

/// `isolated_returns` enforces common parameter maps. Permissions are local,
/// but coverage counts every occurrence across threads. Both output checks use
/// the same completed bytes and the same physical prefixes from the program.
pub open spec fn grid_return(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
) -> bool {
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, contexts, init, ns);
    &&& contexts.len() > 0
    &&& isolated_returns(lines, contexts, init, ns)
    &&& conflict_free(traces)
    &&& forall|t: int|
        0 <= t < contexts.len() ==> cells::accesses_allowed(
            s,
            inp,
            #[trigger] contexts[t],
            spec_collect_trace_events(lines, contexts[t], init, ns[t]),
        )
    &&& cells::store_coverage(s, inp, contexts[0], grid_events(traces))
    &&& grid_completion(mem, after, traces)
    &&& grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after)
    &&& run_obligations(
        s,
        inp,
        &cells::image::observation(s, inp, contexts[0], after, traces, Storage::F32),
    )
}

/// Given conflict-free returns, permissions and coverage, derive completion
/// and effects. Only the ideal and numeric comparisons remain for that image.
pub proof fn lemma_grid_return_intro(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
)
    requires
        contexts.len() > 0,
        cells::binding(s, inp, l.params@, contexts[0], mem),
        ({
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let traces = isolated_traces(lines, contexts, init, ns);
            &&& isolated_returns(lines, contexts, init, ns)
            &&& conflict_free(traces)
            &&& forall|t: int|
                0 <= t < contexts.len() ==> cells::accesses_allowed(
                    s,
                    inp,
                    #[trigger] contexts[t],
                    spec_collect_trace_events(lines, contexts[t], init, ns[t]),
                )
            &&& cells::store_coverage(s, inp, contexts[0], grid_events(traces))
            &&& forall|after: Map<int, int>| #[trigger]
                grid_completion(mem, after, traces) ==> {
                    &&& grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after)
                    &&& outputs_numeric_satisfied(
                        s,
                        inp,
                        &cells::image::observation(
                            s,
                            inp,
                            contexts[0],
                            after,
                            traces,
                            Storage::F32,
                        ),
                    )
                }
        }),
    ensures
        exists|after: Map<int, int>| grid_return(s, p, inp, contexts, mem, ns, after),
{
    hide(grid_ideal_outputs_match);
    hide(grid_completion);
    hide(outputs_numeric_satisfied);
    hide(effects_satisfied);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let traces = isolated_traces(lines, contexts, init, ns);
    lemma_initial_state_well_formed(p, mem);
    lemma_isolated_effects(s, inp, l.params@, lines, contexts, init, ns, Storage::F32);
    let after = choose|after: Map<int, int>| grid_completion(mem, after, traces);
    // The binding includes input validity, so F32 meets every legal accumulator minimum.
    assert(s.numerics.min_acc_dtype.is_acc_float());
    match s.numerics.min_acc_dtype {
        Storage::F32 | Storage::F16 | Storage::Bf16 => {},
        _ => {},
    }
    assert(grid_return(s, p, inp, contexts, mem, ns, after));
}

/// No binding hypothesis: even for an arbitrary context, the only possible
/// completion of a singleton return is the thread's actual final byte map.
pub proof fn lemma_singleton_grid_return(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
    n: nat,
    after: Map<int, int>,
)
    ensures
        grid_return(s, p, inp, seq![ctx], mem, seq![n], after) <==> {
            let init = spec_initial_state_for_program(p, mem);
            &&& kernel_return(s, p, inp, ctx, mem, n)
            &&& after == spec_trace_state_after(kernel_lines(p), ctx, init, n).mem
        },
{
    hide(spec_trace_ends);
    hide(ideal_outputs_match);
    hide(grid_ideal_outputs_match);
    hide(run_obligations);
    hide(cells::accesses_allowed);
    hide(cells::store_coverage);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let end = spec_trace_state_after(lines, ctx, init, n);
    let traces = isolated_traces(lines, seq![ctx], init, seq![n]);
    if spec_trace_ends(lines, ctx, init, n, StepOutcome::Terminated(end)) {
        lemma_singleton_completion(s, inp, lines, ctx, init, n, Storage::F32);
        lemma_singleton_ideal(s, inp, lines, ctx, init, n);
        if grid_completion(mem, after, traces) {
            lemma_grid_completion_unique(mem, after, end.mem, traces);
        }
    }
}

/// Select the service domain before any return is chosen. A skipped site
/// is not permission to mix independent lane lengths with warp rounds.
/// A singleton still has its original scalar semantics: reaching a
/// collective faults, even though an untaken branch may contain one.
pub open spec fn warp_service(p: &KernelProgram, contexts: Seq<ThreadContext>) -> bool {
    contexts.len() > 1 && has_joint_site(kernel_lines(p))
}

/// A successful witness is available for *each* configured environment, not
/// only the one used to instantiate the non-vacuity theorem.
pub proof fn lemma_block_return(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    e: cta::Environment,
) -> (r: (
    Seq<cta::Return>,
    Seq<nat>,
    Map<int, int>,
    Seq<crate::warp::rounds::WarpState>,
    Map<int, Cut>,
))
    requires
        kernel_satisfies_spec(s, p, l),
        needs_cta(kernel_lines(p)),
        cells::binding(s, inp, l.params@, base, mem),
        cta::configured(l, e),
    ensures
        cta::completed(
            s,
            p,
            l,
            inp,
            grid_contexts(l, base, choices),
            mem,
            e,
            r.0,
            r.1,
            r.2,
            r.3,
            r.4,
        ),
{
    hide(cta::completed);
    hide(cells::binding);
    hide(kernel_program_valid);
    hide(kernel_abi_valid);
    hide(spec_valid);
    let contexts = grid_contexts(l, base, choices);
    assert(cta::execution(s, p, l, inp, contexts, mem, e));
    choose|
        blocks: Seq<cta::Return>,
        ns: Seq<nat>,
        after: Map<int, int>,
        ends: Seq<crate::warp::rounds::WarpState>,
        words: Map<int, Cut>,
    | #[trigger]
        cta::completed(s, p, l, inp, contexts, mem, e, blocks, ns, after, ends, words)
}

pub open spec fn executed(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
) -> bool {
    if !static_abi_launch(s, l) {
        contexts.len() > 0 && general::observed(s, p, l, inp, contexts[0], mem, ns, after)
    } else if needs_cta(kernel_lines(p)) {
        exists|
            e: cta::Environment,
            blocks: Seq<cta::Return>,
            ends: Seq<crate::warp::rounds::WarpState>,
            words: Map<int, Cut>,
        |
            cta::configured(l, e) && #[trigger] cta::completed(
                s,
                p,
                l,
                inp,
                contexts,
                mem,
                e,
                blocks,
                ns,
                after,
                ends,
                words,
            )
    } else if warp_service(p, contexts) {
        joint::returned(s, p, inp, contexts, mem, ns, after)
    } else {
        grid_return(s, p, inp, contexts, mem, ns, after)
    }
}

proof fn lemma_rank1_observation_eq(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    acc_dtype: Storage,
)
    requires
        forall|bid: int|
            0 <= bid < s.domain.buffers@.len() ==> (#[trigger] s.domain.buffers@[bid]).shape@.len()
                == 1,
    ensures
        general::observation(s, inp, ctx, after, traces, acc_dtype) == cells::image::observation(
            s,
            inp,
            ctx,
            after,
            traces,
            acc_dtype,
        ),
{
    let g = general::observation(s, inp, ctx, after, traces, acc_dtype);
    let c = cells::image::observation(s, inp, ctx, after, traces, acc_dtype);
    let flat = grid_events(traces);
    assert(g.bits =~= c.bits) by {
        assert forall|b: u32, p: Shape| #[trigger] (g.bits)(b, p) == (c.bits)(b, p) by {
            if b < s.domain.buffers@.len() {
                let sh = buffer_shape(s, inp, b as int);
                assert(sh.len() == 1);
                assert(general::cell(s, inp, b, p) <==> f32_cell(s, inp, b, p));
                if general::cell(s, inp, b, p) {
                    reveal_with_fuel(offset, 2);
                    reveal_with_fuel(size, 2);
                    assert(sh.skip(1).len() == 0);
                    assert(size(sh.skip(1)) == 1);
                    assert(offset(sh.skip(1), p.skip(1)) == 0);
                    assert(offset(sh, p) == p[0]);
                    assert(general::cell_address(s, inp, ctx, b, p) == element::at(s, ctx, b, p));
                }
            }
        }
    }
    assert(g.writes =~= c.writes) by {
        assert forall|b: u32, p: Shape| #[trigger] (g.writes)(b, p) == (c.writes)(b, p) by {
            if b < s.domain.buffers@.len() {
                let sh = buffer_shape(s, inp, b as int);
                assert(sh.len() == 1);
                assert(general::cell(s, inp, b, p) <==> f32_cell(s, inp, b, p));
                if general::cell(s, inp, b, p) {
                    reveal_with_fuel(offset, 2);
                    reveal_with_fuel(size, 2);
                    assert(sh.skip(1).len() == 0);
                    assert(size(sh.skip(1)) == 1);
                    assert(offset(sh.skip(1), p.skip(1)) == 0);
                    assert(offset(sh, p) == p[0]);
                    assert(general::cell_address(s, inp, ctx, b, p) == element::at(s, ctx, b, p));
                }
            }
            assert(general::write_indices(s, inp, ctx, flat, b, p) =~= cells::write_indices(
                s,
                inp,
                ctx,
                flat,
                b,
                p,
            ));
        }
    }
}

/// Every service domain compares the actual observed physical result.
pub proof fn lemma_observation(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    ns: Seq<nat>,
    after: Map<int, int>,
) -> (events: Seq<Seq<MemoryEvent>>)
    requires
        executed(s, p, l, inp, contexts, mem, ns, after),
    ensures
        contexts.len() > 0,
        grid_completion(mem, after, events),
        (static_abi_launch(s, l) || forall|bid: int|
            0 <= bid < s.domain.buffers@.len() ==> (#[trigger] s.domain.buffers@[bid]).shape@.len()
                == 1) ==> run_obligations(
            s,
            inp,
            &cells::image::observation(s, inp, contexts[0], after, events, Storage::F32),
        ),
        !static_abi_launch(s, l) ==> run_obligations(
            s,
            inp,
            &general::observation(s, inp, contexts[0], after, events, Storage::F32),
        ),
{
    hide(run_obligations);
    hide(grid_completion);
    hide(cells::accesses_allowed);
    hide(cells::store_coverage);
    hide(general::accesses_allowed);
    hide(general::store_coverage);
    hide(joint::merged_words);
    hide(ideal_image_matches);
    hide(cta::returned);
    hide(crate::warp::rounds::returned);
    hide(isolated_returns);
    hide(kernel_lines);
    if !static_abi_launch(s, l) {
        reveal(general::observed);
        let events = choose|events: Seq<Seq<MemoryEvent>>|
            {
                &&& #[trigger] grid_completion(mem, after, events)
                &&& general::accesses_allowed(s, inp, contexts[0], grid_events(events))
                &&& general::store_coverage(s, inp, contexts[0], grid_events(events))
                &&& run_obligations(
                    s,
                    inp,
                    &general::observation(s, inp, contexts[0], after, events, Storage::F32),
                )
                &&& (p.body@.len() == 0 ==> events.len() == ns.len() && forall|t: int|
                    0 <= t < events.len() ==> (#[trigger] events[t]).len() == 0)
            };
        if forall|bid: int|
            0 <= bid < s.domain.buffers@.len() ==> (#[trigger] s.domain.buffers@[bid]).shape@.len()
                == 1 {
            lemma_rank1_observation_eq(s, inp, contexts[0], after, events, Storage::F32);
        }
        events
    } else if needs_cta(kernel_lines(p)) {
        let (e, blocks, ends, words) = choose|
            e: cta::Environment,
            blocks: Seq<cta::Return>,
            ends: Seq<crate::warp::rounds::WarpState>,
            words: Map<int, Cut>,
        |
            cta::configured(l, e) && #[trigger] cta::completed(
                s,
                p,
                l,
                inp,
                contexts,
                mem,
                e,
                blocks,
                ns,
                after,
                ends,
                words,
            );
        lemma_grid_threads(l);
        joint::traces(ends)
    } else if !warp_service(p, contexts) {
        isolated_traces(kernel_lines(p), contexts, spec_initial_state_for_program(p, mem), ns)
    } else {
        let (ends, words) = choose|ends: Seq<crate::warp::rounds::WarpState>, words: Map<int, Cut>|
            joint::completed(s, p, inp, contexts, mem, ns, after, ends, words);
        joint::traces(ends)
    }
}

/// The endpoints may depend on the entire joint family, but not on
/// which output, ideal value or physical effect is being inspected.
pub open spec fn grid_execution(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
) -> bool {
    if warp_service(p, contexts) {
        exists|ns: Seq<nat>, after: Map<int, int>|
            joint::returned(s, p, inp, contexts, mem, ns, after)
    } else {
        exists|ns: Seq<nat>, after: Map<int, int>| grid_return(s, p, inp, contexts, mem, ns, after)
    }
}

/// A singleton's length vector has exactly one entry. Neither the vector
/// nor the existential completion introduces any additional execution.
pub proof fn lemma_singleton_grid_execution(
    s: &OpSpec,
    p: &KernelProgram,
    inp: &InputState,
    ctx: ThreadContext,
    mem: Map<int, int>,
)
    ensures
        kernel_execution(s, p, inp, ctx, mem) <==> grid_execution(s, p, inp, seq![ctx], mem),
{
    hide(kernel_return);
    if kernel_execution(s, p, inp, ctx, mem) {
        let n = choose|n: nat| kernel_return(s, p, inp, ctx, mem, n);
        let after = spec_trace_state_after(
            kernel_lines(p),
            ctx,
            spec_initial_state_for_program(p, mem),
            n,
        ).mem;
        lemma_singleton_grid_return(s, p, inp, ctx, mem, n, after);
    } else if exists|ns: Seq<nat>, after: Map<int, int>|
        grid_return(s, p, inp, seq![ctx], mem, ns, after) {
        let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
            grid_return(s, p, inp, seq![ctx], mem, ns, after);
        assert(ns =~= seq![ns[0]]);
        lemma_singleton_grid_return(s, p, inp, ctx, mem, ns[0], after);
    }
}

/// A joint stream supplies the lone thread's stream. Conversely, lift any
/// original stream by ignoring the thread index, preserving the entire context.
pub proof fn lemma_unit_grid_execution(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        grid_geometry(l),
        grid_threads(l) == 1,
    ensures
        (forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
            kernel_binding(s, l, &inp, ctx, mem) ==> kernel_execution(s, p, &inp, ctx, mem)) <==> (
        forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
        | #[trigger]
            cells::binding(s, &inp, l.params@, base, mem) ==> grid_execution(
                s,
                p,
                &inp,
                #[trigger] grid_contexts(l, base, choices),
                mem,
            )),
{
    hide(kernel_execution);
    hide(grid_execution);
    hide(cells::binding);
    if forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
        kernel_binding(s, l, &inp, ctx, mem) ==> kernel_execution(s, p, &inp, ctx, mem) {
        assert forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
        | #[trigger]
            cells::binding(s, &inp, l.params@, base, mem) implies grid_execution(
            s,
            p,
            &inp,
            #[trigger] grid_contexts(l, base, choices),
            mem,
        ) by {
            lemma_unit_grid_binding(s, l, &inp, base, mem, choices);
            let ctx = grid_context(l, base, 0, choices);
            assert(grid_contexts(l, base, choices) =~= seq![ctx]);
            lemma_singleton_grid_execution(s, p, &inp, ctx, mem);
        }
    } else {
        let (inp, ctx, mem) = choose|inp: InputState, ctx: ThreadContext, mem: Map<int, int>|
         #[trigger]
            kernel_binding(s, l, &inp, ctx, mem) && !kernel_execution(s, p, &inp, ctx, mem);
        let choices = |_: nat, i: nat| (ctx.scalar_choices)(i);
        lemma_unit_grid_binding(s, l, &inp, ctx, mem, choices);
        assert(grid_context(l, ctx, 0, choices) == ctx);
        assert(grid_contexts(l, ctx, choices) =~= seq![ctx]);
        lemma_singleton_grid_execution(s, p, &inp, ctx, mem);
        assert(!grid_execution(s, p, &inp, grid_contexts(l, ctx, choices), mem));
    }
}

/// Realizability uses only the shared maps and initial bytes. A fixed stream
/// suffices here because this clause places no conditions on execution.
pub proof fn lemma_unit_grid_realization(s: &OpSpec, l: &CoreLaunch)
    requires
        grid_geometry(l),
        grid_threads(l) == 1,
    ensures
        (forall|inp: InputState|
            input_valid(s, &inp) ==> exists|ctx: ThreadContext, mem: Map<int, int>|
                kernel_binding(s, l, &inp, ctx, mem)) <==> (forall|inp: InputState|
            input_valid(s, &inp) ==> exists|base: ThreadContext, mem: Map<int, int>|
                cells::binding(s, &inp, l.params@, base, mem)),
{
    hide(input_valid);
    hide(cells::binding);
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies {
        (exists|ctx: ThreadContext, mem: Map<int, int>| kernel_binding(s, l, &inp, ctx, mem)) <==> (
        exists|base: ThreadContext, mem: Map<int, int>|
            cells::binding(s, &inp, l.params@, base, mem))
    } by {
        if exists|base: ThreadContext, mem: Map<int, int>|
            cells::binding(s, &inp, l.params@, base, mem) {
            let (base, mem) = choose|base: ThreadContext, mem: Map<int, int>|
                cells::binding(s, &inp, l.params@, base, mem);
            lemma_unit_grid_binding(s, l, &inp, base, mem, |_: nat, _: nat| 0int);
        } else if exists|ctx: ThreadContext, mem: Map<int, int>|
            kernel_binding(s, l, &inp, ctx, mem) {
            let (ctx, mem) = choose|ctx: ThreadContext, mem: Map<int, int>|
                kernel_binding(s, l, &inp, ctx, mem);
            assert(cells::binding(s, &inp, l.params@, ctx, mem));
        }
    }
}

/// At unit geometry on a static ABI launch, the entire contract, including
/// realizability and the universal execution quantifier, is equivalent to the
/// one-thread formula.
pub proof fn lemma_unit_satisfaction(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch)
    requires
        unit_launch(l),
        static_abi_launch(s, l),
    ensures
        kernel_satisfies_spec(s, p, l) <==> ({
            &&& spec_valid(s)
            &&& unit_launch_valid(s, l)
            &&& kernel_program_valid(p, l)
            &&& forall|inp: InputState|
                input_valid(s, &inp) ==> exists|ctx: ThreadContext, mem: Map<int, int>|
                    kernel_binding(s, l, &inp, ctx, mem)
            &&& forall|inp: InputState, ctx: ThreadContext, mem: Map<int, int>| #[trigger]
                kernel_binding(s, l, &inp, ctx, mem) ==> kernel_execution(s, p, &inp, ctx, mem)
        }),
{
    hide(spec_valid);
    hide(input_valid);
    hide(kernel_program_valid);
    hide(unshared_abi_valid);
    hide(kernel_binding);
    hide(cells::binding);
    hide(grid_execution);
    hide(kernel_execution);
    if kernel_program_valid(p, l) {
        assert(!needs_cta(kernel_lines(p))) by {
            reveal(kernel_program_valid);
        }
    }
    if unit_launch_valid(s, l) && kernel_program_valid(p, l) {
        lemma_single_thread_launch(s, p, l);
        lemma_unit_grid_execution(s, p, l);
        lemma_unit_grid_realization(s, l);
    }
}

} // verus!
