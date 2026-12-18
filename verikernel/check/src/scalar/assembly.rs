//! Instantiate the per-thread replay on the actual grid. Each paired value
//! comes from a physical store in one returning thread, not a coordinate guess.
use super::completion::*;
use super::coverage::*;
use super::events::*;
use super::ledger::*;
use super::{float::Float, image, outputs, replay::Run};
use verikernel_model::effects::*;
use verikernel_model::geometry::*;
use verikernel_model::global_effects::*;
use verikernel_model::ideal::grid::*;
use verikernel_model::ideal::*;
use verikernel_model::interference::*;
use verikernel_model::ir::*;
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::grid::*;
use verikernel_model::satisfaction::*;
use verimath_check::graph::{domain::*, formula};
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::{Access, OpSpec, Storage};
use vstd::prelude::*;
pub(super) mod block;
pub mod group;

verus! {

spec fn lengths(runs: Seq<Run>) -> Seq<nat> {
    Seq::new(runs.len(), |t: int| runs[t].steps as nat)
}

// Keep instantiation separate from interference. This statement also holds
// for a locally correct program with collisions or missing global stores.
proof fn lemma_returns(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    runs: Seq<Run>,
)
    requires
        grid_geometry(l),
        f32_binding(s, inp, l.params@, base, mem),
        runs.len() == grid_threads(l),
        forall|t: int|
            0 <= t < runs.len() ==> (#[trigger] runs[t]).returned(
                s,
                p,
                l,
                thread_coords(l, t as nat),
            ),
    ensures
        ({
            let contexts = grid_contexts(l, base, choices);
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let ns = lengths(runs);
            let traces = isolated_traces(lines, contexts, init, ns);
            &&& 0 < contexts.len() == runs.len()
            &&& f32_binding(s, inp, l.params@, contexts[0], mem)
            &&& isolated_returns(lines, contexts, init, ns)
            &&& defined_folds(lines, contexts, init, ns)
            &&& forall|t: int|
                0 <= t < runs.len() ==> tracking(
                    s,
                    inp,
                    contexts[t],
                    #[trigger] traces[t],
                    runs[t].writes@,
                )
            &&& forall|t: int|
                0 <= t < runs.len() ==> image::represented(
                    s,
                    inp,
                    contexts[t],
                    spec_trace_state_after(lines, contexts[t], init, ns[t]),
                    ideal_after(lines, contexts[t], init, ns[t])->Some_0,
                    (#[trigger] runs[t]).writes@,
                    runs[t].values@,
                )
        }),
{
    hide(f32_binding);
    hide(tracking);
    hide(image::represented);
    hide(ideal_after);
    hide(spec_trace_ends);
    hide(spec_trace_events);
    hide(spec_trace_outcome);
    hide(spec_trace_state_after);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let ns = lengths(runs);
    let contexts = grid_contexts(l, base, choices);
    let traces = isolated_traces(lines, contexts, init, ns);
    lemma_grid_threads(l);
    lemma_grid_context_binding(s, l, inp, base, mem, 0, choices, base.scalar_choices);
    assert forall|t: int| 0 <= t < runs.len() implies {
        let r = #[trigger] runs[t];
        let ctx = contexts[t];
        let end = spec_trace_state_after(lines, ctx, init, ns[t]);
        let v = ideal_after(lines, ctx, init, ns[t]);
        &&& spec_trace_ends(lines, ctx, init, ns[t], StepOutcome::Terminated(end))
        &&& v is Some
        &&& tracking(s, inp, ctx, traces[t], r.writes@)
        &&& image::represented(s, inp, ctx, end, v->Some_0, r.writes@, r.values@)
    } by {
        lemma_grid_context_binding(s, l, inp, base, mem, t as nat, choices, base.scalar_choices);
        assert(runs[t].returned(s, p, l, thread_coords(l, t as nat)));
        assert(f32_binding(s, inp, l.params@, contexts[t], mem));
    }
    assert forall|t: nat| t < contexts.len() implies {
        let ctx = contexts[t as int];
        let n = #[trigger] ns[t as int];
        spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        )
    } by {
        assert(runs[t as int].steps == ns[t as int]);
    }
    assert forall|t: int| 0 <= t < runs.len() implies tracking(
        s,
        inp,
        contexts[t],
        #[trigger] traces[t],
        runs[t].writes@,
    ) by {
        assert(runs[t].steps == ns[t]);
    }
    assert forall|t: int| 0 <= t < contexts.len() implies #[trigger] ideal_after(
        lines,
        contexts[t],
        init,
        ns[t],
    ) is Some by {
        assert(runs[t].steps == ns[t]);
    }
}

// Recover the responsible occurrence for each abstract value. Looking up a
// writer by address alone would lose the correspondence between w and f.
proof fn lemma_origin(
    s: &OpSpec,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    traces: Seq<Seq<MemoryEvent>>,
    runs: Seq<Run>,
    c: Cell,
    x: Float,
) -> (at: (int, int, int))
    requires
        0 < contexts.len() == traces.len() == runs.len(),
        supplied(runs, c, x),
        forall|t: int|
            0 <= t < contexts.len() ==> (#[trigger] contexts[t]).params_u64
                == contexts[0].params_u64,
        forall|t: int|
            0 <= t < runs.len() ==> tracking(
                s,
                inp,
                contexts[t],
                #[trigger] traces[t],
                runs[t].writes@,
            ),
    ensures
        ({
            let (t, k, j) = at;
            &&& 0 <= t < runs.len()
            &&& 0 <= k < runs[t].writes@.len() && k < runs[t].values@.len()
            &&& runs[t].writes@[k] == c && runs[t].values@[k] == x
            &&& f32_store_at(traces[t], j, f32_address(contexts[0], c.buffer, seq![c.index as int]))
        }),
{
    hide(written);
    hide(f32_accesses_allowed);
    let (t, k) = choose|t: int, k: int|
        0 <= t < runs.len() && 0 <= k < runs[t].writes@.len() && k < runs[t].values@.len()
            && #[trigger] runs[t].writes@[k] == c && runs[t].values@[k] == x;
    let a = f32_address(contexts[0], c.buffer, seq![c.index as int]);
    assert(runs[t].writes@.contains(c));
    assert(written(s, inp, contexts[t], traces[t], c));
    lemma_written_store(s, inp, contexts[t], traces[t], c);
    assert(f32_address(contexts[t], c.buffer, seq![c.index as int]) == a);
    let j = choose|j: int| #[trigger] f32_store_at(traces[t], j, a);
    (t, k, j)
}

proof fn lemma_writer(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    runs: Seq<Run>,
    c: Cell,
    x: Float,
) -> (at: (int, int))
    requires
        0 < contexts.len() == runs.len(),
        supplied(runs, c, x),
        forall|t: int|
            0 <= t < contexts.len() ==> (#[trigger] contexts[t]).params_u64
                == contexts[0].params_u64,
        forall|t: int|
            0 <= t < runs.len() ==> tracking(
                s,
                inp,
                contexts[t],
                #[trigger] isolated_traces(lines, contexts, init, lengths(runs))[t],
                runs[t].writes@,
            ),
        forall|t: int|
            0 <= t < runs.len() ==> image::represented(
                s,
                inp,
                contexts[t],
                spec_trace_state_after(lines, contexts[t], init, lengths(runs)[t]),
                ideal_after(lines, contexts[t], init, lengths(runs)[t])->Some_0,
                (#[trigger] runs[t]).writes@,
                runs[t].values@,
            ),
    ensures
        required(s, c),
        writer_models(
            formula::old_at(s, inp),
            lines,
            contexts,
            init,
            lengths(runs),
            at.0,
            at.1,
            f32_address(contexts[0], c.buffer, seq![c.index as int]),
            buffer_dtype_at(s, c.buffer as int),
            x,
        ),
{
    hide(ideal_after);
    hide(ideal_word);
    hide(spec_load_u32_le);
    hide(spec_bytes_initialized);
    hide(written);
    hide(f32_accesses_allowed);
    let ns = lengths(runs);
    let traces = isolated_traces(lines, contexts, init, ns);
    let a = f32_address(contexts[0], c.buffer, seq![c.index as int]);
    let (t, k, j) = lemma_origin(s, inp, contexts, traces, runs, c, x);
    assert(required(s, c));
    assert(writer_models(
        formula::old_at(s, inp),
        lines,
        contexts,
        init,
        ns,
        t,
        j,
        a,
        buffer_dtype_at(s, c.buffer as int),
        x,
    ));
    (t, j)
}

/// Transfer every pair into the physical completion chosen by the return
/// relation; the ideal completion cannot choose a different set of writers.
proof fn lemma_outputs(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
    w: Seq<Cell>,
    f: Seq<Float>,
)
    requires
        spec_valid(s),
        static_f32(s),
        covered(s, w),
        outputs::verified(s, w, f),
        w.len() == f.len(),
        contexts.len() > 0,
        f32_binding(s, inp, l.params@, contexts[0], init.mem),
        ({
            let lines = kernel_lines(p);
            let traces = isolated_traces(lines, contexts, init, ns);
            &&& isolated_returns(lines, contexts, init, ns)
            &&& defined_folds(lines, contexts, init, ns)
            &&& conflict_free(traces)
            &&& tracking(s, inp, contexts[0], grid_events(traces), w)
            &&& grid_completion(init.mem, after, traces)
            &&& forall|i: int|
                0 <= i < w.len() ==> {
                    let c = #[trigger] w[i];
                    let a = f32_address(contexts[0], c.buffer, seq![c.index as int]);
                    &&& required(s, c)
                    &&& exists|t: int, j: int| #[trigger]
                        writer_models(
                            formula::old_at(s, inp),
                            lines,
                            contexts,
                            init,
                            ns,
                            t,
                            j,
                            a,
                            buffer_dtype_at(s, c.buffer as int),
                            f[i],
                        )
                }
        }),
    ensures
        grid_ideal_outputs_match(s, inp, kernel_lines(p), contexts, init, ns, after),
        outputs_numeric_satisfied(
            s,
            inp,
            &grid_f32_observation(
                s,
                inp,
                contexts[0],
                after,
                isolated_traces(kernel_lines(p), contexts, init, ns),
                Storage::F32,
            ),
        ),
{
    hide(spec_valid);
    hide(f32_binding);
    hide(grid_completion);
    hide(ideal_image_matches);
    hide(image::represented);
    hide(outputs_numeric_satisfied);
    let lines = kernel_lines(p);
    let traces = isolated_traces(lines, contexts, init, ns);
    lemma_grid_ideal_exists(lines, contexts, init, ns);
    let (actual, words) = choose|actual: Map<int, int>, words: Map<int, real>|
        grid_ideal_completion(lines, contexts, init, ns, actual, words);
    lemma_grid_completion_unique(init.mem, actual, after, traces);
    lemma_merged_image(s, inp, l.params@, lines, contexts, init, ns, after, words, w, f);
    let state = ThreadState { mem: after, ..init };
    let v = IdealValues { words, ..empty_ideal() };
    outputs::lemma_image(
        s,
        inp,
        l.params@,
        contexts[0],
        init.mem,
        state,
        v,
        grid_events(traces),
        w,
        f,
    );
    lemma_grid_ideal_comparison(s, inp, lines, contexts, init, ns, after, words);
}

proof fn lemma_execution(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    runs: Seq<Run>,
    w: Seq<Cell>,
    f: Seq<Float>,
)
    requires
        spec_valid(s),
        static_f32(s),
        grid_geometry(l),
        f32_binding(s, inp, l.params@, base, mem),
        forall|b: int|
            0 <= b < s.domain.buffers@.len() ==> #[trigger] access_at(s, b) != Some(Access::InOut),
        !has_joint_site(kernel_lines(p)),
        joined(s, p, l, runs, w, f),
        covered(s, w),
        outputs::verified(s, w, f),
    ensures
        grid_execution(s, p, inp, grid_contexts(l, base, choices), mem),
{
    hide(spec_valid);
    hide(f32_binding);
    hide(Run::returned);
    hide(image::represented);
    hide(grid_ideal_outputs_match);
    hide(outputs_numeric_satisfied);
    hide(writer_models);
    hide(isolated_returns);
    hide(grid_completion);
    hide(spec_initial_state_for_program);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let ns = lengths(runs);
    let contexts = grid_contexts(l, base, choices);
    let traces = isolated_traces(lines, contexts, init, ns);
    lemma_grid_initial_state(s, p, l, inp, base, mem);
    lemma_returns(s, p, l, inp, base, mem, choices, runs);
    assert forall|t: int| 0 <= t < contexts.len() implies (#[trigger] contexts[t]).params_u64
        == contexts[0].params_u64 by {};
    assert forall|t: int|
        0 <= t < runs.len() implies #[trigger] runs[t].writes@.no_duplicates() by {
        assert(tracking(s, inp, contexts[t], traces[t], runs[t].writes@));
    }
    assert(locally_unique(runs));
    lemma_grid_tracking(s, inp, l.params@, contexts, mem, traces, runs, w);
    lemma_complete(s, inp, contexts[0], grid_events(traces), w);
    assert forall|i: int| 0 <= i < w.len() implies {
        let c = #[trigger] w[i];
        let a = f32_address(contexts[0], c.buffer, seq![c.index as int]);
        &&& required(s, c)
        &&& exists|t: int, j: int| #[trigger]
            writer_models(
                formula::old_at(s, inp),
                lines,
                contexts,
                init,
                ns,
                t,
                j,
                a,
                buffer_dtype_at(s, c.buffer as int),
                f[i],
            )
    } by {
        let c = w[i];
        let a = f32_address(contexts[0], c.buffer, seq![c.index as int]);
        let (t, j) = lemma_writer(s, inp, lines, contexts, init, runs, c, f[i]);
        assert(writer_models(
            formula::old_at(s, inp),
            lines,
            contexts,
            init,
            ns,
            t,
            j,
            a,
            buffer_dtype_at(s, c.buffer as int),
            f[i],
        ));
    }
    assert forall|t: int| 0 <= t < contexts.len() implies f32_accesses_allowed(
        s,
        inp,
        #[trigger] contexts[t],
        spec_collect_trace_events(lines, contexts[t], init, ns[t]),
    ) by {
        assert(tracking(s, inp, contexts[t], traces[t], runs[t].writes@));
    }
    assert forall|after: Map<int, int>| #[trigger] grid_completion(mem, after, traces) implies {
        &&& grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after)
        &&& outputs_numeric_satisfied(
            s,
            inp,
            &grid_f32_observation(s, inp, contexts[0], after, traces, Storage::F32),
        )
    } by {
        lemma_outputs(s, p, l, inp, contexts, init, ns, after, w, f);
    }
    lemma_grid_return_intro(s, p, l, inp, contexts, mem, ns);
}

pub proof fn lemma_satisfied(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    w: Seq<Cell>,
    f: Seq<Float>,
)
    requires
        spec_valid(s),
        static_f32(s),
        kernel_abi_valid(s, p, l),
        grid_geometry(l),
        kernel_program_valid(p, l),
        grid_register_budget(p, l),
        forall|b: int|
            0 <= b < s.domain.buffers@.len() ==> #[trigger] access_at(s, b) != Some(Access::InOut),
        if needs_cta(kernel_lines(p)) {
            &&& l.block[0] % 32 == 0
            &&& exists|runs: Seq<Run>| #[trigger]
                super::ledger::block::assembled(s, p, l, runs, w, f)
        } else if has_joint_site(kernel_lines(p)) {
            &&& l.block[0] % 32 == 0
            &&& exists|runs: Seq<Run>| #[trigger]
                super::ledger::group::assembled(s, p, l, runs, w, f)
        } else {
            exists|runs: Seq<Run>| #[trigger] joined(s, p, l, runs, w, f)
        },
        covered(s, w),
        outputs::verified(s, w, f),
    ensures
        kernel_satisfies_spec(s, p, l),
{
    hide(spec_valid);
    hide(kernel_program_valid);
    hide(vector_parameters);
    hide(cta::execution);
    hide(cta::configured);
    hide(f32_binding);
    hide(grid_execution);
    hide(joined);
    hide(super::ledger::group::assembled);
    assert forall|inp: InputState| #[trigger] input_valid(s, &inp) implies exists|
        base: ThreadContext,
        mem: Map<int, int>,
    |
        f32_binding(s, &inp, l.params@, base, mem) by {
        super::truth::lemma_realization(s, l, &inp);
        let (base, mem) = choose|base: ThreadContext, mem: Map<int, int>|
            kernel_binding(s, l, &inp, base, mem);
        assert(f32_binding(s, &inp, l.params@, base, mem));
    }
    if needs_cta(kernel_lines(p)) {
        let runs = choose|runs: Seq<Run>| #[trigger]
            super::ledger::block::assembled(s, p, l, runs, w, f);
        assert forall|
            inp: InputState,
            base: ThreadContext,
            mem: Map<int, int>,
            choices: spec_fn(nat, nat) -> int,
            e: cta::Environment,
        | #[trigger]
            f32_binding(s, &inp, l.params@, base, mem) && #[trigger] cta::configured(
                l,
                e,
            ) implies cta::execution(
            s,
            p,
            l,
            &inp,
            #[trigger] grid_contexts(l, base, choices),
            mem,
            e,
        ) by {
            block::lemma_execution(s, p, l, &inp, base, mem, choices, e, runs, w, f);
        }
        return;
    }
    assert forall|
        inp: InputState,
        base: ThreadContext,
        mem: Map<int, int>,
        choices: spec_fn(nat, nat) -> int,
    | #[trigger]
        f32_binding(s, &inp, l.params@, base, mem) implies grid_execution(
        s,
        p,
        &inp,
        #[trigger] grid_contexts(l, base, choices),
        mem,
    ) by {
        if has_joint_site(kernel_lines(p)) {
            let runs = choose|runs: Seq<Run>| #[trigger]
                super::ledger::group::assembled(s, p, l, runs, w, f);
            group::lemma_execution(s, p, l, &inp, base, mem, choices, runs, w, f);
        } else {
            let runs = choose|runs: Seq<Run>| #[trigger] joined(s, p, l, runs, w, f);
            lemma_execution(s, p, l, &inp, base, mem, choices, runs, w, f);
        }
    }
}

} // verus!
