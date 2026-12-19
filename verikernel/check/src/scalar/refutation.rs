//! Store counterexamples on one legal input, binding and joint choice stream.
//! The thread order identifies witnesses, not an interleaving of their stores.
use super::{coverage, events, replay::Run};
use crate::model_proofs::geometry::core::*;
use crate::model_proofs::interference::*;
use crate::model_proofs::operational::core::*;
use verikernel_model::effects::element::ownership as cells;
use verikernel_model::effects::*;
use verikernel_model::geometry::*;
use verikernel_model::global_effects::*;
use verikernel_model::interference::*;
use verikernel_model::ir::{FlatPtxLine, KernelProgram};
use verikernel_model::launch::CoreLaunch;
use verikernel_model::operational::*;
use verikernel_model::satisfaction::{grid::*, *};
use verimath_check::graph::domain::*;
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;

verus! {

/// Two distinct launched threads return normally and store the same declared cell.
/// Other threads need not have returned when a collision is found.
pub open spec fn duplicate(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, c: Cell, t: nat) -> bool {
    let inp = vector_zero_input(s);
    let coords = seq![c.index as int];
    &&& static_vectors(s)
    &&& grid_geometry(l)
    &&& input_valid(s, &inp)
    &&& f32_cell(s, &inp, c.buffer, coords)
    &&& t < grid_threads(l)
    &&& exists|base: ThreadContext, mem: Map<int, int>|
        {
            let contexts = grid_contexts(l, base, |_: nat, _: nat| 0int);
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            &&& #[trigger] cells::binding(s, &inp, l.params@, base, mem)
            &&& exists|u: nat, m: nat|
                {
                    let end = #[trigger] spec_trace_state_after(lines, contexts[u as int], init, m);
                    let events = spec_collect_trace_events(lines, contexts[u as int], init, m);
                    &&& u < t
                    &&& spec_trace_ends(
                        lines,
                        contexts[u as int],
                        init,
                        m,
                        StepOutcome::Terminated(end),
                    )
                    &&& coverage::written(s, &inp, contexts[u as int], events, c)
                }
            &&& exists|n: nat|
                {
                    let end = #[trigger] spec_trace_state_after(lines, contexts[t as int], init, n);
                    let events = spec_collect_trace_events(lines, contexts[t as int], init, n);
                    &&& spec_trace_ends(
                        lines,
                        contexts[t as int],
                        init,
                        n,
                        StepOutcome::Terminated(end),
                    )
                    &&& coverage::written(s, &inp, contexts[t as int], events, c)
                }
        }
}

/// No store to a required word in the union of all normally returning traces.
pub open spec fn omitted(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, c: Cell) -> bool {
    let inp = vector_zero_input(s);
    let coords = seq![c.index as int];
    &&& static_vectors(s)
    &&& grid_geometry(l)
    &&& input_valid(s, &inp)
    &&& f32_cell(s, &inp, c.buffer, coords)
    &&& !protected_location(s, c.buffer as int, coords)
    &&& exists|base: ThreadContext, mem: Map<int, int>|
        {
            let contexts = grid_contexts(l, base, |_: nat, _: nat| 0int);
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            &&& #[trigger] cells::binding(s, &inp, l.params@, base, mem)
            &&& exists|ns: Seq<nat>|
                {
                    let events = grid_events(isolated_traces(lines, contexts, init, ns));
                    &&& #[trigger] isolated_returns(lines, contexts, init, ns)
                    &&& forall|k: int|
                        0 <= k < events.len() && #[trigger] events[k].is_write ==> events[k].addr
                            != element::at(s, base, c.buffer, coords)
                }
        }
}

// Satisfaction must cover this very binding and stream, not a newly chosen layout.
proof fn lemma_covered_return(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
) -> (ns: Seq<nat>)
    requires
        kernel_satisfies_spec(s, p, l),
        !has_joint_site(kernel_lines(p)),
        cells::binding(s, inp, l.params@, base, mem),
    ensures
        ({
            let contexts = grid_contexts(l, base, choices);
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            &&& isolated_returns(lines, contexts, init, ns)
            &&& cells::store_coverage(
                s,
                inp,
                contexts[0],
                grid_events(isolated_traces(lines, contexts, init, ns)),
            )
        }),
{
    hide(cells::binding);
    hide(isolated_returns);
    hide(cells::store_coverage);
    let contexts = grid_contexts(l, base, choices);
    assert(grid_execution(s, p, inp, contexts, mem));
    let (ns, after) = choose|ns: Seq<nat>, after: Map<int, int>|
        grid_return(s, p, inp, contexts, mem, ns, after);
    ns
}

// A different vector of return lengths cannot change a witnessed trace.
proof fn lemma_same_return(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    t: nat,
    n: nat,
)
    requires
        isolated_returns(lines, contexts, init, ns),
        t < contexts.len(),
        ({
            let ctx = contexts[t as int];
            spec_trace_ends(
                lines,
                ctx,
                init,
                n,
                StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
            )
        }),
    ensures
        ns[t as int] == n,
{
    hide(spec_trace_ends);
    let ctx = contexts[t as int];
    let m = ns[t as int];
    lemma_trace_ends_events_adequate_unique(
        lines,
        ctx,
        init,
        m,
        StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, m)),
    );
    lemma_trace_ends_events_adequate_unique(
        lines,
        ctx,
        init,
        n,
        StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
    );
    lemma_trace_events_unique(
        lines,
        ctx,
        init,
        m,
        n,
        spec_collect_trace_events(lines, ctx, init, m),
        spec_collect_trace_events(lines, ctx, init, n),
    );
}

proof fn lemma_thread_return(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    inp: &InputState,
    base: ThreadContext,
    mem: Map<int, int>,
    choices: spec_fn(nat, nat) -> int,
    t: nat,
    r: &Run,
)
    requires
        cells::binding(s, inp, l.params@, base, mem),
        t < grid_threads(l),
        r.returned(s, p, l, thread_coords(l, t)),
    ensures
        ({
            let ctx = grid_contexts(l, base, choices)[t as int];
            let lines = kernel_lines(p);
            let init = spec_initial_state_for_program(p, mem);
            let n = r.steps as nat;
            &&& ctx.params_u64 == base.params_u64 && ctx.params_u32 == base.params_u32
            &&& spec_trace_ends(
                lines,
                ctx,
                init,
                n,
                StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
            )
            &&& coverage::tracking(
                s,
                inp,
                ctx,
                spec_collect_trace_events(lines, ctx, init, n),
                r.writes@,
            )
        }),
{
    hide(cells::binding);
    hide(coverage::tracking);
    hide(spec_trace_ends);
    lemma_grid_context_binding(s, l, inp, base, mem, t, choices, |_: nat| 0int);
}

pub proof fn lemma_duplicate(
    s: &OpSpec,
    p: &KernelProgram,
    l: &CoreLaunch,
    c: Cell,
    t: nat,
    u: nat,
    earlier: &Run,
    later: &Run,
)
    requires
        spec_valid(s),
        static_vectors(s),
        unshared_abi_valid(s, l),
        grid_geometry(l),
        kernel_program_valid(p, l),
        !has_joint_site(kernel_lines(p)),
        grid_register_budget(p, l),
        exists|base: ThreadContext, mem: Map<int, int>|
            cells::binding(s, &vector_zero_input(s), l.params@, base, mem),
        u < t < grid_threads(l),
        earlier.returned(s, p, l, thread_coords(l, u)),
        later.returned(s, p, l, thread_coords(l, t)),
        earlier.writes@.contains(c),
        later.writes@.contains(c),
    ensures
        duplicate(s, p, l, c, t),
        !kernel_satisfies_spec(s, p, l),
{
    hide(cells::binding);
    hide(kernel_satisfies_spec);
    hide(Run::returned);
    hide(spec_trace_ends);
    hide(cells::store_coverage);
    lemma_vector_nonempty(s);
    let inp = vector_zero_input(s);
    let (base, mem) = choose|base: ThreadContext, mem: Map<int, int>|
        cells::binding(s, &inp, l.params@, base, mem);
    let choices = |_: nat, _: nat| 0int;
    let contexts = grid_contexts(l, base, choices);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let m = earlier.steps as nat;
    let n = later.steps as nat;
    let a = contexts[u as int];
    let b = contexts[t as int];
    let left = spec_collect_trace_events(lines, a, init, m);
    let right = spec_collect_trace_events(lines, b, init, n);
    lemma_thread_return(s, p, l, &inp, base, mem, choices, u, earlier);
    lemma_thread_return(s, p, l, &inp, base, mem, choices, t, later);
    let i = events::lemma_written_store(s, &inp, a, left, c);
    let j = events::lemma_written_store(s, &inp, b, right, c);
    assert(duplicate(s, p, l, c, t));
    if kernel_satisfies_spec(s, p, l) {
        let ns = lemma_covered_return(s, p, l, &inp, base, mem, choices);
        lemma_same_return(lines, contexts, init, ns, u, m);
        lemma_same_return(lines, contexts, init, ns, t, n);
        let traces = isolated_traces(lines, contexts, init, ns);
        crate::model_proofs::effects_ownership::image::lemma_store_unique(
            s,
            &inp,
            contexts[0],
            traces,
            u as int,
            i,
            t as int,
            j,
        );
    }
}

pub proof fn lemma_omitted(s: &OpSpec, p: &KernelProgram, l: &CoreLaunch, c: Cell, runs: Seq<Run>)
    requires
        spec_valid(s),
        static_vectors(s),
        unshared_abi_valid(s, l),
        grid_geometry(l),
        kernel_program_valid(p, l),
        !has_joint_site(kernel_lines(p)),
        grid_register_budget(p, l),
        exists|base: ThreadContext, mem: Map<int, int>|
            cells::binding(s, &vector_zero_input(s), l.params@, base, mem),
        coverage::required(s, c),
        runs.len() == grid_threads(l),
        forall|t: int|
            0 <= t < runs.len() ==> {
                &&& (#[trigger] runs[t]).returned(s, p, l, thread_coords(l, t as nat))
                &&& !runs[t].writes@.contains(c)
            },
    ensures
        omitted(s, p, l, c),
        !kernel_satisfies_spec(s, p, l),
{
    hide(cells::binding);
    hide(kernel_satisfies_spec);
    hide(Run::returned);
    hide(spec_trace_ends);
    lemma_vector_nonempty(s);
    lemma_grid_threads(l);
    let inp = vector_zero_input(s);
    lemma_vector_index(s, &inp, c.buffer as int, c.index as int);
    assert(f32_cell(s, &inp, c.buffer, seq![c.index as int]));
    let (base, mem) = choose|base: ThreadContext, mem: Map<int, int>|
        cells::binding(s, &inp, l.params@, base, mem);
    let choices = |_: nat, _: nat| 0int;
    let contexts = grid_contexts(l, base, choices);
    let lines = kernel_lines(p);
    let init = spec_initial_state_for_program(p, mem);
    let ns = Seq::new(runs.len(), |t: int| runs[t].steps as nat);
    let traces = isolated_traces(lines, contexts, init, ns);
    let events = grid_events(traces);
    assert forall|t: nat| t < contexts.len() implies {
        let ctx = contexts[t as int];
        let n = #[trigger] ns[t as int];
        &&& spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        )
        &&& coverage::tracking(s, &inp, ctx, traces[t as int], runs[t as int].writes@)
        &&& !coverage::written(s, &inp, ctx, traces[t as int], c)
    } by {
        lemma_thread_return(s, p, l, &inp, base, mem, choices, t, &runs[t as int]);
    }
    assert(isolated_returns(lines, contexts, init, ns));
    let addr = element::at(s, base, c.buffer, seq![c.index as int]);
    assert forall|k: int|
        0 <= k < events.len() && #[trigger] events[k].is_write implies events[k].addr != addr by {
        lemma_grid_origin(traces, k);
        let (t, i) = grid_origin(traces, k);
        assert(ns[t] == runs[t].steps as nat);
        assert(!coverage::written(s, &inp, contexts[t], traces[t], c));
        assert(traces[t][i].is_write);
        if events[k].addr == addr {
            lemma_grid_context_binding(s, l, &inp, base, mem, t as nat, choices, |_: nat| 0int);
            coverage::lemma_store_owner(s, &inp, l.params@, contexts[t], mem, traces[t], i, c);
        }
    }
    assert(omitted(s, p, l, c));
    if kernel_satisfies_spec(s, p, l) {
        let other = lemma_covered_return(s, p, l, &inp, base, mem, choices);
        assert forall|t: int| 0 <= t < ns.len() implies #[trigger] other[t] == ns[t] by {
            lemma_same_return(lines, contexts, init, other, t as nat, ns[t]);
        }
        assert(other =~= ns);
        assert(cells::store_coverage(s, &inp, contexts[0], events));
        assert(coverage::written(s, &inp, contexts[0], events, c));
    }
}

} // verus!
