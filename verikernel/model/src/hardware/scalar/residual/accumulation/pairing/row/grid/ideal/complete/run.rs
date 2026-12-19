//! Close the mixed-width grid from fetched operands, the normalized store
//! and a real Ret. Neither returned traces nor a memory ownership proof are inputs.
use super::*;
use crate::counted_loop;
use crate::ir::FlatPtxLine;
use cell::events;
use ownership::separation;

verus! {

/// Source coverage and the terminal opcode, not a successful execution or an event list.
pub open spec fn scheduled(d: Grid, t: int, time: i64, w: Sites) -> bool {
    let r = d.run(t);
    let end = r.before(w.store + 3);
    &&& terminal(d, t, time, w)
    &&& events::accounted(r, w.schedule, w.fold, w.store, time)
    &&& end.pc < r.lines.len() && r.lines[end.pc as int] == FlatPtxLine::Ret
}

proof fn finish(r: Run, n: nat)
    requires
        live::trace::path(r, n),
        r.before(n).pc < r.lines.len(),
        r.lines[r.before(n).pc as int] == FlatPtxLine::Ret,
    ensures
        spec_trace_ends(r.lines, r.ctx, r.init, n, StepOutcome::Terminated(r.before(n))),
{
    hide(spec_exec_inst);
    hide(spec_trace_state_after);
    let end = r.before(n);
    let done = StepOutcome::Terminated(end);
    assert(spec_step(r.lines, r.ctx, end) == done);
    assert(spec_trace_ends(r.lines, r.ctx, end, 0, done));
    counted_loop::lemma_prefix_trace(r.lines, r.ctx, r.init, n, end, n, done);
}

proof fn thread(d: Grid, time: i64, groups: int, b: Inputs, g: Graph, sites: Seq<Sites>, t: int)
    requires
        interleaved(d, time, groups, b, g, sites),
        0 <= t < sites.len(),
        d.contexts[t].params_u64 == d.contexts[0].params_u64,
        scheduled(d, t, time, sites[t]),
    ensures
        ({
            let r = d.run(t);
            let n = d.ns[t];
            &&& spec_trace_ends(r.lines, r.ctx, r.init, n, StepOutcome::Terminated(r.before(n)))
            &&& ownership::accesses_allowed(&d.op, &d.input, r.ctx, d.traces()[t])
            &&& ownership::accesses_allowed(&d.op, &d.input, d.contexts[0], d.traces()[t])
            &&& coverage::terminal(d, time, t)
        }),
{
    hide(ownership::accesses_allowed);
    hide(ownership::event_at);
    hide(interleave::launch);
    hide(interleave::output);
    hide(cell::issued);
    hide(events::accounted);
    hide(live::trace::path);
    hide(spec_collect_trace_events);
    hide(spec_trace_state_after);
    hide(spec_trace_ends);
    hide(Output::address);
    hide(satisfaction::kernel_lines);
    hide(spec_initial_state_for_program);
    let w = sites[t];
    let r = d.run(t);
    let k = w.store;
    let row = interleave::row(time, groups, interleave::output(&d.launch, time, t as nat));
    let e = score::environment(&d.op, &d.input, row);
    assert(d.issued(t, row, b, g, 0, w));
    cell::lemma_cell(r, e, row, b, g, 0, w.schedule, w.fold, k, w.tail);
    finish(r, k + 3);
    events::lemma_events(r, e, row, b, g, 0, w.schedule, w.fold, k, w.tail);
    let evs = d.traces()[t];
    assert(evs == spec_collect_trace_events(r.lines, r.ctx, r.init, k + 3));
    assert(evs =~= evs.take(evs.len() as int));
    reference::prefix::lemma_permitted_prefix(&d.op, &d.input, d.contexts[0], r.ctx, evs, evs);
    assert(ownership::permitted_at(
        &d.op,
        &d.input,
        d.contexts[0],
        evs.last(),
        d.op.math.outputs@[0].target,
        e.coords,
    )) by {
        reveal(ownership::event_at);
    }
}

/// All threads share pointer bindings, not scalar choices. Each issued site
/// belongs to the corresponding execution on that thread's own choice stream.
pub proof fn lemma_run(
    d: Grid,
    base: ThreadContext,
    choices: spec_fn(nat, nat) -> int,
    time: i64,
    groups: int,
    b: Inputs,
    g: Graph,
    sites: Seq<Sites>,
)
    requires
        math_well_formed(&d.op),
        !satisfaction::has_joint_site(satisfaction::kernel_lines(&d.program)),
        separation::disjoint(&d.op, &d.input),
        d.contexts == geometry::grid_contexts(&d.launch, base, choices),
        d.ns.len() == sites.len(),
        interleaved(d, time, groups, b, g, sites),
        forall|t: int| 0 <= t < sites.len() ==> scheduled(d, t, time, #[trigger] sites[t]),
    ensures
        d.covered(),
        interference::conflict_free(d.traces()),
        outputs_defined(&d.op, &d.input),
        reference::grid_execution(&d.op, &d.program, &d.input, d.contexts, d.mem),
{
    hide(ownership::accesses_allowed);
    hide(ownership::store_coverage);
    hide(ownership::binding);
    hide(math_well_formed);
    hide(separation::disjoint);
    hide(interference::conflict_free);
    hide(coverage::terminal);
    hide(cell::issued);
    hide(terminal);
    hide(events::accounted);
    hide(satisfaction::kernel_lines);
    hide(spec_initial_state_for_program);
    hide(spec_trace_ends);
    hide(spec_collect_trace_events);
    hide(spec_trace_state_after);
    hide(reference::grid_return);
    hide(outputs_defined);
    hide(reference::grid_execution);
    geometry::lemma_grid_threads(&d.launch);
    binding(d, time, groups, b, g, sites);
    let lines = satisfaction::kernel_lines(&d.program);
    let init = spec_initial_state_for_program(&d.program, d.mem);
    let traces = d.traces();
    assert forall|t: int|
        #![trigger d.contexts[t]]
        #![trigger coverage::terminal(d, time, t)]
        #![trigger traces[t]]
        0 <= t < d.contexts.len() implies {
        let ctx = d.contexts[t];
        &&& spec_trace_ends(
            lines,
            ctx,
            init,
            d.ns[t],
            StepOutcome::Terminated(d.run(t).before(d.ns[t])),
        )
        &&& ownership::accesses_allowed(&d.op, &d.input, ctx, traces[t])
        &&& ownership::accesses_allowed(&d.op, &d.input, d.contexts[0], traces[t])
        &&& coverage::terminal(d, time, t)
    } by {
        thread(d, time, groups, b, g, sites, t);
    }
    assert(global_effects::isolated_returns(lines, d.contexts, init, d.ns));
    coverage::lemma_coverage(d, time, groups, b, g, sites);
    separation::lemma_conflict_free(
        &d.op,
        &d.input,
        d.launch.params@,
        d.contexts[0],
        d.mem,
        traces,
    );
    lemma_execution(d, time, groups, b, g, sites);
}

} // verus!
