//! Return the scalar grid from the terminal sites on its actual traces.
//! No ideal states, final bytes or arithmetic answers are supplied by the caller.
use super::*;
use crate::satisfaction::grid as reference;

pub mod program;
pub mod run;
use cell::exact;

verus! {

pub open spec fn terminal(d: Grid, t: int, time: i64, w: Sites) -> bool {
    &&& d.ns[t] == w.store + 3
    &&& exact::annotated(d.run(t), w.schedule, time, w.store)
}

proof fn terminal_words(d: Grid, time: i64, groups: int, b: Inputs, g: Graph, sites: Seq<Sites>)
    requires
        interleaved(d, time, groups, b, g, sites),
        forall|t: int| 0 <= t < sites.len() ==> terminal(d, t, time, #[trigger] sites[t]),
    ensures
        forall|t: int|
            0 <= t < sites.len() ==> local(
                d,
                t,
                interleave::row(time, groups, interleave::output(&d.launch, time, t as nat)),
                b,
                g,
                #[trigger] sites[t],
            ),
{
    hide(cell::issued);
    hide(model::ideal_after);
    hide(quantity::agrees);
    hide(exact::annotated);
    hide(interleave::launch);
    hide(interleave::output);
    hide(expr::eval_expr);
    hide(Output::address);
    hide(graph::output);
    assert forall|t: int| 0 <= t < sites.len() implies local(
        d,
        t,
        interleave::row(time, groups, interleave::output(&d.launch, time, t as nat)),
        b,
        g,
        #[trigger] sites[t],
    ) by {
        let w = sites[t];
        let row = interleave::row(time, groups, interleave::output(&d.launch, time, t as nat));
        let e = score::environment(&d.op, &d.input, row);
        exact::lemma_exact(d.run(t), e, row, b, g, 0, w.schedule, w.fold, w.store, w.tail);
    }
}

proof fn binding(d: Grid, time: i64, groups: int, b: Inputs, g: Graph, sites: Seq<Sites>)
    requires
        d.contexts.len() > 0,
        interleaved(d, time, groups, b, g, sites),
    ensures
        ownership::binding(&d.op, &d.input, d.launch.params@, d.contexts[0], d.mem),
{
    hide(ownership::binding);
    hide(graph::bound);
    hide(Tail::fetch);
    hide(Tail::reaches);
    hide(Fold::wired);
    hide(Schedule::wired);
    hide(interleave::launch);
    hide(interleave::output);
    hide(live::trace::path);
    let row = interleave::row(time, groups, interleave::output(&d.launch, time, 0));
    assert(d.issued(0, row, b, g, 0, sites[0]));
    assert(d.run(0).bound(score::environment(&d.op, &d.input, row)));
}

/// The physical sites select actual instructions. The remaining trace obligations
/// concern termination, permissions, coverage and conflicts, not output values.
pub proof fn lemma_execution(
    d: Grid,
    time: i64,
    groups: int,
    b: Inputs,
    g: Graph,
    sites: Seq<Sites>,
)
    requires
        !satisfaction::has_joint_site(satisfaction::kernel_lines(&d.program)),
        d.covered(),
        interference::conflict_free(d.traces()),
        interleaved(d, time, groups, b, g, sites),
        forall|t: int| 0 <= t < sites.len() ==> terminal(d, t, time, #[trigger] sites[t]),
    ensures
        exists|after: Map<int, int>|
            reference::grid_return(&d.op, &d.program, &d.input, d.contexts, d.mem, d.ns, after),
        outputs_defined(&d.op, &d.input),
        reference::grid_execution(&d.op, &d.program, &d.input, d.contexts, d.mem),
{
    hide(interleaved);
    hide(terminal);
    hide(local);
    hide(ownership::binding);
    hide(ownership::accesses_allowed);
    hide(ownership::store_coverage);
    hide(ownership::image::observation);
    hide(interference::conflict_free);
    hide(global_effects::isolated_returns);
    hide(global_effects::grid_completion);
    hide(reference::grid_return);
    hide(union::grid_ideal_outputs_match);
    hide(satisfaction::kernel_lines);
    hide(outputs_defined);
    hide(outputs_numeric_satisfied);
    hide(spec_initial_state_for_program);
    hide(spec_collect_trace_events);
    binding(d, time, groups, b, g, sites);
    terminal_words(d, time, groups, b, g, sites);
    assert forall|after: Map<int, int>| #[trigger]
        global_effects::grid_completion(d.mem, after, d.traces()) implies {
        &&& union::grid_ideal_outputs_match(
            &d.op,
            &d.input,
            satisfaction::kernel_lines(&d.program),
            d.contexts,
            spec_initial_state_for_program(&d.program, d.mem),
            d.ns,
            after,
        )
        &&& outputs_defined(&d.op, &d.input)
        &&& outputs_numeric_satisfied(&d.op, &d.input, &d.image(after))
    } by {
        lemma_image(d, time, groups, b, g, sites, after);
    }
    reference::lemma_grid_return_intro(
        &d.op,
        &d.program,
        &d.launch,
        &d.input,
        d.contexts,
        d.mem,
        d.ns,
    );
    let after = choose|after: Map<int, int>|
        reference::grid_return(&d.op, &d.program, &d.input, d.contexts, d.mem, d.ns, after);
    assert(global_effects::grid_completion(d.mem, after, d.traces())) by {
        reveal(reference::grid_return);
    }
}

} // verus!
