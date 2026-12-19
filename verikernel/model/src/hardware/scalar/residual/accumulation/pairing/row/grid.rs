//! One interleaved launch, observed after all of its isolated returns. A step
//! number is not an event index: compute the latter from the committed prefix.
use super::*;
use crate::geometry::{self, interleave};
use crate::global_effects;
use crate::interference;
use crate::ir::KernelProgram;
use crate::launch::CoreLaunch;
use crate::satisfaction::{self, grid};
use grouped::score::{self, Graph};
use output::graph;
use verimath_model::opspec::{semantics::*, tensor::*, OpSpec};

pub mod coverage;
pub mod ideal;

verus! {

pub ghost struct Grid {
    pub op: OpSpec,
    pub input: InputState,
    pub launch: CoreLaunch,
    pub program: KernelProgram,
    pub contexts: Seq<ThreadContext>,
    pub mem: Map<int, int>,
    pub ns: Seq<nat>,
}

pub ghost struct Sites {
    pub schedule: Schedule,
    pub fold: Fold,
    pub store: nat,
    pub tail: Tail,
}

impl Grid {
    pub open spec fn run(self, t: int) -> Run {
        Run {
            params: self.launch.params@,
            lines: satisfaction::kernel_lines(&self.program),
            init: spec_initial_state_for_program(&self.program, self.mem),
            ctx: self.contexts[t],
        }
    }

    pub open spec fn traces(self) -> Seq<Seq<MemoryEvent>> {
        global_effects::isolated_traces(
            satisfaction::kernel_lines(&self.program),
            self.contexts,
            spec_initial_state_for_program(&self.program, self.mem),
            self.ns,
        )
    }

    pub open spec fn image(self, after: Map<int, int>) -> Execution {
        ownership::image::observation(
            &self.op,
            &self.input,
            self.contexts[0],
            after,
            self.traces(),
            Storage::F32,
        )
    }

    pub open spec fn covered(self) -> bool {
        let lines = satisfaction::kernel_lines(&self.program);
        let init = spec_initial_state_for_program(&self.program, self.mem);
        &&& self.contexts.len() > 0
        &&& global_effects::isolated_returns(lines, self.contexts, init, self.ns)
        &&& forall|t: int|
            0 <= t < self.contexts.len() ==> ownership::accesses_allowed(
                &self.op,
                &self.input,
                #[trigger] self.contexts[t],
                spec_collect_trace_events(lines, self.contexts[t], init, self.ns[t]),
            )
        &&& ownership::store_coverage(
            &self.op,
            &self.input,
            self.contexts[0],
            interference::grid_events(self.traces()),
        )
    }

    pub open spec fn issued(
        self,
        t: int,
        row: grouped::Row,
        b: Inputs,
        g: Graph,
        oi: int,
        w: Sites,
    ) -> bool {
        let e = score::environment(&self.op, &self.input, row);
        &&& 0 <= t < self.contexts.len()
        &&& w.store + 3 <= self.ns[t]
        &&& cell::issued(self.run(t), e, row, b, g, oi, w.schedule, w.fold, w.store, w.tail)
    }
}

proof fn position(r: Run, k: nat, tail: Tail, p: Pair, address: int, n: nat) -> (i: int)
    requires
        tail.committed(r, k, p, address),
        k + 3 <= n,
    ensures
        ({
            let full = spec_collect_trace_events(r.lines, r.ctx, r.init, n);
            &&& 0 <= i < full.len()
            &&& r.event(k + 2) == Some(full[i])
        }),
{
    hide(spec_collect_trace_events_from);
    hide(spec_trace_state_after);
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(Run::event);
    hide(element::load);
    hide(element::bytes);
    let prior = spec_collect_trace_events(r.lines, r.ctx, r.init, k + 2);
    let prefix = spec_collect_trace_events(r.lines, r.ctx, r.init, k + 3);
    let i = prior.len() as int;
    grid::prefix::lemma_collected_prefix(r.lines, r.ctx, r.init, 0, k + 3, n);
    assert(r.event(k + 2) == Some(prefix[i]));
    i
}

/// One row consumes only a local site witness. In particular, neither the
/// selected store's value nor its location in the full event list is a premise.
pub proof fn lemma_cell(
    d: Grid,
    t: int,
    row: grouped::Row,
    b: Inputs,
    g: Graph,
    oi: int,
    w: Sites,
    after: Map<int, int>,
)
    requires
        d.covered(),
        d.issued(t, row, b, g, oi, w),
        global_effects::grid_completion(d.mem, after, d.traces()),
    ensures
        0 <= oi < d.op.math.outputs@.len(),
        ({
            let o = d.op.math.outputs@[oi];
            output_value_ok(
                &d.op,
                &d.input,
                &d.image(after),
                o.target as int,
                seq![row.output],
                &o.body,
            )
        }),
{
    hide(cell::issued);
    hide(Run::bound);
    hide(Run::event);
    hide(Tail::committed);
    hide(ownership::accesses_allowed);
    hide(ownership::store_coverage);
    hide(ownership::permitted_at);
    hide(global_effects::grid_completion);
    hide(global_effects::latest_store);
    hide(ownership::image::observation);
    hide(spec_collect_trace_events);
    hide(spec_trace_state_after);
    hide(output_value_ok);
    hide(satisfaction::kernel_lines);
    hide(crate::dispatch::spec_isolated_returns);
    let e = score::environment(&d.op, &d.input, row);
    let r = d.run(t);
    let k = w.store;
    let traces = d.traces();
    let out = graph::output(e, row, g, oi);
    cell::lemma_cell(r, e, row, b, g, oi, w.schedule, w.fold, k, w.tail);
    let p = at(w.fold.steps(r), row.time as int);
    let i = position(r, k, w.tail, p, out.address(r, e), d.ns[t]);
    assert(interference::occurrence(traces, t, i));
    assert(r.bound(e)) by {
        reveal(cell::issued);
    }
    global_effects::lemma_isolated_permissions(
        &d.op,
        &d.input,
        r.lines,
        d.contexts,
        r.init,
        d.ns,
        t,
    );
    grid::observation::lemma_observation_params(
        &d.op,
        &d.input,
        d.contexts[0],
        r.ctx,
        after,
        traces,
    );
    image::lemma_cell(r, e, out, k, w.tail, p, traces, t, i, after, Storage::F32);
}

/// Each actual thread supplies a witness for its own mathematical row, not
/// an arbitrary output. The inverse launch map handles coverage of the domain.
pub open spec fn interleaved(
    d: Grid,
    time: i64,
    groups: int,
    b: Inputs,
    g: Graph,
    sites: Seq<Sites>,
) -> bool {
    let l = &d.launch;
    &&& interleave::launch(l, time, groups)
    &&& d.contexts.len() == geometry::grid_threads(l) && sites.len() == d.contexts.len()
    &&& d.op.math.outputs@.len() == 1
    &&& ({
        let o = d.op.math.outputs@[0];
        &&& o.target < d.op.domain.buffers@.len()
        &&& buffer_shape(&d.op, &d.input, o.target as int) == seq![4 * time * 128]
    })
    &&& forall|u: int|
        0 <= u < sites.len() ==> {
            let row = interleave::row(time, groups, interleave::output(l, time, u as nat));
            &&& d.contexts[u].coords == geometry::thread_coords(l, u as nat)
            &&& d.contexts[u].target_arch == l.target_arch
            &&& d.issued(u, row, b, g, 0, #[trigger] sites[u])
        }
}

pub proof fn lemma_numeric(
    d: Grid,
    time: i64,
    groups: int,
    b: Inputs,
    g: Graph,
    sites: Seq<Sites>,
    after: Map<int, int>,
)
    requires
        d.covered(),
        interleaved(d, time, groups, b, g, sites),
        global_effects::grid_completion(d.mem, after, d.traces()),
    ensures
        outputs_numeric_satisfied(&d.op, &d.input, &d.image(after)),
{
    hide(Grid::covered);
    hide(Grid::issued);
    hide(Grid::image);
    hide(global_effects::grid_completion);
    hide(output_value_ok);
    hide(interleave::launch);
    hide(interleave::output);
    hide(interleave::ordinal);
    hide(buffer_shape);
    let o = d.op.math.outputs@[0];
    let sh = buffer_shape(&d.op, &d.input, o.target as int);
    assert forall|p: Shape| inside(sh, p) implies output_value_ok(
        &d.op,
        &d.input,
        &d.image(after),
        o.target as int,
        p,
        &o.body,
    ) by {
        let x = p[0];
        assert(p =~= seq![x]);
        assert(0 <= x < 4 * time * 128);
        interleave::lemma_output_thread(&d.launch, time, groups, x);
        let row = interleave::row(time, groups, x);
        let t = interleave::ordinal(row) as int;
        assert(d.issued(t, row, b, g, 0, sites[t]));
        lemma_cell(d, t, row, b, g, 0, sites[t], after);
    }
}

} // verus!
