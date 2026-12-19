//! Count terminal stores in the flattened isolated traces, independently of
//! their payloads, any read permissions and the order of grid completion.
use super::*;
use crate::effects;

verus! {

pub open spec fn terminal(d: Grid, time: i64, t: int) -> bool {
    let evs = d.traces()[t];
    &&& evs.len() > 0
    &&& evs.last().is_write
    &&& ownership::permitted_at(
        &d.op,
        &d.input,
        d.contexts[0],
        evs.last(),
        d.op.math.outputs@[0].target,
        seq![interleave::output(&d.launch, time, t as nat)],
    )
    &&& forall|i: int| 0 <= i < evs.len() - 1 ==> !#[trigger] evs[i].is_write
}

// The reverse direction of math well-formedness accounts for every
// writable buffer, not just cells already known to be output sites.
proof fn required_output(s: &OpSpec, inp: &InputState, bid: u32, p: Shape)
    requires
        math_well_formed(s),
        s.math.outputs@.len() == 1,
        effects::f32_cell(s, inp, bid, p),
        !protected_location(s, bid as int, p),
    ensures
        bid == s.math.outputs@[0].target,
{
    hide(output_def_well_formed);
    assert(inside(shape(s.domain.buffers@[bid as int].shape@, inp.dims), p));
    let oi = choose|oi: int|
        0 <= oi < s.math.outputs@.len() && #[trigger] s.math.outputs@[oi].target == bid;
    assert(oi == 0);
}

// A common first byte identifies the typed cell. The left inverse of the
// row map then identifies the physical thread without an address formula.
proof fn same_thread(d: Grid, time: i64, groups: int, t: int, u: int)
    requires
        interleave::launch(&d.launch, time, groups),
        d.contexts.len() == geometry::grid_threads(&d.launch),
        d.traces().len() == d.contexts.len(),
        d.op.math.outputs@.len() == 1,
        0 <= t < d.contexts.len(),
        0 <= u < d.contexts.len(),
        ownership::binding(&d.op, &d.input, d.launch.params@, d.contexts[0], d.mem),
        terminal(d, time, t),
        terminal(d, time, u),
        d.traces()[t].last().addr == d.traces()[u].last().addr,
    ensures
        t == u,
{
    hide(Grid::traces);
    hide(ownership::binding);
    hide(effects::f32_cell);
    hide(element::at);
    hide(protected_location);
    hide(interleave::launch);
    hide(interleave::output);
    hide(interleave::ordinal);
    let target = d.op.math.outputs@[0].target;
    let x = interleave::output(&d.launch, time, t as nat);
    let y = interleave::output(&d.launch, time, u as nat);
    let ctx = d.contexts[0];
    ownership::lemma_cell_bounds(&d.op, &d.input, d.launch.params@, ctx, d.mem, target, seq![x]);
    ownership::lemma_unique_owner(
        &d.op,
        &d.input,
        d.launch.params@,
        ctx,
        d.mem,
        target,
        seq![x],
        target,
        seq![y],
        d.traces()[t].last().addr,
    );
    assert(seq![x][0] == x);
    assert(seq![y][0] == y);
    interleave::lemma_thread_row(&d.launch, time, groups, t as nat);
    interleave::lemma_thread_row(&d.launch, time, groups, u as nat);
}

pub proof fn lemma_coverage(d: Grid, time: i64, groups: int, b: Inputs, g: Graph, sites: Seq<Sites>)
    requires
        interleaved(d, time, groups, b, g, sites),
        d.contexts.len() > 0,
        math_well_formed(&d.op),
        ownership::binding(&d.op, &d.input, d.launch.params@, d.contexts[0], d.mem),
        d.traces().len() == d.contexts.len(),
        forall|t: int| 0 <= t < d.contexts.len() ==> #[trigger] terminal(d, time, t),
    ensures
        ownership::store_coverage(
            &d.op,
            &d.input,
            d.contexts[0],
            interference::grid_events(d.traces()),
        ),
{
    hide(Grid::traces);
    hide(Grid::issued);
    hide(math_well_formed);
    hide(buffer_shape);
    hide(protected_location);
    hide(ownership::binding);
    hide(ownership::event_at);
    hide(interleave::launch);
    hide(interleave::output);
    hide(interleave::ordinal);
    hide(interference::grid_events);
    hide(interference::grid_index);
    hide(interference::grid_origin);
    let traces = d.traces();
    let events = interference::grid_events(traces);
    assert forall|bid: u32, p: Shape| #[trigger]
        effects::f32_cell(&d.op, &d.input, bid, p) && !protected_location(
            &d.op,
            bid as int,
            p,
        ) implies exists|k: int|
        0 <= k < events.len() && #[trigger] events[k].is_write && ownership::event_at(
            &d.op,
            &d.input,
            d.contexts[0],
            events[k],
            bid,
            p,
        ) by {
        required_output(&d.op, &d.input, bid, p);
        let x = p[0];
        assert(p =~= seq![x]);
        assert(0 <= x < 4 * time * 128);
        interleave::lemma_output_thread(&d.launch, time, groups, x);
        let t = interleave::ordinal(interleave::row(time, groups, x)) as int;
        assert(terminal(d, time, t));
        let i = traces[t].len() - 1;
        interference::lemma_grid_index(traces, t, i);
        let k = interference::grid_index(traces, t, i);
        assert(events[k].is_write);
        assert(ownership::event_at(&d.op, &d.input, d.contexts[0], events[k], bid, p));
    }
    assert forall|k: int, l: int|
        0 <= k < l < events.len() && #[trigger] events[k].is_write
            && #[trigger] events[l].is_write implies events[k].addr != events[l].addr by {
        if events[k].addr == events[l].addr {
            interference::lemma_grid_origin(traces, k);
            interference::lemma_grid_origin(traces, l);
            let (t, i) = interference::grid_origin(traces, k);
            let (u, j) = interference::grid_origin(traces, l);
            assert(terminal(d, time, t));
            assert(terminal(d, time, u));
            assert(i == traces[t].len() - 1);
            assert(j == traces[u].len() - 1);
            same_thread(d, time, groups, t, u);
            assert(k == l);
        }
    }
}

} // verus!
