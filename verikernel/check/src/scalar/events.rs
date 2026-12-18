//! Compose local store ledgers over actual event occurrences. Flattening counts
//! stores; it does not impose a schedule on the threads.
use super::{coverage::*, replay::Run};
use verikernel_model::effects::element::{self, ownership as cells};
use verikernel_model::interference::*;
use verikernel_model::launch::CoreParamDecl;
use verikernel_model::operational::*;
use verimath_check::graph::domain::*;
use verimath_check::numerics::affine::Cell;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{Access, OpSpec};
use vstd::prelude::*;

verus! {

/// Recover a dynamic occurrence and its membership in the physical count
/// without assuming permission or complete coverage.
pub proof fn lemma_written_store(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    c: Cell,
)
    requires
        written(s, inp, ctx, events, c),
    ensures
        exists|j: int|
            0 <= j < events.len() && #[trigger] events[j].is_write && cells::event_at(
                s,
                inp,
                ctx,
                events[j],
                c.buffer,
                seq![c.index as int],
            ),
        exists|j: int| #[trigger]
            cells::write_indices(s, inp, ctx, events, c.buffer, seq![c.index as int]).contains(j),
{
    hide(cells::event_at);
    let p = seq![c.index as int];
    cells::lemma_write_index(s, inp, ctx, events, c.buffer, p);
    let store = |ev: MemoryEvent| ev.is_write && cells::event_at(s, inp, ctx, ev, c.buffer, p);
    let j = choose|j: int| 0 <= j < events.len() && store(#[trigger] events[j]);
    assert(cells::write_indices(s, inp, ctx, events, c.buffer, p).contains(j));
}

// Coordinates and scalar choices may differ. Only the parameter bases enter
// the interpretation of an already collected event.
proof fn lemma_tracking_context(
    s: &OpSpec,
    inp: &InputState,
    local: ThreadContext,
    base: ThreadContext,
    events: Seq<MemoryEvent>,
    writes: Seq<Cell>,
)
    requires
        local.params_u64 == base.params_u64,
        tracking(s, inp, local, events, writes),
    ensures
        tracking(s, inp, base, events, writes),
{
    assert forall|i: int| 0 <= i < events.len() implies exists|b: u32, p: Shape|
        cells::permitted_at(s, inp, base, #[trigger] events[i], b, p) by {
        let (b, p) = choose|b: u32, p: Shape| cells::permitted_at(s, inp, local, events[i], b, p);
        assert(cells::permitted_at(s, inp, base, events[i], b, p));
    }
    assert forall|c: Cell| #[trigger] writes.contains(c) <==> written(s, inp, base, events, c) by {
        let p = seq![c.index as int];
        assert(element::at(s, local, c.buffer, p) == element::at(s, base, c.buffer, p));
    }
}

/// In a common layout, disjoint ledgers suffice for store uniqueness even
/// for InOut buffers. No output coverage or read/write exclusion is needed.
proof fn lemma_grid_writes(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    traces: Seq<Seq<MemoryEvent>>,
    runs: Seq<Run>,
    w: Seq<Cell>,
)
    requires
        static_vectors(s),
        exists|params: Seq<CoreParamDecl>, mem: Map<int, int>|
            cells::binding(s, inp, params, ctx, mem),
        traces.len() == runs.len(),
        forall|t: int|
            0 <= t < runs.len() ==> tracking(s, inp, ctx, #[trigger] traces[t], runs[t].writes@),
        w.no_duplicates(),
        forall|t: int, u: int, c: Cell|
            0 <= t < u < runs.len() && (#[trigger] runs[t].writes@.contains(c)) ==> !(
            #[trigger] runs[u].writes@.contains(c)),
        forall|c: Cell| #[trigger]
            w.contains(c) <==> exists|t: int|
                0 <= t < runs.len() && #[trigger] runs[t].writes@.contains(c),
    ensures
        tracking(s, inp, ctx, grid_events(traces), w),
{
    hide(element::at);
    hide(cells::binding);
    let (params, mem) = choose|params: Seq<CoreParamDecl>, mem: Map<int, int>|
        cells::binding(s, inp, params, ctx, mem);
    let events = grid_events(traces);
    let allowed = |ev: MemoryEvent|
        exists|b: u32, p: Shape| cells::permitted_at(s, inp, ctx, ev, b, p);
    assert forall|k: int| 0 <= k < events.len() implies allowed(#[trigger] events[k]) by {
        lemma_grid_origin(traces, k);
        let (t, i) = grid_origin(traces, k);
        assert(allowed(traces[t][i]));
    }
    assert forall|c: Cell| #[trigger] w.contains(c) <==> written(s, inp, ctx, events, c) by {
        let store = |ev: MemoryEvent|
            ev.is_write && cells::event_at(s, inp, ctx, ev, c.buffer, seq![c.index as int]);
        if w.contains(c) {
            let t = choose|t: int| 0 <= t < runs.len() && #[trigger] runs[t].writes@.contains(c);
            assert(written(s, inp, ctx, traces[t], c));
            lemma_written_store(s, inp, ctx, traces[t], c);
            let i = choose|i: int| 0 <= i < traces[t].len() && store(#[trigger] traces[t][i]);
            lemma_grid_index(traces, t, i);
            assert(events[grid_index(traces, t, i)].is_write);
        } else if written(s, inp, ctx, events, c) {
            lemma_written_store(s, inp, ctx, events, c);
            let k = choose|k: int| 0 <= k < events.len() && store(#[trigger] events[k]);
            lemma_grid_origin(traces, k);
            let (t, i) = grid_origin(traces, k);
            assert(traces[t][i].is_write);
            assert(written(s, inp, ctx, traces[t], c));
            assert(runs[t].writes@.contains(c));
        }
    }
    assert forall|k: int, l: int|
        0 <= k < l < events.len() && #[trigger] events[k].is_write
            && #[trigger] events[l].is_write implies events[k].addr != events[l].addr by {
        lemma_grid_origin(traces, k);
        lemma_grid_origin(traces, l);
        let (t, i) = grid_origin(traces, k);
        let (u, j) = grid_origin(traces, l);
        assert(traces[t][i].is_write && traces[u][j].is_write);
        if t == u {
            assert(i < j);
        } else if events[k].addr == events[l].addr {
            let (b, p) = choose|b: u32, p: Shape| cells::permitted_at(s, inp, ctx, events[k], b, p);
            lemma_vector_shape(s, inp, b as int);
            assert(0 <= p[0] < vector_len(s, b as int));
            let c = Cell { buffer: b, index: p[0] as u32 };
            assert(p =~= seq![c.index as int]);
            assert(written(s, inp, ctx, traces[t], c));
            lemma_store_owner(s, inp, params, ctx, mem, traces[u], j, c);
            assert(runs[t].writes@.contains(c) && runs[u].writes@.contains(c));
        }
    }
}

/// Excluding InOut is needed only to rule out cross-thread read/write overlap.
pub proof fn lemma_grid_tracking(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    contexts: Seq<ThreadContext>,
    initial: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    runs: Seq<Run>,
    w: Seq<Cell>,
)
    requires
        static_vectors(s),
        0 < contexts.len() == traces.len() == runs.len(),
        cells::binding(s, inp, params, contexts[0], initial),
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
        w.no_duplicates(),
        forall|t: int, u: int, c: Cell|
            0 <= t < u < runs.len() && (#[trigger] runs[t].writes@.contains(c)) ==> !(
            #[trigger] runs[u].writes@.contains(c)),
        forall|c: Cell| #[trigger]
            w.contains(c) <==> exists|t: int|
                0 <= t < runs.len() && #[trigger] runs[t].writes@.contains(c),
        forall|b: int|
            0 <= b < s.domain.buffers@.len() ==> #[trigger] access_at(s, b) != Some(Access::InOut),
    ensures
        conflict_free(traces),
        tracking(s, inp, contexts[0], grid_events(traces), w),
{
    hide(cells::binding);
    hide(element::at);
    hide(written);
    let ctx = contexts[0];
    assert forall|t: int| 0 <= t < runs.len() implies tracking(
        s,
        inp,
        ctx,
        #[trigger] traces[t],
        runs[t].writes@,
    ) by {
        lemma_tracking_context(s, inp, contexts[t], ctx, traces[t], runs[t].writes@);
    }
    lemma_grid_writes(s, inp, ctx, traces, runs, w);
    assert forall|t: int, i: int, u: int, j: int|
        occurrence(traces, t, i) && occurrence(traces, u, j) && t != u implies !conflicts(
        #[trigger] traces[t][i],
        #[trigger] traces[u][j],
    ) by {
        let e = traces[t][i];
        let f = traces[u][j];
        if conflicts(e, f) {
            let (b, p) = choose|b: u32, p: Shape| cells::permitted_at(s, inp, ctx, e, b, p);
            let (c, q) = choose|c: u32, q: Shape| cells::permitted_at(s, inp, ctx, f, c, q);
            let a = if e.addr < f.addr {
                f.addr
            } else {
                e.addr
            };
            cells::lemma_unique_owner(s, inp, params, ctx, initial, b, p, c, q, a);
            assert(b == c && p == q);
            assert(access_at(s, b as int) != Some(Access::InOut));
            assert(e.is_write && f.is_write);
            lemma_grid_index(traces, t, i);
            lemma_grid_index(traces, u, j);
            let events = grid_events(traces);
            let k = grid_index(traces, t, i);
            let l = grid_index(traces, u, j);
            assert(events[k].is_write && events[l].is_write);
            assert(k == l);
        }
    }
}

} // verus!
