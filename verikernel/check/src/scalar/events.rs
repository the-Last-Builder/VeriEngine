//! Compose local store ledgers over actual event occurrences. Flattening counts
//! stores; it does not impose a schedule on the threads.
use super::{coverage::*, replay::Run};
use verikernel_model::effects::{store::*, *};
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

/// Permission supplies the transfer width missing from the ledger witness.
pub proof fn lemma_written_store(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    events: Seq<MemoryEvent>,
    c: Cell,
)
    requires
        written(s, inp, ctx, events, c),
        f32_accesses_allowed(s, inp, ctx, events),
    ensures
        exists|j: int| #[trigger]
            f32_store_at(events, j, f32_address(ctx, c.buffer, seq![c.index as int])),
{
    let addr = f32_address(ctx, c.buffer, seq![c.index as int]);
    let j = choose|j: int|
        0 <= j < events.len() && #[trigger] events[j].is_write && events[j].addr == addr;
    let (b, p) = choose|b: u32, p: Shape| f32_permitted_at(s, inp, ctx, events[j], b, p);
    assert(f32_store_at(events, j, addr));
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
        f32_permitted_at(s, inp, base, #[trigger] events[i], b, p) by {
        let (b, p) = choose|b: u32, p: Shape| f32_permitted_at(s, inp, local, events[i], b, p);
        assert(f32_permitted_at(s, inp, base, events[i], b, p));
    }
    assert forall|c: Cell| #[trigger] writes.contains(c) <==> written(s, inp, base, events, c) by {
        let p = seq![c.index as int];
        assert(f32_address(local, c.buffer, p) == f32_address(base, c.buffer, p));
    }
}

/// Disjoint ledgers suffice for store uniqueness even for InOut buffers.
/// Neither complete output coverage nor a binding is needed here.
proof fn lemma_grid_writes(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    traces: Seq<Seq<MemoryEvent>>,
    runs: Seq<Run>,
    w: Seq<Cell>,
)
    requires
        static_f32(s),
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
    hide(f32_address);
    lemma_grid_accesses_allowed(s, inp, ctx, traces);
    let events = grid_events(traces);
    assert(f32_accesses_allowed(s, inp, ctx, events));
    assert forall|c: Cell| #[trigger] w.contains(c) <==> written(s, inp, ctx, events, c) by {
        let addr = f32_address(ctx, c.buffer, seq![c.index as int]);
        if w.contains(c) {
            let t = choose|t: int| 0 <= t < runs.len() && #[trigger] runs[t].writes@.contains(c);
            assert(written(s, inp, ctx, traces[t], c));
            lemma_written_store(s, inp, ctx, traces[t], c);
            let i = choose|i: int| f32_store_at(traces[t], i, addr);
            lemma_grid_index(traces, t, i);
            assert(events[grid_index(traces, t, i)].is_write);
        } else if written(s, inp, ctx, events, c) {
            lemma_written_store(s, inp, ctx, events, c);
            let k = choose|k: int| f32_store_at(events, k, addr);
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
            // A single permitted address witness identifies a cell in both ledgers.
            let (b, p) = choose|b: u32, p: Shape| f32_permitted_at(s, inp, ctx, events[k], b, p);
            lemma_static_f32_shape(s, inp, b as int);
            assert(0 <= p[0] < static_f32_len(s, b as int));
            let c = Cell { buffer: b, index: p[0] as u32 };
            assert(p =~= seq![c.index as int]);
            assert(written(s, inp, ctx, traces[t], c));
            assert(written(s, inp, ctx, traces[u], c));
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
        static_f32(s),
        0 < contexts.len() == traces.len() == runs.len(),
        f32_binding(s, inp, params, contexts[0], initial),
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
    hide(f32_binding);
    hide(f32_address);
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
            let (b, p) = choose|b: u32, p: Shape| f32_permitted_at(s, inp, ctx, e, b, p);
            let (c, q) = choose|c: u32, q: Shape| f32_permitted_at(s, inp, ctx, f, c, q);
            lemma_f32_cell_separation(s, inp, params, ctx, initial, b, p, c, q);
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
