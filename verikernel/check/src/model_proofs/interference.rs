//! Verified proof lemmas for `verikernel_model::interference`.
use verikernel_model::effects::*;
use verikernel_model::interference::*;
use verikernel_model::operational::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::OpSpec;
use vstd::prelude::*;
use vstd::seq_lib::*;

verus! {

/// A byte written by one thread is inaccessible even to readers in other threads.
pub proof fn lemma_writer_exclusive(
    traces: Seq<Seq<MemoryEvent>>,
    t: int,
    i: int,
    u: int,
    j: int,
    a: int,
)
    requires
        conflict_free(traces),
        occurrence(traces, t, i),
        occurrence(traces, u, j),
        writes_byte(traces[t][i], a),
        traces[u][j].addr <= a < traces[u][j].addr + traces[u][j].width,
    ensures
        t == u,
{
    assert(conflicts(traces[t][i], traces[u][j]));
}

pub proof fn lemma_unique_writing_thread(traces: Seq<Seq<MemoryEvent>>, t: int, u: int, a: int)
    requires
        conflict_free(traces),
        thread_writes_byte(traces, t, a),
        thread_writes_byte(traces, u, a),
    ensures
        t == u,
{
    let i = choose|i: int| occurrence(traces, t, i) && writes_byte(#[trigger] traces[t][i], a);
    let j = choose|j: int| occurrence(traces, u, j) && writes_byte(#[trigger] traces[u][j], a);
    lemma_writer_exclusive(traces, t, i, u, j, a);
}

pub(crate) proof fn lemma_grid_prefix(traces: Seq<Seq<MemoryEvent>>, t: int, i: int)
    requires
        occurrence(traces, t, i),
    ensures
        0 <= grid_index(traces, t, i) < grid_events(traces).len(),
        grid_events(traces)[grid_index(traces, t, i)] == traces[t][i],
{
    let prefix = traces.take(t);
    let rest = traces.skip(t);
    assert(prefix + rest =~= traces);
    lemma_flatten_concat(prefix, rest);
    assert(rest.flatten() == traces[t] + rest.drop_first().flatten());
    assert(rest.flatten()[i] == traces[t][i]);
}

/// Every flat index comes from a real occurrence, including across empty threads.
pub proof fn lemma_grid_origin(traces: Seq<Seq<MemoryEvent>>, k: int)
    requires
        0 <= k < grid_events(traces).len(),
    ensures
        ({
            let (t, i) = grid_origin(traces, k);
            &&& occurrence(traces, t, i)
            &&& grid_index(traces, t, i) == k
            &&& grid_events(traces)[k] == traces[t][i]
        }),
    decreases traces.len(),
{
    assert(traces.len() > 0);
    let last = traces.len() - 1;
    let prefix = traces.take(last);
    assert(prefix.push(traces[last]) =~= traces);
    prefix.lemma_flatten_push(traces[last]);
    let n = grid_events(prefix).len();
    assert(exists|t: int, i: int| occurrence(traces, t, i) && grid_index(traces, t, i) == k) by {
        if k < n {
            lemma_grid_origin(prefix, k);
            let (t, i) = grid_origin(prefix, k);
            assert(prefix.take(t) =~= traces.take(t));
            assert(grid_index(traces, t, i) == k);
        } else {
            assert(occurrence(traces, last, k - n));
            assert(grid_index(traces, last, k - n) == k);
        }
    }
    let (t, i) = grid_origin(traces, k);
    lemma_grid_prefix(traces, t, i);
}

pub(crate) proof fn lemma_grid_order(traces: Seq<Seq<MemoryEvent>>, t: int, i: int, u: int, j: int)
    requires
        occurrence(traces, t, i),
        occurrence(traces, u, j),
        t < u,
    ensures
        grid_index(traces, t, i) < grid_index(traces, u, j),
{
    lemma_grid_prefix(traces.take(u), t, i);
    assert(traces.take(u).take(t) =~= traces.take(t));
}

/// The inverse recovers both indices even if all the event fields coincide.
pub proof fn lemma_grid_index(traces: Seq<Seq<MemoryEvent>>, t: int, i: int)
    requires
        occurrence(traces, t, i),
    ensures
        0 <= grid_index(traces, t, i) < grid_events(traces).len(),
        grid_events(traces)[grid_index(traces, t, i)] == traces[t][i],
        grid_origin(traces, grid_index(traces, t, i)) == (t, i),
{
    lemma_grid_prefix(traces, t, i);
    let k = grid_index(traces, t, i);
    lemma_grid_origin(traces, k);
    let (u, j) = grid_origin(traces, k);
    if t < u {
        lemma_grid_order(traces, t, i, u, j);
    } else if u < t {
        lemma_grid_order(traces, u, j, t, i);
    }
}

pub proof fn lemma_single_thread(events: Seq<MemoryEvent>)
    ensures
        grid_events(seq![events]) == events,
        conflict_free(seq![events]),
{
    seq![events].lemma_flatten_singleton();
}

pub proof fn lemma_grid_byte(traces: Seq<Seq<MemoryEvent>>, a: int)
    ensures
        (exists|t: int| thread_writes_byte(traces, t, a)) <==> (exists|k: int|
            0 <= k < grid_events(traces).len() && writes_byte(
                #[trigger] grid_events(traces)[k],
                a,
            )),
{
    let events = grid_events(traces);
    if exists|t: int| thread_writes_byte(traces, t, a) {
        let t = choose|t: int| thread_writes_byte(traces, t, a);
        let i = choose|i: int| occurrence(traces, t, i) && writes_byte(#[trigger] traces[t][i], a);
        lemma_grid_index(traces, t, i);
    } else if exists|k: int| 0 <= k < events.len() && writes_byte(#[trigger] events[k], a) {
        let k = choose|k: int| 0 <= k < events.len() && writes_byte(#[trigger] events[k], a);
        lemma_grid_origin(traces, k);
        let (t, i) = grid_origin(traces, k);
        assert(thread_writes_byte(traces, t, a));
    }
}

/// All threads use the same buffer addresses. Only permissions distribute over threads.
pub proof fn lemma_grid_accesses_allowed(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    traces: Seq<Seq<MemoryEvent>>,
)
    ensures
        f32_accesses_allowed(s, inp, ctx, grid_events(traces)) <==> forall|t: int|
            0 <= t < traces.len() ==> f32_accesses_allowed(s, inp, ctx, #[trigger] traces[t]),
{
    let events = grid_events(traces);
    if f32_accesses_allowed(s, inp, ctx, events) {
        assert forall|t: int| 0 <= t < traces.len() implies f32_accesses_allowed(
            s,
            inp,
            ctx,
            #[trigger] traces[t],
        ) by {
            let local = traces[t];
            assert forall|i: int| 0 <= i < local.len() implies {
                let k = grid_index(traces, t, i);
                0 <= k < events.len() && events[k] == #[trigger] local[i]
            } by {
                lemma_grid_index(traces, t, i);
            }
        }
    } else if forall|t: int|
        0 <= t < traces.len() ==> f32_accesses_allowed(s, inp, ctx, #[trigger] traces[t]) {
        assert forall|k: int| 0 <= k < events.len() implies {
            let (t, i) = grid_origin(traces, k);
            occurrence(traces, t, i) && traces[t][i] == #[trigger] events[k]
        } by {
            lemma_grid_origin(traces, k);
        }
    }
}

} // verus!
