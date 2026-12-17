//! Interference between local event sequences. Thread order is used only for counting,
//! never to order accesses or select a winning store.
use crate::effects::*;
use crate::operational::*;
use vstd::prelude::*;
use vstd::seq_lib::*;

verus! {

/// `i` counts local events, not instructions. Neither the PC nor the local step
/// number identifies an occurrence across threads.
pub open spec fn occurrence(traces: Seq<Seq<MemoryEvent>>, t: int, i: int) -> bool {
    0 <= t < traces.len() && 0 <= i < traces[t].len()
}

pub open spec fn conflicts(e: MemoryEvent, f: MemoryEvent) -> bool {
    &&& e.is_write || f.is_write
    &&& e.width > 0 && f.width > 0
    &&& e.addr < f.addr + f.width && f.addr < e.addr + e.width
}

pub open spec fn conflict_free(traces: Seq<Seq<MemoryEvent>>) -> bool {
    forall|t: int, i: int, u: int, j: int|
        occurrence(traces, t, i) && occurrence(traces, u, j) && t != u ==> !conflicts(
            #[trigger] traces[t][i],
            #[trigger] traces[u][j],
        )
}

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

pub open spec fn thread_writes_byte(traces: Seq<Seq<MemoryEvent>>, t: int, a: int) -> bool {
    exists|i: int| occurrence(traces, t, i) && writes_byte(#[trigger] traces[t][i], a)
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

pub open spec fn grid_events(traces: Seq<Seq<MemoryEvent>>) -> Seq<MemoryEvent> {
    traces.flatten()
}

pub open spec fn grid_index(traces: Seq<Seq<MemoryEvent>>, t: int, i: int) -> int {
    grid_events(traces.take(t)).len() + i
}

pub open spec fn grid_origin(traces: Seq<Seq<MemoryEvent>>, k: int) -> (int, int) {
    choose|t: int, i: int| occurrence(traces, t, i) && grid_index(traces, t, i) == k
}

proof fn lemma_grid_prefix(traces: Seq<Seq<MemoryEvent>>, t: int, i: int)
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

proof fn lemma_grid_order(traces: Seq<Seq<MemoryEvent>>, t: int, i: int, u: int, j: int)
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

pub proof fn lemma_empty_threads(traces: Seq<Seq<MemoryEvent>>)
    ensures
        grid_events(traces).len() == 0 <==> forall|t: int|
            0 <= t < traces.len() ==> #[trigger] traces[t].len() == 0,
{
    if grid_events(traces).len() > 0 {
        lemma_grid_origin(traces, 0);
    } else {
        assert forall|t: int| 0 <= t < traces.len() implies #[trigger] traces[t].len() == 0 by {
            if traces[t].len() > 0 {
                lemma_grid_index(traces, t, 0);
            }
        }
    }
}

pub proof fn lemma_single_thread(events: Seq<MemoryEvent>)
    ensures
        grid_events(seq![events]) == events,
        conflict_free(seq![events]),
{
    seq![events].lemma_flatten_singleton();
}

} // verus!
