//! Interference between local event sequences. Thread order is used only for counting,
//! never to order accesses or select a winning store.
use crate::effects::*;
use crate::operational::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::OpSpec;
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

pub open spec fn thread_writes_byte(traces: Seq<Seq<MemoryEvent>>, t: int, a: int) -> bool {
    exists|i: int| occurrence(traces, t, i) && writes_byte(#[trigger] traces[t][i], a)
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

} // verus!
