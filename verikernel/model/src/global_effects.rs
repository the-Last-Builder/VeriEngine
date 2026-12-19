//! Completed global memory for conflict-free local traces from a common image.
//! This is a relation on bytes, not a schedule. Thread order is used only to count events.
use crate::effects::element::ownership as cells;
use crate::effects::*;
use crate::interference::*;
use crate::ir::*;
use crate::launch::CoreParamDecl;
use crate::operational::*;
use verimath_model::opspec::expr::*;
use verimath_model::opspec::semantics::*;
use verimath_model::opspec::tensor::*;
use verimath_model::opspec::{OpSpec, Storage};
use vstd::prelude::*;
use vstd::set_lib::*;

pub mod cell;

verus! {

pub open spec fn valid_event_data(e: MemoryEvent) -> bool {
    &&& 0 <= e.addr && e.addr + e.width <= 18446744073709551616
    &&& e.bytes.len() == e.width
    &&& forall|j: int| 0 <= j < e.width ==> 0 <= #[trigger] e.bytes[j] < 256
}

pub open spec fn grid_event_data(traces: Seq<Seq<MemoryEvent>>) -> bool {
    forall|t: int, i: int| occurrence(traces, t, i) ==> valid_event_data(#[trigger] traces[t][i])
}

/// Latest is local to one thread. Multiple stores by that thread are allowed here,
/// even though the stronger F32 coverage obligation will reject them.
pub open spec fn latest_store(traces: Seq<Seq<MemoryEvent>>, t: int, i: int, a: int) -> bool {
    &&& occurrence(traces, t, i)
    &&& writes_byte(traces[t][i], a)
    &&& forall|j: int| i < j < traces[t].len() ==> !writes_byte(#[trigger] traces[t][j], a)
}

pub open spec fn grid_byte_effect(
    before: Map<int, int>,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    a: int,
) -> bool {
    if exists|t: int| thread_writes_byte(traces, t, a) {
        after.dom().contains(a) && forall|t: int, i: int| #[trigger]
            latest_store(traces, t, i, a) ==> after[a] == traces[t][i].bytes[a - traces[t][i].addr]
    } else {
        byte_unchanged(before, after, a)
    }
}

/// Conflicting traces have no completion, even if the written values coincide.
pub open spec fn grid_completion(
    before: Map<int, int>,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
) -> bool {
    &&& conflict_free(traces)
    &&& grid_event_data(traces)
    &&& forall|a: int| #[trigger] grid_byte_effect(before, after, traces, a)
}

/// Event multiplicity is taken from all threads; no thread is required to cover
/// the entire output. Bits are read from the completed physical byte map.
pub open spec fn grid_f32_observation(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    acc_dtype: Storage,
) -> Execution {
    f32_image_observation(s, inp, ctx, after, grid_events(traces), acc_dtype)
}

/// Exact isolated returns from the same initial state. This does not establish
/// launch geometry, progress or any interleaving property.
pub open spec fn isolated_returns(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    state: ThreadState,
    ns: Seq<nat>,
) -> bool {
    &&& crate::dispatch::spec_isolated_returns(lines, contexts, state, ns)
    &&& forall|t: int|
        0 <= t < contexts.len() ==> {
            let ctx = #[trigger] contexts[t];
            &&& ctx.params_u32 == contexts[0].params_u32
            &&& ctx.params_u64 == contexts[0].params_u64
        }
}

pub open spec fn isolated_traces(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    state: ThreadState,
    ns: Seq<nat>,
) -> Seq<Seq<MemoryEvent>> {
    Seq::new(contexts.len(), |t: int| spec_collect_trace_events(lines, contexts[t], state, ns[t]))
}

} // verus!
