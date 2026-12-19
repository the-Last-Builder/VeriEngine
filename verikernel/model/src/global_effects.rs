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
mod controls;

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

proof fn lemma_later_store(traces: Seq<Seq<MemoryEvent>>, t: int, i: int, a: int)
    requires
        occurrence(traces, t, i),
        writes_byte(traces[t][i], a),
    ensures
        exists|j: int| latest_store(traces, t, j, a),
    decreases traces[t].len() - i,
{
    if !latest_store(traces, t, i, a) {
        let j = choose|j: int| i < j < traces[t].len() && writes_byte(#[trigger] traces[t][j], a);
        lemma_later_store(traces, t, j, a);
    }
}

pub proof fn lemma_latest_store(traces: Seq<Seq<MemoryEvent>>, a: int)
    requires
        exists|t: int| thread_writes_byte(traces, t, a),
    ensures
        exists|t: int, i: int| latest_store(traces, t, i, a),
{
    let t = choose|t: int| thread_writes_byte(traces, t, a);
    let i = choose|i: int| occurrence(traces, t, i) && writes_byte(#[trigger] traces[t][i], a);
    lemma_later_store(traces, t, i, a);
    let j = choose|j: int| latest_store(traces, t, j, a);
    assert(latest_store(traces, t, j, a));
}

pub proof fn lemma_grid_completion_exists(before: Map<int, int>, traces: Seq<Seq<MemoryEvent>>)
    requires
        conflict_free(traces),
        grid_event_data(traces),
    ensures
        exists|after: Map<int, int>| grid_completion(before, after, traces),
{
    let written = |a: int| exists|t: int| thread_writes_byte(traces, t, a);
    lemma_int_range(0, 18446744073709551616);
    let after = Map::new(
        before.dom().union(set_int_range(0, 18446744073709551616).filter(written)),
        |a: int|
            if written(a) {
                let (t, i) = choose|t: int, i: int| latest_store(traces, t, i, a);
                traces[t][i].bytes[a - traces[t][i].addr]
            } else {
                before[a]
            },
    );
    assert forall|a: int| #[trigger] grid_byte_effect(before, after, traces, a) by {
        if written(a) {
            lemma_latest_store(traces, a);
            let (t, i) = choose|t: int, i: int| latest_store(traces, t, i, a);
            assert(after[a] == traces[t][i].bytes[a - traces[t][i].addr]);
            assert forall|u: int, j: int| #[trigger] latest_store(traces, u, j, a) implies after[a]
                == traces[u][j].bytes[a - traces[u][j].addr] by {
                lemma_writer_exclusive(traces, t, i, u, j, a);
                assert(i == j);
            }
        }
    }
    assert(grid_completion(before, after, traces));
}

pub proof fn lemma_grid_completion_unique(
    before: Map<int, int>,
    left: Map<int, int>,
    right: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
)
    requires
        grid_completion(before, left, traces),
        grid_completion(before, right, traces),
    ensures
        left == right,
{
    assert forall|a: int| #[trigger]
        left.dom().contains(a) == right.dom().contains(a) && (left.dom().contains(a) ==> left[a]
            == right[a]) by {
        assert(grid_byte_effect(before, left, traces, a));
        assert(grid_byte_effect(before, right, traces, a));
        if exists|t: int| thread_writes_byte(traces, t, a) {
            lemma_latest_store(traces, a);
            let (t, i) = choose|t: int, i: int| latest_store(traces, t, i, a);
            assert(latest_store(traces, t, i, a));
        }
    }
    assert(left =~= right);
}

/// Reindexing threads cannot change the result. Set equality of local histories
/// suffices for bytes (not counts), provided the new family is also conflict-free.
pub proof fn lemma_grid_completion_reordered(
    before: Map<int, int>,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    other: Seq<Seq<MemoryEvent>>,
)
    requires
        grid_completion(before, after, traces),
        conflict_free(other),
        forall|local: Seq<MemoryEvent>|
            #![trigger traces.contains(local)]
            #![trigger other.contains(local)]
            traces.contains(local) <==> other.contains(local),
    ensures
        grid_completion(before, after, other),
{
    assert forall|u: int| 0 <= u < other.len() implies traces.contains(#[trigger] other[u]) by {
        assert(other.contains(other[u]));
    }
    assert forall|u: int, i: int| occurrence(other, u, i) implies valid_event_data(
        #[trigger] other[u][i],
    ) by {
        let t = choose|t: int| 0 <= t < traces.len() && #[trigger] traces[t] == other[u];
        assert(traces[t][i] == other[u][i]);
    }
    assert forall|a: int| #[trigger] grid_byte_effect(before, after, other, a) by {
        assert(grid_byte_effect(before, after, traces, a));
        if exists|u: int| thread_writes_byte(other, u, a) {
            let u = choose|u: int| thread_writes_byte(other, u, a);
            let t = choose|t: int| 0 <= t < traces.len() && #[trigger] traces[t] == other[u];
            assert(thread_writes_byte(traces, t, a));
            assert forall|v: int, i: int| #[trigger] latest_store(other, v, i, a) implies after[a]
                == other[v][i].bytes[a - other[v][i].addr] by {
                let w = choose|w: int| 0 <= w < traces.len() && #[trigger] traces[w] == other[v];
                assert(latest_store(traces, w, i, a));
            }
        } else if exists|t: int| thread_writes_byte(traces, t, a) {
            let t = choose|t: int| thread_writes_byte(traces, t, a);
            assert(traces.contains(traces[t]));
            let u = choose|u: int| 0 <= u < other.len() && #[trigger] other[u] == traces[t];
            assert(thread_writes_byte(other, u, a));
        }
    }
}

pub proof fn lemma_grid_memory(
    before: Map<int, int>,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
)
    requires
        spec_mem_well_formed(before),
        grid_completion(before, after, traces),
    ensures
        spec_mem_well_formed(after),
{
    assert forall|a: int| #[trigger] after.dom().contains(a) implies 0 <= a < 18446744073709551616
        && 0 <= after[a] < 256 by {
        assert(grid_byte_effect(before, after, traces, a));
        if exists|t: int| thread_writes_byte(traces, t, a) {
            lemma_latest_store(traces, a);
            let (t, i) = choose|t: int, i: int| latest_store(traces, t, i, a);
            assert(after[a] == traces[t][i].bytes[a - traces[t][i].addr]);
        }
    }
}

/// The counting sequence happens to give the same byte effect: any other store
/// covering this byte must be in the very same thread, with the same local order.
pub proof fn lemma_grid_trace_byte(
    before: Map<int, int>,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    a: int,
)
    requires
        grid_completion(before, after, traces),
    ensures
        trace_byte_effect(before, after, grid_events(traces), a),
{
    let events = grid_events(traces);
    assert(grid_byte_effect(before, after, traces, a));
    lemma_grid_byte(traces, a);
    if exists|t: int| thread_writes_byte(traces, t, a) {
        lemma_latest_store(traces, a);
        let (t, i) = choose|t: int, i: int| latest_store(traces, t, i, a);
        lemma_grid_index(traces, t, i);
        let k = grid_index(traces, t, i);
        assert(after[a] == events[k].bytes[a - events[k].addr]);
        assert forall|l: int| k < l < events.len() implies !writes_byte(
            #[trigger] events[l],
            a,
        ) by {
            if writes_byte(events[l], a) {
                lemma_grid_origin(traces, l);
                let (u, j) = grid_origin(traces, l);
                lemma_writer_exclusive(traces, t, i, u, j, a);
                assert(i < j);
            }
        }
    }
}

/// Existence ranges over required cells; uniqueness ranges over all physical stores.
/// With permissions, `lemma_grid_covered_store` and `lemma_grid_store_unique`
/// recover these local facts from coverage.
pub proof fn lemma_grid_store_coverage(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    traces: Seq<Seq<MemoryEvent>>,
)
    requires
        forall|b: u32, p: Shape| #[trigger]
            f32_cell(s, inp, b, p) && !protected_location(s, b as int, p) ==> exists|t: int, i: int|

                {
                    &&& 0 <= t < traces.len()
                    &&& #[trigger] f32_store_at(traces[t], i, f32_address(ctx, b, p))
                },
        forall|t: int, i: int, u: int, j: int|
            occurrence(traces, t, i) && occurrence(traces, u, j) && #[trigger] traces[t][i].is_write
                && #[trigger] traces[u][j].is_write && traces[t][i].addr == traces[u][j].addr ==> t
                == u && i == j,
    ensures
        f32_store_coverage(s, inp, ctx, grid_events(traces)),
{
    let events = grid_events(traces);
    assert forall|b: u32, p: Shape| #[trigger]
        f32_cell(s, inp, b, p) && !protected_location(s, b as int, p) implies exists|k: int|
        0 <= k < events.len() && #[trigger] events[k].is_write && events[k].addr == f32_address(
            ctx,
            b,
            p,
        ) by {
        let (t, i) = choose|t: int, i: int|
            0 <= t < traces.len() && #[trigger] f32_store_at(traces[t], i, f32_address(ctx, b, p));
        lemma_grid_index(traces, t, i);
        assert(events[grid_index(traces, t, i)].is_write);
    }
    assert forall|k: int, l: int|
        0 <= k < l < events.len() && #[trigger] events[k].is_write
            && #[trigger] events[l].is_write implies events[k].addr != events[l].addr by {
        lemma_grid_origin(traces, k);
        lemma_grid_origin(traces, l);
        let (t, i) = grid_origin(traces, k);
        let (u, j) = grid_origin(traces, l);
        assert(traces[t][i].is_write && traces[u][j].is_write);
        assert((t, i) != (u, j));
    }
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

/// A committed word supplies all four bytes, even if later events read them.
/// The occurrence, not the value of the store, determines the write count.
pub proof fn lemma_grid_f32_store_readback(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    before: Map<int, int>,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    acc_dtype: Storage,
    b: u32,
    p: Shape,
    t: int,
    i: int,
    word: int,
)
    requires
        f32_binding(s, inp, params, ctx, before),
        grid_completion(before, after, traces),
        f32_accesses_allowed(s, inp, ctx, grid_events(traces)),
        f32_store_coverage(s, inp, ctx, grid_events(traces)),
        f32_cell(s, inp, b, p),
        occurrence(traces, t, i),
        f32_store_at(traces[t], i, f32_address(ctx, b, p)),
        traces[t][i].bytes == spec_u32_le_bytes(word),
        0 <= word < 4294967296,
    ensures
        ({
            let ex = grid_f32_observation(s, inp, ctx, after, traces, acc_dtype);
            &&& spec_bytes_initialized(after, f32_address(ctx, b, p), 4)
            &&& (ex.bits)(b, p) == word
            &&& (ex.writes)(b, p) == 1
        }),
{
    hide(f32_binding);
    hide(f32_accesses_allowed);
    let addr = f32_address(ctx, b, p);
    let events = grid_events(traces);
    let indices = f32_write_indices(s, inp, ctx, events, b, p);
    lemma_grid_index(traces, t, i);
    lemma_f32_write_index(s, inp, ctx, events, b, p);
    assert(indices =~= set![grid_index(traces, t, i)]);
    assert forall|a: int|
        #![trigger after.dom().contains(a)]
        #![trigger after[a]]
        addr <= a < addr + 4 implies after.dom().contains(a) && after[a] == traces[t][i].bytes[a
        - addr] by {
        lemma_f32_byte_writes(s, inp, params, ctx, before, events, b, p, a);
        assert forall|j: int| i < j < traces[t].len() implies !writes_byte(
            #[trigger] traces[t][j],
            a,
        ) by {
            lemma_grid_index(traces, t, j);
            assert(!indices.contains(grid_index(traces, t, j)));
        }
        assert(latest_store(traces, t, i, a));
        assert(thread_writes_byte(traces, t, a));
        assert(grid_byte_effect(before, after, traces, a));
    }
    reveal_with_fuel(spec_bytes_initialized, 5);
    crate::satisfaction::lemma_u32_store_readback(before, addr, word);
    assert(spec_load_u32_le(after, addr) == spec_load_u32_le(
        spec_store_u32_le(before, addr, word),
        addr,
    ));
}

pub proof fn lemma_grid_f32_effects(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    ctx: ThreadContext,
    before: Map<int, int>,
    after: Map<int, int>,
    traces: Seq<Seq<MemoryEvent>>,
    acc_dtype: Storage,
)
    requires
        f32_binding(s, inp, params, ctx, before),
        grid_completion(before, after, traces),
        f32_accesses_allowed(s, inp, ctx, grid_events(traces)),
        f32_store_coverage(s, inp, ctx, grid_events(traces)),
    ensures
        spec_mem_well_formed(after),
        effects_satisfied(s, inp, &grid_f32_observation(s, inp, ctx, after, traces, acc_dtype)),
        forall|b: u32, p: Shape| #[trigger]
            f32_cell(s, inp, b, p) ==> spec_bytes_initialized(after, f32_address(ctx, b, p), 4),
{
    lemma_grid_memory(before, after, traces);
    assert forall|a: int| #[trigger] trace_byte_effect(before, after, grid_events(traces), a) by {
        lemma_grid_trace_byte(before, after, traces, a);
    }
    lemma_f32_image_effects(s, inp, params, ctx, before, after, grid_events(traces), acc_dtype);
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

pub proof fn lemma_isolated_completion(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    state: ThreadState,
    ns: Seq<nat>,
)
    requires
        isolated_returns(lines, contexts, state, ns),
        conflict_free(isolated_traces(lines, contexts, state, ns)),
    ensures
        grid_event_data(isolated_traces(lines, contexts, state, ns)),
        exists|after: Map<int, int>|
            grid_completion(state.mem, after, isolated_traces(lines, contexts, state, ns)),
{
    hide(spec_trace_ends);
    hide(spec_step);
    let traces = isolated_traces(lines, contexts, state, ns);
    assert forall|t: int, i: int| occurrence(traces, t, i) implies {
        let e = #[trigger] traces[t][i];
        let pre = spec_trace_state_after(lines, contexts[t], state, e.step_index);
        spec_mem_event_fields(lines, contexts[t], pre, e.step_index, e)
    } by {
        let ctx = contexts[t];
        let n = ns[t];
        lemma_trace_ends_events_adequate_unique(
            lines,
            ctx,
            state,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, state, n)),
        );
        lemma_trace_events_provenance(lines, ctx, state, n, traces[t]);
    }
    assert(grid_event_data(traces));
    lemma_grid_completion_exists(state.mem, traces);
}

/// A writer's isolated final image agrees with the merge at that byte. If nobody
/// wrote the byte, every isolated image agrees, including on absence.
pub proof fn lemma_isolated_byte(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    state: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
    t: int,
    a: int,
)
    requires
        isolated_returns(lines, contexts, state, ns),
        grid_completion(state.mem, after, isolated_traces(lines, contexts, state, ns)),
        0 <= t < contexts.len(),
        ({
            let traces = isolated_traces(lines, contexts, state, ns);
            thread_writes_byte(traces, t, a) || !(exists|u: int| thread_writes_byte(traces, u, a))
        }),
    ensures
        byte_unchanged(spec_trace_state_after(lines, contexts[t], state, ns[t]).mem, after, a),
{
    let traces = isolated_traces(lines, contexts, state, ns);
    let local = traces[t];
    let mem = spec_trace_state_after(lines, contexts[t], state, ns[t]).mem;
    lemma_trace_byte(lines, contexts[t], state, 0, ns[t], a);
    assert(trace_byte_effect(state.mem, mem, local, a));
    assert(grid_byte_effect(state.mem, after, traces, a));
    if thread_writes_byte(traces, t, a) {
        let i = choose|i: int|
            {
                &&& 0 <= i < local.len()
                &&& writes_byte(#[trigger] local[i], a)
                &&& mem[a] == local[i].bytes[a - local[i].addr]
                &&& forall|j: int| i < j < local.len() ==> !writes_byte(#[trigger] local[j], a)
            };
        assert(latest_store(traces, t, i, a));
    }
}

/// Project every physical permission to one thread's view of the shared
/// parameter map. The event order and source of each occurrence are unchanged.
pub(crate) proof fn lemma_isolated_permissions(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    state: ThreadState,
    ns: Seq<nat>,
    owner: int,
)
    requires
        0 <= owner < contexts.len(),
        isolated_returns(lines, contexts, state, ns),
        forall|t: int|
            0 <= t < contexts.len() ==> cells::accesses_allowed(
                s,
                inp,
                #[trigger] contexts[t],
                spec_collect_trace_events(lines, contexts[t], state, ns[t]),
            ),
    ensures
        cells::accesses_allowed(
            s,
            inp,
            contexts[owner],
            grid_events(isolated_traces(lines, contexts, state, ns)),
        ),
{
    hide(spec_trace_ends);
    let traces = isolated_traces(lines, contexts, state, ns);
    assert forall|t: int| 0 <= t < traces.len() implies cells::accesses_allowed(
        s,
        inp,
        contexts[owner],
        #[trigger] traces[t],
    ) by {
        let ctx = contexts[t];
        let local = traces[t];
        assert(cells::accesses_allowed(s, inp, ctx, local));
        assert forall|i: int| 0 <= i < local.len() implies exists|b: u32, p: Shape|
            cells::permitted_at(s, inp, contexts[owner], #[trigger] local[i], b, p) by {
            let (b, p) = choose|b: u32, p: Shape| cells::permitted_at(s, inp, ctx, local[i], b, p);
            assert(cells::permitted_at(s, inp, contexts[owner], local[i], b, p));
        }
    }
    let events = grid_events(traces);
    assert forall|k: int| 0 <= k < events.len() implies {
        let (t, i) = grid_origin(traces, k);
        occurrence(traces, t, i) && traces[t][i] == #[trigger] events[k]
    } by {
        lemma_grid_origin(traces, k);
    }
    assert(cells::accesses_allowed(s, inp, contexts[owner], events));
}

/// Permissions refer to the real events and context of each thread. Coverage is
/// global, on the very same occurrences. No supplied trace or final image is needed.
pub proof fn lemma_isolated_effects(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    state: ThreadState,
    ns: Seq<nat>,
    acc_dtype: Storage,
)
    requires
        contexts.len() > 0,
        spec_state_well_formed(state),
        cells::binding(s, inp, params, contexts[0], state.mem),
        isolated_returns(lines, contexts, state, ns),
        conflict_free(isolated_traces(lines, contexts, state, ns)),
        forall|t: int|
            0 <= t < contexts.len() ==> cells::accesses_allowed(
                s,
                inp,
                #[trigger] contexts[t],
                spec_collect_trace_events(lines, contexts[t], state, ns[t]),
            ),
        cells::store_coverage(
            s,
            inp,
            contexts[0],
            grid_events(isolated_traces(lines, contexts, state, ns)),
        ),
    ensures
        ({
            let traces = isolated_traces(lines, contexts, state, ns);
            &&& exists|after: Map<int, int>| grid_completion(state.mem, after, traces)
            &&& forall|after: Map<int, int>| #[trigger]
                grid_completion(state.mem, after, traces) ==> {
                    &&& spec_mem_well_formed(after)
                    &&& effects_satisfied(
                        s,
                        inp,
                        &cells::image::observation(s, inp, contexts[0], after, traces, acc_dtype),
                    )
                    &&& forall|b: u32, p: Shape| #[trigger]
                        f32_cell(s, inp, b, p) ==> spec_bytes_initialized(
                            after,
                            element::at(s, contexts[0], b, p),
                            element::width(buffer_dtype_at(s, b as int)),
                        )
                }
        }),
{
    hide(spec_trace_ends);
    hide(cells::binding);
    let traces = isolated_traces(lines, contexts, state, ns);
    lemma_isolated_completion(lines, contexts, state, ns);
    lemma_isolated_permissions(s, inp, lines, contexts, state, ns, 0);
    assert forall|after: Map<int, int>| #[trigger]
        grid_completion(state.mem, after, traces) implies {
        &&& spec_mem_well_formed(after)
        &&& effects_satisfied(
            s,
            inp,
            &cells::image::observation(s, inp, contexts[0], after, traces, acc_dtype),
        )
        &&& forall|b: u32, p: Shape| #[trigger]
            f32_cell(s, inp, b, p) ==> spec_bytes_initialized(
                after,
                element::at(s, contexts[0], b, p),
                element::width(buffer_dtype_at(s, b as int)),
            )
    } by {
        cells::image::lemma_effects(
            s,
            inp,
            params,
            contexts[0],
            state.mem,
            after,
            traces,
            acc_dtype,
        );
    }
}

/// Singleton reduction holds even if the actual occurrences violate F32 effects.
pub proof fn lemma_singleton_completion(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    state: ThreadState,
    n: nat,
    acc_dtype: Storage,
)
    requires
        spec_trace_ends(
            lines,
            ctx,
            state,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, state, n)),
        ),
    ensures
        ({
            let traces = isolated_traces(lines, seq![ctx], state, seq![n]);
            let mem = spec_trace_state_after(lines, ctx, state, n).mem;
            let ex = grid_f32_observation(s, inp, ctx, mem, traces, acc_dtype);
            &&& grid_completion(state.mem, mem, traces)
            &&& grid_events(traces) == spec_collect_trace_events(lines, ctx, state, n)
            &&& ex == f32_observation(s, inp, lines, ctx, state, n, acc_dtype)
            &&& effects_satisfied(s, inp, &ex) <==> effects_satisfied(
                s,
                inp,
                &f32_observation(s, inp, lines, ctx, state, n, acc_dtype),
            )
        }),
{
    hide(effects_satisfied);
    hide(spec_trace_ends);
    hide(spec_step);
    let traces = isolated_traces(lines, seq![ctx], state, seq![n]);
    let events = spec_collect_trace_events(lines, ctx, state, n);
    assert(traces =~= seq![events]);
    lemma_single_thread(events);
    lemma_isolated_completion(lines, seq![ctx], state, seq![n]);
    let after = choose|after: Map<int, int>| grid_completion(state.mem, after, traces);
    let mem = spec_trace_state_after(lines, ctx, state, n).mem;
    assert forall|a: int| #[trigger]
        mem.dom().contains(a) == after.dom().contains(a) && (mem.dom().contains(a) ==> mem[a]
            == after[a]) by {
        if exists|t: int| thread_writes_byte(traces, t, a) {
            let t = choose|t: int| thread_writes_byte(traces, t, a);
            assert(t == 0);
        }
        lemma_isolated_byte(lines, seq![ctx], state, seq![n], after, 0, a);
    }
    assert(mem =~= after);
}

} // verus!
