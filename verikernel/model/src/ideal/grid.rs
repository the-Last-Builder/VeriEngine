//! Sparse ideal word overrides for conflict-free isolated returns. The physical
//! image, not any thread's last view, supplies the bytes for decoding.
use super::views::*;
use super::*;
use crate::global_effects::*;
use crate::interference::*;
use crate::visibility::*;

mod controls;

verus! {

pub open spec fn defined_folds(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
) -> bool {
    &&& contexts.len() == ns.len()
    &&& forall|t: int|
        0 <= t < contexts.len() ==> #[trigger] ideal_after(lines, contexts[t], init, ns[t]) is Some
}

/// Membership in the union of local overrides. A missing fold is not a missing
/// override: completion requires every fold, separately from this membership test.
pub open spec fn supplied_override(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    a: int,
    x: real,
) -> bool {
    exists|t: int|
        0 <= t < contexts.len() && match #[trigger] ideal_after(lines, contexts[t], init, ns[t]) {
            Some(v) => v.words.contains_pair(a, x),
            None => false,
        }
}

/// The union is relational: it cannot discard one contribution in favor of another.
pub open spec fn grid_ideal_completion(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, real>,
) -> bool {
    &&& isolated_returns(lines, contexts, init, ns)
    &&& grid_completion(init.mem, after, isolated_traces(lines, contexts, init, ns))
    &&& defined_folds(lines, contexts, init, ns)
    &&& forall|a: int, x: real| #[trigger]
        words.contains_pair(a, x) <==> supplied_override(lines, contexts, init, ns, a, x)
}

pub open spec fn grid_ideal_outputs_match(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
) -> bool {
    &&& contexts.len() > 0
    &&& exists|words: Map<int, real>|
        {
            &&& #[trigger] grid_ideal_completion(lines, contexts, init, ns, after, words)
            &&& ideal_image_matches(
                s,
                inp,
                contexts[0],
                ThreadState { mem: after, ..init },
                IdealValues { words, ..empty_ideal() },
            )
        }
}

/// An aligned byte covered by a committed access is its first byte. Derive
/// alignment and width from the actual trace, not from a proposed footprint.
proof fn lemma_word_accesses(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
    a: int,
)
    requires
        spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        ),
        a % 4 == 0,
    ensures
        ({
            let events = spec_collect_trace_events(lines, ctx, init, n);
            forall|j: int|
                0 <= j < events.len() ==> {
                    let e = #[trigger] events[j];
                    e.width == 4 && (e.addr == a || e.addr + 4 <= a || a + 4 <= e.addr)
                }
        }),
{
    hide(spec_step);
    hide(spec_trace_ends);
    let events = spec_collect_trace_events(lines, ctx, init, n);
    lemma_trace_ends_events_adequate_unique(
        lines,
        ctx,
        init,
        n,
        StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
    );
    lemma_trace_events_provenance(lines, ctx, init, n, events);
    assert forall|j: int| 0 <= j < events.len() implies {
        let e = #[trigger] events[j];
        e.width == 4 && (e.addr == a || e.addr + 4 <= a || a + 4 <= e.addr)
    } by {
        assert(events[j].addr % 4 == 0);
    }
}

/// Project the last local store into the very same events used for byte
/// completion. An entry always has a writer, but not conversely.
proof fn lemma_isolated_override(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    t: int,
    a: int,
    v: IdealValues,
) -> (last: Option<int>)
    requires
        isolated_returns(lines, contexts, init, ns),
        0 <= t < contexts.len(),
        ideal_after(lines, contexts[t], init, ns[t]) == Some(v),
    ensures
        ({
            let traces = isolated_traces(lines, contexts, init, ns);
            match last {
                None => !v.words.dom().contains(a) && (a % 4 == 0 ==> !thread_writes_byte(
                    traces,
                    t,
                    a,
                )),
                Some(i) => {
                    &&& a % 4 == 0
                    &&& latest_store(traces, t, i, a)
                    &&& traces[t][i].addr == a
                    &&& traces[t][i].step_index < ns[t]
                    &&& store_override(
                        lines,
                        contexts[t],
                        spec_isolated_views(lines, contexts[t], init, ns[t]),
                        traces[t][i],
                        v.words.get(a),
                    )
                },
            }
        }),
{
    hide(spec_step);
    hide(ideal_after);
    hide(spec_trace_ends);
    let ctx = contexts[t];
    let n = ns[t];
    let states = spec_isolated_views(lines, ctx, init, n);
    lemma_isolated_visibility(
        lines,
        ctx,
        init,
        n,
        StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        n,
    );
    lemma_visible_ideal_replay(lines, ctx, init, n, states, n);
    let last = lemma_local_word_override(lines, ctx, states, n, a, v);
    if a % 4 == 0 {
        lemma_word_accesses(lines, ctx, init, n, a);
    }
    last
}

proof fn lemma_supplier(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    a: int,
    x: real,
) -> (t: int)
    requires
        isolated_returns(lines, contexts, init, ns),
        supplied_override(lines, contexts, init, ns, a, x),
    ensures
        0 <= t < contexts.len(),
        a % 4 == 0,
        thread_writes_byte(isolated_traces(lines, contexts, init, ns), t, a),
        match ideal_after(lines, contexts[t], init, ns[t]) {
            Some(v) => v.words.contains_pair(a, x),
            None => false,
        },
{
    hide(ideal_after);
    hide(spec_trace_ends);
    let t = choose|t: int|
        0 <= t < contexts.len() && match #[trigger] ideal_after(lines, contexts[t], init, ns[t]) {
            Some(v) => v.words.contains_pair(a, x),
            None => false,
        };
    assert(ideal_after(lines, contexts[t], init, ns[t]) is Some);
    let v = ideal_after(lines, contexts[t], init, ns[t])->Some_0;
    let last = lemma_isolated_override(lines, contexts, init, ns, t, a, v);
    assert(last is Some);
    t
}

/// Construct the union only after excluding conflicts. The value relation is
/// single-valued because two suppliers must be the same writing thread.
pub proof fn lemma_grid_ideal_exists(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
)
    requires
        isolated_returns(lines, contexts, init, ns),
        conflict_free(isolated_traces(lines, contexts, init, ns)),
        defined_folds(lines, contexts, init, ns),
    ensures
        exists|after: Map<int, int>, words: Map<int, real>|
            grid_ideal_completion(lines, contexts, init, ns, after, words),
{
    hide(ideal_after);
    hide(spec_trace_ends);
    let traces = isolated_traces(lines, contexts, init, ns);
    lemma_isolated_completion(lines, contexts, init, ns);
    let after = choose|after: Map<int, int>| grid_completion(init.mem, after, traces);
    let words = Map::new(
        after.dom().filter(
            |a: int| exists|x: real| supplied_override(lines, contexts, init, ns, a, x),
        ),
        |a: int| choose|x: real| supplied_override(lines, contexts, init, ns, a, x),
    );
    assert forall|a: int, x: real| #[trigger]
        words.contains_pair(a, x) <==> supplied_override(lines, contexts, init, ns, a, x) by {
        if supplied_override(lines, contexts, init, ns, a, x) {
            let t = lemma_supplier(lines, contexts, init, ns, a, x);
            assert(grid_byte_effect(init.mem, after, traces, a));
            assert(words.dom().contains(a));
            let y = choose|y: real| supplied_override(lines, contexts, init, ns, a, y);
            let u = lemma_supplier(lines, contexts, init, ns, a, y);
            lemma_unique_writing_thread(traces, t, u, a);
            assert(x == y);
        } else if words.contains_pair(a, x) {
            let y = choose|y: real| supplied_override(lines, contexts, init, ns, a, y);
            assert(x == y);
        }
    }
    assert(grid_ideal_completion(lines, contexts, init, ns, after, words));
}

pub proof fn lemma_grid_ideal_unique(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, real>,
    other: Map<int, int>,
    more: Map<int, real>,
)
    requires
        grid_ideal_completion(lines, contexts, init, ns, after, words),
        grid_ideal_completion(lines, contexts, init, ns, other, more),
    ensures
        after == other,
        words == more,
{
    hide(supplied_override);
    lemma_grid_completion_unique(
        init.mem,
        after,
        other,
        isolated_traces(lines, contexts, init, ns),
    );
    assert forall|a: int| #[trigger]
        words.dom().contains(a) == more.dom().contains(a) && (words.dom().contains(a) ==> words[a]
            == more[a]) by {
        if words.dom().contains(a) {
            assert(words.contains_pair(a, words[a]) == more.contains_pair(a, words[a]));
        } else if more.dom().contains(a) {
            assert(words.contains_pair(a, more[a]) == more.contains_pair(a, more[a]));
        }
    }
    assert(words =~= more);
}

/// Even if the last store clears an override or writes the same bits, its
/// pre-step source determines the entire optional entry. No other thread can
/// supply any part of this word.
pub proof fn lemma_grid_ideal_writer(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, real>,
    t: int,
    a: int,
) -> (i: int)
    requires
        grid_ideal_completion(lines, contexts, init, ns, after, words),
        a % 4 == 0,
        thread_writes_byte(isolated_traces(lines, contexts, init, ns), t, a),
    ensures
        ({
            let traces = isolated_traces(lines, contexts, init, ns);
            &&& latest_store(traces, t, i, a)
            &&& traces[t][i].addr == a
            &&& traces[t][i].step_index < ns[t]
            &&& forall|u: int, j: int| #[trigger] latest_store(traces, u, j, a) ==> u == t && j == i
            &&& store_override(
                lines,
                contexts[t],
                spec_isolated_views(lines, contexts[t], init, ns[t]),
                traces[t][i],
                words.get(a),
            )
            &&& match ideal_after(lines, contexts[t], init, ns[t]) {
                Some(v) => v.words.get(a) == words.get(a),
                None => false,
            }
            &&& spec_bytes_initialized(after, a, 4)
            &&& forall|b: int| a <= b < a + 4 ==> #[trigger] after[b] == traces[t][i].bytes[b - a]
        }),
{
    hide(ideal_after);
    hide(spec_trace_ends);
    hide(spec_step);
    let traces = isolated_traces(lines, contexts, init, ns);
    assert(0 <= t < contexts.len());
    assert(ideal_after(lines, contexts[t], init, ns[t]) is Some);
    let v = ideal_after(lines, contexts[t], init, ns[t])->Some_0;
    let last = lemma_isolated_override(lines, contexts, init, ns, t, a, v);
    assert(last is Some);
    let i = last->Some_0;
    if words.dom().contains(a) {
        assert(words.contains_pair(a, words[a]));
        let u = lemma_supplier(lines, contexts, init, ns, a, words[a]);
        lemma_unique_writing_thread(traces, t, u, a);
    } else if v.words.dom().contains(a) {
        assert(supplied_override(lines, contexts, init, ns, a, v.words[a]));
        assert(words.contains_pair(a, v.words[a]));
    }
    assert(v.words.get(a) == words.get(a));
    assert forall|u: int, j: int| #[trigger] latest_store(traces, u, j, a) implies u == t && j
        == i by {
        lemma_writer_exclusive(traces, t, i, u, j, a);
    }
    lemma_word_accesses(lines, contexts[t], init, ns[t], a);
    assert forall|b: int| a <= b < a + 4 implies #[trigger] after.dom().contains(b) && after[b]
        == traces[t][i].bytes[b - a] by {
        assert(latest_store(traces, t, i, b));
        assert(thread_writes_byte(traces, t, b));
        assert(grid_byte_effect(init.mem, after, traces, b));
    }
    reveal_with_fuel(spec_bytes_initialized, 5);
    i
}

/// Unwritten words keep both their input bytes and any holes. An absent or
/// nonfinite input does not acquire a value through the merge.
pub proof fn lemma_grid_ideal_unwritten(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, real>,
    a: int,
)
    requires
        grid_ideal_completion(lines, contexts, init, ns, after, words),
        a % 4 == 0,
        !(exists|t: int| thread_writes_byte(isolated_traces(lines, contexts, init, ns), t, a)),
    ensures
        !words.dom().contains(a),
        forall|b: int| a <= b < a + 4 ==> #[trigger] byte_unchanged(init.mem, after, b),
        ideal_word(ThreadState { mem: after, ..init }, IdealValues { words, ..empty_ideal() }, a)
            == ideal_word(init, empty_ideal(), a),
{
    hide(ideal_f32);
    hide(spec_trace_ends);
    if words.dom().contains(a) {
        assert(words.contains_pair(a, words[a]));
        let u = lemma_supplier(lines, contexts, init, ns, a, words[a]);
    }
    let traces = isolated_traces(lines, contexts, init, ns);
    assert forall|b: int| a <= b < a + 4 implies #[trigger] byte_unchanged(init.mem, after, b) by {
        assert(grid_byte_effect(init.mem, after, traces, b));
        if exists|t: int| thread_writes_byte(traces, t, b) {
            let t = choose|t: int| thread_writes_byte(traces, t, b);
            let j = choose|j: int|
                occurrence(traces, t, j) && writes_byte(#[trigger] traces[t][j], b);
            lemma_word_accesses(lines, contexts[t], init, ns[t], a);
            assert(traces[t][j].addr == a);
            assert(thread_writes_byte(traces, t, a));
        }
    }
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(byte_unchanged(init.mem, after, a));
    assert(byte_unchanged(init.mem, after, a + 1));
    assert(byte_unchanged(init.mem, after, a + 2));
    assert(byte_unchanged(init.mem, after, a + 3));
}

/// An observation only uses the common pointer binding, completed memory and
/// sparse word map. In particular there is no grid-wide register file.
proof fn lemma_image_inputs(
    s: &OpSpec,
    inp: &InputState,
    ctx: ThreadContext,
    other: ThreadContext,
    state: ThreadState,
    end: ThreadState,
    v: IdealValues,
    w: IdealValues,
)
    requires
        ctx.params_u64 == other.params_u64,
        state.mem == end.mem,
        v.words == w.words,
    ensures
        ideal_image_matches(s, inp, ctx, state, v) == ideal_image_matches(s, inp, other, end, w),
{
    hide(eval_expr);
    hide(ideal_f32);
    hide(reference_value_defined);
    hide(value_to_number);
    hide(spec_load_u32_le);
}

/// The existential in the output obligation cannot select a different image.
pub proof fn lemma_grid_ideal_comparison(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, real>,
)
    requires
        contexts.len() > 0,
        grid_ideal_completion(lines, contexts, init, ns, after, words),
    ensures
        grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after) == ideal_image_matches(
            s,
            inp,
            contexts[0],
            ThreadState { mem: after, ..init },
            IdealValues { words, ..empty_ideal() },
        ),
{
    hide(ideal_image_matches);
    hide(grid_ideal_completion);
    if grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after) {
        let other = choose|other: Map<int, real>|
            {
                &&& #[trigger] grid_ideal_completion(lines, contexts, init, ns, after, other)
                &&& ideal_image_matches(
                    s,
                    inp,
                    contexts[0],
                    ThreadState { mem: after, ..init },
                    IdealValues { words: other, ..empty_ideal() },
                )
            };
        lemma_grid_ideal_unique(lines, contexts, init, ns, after, words, after, other);
    }
}

/// Transport introduces no local overrides, so the completed bytes alone
/// determine the algebraic comparison. Bitwise checks remain separate.
pub proof fn lemma_grid_transport_outputs_match(
    s: &OpSpec,
    inp: &InputState,
    params: Seq<CoreParamDecl>,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
)
    requires
        transport_lines(lines),
        contexts.len() > 0,
        isolated_returns(lines, contexts, init, ns),
        f32_binding(s, inp, params, contexts[0], init.mem),
        grid_completion(init.mem, after, isolated_traces(lines, contexts, init, ns)),
        forall|b: u32, pos: Shape| #[trigger]
            f32_cell(s, inp, b, pos) ==> spec_bytes_initialized(
                after,
                f32_address(contexts[0], b, pos),
                4,
            ),
    ensures
        ({
            let traces = isolated_traces(lines, contexts, init, ns);
            let exec = grid_f32_observation(s, inp, contexts[0], after, traces, Storage::F32);
            grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after)
                == f32_transport_algebraic(s, inp, &exec)
        }),
{
    hide(f32_binding);
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(grid_completion);
    hide(ideal_image_matches);
    hide(f32_transport_algebraic);
    assert forall|t: int| 0 <= t < contexts.len() implies #[trigger] ideal_after(
        lines,
        contexts[t],
        init,
        ns[t],
    ) == Some(empty_ideal()) by {
        let ctx = contexts[t];
        let n = ns[t];
        let state = spec_trace_state_after(lines, ctx, init, n);
        lemma_trace_successful_prefix(lines, ctx, init, n, StepOutcome::Terminated(state));
        lemma_transport_shadow_agrees(lines, ctx, init, n);
    }
    let words = empty_ideal().words;
    assert(grid_ideal_completion(lines, contexts, init, ns, after, words));
    lemma_grid_ideal_comparison(s, inp, lines, contexts, init, ns, after, words);
    lemma_transport_image_matches(
        s,
        inp,
        params,
        contexts[0],
        init.mem,
        ThreadState { mem: after, ..init },
        grid_events(isolated_traces(lines, contexts, init, ns)),
    );
}

/// Each context stays paired with its successful prefix length. Multiplicities
/// need not agree for this image theorem (unlike a coverage theorem).
pub open spec fn includes_runs(
    contexts: Seq<ThreadContext>,
    ns: Seq<nat>,
    other: Seq<ThreadContext>,
    ms: Seq<nat>,
) -> bool {
    forall|u: int|
        0 <= u < other.len() ==> exists|t: int|
            0 <= t < contexts.len() && #[trigger] contexts[t] == #[trigger] other[u] && ns[t]
                == ms[u]
}

proof fn lemma_run_inclusion(
    lines: Seq<FlatPtxLine>,
    init: ThreadState,
    contexts: Seq<ThreadContext>,
    ns: Seq<nat>,
    other: Seq<ThreadContext>,
    ms: Seq<nat>,
)
    requires
        contexts.len() == ns.len(),
        other.len() == ms.len(),
        includes_runs(contexts, ns, other, ms),
    ensures
        ({
            let traces = isolated_traces(lines, contexts, init, ns);
            let locals = isolated_traces(lines, other, init, ms);
            &&& forall|local: Seq<MemoryEvent>| #[trigger]
                locals.contains(local) ==> traces.contains(local)
            &&& defined_folds(lines, contexts, init, ns) ==> defined_folds(lines, other, init, ms)
            &&& forall|a: int, x: real| #[trigger]
                supplied_override(lines, other, init, ms, a, x) ==> supplied_override(
                    lines,
                    contexts,
                    init,
                    ns,
                    a,
                    x,
                )
        }),
{
    hide(ideal_after);
    let traces = isolated_traces(lines, contexts, init, ns);
    let locals = isolated_traces(lines, other, init, ms);
    assert forall|u: int| 0 <= u < other.len() implies {
        let ctx = #[trigger] other[u];
        &&& traces.contains(locals[u])
        &&& defined_folds(lines, contexts, init, ns) ==> ideal_after(
            lines,
            ctx,
            init,
            ms[u],
        ) is Some
    } by {
        let t = choose|t: int|
            0 <= t < contexts.len() && #[trigger] contexts[t] == other[u] && ns[t] == ms[u];
        assert(traces[t] == locals[u]);
    }
    assert forall|local: Seq<MemoryEvent>| #[trigger]
        locals.contains(local) implies traces.contains(local) by {
        let u = choose|u: int| 0 <= u < locals.len() && #[trigger] locals[u] == local;
        assert(traces.contains(locals[u]));
    }
    assert forall|a: int, x: real| #[trigger]
        supplied_override(lines, other, init, ms, a, x) implies supplied_override(
        lines,
        contexts,
        init,
        ns,
        a,
        x,
    ) by {
        let u = choose|u: int|
            0 <= u < other.len() && match #[trigger] ideal_after(lines, other[u], init, ms[u]) {
                Some(v) => v.words.contains_pair(a, x),
                None => false,
            };
        let t = choose|t: int|
            0 <= t < contexts.len() && #[trigger] contexts[t] == other[u] && ns[t] == ms[u];
        assert(ideal_after(lines, contexts[t], init, ns[t]) == ideal_after(
            lines,
            other[u],
            init,
            ms[u],
        ));
    }
}

/// Reindexing preserves the physical bytes, the full override map and the
/// independent formula comparison, not just the set of written addresses.
pub proof fn lemma_grid_ideal_reordered(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    after: Map<int, int>,
    words: Map<int, real>,
    other: Seq<ThreadContext>,
    ms: Seq<nat>,
)
    requires
        grid_ideal_completion(lines, contexts, init, ns, after, words),
        includes_runs(contexts, ns, other, ms),
        includes_runs(other, ms, contexts, ns),
        isolated_returns(lines, other, init, ms),
        conflict_free(isolated_traces(lines, other, init, ms)),
    ensures
        grid_ideal_completion(lines, other, init, ms, after, words),
        grid_ideal_outputs_match(s, inp, lines, contexts, init, ns, after)
            == grid_ideal_outputs_match(s, inp, lines, other, init, ms, after),
{
    hide(ideal_image_matches);
    hide(supplied_override);
    hide(spec_trace_ends);
    lemma_run_inclusion(lines, init, contexts, ns, other, ms);
    lemma_run_inclusion(lines, init, other, ms, contexts, ns);
    lemma_grid_completion_reordered(
        init.mem,
        after,
        isolated_traces(lines, contexts, init, ns),
        isolated_traces(lines, other, init, ms),
    );
    assert(grid_ideal_completion(lines, other, init, ms, after, words));
    if other.len() > 0 {
        let t = choose|t: int|
            0 <= t < contexts.len() && #[trigger] contexts[t] == other[0] && ns[t] == ms[0];
        assert(contexts[t].params_u64 == contexts[0].params_u64);
        let end = ThreadState { mem: after, ..init };
        let v = IdealValues { words, ..empty_ideal() };
        lemma_grid_ideal_comparison(s, inp, lines, contexts, init, ns, after, words);
        lemma_grid_ideal_comparison(s, inp, lines, other, init, ms, after, words);
        lemma_image_inputs(s, inp, contexts[0], other[0], end, end, v, v);
    } else if contexts.len() > 0 {
        assert(exists|u: int|
            0 <= u < other.len() && #[trigger] other[u] == contexts[0] && ms[u] == ns[0]);
    }
}

/// This reduction assumes only physical return, not ideal definedness or F32
/// coverage. The undefined case rejects in either mode.
pub proof fn lemma_singleton_ideal(
    s: &OpSpec,
    inp: &InputState,
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    init: ThreadState,
    n: nat,
)
    requires
        spec_trace_ends(
            lines,
            ctx,
            init,
            n,
            StepOutcome::Terminated(spec_trace_state_after(lines, ctx, init, n)),
        ),
    ensures
        ({
            let after = spec_trace_state_after(lines, ctx, init, n).mem;
            &&& grid_completion(init.mem, after, isolated_traces(lines, seq![ctx], init, seq![n]))
            &&& match ideal_after(lines, ctx, init, n) {
                Some(v) => grid_ideal_completion(lines, seq![ctx], init, seq![n], after, v.words),
                None => forall|words: Map<int, real>|
                    !#[trigger] grid_ideal_completion(
                        lines,
                        seq![ctx],
                        init,
                        seq![n],
                        after,
                        words,
                    ),
            }
            &&& grid_ideal_outputs_match(s, inp, lines, seq![ctx], init, seq![n], after)
                == ideal_outputs_match(s, inp, lines, ctx, init, n)
        }),
{
    hide(spec_trace_ends);
    hide(ideal_after);
    hide(ideal_image_matches);
    lemma_singleton_completion(s, inp, lines, ctx, init, n, Storage::F32);
    let end = spec_trace_state_after(lines, ctx, init, n);
    let after = end.mem;
    if let Some(v) = ideal_after(lines, ctx, init, n) {
        assert(grid_ideal_completion(lines, seq![ctx], init, seq![n], after, v.words));
        lemma_grid_ideal_comparison(s, inp, lines, seq![ctx], init, seq![n], after, v.words);
        lemma_image_inputs(
            s,
            inp,
            ctx,
            ctx,
            end,
            ThreadState { mem: after, ..init },
            v,
            IdealValues { words: v.words, ..empty_ideal() },
        );
    } else {
        assert(!defined_folds(lines, seq![ctx], init, seq![n]));
    }
}

} // verus!
