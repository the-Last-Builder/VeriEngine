//! One byte image and one sparse ideal overlay for the same reached warps.
use super::*;
use crate::visibility::*;
use crate::warp::rounds::memory::*;

verus! {

/// Project a flat thread back to its actual lane. Event indices remain local;
/// the round bound belongs to the group, not to the flattened thread.
pub proof fn lemma_lane_frame(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    t: int,
    a: int,
) -> (last: Option<int>)
    requires
        family(lines, contexts, init, ns, ends),
        spec_state_well_formed(init),
        0 <= t < 32 * ends.len(),
    ensures
        ({
            let g = t / 32;
            let l = t % 32;
            let events = traces(ends)[t];
            &&& 0 <= g < ends.len() && 0 <= l < 32
            &&& rounds::full(ends[g])
            &&& members(contexts, g)[l] == contexts[t]
            &&& spec_state_well_formed(ends[g].threads[l])
            &&& forall|b: int| #[trigger]
                trace_byte_effect(init.mem, ends[g].threads[l].mem, events, b)
            &&& forall|i: int|
                0 <= i < events.len() ==> {
                    let e = #[trigger] events[i];
                    &&& valid_event_data(e)
                    &&& e.width == 4 && e.addr % 4 == 0 && e.step_index < ns[g]
                }
            &&& lane_ideal(ends, t).words.dom().contains(a) ==> a % 4 == 0 && thread_writes_byte(
                traces(ends),
                t,
                a,
            )
            &&& match last {
                None => a % 4 == 0 ==> !thread_writes_byte(traces(ends), t, a),
                Some(i) => {
                    &&& latest_store(traces(ends), t, i, a)
                    &&& f32_store_at(events, i, a)
                    &&& store_source(
                        lines,
                        members(contexts, g),
                        init,
                        l,
                        events[i],
                        lane_ideal(ends, t).words.get(a),
                    )
                },
            }
        }),
{
    hide(trace_byte_effect);
    hide(store_source);
    let g = t / 32;
    let l = t % 32;
    lemma_fundamental_div_mod(t, 32);
    assert(0 <= g < ends.len());
    assert(rounds::returned(lines, members(contexts, g), init, ns[g], ends[g]));
    lemma_prefix_memory(lines, members(contexts, g), init, ns[g], ends[g]);
    let last = lemma_lane_memory(lines, members(contexts, g), init, ns[g], ends[g], l, a);
    assert(traces(ends)[t] == ends[g].traces[l]);
    if lane_ideal(ends, t).words.dom().contains(a) {
        assert(thread_writes_byte(ends[g].traces, l, a));
    }
    last
}

/// The lane-local facts needed to merge global images. The history producing
/// each endpoint and the proof of conflict freedom are separate obligations.
pub open spec fn framed(init: ThreadState, ns: Seq<nat>, ends: Seq<WarpState>) -> bool {
    let ts = traces(ends);
    &&& spec_state_well_formed(init)
    &&& 0 < ends.len() == ns.len()
    &&& forall|g: int| 0 <= g < ends.len() ==> rounds::full(#[trigger] ends[g])
    &&& forall|g: int, l: int|
        0 <= g < ends.len() && 0 <= l < 32 ==> spec_state_well_formed(#[trigger] ends[g].threads[l])
    &&& forall|t: int, a: int|
        0 <= t < ts.len() ==> #[trigger] trace_byte_effect(
            init.mem,
            ends[t / 32].threads[t % 32].mem,
            ts[t],
            a,
        )
    &&& forall|t: int, i: int|
        occurrence(ts, t, i) ==> {
            let e = #[trigger] ts[t][i];
            &&& valid_event_data(e)
            &&& e.width == 4 && e.addr % 4 == 0 && e.step_index < ns[t / 32]
        }
    &&& forall|t: int, a: int|
        0 <= t < ts.len() && #[trigger] lane_ideal(ends, t).words.dom().contains(a) ==> a % 4 == 0
            && thread_writes_byte(ts, t, a)
    &&& forall|t: int, a: int|
        a % 4 == 0 && #[trigger] thread_writes_byte(ts, t, a) ==> exists|i: int| #[trigger]
            latest_store(ts, t, i, a) && f32_store_at(ts[t], i, a)
}

pub proof fn lemma_framed(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
)
    requires
        family(lines, contexts, init, ns, ends),
        spec_state_well_formed(init),
    ensures
        framed(init, ns, ends),
{
    hide(trace_byte_effect);
    hide(store_source);
    let ts = traces(ends);
    assert forall|g: int, l: int| 0 <= g < ends.len() && 0 <= l < 32 implies spec_state_well_formed(
        #[trigger] ends[g].threads[l],
    ) by {
        lemma_fundamental_div_mod_converse(32 * g + l, 32, g, l);
        lemma_lane_frame(lines, contexts, init, ns, ends, 32 * g + l, 0);
    }
    assert forall|t: int, a: int| 0 <= t < ts.len() implies #[trigger] trace_byte_effect(
        init.mem,
        ends[t / 32].threads[t % 32].mem,
        ts[t],
        a,
    ) by {
        lemma_lane_frame(lines, contexts, init, ns, ends, t, a);
    }
    assert forall|t: int, i: int| occurrence(ts, t, i) implies {
        let e = #[trigger] ts[t][i];
        &&& valid_event_data(e)
        &&& e.width == 4 && e.addr % 4 == 0 && e.step_index < ns[t / 32]
    } by {
        lemma_lane_frame(lines, contexts, init, ns, ends, t, 0);
    }
    assert forall|t: int, a: int|
        0 <= t < ts.len() && #[trigger] lane_ideal(ends, t).words.dom().contains(a) implies a % 4
        == 0 && thread_writes_byte(ts, t, a) by {
        lemma_lane_frame(lines, contexts, init, ns, ends, t, a);
    }
    assert forall|t: int, a: int|
        a % 4 == 0 && #[trigger] thread_writes_byte(ts, t, a) implies exists|i: int| #[trigger]
        latest_store(ts, t, i, a) && f32_store_at(ts[t], i, a) by {
        let last = lemma_lane_frame(lines, contexts, init, ns, ends, t, a);
        assert(last is Some);
        assert(latest_store(ts, t, last->Some_0, a));
    }
}

proof fn lemma_supplier(
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    a: int,
    x: real,
) -> (t: int)
    requires
        framed(init, ns, ends),
        supplied(ends, a, x),
    ensures
        0 <= t < 32 * ends.len(),
        a % 4 == 0,
        thread_writes_byte(traces(ends), t, a),
        lane_ideal(ends, t).words.contains_pair(a, x),
{
    let t = choose|t: int|
        0 <= t < ends.len() * 32 && (#[trigger] lane_ideal(ends, t)).words.contains_pair(a, x);
    assert(lane_ideal(ends, t).words.dom().contains(a));
    t
}

/// The physical domain bounds the union: every supplied ideal entry has a
/// real store. Conflict freedom forces any two suppliers to be the same lane.
pub proof fn lemma_completion(init: ThreadState, ns: Seq<nat>, ends: Seq<WarpState>) -> (pair: (
    Map<int, int>,
    Map<int, real>,
))
    requires
        framed(init, ns, ends),
        conflict_free(traces(ends)),
    ensures
        grid_completion(init.mem, pair.0, traces(ends)),
        merged_words(ends, pair.1),
{
    hide(trace_byte_effect);
    let ts = traces(ends);
    lemma_grid_completion_exists(init.mem, ts);
    let after = choose|after: Map<int, int>| grid_completion(init.mem, after, ts);
    let words = Map::new(
        after.dom().filter(|a: int| exists|x: real| supplied(ends, a, x)),
        |a: int| choose|x: real| supplied(ends, a, x),
    );
    assert forall|a: int, x: real| #[trigger]
        words.contains_pair(a, x) <==> supplied(ends, a, x) by {
        if supplied(ends, a, x) {
            let t = lemma_supplier(init, ns, ends, a, x);
            assert(grid_byte_effect(init.mem, after, ts, a));
            assert(words.dom().contains(a));
            let y = choose|y: real| supplied(ends, a, y);
            let u = lemma_supplier(init, ns, ends, a, y);
            lemma_unique_writing_thread(ts, t, u, a);
            assert(x == y);
        } else if words.contains_pair(a, x) {
            let y = choose|y: real| supplied(ends, a, y);
            assert(x == y);
        }
    }
    (after, words)
}

pub proof fn lemma_completion_unique(
    init: ThreadState,
    ends: Seq<WarpState>,
    after: Map<int, int>,
    words: Map<int, real>,
    other: Map<int, int>,
    more: Map<int, real>,
)
    requires
        grid_completion(init.mem, after, traces(ends)),
        grid_completion(init.mem, other, traces(ends)),
        merged_words(ends, words),
        merged_words(ends, more),
    ensures
        after == other,
        words == more,
{
    hide(supplied);
    lemma_grid_completion_unique(init.mem, after, other, traces(ends));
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

// With aligned word accesses the latest writer at a is latest at every byte.
// Both images therefore satisfy the same lane-local byte effect.
proof fn lemma_writer_bytes(
    before: Map<int, int>,
    mem: Map<int, int>,
    after: Map<int, int>,
    ts: Seq<Seq<MemoryEvent>>,
    t: int,
    i: int,
    a: int,
)
    requires
        grid_completion(before, after, ts),
        a % 4 == 0,
        latest_store(ts, t, i, a),
        f32_store_at(ts[t], i, a),
        forall|j: int|
            0 <= j < ts[t].len() ==> {
                let e = #[trigger] ts[t][j];
                e.width == 4 && e.addr % 4 == 0
            },
        forall|b: int| #[trigger] trace_byte_effect(before, mem, ts[t], b),
    ensures
        forall|b: int| a <= b < a + 4 ==> #[trigger] after[b] == ts[t][i].bytes[b - a],
        spec_bytes_initialized(after, a, 4),
        spec_bytes_initialized(mem, a, 4),
        spec_load_u32_le(after, a) == spec_load_u32_le(mem, a),
{
    assert forall|b: int|
        #![trigger after[b]]
        #![trigger after.dom().contains(b)]
        #![trigger mem.dom().contains(b)]
        a <= b < a + 4 implies {
        &&& after.dom().contains(b) && mem.dom().contains(b)
        &&& after[b] == ts[t][i].bytes[b - a]
        &&& mem[b] == after[b]
    } by {
        assert forall|j: int| i < j < ts[t].len() implies !writes_byte(#[trigger] ts[t][j], b) by {
            assert(ts[t][j].addr % 4 == 0);
        }
        assert(latest_store(ts, t, i, b));
        assert(thread_writes_byte(ts, t, b));
        assert(grid_byte_effect(before, after, ts, b));
        assert(after[b] == ts[t][i].bytes[b - a]);
        assert(trace_byte_effect(before, after, ts[t], b));
        lemma_trace_byte_functional(before, mem, after, ts[t], b);
    }
    reveal_with_fuel(spec_bytes_initialized, 5);
}

/// The last store, not necessarily the first witness of a write, determines
/// all four bytes and the optional override. None clears any earlier override.
pub open spec fn writer_image(
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    after: Map<int, int>,
    words: Map<int, real>,
    t: int,
    i: int,
    a: int,
) -> bool {
    let ts = traces(ends);
    let end = ends[t / 32].threads[t % 32];
    &&& latest_store(ts, t, i, a)
    &&& f32_store_at(ts[t], i, a)
    &&& ts[t][i].step_index < ns[t / 32]
    &&& forall|u: int, j: int| #[trigger] latest_store(ts, u, j, a) ==> u == t && j == i
    &&& lane_ideal(ends, t).words.get(a) == words.get(a)
    &&& forall|b: int| a <= b < a + 4 ==> #[trigger] after[b] == ts[t][i].bytes[b - a]
    &&& spec_bytes_initialized(after, a, 4)
    &&& spec_bytes_initialized(end.mem, a, 4)
    &&& spec_load_u32_le(after, a) == spec_load_u32_le(end.mem, a)
    &&& ideal_word(ThreadState { mem: after, ..init }, IdealValues { words, ..empty_ideal() }, a)
        == ideal_word(end, lane_ideal(ends, t), a)
}

pub proof fn lemma_framed_writer(
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    after: Map<int, int>,
    words: Map<int, real>,
    t: int,
    a: int,
) -> (i: int)
    requires
        framed(init, ns, ends),
        grid_completion(init.mem, after, traces(ends)),
        merged_words(ends, words),
        a % 4 == 0,
        thread_writes_byte(traces(ends), t, a),
    ensures
        writer_image(init, ns, ends, after, words, t, i, a),
{
    hide(ideal_f32);
    hide(spec_load_u32_le);
    hide(spec_bytes_initialized);
    hide(trace_byte_effect);
    let ts = traces(ends);
    let g = t / 32;
    let l = t % 32;
    let mem = ends[g].threads[l].mem;
    let v = lane_ideal(ends, t);
    assert(0 <= t < ts.len());
    let i = choose|i: int| #[trigger] latest_store(ts, t, i, a) && f32_store_at(ts[t], i, a);
    assert forall|u: int, j: int| #[trigger] latest_store(ts, u, j, a) implies u == t && j == i by {
        lemma_writer_exclusive(ts, t, i, u, j, a);
    }
    if words.dom().contains(a) {
        assert(words.contains_pair(a, words[a]));
        let u = lemma_supplier(init, ns, ends, a, words[a]);
        lemma_unique_writing_thread(ts, t, u, a);
    } else if v.words.dom().contains(a) {
        assert(supplied(ends, a, v.words[a]));
        assert(words.contains_pair(a, v.words[a]));
    }
    assert(v.words.get(a) == words.get(a));
    lemma_writer_bytes(init.mem, mem, after, ts, t, i, a);
    i
}

/// Ordinary warp histories additionally identify the reached source snapshot
/// for the very same latest store that supplies the merged image.
pub proof fn lemma_writer(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    after: Map<int, int>,
    words: Map<int, real>,
    t: int,
    a: int,
) -> (i: int)
    requires
        family(lines, contexts, init, ns, ends),
        spec_state_well_formed(init),
        grid_completion(init.mem, after, traces(ends)),
        merged_words(ends, words),
        a % 4 == 0,
        thread_writes_byte(traces(ends), t, a),
    ensures
        writer_image(init, ns, ends, after, words, t, i, a),
        store_source(
            lines,
            members(contexts, t / 32),
            init,
            t % 32,
            traces(ends)[t][i],
            words.get(a),
        ),
{
    hide(rounds::returned);
    hide(store_source);
    hide(framed);
    lemma_framed(lines, contexts, init, ns, ends);
    let i = lemma_framed_writer(init, ns, ends, after, words, t, a);
    let last = lemma_lane_frame(lines, contexts, init, ns, ends, t, a);
    assert(last is Some);
    assert(latest_store(traces(ends), t, last->Some_0, a));
    assert(last->Some_0 == i);
    i
}

/// No store at an aligned address excludes overlap with the entire word.
/// Missing bytes stay missing and no lane can supply an ideal entry there.
pub proof fn lemma_unwritten(
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    after: Map<int, int>,
    words: Map<int, real>,
    a: int,
)
    requires
        framed(init, ns, ends),
        grid_completion(init.mem, after, traces(ends)),
        merged_words(ends, words),
        a % 4 == 0,
        !(exists|t: int| thread_writes_byte(traces(ends), t, a)),
    ensures
        !words.dom().contains(a),
        forall|b: int| a <= b < a + 4 ==> #[trigger] byte_unchanged(init.mem, after, b),
        ideal_word(ThreadState { mem: after, ..init }, IdealValues { words, ..empty_ideal() }, a)
            == ideal_word(init, empty_ideal(), a),
{
    hide(ideal_f32);
    hide(trace_byte_effect);
    if words.dom().contains(a) {
        assert(words.contains_pair(a, words[a]));
        lemma_supplier(init, ns, ends, a, words[a]);
    }
    let ts = traces(ends);
    assert forall|b: int| a <= b < a + 4 implies #[trigger] byte_unchanged(init.mem, after, b) by {
        assert(grid_byte_effect(init.mem, after, ts, b));
        if exists|t: int| thread_writes_byte(ts, t, b) {
            let t = choose|t: int| thread_writes_byte(ts, t, b);
            let j = choose|j: int| occurrence(ts, t, j) && writes_byte(#[trigger] ts[t][j], b);
            assert(ts[t][j].addr == a);
            assert(thread_writes_byte(ts, t, a));
        }
    }
    reveal_with_fuel(spec_bytes_initialized, 5);
    assert(byte_unchanged(init.mem, after, a));
    assert(byte_unchanged(init.mem, after, a + 1));
    assert(byte_unchanged(init.mem, after, a + 2));
    assert(byte_unchanged(init.mem, after, a + 3));
}

} // verus!
