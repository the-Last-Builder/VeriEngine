//! Lane-local global memory along a single history, before any conflict check or merge.
use super::*;
use crate::effects::*;
use crate::global_effects::*;
use crate::ideal::views::*;
use crate::interference::*;

verus! {

/// A frame for global memory only. It does not authorize the transition or
/// constrain the computation of registers, including their ideal values.
pub open spec fn transparent(pre: WarpState, post: WarpState) -> bool {
    &&& full(pre) && full(post)
    &&& post.traces == pre.traces
    &&& forall|l: int|
        0 <= l < 32 ==> {
            let t = #[trigger] post.threads[l];
            &&& spec_state_well_formed(t)
            &&& t.mem == pre.threads[l].mem
            &&& post.ideals[l].words == pre.ideals[l].words
        }
}

/// All transitions count toward the step index, even when no event is appended.
pub open spec fn history(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    states: Seq<WarpState>,
) -> bool {
    &&& states.len() > 0
    &&& states[0] == start(init)
    &&& forall|i: int|
        0 <= i && i + 1 < states.len() ==> {
            let pre = #[trigger] states[i];
            let post = states[i + 1];
            ordinary(lines, contexts, i as nat, pre, post) || transparent(pre, post)
        }
}

proof fn lemma_append_suffix(prior: Seq<MemoryEvent>, e: MemoryEvent, a: int, lo: int)
    requires
        !writes_byte(e, a),
        0 <= lo <= prior.len(),
        forall|j: int| lo <= j < prior.len() ==> !writes_byte(#[trigger] prior[j], a),
    ensures
        forall|j: int|
            lo <= j < prior.push(e).len() ==> !writes_byte(#[trigger] prior.push(e)[j], a),
{
    let events = prior.push(e);
    assert forall|j: int| lo <= j < events.len() implies !writes_byte(#[trigger] events[j], a) by {
        if j < prior.len() {
            assert(events[j] == prior[j]);
        }
    }
}

/// A round appends at the tail, unlike the head-first scalar trace recursion.
/// A covering store replaces the witness even if it writes the same byte.
proof fn lemma_append_byte(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    t: ThreadState,
    n: nat,
    initial: Map<int, int>,
    prior: Seq<MemoryEvent>,
    events: Seq<MemoryEvent>,
    a: int,
)
    requires
        spec_step(lines, ctx, s) == StepOutcome::Next(t),
        trace_byte_effect(initial, s.mem, prior, a),
        events == match spec_step_mem_event(lines, ctx, s, n) {
            Some(e) => prior.push(e),
            None => prior,
        },
    ensures
        trace_byte_effect(initial, t.mem, events, a),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_step_byte(lines, ctx, s, n, a);
    if let Some(e) = spec_step_mem_event(lines, ctx, s, n) {
        assert(events[prior.len() as int] == e);
        if writes_byte(e, a) {
            assert(t.mem[a] == events[prior.len() as int].bytes[a - e.addr]);
        } else if forall|i: int| 0 <= i < prior.len() ==> !writes_byte(#[trigger] prior[i], a) {
            lemma_append_suffix(prior, e, a, 0);
        } else {
            let i = choose|i: int|
                {
                    &&& 0 <= i < prior.len()
                    &&& writes_byte(#[trigger] prior[i], a)
                    &&& s.mem[a] == prior[i].bytes[a - prior[i].addr]
                    &&& forall|j: int| i < j < prior.len() ==> !writes_byte(#[trigger] prior[j], a)
                };
            assert(events[i] == prior[i]);
            lemma_append_suffix(prior, e, a, i + 1);
        }
    }
}

/// A plain register clears the override at the resolved address.
pub open spec fn store_source_at(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    pre: WarpState,
    l: int,
    e: MemoryEvent,
    value: Option<real>,
) -> bool {
    &&& 0 <= l < 32
    &&& e.is_write
    &&& spec_step_mem_event(lines, contexts[l], pre.threads[l], e.step_index) == Some(e)
    &&& spec_mem_event_fields(lines, contexts[l], pre.threads[l], e.step_index, e)
    &&& match lines[e.pc as int] {
        FlatPtxLine::Inst { inst: KernelInst::StGlobalF32 { val_f, .. } } => value
            == pre.ideals[l].regs.get(val_f.id),
        _ => false,
    }
}

/// The event at local trace index `i` was appended by this exact transition.
pub open spec fn history_store_source(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    states: Seq<WarpState>,
    l: int,
    i: int,
    e: MemoryEvent,
    value: Option<real>,
) -> bool {
    let k = e.step_index as int;
    &&& k + 1 < states.len()
    &&& ordinary(lines, contexts, e.step_index, states[k], states[k + 1])
    &&& store_source_at(lines, contexts, states[k], l, e, value)
    &&& i == states[k].traces[l].len()
    &&& states[k + 1].traces[l] == states[k].traces[l].push(e)
    &&& states[k + 1].ideals[l].words.get(e.addr) == value
}

/// Physical effects hold at every byte. The optional index identifies the last
/// store *starting* there, even when the stored source has no ideal override.
/// Alignment follows from the actual accesses, not a caller-provided footprint.
pub proof fn lemma_history_lane_memory(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    states: Seq<WarpState>,
    n: nat,
    l: int,
    a: int,
) -> (last: Option<int>)
    requires
        spec_state_well_formed(init),
        history(lines, contexts, init, states),
        n < states.len(),
        0 <= l < 32,
    ensures
        ({
            let end = states[n as int];
            &&& spec_state_well_formed(end.threads[l])
            &&& trace_byte_effect(init.mem, end.threads[l].mem, end.traces[l], a)
            &&& forall|i: int|
                0 <= i < end.traces[l].len() ==> {
                    let e = #[trigger] end.traces[l][i];
                    &&& valid_event_data(e)
                    &&& e.width == 4 && e.addr % 4 == 0 && e.step_index < n
                }
            &&& match last {
                None => !end.ideals[l].words.dom().contains(a) && (a % 4 == 0
                    ==> !thread_writes_byte(end.traces, l, a)),
                Some(i) => {
                    &&& a % 4 == 0
                    &&& f32_store_at(end.traces[l], i, a)
                    &&& latest_store(end.traces, l, i, a)
                    &&& history_store_source(
                        lines,
                        contexts,
                        states,
                        l,
                        i,
                        end.traces[l][i],
                        end.ideals[l].words.get(a),
                    )
                },
            }
        }),
    decreases n,
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(history_store_source);
    // Keep the same history throughout induction, exposing only the current
    // edge so that indexing a state cannot recursively unfold later edges.
    hide(history);
    let end = states[n as int];
    if n == 0 {
        assert(end == start(init)) by {
            reveal(history);
        }
        None
    } else {
        let k = (n - 1) as nat;
        let pre = states[k as int];
        let last = lemma_history_lane_memory(lines, contexts, init, states, k, l, a);
        assert(ordinary(lines, contexts, k, pre, end) || transparent(pre, end)) by {
            reveal(history);
        }
        if transparent(pre, end) {
            last
        } else {
            let ctx = contexts[l];
            let s = pre.threads[l];
            let prior = pre.traces[l];
            let events = end.traces[l];
            assert(spec_step(lines, ctx, s) == StepOutcome::Next(end.threads[l]));
            assert(s.pc < lines.len()) by {
                reveal(ideal_step);
            }
            lemma_step_result_well_formed(lines, ctx, s);
            lemma_append_byte(lines, ctx, s, end.threads[l], k, init.mem, prior, events, a);
            lemma_word_step(lines, ctx, s, k, a, pre.ideals[l], end.ideals[l]);
            if let Some(e) = spec_step_mem_event(lines, ctx, s, k) {
                let j = prior.len() as int;
                assert(events[j] == e);
                assert forall|i: int| 0 <= i < events.len() implies {
                    let f = #[trigger] events[i];
                    &&& valid_event_data(f)
                    &&& f.width == 4 && f.addr % 4 == 0 && f.step_index < n
                } by {
                    if i < j {
                        assert(events[i] == prior[i]);
                    }
                }
                if e.is_write && e.addr == a {
                    assert(history_store_source(
                        lines,
                        contexts,
                        states,
                        l,
                        j,
                        e,
                        end.ideals[l].words.get(a),
                    )) by {
                        reveal(history_store_source);
                    }
                    Some(j)
                } else {
                    // A different aligned word cannot overlap any part of this word.
                    assert(a % 4 == 0 ==> !writes_byte(e, a));
                    if let Some(i) = last {
                        assert(events[i] == prior[i]);
                        lemma_append_suffix(prior, e, a, i + 1);
                    } else if a % 4 == 0 {
                        lemma_append_suffix(prior, e, a, 0);
                    }
                    last
                }
            } else {
                last
            }
        }
    }
}

proof fn lemma_collective_transparent(lines: Seq<FlatPtxLine>, pre: WarpState, post: WarpState)
    requires
        collective(lines, pre, post),
    ensures
        transparent(pre, post),
{
    hide(shuffle_step);
    hide(ideal_shuffle_step);
    assert forall|l: int| 0 <= l < 32 implies {
        let t = #[trigger] post.threads[l];
        &&& spec_state_well_formed(t)
        &&& t.mem == pre.threads[l].mem
        &&& post.ideals[l].words == pre.ideals[l].words
    } by {
        lemma_shuffle_lane(lines, pre.threads, post.threads, l);
        lemma_ideal_shuffle_lane(lines, pre.threads, post.threads, pre.ideals, post.ideals, l);
    }
}

proof fn lemma_path_history(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    states: Seq<WarpState>,
)
    requires
        path(lines, contexts, init, n, states),
    ensures
        states.len() == n + 1,
        history(lines, contexts, init, states),
{
    hide(ordinary);
    hide(collective);
    hide(transparent);
    assert forall|i: int| 0 <= i && i + 1 < states.len() implies {
        let pre = #[trigger] states[i];
        let post = states[i + 1];
        ordinary(lines, contexts, i as nat, pre, post) || transparent(pre, post)
    } by {
        if collective(lines, states[i], states[i + 1]) {
            lemma_collective_transparent(lines, states[i], states[i + 1]);
        }
    }
}

/// The source of the last store is read from the reached joint snapshot, not
/// a scalar replay.
pub open spec fn store_source(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    l: int,
    e: MemoryEvent,
    value: Option<real>,
) -> bool {
    exists|pre: WarpState| #[trigger]
        prefix(lines, contexts, init, e.step_index, pre) && store_source_at(
            lines,
            contexts,
            pre,
            l,
            e,
            value,
        )
}

/// Project the history result to a reached prefix, cutting the same path at
/// the source step to recover the joint snapshot required by `store_source`.
pub proof fn lemma_lane_memory(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    end: WarpState,
    l: int,
    a: int,
) -> (last: Option<int>)
    requires
        spec_state_well_formed(init),
        prefix(lines, contexts, init, n, end),
        0 <= l < 32,
    ensures
        spec_state_well_formed(end.threads[l]),
        trace_byte_effect(init.mem, end.threads[l].mem, end.traces[l], a),
        forall|i: int|
            0 <= i < end.traces[l].len() ==> {
                let e = #[trigger] end.traces[l][i];
                &&& valid_event_data(e)
                &&& e.width == 4 && e.addr % 4 == 0 && e.step_index < n
            },
        match last {
            None => !end.ideals[l].words.dom().contains(a) && (a % 4 == 0 ==> !thread_writes_byte(
                end.traces,
                l,
                a,
            )),
            Some(i) => {
                &&& a % 4 == 0
                &&& f32_store_at(end.traces[l], i, a)
                &&& latest_store(end.traces, l, i, a)
                &&& store_source(
                    lines,
                    contexts,
                    init,
                    l,
                    end.traces[l][i],
                    end.ideals[l].words.get(a),
                )
            },
        },
{
    hide(path);
    hide(history);
    hide(store_source_at);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    let states = choose|s: Seq<WarpState>| #[trigger]
        path(lines, contexts, init, n, s) && s[n as int] == end;
    lemma_path_history(lines, contexts, init, n, states);
    let last = lemma_history_lane_memory(lines, contexts, init, states, n, l, a);
    if let Some(i) = last {
        let k = end.traces[l][i].step_index;
        let shorter = states.take(k as int + 1);
        assert(path(lines, contexts, init, k, shorter)) by {
            reveal(path);
        }
        assert(prefix(lines, contexts, init, k, states[k as int]));
    }
    last
}

/// One reached warp supplies all lane-local frames. This does not assert that
/// the lanes are conflict-free or that any one lane sees the completed image.
pub proof fn lemma_prefix_memory(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    end: WarpState,
)
    requires
        spec_state_well_formed(init),
        prefix(lines, contexts, init, n, end),
    ensures
        grid_event_data(end.traces),
        forall|l: int| 0 <= l < 32 ==> spec_state_well_formed(#[trigger] end.threads[l]),
        forall|l: int, a: int|
            0 <= l < 32 ==> #[trigger] trace_byte_effect(
                init.mem,
                end.threads[l].mem,
                end.traces[l],
                a,
            ),
        forall|l: int, a: int|
            0 <= l < 32 && #[trigger] end.ideals[l].words.dom().contains(a) ==> {
                &&& a % 4 == 0
                &&& thread_writes_byte(end.traces, l, a)
                &&& exists|i: int| #[trigger]
                    latest_store(end.traces, l, i, a) && f32_store_at(end.traces[l], i, a)
            },
{
    hide(trace_byte_effect);
    hide(store_source);
    assert forall|l: int| 0 <= l < 32 implies spec_state_well_formed(#[trigger] end.threads[l]) by {
        lemma_lane_memory(lines, contexts, init, n, end, l, 0);
    }
    assert forall|l: int, i: int| occurrence(end.traces, l, i) implies valid_event_data(
        #[trigger] end.traces[l][i],
    ) by {
        lemma_lane_memory(lines, contexts, init, n, end, l, 0);
    }
    assert forall|l: int, a: int| 0 <= l < 32 implies #[trigger] trace_byte_effect(
        init.mem,
        end.threads[l].mem,
        end.traces[l],
        a,
    ) by {
        lemma_lane_memory(lines, contexts, init, n, end, l, a);
    }
    assert forall|l: int, a: int|
        0 <= l < 32 && #[trigger] end.ideals[l].words.dom().contains(a) implies {
        &&& a % 4 == 0
        &&& thread_writes_byte(end.traces, l, a)
        &&& exists|i: int| #[trigger]
            latest_store(end.traces, l, i, a) && f32_store_at(end.traces[l], i, a)
    } by {
        let last = lemma_lane_memory(lines, contexts, init, n, end, l, a);
        assert(last is Some);
        assert(latest_store(end.traces, l, last->Some_0, a));
    }
}

} // verus!
