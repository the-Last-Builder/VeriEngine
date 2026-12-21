//! Verified proof lemmas for `warp_rounds` declarative specifications.
pub mod rounds {
    use verikernel_model::fragments::*;
    use verikernel_model::ideal::*;
    use verikernel_model::ir::*;
    use verikernel_model::operational::*;
    use verikernel_model::warp::rounds::*;
    use verikernel_model::warp::shuffle::*;
    use verikernel_model::warp::*;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::Storage;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_zero(lines: Seq<FlatPtxLine>, contexts: Seq<ThreadContext>, init: ThreadState)
    requires
        participants(contexts),
    ensures
        prefix(lines, contexts, init, 0, start(init)),
{
    assert(path(lines, contexts, init, 0, seq![start(init)]));
}

pub proof fn lemma_next(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    pre: WarpState,
    post: WarpState,
)
    requires
        prefix(lines, contexts, init, n, pre),
        ordinary(lines, contexts, n, pre, post) || collective(lines, pre, post),
    ensures
        prefix(lines, contexts, init, n + 1, post),
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(shuffle_step);
    hide(ideal_shuffle_step);
    let states = choose|s: Seq<WarpState>| #[trigger]
        path(lines, contexts, init, n, s) && s[n as int] == pre;
    let extended = states.push(post);
    assert forall|i: int| 0 <= i < n + 1 implies {
        let a = #[trigger] extended[i];
        let b = extended[i + 1];
        ordinary(lines, contexts, i as nat, a, b) || collective(lines, a, b)
    } by {
        assert(extended[i] == states[i]);
        if i < n {
            assert(extended[i + 1] == states[i + 1]);
        }
    }
    assert(path(lines, contexts, init, n + 1, extended));
}

} // verus!
}

pub mod memory {
    use crate::model_proofs::effects::core::*;
    use crate::model_proofs::ideal::views::*;
    use crate::model_proofs::operational::core::*;
    use crate::model_proofs::warp::shuffle::*;
    use verikernel_model::effects::*;
    use verikernel_model::footprint::*;
    use verikernel_model::fragments::*;
    use verikernel_model::global_effects::*;
    use verikernel_model::ideal::views::*;
    use verikernel_model::ideal::*;
    use verikernel_model::interference::*;
    use verikernel_model::ir::*;
    use verikernel_model::operational::*;
    use verikernel_model::warp::rounds::memory::*;
    use verikernel_model::warp::rounds::*;
    use verikernel_model::warp::shuffle::*;
    use verikernel_model::warp::*;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::Storage;
    use vstd::prelude::*;

    verus! {

pub(crate) proof fn lemma_append_suffix(prior: Seq<MemoryEvent>, e: MemoryEvent, a: int, lo: int)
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
pub(crate) proof fn lemma_append_byte(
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

pub(crate) proof fn lemma_append_event(prior: Seq<MemoryEvent>, e: MemoryEvent)
    requires
        lane_events(prior, e.step_index),
        valid_event_data(e),
        (e.width == 2 && e.addr % 2 == 0) || (e.width == 4 && e.addr % 4 == 0) || (e.width == 8
            && e.addr % 8 == 0),
    ensures
        lane_events(prior.push(e), e.step_index + 1),
{
    let events = prior.push(e);
    assert forall|i: int| 0 <= i < events.len() implies {
        let f = #[trigger] events[i];
        &&& valid_event_data(f)
        &&& (f.width == 2 && f.addr % 2 == 0) || (f.width == 4 && f.addr % 4 == 0) || (f.width == 8
            && f.addr % 8 == 0)
        &&& f.step_index < e.step_index + 1
        &&& forall|j: int| i < j < events.len() ==> f.step_index < #[trigger] events[j].step_index
    } by {
        if i < prior.len() {
            assert(events[i] == prior[i]);
            assert forall|j: int| i < j < events.len() implies events[i].step_index
                < #[trigger] events[j].step_index by {
                if j < prior.len() {
                    assert(events[j] == prior[j]);
                }
            }
        }
    }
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
            &&& full(end) && spec_state_well_formed(end.threads[l])
            &&& trace_byte_effect(init.mem, end.threads[l].mem, end.traces[l], a)
            &&& lane_events(end.traces[l], n)
            &&& cell::last_start(end.traces[l], a, last)
            &&& match last {
                None => !end.ideals[l].words.dom().contains(a),
                Some(i) => history_store_source(
                    lines,
                    contexts,
                    states,
                    l,
                    i,
                    end.traces[l][i],
                    end.ideals[l].words.get(a),
                ),
            }
        }),
    decreases n,
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(history_store_source);
    hide(store_provenance);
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
                lemma_append_event(prior, e);
                crate::model_proofs::global_effects::cell::lemma_append(prior, a, last, e);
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
                    if let Some(i) = last {
                        assert(events[i] == prior[i]);
                    }
                    last
                }
            } else {
                last
            }
        }
    }
}

pub(crate) proof fn lemma_collective_transparent(
    lines: Seq<FlatPtxLine>,
    pre: WarpState,
    post: WarpState,
)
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

pub(crate) proof fn lemma_path_history(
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
        lane_events(end.traces[l], n),
        cell::last_start(end.traces[l], a, last),
        match last {
            None => !end.ideals[l].words.dom().contains(a),
            Some(i) => store_source(
                lines,
                contexts,
                init,
                l,
                end.traces[l][i],
                end.ideals[l].words.get(a),
            ),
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
            0 <= l < 32 && #[trigger] end.ideals[l].words.dom().contains(a) ==> thread_writes_byte(
                end.traces,
                l,
                a,
            ),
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
        0 <= l < 32 && #[trigger] end.ideals[l].words.dom().contains(a) implies thread_writes_byte(
        end.traces,
        l,
        a,
    ) by {
        let last = lemma_lane_memory(lines, contexts, init, n, end, l, a);
        assert(last is Some);
        assert(writes_byte(end.traces[l][last->Some_0], a));
    }
}

} // verus!
}

pub mod words {
    use verikernel_model::fragments::*;
    use verikernel_model::ideal::*;
    use verikernel_model::ir::*;
    use verikernel_model::operational::*;
    use verikernel_model::warp::rounds::words::*;
    use verikernel_model::warp::rounds::*;
    use verikernel_model::warp::shuffle::*;
    use verikernel_model::warp::*;
    use verimath_model::analysis::Cut;
    use verimath_model::opspec::Storage;
    use vstd::prelude::*;

    verus! {

pub proof fn lemma_half(line: FlatPtxLine, s: ThreadState, v: Packed, id: u32, h: int)
    requires
        0 <= h < 2,
    ensures
        transfer(line, s, v).get((id, h)) == match origin(line, s, id) {
            Some(r) => v.get((r, h)),
            None => None,
        },
{
    assert(h == 0 || h == 1);
}

/// Every half transmitted through a successful ordinary step has exactly
/// the physical source word selected at that step. No test of post-state
/// equality is used to decide whether to preserve an old equation.
pub proof fn lemma_word_source(
    lines: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    s: ThreadState,
    t: ThreadState,
    id: u32,
    r: u32,
)
    requires
        spec_step(lines, ctx, s) == StepOutcome::Next(t),
        origin(lines[s.pc as int], s, id) == Some(r),
    ensures
        spec_current_r(t, Reg32 { id }) == spec_current_r(s, Reg32 { id: r }),
{
    hide(spec_load_global_f32);
    hide(verikernel_model::operational::scalar::spec_scalar_word);
    if let FlatPtxLine::Inst { inst } = lines[s.pc as int] {
        match inst {
            KernelInst::MovU32 { dst_r, src_u32 } => {},
            KernelInst::SelpU32 { dst_r, a_u32, b_u32, pred } => {},
            _ => {
                assert(id == r);
            },
        }
    }
}

} // verus!
}
