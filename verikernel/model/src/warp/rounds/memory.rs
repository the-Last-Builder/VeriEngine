//! Lane-local images at any reached round, before any inter-lane conflict check or merge.
use super::*;
use crate::effects::*;
use crate::global_effects::*;
use crate::ideal::views::*;
use crate::interference::*;

verus! {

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
            assert forall|j: int| 0 <= j < events.len() implies !writes_byte(
                #[trigger] events[j],
                a,
            ) by {
                if j < prior.len() {
                    assert(events[j] == prior[j]);
                }
            }
        } else {
            let i = choose|i: int|
                {
                    &&& 0 <= i < prior.len()
                    &&& writes_byte(#[trigger] prior[i], a)
                    &&& s.mem[a] == prior[i].bytes[a - prior[i].addr]
                    &&& forall|j: int| i < j < prior.len() ==> !writes_byte(#[trigger] prior[j], a)
                };
            assert(events[i] == prior[i]);
            assert forall|j: int| i < j < events.len() implies !writes_byte(
                #[trigger] events[j],
                a,
            ) by {
                if j < prior.len() {
                    assert(events[j] == prior[j]);
                }
            }
        }
    }
}

/// The source of the last store is read from the reached joint snapshot, not
/// a scalar replay. A plain register clears the override at the resolved address.
pub open spec fn store_source(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    l: int,
    e: MemoryEvent,
    value: Option<real>,
) -> bool {
    exists|pre: WarpState|
        {
            &&& #[trigger] prefix(lines, contexts, init, e.step_index, pre)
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
}

/// Physical effects hold at every byte. The optional index identifies the last
/// store *starting* there, even when the stored source has no ideal override.
/// Alignment follows from the actual accesses, not a caller-provided footprint.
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
    decreases n,
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(shuffle_step);
    hide(ideal_shuffle_step);
    hide(store_source);
    // lemma_last supplies the reached predecessor. Keep each prefix's
    // participation and shape facts without expanding its whole path.
    hide(path);
    if n == 0 {
        lemma_zero(lines, contexts, init);
        lemma_prefix_unique(lines, contexts, init, 0, end, start(init));
        None
    } else {
        let k = (n - 1) as nat;
        let pre = lemma_last(lines, contexts, init, k, end);
        let last = lemma_lane_memory(lines, contexts, init, k, pre, l, a);
        if collective(lines, pre, end) {
            lemma_shuffle_lane(lines, pre.threads, end.threads, l);
            lemma_ideal_shuffle_lane(lines, pre.threads, end.threads, pre.ideals, end.ideals, l);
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
                    assert(store_source(lines, contexts, init, l, e, end.ideals[l].words.get(a)))
                        by {
                        reveal(store_source);
                        assert(prefix(lines, contexts, init, e.step_index, pre));
                    }
                    Some(j)
                } else {
                    // A different aligned word cannot overlap any part of this word.
                    assert(a % 4 == 0 ==> !writes_byte(e, a));
                    if let Some(i) = last {
                        assert(events[i] == prior[i]);
                        assert forall|r: int| i < r < events.len() implies !writes_byte(
                            #[trigger] events[r],
                            a,
                        ) by {
                            if r < j {
                                assert(events[r] == prior[r]);
                            }
                        }
                    } else if a % 4 == 0 {
                        assert forall|r: int| 0 <= r < events.len() implies !writes_byte(
                            #[trigger] events[r],
                            a,
                        ) by {
                            if r < j {
                                assert(events[r] == prior[r]);
                            }
                        }
                    }
                    last
                }
            } else {
                last
            }
        }
    }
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
