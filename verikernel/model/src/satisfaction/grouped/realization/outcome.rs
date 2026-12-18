//! One completed physical execution determines the cost and the entire return
//! image for the same launch and requests, even under a different service order.
use super::super as grouped;
use super::{history, *};
use crate::dispatch::*;
use crate::effects::*;
use crate::global_effects::*;
use crate::ideal::*;
use crate::interference::*;
use crate::operational::*;
use crate::warp::rounds::{self, memory, WarpState};

verus! {

proof fn lemma_witness(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    done: Seq<int>,
    end: Live,
) -> (f: Family)
    requires
        execute(l, p, b, q, done) == Some(end),
        grouped::finished(groups(end.xs)),
    ensures
        realized(l, p, f, q),
        completion::same_launch(b, f.cta),
        admissible(f.cta, done),
        image(f, done) == end,
        completion::final_image(f) == end,
        spec_service_bound(lengths(f.paths)) == done.len(),
{
    hide(realized);
    hide(execute);
    hide(image);
    hide(grouped::finished);
    hide(completion::final_image);
    hide(spec_service_bound);
    let f = inversion::lemma_extract(l, p, b, q, done, end);
    completion::lemma_prefix(l, p, b, f, q, done);
    f
}

/// `s` need not be a prefix of `done`. It extends to an equally long
/// execution with the very same result, and every eligible pick is safe.
pub proof fn lemma_prefix(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    done: Seq<int>,
    end: Live,
    s: Seq<int>,
    z: Live,
) -> (extended: Seq<int>)
    requires
        execute(l, p, b, q, done) == Some(end),
        grouped::finished(groups(end.xs)),
        execute(l, p, b, q, s) == Some(z),
    ensures
        s.len() <= done.len(),
        grouped::finished(groups(z.xs)) <==> s.len() == done.len(),
        z == end <==> grouped::finished(groups(z.xs)),
        s.len() < done.len() ==> exists|g: int| eligible(b, z.xs, g),
        forall|g: int| #[trigger] eligible(b, z.xs, g) <==> execute(l, p, b, q, s.push(g)) is Some,
        extended.len() == done.len() && extended.take(s.len() as int) == s,
        execute(l, p, b, q, extended) == Some(end),
        forall|i: int|
            0 <= i < extended.len() ==> {
                execute(l, p, b, q, #[trigger] extended.take(i)) matches Some(t) && eligible(
                    b,
                    t.xs,
                    extended[i],
                )
            },
{
    hide(execute);
    hide(eligible);
    hide(grouped::finished);
    hide(realized);
    hide(completion::final_image);
    hide(spec_service_bound);
    let f = lemma_witness(l, p, b, q, done, end);
    completion::lemma_prefix(l, p, b, f, q, s);
    completion::lemma_continuation(l, p, b, f, q, s)
}

/// Only liveness requires aggregate service. The eventual log may differ
/// from `done`, but neither the log nor the result changes after return.
pub proof fn lemma_eventual_return(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    done: Seq<int>,
    end: Live,
    history: spec_fn(nat) -> Seq<int>,
    now: nat,
) -> (k: nat)
    requires
        execute(l, p, b, q, done) == Some(end),
        grouped::finished(groups(end.xs)),
        completion::serviced(l, p, b, q, history),
    ensures
        k >= now,
        forall|j: nat|
            j >= k ==> {
                &&& execute(l, p, b, q, #[trigger] history(j)) == Some(end)
                &&& history(j).len() == done.len()
                &&& history(j) == history(k)
            },
{
    hide(execute);
    hide(eligible);
    hide(realized);
    hide(completion::final_image);
    hide(spec_service_bound);
    let f = lemma_witness(l, p, b, q, done, end);
    let k = completion::lemma_eventual_return(l, p, b, f, q, history, now);
    assert forall|j: nat| j > k implies #[trigger] history(j) == history(k) by {
        assert(history(j).take(history(k).len() as int) =~= history(j));
    }
    k
}

// A later round cannot have a shorter trace. Combined with the pre-event
// lengths at the two actual issue rounds this gives strict event order.
proof fn lemma_trace_length(b: Cta, g: int, ws: Seq<WarpState>, lane: int, i: nat, j: nat)
    requires
        memory::history(b.lines, grouped::members(b.contexts, g), b.init, ws),
        0 <= lane < 32,
        i <= j < ws.len(),
    ensures
        ws[i as int].traces[lane].len() <= ws[j as int].traces[lane].len(),
    decreases j,
{
    hide(memory::history);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    if i < j {
        let k = (j - 1) as nat;
        let pre = ws[k as int];
        let post = ws[j as int];
        let c = grouped::members(b.contexts, g);
        lemma_trace_length(b, g, ws, lane, i, k);
        assert(rounds::ordinary(b.lines, c, k, pre, post) || memory::transparent(pre, post)) by {
            reveal(memory::history);
        }
        if rounds::ordinary(b.lines, c, k, pre, post) {
            assert(spec_step(b.lines, c[lane], pre.threads[lane]) is Next);
        }
    }
}

/// The final lane's global bytes and ordered accesses, before any grid merge.
/// `last` identifies the last F32 store starting at `a`, if there was one.
pub proof fn lemma_lane_memory(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    done: Seq<int>,
    end: Live,
    g: int,
    lane: int,
    a: int,
) -> (last: Option<int>)
    requires
        execute(l, p, b, q, done) == Some(end),
        grouped::finished(groups(end.xs)),
        spec_state_well_formed(b.init),
        0 <= g < b.warps,
        0 <= lane < 32,
    ensures
        end.xs.len() == b.warps,
        ({
            let x = end.xs[g].group;
            let w = x.warp;
            let events = w.traces[lane];
            &&& rounds::full(w)
            &&& spec_state_well_formed(w.threads[lane])
            &&& trace_byte_effect(b.init.mem, w.threads[lane].mem, events, a)
            &&& forall|i: int|
                0 <= i < events.len() ==> {
                    let e = #[trigger] events[i];
                    &&& valid_event_data(e)
                    &&& e.width == 4 && e.addr % 4 == 0 && e.step_index < x.round
                    &&& forall|j: int|
                        i < j < events.len() ==> e.step_index < #[trigger] events[j].step_index
                }
            &&& match last {
                None => !w.ideals[lane].words.dom().contains(a) && (a % 4 == 0
                    ==> !thread_writes_byte(w.traces, lane, a)),
                Some(i) => a % 4 == 0 && f32_store_at(events, i, a) && latest_store(
                    w.traces,
                    lane,
                    i,
                    a,
                ),
            }
        }),
{
    hide(execute);
    hide(step);
    hide(checked);
    hide(separated);
    hide(image);
    hide(memory::history);
    hide(memory::history_store_source);
    hide(trace_byte_effect);
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(spec_mem_event_fields);
    let f = lemma_witness(l, p, b, q, done, end);
    assert(executable(f.cta, g, f.paths[g]));
    history::lemma_history(l, p, f, q, g);
    let last = history::lemma_lane_memory(l, p, f, q, done, g, lane, a);
    let events = end.xs[g].group.warp.traces[lane];
    assert forall|i: int, j: int| 0 <= i < j < events.len() implies #[trigger] events[i].step_index
        < #[trigger] events[j].step_index by {
        history::lemma_event(l, p, f, q, done, g, lane, i);
        history::lemma_event(l, p, f, q, done, g, lane, j);
        if events[j].step_index <= events[i].step_index {
            lemma_trace_length(
                b,
                g,
                history::states(f, g),
                lane,
                events[j].step_index,
                events[i].step_index,
            );
        }
    }
    last
}

} // verus!
