//! One completed physical execution determines the cost and the entire return
//! image for the same launch and requests, even under a different service order.
use super::super as grouped;
use super::{dispatch as physical, history, *};
use crate::dispatch::*;
use crate::effects::*;
use crate::global_effects::*;
use crate::ideal::*;
use crate::interference::*;
use crate::operational::*;
use crate::warp::rounds::{self, memory, WarpState};

pub mod prefix;

verus! {

/// `s` need not be a prefix of `done`. It extends to an equally long
/// execution with the very same result, and every ready pick is safe.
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
        trace(l, p, b, q, s) == trace(l, p, b, q, done) <==> grouped::finished(groups(z.xs)),
        grouped::finished(groups(z.xs)) <==> s.len() == done.len(),
        z == end <==> grouped::finished(groups(z.xs)),
        s.len() < done.len() ==> exists|g: int| warpgroup::ready(b, z.xs, g),
        forall|g: int| #[trigger]
            warpgroup::ready(b, z.xs, g) <==> execute(l, p, b, q, s.push(g)) is Some,
        extended.len() == done.len() && extended.take(s.len() as int) == s,
        execute(l, p, b, q, extended) == Some(end),
        trace(l, p, b, q, extended) == trace(l, p, b, q, done),
        forall|i: int|
            0 <= i < extended.len() ==> {
                execute(l, p, b, q, #[trigger] extended.take(i)) matches Some(t)
                    && warpgroup::ready(b, t.xs, extended[i])
            },
{
    hide(physical::apply);
    hide(physical::run::steps);
    hide(placement::admissible);
    hide(fixed);
    hide(warpgroup::ready);
    hide(grouped::finished);
    let r = physical::run::empty(initial(b));
    let t = trace(l, p, b, q, done)->Some_0;
    let x = trace(l, p, b, q, s)->Some_0;
    assert(physical::coherent(r.live)) by {
        assert(r.live.seen == Map::<Issue, Access>::empty());
    }
    let u = physical::progress::lemma_prefix(l, p, b, q, r, done, t, s, x);
    assert forall|g: int| #[trigger]
        warpgroup::ready(b, z.xs, g) <==> execute(l, p, b, q, s.push(g)) is Some by {
        assert(warpgroup::ready(b, x.live.xs, g) <==> physical::run::steps(
            l,
            p,
            b,
            q,
            r,
            s.push(g),
        ) is Some);
    }
    assert forall|j: int| 0 <= j < u.len() implies {
        execute(l, p, b, q, #[trigger] u.take(j)) matches Some(v) && warpgroup::ready(b, v.xs, u[j])
    } by {
        assert(physical::run::steps(l, p, b, q, r, u.take(j)) is Some);
    }
    u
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
    decreases done.len() - history(now).len(),
{
    hide(execute);
    hide(trace);
    hide(grouped::finished);
    hide(warpgroup::ready);
    let s = history(now);
    let z = execute(l, p, b, q, s)->Some_0;
    lemma_prefix(l, p, b, q, done, end, s, z);
    if s.len() < done.len() {
        let g = choose|g: int| warpgroup::ready(b, z.xs, g);
        assert(warpgroup::ready(b, execute(l, p, b, q, history(now))->Some_0.xs, g));
        let j = choose|j: nat| j > now && (#[trigger] history(j)).len() > s.len();
        let later = execute(l, p, b, q, history(j))->Some_0;
        lemma_prefix(l, p, b, q, done, end, history(j), later);
        assert(s.len() < history(j).len() <= done.len());
        lemma_eventual_return(l, p, b, q, done, end, history, j)
    } else {
        assert forall|j: nat| j >= now implies {
            &&& execute(l, p, b, q, #[trigger] history(j)) == Some(end)
            &&& history(j).len() == done.len()
            &&& history(j) == history(now)
        } by {
            if j > now {
                let v = execute(l, p, b, q, history(j))->Some_0;
                lemma_prefix(l, p, b, q, done, end, history(j), v);
                assert(history(j).take(s.len() as int) =~= history(j));
            }
        }
        now
    }
}

/// Only an ordinary step can append an event. Its round is strictly later
/// than every prior event, even across intervening transparent rounds.
proof fn lemma_order(b: Cta, g: int, ws: Seq<WarpState>, lane: int, n: nat)
    requires
        memory::history(b.lines, grouped::members(b.contexts, g), b.init, ws),
        0 <= lane < 32,
        n < ws.len(),
    ensures
        rounds::full(ws[n as int]),
        ({
            let events = ws[n as int].traces[lane];
            &&& forall|i: int| 0 <= i < events.len() ==> #[trigger] events[i].step_index < n
            &&& forall|i: int, j: int|
                0 <= i < j < events.len() ==> #[trigger] events[i].step_index
                    < #[trigger] events[j].step_index
        }),
    decreases n,
{
    hide(memory::history);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(spec_mem_event_fields);
    let post = ws[n as int];
    if n == 0 {
        assert(post == rounds::start(b.init)) by {
            reveal(memory::history);
        }
    } else {
        let k = (n - 1) as nat;
        let pre = ws[k as int];
        let c = grouped::members(b.contexts, g);
        lemma_order(b, g, ws, lane, k);
        assert(rounds::ordinary(b.lines, c, k, pre, post) || memory::transparent(pre, post)) by {
            reveal(memory::history);
        }
        if !memory::transparent(pre, post) {
            let s = pre.threads[lane];
            assert(spec_step(b.lines, c[lane], s) is Next);
            if let Some(e) = spec_step_mem_event(b.lines, c[lane], s, k) {
                lemma_step_mem_event_fields(b.lines, c[lane], s, k, e);
                let prior = pre.traces[lane];
                let events = post.traces[lane];
                assert forall|i: int| 0 <= i < events.len() implies #[trigger] events[i].step_index
                    < n by {
                    if i < prior.len() {
                        assert(events[i] == prior[i]);
                    }
                }
                assert forall|i: int, j: int|
                    0 <= i < j < events.len() implies #[trigger] events[i].step_index
                    < #[trigger] events[j].step_index by {
                    assert(events[i] == prior[i]);
                    if j < prior.len() {
                        assert(events[j] == prior[j]);
                    }
                }
            }
        }
    }
}

/// The byte frame, ordered accesses and last store are all for the same
/// reached warp, before any grid merge.
pub open spec fn lane_memory(
    b: Cta,
    x: grouped::Group,
    lane: int,
    a: int,
    last: Option<int>,
) -> bool {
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
        None => !w.ideals[lane].words.dom().contains(a) && (a % 4 == 0 ==> !thread_writes_byte(
            w.traces,
            lane,
            a,
        )),
        Some(i) => a % 4 == 0 && f32_store_at(events, i, a) && latest_store(w.traces, lane, i, a),
    }
}

pub(super) proof fn lemma_project(
    b: Cta,
    g: int,
    ws: Seq<WarpState>,
    x: grouped::Group,
    lane: int,
    a: int,
) -> (last: Option<int>)
    requires
        memory::history(b.lines, grouped::members(b.contexts, g), b.init, ws),
        ws.len() == x.round + 1,
        ws.last() == x.warp,
        spec_state_well_formed(b.init),
        0 <= lane < 32,
    ensures
        lane_memory(b, x, lane, a, last),
{
    hide(memory::history);
    hide(memory::history_store_source);
    hide(trace_byte_effect);
    lemma_order(b, g, ws, lane, x.round);
    memory::lemma_history_lane_memory(
        b.lines,
        grouped::members(b.contexts, g),
        b.init,
        ws,
        x.round,
        lane,
        a,
    )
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
        lane_memory(b, end.xs[g].group, lane, a, last),
{
    hide(physical::run::steps);
    hide(memory::history);
    hide(lane_memory);
    hide(placement::admissible);
    hide(fixed);
    let t = trace(l, p, b, q, done)->Some_0;
    history::transition::lemma_lane_memory(l, p, b, q, initial(b), done, t, g, lane, a)
}

} // verus!
