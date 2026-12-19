//! One completed physical execution determines the cost and the entire return
//! image for the same launch and requests, even under a different service order.
use super::super as grouped;
use super::{dispatch as physical, history, *};
use crate::dispatch::*;
use crate::effects::*;
use crate::global_effects::*;
use crate::operational::*;
use crate::warp::rounds::{self, memory, WarpState};
use verimath_model::analysis::Cut;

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
    &&& memory::lane_events(events, x.round)
    &&& cell::last_start(events, a, last)
    &&& last is None ==> !w.ideals[lane].words.dom().contains(a)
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
        last matches Some(i) ==> memory::history_store_source(
            b.lines,
            grouped::members(b.contexts, g),
            ws,
            lane,
            i,
            x.warp.traces[lane][i],
            x.warp.ideals[lane].words.get(a),
        ),
{
    hide(memory::history);
    hide(memory::history_store_source);
    hide(trace_byte_effect);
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

/// Match committed snapshots to the recorded service prestates, including
/// nonleader rounds. A terminal service adds a record but not a round.
proof fn lemma_recorded(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    s: Seq<int>,
    t: physical::run::Trace,
    g: int,
) -> (ws: Seq<WarpState>)
    requires
        physical::run::steps(l, p, b, q, physical::run::empty(initial(b)), s) == Some(t),
        0 <= g < b.warps,
    ensures
        t.live.xs.len() == t.paths.len() == b.warps,
        memory::history(b.lines, grouped::members(b.contexts, g), b.init, ws),
        ({
            let x = t.live.xs[g].group;
            &&& !(x.status is Fault)
            &&& ws.len() == x.round + 1 && ws.last() == x.warp
            &&& t.paths[g].len() == x.round + if x.status is Retired {
                1int
            } else {
                0int
            }
            &&& forall|k: int|
                0 <= k < x.round ==> {
                    let pre = (#[trigger] t.paths[g][k]).group;
                    pre.round == k && pre.warp == ws[k]
                }
        }),
    decreases s.len(),
{
    hide(memory::history);
    hide(packet::handles);
    hide(packet::service);
    hide(service);
    hide(grouped::terminal);
    hide(rounds::ordinary);
    hide(memory::transparent);
    hide(warpgroup::width);
    if s.len() == 0 {
        let ws = seq![rounds::start(b.init)];
        reveal(memory::history);
        ws
    } else {
        let r = physical::run::steps(
            l,
            p,
            b,
            q,
            physical::run::empty(initial(b)),
            s.drop_last(),
        )->Some_0;
        let prior = lemma_recorded(l, p, b, q, s.drop_last(), r, g);
        let y = t.live;
        let h = s.last();
        history::transition::lemma_step(l, p, b, q, r.live, h, y, g);
        let ws = history::transition::lemma_extend(l, p, b, q, r.live, h, y, g, prior);
        assert forall|k: int| 0 <= k < y.xs[g].group.round implies {
            let pre = (#[trigger] t.paths[g][k]).group;
            pre.round == k && pre.warp == ws[k]
        } by {
            if k < r.live.xs[g].group.round {
                assert(t.paths[g][k] == r.paths[g][k]);
                assert(ws[k] == prior[k]);
            } else {
                assert(k == r.live.xs[g].group.round);
                assert(t.paths[g][k] == r.live.xs[g]);
                assert(ws[k] == prior.last());
            }
        }
        ws
    }
}

pub open spec fn logged_source(
    b: Cta,
    t: physical::run::Trace,
    g: int,
    lane: int,
    i: int,
    e: MemoryEvent,
    value: Option<Cut>,
) -> bool {
    let k = e.step_index as int;
    let pre = t.paths[g][k].group;
    &&& 0 <= g < t.paths.len() && k < t.paths[g].len()
    &&& pre.round == k && pre.warp.traces[lane].len() == i
    &&& memory::store_source_at(b.lines, grouped::members(b.contexts, g), pre.warp, lane, e, value)
}

/// The final lane's global bytes and ordered accesses, before any grid merge.
/// `last` identifies the last store starting at `a`, if there was one.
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
        last matches Some(i) ==> logged_source(
            b,
            trace(l, p, b, q, done)->Some_0,
            g,
            lane,
            i,
            end.xs[g].group.warp.traces[lane][i],
            end.xs[g].group.warp.ideals[lane].words.get(a),
        ),
{
    hide(physical::run::steps);
    hide(memory::history);
    hide(memory::store_source_at);
    hide(rounds::ordinary);
    hide(placement::admissible);
    hide(fixed);
    let t = trace(l, p, b, q, done)->Some_0;
    let ws = lemma_recorded(l, p, b, q, done, t, g);
    let x = end.xs[g].group;
    let last = lemma_project(b, g, ws, x, lane, a);
    if let Some(i) = last {
        let k = x.warp.traces[lane][i].step_index as int;
        assert(k < x.round);
        assert(t.paths[g][k].group.warp == ws[k]);
    }
    last
}

} // verus!
