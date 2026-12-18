//! Lane-local global memory on realized CTA paths. The round counter includes
//! work and arrivals, but not the final service that retires a warp.
use super::super as grouped;
use super::*;
use crate::effects::*;
use crate::global_effects::*;
use crate::ideal::*;
use crate::interference::*;
use crate::ir::FlatPtxLine;
use crate::operational::*;
use crate::warp::rounds::{self, memory, WarpState};
use crate::warp::shuffle;

pub(crate) mod transition;

verus! {

pub open spec fn states(f: Family, g: int) -> Seq<WarpState>
    recommends
        0 <= g < f.paths.len(),
{
    Seq::new(f.paths[g].len(), |n: int| f.paths[g][n].group.warp)
}

proof fn lemma_shuffle(lines: Seq<FlatPtxLine>, pre: WarpState, post: WarpState)
    requires
        rounds::collective(lines, pre, post),
    ensures
        memory::transparent(pre, post),
{
    hide(shuffle::shuffle_step);
    hide(shuffle::ideal_shuffle_step);
    assert forall|lane: int| 0 <= lane < 32 implies {
        let t = #[trigger] post.threads[lane];
        &&& spec_state_well_formed(t)
        &&& t.mem == pre.threads[lane].mem
        &&& post.ideals[lane].words == pre.ideals[lane].words
    } by {
        shuffle::lemma_shuffle_lane(lines, pre.threads, post.threads, lane);
        shuffle::lemma_ideal_shuffle_lane(
            lines,
            pre.threads,
            post.threads,
            pre.ideals,
            post.ideals,
            lane,
        );
    }
}

proof fn lemma_work_frame(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    g: int,
    x: Local,
    packed: Seq<Packed>,
    events: Map<Issue, Access>,
    q: Requests,
    y: Reply,
)
    requires
        at_work(b, g, x),
        response(l, p, b, g, x, packed, events, q) == Some(y),
    ensures
        memory::transparent(x.group.warp, y.warp),
{
    hide(work::evaluate);
    hide(bits);
    hide(ideals);
    let k = x.visits.len();
    work::frame::lemma_frame(
        l,
        p,
        b,
        g,
        x,
        bits(events, k),
        MatrixValues { packed, shared: ideals(events, k) },
        q((g, x.group.round)),
        y,
    );
}

/// Dispatch outside work uses the same barrier, scalar, shuffle and Ret
/// rules on a live state as on a local path.
proof fn lemma_nonwork(b: Cta, g: int, x: Local)
    requires
        x.group.status is Ready,
        !at_work(b, g, x),
        !(step(b, g, x).group.status is Fault),
    ensures
        ({
            let c = grouped::members(b.contexts, g);
            let pre = x.group;
            let post = step(b, g, x).group;
            if post.status is Retired {
                &&& grouped::terminal(b.lines, c, pre.warp)
                &&& post.round == pre.round && post.warp == pre.warp
            } else {
                &&& post.status is Ready && post.round == pre.round + 1
                &&& rounds::ordinary(b.lines, c, pre.round, pre.warp, post.warp)
                    || memory::transparent(pre.warp, post.warp)
            }
        }),
{
    hide(grouped::terminal);
    hide(at_work);
    hide(at_barrier);
    hide(rounds::ordinary);
    hide(rounds::collective);
    let c = grouped::members(b.contexts, g);
    let pre = x.group.warp;
    let post = step(b, g, x).group;
    if at_barrier(b.lines, c, pre) {
        lemma_arrival(b, g, x);
        reveal(at_barrier);
    } else if !(post.status is Retired) {
        assert(grouped::advances(b.lines, c, x.group, post.warp));
        if rounds::collective(b.lines, pre, post.warp) {
            lemma_shuffle(b.lines, pre, post.warp);
        }
    }
}

proof fn lemma_edge(l: &CoreLaunch, p: placement::Placement, f: Family, q: Requests, g: int, n: int)
    requires
        inside(f, g, n),
        executable(f.cta, g, f.paths[g]),
        checked(l, p, f, q, g, n),
    ensures
        ({
            let b = f.cta;
            let pre = f.paths[g][n].group.warp;
            let post = f.paths[g][n + 1].group.warp;
            rounds::ordinary(b.lines, grouped::members(b.contexts, g), n as nat, pre, post)
                || memory::transparent(pre, post)
        }),
{
    hide(step);
    hide(grouped::terminal);
    hide(at_work);
    hide(rounds::ordinary);
    hide(memory::transparent);
    hide(response);
    hide(words::advance);
    let b = f.cta;
    let x = f.paths[g][n];
    let y = f.paths[g][n + 1];
    assert(step(b, g, x) == y);
    if at_work(b, g, x) {
        let packed = f.views[g][n];
        let reply = response(l, p, b, g, x, packed, f.events, q)->Some_0;
        lemma_external(b, g, x);
        lemma_work_frame(l, p, b, g, x, packed, f.events, q, reply);
    } else {
        assert(y.group.status is Ready);
        lemma_nonwork(b, g, x);
    }
}

/// Every edge is justified by dispatch. No global frame is required of the
/// callback independently of the checked physical response.
pub proof fn lemma_history(l: &CoreLaunch, p: placement::Placement, f: Family, q: Requests, g: int)
    requires
        realized(l, p, f, q),
        0 <= g < f.cta.warps,
    ensures
        memory::history(f.cta.lines, grouped::members(f.cta.contexts, g), f.cta.init, states(f, g)),
{
    hide(step);
    hide(grouped::terminal);
    hide(checked);
    hide(rounds::ordinary);
    hide(memory::transparent);
    let b = f.cta;
    let ws = states(f, g);
    assert(executable(b, g, f.paths[g]));
    assert forall|n: int| 0 <= n && n + 1 < ws.len() implies {
        let pre = #[trigger] ws[n];
        let post = ws[n + 1];
        rounds::ordinary(b.lines, grouped::members(b.contexts, g), n as nat, pre, post)
            || memory::transparent(pre, post)
    } by {
        assert(checked(l, p, f, q, g, n));
        lemma_edge(l, p, f, q, g, n);
    }
}

proof fn lemma_reached(
    l: &CoreLaunch,
    p: placement::Placement,
    f: Family,
    q: Requests,
    s: Seq<int>,
    g: int,
)
    requires
        realized(l, p, f, q),
        admissible(f.cta, s),
        0 <= g < f.cta.warps,
    ensures
        execute(l, p, f.cta, q, s) == Some(image(f, s)),
        memory::history(f.cta.lines, grouped::members(f.cta.contexts, g), f.cta.init, states(f, g)),
        ({
            let x = image(f, s).xs[g].group;
            &&& x.round < states(f, g).len()
            &&& x.warp == states(f, g)[x.round as int]
        }),
{
    hide(checked);
    hide(executable);
    hide(memory::history);
    hide(run);
    hide(execute);
    lemma_execution(l, p, f, q, s);
    lemma_services(f.cta, f.paths, s);
    lemma_history(l, p, f, q, g);
    assert(tracks(f.paths[g], run(f.cta, s)[g]));
}

/// A byte frame at any address and the source of the last F32 store starting
/// there, even if the source clears the ideal override. No inter-lane merge.
pub proof fn lemma_lane_memory(
    l: &CoreLaunch,
    p: placement::Placement,
    f: Family,
    q: Requests,
    s: Seq<int>,
    g: int,
    lane: int,
    a: int,
) -> (last: Option<int>)
    requires
        realized(l, p, f, q),
        spec_state_well_formed(f.cta.init),
        admissible(f.cta, s),
        0 <= g < f.cta.warps,
        0 <= lane < 32,
    ensures
        execute(l, p, f.cta, q, s) == Some(image(f, s)),
        ({
            let b = f.cta;
            let x = image(f, s).xs[g].group;
            let end = x.warp;
            &&& x.round < states(f, g).len() && end == states(f, g)[x.round as int]
            &&& spec_state_well_formed(end.threads[lane])
            &&& trace_byte_effect(b.init.mem, end.threads[lane].mem, end.traces[lane], a)
            &&& forall|i: int|
                0 <= i < end.traces[lane].len() ==> {
                    let e = #[trigger] end.traces[lane][i];
                    &&& valid_event_data(e)
                    &&& e.width == 4 && e.addr % 4 == 0 && e.step_index < x.round
                }
            &&& match last {
                None => !end.ideals[lane].words.dom().contains(a) && (a % 4 == 0
                    ==> !thread_writes_byte(end.traces, lane, a)),
                Some(i) => {
                    let e = end.traces[lane][i];
                    &&& a % 4 == 0 && e.step_index < x.round
                    &&& f32_store_at(end.traces[lane], i, a)
                    &&& latest_store(end.traces, lane, i, a)
                    &&& memory::history_store_source(
                        b.lines,
                        grouped::members(b.contexts, g),
                        states(f, g),
                        lane,
                        i,
                        e,
                        end.ideals[lane].words.get(a),
                    )
                },
            }
        }),
{
    hide(realized);
    hide(execute);
    hide(image);
    hide(memory::history);
    hide(memory::history_store_source);
    hide(trace_byte_effect);
    lemma_reached(l, p, f, q, s, g);
    let b = f.cta;
    let n = image(f, s).xs[g].group.round;
    memory::lemma_history_lane_memory(
        b.lines,
        grouped::members(b.contexts, g),
        b.init,
        states(f, g),
        n,
        lane,
        a,
    )
}

/// The event index counts only accesses. Its step index names the actual
/// pre- and post-snapshots, counting *all* committed rounds.
pub open spec fn origin(
    b: Cta,
    g: int,
    ws: Seq<WarpState>,
    lane: int,
    i: int,
    e: MemoryEvent,
) -> bool {
    let k = e.step_index as int;
    let pre = ws[k];
    let post = ws[k + 1];
    let c = grouped::members(b.contexts, g);
    &&& k + 1 < ws.len()
    &&& rounds::ordinary(b.lines, c, e.step_index, pre, post)
    &&& spec_step(b.lines, c[lane], pre.threads[lane]) == StepOutcome::Next(post.threads[lane])
    &&& spec_step_mem_event(b.lines, c[lane], pre.threads[lane], e.step_index) == Some(e)
    &&& spec_mem_event_fields(b.lines, c[lane], pre.threads[lane], e.step_index, e)
    &&& i == pre.traces[lane].len()
    &&& post.traces[lane] == pre.traces[lane].push(e)
}

proof fn lemma_origin(b: Cta, g: int, ws: Seq<WarpState>, n: nat, lane: int, i: int)
    requires
        memory::history(b.lines, grouped::members(b.contexts, g), b.init, ws),
        n < ws.len(),
        0 <= lane < 32,
        0 <= i < ws[n as int].traces[lane].len(),
    ensures
        ({
            let e = ws[n as int].traces[lane][i];
            &&& e.step_index < n && origin(b, g, ws, lane, i, e)
        }),
    decreases n,
{
    hide(memory::history);
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(spec_mem_event_fields);
    hide(origin);
    let end = ws[n as int];
    if n == 0 {
        assert(end == rounds::start(b.init)) by {
            reveal(memory::history);
        }
    } else {
        let k = (n - 1) as nat;
        let pre = ws[k as int];
        let c = grouped::members(b.contexts, g);
        let prior = pre.traces[lane];
        let e = end.traces[lane][i];
        assert(rounds::ordinary(b.lines, c, k, pre, end) || memory::transparent(pre, end)) by {
            reveal(memory::history);
        }
        let event = spec_step_mem_event(b.lines, c[lane], pre.threads[lane], k);
        if i < prior.len() {
            assert(e == prior[i]);
            lemma_origin(b, g, ws, k, lane, i);
        } else {
            assert(event == Some(e));
            lemma_step_mem_event_fields(b.lines, c[lane], pre.threads[lane], k, e);
            reveal(origin);
        }
    }
}

/// Find the service of an earlier round, including when the selected warp
/// is already retired at the end of the given schedule.
proof fn lemma_round(
    l: &CoreLaunch,
    p: placement::Placement,
    f: Family,
    q: Requests,
    s: Seq<int>,
    g: int,
    k: int,
) -> (j: int)
    requires
        realized(l, p, f, q),
        admissible(f.cta, s),
        0 <= g < f.cta.warps,
        0 <= k < run(f.cta, s)[g].group.round,
    ensures
        0 <= j < s.len() && s[j] == g,
        run(f.cta, s.take(j))[g] == f.paths[g][k],
        run(f.cta, s.take(j + 1))[g] == f.paths[g][k + 1],
        step(f.cta, g, f.paths[g][k]) == f.paths[g][k + 1],
    decreases s.len(),
{
    hide(realized);
    hide(step);
    hide(checked);
    hide(at_work);
    let b = f.cta;
    assert(s.len() > 0);
    let u = s.drop_last();
    if k < run(b, u)[g].group.round {
        let j = lemma_round(l, p, f, q, u, g, k);
        assert(s.take(j) =~= u.take(j));
        assert(s.take(j + 1) =~= u.take(j + 1));
        j
    } else {
        assert(s.last() == g);
        lemma_frontier(l, p, f, q, u, g);
        assert(s.take(s.len() - 1) =~= u);
        assert(s.take(s.len() as int) =~= s);
        s.len() - 1
    }
}

/// Reads and overwritten stores have the same provenance guarantee as the
/// last store. The returned index is a service in this schedule, not a PC.
pub proof fn lemma_event(
    l: &CoreLaunch,
    p: placement::Placement,
    f: Family,
    q: Requests,
    s: Seq<int>,
    g: int,
    lane: int,
    i: int,
) -> (j: int)
    requires
        realized(l, p, f, q),
        admissible(f.cta, s),
        0 <= g < f.cta.warps,
        0 <= lane < 32,
        0 <= i < image(f, s).xs[g].group.warp.traces[lane].len(),
    ensures
        execute(l, p, f.cta, q, s) == Some(image(f, s)),
        0 <= j < s.len() && s[j] == g,
        ({
            let x = image(f, s).xs[g].group;
            let e = x.warp.traces[lane][i];
            let k = e.step_index as int;
            &&& k < x.round
            &&& origin(f.cta, g, states(f, g), lane, i, e)
            &&& image(f, s.take(j)).xs[g] == f.paths[g][k]
            &&& image(f, s.take(j + 1)).xs[g] == f.paths[g][k + 1]
            &&& step(f.cta, g, f.paths[g][k]) == f.paths[g][k + 1]
        }),
{
    hide(realized);
    hide(execute);
    hide(run);
    hide(step);
    hide(origin);
    hide(memory::history);
    lemma_reached(l, p, f, q, s, g);
    let x = image(f, s).xs[g].group;
    lemma_origin(f.cta, g, states(f, g), x.round, lane, i);
    lemma_round(l, p, f, q, s, g, x.warp.traces[lane][i].step_index as int)
}

} // verus!
