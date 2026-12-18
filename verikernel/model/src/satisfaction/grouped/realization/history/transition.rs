//! One warp's global-memory history along a physical dispatch trace.
use super::super::dispatch::run;
use super::*;

verus! {

/// A joint issue, control or proxy fence changes no lane's global image.
proof fn lemma_packet_frame(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: Live,
    h: int,
)
    requires
        packet::service(l, p, b, q, z, g) == Some(y),
        g <= h < g + warpgroup::width(b, z.xs, g),
    ensures
        memory::transparent(z.xs[h].group.warp, y.xs[h].group.warp),
{
    hide(packet::service);
    hide(packet::bound);
    hide(warpgroup::ready);
    hide(warpgroup::width);
    hide(fixed);
    hide(crate::warp::warp_ready);
    packet::frame::lemma_selection(l, p, b, q, z, g, y);
    assert(at_work(b, h, z.xs[h]));
    packet::frame::lemma_frame(l, p, b, q, z, g, y, h, 0);
    let pre = z.xs[h].group.warp;
    let post = y.xs[h].group.warp;
    assert forall|lane: int| 0 <= lane < 32 implies {
        let t = #[trigger] post.threads[lane];
        &&& spec_state_well_formed(t)
        &&& t.mem == pre.threads[lane].mem
        &&& post.ideals[lane].words == pre.ideals[lane].words
    } by {
        packet::frame::lemma_frame(l, p, b, q, z, g, y, h, lane);
    }
}

/// Every selected member commits one round except a retiring leader. A
/// nonmember cannot change state, even when the leader services four warps.
pub proof fn lemma_step(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: Live,
    h: int,
)
    requires
        if packet::handles(b, g, z.xs[g]) {
            packet::service(l, p, b, q, z, g) == Some(y)
        } else {
            super::super::service(l, p, b, q, z, g) == Some(y)
        },
        0 <= h < z.xs.len(),
        !(z.xs[h].group.status is Fault),
    ensures
        warpgroup::ready(b, z.xs, g),
        y.xs.len() == z.xs.len() == b.warps,
        y.views.len() == z.views.len() == z.xs.len(),
        !grouped::finished(groups(z.xs)),
        grouped::finished(groups(y.xs)) ==> grouped::terminal(
            b.lines,
            grouped::members(b.contexts, g),
            z.xs[g].group.warp,
        ),
        ({
            let pre = z.xs[h].group;
            let post = y.xs[h].group;
            let c = grouped::members(b.contexts, h);
            &&& !(post.status is Fault)
            &&& if g <= h < g + warpgroup::width(b, z.xs, g) {
                &&& pre.status is Ready
                &&& if post.status is Retired {
                    &&& h == g && grouped::terminal(b.lines, c, pre.warp)
                    &&& post.round == pre.round && post.warp == pre.warp
                } else {
                    &&& post.status is Ready && post.round == pre.round + 1
                    &&& rounds::ordinary(b.lines, c, pre.round, pre.warp, post.warp)
                        || memory::transparent(pre.warp, post.warp)
                }
            } else {
                post == pre && post.warp == pre.warp
            }
        }),
{
    hide(packet::service);
    hide(warpgroup::together);
    hide(fixed);
    hide(released);
    hide(safe_issue);
    hide(at_work);
    hide(response);
    hide(step);
    hide(words::advance);
    hide(grouped::terminal);
    hide(rounds::ordinary);
    hide(memory::transparent);
    let x = z.xs[g];
    if packet::handles(b, g, x) {
        packet::frame::lemma_selection(l, p, b, q, z, g, y);
        packet::frame::lemma_frame(l, p, b, q, z, g, y, g, 0);
        packet::frame::lemma_frame(l, p, b, q, z, g, y, h, 0);
        if g <= h < g + warpgroup::width(b, z.xs, g) {
            lemma_packet_frame(l, p, b, q, z, g, y, h);
        }
    } else if at_work(b, g, x) {
        let reply = response(l, p, b, g, x, z.views[g], z.seen, q)->Some_0;
        lemma_work_frame(l, p, b, g, x, z.views[g], z.seen, q, reply);
    } else {
        lemma_nonwork(b, g, x);
    }
    assert(groups(z.xs)[g].status is Ready);
    assert(groups(y.xs)[g] == y.xs[g].group);
}

/// A snapshot is appended for a committed round, never for a terminal
/// fetch or another warp's service. Earlier event indices remain valid.
pub proof fn lemma_extend(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: Live,
    h: int,
    ws: Seq<WarpState>,
) -> (next: Seq<WarpState>)
    requires
        if packet::handles(b, g, z.xs[g]) {
            packet::service(l, p, b, q, z, g) == Some(y)
        } else {
            super::super::service(l, p, b, q, z, g) == Some(y)
        },
        0 <= h < z.xs.len(),
        !(z.xs[h].group.status is Fault),
        memory::history(b.lines, grouped::members(b.contexts, h), b.init, ws),
        ws.len() == z.xs[h].group.round + 1,
        ws.last() == z.xs[h].group.warp,
    ensures
        y.xs.len() == z.xs.len(),
        !(y.xs[h].group.status is Fault),
        memory::history(b.lines, grouped::members(b.contexts, h), b.init, next),
        next.len() == y.xs[h].group.round + 1,
        next.last() == y.xs[h].group.warp,
        y.xs[h].group.status is Retired ==> next == ws,
        next == if y.xs[h].group.round == z.xs[h].group.round {
            ws
        } else {
            ws.push(y.xs[h].group.warp)
        },
{
    hide(packet::handles);
    hide(packet::service);
    hide(super::super::service);
    hide(warpgroup::ready);
    hide(warpgroup::width);
    hide(grouped::finished);
    hide(grouped::terminal);
    hide(rounds::ordinary);
    hide(memory::transparent);
    lemma_step(l, p, b, q, z, g, y, h);
    let pre = z.xs[h].group;
    let post = y.xs[h].group;
    if post.round == pre.round {
        ws
    } else {
        let next = ws.push(post.warp);
        let c = grouped::members(b.contexts, h);
        assert forall|i: int| 0 <= i && i + 1 < next.len() implies {
            let u = #[trigger] next[i];
            let v = next[i + 1];
            rounds::ordinary(b.lines, c, i as nat, u, v) || memory::transparent(u, v)
        } by {
            if i + 1 < ws.len() {
                assert(next[i] == ws[i]);
            } else {
                assert(i == pre.round && next[i] == pre.warp && next[i + 1] == post.warp);
            }
        }
        next
    }
}

/// Reconstruct just the committed snapshots of `h` from the actual selections.
/// A Ret appears in the service log but contributes no global-memory round.
proof fn lemma_trace(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    done: Seq<int>,
    t: run::Trace,
    h: int,
) -> (ws: Seq<WarpState>)
    requires
        z.xs.len() == b.warps,
        0 <= h < b.warps,
        z.xs[h] == start(b.init),
        run::steps(l, p, b, q, run::empty(z), done) == Some(t),
    ensures
        t.live.xs.len() == b.warps,
        !(t.live.xs[h].group.status is Fault),
        memory::history(b.lines, grouped::members(b.contexts, h), b.init, ws),
        ws.len() == t.live.xs[h].group.round + 1,
        ws.last() == t.live.xs[h].group.warp,
    decreases done.len(),
{
    hide(packet::handles);
    hide(packet::service);
    hide(super::super::service);
    hide(memory::history);
    if done.len() == 0 {
        let ws = seq![rounds::start(b.init)];
        assert(memory::history(b.lines, grouped::members(b.contexts, h), b.init, ws)) by {
            reveal(memory::history);
        }
        ws
    } else {
        let prev = run::steps(l, p, b, q, run::empty(z), done.drop_last())->Some_0;
        let ws = lemma_trace(l, p, b, q, z, done.drop_last(), prev, h);
        lemma_extend(l, p, b, q, prev.live, done.last(), t.live, h, ws)
    }
}

/// The same lane-local byte frame and ordered global events hold at every
/// successful prefix, including for nonleaders and already retired warps.
pub proof fn lemma_lane_memory(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    done: Seq<int>,
    t: run::Trace,
    h: int,
    lane: int,
    a: int,
) -> (last: Option<int>)
    requires
        z.xs.len() == b.warps,
        forall|i: int| 0 <= i < z.xs.len() ==> #[trigger] z.xs[i] == start(b.init),
        run::steps(l, p, b, q, run::empty(z), done) == Some(t),
        spec_state_well_formed(b.init),
        0 <= h < b.warps,
        0 <= lane < 32,
    ensures
        t.live.xs.len() == b.warps,
        outcome::lane_memory(b, t.live.xs[h].group, lane, a, last),
{
    hide(run::steps);
    hide(memory::history);
    hide(outcome::lane_memory);
    let ws = lemma_trace(l, p, b, q, z, done, t, h);
    outcome::lemma_project(b, h, ws, t.live.xs[h].group, lane, a)
}

} // verus!
