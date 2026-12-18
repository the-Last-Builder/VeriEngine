//! Inversion of physical dispatch on a suffix starting at a live CTA.
use super::*;

verus! {

pub(super) proof fn lemma_participant(b: Cta, g: int, a: int)
    requires
        fixed(b),
        0 <= g < b.warps && 0 <= a < 32,
    ensures
        0 <= 32 * g + a < b.contexts.len(),
        b.contexts[32 * g + a].coords.tid_x == 32 * g + a,
{
    let c = grouped::members(b.contexts, g);
    assert(rounds::participants(c));
    assert(c[a] == b.contexts[32 * g + a]);
}

/// Even a second initialization with identical operands is not a frame.
/// Dispatch must stop here; a new lifetime would require its own proof.
pub proof fn lemma_reinit(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    lane: int,
)
    requires
        eligible(b, z.xs, g),
        rounds::full(z.xs[g].group.warp),
        0 <= lane < 32,
        ({
            let s = z.xs[g].group.warp.threads[lane];
            &&& s.pc < b.lines.len() && b.lines[s.pc as int] is Inst
            &&& b.lines[s.pc as int]->Inst_inst is MbarrierInit
        }),
    ensures
        dispatch::apply(l, p, b, q, z, g) is None,
{
    hide(spec_exec_inst);
    hide(crate::ideal::ideal_step);
    hide(spec_step_mem_event);
    hide(packet::service);
    hide(grouped::realization::response);
    hide(grouped::realization::safe_issue);
    let x = z.xs[g];
    let w = x.group.warp;
    let c = grouped::members(b.contexts, g);
    let s = w.threads[lane];
    lemma_unsupported_inst_faults(b.lines[s.pc as int]->Inst_inst, c[lane], s);
    assert(spec_step(b.lines, c[lane], s) is Faulted);
    if at_work(b, g, x) || at_barrier(b.lines, c, w) || crate::warp::shuffle::shuffle_step(
        b.lines,
        w.threads,
    ) is Some {
        assert(s.pc == w.threads[0].pc);
    }
    assert(!grouped::terminal(b.lines, c, w));
    assert forall|post: rounds::WarpState|
        !(#[trigger] grouped::advances(b.lines, c, x.group, post)) by {
        if rounds::ordinary(b.lines, c, x.group.round, w, post) {
            assert(spec_step(b.lines, c[lane], s) is Next);
        }
    }
}

/// A shared access cannot disappear later, even when a subsequent store
/// restores every original bit. Round counters never move backwards.
proof fn lemma_back(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: run::Trace,
    s: Seq<int>,
    u: run::Trace,
    h: int,
    a: int,
)
    requires
        dispatch::coherent(r.live),
        r.paths.len() == r.live.xs.len(),
        run::steps(l, p, b, q, r, s) == Some(u),
        reserved(u.live.seen, a),
        0 <= h < u.live.xs.len(),
    ensures
        reserved(r.live.seen, a),
        r.live.xs[h].group.round <= u.live.xs[h].group.round,
    decreases s.len(),
{
    hide(dispatch::apply);
    hide(dispatch::coherent);
    hide(warpgroup::ready);
    hide(grouped::terminal);
    if s.len() > 0 {
        let prior = s.drop_last();
        let t = run::steps(l, p, b, q, r, prior)->Some_0;
        let z = t.live;
        let g = s.last();
        let y = dispatch::apply(l, p, b, q, z, g)->Some_0;
        assert(y == u.live);
        run::lemma_reached(l, p, b, q, r, prior, t);
        dispatch::lemma_frame(l, p, b, q, z, g, y);
        assert(dispatch::member(b, z, g, y, h));
        assert forall|i: Issue, v: int|
            #![trigger z.seen[i].reads.contains(v)]
            #![trigger z.seen[i].writes.dom().contains(v)]
            z.seen.dom().contains(i) && (z.seen[i].reads.contains(v)
                || z.seen[i].writes.dom().contains(v)) implies v + 2 <= a || a + 8 <= v by {
            assert(i != (g, z.xs[g].group.round));
            assert(y.seen.get(i) == Some(z.seen[i]));
            assert(y.seen[i].reads.contains(v) || y.seen[i].writes.dom().contains(v));
        }
        lemma_back(l, p, b, q, r, prior, t, h, a);
    }
}

pub proof fn lemma_prefix(
    l: &CoreLaunch,
    p: Placement,
    w: Publication,
    z: Live,
    s: Seq<int>,
    y: Live,
    j: int,
    h: int,
) -> (cut: Live)
    requires
        preserves(l, p, w, z, s, y),
        0 <= j <= s.len(),
        0 <= h < z.xs.len(),
    ensures
        preserves(l, p, w, z, s.take(j), cut),
        dispatch::coherent(cut),
        j == 0 ==> cut == z,
        z.xs.len() == cut.xs.len() == y.xs.len(),
        dispatch::coherent(y) && reserved(z.seen, w.init.phase.address),
        z.xs[h].group.round <= cut.xs[h].group.round <= y.xs[h].group.round,
{
    hide(dispatch::coherent);
    hide(reserved);
    hide(dispatch::apply);
    let b = w.cta;
    let q = w.choices;
    let r = run::empty(z);
    let u = run::steps(l, p, b, q, r, s)->Some_0;
    assert(s.take(j) + s.skip(j) =~= s);
    run::lemma_join(l, p, b, q, r, s.take(j), s.skip(j));
    let t = run::steps(l, p, b, q, r, s.take(j))->Some_0;
    run::lemma_reached(l, p, b, q, r, s, u);
    run::lemma_reached(l, p, b, q, r, s.take(j), t);
    lemma_back(l, p, b, q, t, s.skip(j), u, h, w.init.phase.address);
    lemma_back(l, p, b, q, r, s.take(j), t, h, w.init.phase.address);
    t.live
}

/// Neither a work response nor a packet can add an arrival. A new visit
/// therefore recovers the actual selected warp and the entire BarSync step.
pub(super) proof fn lemma_arrival(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: run::Trace,
    s: Seq<int>,
    u: run::Trace,
    h: int,
    k: int,
) -> (j: int)
    requires
        dispatch::coherent(r.live),
        r.paths.len() == r.live.xs.len(),
        run::steps(l, p, b, q, r, s) == Some(u),
        0 <= h < r.live.xs.len(),
        r.live.xs[h].visits.len() <= k < u.live.xs[h].visits.len(),
    ensures
        0 <= j < s.len() && s[j] == h,
        run::steps(l, p, b, q, r, s.take(j)) matches Some(v) && {
            let x = v.live.xs[h];
            &&& eligible(b, v.live.xs, h) && x.visits.len() == k
            &&& x.group.warp.threads[0].pc == u.live.xs[h].visits[k]
            &&& at_barrier(b.lines, grouped::members(b.contexts, h), x.group.warp)
            &&& run::steps(l, p, b, q, r, s.take(j + 1)) matches Some(t) && t.live.xs[h] == step(
                b,
                h,
                x,
            )
        },
    decreases s.len(),
{
    hide(dispatch::apply);
    hide(dispatch::coherent);
    hide(packet::handles);
    hide(packet::service);
    hide(grouped::realization::response);
    hide(grouped::realization::safe_issue);
    hide(grouped::attempt);
    hide(grouped::terminal);
    hide(eligible);
    hide(at_work);
    hide(at_barrier);
    assert(s.len() > 0);
    let prior = s.drop_last();
    let t = run::steps(l, p, b, q, r, prior)->Some_0;
    let z = t.live;
    let g = s.last();
    let y = u.live;
    run::lemma_reached(l, p, b, q, r, prior, t);
    dispatch::lemma_frame(l, p, b, q, z, g, y);
    assert(dispatch::member(b, z, g, y, h));
    if k < z.xs[h].visits.len() {
        let i = lemma_arrival(l, p, b, q, r, prior, t, h, k);
        assert(prior.take(i) =~= s.take(i));
        assert(prior.take(i + 1) =~= s.take(i + 1));
        i
    } else {
        reveal(dispatch::apply);
        if packet::handles(b, g, z.xs[g]) {
            packet::frame::lemma_frame(l, p, b, q, z, g, y, h, 0);
        }
        assert(s.take(s.len() - 1) =~= prior);
        assert(s.take(s.len() as int) =~= s);
        s.len() - 1
    }
}

} // verus!
