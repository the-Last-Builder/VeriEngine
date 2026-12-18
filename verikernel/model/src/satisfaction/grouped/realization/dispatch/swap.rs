//! Interchange two successful physical selections. The second need only
//! be ready before the first: its actual success afterwards supplies
//! the absence of a conflict, even for an attempted shared read.
use super::super::relocate;
use super::*;
use warpgroup::selection;

verus! {

/// The ready pick `g` has the same operands and sees the same releases on
/// either side of `h`. Neither its success nor a future schedule is assumed.
pub proof fn lemma_pending(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    h: int,
    y: Live,
    g: int,
)
    requires
        coherent(z),
        apply(l, p, b, q, z, h) == Some(y),
        g != h,
        warpgroup::ready(b, z.xs, g),
    ensures
        warpgroup::ready(b, y.xs, g),
        warpgroup::width(b, y.xs, g) == warpgroup::width(b, z.xs, g),
        z.xs[g] == y.xs[g],
        relocate::keeps(b, z, y, g),
        relocate::keeps(b, y, z, g),
{
    hide(apply);
    hide(fixed);
    hide(released);
    hide(warpgroup::together);
    hide(grouped::terminal);
    hide(separated);
    hide(clear);
    hide(bits);
    hide(ideals);
    lemma_frame(l, p, b, q, z, h, y);
    selection::lemma_independent(b, z.xs, g, h);
    assert forall|j: int| 0 <= j < z.xs.len() implies {
        let a = z.xs[j].visits;
        let v = (#[trigger] y.xs[j]).visits;
        &&& a.len() <= v.len()
        &&& forall|k: int| 0 <= k < a.len() ==> #[trigger] v[k] == a[k]
        &&& !(h <= j < h + warpgroup::width(b, z.xs, h)) ==> y.xs[j] == z.xs[j] && y.views[j]
            == z.views[j]
    } by {
        assert(member(b, z, h, y, j));
    }
    selection::lemma_frame(b, z.xs, y.xs, g, h);
    let i = (g, z.xs[g].group.round);
    assert(z.xs[g] == y.xs[g]);
    assert(!z.seen.dom().contains(i) && !y.seen.dom().contains(i));
    assert forall|j: int| g <= j < g + warpgroup::width(b, z.xs, g) implies (#[trigger] y.views[j])
        == z.views[j] by {
        assert(member(b, z, h, y, j));
    }
}

/// Removing the first publication cannot manufacture a conflict. Reinserting
/// it at the other end recovers the very same dynamic producer identities.
proof fn lemma_publications(
    z: Map<Issue, Access>,
    y: Map<Issue, Access>,
    u: Map<Issue, Access>,
    i: Issue,
    j: Issue,
)
    requires
        i != j,
        !z.dom().contains(i),
        !y.dom().contains(j),
        y == publish(z, i, y.get(i)),
        u == publish(y, j, u.get(j)),
        separated(u),
    ensures
        separated(publish(z, j, u.get(j))),
        publish(publish(z, j, u.get(j)), i, y.get(i)) == u,
{
    let t = publish(z, j, u.get(j));
    assert forall|k: Issue| t.dom().contains(k) implies u.get(k) == Some(#[trigger] t[k]) by {
        if k != j {
            assert(k != i);
        }
    }
    assert forall|a: Issue, d: Issue|
        #![trigger t[a],t[d]]
        a != d && t.dom().contains(a) && t.dom().contains(d) && t[a].generation
            == t[d].generation implies compatible(t[a].reads, t[a].writes.dom(), t[d]) by {
        assert(u[a] == t[a] && u[d] == t[d]);
    }
    assert(publish(t, i, y.get(i)) =~= u);
}

proof fn lemma_replay(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    u: Live,
    t: Live,
)
    requires
        apply(l, p, b, q, z, g) == Some(u),
        relocate::keeps(b, z, t, g),
        separated(relocate::project(b, z, u, t, g).seen),
    ensures
        apply(l, p, b, q, t, g) == Some(relocate::project(b, z, u, t, g)),
{
    hide(packet::service);
    hide(service);
    hide(packet::handles);
    hide(relocate::project);
    hide(separated);
    hide(warpgroup::ready);
    hide(warpgroup::together);
    assert(t.xs[g] == z.xs[g]);
    if packet::handles(b, g, z.xs[g]) {
        relocate::lemma_packet(l, p, b, q, z, g, u, t);
    } else {
        relocate::lemma_single(l, p, b, q, z, g, u, t);
    }
}

/// Outside `g`'s range the successful second step left the first result
/// intact. Projecting `h` onto the moved step therefore recovers `u`.
proof fn lemma_ranges(b: Cta, z: Live, h: int, y: Live, g: int, u: Live, t: Live)
    requires
        g != h,
        warpgroup::ready(b, z.xs, h),
        warpgroup::ready(b, z.xs, g),
        warpgroup::width(b, y.xs, g) == warpgroup::width(b, z.xs, g),
        t == relocate::project(b, y, u, z, g),
        z.xs.len() == y.xs.len() == u.xs.len(),
        z.views.len() == u.views.len() == u.xs.len(),
        forall|j: int| 0 <= j < y.xs.len() ==> #[trigger] member(b, y, g, u, j),
        forall|j: int| 0 <= j < z.xs.len() ==> #[trigger] member(b, z, h, y, j),
    ensures
        relocate::project(b, z, y, t, h).xs == u.xs,
        relocate::project(b, z, y, t, h).views == u.views,
{
    hide(warpgroup::ready);
    hide(warpgroup::together);
    hide(eligible);
    hide(grouped::terminal);
    selection::lemma_independent(b, z.xs, h, g);
    let a = relocate::project(b, z, y, t, h);
    assert forall|j: int| #![trigger a.xs[j]] #![trigger a.views[j]] 0 <= j < z.xs.len() implies {
        &&& a.xs[j] == u.xs[j]
        &&& a.views[j] == u.views[j]
    } by {
        assert(member(b, z, h, y, j) && member(b, y, g, u, j));
    }
    assert(a.xs =~= u.xs);
    assert(a.views =~= u.views);
}

/// If `h;g` really completed and both picks were initially ready, then
/// `g;h` completes with the same state AND the same ordered per-member logs.
pub proof fn lemma_swap(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: run::Trace,
    h: int,
    y: Live,
    g: int,
    u: Live,
) -> (t: Live)
    requires
        coherent(r.live),
        g != h,
        warpgroup::ready(b, r.live.xs, g),
        apply(l, p, b, q, r.live, h) == Some(y),
        apply(l, p, b, q, y, g) == Some(u),
    ensures
        apply(l, p, b, q, r.live, g) == Some(t),
        apply(l, p, b, q, t, h) == Some(u),
        run::record(b, run::record(b, r, h, y), g, u) == run::record(
            b,
            run::record(b, r, g, t),
            h,
            u,
        ),
{
    hide(apply);
    hide(member);
    hide(warpgroup::ready);
    hide(warpgroup::width);
    hide(relocate::keeps);
    hide(run::record);
    hide(separated);
    hide(clear);
    hide(publish);
    let z = r.live;
    lemma_frame(l, p, b, q, z, h, y);
    lemma_pending(l, p, b, q, z, h, y, g);
    lemma_frame(l, p, b, q, y, g, u);
    let i = (h, z.xs[h].group.round);
    let j = (g, y.xs[g].group.round);
    lemma_publications(z.seen, y.seen, u.seen, i, j);
    let t = relocate::project(b, y, u, z, g);
    lemma_replay(l, p, b, q, y, g, u, z);
    lemma_frame(l, p, b, q, z, g, t);
    lemma_pending(l, p, b, q, z, g, t, h);
    lemma_ranges(b, z, h, y, g, u, t);
    assert(relocate::project(b, z, y, t, h) == u);
    lemma_replay(l, p, b, q, z, h, y, t);
    run::lemma_swap_log(b, r, h, y, g, t, u);
    t
}

} // verus!
