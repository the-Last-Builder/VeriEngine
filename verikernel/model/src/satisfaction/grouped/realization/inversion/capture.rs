//! The frontier only grows: visits are appended, issued records are never
//! replaced and every new record belongs to the current release or later.
use super::*;

verus! {

spec fn extends(z: Live, t: Live, g: int) -> bool {
    let x = z.xs[g];
    let y = t.xs[g];
    let i = (g, x.group.round);
    &&& z.xs.len() == t.xs.len() && t.views.len() == t.xs.len()
    &&& t.xs == z.xs.update(g, y) && t.views == z.views.update(g, t.views[g])
    &&& x.group.status is Ready && released_at(z.xs, x.visits)
    &&& x.visits.len() <= y.visits.len()
    &&& forall|k: int| 0 <= k < x.visits.len() ==> #[trigger] y.visits[k] == x.visits[k]
    &&& !z.seen.dom().contains(i) && separated(z.seen) && separated(t.seen)
    &&& forall|j: Issue| j != i ==> #[trigger] t.seen.get(j) == z.seen.get(j)
    &&& t.seen.dom().contains(i) ==> t.seen[i].generation == x.visits.len() && y.group.round == i.1
        + 1
}

proof fn lemma_released(z: Live, t: Live, g: int, v: Seq<nat>)
    requires
        0 <= g < z.xs.len(),
        extends(z, t, g),
        released_at(z.xs, v),
    ensures
        released_at(t.xs, v),
        v.len() <= z.xs[g].visits.len(),
{
    hide(separated);
    assert forall|h: int| 0 <= h < t.xs.len() implies {
        let u = (#[trigger] t.xs[h]).visits;
        &&& v.len() <= u.len() && forall|k: int| 0 <= k < v.len() ==> #[trigger] u[k] == v[k]
    } by {
        let a = z.xs[h].visits;
        assert(v.len() <= a.len());
        if h != g {
            assert(t.xs[h] == z.xs[h]);
        }
    }
}

/// An old edge keeps the very same released bits and mathematical halves.
proof fn lemma_earlier(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    t: Live,
    g: int,
    h: int,
    x: Local,
    v: Seq<Packed>,
    y: Local,
    u: Seq<Packed>,
)
    requires
        0 <= g < z.xs.len(),
        extends(z, t, g),
        (h, x.group.round) != (g, z.xs[g].group.round),
        edge(l, p, b, q, h, z, x, v, y, u),
    ensures
        edge(l, p, b, q, h, t, x, v, y, u),
{
    hide(at_work);
    hide(separated);
    hide(bits);
    hide(ideals);
    hide(step);
    hide(words::advance);
    hide(work::evaluate);
    let k = x.visits.len();
    lemma_released(z, t, g, x.visits);
    let i = (g, z.xs[g].group.round);
    assert(earlier(t.seen, z.seen, k)) by {
        assert forall|j: Issue|
            t.seen.dom().contains(j) && (#[trigger] t.seen[j]).generation < k implies z.seen.get(j)
            == Some(t.seen[j]) by {
            assert(j != i);
            assert(t.seen.get(j) == z.seen.get(j));
        }
    }
    if at_work(b, h, x) {
        assert(earlier(z.seen, t.seen, k)) by {
            assert forall|j: Issue|
                z.seen.dom().contains(j) && (#[trigger] z.seen[j]).generation
                    < k implies t.seen.get(j) == Some(z.seen[j]) by {
                assert(j != i);
                assert(t.seen.get(j) == z.seen.get(j));
            }
        }
        lemma_images(z.seen, t.seen, k);
    }
}

proof fn lemma_step(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    t: Live,
    g: int,
)
    requires
        service(l, p, b, q, z, g) == Some(t),
        separated(z.seen),
        !z.seen.dom().contains((g, z.xs[g].group.round)),
    ensures
        0 <= g < z.xs.len(),
        extends(z, t, g),
        ({
            let x = z.xs[g];
            let y = t.xs[g];
            &&& !(y.group.status is Fault)
            &&& if y.group.status is Retired {
                &&& grouped::terminal(b.lines, grouped::members(b.contexts, g), x.group.warp)
                &&& y == (Local { group: Group { status: Status::Retired, ..x.group }, ..x })
                    && t.views[g] == z.views[g]
            } else {
                &&& y.group.round == x.group.round + 1 && t.views[g].len() == 32
                &&& edge(l, p, b, q, g, t, x, z.views[g], y, t.views[g])
            }
        }),
{
    hide(separated);
    hide(at_work);
    hide(grouped::terminal);
    hide(grouped::advances);
    hide(placement::admissible);
    hide(work::evaluate);
    hide(work::choices::allowed);
    hide(placement::matrix::step);
    hide(footprint_at);
    hide(clear);
    hide(bits);
    hide(ideals);
    let x = z.xs[g];
    let y = t.xs[g];
    let k = x.visits.len();
    let i = (g, x.group.round);
    let v = z.views[g];
    assert(released_at(z.xs, x.visits)) by {
        assert forall|h: int| 0 <= h < z.xs.len() implies {
            let u = (#[trigger] z.xs[h]).visits;
            &&& k <= u.len() && forall|a: int| 0 <= a < k ==> #[trigger] u[a] == x.visits[a]
        } by {
            if k > 0 {
                assert(released(b, z.xs, k - 1, x.visits[k - 1]));
            }
            assert forall|a: int| 0 <= a < k implies #[trigger] z.xs[h].visits[a]
                == x.visits[a] by {
                assert(released(b, z.xs, a, x.visits[a]));
            }
        }
    }
    if at_work(b, g, x) {
        let reply = response(l, p, b, g, x, v, z.seen, q)->Some_0;
        let shared = bits(z.seen, k);
        let views = MatrixValues { packed: v, shared: ideals(z.seen, k) };
        work::lemma_effect(l, p, b, g, x, shared, views, q(i), reply);
        work::frame::lemma_frame(l, p, b, g, x, shared, views, q(i), reply);
        if let Some(a) = reply.event {
            lemma_add(z.seen, i, a);
            assert(earlier(z.seen, t.seen, k)) by {
                assert forall|j: Issue|
                    z.seen.dom().contains(j) && (#[trigger] z.seen[j]).generation
                        < k implies t.seen.get(j) == Some(z.seen[j]) by {
                    assert(j != i);
                }
            }
            assert(earlier(t.seen, z.seen, k)) by {
                assert forall|j: Issue|
                    t.seen.dom().contains(j) && (#[trigger] t.seen[j]).generation
                        < k implies z.seen.get(j) == Some(t.seen[j]) by {
                    assert(j != i);
                }
            }
            lemma_images(z.seen, t.seen, k);
        }
    } else {
        assert(t.seen == z.seen);
        if at_barrier(b.lines, grouped::members(b.contexts, g), x.group.warp) {
            lemma_arrival(b, g, x);
        }
    }
    assert(extends(z, t, g));
    lemma_released(z, t, g, x.visits);
}

/// Append only on an advance. A Ret merely closes the current vertex.
spec fn update(r: Path, t: Live, g: int, h: int) -> Path {
    if h == g && t.xs[g].group.status is Ready {
        Path { states: r.states.push(t.xs[g]), views: r.views.push(t.views[g]) }
    } else {
        r
    }
}

proof fn lemma_update(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    t: Live,
    g: int,
    h: int,
    r: Path,
)
    requires
        0 <= g < z.xs.len(),
        0 <= h < z.xs.len(),
        path(l, p, b, q, z, h, r),
        extends(z, t, g),
        !(t.xs[g].group.status is Fault),
        ({
            let x = z.xs[g];
            let y = t.xs[g];
            if y.group.status is Retired {
                &&& grouped::terminal(b.lines, grouped::members(b.contexts, g), x.group.warp)
                &&& y == (Local { group: Group { status: Status::Retired, ..x.group }, ..x })
                    && t.views[g] == z.views[g]
            } else {
                &&& y.group.round == x.group.round + 1 && t.views[g].len() == 32
                &&& edge(l, p, b, q, g, t, x, z.views[g], y, t.views[g])
            }
        }),
    ensures
        path(l, p, b, q, t, h, update(r, t, g, h)),
{
    hide(edge);
    hide(released_at);
    hide(separated);
    hide(grouped::terminal);
    let r2 = update(r, t, g, h);
    let x = z.xs[h];
    let y = t.xs[h];
    if h != g {
        assert(y == x && r2 == r);
        if x.group.status is Retired {
            lemma_released(z, t, g, x.visits);
        }
    } else {
        assert(r.states.last() == x);
        if y.group.status is Retired {
            lemma_released(z, t, g, x.visits);
        }
    }
    assert(shape(b.init, r2, y, t.views[h])) by {
        assert forall|n: int| 0 <= n < r2.states.len() implies {
            let a = #[trigger] r2.states[n];
            &&& a.group.status is Ready && a.group.round == n && r2.views[n].len() == 32
        } by {
            if n < r.states.len() {
                assert(r.states[n] == r2.states[n]);
            }
        }
    }
    assert forall|n: int| 0 <= n < y.group.round implies #[trigger] edge(
        l,
        p,
        b,
        q,
        h,
        t,
        r2.states[n],
        r2.views[n],
        r2.states[n + 1],
        r2.views[n + 1],
    ) by {
        if n < x.group.round {
            assert(r.states[n].group.round == n);
            lemma_earlier(
                l,
                p,
                b,
                q,
                z,
                t,
                g,
                h,
                r.states[n],
                r.views[n],
                r.states[n + 1],
                r.views[n + 1],
            );
        } else {
            assert(h == g && r2.states[n] == x && r2.states[n + 1] == y);
        }
    }
}

pub(super) proof fn lemma_capture(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    s: Seq<int>,
    t: Live,
) -> (log: Seq<Path>)
    requires
        execute(l, p, b, q, s) == Some(t),
        ordinary(l, p, b, q, s),
    ensures
        recorded(l, p, b, q, t, log),
    decreases s.len(),
{
    hide(separated);
    hide(edge);
    hide(service);
    hide(grouped::terminal);
    hide(released_at);
    hide(placement::admissible);
    hide(fixed);
    if s.len() == 0 {
        let r = Path { states: seq![start(b.init)], views: seq![words::start()] };
        let log = Seq::new(b.warps, |_: int| r);
        assert(separated(t.seen)) by {
            reveal(separated);
        }
        assert forall|h: int| 0 <= h < b.warps implies #[trigger] path(
            l,
            p,
            b,
            q,
            t,
            h,
            log[h],
        ) by {
            assert(t.xs[h] == start(b.init));
            assert(shape(b.init, r, t.xs[h], t.views[h]));
        }
        log
    } else {
        let u = s.drop_last();
        let z = execute(l, p, b, q, u)->Some_0;
        let g = s.last();
        assert(u.push(g) == s);
        lemma_select(l, p, b, q, u, g);
        let log = lemma_capture(l, p, b, q, u, z);
        let i = (g, z.xs[g].group.round);
        lemma_step(l, p, b, q, z, t, g);
        let next = Seq::new(b.warps, |h: int| update(log[h], t, g, h));
        assert forall|h: int| 0 <= h < b.warps implies #[trigger] path(
            l,
            p,
            b,
            q,
            t,
            h,
            next[h],
        ) by {
            lemma_update(l, p, b, q, z, t, g, h, log[h]);
        }
        assert forall|j: Issue| #[trigger] t.seen.dom().contains(j) implies 0 <= j.0 < b.warps
            && j.1 < t.xs[j.0].group.round by {
            if j != i {
                assert(t.seen.get(j) == z.seen.get(j));
                assert(z.seen.dom().contains(j));
                if j.0 == g {
                    assert(z.xs[g].group.round <= t.xs[g].group.round);
                } else {
                    assert(t.xs[j.0] == z.xs[j.0]);
                }
            }
        }
        next
    }
}

} // verus!
