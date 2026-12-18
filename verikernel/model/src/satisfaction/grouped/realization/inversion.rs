//! Extract a balanced family from one complete service sequence. There
//! is no executable search over schedules. The recorded paths and work
//! callback disappear on erasure; only the actual service choices matter.
use super::*;
use crate::satisfaction::grouped::{self, Group, Status};

mod capture;

verus! {

/// A path retains its final Ret vertex, not a second, retired copy.
ghost struct Path {
    states: Seq<Local>,
    views: Seq<Seq<Packed>>,
}

spec fn shape(init: crate::operational::ThreadState, r: Path, x: Local, v: Seq<Packed>) -> bool {
    &&& r.states.len() == r.views.len() == x.group.round + 1
    &&& r.states[0] == start(init) && r.views[0] == words::start()
    &&& r.states.last() == (Local { group: Group { status: Status::Ready, ..x.group }, ..x })
    &&& r.views.last() == v
    &&& forall|n: int|
        0 <= n < r.states.len() ==> {
            let y = #[trigger] r.states[n];
            &&& y.group.status is Ready && y.group.round == n && r.views[n].len() == 32
        }
}

spec fn released_at(xs: Seq<Local>, v: Seq<nat>) -> bool {
    forall|h: int|
        0 <= h < xs.len() ==> {
            let u = (#[trigger] xs[h]).visits;
            &&& v.len() <= u.len() && forall|k: int| 0 <= k < v.len() ==> #[trigger] u[k] == v[k]
        }
}

/// These are the earlier rounds of just this path. Every subsequent
/// issue, on any warp, must belong to this generation or a later one.
spec fn edge(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    g: int,
    z: Live,
    x: Local,
    v: Seq<Packed>,
    y: Local,
    u: Seq<Packed>,
) -> bool {
    let i = (g, x.group.round);
    &&& released_at(z.xs, x.visits)
    &&& if at_work(b, g, x) {
        response(l, p, b, g, x, v, z.seen, q) matches Some(a) && {
            &&& y == (Local {
                group: Group { round: x.group.round + 1, warp: a.warp, ..x.group },
                ..x
            })
            &&& u == a.packed && z.seen.get(i) == a.event
        }
    } else {
        &&& y == step(b, g, x)
        &&& u == words::advance(b.lines, x.group.warp, v) && z.seen.get(i) is None
    }
}

spec fn path(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    r: Path,
) -> bool {
    let x = z.xs[g];
    &&& shape(b.init, r, x, z.views[g])
    &&& !(x.group.status is Fault)
    &&& x.group.status is Retired ==> {
        &&& released_at(z.xs, x.visits)
        &&& grouped::terminal(b.lines, grouped::members(b.contexts, g), x.group.warp)
    }
    &&& forall|n: int|
        0 <= n < x.group.round ==> #[trigger] edge(
            l,
            p,
            b,
            q,
            g,
            z,
            r.states[n],
            r.views[n],
            r.states[n + 1],
            r.views[n + 1],
        )
}

spec fn recorded(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    log: Seq<Path>,
) -> bool {
    &&& fixed(b) && placement::admissible(l, p) && b.contexts[0].target_arch == l.target_arch
    &&& log.len() == b.warps == z.xs.len() == z.views.len()
    &&& separated(z.seen)
    &&& forall|i: Issue| #[trigger]
        z.seen.dom().contains(i) ==> 0 <= i.0 < b.warps && i.1 < z.xs[i.0].group.round
    &&& forall|g: int| 0 <= g < b.warps ==> #[trigger] path(l, p, b, q, z, g, log[g])
}

/// Read a successor, never a free response chosen by the checker. Round
/// ordinals, rather than PCs or register bits, distinguish repeated work.
spec fn family(b: Cta, z: Live, log: Seq<Path>) -> Family {
    let work = |g: int, x: Local|
        {
            let n = x.group.round as int;
            if 0 <= g < log.len() && n + 1 < log[g].states.len() && log[g].states[n] == x {
                Some(log[g].states[n + 1].group.warp)
            } else {
                None
            }
        };
    Family {
        cta: Cta { work, ..b },
        paths: Seq::new(log.len(), |g: int| log[g].states),
        views: Seq::new(log.len(), |g: int| log[g].views),
        events: z.seen,
    }
}

proof fn lemma_edge(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    log: Seq<Path>,
    g: int,
    n: int,
)
    requires
        recorded(l, p, b, q, z, log),
        0 <= g < b.warps,
        0 <= n < z.xs[g].group.round,
    ensures
        ({
            let f = family(b, z, log);
            &&& step(f.cta, g, f.paths[g][n]) == f.paths[g][n + 1]
            &&& checked(l, p, f, q, g, n)
        }),
{
    hide(placement::admissible);
    hide(separated);
    hide(released_at);
    hide(grouped::attempt);
    hide(grouped::terminal);
    hide(words::advance);
    hide(bits);
    hide(ideals);
    hide(placement::matrix::step);
    hide(placement::smem_base_step);
    hide(work::choices::resolve);
    let f = family(b, z, log);
    let r = log[g];
    let x = r.states[n];
    let y = r.states[n + 1];
    let v = r.views[n];
    assert(path(l, p, b, q, z, g, r));
    assert(edge(l, p, b, q, g, z, x, v, y, r.views[n + 1]));
    assert(x.group.round == n);
    assert(at_work(f.cta, g, x) == at_work(b, g, x));
    if at_work(b, g, x) {
        lemma_external(f.cta, g, x);
        assert((f.cta.work)(g, x) == Some(y.group.warp));
        assert(response(l, p, f.cta, g, x, v, z.seen, q) == response(l, p, b, g, x, v, z.seen, q));
    }
}

/// A single-warp family cannot represent a four-warp edge. This inverse
/// only concerns ordinary selections; unused packet sites do not matter.
pub open spec fn ordinary(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    s: Seq<int>,
) -> bool
    decreases s.len(),
{
    if s.len() == 0 {
        true
    } else {
        let u = s.drop_last();
        let g = s.last();
        &&& ordinary(l, p, b, q, u)
        &&& execute(l, p, b, q, u) matches Some(z) && !packet::handles(b, g, z.xs[g])
    }
}

/// Recover all local response witnesses from one completed ordinary run.
pub proof fn lemma_extract(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    s: Seq<int>,
    z: Live,
) -> (f: Family)
    requires
        execute(l, p, b, q, s) == Some(z),
        ordinary(l, p, b, q, s),
        grouped::finished(groups(z.xs)),
    ensures
        realized(l, p, f, q),
        f.events == z.seen,
        f.cta.lines == b.lines,
        f.cta.contexts == b.contexts,
        f.cta.warps == b.warps,
        f.cta.init == b.init,
        forall|g: int|
            0 <= g < b.warps ==> {
                let x = #[trigger] z.xs[g];
                &&& f.paths[g].len() == x.group.round + 1 && f.paths[g].last().group.warp
                    == x.group.warp
                &&& f.paths[g].last().visits == x.visits && f.views[g].last() == z.views[g]
            },
{
    hide(step);
    hide(execute);
    hide(checked);
    hide(edge);
    hide(grouped::terminal);
    hide(placement::admissible);
    hide(separated);
    let log = capture::lemma_capture(l, p, b, q, s, z);
    let f = family(b, z, log);
    assert forall|g: int| 0 <= g < b.warps implies {
        let x = #[trigger] z.xs[g];
        let r = log[g];
        &&& path(l, p, b, q, z, g, r)
        &&& x.group.status is Retired
        &&& f.paths[g].len() == x.group.round + 1 && f.paths[g].last().group.warp == x.group.warp
        &&& f.paths[g].last().visits == x.visits && f.views[g].last() == z.views[g]
        &&& f.paths[g].last().visits == f.paths[0].last().visits
    } by {
        assert(path(l, p, b, q, z, g, log[g]));
        assert(path(l, p, b, q, z, 0, log[0]));
        assert(groups(z.xs)[g].status is Retired);
        assert(groups(z.xs)[0].status is Retired);
        assert(z.xs[g].visits =~= z.xs[0].visits);
    }
    assert forall|g: int, n: int| inside(f, g, n) implies {
        &&& #[trigger] checked(l, p, f, q, g, n)
        &&& step(f.cta, g, f.paths[g][n]) == f.paths[g][n + 1]
    } by {
        assert(path(l, p, b, q, z, g, log[g]));
        lemma_edge(l, p, b, q, z, log, g, n);
    }
    assert forall|g: int| 0 <= g < b.warps implies {
        let path = #[trigger] f.paths[g];
        &&& executable(f.cta, g, path)
        &&& path.last().visits == f.paths[0].last().visits
    } by {
        assert(path(l, p, b, q, z, g, log[g]));
        assert(z.xs[g].group.status is Retired);
        assert forall|n: int| 0 <= n && n + 1 < f.paths[g].len() implies #[trigger] step(
            f.cta,
            g,
            f.paths[g][n],
        ) == f.paths[g][n + 1] by {
            assert(checked(l, p, f, q, g, n));
        }
    }
    assert forall|i: Issue| #[trigger] f.events.dom().contains(i) implies inside(
        f,
        i.0,
        i.1 as int,
    ) by {
        assert(path(l, p, b, q, z, i.0, log[i.0]));
    }
    assert forall|g: int| 0 <= g < f.cta.warps implies {
        let row = #[trigger] f.views[g];
        &&& row.len() == f.paths[g].len() && row[0] == words::start()
        &&& forall|n: int| 0 <= n < row.len() ==> (#[trigger] row[n]).len() == 32
    } by {
        let r = log[g];
        assert(path(l, p, b, q, z, g, r));
        assert forall|n: int| 0 <= n < r.views.len() implies (#[trigger] r.views[n]).len()
            == 32 by {
            assert(r.states[n].group.round == n);
        }
    }
    assert(balanced(f.cta, f.paths));
    f
}

} // verus!
