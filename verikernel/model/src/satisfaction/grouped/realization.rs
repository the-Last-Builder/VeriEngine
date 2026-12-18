//! A candidate contains local paths, not a hardware service order. Each
//! nonterminal edge is checked on the image from strictly older releases.
//! The callback in `Cta` indexes the paths only; it is never consulted by
//! physical dispatch to obtain a value or decide whether an edge is legal.
use super::barrier::{service::*, *};
use super::publication::*;
use super::visibility::*;
use super::work::{self, choices::Request, Reply};
use crate::launch::{placement, CoreLaunch};
use crate::warp::matrix::values::MatrixValues;
use crate::warp::rounds::words::{self, Packed};
use vstd::prelude::*;

pub mod completion;
pub mod dispatch;
pub mod history;
pub mod inversion;
pub mod origin;
pub mod outcome;
pub mod packet;
pub mod relocate;

verus! {

pub type Requests = spec_fn(Issue) -> Request;

pub ghost struct Family {
    pub cta: Cta,
    pub paths: Seq<Seq<Local>>,
    pub views: Seq<Seq<Seq<Packed>>>,
    pub events: Map<Issue, Access>,
}

pub open spec fn inside(f: Family, g: int, n: int) -> bool {
    0 <= g < f.paths.len() && 0 <= n && n + 1 < f.paths[g].len()
}

pub open spec fn response(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    g: int,
    x: Local,
    packed: Seq<Packed>,
    events: Map<Issue, Access>,
    q: Requests,
) -> Option<Reply> {
    let k = x.visits.len();
    work::evaluate(
        l,
        p,
        b,
        g,
        x,
        bits(events, k),
        MatrixValues { packed, shared: ideals(events, k) },
        q((g, x.group.round)),
    )
}

pub open spec fn checked(
    l: &CoreLaunch,
    p: placement::Placement,
    f: Family,
    q: Requests,
    g: int,
    n: int,
) -> bool
    recommends
        inside(f, g, n),
{
    let b = f.cta;
    let x = f.paths[g][n];
    let v = f.views[g][n];
    let u = f.views[g][n + 1];
    let e = f.events.get((g, n as nat));
    if at_work(b, g, x) {
        response(l, p, b, g, x, v, f.events, q) matches Some(y) && {
            &&& (b.work)(g, x) == Some(y.warp)
            &&& u == y.packed && e == y.event
        }
    } else {
        e is None && u == words::advance(b.lines, x.group.warp, v)
    }
}

pub open spec fn realized(l: &CoreLaunch, p: placement::Placement, f: Family, q: Requests) -> bool {
    let b = f.cta;
    &&& balanced(b, f.paths) && f.views.len() == b.warps
    &&& placement::admissible(l, p) && b.contexts[0].target_arch == l.target_arch
    &&& separated(f.events)
    &&& forall|i: Issue| #[trigger] f.events.dom().contains(i) ==> inside(f, i.0, i.1 as int)
    &&& forall|g: int|
        0 <= g < b.warps ==> {
            let row = #[trigger] f.views[g];
            &&& row.len() == f.paths[g].len() && row[0] == words::start()
            &&& forall|n: int| 0 <= n < row.len() ==> (#[trigger] row[n]).len() == 32
        }
    &&& forall|g: int, n: int| inside(f, g, n) ==> #[trigger] checked(l, p, f, q, g, n)
}

/// No indexing assumption on the access generation or the instruction:
/// both must follow from the checked physical response, even on a store.
pub proof fn lemma_indexed(l: &CoreLaunch, p: placement::Placement, f: Family, q: Requests)
    requires
        realized(l, p, f, q),
    ensures
        indexed(f.cta, f.paths, f.events),
{
    hide(at_work);
    hide(work::evaluate);
    hide(placement::admissible);
    hide(words::advance);
    hide(executable);
    hide(separated);
    hide(bits);
    hide(ideals);
    let b = f.cta;
    let e = f.events;
    assert forall|i: Issue| #[trigger] e.dom().contains(i) implies {
        let (g, n) = i;
        let x = f.paths[g][n as int];
        &&& 0 <= g < f.paths.len() && n + 1 < f.paths[g].len()
        &&& at_work(b, g, x)
        &&& e[i].generation == x.visits.len()
    } by {
        let (g, n) = i;
        let x = f.paths[g][n as int];
        assert(inside(f, g, n as int));
        assert(f.views[g].len() == f.paths[g].len());
        let packed = f.views[g][n as int];
        assert(checked(l, p, f, q, g, n as int));
        let y = response(l, p, b, g, x, packed, e, q)->Some_0;
        let k = x.visits.len();
        work::lemma_effect(
            l,
            p,
            b,
            g,
            x,
            bits(e, k),
            MatrixValues { packed, shared: ideals(e, k) },
            q((g, x.group.round)),
            y,
        );
    }
}

/// A service checks conflicts before reading the returned word or its
/// initialization status. This does not look into the family being proved.
pub open spec fn safe_issue(b: Cta, g: int, x: Local, seen: Map<Issue, Access>) -> bool {
    if at_work(b, g, x) {
        let w = x.group.warp;
        let (r, d) = footprint_at(b.lines[w.threads[0].pc as int]->Inst_inst, w);
        clear(seen, x.visits.len(), r, d)
    } else {
        true
    }
}

/// Project only what has already been serviced. The actual machine below
/// starts at empty images and never reads this reference projection.
pub ghost struct Live {
    pub xs: Seq<Local>,
    pub views: Seq<Seq<Packed>>,
    pub seen: Map<Issue, Access>,
}

pub open spec fn image(f: Family, s: Seq<int>) -> Live {
    let xs = run(f.cta, s);
    Live {
        xs,
        views: Seq::new(xs.len(), |g: int| f.views[g][xs[g].group.round as int]),
        seen: committed(f.events, xs),
    }
}

pub open spec fn publish(seen: Map<Issue, Access>, i: Issue, e: Option<Access>) -> Map<
    Issue,
    Access,
> {
    match e {
        Some(a) => seen.insert(i, a),
        None => seen,
    }
}

/// The eligible selection has no callback or reference images. In
/// particular, a failed transfer cannot be mistaken for a stuttering round.
pub open spec fn service(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
) -> Option<Live> {
    if !eligible(b, z.xs, g) || z.views.len() != z.xs.len() {
        None
    } else {
        let x = z.xs[g];
        let v = z.views[g];
        if !safe_issue(b, g, x, z.seen) {
            None
        } else if at_work(b, g, x) {
            match response(l, p, b, g, x, v, z.seen, q) {
                None => None,
                Some(y) => {
                    let t = Local {
                        group: super::Group { round: x.group.round + 1, warp: y.warp, ..x.group },
                        ..x
                    };
                    Some(
                        Live {
                            xs: z.xs.update(g, t),
                            views: z.views.update(g, y.packed),
                            seen: publish(z.seen, (g, x.group.round), y.event),
                        },
                    )
                },
            }
        } else {
            let t = step(b, g, x);
            if t.group.status is Fault {
                None
            } else {
                let u = if t.group.status is Retired {
                    v
                } else {
                    words::advance(b.lines, x.group.warp, v)
                };
                Some(Live { xs: z.xs.update(g, t), views: z.views.update(g, u), ..z })
            }
        }
    }
}

/// Each CTA starts with one independent register bank per warp and no
/// publications. The launch obligations apply even to an empty schedule.
pub open spec fn initial(b: Cta) -> Live {
    Live {
        xs: Seq::new(b.warps, |_: int| start(b.init)),
        views: Seq::new(b.warps, |_: int| words::start()),
        seen: Map::empty(),
    }
}

pub open spec fn trace(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    s: Seq<int>,
) -> Option<dispatch::run::Trace> {
    if fixed(b) && placement::admissible(l, p) && b.contexts[0].target_arch == l.target_arch {
        dispatch::run::steps(l, p, b, q, dispatch::run::empty(initial(b)), s)
    } else {
        None
    }
}

/// Execution is the live projection of the logged physical transition.
/// The response callback and the log are never consulted to enable a step.
pub open spec fn execute(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    s: Seq<int>,
) -> Option<Live> {
    match trace(l, p, b, q, s) {
        Some(t) => Some(t.live),
        None => None,
    }
}

pub proof fn lemma_select(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    s: Seq<int>,
    g: int,
)
    ensures
        execute(l, p, b, q, s.push(g)) == match execute(l, p, b, q, s) {
            Some(z) => dispatch::apply(l, p, b, q, z, g),
            None => None,
        },
        trace(l, p, b, q, s.push(g)) == match trace(l, p, b, q, s) {
            Some(r) => match dispatch::apply(l, p, b, q, r.live, g) {
                Some(y) => Some(dispatch::run::record(b, r, g, y)),
                None => None,
            },
            None => None,
        },
{
    hide(placement::admissible);
    hide(fixed);
    hide(initial);
    hide(dispatch::apply);
    assert(s.push(g).drop_last() =~= s);
    assert(s.push(g).last() == g);
}

proof fn lemma_disabled(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
)
    requires
        !eligible(b, z.xs, g),
    ensures
        dispatch::apply(l, p, b, q, z, g) is None,
{
    hide(eligible);
    hide(packet::handles);
    hide(packet::bound);
    hide(warpgroup::together);
    hide(response);
    hide(safe_issue);
}

/// At this frontier the next issue is the actual reached vertex. A
/// terminal service consumes no issue; there is no fabricated end record.
pub proof fn lemma_frontier(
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
        eligible(f.cta, run(f.cta, s), g),
    ensures
        ({
            let b = f.cta;
            let z = image(f, s);
            let x = z.xs[g];
            let n = x.group.round as int;
            let t = step(b, g, x);
            let path = f.paths[g];
            &&& 0 <= g < b.warps && 0 <= n < path.len() && x == path[n]
            &&& x.group.status is Ready && z.views[g] == f.views[g][n]
            &&& if n + 1 < path.len() {
                &&& t == path[n + 1] && t.group.status is Ready && t.group.round == n + 1
                &&& checked(l, p, f, q, g, n)
            } else {
                &&& t.group.status is Retired && t.group.round == n && !at_work(b, g, x)
                &&& !f.events.dom().contains((g, x.group.round))
            }
        }),
{
    hide(step);
    hide(checked);
    hide(at_work);
    hide(super::terminal);
    hide(committed);
    hide(separated);
    let b = f.cta;
    lemma_services(b, f.paths, s);
    let x = run(b, s)[g];
    let path = f.paths[g];
    let n = x.group.round as int;
    assert(tracks(path, x));
    assert(executable(b, g, path));
    assert(path[n].group.status is Ready);
    assert(x == path[n]);
    if n + 1 == path.len() {
        lemma_ret(b, g, x);
    }
}

/// Recover the physical response at this exact issue. The reference
/// family is allowed to mention later writes, the reached image is not.
pub proof fn lemma_issue(
    l: &CoreLaunch,
    p: placement::Placement,
    f: Family,
    q: Requests,
    s: Seq<int>,
    g: int,
) -> (y: Reply)
    requires
        realized(l, p, f, q),
        admissible(f.cta, s),
        eligible(f.cta, run(f.cta, s), g),
        at_work(f.cta, g, run(f.cta, s)[g]),
    ensures
        ({
            let b = f.cta;
            let z = image(f, s);
            let x = z.xs[g];
            let n = x.group.round as int;
            let t = step(b, g, x);
            &&& safe_issue(b, g, x, z.seen) && separated(z.seen)
            &&& response(l, p, b, g, x, z.views[g], z.seen, q) == Some(y)
            &&& t == (Local {
                group: super::Group { round: x.group.round + 1, warp: y.warp, ..x.group },
                ..x
            })
            &&& f.views[g][n + 1] == y.packed && f.events.get((g, x.group.round)) == y.event
        }),
{
    hide(at_work);
    hide(step);
    hide(placement::admissible);
    hide(balanced);
    hide(separated);
    hide(committed);
    hide(words::advance);
    hide(work::evaluate);
    hide(bits);
    hide(ideals);
    hide(footprint_at);
    hide(crate::launch::placement::matrix::step);
    hide(work::choices::allowed);
    let b = f.cta;
    let z = image(f, s);
    let x = z.xs[g];
    let n = x.group.round as int;
    let k = x.visits.len();
    let v = z.views[g];
    let w = x.group.warp;
    let inst = b.lines[w.threads[0].pc as int]->Inst_inst;
    lemma_indexed(l, p, f, q);
    lemma_frontier(l, p, f, q, s, g);
    lemma_visible(b, f.paths, s, g, f.events);
    lemma_external(b, g, x);
    assert(checked(l, p, f, q, g, n));
    let y = response(l, p, b, g, x, v, z.seen, q)->Some_0;
    work::lemma_effect(
        l,
        p,
        b,
        g,
        x,
        bits(z.seen, k),
        MatrixValues { packed: v, shared: ideals(z.seen, k) },
        q((g, x.group.round)),
        y,
    );
    if y.event is Some {
        lemma_clear(f.events, z.xs, g);
    } else {
        reveal(footprint_at);
        reveal(at_work);
        assert(footprint_at(inst, w) == (Set::<int>::empty(), Set::<int>::empty()));
    }
    y
}

/// Filter by the old and new round counts, not by the selected static PC.
proof fn lemma_publish(e: Map<Issue, Access>, xs: Seq<Local>, g: int, t: Local)
    requires
        0 <= g < xs.len(),
        xs[g].group.round <= t.group.round <= xs[g].group.round + 1,
        xs[g].group.round == t.group.round ==> !e.dom().contains((g, xs[g].group.round)),
    ensures
        ({
            let i = (g, xs[g].group.round);
            committed(e, xs.update(g, t)) == publish(committed(e, xs), i, e.get(i))
        }),
{
    let i = (g, xs[g].group.round);
    let before = committed(e, xs);
    let after = committed(e, xs.update(g, t));
    let next = publish(before, i, e.get(i));
    assert(after =~= next) by {
        assert forall|j: Issue| #[trigger] after.dom().contains(j) <==> next.dom().contains(j) by {
            if j.0 == g && j.1 == i.1 {
                assert(j == i);
            }
        }
        assert forall|j: Issue| after.dom().contains(j) implies #[trigger] after[j] == next[j] by {
            if j == i {
                assert(e.dom().contains(i));
            }
        }
    }
}

/// Every eligible selection can actually be serviced. In particular no
/// conflict, failed read or empty numerical result is pruned by a schedule.
pub proof fn lemma_service(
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
        eligible(f.cta, run(f.cta, s), g),
    ensures
        admissible(f.cta, s.push(g)),
        safe_issue(f.cta, g, run(f.cta, s)[g], image(f, s).seen),
        service(l, p, f.cta, q, image(f, s), g) == Some(image(f, s.push(g))),
{
    hide(step);
    hide(at_work);
    hide(balanced);
    hide(placement::admissible);
    hide(committed);
    hide(words::advance);
    hide(response);
    hide(run);
    hide(separated);
    hide(footprint_at);
    hide(clear);
    let b = f.cta;
    let z = image(f, s);
    let x = z.xs[g];
    let n = x.group.round as int;
    let t = step(b, g, x);
    let i = (g, x.group.round);
    let next = image(f, s.push(g));
    lemma_frontier(l, p, f, q, s, g);
    lemma_extend(b, s, g);
    lemma_publish(f.events, z.xs, g, t);
    assert(next.xs == z.xs.update(g, t));
    assert(next.views =~= z.views.update(g, f.views[g][t.group.round as int])) by {
        assert forall|h: int| 0 <= h < next.xs.len() && h != g implies #[trigger] next.views[h]
            == z.views[h] by {
            assert(next.xs[h] == z.xs[h]);
        }
    }
    if at_work(b, g, x) {
        lemma_issue(l, p, f, q, s, g);
    } else if t.group.status is Ready {
        assert(checked(l, p, f, q, g, n));
        assert(f.events.get(i) is None);
    }
}

/// Both directions matter: no missing eligible transition, no admitted
/// service prefix outside the original fixed-membership scheduling rules.
pub proof fn lemma_execution(
    l: &CoreLaunch,
    p: placement::Placement,
    f: Family,
    q: Requests,
    s: Seq<int>,
)
    requires
        realized(l, p, f, q),
    ensures
        execute(l, p, f.cta, q, s) == if admissible(f.cta, s) {
            Some(image(f, s))
        } else {
            None
        },
    decreases s.len(),
{
    hide(step);
    hide(at_work);
    hide(checked);
    hide(placement::admissible);
    hide(fixed);
    hide(eligible);
    hide(separated);
    hide(safe_issue);
    hide(service);
    hide(dispatch::apply);
    let b = f.cta;
    if s.len() == 0 {
        let z = image(f, s);
        assert(z.xs =~= Seq::new(b.warps, |_: int| start(b.init)));
        assert(z.views =~= Seq::new(b.warps, |_: int| words::start())) by {
            assert forall|g: int| 0 <= g < b.warps implies #[trigger] z.views[g]
                == words::start() by {
                assert(z.xs[g].group.round == 0);
                assert(f.views[g][0] == words::start());
            }
        }
        assert(z.seen =~= Map::<Issue, Access>::empty()) by {
            assert forall|i: Issue| !(#[trigger] z.seen.dom().contains(i)) by {
                if 0 <= i.0 < z.xs.len() {
                    assert(z.xs[i.0].group.round == 0);
                }
            }
        }
    } else {
        let u = s.drop_last();
        let g = s.last();
        lemma_execution(l, p, f, q, u);
        assert(u.push(g) == s);
        lemma_select(l, p, b, q, u, g);
        if admissible(b, u) {
            if eligible(b, run(b, u), g) {
                lemma_service(l, p, f, q, u, g);
                dispatch::lemma_ordinary(l, p, b, q, image(f, u), g, image(f, s));
            } else {
                lemma_disabled(l, p, b, q, image(f, u), g);
            }
        }
    }
}

} // verus!
