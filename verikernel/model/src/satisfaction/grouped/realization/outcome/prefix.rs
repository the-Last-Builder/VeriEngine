//! Restrict completed physical histories to a reached service boundary.
use super::physical::run::{self, Trace};
use super::physical::timeline::{self, *};
use super::*;

verus! {

/// Read the stamps backwards. A retiring selection has a logged prestate
/// but no round increment; every other selected member advances one round.
proof fn lemma_unrecord(b: Cta, r: Trace, g: int, y: Live)
    requires
        r.paths.len() == r.live.xs.len(),
        forall|h: int| 0 <= h < r.live.xs.len() ==> #[trigger] physical::member(b, r.live, g, y, h),
        stamped(b, run::record(b, r, g, y)),
    ensures
        stamped(b, r),
        forall|h: int|
            0 <= h < r.live.xs.len() && g <= h < g + warpgroup::width(b, r.live.xs, g)
                ==> stampable(b, h, #[trigger] r.live.xs[h]),
{
    hide(stampable);
    hide(warpgroup::width);
    hide(grouped::terminal);
    hide(fixed);
    hide(released);
    let t = run::record(b, r, g, y);
    assert forall|h: int| 0 <= h < r.paths.len() implies {
        let p = #[trigger] r.paths[h];
        let a = r.live.xs[h].group;
        &&& p.len() == a.round + if a.status is Retired {
            1int
        } else {
            0int
        }
        &&& forall|j: int| 0 <= j < p.len() ==> (#[trigger] p[j]).group.round == j
    } by {
        assert(physical::member(b, r.live, g, y, h));
        let p = r.paths[h];
        let post = y.xs[h].group;
        assert(t.paths[h].len() == post.round + if post.status is Retired {
            1int
        } else {
            0int
        });
        assert forall|j: int| 0 <= j < p.len() implies (#[trigger] p[j]).group.round == j by {
            assert(t.paths[h][j] == p[j]);
        }
    }
    assert forall|h: int, j: int|
        0 <= h < r.paths.len() && 0 <= j < r.paths[h].len() implies stampable(
        b,
        h,
        #[trigger] r.paths[h][j],
    ) by {
        assert(t.paths[h][j] == r.paths[h][j]);
    }
    assert forall|h: int|
        0 <= h < r.live.xs.len() && g <= h < g + warpgroup::width(
            b,
            r.live.xs,
            g,
        ) implies stampable(b, h, #[trigger] r.live.xs[h]) by {
        assert(t.paths[h][r.paths[h].len() as int] == r.live.xs[h]);
    }
}

/// The projection uses each trace's own publication map. Its fresh leader
/// key cannot add rows to an earlier instruction, even on a joint issue.
proof fn lemma_predecessor(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    r: Trace,
    g: int,
    y: Live,
)
    requires
        physical::coherent(r.live),
        r.paths.len() == r.live.xs.len(),
        physical::apply(l, p, b, q, r.live, g) == Some(y),
        forall|h: int| 0 <= h < r.live.xs.len() ==> #[trigger] physical::member(b, r.live, g, y, h),
        stamped(b, run::record(b, r, g, y)),
    ensures
        stamped(b, r),
        extension::extends(histories(b, r), histories(b, run::record(b, r, g, y))),
{
    hide(physical::apply);
    hide(physical::coherent);
    hide(physical::member);
    hide(warpgroup::width);
    hide(stamped);
    hide(stampable);
    hide(timeline::stream);
    let t = run::record(b, r, g, y);
    let ps = histories(b, r);
    let ns = histories(b, t);
    lemma_unrecord(b, r, g, y);
    timeline::lemma_step(l, p, b, q, r, g, y);
    assert forall|h: int| 0 <= h < ps.len() implies #[trigger] extension::prefix(ps[h], ns[h]) by {
        timeline::lemma_shape(b, h, r.paths[h], r.live.seen);
        timeline::lemma_shape(b, h, t.paths[h], y.seen);
        assert(timeline::projection(b, r, g, y, h));
        let n = ps[h].ops.len() as int;
        assert(ns[h].ops.take(n) =~= ps[h].ops);
        assert(ns[h].sites.take(n) =~= ps[h].sites);
        assert(ns[h].rows.take(n) =~= ps[h].rows);
    }
}

proof fn lemma_suffix(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    r: Trace,
    tail: Seq<int>,
    end: Trace,
)
    requires
        physical::coherent(r.live),
        r.paths.len() == r.live.xs.len(),
        run::steps(l, p, b, q, r, tail) == Some(end),
        stamped(b, end),
    ensures
        stamped(b, r),
        extension::extends(histories(b, r), histories(b, end)),
    decreases tail.len(),
{
    hide(physical::apply);
    hide(physical::coherent);
    hide(physical::member);
    hide(warpgroup::ready);
    hide(warpgroup::width);
    hide(stamped);
    hide(histories);
    hide(extension::extends);
    hide(clear);
    if tail.len() == 0 {
        extension::lemma_self(b, r);
    } else {
        let g = tail[0];
        let rest = tail.skip(1);
        assert(tail =~= seq![g] + rest);
        run::lemma_first(l, p, b, q, r, g, rest);
        let y = physical::apply(l, p, b, q, r.live, g)->Some_0;
        let t = run::record(b, r, g, y);
        physical::lemma_frame(l, p, b, q, r.live, g, y);
        lemma_suffix(l, p, b, q, t, rest, end);
        lemma_predecessor(l, p, b, q, r, g, y);
        extension::lemma_transitive(histories(b, r), histories(b, t), histories(b, end));
    }
}

/// `s` may select a different order from `done`. Its outstanding issues
/// need not have retired yet; only the completed histories must be ordered.
pub proof fn lemma_ordered_prefix(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    done: Seq<int>,
    end: Trace,
    s: Seq<int>,
    t: Trace,
)
    requires
        trace(l, p, b, q, done) == Some(end),
        grouped::finished(groups(end.live.xs)),
        timeline::ordered(b, end),
        trace(l, p, b, q, s) == Some(t),
    ensures
        stamped(b, t),
        extension::extends(histories(b, t), histories(b, end)),
        t == end <==> grouped::finished(groups(t.live.xs)),
{
    hide(run::steps);
    hide(placement::admissible);
    hide(fixed);
    hide(grouped::finished);
    hide(stamped);
    hide(timeline::complete);
    hide(histories);
    hide(extension::extends);
    let u = lemma_prefix(l, p, b, q, done, end.live, s, t.live);
    let r = run::empty(initial(b));
    assert(physical::coherent(r.live)) by {
        assert(r.live.seen == Map::<Issue, Access>::empty());
    }
    run::lemma_reached(l, p, b, q, r, s, t);
    let tail = u.skip(s.len() as int);
    assert(u =~= s + tail);
    run::lemma_join(l, p, b, q, r, s, tail);
    lemma_suffix(l, p, b, q, t, tail, end);
}

} // verus!
