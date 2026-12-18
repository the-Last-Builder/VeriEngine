//! A checker can update a bounded monitor on the incoming selection before
//! the remainder of the execution is known. The only permitted continuations
//! agree with all three columns of the physical prefix.
use super::*;
use crate::warp::retirement::proxy::*;

verus! {

pub open spec fn prefix(p: History, h: History) -> bool {
    let n = p.ops.len() as int;
    &&& n <= h.ops.len() == h.sites.len() == h.rows.len()
    &&& p.ops == h.ops.take(n) && p.sites == h.sites.take(n) && p.rows == h.rows.take(n)
}

pub open spec fn extends(ps: Seq<History>, hs: Seq<History>) -> bool {
    &&& ps.len() == hs.len()
    &&& forall|h: int| 0 <= h < ps.len() ==> #[trigger] prefix(ps[h], hs[h])
}

pub proof fn lemma_self(b: Cta, r: run::Trace)
    ensures
        extends(histories(b, r), histories(b, r)),
{
    hide(stream);
    let hs = histories(b, r);
    assert forall|h: int| 0 <= h < hs.len() implies #[trigger] prefix(hs[h], hs[h]) by {
        lemma_shape(b, h, r.paths[h], r.live.seen);
        let a = hs[h];
        let n = a.ops.len() as int;
        assert(a.ops.take(n) =~= a.ops);
        assert(a.sites.take(n) =~= a.sites);
        assert(a.rows.take(n) =~= a.rows);
    }
}

pub proof fn lemma_transitive(ps: Seq<History>, ns: Seq<History>, hs: Seq<History>)
    requires
        extends(ps, ns),
        extends(ns, hs),
    ensures
        extends(ps, hs),
{
    assert forall|h: int| 0 <= h < ps.len() implies #[trigger] prefix(ps[h], hs[h]) by {
        assert(prefix(ps[h], ns[h]));
        assert(prefix(ns[h], hs[h]));
        let i = ps[h].ops.len() as int;
        assert(hs[h].ops.take(i) =~= ps[h].ops);
        assert(hs[h].sites.take(i) =~= ps[h].sites);
        assert(hs[h].rows.take(i) =~= ps[h].rows);
    }
}

pub open spec fn site(b: Cta, r: run::Trace, h: int) -> Site {
    stamp(h, r.live.xs[h], histories(b, r)[h].ops.len())
}

pub open spec fn fetch(b: Cta, r: run::Trace, h: int) -> FlatPtxLine {
    b.lines[r.live.xs[h].group.warp.threads[0].pc as int]
}

pub open spec fn event(r: run::Trace, g: int, y: Live) -> Option<Access> {
    y.seen.get((g, r.live.xs[g].group.round))
}

pub open spec fn grew(b: Cta, r: run::Trace, g: int, y: Live, h: int) -> bool {
    let z = r.live;
    let x = z.xs[h];
    let t = run::record(b, r, g, y);
    let n = histories(b, r)[h].ops.len();
    let m = histories(b, t)[h].ops.len();
    &&& projection(b, r, g, y, h)
    &&& if g <= h < g + warpgroup::width(b, z.xs, g) {
        &&& stampable(b, h, x)
        &&& m == n + if fetch(b, r, h) is Inst {
            1int
        } else {
            0int
        }
        &&& y.xs[h].visits.len() == x.visits.len() + if fetch(b, r, h) == (FlatPtxLine::Inst {
            inst: KernelInst::BarSync,
        }) {
            1int
        } else {
            0int
        }
    } else {
        &&& y.xs[h] == x
        &&& m == n
    }
}

/// The count and barrier generation come from the same physical fetch.
/// Control-flow lines consume a round but do not consume a register slot.
proof fn lemma_member(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: run::Trace,
    g: int,
    y: Live,
    h: int,
)
    requires
        apply(l, p, b, q, r.live, g) == Some(y),
        0 <= h < r.live.xs.len(),
        member(b, r.live, g, y, h),
        projection(b, r, g, y, h),
        g <= h < g + warpgroup::width(b, r.live.xs, g) ==> stampable(b, h, r.live.xs[h])
            && warp::rounds::full(r.live.xs[h].group.warp),
    ensures
        grew(b, r, g, y, h),
{
    hide(histories);
    hide(stamp);
    hide(row_starts);
    hide(released);
    hide(packet::service);
    hide(grouped::terminal);
    hide(grouped::attempt);
    hide(words::advance);
    hide(safe_issue);
    hide(response);
    hide(warp::warp_ready);
    let z = r.live;
    if g <= h < g + warpgroup::width(b, z.xs, g) {
        if packet::handles(b, g, z.xs[g]) {
            packet::frame::lemma_frame(l, p, b, q, z, g, y, h, 0);
            assert(fetch(b, r, h) != (FlatPtxLine::Inst { inst: KernelInst::BarSync }));
        } else {
            assert(h == g);
            let x = z.xs[h];
            if fetch(b, r, h) == (FlatPtxLine::Inst { inst: KernelInst::BarSync }) {
                assert(at_barrier(b.lines, grouped::members(b.contexts, g), x.group.warp));
            }
        }
    }
}

/// A new attempt is necessarily at the leader's real stamp. This implication
/// is over the entire successor, including readers and aliases, not only over
/// those keys for which an implementation chose to request evidence.
pub proof fn lemma_growth(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: run::Trace,
    g: int,
    y: Live,
)
    requires
        coherent(r.live),
        stamped(b, r),
        apply(l, p, b, q, r.live, g) == Some(y),
        forall|h: int|
            0 <= h < r.live.xs.len() && g <= h < g + warpgroup::width(b, r.live.xs, g)
                ==> stampable(b, h, #[trigger] r.live.xs[h]) && warp::rounds::full(
                r.live.xs[h].group.warp,
            ),
    ensures
        coherent(y),
        stamped(b, run::record(b, r, g, y)),
        0 <= g && g + warpgroup::width(b, r.live.xs, g) <= r.live.xs.len() == y.xs.len(),
        histories(b, r).len() == r.live.xs.len(),
        forall|h: int| 0 <= h < r.live.xs.len() ==> #[trigger] grew(b, r, g, y, h),
        extends(histories(b, r), histories(b, run::record(b, r, g, y))),
        forall|a: u32, s: Site| #[trigger]
            attempted(histories(b, run::record(b, r, g, y)), a, s) ==> attempted(
                histories(b, r),
                a,
                s,
            ) || (s == site(b, r, g) && row_starts(event(r, g, y)).contains(a)),
{
    hide(apply);
    hide(stampable);
    hide(warpgroup::ready);
    hide(warpgroup::width);
    hide(stream);
    hide(clear);
    hide(member);
    hide(coherent);
    hide(stamped);
    let z = r.live;
    let t = run::record(b, r, g, y);
    let ps = histories(b, r);
    let ns = histories(b, t);
    lemma_frame(l, p, b, q, z, g, y);
    lemma_step(l, p, b, q, r, g, y);
    assert forall|h: int| 0 <= h < z.xs.len() implies #[trigger] grew(b, r, g, y, h) by {
        assert(projection(b, r, g, y, h));
        lemma_member(l, p, b, q, r, g, y, h);
    }
    assert forall|h: int| 0 <= h < ps.len() implies #[trigger] prefix(ps[h], ns[h]) by {
        lemma_shape(b, h, r.paths[h], z.seen);
        lemma_shape(b, h, t.paths[h], y.seen);
        assert(projection(b, r, g, y, h));
        let n = ps[h].ops.len() as int;
        assert(ns[h].ops.take(n) =~= ps[h].ops);
        assert(ns[h].sites.take(n) =~= ps[h].sites);
        assert(ns[h].rows.take(n) =~= ps[h].rows);
    }
    assert forall|a: u32, s: Site| #[trigger] attempted(ns, a, s) implies attempted(ps, a, s) || (s
        == site(b, r, g) && row_starts(event(r, g, y)).contains(a)) by {
        let h = s.warp as int;
        let n = ps[h].ops.len() as int;
        assert(projection(b, r, g, y, h));
        assert(prefix(ps[h], ns[h]));
        if s.index < n {
            assert(ps[h].sites[s.index as int] == s);
            assert(ps[h].rows[s.index as int] == ns[h].rows[s.index as int]);
        } else {
            assert(s.index == n);
            assert(ns[h].sites[n] == site(b, r, h));
            assert(h == g);
        }
    }
}

/// An arbitrary extension must preserve the identity, instruction and
/// complete attempted row set of this selection, including empty followers.
pub proof fn lemma_lookup(
    b: Cta,
    r: run::Trace,
    g: int,
    y: Live,
    h: int,
    hs: Seq<History>,
    inst: KernelInst,
)
    requires
        histories(b, r).len() == r.live.xs.len(),
        extends(histories(b, run::record(b, r, g, y)), hs),
        0 <= g <= h < g + warpgroup::width(b, r.live.xs, g) <= r.live.xs.len(),
        grew(b, r, g, y, h),
        fetch(b, r, h) == (FlatPtxLine::Inst { inst }),
    ensures
        ({
            let s = site(b, r, h);
            let e = if h == g {
                event(r, g, y)
            } else {
                None
            };
            &&& s.warp == h && s.index == histories(b, r)[h].ops.len()
            &&& at(hs[h], s) && hs[h].ops[s.index as int] == inst
            &&& forall|a: u32| #[trigger] attempted(hs, a, s) <==> row_starts(e).contains(a)
        }),
{
    hide(stream);
    hide(warp::warp_ready);
    hide(warpgroup::width);
    hide(row_starts);
    let t = run::record(b, r, g, y);
    let ns = histories(b, t);
    let s = site(b, r, h);
    let i = s.index as int;
    let before = histories(b, r)[h];
    lemma_shape(b, h, r.paths[h], r.live.seen);
    assert(i == before.ops.len() == before.sites.len() == before.rows.len());
    assert(prefix(ns[h], hs[h]));
    let e = if h == g {
        event(r, g, y)
    } else {
        None
    };
    assert(s.warp == h);
    assert(i < ns[h].ops.len() <= hs[h].ops.len());
    assert(ns[h].sites[i] == s);
    assert(hs[h].sites[i] == ns[h].sites[i]);
    assert(ns[h].ops[i] == inst);
    assert(hs[h].ops[i] == ns[h].ops[i]);
    assert(ns[h].rows[i] == row_starts(e));
    assert(hs[h].rows[i] == ns[h].rows[i]);
    assert(at(hs[h], s));
    assert forall|a: u32| #[trigger] attempted(hs, a, s) <==> row_starts(e).contains(a) by {}
}

} // verus!
