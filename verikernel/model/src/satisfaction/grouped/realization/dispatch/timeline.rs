//! Project the physical prestate log, not an author-supplied instruction list.
//! Every issued instruction has its own position in register order. Labels,
//! branches and the terminal selection still count in the physical trace.
use super::*;
use crate::ir::*;
use crate::warp::{
    self,
    retirement::proxy::{self, History, Site},
};

pub mod extension;
pub mod participation;

verus! {

pub open spec fn blank() -> History {
    History { ops: Seq::empty(), sites: Seq::empty(), rows: Seq::empty() }
}

/// Reject truncated identities or divergent member PCs before treating an
/// instruction as an access by the entire warp. Only reached steps matter.
pub open spec fn stampable(b: Cta, h: int, x: Local) -> bool {
    let w = x.group.warp;
    &&& warp::warp_ready(b.lines, w.threads)
    &&& 0 <= h <= usize::MAX && x.group.round <= usize::MAX
    &&& w.threads[0].pc <= usize::MAX && x.visits.len() <= usize::MAX
}

pub open spec fn stamp(h: int, x: Local, i: nat) -> Site {
    Site {
        warp: h as usize,
        round: x.group.round as usize,
        pc: x.group.warp.threads[0].pc as usize,
        generation: x.visits.len() as usize,
        index: i as usize,
    }
}

pub open spec fn append(b: Cta, h: int, x: Local, s: History, e: Option<Access>) -> History {
    match b.lines[x.group.warp.threads[0].pc as int] {
        FlatPtxLine::Inst { inst } => History {
            ops: s.ops.push(inst),
            sites: s.sites.push(stamp(h, x, s.ops.len())),
            rows: s.rows.push(row_starts(e)),
        },
        _ => s,
    }
}

/// A joint access is published just once under the leader's actual old
/// round. All four member streams still observe every register operation.
pub open spec fn stream(b: Cta, h: int, path: Seq<Local>, seen: Map<Issue, Access>) -> History
    decreases path.len(),
{
    if path.len() == 0 {
        blank()
    } else {
        let x = path.last();
        append(b, h, x, stream(b, h, path.drop_last(), seen), seen.get((h, x.group.round)))
    }
}

pub open spec fn histories(b: Cta, r: run::Trace) -> Seq<History> {
    Seq::new(r.paths.len(), |h: int| stream(b, h, r.paths[h], r.live.seen))
}

pub open spec fn aligned(r: run::Trace) -> bool {
    &&& r.paths.len() == r.live.xs.len()
    &&& forall|h: int|
        0 <= h < r.paths.len() ==> {
            let p = #[trigger] r.paths[h];
            let a = r.live.xs[h].group;
            &&& p.len() == a.round + if a.status is Retired {
                1int
            } else {
                0int
            }
            &&& forall|j: int| 0 <= j < p.len() ==> (#[trigger] p[j]).group.round == j
        }
}

pub open spec fn stamped(b: Cta, r: run::Trace) -> bool {
    &&& aligned(r)
    &&& forall|h: int, j: int|
        0 <= h < r.paths.len() && 0 <= j < r.paths[h].len() ==> stampable(
            b,
            h,
            #[trigger] r.paths[h][j],
        )
}

/// End-of-kernel obligations are intrinsic to the physical histories. No
/// order between unrelated readers and no specific service log is required.
pub open spec fn complete(hs: Seq<History>) -> bool {
    &&& forall|h: int|
        0 <= h < hs.len() ==> {
            let ops = (#[trigger] hs[h]).ops;
            &&& retirement::register_order(ops)
            &&& forall|j: int| #[trigger]
                retirement::issued(ops, j) ==> retirement::guaranteed(ops, j)
        }
    &&& proxy::visibility::ordered_rows(hs)
}

pub open spec fn ordered(b: Cta, r: run::Trace) -> bool {
    memory_ordered(b, r) && participation::aligned_guards(b, r)
}

pub open spec fn memory_ordered(b: Cta, r: run::Trace) -> bool {
    stamped(b, r) && complete(histories(b, r))
}

pub proof fn lemma_shape(b: Cta, h: int, path: Seq<Local>, seen: Map<Issue, Access>)
    ensures
        ({
            let s = stream(b, h, path, seen);
            &&& s.ops.len() == s.rows.len() == s.sites.len() <= path.len()
        }),
    decreases path.len(),
{
    hide(row_starts);
    hide(stamp);
    if path.len() > 0 {
        lemma_shape(b, h, path.drop_last(), seen);
    }
}

/// Before a ready warp has retired, its recorded rounds are strictly older
/// than its next key. Later publications cannot rewrite previous attempts.
proof fn lemma_prior(
    b: Cta,
    h: int,
    path: Seq<Local>,
    ev: Map<Issue, Access>,
    g: int,
    n: nat,
    e: Option<Access>,
)
    requires
        g == h ==> path.len() <= n,
        forall|j: int| 0 <= j < path.len() ==> (#[trigger] path[j]).group.round == j,
    ensures
        stream(b, h, path, ev) == stream(b, h, path, publish(ev, (g, n), e)),
    decreases path.len(),
{
    hide(append);
    if path.len() > 0 {
        assert(path.last().group.round == path.len() - 1);
        assert forall|j: int| 0 <= j < path.drop_last().len() implies (
        #[trigger] path.drop_last()[j]).group.round == j by {
            assert(path[j] == path.drop_last()[j]);
        }
        lemma_prior(b, h, path.drop_last(), ev, g, n, e);
    }
}

pub proof fn lemma_start(b: Cta, z: Live)
    requires
        z.xs.len() == b.warps,
        forall|h: int| 0 <= h < z.xs.len() ==> (#[trigger] z.xs[h]) == start(b.init),
    ensures
        stamped(b, run::empty(z)),
        histories(b, run::empty(z)) == Seq::new(b.warps, |_: int| blank()),
{
    assert(histories(b, run::empty(z)) =~= Seq::new(b.warps, |_: int| blank()));
}

proof fn lemma_length(b: Cta, r: run::Trace, g: int, y: Live, h: int)
    requires
        aligned(r),
        0 <= h < r.paths.len(),
        y.xs.len() == r.live.xs.len(),
        member(b, r.live, g, y, h),
    ensures
        ({
            let p = run::record(b, r, g, y).paths[h];
            let a = y.xs[h].group;
            &&& p.len() == a.round + if a.status is Retired {
                1int
            } else {
                0int
            }
            &&& forall|j: int| 0 <= j < p.len() ==> (#[trigger] p[j]).group.round == j
        }),
{
    hide(grouped::terminal);
    hide(warpgroup::width);
    hide(fixed);
    hide(released);
    let p = run::record(b, r, g, y).paths[h];
    let prior = r.paths[h];
    assert forall|j: int| 0 <= j < p.len() implies (#[trigger] p[j]).group.round == j by {
        if j < prior.len() {
            assert(p[j] == prior[j]);
        }
    }
}

pub open spec fn projection(b: Cta, r: run::Trace, g: int, y: Live, h: int) -> bool {
    let z = r.live;
    let before = histories(b, r)[h];
    let after = histories(b, run::record(b, r, g, y))[h];
    let x = z.xs[h];
    let e = if h == g {
        y.seen.get((g, x.group.round))
    } else {
        None
    };
    if g <= h < g + warpgroup::width(b, z.xs, g) {
        &&& after == append(b, h, x, before, e)
        &&& before.ops.len() <= x.group.round
    } else {
        after == before
    }
}

/// Extend the canonical projected streams by the *actual* selected range,
/// with no callback, observed data value or eventual-success assumption.
pub proof fn lemma_step(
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
                ==> stampable(b, h, #[trigger] r.live.xs[h]),
    ensures
        stamped(b, run::record(b, r, g, y)),
        coherent(y),
        histories(b, run::record(b, r, g, y)).len() == histories(b, r).len() == r.live.xs.len(),
        forall|h: int| 0 <= h < r.live.xs.len() ==> #[trigger] projection(b, r, g, y, h),
{
    hide(apply);
    hide(append);
    hide(stampable);
    hide(grouped::terminal);
    hide(separated);
    hide(clear);
    hide(fixed);
    hide(released);
    hide(warpgroup::together);
    let z = r.live;
    let t = run::record(b, r, g, y);
    let n = warpgroup::width(b, z.xs, g);
    lemma_frame(l, p, b, q, z, g, y);
    let i = (g, z.xs[g].group.round);
    assert forall|h: int| 0 <= h < t.paths.len() implies {
        let p = #[trigger] t.paths[h];
        let a = y.xs[h].group;
        &&& p.len() == a.round + if a.status is Retired {
            1int
        } else {
            0int
        }
        &&& forall|j: int| 0 <= j < p.len() ==> (#[trigger] p[j]).group.round == j
    } by {
        assert(member(b, z, g, y, h));
        lemma_length(b, r, g, y, h);
    }
    assert forall|h: int, j: int|
        0 <= h < t.paths.len() && 0 <= j < t.paths[h].len() implies stampable(
        b,
        h,
        #[trigger] t.paths[h][j],
    ) by {
        if j < r.paths[h].len() {
            assert(t.paths[h][j] == r.paths[h][j]);
        }
    }
    assert(stamped(b, t));
    assert forall|h: int| 0 <= h < z.xs.len() implies #[trigger] projection(b, r, g, y, h) by {
        let x = z.xs[h];
        let path = r.paths[h];
        assert(member(b, z, g, y, h));
        lemma_prior(b, h, path, z.seen, g, i.1, y.seen.get(i));
        if g <= h < g + n {
            lemma_shape(b, h, path, z.seen);
            assert(!z.seen.dom().contains((h, x.group.round)));
            assert(t.paths[h].drop_last() =~= path);
            assert(t.paths[h].last() == x);
        }
    }
}

} // verus!
