//! One physical selection. Readiness belongs to the scheduler, independent
//! of whether this selection can return a value.
use crate::launch::placement::Placement;
use crate::launch::{placement, CoreLaunch};
use crate::satisfaction::grouped;
use crate::satisfaction::grouped::barrier::{service::*, *};
use crate::satisfaction::grouped::publication::*;
use crate::satisfaction::grouped::realization::*;
use crate::satisfaction::grouped::visibility::*;
use crate::satisfaction::grouped::work::{self, choices::Request, Reply};
use crate::warp::matrix::values::MatrixValues;
use crate::warp::retirement;
use crate::warp::rounds::words::{self, Packed};
use vstd::prelude::*;

verus! {

pub open spec fn apply(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
) -> Option<Live> {
    if packet::handles(b, g, z.xs[g]) {
        packet::service(l, p, b, q, z, g)
    } else {
        service(l, p, b, q, z, g)
    }
}

pub open spec fn coherent(z: Live) -> bool {
    &&& z.views.len() == z.xs.len()
    &&& separated(z.seen)
    &&& forall|i: Issue| #[trigger]
        z.seen.dom().contains(i) ==> 0 <= i.0 < z.xs.len() && i.1 < z.xs[i.0].group.round
}

/// Return consumes no round and changes only the selected status.
pub open spec fn member(b: Cta, z: Live, g: int, y: Live, h: int) -> bool {
    let x = z.xs[h];
    let t = y.xs[h];
    let n = warpgroup::width(b, z.xs, g);
    &&& x.visits.len() <= t.visits.len()
    &&& forall|j: int| 0 <= j < x.visits.len() ==> #[trigger] t.visits[j] == x.visits[j]
    &&& if g <= h < g + n {
        &&& eligible(b, z.xs, h)
        &&& if t.group.status is Retired {
            &&& n == 1 && grouped::terminal(b.lines, grouped::members(b.contexts, h), x.group.warp)
            &&& t.group.round == x.group.round && t.group.warp == x.group.warp
            &&& t.visits == x.visits && y.views[h] == z.views[h] && y.seen == z.seen
        } else {
            t.group.status is Ready && t.group.round == x.group.round + 1
        }
    } else {
        &&& t == x && y.views[h] == z.views[h]
        &&& warpgroup::width(b, y.xs, h) == warpgroup::width(b, z.xs, h)
    }
}

} // verus!
/// Concrete service order with one local prestate per selected member.
/// Retiring consumes one selection. A joint selection contributes to each
/// of its four members, but remains a single scheduler decision.
pub mod run {
    use super::*;
    use crate::satisfaction::grouped::barrier::warpgroup;

    use vstd::prelude::*;

    verus! {

pub ghost struct Trace {
    pub live: Live,
    pub paths: Seq<Seq<Local>>,
}

pub open spec fn empty(z: Live) -> Trace {
    Trace { live: z, paths: Seq::new(z.xs.len(), |_: int| Seq::empty()) }
}

pub open spec fn record(b: Cta, r: Trace, g: int, next: Live) -> Trace {
    let z = r.live;
    let n = warpgroup::width(b, z.xs, g);
    Trace {
        live: next,
        paths: Seq::new(
            z.xs.len(),
            |h: int|
                {
                    if g <= h < g + n {
                        r.paths[h].push(z.xs[h])
                    } else {
                        r.paths[h]
                    }
                },
        ),
    }
}

/// The log is write-only for dispatch. A failed selection has no successor.
pub open spec fn steps(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: Trace,
    s: Seq<int>,
) -> Option<Trace>
    decreases s.len(),
{
    if s.len() == 0 {
        Some(r)
    } else {
        match steps(l, p, b, q, r, s.drop_last()) {
            None => None,
            Some(t) => match apply(l, p, b, q, t.live, s.last()) {
                None => None,
                Some(y) => Some(record(b, t, s.last(), y)),
            },
        }
    }
}

} // verus!
    /// One full CTA barrier generation, in any arrival order. The dispatch log
/// records arrivals, not additional steps for warps waiting at the barrier.
pub mod rendezvous {
        use super::*;
        use crate::operational;
        use crate::warp::rounds;

        use vstd::prelude::*;

        verus! {

pub open spec fn permutation(warps: nat, order: Seq<int>) -> bool {
    &&& order.len() == warps && order.no_duplicates()
    &&& forall|i: int| 0 <= i < order.len() ==> 0 <= #[trigger] order[i] < warps
    &&& forall|g: int| 0 <= g < warps ==> #[trigger] order.contains(g)
}

/// Packed views have a slot per lane: ordinary dispatch rebuilds that row
/// even on an instruction with no register definition.
pub open spec fn poised(b: Cta, z: Live, k: nat, pc: nat) -> bool {
    &&& coherent(z) && fixed(b) && z.xs.len() == b.warps
    &&& forall|g: int|
        0 <= g < b.warps ==> {
            let x = #[trigger] z.xs[g];
            &&& eligible(b, z.xs, g) && z.views[g].len() == 32
            &&& x.visits.len() == k && x.group.warp.threads[0].pc == pc
            &&& at_barrier(b.lines, grouped::members(b.contexts, g), x.group.warp)
        }
}

/// The visit and round advance; the sole lane-state change is the PC.
pub open spec fn advanced(x: Local, y: Local, k: nat, pc: nat) -> bool {
    let w = x.group.warp;
    let post = y.group.warp;
    &&& y.group.status is Ready && y.group.round == x.group.round + 1
    &&& y.visits == x.visits.push(pc) && y.visits.len() == k + 1
    &&& rounds::full(post) && post.ideals == w.ideals && post.traces == w.traces
    &&& forall|i: int|
        0 <= i < 32 ==> {
            let a = w.threads[i];
            let d = #[trigger] post.threads[i];
            &&& a.pc == pc && d.pc == pc + 1
            &&& d == operational::spec_with_pc(a, pc + 1)
            &&& operational::spec_state_well_formed(d)
        }
}

} // verus!
    }
}

/// Project the physical prestate log, not an author-supplied instruction list.
/// Every issued instruction has its own position in register order. Labels,
/// branches and the terminal selection still count in the physical trace.
pub mod timeline {
    use super::*;
    use crate::ir::*;
    use crate::warp::{
        self,
        retirement::proxy::{self, History, Site},
    };

    use vstd::prelude::*;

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

} // verus!
    /// A checker can update a bounded monitor on the incoming selection before
/// the remainder of the execution is known. The only permitted continuations
/// agree with all three columns of the physical prefix.
pub mod extension {
        use super::*;
        use crate::warp::retirement::proxy::*;

        use vstd::prelude::*;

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

} // verus!
    }

    /// A common PC does not imply that an aligned instruction is reached in
    /// the same dynamic arm or loop trip. Interleave the actual controlling
    /// decisions with the aligned instructions, not with unrelated scalar work.
    pub mod participation {
        use super::*;
        use crate::operational::*;
        use crate::satisfaction::guards::{self, Scope};

        use vstd::prelude::*;

        verus! {

/// The branch predicate before negation, or the aligned instruction itself.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Decision {
    pub pc: usize,
    pub predicate: Option<bool>,
}

pub open spec fn uniform(x: Local, p: Pred, bit: bool) -> bool {
    let ts = x.group.warp.threads;
    ts.len() == 32 && forall|l: int| 0 <= l < 32 ==> spec_current_p(#[trigger] ts[l], p) == Ok(bit)
}

pub open spec fn next(
    scope: Scope,
    lines: Seq<FlatPtxLine>,
    x: Local,
    prior: Seq<Decision>,
) -> Option<Seq<Decision>> {
    let ts = x.group.warp.threads;
    let pc = ts[0].pc;
    if ts.len() != 32 || pc >= lines.len() || pc > usize::MAX {
        None
    } else {
        match lines[pc as int] {
            FlatPtxLine::BranchIf { pred, .. } if guards::controls(lines, pc as int, scope) => {
                match spec_current_p(ts[0], pred) {
                    Ok(bit) if uniform(x, pred, bit) => Some(
                        prior.push(Decision { pc: pc as usize, predicate: Some(bit) }),
                    ),
                    _ => None,
                }
            },
            FlatPtxLine::Inst { .. } if guards::aligned(lines[pc as int], scope) => Some(
                prior.push(Decision { pc: pc as usize, predicate: None }),
            ),
            _ => Some(prior),
        }
    }
}

pub open spec fn project(scope: Scope, lines: Seq<FlatPtxLine>, path: Seq<Local>) -> Option<
    Seq<Decision>,
>
    decreases path.len(),
{
    if path.len() == 0 {
        Some(seq![])
    } else {
        match project(scope, lines, path.drop_last()) {
            Some(prior) => next(scope, lines, path.last(), prior),
            None => None,
        }
    }
}

/// Comparison uses the ordered sequence, including repeated outcomes at a
/// single PC. Other warpgroups can specialize independently except where a
/// branch also controls a full CTA barrier.
pub open spec fn agreement(scope: Scope, b: Cta, r: run::Trace) -> bool {
    forall|h: int|
        0 <= h < r.paths.len() ==> {
            let path = #[trigger] r.paths[h];
            let seen = project(scope, b.lines, path);
            &&& seen is Some
            &&& seen == project(scope, b.lines, r.paths[guards::leader(scope, h)])
        }
}

pub open spec fn aligned_guards(b: Cta, r: run::Trace) -> bool {
    agreement(Scope::Block, b, r) && agreement(Scope::Warpgroup, b, r)
}

} // verus!
    }
}
