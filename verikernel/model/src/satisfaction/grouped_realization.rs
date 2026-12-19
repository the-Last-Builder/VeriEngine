//! A candidate contains local paths, not a hardware service order. Each
//! nonterminal edge is checked on the image from strictly older releases.
//! The callback in `Cta` indexes the paths only; it is never consulted by
//! physical dispatch to obtain a value or decide whether an edge is legal.
use crate::launch::{placement, CoreLaunch};
use crate::satisfaction::grouped::barrier::{service::*, *};
use crate::satisfaction::grouped::publication::*;
use crate::satisfaction::grouped::visibility::*;
use crate::satisfaction::grouped::work::{self, choices::Request, Reply};
use crate::warp::matrix::values::MatrixValues;
use crate::warp::rounds::words::{self, Packed};
use vstd::prelude::*;

pub use super::grouped_realization_dispatch as dispatch;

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
                        group: crate::satisfaction::grouped::Group {
                            round: x.group.round + 1,
                            warp: y.warp,
                            ..x.group
                        },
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

} // verus!
/// Transfer the reference service theorems to physical execution. Only the
/// checked family needs a local response table; the launch need not have one.
pub mod completion {
    use super::*;
    use crate::dispatch::*;
    use crate::satisfaction::grouped::{self as grouped, barrier};

    use vstd::prelude::*;

    verus! {

pub open spec fn same_launch(b: Cta, c: Cta) -> bool {
    &&& b.contexts == c.contexts && b.init == c.init
    &&& b.lines == c.lines && b.warps == c.warps
}

/// Ret changes only status. The complete issue log includes stores after
/// the last release; membership here does not mean visibility to a reader.
pub open spec fn final_image(f: Family) -> Live {
    Live {
        xs: Seq::new(
            f.cta.warps,
            |g: int|
                {
                    let x = f.paths[g].last();
                    Local {
                        group: grouped::Group { status: grouped::Status::Retired, ..x.group },
                        ..x
                    }
                },
        ),
        views: Seq::new(f.cta.warps, |g: int| f.views[g].last()),
        seen: f.events,
    }
}

/// The log must eventually grow while any physical selection is ready.
/// There is no per-warp fairness premise.
pub open spec fn serviced(
    l: &CoreLaunch,
    p: placement::Placement,
    b: Cta,
    q: Requests,
    history: spec_fn(nat) -> Seq<int>,
) -> bool {
    &&& forall|i: nat| execute(l, p, b, q, #[trigger] history(i)) is Some
    &&& forall|i: nat, g: int| #[trigger]
        warpgroup::ready(b, execute(l, p, b, q, history(i))->Some_0.xs, g) ==> exists|j: nat|
            j > i && (#[trigger] history(j)).len() > history(i).len()
    &&& forall|i: nat, j: nat|
        i < j ==> {
            &&& (#[trigger] history(i)).len() <= (#[trigger] history(j)).len()
            &&& history(j).take(history(i).len() as int) == history(i)
        }
}

} // verus!
}

/// Lane-local global memory on realized CTA paths. The round counter includes
/// work and arrivals, but not the final service that retires a warp.
pub mod history {
    use super::*;
    use crate::effects::*;
    use crate::footprint::*;
    use crate::global_effects::*;
    use crate::ideal::*;
    use crate::ir::FlatPtxLine;
    use crate::operational::*;
    use crate::satisfaction::grouped;
    use crate::warp::rounds::{self, memory, WarpState};
    use crate::warp::shuffle;

    use vstd::prelude::*;

    verus! {

pub open spec fn states(f: Family, g: int) -> Seq<WarpState>
    recommends
        0 <= g < f.paths.len(),
{
    Seq::new(f.paths[g].len(), |n: int| f.paths[g][n].group.warp)
}

/// The event index counts only accesses. Its step index names the actual
/// pre- and post-snapshots, counting *all* committed rounds.
pub open spec fn origin(
    b: Cta,
    g: int,
    ws: Seq<WarpState>,
    lane: int,
    i: int,
    e: MemoryEvent,
) -> bool {
    let k = e.step_index as int;
    let pre = ws[k];
    let post = ws[k + 1];
    let c = grouped::members(b.contexts, g);
    &&& k + 1 < ws.len()
    &&& rounds::ordinary(b.lines, c, e.step_index, pre, post)
    &&& spec_step(b.lines, c[lane], pre.threads[lane]) == StepOutcome::Next(post.threads[lane])
    &&& spec_step_mem_event(b.lines, c[lane], pre.threads[lane], e.step_index) == Some(e)
    &&& spec_mem_event_fields(b.lines, c[lane], pre.threads[lane], e.step_index, e)
    &&& spec_matches_attempt(b.lines, pre.threads[lane], e.step_index, e)
    &&& i == pre.traces[lane].len()
    &&& post.traces[lane] == pre.traces[lane].push(e)
}

} // verus!
}

/// Extract a balanced family from one complete service sequence. There
/// is no executable search over schedules. The recorded paths and work
/// callback disappear on erasure; only the actual service choices matter.
pub mod inversion {
    use super::*;
    use crate::satisfaction::grouped::{self, Group, Status};

    use vstd::prelude::*;

    verus! {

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

} // verus!
}

/// From a service-time observation of one loaded half back to the reached
/// warp, register and half whose store published it. Equal bits, addresses
/// or program counters alone cannot identify a dynamic source.
pub mod origin {
    use super::*;
    use crate::fragments::*;
    use crate::ir::*;
    use crate::operational::*;
    use crate::warp::matrix::{self, values::*};
    use verimath_model::analysis::Cut;

    use vstd::prelude::*;

    verus! {

/// Use only the local machine state before this particular issue.
pub open spec fn values(z: Live, g: int) -> MatrixValues {
    MatrixValues { packed: z.views[g], shared: ideals(z.seen, z.xs[g].visits.len()) }
}

pub open spec fn instruction(b: Cta, x: Local) -> KernelInst {
    b.lines[x.group.warp.threads[0].pc as int]->Inst_inst
}

/// Exact position in a reached store's immutable source bank.
pub ghost struct Slot {
    pub lane: int,
    pub pos: int,
    pub half: int,
}

pub open spec fn valid(slot: Slot) -> bool {
    0 <= slot.lane < 32 && 0 <= slot.pos < 4 && 0 <= slot.half < 2
}

pub open spec fn reaches(z: Live, g: int, slot: Slot, r: Reg32, data: (u16, Cut)) -> bool {
    let s = z.xs[g].group.warp.threads[slot.lane];
    &&& valid(slot)
    &&& spec_current_r(s, r) matches Ok(n) && 0 <= n <= u32::MAX && bf16_half(n as u32, slot.half)
        == data.0
    &&& z.views[g][slot.lane].get((r.id, slot.half)) == Some(data.1)
}

pub open spec fn stored(b: Cta, z: Live, g: int, slot: Slot, a: int, data: (u16, Cut)) -> bool {
    let x = z.xs[g];
    let inst = instruction(b, x);
    &&& at_work(b, g, x) && inst is StMatrixX4B16
    &&& matrix::matrix_addr(
        matrix::rows(x.group.warp, inst->StMatrixX4B16_addr_r),
        inst->StMatrixX4B16_trans,
        slot.lane,
        slot.pos,
        slot.half,
    ) == a
    &&& reaches(z, g, slot, inst->StMatrixX4B16_vals_r4[slot.pos], data)
}

pub open spec fn address(x: Local, addr: Reg32, trans: bool, slot: Slot) -> int {
    matrix::matrix_addr(matrix::rows(x.group.warp, addr), trans, slot.lane, slot.pos, slot.half)
}

/// Dynamic service indices are distinct from the issuer's local round and
/// from its barrier generation. The selected source may predate arbitrarily
/// many intervening generations that did not write the selected half.
pub ghost struct Origin {
    pub issue: Issue,
    pub writer: int,
    pub arrival: int,
    pub slot: Slot,
}

} // verus!
}

/// One completed physical execution determines the cost and the entire return
/// image for the same launch and requests, even under a different service order.
pub mod outcome {
    use super::{dispatch as physical, history, *};
    use crate::dispatch::*;
    use crate::effects::*;
    use crate::global_effects::*;
    use crate::operational::*;
    use crate::satisfaction::grouped;
    use crate::warp::rounds::{self, memory, WarpState};
    use verimath_model::analysis::Cut;

    use vstd::prelude::*;

    verus! {

/// The byte frame, ordered accesses and last store are all for the same
/// reached warp, before any grid merge.
pub open spec fn lane_memory(
    b: Cta,
    x: grouped::Group,
    lane: int,
    a: int,
    last: Option<int>,
) -> bool {
    let w = x.warp;
    let events = w.traces[lane];
    &&& rounds::full(w)
    &&& spec_state_well_formed(w.threads[lane])
    &&& trace_byte_effect(b.init.mem, w.threads[lane].mem, events, a)
    &&& memory::lane_events(events, x.round)
    &&& cell::last_start(events, a, last)
    &&& last is None ==> !w.ideals[lane].words.dom().contains(a)
}

pub open spec fn logged_source(
    b: Cta,
    t: physical::run::Trace,
    g: int,
    lane: int,
    i: int,
    e: MemoryEvent,
    value: Option<Cut>,
) -> bool {
    let k = e.step_index as int;
    let pre = t.paths[g][k].group;
    &&& 0 <= g < t.paths.len() && k < t.paths[g].len()
    &&& pre.round == k && pre.warp.traces[lane].len() == i
    &&& memory::store_source_at(b.lines, grouped::members(b.contexts, g), pre.warp, lane, e, value)
}

} // verus!
}

/// Value effect of one reached proxy fence or warpgroup selection. The
/// scheduler owns readiness; a failed response is not a blocked selection.
/// The caller supplies the ordered prefix and must justify proxy visibility,
/// register hazards and completion before consuming a result.
pub mod packet {
    use super::{Live, Requests};
    use crate::ir::*;
    use crate::launch::{
        placement::{self, Placement},
        CoreLaunch,
    };
    use crate::operational::*;
    use crate::satisfaction::grouped::{barrier::*, publication::*, work::choices, Group};
    use crate::warp::{
        descriptor::{issue, operands},
        retirement,
        rounds::{self, WarpState},
    };
    use vstd::prelude::*;

    verus! {

pub open spec fn fetched(b: Cta, x: Local) -> KernelInst {
    b.lines[x.group.warp.threads[0].pc as int]->Inst_inst
}

pub open spec fn handles(b: Cta, g: int, x: Local) -> bool {
    warpgroup::together(b, g, x) || (at_work(b, g, x) && fetched(b, x) is FenceProxyAsyncSharedCta)
}

/// Physical binding of a selected response, not an eligibility predicate.
pub open spec fn bound(l: &CoreLaunch, p: Placement, b: Cta, z: Live, g: int) -> bool {
    &&& placement::admissible(l, p) && b.contexts[0].target_arch == l.target_arch
    &&& warpgroup::together(b, g, z.xs[g]) ==> l.target_arch.spec_supports_wgmma()
    &&& z.views.len() == z.xs.len()
    &&& forall|h: int|
        g <= h < g + warpgroup::width(b, z.xs, g) ==> #[trigger] z.views[h].len() == 32
}

pub open spec fn image(z: Live, g: int) -> issue::Image {
    let k = z.xs[g].visits.len();
    issue::Image {
        warps: Seq::new(4, |j: int| z.xs[g + j].group.warp),
        packed: z.views.subrange(g, g + 4),
        shared: bits(z.seen, k),
        values: ideals(z.seen, k),
    }
}

pub open spec fn access(l: &CoreLaunch, p: Placement, z: Live, g: int, op: KernelInst) -> Access {
    Access {
        generation: z.xs[g].visits.len(),
        reads: operands::footprint(l, p, issue::snapshot(image(z, g)), op),
        writes: Map::empty(),
    }
}

/// All member updates close over the same prestate. A single record, if
/// present, belongs to the leader's old round, not the common PC.
pub open spec fn advance(z: Live, g: int, warps: Seq<WarpState>, event: Option<Access>) -> Live {
    Live {
        xs: Seq::new(
            z.xs.len(),
            |h: int|
                {
                    let x = z.xs[h];
                    if g <= h < g + warps.len() {
                        Local {
                            group: Group {
                                round: x.group.round + 1,
                                warp: warps[h - g],
                                ..x.group
                            },
                            ..x
                        }
                    } else {
                        x
                    }
                },
        ),
        seen: super::publish(z.seen, (g, z.xs[g].group.round), event),
        ..z
    }
}

pub open spec fn control(b: Cta, z: Live, g: int) -> Live {
    let warps = Seq::new(
        warpgroup::width(b, z.xs, g),
        |j: int|
            {
                let w = z.xs[g + j].group.warp;
                let threads = Seq::new(
                    32,
                    |a: int| spec_with_pc(w.threads[a], w.threads[a].pc + 1),
                );
                WarpState { threads, ..w }
            },
    );
    advance(z, g, warps, None)
}

pub open spec fn service(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
) -> Option<Live> {
    if !warpgroup::ready(b, z.xs, g) || !handles(b, g, z.xs[g]) || !bound(l, p, b, z, g) {
        None
    } else {
        let op = fetched(b, z.xs[g]);
        if retirement::issue(op) {
            let x = image(z, g);
            if z.seen.dom().contains((g, z.xs[g].group.round)) || !operands::addressable(
                l,
                p,
                issue::snapshot(x),
                op,
            ) {
                None
            } else {
                let e = access(l, p, z, g, op);
                if !clear(z.seen, e.generation, e.reads, Set::empty()) {
                    None
                } else {
                    match issue::response(l, p, x, op, banks::request(z, g, op, q)) {
                        Some(y) => Some(advance(z, g, y.warps, Some(e))),
                        None => None,
                    }
                }
            }
        } else if retirement::valid_wait(op) {
            Some(control(b, z, g))
        } else {
            None
        }
    }
}

} // verus!
    /// Project only the D words of each member's numerical F-bank preference.
/// A missing or malformed row cannot match a legal joint write; the existing
/// descriptor resolver then selects among all allowed writes, as usual.
pub mod banks {
        use super::*;
        use crate::fragments::warpgroup as layout;

        use vstd::prelude::*;

        verus! {

pub open spec fn row(bank: choices::Request, a: int, d: Seq<RegF32>) -> Seq<(RegF32, u32)> {
    if bank.len() == 32 && (forall|i: int|
        0 <= i < d.len() ==> {
            let id = (#[trigger] d[i]).id as int;
            &&& id < bank[a].len()
            &&& bank[a][id] matches Some(bits) && 0 <= bits <= u32::MAX
        }) {
        Seq::new(d.len(), |i: int| (d[i], bank[a][d[i].id as int]->Some_0 as u32))
    } else {
        Seq::empty()
    }
}

pub open spec fn request(z: Live, g: int, op: KernelInst, q: Requests) -> issue::Request {
    Seq::new(
        128,
        |t: int|
            {
                let h = g + t / 32;
                row(q((h, z.xs[h].group.round)), t % 32, operands::destinations(op))
            },
    )
}

} // verus!
    }
}

/// Replay an already established step under a different independent prefix.
/// The two prefixes need not have selected the same issues: only the operand
/// warps, strictly older images, and absence of conflicts may be used.
pub mod relocate {
    use super::packet::*;
    use super::*;
    use crate::launch::placement::Placement;
    use crate::warp::{
        descriptor::{issue, operands},
        retirement,
    };
    use warpgroup::*;

    use vstd::prelude::*;

    verus! {

pub open spec fn keeps(b: Cta, z: Live, t: Live, g: int) -> bool {
    let k = z.xs[g].visits.len();
    let i = (g, z.xs[g].group.round);
    &&& ready(b, z.xs, g) && ready(b, t.xs, g)
    &&& t.views.len() == t.xs.len() && z.views.len() == z.xs.len()
    &&& !z.seen.dom().contains(i) && !t.seen.dom().contains(i)
    &&& forall|h: int|
        #![trigger t.xs[h]]
        #![trigger t.views[h]]
        g <= h < g + width(b, z.xs, g) ==> {
            &&& t.xs[h] == z.xs[h]
            &&& t.views[h] == z.views[h]
        }
    &&& bits(z.seen, k) == bits(t.seen, k)
    &&& ideals(z.seen, k) == ideals(t.seen, k)
}

/// This is a frame projection, not a reply function. The result in `u`
/// must come from the physical response under the same choices `q`.
pub open spec fn project(b: Cta, z: Live, u: Live, t: Live, g: int) -> Live {
    let n = width(b, z.xs, g);
    let i = (g, z.xs[g].group.round);
    Live {
        xs: Seq::new(
            t.xs.len(),
            |h: int|
                if g <= h < g + n {
                    u.xs[h]
                } else {
                    t.xs[h]
                },
        ),
        views: Seq::new(
            t.views.len(),
            |h: int|
                if g <= h < g + n {
                    u.views[h]
                } else {
                    t.views[h]
                },
        ),
        seen: publish(t.seen, i, u.seen.get(i)),
    }
}

} // verus!
}
