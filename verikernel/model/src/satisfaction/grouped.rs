//! Interleave whole warps, not lanes. Each selection attempts one round on
//! the selected warp's current snapshot, including its own lane-local bytes.
//! `access` justifies those views separately; this is not a shared-memory
//! scheduler or a claim that hardware services a particular warp.
pub(crate) use super::grid::joint::{self, *};
use super::*;
use crate::dispatch::*;
use crate::warp::rounds::{self, WarpState};

pub use super::grouped_barrier as barrier;
pub use super::grouped_realization as realization;
pub use super::grouped_work as work;

verus! {

pub ghost enum Status {
    Ready,
    Retired,
    Fault,
}

pub ghost struct Group {
    pub round: nat,
    pub warp: WarpState,
    pub status: Status,
}

pub open spec fn terminal(lines: Seq<FlatPtxLine>, c: Seq<ThreadContext>, w: WarpState) -> bool {
    &&& rounds::participants(c) && rounds::full(w)
    &&& forall|l: int|
        0 <= l < 32 ==> spec_step(lines, c[l], #[trigger] w.threads[l]) == StepOutcome::Terminated(
            w.threads[l],
        )
}

pub open spec fn advances(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    pre: Group,
    post: WarpState,
) -> bool {
    rounds::ordinary(lines, c, pre.round, pre.warp, post) || rounds::collective(
        lines,
        pre.warp,
        post,
    )
}

/// No reference lengths, paths or end states enter dispatch. An unmatched
/// participation, failed physical step or missing ideal transfer can fault.
/// Ret is a separate fetch, not an extra committed instruction.
pub open spec fn attempt(lines: Seq<FlatPtxLine>, c: Seq<ThreadContext>, pre: Group) -> Group {
    if terminal(lines, c, pre.warp) {
        Group { status: Status::Retired, ..pre }
    } else if exists|post: WarpState| advances(lines, c, pre, post) {
        let post = choose|post: WarpState| advances(lines, c, pre, post);
        Group { round: pre.round + 1, warp: post, status: Status::Ready }
    } else {
        Group { status: Status::Fault, ..pre }
    }
}

pub open spec fn eligible(groups: Seq<Group>, g: int) -> bool {
    0 <= g < groups.len() && groups[g].status is Ready
}

pub open spec fn run(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<int>,
) -> Seq<Group>
    decreases schedule.len(),
{
    if schedule.len() == 0 {
        Seq::new(
            contexts.len() / 32,
            |_: int| Group { round: 0, warp: rounds::start(init), status: Status::Ready },
        )
    } else {
        let before = run(lines, contexts, init, schedule.drop_last());
        let g = schedule.last();
        if eligible(before, g) {
            before.update(g, attempt(lines, members(contexts, g), before[g]))
        } else {
            before
        }
    }
}

/// Record service only. A warp may be missing entirely, but an out-of-range
/// selection or service after a stop is not an admissible entry. Even a
/// faulting attempt is admitted. Delays are repeated observations in history.
pub open spec fn admissible(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    schedule: Seq<int>,
) -> bool
    decreases schedule.len(),
{
    schedule.len() == 0 || {
        let prior = schedule.drop_last();
        &&& admissible(lines, contexts, init, prior)
        &&& eligible(run(lines, contexts, init, prior), schedule.last())
    }
}

pub open spec fn finished(groups: Seq<Group>) -> bool {
    forall|g: int| 0 <= g < groups.len() ==> (#[trigger] groups[g]).status is Retired
}

pub open spec fn snapshots(groups: Seq<Group>) -> Seq<WarpState> {
    Seq::new(groups.len(), |g: int| groups[g].warp)
}

/// This invariant is proved, never part of admission. One round ordinal
/// indexes the entire snapshot, even on repeated visits to a shuffle PC.
pub open spec fn aligned(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    end: WarpState,
    x: Group,
) -> bool {
    &&& rounds::prefix(lines, c, init, x.round, x.warp)
    &&& x.round <= n
    &&& !(x.status is Fault)
    &&& x.status is Retired ==> x.round == n
    &&& x.round == n ==> x.warp == end
}

pub open spec fn spent(groups: Seq<Group>, count: nat) -> nat
    recommends
        count <= groups.len(),
    decreases count,
{
    if count == 0 {
        0
    } else {
        let x = groups[count - 1];
        spent(groups, (count - 1) as nat) + x.round + if x.status is Retired {
            1nat
        } else {
            0nat
        }
    }
}

} // verus!
/// The service machine keeps lane-local images. Exclude raw conflicts from
/// actual fetches before using any visibility condition on a refreshed view.
pub mod access {
    use super::*;
    use crate::footprint::*;
    use crate::hazards::*;
    use crate::visibility::*;
    use crate::warp::shuffle::*;

    verus! {

pub open spec fn lane(groups: Seq<Group>, t: int) -> ThreadState
    recommends
        0 <= t < 32 * groups.len(),
{
    groups[t / 32].warp.threads[t % 32]
}

/// For every ready lane this identifies the fetch by *address evaluation*,
/// not by assuming that its bytes were visible or that it could commit.
pub open spec fn covered(
    lines: Seq<FlatPtxLine>,
    groups: Seq<Group>,
    ends: Seq<WarpState>,
    t: int,
) -> bool {
    let s = lane(groups, t);
    let i = joint::traces(snapshots(groups))[t].len() as int;
    let all = joint::traces(ends);
    &&& s.pc < lines.len()
    &&& spec_fetched_access(lines[s.pc as int]) matches Some((rd, write, width)) ==> {
        let e = all[t][i];
        &&& occurrence(all, t, i)
        &&& spec_current_rd(s, rd) == Ok(e.addr)
        &&& e.width == width && e.is_write == write
        &&& forall|u: int, a: int|
            t != u && e.addr <= a < e.addr + e.width ==> !(#[trigger] thread_writes_byte(all, u, a))
    }
}

/// Visibility in the local model: a load reads its initial bytes or the
/// latest covering own stores, and no other lane can write those bytes.
pub open spec fn visible(
    lines: Seq<FlatPtxLine>,
    init: ThreadState,
    groups: Seq<Group>,
    ends: Seq<WarpState>,
) -> bool {
    forall|t: int|
        0 <= t < groups.len() * 32 && eligible(groups, t / 32) ==> {
            let s = #[trigger] lane(groups, t);
            &&& covered(lines, groups, ends, t)
            &&& spec_attempted_load(lines, s) matches Some((addr, width)) ==> forall|a: int|
                addr <= a < addr + width ==> #[trigger] trace_byte_effect(
                    init.mem,
                    s.mem,
                    joint::traces(snapshots(groups))[t],
                    a,
                )
        }
}

} // verus!
}

/// A service-count bound is not a time bound. Stuttering is unrestricted
/// except for eventual aggregate service while at least one warp is ready.
pub mod progress {
    use super::*;
    use verimath_model::analysis::Cut;

    verus! {

/// Observations extend one service log. There is no requirement to service
/// each warp fairly or even to take a step at the next observation. A fault
/// would not itself request more service; exclusion is proved independently.
pub open spec fn serviced(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    history: spec_fn(nat) -> Seq<int>,
) -> bool {
    &&& forall|i: nat| admissible(lines, contexts, init, #[trigger] history(i))
    &&& forall|i: nat, j: nat|
        i < j ==> {
            &&& (#[trigger] history(i)).len() <= (#[trigger] history(j)).len()
            &&& history(j).take(history(i).len() as int) == history(i)
        }
    &&& forall|i: nat, g: int| #[trigger]
        eligible(run(lines, contexts, init, history(i)), g) ==> exists|j: nat|
            j > i && (#[trigger] history(j)).len() > history(i).len()
}

} // verus!
}

/// Visibility of synchronous x4 transfers across full-CTA barrier releases.
/// A key is (physical warp ordinal, committed round), never a static PC.
/// The scheduler supplies the generation from that warp's arrival history.
/// No writes are initially visible. Concurrent claims are checked from the
/// fetched addresses, before inspecting initialization or loaded values.
pub mod publication {
    use crate::ir::*;
    use crate::operational::*;
    use crate::warp::matrix::*;
    use crate::warp::rounds::WarpState;
    use verimath_model::analysis::Cut;
    use vstd::prelude::*;

    verus! {

pub type Issue = (int, nat);

pub ghost struct Access {
    pub generation: nat,
    pub reads: Set<int>,
    pub writes: Map<int, (u16, Cut)>,
}

/// A single attempted half anywhere in the row is enough. Compare byte
/// addresses before narrowing; the last aligned row ends at 2^32.
pub open spec fn row_starts(e: Option<Access>) -> Set<u32> {
    match e {
        None => Set::empty(),
        Some(t) => {
            let touched = t.reads.union(t.writes.dom());
            Set::range(0u32, u32::MAX).filter(
                |a: u32|
                    a % 16 == 0 && exists|v: int| #[trigger]
                        touched.contains(v) && a as int <= v < a as int + 16,
            )
        },
    }
}

/// Addresses are independent of data availability. Even a faulting load
/// cannot hide an overlap by failing the initialization check first.
pub open spec fn footprint_at(inst: KernelInst, pre: WarpState) -> (Set<int>, Set<int>) {
    match inst {
        KernelInst::LdMatrixX4B16 { addr_r, .. } => (footprint(rows(pre, addr_r)), Set::empty()),
        KernelInst::StMatrixX4B16 { addr_r, .. } => (Set::empty(), footprint(rows(pre, addr_r))),
        _ => (Set::empty(), Set::empty()),
    }
}

pub open spec fn record(generation: nat, t: Transfer, exact: Map<int, Cut>) -> Access {
    Access {
        generation,
        reads: t.reads,
        writes: Map::new(t.writes, |a: int| (t.shared[a], exact[a])),
    }
}

/// Half starts are even byte addresses. Disallow unordered reuse even by
/// one warp: a later instruction is not by itself a shared-memory fence.
pub open spec fn compatible(r: Set<int>, w: Set<int>, other: Access) -> bool {
    &&& forall|a: int| #[trigger]
        w.contains(a) ==> !other.reads.contains(a) && !other.writes.dom().contains(a)
    &&& forall|a: int| #[trigger] r.contains(a) ==> !other.writes.dom().contains(a)
}

pub open spec fn separated(events: Map<Issue, Access>) -> bool {
    forall|i: Issue, j: Issue|
        #![trigger events[i],events[j]]
        i != j && events.dom().contains(i) && events.dom().contains(j) && events[i].generation
            == events[j].generation ==> compatible(
            events[i].reads,
            events[i].writes.dom(),
            events[j],
        )
}

/// Check a new attempted footprint against every earlier issue in this
/// generation, including outstanding readers. This test needs no read value.
pub open spec fn clear(events: Map<Issue, Access>, k: nat, r: Set<int>, w: Set<int>) -> bool {
    forall|i: Issue|
        events.dom().contains(i) && (#[trigger] events[i]).generation == k ==> compatible(
            r,
            w,
            events[i],
        )
}

pub open spec fn writer(events: Map<Issue, Access>, i: Issue, k: nat, a: int) -> bool {
    events.dom().contains(i) && events[i].generation == k && events[i].writes.dom().contains(a)
}

/// Apply exactly one generation per release. An unwritten half retains
/// its producer, even across an arbitrary number of empty generations.
pub open spec fn source(events: Map<Issue, Access>, k: nat, a: int) -> Option<Issue>
    decreases k,
{
    if k == 0 {
        None
    } else if exists|i: Issue| #[trigger] writer(events, i, (k - 1) as nat, a) {
        Some(choose|i: Issue| #[trigger] writer(events, i, (k - 1) as nat, a))
    } else {
        source(events, (k - 1) as nat, a)
    }
}

pub open spec fn latest(events: Map<Issue, Access>, k: nat, a: int, i: Issue) -> bool {
    &&& events.dom().contains(i) && events[i].writes.dom().contains(a)
    &&& events[i].generation < k
    &&& forall|j: Issue|
        events.dom().contains(j) && (#[trigger] events[j]).writes.dom().contains(a)
            && events[j].generation < k && j != i ==> events[j].generation < events[i].generation
}

pub open spec fn earlier(xs: Map<Issue, Access>, ys: Map<Issue, Access>, k: nat) -> bool {
    forall|i: Issue|
        xs.dom().contains(i) && (#[trigger] xs[i]).generation < k ==> ys.get(i) == Some(xs[i])
}

pub open spec fn bits(events: Map<Issue, Access>, k: nat) -> Map<int, u16> {
    Map::new(
        Set::range(0, 4294967296).filter(|a: int| source(events, k, a) is Some),
        |a: int| events[source(events, k, a)->Some_0].writes[a].0,
    )
}

pub open spec fn ideals(events: Map<Issue, Access>, k: nat) -> Map<int, Cut> {
    Map::new(bits(events, k).dom(), |a: int| events[source(events, k, a)->Some_0].writes[a].1)
}

} // verus!
}

/// What a serviced warp can actually see. A reference family may describe
/// future writes, but no half read at a legal frontier can depend on one.
/// The dynamic producer must have committed before its own matching arrival.
pub mod visibility {
    use super::barrier::service::*;
    use super::barrier::*;
    use super::publication::*;
    use vstd::prelude::*;

    verus! {

/// Indexing condition only. The instruction that contributed each record
/// and the physical and ideal values it wrote are checked by dispatch.
pub open spec fn indexed(b: Cta, paths: Seq<Seq<Local>>, events: Map<Issue, Access>) -> bool {
    &&& separated(events)
    &&& forall|i: Issue|
        events.dom().contains(i) ==> {
            let (g, n) = i;
            let x = paths[g][n as int];
            &&& 0 <= g < paths.len() && n + 1 < paths[g].len()
            &&& at_work(b, g, x)
            &&& (#[trigger] events[i]).generation == x.visits.len()
        }
}

/// A retiring service does not add an issue. Neither does an eligible but
/// not yet selected warp, even when another warp has reached the same PC.
pub open spec fn committed(events: Map<Issue, Access>, xs: Seq<Local>) -> Map<Issue, Access> {
    Map::new(
        events.dom().filter(|i: Issue| 0 <= i.0 < xs.len() && i.1 < xs[i.0].group.round),
        |i: Issue| events[i],
    )
}

} // verus!
}
