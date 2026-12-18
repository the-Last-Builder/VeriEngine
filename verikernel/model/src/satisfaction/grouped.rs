//! Interleave whole warps, not lanes. Each selection attempts one round on
//! the selected warp's current snapshot, including its own lane-local bytes.
//! `access` justifies those views separately; this is not a shared-memory
//! scheduler or a claim that hardware services a particular warp.
use super::grid::joint::{self, *};
use super::*;
use crate::dispatch::*;
use crate::warp::rounds::{self, WarpState};

pub mod access;
pub mod barrier;
pub mod progress;
pub mod publication;
pub mod realization;
pub mod visibility;
pub mod work;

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

/// Restrict a longer reached path to the next transition. Prefix uniqueness
/// identifies its source with the selected warp, including all 32 ideals.
proof fn lemma_successor(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    init: ThreadState,
    x: Group,
    m: nat,
    end: WarpState,
)
    requires
        rounds::prefix(lines, c, init, x.round, x.warp),
        rounds::prefix(lines, c, init, m, end),
        x.round < m,
    ensures
        exists|post: WarpState| advances(lines, c, x, post),
    decreases m,
{
    hide(rounds::ordinary);
    hide(rounds::collective);
    let k = (m - 1) as nat;
    let prev = rounds::lemma_last(lines, c, init, k, end);
    if k == x.round {
        rounds::lemma_prefix_unique(lines, c, init, k, x.warp, prev);
        assert(advances(lines, c, x, end));
    } else {
        lemma_successor(lines, c, init, x, k, prev);
    }
}

pub proof fn lemma_attempt(
    lines: Seq<FlatPtxLine>,
    c: Seq<ThreadContext>,
    init: ThreadState,
    n: nat,
    end: WarpState,
    x: Group,
)
    requires
        rounds::returned(lines, c, init, n, end),
        aligned(lines, c, init, n, end, x),
        x.status is Ready,
    ensures
        ({
            let y = attempt(lines, c, x);
            &&& aligned(lines, c, init, n, end, y)
            &&& if x.round < n {
                &&& y.status is Ready && y.round == x.round + 1
                &&& advances(lines, c, x, y.warp)
                &&& forall|post: WarpState| #[trigger]
                    advances(lines, c, x, post) ==> post == y.warp
            } else {
                &&& terminal(lines, c, x.warp)
                &&& y == (Group { status: Status::Retired, ..x })
            }
        }),
{
    hide(spec_step);
    hide(rounds::ordinary);
    hide(rounds::collective);
    if x.round < n {
        if terminal(lines, c, x.warp) {
            rounds::lemma_exit(lines, c, init, x.round, x.warp, 0, n, end);
        }
        lemma_successor(lines, c, init, x, n, end);
        let y = attempt(lines, c, x);
        rounds::lemma_next(lines, c, init, x.round, x.warp, y.warp);
        if y.round == n {
            rounds::lemma_prefix_unique(lines, c, init, n, y.warp, end);
        }
        assert forall|post: WarpState| #[trigger] advances(lines, c, x, post) implies post
            == y.warp by {
            rounds::lemma_next(lines, c, init, x.round, x.warp, post);
            rounds::lemma_prefix_unique(lines, c, init, y.round, y.warp, post);
        }
    }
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

proof fn lemma_charge(groups: Seq<Group>, g: int, y: Group, count: nat)
    requires
        eligible(groups, g),
        count <= groups.len(),
        (y.status is Ready && y.round == groups[g].round + 1) || (y.status is Retired && y.round
            == groups[g].round),
    ensures
        spent(groups.update(g, y), count) == spent(groups, count) + if g < count {
            1nat
        } else {
            0nat
        },
    decreases count,
{
    if count > 0 {
        lemma_charge(groups, g, y, (count - 1) as nat);
    }
}

proof fn lemma_start(groups: Seq<Group>, count: nat)
    requires
        count <= groups.len(),
        forall|g: int|
            0 <= g < groups.len() ==> (#[trigger] groups[g]).round == 0
                && groups[g].status is Ready,
    ensures
        spent(groups, count) == 0,
    decreases count,
{
    if count > 0 {
        lemma_start(groups, (count - 1) as nat);
    }
}

proof fn lemma_cost(groups: Seq<Group>, ns: Seq<nat>)
    requires
        ns.len() <= groups.len(),
        forall|g: int|
            0 <= g < ns.len() ==> {
                let x = #[trigger] groups[g];
                &&& x.round <= ns[g]
                &&& x.status is Retired ==> x.round == ns[g]
            },
    ensures
        spent(groups, ns.len()) <= spec_service_bound(ns),
        (spent(groups, ns.len()) == spec_service_bound(ns)) <==> (forall|g: int|
            0 <= g < ns.len() ==> (#[trigger] groups[g]).status is Retired),
    decreases ns.len(),
{
    if ns.len() > 0 {
        lemma_cost(groups, ns.drop_last());
        let i = ns.len() - 1;
        assert(groups[i].round <= ns[i]);
    }
}

/// Induction on the actual interleaving. Missing groups retain the common
/// start, and only a selected warp can change. Equality charges every Ret.
pub proof fn lemma_services(
    lines: Seq<FlatPtxLine>,
    contexts: Seq<ThreadContext>,
    init: ThreadState,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    schedule: Seq<int>,
)
    requires
        joint::family(lines, contexts, init, ns, ends),
        admissible(lines, contexts, init, schedule),
    ensures
        ({
            let groups = run(lines, contexts, init, schedule);
            &&& groups.len() == ends.len()
            &&& forall|g: int|
                0 <= g < groups.len() ==> aligned(
                    lines,
                    members(contexts, g),
                    init,
                    ns[g],
                    ends[g],
                    #[trigger] groups[g],
                )
            &&& spent(groups, groups.len()) == schedule.len()
            &&& schedule.len() <= spec_service_bound(ns)
            &&& finished(groups) == (schedule.len() == spec_service_bound(ns))
            &&& finished(groups) ==> snapshots(groups) == ends
            &&& !finished(groups) ==> exists|g: int| eligible(groups, g)
        }),
    decreases schedule.len(),
{
    hide(attempt);
    hide(rounds::ordinary);
    hide(rounds::collective);
    hide(spec_step);
    hide(spent);
    hide(spec_service_bound);
    let groups = run(lines, contexts, init, schedule);
    if schedule.len() == 0 {
        assert(groups.len() == ends.len());
        assert forall|g: int| 0 <= g < groups.len() implies aligned(
            lines,
            members(contexts, g),
            init,
            ns[g],
            ends[g],
            #[trigger] groups[g],
        ) by {
            let c = members(contexts, g);
            assert(rounds::returned(lines, c, init, ns[g], ends[g]));
            rounds::lemma_zero(lines, c, init);
            if ns[g] == 0 {
                rounds::lemma_prefix_unique(lines, c, init, 0, groups[g].warp, ends[g]);
            }
        }
        lemma_start(groups, groups.len());
    } else {
        let prior = schedule.drop_last();
        let before = run(lines, contexts, init, prior);
        let g = schedule.last();
        lemma_services(lines, contexts, init, ns, ends, prior);
        let c = members(contexts, g);
        lemma_attempt(lines, c, init, ns[g], ends[g], before[g]);
        lemma_charge(before, g, attempt(lines, c, before[g]), before.len());
        assert forall|i: int| 0 <= i < groups.len() implies aligned(
            lines,
            members(contexts, i),
            init,
            ns[i],
            ends[i],
            #[trigger] groups[i],
        ) by {
            if i != g {
                assert(groups[i] == before[i]);
            }
        }
    }
    lemma_cost(groups, ns);
    if finished(groups) {
        assert(snapshots(groups) =~= ends);
    } else {
        let g = choose|g: int| 0 <= g < groups.len() && !(#[trigger] groups[g].status is Retired);
        assert(eligible(groups, g));
    }
}

// Two active warps at Ret. Missing service is not completion, nor may a
// second terminal fetch substitute for service of the missing warp.
proof fn terminal_control(base: ThreadContext, state: ThreadState) {
    hide(spec_exec_inst);
    let contexts = Seq::new(
        64,
        |t: int|
            ThreadContext {
                coords: ThreadCoords {
                    tid_x: t as u32,
                    lane_id: (t % 32) as u32,
                    ..single_thread_coords()
                },
                ..base
            },
    );
    let init = ThreadState { pc: 0, ..state };
    let lines = seq![FlatPtxLine::Ret];
    let ns = seq![0nat, 0nat];
    let w = rounds::start(init);
    let ends = seq![w, w];
    assert forall|g: int| 0 <= g < 2 implies rounds::returned(
        lines,
        members(contexts, g),
        init,
        ns[g],
        #[trigger] ends[g],
    ) by {
        let c = members(contexts, g);
        assert(rounds::participants(c));
        rounds::lemma_zero(lines, c, init);
    }
    assert(joint::family(lines, contexts, init, ns, ends));
    let empty = Seq::<int>::empty();
    progress::lemma_extend(lines, contexts, init, ns, ends, empty, 1);
    let partial = empty.push(1);
    let groups = run(lines, contexts, init, partial);
    assert(!finished(groups)) by {
        assert(eligible(groups, 0));
    }
    assert(!admissible(lines, contexts, init, partial.push(1))) by {
        assert(partial.push(1).drop_last() =~= partial);
    }
    progress::lemma_extend(lines, contexts, init, ns, ends, partial, 0);
    assert(finished(run(lines, contexts, init, partial.push(0))));
}

// Admission looks only at the selected pre-state. An out-of-bounds fetch
// can therefore be recorded, but cannot count as a completed return.
proof fn fault_control(contexts: Seq<ThreadContext>, init: ThreadState)
    requires
        contexts.len() == 32,
{
    hide(spec_exec_inst);
    hide(ideal_step);
    hide(spec_step_mem_event);
    hide(rounds::participants);
    hide(crate::warp::shuffle::ideal_shuffle_step);
    let lines = Seq::<FlatPtxLine>::empty();
    let empty = Seq::<int>::empty();
    let log = empty.push(0);
    let before = run(lines, contexts, init, empty);
    assert(log.drop_last() =~= empty);
    assert(log.last() == 0);
    assert(eligible(before, 0));
    assert(admissible(lines, contexts, init, empty));
    assert(admissible(lines, contexts, init, log));
    let c = members(contexts, 0);
    assert(c.len() == 32);
    let x = before[0];
    assert(x.warp == rounds::start(init));
    assert(spec_step(lines, c[0], x.warp.threads[0]) is Faulted);
    assert(!terminal(lines, c, x.warp));
    assert(crate::warp::shuffle::shuffle_step(lines, x.warp.threads) is None);
    assert forall|post: WarpState| !(#[trigger] advances(lines, c, x, post)) by {
        if rounds::ordinary(lines, c, x.round, x.warp, post) {
            assert(spec_step(lines, c[0], x.warp.threads[0]) is Next);
        }
    }
    assert(attempt(lines, c, x).status is Fault);
    let groups = run(lines, contexts, init, log);
    assert(groups[0] == attempt(lines, c, x));
    assert(!finished(groups));
    assert(!eligible(groups, 0));
}

} // verus!
