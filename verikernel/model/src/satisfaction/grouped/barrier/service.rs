//! Reference traces execute each warp in isolation, ignoring waits only.
//! No reference schedule, global completion or per-warp fairness premise.
use super::*;

verus! {

/// One ready state per fetch, including the final Ret. Every intervening
/// transition is local dispatch on the preceding reached state. In
/// particular this is a premise about the actual pre-release operands;
/// independently predicted future memory or asynchronous outcomes do not fit.
pub open spec fn executable(b: Cta, g: int, path: Seq<Local>) -> bool {
    let c = members(b.contexts, g);
    &&& path.len() > 0 && path[0] == start(b.init)
    &&& forall|i: int|
        0 <= i < path.len() ==> {
            let x = #[trigger] path[i];
            x.group.status is Ready && x.group.round == i
        }
    &&& forall|i: int|
        0 <= i && i + 1 < path.len() ==> #[trigger] step(b.lines, c, path[i]) == path[i + 1]
    &&& terminal(b.lines, c, path.last().group.warp)
}

/// Equal *ordered* PC sequences, including repeated visits. Work between
/// them, total round counts and choice streams need not agree.
pub open spec fn balanced(b: Cta, paths: Seq<Seq<Local>>) -> bool {
    &&& fixed(b) && paths.len() == b.warps
    &&& forall|g: int|
        0 <= g < b.warps ==> {
            let path = #[trigger] paths[g];
            &&& executable(b, g, path)
            &&& path.last().visits == paths[0].last().visits
        }
}

pub open spec fn lengths(paths: Seq<Seq<Local>>) -> Seq<nat> {
    Seq::new(paths.len(), |g: int| paths[g].last().group.round)
}

pub open spec fn groups(xs: Seq<Local>) -> Seq<Group> {
    Seq::new(xs.len(), |g: int| xs[g].group)
}

pub open spec fn tracks(path: Seq<Local>, x: Local) -> bool {
    let i = x.group.round as int;
    &&& i < path.len() && !(x.group.status is Fault)
    &&& x.visits == path[i].visits && x.group.warp == path[i].group.warp
    &&& x.group.status is Retired ==> i == path.len() - 1
}

proof fn lemma_step(b: Cta, g: int, path: Seq<Local>, x: Local)
    requires
        executable(b, g, path),
        tracks(path, x),
        x.group.status is Ready,
    ensures
        ({
            let y = step(b.lines, members(b.contexts, g), x);
            &&& tracks(path, y)
            &&& if x.group.round + 1 < path.len() {
                y.group.status is Ready && y.group.round == x.group.round + 1
            } else {
                y.group.status is Retired && y.group.round == x.group.round
            }
        }),
{
    hide(terminal);
    hide(advances);
    hide(at_barrier);
    let c = members(b.contexts, g);
    assert(x == path[x.group.round as int]);
    if x.group.round + 1 < path.len() {
        assert(step(b.lines, c, path[x.group.round as int]) == path[x.group.round as int + 1]);
    } else {
        assert(terminal(b.lines, c, x.group.warp));
        if at_barrier(b.lines, c, x.group.warp) {
            lemma_arrival(b.lines, c, x);
        }
    }
}

proof fn lemma_prefix(b: Cta, g: int, path: Seq<Local>, i: int)
    requires
        executable(b, g, path),
        0 <= i < path.len(),
    ensures
        path[i].visits.len() <= path.last().visits.len(),
        forall|k: int|
            0 <= k < path[i].visits.len() ==> (#[trigger] path[i].visits[k])
                == path.last().visits[k],
    decreases path.len() - i,
{
    hide(attempt);
    hide(at_barrier);
    if i + 1 < path.len() {
        lemma_prefix(b, g, path, i + 1);
        assert(step(b.lines, members(b.contexts, g), path[i]) == path[i + 1]);
        assert forall|k: int| 0 <= k < path[i].visits.len() implies (#[trigger] path[i].visits[k])
            == path.last().visits[k] by {
            assert(path[i].visits[k] == path[i + 1].visits[k]);
        }
    }
}

proof fn least(xs: Seq<Local>, g: int) -> (h: int)
    requires
        0 <= g < xs.len() && xs[g].group.status is Ready,
    ensures
        0 <= h < xs.len() && xs[h].group.status is Ready,
        forall|i: int|
            0 <= i < xs.len() && (#[trigger] xs[i]).group.status is Ready ==> xs[h].visits.len()
                <= xs[i].visits.len(),
    decreases xs[g].visits.len(),
{
    if exists|i: int|
        0 <= i < xs.len() && (#[trigger] xs[i]).group.status is Ready && xs[i].visits.len()
            < xs[g].visits.len() {
        let i = choose|i: int|
            0 <= i < xs.len() && (#[trigger] xs[i]).group.status is Ready && xs[i].visits.len()
                < xs[g].visits.len();
        least(xs, i)
    } else {
        g
    }
}

// A live warp with fewest arrivals cannot be blocked: even a retired
// peer has reached every site it needs. No assumption about the next pick.
proof fn lemma_enabled(b: Cta, paths: Seq<Seq<Local>>, xs: Seq<Local>)
    requires
        balanced(b, paths),
        xs.len() == b.warps,
        forall|g: int| 0 <= g < b.warps ==> tracks(paths[g], #[trigger] xs[g]),
        !finished(groups(xs)),
    ensures
        exists|g: int| eligible(b, xs, g),
{
    hide(step);
    hide(terminal);
    let i = choose|i: int|
        0 <= i < groups(xs).len() && !(#[trigger] groups(xs)[i].status is Retired);
    assert(xs[i].group.status is Ready);
    let g = least(xs, i);
    lemma_prefix(b, g, paths[g], xs[g].group.round as int);
    assert forall|k: int| 0 <= k < xs[g].visits.len() implies #[trigger] released(
        b,
        xs,
        k,
        xs[g].visits[k],
    ) by {
        let common = paths[0].last().visits;
        assert(common[k] == xs[g].visits[k]);
        assert forall|h: int| 0 <= h < xs.len() implies {
            let v = (#[trigger] xs[h]).visits;
            &&& k < v.len() && v[k] == xs[g].visits[k]
        } by {
            lemma_prefix(b, h, paths[h], xs[h].group.round as int);
            if xs[h].group.status is Retired {
                assert(xs[h].visits == common);
            }
            assert(k < xs[h].visits.len());
        }
    }
    assert(eligible(b, xs, g));
}

/// Every admissible prefix, even one omitting whole ordinals. Each
/// selection costs one: work, arrival, or Ret. Release itself is automatic.
pub proof fn lemma_services(b: Cta, paths: Seq<Seq<Local>>, s: Seq<int>)
    requires
        balanced(b, paths),
        admissible(b, s),
    ensures
        ({
            let xs = run(b, s);
            let gs = groups(xs);
            &&& xs.len() == b.warps
            &&& forall|g: int| 0 <= g < b.warps ==> tracks(paths[g], #[trigger] xs[g])
            &&& spent(gs, b.warps) == s.len()
            &&& s.len() <= spec_service_bound(lengths(paths))
            &&& finished(gs) == (s.len() == spec_service_bound(lengths(paths)))
            &&& finished(gs) ==> forall|g: int|
                0 <= g < b.warps ==> {
                    let x = #[trigger] xs[g];
                    &&& x.group.warp == paths[g].last().group.warp
                    &&& x.visits == paths[g].last().visits
                }
            &&& !finished(gs) ==> exists|g: int| eligible(b, xs, g)
        }),
    decreases s.len(),
{
    hide(step);
    hide(terminal);
    hide(fixed);
    hide(spent);
    hide(spec_service_bound);
    let xs = run(b, s);
    let gs = groups(xs);
    if s.len() == 0 {
        assert forall|g: int| 0 <= g < b.warps implies tracks(paths[g], #[trigger] xs[g]) by {
            assert(executable(b, g, paths[g]));
        }
        lemma_start(gs, b.warps);
    } else {
        let prior = s.drop_last();
        let before = run(b, prior);
        let g = s.last();
        lemma_services(b, paths, prior);
        lemma_step(b, g, paths[g], before[g]);
        assert(xs[g] == step(b.lines, members(b.contexts, g), before[g]));
        assert(gs =~= groups(before).update(g, xs[g].group));
        lemma_charge(groups(before), g, xs[g].group, b.warps);
        assert forall|i: int| 0 <= i < b.warps implies tracks(paths[i], #[trigger] xs[i]) by {
            if i != g {
                assert(xs[i] == before[i]);
            }
        }
    }
    let ns = lengths(paths);
    assert forall|g: int| 0 <= g < ns.len() implies {
        let x = #[trigger] gs[g];
        &&& x.round <= ns[g]
        &&& x.status is Retired ==> x.round == ns[g]
    } by {
        assert(executable(b, g, paths[g]));
        assert(paths[g][paths[g].len() - 1].group.round == paths[g].len() - 1);
    }
    lemma_cost(gs, ns);
    if !finished(gs) {
        lemma_enabled(b, paths, xs);
    } else {
        assert forall|g: int| 0 <= g < b.warps implies {
            let x = #[trigger] xs[g];
            &&& x.group.warp == paths[g].last().group.warp
            &&& x.visits == paths[g].last().visits
        } by {
            assert(gs[g].status is Retired);
        }
    }
}

/// Every finite omission can be repaired without changing that prefix.
pub proof fn lemma_continuation(b: Cta, paths: Seq<Seq<Local>>, s: Seq<int>) -> (done: Seq<int>)
    requires
        balanced(b, paths),
        admissible(b, s),
    ensures
        admissible(b, done),
        s.len() <= done.len() && done.take(s.len() as int) == s,
        done.len() == spec_service_bound(lengths(paths)),
        finished(groups(run(b, done))),
    decreases spec_service_bound(lengths(paths)) - s.len(),
{
    hide(balanced);
    hide(run);
    hide(step);
    hide(spec_service_bound);
    lemma_services(b, paths, s);
    let xs = run(b, s);
    if finished(groups(xs)) {
        assert(s.take(s.len() as int) =~= s);
        s
    } else {
        let g = choose|g: int| eligible(b, xs, g);
        lemma_extend(b, s, g);
        let next = s.push(g);
        let done = lemma_continuation(b, paths, next);
        assert(done.take(s.len() as int) =~= s) by {
            assert forall|i: int| 0 <= i < s.len() implies done[i] == #[trigger] s[i] by {
                assert(done.take(next.len() as int)[i] == next[i]);
            }
        }
        done
    }
}

/// Unbounded stuttering is permitted between services. The only liveness
/// premise is eventual *aggregate* service if an enabled warp exists.
pub open spec fn serviced(b: Cta, history: spec_fn(nat) -> Seq<int>) -> bool {
    &&& forall|i: nat| admissible(b, #[trigger] history(i))
    &&& forall|i: nat, j: nat|
        i < j ==> {
            &&& (#[trigger] history(i)).len() <= (#[trigger] history(j)).len()
            &&& history(j).take(history(i).len() as int) == history(i)
        }
    &&& forall|i: nat, g: int| #[trigger]
        eligible(b, run(b, history(i)), g) ==> exists|j: nat|
            j > i && (#[trigger] history(j)).len() > history(i).len()
}

pub proof fn lemma_eventual_return(
    b: Cta,
    paths: Seq<Seq<Local>>,
    history: spec_fn(nat) -> Seq<int>,
    now: nat,
) -> (k: nat)
    requires
        balanced(b, paths),
        serviced(b, history),
    ensures
        k >= now,
        forall|j: nat|
            j >= k ==> {
                &&& finished(groups(run(b, #[trigger] history(j))))
                &&& history(j).len() == spec_service_bound(lengths(paths))
            },
    decreases spec_service_bound(lengths(paths)) - history(now).len(),
{
    hide(balanced);
    hide(admissible);
    hide(run);
    hide(eligible);
    hide(finished);
    hide(spec_service_bound);
    lemma_services(b, paths, history(now));
    let xs = run(b, history(now));
    if finished(groups(xs)) {
        assert forall|j: nat| j >= now implies {
            &&& finished(groups(run(b, #[trigger] history(j))))
            &&& history(j).len() == spec_service_bound(lengths(paths))
        } by {
            lemma_services(b, paths, history(j));
        }
        now
    } else {
        let g = choose|g: int| eligible(b, xs, g);
        assert(eligible(b, xs, g));
        assert(exists|j: nat| j > now && (#[trigger] history(j)).len() > history(now).len());
        let later = choose|j: nat| j > now && (#[trigger] history(j)).len() > history(now).len();
        lemma_services(b, paths, history(later));
        lemma_eventual_return(b, paths, history, later)
    }
}

} // verus!
