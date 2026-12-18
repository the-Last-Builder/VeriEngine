//! What a serviced warp can actually see. A reference family may describe
//! future writes, but no half read at a legal frontier can depend on one.
//! The dynamic producer must have committed before its own matching arrival.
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

proof fn monotone(b: Cta, g: int, path: Seq<Local>, i: int, j: int)
    requires
        executable(b, g, path),
        0 <= i <= j < path.len(),
    ensures
        path[i].visits.len() <= path[j].visits.len(),
    decreases j - i,
{
    hide(at_work);
    hide(at_barrier);
    hide(super::attempt);
    if i < j {
        monotone(b, g, path, i, j - 1);
        assert(step(b, g, path[j - 1]) == path[j]);
    }
}

proof fn consumed(b: Cta, paths: Seq<Seq<Local>>, s: Seq<int>, events: Map<Issue, Access>, i: Issue)
    requires
        balanced(b, paths),
        admissible(b, s),
        indexed(b, paths, events),
        events.dom().contains(i),
        events[i].generation < run(b, s)[i.0].visits.len(),
    ensures
        i.1 < run(b, s)[i.0].group.round,
{
    hide(step);
    hide(run);
    hide(super::terminal);
    hide(at_work);
    lemma_services(b, paths, s);
    let (g, n) = i;
    let x = run(b, s)[g];
    if x.group.round <= n {
        monotone(b, g, paths[g], x.group.round as int, n as int);
    }
}

/// Every eligible selection sees the same physical and mathematical image
/// as the corresponding local trace, even with unequal service counts.
pub proof fn lemma_visible(
    b: Cta,
    paths: Seq<Seq<Local>>,
    s: Seq<int>,
    g: int,
    events: Map<Issue, Access>,
)
    requires
        balanced(b, paths),
        admissible(b, s),
        eligible(b, run(b, s), g),
        indexed(b, paths, events),
    ensures
        ({
            let xs = run(b, s);
            let seen = committed(events, xs);
            let k = xs[g].visits.len();
            &&& separated(seen)
            &&& earlier(events, seen, k) && earlier(seen, events, k)
            &&& bits(events, k) == bits(seen, k) && ideals(events, k) == ideals(seen, k)
            &&& !seen.dom().contains((g, xs[g].group.round))
        }),
{
    hide(step);
    hide(super::terminal);
    hide(at_work);
    hide(run);
    hide(fixed);
    hide(compatible);
    hide(bits);
    hide(ideals);
    let xs = run(b, s);
    let seen = committed(events, xs);
    let k = xs[g].visits.len();
    assert forall|i: Issue, j: Issue|
        #![trigger seen[i],seen[j]]
        i != j && seen.dom().contains(i) && seen.dom().contains(j) && seen[i].generation
            == seen[j].generation implies compatible(
        seen[i].reads,
        seen[i].writes.dom(),
        seen[j],
    ) by {
        assert(seen[i] == events[i] && seen[j] == events[j]);
    }
    assert forall|i: Issue|
        events.dom().contains(i) && (#[trigger] events[i]).generation < k implies seen.get(i)
        == Some(events[i]) by {
        let a = events[i].generation as int;
        assert(released(b, xs, a, xs[g].visits[a]));
        assert(a < xs[i.0].visits.len());
        consumed(b, paths, s, events, i);
    }
    assert(earlier(seen, events, k));
    lemma_images(events, seen, k);
}

/// Check the attempted footprint, not the returned bits. Earlier readers in
/// the same generation exclude even a same-value overwrite.
pub proof fn lemma_clear(events: Map<Issue, Access>, xs: Seq<Local>, g: int)
    requires
        separated(events),
        0 <= g < xs.len(),
        events.dom().contains((g, xs[g].group.round)),
    ensures
        ({
            let e = events[(g, xs[g].group.round)];
            clear(committed(events, xs), e.generation, e.reads, e.writes.dom())
        }),
{
    hide(compatible);
    let seen = committed(events, xs);
    let i = (g, xs[g].group.round);
    let e = events[i];
    assert forall|j: Issue|
        seen.dom().contains(j) && (#[trigger] seen[j]).generation
            == e.generation implies compatible(e.reads, e.writes.dom(), seen[j]) by {
        assert(i != j);
        assert(seen[j] == events[j]);
    }
}

/// Invert the schedule, not a speculated per-warp path. Only a successful
/// arrival, work response or ordinary round can advance the commit counter.
proof fn issued(b: Cta, s: Seq<int>, g: int, n: nat) -> (j: int)
    requires
        admissible(b, s),
        0 <= g < b.warps,
        n < run(b, s)[g].group.round,
    ensures
        0 <= j < s.len() && s[j] == g,
        eligible(b, run(b, s.take(j)), g),
        run(b, s.take(j))[g].group.round == n,
        run(b, s.take(j + 1))[g] == step(b, g, run(b, s.take(j))[g]),
        run(b, s.take(j + 1))[g].group.round == n + 1,
    decreases s.len(),
{
    hide(at_work);
    hide(at_barrier);
    hide(super::terminal);
    hide(super::advances);
    if s.len() == 0 {
        assert(false);
        0
    } else {
        let q = s.drop_last();
        let x = run(b, q)[g];
        if n < x.group.round {
            let j = issued(b, q, g, n);
            assert(q.take(j) =~= s.take(j));
            assert(q.take(j + 1) =~= s.take(j + 1));
            j
        } else {
            assert(s.last() == g);
            assert(run(b, s)[g] == step(b, g, x));
            assert(step(b, g, x).group.round <= x.group.round + 1);
            assert(s.take(s.len() - 1) =~= q);
            assert(s.take(s.len() as int) =~= s);
            s.len() - 1
        }
    }
}

/// Name both services in the actual history: the selected write and the
/// distinct arrival that released it. The issuing warp need not be the
/// consuming warp and either PC may have been visited repeatedly.
pub proof fn lemma_producer(
    b: Cta,
    paths: Seq<Seq<Local>>,
    s: Seq<int>,
    g: int,
    events: Map<Issue, Access>,
    a: int,
    i: Issue,
) -> (order: (int, int))
    requires
        balanced(b, paths),
        admissible(b, s),
        eligible(b, run(b, s), g),
        indexed(b, paths, events),
        source(committed(events, run(b, s)), run(b, s)[g].visits.len(), a) == Some(i),
    ensures
        ({
            let (j, h) = order;
            let xs = run(b, s);
            let k = xs[g].visits.len();
            let generation = events[i].generation as int;
            let x = run(b, s.take(j))[i.0];
            let y = run(b, s.take(h))[i.0];
            &&& source(events, k, a) == Some(i) && latest(events, k, a, i)
            &&& 0 <= j < h < s.len() && s[j] == i.0 && s[h] == i.0
            &&& eligible(b, run(b, s.take(j)), i.0) && eligible(b, run(b, s.take(h)), i.0)
            &&& x == paths[i.0][i.1 as int] && at_work(b, i.0, x)
            &&& x.group.round == i.1 && x.visits.len() == generation
            &&& run(b, s.take(j + 1))[i.0] == step(b, i.0, x) && run(
                b,
                s.take(j + 1),
            )[i.0].group.round == i.1 + 1
            &&& y.visits.len() == generation && at_barrier(
                b.lines,
                super::members(b.contexts, i.0),
                y.group.warp,
            )
            &&& released(b, xs, generation, xs[g].visits[generation]) && y.group.warp.threads[0].pc
                == xs[g].visits[generation]
        }),
{
    hide(step);
    hide(run);
    hide(at_work);
    hide(at_barrier);
    hide(fixed);
    hide(super::terminal);
    hide(source);
    hide(separated);
    let xs = run(b, s);
    let k = xs[g].visits.len();
    lemma_visible(b, paths, s, g, events);
    lemma_independent(events, committed(events, xs), k, a);
    lemma_source(events, k, a);
    let generation = events[i].generation as int;
    lemma_extend(b, s, g);
    assert(s.push(g).take(s.len() as int) =~= s);
    let h = lemma_release_order(b, s.push(g), s.len() as int, generation, i.0);
    let prefix = s.take(h + 1);
    assert(s.push(g).take(h) =~= s.take(h));
    assert(s.push(g).take(h + 1) =~= prefix);
    let y = run(b, s.take(h))[i.0];
    lemma_arrival(b, i.0, y);
    lemma_before(b, s.push(g), h + 1);
    consumed(b, paths, prefix, events, i);
    let j = issued(b, prefix, i.0, i.1);
    assert(prefix.take(j) =~= s.take(j));
    assert(prefix.take(j + 1) =~= s.take(j + 1));
    lemma_before(b, s, j);
    lemma_services(b, paths, s.take(j));
    let x = run(b, s.take(j))[i.0];
    assert(paths[i.0][i.1 as int].group.status is Ready);
    assert(x == paths[i.0][i.1 as int]);
    assert(at_work(b, i.0, x));
    assert(j != h);
    (j, h)
}

} // verus!
