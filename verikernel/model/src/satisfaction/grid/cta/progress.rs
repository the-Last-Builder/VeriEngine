//! A grid observation records one physical service log per CTA. Different
//! blocks can stutter independently; no block or warp has a fairness premise.
use super::*;
use crate::satisfaction::grouped::realization::outcome;

verus! {

pub open spec fn logs(blocks: Seq<Return>) -> Seq<Seq<int>> {
    Seq::new(blocks.len(), |c: int| blocks[c].done)
}

/// Each entry charges one physical selection, including Ret.
pub open spec fn services(s: Seq<Seq<int>>) -> nat
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        services(s.drop_last()) + s.last().len()
    }
}

proof fn lemma_count(s: Seq<Seq<int>>, t: Seq<Seq<int>>)
    requires
        s.len() == t.len(),
        forall|c: int| 0 <= c < s.len() ==> (#[trigger] s[c]).len() <= t[c].len(),
    ensures
        services(s) <= services(t),
        services(s) == services(t) <==> forall|c: int|
            0 <= c < s.len() ==> (#[trigger] s[c]).len() == t[c].len(),
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_count(s.drop_last(), t.drop_last());
        assert(s.last().len() <= t.last().len());
        if services(s) == services(t) {
            assert forall|c: int| 0 <= c < s.len() implies (#[trigger] s[c]).len()
                == t[c].len() by {
                if c < s.len() - 1 {
                    assert(s.drop_last()[c].len() == t.drop_last()[c].len());
                }
            }
        }
    }
}

pub open spec fn run(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    c: int,
    s: Seq<int>,
) -> Option<Live> {
    let b = launch(l, p, members(l, contexts, c), mem);
    realization::execute(l, (e.placements)(c), b, (e.requests)(c), s)
}

pub open spec fn reached(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    s: Seq<Seq<int>>,
) -> bool {
    &&& s.len() == grid_ctas(l)
    &&& forall|c: int| 0 <= c < s.len() ==> run(l, p, contexts, mem, e, c, #[trigger] s[c]) is Some
}

/// Enabledness looks only at the reached physical states, never at a
/// completed family or at the outcome of the next service.
pub open spec fn enabled(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    s: Seq<Seq<int>>,
) -> bool {
    exists|c: int, g: int|
        0 <= c < s.len() && #[trigger] barrier::warpgroup::ready(
            launch(l, p, members(l, contexts, c), mem),
            run(l, p, contexts, mem, e, c, s[c])->Some_0.xs,
            g,
        )
}

pub open spec fn same_image(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    s: Seq<Seq<int>>,
) -> bool {
    &&& s.len() == blocks.len()
    &&& forall|c: int|
        0 <= c < s.len() ==> {
            &&& (#[trigger] s[c]).len() == blocks[c].done.len()
            &&& run(l, p, contexts, mem, e, c, s[c]) == Some(blocks[c].end)
        }
}

/// Selection logs may differ. For guarded barriers and packet code, each warp's instructions,
/// sites and published rows still form a prefix of the ordered return.
pub proof fn lemma_prefix(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    s: Seq<Seq<int>>,
)
    requires
        family(l, p, contexts, mem, e, blocks, ns, ends),
        reached(l, p, contexts, mem, e, s),
    ensures
        services(s) <= services(logs(blocks)),
        enabled(l, p, contexts, mem, e, s) <==> services(s) < services(logs(blocks)),
        same_image(l, p, contexts, mem, e, blocks, s) <==> services(s) == services(logs(blocks)),
        forall|c: int|
            0 <= c < s.len() ==> {
                let b = launch(l, p, members(l, contexts, c), mem);
                let z = run(l, p, contexts, mem, e, c, #[trigger] s[c])->Some_0;
                let full = s[c].len() == blocks[c].done.len();
                &&& s[c].len() <= blocks[c].done.len()
                &&& grouped::finished(service::groups(z.xs)) == full
                &&& (z == blocks[c].end) == full
                &&& needs_monitor(b.lines) ==> {
                    let place = (e.placements)(c);
                    let q = (e.requests)(c);
                    let t = realization::trace(l, place, b, q, s[c]);
                    let end = realization::trace(l, place, b, q, blocks[c].done);
                    &&& t is Some && end is Some
                    &&& timeline::ordered(b, end->Some_0)
                    &&& timeline::stamped(b, t->Some_0)
                    &&& timeline::extension::extends(
                        timeline::histories(b, t->Some_0),
                        timeline::histories(b, end->Some_0),
                    )
                    &&& (t == end) == full
                }
                &&& !full ==> exists|g: int| barrier::warpgroup::ready(b, z.xs, g)
                &&& forall|g: int| #[trigger]
                    barrier::warpgroup::ready(b, z.xs, g) <==> run(
                        l,
                        p,
                        contexts,
                        mem,
                        e,
                        c,
                        s[c].push(g),
                    ) is Some
            },
{
    hide(realization::trace);
    hide(needs_monitor);
    hide(timeline::ordered);
    hide(timeline::stamped);
    hide(timeline::extension::extends);
    hide(services);
    hide(barrier::fixed);
    hide(barrier::released);
    assert forall|c: int| 0 <= c < s.len() implies {
        let b = launch(l, p, members(l, contexts, c), mem);
        let z = run(l, p, contexts, mem, e, c, #[trigger] s[c])->Some_0;
        let full = s[c].len() == blocks[c].done.len();
        &&& s[c].len() <= blocks[c].done.len()
        &&& grouped::finished(service::groups(z.xs)) == full
        &&& (z == blocks[c].end) == full
        &&& needs_monitor(b.lines) ==> {
            let place = (e.placements)(c);
            let q = (e.requests)(c);
            let t = realization::trace(l, place, b, q, s[c]);
            let end = realization::trace(l, place, b, q, blocks[c].done);
            &&& t is Some && end is Some
            &&& timeline::ordered(b, end->Some_0)
            &&& timeline::stamped(b, t->Some_0)
            &&& timeline::extension::extends(
                timeline::histories(b, t->Some_0),
                timeline::histories(b, end->Some_0),
            )
            &&& (t == end) == full
        }
        &&& !full ==> exists|g: int| barrier::warpgroup::ready(b, z.xs, g)
        &&& forall|g: int| #[trigger]
            barrier::warpgroup::ready(b, z.xs, g) <==> run(
                l,
                p,
                contexts,
                mem,
                e,
                c,
                s[c].push(g),
            ) is Some
    } by {
        let r = blocks[c];
        let b = launch(l, p, members(l, contexts, c), mem);
        let z = run(l, p, contexts, mem, e, c, s[c])->Some_0;
        let place = (e.placements)(c);
        let q = (e.requests)(c);
        outcome::lemma_prefix(l, place, b, q, r.done, r.end, s[c], z);
        if needs_monitor(b.lines) {
            let t = realization::trace(l, place, b, q, s[c])->Some_0;
            let end = realization::trace(l, place, b, q, r.done)->Some_0;
            outcome::prefix::lemma_ordered_prefix(l, place, b, q, r.done, end, s[c], t);
        }
    }
    let t = logs(blocks);
    lemma_count(s, t);
    if enabled(l, p, contexts, mem, e, s) {
        let (c, g) = choose|c: int, g: int|
            0 <= c < s.len() && #[trigger] barrier::warpgroup::ready(
                launch(l, p, members(l, contexts, c), mem),
                run(l, p, contexts, mem, e, c, s[c])->Some_0.xs,
                g,
            );
        let z = run(l, p, contexts, mem, e, c, s[c])->Some_0;
        assert(!(service::groups(z.xs)[g].status is Retired));
        assert(s[c].len() < t[c].len());
    } else if services(s) < services(t) {
        let c = choose|c: int| 0 <= c < s.len() && (#[trigger] s[c]).len() != t[c].len();
        let b = launch(l, p, members(l, contexts, c), mem);
        let z = run(l, p, contexts, mem, e, c, s[c])->Some_0;
        let g = choose|g: int| barrier::warpgroup::ready(b, z.xs, g);
        assert(barrier::warpgroup::ready(b, z.xs, g));
    }
}

pub open spec fn extends(s: Seq<Seq<int>>, t: Seq<Seq<int>>) -> bool {
    &&& s.len() == t.len()
    &&& forall|c: int|
        0 <= c < s.len() ==> {
            &&& (#[trigger] s[c]).len() <= t[c].len()
            &&& t[c].take(s[c].len() as int) == s[c]
        }
}

/// Observations can coalesce arbitrarily many selections. If any selection
/// is ready, some block must eventually receive service, possibly another.
pub open spec fn serviced(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    history: spec_fn(nat) -> Seq<Seq<int>>,
) -> bool {
    &&& forall|i: nat| reached(l, p, contexts, mem, e, #[trigger] history(i))
    &&& forall|i: nat, j: nat| i < j ==> extends(#[trigger] history(i), #[trigger] history(j))
    &&& forall|i: nat|
        enabled(l, p, contexts, mem, e, #[trigger] history(i)) ==> exists|j: nat, c: int|
            i < j && 0 <= c < history(i).len() && (#[trigger] history(j)[c]).len() > history(
                i,
            )[c].len()
}

/// The bound is on selections, not elapsed time. A block can be ignored
/// only while the other blocks have a finite supply of selections left.
pub proof fn lemma_eventual_return(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    history: spec_fn(nat) -> Seq<Seq<int>>,
    now: nat,
) -> (k: nat)
    requires
        family(l, p, contexts, mem, e, blocks, ns, ends),
        serviced(l, p, contexts, mem, e, history),
    ensures
        k >= now,
        forall|j: nat|
            j >= k ==> {
                &&& #[trigger] history(j) == history(k)
                &&& services(history(j)) == services(logs(blocks))
                &&& same_image(l, p, contexts, mem, e, blocks, history(j))
            },
    decreases services(logs(blocks)) - services(history(now)),
{
    hide(realization::execute);
    hide(family);
    hide(services);
    hide(enabled);
    hide(barrier::warpgroup::ready);
    hide(grouped::finished);
    let s = history(now);
    lemma_prefix(l, p, contexts, mem, e, blocks, ns, ends, s);
    if enabled(l, p, contexts, mem, e, s) {
        let (j, c) = choose|j: nat, c: int|
            now < j && 0 <= c < s.len() && (#[trigger] history(j)[c]).len() > s[c].len();
        lemma_count(s, history(j));
        lemma_prefix(l, p, contexts, mem, e, blocks, ns, ends, history(j));
        assert(services(s) < services(history(j)));
        lemma_eventual_return(l, p, contexts, mem, e, blocks, ns, ends, history, j)
    } else {
        assert forall|j: nat| j > now implies #[trigger] history(j) == s by {
            let t = history(j);
            lemma_prefix(l, p, contexts, mem, e, blocks, ns, ends, t);
            assert(t =~= s) by {
                assert forall|c: int| 0 <= c < s.len() implies #[trigger] s[c] == t[c] by {
                    assert(t[c].take(s[c].len() as int) =~= t[c]);
                }
            }
        }
        now
    }
}

/// Every reached prefix can be the first observation of a serviced history.
/// Continue each physical log in its own order, then stutter forever.
pub proof fn lemma_history(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
    s: Seq<Seq<int>>,
) -> (history: spec_fn(nat) -> Seq<Seq<int>>)
    requires
        family(l, p, contexts, mem, e, blocks, ns, ends),
        reached(l, p, contexts, mem, e, s),
    ensures
        history(0) == s,
        serviced(l, p, contexts, mem, e, history),
{
    hide(realization::execute);
    hide(services);
    hide(enabled);
    hide(barrier::warpgroup::ready);
    hide(grouped::finished);
    let completes = |c: int, u: Seq<int>|
        {
            &&& u.len() == blocks[c].done.len()
            &&& u.take(s[c].len() as int) == s[c]
            &&& run(l, p, contexts, mem, e, c, u) == Some(blocks[c].end)
        };
    let t = Seq::new(s.len(), |c: int| choose|u: Seq<int>| #[trigger] completes(c, u));
    assert forall|c: int| 0 <= c < s.len() implies completes(c, #[trigger] t[c]) by {
        let r = blocks[c];
        let b = launch(l, p, members(l, contexts, c), mem);
        let z = run(l, p, contexts, mem, e, c, s[c])->Some_0;
        let u = outcome::lemma_prefix(
            l,
            (e.placements)(c),
            b,
            (e.requests)(c),
            r.done,
            r.end,
            s[c],
            z,
        );
        assert(completes(c, u));
        assert(exists|v: Seq<int>| #[trigger] completes(c, v));
    }
    lemma_prefix(l, p, contexts, mem, e, blocks, ns, ends, s);
    lemma_prefix(l, p, contexts, mem, e, blocks, ns, ends, t);
    assert(same_image(l, p, contexts, mem, e, blocks, t));
    assert(extends(s, t));
    assert(extends(t, t)) by {
        assert forall|c: int| 0 <= c < t.len() implies (#[trigger] t[c]).take(t[c].len() as int)
            == t[c] by {
            assert(t[c].take(t[c].len() as int) =~= t[c]);
        }
    }
    let h = |i: nat|
        if i == 0 {
            s
        } else {
            t
        };
    assert forall|i: nat| enabled(l, p, contexts, mem, e, #[trigger] h(i)) implies exists|
        j: nat,
        c: int,
    |
        i < j && 0 <= c < h(i).len() && (#[trigger] h(j)[c]).len() > h(i)[c].len() by {
        assert(i == 0);
        lemma_count(s, t);
        let c = choose|c: int| 0 <= c < s.len() && (#[trigger] s[c]).len() != t[c].len();
        assert(h(1)[c].len() > s[c].len());
    }
    h
}

/// In particular, a family admits service starting before any selection.
pub proof fn lemma_start(
    l: &CoreLaunch,
    p: &KernelProgram,
    contexts: Seq<ThreadContext>,
    mem: Map<int, int>,
    e: Environment,
    blocks: Seq<Return>,
    ns: Seq<nat>,
    ends: Seq<WarpState>,
) -> (history: spec_fn(nat) -> Seq<Seq<int>>)
    requires
        family(l, p, contexts, mem, e, blocks, ns, ends),
    ensures
        history(0) == Seq::new(blocks.len(), |_: int| Seq::<int>::empty()),
        serviced(l, p, contexts, mem, e, history),
{
    hide(realization::execute);
    hide(barrier::warpgroup::ready);
    hide(grouped::finished);
    let s = Seq::new(blocks.len(), |_: int| Seq::<int>::empty());
    assert forall|c: int| 0 <= c < s.len() implies run(
        l,
        p,
        contexts,
        mem,
        e,
        c,
        #[trigger] s[c],
    ) is Some by {
        let r = blocks[c];
        let b = launch(l, p, members(l, contexts, c), mem);
        let u = outcome::lemma_prefix(
            l,
            (e.placements)(c),
            b,
            (e.requests)(c),
            r.done,
            r.end,
            r.done,
            r.end,
        );
        assert(u.take(0) =~= s[c]);
        if u.len() == 0 {
            assert(u =~= s[c]);
        }
    }
    lemma_history(l, p, contexts, mem, e, blocks, ns, ends, s)
}

} // verus!
