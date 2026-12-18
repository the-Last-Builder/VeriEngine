//! Match ordered collective occurrences, not program counters. Equal suffixes
//! include duplicates and the number of preceding full-CTA releases. Only the
//! four participating warps need to agree, not unrelated work between sites.
use super::*;

verus! {

pub type Paths = Seq<Seq<Local>>;

pub open spec fn remaining(b: Cta, g: int, path: Seq<Local>, i: int) -> Seq<Site>
    decreases path.len() - i,
{
    if i < 0 || i + 1 >= path.len() {
        Seq::empty()
    } else {
        let tail = remaining(b, g, path, i + 1);
        if together(b, g, path[i]) {
            seq![site(path[i])] + tail
        } else {
            tail
        }
    }
}

pub open spec fn pending(b: Cta, paths: Paths, xs: Seq<Local>, g: int) -> Seq<Site> {
    remaining(b, g, paths[g], xs[g].group.round as int)
}

pub open spec fn aligned(b: Cta, paths: Paths, xs: Seq<Local>) -> bool {
    forall|g: int|
        0 <= g < xs.len() && (#[trigger] pending(b, paths, xs, g)).len() > 0 ==> {
            let a = leader(g);
            &&& a + 4 <= xs.len()
            &&& forall|h: int|
                a <= h < a + 4 ==> #[trigger] pending(b, paths, xs, h) == pending(b, paths, xs, g)
        }
}

pub open spec fn paired(b: Cta, paths: Paths) -> bool {
    balanced(b, paths) && aligned(b, paths, run(b, Seq::empty()))
}

/// The first future joint fetch is no earlier than the currently reached
/// CTA generation. In particular a retired warp has no pending fetch.
proof fn lemma_front(b: Cta, g: int, path: Seq<Local>, i: int)
    requires
        executable(b, g, path),
        0 <= i < path.len(),
    ensures
        ({
            let r = remaining(b, g, path, i);
            &&& r.len() > 0 ==> i + 1 < path.len() && path[i].visits.len() <= r[0].0
            &&& together(b, g, path[i]) ==> r.len() > 0 && r[0] == site(path[i])
        }),
    decreases path.len() - i,
{
    hide(terminal);
    hide(attempt);
    hide(at_barrier);
    hide(at_work);
    let r = remaining(b, g, path, i);
    if i + 1 == path.len() {
        assert(path[i] == path.last());
        lemma_ret(b, g, path[i]);
    } else if !together(b, g, path[i]) {
        assert(step(b, g, path[i]) == path[i + 1]);
        assert(path[i].visits.len() <= path[i + 1].visits.len());
        lemma_front(b, g, path, i + 1);
    } else {
        assert(r[0] == site(path[i]));
    }
}

/// A lagging peer at an earlier local instruction cannot be waiting for
/// a later CTA release. Transfer exactly the already witnessed releases.
proof fn lemma_peer(b: Cta, paths: Paths, xs: Seq<Local>, g: int, h: int)
    requires
        balanced(b, paths),
        eligible(b, xs, g),
        0 <= h < b.warps,
        tracks(paths[h], xs[h]),
        pending(b, paths, xs, h).len() > 0,
        pending(b, paths, xs, h)[0] == site(xs[g]),
    ensures
        eligible(b, xs, h),
        together(b, h, xs[h]) ==> site(xs[h]) == site(xs[g]),
{
    hide(step);
    hide(fixed);
    hide(together);
    let i = xs[h].group.round as int;
    lemma_front(b, h, paths[h], i);
    assert(xs[h].group.status is Ready);
    assert(xs[h] == paths[h][i]);
    assert forall|k: int| 0 <= k < xs[h].visits.len() implies #[trigger] released(
        b,
        xs,
        k,
        xs[h].visits[k],
    ) by {
        assert(released(b, xs, k, xs[g].visits[k]));
        assert(xs[h].visits[k] == xs[g].visits[k]);
    }
}

pub proof fn lemma_enabled(b: Cta, paths: Paths, xs: Seq<Local>, g: int)
    requires
        balanced(b, paths),
        aligned(b, paths, xs),
        eligible(b, xs, g),
        forall|h: int| 0 <= h < b.warps ==> tracks(paths[h], #[trigger] xs[h]),
    ensures
        exists|h: int| ready(b, xs, h),
{
    hide(together);
    hide(step);
    hide(fixed);
    hide(released);
    if !together(b, g, xs[g]) {
        assert(ready(b, xs, g));
        return;
    }
    let i = xs[g].group.round as int;
    assert(xs[g] == paths[g][i]);
    lemma_front(b, g, paths[g], i);
    let a = leader(g);
    assert(0 <= a <= g < a + 4 && leader(a) == a);
    assert(pending(b, paths, xs, g).len() > 0);
    assert forall|h: int| a <= h < a + 4 implies {
        let x = #[trigger] xs[h];
        &&& eligible(b, xs, h)
        &&& together(b, h, x) ==> site(x) == site(xs[g])
    } by {
        assert(pending(b, paths, xs, h) == pending(b, paths, xs, g));
        lemma_peer(b, paths, xs, g, h);
    }
    if exists|h: int| a <= h < a + 4 && !together(b, h, #[trigger] xs[h]) {
        let h = choose|h: int| a <= h < a + 4 && !together(b, h, #[trigger] xs[h]);
        assert(ready(b, xs, h));
    } else {
        assert(site(xs[a]) == site(xs[g]));
        assert(ready(b, xs, a));
    }
}

/// A real work edge consumes exactly the head of its peer's suffix when
/// collective, and otherwise leaves the entire suffix intact, including Ret.
proof fn lemma_consume(b: Cta, g: int, path: Seq<Local>, x: Local)
    requires
        executable(b, g, path),
        tracks(path, x),
        x.group.status is Ready,
    ensures
        ({
            let i = x.group.round as int;
            let j = step(b, g, x).group.round as int;
            let r = remaining(b, g, path, i);
            &&& if together(b, g, x) {
                r.len() > 0 && remaining(b, g, path, j) == r.skip(1)
            } else {
                remaining(b, g, path, j) == r
            }
        }),
{
    hide(step);
    hide(at_work);
    let i = x.group.round as int;
    assert(x == path[i]);
    if i + 1 == path.len() {
        assert(x == path.last());
        lemma_ret(b, g, x);
    } else {
        assert(step(b, g, x) == path[i + 1]);
        assert(path[i + 1].group.round == i + 1);
        if together(b, g, x) {
            assert(remaining(b, g, path, i).skip(1) =~= remaining(b, g, path, i + 1));
        }
    }
}

spec fn advances_site(before: Seq<Site>, after: Seq<Site>, consume: bool) -> bool {
    if consume {
        before.len() > 0 && after == before.skip(1)
    } else {
        after == before
    }
}

// This is a property of four equal sequences, independent of work paths,
// termination and the number of services already paid for.
proof fn lemma_suffixes(b: Cta, paths: Paths, xs: Seq<Local>, ys: Seq<Local>, g: int, n: nat)
    requires
        aligned(b, paths, xs),
        ys.len() == xs.len(),
        forall|h: int|
            0 <= h < ys.len() ==> advances_site(
                pending(b, paths, xs, h),
                #[trigger] pending(b, paths, ys, h),
                n == 4 && leader(h) == g,
            ),
    ensures
        aligned(b, paths, ys),
{
    hide(pending);
    assert forall|i: int|
        0 <= i < ys.len() && (#[trigger] pending(b, paths, ys, i)).len() > 0 implies {
        let a = leader(i);
        &&& a + 4 <= ys.len()
        &&& forall|h: int|
            a <= h < a + 4 ==> #[trigger] pending(b, paths, ys, h) == pending(b, paths, ys, i)
    } by {
        let a = leader(i);
        assert(pending(b, paths, xs, i).len() > 0);
        assert forall|h: int| a <= h < a + 4 implies #[trigger] pending(b, paths, ys, h) == pending(
            b,
            paths,
            ys,
            i,
        ) by {
            assert(leader(h) == a);
            assert(pending(b, paths, xs, h) == pending(b, paths, xs, i));
        }
    }
}

pub proof fn lemma_preserved(b: Cta, paths: Paths, s: Seq<int>, g: int)
    requires
        balanced(b, paths),
        admissible(b, s),
        aligned(b, paths, run(b, s)),
        ready(b, run(b, s), g),
    ensures
        ({
            let t = append(s, g, width(b, run(b, s), g));
            &&& admissible(b, t)
            &&& s.len() < t.len() <= s.len() + 4
            &&& aligned(b, paths, run(b, t))
        }),
{
    hide(step);
    hide(run);
    hide(fixed);
    hide(released);
    hide(together);
    hide(remaining);
    hide(executable);
    hide(tracks);
    hide(aligned);
    hide(admissible);
    hide(finished);
    hide(groups);
    let xs = run(b, s);
    let n = width(b, xs, g);
    let ys = run(b, append(s, g, n));
    service::lemma_services(b, paths, s);
    lemma_bundle(b, s, g, n);
    assert forall|h: int| 0 <= h < ys.len() implies advances_site(
        pending(b, paths, xs, h),
        #[trigger] pending(b, paths, ys, h),
        n == 4 && leader(h) == g,
    ) by {
        if g <= h < g + n {
            assert(eligible(b, xs, h));
            assert(together(b, h, xs[h]) == (n == 4));
            lemma_consume(b, h, paths[h], xs[h]);
            assert(ys[h] == step(b, h, xs[h]));
            if n == 4 {
                assert(leader(h) == g);
            }
        } else {
            assert(ys[h] == xs[h]);
        }
    }
    lemma_suffixes(b, paths, xs, ys, g, n);
}

} // verus!
