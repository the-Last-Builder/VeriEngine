//! A completed service sequence is a witness, not a scheduling assumption.
//! Move any currently ready pick to its front. Repeating this construction
//! makes every successful prefix extendible to the very same complete trace.
use super::super::relocate;
use super::*;
use warpgroup::selection;

verus! {

/// A pending pick cannot disappear: independent services preserve it, and a
/// terminal state admits none. Its first occurrence can move to the front.
proof fn lemma_promote(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: run::Trace,
    done: Seq<int>,
    end: run::Trace,
    g: int,
) -> (rest: Seq<int>)
    requires
        coherent(r.live),
        run::steps(l, p, b, q, r, done) == Some(end),
        grouped::finished(groups(end.live.xs)),
        warpgroup::ready(b, r.live.xs, g),
    ensures
        rest.len() + 1 == done.len(),
        apply(l, p, b, q, r.live, g) is Some,
        run::steps(l, p, b, q, run::record(b, r, g, apply(l, p, b, q, r.live, g)->Some_0), rest)
            == Some(end),
    decreases done.len(),
{
    hide(apply);
    hide(coherent);
    hide(run::steps);
    hide(member);
    hide(grouped::finished);
    hide(warpgroup::ready);
    hide(relocate::keeps);
    if done.len() == 0 {
        reveal(run::steps);
        selection::lemma_finished(b, end.live.xs);
        Seq::empty()
    } else {
        let h = done[0];
        let tail = done.skip(1);
        assert(done =~= seq![h] + tail);
        run::lemma_first(l, p, b, q, r, h, tail);
        if h == g {
            tail
        } else {
            let y = apply(l, p, b, q, r.live, h)->Some_0;
            let a = run::record(b, r, h, y);
            lemma_frame(l, p, b, q, r.live, h, y);
            swap::lemma_pending(l, p, b, q, r.live, h, y, g);
            let suffix = lemma_promote(l, p, b, q, a, tail, end, g);
            let u = apply(l, p, b, q, y, g)->Some_0;
            let t = swap::lemma_swap(l, p, b, q, r, h, y, g, u);
            run::lemma_first(l, p, b, q, run::record(b, r, g, t), h, suffix);
            seq![h] + suffix
        }
    }
}

/// Remove the actual prefix one decision at a time, not one warp-round at
/// a time. The remaining cost includes both retirement and joint service.
proof fn lemma_remaining(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: run::Trace,
    done: Seq<int>,
    end: run::Trace,
    s: Seq<int>,
    x: run::Trace,
) -> (t: Seq<int>)
    requires
        coherent(r.live),
        r.paths.len() == r.live.xs.len(),
        run::steps(l, p, b, q, r, done) == Some(end),
        grouped::finished(groups(end.live.xs)),
        run::steps(l, p, b, q, r, s) == Some(x),
    ensures
        s.len() + t.len() == done.len(),
        run::steps(l, p, b, q, x, t) == Some(end),
    decreases s.len(),
{
    hide(coherent);
    hide(apply);
    hide(member);
    hide(warpgroup::ready);
    hide(grouped::finished);
    if s.len() == 0 {
        done
    } else {
        let a = run::steps(l, p, b, q, r, s.drop_last())->Some_0;
        let tail = lemma_remaining(l, p, b, q, r, done, end, s.drop_last(), a);
        run::lemma_reached(l, p, b, q, r, s.drop_last(), a);
        lemma_frame(l, p, b, q, a.live, s.last(), x.live);
        lemma_promote(l, p, b, q, a, tail, end, s.last())
    }
}

/// Exact aggregate service cost, no failed enabled choice, no deadlock and
/// equality of the full trace at every return. No particular warp is promised
/// fairness. Stuttering is independent of the choice among available picks.
pub proof fn lemma_prefix(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: run::Trace,
    done: Seq<int>,
    end: run::Trace,
    s: Seq<int>,
    x: run::Trace,
) -> (extended: Seq<int>)
    requires
        coherent(r.live),
        r.paths.len() == r.live.xs.len(),
        run::steps(l, p, b, q, r, done) == Some(end),
        grouped::finished(groups(end.live.xs)),
        run::steps(l, p, b, q, r, s) == Some(x),
    ensures
        s.len() <= done.len(),
        grouped::finished(groups(x.live.xs)) <==> s.len() == done.len(),
        x == end <==> grouped::finished(groups(x.live.xs)),
        x.live == end.live <==> x == end,
        s.len() < done.len() ==> exists|g: int| warpgroup::ready(b, x.live.xs, g),
        forall|g: int| #[trigger]
            warpgroup::ready(b, x.live.xs, g) <==> run::steps(l, p, b, q, r, s.push(g)) is Some,
        extended.len() == done.len() && extended.take(s.len() as int) == s,
        run::steps(l, p, b, q, r, extended) == Some(end),
        forall|j: int|
            0 <= j < extended.len() ==> {
                run::steps(l, p, b, q, r, #[trigger] extended.take(j)) matches Some(v)
                    && warpgroup::ready(b, v.live.xs, extended[j])
            },
{
    hide(coherent);
    hide(member);
    hide(apply);
    hide(warpgroup::ready);
    hide(grouped::finished);
    let tail = lemma_remaining(l, p, b, q, r, done, end, s, x);
    run::lemma_reached(l, p, b, q, r, s, x);
    if tail.len() == 0 {
        assert(x == end);
    } else {
        let g = tail[0];
        let a = run::lemma_prefix(l, p, b, q, x, tail, end, 0);
        assert(a == x);
        lemma_frame(l, p, b, q, x.live, g, apply(l, p, b, q, x.live, g)->Some_0);
        assert(warpgroup::ready(b, x.live.xs, g));
        if grouped::finished(groups(x.live.xs)) {
            selection::lemma_finished(b, x.live.xs);
        }
    }
    assert forall|g: int| #[trigger]
        warpgroup::ready(b, x.live.xs, g) <==> run::steps(l, p, b, q, r, s.push(g)) is Some by {
        assert(s.push(g).drop_last() =~= s);
        assert(s.push(g).last() == g);
        if warpgroup::ready(b, x.live.xs, g) {
            lemma_promote(l, p, b, q, x, tail, end, g);
        } else if apply(l, p, b, q, x.live, g) is Some {
            lemma_frame(l, p, b, q, x.live, g, apply(l, p, b, q, x.live, g)->Some_0);
        }
    }
    let extended = s + tail;
    assert(extended.take(s.len() as int) =~= s);
    run::lemma_join(l, p, b, q, r, s, tail);
    assert forall|j: int| 0 <= j < extended.len() implies {
        run::steps(l, p, b, q, r, #[trigger] extended.take(j)) matches Some(v) && warpgroup::ready(
            b,
            v.live.xs,
            extended[j],
        )
    } by {
        let v = run::lemma_prefix(l, p, b, q, r, extended, end, j);
        run::lemma_reached(l, p, b, q, r, extended.take(j), v);
        let g = extended[j];
        lemma_frame(l, p, b, q, v.live, g, apply(l, p, b, q, v.live, g)->Some_0);
    }
    extended
}

} // verus!
