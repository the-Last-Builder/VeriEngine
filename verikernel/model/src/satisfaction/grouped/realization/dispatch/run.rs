//! Concrete service order with one local prestate per selected member.
//! Retiring consumes one selection. A joint selection contributes to each
//! of its four members, but remains a single scheduler decision.
use super::super::super::barrier::warpgroup;
use super::*;

pub mod rendezvous;
pub mod views;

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

pub proof fn lemma_join(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: Trace,
    s: Seq<int>,
    t: Seq<int>,
)
    ensures
        steps(l, p, b, q, r, s + t) == match steps(l, p, b, q, r, s) {
            None => None,
            Some(y) => steps(l, p, b, q, y, t),
        },
    decreases t.len(),
{
    hide(apply);
    hide(record);
    if t.len() == 0 {
        assert(s + t =~= s);
    } else {
        assert((s + t).drop_last() =~= s + t.drop_last());
        assert((s + t).last() == t.last());
        lemma_join(l, p, b, q, r, s, t.drop_last());
    }
}

pub proof fn lemma_first(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: Trace,
    g: int,
    t: Seq<int>,
)
    ensures
        steps(l, p, b, q, r, seq![g] + t) == match apply(l, p, b, q, r.live, g) {
            None => None,
            Some(y) => steps(l, p, b, q, record(b, r, g, y), t),
        },
{
    hide(apply);
    hide(record);
    lemma_join(l, p, b, q, r, seq![g], t);
    assert(seq![g].drop_last() =~= Seq::<int>::empty());
    reveal_with_fuel(steps, 2);
}

pub proof fn lemma_prefix(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: Trace,
    s: Seq<int>,
    u: Trace,
    j: int,
) -> (x: Trace)
    requires
        steps(l, p, b, q, r, s) == Some(u),
        0 <= j < s.len(),
    ensures
        steps(l, p, b, q, r, s.take(j)) == Some(x),
        apply(l, p, b, q, x.live, s[j]) is Some,
        steps(l, p, b, q, r, s.take(j + 1)) == Some(
            record(b, x, s[j], apply(l, p, b, q, x.live, s[j])->Some_0),
        ),
{
    hide(apply);
    hide(record);
    let t = s.take(j + 1);
    assert(s =~= t + s.skip(j + 1));
    lemma_join(l, p, b, q, r, t, s.skip(j + 1));
    assert(t.drop_last() =~= s.take(j));
    assert(t.last() == s[j]);
    steps(l, p, b, q, r, s.take(j))->Some_0
}

pub proof fn lemma_reached(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    r: Trace,
    s: Seq<int>,
    u: Trace,
)
    requires
        coherent(r.live),
        r.paths.len() == r.live.xs.len(),
        steps(l, p, b, q, r, s) == Some(u),
    ensures
        coherent(u.live),
        u.live.xs.len() == r.live.xs.len() && u.paths.len() == u.live.xs.len(),
    decreases s.len(),
{
    hide(apply);
    hide(coherent);
    hide(member);
    hide(warpgroup::ready);
    if s.len() > 0 {
        let x = steps(l, p, b, q, r, s.drop_last())->Some_0;
        lemma_reached(l, p, b, q, r, s.drop_last(), x);
        lemma_frame(l, p, b, q, x.live, s.last(), u.live);
    }
}

/// Decompose any member's actual prestate list at the boundary of two
/// successive, disjoint selections. No agreement of unrelated warps is needed.
pub proof fn lemma_swap_log(b: Cta, r: Trace, h: int, y: Live, g: int, t: Live, u: Live)
    requires
        warpgroup::ready(b, r.live.xs, h),
        warpgroup::ready(b, r.live.xs, g),
        h != g,
        y.xs.len() == r.live.xs.len() && t.xs.len() == r.live.xs.len(),
        forall|j: int| 0 <= j < r.live.xs.len() ==> #[trigger] member(b, r.live, h, y, j),
        forall|j: int| 0 <= j < r.live.xs.len() ==> #[trigger] member(b, r.live, g, t, j),
    ensures
        record(b, record(b, r, h, y), g, u) == record(b, record(b, r, g, t), h, u),
{
    hide(fixed);
    hide(released);
    hide(warpgroup::together);
    hide(grouped::terminal);
    let z = r.live;
    warpgroup::selection::lemma_independent(b, z.xs, h, g);
    assert(member(b, z, h, y, g) && member(b, z, g, t, h));
    let a = record(b, record(b, r, h, y), g, u);
    let d = record(b, record(b, r, g, t), h, u);
    assert forall|j: int| 0 <= j < a.paths.len() implies (#[trigger] a.paths[j]) == d.paths[j] by {
        assert(member(b, z, h, y, j) && member(b, z, g, t, j));
    }
    assert(a.paths =~= d.paths);
}

} // verus!
