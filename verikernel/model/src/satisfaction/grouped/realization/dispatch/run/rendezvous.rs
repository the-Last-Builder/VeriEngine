//! One full CTA barrier generation, in any arrival order. The dispatch log
//! records arrivals, not additional steps for warps waiting at the barrier.
use super::*;
use crate::operational;
use crate::warp::rounds;

verus! {

pub open spec fn permutation(warps: nat, order: Seq<int>) -> bool {
    &&& order.len() == warps && order.no_duplicates()
    &&& forall|i: int| 0 <= i < order.len() ==> 0 <= #[trigger] order[i] < warps
    &&& forall|g: int| 0 <= g < warps ==> #[trigger] order.contains(g)
}

pub proof fn lemma_ascending(warps: nat)
    ensures
        permutation(warps, Seq::new(warps, |g: int| g)),
{
    let order = Seq::new(warps, |g: int| g);
    assert forall|g: int| 0 <= g < warps implies #[trigger] order.contains(g) by {
        assert(order[g] == g);
    }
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

proof fn lemma_next(order: Seq<int>, n: int)
    requires
        order.no_duplicates(),
        0 <= n < order.len(),
    ensures
        !order.take(n).contains(order[n]),
        forall|g: int| #[trigger]
            order.take(n + 1).contains(g) == (order.take(n).contains(g) || g == order[n]),
{
    let s = order.take(n);
    if s.contains(order[n]) {
        let i = choose|i: int| 0 <= i < s.len() && s[i] == order[n];
        assert(order[i] == order[n]);
    }
    let t = order.take(n + 1);
    assert forall|g: int| #[trigger] t.contains(g) == (s.contains(g) || g == order[n]) by {
        if t.contains(g) {
            let i = choose|i: int| 0 <= i < t.len() && t[i] == g;
            if i < n {
                assert(s[i] == g);
            }
        } else if s.contains(g) {
            let i = choose|i: int| 0 <= i < s.len() && s[i] == g;
            assert(t[i] == g);
        } else {
            assert(t[n] == order[n]);
        }
    }
}

/// A fetched barrier takes the ordinary dispatch branch. Neither the
/// placement nor the request oracle supplies a response for this step.
proof fn lemma_dispatch(l: &CoreLaunch, p: Placement, b: Cta, q: Requests, z: Live, g: int) -> (y:
    Live)
    requires
        coherent(z),
        eligible(b, z.xs, g),
        z.views[g].len() == 32,
        at_barrier(b.lines, grouped::members(b.contexts, g), z.xs[g].group.warp),
    ensures
        apply(l, p, b, q, z, g) == Some(y),
        warpgroup::width(b, z.xs, g) == 1,
        y.xs == z.xs.update(g, step(b, g, z.xs[g])),
        y.views == z.views && y.seen == z.seen,
        coherent(y),
{
    hide(step);
    hide(fixed);
    hide(released);
    hide(separated);
    hide(packet::service);
    hide(at_work);
    hide(response);
    hide(footprint_at);
    hide(clear);
    hide(bits);
    hide(ideals);
    hide(member);
    hide(grouped::advances);
    hide(grouped::terminal);
    let x = z.xs[g];
    grouped::barrier::lemma_arrival(b, g, x);
    let w = x.group.warp;
    let v = z.views[g];
    let u = words::advance(b.lines, w, v);
    assert forall|i: int| 0 <= i < 32 implies #[trigger] u[i] == v[i] by {
        assert(w.threads[i].pc == w.threads[0].pc);
    }
    assert(u =~= v);
    assert(z.views.update(g, u) =~= z.views);
    let y = Live { xs: z.xs.update(g, step(b, g, x)), ..z };
    assert(apply(l, p, b, q, z, g) == Some(y));
    lemma_frame(l, p, b, q, z, g, y);
    y
}

/// Old visits still agree. At the new index the next unserved ordinal
/// witnesses non-release until the very last arrival, even for a reused PC.
proof fn lemma_eligibility(
    b: Cta,
    z: Live,
    k: nat,
    pc: nat,
    order: Seq<int>,
    n: int,
    xs: Seq<Local>,
)
    requires
        poised(b, z, k, pc),
        permutation(b.warps, order),
        0 <= n <= order.len(),
        xs.len() == b.warps,
        forall|g: int|
            0 <= g < b.warps ==> #[trigger] xs[g] == if order.take(n).contains(g) {
                step(b, g, z.xs[g])
            } else {
                z.xs[g]
            },
    ensures
        n == order.len() ==> released(b, xs, k as int, pc),
        forall|g: int|
            0 <= g < b.warps ==> #[trigger] eligible(b, xs, g) == (n == order.len() || !order.take(
                n,
            ).contains(g)),
{
    hide(fixed);
    hide(coherent);
    hide(at_barrier);
    hide(at_work);
    hide(grouped::attempt);
    let s = order.take(n);
    assert forall|g: int| 0 <= g < b.warps implies {
        let x = #[trigger] xs[g];
        &&& x.group.status is Ready
        &&& x.visits == if s.contains(g) {
            z.xs[g].visits.push(pc)
        } else {
            z.xs[g].visits
        }
    } by {
        assert(eligible(b, z.xs, g));
    }
    if n == order.len() {
        assert(s =~= order);
        assert(released(b, xs, k as int, pc));
    } else {
        lemma_next(order, n);
        assert(xs[order[n]].visits.len() == k);
    }
    assert forall|g: int| 0 <= g < b.warps implies #[trigger] eligible(b, xs, g) == (n
        == order.len() || !s.contains(g)) by {
        assert(z.xs[g].visits.len() == k);
        if n < order.len() && s.contains(g) {
            grouped::barrier::lemma_waiting(b, xs, g, k as int, order[n]);
        } else {
            assert forall|j: int| 0 <= j < xs[g].visits.len() implies #[trigger] released(
                b,
                xs,
                j,
                xs[g].visits[j],
            ) by {
                if j < k {
                    assert(released(b, z.xs, j, z.xs[g].visits[j]));
                    assert forall|h: int| 0 <= h < xs.len() implies {
                        let v = (#[trigger] xs[h]).visits;
                        &&& j < v.len() && v[j] == xs[g].visits[j]
                    } by {
                        assert(z.xs[h].visits[j] == z.xs[g].visits[j]);
                    }
                }
            }
        }
    }
}

/// Execute exactly the first n selections. Before the last arrival, the
/// eligible warps are precisely the ones not yet in the recorded prefix.
pub proof fn lemma_prefix(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    k: nat,
    pc: nat,
    order: Seq<int>,
    n: int,
) -> (t: Trace)
    requires
        poised(b, z, k, pc),
        permutation(b.warps, order),
        0 <= n <= order.len(),
    ensures
        steps(l, p, b, q, empty(z), order.take(n)) == Some(t),
        coherent(t.live) && t.live.xs.len() == b.warps && t.paths.len() == b.warps,
        t.live.views == z.views && t.live.seen == z.seen,
        n == order.len() ==> released(b, t.live.xs, k as int, pc),
        forall|g: int|
            0 <= g < b.warps ==> {
                let x = #[trigger] t.live.xs[g];
                let served = order.take(n).contains(g);
                &&& x == if served {
                    step(b, g, z.xs[g])
                } else {
                    z.xs[g]
                }
                &&& t.paths[g] == if served {
                    seq![z.xs[g]]
                } else {
                    Seq::empty()
                }
                &&& eligible(b, t.live.xs, g) == (n == order.len() || !served)
            },
    decreases n,
{
    hide(apply);
    hide(coherent);
    hide(fixed);
    hide(step);
    hide(eligible);
    hide(released);
    hide(at_barrier);
    hide(warpgroup::width);
    let s = order.take(n);
    let t = if n == 0 {
        empty(z)
    } else {
        let r = lemma_prefix(l, p, b, q, z, k, pc, order, n - 1);
        let g = order[n - 1];
        lemma_next(order, n - 1);
        assert(r.live.xs[g] == z.xs[g]);
        let y = lemma_dispatch(l, p, b, q, r.live, g);
        assert(s.drop_last() =~= order.take(n - 1));
        assert(s.last() == g);
        let u = record(b, r, g, y);
        assert(steps(l, p, b, q, empty(z), s) == Some(u));
        assert forall|h: int| 0 <= h < b.warps implies {
            let x = #[trigger] u.live.xs[h];
            &&& x == if s.contains(h) {
                step(b, h, z.xs[h])
            } else {
                z.xs[h]
            }
            &&& u.paths[h] == if s.contains(h) {
                seq![z.xs[h]]
            } else {
                Seq::empty()
            }
        } by {
            if h == g {
                assert(r.paths[h].push(r.live.xs[h]) =~= seq![z.xs[h]]);
            } else {
                assert(u.live.xs[h] == r.live.xs[h]);
            }
        }
        u
    };
    lemma_eligibility(b, z, k, pc, order, n, t.live.xs);
    t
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

pub proof fn lemma_rendezvous(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    k: nat,
    pc: nat,
    order: Seq<int>,
) -> (t: Trace)
    requires
        poised(b, z, k, pc),
        permutation(b.warps, order),
    ensures
        steps(l, p, b, q, empty(z), order) == Some(t),
        coherent(t.live) && t.live.xs.len() == b.warps && t.paths.len() == b.warps,
        t.live.views == z.views && t.live.seen == z.seen,
        released(b, t.live.xs, k as int, pc),
        forall|g: int|
            0 <= g < b.warps ==> {
                let x = z.xs[g];
                let y = #[trigger] t.live.xs[g];
                &&& t.paths[g] == seq![x] && y == step(b, g, x)
                &&& eligible(b, t.live.xs, g) && advanced(x, y, k, pc)
            },
{
    hide(steps);
    hide(step);
    hide(at_work);
    hide(grouped::terminal);
    hide(grouped::advances);
    hide(fixed);
    hide(coherent);
    hide(released);
    let t = lemma_prefix(l, p, b, q, z, k, pc, order, order.len() as int);
    assert(order.take(order.len() as int) =~= order);
    assert forall|g: int| 0 <= g < b.warps implies advanced(
        z.xs[g],
        #[trigger] t.live.xs[g],
        k,
        pc,
    ) by {
        let x = z.xs[g];
        assert(order.contains(g));
        assert(t.live.xs[g] == step(b, g, x));
        grouped::barrier::lemma_arrival(b, g, x);
        let post = step(b, g, x).group.warp;
        assert forall|i: int| 0 <= i < 32 implies {
            let a = x.group.warp.threads[i];
            let d = #[trigger] post.threads[i];
            &&& a.pc == pc && d.pc == pc + 1
            &&& d == operational::spec_with_pc(a, pc + 1)
            &&& operational::spec_state_well_formed(d)
        } by {
            assert(post.threads[i] == operational::spec_with_pc(
                x.group.warp.threads[i],
                x.group.warp.threads[i].pc + 1,
            ));
        }
    }
    t
}

} // verus!
