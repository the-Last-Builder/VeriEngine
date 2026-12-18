//! One physical selection. Readiness belongs to the scheduler, independent
//! of whether this selection can return a value.
use super::*;
use crate::launch::placement::Placement;
use crate::satisfaction::grouped;
use crate::warp::retirement;

pub mod progress;
pub mod run;
pub mod swap;
pub mod timeline;

verus! {

pub open spec fn apply(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
) -> Option<Live> {
    if packet::handles(b, g, z.xs[g]) {
        packet::service(l, p, b, q, z, g)
    } else {
        service(l, p, b, q, z, g)
    }
}

pub open spec fn coherent(z: Live) -> bool {
    &&& z.views.len() == z.xs.len()
    &&& separated(z.seen)
    &&& forall|i: Issue| #[trigger]
        z.seen.dom().contains(i) ==> 0 <= i.0 < z.xs.len() && i.1 < z.xs[i.0].group.round
}

/// An ordinary response cannot consume a proxy or warpgroup instruction.
pub proof fn lemma_ordinary(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: Live,
)
    requires
        service(l, p, b, q, z, g) == Some(y),
    ensures
        !packet::handles(b, g, z.xs[g]),
        apply(l, p, b, q, z, g) == Some(y),
{
    hide(packet::service);
    hide(eligible);
    hide(safe_issue);
    hide(step);
    hide(words::advance);
    hide(at_work);
    hide(work::evaluate);
    hide(placement::admissible);
    hide(placement::matrix::step);
    hide(placement::smem_base_step);
    hide(crate::hardware::scalar::packed::step);
    hide(crate::warp::product::round);
    hide(bits);
    hide(ideals);
    let x = z.xs[g];
    if packet::handles(b, g, x) {
        reveal(at_work);
        let k = x.visits.len();
        let r = response(l, p, b, g, x, z.views[g], z.seen, q)->Some_0;
        work::lemma_effect(
            l,
            p,
            b,
            g,
            x,
            bits(z.seen, k),
            MatrixValues { packed: z.views[g], shared: ideals(z.seen, k) },
            q((g, x.group.round)),
            r,
        );
    }
}

/// Return consumes no round and changes only the selected status.
pub open spec fn member(b: Cta, z: Live, g: int, y: Live, h: int) -> bool {
    let x = z.xs[h];
    let t = y.xs[h];
    let n = warpgroup::width(b, z.xs, g);
    &&& x.visits.len() <= t.visits.len()
    &&& forall|j: int| 0 <= j < x.visits.len() ==> #[trigger] t.visits[j] == x.visits[j]
    &&& if g <= h < g + n {
        &&& eligible(b, z.xs, h)
        &&& if t.group.status is Retired {
            &&& n == 1 && grouped::terminal(b.lines, grouped::members(b.contexts, h), x.group.warp)
            &&& t.group.round == x.group.round && t.group.warp == x.group.warp
            &&& t.visits == x.visits && y.views[h] == z.views[h] && y.seen == z.seen
        } else {
            t.group.status is Ready && t.group.round == x.group.round + 1
        }
    } else {
        &&& t == x && y.views[h] == z.views[h]
        &&& warpgroup::width(b, y.xs, h) == warpgroup::width(b, z.xs, h)
    }
}

proof fn lemma_update(l: &CoreLaunch, p: Placement, b: Cta, q: Requests, z: Live, g: int, y: Live)
    requires
        coherent(z),
        apply(l, p, b, q, z, g) == Some(y),
    ensures
        warpgroup::ready(b, z.xs, g),
        0 <= g && g + warpgroup::width(b, z.xs, g) <= z.xs.len(),
        y.xs.len() == z.xs.len() && y.views.len() == z.views.len(),
        forall|h: int| 0 <= h < z.xs.len() ==> #[trigger] member(b, z, g, y, h),
{
    hide(packet::service);
    hide(packet::bound);
    hide(packet::fetched);
    hide(response);
    hide(safe_issue);
    hide(words::advance);
    hide(at_work);
    hide(at_barrier);
    hide(grouped::terminal);
    hide(grouped::advances);
    hide(separated);
    hide(fixed);
    hide(released);
    hide(warpgroup::collective);
    if packet::handles(b, g, z.xs[g]) {
        packet::frame::lemma_selection(l, p, b, q, z, g, y);
        packet::frame::lemma_frame(l, p, b, q, z, g, y, g, 0);
        assert forall|h: int| 0 <= h < z.xs.len() implies #[trigger] member(b, z, g, y, h) by {
            packet::frame::lemma_frame(l, p, b, q, z, g, y, h, 0);
            if g <= h < g + warpgroup::width(b, z.xs, g) {
                assert(eligible(b, z.xs, h));
            }
        }
    } else {
        assert(warpgroup::width(b, z.xs, g) == 1);
        assert forall|h: int| 0 <= h < z.xs.len() implies #[trigger] member(b, z, g, y, h) by {
            if h == g && at_barrier(b.lines, grouped::members(b.contexts, g), z.xs[g].group.warp) {
                let v = z.xs[g].visits;
                assert forall|j: int| 0 <= j < v.len() implies #[trigger] y.xs[g].visits[j]
                    == v[j] by {}
            }
        }
    }
}

proof fn lemma_event(l: &CoreLaunch, p: Placement, b: Cta, q: Requests, z: Live, g: int, y: Live)
    requires
        apply(l, p, b, q, z, g) == Some(y),
        !z.seen.dom().contains((g, z.xs[g].group.round)),
    ensures
        ({
            let i = (g, z.xs[g].group.round);
            let k = z.xs[g].visits.len();
            &&& y.seen == publish(z.seen, i, y.seen.get(i))
            &&& y.seen.get(i) matches Some(e) ==> e.generation == k && clear(
                z.seen,
                k,
                e.reads,
                e.writes.dom(),
            )
        }),
{
    hide(packet::service);
    hide(packet::handles);
    hide(eligible);
    hide(step);
    hide(words::advance);
    hide(at_work);
    hide(work::evaluate);
    hide(work::choices::allowed);
    hide(placement::matrix::step);
    hide(placement::admissible);
    hide(footprint_at);
    hide(clear);
    hide(bits);
    hide(ideals);
    hide(separated);
    let x = z.xs[g];
    let k = x.visits.len();
    if packet::handles(b, g, x) {
        packet::frame::lemma_event(l, p, b, q, z, g, y);
        let op = packet::fetched(b, x);
        if retirement::issue(op) {
            let e = packet::access(l, p, z, g, op);
            assert(e.writes.dom() =~= Set::<int>::empty());
        }
    } else if at_work(b, g, x) {
        let r = response(l, p, b, g, x, z.views[g], z.seen, q)->Some_0;
        work::lemma_effect(
            l,
            p,
            b,
            g,
            x,
            bits(z.seen, k),
            MatrixValues { packed: z.views[g], shared: ideals(z.seen, k) },
            q((g, x.group.round)),
            r,
        );
        assert(y.seen.get((g, x.group.round)) == r.event);
    }
}

pub proof fn lemma_frame(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    y: Live,
)
    requires
        coherent(z),
        apply(l, p, b, q, z, g) == Some(y),
    ensures
        warpgroup::ready(b, z.xs, g),
        coherent(y),
        0 <= g && g + warpgroup::width(b, z.xs, g) <= z.xs.len(),
        warpgroup::width(b, z.xs, g) == 1 || warpgroup::width(b, z.xs, g) == 4,
        y.xs.len() == z.xs.len() && y.views.len() == z.views.len(),
        forall|h: int| 0 <= h < z.xs.len() ==> #[trigger] member(b, z, g, y, h),
        ({
            let i = (g, z.xs[g].group.round);
            let k = z.xs[g].visits.len();
            &&& !z.seen.dom().contains(i)
            &&& y.seen == publish(z.seen, i, y.seen.get(i))
            &&& y.seen.get(i) matches Some(e) ==> e.generation == k && clear(
                z.seen,
                k,
                e.reads,
                e.writes.dom(),
            )
            &&& bits(z.seen, k) == bits(y.seen, k) && ideals(z.seen, k) == ideals(y.seen, k)
        }),
{
    hide(apply);
    hide(warpgroup::ready);
    hide(warpgroup::together);
    hide(grouped::terminal);
    hide(eligible);
    hide(separated);
    hide(clear);
    hide(bits);
    hide(ideals);
    lemma_update(l, p, b, q, z, g, y);
    let i = (g, z.xs[g].group.round);
    let k = z.xs[g].visits.len();
    assert(!z.seen.dom().contains(i));
    lemma_event(l, p, b, q, z, g, y);
    if let Some(e) = y.seen.get(i) {
        lemma_add(z.seen, i, e);
        lemma_images(z.seen, y.seen, k);
    }
    assert forall|j: Issue| #[trigger] y.seen.dom().contains(j) implies 0 <= j.0 < y.xs.len() && j.1
        < y.xs[j.0].group.round by {
        if j != i {
            assert(z.seen.dom().contains(j));
        }
        assert(member(b, z, g, y, j.0));
    }
}

} // verus!
