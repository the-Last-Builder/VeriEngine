//! Replay an already established step under a different independent prefix.
//! The two prefixes need not have selected the same issues: only the operand
//! warps, strictly older images, and absence of conflicts may be used.
use super::packet::*;
use super::*;
use crate::launch::placement::Placement;
use crate::warp::{
    descriptor::{issue, operands},
    retirement,
};
use warpgroup::*;

verus! {

pub open spec fn keeps(b: Cta, z: Live, t: Live, g: int) -> bool {
    let k = z.xs[g].visits.len();
    let i = (g, z.xs[g].group.round);
    &&& ready(b, z.xs, g) && ready(b, t.xs, g)
    &&& t.views.len() == t.xs.len() && z.views.len() == z.xs.len()
    &&& !z.seen.dom().contains(i) && !t.seen.dom().contains(i)
    &&& forall|h: int|
        #![trigger t.xs[h]]
        #![trigger t.views[h]]
        g <= h < g + width(b, z.xs, g) ==> {
            &&& t.xs[h] == z.xs[h]
            &&& t.views[h] == z.views[h]
        }
    &&& bits(z.seen, k) == bits(t.seen, k)
    &&& ideals(z.seen, k) == ideals(t.seen, k)
}

/// This is a frame projection, not a reply function. The result in `u`
/// must come from the physical response under the same choices `q`.
pub open spec fn project(b: Cta, z: Live, u: Live, t: Live, g: int) -> Live {
    let n = width(b, z.xs, g);
    let i = (g, z.xs[g].group.round);
    Live {
        xs: Seq::new(
            t.xs.len(),
            |h: int|
                if g <= h < g + n {
                    u.xs[h]
                } else {
                    t.xs[h]
                },
        ),
        views: Seq::new(
            t.views.len(),
            |h: int|
                if g <= h < g + n {
                    u.views[h]
                } else {
                    t.views[h]
                },
        ),
        seen: publish(t.seen, i, u.seen.get(i)),
    }
}

proof fn lemma_clear(seen: Map<Issue, Access>, i: Issue, a: Access)
    requires
        !seen.dom().contains(i),
        separated(seen.insert(i, a)),
    ensures
        clear(seen, a.generation, a.reads, a.writes.dom()),
{
    let all = seen.insert(i, a);
    assert forall|j: Issue|
        seen.dom().contains(j) && (#[trigger] seen[j]).generation
            == a.generation implies compatible(a.reads, a.writes.dom(), seen[j]) by {
        assert(all[i] == a && all[j] == seen[j]);
    }
}

proof fn lemma_attempt(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    r: Reply,
    t: Live,
)
    requires
        keeps(b, z, t, g),
        response(l, p, b, g, z.xs[g], z.views[g], z.seen, q) == Some(r),
        separated(publish(t.seen, (g, z.xs[g].group.round), r.event)),
    ensures
        safe_issue(b, g, t.xs[g], t.seen),
        response(l, p, b, g, t.xs[g], t.views[g], t.seen, q) == Some(r),
{
    hide(work::evaluate);
    hide(placement::matrix::step);
    hide(placement::smem_base_step);
    hide(work::choices::allowed);
    hide(fixed);
    hide(released);
    hide(warpgroup::together);
    hide(clear);
    hide(at_work);
    let x = z.xs[g];
    let i = (g, x.group.round);
    let k = x.visits.len();
    assert(t.xs[g] == x && t.views[g] == z.views[g]);
    work::lemma_effect(
        l,
        p,
        b,
        g,
        x,
        bits(z.seen, k),
        MatrixValues { packed: z.views[g], shared: ideals(z.seen, k) },
        q(i),
        r,
    );
    if r.event is Some {
        lemma_clear(t.seen, i, r.event->Some_0);
    } else {
        reveal(at_work);
        let inst = fetched(b, x);
        assert(footprint_at(inst, x.group.warp) == (Set::empty(), Set::empty()));
        reveal(clear);
        assert(clear(t.seen, k, Set::empty(), Set::empty()));
    }
}

/// Covers ordinary instructions, synchronous transfers, arrivals and the
/// terminal selection. The latter does not consume a fictitious issue.
pub proof fn lemma_single(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    u: Live,
    t: Live,
)
    requires
        keeps(b, z, t, g),
        !handles(b, g, z.xs[g]),
        super::service(l, p, b, q, z, g) == Some(u),
        separated(project(b, z, u, t, g).seen),
    ensures
        super::service(l, p, b, q, t, g) == Some(project(b, z, u, t, g)),
{
    hide(fixed);
    hide(released);
    hide(step);
    hide(at_work);
    hide(safe_issue);
    hide(response);
    hide(words::advance);
    hide(warpgroup::together);
    hide(separated);
    let x = z.xs[g];
    let i = (g, x.group.round);
    assert(width(b, z.xs, g) == 1);
    assert(t.xs[g] == x && t.views[g] == z.views[g]);
    if at_work(b, g, x) {
        let r = response(l, p, b, g, x, z.views[g], z.seen, q)->Some_0;
        assert(u.seen.get(i) == r.event);
        lemma_attempt(l, p, b, q, z, g, r, t);
    } else {
        reveal(safe_issue);
    }
    assert(super::service(l, p, b, q, t, g) is Some);
    let y = super::service(l, p, b, q, t, g)->Some_0;
    let v = project(b, z, u, t, g);
    assert(y.xs =~= v.xs);
    assert(y.views =~= v.views);
}

/// Relocating a control selection also relocates the warp state on which
/// each PC advance is based. A proxy fence is a single-warp action.
proof fn lemma_controls(b: Cta, z: Live, t: Live, g: int)
    requires
        keeps(b, z, t, g),
    ensures
        control(b, t, g) == project(b, z, control(b, z, g), t, g),
{
    hide(fixed);
    hide(released);
    hide(warpgroup::together);
    let a = control(b, t, g);
    let y = project(b, z, control(b, z, g), t, g);
    assert(t.xs[g] == z.xs[g]);
    assert(a.xs =~= y.xs);
    assert(a.views =~= y.views);
}

proof fn lemma_operands(b: Cta, z: Live, t: Live, g: int, q: Requests)
    requires
        keeps(b, z, t, g),
        width(b, z.xs, g) == 4,
    ensures
        packet::image(z, g) == packet::image(t, g),
        banks::request(z, g, fetched(b, z.xs[g]), q) == banks::request(
            t,
            g,
            fetched(b, z.xs[g]),
            q,
        ),
{
    hide(fixed);
    hide(released);
    hide(warpgroup::together);
    hide(banks::row);
    hide(operands::destinations);
    let op = fetched(b, z.xs[g]);
    let a = packet::image(z, g);
    let d = packet::image(t, g);
    assert(t.xs[g] == z.xs[g]);
    assert(a.warps =~= d.warps);
    assert(a.packed =~= d.packed);
    assert(banks::request(z, g, op, q) =~= banks::request(t, g, op, q));
}

pub proof fn lemma_packet(
    l: &CoreLaunch,
    p: Placement,
    b: Cta,
    q: Requests,
    z: Live,
    g: int,
    u: Live,
    t: Live,
)
    requires
        keeps(b, z, t, g),
        packet::service(l, p, b, q, z, g) == Some(u),
        separated(project(b, z, u, t, g).seen),
    ensures
        packet::service(l, p, b, q, t, g) == Some(project(b, z, u, t, g)),
{
    hide(fixed);
    hide(released);
    hide(warpgroup::together);
    hide(retirement::valid_wait);
    hide(control);
    hide(packet::service);
    hide(clear);
    hide(separated);
    hide(operands::writes);
    hide(operands::footprint);
    hide(operands::addressable);
    hide(issue::defined);
    hide(issue::response);
    hide(issue::post);
    hide(packet::image);
    hide(banks::request);
    packet::frame::lemma_selection(l, p, b, q, z, g, u);
    let op = fetched(b, z.xs[g]);
    assert(t.xs[g] == z.xs[g]);
    assert(bound(l, p, b, t, g));
    if retirement::issue(op) {
        let r = packet::lemma_extract(l, p, b, q, z, g, u);
        let x = packet::image(z, g);
        let a = access(l, p, z, g, op);
        let i = (g, z.xs[g].group.round);
        let y = issue::post(l, p, x, op, r);
        lemma_operands(b, z, t, g, q);
        assert(a == access(l, p, t, g, op));
        assert(project(b, z, u, t, g).seen == t.seen.insert(i, a));
        lemma_clear(t.seen, i, a);
        assert(a.writes.dom() =~= Set::<int>::empty());
        packet::lemma_issue(l, p, b, q, t, g, y);
        issue::lemma_frame(l, p, x, op, r, 0);
        let d = advance(t, g, y.warps, Some(a));
        let v = project(b, z, u, t, g);
        assert(y.warps.len() == 4);
        assert(d.xs =~= v.xs);
        assert(d.views =~= v.views);
    } else {
        packet::lemma_control(l, p, b, q, t, g);
        lemma_controls(b, z, t, g);
    }
}

} // verus!
