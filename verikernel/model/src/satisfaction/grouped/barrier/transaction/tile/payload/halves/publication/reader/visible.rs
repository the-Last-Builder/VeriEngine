//! The next epoch's image before any particular consumer is selected.
//! Coherence identifies the writer; validity also needs the shape of every
//! other write, including unrelated stores in the dispatch suffix.
use super::*;
use crate::satisfaction::grouped::{
    realization::{self, origin, packet},
    work,
};
use crate::warp::retirement;

verus! {

spec fn valid_writes(events: Map<Issue, Access>) -> bool {
    forall|i: Issue, b: int|
        events.dom().contains(i) && #[trigger] events[i].writes.dom().contains(b) ==> 0 <= b && b
            % 2 == 0 && b + 2 <= 4294967296
}

proof fn lemma_add(events: Map<Issue, Access>, i: Issue, e: Access)
    requires
        valid_writes(events),
        forall|b: int| #[trigger]
            e.writes.dom().contains(b) ==> 0 <= b && b % 2 == 0 && b + 2 <= 4294967296,
    ensures
        valid_writes(events.insert(i, e)),
{
    let next = events.insert(i, e);
    assert forall|j: Issue, b: int|
        next.dom().contains(j) && #[trigger] next[j].writes.dom().contains(b) implies 0 <= b && b
        % 2 == 0 && b + 2 <= 4294967296 by {
        if j != i {
            assert(events[j].writes.dom().contains(b));
        }
    }
}

proof fn lemma_initial(g: Projection, a: Fetch, q: Request, c: Cut)
    requires
        c.ready(g, a, q),
    ensures
        ({
            let z = c.publish(g, a, q)->Some_0;
            let e = record(q, after(q, c.now()), epoch(a));
            &&& c.publish(g, a, q) == Some(z) && dispatch::coherent(z) && valid_writes(z.seen)
            &&& z.seen.get(key(a)) == Some(e)
            &&& e.generation == epoch(a) && e.writes.dom() == keys(q)
        }),
{
    hide(Cut::ready);
    hide(Cut::now);
    hide(Cut::observed);
    hide(Cut::delivered);
    hide(generation::complete);
    hide(Fetch::request);
    hide(dispatch::coherent);
    hide(shared_log::clear);
    hide(init_log::reserved);
    hide(Request::bytes);
    hide(keys);
    hide(after);
    hide(record);
    hide(key);
    hide(epoch);
    lemma_delivery(g, a, q, c);
    footprint::lemma_bytes(q);
    lemma_key(q, q.shared);
    published_cell(g, a, c, q, q.shared);
    let post = after(q, c.now());
    let e = record(q, post, epoch(a));
    lemma_footprint(q, post, epoch(a));
    assert forall|b: int| #[trigger] e.writes.dom().contains(b) implies 0 <= b && b % 2 == 0 && b
        + 2 <= 4294967296 by {
        lemma_key(q, b);
    }
    lemma_add(c.live.seen, key(a), e);
}

// Packet issues only read shared memory. For ordinary work the bounds come
// from the actual matrix transfer, not from the instruction's requested row.
proof fn lemma_step(g: Projection, a: Fetch, z: Live, warp: int, y: Live)
    requires
        valid_writes(z.seen),
        dispatch::apply(&g.launch, g.placement, a.publication.cta, a.publication.choices, z, warp)
            == Some(y),
    ensures
        valid_writes(y.seen),
{
    hide(valid_writes);
    hide(packet::service);
    hide(packet::handles);
    hide(barrier::eligible);
    hide(barrier::at_work);
    hide(barrier::step);
    hide(realization::safe_issue);
    hide(work::evaluate);
    hide(work::choices::allowed);
    hide(crate::launch::placement::matrix::step);
    hide(crate::launch::placement::admissible);
    hide(shared_log::footprint_at);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    let b = a.publication.cta;
    let q = a.publication.choices;
    let x = z.xs[warp];
    let i = (warp, x.group.round);
    if packet::handles(b, warp, x) {
        packet::frame::lemma_event(&g.launch, g.placement, b, q, z, warp, y);
        let op = packet::fetched(b, x);
        if retirement::issue(op) {
            let e = packet::access(&g.launch, g.placement, z, warp, op);
            lemma_add(z.seen, i, e);
        }
    } else if barrier::at_work(b, warp, x) {
        let r = realization::response(
            &g.launch,
            g.placement,
            b,
            warp,
            x,
            z.views[warp],
            z.seen,
            q,
        )->Some_0;
        work::lemma_effect(
            &g.launch,
            g.placement,
            b,
            warp,
            x,
            shared_log::bits(z.seen, x.visits.len()),
            origin::values(z, warp),
            q(i),
            r,
        );
        if let Some(e) = r.event {
            lemma_add(z.seen, i, e);
        }
    }
}

proof fn lemma_suffix(g: Projection, a: Fetch, z: Live, s: Seq<int>, t: run::Trace)
    requires
        valid_writes(z.seen),
        run::steps(
            &g.launch,
            g.placement,
            a.publication.cta,
            a.publication.choices,
            run::empty(z),
            s,
        ) == Some(t),
    ensures
        valid_writes(t.live.seen),
    decreases s.len(),
{
    hide(valid_writes);
    hide(dispatch::apply);
    if s.len() > 0 {
        let p = a.publication;
        let u = run::steps(
            &g.launch,
            g.placement,
            p.cta,
            p.choices,
            run::empty(z),
            s.drop_last(),
        )->Some_0;
        lemma_suffix(g, a, z, s.drop_last(), u);
        lemma_step(g, a, u.live, s.last(), t.live);
    }
}

proof fn lemma_valid(events: Map<Issue, Access>, k: nat)
    requires
        shared_log::separated(events),
        valid_writes(events),
    ensures
        matrix::valid_shared(shared_log::bits(events, k)),
{
    hide(shared_log::separated);
    hide(shared_log::source);
    assert forall|b: int| #[trigger] shared_log::bits(events, k).dom().contains(b) implies 0 <= b
        && b % 2 == 0 && b + 2 <= 4294967296 by {
        shared_log::lemma_source(events, k, b);
        let i = shared_log::source(events, k, b)->Some_0;
        assert(events[i].writes.dom().contains(b));
    }
}

/// Project the image at k+1 even if no warp has arrived there yet. A reader
/// must separately establish its epoch, row coverage and conflict freedom.
pub proof fn lemma_image(g: Projection, a: Fetch, q: Request, c: Cut, s: Seq<int>, t: run::Trace)
    requires
        c.ready(g, a, q),
        run::steps(
            &g.launch,
            g.placement,
            a.publication.cta,
            a.publication.choices,
            run::empty(c.publish(g, a, q)->Some_0),
            s,
        ) == Some(t),
    ensures
        c.publish(g, a, q) is Some,
        dispatch::coherent(t.live) && shared_log::separated(t.live.seen),
        ({
            let events = t.live.seen;
            let k = epoch(a);
            let i = key(a);
            let e = record(q, after(q, c.now()), k);
            let bits = shared_log::bits(events, k + 1);
            let exact = shared_log::ideals(events, k + 1);
            &&& events.get(i) == Some(e) && e.generation == k && e.writes.dom() == keys(q)
            &&& matrix::valid_shared(bits)
            &&& keys(q).subset_of(bits.dom()) && keys(q).subset_of(exact.dom())
            &&& forall|b: int| #[trigger]
                keys(q).contains(b) ==> {
                    &&& shared_log::source(events, k, b) != Some(i)
                    &&& shared_log::source(events, k + 1, b) == Some(i)
                    &&& shared_log::latest(events, k + 1, b, i)
                    &&& bits.get(b) == Some(e.writes[b].0) && exact.get(b) == Some(e.writes[b].1)
                }
        }),
{
    hide(Cut::ready);
    hide(Cut::publish);
    hide(Cut::now);
    hide(run::steps);
    hide(run::empty);
    hide(keys);
    hide(key);
    hide(epoch);
    hide(record);
    hide(after);
    hide(matrix::valid_shared);
    hide(shared_log::separated);
    hide(shared_log::source);
    hide(shared_log::latest);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    let z = c.publish(g, a, q)->Some_0;
    let events = t.live.seen;
    let i = key(a);
    let k = epoch(a);
    let bits = shared_log::bits(events, k + 1);
    let exact = shared_log::ideals(events, k + 1);
    lemma_initial(g, a, q, c);
    lemma_kept(g, a, z, s, t, i);
    lemma_suffix(g, a, z, s, t);
    lemma_valid(events, k + 1);
    assert forall|b: int| #[trigger] keys(q).contains(b) implies {
        &&& shared_log::source(events, k, b) != Some(i)
        &&& shared_log::source(events, k + 1, b) == Some(i)
        &&& shared_log::latest(events, k + 1, b, i)
        &&& bits.get(b) == Some(events[i].writes[b].0) && exact.get(b) == Some(
            events[i].writes[b].1,
        )
    } by {
        assert(events[i].writes.dom().contains(b));
        lemma_latest(events, i, k, b);
    }
}

} // verus!
