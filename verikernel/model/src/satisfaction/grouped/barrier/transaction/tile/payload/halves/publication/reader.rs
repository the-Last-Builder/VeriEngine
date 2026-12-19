//! A dispatched shared reader in the immediately following CTA epoch.
//! The suffix starts after insertion and before any publishing arrival.
//! It can add unrelated accesses, not replace the deferred producer.
use super::*;
use verimath_model::analysis::Cut as RealCut;

pub mod visible;

verus! {

proof fn lemma_kept(g: Projection, a: Fetch, z: Live, s: Seq<int>, t: run::Trace, i: Issue)
    requires
        dispatch::coherent(z) && z.seen.dom().contains(i),
        run::steps(
            &g.launch,
            g.placement,
            a.publication.cta,
            a.publication.choices,
            run::empty(z),
            s,
        ) == Some(t),
    ensures
        dispatch::coherent(t.live),
        t.live.seen.get(i) == Some(z.seen[i]),
    decreases s.len(),
{
    hide(dispatch::coherent);
    hide(dispatch::apply);
    hide(dispatch::member);
    hide(barrier::warpgroup::ready);
    let b = a.publication.cta;
    let q = a.publication.choices;
    let r = run::empty(z);
    if s.len() > 0 {
        let u = run::steps(&g.launch, g.placement, b, q, r, s.drop_last())->Some_0;
        lemma_kept(g, a, z, s.drop_last(), u, i);
        dispatch::lemma_frame(&g.launch, g.placement, b, q, u.live, s.last(), t.live);
        assert(i != (s.last(), u.live.xs[s.last()].group.round));
    }
}

/// Among all the writes visible at k+1, this one is necessarily latest.
/// In particular no equal-bit write from an older generation may be chosen.
pub(super) proof fn lemma_latest(s: Map<Issue, Access>, i: Issue, k: nat, b: int)
    requires
        shared_log::separated(s),
        s.dom().contains(i) && s[i].generation == k && s[i].writes.dom().contains(b),
        0 <= b < 4294967296,
    ensures
        shared_log::source(s, k, b) != Some(i),
        shared_log::source(s, k + 1, b) == Some(i) && shared_log::latest(s, k + 1, b, i),
        shared_log::bits(s, k + 1).get(b) == Some(s[i].writes[b].0),
        shared_log::ideals(s, k + 1).get(b) == Some(s[i].writes[b].1),
{
    shared_log::lemma_source(s, k, b);
    shared_log::lemma_source(s, k + 1, b);
    if let Some(j) = shared_log::source(s, k + 1, b) {
        assert(j != i ==> s[i].generation < s[j].generation);
    }
}

proof fn lemma_selected(g: Projection, a: Fetch, u: Live, warp: int, next: Live, b: int)
    requires
        dispatch::coherent(u),
        dispatch::apply(&g.launch, g.placement, a.publication.cta, a.publication.choices, u, warp)
            == Some(next),
        0 <= warp < u.xs.len() && u.xs[warp].visits.len() == epoch(a) + 1,
        next.seen.get((warp, u.xs[warp].group.round)) matches Some(r) && r.reads.contains(b),
    ensures
        shared_log::separated(u.seen),
        ({
            let k = epoch(a) as int;
            let r = next.seen[(warp, u.xs[warp].group.round)];
            &&& barrier::released(a.publication.cta, u.xs, k, u.xs[warp].visits[k])
            &&& r.generation == k + 1 && shared_log::clear(
                u.seen,
                r.generation,
                r.reads,
                r.writes.dom(),
            )
        }),
{
    hide(dispatch::apply);
    hide(dispatch::member);
    hide(barrier::warpgroup::together);
    hide(barrier::released);
    hide(barrier::fixed);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    hide(shared_log::separated);
    hide(shared_log::clear);
    hide(epoch);
    dispatch::lemma_frame(
        &g.launch,
        g.placement,
        a.publication.cta,
        a.publication.choices,
        u,
        warp,
        next,
    );
    let k = epoch(a) as int;
    assert(barrier::released(a.publication.cta, u.xs, k, u.xs[warp].visits[k]));
}

proof fn lemma_half(g: Projection, a: Fetch, c: Cut, q: Request, b: int) -> (i: int)
    requires
        c.delivered(g, a, q),
        q.supported() && q.barrier is Some && q.dtype == Storage::Bf16,
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        keys(q).contains(b),
    ensures
        0 <= b < 4294967296 && 0 <= i < q.count() && shared(q, i) == b,
        ({
            let post = after(q, c.now());
            let e = record(q, post, epoch(a));
            let p = position(q, i);
            &&& cell(q, &g.inp, c.images[0], c.now(), post, e, i)
            &&& physical(post.shared).get(b) == Some(e.writes[b].0)
            &&& ideals(c.old, e).get(b) == Some(e.writes[b].1)
            &&& if inside(q.shape, p) {
                let w = old_bits(&g.inp, q.desc.map.buf_id as int, p);
                e.writes.get(b) == Some((w as u16, RealCut::point(Storage::Bf16.decode(w))))
            } else {
                e.writes.get(b) == Some((0u16, RealCut::point(0real)))
            }
        }),
{
    hide(Request::supported);
    hide(keys);
    hide(service);
    hide(after);
    hide(record);
    hide(physical);
    hide(ideals);
    hide(Storage::decode);
    hide(Images::bounded);
    hide(touched);
    lemma_key(q, b);
    let i = lemma_index(q, b);
    let post = after(q, c.now());
    assert(cell(q, &g.inp, c.images[0], c.now(), post, record(q, post, epoch(a)), i));
    i
}

/// A concrete dispatch suffix from the observed cut through the selected
/// read. There is no free choice of a history, source map or reader stamp.
pub open spec fn reads(
    g: Projection,
    a: Fetch,
    z: Live,
    s: Seq<int>,
    t: run::Trace,
    warp: int,
    next: Live,
    b: int,
) -> bool {
    let w = a.publication;
    let u = t.live;
    &&& run::steps(&g.launch, g.placement, w.cta, w.choices, run::empty(z), s) == Some(t)
    &&& dispatch::apply(&g.launch, g.placement, w.cta, w.choices, u, warp) == Some(next)
    &&& 0 <= warp < u.xs.len() && u.xs[warp].visits.len() == epoch(a) + 1
    &&& next.seen.get((warp, u.xs[warp].group.round)) matches Some(r) && r.reads.contains(b)
    &&& init_log::reserved(next.seen, g.initial.address)
}

proof fn lemma_dispatch(
    g: Projection,
    a: Fetch,
    z: Live,
    s: Seq<int>,
    t: run::Trace,
    warp: int,
    next: Live,
    b: int,
)
    requires
        reads(g, a, z, s, t, warp, next, b),
        dispatch::coherent(z) && z.seen.dom().contains(key(a)),
        z.seen[key(a)].generation == epoch(a) && z.seen[key(a)].writes.dom().contains(b),
        0 <= b < 4294967296,
    ensures
        ({
            let u = t.live;
            let k = epoch(a);
            let id = key(a);
            let e = z.seen[id];
            &&& barrier::released(a.publication.cta, u.xs, k as int, u.xs[warp].visits[k as int])
            &&& next.seen[(warp, u.xs[warp].group.round)].generation == k + 1
            &&& shared_log::separated(u.seen) && u.seen[id] == e
            &&& shared_log::source(u.seen, k, b) != Some(id)
            &&& shared_log::source(u.seen, k + 1, b) == Some(id)
            &&& shared_log::latest(u.seen, k + 1, b, id)
            &&& shared_log::bits(u.seen, k + 1).get(b) == Some(e.writes[b].0)
            &&& shared_log::ideals(u.seen, k + 1).get(b) == Some(e.writes[b].1)
        }),
{
    hide(shared_log::clear);
    hide(dispatch::coherent);
    hide(epoch);
    hide(key);
    hide(run::steps);
    hide(run::empty);
    hide(dispatch::apply);
    hide(barrier::released);
    hide(init_log::reserved);
    hide(shared_log::separated);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    hide(shared_log::source);
    hide(shared_log::latest);
    lemma_kept(g, a, z, s, t, key(a));
    lemma_selected(g, a, t.live, warp, next, b);
    lemma_latest(t.live.seen, key(a), epoch(a), b);
}

// Retain just the producer facts needed by a reader. The proof of publication
// also relates the wait history and future reuse; neither is an input to a load.
proof fn published_cell(g: Projection, a: Fetch, c: Cut, q: Request, b: int)
    requires
        c.ready(g, a, q),
        keys(q).contains(b),
    ensures
        c.delivered(g, a, q),
        q.supported() && q.barrier is Some && q.dtype == Storage::Bf16,
        0 <= q.shared && q.shared + q.bytes() <= 4294967296,
        ({
            let z = c.publish(g, a, q)->Some_0;
            let i = key(a);
            &&& dispatch::coherent(z) && z.seen.dom().contains(i)
            &&& z.seen[i] == record(q, after(q, c.now()), epoch(a))
            &&& z.seen[i].generation == epoch(a) && z.seen[i].writes.dom().contains(b)
        }),
{
    hide(Cut::ready);
    hide(Cut::publish);
    hide(Cut::now);
    hide(Cut::delivered);
    hide(reuse::linked);
    hide(reuse::at);
    hide(dispatch::coherent);
    hide(epoch);
    hide(key);
    hide(init_log::reserved);
    hide(Request::supported);
    hide(Request::bytes);
    hide(keys);
    hide(after);
    hide(record);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    lemma_publish(g, a, q, c);
}

/// Select an actual event, not a supplied epoch or a requested value. Both
/// matrix and descriptor readers consult these same released maps. A later
/// reuse needs a new proof: this theorem covers only the next rendezvous.
pub proof fn lemma_read(
    g: Projection,
    a: Fetch,
    q: Request,
    c: Cut,
    s: Seq<int>,
    t: run::Trace,
    warp: int,
    next: Live,
    b: int,
) -> (index: int)
    requires
        c.ready(g, a, q),
        reads(g, a, c.publish(g, a, q)->Some_0, s, t, warp, next, b),
        keys(q).contains(b),
    ensures
        ({
            let u = t.live;
            let k = epoch(a);
            let id = key(a);
            let e = u.seen[id];
            let post = after(q, c.now());
            let bits = shared_log::bits(u.seen, k + 1);
            let exact = shared_log::ideals(u.seen, k + 1);
            let p = position(q, index);
            &&& barrier::released(a.publication.cta, u.xs, k as int, u.xs[warp].visits[k as int])
            &&& next.seen[(warp, u.xs[warp].group.round)].generation == k + 1
            &&& shared_log::separated(u.seen) && e == record(q, post, k)
            &&& shared_log::source(u.seen, k, b) != Some(id)
            &&& shared_log::source(u.seen, k + 1, b) == Some(id) && shared_log::latest(
                u.seen,
                k + 1,
                b,
                id,
            )
            &&& 0 <= index < q.count() && shared(q, index) == b
            &&& cell(q, &g.inp, c.images[0], c.now(), post, e, index)
            &&& bits.get(b) == physical(post.shared).get(b) && exact.get(b) == ideals(c.old, e).get(
                b,
            )
            &&& if inside(q.shape, p) {
                let w = old_bits(&g.inp, q.desc.map.buf_id as int, p);
                bits.get(b) == Some(w as u16) && exact.get(b) == Some(
                    RealCut::point(Storage::Bf16.decode(w)),
                )
            } else {
                bits.get(b) == Some(0u16) && exact.get(b) == Some(RealCut::point(0real))
            }
        }),
{
    hide(Cut::ready);
    hide(Cut::publish);
    hide(Cut::now);
    hide(Cut::delivered);
    hide(cell);
    hide(position);
    hide(inside);
    hide(old_bits);
    hide(shared);
    hide(Request::count);
    hide(Request::bytes);
    hide(dispatch::coherent);
    hide(epoch);
    hide(key);
    hide(reads);
    hide(barrier::released);
    hide(Request::supported);
    hide(keys);
    hide(after);
    hide(record);
    hide(physical);
    hide(ideals);
    hide(shared_log::separated);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    hide(shared_log::source);
    hide(shared_log::latest);
    hide(Storage::decode);
    published_cell(g, a, c, q, b);
    let i = lemma_half(g, a, c, q, b);
    lemma_dispatch(g, a, c.publish(g, a, q)->Some_0, s, t, warp, next, b);
    i
}

} // verus!
