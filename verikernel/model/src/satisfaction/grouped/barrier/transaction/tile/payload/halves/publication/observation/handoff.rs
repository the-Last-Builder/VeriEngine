//! One dispatched reader of the released record.
use super::*;
use verimath_model::analysis::Cut as RealCut;

pub mod matrix;

verus! {

/// The reader premise names only physical dispatches and the touched half.
/// Payment, insertion, and the identity and contents of its source are results.
pub proof fn lemma_read(
    g: Projection,
    a: Fetch,
    q: Request,
    w: wait::Cut,
    lane: int,
    bytes: ByteHistory,
    s: Seq<int>,
    t: run::Trace,
    warp: int,
    next: Live,
    b: int,
) -> (index: int)
    requires
        evidence(g, a, q, w, lane, bytes),
        reader::reads(g, a, bytes.inserted(g, a, q, w), s, t, warp, next, b),
        keys(q).contains(b),
    ensures
        published(g, a, q, w, lane, bytes),
        ({
            let u = t.live;
            let k = epoch(a);
            let p = position(q, index);
            let bits = shared_log::bits(u.seen, k + 1);
            let exact = shared_log::ideals(u.seen, k + 1);
            let c = bytes.cut(g, w, lane);
            let now = c.now();
            &&& barrier::released(a.publication.cta, u.xs, k as int, u.xs[warp].visits[k as int])
            &&& next.seen[(warp, u.xs[warp].group.round)].generation == k + 1
            &&& u.seen[key(a)] == record(q, after(q, now), k)
            &&& shared_log::source(u.seen, k, b) != Some(key(a))
            &&& shared_log::source(u.seen, k + 1, b) == Some(key(a))
            &&& shared_log::latest(u.seen, k + 1, b, key(a))
            &&& 0 <= index < q.count() && shared(q, index) == b
            &&& cell(q, &g.inp, c.images[0], now, after(q, now), u.seen[key(a)], index)
            &&& bits.get(b) == physical(after(q, now).shared).get(b)
            &&& exact.get(b) == ideals(c.old, u.seen[key(a)]).get(b)
            &&& if inside(q.shape, p) {
                let word = old_bits(&g.inp, q.desc.map.buf_id as int, p);
                bits.get(b) == Some(word as u16) && exact.get(b) == Some(
                    RealCut::point(Storage::Bf16.decode(word)),
                )
            } else {
                bits.get(b) == Some(0u16) && exact.get(b) == Some(RealCut::point(0real))
            }
        }),
{
    hide(Cut::publish);
    hide(Cut::ready);
    hide(Cut::delivered);
    hide(Cut::observed);
    hide(vacant);
    hide(reuse::linked);
    hide(reader::reads);
    hide(record);
    hide(after);
    hide(cell);
    hide(shared_log::bits);
    hide(shared_log::ideals);
    hide(shared_log::source);
    hide(Storage::decode);
    lemma_bind(g, a, q, w, lane, bytes);
    reader::lemma_read(g, a, q, bytes.cut(g, w, lane), s, t, warp, next, b)
}

} // verus!
