//! Read-only prefixes and a final single-cell write. The assigning function
//! is also used to show that a masked lane owes no output.
use super::trace::*;
use super::*;

verus! {

pub open spec fn reads(h: Grid, t: int, ev: Seq<MemoryEvent>) -> bool {
    forall|i: int| 0 <= i < ev.len() ==> h.allowed(t, #[trigger] ev[i]) && !ev[i].is_write
}

pub open spec fn clean(h: Grid, t: int, a: Run) -> bool {
    &&& reads(h, t, a.ev())
    &&& a.s().mem == h.mem
    &&& a.v().words == Map::<int, Cut>::empty()
}

pub proof fn record(h: Grid, t: int, a: Run, x: Location)
    requires
        reads(h, t, a.ev()),
        h.valid(x),
        readable_buffer(&h.s, x.b as int),
        x.b == h.out() ==> (h.owner)(x.p) == t,
    ensures
        reads(h, t, a.ev().push(load::event(h, a, x))),
{
    let e = load::event(h, a, x);
    assert(h.permit(t, e, x));
    assert(h.allowed(t, e));
    let ev = a.ev().push(e);
    assert forall|i: int| 0 <= i < ev.len() implies h.allowed(t, #[trigger] ev[i])
        && !ev[i].is_write by {
        if i < a.ev().len() {
            assert(a.ev()[i] == ev[i]);
        }
    }
}

pub open spec fn unique(h: Grid, t: int, p: Shape) -> bool {
    &&& h.output(p)
    &&& (h.owner)(p) == t
    &&& forall|q: Shape| #[trigger] h.output(q) && (h.owner)(q) == t ==> q == p
}

pub proof fn publish(h: Grid, t: int, p: Shape, a: Run, b: Run, w: int)
    requires
        h.bound(),
        clean(h, t, a),
        unique(h, t, p),
        store::written(h, a, p, b, w, b.v().words.get(h.addr(h.pos(p)))),
        correct(&h.s, &h.inp, p, w, b.v().words.get(h.addr(h.pos(p)))),
        (h.keep)(p) ==> h.copies(store::event(h, a, p, w)),
    ensures
        h.lane(t, b.ev(), b.v()),
{
    hide(correct);
    let x = h.pos(p);
    let a0 = h.addr(x);
    let e = store::event(h, a, p, w);
    let ev = b.ev();
    let k = a.ev().len() as int;
    assert(ev[k] == e);
    assert(h.permit(t, e, x));
    assert(h.allowed(t, e));
    assert forall|i: int| 0 <= i < ev.len() implies h.allowed(t, #[trigger] ev[i]) && (
    ev[i].is_write ==> i == k) by {
        if i < k {
            assert(ev[i] == a.ev()[i]);
        }
    }
    assert(g::event_at(&h.s, &h.inp, h.c(), e, x.b, p));
    assert(h.payload(p, e, w, b.v().words.get(a0)));
    assert(h.payload(p, ev[k], w, b.v().words.get(a0)));
    assert(h.stored(p, ev, b.v()));
    assert forall|a: int| #[trigger] b.v().words.dom().contains(a) implies exists|i: int|
        0 <= i < ev.len() && #[trigger] ev[i].is_write && ev[i].addr == a by {
        assert(a == a0);
        assert(ev[k].is_write);
    }
}

pub proof fn narrow(h: Grid, t: int, p: Shape, a: Run, b: Run, w: int)
    requires
        h.bound(),
        clean(h, t, a),
        unique(h, t, p),
        !(h.keep)(p),
        store::written(h, a, p, b, w, a.ideal(0)),
        correct(&h.s, &h.inp, p, w, a.ideal(0)),
    ensures
        h.lane(t, b.ev(), b.v()),
{
    assert(b.v().words.get(h.addr(h.pos(p))) == a.ideal(0));
    publish(h, t, p, a, b, w);
}

} // verus!
