//! A full-cell store extends the covered prefix by one. Cell separation
//! protects both earlier outputs and all subsequent input reads.
use super::history::*;
use super::*;

verus! {

proof fn apart(h: Grid, p: Shape, q: Shape)
    requires
        h.bound(),
        h.output(p),
        h.output(q),
        p != q,
    ensures
        h.addr(h.pos(p)) != h.addr(h.pos(q)),
{
    let x = h.pos(p);
    let y = h.pos(q);
    address(h, x);
    address(h, y);
    if h.addr(x) == h.addr(y) {
        separation(h, x, y);
    }
}

proof fn preserve(r: Row, p: Shape, a: Run, b: Run, w: int, z: Cut)
    requires
        r.valid(),
        r.h.output(p),
        r.intact(a.s().mem, a.v().words),
        store::written(r.h, a, p, b, w, Some(z)),
    ensures
        r.intact(b.s().mem, b.v().words),
{
    let h = r.h;
    let y = h.pos(p);
    address(h, y);
    assert forall|x: Location| #[trigger] h.valid(x) && x.b != h.out() implies intact(
        h,
        x,
        b.s().mem,
        b.v().words,
    ) by {
        address(h, x);
        assert(intact(h, x, a.s().mem, a.v().words));
        if h.addr(x) < h.addr(y) + y.width(&h.s) && h.addr(y) < h.addr(x) + x.width(&h.s) {
            separation(h, x, y);
        }
        assert forall|k: int|
            h.addr(x) <= k < h.addr(x) + x.width(&h.s) implies #[trigger] byte_unchanged(
            h.mem,
            b.s().mem,
            k,
        ) by {
            assert(byte_unchanged(h.mem, a.s().mem, k));
            assert(byte_unchanged(a.s().mem, b.s().mem, k));
        }
    }
}

proof fn fresh(h: Grid, p: Shape, e: MemoryEvent, n: nat)
    requires
        h.bound(),
        h.output(p),
        p[1] / 32 == n,
        earlier(h, e, n),
    ensures
        e.addr != h.addr(h.pos(p)),
        earlier(h, e, n + 1),
{
    let q = choose|q: Shape| #[trigger] h.output(q) && h.addr(h.pos(q)) == e.addr && q[1] / 32 < n;
    apart(h, p, q);
}

#[verifier::rlimit(25)]
pub proof fn publish(r: Row, l: int, n: nat, a: Run, b: Run, w: int)
    requires
        r.ready(),
        0 <= l < 32,
        n < r.c.trips(),
        r.progress(l, n, a),
        store::written(r.h, a, r.coords(l + 32 * n), b, w, Some(r.ideal(l + 32 * n))),
        correct(&r.h.s, &r.h.inp, r.coords(l + 32 * n), w, Some(r.ideal(l + 32 * n))),
    ensures
        r.progress(l, n + 1, b),
{
    hide(program::program);
    hide(graph::graph);
    hide(correct);
    hide(Row::ideal);
    let h = r.h;
    let j = l + 32 * n;
    let p = r.coords(j);
    let x = h.pos(p);
    let v = b.v().words;
    let old = a.ev();
    let ev = b.ev();
    let k = old.len() as int;
    let e = store::event(h, a, p, w);
    let t = r.thread(l);
    row::addressable(r, j);
    assert(r.owns(l, p));
    preserve(r, p, a, b, w, r.ideal(j));
    assert(ev[k] == e);
    assert(h.permit(t, e, x));
    assert(h.allowed(t, e));
    assert(earlier(h, e, n + 1));
    assert forall|i: int| 0 <= i < ev.len() implies {
        &&& h.allowed(t, #[trigger] ev[i])
        &&& ev[i].is_write ==> earlier(h, ev[i], n + 1)
        &&& i < k ==> ev[i] == old[i] && (ev[i].is_write ==> ev[i].addr != e.addr)
    } by {
        if i < k {
            assert(ev[i] == old[i]);
            if ev[i].is_write {
                fresh(h, p, old[i], n);
            }
        }
    }
    assert forall|i: int, j: int|
        0 <= i < j < ev.len() && #[trigger] ev[i].is_write
            && #[trigger] ev[j].is_write implies ev[i].addr != ev[j].addr by {
        if j < k {
            assert(old[i] == ev[i] && old[j] == ev[j]);
        }
    }
    assert(v.get(h.addr(x)) == Some(r.ideal(j)));
    assert(h.payload(p, ev[k], w, v.get(h.addr(x))));
    assert forall|q: Shape| #[trigger] r.owns(l, q) && q[1] / 32 < n + 1 implies stored(
        h,
        q,
        ev,
        v,
    ) by {
        geometry::owned(r, l, q);
        if q[1] / 32 == n {
            assert(q == p);
        } else {
            apart(h, p, q);
            let addr = h.addr(h.pos(q));
            assert(stored(h, q, old, a.v().words));
            let (i, d) = choose|i: int, d: int|
                0 <= i < k && h.payload(q, old[i], d, a.v().words.get(addr));
            assert(v.get(addr) == a.v().words.get(addr));
            assert(h.payload(q, ev[i], d, v.get(addr)));
        }
    }
    assert forall|addr: int| #[trigger] v.dom().contains(addr) implies exists|i: int|
        0 <= i < ev.len() && #[trigger] ev[i].is_write && ev[i].addr == addr by {
        if addr == h.addr(x) {
            assert(ev[k].is_write);
        } else {
            assert(a.v().words.dom().contains(addr));
            let i = choose|i: int| 0 <= i < k && #[trigger] old[i].is_write && old[i].addr == addr;
            assert(ev[i] == old[i]);
        }
    }
}

} // verus!
