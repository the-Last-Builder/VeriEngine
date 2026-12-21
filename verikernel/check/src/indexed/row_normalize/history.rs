//! Each traversal step extends the event history. All previous stores
//! have smaller stripe numbers and all input cells retain their bytes.
use super::*;

verus! {

pub open spec fn intact(h: Grid, x: Location, mem: Map<int, int>, words: Map<int, Cut>) -> bool {
    &&& !words.dom().contains(h.addr(x))
    &&& forall|k: int|
        h.addr(x) <= k < h.addr(x) + x.width(&h.s) ==> #[trigger] byte_unchanged(h.mem, mem, k)
}

pub open spec fn stored(h: Grid, p: Shape, ev: Seq<MemoryEvent>, words: Map<int, Cut>) -> bool {
    exists|i: int, w: int| 0 <= i < ev.len() && h.payload(p, ev[i], w, words.get(h.addr(h.pos(p))))
}

pub open spec fn earlier(h: Grid, e: MemoryEvent, n: nat) -> bool {
    exists|p: Shape| #[trigger] h.output(p) && h.addr(h.pos(p)) == e.addr && p[1] / 32 < n
}

impl Row {
    pub open spec fn history(
        self,
        l: int,
        n: nat,
        ev: Seq<MemoryEvent>,
        words: Map<int, Cut>,
    ) -> bool {
        let h = self.h;
        &&& forall|i: int|
            0 <= i < ev.len() ==> {
                &&& h.allowed(self.thread(l), #[trigger] ev[i])
                &&& ev[i].is_write ==> earlier(h, ev[i], n)
            }
        &&& forall|i: int, j: int|
            0 <= i < j < ev.len() && #[trigger] ev[i].is_write && #[trigger] ev[j].is_write
                ==> ev[i].addr != ev[j].addr
        &&& forall|p: Shape| #[trigger] self.owns(l, p) && p[1] / 32 < n ==> stored(h, p, ev, words)
        &&& forall|k: int| #[trigger]
            words.dom().contains(k) ==> exists|i: int|
                0 <= i < ev.len() && #[trigger] ev[i].is_write && ev[i].addr == k
    }

    pub open spec fn intact(self, mem: Map<int, int>, words: Map<int, Cut>) -> bool {
        forall|x: Location| #[trigger]
            self.h.valid(x) && x.b != self.h.out() ==> intact(self.h, x, mem, words)
    }

    pub open spec fn progress(self, l: int, n: nat, a: Run) -> bool {
        &&& self.history(l, n, a.ev(), a.v().words)
        &&& self.intact(a.s().mem, a.v().words)
    }
}

pub proof fn empty(r: Row, l: int, a: Run)
    requires
        r.ready(),
        0 <= l < 32,
        r.clean(l, a),
    ensures
        r.progress(l, 0, a),
{
    hide(graph::graph);
    hide(program::program);
    assert forall|p: Shape| #[trigger] r.owns(l, p) implies p[1] / 32 >= 0 by {
        geometry::owned(r, l, p);
    }
}

pub proof fn record(r: Row, l: int, n: nat, a: Run, x: Location)
    requires
        r.ready(),
        r.progress(l, n, a),
        r.h.valid(x),
        x.b != r.h.out(),
        readable_buffer(&r.h.s, x.b as int),
        buffer_dtype_at(&r.h.s, x.b as int) == Storage::Bf16,
    ensures
        load::available(r.h, a, x, Storage::Bf16),
        r.history(l, n, a.ev().push(load::event(r.h, a, x)), a.v().words),
{
    hide(graph::graph);
    hide(program::program);
    hide(Grid::payload);
    let h = r.h;
    let t = r.thread(l);
    let e = load::event(h, a, x);
    let old = a.ev();
    let v = a.v().words;
    let ev = old.push(e);
    assert(h.permit(t, e, x));
    assert(h.allowed(t, e));
    assert forall|i: int| 0 <= i < ev.len() implies {
        &&& h.allowed(t, #[trigger] ev[i])
        &&& ev[i].is_write ==> i < old.len() && ev[i] == old[i] && earlier(h, ev[i], n)
    } by {
        if i < old.len() {
            assert(old[i] == ev[i]);
        }
    }
    assert forall|p: Shape| #[trigger] r.owns(l, p) && p[1] / 32 < n implies stored(
        h,
        p,
        ev,
        v,
    ) by {
        assert(stored(h, p, old, v));
        let (i, w) = choose|i: int, w: int|
            0 <= i < old.len() && h.payload(p, old[i], w, v.get(h.addr(h.pos(p))));
        assert(ev[i] == old[i]);
    }
    assert forall|k: int| #[trigger] v.dom().contains(k) implies exists|i: int|
        0 <= i < ev.len() && #[trigger] ev[i].is_write && ev[i].addr == k by {
        let i = choose|i: int| 0 <= i < old.len() && #[trigger] old[i].is_write && old[i].addr == k;
        assert(ev[i] == old[i]);
    }
}

pub proof fn finished(r: Row, l: int, a: Run)
    requires
        r.ready(),
        0 <= l < 32,
        r.progress(l, r.c.trips(), a),
    ensures
        r.h.lane(r.thread(l), a.ev(), a.v()),
{
    hide(graph::graph);
    hide(program::program);
    hide(Grid::payload);
    let h = r.h;
    assert forall|p: Shape| #[trigger] h.output(p) && (h.owner)(p) == r.thread(l) implies h.stored(
        p,
        a.ev(),
        a.v(),
    ) by {
        assert(r.owns(l, p));
        geometry::owned(r, l, p);
        assert(stored(h, p, a.ev(), a.v().words));
    }
}

} // verus!
