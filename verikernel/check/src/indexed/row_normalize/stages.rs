//! Convergence of the first traversal and five alternating collective
//! and ordinary rounds. Each stage doubles the number of covered lanes.
use super::super::float::*;
use super::exchange::*;
use super::warp::*;
use super::*;
use verimath_check::model_proofs::analysis::addition::*;

verus! {

pub open spec fn path(w: Warp, l: int, a: Run, n: nat, s: nat) -> bool {
    w.accepts(a, l, n) && active(w.r, l, s, a)
}

pub open spec fn finishes(w: Warp, l: int, n: nat, s: nat) -> bool {
    exists|a: Run| path(w, l, a, n, s)
}

proof fn combine(w: Warp, n: nat, s: nat) -> (b: Warp)
    requires
        w.valid(),
        w.r.ready(),
        forall|l: int| 0 <= l < 32 ==> #[trigger] finishes(w, l, n, s),
    ensures
        b.reduced(s),
        b.r == w.r,
        b.n == w.n + n,
{
    hide(Row::ready);
    hide(Cut::point);
    let a = Seq::new(32, |l: int| choose|a: Run| path(w, l, a, n, s));
    assert forall|l: int| 0 <= l < 32 implies path(w, l, #[trigger] a[l], n, s) by {
        assert(finishes(w, l, n, s));
    }
    let b = warp::append(w, a, n);
    assert forall|l: int| 0 <= l < 32 implies active(b.r, l, s, #[trigger] b.lane(l)) by {
        assert(path(w, l, a[l], n, s));
        assert(b.lane(l).end == a[l].end);
    }
    b
}

proof fn local(r: Row) -> (b: Warp)
    requires
        r.ready(),
    ensures
        b.reduced(0),
        b.r == r,
{
    hide(program::program);
    hide(graph::graph);
    hide(Storage::decode);
    let w = warp::start(r);
    let n = r.c.first_loop() + r.c.trips() * r.c.first_steps() + 4;
    assert forall|l: int| 0 <= l < 32 implies #[trigger] finishes(w, l, n, 0) by {
        let a = fold::finish(r, l);
        geometry::locate(r, l);
        assert(w.source(l) == trace::initial(r.h, r.thread(l)));
        butterfly::first(r, l, a.bits(0));
        assert(path(w, l, a, n, 0));
    }
    combine(w, n, 0)
}

proof fn add(w: Warp, l: int, s: nat) -> (b: Run)
    requires
        w.valid(),
        s < 5,
        w.received(l, s),
        0 <= l < 32,
    ensures
        path(w, l, b, 1, s + 1),
{
    hide(program::program);
    hide(graph::graph);
    hide(Op::line);
    hide(Storage::decode);
    resume(w, l);
    let r = w.r;
    let a = w.lane(l);
    let d = r.c.out();
    let x = a.bits(0);
    let y = a.bits(d);
    site(r, s);
    butterfly::join(r, l, s);
    butterfly::add(r, l, s, x, y);
    let b = float::add(a, 0, 0, d);
    lemma_add_points(butterfly::sum(r, l, s), butterfly::sum(r, butterfly::peer(l, s), s));
    butterfly::finish(r, l, s, x, y, b.bits(0));
    b
}

pub proof fn stages(r: Row, s: nat) -> (w: Warp)
    requires
        r.ready(),
        s <= 5,
    ensures
        w.reduced(s),
        w.r == r,
    decreases s,
{
    hide(Row::ready);
    hide(Warp::reduced);
    hide(Warp::received);
    if s == 0 {
        local(r)
    } else {
        let k = (s - 1) as nat;
        let a = stages(r, k);
        let b = exchange(a, k);
        assert forall|l: int| 0 <= l < 32 implies #[trigger] finishes(b, l, 1, s) by {
            let u = add(b, l, k);
            assert(path(b, l, u, 1, s));
        }
        combine(b, 1, s)
    }
}

} // verus!
