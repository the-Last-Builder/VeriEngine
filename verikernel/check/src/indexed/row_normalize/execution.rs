//! One returned joint execution per row, followed by a single physical
//! grid completion. The warp members share the actual launch contexts.
use super::traversal::*;
use super::warp::*;
use super::*;

verus! {

pub open spec fn returned(r: Row, n: nat, u: WarpState) -> bool {
    &&& rounds::returned(r.h.lines(), r.members(), r.h.init(), n, u)
    &&& forall|l: int| 0 <= l < 32 ==> r.h.lane(r.thread(l), u.traces[l], #[trigger] u.ideals[l])
}

proof fn collect(w: Warp, a: Seq<Run>) -> (b: Warp)
    requires
        w.reduced(5),
        a.len() == 32,
        forall|l: int| 0 <= l < 32 ==> complete(w, l, #[trigger] a[l]),
    ensures
        returned(w.r, b.n, b.state),
{
    hide(program::program);
    hide(graph::graph);
    hide(Grid::lane);
    reveal(Warp::valid);
    let r = w.r;
    let b = append(w, a, count(r.c, r.c.trips()) + 4);
    let u = b.state;
    assert forall|l: int| 0 <= l < 32 implies spec_step(
        r.h.lines(),
        r.members()[l],
        #[trigger] u.threads[l],
    ) == StepOutcome::Terminated(u.threads[l]) by {
        assert(complete(w, l, a[l]));
        assert(b.lane(l).end == a[l].end);
        assert(r.h.lines()[u.threads[l].pc as int] is Ret);
    }
    assert forall|l: int| 0 <= l < 32 implies r.h.lane(
        r.thread(l),
        u.traces[l],
        #[trigger] u.ideals[l],
    ) by {
        assert(complete(w, l, a[l]));
        assert(b.lane(l).end == a[l].end);
    }
    b
}

proof fn run(r: Row) -> (b: Warp)
    requires
        r.ready(),
    ensures
        returned(r, b.n, b.state),
{
    hide(Warp::reduced);
    hide(complete);
    let w = stages::stages(r, 5);
    let a = Seq::new(32, |l: int| choose|a: Run| complete(w, l, a));
    assert forall|l: int| 0 <= l < 32 implies complete(w, l, #[trigger] a[l]) by {
        let b = end(w, l);
        assert(exists|u: Run| complete(w, l, u));
    }
    collect(w, a)
}

proof fn family(h: Grid, c: Config, ns: Seq<nat>, ends: Seq<WarpState>)
    requires
        h.assigned(),
        ends.len() == ns.len() > 0,
        h.contexts().len() == 32 * ends.len(),
        forall|i: int| 0 <= i < ends.len() ==> returned(Row { h, c, i }, ns[i], #[trigger] ends[i]),
        !needs_cta(h.lines()),
        has_joint_site(h.lines()),
        !g::has_tma_or_mbar_site(h.lines()),
        geometry::launch(&h.l),
    ensures
        outputs_defined(&h.s, &h.inp),
        g::execution(&h.s, &h.p, &h.l, &h.inp, h.contexts(), h.mem),
{
    hide(Grid::lane);
    hide(rounds::returned);
    assert(joint::family(h.lines(), h.contexts(), h.init(), ns, ends));
    assert forall|t: int| 0 <= t < h.contexts().len() implies h.lane(
        t,
        joint::traces(ends)[t],
        #[trigger] joint::lane_ideal(ends, t),
    ) by {
        let r = Row { h, c, i: t / 32 };
        assert(returned(r, ns[t / 32], ends[t / 32]));
        assert(r.thread(t % 32) == t);
        assert(h.lane(t, ends[t / 32].traces[t % 32], ends[t / 32].ideals[t % 32]));
    }
    completion::warp(h, ns, ends);
}

pub proof fn grid(h: Grid, c: Config)
    requires
        contract::valid(&h.s),
        launch::ready(&h.s, &h.p, &h.l, true),
        tensors(&h.s, c),
        graph::graph(&h.s, c),
        geometry::layout(h),
        program::program(c, &h.p, h.lines()),
        g::binding(&h.s, &h.l, &h.inp, h.base, h.mem),
    ensures
        outputs_defined(&h.s, &h.inp),
        g::execution(&h.s, &h.p, &h.l, &h.inp, h.contexts(), h.mem),
{
    hide(well_formed);
    hide(program::program);
    hide(graph::graph);
    hide(returned);
    reveal(g::binding);
    contract::dimensions(&h.s, &h.inp);
    geometry::count(h);
    contract::begin(h);
    geometry::assign(h, c);
    let n = (h.inp.dims)(0) as nat;
    let u = Seq::new(n, |i: int| choose|w: Warp| returned(Row { h, c, i }, w.n, w.state));
    assert forall|i: int| 0 <= i < n implies returned(
        Row { h, c, i },
        u[i].n,
        #[trigger] u[i].state,
    ) by {
        let r = Row { h, c, i };
        let w = run(r);
        assert(exists|a: Warp| returned(r, a.n, a.state));
    }
    let ns = Seq::new(n, |i: int| u[i].n);
    let ends = Seq::new(n, |i: int| u[i].state);
    exchange::site(Row { h, c, i: 0 }, 0);
    assert(h.lines()[c.shuffle() as int]->Inst_inst is ShflSyncBflyF32);
    assert(has_joint_site(h.lines()));
    family(h, c, ns, ends);
}

} // verus!
