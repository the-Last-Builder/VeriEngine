//! One full-mask exchange. Both ideal and physical operands come from
//! the same pre-shuffle warp state at the same visit.
use super::super::float::*;
use super::butterfly::*;
use super::warp::*;
use super::*;
use crate::model_proofs::warp::shuffle::*;
use crate::model_proofs::warp_rounds::memory::*;
use verikernel_model::warp::shuffle::*;

verus! {

pub open spec fn value_at(r: Row, l: int, s: nat, a: Run, i: u32) -> bool {
    &&& operand(a, i) && exact_at(a, i) == Cut::point(butterfly::sum(r, l, s))
    &&& butterfly::partial(r, l, s, a.bits(i))
}

pub open spec fn active(r: Row, l: int, s: nat, a: Run) -> bool {
    &&& r.clean(l, a)
    &&& a.pc() == r.c.shuffle() + 2 * s
    &&& value_at(r, l, s, a, 0)
}

impl Warp {
    pub open spec fn reduced(self, s: nat) -> bool {
        &&& self.valid() && self.r.ready()
        &&& forall|l: int| 0 <= l < 32 ==> active(self.r, l, s, #[trigger] self.lane(l))
    }

    pub open spec fn received(self, l: int, s: nat) -> bool {
        let a = self.lane(l);
        &&& self.r.clean(l, a)
        &&& a.pc() == self.r.c.shuffle() + 2 * s + 1
        &&& value_at(self.r, l, s, a, 0)
        &&& value_at(self.r, peer(l, s), s, a, self.r.c.out())
    }
}

pub proof fn site(r: Row, s: nat)
    requires
        r.ready(),
        s < 5,
    ensures
        ({
            let i = r.c.shuffle() + 2 * s;
            let d = r.c.out();
            &&& code::at(r.h.lines(), i as int, Op::Shuffle(d, 0, span(s) as u32))
            &&& code::at(r.h.lines(), i as int + 1, Op::AddF(0, 0, d))
        }),
{
    hide(Op::line);
    hide(graph::graph);
    if s == 0 {
    } else if s == 1 {
    } else if s == 2 {
    } else if s == 3 {
    } else {
    }
}

proof fn prepare(w: Warp, s: nat)
    requires
        w.reduced(s),
        s < 5,
    ensures
        ({
            let r = w.r;
            let t = w.state.threads;
            &&& verikernel_model::warp::warp_ready(r.h.lines(), t)
            &&& forall|l: int|
                0 <= l < 32 ==> {
                    &&& r.c.out() < #[trigger] t[l].f.len()
                    &&& spec_current_f(t[l], RegF32 { id: 0 }) is Ok
                }
        }),
{
    hide(program::program);
    hide(graph::graph);
    hide(Op::line);
    reveal(Warp::valid);
    reveal(g::binding);
    let r = w.r;
    let t = w.state.threads;
    let h = r.h;
    site(r, s);
    crate::model_proofs::operational_state::lemma_initial_state_well_formed(&h.p, h.mem);
    lemma_prefix_memory(h.lines(), r.members(), h.init(), w.n, w.state);
    assert forall|l: int| 0 <= l < 32 implies {
        &&& #[trigger] t[l].pc == r.c.shuffle() + 2 * s
        &&& r.c.out() < t[l].f.len() && spec_current_f(t[l], RegF32 { id: 0 }) is Ok
    } by {
        let a = w.lane(l);
        assert(active(r, l, s, a));
        state::full(r, l, a);
    }
    assert(t[0].pc == r.c.shuffle() + 2 * s);
    assert(t[0].pc < h.lines().len());
    assert(verikernel_model::warp::warp_ready(h.lines(), t));
    assert forall|l: int| 0 <= l < 32 implies {
        &&& r.c.out() < #[trigger] t[l].f.len()
        &&& spec_current_f(t[l], RegF32 { id: 0 }) is Ok
    } by {
        assert(t[l].pc == t[0].pc);
    }
}

proof fn shuffle(w: Warp, s: nat) -> (b: Warp)
    requires
        w.reduced(s),
        s < 5,
    ensures
        b.valid(),
        b.r == w.r,
        b.n == w.n + 1,
        rounds::collective(w.r.h.lines(), w.state, b.state),
{
    hide(program::program);
    hide(graph::graph);
    hide(shuffle_step);
    hide(ideal_shuffle_step);
    reveal(Warp::valid);
    prepare(w, s);
    let r = w.r;
    let lines = r.h.lines();
    let p = w.state;
    site(r, s);
    assert(active(r, 0, s, w.lane(0)));
    let t = lemma_shuffle_commit(
        lines,
        p.threads,
        RegF32 { id: r.c.out() },
        RegF32 { id: 0 },
        span(s) as u32,
    );
    let v = lemma_ideal_shuffle_commit(lines, p.threads, p.ideals);
    let q = WarpState { threads: t, ideals: v, traces: p.traces };
    warp::next(w, q)
}

proof fn receive(w: Warp, s: nat, b: Warp, l: int)
    requires
        w.reduced(s),
        s < 5,
        b.r == w.r,
        rounds::collective(w.r.h.lines(), w.state, b.state),
        0 <= l < 32,
    ensures
        b.received(l, s),
{
    hide(program::program);
    hide(graph::graph);
    hide(shuffle_step);
    hide(ideal_shuffle_step);
    hide(Storage::decode);
    let r = w.r;
    let t = w.state;
    let u = b.state;
    let lines = r.h.lines();
    site(r, s);
    assert(active(r, l, s, w.lane(l)));
    lemma_shuffle_lane(lines, t.threads, u.threads, l);
    lemma_ideal_shuffle_lane(lines, t.threads, u.threads, t.ideals, u.ideals, l);
    let j = peer(l, s);
    assert(0 <= j < 32);
    assert(active(r, j, s, w.lane(j)));
    let d = r.c.out();
    let a = b.lane(l);
    assert(a.f(d, w.lane(j).bits(0)));
    assert(a.ideal(d) == w.lane(j).ideal(0));
    assert(a.ideal(0) == w.lane(l).ideal(0));
}

pub proof fn exchange(w: Warp, s: nat) -> (b: Warp)
    requires
        w.reduced(s),
        s < 5,
    ensures
        b.valid(),
        b.r == w.r,
        b.n == w.n + 1,
        forall|l: int| 0 <= l < 32 ==> #[trigger] b.received(l, s),
{
    hide(Warp::reduced);
    hide(Warp::received);
    hide(rounds::collective);
    let b = shuffle(w, s);
    assert forall|l: int| 0 <= l < 32 implies #[trigger] b.received(l, s) by {
        receive(w, s, b, l);
    }
    b
}

} // verus!
