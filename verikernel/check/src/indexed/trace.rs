//! Ordinary lane steps carry physical state, exact provenance and all
//! transfers in lockstep. A sequence can start between warp collectives.
use super::code::*;
use super::*;
use crate::model_proofs::operational::prefix::*;
use verikernel_model::counted_loop::*;
use verikernel_model::machine::*;

verus! {

#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost struct Snapshot {
    pub s: ThreadState,
    pub v: IdealValues,
    pub ev: Seq<MemoryEvent>,
}

#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost struct Source {
    pub lines: Seq<FlatPtxLine>,
    pub ctx: ThreadContext,
    pub first: nat,
    pub start: Snapshot,
}

#[cfg_attr(not(verus_only), allow(dead_code))]
pub ghost struct Run {
    pub src: Source,
    pub n: nat,
    pub end: Snapshot,
}

impl Source {
    pub open spec fn step(self, i: nat, a: Snapshot, b: Snapshot) -> bool {
        &&& spec_step(self.lines, self.ctx, a.s) == StepOutcome::Next(b.s)
        &&& ideal_step(self.lines, self.ctx, a.s, a.v) == Some(b.v)
        &&& b.ev == match spec_step_mem_event(self.lines, self.ctx, a.s, self.first + i) {
            Some(e) => a.ev.push(e),
            None => a.ev,
        }
    }

    pub open spec fn path(self, m: Seq<Snapshot>) -> bool {
        &&& m.len() > 0
        &&& m[0] == self.start
        &&& forall|i: int| 0 <= i < m.len() - 1 ==> self.step(i as nat, #[trigger] m[i], m[i + 1])
    }
}

impl Run {
    #[verifier::opaque]
    pub open spec fn valid(self) -> bool {
        exists|m: Seq<Snapshot>| #[trigger]
            self.src.path(m) && m.len() == self.n + 1 && m.last() == self.end
    }

    pub open spec fn s(self) -> ThreadState {
        self.end.s
    }

    pub open spec fn v(self) -> IdealValues {
        self.end.v
    }

    pub open spec fn ev(self) -> Seq<MemoryEvent> {
        self.end.ev
    }

    pub open spec fn pc(self) -> nat {
        self.s().pc
    }

    pub open spec fn lines(self) -> Seq<FlatPtxLine> {
        self.src.lines
    }

    pub open spec fn ctx(self) -> ThreadContext {
        self.src.ctx
    }

    pub open spec fn index(self) -> nat {
        self.src.first + self.n
    }

    pub open spec fn has(self, op: Op) -> bool {
        at(self.lines(), self.pc() as int, op)
    }

    pub open spec fn after(self, a: Run, k: nat) -> bool {
        &&& self.valid()
        &&& self.src == a.src
        &&& self.n == a.n + k
    }

    pub open spec fn silent(self, a: Run, t: ThreadState) -> bool {
        &&& self.after(a, 1)
        &&& self.s() == spec_with_pc(t, a.pc() + 1)
        &&& self.v() == a.v()
        &&& self.ev() == a.ev()
    }

    pub open spec fn r(self, i: u32, x: int) -> bool {
        i < self.s().r.len() && self.s().r[i as int] == Some(x)
    }

    pub open spec fn d(self, i: u32, x: int) -> bool {
        i < self.s().rd.len() && self.s().rd[i as int] == Some(x)
    }

    pub open spec fn f(self, i: u32, x: int) -> bool {
        i < self.s().f.len() && self.s().f[i as int] == Some(x)
    }

    pub open spec fn val(self, i: u32) -> int {
        self.s().r[i as int]->Some_0
    }

    pub open spec fn ptr(self, i: u32) -> int {
        self.s().rd[i as int]->Some_0
    }

    pub open spec fn bits(self, i: u32) -> int {
        self.s().f[i as int]->Some_0
    }

    pub open spec fn ideal(self, i: u32) -> Option<Cut> {
        ideal_reg(self.s(), self.v(), RegF32 { id: i })
    }
}

pub proof fn start(src: Source) -> (a: Run)
    ensures
        a.valid(),
        a.src == src,
        a.n == 0,
        a.end == src.start,
{
    reveal(Run::valid);
    let a = Run { src, n: 0, end: src.start };
    assert(src.path(seq![src.start]));
    a
}

pub proof fn commit(a: Run, s: ThreadState, v: IdealValues, ev: Seq<MemoryEvent>) -> (b: Run)
    requires
        a.valid(),
        a.src.step(a.n, a.end, Snapshot { s, v, ev }),
    ensures
        b.after(a, 1),
        b.s() == s,
        b.v() == v,
        b.ev() == ev,
{
    hide(Source::step);
    reveal(Run::valid);
    let m = choose|m: Seq<Snapshot>| #[trigger]
        a.src.path(m) && m.len() == a.n + 1 && m.last() == a.end;
    let b = Run { src: a.src, n: a.n + 1, end: Snapshot { s, v, ev } };
    let q = m.push(b.end);
    assert forall|i: int| 0 <= i < q.len() - 1 implies a.src.step(
        i as nat,
        #[trigger] q[i],
        q[i + 1],
    ) by {
        if i < a.n {
            assert(a.src.step(i as nat, m[i], m[i + 1]));
        }
    }
    assert(a.src.path(q));
    b
}

pub proof fn transport(a: Run, t: ThreadState) -> (b: Run)
    requires
        a.valid(),
        spec_step(a.lines(), a.ctx(), a.s()) == StepOutcome::Next(spec_with_pc(t, a.pc() + 1)),
        ideal_step(a.lines(), a.ctx(), a.s(), a.v()) == Some(a.v()),
        spec_step_mem_event(a.lines(), a.ctx(), a.s(), a.index()) == None,
    ensures
        b.silent(a, t),
{
    commit(a, spec_with_pc(t, a.pc() + 1), a.v(), a.ev())
}

pub open spec fn initial(h: Grid, t: int) -> Source {
    Source {
        lines: h.lines(),
        ctx: h.contexts()[t],
        first: 0,
        start: Snapshot { s: h.init(), v: empty_ideal(), ev: Seq::empty() },
    }
}

proof fn prefix(src: Source, m: Seq<Snapshot>, n: nat)
    requires
        src.path(m),
        n < m.len(),
        src.first == 0,
        src.start.ev.len() == 0,
        src.start.v == empty_ideal(),
    ensures
        ({
            let t = m[n as int];
            let s = src.start.s;
            &&& next_prefix(src.lines, src.ctx, s, n, t.s)
            &&& spec_trace_state_after(src.lines, src.ctx, s, n) == t.s
            &&& ideal_after(src.lines, src.ctx, s, n) == Some(t.v)
            &&& spec_collect_trace_events(src.lines, src.ctx, s, n) == t.ev
        }),
    decreases n,
{
    hide(spec_step);
    hide(ideal_step);
    hide(spec_step_mem_event);
    if n > 0 {
        let k = (n - 1) as nat;
        prefix(src, m, k);
        assert(src.step(k, m[k as int], m[n as int]));
        lemma_extend_prefix(src.lines, src.ctx, src.start.s, k, m[k as int].s, m[n as int].s);
    } else {
        assert(src.start.ev =~= Seq::<MemoryEvent>::empty());
    }
}

pub proof fn finish(h: Grid, t: int, a: Run)
    requires
        a.valid(),
        a.src == initial(h, t),
        a.has(Op::Ret),
        h.lane(t, a.ev(), a.v()),
    ensures
        completion::returned(h, t, a.n),
        completion::returns(h, t),
{
    reveal(Run::valid);
    let m = choose|m: Seq<Snapshot>| #[trigger]
        a.src.path(m) && m.len() == a.n + 1 && m.last() == a.end;
    prefix(a.src, m, a.n);
    assert(a.lines()[a.pc() as int] is Ret);
    lemma_terminate_prefix(a.lines(), a.ctx(), h.init(), a.n, a.s());
}

} // verus!
