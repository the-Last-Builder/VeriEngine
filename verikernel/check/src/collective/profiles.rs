//! A device execution is free to choose the coherence stamps and all memory
//! views. A delivery profile fixes only when each poll leaves stamp zero.
//! The addresses, sources of the reads and values written are conclusions.
use super::execution::*;
use super::flow::*;
use super::history::*;
use super::image::*;
use super::observations::*;
use super::rank::*;
use super::trace::*;
use verikernel_model::coherence::sys::*;
use verikernel_model::footprint::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

impl Scene {
    pub open spec fn profile(self, h: SysHistory) -> bool {
        forall|q: nat, c: nat, t: int|
            q < self.n() && c < self.n() && q != c && 0 <= t < 4 ==> {
                let x = #[trigger] self.polls()(q, c)[t];
                present(h, x) ==> (access(h, x).stamp > 0 <==> (self.delay)(q, c) <= t)
            }
    }

    /// A completed execution of the submitted code, with this initial image,
    /// scalar choices and first visible round for each directed mailbox.
    pub open spec fn completed(self, ranks: Seq<CertifiedRank>, run: SysExecution) -> bool {
        &&& execution_consistent(run)
        &&& run.init == self.init() && run.programs == programs(ranks)
        &&& run.threads == 1 && run.barriers == no_bars()
        &&& self.profile(run.h)
        &&& forall|r: int|
            0 <= r < self.n() ==> {
                &&& (#[trigger] run.contexts[r]) == seq![self.context(r)]
                &&& spec_is_terminated(run.lines[r], self.context(r), run.states[r][0].last())
            }
    }
}

/// Pair a canonical run with an independently committed execution.
pub ghost struct Comparison {
    pub s: History,
    pub reference: SysExecution,
    pub run: SysExecution,
}

impl Comparison {
    pub open spec fn a(self, r: int) -> Row {
        row(self.reference, r)
    }

    pub open spec fn b(self, r: int) -> Row {
        row(self.run, r)
    }

    pub open spec fn rows(self, r: int) -> bool {
        let a = self.a(r);
        let b = self.b(r);
        &&& a.valid() && b.valid() && a.ln == b.ln && a.ctx == b.ctx
        &&& a.st.len() == a.ln.len()
        &&& forall|k: int| 0 <= k < a.st.len() ==> (#[trigger] a.st[k]).pc == k
        &&& spec_same_private(b.st[0], a.st[0])
        &&& self.run.h[r].len() == 1
    }

    pub open spec fn valid(self) -> bool {
        &&& self.s.valid()
        &&& self.reference.h == self.s.h()
        &&& self.run.h.len() == self.s.a.n()
        &&& self.s.a.profile(self.run.h)
        &&& sys_consistent(self.run.h, self.s.a.init(), 1, no_bars())
        &&& reads_from(self.reference.h, self.s.a.init())
        &&& forall|r: int| 0 <= r < self.s.a.n() ==> #[trigger] self.rows(r)
    }
}

proof fn fallthrough(u: Replay, r: int)
    requires
        u.valid(),
        0 <= r < u.rows.len(),
    ensures
        straight(u.run().lines[r]),
        row(u.run(), r).st.len() == u.run().lines[r].len(),
        forall|k: int|
            0 <= k < row(u.run(), r).st.len() ==> (#[trigger] row(u.run(), r).st[k]).pc == k,
{
    reveal(Prefix::faithful);
    reveal(linear);
    let t = u.group.thread(r);
    let z = u.rows[r];
    assert(t.valid() && z.valid(t));
    assert(z.st.pc + 1 == t.ln.len());
    let ln = t.ln;
    assert(ln[ln.len() - 2] == (verikernel_model::ir::FlatPtxLine::Label { id: 1 }));
    assert forall|k: nat| k + 1 < ln.len() implies #[trigger] site(ln, k) by {
        assert(z.past[k as int].pc == k);
    }
    let a = row(u.run(), r);
    assert forall|k: int| 0 <= k < a.st.len() implies (#[trigger] a.st[k]).pc == k by {
        if k < z.past.len() {
            assert(a.st[k] == z.past[k]);
            assert(z.past[k].pc == k);
        } else {
            assert(a.st[k] == z.st);
        }
    }
}

pub proof fn compare(u: Replay, ranks: Seq<CertifiedRank>, run: SysExecution) -> (v: Comparison)
    requires
        u.valid(),
        u.history().valid(),
        execution_consistent(u.run()),
        u.group.programs == programs(ranks),
        u.group.a.completed(ranks, run),
    ensures
        v.valid(),
        v.s == u.history(),
        v.run == run,
        v.reference == u.run(),
{
    hide(spec_step);
    reveal(states_faithful);
    let a = u.group.a;
    let v = Comparison { s: u.history(), reference: u.run(), run };
    assert forall|r: int| 0 <= r < a.n() implies #[trigger] v.rows(r) by {
        fallthrough(u, r);
        assert(run.lines[r] == u.run().lines[r]);
        assert(run.contexts[r] == seq![a.context(r)]);
        let z = u.rows[r];
        assert(spec_is_terminated(u.run().lines[r], a.context(r), z.st));
        assert(u.run().states[r][0].last() == z.st);
        extract(u.run(), r);
        extract(run, r);
    }
    assert(v.rows(0));
    extract(run, 0);
    v
}

pub proof fn observed(s: History)
    requires
        s.valid(),
    ensures
        s.a.profile(s.h()),
{
    let a = s.a;
    assert forall|q: nat, c: nat, t: int| q < a.n() && c < a.n() && q != c && 0 <= t < 4 implies {
        let x = #[trigger] a.polls()(q, c)[t];
        present(s.h(), x) ==> (access(s.h(), x).stamp > 0 <==> (a.delay)(q, c) <= t)
    } by {
        positions(s, c as int, q as int, t);
        lookup(s, s.acq(q as int, c as int, t));
    }
}

} // verus!
