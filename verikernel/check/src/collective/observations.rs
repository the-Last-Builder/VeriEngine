//! A rank trace indexed both by executed step and by committed access.
//! Strict event order and completeness make the correspondence unique.
use super::flow::*;
use verikernel_model::coherence::sys::*;
use verikernel_model::footprint::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

pub ghost struct Row {
    pub ln: Seq<FlatPtxLine>,
    pub ctx: ThreadContext,
    pub st: Seq<ThreadState>,
    pub events: Seq<SysAccess>,
}

pub open spec fn row(u: SysExecution, r: int) -> Row {
    Row { ln: u.lines[r], ctx: u.contexts[r][0], st: u.states[r][0], events: u.h[r][0] }
}

impl Row {
    pub open spec fn event(self, k: nat) -> Option<MemoryEvent> {
        spec_step_mem_event(self.ln, self.ctx, self.st[k as int], k)
    }

    pub open spec fn step(self, i: int) -> nat {
        self.events[i].event.step_index
    }

    pub open spec fn valid(self) -> bool {
        &&& straight(self.ln) && self.st.len() > 0
        &&& spec_is_terminated(self.ln, self.ctx, self.st.last())
        &&& forall|k: nat|
            k + 1 < self.st.len() ==> {
                let s = #[trigger] self.st[k as int];
                &&& spec_is_next(self.ln, self.ctx, s)
                &&& spec_same_private(self.st[k as int + 1], spec_next_state(self.ln, self.ctx, s))
                &&& self.event(k) is Some ==> exists|i: int|
                    0 <= i < self.events.len() && #[trigger] self.step(i) == k
            }
        &&& forall|i: int|
            0 <= i < self.events.len() ==> {
                let x = #[trigger] self.events[i];
                &&& self.step(i) + 1 < self.st.len()
                &&& self.event(self.step(i)) == Some(x.event)
                &&& self.ln[x.event.pc as int] matches FlatPtxLine::Inst { inst } && x.order
                    == word::spec_sys_order(inst)
                &&& forall|j: int|
                    i < j < self.events.len() ==> self.step(i) < #[trigger] self.step(j)
            }
    }

    pub open spec fn count(self, k: nat) -> int
        decreases k,
    {
        if k == 0 {
            0
        } else {
            let j = (k - 1) as nat;
            self.count(j) + if self.event(j) is Some {
                1int
            } else {
                0int
            }
        }
    }
}

proof fn ordinary(ln: Seq<FlatPtxLine>, s: ThreadState)
    requires
        straight(ln),
    ensures
        !is_bar_sync_at(ln, s),
{
    if s.pc + 1 < ln.len() {
        assert(site(ln, s.pc));
    }
}

pub proof fn extract(u: SysExecution, r: int)
    requires
        execution_consistent(u),
        0 <= r < u.programs.len(),
        u.contexts[r].len() == 1,
        straight(u.lines[r]),
        spec_is_terminated(u.lines[r], u.contexts[r][0], u.states[r][0].last()),
    ensures
        u.h.len() == u.programs.len(),
        u.h[r].len() == 1,
        u.states[r].len() == 1,
        row(u, r).valid(),
        spec_same_private(row(u, r).st[0], spec_initial_state_for_program(&u.programs[r], u.init)),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    reveal(states_faithful);
    reveal(trace_faithful);
    reveal(sys_step_valid);
    reveal(sys_step_event);
    let a = row(u, r);
    let tr = u.traces[r][0];
    assert(a.st == u.states[r][0]);
    assert(a.events == u.h[r][0]);
    assert forall|k: nat| k + 1 < a.st.len() implies {
        let s = #[trigger] a.st[k as int];
        &&& spec_is_next(a.ln, a.ctx, s)
        &&& spec_same_private(a.st[k as int + 1], spec_next_state(a.ln, a.ctx, s))
        &&& a.event(k) is Some ==> exists|i: int|
            0 <= i < a.events.len() && #[trigger] a.step(i) == k
    } by {
        let s = a.st[k as int];
        ordinary(a.ln, s);
        assert(sys_step_valid(a.ln, a.ctx, s, a.st[k as int + 1]));
        if a.event(k) is Some {
            assert(sys_step_event(a.ln, a.ctx, s, k) is Some);
            let i = choose|i: int| 0 <= i < tr.len() && (#[trigger] tr[i]).step_index == k;
            assert(a.events[i].event == tr[i]);
            assert(a.step(i) == k);
        }
    }
    assert forall|i: int| 0 <= i < a.events.len() implies {
        let x = #[trigger] a.events[i];
        &&& a.step(i) + 1 < a.st.len()
        &&& a.event(a.step(i)) == Some(x.event)
        &&& a.ln[x.event.pc as int] matches FlatPtxLine::Inst { inst } && x.order
            == word::spec_sys_order(inst)
        &&& forall|j: int| i < j < a.events.len() ==> a.step(i) < #[trigger] a.step(j)
    } by {
        let k = a.step(i);
        assert(a.events[i].event == tr[i]);
        assert(sys_step_event(a.ln, a.ctx, a.st[k as int], k) == Some(tr[i]));
        assert forall|j: int| i < j < a.events.len() implies a.step(i) < #[trigger] a.step(j) by {
            assert(a.events[i].event.step_index < a.events[j].event.step_index);
        }
    }
}

pub proof fn index(a: Row, k: nat)
    requires
        a.valid(),
        k < a.st.len(),
    ensures
        0 <= a.count(k) <= a.events.len(),
        forall|i: int| 0 <= i < a.events.len() ==> ((#[trigger] a.step(i)) < k <==> i < a.count(k)),
        k + 1 == a.st.len() ==> a.count(k) == a.events.len(),
        k + 1 < a.st.len() && a.event(k) is Some ==> {
            &&& a.count(k) < a.events.len()
            &&& a.step(a.count(k)) == k
            &&& a.event(k) == Some(a.events[a.count(k)].event)
        },
    decreases k,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    let n = a.events.len();
    if k > 0 {
        let j = (k - 1) as nat;
        index(a, j);
        assert forall|i: int| 0 <= i < n implies (#[trigger] a.step(i) < k <==> i < a.count(k)) by {
            if a.step(i) == j {
                assert(a.event(j) == Some(a.events[i].event));
                assert(a.step(a.count(j)) == j);
                assert(a.count(j) == i);
            }
        }
    }
    let m = a.count(k);
    if k + 1 == a.st.len() {
        if m < n {
            assert(a.events[m].event.step_index < k);
        }
    } else if a.event(k) is Some {
        assert(spec_is_next(a.ln, a.ctx, a.st[k as int]));
        let i = choose|i: int| 0 <= i < n && #[trigger] a.step(i) == k;
        assert(i >= m);
        if i > m {
            assert(a.step(m) < a.step(i));
        }
        assert(a.event(k) == Some(a.events[i].event));
    }
}

pub proof fn locate(a: Row, i: int)
    requires
        a.valid(),
        0 <= i < a.events.len(),
    ensures
        a.step(i) + 1 < a.st.len(),
        a.event(a.step(i)) == Some(a.events[i].event),
        a.count(a.step(i)) == i,
        spec_matches_attempt(a.ln, a.st[a.step(i) as int], a.step(i), a.events[i].event),
        a.events[i].event.is_write ==> a.events[i].event.width == 2 || a.events[i].event.width == 4,
{
    hide(spec_step);
    let e = a.events[i].event;
    let k = a.step(i);
    index(a, k);
    assert(a.step(a.count(k)) == k);
    fields(a.ln, a.ctx, a.st[k as int], e);
}

} // verus!
