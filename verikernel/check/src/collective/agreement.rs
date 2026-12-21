//! Transfer the computed results to any completed device execution.
//! Induct on the number of prior accesses, then the instruction step.
//! Following a read to its writer decreases the first number across ranks.
use super::flow::*;
use super::history::*;
use super::observations::*;
use super::profiles::*;
use super::sources::*;
use crate::model_proofs::footprint::*;
use verikernel_model::coherence::sys::*;
use verikernel_model::footprint::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

impl Comparison {
    pub open spec fn agree(self, r: int, k: nat) -> bool {
        let a = self.a(r);
        let b = self.b(r);
        &&& k < a.st.len()
        &&& spec_same_private(b.st[k as int], a.st[k as int])
        &&& a.count(k) == b.count(k)
    }

    pub open spec fn equal(self) -> bool {
        let h = self.run.h;
        let g = self.s.h();
        &&& forall|r: int| 0 <= r < h.len() ==> (#[trigger] h[r])[0].len() == g[r][0].len()
        &&& forall|x: SysLoc| #[trigger]
            present(h, x) ==> {
                let a = access(g, x);
                let b = access(h, x);
                &&& a.event == b.event && a.order == b.order && (a.stamp == 0 <==> b.stamp == 0)
            }
    }
}

proof fn store(v: Comparison, w: SysLoc)
    requires
        v.valid(),
        v.addresses(),
        present(v.run.h, w),
        access(v.run.h, w).event.is_write,
        v.agree(w.rank, access(v.run.h, w).event.step_index),
    ensures
        access(v.run.h, w).event == access(v.s.h(), w).event,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    assert(v.shape(w));
    let r = w.rank;
    assert(v.rows(r));
    let a = v.a(r);
    let b = v.b(r);
    locate(a, w.idx);
    locate(b, w.idx);
    let k = b.step(w.idx);
    assert(a.step(w.idx) == k);
    assert(spec_is_next(a.ln, a.ctx, a.st[k as int]));
    lemma_replay_step(a.ln, a.ctx, a.st[k as int], b.st[k as int], k);
}

proof fn reading(v: Comparison, x: SysLoc)
    requires
        v.valid(),
        v.addresses(),
        present(v.run.h, x),
        !access(v.run.h, x).event.is_write,
        forall|w: SysLoc| #[trigger]
            write_source(v.run.h, x, w) && w.idx < x.idx ==> v.agree(
                w.rank,
                access(v.run.h, w).event.step_index,
            ),
    ensures
        access(v.run.h, x).event == access(v.s.h(), x).event,
{
    assert(v.shape(x));
    source(v, x);
    if access(v.run.h, x).stamp > 0 {
        let w = choose|w: SysLoc| #[trigger]
            write_source(v.run.h, x, w) && write_source(v.s.h(), x, w) && w.idx < x.idx;
        store(v, w);
    }
}

proof fn progress(a: Row, b: Row, j: nat)
    requires
        a.valid(),
        b.valid(),
        a.ln == b.ln,
        a.ctx == b.ctx,
        j < a.st.len(),
        j + 1 < b.st.len(),
        spec_same_private(b.st[j as int], a.st[j as int]),
        b.event(j) is Some ==> b.event(j) == a.event(j),
    ensures
        j + 1 < a.st.len(),
        a.event(j) == b.event(j),
        spec_same_private(b.st[j as int + 1], a.st[j as int + 1]),
{
    hide(spec_exec_inst);
    hide(spec_step_mem_event);
    let u = a.st[j as int];
    let w = b.st[j as int];
    assert(spec_is_next(b.ln, b.ctx, w));
    if j + 1 == a.st.len() {
        assert(u == a.st.last());
        assert(spec_is_terminated(a.ln, a.ctx, u));
        assert(false);
    }
    assert(spec_is_next(a.ln, a.ctx, u));
    crate::model_proofs::operational_events::lemma_step_mem_event_iff_access(a.ln, a.ctx, u, j);
    crate::model_proofs::operational_events::lemma_step_mem_event_iff_access(b.ln, b.ctx, w, j);
    if let Some(e) = b.event(j) {
        index(b, j);
        assert(e.step_index == j);
        fields(b.ln, b.ctx, w, e);
    }
    lemma_replay_step(a.ln, a.ctx, u, w, j);
}

proof fn stable(v: Comparison, r: int, k: nat)
    requires
        v.valid(),
        v.addresses(),
        0 <= r < v.s.a.n(),
        k < v.b(r).st.len(),
    ensures
        v.agree(r, k),
        k > 0 ==> v.a(r).event((k - 1) as nat) == v.b(r).event((k - 1) as nat),
    decreases v.b(r).count(k), k,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    assert(v.rows(r));
    let a = v.a(r);
    let b = v.b(r);
    index(b, k);
    if k == 0 {
        return;
    }
    let j = (k - 1) as nat;
    index(b, j);
    stable(v, r, j);
    if let Some(e) = b.event(j) {
        let i = b.count(j);
        let x = at(r, i);
        assert(present(v.run.h, x) && e == access(v.run.h, x).event);
        assert(v.shape(x));
        if e.is_write {
            store(v, x);
        } else {
            assert forall|w: SysLoc| #[trigger]
                write_source(v.run.h, x, w) && w.idx < x.idx implies v.agree(
                w.rank,
                access(v.run.h, w).event.step_index,
            ) by {
                assert(v.shape(w));
                assert(v.rows(w.rank));
                let d = v.b(w.rank);
                locate(d, w.idx);
                stable(v, w.rank, d.step(w.idx));
            }
            reading(v, x);
        }
        locate(a, i);
        assert(a.step(i) == j);
    }
    progress(a, b, j);
}

proof fn termination(a: Row, b: Row, k: nat)
    requires
        a.valid(),
        b.valid(),
        a.ln == b.ln,
        a.ctx == b.ctx,
        k < a.st.len(),
        k + 1 == b.st.len(),
        spec_same_private(b.st[k as int], a.st[k as int]),
    ensures
        k + 1 == a.st.len(),
{
    hide(spec_exec_inst);
    hide(spec_step_mem_event);
    assert(b.st[k as int] == b.st.last());
    if k + 1 < a.st.len() {
        assert(spec_is_next(a.ln, a.ctx, a.st[k as int]));
        assert(false);
    }
}

pub proof fn agreement(v: Comparison)
    requires
        v.valid(),
        v.addresses(),
    ensures
        v.equal(),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    let h = v.run.h;
    let g = v.s.h();
    assert forall|r: int| 0 <= r < h.len() implies (#[trigger] h[r])[0].len() == g[r][0].len() by {
        assert(v.rows(r));
        let a = v.a(r);
        let b = v.b(r);
        let k = (b.st.len() - 1) as nat;
        stable(v, r, k);
        termination(a, b, k);
        index(a, k);
        index(b, k);
    }
    assert forall|x: SysLoc| #[trigger] present(h, x) implies {
        let a = access(g, x);
        let b = access(h, x);
        &&& a.event == b.event && a.order == b.order && (a.stamp == 0 <==> b.stamp == 0)
    } by {
        assert(v.shape(x));
        assert(v.rows(x.rank));
        let a = v.a(x.rank);
        let b = v.b(x.rank);
        locate(a, x.idx);
        locate(b, x.idx);
        let k = b.step(x.idx);
        assert(a.step(x.idx) == k);
        stable(v, x.rank, k + 1);
        assert(a.event(k) == b.event(k));
        if !access(h, x).event.is_write {
            source(v, x);
        }
    }
}

} // verus!
