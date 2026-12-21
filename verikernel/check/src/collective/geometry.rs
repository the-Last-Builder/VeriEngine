//! Compare the address registers before comparing any payload. This
//! breaks the apparent circular dependency between pointer and data reads.
//! No store can have the width of a pointer, even on a different rank.
use super::flow::*;
use super::history::*;
use super::observations::*;
use super::profiles::*;
use crate::model_proofs::operational_events::*;
use verikernel_model::coherence::sys::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

impl Comparison {
    pub open spec fn shape(self, x: SysLoc) -> bool {
        let a = access(self.s.h(), x);
        let b = access(self.run.h, x);
        &&& present(self.s.h(), x) && x.thread == 0
        &&& same_cell(a.event, b.event) && a.event.is_write == b.event.is_write
        &&& a.event.pc == b.event.pc && a.event.step_index == b.event.step_index
        &&& a.order == b.order
    }

    pub open spec fn addresses(self) -> bool {
        forall|x: SysLoc| #[trigger] present(self.run.h, x) ==> self.shape(x)
    }
}

proof fn table_read(v: Comparison, x: SysLoc)
    requires
        v.valid(),
        present(v.run.h, x),
        v.shape(x),
        access(v.run.h, x).event.width == 8,
    ensures
        access(v.run.h, x).event.bytes == access(v.s.h(), x).event.bytes,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    let h = v.run.h;
    let b = access(h, x);
    lookup(v.s, x);
    assert(v.s.op(x) is Table);
    assert(!b.event.is_write);
    if b.stamp > 0 {
        let w = choose|w: SysLoc| #[trigger] write_source(h, x, w);
        assert(v.rows(w.rank));
        assert(w.thread == 0);
        locate(v.b(w.rank), w.idx);
    }
}

proof fn at_step(v: Comparison, r: int, k: nat)
    requires
        v.valid(),
        0 <= r < v.s.a.n(),
        k + 1 < v.a(r).st.len(),
        k + 1 < v.b(r).st.len(),
        v.a(r).st[k as int].pc == v.b(r).st[k as int].pc,
        v.a(r).st[k as int].rd == v.b(r).st[k as int].rd,
        v.a(r).count(k) == v.b(r).count(k),
    ensures
        v.a(r).count(k + 1) == v.b(r).count(k + 1),
        v.b(r).event(k) is Some ==> v.shape(at(r, v.b(r).count(k))),
        v.a(r).ln[k as int] matches FlatPtxLine::Inst { inst: KernelInst::LdGlobalU64 { .. } }
            ==> v.a(r).event(k)->Some_0.bytes == v.b(r).event(k)->Some_0.bytes,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    assert(v.rows(r));
    let a = v.a(r);
    let b = v.b(r);
    let u = a.st[k as int];
    let w = b.st[k as int];
    index(a, k);
    index(b, k);
    lemma_step_mem_event_iff_access(a.ln, a.ctx, u, k);
    lemma_step_mem_event_iff_access(b.ln, b.ctx, w, k);
    assert(u.pc == k && w.pc == k);
    assert(a.event(k) is Some <==> b.event(k) is Some);
    if b.event(k) is Some {
        let i = b.count(k);
        let x = at(r, i);
        locate(a, i);
        locate(b, i);
        assert(a.events[i] == access(v.s.h(), x));
        assert(b.events[i] == access(v.run.h, x));
        assert(v.shape(x));
        if a.ln[k as int] matches FlatPtxLine::Inst { inst: KernelInst::LdGlobalU64 { .. } } {
            table_read(v, x);
        }
    }
}

proof fn before_end(b: Row, j: nat)
    requires
        b.valid(),
        j + 1 < b.st.len(),
        b.st[j as int + 1].pc + 2 < b.ln.len(),
    ensures
        b.st[j as int].pc + 2 < b.ln.len(),
{
    hide(spec_exec_inst);
    let w = b.st[j as int];
    assert(spec_is_next(b.ln, b.ctx, w));
    if w.pc + 2 >= b.ln.len() {
        assert(w.pc + 2 == b.ln.len());
        assert(b.st[j as int + 1].pc == w.pc + 1);
    }
}

proof fn prefix(v: Comparison, r: int, k: nat)
    requires
        v.valid(),
        0 <= r < v.s.a.n(),
        k < v.b(r).st.len(),
    ensures
        ({
            let a = v.a(r);
            let b = v.b(r);
            b.st[k as int].pc + 2 < b.ln.len() ==> {
                &&& k + 2 < a.st.len()
                &&& b.st[k as int].pc == k
                &&& a.st[k as int].rd == b.st[k as int].rd
                &&& a.count(k) == b.count(k)
            }
        }),
    decreases k,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(site);
    assert(v.rows(r));
    let a = v.a(r);
    let b = v.b(r);
    if k > 0 && b.st[k as int].pc + 2 < b.ln.len() {
        let j = (k - 1) as nat;
        let w = b.st[j as int];
        assert(spec_is_next(b.ln, b.ctx, w));
        before_end(b, j);
        prefix(v, r, j);
        let u = a.st[j as int];
        assert(u.pc == j);
        assert(spec_is_next(a.ln, a.ctx, u));
        at_step(v, r, j);
        advance(a.ln, a.ctx, u, w);
        assert(b.st[k as int].pc == k);
        assert(a.count(k) == b.count(k));
        assert(a.st[k as int].rd == b.st[k as int].rd);
    }
}

pub proof fn geometry(v: Comparison)
    requires
        v.valid(),
    ensures
        v.addresses(),
{
    hide(spec_step);
    hide(spec_step_mem_event);
    let h = v.run.h;
    assert forall|x: SysLoc| #[trigger] present(h, x) implies v.shape(x) by {
        let r = x.rank;
        assert(v.rows(r));
        assert(x.thread == 0);
        let b = v.b(r);
        locate(b, x.idx);
        let k = b.step(x.idx);
        let w = b.st[k as int];
        assert(w.pc + 2 < b.ln.len());
        prefix(v, r, k);
        assert(v.a(r).st[k as int].pc == k);
        at_step(v, r, k);
        assert(x == at(r, b.count(k)));
    }
}

} // verus!
