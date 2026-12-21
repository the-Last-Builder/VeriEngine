//! Build committed traces by stepping the actual lowered lines. A memory
//! refresh between steps preserves every private register and the ordinal.
use super::flow::*;
use super::image::*;
use super::journal::*;
use verikernel_model::coherence::sys::*;
use verikernel_model::footprint::*;
use verikernel_model::ir::*;
use verikernel_model::operational::*;
use vstd::prelude::*;

verus! {

pub ghost struct Thread {
    pub a: Scene,
    pub rank: int,
    pub prog: KernelProgram,
    pub ln: Seq<FlatPtxLine>,
}

pub ghost struct Prefix {
    pub past: Seq<ThreadState>,
    pub st: ThreadState,
    pub log: Log,
}

impl Thread {
    pub open spec fn ctx(self) -> ThreadContext {
        self.a.context(self.rank)
    }

    pub open spec fn valid(self) -> bool {
        &&& self.a.valid() && 0 <= self.rank < self.a.n()
        &&& self.prog.reg_rd_count >= 4 && self.prog.reg_f_count >= self.a.n()
        &&& self.prog.reg_p_count >= 1 && self.prog.reg_h_count >= 1 && self.prog.reg_r_count >= 4
        &&& self.ln == verikernel_model::machine::spec_lower_body(self.prog.body@, 1) + seq![
            FlatPtxLine::Ret,
        ]
        &&& self.a.plan.code(self.ln, self.rank)
    }

    pub open spec fn first(self) -> ThreadState {
        spec_initial_state_for_program(&self.prog, self.a.init())
    }

    pub open spec fn fields(self, e: Entry, pre: ThreadState) -> bool {
        let x = e.access(self.a, self.rank);
        &&& e.step < self.ln.len()
        &&& self.ln[e.step as int] matches FlatPtxLine::Inst { inst } && word::spec_sys_order(inst)
            == x.order
        &&& sys_step_event(self.ln, self.ctx(), pre, e.step) == Some(x.event)
    }
}

impl Prefix {
    pub open spec fn states(self) -> Seq<ThreadState> {
        self.past.push(self.st)
    }

    #[verifier::opaque]
    pub open spec fn faithful(self, t: Thread) -> bool {
        let z = self.states();
        &&& self.past.len() == self.st.pc && linear(t.ln, self.past)
        &&& spec_same_private(z[0], t.first())
        &&& forall|k: nat|
            k < self.past.len() ==> {
                let pre = #[trigger] self.past[k as int];
                &&& !is_bar_sync_at(t.ln, pre)
                &&& sys_step_valid(t.ln, t.ctx(), pre, z[(k + 1) as int])
                &&& sys_step_event(t.ln, t.ctx(), pre, k) is Some ==> exists|i: int|
                    0 <= i < self.log.len() && (#[trigger] self.log[i]).step == k
            }
        &&& forall|i: int|
            0 <= i < self.log.len() ==> {
                let e = #[trigger] self.log[i];
                &&& e.step < self.past.len()
                &&& e.kind.placed(t.a.plan, t.rank, i)
                &&& t.fields(e, self.past[e.step as int])
                &&& forall|j: int| i < j < self.log.len() ==> e.step < (#[trigger] self.log[j]).step
            }
    }

    pub open spec fn valid(self, t: Thread) -> bool {
        &&& self.faithful(t)
        &&& self.st.mem == t.a.init()
        &&& self.st.rd.len() >= 4 && self.st.r.len() >= 4 && self.st.p.len() >= 1
        &&& self.st.f.len() >= t.a.n() && self.st.h.len() >= 1
    }

    pub open spec fn ready(self, t: Thread) -> bool {
        &&& self.valid(t)
        &&& forall|b: int| 0 <= b < 3 ==> #[trigger] self.st.rd[b] == Some(t.a.layout.addr(b))
        &&& self.st.r[0] == Some(t.a.plan.epoch.word as int)
        &&& self.st.r[1] == Some(1int)
    }

    pub open spec fn push(self, x: Transfer) -> Log {
        self.log.push(Entry { kind: x, step: self.st.pc })
    }
}

pub proof fn start(t: Thread) -> (z: Prefix)
    requires
        t.valid(),
    ensures
        z.valid(t),
        z.st == t.first(),
        z.log.len() == 0,
{
    reveal(Prefix::faithful);
    reveal(linear);
    Prefix { past: Seq::empty(), st: t.first(), log: Seq::empty() }
}

proof fn refresh(
    ln: Seq<FlatPtxLine>,
    ctx: ThreadContext,
    x: ThreadState,
    y: ThreadState,
    z: ThreadState,
)
    requires
        sys_step_valid(ln, ctx, x, y),
        spec_same_private(z, y),
    ensures
        sys_step_valid(ln, ctx, x, z),
{
    hide(spec_step);
    reveal(sys_step_valid);
}

#[verifier::rlimit(30)]
proof fn extend(t: Thread, z: Prefix, pre: ThreadState, post: ThreadState, log: Log) -> (out:
    Prefix)
    requires
        z.faithful(t),
        spec_same_private(pre, z.st),
        site(t.ln, pre.pc),
        !is_bar_sync_at(t.ln, pre),
        sys_step_valid(t.ln, t.ctx(), pre, post),
        post.pc == z.st.pc + 1,
        log == z.log && sys_step_event(t.ln, t.ctx(), pre, pre.pc) == None || (log.len()
            == z.log.len() + 1 && log.drop_last() == z.log && log.last().step == pre.pc
            && log.last().kind.placed(t.a.plan, t.rank, z.log.len() as int) && t.fields(
            log.last(),
            pre,
        )),
    ensures
        out.faithful(t),
        out.st == post,
        out.log == log,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    hide(site);
    reveal(Prefix::faithful);
    append(t.ln, z.past, pre);
    let out = Prefix { past: z.past.push(pre), st: post, log };
    let n = z.past.len() as int;
    let m = z.log.len() as int;
    assert forall|i: int| 0 <= i < m implies #[trigger] log[i] == z.log[i] by {
        if log != z.log {
            assert(log.drop_last()[i] == log[i]);
        }
    }
    if n > 0 {
        assert(out.states()[0] == z.states()[0]);
    }
    assert forall|k: nat| k < out.past.len() implies {
        let st = #[trigger] out.past[k as int];
        &&& !is_bar_sync_at(t.ln, st)
        &&& sys_step_valid(t.ln, t.ctx(), st, out.states()[(k + 1) as int])
        &&& sys_step_event(t.ln, t.ctx(), st, k) is Some ==> exists|i: int|
            0 <= i < log.len() && (#[trigger] log[i]).step == k
    } by {
        if k < n {
            let st = z.past[k as int];
            assert(out.past[k as int] == st);
            if k + 1 == n {
                refresh(t.ln, t.ctx(), st, z.st, pre);
            }
            if sys_step_event(t.ln, t.ctx(), st, k) is Some {
                let i = choose|i: int| 0 <= i < m && (#[trigger] z.log[i]).step == k;
                assert(log[i].step == k);
            }
        } else if sys_step_event(t.ln, t.ctx(), pre, k) is Some {
            assert(log[m].step == k);
        }
    }
    assert forall|i: int| 0 <= i < log.len() implies {
        let e = #[trigger] log[i];
        &&& e.step < out.past.len()
        &&& e.kind.placed(t.a.plan, t.rank, i)
        &&& t.fields(e, out.past[e.step as int])
        &&& forall|j: int| i < j < log.len() ==> e.step < (#[trigger] log[j]).step
    } by {
        if i < m {
            assert(log[i] == z.log[i]);
            assert(out.past[log[i].step as int] == z.past[log[i].step as int]);
            assert forall|j: int| i < j < log.len() implies log[i].step < (
            #[trigger] log[j]).step by {
                if j < m {
                    assert(log[j] == z.log[j]);
                } else {
                    assert(log[j] == log.last());
                }
            }
        } else {
            assert(log[i] == log.last());
        }
    }
    out
}

/// Step with a caller-selected legal read view and an optional committed access.
pub proof fn commit(
    t: Thread,
    z: Prefix,
    pre: ThreadState,
    next: ThreadState,
    op: Option<Transfer>,
) -> (out: Prefix)
    requires
        z.valid(t),
        spec_same_private(pre, z.st),
        spec_mem_well_formed(pre.mem),
        site(t.ln, pre.pc),
        !is_bar_sync_at(t.ln, pre),
        next.pc == pre.pc + 1,
        spec_step(t.ln, t.ctx(), pre) == StepOutcome::Next(next),
        match op {
            None => spec_step_mem_event(t.ln, t.ctx(), pre, pre.pc) == None,
            Some(x) => {
                let a = (Entry { step: pre.pc, kind: x }).access(t.a, t.rank);
                &&& x.placed(t.a.plan, t.rank, z.log.len() as int)
                &&& pre.pc < t.ln.len()
                &&& t.ln[pre.pc as int] matches FlatPtxLine::Inst { inst } && word::spec_sys_order(
                    inst,
                ) == a.order
                &&& spec_step_mem_event(t.ln, t.ctx(), pre, pre.pc) == Some(a.event)
            },
        },
    ensures
        out.faithful(t),
        out.st == (ThreadState { mem: t.a.init(), ..next }),
        out.log == match op {
            None => z.log,
            Some(x) => z.push(x),
        },
{
    hide(spec_step);
    hide(spec_step_mem_event);
    reveal(sys_step_valid);
    reveal(sys_step_event);
    let log = match op {
        None => z.log,
        Some(x) => z.push(x),
    };
    if let Some(x) = op {
        assert(log.drop_last() =~= z.log);
        assert(t.fields(log.last(), pre));
    }
    extend(t, z, pre, ThreadState { mem: t.a.init(), ..next }, log)
}

pub proof fn silent(t: Thread, z: Prefix, u: ThreadState) -> (out: Prefix)
    requires
        z.valid(t),
        z.st.pc < t.ln.len(),
        site(t.ln, z.st.pc),
        !is_bar_sync_at(t.ln, z.st),
        spec_fetched_access(t.ln[z.st.pc as int]) == None,
        u.mem == z.st.mem,
        spec_step(t.ln, t.ctx(), z.st) == StepOutcome::Next(spec_with_pc(u, z.st.pc + 1)),
    ensures
        out.faithful(t),
        out.st == spec_with_pc(u, z.st.pc + 1),
        out.log == z.log,
{
    hide(spec_step);
    hide(spec_step_mem_event);
    lemma_init(t.a);
    crate::model_proofs::operational_events::lemma_step_mem_event_iff_access(
        t.ln,
        t.ctx(),
        z.st,
        z.st.pc,
    );
    commit(t, z, z.st, spec_with_pc(u, z.st.pc + 1), None)
}

} // verus!
